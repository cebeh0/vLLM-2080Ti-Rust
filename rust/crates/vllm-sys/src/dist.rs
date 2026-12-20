// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Tensor-parallel communication for one process with one thread per GPU rank
//! (process model in `docs/rust-port/ARCHITECTURE.md`, section 4).
//!
//! Ports the parts of vLLM's distributed layer that the parity reference runs.
//! The reference logs `Using ['CUSTOM', 'PYNCCL'] all-reduce backends` for its
//! TP group (`docs/rust-port/BEFUND-PHASE2.md`, section 4).
//!
//! - [`ThreadGroup`] exchanges host values between the rank threads. It takes
//!   the place of the gloo CPU group between the reference's worker processes.
//! - [`NcclComm`] and [`PyNccl`] call NCCL 2.31.2 of the image the way
//!   `vllm/distributed/device_communicators/pynccl.py` does.
//! - [`CustomAllReduce`] is `custom_all_reduce.py` on the image's
//!   `_C_custom_ar` operators. The CUDA IPC handles of the reference become
//!   direct peer pointers. Kernels, buffer sizes and the reduction order stay
//!   the same.
//! - [`TpCommunicator`] is the all-reduce and all-gather dispatch of
//!   `cuda_communicator.py` for these two backends.
//!
//! The `_C_custom_ar` operators come from `vllm/_C_stable_libtorch.abi3.so`.
//! Load it first with [`crate::library::load_reference_libraries`].

use std::fmt;
use std::ptr::{self, NonNull};
use std::sync::{Barrier, Mutex, MutexGuard, OnceLock, PoisonError};

use crate::error::{check, Error, Result};
use crate::ffi;
use crate::op::{Arg, Operator, Value};
use crate::stream::Stream;
use crate::tensor::{DType, Device, Tensor};

// --- Host exchange between the rank threads ----------------------------------

/// Rendezvous of the `world_size` rank threads of one TP group.
///
/// Every collective here must be called by all ranks the same number of
/// times. A rank that never arrives blocks the others, as a missing worker
/// process blocks the reference.
pub struct ThreadGroup {
    world_size: usize,
    barrier: Barrier,
    slots: Mutex<Vec<Vec<u8>>>,
}

impl ThreadGroup {
    pub fn new(world_size: usize) -> Result<Self> {
        if world_size == 0 {
            return Err(Error::new("a thread group needs at least one rank"));
        }
        Ok(Self {
            world_size,
            barrier: Barrier::new(world_size),
            slots: Mutex::new(vec![Vec::new(); world_size]),
        })
    }

    pub fn world_size(&self) -> usize {
        self.world_size
    }

    // The slots hold plain bytes that are written whole, so a panic of
    // another rank cannot leave them half-written: ignore poisoning.
    fn slots(&self) -> MutexGuard<'_, Vec<Vec<u8>>> {
        self.slots.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn check_rank(&self, rank: usize) -> Result<()> {
        if rank < self.world_size {
            Ok(())
        } else {
            Err(Error::new(format!(
                "rank {rank} is outside a group of {}",
                self.world_size
            )))
        }
    }

    /// `dist.all_gather_object` between the rank threads. Every rank passes
    /// its bytes and receives the bytes of all ranks in rank order.
    pub fn all_gather(&self, rank: usize, data: &[u8]) -> Result<Vec<Vec<u8>>> {
        self.check_rank(rank)?;
        self.slots()[rank] = data.to_vec();
        self.barrier.wait();
        let all = self.slots().clone();
        // No rank may overwrite a slot before every rank has read all of them.
        self.barrier.wait();
        Ok(all)
    }

    /// [`ThreadGroup::all_gather`] of one `u64` per rank.
    pub fn all_gather_u64(&self, rank: usize, value: u64) -> Result<Vec<u64>> {
        self.all_gather(rank, &value.to_le_bytes())?
            .into_iter()
            .map(|bytes| {
                let bytes: [u8; 8] = bytes
                    .try_into()
                    .map_err(|_| Error::new("a rank sent a value that is not a u64"))?;
                Ok(u64::from_le_bytes(bytes))
            })
            .collect()
    }

    /// `dist.broadcast` from `src`: every rank receives the bytes that rank
    /// `src` passes. The other ranks' `data` is ignored.
    pub fn broadcast(&self, rank: usize, src: usize, data: &[u8]) -> Result<Vec<u8>> {
        self.check_rank(src)?;
        let mine = if rank == src { data } else { &[] };
        let mut all = self.all_gather(rank, mine)?;
        Ok(all.swap_remove(src))
    }
}

impl fmt::Debug for ThreadGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ThreadGroup")
            .field("world_size", &self.world_size)
            .finish_non_exhaustive()
    }
}

// --- Devices -----------------------------------------------------------------

/// `torch.cuda.can_device_access_peer(device, peer)`.
pub fn can_access_peer(device: i32, peer: i32) -> Result<bool> {
    let mut out = 0;
    // SAFETY: plain value arguments and a valid out-pointer; the shim checks
    // both device indices.
    let status = unsafe { ffi::vs_cuda_can_access_peer(device, peer, &mut out) };
    check(status)?;
    Ok(out != 0)
}

/// Lets kernels on `device` access memory of `peer`
/// (`cudaDeviceEnablePeerAccess`). Access that is already enabled is not an
/// error.
pub fn enable_peer_access(device: i32, peer: i32) -> Result<()> {
    // SAFETY: plain value arguments; the shim checks both device indices.
    check(unsafe { ffi::vs_cuda_enable_peer_access(device, peer) })
}

/// NVML reports an NVLink connection between two physical devices
/// (one pair of vLLM's `CudaPlatform.is_fully_connected`).
pub fn nvlink_connected(physical_a: i32, physical_b: i32) -> Result<bool> {
    let mut out = 0;
    // SAFETY: plain value arguments and a valid out-pointer.
    let status = unsafe { ffi::vs_nvml_nvlink_p2p(physical_a, physical_b, &mut out) };
    check(status)?;
    Ok(out != 0)
}

/// vLLM's `CudaPlatform.is_fully_connected`: every pair of the physical
/// devices is connected by NVLink.
pub fn fully_connected(physical_ids: &[i32]) -> Result<bool> {
    for (i, &a) in physical_ids.iter().enumerate() {
        for &b in &physical_ids[i + 1..] {
            if !nvlink_connected(a, b)? {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// vLLM's `visible_device_id_to_physical_device_id`: the entry of
/// `CUDA_VISIBLE_DEVICES` at the visible ordinal, or the ordinal itself when
/// the variable is unset or empty.
pub fn physical_device_id(visible: i32) -> Result<i32> {
    let env = std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default();
    physical_device_id_in(&env, visible)
}

fn physical_device_id_in(cuda_visible_devices: &str, visible: i32) -> Result<i32> {
    if cuda_visible_devices.is_empty() {
        return Ok(visible);
    }
    let ids: Vec<&str> = cuda_visible_devices.split(',').collect();
    let entry = usize::try_from(visible)
        .ok()
        .and_then(|i| ids.get(i))
        .ok_or_else(|| {
            Error::new(format!(
                "visible device ordinal {visible} is out of range for \
                 CUDA_VISIBLE_DEVICES={cuda_visible_devices}"
            ))
        })?;
    // Python's int() accepts surrounding whitespace.
    entry.trim().parse().map_err(|_| {
        Error::new(format!(
            "CUDA_VISIBLE_DEVICES entry {entry:?} is not a device index"
        ))
    })
}

// --- NCCL --------------------------------------------------------------------

/// `ncclGetVersion` of the loaded NCCL, e.g. 23102 for 2.31.2.
pub fn nccl_version() -> Result<i32> {
    let mut out = 0;
    // SAFETY: out is a valid out-pointer.
    let status = unsafe { ffi::vs_nccl_version(&mut out) };
    check(status)?;
    Ok(out)
}

/// `ncclUniqueId`: the rendezvous token of one communicator.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct NcclUniqueId([u8; ffi::VS_NCCL_UNIQUE_ID_BYTES]);

impl NcclUniqueId {
    /// `ncclGetUniqueId`.
    pub fn new() -> Result<Self> {
        let mut id = [0u8; ffi::VS_NCCL_UNIQUE_ID_BYTES];
        // SAFETY: id has exactly the length passed.
        let status = unsafe { ffi::vs_nccl_get_unique_id(id.as_mut_ptr(), id.len()) };
        check(status)?;
        Ok(Self(id))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        bytes.try_into().map(Self).map_err(|_| {
            Error::new(format!(
                "an ncclUniqueId has 128 bytes, not {}",
                bytes.len()
            ))
        })
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

impl fmt::Debug for NcclUniqueId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("NcclUniqueId(..)")
    }
}

/// `ncclRedOp_t` (values checked by `static_assert` in `cpp/src/shim.cpp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    Sum = 0,
    Prod = 1,
    Max = 2,
    Min = 3,
    Avg = 4,
}

/// One rank's NCCL communicator.
///
/// `Send` but not `Sync`: a communicator may move to its rank thread, but NCCL
/// calls on one communicator must not run on several threads at once.
pub struct NcclComm {
    ptr: NonNull<ffi::VsNcclComm>,
    device: i32,
    rank: usize,
    world_size: usize,
}

impl NcclComm {
    /// `ncclCommInitRank` on `device`. Blocks until all `world_size` ranks
    /// have joined with the same `id`, so every rank must call it from its
    /// own thread.
    pub fn init_rank(
        device: i32,
        world_size: usize,
        id: &NcclUniqueId,
        rank: usize,
    ) -> Result<Self> {
        let nranks =
            i32::try_from(world_size).map_err(|_| Error::new("world size does not fit i32"))?;
        let rank_i32 = i32::try_from(rank).map_err(|_| Error::new("rank does not fit i32"))?;
        let mut raw = ptr::null_mut();
        // SAFETY: id points to 128 readable bytes for the duration of the
        // call; raw is a valid out-pointer.
        let status = unsafe {
            ffi::vs_nccl_comm_init_rank(
                device,
                nranks,
                id.0.as_ptr(),
                id.0.len(),
                rank_i32,
                &mut raw,
            )
        };
        check(status)?;
        let ptr =
            NonNull::new(raw).ok_or_else(|| Error::new("shim returned a null communicator"))?;
        Ok(Self {
            ptr,
            device,
            rank,
            world_size,
        })
    }

    pub fn device(&self) -> i32 {
        self.device
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn world_size(&self) -> usize {
        self.world_size
    }

    /// `ncclAllReduce` of `input` into `output` on `stream`.
    pub fn all_reduce(
        &self,
        input: &Tensor,
        output: &Tensor,
        op: ReduceOp,
        stream: Stream,
    ) -> Result<()> {
        // SAFETY: all handles are live for the duration of the call; the shim
        // checks devices, contiguity, dtypes and sizes before calling NCCL.
        check(unsafe {
            ffi::vs_nccl_all_reduce(
                self.ptr.as_ptr(),
                input.as_ptr(),
                output.as_ptr(),
                op as i32,
                stream.to_raw(),
            )
        })
    }

    /// `ncclAllGather` of `input` into `output` (rank-major) on `stream`.
    pub fn all_gather(&self, input: &Tensor, output: &Tensor, stream: Stream) -> Result<()> {
        // SAFETY: all handles are live for the duration of the call; the shim
        // checks devices, contiguity, dtypes and sizes before calling NCCL.
        check(unsafe {
            ffi::vs_nccl_all_gather(
                self.ptr.as_ptr(),
                input.as_ptr(),
                output.as_ptr(),
                stream.to_raw(),
            )
        })
    }
}

// SAFETY: the handle owns an ncclComm_t. NCCL allows using a communicator
// from any thread as long as calls on it do not overlap; NcclComm is not
// Sync, so only one thread can hold it at a time.
unsafe impl Send for NcclComm {}

impl Drop for NcclComm {
    fn drop(&mut self) {
        // SAFETY: ptr was returned by vs_nccl_comm_init_rank, is owned by this
        // value and is released exactly once, here.
        unsafe { ffi::vs_nccl_comm_free(self.ptr.as_ptr()) }
    }
}

impl fmt::Debug for NcclComm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NcclComm")
            .field("device", &self.device)
            .field("rank", &self.rank)
            .field("world_size", &self.world_size)
            .finish()
    }
}

/// `PyNcclCommunicator` of the reference for one rank.
#[derive(Debug)]
pub struct PyNccl {
    comm: NcclComm,
}

impl PyNccl {
    /// `PyNcclCommunicator(group, device)`. Rank 0 creates the unique id and
    /// the group broadcasts it. Every rank then joins with `ncclCommInitRank`
    /// and runs the one-element warm-up all-reduce of `_init_comm`.
    pub fn new(group: &ThreadGroup, rank: usize, device: i32) -> Result<Self> {
        let id = if rank == 0 {
            NcclUniqueId::new()?.0.to_vec()
        } else {
            Vec::new()
        };
        let id = NcclUniqueId::from_bytes(&group.broadcast(rank, 0, &id)?)?;
        let comm = NcclComm::init_rank(device, group.world_size(), &id, rank)?;
        let this = Self { comm };
        // _init_comm: data = torch.zeros(1, device=device); self.all_reduce(data);
        // stream.synchronize()
        let stream = Stream::current(device)?;
        let data = Tensor::from_slice(&[0f32], &[1], Device::Cuda(device))?;
        this.all_reduce(&data)?;
        stream.synchronize()?;
        Ok(this)
    }

    pub fn comm(&self) -> &NcclComm {
        &self.comm
    }

    /// `PyNcclCommunicator.all_reduce(in_tensor)`: sum into a new tensor
    /// (`torch.empty_like`) on the current stream.
    pub fn all_reduce(&self, input: &Tensor) -> Result<Tensor> {
        let output = aten()?.empty_like(input)?;
        let stream = Stream::current(self.comm.device)?;
        self.comm
            .all_reduce(input, &output, ReduceOp::Sum, stream)?;
        Ok(output)
    }

    /// `PyNcclCommunicator.all_gather(output_tensor, input_tensor)` on the
    /// current stream.
    pub fn all_gather(&self, output: &Tensor, input: &Tensor) -> Result<()> {
        let stream = Stream::current(self.comm.device)?;
        self.comm.all_gather(input, output, stream)
    }
}

// --- vLLM custom all-reduce ----------------------------------------------------

/// `CustomAllreduce._SUPPORTED_WORLD_SIZES` of the reference.
const CUSTOM_AR_WORLD_SIZES: [usize; 5] = [2, 4, 6, 8, 16];
/// `CustomAllreduce.__init__(max_size=8192 * 1024)`. SM 7.5 has no entry in
/// `CUSTOM_ALL_REDUCE_MAX_SIZES`, and symmetric memory is off on SM 7.5
/// (the reference logs that SymmMemCommunicator is not available).
const CUSTOM_AR_MAX_SIZE: i64 = 8192 * 1024;
/// `_DEFAULT_ALL_GATHER_MAX_SIZE` and `_DEFAULT_REDUCE_SCATTER_MAX_SIZE`; with
/// `max_size` they size the pre-registered buffer (`legacy_buffer_size`).
const CUSTOM_AG_MAX_SIZE: i64 = 2 * 1024 * 1024;
const CUSTOM_RS_MAX_SIZE: i64 = 16 * 1024 * 1024;
/// `rank_data`: 8 MiB for the registered pointer tuples.
const CUSTOM_AR_RANK_DATA_BYTES: i64 = 8 * 1024 * 1024;

struct CustomArOps {
    meta_size: Operator,
    allocate: Operator,
    free: Operator,
    init: Operator,
    register_buffer: Operator,
    all_reduce: Operator,
    dispose: Operator,
}

fn custom_ar_ops() -> Result<&'static CustomArOps> {
    static OPS: OnceLock<CustomArOps> = OnceLock::new();
    if let Some(ops) = OPS.get() {
        return Ok(ops);
    }
    let find = |name: &str| Operator::find(&format!("_C_custom_ar::{name}"), "");
    let ops = CustomArOps {
        meta_size: find("meta_size")?,
        allocate: find("allocate_shared_buffer_and_handle")?,
        free: find("free_shared_buffer")?,
        init: find("init_custom_ar")?,
        register_buffer: find("register_buffer")?,
        all_reduce: find("all_reduce")?,
        dispose: find("dispose")?,
    };
    Ok(OPS.get_or_init(|| ops))
}

fn single_int(name: &str, values: Vec<Value>) -> Result<i64> {
    match values.as_slice() {
        [Value::Int(v)] => Ok(*v),
        other => Err(Error::new(format!(
            "{name} returned {other:?}, expected one int"
        ))),
    }
}

fn single_tensor(name: &str, values: Vec<Value>) -> Result<Tensor> {
    let mut values = values.into_iter();
    match (values.next(), values.next()) {
        (Some(Value::Tensor(t)), None) => Ok(t),
        (first, _) => Err(Error::new(format!(
            "{name} returned {first:?}, expected one tensor"
        ))),
    }
}

fn pointer_list(ptrs: &[u64]) -> Result<Vec<i64>> {
    ptrs.iter()
        .map(|&p| i64::try_from(p).map_err(|_| Error::new("device pointer does not fit int")))
        .collect()
}

/// `CustomAllreduce` of the reference for one rank, on its eager path: the
/// input is copied into the rank's pre-registered buffer, then the
/// `_C_custom_ar` kernel reduces across the ranks.
pub struct CustomAllReduce {
    fa: i64,
    rank: usize,
    world_size: usize,
    device: i32,
    fully_connected: bool,
    meta_ptrs: Vec<u64>,
    buffer_ptrs: Vec<u64>,
    // Read by the C++ object through a raw pointer; dropped after dispose.
    _rank_data: Tensor,
    ops: &'static CustomArOps,
}

impl CustomAllReduce {
    /// `CustomAllreduce(group, device)` for the rank thread `rank`, whose
    /// CUDA device is `devices[rank]` (current on the calling thread).
    /// Returns `None` where the reference leaves the communicator disabled:
    /// a single rank, an unsupported world size, more than two GPUs without
    /// NVLink between all of them, or GPUs without peer access.
    ///
    /// All ranks are in one process, so the condition "on the same node" holds.
    /// The reference exchanges CUDA IPC handles; here the ranks exchange the
    /// device pointers themselves and enable peer access to each other.
    /// `_init_mnnvl_buffer` registers buffers only when symmetric memory has a
    /// multicast pointer, which needs NVLS hardware that SM 7.5 lacks, so
    /// nothing of it is ported.
    pub fn new(group: &ThreadGroup, rank: usize, devices: &[i32]) -> Result<Option<Self>> {
        let world_size = group.world_size();
        if devices.len() != world_size {
            return Err(Error::new(format!(
                "{} devices for a group of {world_size}",
                devices.len()
            )));
        }
        let device = devices[rank];
        if world_size == 1 || !CUSTOM_AR_WORLD_SIZES.contains(&world_size) {
            return Ok(None);
        }
        let ops = custom_ar_ops()?;

        let physical = u64::try_from(physical_device_id(device)?)
            .map_err(|_| Error::new("negative physical device id"))?;
        let physical_ids = group
            .all_gather_u64(rank, physical)?
            .into_iter()
            .map(|id| i32::try_from(id).map_err(|_| Error::new("physical device id out of range")))
            .collect::<Result<Vec<i32>>>()?;
        let fully_connected = fully_connected(&physical_ids)?;
        if world_size > 2 && !fully_connected {
            return Ok(None);
        }
        // _can_p2p(rank, world_size), then the peer mappings that
        // cudaIpcOpenMemHandle(cudaIpcMemLazyEnablePeerAccess) gives the
        // reference.
        let mut p2p = true;
        for &peer in devices.iter().filter(|&&d| d != device) {
            p2p &= can_access_peer(device, peer)?;
        }
        // Every rank must take the same decision before the collectives below.
        let p2p_all = group.all_gather(rank, &[u8::from(p2p)])?;
        if p2p_all.iter().any(|v| v.as_slice() != [1]) {
            return Ok(None);
        }
        for &peer in devices.iter().filter(|&&d| d != device) {
            enable_peer_access(device, peer)?;
        }

        let meta_size = single_int("meta_size", ops.meta_size.call(&[])?)?;
        let meta_ptrs =
            Self::create_shared_buffer(ops, group, rank, meta_size + CUSTOM_AR_MAX_SIZE)?;
        let legacy_buffer_size = CUSTOM_AR_MAX_SIZE
            .max(CUSTOM_AG_MAX_SIZE)
            .max(CUSTOM_RS_MAX_SIZE);
        let buffer_ptrs = Self::create_shared_buffer(ops, group, rank, legacy_buffer_size)?;
        let rank_data = Tensor::empty(
            &[CUSTOM_AR_RANK_DATA_BYTES],
            DType::U8,
            Device::Cuda(device),
        )?;
        let rank_i64 = i64::try_from(rank).map_err(|_| Error::new("rank does not fit int"))?;
        let fa = single_int(
            "init_custom_ar",
            ops.init.call(&[
                Arg::IntList(&pointer_list(&meta_ptrs)?),
                Arg::Tensor(&rank_data),
                Arg::Int(rank_i64),
                Arg::Bool(fully_connected),
            ])?,
        )?;
        let this = Self {
            fa,
            rank,
            world_size,
            device,
            fully_connected,
            meta_ptrs,
            buffer_ptrs,
            _rank_data: rank_data,
            ops,
        };
        ops.register_buffer.call(&[
            Arg::Int(fa),
            Arg::IntList(&pointer_list(&this.buffer_ptrs)?),
        ])?;
        Ok(Some(this))
    }

    /// `create_shared_buffer`: every rank allocates `size` zeroed bytes on its
    /// device (`allocate_shared_buffer_and_handle`), and the ranks exchange
    /// the pointers.
    fn create_shared_buffer(
        ops: &CustomArOps,
        group: &ThreadGroup,
        rank: usize,
        size: i64,
    ) -> Result<Vec<u64>> {
        let values = ops.allocate.call(&[Arg::Int(size)])?;
        let ptr = match values.first() {
            Some(Value::Int(p)) => u64::try_from(*p).map_err(|_| {
                Error::new("allocate_shared_buffer_and_handle returned a negative pointer")
            })?,
            other => {
                return Err(Error::new(format!(
                    "allocate_shared_buffer_and_handle returned {other:?}"
                )))
            }
        };
        group.all_gather_u64(rank, ptr)
    }

    pub fn fully_connected(&self) -> bool {
        self.fully_connected
    }

    /// `max_size`: inputs must be smaller (8 MiB).
    pub fn max_size(&self) -> i64 {
        CUSTOM_AR_MAX_SIZE
    }

    /// `CustomAllreduce.should_custom_ar(inp)`. `VLLM_BATCH_INVARIANT` is
    /// unset in the reference, so the size limit always applies.
    pub fn should_custom_ar(&self, input: &Tensor) -> Result<bool> {
        if self.world_size > 8 {
            return Ok(false);
        }
        // The image's _C_custom_ar is built without BF16 for SM 7.5, the only
        // architecture of this runtime.
        let dtype = input.dtype()?;
        if !matches!(dtype, DType::F32 | DType::F16) {
            return Ok(false);
        }
        let size = input.numel()? * size_of_dtype(dtype)?;
        if size % 16 != 0 || !input.is_weak_contiguous()? {
            return Ok(false);
        }
        if self.world_size == 2 || self.fully_connected {
            return Ok(size < CUSTOM_AR_MAX_SIZE);
        }
        Ok(false)
    }

    /// `CustomAllreduce.all_reduce(inp, registered=False)` for inputs that
    /// pass [`CustomAllReduce::should_custom_ar`]: one chunk, staged through
    /// this rank's pre-registered buffer. Returns a new tensor
    /// (`torch.empty_like`). Runs on the current stream.
    pub fn all_reduce(&self, input: &Tensor) -> Result<Tensor> {
        let size = input.numel()? * size_of_dtype(input.dtype()?)?;
        if size >= CUSTOM_AR_MAX_SIZE {
            // Larger inputs are split into chunks only in batch-invariant
            // mode, which the reference does not use.
            return Err(Error::new(format!(
                "custom all-reduce of {size} bytes; the limit is {CUSTOM_AR_MAX_SIZE}"
            )));
        }
        let output = aten()?.empty_like(input)?;
        let reg_buffer = i64::try_from(self.buffer_ptrs[self.rank])
            .map_err(|_| Error::new("device pointer does not fit int"))?;
        self.ops.all_reduce.call(&[
            Arg::Int(self.fa),
            Arg::Tensor(input),
            Arg::Tensor(&output),
            Arg::Int(reg_buffer),
            Arg::Int(CUSTOM_AR_MAX_SIZE),
        ])?;
        Ok(output)
    }
}

impl Drop for CustomAllReduce {
    /// `CustomAllreduce.close()`: dispose of the C++ object, then free this
    /// rank's two shared buffers. Errors cannot be reported from drop.
    fn drop(&mut self) {
        let _ = self.ops.dispose.call(&[Arg::Int(self.fa)]);
        for ptr in [self.meta_ptrs[self.rank], self.buffer_ptrs[self.rank]] {
            if let Ok(ptr) = i64::try_from(ptr) {
                let _ = self.ops.free.call(&[Arg::Int(ptr)]);
            }
        }
    }
}

impl fmt::Debug for CustomAllReduce {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CustomAllReduce")
            .field("rank", &self.rank)
            .field("world_size", &self.world_size)
            .field("device", &self.device)
            .field("fully_connected", &self.fully_connected)
            .finish_non_exhaustive()
    }
}

fn size_of_dtype(dtype: DType) -> Result<i64> {
    i64::try_from(dtype.size_in_bytes()).map_err(|_| Error::new("element size does not fit i64"))
}

// --- aten helpers --------------------------------------------------------------

struct Aten {
    empty_like: Operator,
    reshape: Operator,
    movedim: Operator,
    contiguous: Operator,
}

fn aten() -> Result<&'static Aten> {
    static ATEN: OnceLock<Aten> = OnceLock::new();
    if let Some(aten) = ATEN.get() {
        return Ok(aten);
    }
    let aten = Aten {
        empty_like: Operator::find("aten::empty_like", "")?,
        reshape: Operator::find("aten::reshape", "")?,
        movedim: Operator::find("aten::movedim", "int")?,
        contiguous: Operator::find("aten::contiguous", "")?,
    };
    Ok(ATEN.get_or_init(|| aten))
}

/// `c10::MemoryFormat::Contiguous`, passed as int like every enum IValue.
const MEMORY_FORMAT_CONTIGUOUS: i64 = 0;

impl Aten {
    /// `torch.empty_like(t)` (dtype, layout, device and memory format of `t`).
    fn empty_like(&self, t: &Tensor) -> Result<Tensor> {
        single_tensor(
            "aten::empty_like",
            self.empty_like.call(&[
                Arg::Tensor(t),
                Arg::None,
                Arg::None,
                Arg::None,
                Arg::None,
                Arg::None,
            ])?,
        )
    }

    fn reshape(&self, t: &Tensor, shape: &[i64]) -> Result<Tensor> {
        single_tensor(
            "aten::reshape",
            self.reshape.call(&[Arg::Tensor(t), Arg::IntList(shape)])?,
        )
    }

    fn movedim(&self, t: &Tensor, source: i64, destination: i64) -> Result<Tensor> {
        single_tensor(
            "aten::movedim.int",
            self.movedim
                .call(&[Arg::Tensor(t), Arg::Int(source), Arg::Int(destination)])?,
        )
    }

    /// `t.contiguous()`: `t` itself if it is contiguous, else a copy.
    fn contiguous(&self, t: &Tensor) -> Result<Tensor> {
        single_tensor(
            "aten::contiguous",
            self.contiguous
                .call(&[Arg::Tensor(t), Arg::Int(MEMORY_FORMAT_CONTIGUOUS)])?,
        )
    }
}

// --- CudaCommunicator ------------------------------------------------------------

/// Device communicator of one TP rank, as `CudaCommunicator` with the
/// backends the reference uses on this hardware: PyNccl and the custom
/// all-reduce.
#[derive(Debug)]
pub struct TpCommunicator {
    rank: usize,
    world_size: usize,
    device: i32,
    pynccl: Option<PyNccl>,
    custom_ar: Option<CustomAllReduce>,
}

impl TpCommunicator {
    /// Builds the communicator of rank `rank` in the order of
    /// `CudaCommunicator.__init__`: PyNccl, then the custom all-reduce.
    /// `devices[r]` is the CUDA device of rank `r`. The calling thread must
    /// be rank `rank`'s thread with `devices[rank]` as its current device.
    pub fn new(group: &ThreadGroup, rank: usize, devices: &[i32]) -> Result<Self> {
        let world_size = group.world_size();
        if devices.len() != world_size || rank >= world_size {
            return Err(Error::new(format!(
                "rank {rank} with {} devices for a group of {world_size}",
                devices.len()
            )));
        }
        let device = devices[rank];
        crate::cuda::require_current_device(device, &format!("TP rank {rank}"))?;
        let pynccl = if world_size > 1 {
            Some(PyNccl::new(group, rank, device)?)
        } else {
            None
        };
        let custom_ar = CustomAllReduce::new(group, rank, devices)?;
        Ok(Self {
            rank,
            world_size,
            device,
            pynccl,
            custom_ar,
        })
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn world_size(&self) -> usize {
        self.world_size
    }

    pub fn device(&self) -> i32 {
        self.device
    }

    /// The all-reduce backends in dispatch order, named as the reference logs
    /// them (`Using [...] all-reduce backends`).
    pub fn all_reduce_backends(&self) -> Vec<&'static str> {
        let mut names = Vec::new();
        if self.custom_ar.is_some() {
            names.push("CUSTOM");
        }
        if self.pynccl.is_some() {
            names.push("PYNCCL");
        }
        names
    }

    pub fn custom_all_reduce(&self) -> Option<&CustomAllReduce> {
        self.custom_ar.as_ref()
    }

    /// `tensor_model_parallel_all_reduce`: the input itself for one rank,
    /// else the custom all-reduce if it takes the input, else NCCL. Returns a
    /// new tensor; runs on the current stream.
    pub fn all_reduce(&self, input: &Tensor) -> Result<Tensor> {
        if self.world_size == 1 {
            return input.shallow_clone();
        }
        if let Some(ca) = &self.custom_ar {
            if ca.should_custom_ar(input)? {
                return ca.all_reduce(input);
            }
        }
        self.pynccl()?.all_reduce(input)
    }

    /// `tensor_model_parallel_all_gather(input, dim)`: NCCL all-gather along
    /// dimension 0, then the reference's reshape and movedim to `dim`.
    pub fn all_gather(&self, input: &Tensor, dim: i64) -> Result<Tensor> {
        if self.world_size == 1 {
            return input.shallow_clone();
        }
        let input_size = input.sizes()?;
        let ndim =
            i64::try_from(input_size.len()).map_err(|_| Error::new("too many dimensions"))?;
        if !(-ndim..ndim).contains(&dim) {
            return Err(Error::new(format!(
                "Invalid dim ({dim}) for input tensor with shape {input_size:?}"
            )));
        }
        let dim = if dim < 0 { dim + ndim } else { dim };
        let ws = i64::try_from(self.world_size).map_err(|_| Error::new("world size too large"))?;
        let first = *input_size
            .first()
            .ok_or_else(|| Error::new("all_gather of a 0-dimensional tensor"))?;

        let mut output_size = input_size.clone();
        output_size[0] = first * ws;
        let output = Tensor::empty(&output_size, input.dtype()?, input.device()?)?;
        self.pynccl()?
            .all_gather(&output, &aten()?.contiguous(input)?)?;

        let mut stacked = vec![ws];
        stacked.extend_from_slice(&input_size);
        let aten = aten()?;
        let output = aten.reshape(&output, &stacked)?;
        let output = aten.movedim(&output, 0, dim)?;
        let mut final_size = input_size;
        let d = usize::try_from(dim).map_err(|_| Error::new("negative dim"))?;
        final_size[d] *= ws;
        aten.reshape(&output, &final_size)
    }

    fn pynccl(&self) -> Result<&PyNccl> {
        self.pynccl
            .as_ref()
            .ok_or_else(|| Error::new("no NCCL communicator for this group"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_ids_follow_cuda_visible_devices() {
        assert_eq!(physical_device_id_in("", 1).unwrap(), 1);
        assert_eq!(physical_device_id_in("3,1", 0).unwrap(), 3);
        assert_eq!(physical_device_id_in("3, 1", 1).unwrap(), 1);
        assert!(physical_device_id_in("3,1", 2).is_err());
        assert!(physical_device_id_in("GPU-ce31", 0).is_err());
    }

    #[test]
    fn thread_group_gathers_and_broadcasts_in_rank_order() {
        let group = ThreadGroup::new(3).unwrap();
        let results: Vec<(Vec<u64>, Vec<u8>)> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..3)
                .map(|rank| {
                    let group = &group;
                    s.spawn(move || {
                        let gathered = group.all_gather_u64(rank, 10 + rank as u64).unwrap();
                        let data = [rank as u8; 4];
                        let sent = group.broadcast(rank, 2, &data).unwrap();
                        (gathered, sent)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (gathered, sent) in results {
            assert_eq!(gathered, [10, 11, 12]);
            assert_eq!(sent, [2, 2, 2, 2]);
        }
    }
}
