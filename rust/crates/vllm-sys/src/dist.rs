// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Tensor-parallel communication with one process per GPU rank, as in the
//! reference (process model in `docs/rust-port/ARCHITECTURE.md`, section 4).
//!
//! Ports the parts of vLLM's distributed layer that the parity reference runs.
//! The reference logs `Using ['CUSTOM', 'PYNCCL'] all-reduce backends` for its
//! TP group (`docs/rust-port/FINDINGS-PHASE2.md`, section 4).
//!
//! - [`run_ranks`] starts the rank processes, and [`ProcessGroup`] exchanges
//!   host values between them. It takes the place of the gloo CPU group
//!   between the reference's worker processes.
//! - [`NcclComm`] and [`PyNccl`] call NCCL 2.31.2 of the image the way
//!   `vllm/distributed/device_communicators/pynccl.py` does.
//! - [`CustomAllReduce`] is `custom_all_reduce.py` on the image's
//!   `_C_custom_ar` operators, with the same CUDA IPC handles, kernels,
//!   buffer sizes and reduction order. Inside a CUDA graph it reads its
//!   inputs as [`GraphInputs`] says.
//! - [`TpCommunicator`] is the all-reduce and all-gather dispatch of
//!   `cuda_communicator.py` for these two backends and, in mode `fast`,
//!   FlashInfer's all-reduce over PCIe IPC ([`crate::pcie_ipc`]).
//! - [`GroupCommunicator`] is `CudaCommunicator` of a group other than `tp`,
//!   such as the DCP groups of [`dcp_group_ranks`]: the reference gives such
//!   groups PyNccl only (`cuda_communicator.py:57-63`).
//!
//! The `_C_custom_ar` operators come from `vllm/_C_stable_libtorch.abi3.so`.
//! Load it first with [`crate::library::load_reference_libraries`].

pub use crate::group::{log_line, run_ranks, test_args, ProcessGroup};

use std::any::Any;
use std::cell::{Cell, OnceCell, RefCell};
use std::fmt;
use std::ptr::{self, NonNull};
use std::rc::Rc;
use std::sync::OnceLock;
use std::thread;

use crate::error::{check, Error, Result};
use crate::graph::GraphPool;
use crate::op::{Arg, Operator, Value};
use crate::pcie_ipc::PcieIpcAllReduce;
use crate::stream::Stream;
use crate::tensor::{DType, Device, Tensor};
use crate::w4a8::PeerExchange;
use crate::{cuda, ffi};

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
/// `Send` but not `Sync`: a communicator may move to another thread, but NCCL
/// calls on one communicator must not run on several threads at once.
pub struct NcclComm {
    ptr: NonNull<ffi::VsNcclComm>,
    device: i32,
    rank: usize,
    world_size: usize,
}

impl NcclComm {
    /// `ncclCommInitRank` on `device`. Blocks until all `world_size` ranks
    /// have joined with the same `id`.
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

    /// `ncclCommAbort`: ends this rank's operations that still run on its
    /// device and releases the communicator without waiting for the other
    /// ranks. For a rank that failed: dropping the communicator waits for
    /// them, while they may wait for this rank in a collective. Later
    /// collectives on it are errors.
    pub fn abort(&self) {
        // SAFETY: ptr was returned by vs_nccl_comm_init_rank and is live until
        // drop. NcclComm is not Sync, so no other call uses it now. The shim
        // ignores a second abort.
        unsafe { ffi::vs_nccl_comm_abort(self.ptr.as_ptr()) }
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

    /// `ncclReduceScatter` of `input` into `output` on `stream`: rank `r`
    /// receives the reduction of the `r`-th of `world_size` equal parts of
    /// `input`.
    pub fn reduce_scatter(
        &self,
        input: &Tensor,
        output: &Tensor,
        op: ReduceOp,
        stream: Stream,
    ) -> Result<()> {
        // SAFETY: all handles are live for the duration of the call; the shim
        // checks devices, contiguity, dtypes and sizes before calling NCCL.
        check(unsafe {
            ffi::vs_nccl_reduce_scatter(
                self.ptr.as_ptr(),
                input.as_ptr(),
                output.as_ptr(),
                op as i32,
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
    /// `ncclCommDestroy`, which waits for the other ranks; a rank that
    /// unwinds from a panic aborts instead (see [`NcclComm::abort`]).
    fn drop(&mut self) {
        if thread::panicking() {
            self.abort();
        }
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
    /// `PyNcclCommunicator(group, device)` for the whole group. Rank 0
    /// creates the unique id and the group broadcasts it. Every rank then
    /// joins with `ncclCommInitRank` and runs the one-element warm-up
    /// all-reduce of `_init_comm`.
    pub fn new(group: &ProcessGroup, device: i32) -> Result<Self> {
        let members: Vec<usize> = (0..group.world_size()).collect();
        Self::new_in(group, &members, device)
    }

    /// `PyNcclCommunicator` of the group `members` (global ranks in
    /// ascending order, this process among them) inside `world`. Every rank
    /// of `world` must call this at the same point, each with the group that
    /// holds it: the first member of each group creates its unique id, and
    /// the ids travel over `world` (the reference broadcasts each id within
    /// its own group; the ids that arrive are the same).
    pub fn new_in(world: &ProcessGroup, members: &[usize], device: i32) -> Result<Self> {
        let rank = world.rank();
        let rank_in_group = members
            .iter()
            .position(|&m| m == rank)
            .ok_or_else(|| Error::new(format!("rank {rank} is not in the group {members:?}")))?;
        if !members.windows(2).all(|w| w[0] < w[1]) {
            return Err(Error::new(format!(
                "group members {members:?} are not in ascending order"
            )));
        }
        let id = if rank_in_group == 0 {
            NcclUniqueId::new()?.0.to_vec()
        } else {
            Vec::new()
        };
        let mut ids = world.all_gather(&id)?;
        let id = NcclUniqueId::from_bytes(&ids.swap_remove(members[0]))?;
        let comm = NcclComm::init_rank(device, members.len(), &id, rank_in_group)?;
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

    /// `PyNcclCommunicator.reduce_scatter(output_tensor, input_tensor)`
    /// (sum) on the current stream.
    pub fn reduce_scatter(&self, output: &Tensor, input: &Tensor) -> Result<()> {
        let stream = Stream::current(self.comm.device)?;
        self.comm
            .reduce_scatter(input, output, ReduceOp::Sum, stream)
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
    open_mem_handle: Operator,
    free: Operator,
    init: Operator,
    register_buffer: Operator,
    all_reduce: Operator,
    all_gather: Operator,
    reduce_scatter: Operator,
    graph_buffer_ipc_meta: Operator,
    register_graph_buffers: Operator,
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
        open_mem_handle: find("open_mem_handle")?,
        free: find("free_shared_buffer")?,
        init: find("init_custom_ar")?,
        register_buffer: find("register_buffer")?,
        all_reduce: find("all_reduce")?,
        all_gather: find("custom_all_gather")?,
        reduce_scatter: find("custom_reduce_scatter")?,
        graph_buffer_ipc_meta: find("get_graph_buffer_ipc_meta")?,
        register_graph_buffers: find("register_graph_buffers")?,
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

pub(crate) fn single_tensor(name: &str, values: Vec<Value>) -> Result<Tensor> {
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

/// `create_shared_buffer`: every rank allocates `size` zeroed bytes on its
/// device with a CUDA IPC handle (`allocate_shared_buffer_and_handle`).
/// The ranks gather the handles (`dist.all_gather_object`), and each rank
/// opens the others' (`open_mem_handle`). Returns the pointers in rank
/// order: the rank's own and the mapped ones of its peers.
pub(crate) fn create_shared_buffer(group: &ProcessGroup, size: i64) -> Result<Vec<u64>> {
    let ops = custom_ar_ops()?;
    let mut values = ops.allocate.call(&[Arg::Int(size)])?.into_iter();
    let (ptr, handle) = match (values.next(), values.next(), values.next()) {
        (Some(Value::Int(ptr)), Some(Value::Tensor(handle)), None) => (ptr, handle),
        other => {
            return Err(Error::new(format!(
                "allocate_shared_buffer_and_handle returned {other:?}, \
                 expected a pointer and a handle"
            )))
        }
    };
    let ptr = u64::try_from(ptr)
        .map_err(|_| Error::new("allocate_shared_buffer_and_handle returned a negative pointer"))?;
    // A uint8 CPU tensor of sizeof(cudaIpcMemHandle_t) bytes.
    let handles = group.all_gather(&handle.to_vec::<u8>()?)?;
    handles
        .iter()
        .enumerate()
        .map(|(r, handle)| {
            if r == group.rank() {
                return Ok(ptr);
            }
            let len =
                i64::try_from(handle.len()).map_err(|_| Error::new("IPC handle too large"))?;
            let handle = Tensor::from_bytes(handle, &[len], DType::U8, Device::Cpu)?;
            let mapped = single_int(
                "open_mem_handle",
                ops.open_mem_handle.call(&[Arg::Tensor(&handle)])?,
            )?;
            u64::try_from(mapped)
                .map_err(|_| Error::new("open_mem_handle returned a negative pointer"))
        })
        .collect()
}

/// `free_shared_buffer`: frees this rank's buffer of [`create_shared_buffer`].
pub(crate) fn free_shared_buffer(ptr: u64) -> Result<()> {
    let ptr = i64::try_from(ptr).map_err(|_| Error::new("device pointer does not fit int"))?;
    custom_ar_ops()?.free.call(&[Arg::Int(ptr)])?;
    Ok(())
}

/// How a custom all-reduce that is captured into a graph reads its input.
/// Both give the same sums; the graph's other work does not change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphInputs {
    /// The peers read the input where it lies, as in the reference
    /// (`register_graph_buffers=True`). After the capture the ranks exchange
    /// CUDA IPC handles of the inputs, which must therefore not lie in
    /// expandable segments: capture inside
    /// [`cuda::without_expandable_segments`].
    Registered,
    /// The graph copies the input into the rank's pre-registered buffer
    /// first, as every all-reduce outside a graph does. The reference does
    /// this for memory that CUDA IPC cannot share
    /// (`register_graph_buffers=False`).
    Copied,
}

/// `CustomAllreduce` of the reference for one rank. The input is copied into
/// the rank's pre-registered buffer, then the `_C_custom_ar` kernel reduces
/// across the ranks. In a graph the copy can be left out ([`GraphInputs`]).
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
    /// Set inside [`CustomAllReduce::graph_capture`] (`_IS_CAPTURING` and
    /// `_capture_registered`).
    capturing: Cell<Option<GraphInputs>>,
    /// The addresses that captured kernels read from and whose handles the
    /// ranks still have to exchange, as the C++ object lists them.
    unregistered: RefCell<Vec<u64>>,
    ops: &'static CustomArOps,
}

impl CustomAllReduce {
    /// `CustomAllreduce(group, device)` for this process's rank, whose CUDA
    /// device is `devices[rank]` (the current device). Returns `None` where
    /// the reference leaves the communicator disabled: a single rank, an
    /// unsupported world size, more than two GPUs without NVLink between all
    /// of them, or GPUs without peer access.
    ///
    /// All ranks run on this host, so the condition "on the same node" holds.
    /// `_init_mnnvl_buffer` registers buffers only when symmetric memory has a
    /// multicast pointer, which needs NVLS hardware that SM 7.5 lacks, so
    /// nothing of it is ported.
    pub fn new(group: &ProcessGroup, devices: &[i32]) -> Result<Option<Self>> {
        let world_size = group.world_size();
        let rank = group.rank();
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
            .all_gather_u64(physical)?
            .into_iter()
            .map(|id| i32::try_from(id).map_err(|_| Error::new("physical device id out of range")))
            .collect::<Result<Vec<i32>>>()?;
        let fully_connected = fully_connected(&physical_ids)?;
        if world_size > 2 && !fully_connected {
            return Ok(None);
        }
        // _can_p2p(rank, world_size). The peer mappings themselves come from
        // cudaIpcOpenMemHandle(cudaIpcMemLazyEnablePeerAccess) in
        // open_mem_handle.
        let mut p2p = true;
        for &peer in devices.iter().filter(|&&d| d != device) {
            p2p &= can_access_peer(device, peer)?;
        }
        // Every rank must take the same decision before the collectives below.
        let p2p_all = group.all_gather(&[u8::from(p2p)])?;
        if p2p_all.iter().any(|v| v.as_slice() != [1]) {
            return Ok(None);
        }

        let meta_size = single_int("meta_size", ops.meta_size.call(&[])?)?;
        let meta_ptrs = create_shared_buffer(group, meta_size + CUSTOM_AR_MAX_SIZE)?;
        let legacy_buffer_size = CUSTOM_AR_MAX_SIZE
            .max(CUSTOM_AG_MAX_SIZE)
            .max(CUSTOM_RS_MAX_SIZE);
        let buffer_ptrs = create_shared_buffer(group, legacy_buffer_size)?;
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
            capturing: Cell::new(None),
            unregistered: RefCell::new(Vec::new()),
            ops,
        };
        ops.register_buffer.call(&[
            Arg::Int(fa),
            Arg::IntList(&pointer_list(&this.buffer_ptrs)?),
        ])?;
        Ok(Some(this))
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

    /// `CustomAllreduce.custom_all_reduce(inp)` for inputs that pass
    /// [`CustomAllReduce::should_custom_ar`]: one chunk, staged through this
    /// rank's pre-registered buffer unless it is captured with
    /// [`GraphInputs::Registered`]. Returns a new tensor (`torch.empty_like`).
    /// Runs on the current stream.
    ///
    /// The reference skips the all-reduce in the warm-up before a capture and
    /// returns uninitialized memory; this one always reduces.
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
        let buffer = self.buffer_ptrs[self.rank];
        // Work of the warm-up before a capture is not recorded itself.
        let recorded = match self.capturing.get() {
            Some(inputs) if Stream::current(self.device)?.is_capturing()? => Some(inputs),
            _ => None,
        };
        let registered = recorded == Some(GraphInputs::Registered);
        let source = if registered {
            input.data_ptr()?
        } else {
            buffer
        };
        // The operator that exchanges the handles would end the process.
        if registered && !cuda::ipc_shareable(self.device, source)? {
            return Err(Error::new(
                "CUDA IPC cannot share the input of a captured all-reduce: it lies in an \
                 expandable segment (capture without them, or copy the inputs)",
            ));
        }
        // `ops.all_reduce(ptr, inp, out, 0, 0)` for a registered input.
        let (reg_buffer, reg_buffer_size) = if registered {
            (0, 0)
        } else {
            let buffer =
                i64::try_from(buffer).map_err(|_| Error::new("device pointer does not fit int"))?;
            (buffer, CUSTOM_AR_MAX_SIZE)
        };
        self.ops.all_reduce.call(&[
            Arg::Int(self.fa),
            Arg::Tensor(input),
            Arg::Tensor(&output),
            Arg::Int(reg_buffer),
            Arg::Int(reg_buffer_size),
        ])?;
        if recorded.is_some() {
            self.unregistered.borrow_mut().push(source);
        }
        Ok(output)
    }

    /// The size of `input` in bytes if the all-gather and reduce-scatter
    /// kernels take its dtype and place in memory.
    fn shard_bytes(&self, input: &Tensor) -> Result<Option<i64>> {
        let dtype = input.dtype()?;
        // World size 16 needs MNNVL. BF16, which the models do not use, goes
        // to NCCL: the image lacks its reduce-scatter kernel for SM 7.5.
        if self.world_size == 16
            || !self.fully_connected
            || !matches!(dtype, DType::F32 | DType::F16)
            || !input.is_weak_contiguous()?
        {
            return Ok(None);
        }
        Ok(Some(input.numel()? * size_of_dtype(dtype)?).filter(|&bytes| bytes > 0))
    }

    /// `CustomAllreduce.custom_all_gather(inp)`: the ranks' `inp` stacked
    /// along dimension 0 in a new tensor, or `None` for an input the
    /// reference leaves to NCCL (`should_custom_all_gather`). Runs on the
    /// current stream.
    pub fn all_gather(&self, input: &Tensor) -> Result<Option<Tensor>> {
        let Some(bytes) = self.shard_bytes(input)? else {
            return Ok(None);
        };
        if bytes > CUSTOM_AG_MAX_SIZE || bytes % 16 != 0 {
            return Ok(None);
        }
        let mut sizes = input.sizes()?;
        sizes[0] *= i64::try_from(self.world_size).map_err(|_| Error::new("world size"))?;
        self.staged(&self.ops.all_gather, input, &sizes, CUSTOM_AG_MAX_SIZE)
            .map(Some)
    }

    /// `CustomAllreduce.custom_reduce_scatter(inp)`: this rank's share of the
    /// rows of the sum over the ranks in a new tensor, or `None` for an input
    /// the reference leaves to NCCL (`_select_reduce_scatter_backend`). Runs
    /// on the current stream.
    pub fn reduce_scatter(&self, input: &Tensor) -> Result<Option<Tensor>> {
        let world = i64::try_from(self.world_size).map_err(|_| Error::new("world size"))?;
        let mut sizes = input.sizes()?;
        let Some(bytes) = self.shard_bytes(input)? else {
            return Ok(None);
        };
        if sizes[0] % world != 0 || (bytes / world) % 16 != 0 || bytes > CUSTOM_RS_MAX_SIZE {
            return Ok(None);
        }
        sizes[0] /= world;
        self.staged(&self.ops.reduce_scatter, input, &sizes, CUSTOM_RS_MAX_SIZE)
            .map(Some)
    }

    /// `op(ptr, inp, out, buffer_ptrs[rank], max_size)` into a new tensor of
    /// `sizes`: the kernel reads the input from this rank's pre-registered
    /// buffer. Only a prefill gathers and scatters, and no graph runs one.
    fn staged(&self, op: &Operator, input: &Tensor, sizes: &[i64], max: i64) -> Result<Tensor> {
        if Stream::current(self.device)?.is_capturing()? {
            return Err(Error::new(
                "an all-gather or reduce-scatter cannot be captured into a graph",
            ));
        }
        let output = Tensor::empty(sizes, input.dtype()?, input.device()?)?;
        let buffer = i64::try_from(self.buffer_ptrs[self.rank])
            .map_err(|_| Error::new("device pointer does not fit int"))?;
        op.call(&[
            Arg::Int(self.fa),
            Arg::Tensor(input),
            Arg::Tensor(&output),
            Arg::Int(buffer),
            Arg::Int(max),
        ])?;
        Ok(output)
    }

    /// `with CustomAllreduce.capture():` around `work`. Afterwards the ranks
    /// of `group` exchange the handles of the memory the captured all-reduces
    /// read from; the graphs may be replayed only then.
    fn graph_capture<T>(
        &self,
        group: &ProcessGroup,
        inputs: GraphInputs,
        work: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        if self.capturing.get().is_some() {
            return Err(Error::new("nested graph captures of one communicator"));
        }
        // What a failed capture leaves in the C++ object is registered with
        // the next one. The rank's own buffer stays valid, a graph's memory
        // is gone by then.
        let buffer = self.buffer_ptrs[self.rank];
        if self.unregistered.borrow().iter().any(|&a| a != buffer) {
            return Err(Error::new(
                "an earlier capture with registered all-reduce inputs failed; \
                 this communicator cannot capture any more",
            ));
        }
        self.capturing.set(Some(inputs));
        let result = work();
        self.capturing.set(None);
        let value = result?;
        self.register_graph_buffers(group)?;
        Ok(value)
    }

    /// `CustomAllreduce.register_graph_buffers()`: the ranks exchange the
    /// handles, map each other's memory and write the peers' pointers where
    /// the captured kernels read them. A captured all-reduce that copies its
    /// input needs this as well: its kernel finds the ranks' pre-registered
    /// buffers the same way.
    fn register_graph_buffers(&self, group: &ProcessGroup) -> Result<()> {
        let addresses = self.unregistered.borrow().clone();
        // The operator reads past a peer's list that is shorter than its own.
        let counts = group.all_gather_u64(addresses.len() as u64)?;
        if counts.iter().any(|&count| count != addresses.len() as u64) {
            return Err(Error::new(format!(
                "the ranks captured different numbers of all-reduces: {counts:?}"
            )));
        }
        if addresses.is_empty() {
            return Ok(());
        }
        let mut meta = self
            .ops
            .graph_buffer_ipc_meta
            .call(&[Arg::Int(self.fa)])?
            .into_iter();
        let (handles, offsets) = match (meta.next(), meta.next(), meta.next()) {
            (Some(Value::IntList(handles)), Some(Value::IntList(offsets)), None)
                if offsets.len() == addresses.len() =>
            {
                (handles, offsets)
            }
            other => {
                return Err(Error::new(format!(
                    "get_graph_buffer_ipc_meta returned {other:?} for {} inputs",
                    addresses.len()
                )))
            }
        };
        let handles = all_gather_ints(group, &handles)?;
        let offsets = all_gather_ints(group, &offsets)?;
        self.ops.register_graph_buffers.call(&[
            Arg::Int(self.fa),
            Arg::IntListList(&handles),
            Arg::IntListList(&offsets),
        ])?;
        self.unregistered.borrow_mut().clear();
        Ok(())
    }
}

/// `dist.broadcast_object_list` from every rank in turn, of one list of ints
/// per rank: the lists of all ranks in rank order.
fn all_gather_ints(group: &ProcessGroup, values: &[i64]) -> Result<Vec<Vec<i64>>> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    group
        .all_gather(&bytes)?
        .iter()
        .map(|bytes| {
            let mut values = Vec::with_capacity(bytes.len() / 8);
            let mut rest = bytes.as_slice();
            while let Some((value, tail)) = rest.split_first_chunk::<8>() {
                values.push(i64::from_le_bytes(*value));
                rest = tail;
            }
            if rest.is_empty() {
                Ok(values)
            } else {
                Err(Error::new("a rank sent a broken list of integers"))
            }
        })
        .collect()
}

impl Drop for CustomAllReduce {
    /// `CustomAllreduce.close()`: dispose of the C++ object, then free this
    /// rank's two shared buffers. Errors cannot be reported from drop.
    fn drop(&mut self) {
        let _ = self.ops.dispose.call(&[Arg::Int(self.fa)]);
        for ptr in [self.meta_ptrs[self.rank], self.buffer_ptrs[self.rank]] {
            let _ = free_shared_buffer(ptr);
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
/// backends the reference uses on this hardware: PyNccl, the custom
/// all-reduce and, once set up, FlashInfer's all-reduce over PCIe IPC.
#[derive(Debug)]
pub struct TpCommunicator {
    rank: usize,
    world_size: usize,
    device: i32,
    // Shared with the pools of the graphs that use them.
    pynccl: Option<Rc<PyNccl>>,
    custom_ar: Option<Rc<CustomAllReduce>>,
    pcie_ipc: OnceCell<Rc<PcieIpcAllReduce>>,
    /// For Muse Glimmer's INT4 products.
    exchange: OnceCell<PeerExchange>,
    /// Host collectives instead of NCCL and the custom all-reduce, in a
    /// test build only ([`TpCommunicator::new_simulated`]).
    #[cfg(feature = "sim-tp")]
    simulated: Option<crate::sim_tp::HostCollectives>,
}

impl TpCommunicator {
    /// Builds the communicator of this process's rank in the order of
    /// `CudaCommunicator.__init__`: PyNccl, then the custom all-reduce.
    /// `devices[r]` is the CUDA device of rank `r`; `devices[rank]` must be
    /// the current device.
    pub fn new(group: &ProcessGroup, devices: &[i32]) -> Result<Self> {
        let world_size = group.world_size();
        let rank = group.rank();
        if devices.len() != world_size {
            return Err(Error::new(format!(
                "rank {rank} with {} devices for a group of {world_size}",
                devices.len()
            )));
        }
        let device = devices[rank];
        crate::cuda::require_current_device(device, &format!("TP rank {rank}"))?;
        let pynccl = if world_size > 1 {
            Some(Rc::new(PyNccl::new(group, device)?))
        } else {
            None
        };
        let custom_ar = CustomAllReduce::new(group, devices)?.map(Rc::new);
        Ok(Self {
            rank,
            world_size,
            device,
            pynccl,
            custom_ar,
            pcie_ipc: OnceCell::new(),
            exchange: OnceCell::new(),
            #[cfg(feature = "sim-tp")]
            simulated: None,
        })
    }

    /// A TP communicator for tests that runs several ranks on one GPU
    /// (simulated TP4 on two GPUs, Phase 4 decision 3): no NCCL and no custom
    /// all-reduce, the collectives go through the host
    /// (`sim_tp::HostCollectives`). `devices[r]` is the CUDA device of rank
    /// `r` and may repeat; `devices[rank]` must be the current device. The
    /// all-gather gives the bytes NCCL gives; the all-reduce sums in rank
    /// order, which for more than two ranks differs from NCCL in the last
    /// bits.
    #[cfg(feature = "sim-tp")]
    pub fn new_simulated(group: &ProcessGroup, devices: &[i32]) -> Result<Self> {
        let world_size = group.world_size();
        let rank = group.rank();
        if devices.len() != world_size {
            return Err(Error::new(format!(
                "rank {rank} with {} devices for a group of {world_size}",
                devices.len()
            )));
        }
        let device = devices[rank];
        crate::cuda::require_current_device(device, &format!("simulated TP rank {rank}"))?;
        Ok(Self {
            rank,
            world_size,
            device,
            pynccl: None,
            custom_ar: None,
            pcie_ipc: OnceCell::new(),
            exchange: OnceCell::new(),
            simulated: Some(crate::sim_tp::HostCollectives::new(group, device)?),
        })
    }

    /// Gives the communicator up after this rank failed; see
    /// [`NcclComm::abort`].
    pub fn abort(&self) {
        if let Some(pynccl) = &self.pynccl {
            pynccl.comm.abort();
        }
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

    /// `warmup_flashinfer_pcie_ipc_allreduce`: sets up the all-reduce over
    /// PCIe IPC as the first backend, for FP16 tensors of `hidden` columns and
    /// up to the largest of `rows`, the numbers of rows of the CUDA graphs.
    /// The ranks measure how to launch it best for each of them. All ranks of
    /// `group` call this together, once, before they capture graphs.
    pub fn set_up_pcie_ipc(&self, group: &ProcessGroup, hidden: i64, rows: &[i64]) -> Result<()> {
        if self.pcie_ipc.get().is_some() {
            return Err(Error::new("the all-reduce over PCIe IPC is set up already"));
        }
        if self.pynccl.is_none() {
            return Err(Error::new(
                "the all-reduce over PCIe IPC needs ranks on GPUs of their own",
            ));
        }
        let backend = PcieIpcAllReduce::new(group, self.device, hidden, rows)?;
        self.pcie_ipc
            .set(Rc::new(backend))
            .map_err(|_| Error::new("the all-reduce over PCIe IPC is set up already"))
    }

    /// The all-reduce over PCIe IPC after [`TpCommunicator::set_up_pcie_ipc`].
    pub fn pcie_ipc_all_reduce(&self) -> Option<&PcieIpcAllReduce> {
        self.pcie_ipc.get().map(Rc::as_ref)
    }

    /// `get_peer_comm`: sets up the exchange of INT4 products of `outputs`
    /// columns. All ranks of `group`, whose devices are `devices`, call this
    /// together, once.
    pub fn set_up_exchange(
        &self,
        group: &ProcessGroup,
        devices: &[i32],
        outputs: i64,
    ) -> Result<()> {
        let twice = || Error::new("the exchange of products is set up already");
        if self.exchange.get().is_some() {
            return Err(twice());
        }
        let exchange = PeerExchange::new(group, devices, outputs)?;
        self.exchange.set(exchange).map_err(|_| twice())
    }

    /// The exchange after [`TpCommunicator::set_up_exchange`].
    pub fn exchange(&self) -> Option<&PeerExchange> {
        self.exchange.get()
    }

    /// The all-reduce backends in dispatch order, named as the reference logs
    /// them (`Using [...] all-reduce backends`).
    pub fn all_reduce_backends(&self) -> Vec<&'static str> {
        let mut names = Vec::new();
        #[cfg(feature = "sim-tp")]
        if self.simulated.is_some() {
            names.push("SIMULATED");
        }
        if self.pcie_ipc.get().is_some() {
            names.push("FLASHINFER_PCIE_IPC");
        }
        if self.custom_ar.is_some() {
            names.push("CUSTOM");
        }
        if self.pynccl.is_some() {
            names.push("PYNCCL");
        }
        names
    }

    pub fn custom_all_reduce(&self) -> Option<&CustomAllReduce> {
        self.custom_ar.as_deref()
    }

    /// `graph_capture` of `parallel_state.py` for the TP group: every graph
    /// that holds a collective of this communicator is captured into `pool`
    /// inside `work`, and none of them is replayed before this returns. All
    /// ranks call it at the same point and capture the same graphs in it. A
    /// rank whose `work` fails leaves the others waiting for its handles, like
    /// any rank that fails between collectives.
    ///
    /// The pool keeps the communicator's NCCL and all-reduce state until its
    /// graphs are gone: NCCL would wait for them forever before it destroys a
    /// communicator they use.
    pub fn graph_capture<T>(
        &self,
        group: &ProcessGroup,
        inputs: GraphInputs,
        pool: &GraphPool,
        work: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        if let Some(pynccl) = &self.pynccl {
            pool.keep(Rc::clone(pynccl) as Rc<dyn Any>);
        }
        let work = || match &self.custom_ar {
            Some(ca) => {
                pool.keep(Rc::clone(ca) as Rc<dyn Any>);
                ca.graph_capture(group, inputs, work)
            }
            None => work(),
        };
        match self.pcie_ipc.get() {
            Some(pcie) => {
                pool.keep(Rc::clone(pcie) as Rc<dyn Any>);
                pcie.capture(work)
            }
            None => work(),
        }
    }

    /// `tensor_model_parallel_all_reduce`: the input itself for one rank,
    /// else the first of the backends that takes the input: PCIe IPC, the
    /// custom all-reduce, NCCL. Returns a new tensor; runs on the current
    /// stream.
    pub fn all_reduce(&self, input: &Tensor) -> Result<Tensor> {
        if self.world_size == 1 {
            return input.shallow_clone();
        }
        #[cfg(feature = "sim-tp")]
        if let Some(sim) = &self.simulated {
            return sim.all_reduce(input);
        }
        if let Some(pcie) = self.pcie_ipc.get() {
            if pcie.takes(input)? {
                return pcie.all_reduce(input);
            }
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
        #[cfg(feature = "sim-tp")]
        if let Some(sim) = &self.simulated {
            return all_gather_along(input, self.world_size, dim, |input, output_size| {
                sim.gather_dim0(input, output_size)
            });
        }
        nccl_all_gather(self.pynccl()?, self.world_size, input, dim)
    }

    /// `sp_all_gather(x)` (`models/common/ops/sequence_parallel.py`): the
    /// ranks' rows stacked in rank order, by the custom kernel if it takes
    /// the input, else by NCCL.
    pub fn sp_all_gather(&self, input: &Tensor) -> Result<Tensor> {
        if self.world_size == 1 {
            return input.shallow_clone();
        }
        if let Some(ca) = &self.custom_ar {
            if let Some(output) = ca.all_gather(&aten()?.contiguous(input)?)? {
                return Ok(output);
            }
        }
        self.all_gather(input, 0)
    }

    /// `sp_reduce_scatter(x)` for rows that divide over the ranks: this
    /// rank's share of the rows of the sum over the ranks, by the custom
    /// kernel if it takes the input, else by NCCL.
    pub fn sp_reduce_scatter(&self, input: &Tensor) -> Result<Tensor> {
        if self.world_size == 1 {
            return input.shallow_clone();
        }
        #[cfg(feature = "sim-tp")]
        if let Some(sim) = &self.simulated {
            return sim.reduce_scatter_dim0(input);
        }
        if let Some(ca) = &self.custom_ar {
            if let Some(output) = ca.reduce_scatter(&aten()?.contiguous(input)?)? {
                return Ok(output);
            }
        }
        nccl_reduce_scatter(self.pynccl()?, self.world_size, input, 0)
    }

    fn pynccl(&self) -> Result<&PyNccl> {
        self.pynccl
            .as_deref()
            .ok_or_else(|| Error::new("no NCCL communicator for this group"))
    }
}

/// `dim` of a tensor of `ndim` dimensions as a non-negative index, after the
/// reference's check `-input_.dim() <= dim < input_.dim()`.
fn checked_dim(dim: i64, input_size: &[i64]) -> Result<usize> {
    let ndim = i64::try_from(input_size.len()).map_err(|_| Error::new("too many dimensions"))?;
    if !(-ndim..ndim).contains(&dim) {
        return Err(Error::new(format!(
            "Invalid dim ({dim}) for input tensor with shape {input_size:?}"
        )));
    }
    let dim = if dim < 0 { dim + ndim } else { dim };
    usize::try_from(dim).map_err(|_| Error::new("negative dim"))
}

/// `CudaCommunicator.all_gather(input_, dim)` on the PyNccl path: NCCL
/// all-gather along dimension 0 into `torch.empty`, then `reshape`,
/// `movedim(0, dim)` and `reshape`.
fn nccl_all_gather(pynccl: &PyNccl, world_size: usize, input: &Tensor, dim: i64) -> Result<Tensor> {
    all_gather_along(input, world_size, dim, |input, output_size| {
        let output = Tensor::empty(output_size, input.dtype()?, input.device()?)?;
        pynccl.all_gather(&output, input)?;
        Ok(output)
    })
}

/// The all-gather of `CudaCommunicator` around `gather_dim0`, which stacks
/// every rank's contiguous input along dimension 0 into a new tensor of the
/// given size: then `reshape`, `movedim(0, dim)` and `reshape`.
fn all_gather_along(
    input: &Tensor,
    world_size: usize,
    dim: i64,
    gather_dim0: impl FnOnce(&Tensor, &[i64]) -> Result<Tensor>,
) -> Result<Tensor> {
    let input_size = input.sizes()?;
    let d = checked_dim(dim, &input_size)?;
    let ws = i64::try_from(world_size).map_err(|_| Error::new("world size too large"))?;
    let first = *input_size
        .first()
        .ok_or_else(|| Error::new("all_gather of a 0-dimensional tensor"))?;

    let mut output_size = input_size.clone();
    output_size[0] = first * ws;
    let aten = aten()?;
    let output = gather_dim0(&aten.contiguous(input)?, &output_size)?;

    let mut stacked = vec![ws];
    stacked.extend_from_slice(&input_size);
    let output = aten.reshape(&output, &stacked)?;
    let dim = i64::try_from(d).map_err(|_| Error::new("dim does not fit i64"))?;
    let output = aten.movedim(&output, 0, dim)?;
    let mut final_size = input_size;
    final_size[d] *= ws;
    aten.reshape(&output, &final_size)
}

/// `CudaCommunicator.reduce_scatter(input_, dim)` on the PyNccl path:
/// `input_.movedim(0, dim).contiguous()`, NCCL sum-scatter along dimension 0
/// into `torch.empty`, then `movedim(0, dim).contiguous()`. Like the
/// reference, the same `movedim(0, dim)` is applied on the way back, which
/// undoes the first one for `dim` 0 and 1.
fn nccl_reduce_scatter(
    pynccl: &PyNccl,
    world_size: usize,
    input: &Tensor,
    dim: i64,
) -> Result<Tensor> {
    let input_size = input.sizes()?;
    let d = i64::try_from(checked_dim(dim, &input_size)?)
        .map_err(|_| Error::new("dim does not fit i64"))?;
    let aten = aten()?;
    let input = aten.contiguous(&aten.movedim(input, 0, d)?)?;
    let moved = input.sizes()?;
    let ws = i64::try_from(world_size).map_err(|_| Error::new("world size too large"))?;
    if moved[0] % ws != 0 {
        return Err(Error::new(format!(
            "reduce_scatter: dimension {dim} of {input_size:?} does not split over {world_size} ranks"
        )));
    }
    let mut output_size = moved.clone();
    output_size[0] = moved[0] / ws;
    let output = Tensor::empty(&output_size, input.dtype()?, input.device()?)?;
    pynccl.reduce_scatter(&output, &input)?;
    aten.contiguous(&aten.movedim(&output, 0, d)?)
}

// --- Group layout ------------------------------------------------------------

/// The DCP groups of `initialize_model_parallel` (`parallel_state.py:2254-2273`)
/// for a world of one TP group of `world_size` ranks (no DP, PP or PCP), with
/// decode context parallelism `dcp_size`: the ranks are transposed so that
/// DCP spans PCP first, then TP, and cut into rows of `dcp_size`. With PCP 1
/// the transpose changes no order, so the groups are consecutive runs:
/// TP4 with DCP2 gives `[[0, 1], [2, 3]]`. DCP 1 gives one group per rank.
pub fn dcp_group_ranks(world_size: usize, dcp_size: usize) -> Result<Vec<Vec<usize>>> {
    if world_size == 0 || dcp_size == 0 || world_size % dcp_size != 0 {
        return Err(Error::new(format!(
            "DCP size {dcp_size} does not divide a TP group of {world_size}"
        )));
    }
    Ok((0..world_size)
        .collect::<Vec<_>>()
        .chunks(dcp_size)
        .map(<[usize]>::to_vec)
        .collect())
}

/// Device communicator of one rank in a group other than `tp`, as
/// `CudaCommunicator` builds it for such groups: PyNccl only, no custom
/// all-reduce (`cuda_communicator.py:57-63`). The DCP group uses it for the
/// all-gathers and the reduce-scatter of `cp_lse_ag_out_rs`.
#[derive(Debug)]
pub struct GroupCommunicator {
    name: String,
    ranks: Vec<usize>,
    rank_in_group: usize,
    device: i32,
    pynccl: Option<PyNccl>,
}

impl GroupCommunicator {
    /// `init_model_parallel_group(group_ranks, ..., group_name=name)` for
    /// this process's rank of `world`. Every rank of `world` calls it at the
    /// same point with the same `group_ranks`, a partition of the world's
    /// ranks with each group in ascending order; this rank joins the group
    /// that holds it. `devices[r]` is the CUDA device of global rank `r`;
    /// `devices[rank]` must be the current device. NCCL refuses a group with
    /// two ranks on one device.
    pub fn new(
        world: &ProcessGroup,
        devices: &[i32],
        group_ranks: &[Vec<usize>],
        name: &str,
    ) -> Result<Self> {
        if name.split(':').next() == Some("tp") {
            return Err(Error::new(
                "the tp group has the custom all-reduce as well: use TpCommunicator",
            ));
        }
        let world_size = world.world_size();
        let rank = world.rank();
        if devices.len() != world_size {
            return Err(Error::new(format!(
                "{} devices for a world of {world_size}",
                devices.len()
            )));
        }
        let mut seen = vec![false; world_size];
        for &r in group_ranks.iter().flatten() {
            if r >= world_size || std::mem::replace(&mut seen[r], true) {
                return Err(Error::new(format!(
                    "{name} groups {group_ranks:?} are not a partition of {world_size} ranks"
                )));
            }
        }
        if seen.iter().any(|&s| !s) {
            return Err(Error::new(format!(
                "{name} groups {group_ranks:?} leave ranks of {world_size} out"
            )));
        }
        // The reference's groups are rows of one reshape, all of one size.
        if group_ranks.iter().any(|g| g.len() != group_ranks[0].len()) {
            return Err(Error::new(format!(
                "{name} groups {group_ranks:?} differ in size"
            )));
        }
        let ranks = group_ranks
            .iter()
            .find(|g| g.contains(&rank))
            .cloned()
            .ok_or_else(|| Error::new(format!("rank {rank} is in no {name} group")))?;
        let rank_in_group = ranks
            .iter()
            .position(|&r| r == rank)
            .ok_or_else(|| Error::new(format!("rank {rank} is not in {ranks:?}")))?;
        let device = devices[rank];
        crate::cuda::require_current_device(device, &format!("{name} rank {rank}"))?;
        // `CudaCommunicator`: PyNccl only for a group of more than one rank.
        // All groups have one size, so every rank of the world takes the same
        // branch and joins the id exchange of PyNccl::new_in.
        let pynccl = if ranks.len() > 1 {
            Some(PyNccl::new_in(world, &ranks, device)?)
        } else {
            None
        };
        Ok(Self {
            name: name.to_owned(),
            ranks,
            rank_in_group,
            device,
            pynccl,
        })
    }

    /// Gives the communicator up after this rank failed; see
    /// [`NcclComm::abort`].
    pub fn abort(&self) {
        if let Some(pynccl) = &self.pynccl {
            pynccl.comm.abort();
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// The global ranks of this group, ascending.
    pub fn ranks(&self) -> &[usize] {
        &self.ranks
    }

    /// `rank_in_group`.
    pub fn rank(&self) -> usize {
        self.rank_in_group
    }

    pub fn world_size(&self) -> usize {
        self.ranks.len()
    }

    pub fn device(&self) -> i32 {
        self.device
    }

    /// `GroupCoordinator.all_gather(input_, dim)`: the input itself for one
    /// rank, else [`CudaCommunicator.all_gather`](nccl_all_gather).
    pub fn all_gather(&self, input: &Tensor, dim: i64) -> Result<Tensor> {
        if self.world_size() == 1 {
            return input.shallow_clone();
        }
        nccl_all_gather(self.pynccl()?, self.world_size(), input, dim)
    }

    /// `GroupCoordinator.reduce_scatter(input_, dim)`: the input itself for
    /// one rank, else [`CudaCommunicator.reduce_scatter`](nccl_reduce_scatter).
    pub fn reduce_scatter(&self, input: &Tensor, dim: i64) -> Result<Tensor> {
        if self.world_size() == 1 {
            return input.shallow_clone();
        }
        nccl_reduce_scatter(self.pynccl()?, self.world_size(), input, dim)
    }

    fn pynccl(&self) -> Result<&PyNccl> {
        self.pynccl
            .as_ref()
            .ok_or_else(|| Error::new(format!("no NCCL communicator for the {} group", self.name)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dcp_groups_are_consecutive_pairs() {
        assert_eq!(dcp_group_ranks(2, 2).unwrap(), vec![vec![0, 1]]);
        assert_eq!(dcp_group_ranks(4, 2).unwrap(), vec![vec![0, 1], vec![2, 3]]);
        assert_eq!(
            dcp_group_ranks(8, 2).unwrap(),
            vec![vec![0, 1], vec![2, 3], vec![4, 5], vec![6, 7]]
        );
        assert_eq!(
            dcp_group_ranks(4, 1).unwrap(),
            vec![vec![0], vec![1], vec![2], vec![3]]
        );
        assert!(dcp_group_ranks(4, 3).is_err());
        assert!(dcp_group_ranks(0, 1).is_err());
    }

    #[test]
    fn physical_ids_follow_cuda_visible_devices() {
        assert_eq!(physical_device_id_in("", 1).unwrap(), 1);
        assert_eq!(physical_device_id_in("3,1", 0).unwrap(), 3);
        assert_eq!(physical_device_id_in("3, 1", 1).unwrap(), 1);
        assert!(physical_device_id_in("3,1", 2).is_err());
        assert!(physical_device_id_in("GPU-ce31", 0).is_err());
    }
}
