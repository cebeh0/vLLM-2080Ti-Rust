// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Precompiled cubins through the CUDA driver API: load a module, look up a
//! kernel, launch it with `cuLaunchKernelEx`.
//!
//! Only ELF cubins are loaded; PTX would be JIT-compiled by the driver at run
//! time. Launch arguments are checked against the kernel's parameter sizes
//! (`cuFuncGetParamInfo`) and devices. What the kernel does with its
//! arguments (index ranges, element types behind pointers) is its contract,
//! as for operators called through the dispatcher.

use std::ffi::CString;
use std::os::raw::c_void;
use std::ptr::{self, NonNull};
use std::rc::Rc;

use half::{bf16, f16};

use crate::error::{check, Error, Result};
use crate::ffi;
use crate::stream::Stream;
use crate::tensor::Tensor;

/// Owner of a loaded `CUmodule`; shared by the module and its functions.
#[derive(Debug)]
struct ModuleHandle {
    ptr: NonNull<ffi::VsModule>,
    device: i32,
}

impl Drop for ModuleHandle {
    fn drop(&mut self) {
        // SAFETY: ptr came from vs_module_load and is released exactly once;
        // every function of the module holds an Rc to this handle and has
        // been freed before.
        unsafe { ffi::vs_module_free(self.ptr.as_ptr()) }
    }
}

/// A cubin loaded into the primary context of one device.
#[derive(Debug, Clone)]
pub struct CubinModule {
    handle: Rc<ModuleHandle>,
}

impl CubinModule {
    /// Loads an ELF cubin on `device`.
    pub fn load(device: i32, cubin: &[u8]) -> Result<Self> {
        let mut raw = ptr::null_mut();
        // SAFETY: cubin points to cubin.len() readable bytes for the call; the
        // shim checks that they form a complete ELF file before the driver
        // reads them, and the driver copies the image.
        let status = unsafe {
            ffi::vs_module_load(
                device,
                cubin.as_ptr().cast::<c_void>(),
                cubin.len(),
                &mut raw,
            )
        };
        check(status)?;
        let ptr = NonNull::new(raw).ok_or_else(|| Error::new("shim returned a null module"))?;
        Ok(Self {
            handle: Rc::new(ModuleHandle { ptr, device }),
        })
    }

    pub fn device(&self) -> i32 {
        self.handle.device
    }

    /// The kernel `name` (the mangled or `extern "C"` symbol name).
    pub fn function(&self, name: &str) -> Result<CubinFunction> {
        let c_name = CString::new(name).map_err(|_| Error::new("kernel name contains NUL"))?;
        let mut raw = ptr::null_mut();
        // SAFETY: the module handle is live; c_name is NUL-terminated and
        // outlives the call; raw is a valid out-pointer.
        let status =
            unsafe { ffi::vs_module_function(self.handle.ptr.as_ptr(), c_name.as_ptr(), &mut raw) };
        check(status).map_err(|e| Error::new(format!("kernel {name}: {e}")))?;
        let ptr = NonNull::new(raw).ok_or_else(|| Error::new("shim returned a null function"))?;
        Ok(CubinFunction {
            ptr,
            name: name.to_owned(),
            module: Rc::clone(&self.handle),
        })
    }
}

/// The kernel entry points of an ELF cubin, in symbol-table order.
///
/// Reads the symbols that are functions (`STT_FUNC`) and carry the kernel
/// flag in `st_other` (0x10 for CUDA, 0x20 for machine 0x10E): the entries
/// Humming's `get_cubin_kernel_names` (humming/utils/cubin.py) lists, from
/// which it picks a kernel by the name its runtime object carries.
pub fn kernel_names(cubin: &[u8]) -> Result<Vec<String>> {
    let elf = Elf::new(cubin)?;
    let kernel_flag = if elf.u16(18)? == 0x10E { 0x20 } else { 0x10 };
    let section_table = elf.offset(40)?;
    let section_size = usize::from(elf.u16(58)?);
    let num_sections = usize::from(elf.u16(60)?);
    let section = |index: usize| -> Result<usize> {
        index
            .checked_mul(section_size)
            .and_then(|o| o.checked_add(section_table))
            .ok_or_else(|| Error::new("cubin section table out of range"))
    };
    let mut names = Vec::new();
    for index in 0..num_sections {
        let header = section(index)?;
        if elf.u32(header + 4)? != 2 {
            continue; // not SHT_SYMTAB
        }
        let symbols = elf.offset(header + 24)?;
        let symbols_size = elf.offset(header + 32)?;
        let strings_header = section(elf.u32(header + 40)? as usize)?;
        let strings = elf.offset(strings_header + 24)?;
        let strings_size = elf.offset(strings_header + 32)?;
        let entry_size = elf.offset(header + 56)?;
        if entry_size < 24 {
            return Err(Error::new("cubin symbol table has a bad entry size"));
        }
        let end = symbols
            .checked_add(symbols_size)
            .ok_or_else(|| Error::new("cubin symbol table out of range"))?;
        for symbol in (symbols..end).step_by(entry_size) {
            let name = elf.u32(symbol)? as usize;
            let info = elf.u8(symbol + 4)?;
            let other = elf.u8(symbol + 5)?;
            if info & 0xF != 2 || other & kernel_flag == 0 || name >= strings_size {
                continue;
            }
            let table = elf.slice(strings, strings_size)?;
            let text = &table[name..];
            let len = text
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| Error::new("cubin symbol name is not terminated"))?;
            let name = std::str::from_utf8(&text[..len])
                .map_err(|_| Error::new("cubin symbol name is not UTF-8"))?;
            names.push(name.to_owned());
        }
    }
    Ok(names)
}

/// Bounds-checked reads from a 64-bit ELF image.
struct Elf<'a> {
    data: &'a [u8],
    little_endian: bool,
}

impl<'a> Elf<'a> {
    fn new(data: &'a [u8]) -> Result<Self> {
        if data.len() < 64 || data[..4] != *b"\x7fELF" || data[4] != 2 {
            return Err(Error::new("not a 64-bit ELF cubin"));
        }
        Ok(Self {
            data,
            little_endian: data[5] == 1,
        })
    }

    fn slice(&self, offset: usize, len: usize) -> Result<&'a [u8]> {
        offset
            .checked_add(len)
            .and_then(|end| self.data.get(offset..end))
            .ok_or_else(|| Error::new("cubin read out of range"))
    }

    fn u8(&self, offset: usize) -> Result<u8> {
        Ok(self.slice(offset, 1)?[0])
    }

    fn u16(&self, offset: usize) -> Result<u16> {
        let b: [u8; 2] = self.slice(offset, 2)?.try_into().expect("two bytes");
        Ok(if self.little_endian {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    }

    fn u32(&self, offset: usize) -> Result<u32> {
        let b: [u8; 4] = self.slice(offset, 4)?.try_into().expect("four bytes");
        Ok(if self.little_endian {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    }

    /// A 64-bit offset or size field, as an index into the image.
    fn offset(&self, offset: usize) -> Result<usize> {
        let b: [u8; 8] = self.slice(offset, 8)?.try_into().expect("eight bytes");
        let value = if self.little_endian {
            u64::from_le_bytes(b)
        } else {
            u64::from_be_bytes(b)
        };
        usize::try_from(value).map_err(|_| Error::new("cubin offset out of range"))
    }
}

/// Attributes of a kernel as reported by `cuFuncGetAttribute`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FunctionAttributes {
    pub num_regs: i32,
    /// Local memory per thread; Triton reports `local_size_bytes / 4` as spills.
    pub local_size_bytes: i32,
    /// Static shared memory.
    pub shared_size_bytes: i32,
    pub const_size_bytes: i32,
    pub max_threads_per_block: i32,
    pub max_dynamic_shared_size_bytes: i32,
    /// SASS architecture of the code, e.g. 75.
    pub binary_version: i32,
}

/// Argument of a kernel launch.
#[derive(Debug, Clone, Copy)]
pub enum KernelArg<'a> {
    /// Data pointer of a CUDA tensor on the kernel's device.
    Tensor(&'a Tensor),
    /// A null device pointer (e.g. Triton's scratch pointers of size 0).
    NullPtr,
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    F16(f16),
    BF16(bf16),
    F32(f32),
    F64(f64),
}

impl KernelArg<'_> {
    pub(crate) fn to_raw(self) -> ffi::VsKernelArg {
        let scalar = |size: u32, bits: u64| ffi::VsKernelArg {
            kind: ffi::VS_KERNEL_ARG_SCALAR,
            size,
            tensor: ptr::null(),
            bits,
        };
        match self {
            KernelArg::Tensor(t) => ffi::VsKernelArg {
                kind: ffi::VS_KERNEL_ARG_TENSOR,
                size: 8,
                tensor: t.as_ptr(),
                bits: 0,
            },
            KernelArg::NullPtr => ffi::VsKernelArg {
                kind: ffi::VS_KERNEL_ARG_NULL_POINTER,
                size: 8,
                tensor: ptr::null(),
                bits: 0,
            },
            KernelArg::I8(v) => scalar(1, u64::from(v as u8)),
            KernelArg::I16(v) => scalar(2, u64::from(v as u16)),
            KernelArg::I32(v) => scalar(4, u64::from(v as u32)),
            KernelArg::I64(v) => scalar(8, v as u64),
            KernelArg::U8(v) => scalar(1, u64::from(v)),
            KernelArg::U16(v) => scalar(2, u64::from(v)),
            KernelArg::U32(v) => scalar(4, u64::from(v)),
            KernelArg::U64(v) => scalar(8, v),
            KernelArg::F16(v) => scalar(2, u64::from(v.to_bits())),
            KernelArg::BF16(v) => scalar(2, u64::from(v.to_bits())),
            KernelArg::F32(v) => scalar(4, u64::from(v.to_bits())),
            KernelArg::F64(v) => scalar(8, v.to_bits()),
        }
    }
}

/// Launch geometry and options of `cuLaunchKernelEx`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchConfig {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    /// Dynamic shared memory in bytes.
    pub shared_bytes: u32,
    pub stream: Stream,
    /// `CU_LAUNCH_ATTRIBUTE_COOPERATIVE`.
    pub cooperative: bool,
    /// `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` (PDL).
    pub programmatic_serialization: bool,
}

/// A kernel of a [`CubinModule`]; keeps its module loaded.
#[derive(Debug)]
pub struct CubinFunction {
    ptr: NonNull<ffi::VsFunction>,
    name: String,
    module: Rc<ModuleHandle>,
}

impl CubinFunction {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn device(&self) -> i32 {
        self.module.device
    }

    pub fn attributes(&self) -> Result<FunctionAttributes> {
        let mut raw = ffi::VsFunctionAttributes::default();
        // SAFETY: the function handle is live; raw is a valid out-pointer.
        check(unsafe { ffi::vs_function_attributes_get(self.ptr.as_ptr(), &mut raw) })?;
        Ok(FunctionAttributes {
            num_regs: raw.num_regs,
            local_size_bytes: raw.local_size_bytes,
            shared_size_bytes: raw.shared_size_bytes,
            const_size_bytes: raw.const_size_bytes,
            max_threads_per_block: raw.max_threads_per_block,
            max_dynamic_shared_size_bytes: raw.max_dynamic_shared_size_bytes,
            binary_version: raw.binary_version,
        })
    }

    /// Sizes in bytes of the kernel parameters, in order.
    pub fn param_sizes(&self) -> Result<Vec<usize>> {
        let mut count = 0;
        // SAFETY: the function handle is live; a null buffer with len 0 only
        // queries the count, which goes to a valid out-pointer.
        check(unsafe {
            ffi::vs_function_param_sizes(self.ptr.as_ptr(), ptr::null_mut(), 0, &mut count)
        })?;
        let mut sizes = vec![0usize; count];
        let mut written = 0;
        // SAFETY: sizes has room for count values; written is a valid out-pointer.
        check(unsafe {
            ffi::vs_function_param_sizes(
                self.ptr.as_ptr(),
                sizes.as_mut_ptr(),
                sizes.len(),
                &mut written,
            )
        })?;
        if written != count {
            return Err(Error::new("parameter count changed between two shim calls"));
        }
        Ok(sizes)
    }

    /// The shared-memory setup Triton 3.8 applies when it loads a kernel
    /// that uses `shared` bytes of dynamic shared memory.
    pub fn prepare_shared_triton(&self, shared: u32) -> Result<()> {
        let shared = i32::try_from(shared)
            .map_err(|_| Error::new(format!("shared memory size {shared} out of range")))?;
        // SAFETY: the function handle is live.
        check(unsafe { ffi::vs_function_prepare_shared_triton(self.ptr.as_ptr(), shared) })
    }

    /// Enqueues the kernel on `config.stream`.
    pub fn launch(&self, config: &LaunchConfig, args: &[KernelArg<'_>]) -> Result<()> {
        let raw_args: Vec<ffi::VsKernelArg> = args.iter().map(|a| a.to_raw()).collect();
        let raw_config = ffi::VsLaunchConfig {
            grid: config.grid,
            block: config.block,
            shared_bytes: config.shared_bytes,
            stream: config.stream.to_raw(),
            cooperative: i32::from(config.cooperative),
            programmatic_serialization: i32::from(config.programmatic_serialization),
        };
        // SAFETY: the function handle is live; raw_config and raw_args are
        // valid for the call; every tensor pointer in raw_args comes from a
        // borrowed Tensor that outlives the call (the shim reads its data
        // pointer, the caching allocator keeps the memory until the tensor is
        // dropped). The shim checks count, sizes and devices.
        let status = unsafe {
            ffi::vs_launch(
                self.ptr.as_ptr(),
                &raw_config,
                raw_args.as_ptr(),
                raw_args.len(),
            )
        };
        check(status).map_err(|e| Error::new(format!("kernel {}: {e}", self.name)))
    }
}

impl Drop for CubinFunction {
    fn drop(&mut self) {
        // SAFETY: ptr came from vs_module_function and is released exactly
        // once; the module stays loaded through self.module until afterwards.
        unsafe { ffi::vs_function_free(self.ptr.as_ptr()) }
    }
}
