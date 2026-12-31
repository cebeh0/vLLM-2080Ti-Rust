// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The aten operators the model calls, through the libtorch dispatcher of
//! the reference image, with the argument lists of their schemas (defaults
//! written out). Views stay views: the Triton kernels after them specialize
//! on strides and pointer alignment, so the port takes the same views the
//! reference takes.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use vllm_sys::{Arg, DType, Device, Error, Operator, Result, Tensor, Value};

/// The operator `name.overload`, looked up once per process.
pub fn op(name: &str, overload: &str) -> Result<&'static Operator> {
    static OPS: OnceLock<Mutex<HashMap<(String, String), &'static Operator>>> = OnceLock::new();
    let ops = OPS.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (name.to_owned(), overload.to_owned());
    let mut map = ops
        .lock()
        .map_err(|_| Error::new("operator table lock poisoned"))?;
    if let Some(&found) = map.get(&key) {
        return Ok(found);
    }
    // Operator handles live for the whole process (the dispatcher's table
    // does too); leaking one per distinct operator bounds the memory.
    let found: &'static Operator = Box::leak(Box::new(Operator::find(name, overload)?));
    map.insert(key, found);
    Ok(found)
}

/// Calls `name.overload` and returns its single tensor result.
pub fn call_tensor(name: &str, overload: &str, args: &[Arg<'_>]) -> Result<Tensor> {
    let values = op(name, overload)?.call(args)?;
    let mut values = values.into_iter();
    match (values.next(), values.next()) {
        (Some(Value::Tensor(t)), None) => Ok(t),
        (first, _) => Err(Error::new(format!(
            "{name}.{overload} returned {first:?}, expected one tensor"
        ))),
    }
}

/// Calls `name.overload` and returns its tensor-list result.
pub fn call_tensors(name: &str, overload: &str, args: &[Arg<'_>]) -> Result<Vec<Tensor>> {
    let values = op(name, overload)?.call(args)?;
    let mut values = values.into_iter();
    match (values.next(), values.next()) {
        (Some(Value::TensorList(t)), None) => Ok(t),
        (first, _) => Err(Error::new(format!(
            "{name}.{overload} returned {first:?}, expected a tensor list"
        ))),
    }
}

/// Calls an operator whose results are not needed (in-place and out ops).
pub fn call_void(name: &str, overload: &str, args: &[Arg<'_>]) -> Result<()> {
    op(name, overload)?.call(args).map(drop)
}

/// `torch.empty(sizes, dtype=, device=)`.
pub fn empty(sizes: &[i64], dtype: DType, device: Device) -> Result<Tensor> {
    Tensor::empty(sizes, dtype, device)
}

/// `torch.empty(sizes, dtype=, pin_memory=True)`: page-locked host memory.
pub fn empty_pinned(sizes: &[i64], dtype: DType) -> Result<Tensor> {
    call_tensor(
        "aten::empty",
        "memory_format",
        &[
            Arg::IntList(sizes),
            Arg::ScalarType(dtype),
            Arg::None,
            Arg::Device(Device::Cpu),
            Arg::Bool(true),
            Arg::None,
        ],
    )
}

/// `x.new_empty(sizes)`: dtype and device of `x`.
pub fn new_empty(x: &Tensor, sizes: &[i64]) -> Result<Tensor> {
    Tensor::empty(sizes, x.dtype()?, x.device()?)
}

/// `F.linear(x, weight)` without bias (`aten::linear`, cuBLAS/cuBLASLt).
pub fn linear(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    call_tensor(
        "aten::linear",
        "",
        &[Arg::Tensor(x), Arg::Tensor(weight), Arg::None],
    )
}

/// `F.linear(x, weight, bias)`.
pub fn linear_bias(x: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Tensor> {
    call_tensor(
        "aten::linear",
        "",
        &[Arg::Tensor(x), Arg::Tensor(weight), Arg::Tensor(bias)],
    )
}

/// `F.layer_norm(x, [n], weight, bias, eps)` over the last dimension `n`,
/// the length of `weight`.
pub fn layer_norm(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f64) -> Result<Tensor> {
    call_tensor(
        "aten::layer_norm",
        "",
        &[
            Arg::Tensor(x),
            Arg::IntList(&weight.sizes()?),
            Arg::Tensor(weight),
            Arg::Tensor(bias),
            Arg::Double(eps),
            // cudnn_enable: torch.backends.cudnn.enabled
            Arg::Bool(true),
        ],
    )
}

/// `F.gelu(x, approximate=approximate)`: `"none"` or `"tanh"`.
pub fn gelu(x: &Tensor, approximate: &str) -> Result<Tensor> {
    call_tensor("aten::gelu", "", &[Arg::Tensor(x), Arg::Str(approximate)])
}

/// `F.scaled_dot_product_attention(q, k, v, scale=scale)`: no mask, no
/// dropout. libtorch picks the kernel for the device and the shapes.
pub fn scaled_dot_product_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
) -> Result<Tensor> {
    call_tensor(
        "aten::scaled_dot_product_attention",
        "",
        &[
            Arg::Tensor(q),
            Arg::Tensor(k),
            Arg::Tensor(v),
            Arg::None,
            Arg::Double(0.0),
            Arg::Bool(false),
            Arg::Double(scale),
            Arg::Bool(false),
        ],
    )
}

/// `x.split(sizes, dim)` (`aten::split_with_sizes`): views.
pub fn split_with_sizes(x: &Tensor, sizes: &[i64], dim: i64) -> Result<Vec<Tensor>> {
    call_tensors(
        "aten::split_with_sizes",
        "",
        &[Arg::Tensor(x), Arg::IntList(sizes), Arg::Int(dim)],
    )
}

/// `x.chunk(chunks, dim)`: views.
pub fn chunk(x: &Tensor, chunks: i64, dim: i64) -> Result<Vec<Tensor>> {
    call_tensors(
        "aten::chunk",
        "",
        &[Arg::Tensor(x), Arg::Int(chunks), Arg::Int(dim)],
    )
}

/// `x.reshape(shape)`: a view where possible.
pub fn reshape(x: &Tensor, shape: &[i64]) -> Result<Tensor> {
    call_tensor("aten::reshape", "", &[Arg::Tensor(x), Arg::IntList(shape)])
}

/// `x.fill_(value)` with an int.
pub fn fill_int_(x: &Tensor, value: i64) -> Result<()> {
    call_tensor("aten::fill_", "Scalar", &[Arg::Tensor(x), Arg::Int(value)]).map(drop)
}

/// `x.zero_()`.
pub fn zero_(x: &Tensor) -> Result<()> {
    call_tensor("aten::zero_", "", &[Arg::Tensor(x)]).map(drop)
}

/// `x.view(shape)`.
pub fn view(x: &Tensor, shape: &[i64]) -> Result<Tensor> {
    call_tensor("aten::view", "", &[Arg::Tensor(x), Arg::IntList(shape)])
}

/// `x.view(dtype)`.
pub fn view_dtype(x: &Tensor, dtype: DType) -> Result<Tensor> {
    call_tensor(
        "aten::view",
        "dtype",
        &[Arg::Tensor(x), Arg::ScalarType(dtype)],
    )
}

/// `x.transpose(dim0, dim1)`.
pub fn transpose(x: &Tensor, dim0: i64, dim1: i64) -> Result<Tensor> {
    call_tensor(
        "aten::transpose",
        "int",
        &[Arg::Tensor(x), Arg::Int(dim0), Arg::Int(dim1)],
    )
}

/// `x.permute(dims)`.
pub fn permute(x: &Tensor, dims: &[i64]) -> Result<Tensor> {
    call_tensor("aten::permute", "", &[Arg::Tensor(x), Arg::IntList(dims)])
}

/// `x.to(dtype)` (`aten::to.dtype`; returns `x` itself when it already has
/// the dtype).
pub fn to_dtype(x: &Tensor, dtype: DType) -> Result<Tensor> {
    call_tensor(
        "aten::to",
        "dtype",
        &[
            Arg::Tensor(x),
            Arg::ScalarType(dtype),
            Arg::Bool(false),
            Arg::Bool(false),
            Arg::None,
        ],
    )
}

/// `x.unsqueeze(dim)`.
pub fn unsqueeze(x: &Tensor, dim: i64) -> Result<Tensor> {
    call_tensor("aten::unsqueeze", "", &[Arg::Tensor(x), Arg::Int(dim)])
}

/// `x.squeeze(dim)`.
pub fn squeeze_dim(x: &Tensor, dim: i64) -> Result<Tensor> {
    call_tensor("aten::squeeze", "dim", &[Arg::Tensor(x), Arg::Int(dim)])
}

/// `x.select(dim, index)` (`x[index]` along `dim`).
pub fn select(x: &Tensor, dim: i64, index: i64) -> Result<Tensor> {
    call_tensor(
        "aten::select",
        "int",
        &[Arg::Tensor(x), Arg::Int(dim), Arg::Int(index)],
    )
}

/// `x[start:end]` along `dim` (`aten::slice.Tensor`, step 1); `None` bounds
/// as in Python.
pub fn slice(x: &Tensor, dim: i64, start: Option<i64>, end: Option<i64>) -> Result<Tensor> {
    let bound = |b: Option<i64>| b.map_or(Arg::None, Arg::Int);
    call_tensor(
        "aten::slice",
        "Tensor",
        &[
            Arg::Tensor(x),
            Arg::Int(dim),
            bound(start),
            bound(end),
            Arg::Int(1),
        ],
    )
}

/// `x[start:end:step]` along `dim` (`aten::slice.Tensor`).
pub fn slice_step(x: &Tensor, dim: i64, start: i64, end: i64, step: i64) -> Result<Tensor> {
    call_tensor(
        "aten::slice",
        "Tensor",
        &[
            Arg::Tensor(x),
            Arg::Int(dim),
            Arg::Int(start),
            Arg::Int(end),
            Arg::Int(step),
        ],
    )
}

/// `x.flatten(start_dim, end_dim)`.
pub fn flatten(x: &Tensor, start_dim: i64, end_dim: i64) -> Result<Tensor> {
    call_tensor(
        "aten::flatten",
        "using_ints",
        &[Arg::Tensor(x), Arg::Int(start_dim), Arg::Int(end_dim)],
    )
}

/// `dst.copy_(src, non_blocking)`.
pub fn copy_(dst: &Tensor, src: &Tensor, non_blocking: bool) -> Result<()> {
    call_void(
        "aten::copy_",
        "",
        &[Arg::Tensor(dst), Arg::Tensor(src), Arg::Bool(non_blocking)],
    )
}

/// `x.to("cpu", non_blocking=True)`: a copy in pinned memory, which the GPU
/// writes behind the work of the current stream so far.
pub fn to_host(x: &Tensor) -> Result<Tensor> {
    call_tensor(
        "aten::_to_copy",
        "",
        &[
            Arg::Tensor(&contiguous(x)?),
            Arg::None,
            Arg::None,
            Arg::Device(Device::Cpu),
            Arg::None,
            Arg::Bool(true),
            Arg::None,
        ],
    )
}

/// `c10::MemoryFormat::Contiguous`, passed as int like every enum IValue.
const MEMORY_FORMAT_CONTIGUOUS: i64 = 0;

/// `x.contiguous()`: `x` itself when already contiguous.
pub fn contiguous(x: &Tensor) -> Result<Tensor> {
    call_tensor(
        "aten::contiguous",
        "",
        &[Arg::Tensor(x), Arg::Int(MEMORY_FORMAT_CONTIGUOUS)],
    )
}

/// `x.clone()`: a copy in `x`'s memory format (`aten::clone`, memory format
/// preserve).
pub fn clone(x: &Tensor) -> Result<Tensor> {
    call_tensor("aten::clone", "", &[Arg::Tensor(x), Arg::None])
}

/// `torch.empty_like(x)`: `x`'s dtype and device; strides as `x`'s when it
/// is dense and non-overlapping, else dense in `x`'s stride order (memory
/// format preserve).
pub fn empty_like(x: &Tensor) -> Result<Tensor> {
    call_tensor(
        "aten::empty_like",
        "",
        &[
            Arg::Tensor(x),
            Arg::None,
            Arg::None,
            Arg::None,
            Arg::Bool(false),
            Arg::None,
        ],
    )
}

/// `torch.empty_like(x, dtype=dtype)`.
pub fn empty_like_dtype(x: &Tensor, dtype: DType) -> Result<Tensor> {
    call_tensor(
        "aten::empty_like",
        "",
        &[
            Arg::Tensor(x),
            Arg::ScalarType(dtype),
            Arg::None,
            Arg::None,
            Arg::Bool(false),
            Arg::None,
        ],
    )
}

/// `x.as_strided(sizes, strides, storage_offset)`: a view of `x`'s storage.
/// The offset counts elements of `x`'s dtype from the storage start.
pub fn as_strided(
    x: &Tensor,
    sizes: &[i64],
    strides: &[i64],
    storage_offset: i64,
) -> Result<Tensor> {
    call_tensor(
        "aten::as_strided",
        "",
        &[
            Arg::Tensor(x),
            Arg::IntList(sizes),
            Arg::IntList(strides),
            Arg::Int(storage_offset),
        ],
    )
}

/// `x.repeat(repeats)`.
pub fn repeat(x: &Tensor, repeats: &[i64]) -> Result<Tensor> {
    call_tensor("aten::repeat", "", &[Arg::Tensor(x), Arg::IntList(repeats)])
}

/// `torch.cat(tensors, dim)`.
pub fn cat(tensors: &[&Tensor], dim: i64) -> Result<Tensor> {
    call_tensor("aten::cat", "", &[Arg::TensorList(tensors), Arg::Int(dim)])
}

/// `torch.cat(tensors, dim, out=out)`, with `out` of the result's shape.
pub fn cat_out(out: &Tensor, tensors: &[&Tensor], dim: i64) -> Result<()> {
    call_void(
        "aten::cat",
        "out",
        &[Arg::TensorList(tensors), Arg::Int(dim), Arg::Tensor(out)],
    )
}

/// `torch.stack(tensors, dim)`.
pub fn stack(tensors: &[&Tensor], dim: i64) -> Result<Tensor> {
    call_tensor(
        "aten::stack",
        "",
        &[Arg::TensorList(tensors), Arg::Int(dim)],
    )
}

/// `x.expand(sizes)`: a view.
pub fn expand(x: &Tensor, sizes: &[i64]) -> Result<Tensor> {
    call_tensor(
        "aten::expand",
        "",
        &[Arg::Tensor(x), Arg::IntList(sizes), Arg::Bool(false)],
    )
}

/// `torch.topk(x, k, dim)` (largest, sorted): (values, indices).
pub fn topk(x: &Tensor, k: i64, dim: i64) -> Result<(Tensor, Tensor)> {
    let values = op("aten::topk", "")?.call(&[
        Arg::Tensor(x),
        Arg::Int(k),
        Arg::Int(dim),
        Arg::Bool(true),
        Arg::Bool(true),
    ])?;
    let mut values = values.into_iter();
    match (values.next(), values.next(), values.next()) {
        (Some(Value::Tensor(top)), Some(Value::Tensor(indices)), None) => Ok((top, indices)),
        (first, _, _) => Err(Error::new(format!(
            "aten::topk returned {first:?}, expected two tensors"
        ))),
    }
}

/// `x[indices]` with an int64 index tensor per leading dimension
/// (`aten::index.Tensor`; `None` keeps a dimension whole).
pub fn index(x: &Tensor, indices: &[Option<&Tensor>]) -> Result<Tensor> {
    call_tensor(
        "aten::index",
        "Tensor",
        &[Arg::Tensor(x), Arg::OptionalTensorList(indices)],
    )
}

/// `x.gather(dim, index)`.
pub fn gather(x: &Tensor, dim: i64, index: &Tensor) -> Result<Tensor> {
    call_tensor(
        "aten::gather",
        "",
        &[
            Arg::Tensor(x),
            Arg::Int(dim),
            Arg::Tensor(index),
            Arg::Bool(false),
        ],
    )
}

/// `x.index_select(dim, index)`.
pub fn index_select(x: &Tensor, dim: i64, index: &Tensor) -> Result<Tensor> {
    call_tensor(
        "aten::index_select",
        "",
        &[Arg::Tensor(x), Arg::Int(dim), Arg::Tensor(index)],
    )
}

/// `x.index_copy_(dim, index, source)`.
pub fn index_copy_(x: &Tensor, dim: i64, index: &Tensor, source: &Tensor) -> Result<()> {
    call_void(
        "aten::index_copy_",
        "",
        &[
            Arg::Tensor(x),
            Arg::Int(dim),
            Arg::Tensor(index),
            Arg::Tensor(source),
        ],
    )
}

/// `x.narrow(dim, start, length)`: a view.
pub fn narrow(x: &Tensor, dim: i64, start: i64, length: i64) -> Result<Tensor> {
    call_tensor(
        "aten::narrow",
        "",
        &[
            Arg::Tensor(x),
            Arg::Int(dim),
            Arg::Int(start),
            Arg::Int(length),
        ],
    )
}

/// `torch.arange(start, end, step, dtype=, device=)`
/// (`aten::arange.start_step`).
pub fn arange_start_step(
    start: i64,
    end: i64,
    step: i64,
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    call_tensor(
        "aten::arange",
        "start_step",
        &[
            Arg::Int(start),
            Arg::Int(end),
            Arg::Int(step),
            Arg::ScalarType(dtype),
            Arg::None,
            Arg::Device(device),
            Arg::None,
        ],
    )
}

/// `torch.arange(end, dtype=, device=)`.
pub fn arange(end: i64, dtype: DType, device: Device) -> Result<Tensor> {
    call_tensor(
        "aten::arange",
        "",
        &[
            Arg::Int(end),
            Arg::ScalarType(dtype),
            Arg::None,
            Arg::Device(device),
            Arg::None,
        ],
    )
}

/// `torch.sigmoid(x)` (`aten::sigmoid`).
pub fn sigmoid(x: &Tensor) -> Result<Tensor> {
    call_tensor("aten::sigmoid", "", &[Arg::Tensor(x)])
}

/// `x * other` for two tensors (`aten::mul.Tensor`).
pub fn mul(x: &Tensor, other: &Tensor) -> Result<Tensor> {
    call_tensor("aten::mul", "Tensor", &[Arg::Tensor(x), Arg::Tensor(other)])
}

/// `x + other` for two tensors (`aten::add.Tensor`, alpha 1).
pub fn add(x: &Tensor, other: &Tensor) -> Result<Tensor> {
    call_tensor(
        "aten::add",
        "Tensor",
        &[Arg::Tensor(x), Arg::Tensor(other), Arg::Int(1)],
    )
}

/// `x + other` for a Python int (`aten::add.Scalar`, alpha 1).
pub fn add_int(x: &Tensor, other: i64) -> Result<Tensor> {
    call_tensor(
        "aten::add",
        "Scalar",
        &[Arg::Tensor(x), Arg::Int(other), Arg::Int(1)],
    )
}

/// `x + other` for a Python float (`aten::add.Scalar`, alpha 1).
pub fn add_scalar(x: &Tensor, other: f64) -> Result<Tensor> {
    call_tensor(
        "aten::add",
        "Scalar",
        &[Arg::Tensor(x), Arg::Double(other), Arg::Int(1)],
    )
}

/// `x / other` for two tensors (`aten::div.Tensor`).
pub fn div(x: &Tensor, other: &Tensor) -> Result<Tensor> {
    call_tensor("aten::div", "Tensor", &[Arg::Tensor(x), Arg::Tensor(other)])
}

/// `x.amax(dim)`; the maximum of all elements for no dimension.
pub fn amax(x: &Tensor, dims: &[i64]) -> Result<Tensor> {
    call_tensor(
        "aten::amax",
        "",
        &[Arg::Tensor(x), Arg::IntList(dims), Arg::Bool(false)],
    )
}

/// `torch.linalg.vector_norm(x, dim=dim)`: the L2 norm.
pub fn l2_norm(x: &Tensor, dim: i64) -> Result<Tensor> {
    call_tensor(
        "aten::linalg_vector_norm",
        "",
        &[
            Arg::Tensor(x),
            Arg::Double(2.0),
            Arg::IntList(&[dim]),
            Arg::Bool(false),
            Arg::None,
        ],
    )
}

/// `x / other` for a Python number (`aten::div.Scalar`).
pub fn div_scalar(x: &Tensor, other: f64) -> Result<Tensor> {
    call_tensor("aten::div", "Scalar", &[Arg::Tensor(x), Arg::Double(other)])
}

/// `x * other` for a Python number (`aten::mul.Scalar`).
pub fn mul_scalar(x: &Tensor, other: f64) -> Result<Tensor> {
    call_tensor("aten::mul", "Scalar", &[Arg::Tensor(x), Arg::Double(other)])
}

/// `base ** exponent` for a Python number `base` (`aten::pow.Scalar`).
pub fn scalar_pow(base: f64, exponent: &Tensor) -> Result<Tensor> {
    call_tensor(
        "aten::pow",
        "Scalar",
        &[Arg::Double(base), Arg::Tensor(exponent)],
    )
}

/// `x.pow(exponent)` for a Python int (`aten::pow.Tensor_Scalar`).
pub fn pow_scalar(x: &Tensor, exponent: i64) -> Result<Tensor> {
    call_tensor(
        "aten::pow",
        "Tensor_Scalar",
        &[Arg::Tensor(x), Arg::Int(exponent)],
    )
}

/// `x.mean(dim=dim, keepdim=True)`.
pub fn mean_keepdim(x: &Tensor, dim: i64) -> Result<Tensor> {
    call_tensor(
        "aten::mean",
        "dim",
        &[
            Arg::Tensor(x),
            Arg::IntList(&[dim]),
            Arg::Bool(true),
            Arg::None,
        ],
    )
}

/// `torch.rsqrt(x)`.
pub fn rsqrt(x: &Tensor) -> Result<Tensor> {
    call_tensor("aten::rsqrt", "", &[Arg::Tensor(x)])
}

/// `torch.nan_to_num(x, nan=, posinf=, neginf=)`.
pub fn nan_to_num(x: &Tensor, nan: f64, posinf: f64, neginf: f64) -> Result<Tensor> {
    call_tensor(
        "aten::nan_to_num",
        "",
        &[
            Arg::Tensor(x),
            Arg::Double(nan),
            Arg::Double(posinf),
            Arg::Double(neginf),
        ],
    )
}

/// `torch.tanh(x)`.
pub fn tanh(x: &Tensor) -> Result<Tensor> {
    call_tensor("aten::tanh", "", &[Arg::Tensor(x)])
}

/// `x.reciprocal()`.
pub fn reciprocal(x: &Tensor) -> Result<Tensor> {
    call_tensor("aten::reciprocal", "", &[Arg::Tensor(x)])
}

/// `x.cos()`.
pub fn cos(x: &Tensor) -> Result<Tensor> {
    call_tensor("aten::cos", "", &[Arg::Tensor(x)])
}

/// `x.sin()`.
pub fn sin(x: &Tensor) -> Result<Tensor> {
    call_tensor("aten::sin", "", &[Arg::Tensor(x)])
}

/// `torch.einsum(equation, *operands)` with two operands: what
/// `torch.functional.einsum` passes to `_VF.einsum` (no contraction path).
pub fn einsum(equation: &str, operands: &[&Tensor]) -> Result<Tensor> {
    call_tensor(
        "aten::einsum",
        "",
        &[Arg::Str(equation), Arg::TensorList(operands), Arg::None],
    )
}

/// `torch.full(sizes, value, dtype=, device=)` (`aten::full`).
pub fn full(sizes: &[i64], value: f64, dtype: DType, device: Device) -> Result<Tensor> {
    call_tensor(
        "aten::full",
        "",
        &[
            Arg::IntList(sizes),
            Arg::Double(value),
            Arg::ScalarType(dtype),
            Arg::None,
            Arg::Device(device),
            Arg::None,
        ],
    )
}

/// `torch.zeros(sizes, dtype=, device=)` (`aten::zeros`).
pub fn zeros(sizes: &[i64], dtype: DType, device: Device) -> Result<Tensor> {
    call_tensor(
        "aten::zeros",
        "",
        &[
            Arg::IntList(sizes),
            Arg::ScalarType(dtype),
            Arg::None,
            Arg::Device(device),
            Arg::None,
        ],
    )
}

/// `torch.nn.functional.pad(x, pad)`: zeros around the last dimensions,
/// `pad` from the last dimension on, before and after.
pub fn pad(x: &Tensor, pad: &[i64]) -> Result<Tensor> {
    call_tensor(
        "aten::pad",
        "",
        &[
            Arg::Tensor(x),
            Arg::IntList(pad),
            Arg::Str("constant"),
            Arg::None,
        ],
    )
}

/// `torch.mm(x, other, out_dtype=dtype)` (`aten::mm.dtype`).
pub fn mm_out_dtype(x: &Tensor, other: &Tensor, dtype: DType) -> Result<Tensor> {
    call_tensor(
        "aten::mm",
        "dtype",
        &[Arg::Tensor(x), Arg::Tensor(other), Arg::ScalarType(dtype)],
    )
}

/// `x.sum(dim=dim)`.
pub fn sum(x: &Tensor, dim: i64) -> Result<Tensor> {
    call_tensor(
        "aten::sum",
        "dim_IntList",
        &[
            Arg::Tensor(x),
            Arg::IntList(&[dim]),
            Arg::Bool(false),
            Arg::None,
        ],
    )
}

/// `x // other` for a Python int (`aten::floor_divide.Scalar`).
pub fn floor_divide(x: &Tensor, other: i64) -> Result<Tensor> {
    call_tensor(
        "aten::floor_divide",
        "Scalar",
        &[Arg::Tensor(x), Arg::Int(other)],
    )
}

/// `x % other` for a Python int (`aten::remainder.Scalar`).
pub fn remainder(x: &Tensor, other: i64) -> Result<Tensor> {
    call_tensor(
        "aten::remainder",
        "Scalar",
        &[Arg::Tensor(x), Arg::Int(other)],
    )
}

/// `x.clamp(min, max)` for Python ints.
pub fn clamp(x: &Tensor, min: i64, max: i64) -> Result<Tensor> {
    call_tensor(
        "aten::clamp",
        "",
        &[Arg::Tensor(x), Arg::Int(min), Arg::Int(max)],
    )
}

/// `x.clamp_min_(min)` for a Python int.
pub fn clamp_min_(x: &Tensor, min: i64) -> Result<()> {
    call_void("aten::clamp_min_", "", &[Arg::Tensor(x), Arg::Int(min)])
}

/// `x >= other` for a Python int.
pub fn ge(x: &Tensor, other: i64) -> Result<Tensor> {
    call_tensor("aten::ge", "Scalar", &[Arg::Tensor(x), Arg::Int(other)])
}

/// `x < other` for a Python int.
pub fn lt(x: &Tensor, other: i64) -> Result<Tensor> {
    call_tensor("aten::lt", "Scalar", &[Arg::Tensor(x), Arg::Int(other)])
}

/// `x & other` for bool tensors.
pub fn logical_and(x: &Tensor, other: &Tensor) -> Result<Tensor> {
    call_tensor(
        "aten::logical_and",
        "",
        &[Arg::Tensor(x), Arg::Tensor(other)],
    )
}

/// `x & mask` for a Python int.
pub fn bitwise_and(x: &Tensor, mask: i64) -> Result<Tensor> {
    call_tensor(
        "aten::bitwise_and",
        "Scalar",
        &[Arg::Tensor(x), Arg::Int(mask)],
    )
}

/// `x >> bits`.
pub fn shift_right(x: &Tensor, bits: i64) -> Result<Tensor> {
    call_tensor(
        "aten::__rshift__",
        "Scalar",
        &[Arg::Tensor(x), Arg::Int(bits)],
    )
}

/// `~x` for a bool tensor.
pub fn logical_not(x: &Tensor) -> Result<Tensor> {
    call_tensor("aten::logical_not", "", &[Arg::Tensor(x)])
}

/// `x.masked_fill_(mask, value)` for a Python int.
pub fn masked_fill_(x: &Tensor, mask: &Tensor, value: i64) -> Result<()> {
    call_void(
        "aten::masked_fill_",
        "Scalar",
        &[Arg::Tensor(x), Arg::Tensor(mask), Arg::Int(value)],
    )
}

/// `x.mul_(other)` for a tensor.
pub fn mul_(x: &Tensor, other: &Tensor) -> Result<()> {
    call_void(
        "aten::mul_",
        "Tensor",
        &[Arg::Tensor(x), Arg::Tensor(other)],
    )
}

/// `x.mul_(other)` for a Python number.
pub fn mul_scalar_(x: &Tensor, other: f64) -> Result<()> {
    call_void(
        "aten::mul_",
        "Scalar",
        &[Arg::Tensor(x), Arg::Double(other)],
    )
}
