// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! libtorch on the host: tensors and boxed aten calls through the dispatcher.

use half::f16;
use vllm_sys::{Arg, DType, Device, Error, Operator, Tensor, Value};

fn single_tensor(values: Vec<Value>) -> Tensor {
    let mut it = values.into_iter();
    match (it.next(), it.next()) {
        (Some(Value::Tensor(t)), None) => t,
        (first, second) => panic!("expected exactly one tensor, got {first:?}, {second:?}"),
    }
}

#[test]
fn torch_version_matches_reference() {
    assert_eq!(vllm_sys::torch_version().unwrap(), "2.14.0");
}

#[test]
fn host_roundtrip_keeps_values_and_layout() {
    let data = [1.5f32, -2.0, 3.25, 0.0, 7.0, -0.5];
    let t = Tensor::from_slice(&data, &[2, 3], Device::Cpu).unwrap();
    assert_eq!(t.sizes().unwrap(), [2, 3]);
    assert_eq!(t.strides().unwrap(), [3, 1]);
    assert_eq!(t.dim().unwrap(), 2);
    assert_eq!(t.numel().unwrap(), 6);
    assert_eq!(t.dtype().unwrap(), DType::F32);
    assert_eq!(t.device().unwrap(), Device::Cpu);
    assert!(t.is_contiguous().unwrap());
    assert_eq!(t.to_vec::<f32>().unwrap(), data);

    let halves: Vec<f16> = data.iter().map(|&v| f16::from_f32(v)).collect();
    let h = Tensor::from_slice(&halves, &[6], Device::Cpu).unwrap();
    assert_eq!(h.dtype().unwrap(), DType::F16);
    assert_eq!(h.to_vec::<f16>().unwrap(), halves);

    let ids = [0i64, 151_935, -1];
    let i = Tensor::from_slice(&ids, &[3], Device::Cpu).unwrap();
    assert_eq!(i.to_vec::<i64>().unwrap(), ids);
}

#[test]
fn empty_tensor_has_requested_layout() {
    let t = Tensor::empty(&[4, 0, 2], DType::BF16, Device::Cpu).unwrap();
    assert_eq!(t.sizes().unwrap(), [4, 0, 2]);
    assert_eq!(t.numel().unwrap(), 0);
    assert_eq!(t.dtype().unwrap(), DType::BF16);
    assert!(t.to_vec::<half::bf16>().unwrap().is_empty());
}

#[test]
fn from_slice_rejects_length_mismatch() {
    let err = Tensor::from_slice(&[1.0f32; 5], &[2, 3], Device::Cpu).unwrap_err();
    assert!(err.message().contains("byte length"), "{err}");
}

#[test]
fn write_replaces_the_values_of_a_contiguous_tensor() {
    let t = Tensor::from_slice(&[1i32, 2, 3, 4, 5, 6], &[2, 3], Device::Cpu).unwrap();
    let address = t.data_ptr().unwrap();
    t.write(&[7i32, 8, 9, 10, 11, 12]).unwrap();
    assert_eq!(t.to_vec::<i32>().unwrap(), [7, 8, 9, 10, 11, 12]);
    assert_eq!(t.data_ptr().unwrap(), address);
    t.write_bytes(&[1; 24]).unwrap();
    assert_eq!(t.to_vec::<i32>().unwrap(), [0x0101_0101; 6]);
    assert!(t.write(&[0i32; 5]).is_err());
    assert!(t.write(&[0f32; 6]).is_err());
    assert!(t.write_bytes(&[0; 25]).is_err());
    t.write_with(|bytes| {
        assert_eq!(bytes.len(), 24);
        bytes.fill(2);
        Ok(())
    })
    .unwrap();
    assert_eq!(t.to_vec::<i32>().unwrap(), [0x0202_0202; 6]);
    // An error of the filling leaves the tensor as it is.
    assert!(t.write_with(|_| Err(Error::new("no data"))).is_err());
    assert_eq!(t.to_vec::<i32>().unwrap(), [0x0202_0202; 6]);
    // A view with gaps between its rows.
    let transposed = Operator::find("aten::transpose", "int")
        .unwrap()
        .call(&[Arg::Tensor(&t), Arg::Int(0), Arg::Int(1)])
        .unwrap();
    let [Value::Tensor(transposed)] = &transposed[..] else {
        panic!("expected one tensor, got {transposed:?}");
    };
    assert!(transposed.write(&[0i32; 6]).is_err());
}

#[test]
fn to_vec_rejects_other_element_type() {
    let t = Tensor::from_slice(&[1.0f32, 2.0], &[2], Device::Cpu).unwrap();
    let err = t.to_vec::<i32>().unwrap_err();
    assert!(err.message().contains("dtype F32"), "{err}");
}

#[test]
fn aten_add_through_dispatcher() {
    let op = Operator::find("aten::add", "Tensor").unwrap();
    assert_eq!(op.name(), "aten::add.Tensor");
    assert_eq!(
        op.schema().unwrap(),
        "aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor"
    );
    let a = Tensor::from_slice(&[1.0f32, 2.0, 3.0], &[3], Device::Cpu).unwrap();
    let b = Tensor::from_slice(&[10.0f32, 20.0, 30.0], &[3], Device::Cpu).unwrap();
    let out = op
        .call(&[Arg::Tensor(&a), Arg::Tensor(&b), Arg::Int(2)])
        .unwrap();
    assert_eq!(
        single_tensor(out).to_vec::<f32>().unwrap(),
        [21.0, 42.0, 63.0]
    );
}

#[test]
fn shallow_clone_shares_storage() {
    let a = Tensor::from_slice(&[1i64, 2, 3], &[3], Device::Cpu).unwrap();
    let alias = a.shallow_clone().unwrap();
    let ones = Tensor::from_slice(&[1i64, 1, 1], &[3], Device::Cpu).unwrap();
    let add_ = Operator::find("aten::add_", "Tensor").unwrap();
    add_.call(&[Arg::Tensor(&alias), Arg::Tensor(&ones), Arg::Int(1)])
        .unwrap();
    assert_eq!(a.to_vec::<i64>().unwrap(), [2, 3, 4]);
}

#[test]
fn int_list_and_string_arguments_reach_the_operator() {
    let a = Tensor::from_slice(&[1i32, 2, 3, 4, 5, 6], &[2, 3], Device::Cpu).unwrap();
    let reshape = Operator::find("aten::reshape", "").unwrap();
    let r = single_tensor(
        reshape
            .call(&[Arg::Tensor(&a), Arg::IntList(&[3, 2])])
            .unwrap(),
    );
    assert_eq!(r.sizes().unwrap(), [3, 2]);

    let div = Operator::find("aten::div", "Tensor_mode").unwrap();
    let x = Tensor::from_slice(&[-7.0f32, 7.0], &[2], Device::Cpu).unwrap();
    let y = Tensor::from_slice(&[2.0f32, 2.0], &[2], Device::Cpu).unwrap();
    let q = single_tensor(
        div.call(&[Arg::Tensor(&x), Arg::Tensor(&y), Arg::Str("floor")])
            .unwrap(),
    );
    assert_eq!(q.to_vec::<f32>().unwrap(), [-4.0, 3.0]);
}

#[test]
fn scalar_returns_are_converted() {
    let a = Tensor::from_slice(&[1.0f32, 2.0], &[2], Device::Cpu).unwrap();
    let is_nonzero = Operator::find("aten::is_nonzero", "").unwrap();
    let one = Tensor::from_slice(&[3.0f32], &[1], Device::Cpu).unwrap();
    match is_nonzero.call(&[Arg::Tensor(&one)]).unwrap().as_slice() {
        [Value::Bool(true)] => {}
        other => panic!("expected [Bool(true)], got {other:?}"),
    }
    let size = Operator::find("aten::size", "int").unwrap();
    match size
        .call(&[Arg::Tensor(&a), Arg::Int(0)])
        .unwrap()
        .as_slice()
    {
        [Value::Int(2)] => {}
        other => panic!("expected [Int(2)], got {other:?}"),
    }
}

#[test]
fn tensor_list_returns_are_converted() {
    let a = Tensor::from_slice(&[1i64, 2, 3, 4, 5, 6], &[3, 2], Device::Cpu).unwrap();
    let unbind = Operator::find("aten::unbind", "int").unwrap();
    let returned = unbind.call(&[Arg::Tensor(&a), Arg::Int(0)]).unwrap();
    let [Value::TensorList(rows)] = returned.as_slice() else {
        panic!("expected one tensor list, got {returned:?}");
    };
    let rows: Vec<Vec<i64>> = rows.iter().map(|r| r.to_vec::<i64>().unwrap()).collect();
    assert_eq!(rows, [[1, 2], [3, 4], [5, 6]]);
}

#[test]
fn boxed_call_requires_every_argument() {
    let op = Operator::find("aten::add", "Tensor").unwrap();
    let a = Tensor::from_slice(&[1.0f32], &[1], Device::Cpu).unwrap();
    let err = op.call(&[Arg::Tensor(&a), Arg::Tensor(&a)]).unwrap_err();
    assert!(err.message().contains("expects 3 arguments"), "{err}");
}

#[test]
fn unknown_operator_is_an_error() {
    let err = Operator::find("_C::operator_that_does_not_exist", "").unwrap_err();
    assert!(err.message().contains("operator not registered"), "{err}");
}

#[test]
fn libtorch_errors_become_rust_errors() {
    let op = Operator::find("aten::add", "Tensor").unwrap();
    let a = Tensor::from_slice(&[1.0f32, 2.0], &[2], Device::Cpu).unwrap();
    let b = Tensor::from_slice(&[1.0f32, 2.0, 3.0], &[3], Device::Cpu).unwrap();
    let err = op
        .call(&[Arg::Tensor(&a), Arg::Tensor(&b), Arg::Int(1)])
        .unwrap_err();
    assert!(err.message().starts_with("aten::add.Tensor: "), "{err}");
    assert!(err.message().contains("must match"), "{err}");
}

#[test]
fn list_device_and_dtype_arguments_reach_the_operator() {
    let a = Tensor::from_slice(&[1i64, 2, 3, 4], &[2, 2], Device::Cpu).unwrap();
    let b = Tensor::from_slice(&[5i64, 6], &[1, 2], Device::Cpu).unwrap();
    // aten::cat(Tensor[] tensors, int dim=0)
    let cat = Operator::find("aten::cat", "").unwrap();
    let c = single_tensor(
        cat.call(&[Arg::TensorList(&[&a, &b]), Arg::Int(0)])
            .unwrap(),
    );
    assert_eq!(c.sizes().unwrap(), [3, 2]);
    assert_eq!(c.to_vec::<i64>().unwrap(), [1, 2, 3, 4, 5, 6]);

    // aten::index.Tensor(Tensor self, Tensor?[] indices): c[:, [1, 0]]
    let idx = Tensor::from_slice(&[1i64, 0], &[2], Device::Cpu).unwrap();
    let index = Operator::find("aten::index", "Tensor").unwrap();
    let picked = single_tensor(
        index
            .call(&[
                Arg::Tensor(&c),
                Arg::OptionalTensorList(&[None, Some(&idx)]),
            ])
            .unwrap(),
    );
    assert_eq!(picked.to_vec::<i64>().unwrap(), [2, 1, 4, 3, 6, 5]);

    // aten::to.device(Tensor self, Device device, ScalarType dtype, bool non_blocking,
    //                 bool copy, MemoryFormat? memory_format)
    let to = Operator::find("aten::to", "device").unwrap();
    let f = single_tensor(
        to.call(&[
            Arg::Tensor(&c),
            Arg::Device(Device::Cpu),
            Arg::ScalarType(DType::F32),
            Arg::Bool(false),
            Arg::Bool(false),
            Arg::None,
        ])
        .unwrap(),
    );
    assert_eq!(f.dtype().unwrap(), DType::F32);
    assert_eq!(f.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    // aten::upsample_nearest1d.vec(Tensor input, SymInt[]? output_size, float[]? scale_factors)
    let up = Operator::find("aten::upsample_nearest1d", "vec").unwrap();
    let x = Tensor::from_slice(&[1.0f32, 2.0], &[1, 1, 2], Device::Cpu).unwrap();
    let y = single_tensor(
        up.call(&[Arg::Tensor(&x), Arg::None, Arg::DoubleList(&[2.0])])
            .unwrap(),
    );
    assert_eq!(y.to_vec::<f32>().unwrap(), [1.0, 1.0, 2.0, 2.0]);

    // aten::native_layer_norm_backward(..., bool[3] output_mask): only the
    // first output is requested, the others come back as None.
    let lnb = Operator::find("aten::native_layer_norm_backward", "").unwrap();
    let go = Tensor::from_slice(&[1.0f32, 1.0], &[1, 2], Device::Cpu).unwrap();
    let inp = Tensor::from_slice(&[1.0f32, 3.0], &[1, 2], Device::Cpu).unwrap();
    let mean = Tensor::from_slice(&[2.0f32], &[1, 1], Device::Cpu).unwrap();
    let rstd = Tensor::from_slice(&[1.0f32], &[1, 1], Device::Cpu).unwrap();
    let out = lnb
        .call(&[
            Arg::Tensor(&go),
            Arg::Tensor(&inp),
            Arg::IntList(&[2]),
            Arg::Tensor(&mean),
            Arg::Tensor(&rstd),
            Arg::None,
            Arg::None,
            Arg::BoolList(&[true, false, false]),
        ])
        .unwrap();
    assert_eq!(out.len(), 3);
    assert!(matches!(out[0], Value::Tensor(_)));
    assert!(matches!(out[1], Value::None));
    assert!(matches!(out[2], Value::None));
}
