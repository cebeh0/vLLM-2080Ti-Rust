# Humming kernels of the route

humming-kernels 0.1.20 (Humming contributors, github.com/vllm-project/humming,
Apache-2.0) generated the files `kernels/<hash>/kernel.cu` and `shims/*` in
the reference image `vllm-2080ti:0.3.5-post8-vllm0.34.0` at the start of the
route. They are present unchanged: NVRTC receives them byte for byte, and
`<hash>` is Humming's hash over source text, flags and header state.

Per kernel:

- `cmdline.json`: the `nvrtc_compile` call that Humming executed.
- `patches.json`: the `patch_cubin` modes, in the reference's order, with the
  number of changed sites.
- `runtime.json`: the Humming kernel objects that load the cubin. In addition
  class, fields and the modes and phases of the capture.

`expected.jsonl` holds SHA-256 and size of the cubins.
`kernels-aot/humming/build.py` builds from it without a GPU and checks against
these values. They are from the image `vllm-2080ti:0.3.10-vllm0.34.0`. It adds
up partial sums of Stream-K in a fixed order (`humming-stream-k-order.patch`,
in the headers the kernels include), so 53 of the 59 cubins are others than
those that 0.3.5-post8 loaded. The other 6 are the same. The names of the
directories stay the hashes of 0.3.5-post8.

All GEMM kernels of the route compute with uint4 weights (offset binary, code
0 is −8), FP16 activations and FP16 group scales over 128 inputs, without a
zero point and without a second scale. In addition there are:
- `weight_repack_nk` for 4 bit, as in the NVFP4 route;
- the check kernel of `convert_symmetric_integer_weight` (uint4 to
  float4e0m3, checking only). No layer is converted: every one contains the
  code −8. The port aborts if a layer does not contain it.

`kernels-aot/humming/moe_tables.py` read the tables from the op tapes of the
tape run `p3-tape-int4`: mode `parity`, all layers, prefill and decode, four
prompts (6800 MoE calls). With `--add` they are checked against the
recordings c16, c21, c26 and c31 of the four modes with DFlash2 (2000 calls
each, the same tables). `build.py` copies both files into the output.
- `moe-tables.json`: w13, w2 and process_input of the MoE layers. Unlike in
  the NVFP4 routes, Stream-K stays in the tables. vLLM turns it off only when
  the w2 GEMM applies the router weights, and only the NVFP4 oracle forces
  that.
- `dense-tables.json`: the tables of `HummingLinearKernel` per layer shape,
  per rank (N outputs, K inputs):

  | N × K | Layers | Rows |
  |---|---|---|
  | 2048 × 2048 | GDN `out_proj`, QSA `o_proj` | 16 |
  | 4608 × 2048 | QSA `qkv_proj` | 31 |
  | 6144 × 2048 | GDN `in_proj_qkvz` | 39 |

  The tables have more than 16 rows. The tape hook therefore records the
  `configs` of the Humming calls in full
  (`rust/parity/tape/sitecustomize.py`).
