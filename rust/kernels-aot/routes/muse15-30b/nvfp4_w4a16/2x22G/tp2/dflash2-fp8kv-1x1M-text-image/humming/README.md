# Humming kernels of the route

humming-kernels 0.1.20 (Humming contributors, github.com/vllm-project/humming,
Apache-2.0) generated the files `kernels/<hash>/kernel.cu` and `shims/*` in
the image `vllm-2080ti-ordered:0.3.8-vllm0.34.0` at the start of the route,
with the fork's patch `docker/sm75/patches/nemo/humming-stream-k-order.patch`
(v0.3.8) applied. They are present unchanged: NVRTC receives them byte for
byte, and `<hash>` is Humming's hash over source text, flags and header state.

Per kernel:

- `cmdline.json`: the `nvrtc_compile` call that Humming executed.
- `patches.json`: the `patch_cubin` modes; the route uses none.
- `runtime.json`: the Humming kernel objects that load the cubin. In addition
  class, fields and the modes and phases of the capture.

`expected.jsonl` holds SHA-256 and size of the cubins that the reference
loaded. `kernels-aot/humming/build.py` builds from it without a GPU and checks
against these values.

`dense-tables.json`: the tables of `HummingLinearKernel` per layer shape, per
rank (N outputs, K inputs). `kernels-aot/humming/moe_tables.py` read them from
the op tapes of c50. The model has no MoE layers.

| N × K | Layers | Rows |
|---|---|---|
| 2048 × 6656 | attention `gate_proj` | 15 |
| 2304 × 6656 | attention `qkv_proj` | 17 |
| 3072 × 6656 | draft: attention `qkv_proj` | 20 |
| 6656 × 2048 | attention `o_proj`, also of the draft | 43 |
| 6656 × 9984 | MLP `down_proj`, also of the draft | 43 |
| 6656 × 33280 | draft: `fc` | 43 |
| 19968 × 6656 | MLP `gate_up_proj`, also of the draft | 46 |
| 101120 × 6656 | `lm_head`, shared with the draft | 10 |
