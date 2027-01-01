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
in the headers the kernels include), so 20 of the 25 cubins are others than
those that 0.3.5-post8 loaded. The other 5 are the same. The names of the
directories stay the hashes of 0.3.5-post8.

The 25 kernels and their cubins are the same as in the route
`dflash2-fp8kv-1x1M-text-image`, in all modes.

`moe-tables.json` holds the reference's MoE dispatch tables (w13, w2,
process_input) with the kernels as hashes. `kernels-aot/humming/moe_tables.py`
read them in mode `parity` from the tape run `p5-b2-tape4x` (scenario `multi-short`, both
ranks, 17 steps with up to four requests per step) and
checked them with `--add` against the recordings c13, c18, c23 and c28 of
the four modes with DFlash2 (1200 calls each, the same tables). The tables are
the same as in the route `dflash2-fp8kv-1x1M-text-image`: Humming builds them
at startup per layer, independent of the number of requests. `build.py`
copies the file into the output.
