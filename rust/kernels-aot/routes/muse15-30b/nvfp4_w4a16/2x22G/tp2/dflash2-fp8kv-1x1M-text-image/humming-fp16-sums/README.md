# Humming kernels of the route that add up in FP16

The same layers as in [`humming/`](../humming/README.md), from the same image
`vllm-2080ti-ordered:0.3.8-vllm0.34.0`, but with Humming's own switch
`VLLM_HUMMING_USE_F16_ACCUM=1`. No recipe of the original sets it. The port
uses these kernels only with `--fp16-sums` (launcher: `FP16_SUMS=1`): prompts
are read in about three quarters of the time, a little less exactly
(`docs/rust-port/FINDINGS-KERNELS.md`, sections 7 and 12).

The files mean what they mean in `humming/`, and `kernels-aot/build.sh` builds
and checks them in the same way. Captured with `kernels-aot/capture/capture.sh`
on ki-rig on 2026-12-29 (run c55, mode `fast`, with DFlash2 drafts). All 78
kernels are other ones than those of `humming/`; `shims/` is the same.
