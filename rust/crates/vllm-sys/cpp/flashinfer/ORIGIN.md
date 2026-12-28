# Origin of these files

The three `.in` files are output of FlashInfer 0.7.3
(github.com/flashinfer-ai/flashinfer, Copyright (c) 2023-2025 by FlashInfer
team, Apache-2.0): `batch_prefill_customize_config.jinja`,
`batch_prefill_paged_kernel_inst.jinja` and
`batch_prefill_ragged_kernel_inst.jinja`, rendered by the reference (fork
v0.3.8) for Muse Glimmer's attention with an FP16 query and FP8 KV. The mask
mode and `use_swa` are left open as `@MASK_MODE@` and `@USE_SLIDING_WINDOW@`.

They carry no license header of their own because `../CMakeLists.txt` checks
that each filled-in file has the SHA-256 of the file in the reference's
FlashInfer cache.
