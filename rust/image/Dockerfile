# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# The port's runtime image: no base image, so no Python, no compiler and no
# shell. build.sh makes the three archives with collect.py and calls this.
#
# It holds NVIDIA's CUDA libraries from the reference image: for the machine it
# was built on, not for publishing.
FROM scratch

# From what changes least to what changes most.
ADD libraries.tar /
ADD kernels.tar /
ADD server.tar /

# HOME: libcuda wants a directory it can write to.
# NVIDIA_*: as the reference image has them, but for the older drivers that
# need its compatibility libraries.
ENV LD_LIBRARY_PATH=/opt/rustport/lib \
    RUSTPORT_LIBRARIES=/opt/rustport/lib \
    RUSTPORT_KERNELS=/opt/rustport/kernels \
    HOME=/tmp \
    NVIDIA_REQUIRE_CUDA=cuda>=13.0 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

USER 65534:65534
ENTRYPOINT ["/opt/rustport/bin/rustport-server"]
