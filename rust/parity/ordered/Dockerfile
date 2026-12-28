# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# A reference that repeats itself (build.sh): the image of v0.3.8 with the
# fork's own patch humming-stream-k-order.patch, which v0.3.8 applies to its
# Nemo image only. Without it, Humming's kernels add the FP16 partial sums of
# a tile that is split four times or more in the order in which the GPU's
# blocks happen to finish.
ARG REFERENCE
FROM ${REFERENCE}
COPY humming-stream-k-order.patch /
RUN site=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])') \
 && patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /humming-stream-k-order.patch
