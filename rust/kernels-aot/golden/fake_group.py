# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""One process that stands for a rank of several, for recordings of the
reference that need no other rank: `fake_group` makes a model-parallel group of
one process answer as rank RANK of its ranks, and every collective of it raises,
so a path that needed another rank fails instead of reducing over one.

Test-time only; the Rust runtime does not use Python.
"""

COLLECTIVES = (
    "all_reduce", "_all_reduce_out_place", "all_gather", "_all_gather_out_place",
    "all_gatherv", "reduce_scatter", "reduce_scatterv", "reduce_scatterv_into_output",
    "_reduce_scatter_out_place", "gather", "broadcast", "broadcast_object",
    "broadcast_object_list", "broadcast_tensor_dict", "send", "recv", "send_object",
    "recv_object", "isend_object", "send_tensor_dict", "isend_tensor_dict",
    "recv_tensor_dict", "irecv_tensor_dict", "barrier", "cpu_all_reduce_",
)


def fake_group(group, ranks, rank, name):
    """Makes a one-process GroupCoordinator stand for `rank` of `ranks`."""
    group.ranks = list(ranks)
    group.world_size = len(ranks)
    group.rank = rank
    group.rank_in_group = group.ranks.index(rank)

    def refuse(method):
        def call(*args, **kwargs):
            raise RuntimeError(f"collective {name}.{method} of a faked group")
        return call

    for method in COLLECTIVES:
        if hasattr(group, method):
            setattr(group, method, refuse(method))
