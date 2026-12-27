# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Simulated TP4 of the parity reference (Phase 4, building block 8): four ranks on
# two GPUs, two ranks per GPU, in the server container of the parity fork
# copy (launcher opt-in parity/allow_sim_tp4.sh). Loaded in every Python
# process of the container, by parity/run_sim_tp4.sh as module `rp_simtp`.
#
# Two changes, both after the reference has executed the module they patch:
#   - vllm.config.parallel: ParallelConfig.get_local_gpu_index maps rank r to
#     GPU r % <visible GPUs>, so ranks 0 and 2 share GPU 0, ranks 1 and 3
#     GPU 1. The DCP pairs (0, 1) and (2, 3) each span both GPUs.
#   - vllm.platforms.cuda: the device communicator of a group whose ranks
#     share a GPU is SimCommunicator below; every other group (the DCP pairs)
#     keeps the reference's CudaCommunicator with NCCL. NCCL refuses two
#     ranks of one communicator on one GPU.
#
# SimCommunicator computes like the port's test communicator
# (rust/crates/vllm-sys/src/sim_tp.rs): every rank copies its tensor to the
# host, the ranks exchange the bytes over the group's Gloo CPU group, and
# every rank copies all parts back to its device.
#   - all_reduce: the sum ((x0 + x1) + x2) + x3 in rank order with aten::add
#     on the device;
#   - all_gather: the parts in rank order, then the reference's own reshape;
#   - reduce_scatter, gather, broadcast likewise from the exchanged parts.
# NCCL's order on four real GPUs depends on its algorithm, so this is not the
# reference's TP4 arithmetic; it is the same arithmetic in reference and port.
#
# Test-time only; the Rust runtime does not use Python.
import importlib.abc
import importlib.machinery
import os
import sys

_CUDA_COMMUNICATOR = "vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator"


def make_communicator(cpu_group, device=None, device_group=None, unique_name="", **kwargs):
    """The device communicator of one group: CudaCommunicator unless two of
    its ranks share a GPU. Every rank of the group calls this together."""
    import torch.distributed as dist

    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator

    index = -1 if device is None or device.index is None else int(device.index)
    devices = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(devices, index, group=cpu_group)
    if len(set(devices)) == len(devices):
        return CudaCommunicator(cpu_group, device, device_group, unique_name, **kwargs)
    print(f"rp_simtp: group {unique_name} on devices {devices}: host collectives",
          file=sys.stderr, flush=True)
    return _sim_class()(cpu_group, device, device_group, unique_name, **kwargs)


_SIM = None


def _sim_class():
    global _SIM
    if _SIM is not None:
        return _SIM
    import torch
    import torch.distributed as dist

    from vllm.distributed.device_communicators.base_device_communicator import (
        DeviceCommunicatorBase,
    )

    class SimCommunicator(DeviceCommunicatorBase):
        def _exchange(self, input_):
            """Every rank's `input_` (same shape and dtype), in rank order, on
            this rank's device."""
            host = input_.detach().contiguous().cpu()
            if host.numel() == 0:
                return [input_.new_empty(input_.shape) for _ in range(self.world_size)]
            flat = host.reshape(-1).view(torch.uint8)
            parts = [torch.empty_like(flat) for _ in range(self.world_size)]
            dist.all_gather(parts, flat, group=self.cpu_group)
            return [p.view(input_.dtype).reshape(input_.shape).to(input_.device) for p in parts]

        def all_reduce(self, input_):
            parts = self._exchange(input_)
            out = parts[0]
            for part in parts[1:]:
                out = torch.add(out, part)
            return out

        def _gather_dim0(self, input_):
            return torch.cat(self._exchange(input_), dim=0)

        def all_gather(self, input_, dim=-1):
            if dim < 0:
                dim += input_.dim()
            input_size = input_.size()
            output_tensor = self._gather_dim0(input_)
            output_tensor = output_tensor.reshape((self.world_size,) + input_size)
            output_tensor = output_tensor.movedim(0, dim)
            return output_tensor.reshape(
                input_size[:dim] + (self.world_size * input_size[dim],) + input_size[dim + 1:]
            )

        def all_gatherv(self, input_, dim=0, sizes=None):
            if sizes is not None and len(set(sizes)) != 1:
                raise NotImplementedError("rp_simtp: all_gatherv with unequal sizes")
            if isinstance(input_, list):
                return [self.all_gather(t, dim) for t in input_]
            return self.all_gather(input_, dim)

        def reduce_scatter(self, input_, dim=-1):
            if dim < 0:
                dim += input_.dim()
            input_tensor = input_.movedim(0, dim).contiguous()
            chunk = input_tensor.shape[0] // self.world_size
            total = self.all_reduce(input_tensor)
            mine = total[self.rank_in_group * chunk:(self.rank_in_group + 1) * chunk]
            return mine.movedim(0, dim).contiguous()

        def reduce_scatterv(self, input_, dim=-1, sizes=None):
            if sizes is not None and len(set(sizes)) != 1:
                raise NotImplementedError("rp_simtp: reduce_scatterv with unequal sizes")
            return self.reduce_scatter(input_, dim)

        def gather(self, input_, dst=0, dim=-1):
            if dim < 0:
                dim += input_.dim()
            parts = self._exchange(input_)
            return torch.cat(parts, dim=dim) if self.rank_in_group == dst else None

        def broadcast(self, tensor, src=0):
            tensor.copy_(self._exchange(tensor)[src])
            return tensor

        def send(self, tensor, dst=None):
            raise NotImplementedError("rp_simtp: send")

        def recv(self, size, dtype, src=None):
            raise NotImplementedError("rp_simtp: recv")

    _SIM = SimCommunicator
    return _SIM


def _install_parallel(module) -> None:
    import torch

    config = module.ParallelConfig
    original = config.get_local_gpu_index

    def get_local_gpu_index(self, local_rank, dp_local_rank=None):
        index = original(self, local_rank, dp_local_rank)
        return index % torch.cuda.device_count()

    config.get_local_gpu_index = get_local_gpu_index


def _install_platform(module) -> None:
    platform = module.CudaPlatformBase
    platform.get_device_communicator_cls = classmethod(lambda cls: "rp_simtp.make_communicator")


_AFTER_IMPORT = {
    "vllm.config.parallel": _install_parallel,
    "vllm.platforms.cuda": _install_platform,
}


class _AfterImportFinder(importlib.abc.MetaPathFinder):
    """Runs the hook of a module in _AFTER_IMPORT once the module has executed."""

    def find_spec(self, name, path, target=None):
        install = _AFTER_IMPORT.pop(name, None)
        if install is None:
            return None
        if not _AFTER_IMPORT:
            sys.meta_path.remove(self)
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_and_install(module):
            exec_module(module)
            install(module)

        spec.loader.exec_module = exec_and_install
        return spec


if os.environ.get("RUSTPORT_TRACE_DIR"):
    sys.meta_path.insert(0, _AfterImportFinder())
