# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Op tape of the reference forward pass (parity, Phase 2).
#
# Loaded as `sitecustomize` through PYTHONPATH in every Python process of the
# reference container (the trace copy of the fork, docs/rust-port/phase0/
# prepare_trace_fork.sh, puts $RUSTPORT_TRACE_DIR/site on PYTHONPATH). Only the
# worker processes record: the hook wraps GPUModelRunner.execute_model and
# sample_tokens of vllm.v1.worker.gpu.model_runner right after that module has
# executed.
#
# Recording is armed by the client through $RUSTPORT_TRACE_DIR/TAPE, a JSON
# object {"label": str, "skip": int, "steps": int, "dump": bool, "dump_topk": bool,
# "values": bool, "states": bool, "dump_only": [module name, ...]}.
# For every new label each worker passes over `skip` calls of execute_model and
# records the next `steps` calls (with the sample_tokens call that follows
# each); steps are numbered from 1 including the skipped ones, into
#   tape/<label>/rank<r>/step<k>.jsonl      one event per line, in call order:
#     enter/exit  nn.Module forward of the model, by qualified name
#     op          every dispatcher op (aten, vLLM custom ops, Humming,
#                 custom all-reduce, c10d), with the ops inside custom ops
#                 whose kernel is a Python function registered through
#                 torch.library.Library.impl (vLLM's direct_register_custom_op):
#                 for those the mode calls the Python function itself, with
#                 the mode active. Ops with C++ kernels run without the mode
#                 (re-entering it for the same op would recurse forever)
#     triton      every Triton launch (CudaLauncher.__call__): kernel name,
#                 grid, arguments
#     ext         calls into Python extension modules of the vllm and
#                 flashinfer packages that bypass the dispatcher (pybind11
#                 fork kernels, TVM-FFI FlashInfer functions), and the plan and
#                 the launch of FlashInfer's paged attention (Muse Glimmer)
#                 The norm of Muse Glimmer's layers, which the reference calls
#                 without its module, is recorded as that module's enter/exit.
#                 So is a linear layer with INT4 weights that gets its input
#                 quantized; the kernels of its library are events w4a8.<name>
#     plan        first line of an execute_model step: the scheduler output
#                 (new requests with prompt, sampling parameters and blocks
#                 per KV-cache group, cached requests with new blocks, tokens
#                 per request, finished requests, blocks to zero, copies;
#                 images of new requests, images to embed and to drop)
#     slots       last line of it: the runner's slot of each request of the
#                 step (req_states.req_id_to_index)
#     accept      (step<k>.sample) with speculative decoding: per request of
#                 the batch, in its order, the tokens computed before the step,
#                 the tokens and drafts of the step, their input ids, the
#                 token ids sampled and the drafts rejected
#     states      (step<k>.sample) with "states" in TAPE: per request the
#                 GDN and PLE states the next step starts from, as SHA-256
#                 (_states_event)
#   tape/<label>/rank<r>/step<k>.trace.json   torch profiler trace (CPU ops
#                 with shapes, CUDA kernels with grid and block)
#     topk        every block selection of the Qwen4 QSA indexer
#                 (qsa_indexer._topk, torch.ops._C.persistent_topk on SM75)
#   tape/<label>/rank<r>/step<k>/<n>-<module>.safetensors  with "dump": the
#                 tensors a module returned (out.0, out.1, ...; out.1.0, ... of
#                 a list among them, as the DFlash states of the text model),
#                 event n; with "dump_only", only for the modules it names
#   tape/<label>/rank<r>/step<k>/<n>-qsa_topk.safetensors  with "dump" or
#                 "dump_topk" (without the module outputs, for long prompts): the
#                 selection of topk event n (block_indices, visible_blocks).
#                 It is not deterministic above the indexer budget
#                 (docs/rust-port/FINDINGS-PHASE2.md); the Rust forward replays
#                 it to compare the rest of the sparse path exactly
#   tape/<label>/rank<r>/step<k>.sample/<n>-draft.<name>.safetensors  with
#                 "draft": the DFlash2 draft model (speculator.model): the
#                 tensors each of its modules returned, and of the steps
#                 between them (_DRAFT_SPANS) also the inputs (in.<name>)
# With "draft": true in TAPE, the first recorded sampling also writes
# weights-draft/rank<r>.jsonl and modules-draft/rank<r>.jsonl, as below for the
# draft model, with the tensors and bounds it derives from its weights.
# With "weights": true in TAPE, the first recorded step also writes
#   weights/rank<r>.jsonl   every parameter and buffer with its SHA-256
#   modules/rank<r>.jsonl   every module with class and plain attributes
# Tensors are summarized as shape, strides, dtype, device, storage offset and
# 16-byte alignment; with "values", integer tensors of at most 64 elements
# also carry their values (a device sync, so only for analysis runs).
#
# Test-time only; the Rust runtime does not use Python.
import importlib.abc
import importlib.machinery
import inspect
import json
import os
import sys
import threading

_DIR = os.environ.get("RUSTPORT_TRACE_DIR")
_LOCK = threading.Lock()


class _State:
    label = None          # label currently armed in this process
    skip = 0              # execute_model calls to pass over before recording
    remaining = 0         # execute_model calls still to record for it
    step = 0              # index of the step being recorded
    active = None         # _Recorder of the running step, if any
    pair_open = False     # the last execute_model call was recorded
    sched = None          # its scheduler output


def _read_control():
    try:
        with open(os.path.join(_DIR, "TAPE")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _summ(x, values):
    import torch

    if isinstance(x, torch.Tensor):
        d = {"T": list(x.shape), "s": list(x.stride()), "dt": str(x.dtype).replace("torch.", ""),
             "dev": x.device.type, "off": x.storage_offset()}
        if x.device.type == "cuda":
            d["a16"] = x.data_ptr() % 16 == 0
        small_int = not x.is_floating_point() and not x.is_complex() and x.numel() <= 64
        if small_int and (x.device.type == "cpu" or values):
            d["v"] = x.tolist()
        elif x.device.type == "cpu" and x.numel() <= 16:
            d["v"] = x.tolist()
        return d
    if isinstance(x, (list, tuple)):
        return [_summ(v, values) for v in x]
    if isinstance(x, dict):
        return {str(k): _summ(v, values) for k, v in x.items()}
    if x is None or isinstance(x, (bool, int, float)):
        return x
    if isinstance(x, str):
        return x if len(x) <= 400 else x[:400] + "..."
    if isinstance(x, (torch.dtype, torch.device, torch.memory_format, torch.layout)):
        return str(x)
    return f"<{type(x).__module__}.{type(x).__qualname__}>"


class _Recorder:
    def __init__(self, label, rank, step, dump, values, names, dump_topk=False, dump_only=()):
        self.dir = os.path.join(_DIR, "tape", label, f"rank{rank}")
        os.makedirs(self.dir, exist_ok=True)
        self.step = step
        self.f = open(os.path.join(self.dir, f"step{step}.jsonl"), "w")
        self.dump = dump
        self.dump_only = frozenset(dump_only)
        self.dump_topk = dump or dump_topk
        self.states = False
        self.draft = False
        self.open_modules = []
        self.values = values
        self.names = names
        self.n = 0
        self.depth = 0

    def event(self, kind, name, **fields):
        rec = {"i": self.n, "d": self.depth, "k": kind, "name": name, **fields}
        self.n += 1
        self.f.write(json.dumps(rec, default=repr) + "\n")
        return rec["i"]

    def summ(self, x):
        return _summ(x, self.values)

    def dumps(self, name):
        """Whether the outputs of module `name` are dumped."""
        return self.dump or name in self.dump_only or (self.draft and name.startswith("draft."))

    def save(self, i, name, tensors):
        """`tensors` by key as the dump of event `i`."""
        from safetensors.torch import save_file

        d = os.path.join(self.dir, f"step{self.step}")
        os.makedirs(d, exist_ok=True)
        save_file({k: t.detach().contiguous().cpu().clone() for k, t in tensors.items()},
                  os.path.join(d, f"{i:06d}-{name}.safetensors"))

    def close(self):
        self.f.close()


# (schema name, overload name) -> {dispatch key: Python kernel} registered
# through torch.library.Library.impl, filled from the moment torch.library
# executes. Fake/Meta kernels arrive here too (Library._register_fake), so the
# mode only takes the kernels of _PY_KERNEL_KEYS, in that order.
_PY_KERNELS = {}
_PY_KERNEL_KEYS = ("CUDA", "CompositeExplicitAutograd", "CompositeImplicitAutograd")


def _install_library_recorder(module) -> None:
    impl = module.Library.impl

    def recording_impl(self, op_name, fn, dispatch_key="", *args, **kwargs):
        name = op_name if isinstance(op_name, str) else getattr(op_name, "__name__", "")
        if callable(fn) and not kwargs.get("with_keyset", False):
            base, _, overload = name.partition(".")
            qualified = base if "::" in base else f"{self.ns}::{base}"
            key = dispatch_key or getattr(self, "dispatch_key", "") or "CompositeImplicitAutograd"
            _PY_KERNELS.setdefault((qualified, overload or "default"), {})[key] = fn
        return impl(self, op_name, fn, dispatch_key, *args, **kwargs)

    module.Library.impl = recording_impl


def _make_mode():
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    passthrough = {"aten", "prims"}

    class TapeMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            rec = _State.active
            name = f"{func._schema.name}.{func._overloadname}"
            summ_args = rec.summ(args)
            if (func.namespace == "humming" and args and isinstance(args[0], torch.Tensor)
                    and args[0].device.type == "cpu"):
                # The dispatch table (configs) in full: dense tables exceed
                # the 64 values _summ records.
                summ_args[0]["v"] = args[0].tolist()
            i = rec.event("op", name, args=summ_args, kwargs=rec.summ(kwargs))
            rec.depth += 1
            try:
                kernel = None
                if func.namespace not in passthrough:
                    kernels = _PY_KERNELS.get((func._schema.name, func._overloadname), {})
                    kernel = next((kernels[k] for k in _PY_KERNEL_KEYS if k in kernels), None)
                if kernel is None:
                    out = func(*args, **kwargs)
                else:
                    with self:
                        out = kernel(*args, **kwargs)
            finally:
                rec.depth -= 1
            rec.event("ret", name, of=i, out=rec.summ(out))
            return out

    return TapeMode


def _module_hooks():
    import torch
    from torch.utils._python_dispatch import _disable_current_modes

    def pre(module, inputs):
        rec = _State.active
        if rec is None:
            return
        name = rec.names.get(id(module))
        if name is None:
            return
        rec.event("enter", name, cls=type(module).__name__, inputs=rec.summ(inputs))
        rec.depth += 1
        rec.open_modules.append(name)

    def post(module, inputs, output):
        rec = _State.active
        if rec is None:
            return
        name = rec.names.get(id(module))
        if name is None:
            return
        rec.depth -= 1
        rec.open_modules.pop()
        i = rec.event("exit", name, out=rec.summ(output))
        if rec.dumps(name):
            with _disable_current_modes():
                tensors = _flat(output)
                if tensors:
                    rec.save(i, name, tensors)

    torch.nn.modules.module.register_module_forward_pre_hook(pre)
    torch.nn.modules.module.register_module_forward_hook(post)


# Packages whose extension modules (.so) are wrapped: their functions bypass
# the dispatcher (pybind11), so TorchDispatchMode does not see them.
_EXT_PACKAGES = ("vllm", "flashinfer", "humming", "vllm_sm75_flashqla",
                 "flash_qla_legacy_gdn", "qwen4_sm75_gdn")
# Packages whose plain Python functions are wrapped as well (launch wrappers
# around kernels that are not torch ops).
_PY_PACKAGES = ("flashinfer", "humming", "vllm_sm75_flashqla")


def _wrap_extension_modules():
    """Wraps the functions of loaded extension modules that bypass the dispatcher."""
    import types

    for mod_name, mod in list(sys.modules.items()):
        if mod is None or getattr(mod, "_rustport_wrapped", False):
            continue
        origin = getattr(mod, "__file__", None) or ""
        top = mod_name.split(".")[0]
        if top not in _EXT_PACKAGES:
            continue
        is_ext = origin.endswith(".so")
        is_py = top in _PY_PACKAGES and origin.endswith(".py")
        if not (is_ext or is_py):
            continue
        for attr in dir(mod):
            fn = getattr(mod, attr, None)
            if attr.startswith("_") or not callable(fn) or isinstance(fn, type):
                continue
            if is_py and (not isinstance(fn, types.FunctionType) or fn.__module__ != mod_name):
                continue
            setattr(mod, attr, _wrap_call(f"{mod_name}.{attr}", fn))
        mod._rustport_wrapped = True


def _wrap_call(name, fn):
    def wrapper(*args, **kwargs):
        rec = _State.active
        if rec is None:
            return fn(*args, **kwargs)
        i = rec.event("ext", name, args=rec.summ(args), kwargs=rec.summ(kwargs))
        rec.depth += 1
        try:
            out = fn(*args, **kwargs)
        finally:
            rec.depth -= 1
        rec.event("ret", name, of=i, out=rec.summ(out))
        return out

    wrapper.__wrapped__ = fn
    return wrapper


def _install_triton_launcher(driver) -> None:
    cls = driver.CudaLauncher
    call = cls.__call__

    def wrapped(self, gridX, gridY, gridZ, stream, function, kernel_metadata, launch_metadata,
                launch_enter_hook, launch_exit_hook, *args):
        rec = _State.active
        if rec is not None:
            name = launch_metadata.get()["name"] if launch_metadata is not None else "?"
            rec.event("triton", name, grid=[gridX, gridY, gridZ], args=rec.summ(args),
                      scratch=[self.global_scratch_size, self.profile_scratch_size])
        return call(self, gridX, gridY, gridZ, stream, function, kernel_metadata, launch_metadata,
                    launch_enter_hook, launch_exit_hook, *args)

    cls.__call__ = wrapped


def _install_topk_recorder(module) -> None:
    topk = module._topk

    def wrapped(logits, visible_blocks, token_topk, compress_ratio, block_indices,
                topk_workspace):
        rec = _State.active
        if rec is None:
            return topk(logits, visible_blocks, token_topk, compress_ratio, block_indices,
                        topk_workspace)
        i = rec.event("topk", "qsa_indexer._topk",
                      args=rec.summ([logits, visible_blocks, token_topk, compress_ratio,
                                     block_indices]))
        out = topk(logits, visible_blocks, token_topk, compress_ratio, block_indices,
                   topk_workspace)
        if rec.dump_topk:
            from safetensors.torch import save_file

            d = os.path.join(rec.dir, f"step{rec.step}")
            os.makedirs(d, exist_ok=True)
            save_file({"block_indices": block_indices.detach().contiguous().cpu(),
                       "visible_blocks": visible_blocks.detach().contiguous().cpu()},
                      os.path.join(d, f"{i:06d}-qsa_topk.safetensors"))
        return out

    module._topk = wrapped


def _flat(output, prefix="out"):
    """The tensors of a function's output by position, those of a list or
    tuple in it by theirs."""
    import torch

    tensors = {}
    for k, t in enumerate(output if isinstance(output, (tuple, list)) else (output,)):
        parts = [(f"{prefix}.{k}", t)]
        if isinstance(t, (tuple, list)):
            parts = [(f"{prefix}.{k}.{j}", x) for j, x in enumerate(t)]
        tensors.update((key, x) for key, x in parts if isinstance(x, torch.Tensor))
    return tensors


def _dflash_inputs(a):
    """The inputs of prepare_dflash_inputs: what the target's step left."""
    import torch

    batch, n = a["input_batch"], a["num_reqs_override"]
    return {
        "in.positions": batch.positions[:batch.num_tokens],
        "in.query_start_loc": batch.query_start_loc[:n + 1],
        "in.num_scheduled_tokens": torch.as_tensor(batch.num_scheduled_tokens[:n]),
        "in.idx_mapping": batch.idx_mapping[:n],
        "in.num_sampled": a["num_sampled"][:n],
        "in.num_rejected": a["num_rejected"][:n],
        "in.last_sampled": a["last_sampled"],
        "in.next_prefill_tokens": a["next_prefill_tokens"],
        "in.temperature": a["input_temperature"],
        "in.seeds": a["input_seeds"],
        "in.block_table": a["block_table"][:n],
    }


def _dflash_prepared(a, _out):
    """The buffers it wrote; of the context's only the step's rows, as the
    rest is left from earlier steps."""
    buffers, tokens = a["input_buffers"], a["input_batch"].num_tokens
    return {
        "out.input_ids": buffers.input_ids,
        "out.positions": buffers.positions,
        "out.is_padding": buffers.is_padding,
        "out.query_start_loc": buffers.query_start_loc,
        "out.seq_lens": buffers.seq_lens,
        "out.query_slot_mapping": a["query_slot_mapping"],
        "out.context_positions": a["context_positions"][:tokens],
        "out.context_slot_mapping": a["context_slot_mapping"][:tokens],
        "out.sample_indices": a["sample_indices"],
        "out.sample_pos": a["sample_pos"],
        "out.sample_idx_mapping": a["sample_idx_mapping"],
    }


def _walked(a, _out):
    n = a["num_reqs"]
    return {"out.draft_tokens": a["draft_tokens"][:n], "out.scores": a["self"].scores[:n]}


_DFLASH = "vllm.model_executor.models.qwen3_dflash"
_DFLASH2 = "vllm.model_executor.models.qwen3_dflash2"
_SM75 = "vllm.model_executor.models.dflash2_sm75"
_SPEC = "vllm.v1.worker.gpu.spec_decode"
def _install_batch_prefill(module) -> None:
    """Records the calls of FlashInfer's batch attention modules: the plan on
    the host and the launch. The wrapper classes take the functions from here."""
    import functools
    import types

    get = module.get_batch_prefill_module

    @functools.cache
    def recording(*args):
        found = vars(get(*args))
        return types.SimpleNamespace(**{
            k: _wrap_call(f"flashinfer.batch_prefill.{k}", v) if callable(v) else v
            for k, v in found.items()})

    module.get_batch_prefill_module = recording


def _install_muse_norm(module) -> None:
    """Records muse_fast.norm(module, x, residual) of the fork as a call of the
    norm module it is given."""
    from torch.utils._python_dispatch import _disable_current_modes

    norm = module.norm

    def recording(mod, x, r=None, y=None):
        rec = _State.active
        if rec is None:
            return norm(mod, x, r, y)
        name = rec.names[id(mod)]
        rec.event("enter", name, cls=type(mod).__name__, inputs=rec.summ([x, r]))
        out = norm(mod, x, r, y)
        i = rec.event("exit", name, out=rec.summ(out))
        if rec.dumps(name):
            with _disable_current_modes():
                rec.save(i, name, _flat(out))
        return out

    module.norm = recording


def _install_w4a8(module) -> None:
    """Records the calls into the library for Muse Glimmer's INT4 weights."""
    for name in ("quantize_activations", "norm_quantize", "silu_quantize", "gemm",
                 "fused_post_attn_norm_quant", "fused_norm_residual"):
        setattr(module, name, _wrap_call(f"w4a8.{name}", getattr(module, name)))
    peer = module.PeerAllReduce
    for name in ("run", "run_fused"):
        setattr(peer, name, _wrap_call(f"w4a8.peer_{name}", getattr(peer, name)))


def _install_fractional_q4(module) -> None:
    """Records apply_prequant(layer, codes) as a call of the linear layer. Its
    output is this rank's part where the next kernel adds the other's."""
    from torch.utils._python_dispatch import _disable_current_modes

    cls = module.MuseW4A8LinearMethod
    apply = cls.apply_prequant

    def recording(self, layer, prequant):
        rec = _State.active
        name = rec.names.get(id(layer)) if rec is not None else None
        if name is None:
            return apply(self, layer, prequant)
        rec.event("enter", name, cls=type(layer).__name__, inputs=rec.summ(prequant))
        rec.depth += 1
        out = apply(self, layer, prequant)
        rec.depth -= 1
        i = rec.event("exit", name, out=rec.summ(out),
                      pending=getattr(layer, "_w4a8_pending", None) is not None)
        if rec.dumps(name):
            with _disable_current_modes():
                rec.save(i, name, _flat(out))
        return out

    cls.apply_prequant = recording


# The steps of the DFlash2 draft that are no module calls: module, class (None
# for a function), attribute, the span's name (after the draft module the
# method belongs to, or the one that is running), and what to dump: the
# arguments by name before the call and a function of all arguments and the
# output after it (None: the output).
_DRAFT_SPANS = (
    (f"{_SPEC}.dflash.speculator", None, "prepare_dflash_inputs", "draft.inputs",
     _dflash_inputs, _dflash_prepared),
    (f"{_SPEC}.dflash.speculator", "DFlashSpeculator", "propose", "draft.propose", None, None),
    (_DFLASH, "DFlashQwen3ForCausalLM", "combine_hidden_states", "draft.combine",
     lambda a: {"in.hidden_states": a["hidden_states"]}, None),
    (_DFLASH2, "DFlash2Qwen3Model", "_normalize_context_states", "draft.context.norm", None, None),
    (_DFLASH, "DFlashQwen3Model", "_project_context_kv", "draft.context.kv", None, None),
    (_DFLASH, "DFlashQwen3Model", "_normalize_context_k", "draft.context.k_norm", None, None),
    (_DFLASH, "DFlashQwen3Model", "_apply_context_rope", "draft.context.k_rope", None,
     lambda a, _out: {"out.0": a["all_k"]}),
    (_DFLASH, "DFlashQwen3Model", "forward", "draft.model", None, None),
    (_DFLASH2, "DFlashGroupedConv", "prepare", ".prepare", None, None),
    (_DFLASH2, "DFlashGroupedConv", "finish", ".finish", None, None),
    (_SM75, None, "encode_dflash2_mlp_sm75", ".encode", None, None),
    (_SM75, None, "synchronize_dflash2_mlp_scales", ".synchronize", None, None),
    (_SM75, None, "restore_dflash2_mlp_sm75", ".restore", None, None),
    (_DFLASH2, "DFlash2Qwen3ForCausalLM", "compute_candidates", "draft.candidates", None, None),
    (_DFLASH2, "CandidateSelector", "forward", "draft.candidate_selector", None, None),
    (f"{_SPEC}.dflash2.speculator", "CandidateSampler", "sample", "draft.walk", None, _walked),
)
_SPANS_DONE = []


def _install_draft_spans() -> None:
    if _SPANS_DONE:
        return
    _SPANS_DONE.append(True)
    for module, cls, attr, name, before, after in _DRAFT_SPANS:
        owner = sys.modules[module]
        if cls is not None:
            owner = getattr(owner, cls)
        setattr(owner, attr, _wrap_span(owner.__dict__[attr], name, before, after))


def _wrap_span(fn, name, before, after):
    from torch.utils._python_dispatch import _disable_current_modes

    signature = inspect.signature(fn)

    def wrapper(*args, **kwargs):
        rec = _State.active
        if rec is None or not rec.draft:
            return fn(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        a = bound.arguments
        # A method's span is its module's, a function's the running module's.
        owner = rec.names.get(id(a["self"])) if "self" in a else None
        full = (owner or rec.open_modules[-1]) + name if name.startswith(".") else name
        with _disable_current_modes():
            tensors = {k: t.detach().clone() for k, t in before(a).items()} if before else {}
            rec.event("enter", full, args={k: rec.summ(v) for k, v in a.items() if k != "self"})
        rec.depth += 1
        out = fn(*args, **kwargs)
        rec.depth -= 1
        with _disable_current_modes():
            tensors.update(after(a, out) if after else _flat(out))
            i = rec.event("exit", full, out=rec.summ(out))
            if tensors:
                rec.save(i, full, tensors)
        return out

    wrapper.__wrapped__ = fn
    return wrapper


def _draft_names(model) -> dict:
    """The draft's modules by id; `model.` (the trunk) is left out."""
    return {id(m): "draft." + n.removeprefix("model.") for n, m in model.named_modules()
            if n not in ("", "model")}


def _draft_derived(model):
    """What the draft derives from its weights after loading. Packed weights
    have no fused K/V projection, and the bounds are the SM75 transport's."""
    trunk = model.model
    if trunk._fused_kv_weight is not None:
        yield "fused_kv_weight", trunk._fused_kv_weight
    yield "k_norm_weights", trunk._k_norm_weights
    for n, layer in enumerate(trunk.layers):
        for bound in ("down_projection_l2_bound", "accumulation_limit"):
            value = getattr(layer.mlp, "_" + bound, None)
            if value is not None:
                yield f"layers.{n}.mlp.{bound}", value


def _dump_model(model, rank, suffix="", derived=()):
    """weights/rank<r>.jsonl: every parameter and buffer after loading, with the
    SHA-256 of its bytes; modules/rank<r>.jsonl: every module with its class and
    its plain attributes (numbers, strings, flags, small tuples, dtypes)."""
    import hashlib

    import torch

    def plain(v):
        if v is None or isinstance(v, (bool, int, float, str)):
            return True
        if isinstance(v, (torch.dtype, torch.device)):
            return True
        if isinstance(v, (tuple, list)) and len(v) <= 64:
            return all(plain(x) for x in v)
        return False

    def digest(t):
        flat = t.detach().contiguous().reshape(-1)
        if flat.dtype == torch.bool:
            flat = flat.to(torch.uint8)
        return hashlib.sha256(flat.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

    os.makedirs(os.path.join(_DIR, "weights" + suffix), exist_ok=True)
    with open(os.path.join(_DIR, "weights" + suffix, f"rank{rank}.jsonl"), "w") as f:
        seen = set()
        for kind, items in (("param", model.named_parameters(remove_duplicate=False)),
                            ("buffer", model.named_buffers(remove_duplicate=False))):
            for name, t in items:
                rec = {"kind": kind, "name": name, **_summ(t, False)}
                key = (t.data_ptr(), t.dtype, tuple(t.shape), tuple(t.stride()))
                rec["alias"] = key in seen
                seen.add(key)
                rec["sha256"] = digest(t)
                f.write(json.dumps(rec) + "\n")
        for name, v in derived:
            rec = {"kind": "derived", "name": name}
            if isinstance(v, torch.Tensor):
                rec.update(_summ(v, False), sha256=digest(v))
            else:
                rec["value"] = v
            f.write(json.dumps(rec) + "\n")
    os.makedirs(os.path.join(_DIR, "modules" + suffix), exist_ok=True)
    with open(os.path.join(_DIR, "modules" + suffix, f"rank{rank}.jsonl"), "w") as f:
        for name, m in model.named_modules():
            attrs = {k: _summ(v, False) for k, v in vars(m).items()
                     if not k.startswith("_") and plain(v)}
            extra = {}
            for k in ("quant_method", "kernel", "impl", "attn_backend", "method"):
                v = getattr(m, k, None)
                if v is not None and not plain(v):
                    extra[k] = f"{type(v).__module__}.{type(v).__qualname__}"
            f.write(json.dumps({"name": name, "cls": f"{type(m).__module__}.{type(m).__qualname__}",
                                "attrs": attrs, "refs": extra}, default=repr) + "\n")


_PARAM_FIELDS = ("n", "temperature", "top_p", "top_k", "min_p", "seed", "max_tokens",
                 "min_tokens", "presence_penalty", "frequency_penalty", "repetition_penalty",
                 "logprobs", "prompt_logprobs", "ignore_eos", "stop_token_ids",
                 "all_stop_token_ids", "logit_bias", "allowed_token_ids", "bad_words",
                 "thinking_token_budget")


def _params(sp) -> dict | None:
    if sp is None:
        return None
    out = {}
    for name in _PARAM_FIELDS:
        v = getattr(sp, name, None)
        if v is None and name == "all_stop_token_ids":
            v = getattr(sp, "_all_stop_token_ids", None)
        if isinstance(v, (set, frozenset)):
            v = sorted(v)
        elif isinstance(v, dict):
            v = [[k, x] for k, x in v.items()]
        out[name] = v
    return out


def _groups(block_ids) -> list | None:
    return None if block_ids is None else [list(g) for g in block_ids]


def _features(features) -> list:
    """A request's images: where their placeholders are, the key of their
    embeddings in the encoder cache and their patch grid."""
    out = []
    for f in features:
        grid = f.data["image_grid_thw"].data.tolist() if f.data is not None else None
        out.append({"offset": f.mm_position.offset, "length": f.mm_position.length,
                    "modality": f.modality, "identifier": f.identifier, "grid": grid})
    return out


def _encoder_plan(sched) -> dict:
    """The images to embed in the step per request, and the embeddings to
    drop from the encoder cache; nothing for a step without either."""
    out = {}
    if sched.scheduled_encoder_inputs:
        out["encoder"] = [[req, list(ids)] for req, ids in sched.scheduled_encoder_inputs.items()]
    if sched.free_encoder_mm_hashes:
        out["free_encoder"] = list(sched.free_encoder_mm_hashes)
    return out


def _plan_event(rec, sched) -> None:
    """The step's plan as the scheduler handed it to the runner: new and
    cached requests with their blocks per KV-cache group, the tokens per
    request in the order of the dict, finished requests, the blocks to zero
    and the block copies."""
    try:
        cached = sched.scheduled_cached_reqs
        rec.event("plan", "scheduler_output",
                  new=[{"req": r.req_id, "prompt": list(r.prompt_token_ids or []),
                        "prefill": len(r.prefill_token_ids or []),
                        "computed": r.num_computed_tokens, "blocks": _groups(r.block_ids),
                        "params": _params(r.sampling_params),
                        **({"mm": _features(r.mm_features)} if r.mm_features else {})}
                       for r in sched.scheduled_new_reqs],
                  cached=[{"req": req, "computed": cached.num_computed_tokens[i],
                           "output": cached.num_output_tokens[i],
                           "new_blocks": _groups(cached.new_block_ids[i])}
                          for i, req in enumerate(cached.req_ids)],
                  tokens=[[req, n] for req, n in sched.num_scheduled_tokens.items()],
                  total=sched.total_num_scheduled_tokens,
                  spec={k: list(v) for k, v in (sched.scheduled_spec_decode_tokens or {}).items()},
                  finished=sorted(sched.finished_req_ids or []),
                  zero=getattr(sched, "new_block_ids_to_zero", None),
                  copies=[[c.src_block_id, c.dst_block_id]
                          for c in getattr(sched, "kv_cache_block_copies", None) or []],
                  **_encoder_plan(sched))
    except Exception as e:  # recording must not reach the reference
        rec.event("plan_error", repr(e))


def _slots_event(rec, runner, sched) -> None:
    """The runner's slot (`req_states.req_id_to_index`) of every request of
    the step, read after the step ran."""
    try:
        index = runner.req_states.req_id_to_index
        rec.event("slots", "req_states",
                  slots=[[req, index.get(req)] for req in sched.num_scheduled_tokens])
    except Exception as e:  # recording must not reach the reference
        rec.event("plan_error", repr(e))


def _accept_event(rec, input_batch, computed, out) -> None:
    """What the sampler made of a step's drafts, in batch order."""
    sampler_output, num_sampled, num_rejected = out
    n = input_batch.num_reqs
    starts = input_batch.query_start_loc_np[:n + 1].tolist()
    per_req = input_batch.num_draft_tokens_per_req
    counts = num_sampled[:n].tolist()
    ids = input_batch.input_ids[:starts[-1]].tolist()
    rec.event("accept", "sample",
              reqs=list(input_batch.req_ids),
              computed=computed[input_batch.idx_mapping[:n]].tolist(),
              tokens=input_batch.num_scheduled_tokens[:n].tolist(),
              drafts=[0] * n if per_req is None else per_req[:n].tolist(),
              input=[ids[a:b] for a, b in zip(starts, starts[1:])],
              sampled=[row[:k] for row, k in
                       zip(sampler_output.sampled_token_ids[:n].tolist(), counts)],
              rejected=num_rejected[:n].tolist())


def _states_event(rec, runner, sched, before) -> None:
    """The GDN and PLE states of every request of the step after it, as the
    next step reads them: the column of the state block (mode `align`; else 0),
    the accepted tokens A of the slot, and per layer the SHA-256 of the conv
    history (the tokens A - 1 up to the conv's reach in the column's block) and
    of the SSM state (the block A - 1 columns on). For a request whose
    accepted tokens passed the end of a cache block, `boundary` has the states
    in that block's column, which the prefix cache may hand out."""
    import hashlib

    import torch
    from vllm.v1.worker.mamba_utils import get_mamba_group_ids, get_mamba_groups

    def sha(t):
        flat = t.detach().contiguous().reshape(-1).view(torch.uint8)
        return hashlib.sha256(flat.cpu().numpy().tobytes()).hexdigest()

    state = runner.model_state
    accepted = state.num_accepted_tokens_gpu.tolist()
    columns = state._mamba_state_idx_gpu.tolist() if state._align_mode else None
    computed = runner.req_states.num_computed_tokens.gpu.tolist()
    index = runner.req_states.req_id_to_index
    num_spec = runner.vllm_config.num_speculative_tokens
    forward = runner.vllm_config.compilation_config.static_forward_context
    layers = []
    for g in get_mamba_group_ids(get_mamba_groups(runner.kv_cache_config)):
        table = runner.block_tables.block_tables[g].gpu
        layers += [(name, table, forward[name].kv_cache)
                   for name in runner.kv_cache_config.kv_cache_groups[g].layer_names]

    def states(slot, column, first):
        out = {}
        for name, table, caches in layers:
            row = table[slot].tolist()
            history = caches[0].shape[1] - num_spec
            out[name] = [sha(caches[0][row[column], first:first + history])]
            out[name] += [sha(c[row[column + first]]) for c in caches[1:]]
        return out

    reqs = []
    for req in sched.num_scheduled_tokens:
        slot = index.get(req)
        if slot is None:
            continue
        column, first = columns[slot] if columns else 0, accepted[slot] - 1
        r = {"req": req, "slot": slot, "computed": computed[slot], "column": column,
             "accepted": accepted[slot], "live": states(slot, column, first)}
        if columns:
            block = runner.vllm_config.cache_config.mamba_block_size
            if computed[slot] // block > before[slot] // block:
                r["boundary"] = states(slot, computed[slot] // block - 1, 0)
        reqs.append(r)
    rec.event("states", "model_state", reqs=reqs)


def _install_runner(mr) -> None:
    import torch
    from torch.utils._python_dispatch import _disable_current_modes

    cls = mr.GPUModelRunner
    execute = cls.execute_model
    sample = cls.sample_tokens
    draw = cls.sample
    mode_cls = None
    hooks_done = []
    weights_done = []
    draft_done = []

    def begin(runner, what):
        nonlocal mode_cls
        ctl = _read_control()
        if ctl is None or not ctl.get("label"):
            return None
        if ctl["label"] != _State.label:
            _State.label = ctl["label"]
            _State.skip = int(ctl.get("skip", 0))
            _State.remaining = int(ctl.get("steps", 1))
            _State.step = 0
        if what == "execute_model" and _State.skip > 0:
            _State.skip -= 1
            _State.step += 1
            _State.pair_open = False
            return None
        if what == "execute_model":
            _State.pair_open = _State.remaining > 0
            if not _State.pair_open:
                return None
            _State.remaining -= 1
            _State.step += 1
        else:
            # sample_tokens belongs to the execute_model call before it
            if not _State.pair_open:
                return None
            _State.pair_open = False
        if not hooks_done:
            _module_hooks()
            hooks_done.append(True)
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        if ctl.get("weights") and not weights_done:
            _dump_model(runner.get_model(), rank)
            weights_done.append(True)
        _wrap_extension_modules()
        if mode_cls is None:
            mode_cls = _make_mode()
        names = {id(m): n for n, m in runner.get_model().named_modules()}
        draft = getattr(getattr(runner, "speculator", None), "model", None)
        if ctl.get("draft") and what == "sample_tokens":
            _install_draft_spans()
            # The embedding and the LM head are the target's modules.
            names = {**_draft_names(draft), **names}
            if not draft_done:
                _dump_model(draft, rank, "-draft", _draft_derived(draft))
                draft_done.append(True)
        suffix = "" if what == "execute_model" else ".sample"
        rec = _Recorder(_State.label, rank, f"{_State.step}{suffix}", bool(ctl.get("dump")),
                        bool(ctl.get("values")), names, bool(ctl.get("dump_topk")),
                        ctl.get("dump_only") or ())
        rec.states = bool(ctl.get("states"))
        rec.draft = bool(ctl.get("draft")) and what == "sample_tokens"
        return rec

    def run(what, orig, runner, args, kwargs):
        rec = begin(runner, what)
        if rec is None:
            return orig(runner, *args, **kwargs)
        from torch.profiler import ProfilerActivity, profile

        sched = None
        if what == "execute_model":
            sched = args[0] if args else kwargs.get("scheduler_output")
            _plan_event(rec, sched)
            _State.sched = sched
        elif rec.states:
            before = runner.req_states.num_computed_tokens.gpu.tolist()
        _State.active = rec
        rec.event("enter", what)
        try:
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                         record_shapes=True) as prof:
                with mode_cls():
                    out = orig(runner, *args, **kwargs)
                torch.cuda.synchronize()
        finally:
            rec.event("exit", what)
            _State.active = None
            if sched is not None:
                _slots_event(rec, runner, sched)
        # An error here raises: a tape with a gap is no reference.
        if sched is None and rec.states:
            _states_event(rec, runner, _State.sched, before)
        rec.close()
        prof.export_chrome_trace(os.path.join(rec.dir, f"step{rec.step}.trace.json"))
        return out

    def wrapped_execute(self, *args, **kwargs):
        return run("execute_model", execute, self, args, kwargs)

    def wrapped_sample(self, *args, **kwargs):
        return run("sample_tokens", sample, self, args, kwargs)

    def wrapped_draw(self, hidden_states, input_batch, grammar_output):
        out = draw(self, hidden_states, input_batch, grammar_output)
        rec = _State.active
        if rec is not None and self.vllm_config.num_speculative_tokens > 0:
            with _disable_current_modes():
                _accept_event(rec, input_batch, self.req_states.num_computed_tokens.gpu, out)
        return out

    cls.execute_model = wrapped_execute
    cls.sample_tokens = wrapped_sample
    cls.sample = wrapped_draw


_AFTER_IMPORT = {
    "torch.library": _install_library_recorder,
    "vllm.v1.worker.gpu.model_runner": _install_runner,
    "triton.backends.nvidia.driver": _install_triton_launcher,
    "vllm.models.qwen4_exp.nvidia.ops.qsa_indexer": _install_topk_recorder,
    "flashinfer.prefill": _install_batch_prefill,
    "vllm_sm75_muse.muse_fast": _install_muse_norm,
    "vllm_sm75_muse.w4a8": _install_w4a8,
    "vllm.model_executor.layers.quantization.fractional_q4": _install_fractional_q4,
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


if _DIR:
    sys.meta_path.insert(0, _AfterImportFinder())
