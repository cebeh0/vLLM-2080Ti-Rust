# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Extracts the Humming dispatch tables of a route from op tapes.

At start-up Humming (humming-kernels 0.1.20) builds per MoE layer three
`configs` tables that every launch receives (HummingKernel.prepare_kernels
with the SM75 heuristic of humming/tune, ProcessInputKernel.prepare_kernels;
vLLM's init_humming_moe turns stream-K off afterwards and keeps num_sms):
  w13, w2        rows [lo, hi, kernel_id, num_sms], picked by lo < m <= hi
                 with m = valid_shape_m (launcher.cpp)
  process_input  rows [lo, hi, primary_id, secondary_id] (process_input.h)
A kernel id is CRC-64/ECMA-182 of "<cubin path>\\0<kernel name>", masked to
63 bits (launcher utils.h), with Humming's cache path
/tmp/.humming/cache/<hash>/kernel.cubin. The ids thus name the cubins of
build.py's output by <hash>.

This script reads the tables from the tapes' humming::launch_kernel
launches with sorted_ids (MoE: per layer the w13 GEMM, then the w2 GEMM) and
humming::launch_process_input arguments, maps every id back to its <hash>
through the cubins in CUBINS (build.py's output), checks that every layer and
step used the same tables and writes them by hash to OUT.

Routes with INT4 linear layers (HummingLinearKernel) also launch dense GEMMs:
humming::launch_kernel without sorted_ids, one table per layer shape
(shape_n, shape_k), the stream-K rows as the heuristic chose them. With
--dense-out they are written there, keyed by shape_n (the scale's last
dimension) and shape_k (the input's last dimension); without it a tape with
dense launches is an error. Routes without MoE layers (Muse Glimmer) have
only these: there --out is left out, and a tape with MoE launches is an error.

A tape is one of the op tape (parity/tape) or a capture's humming-tape
(capture/sitecustomize.py). The tables depend on the layers, not on the mode:
with --add the script requires the tables OUT already has and adds the mode
and the tapes to it.

Usage: moe_tables.py --cubins DIR --mode MODE [--out FILE] [--dense-out FILE] [--add] TAPE.jsonl...
"""
import argparse
import json
import struct
import sys
from pathlib import Path

CACHE_PATH = "/tmp/.humming/cache/{}/kernel.cubin"
CRC64_POLY = 0x42F0E1EBA9EA3693
MASK64 = (1 << 64) - 1


def crc64_table() -> list[int]:
    table = []
    for i in range(256):
        c = i << 56
        for _ in range(8):
            c = ((c << 1) ^ CRC64_POLY) if c & (1 << 63) else (c << 1)
            c &= MASK64
        table.append(c)
    return table


TABLE = crc64_table()


def crc64(data: bytes) -> int:
    """CRC-64/ECMA-182: init 0, not reflected, no final xor."""
    c = 0
    for x in data:
        c = TABLE[((c >> 56) ^ x) & 0xFF] ^ ((c << 8) & MASK64)
    return c


def kernel_names(cubin: bytes) -> list[str]:
    """Entry points of an ELF cubin (STT_FUNC with the CUDA entry flag)."""
    shoff = struct.unpack_from("<Q", cubin, 40)[0]
    shentsize, shnum = struct.unpack_from("<HH", cubin, 58)
    sections = [struct.unpack_from("<IIQQQQIIQQ", cubin, shoff + i * shentsize) for i in range(shnum)]
    machine = struct.unpack_from("<H", cubin, 18)[0]
    entry_flag = 0x20 if machine == 0x10E else 0x10
    names = []
    for sec in sections:
        if sec[1] != 2:  # SHT_SYMTAB
            continue
        off, size, link, entsize = sec[4], sec[5], sec[6], sec[9]
        strtab = sections[link][4]
        for p in range(off, off + size, entsize):
            st_name, st_info, st_other = struct.unpack_from("<IBB", cubin, p)
            if st_info & 0xF != 2 or not st_other & entry_flag:
                continue
            end = cubin.index(b"\0", strtab + st_name)
            names.append(cubin[strtab + st_name:end].decode())
    return names


def ids_by_hash(cubins: Path) -> dict[int, str]:
    """Kernel id -> <hash> for every launchable kernel of the build output."""
    ids = {}
    for path in sorted(cubins.glob("*/kernel.cubin")):
        h = path.parent.name
        for name in kernel_names(path.read_bytes()):
            if "humming" not in name and "process_input_kernel" not in name:
                continue
            kid = crc64(CACHE_PATH.format(h).encode() + b"\0" + name.encode()) & (MASK64 >> 1)
            if ids.setdefault(kid, h) != h:
                raise SystemExit(f"kernel id {kid} of {h} and {ids[kid]}")
    return ids


def rows(values: list[int], ids: dict[int, str], kind: str) -> list[dict]:
    if len(values) % 4:
        raise SystemExit(f"{kind}: {len(values)} values, not rows of 4")
    out = []
    for lo, hi, a, b in zip(*[iter(values)] * 4):
        if a not in ids:
            raise SystemExit(f"{kind}: kernel id {a} matches no cubin")
        if kind == "process_input":
            if b != -1 and b not in ids:
                raise SystemExit(f"{kind}: secondary id {b} matches no cubin")
            out.append({"lo": lo, "hi": hi, "primary": ids[a], "secondary": ids.get(b)})
        else:
            out.append({"lo": lo, "hi": hi, "kernel": ids[a], "num_sms": b})
    return out


# humming::launch_kernel arguments: configs, a, b, bs, ..., sorted_ids (10)
ARG_A, ARG_BS, ARG_SORTED_IDS = 1, 3, 10


def read_tables(tape: Path) -> list[tuple[str, list[int]]]:
    """(kind, configs values) of every Humming launch, in tape order; kind
    is w13, w2, process_input or dense:<shape_n>x<shape_k>."""
    found = []
    gemms = 0
    with open(tape, encoding="utf-8") as f:
        for line in f:
            if '"humming::launch_' not in line:
                continue
            rec = json.loads(line)
            if rec.get("k") == "late":
                raise SystemExit(f"{tape}:{rec['i']}: a launch used a table the tape's first launches had not")
            if rec.get("k") != "op":
                continue
            args = rec["args"]
            configs = args[0]
            if configs.get("dev") != "cpu" or configs.get("dt") != "int64" or "v" not in configs:
                raise SystemExit(f"{tape}:{rec['i']}: configs not recorded as a CPU int64 tensor")
            name = rec["name"]
            if name.startswith("humming::launch_kernel."):
                if args[ARG_SORTED_IDS] is not None:
                    found.append(("w13" if gemms % 2 == 0 else "w2", configs["v"]))
                    gemms += 1
                else:
                    n, k = args[ARG_BS]["T"][-1], args[ARG_A]["T"][-1]
                    found.append((f"dense:{n}x{k}", configs["v"]))
            elif name.startswith("humming::launch_process_input"):
                found.append(("process_input", configs["v"]))
    if gemms % 2:
        raise SystemExit(f"{tape}: odd number of GEMM launches")
    return found


def merged(path: Path, new: dict) -> dict:
    """The tables file at path with the mode, tapes and launches of `new`,
    whose tables must be the same."""
    old = json.loads(path.read_text(encoding="utf-8"))
    provenance = ("modes", "source", "launches")
    for key in sorted((set(old) | set(new)) - set(provenance)):
        if old.get(key) != new.get(key):
            raise SystemExit(f"{path}: {key} of mode {new['modes'][0]} differs from modes {old['modes']}")
    if new["modes"][0] in old["modes"]:
        raise SystemExit(f"{path} already has mode {new['modes'][0]}")
    return {**old, **{key: old[key] + new[key] for key in provenance if key in new}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tapes", nargs="+", type=Path)
    ap.add_argument("--cubins", required=True, type=Path)
    ap.add_argument("--mode", required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--dense-out", type=Path)
    ap.add_argument("--add", action="store_true", help="add the mode to the existing files")
    args = ap.parse_args()
    if args.out is None and args.dense_out is None:
        ap.error("neither --out nor --dense-out")

    ids = ids_by_hash(args.cubins)
    tables: dict[str, list[int]] = {}
    launches = 0
    sources = []
    for tape in args.tapes:
        found = read_tables(tape)
        if found:
            # prompt/rank/step of an op tape, capture/trace/humming-tape/pid of
            # a capture, without the host's directories
            sources.append("/".join(tape.parts[-4 if tape.parts[-2] == "humming-tape" else -3:]))
        for kind, values in found:
            launches += 1
            if tables.setdefault(kind, values) != values:
                raise SystemExit(f"{tape}: {kind} table differs between launches")
    dense = {kind: values for kind, values in tables.items() if kind.startswith("dense:")}
    for kind in dense:
        del tables[kind]
    if set(tables) != (set() if args.out is None else {"w13", "w2", "process_input"}):
        raise SystemExit(f"tables found: {sorted(tables)}")
    if dense and args.dense_out is None:
        raise SystemExit(f"dense GEMM tables {sorted(dense)} found, but no --dense-out")
    if args.out is not None:
        out = {
            "modes": [args.mode],
            "source": sources,
            "launches": launches,
        }
        for kind in ("w13", "w2", "process_input"):
            out[kind] = rows(tables[kind], ids, kind)
        if args.add:
            out = merged(args.out, out)
        args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        print(f"launches={launches} w13={len(out['w13'])} w2={len(out['w2'])} "
              f"process_input={len(out['process_input'])} -> {args.out}")
    if args.dense_out is not None:
        if not dense:
            raise SystemExit("no dense GEMM launches found")
        layers = []
        for kind in sorted(dense, key=lambda k: tuple(int(x) for x in k[6:].split("x"))):
            n, k = (int(x) for x in kind[6:].split("x"))
            layers.append({"n": n, "k": k, "rows": rows(dense[kind], ids, kind)})
        dense_out = {"modes": [args.mode], "source": sources, "layers": layers}
        if args.add:
            dense_out = merged(args.dense_out, dense_out)
        args.dense_out.write_text(json.dumps(dense_out, indent=1) + "\n", encoding="utf-8")
        print("dense " + " ".join(f"{t['n']}x{t['k']}={len(t['rows'])}" for t in layers)
              + f" -> {args.dense_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
