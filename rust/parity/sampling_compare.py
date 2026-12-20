# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Evaluates the sampling set of Phase 3, building block 8 (sampling_set.py).

Inputs: a reference run of run_sampling.sh (RUN/a/pass-1.jsonl with
RUN/a/probe-1.jsonl, and where present a/pass-2 and b/pass-1 with their
probes) and the port's results for the requests of RUN/a/pass-1.jsonl
(rustport-parity --record).

1. Reference against itself: per part, how many requests of a/pass-2
   (same server) and b/pass-1 (fresh start) equal a/pass-1 bitwise (tokens,
   finish reason, top logprobs).
2. exact: spread.py on the exact part, candidate the port, references all
   passes: bitwise up to --budget tokens of context, deviation A6 above. Up
   to the budget the port's processed logits (sha256 per position) must also
   equal the probe's.
3. forced: the port committed a/pass-1's tokens. Per request the same
   length and finish reason, bitwise equal top logprobs, and at every
   position the same sampler path and processed-logits sha256 as the probe.
4. distribution: per configuration the port's processed logits of the one
   prompt must equal the probe's; tokens outside the configuration's kept set
   are errors; the port's token counts against a/pass-1's in a chi-square
   test of homogeneity (pass when p >= --alpha). Both are also tested
   against the distribution the configuration implies, from the raw top-20
   logprobs of the prompt (goodness of fit, reported). Reported as well: how
   many tokens equal a/pass-1's when the port's requests are shifted by k
   (best k in +-16). On the FlashInfer path both draw from the same Philox
   stream (seed 0, offset 32 per sampled step), so the port's tokens equal the
   reference's shifted by the reference's extra steps; the homogeneity test
   then compares two windows of one stream, not independent samples.

Exit status 0 when parts 2 to 4 pass.

Usage: sampling_compare.py RUN_DIR PORT.jsonl [--budget 2048] [--alpha 0.01]
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def by_id(records: list[dict]) -> dict[str, dict]:
    return {r["id"]: r for r in records}


def align_probe(results: list[dict], probe: list[dict]) -> dict[str, list[dict]]:
    """Per request the probe's record of each output position. The probe also
    holds discarded chunk samples (positions before the prompt's last), so for
    each request in order the search goes on to the first record at the
    prompt's last position whose tokens continue as the request's output."""
    out: dict[str, list[dict]] = {}
    i = 0
    for r in results:
        p, toks = len(r["prompt_token_ids"]), r["output_token_ids"]

        def fits(j: int) -> bool:
            if j + len(toks) > len(probe):
                return False
            return all(probe[j + k]["pos"] == [p - 1 + k] and probe[j + k]["sampled"] == [toks[k]]
                       for k in range(len(toks)))

        while i < len(probe) and not fits(i):
            i += 1
        if i >= len(probe):
            raise RuntimeError(f"{r['id']}: no probe records match its output")
        out[r["id"]] = probe[i:i + len(toks)]
        i += len(toks)
    return out


def same_result(a: dict, b: dict) -> bool:
    return (a["prompt_token_ids"] == b["prompt_token_ids"]
            and a["output_token_ids"] == b["output_token_ids"]
            and a["finish_reason"] == b["finish_reason"]
            and a["top_logprobs"] == b["top_logprobs"])


# Chi-square tail: the regularized upper incomplete gamma function Q(a, x)
# (series below a + 1, Lentz's continued fraction above).
def gamma_q(a: float, x: float) -> float:
    if x <= 0:
        return 1.0
    log_front = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1:
        term = total = 1.0 / a
        n = a
        for _ in range(100_000):
            n += 1
            term *= x / n
            total += term
            if abs(term) < abs(total) * 1e-16:
                break
        return max(0.0, 1.0 - total * math.exp(log_front))
    tiny = 1e-300
    b = x + 1 - a
    c, d = 1 / tiny, 1 / b
    h = d
    for i in range(1, 100_000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-16:
            break
    return math.exp(log_front) * h


def chi2_sf(x: float, df: int) -> float:
    return gamma_q(df / 2, x / 2)


def merge_small(columns: list, expected: list[float], minimum: float = 5.0) -> list[list]:
    """Groups of column indices: each column with expected count >= minimum on
    its own, the others pooled into one group (dropped if still below)."""
    big = [[j] for j, e in enumerate(expected) if e >= minimum]
    rest = [j for j, e in enumerate(expected) if e < minimum]
    if rest and sum(expected[j] for j in rest) >= minimum:
        big.append(rest)
    elif rest and big:
        big[-1] = big[-1] + rest
    return big


def homogeneity(a: dict[int, int], b: dict[int, int]) -> tuple[float, int, float]:
    """Chi-square test that two samples of tokens share one distribution."""
    tokens = sorted(a.keys() | b.keys())
    na, nb = sum(a.values()), sum(b.values())
    col = [a.get(t, 0) + b.get(t, 0) for t in tokens]
    groups = merge_small(tokens, [c * min(na, nb) / (na + nb) for c in col])
    stat = 0.0
    for g in groups:
        oa, ob = sum(a.get(tokens[j], 0) for j in g), sum(b.get(tokens[j], 0) for j in g)
        tot = oa + ob
        for o, n in ((oa, na), (ob, nb)):
            e = tot * n / (na + nb)
            stat += (o - e) ** 2 / e
    df = len(groups) - 1
    return stat, df, chi2_sf(stat, df) if df > 0 else 1.0


def goodness_of_fit(counts: dict[int, int], probs: dict[int, float]) -> tuple[float, int, float]:
    n = sum(counts.values())
    tokens = sorted(probs)
    groups = merge_small(tokens, [n * probs[t] for t in tokens])
    stat = 0.0
    for g in groups:
        o = sum(counts.get(tokens[j], 0) for j in g)
        e = n * sum(probs[tokens[j]] for j in g)
        stat += (o - e) ** 2 / e
    df = len(groups) - 1
    return stat, df, chi2_sf(stat, df) if df > 0 else 1.0


def best_shift(ref: list[int], port: list[int], reach: int = 16) -> tuple[int, int, int]:
    """The shift k (port request i + k against reference request i) with the
    most equal tokens: (k, equal, compared)."""
    def score(k: int) -> tuple[int, int]:
        pairs = [(ref[i], port[i + k]) for i in range(len(ref)) if 0 <= i + k < len(port)]
        return sum(a == b for a, b in pairs), len(pairs)
    k = max(range(-reach, reach + 1), key=lambda k: (score(k)[0], -abs(k)))
    return (k, *score(k))


def kept_distribution(config: str, top: list[tuple[int, float]]) -> tuple[dict[int, float], str]:
    """The distribution a distribution configuration samples from, from the
    raw top-20 logprobs (log-softmax over the whole vocabulary, highest
    first), and a note when the top 20 cannot settle it."""
    note = ""
    lps = [lp for _, lp in top]
    if config == "default":  # top-k 20, then top-p 0.95 over the renormalized top 20
        z = sum(math.exp(lp) for lp in lps)
        probs = [math.exp(lp) / z for lp in lps]
        p_cut = 0.95
    elif config == "top-p-0.9":  # top-p 0.9 over the whole vocabulary
        probs = [math.exp(lp) for lp in lps]
        p_cut = 0.9
        if sum(probs) < p_cut:
            note = "top-20 mass below top_p"
    elif config == "temp-0.8-min-p-0.02":  # temperature 0.8, then min_p 0.02
        scaled = [lp / 0.8 for lp in lps]
        floor = scaled[0] + math.log(0.02)
        keep = [s for s in scaled if s >= floor]
        if len(keep) == len(scaled):
            note = "min_p keeps all of the top 20"
        z = sum(math.exp(s) for s in keep)
        return {top[k][0]: math.exp(s) / z for k, s in enumerate(keep)}, note
    else:
        raise RuntimeError(f"no distribution for configuration {config}")
    kept, above = [], 0.0
    for k, pr in enumerate(probs):  # keep while the mass of more probable tokens < top_p
        if above >= p_cut:
            break
        kept.append(k)
        above += pr
    z = sum(probs[k] for k in kept)
    return {top[k][0]: probs[k] / z for k in kept}, note


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("port")
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--alpha", type=float, default=0.01)
    args = ap.parse_args()

    passes = {}
    for name in ("a/pass-1", "a/pass-2", "b/pass-1"):
        path = os.path.join(args.run_dir, name + ".jsonl")
        if os.path.exists(path):
            probe = os.path.join(args.run_dir, name.replace("pass-", "probe-") + ".jsonl")
            results = load(path)
            passes[name] = (results, align_probe(results, load(probe)))
    ref, ref_probe = passes["a/pass-1"]
    ref_by_id = by_id(ref)
    port = by_id(load(args.port))
    parts = {c: [r for r in ref if r["check"] == c] for c in ("forced", "distribution", "exact")}
    ok = True

    print("1. Reference against itself (bitwise equal to a/pass-1)")
    for name, (results, _) in passes.items():
        if name == "a/pass-1":
            continue
        other = by_id(results)
        line = ", ".join(f"{c} {sum(same_result(r, other[r['id']]) for r in rs if r['id'] in other)}"
                         f"/{len(rs)}" for c, rs in parts.items())
        print(f"   {name}: {line}")

    print(f"\n2. exact: spread.py (candidate port, references {', '.join(passes)})")
    with tempfile.TemporaryDirectory() as tmp:
        def write(name: str, records) -> str:
            path = os.path.join(tmp, name.replace("/", "-") + ".jsonl")
            with open(path, "w", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r) + "\n")
            return path
        exact_ids = {r["id"] for r in parts["exact"]}
        cand = write("port", [port[i] for i in exact_ids if i in port])
        refs = [write(n, [r for r in rs if r["id"] in exact_ids]) for n, (rs, _) in passes.items()]
        if len(refs) < 2:
            refs.append(refs[0])
        spread = subprocess.run([sys.executable, os.path.join(HERE, "spread.py"), cand, *refs,
                                 "--budget", str(args.budget)], capture_output=True, text=True)
    print("   " + spread.stdout.rstrip().replace("\n", "\n   "))
    if spread.returncode != 0 and spread.stderr:
        print("   spread.py: " + spread.stderr.rstrip()[-2000:])
    ok &= spread.returncode == 0
    sha_bad = 0
    n_below = 0
    for r in parts["exact"]:
        c = port.get(r["id"])
        if c is None or len(r["prompt_token_ids"]) + len(r["output_token_ids"]) > args.budget:
            continue
        n_below += 1
        if [s["sha256"] for s in ref_probe[r["id"]]] != c.get("processed_sha256"):
            sha_bad += 1
            print(f"   {r['id']}: processed logits differ")
    print(f"   processed logits equal up to the budget: {n_below - sha_bad}/{n_below}")
    ok &= sha_bad == 0

    print("\n3. forced: port with a/pass-1's tokens")
    print(f"   {'id':>36} {'config':>20} {'len':>9} {'logprobs':>8} {'processed':>9} {'path':>9} own=ref")
    n_good = 0
    for r in parts["forced"]:
        c = port.get(r["id"])
        if c is None:
            print(f"   {r['id']:>36} missing in the port's results")
            ok = False
            continue
        probe = ref_probe[r["id"]]
        same_len = (c["output_token_ids"] == r["output_token_ids"]
                    and c["finish_reason"] == r["finish_reason"])
        same_lp = c["top_logprobs"] == r["top_logprobs"]
        same_sha = c.get("processed_sha256") == [s["sha256"] for s in probe]
        same_path = c.get("fused") == [s["fused"] for s in probe]
        own = sum(x == y for x, y in zip(c.get("own_token_ids", []), r["output_token_ids"]))
        good = same_len and same_lp and same_sha and same_path
        n_good += good
        ok &= good
        flag = lambda v: "same" if v else "DIFF"  # noqa: E731
        paths = {s["fused"] for s in probe}
        path = "fused" if paths == {True} else "gumbel" if paths == {False} else "mixed"
        print(f"   {r['id']:>36} {r['config']:>20} {flag(same_len):>9} {flag(same_lp):>8} "
              f"{flag(same_sha):>9} {path if same_path else 'DIFF':>9} {own}/{len(r['output_token_ids'])}")
    print(f"   requests equal in every respect: {n_good}/{len(parts['forced'])}")

    print("\n4. distribution: one prompt, one token per request")
    configs: dict[str, list[dict]] = {}
    for r in parts["distribution"]:
        configs.setdefault(r["config"], []).append(r)
    for config, rs in configs.items():
        shas = {s["sha256"] for r in rs for s in ref_probe[r["id"]]}
        port_rs = [port[r["id"]] for r in rs if r["id"] in port]
        port_shas = {s for c in port_rs for s in c.get("processed_sha256", [])}
        paths = {s["fused"] for r in rs for s in ref_probe[r["id"]]}
        port_paths = {f for c in port_rs for f in c.get("fused", [])}
        top = sorted({(t, lp) for r in rs for t, lp in r["top_logprobs"][0]}, key=lambda e: -e[1])
        top = list({t: (t, lp) for t, lp in top}.values())[:20]
        probs, note = kept_distribution(config, top)
        def count(records) -> dict[int, int]:
            out: dict[int, int] = {}
            for x in records:
                t = x["output_token_ids"][0]
                out[t] = out.get(t, 0) + 1
            return out
        ref_c, port_c = count(rs), count(port_rs)
        outside = {t: n for t, n in port_c.items() if t not in probs}
        ref_outside = {t: n for t, n in ref_c.items() if t not in probs}
        h_stat, h_df, h_p = homogeneity(port_c, ref_c)
        g_ref = goodness_of_fit(ref_c, probs)
        g_port = goodness_of_fit(port_c, probs)
        good = (len(port_rs) == len(rs) and shas == port_shas and len(shas) == 1
                and paths == port_paths and not outside and h_p >= args.alpha)
        ok &= good
        print(f"   {config}: {len(rs)} reference and {len(port_rs)} port requests, path "
              f"{'fused' if paths == {True} else 'gumbel' if paths == {False} else paths} "
              f"(port {'same' if paths == port_paths else port_paths}), processed logits "
              f"{'equal' if shas == port_shas and len(shas) == 1 else 'DIFFER'}")
        print(f"     kept set {len(probs)} tokens{' (' + note + ')' if note else ''}; outside it: "
              f"reference {sum(ref_outside.values())}, port {sum(outside.values())}")
        print(f"     homogeneity port vs reference: chi2={h_stat:.2f} df={h_df} p={h_p:.3f}"
              f"{'' if h_p >= args.alpha else '  <-'}")
        print(f"     fit to the kept distribution: reference chi2={g_ref[0]:.2f} df={g_ref[1]} "
              f"p={g_ref[2]:.3f}; port chi2={g_port[0]:.2f} df={g_port[1]} p={g_port[2]:.3f}")
        ranked = sorted(probs, key=lambda t: -probs[t])[:8]
        print("     token   expected  reference  port")
        for t in ranked:
            print(f"     {t:>6} {probs[t] * len(rs):>10.1f} {ref_c.get(t, 0):>10} {port_c.get(t, 0):>5}")
        for name, (results, _) in passes.items():
            if name != "a/pass-1":
                other = by_id(results)
                same = sum(other[r["id"]]["output_token_ids"] == r["output_token_ids"]
                           for r in rs if r["id"] in other)
                print(f"     tokens equal to {name}: {same}/{len(rs)}")
        port_tok = {c["id"]: c["output_token_ids"][0] for c in port_rs}
        k, equal, compared = best_shift([r["output_token_ids"][0] for r in rs],
                                        [port_tok.get(r["id"], -1) for r in rs])
        print(f"     port shifted by k requests against a/pass-1: best k={k}, "
              f"equal {equal}/{compared}")

    print(f"\nresult={'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
