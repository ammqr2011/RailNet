"""Time the exact shared-sum kernel against the same kernel on the plain route terms.

Both runs use railnet/csrc/shared_sums.c on one core: Stage A as integer adds over a CSR of
(row, rail) groups, 32-bit block-fixed activations, int64 sums. The plain program has every
route term (no virtual inputs); the shared one first forms its virtual inputs, then adds fewer
terms. Each pair of runs is checked to give the same G, bit for bit. Trials alternate plain and
shared; the median per call is reported. Stage B (exact 128-bit sum, one rounding) is the same
code for both and is timed once.

    python research/shared_sums_kernel_bench.py --compiled compiled_qwen --layer 0 \\
        --out results/shared_sums_kernel_qwen2_5_0_5b_layer0.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))

from railnet.compiler.shared_sums import (  # noqa: E402
    SharedSumProgram,
    compile_shared_sums,
    load_compiled_tensor,
)
from railnet.runtime.shared_sums_kernel import NativeSharedSums  # noqa: E402


def _program(cache: Path, comp: Path, name: str, levels: int, max_pairs: int | None = None):
    ids, routes, R, rails = load_compiled_tensor(comp, name)
    f = cache / f"{comp.name}__{name}__L{levels}__P{max_pairs or 'all'}.npz"
    if f.exists():
        shared = SharedSumProgram.load(f)
    else:
        shared = compile_shared_sums(ids, routes, R, levels=levels, max_pairs=max_pairs)
        cache.mkdir(parents=True, exist_ok=True)
        shared.save(f)
    return compile_shared_sums(ids, routes, R, levels=0), shared, rails


def _time(fn, reps):
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps


def bench(plain, shared, rails, batches, trials, target_s, seed):
    kp, ks = NativeSharedSums(plain), NativeSharedSums(shared)
    rng = np.random.default_rng(seed)
    rows = []
    for B in batches:
        X = rng.integers(-(2**31) + 1, 2**31, size=(plain.shape[1], B), dtype=np.int64)
        Gp = np.zeros((kp.m * kp.R, B), np.int64)
        Gs = np.zeros_like(Gp)
        xp, xs = kp.items(X), ks.items(X)
        kp.accumulate(xp, Gp)
        ks.accumulate(xs, Gs)
        if not np.array_equal(Gp, Gs):
            raise AssertionError("shared and plain Stage A differ")

        def run_p():
            kp.accumulate(kp.items(X), Gp)

        def run_s():
            ks.accumulate(ks.items(X), Gs)

        one = _time(run_p, 3)
        reps = max(3, int(target_s / max(one, 1e-7)))
        tp, ts = [], []
        for _ in range(trials):
            tp.append(_time(run_p, reps))
            ts.append(_time(run_s, reps))
        tb = _time(lambda: kp.stage_b(Gp.reshape(kp.m, kp.R, B), rails), max(1, reps // 4))
        mp, ms = float(np.median(tp)), float(np.median(ts))
        rows.append(
            {
                "batch": B,
                "plain_stage_a_us": round(mp * 1e6, 1),
                "shared_stage_a_us": round(ms * 1e6, 1),
                "speedup": round(mp / ms, 3),
                "plain_spread": [round(min(tp) * 1e6, 1), round(max(tp) * 1e6, 1)],
                "shared_spread": [round(min(ts) * 1e6, 1), round(max(ts) * 1e6, 1)],
                "stage_b_us": round(tb * 1e6, 1),
                "plain_adds_per_ns": round(plain.adds * B / mp / 1e9, 3),
                "shared_adds_per_ns": round(shared.adds * B / ms / 1e9, 3),
                "same_G": True,
            }
        )
        print(json.dumps(rows[-1]), flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--compiled", required=True)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--roles", default="q_proj,k_proj,v_proj,o_proj")
    ap.add_argument("--levels", type=int, default=6)
    ap.add_argument("--batches", default="1,8,32")
    ap.add_argument(
        "--max-pairs", default="all", help="comma-separated virtual-input budgets ('all': no cap)"
    )
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--target-s", type=float, default=0.25, help="seconds per trial")
    ap.add_argument("--cache", default=str(ROOT / "scratch" / "shared_sums"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    from _host import cpu_info

    comp = Path(a.compiled) if Path(a.compiled).is_absolute() else ROOT / a.compiled
    man = json.loads((comp / "manifest.json").read_text())
    roles = a.roles.split(",")
    names = sorted(
        (
            k
            for k, e in man["tensors"].items()
            if e.get("layer") == a.layer and e.get("role") in roles and e.get("status") == "PASS"
        ),
        key=lambda k: roles.index(man["tensors"][k]["role"]),
    )
    batches = [int(v) for v in a.batches.split(",")]
    budgets = [None if v == "all" else int(v) for v in a.max_pairs.split(",")]
    out = []
    for budget in budgets:
        for name in names:
            plain, shared, rails = _program(Path(a.cache), comp, name, a.levels, budget)
            print(name, budget, json.dumps(shared.stats()), flush=True)
            out.append(
                {
                    "tensor": name,
                    "max_pairs": budget,
                    "program": shared.stats(),
                    "timings": bench(plain, shared, rails, batches, a.trials, a.target_s, a.seed),
                }
            )
    total = []
    for budget in budgets:
        rows = [t for t in out if t["max_pairs"] == budget]
        adds0 = sum(t["program"]["terms_before"] for t in rows)
        adds1 = sum(t["program"]["adds"] for t in rows)
        for i, B in enumerate(batches):
            p = sum(t["timings"][i]["plain_stage_a_us"] for t in rows)
            s = sum(t["timings"][i]["shared_stage_a_us"] for t in rows)
            total.append(
                {
                    "max_pairs": budget,
                    "batch": B,
                    "add_reduction": round(1 - adds1 / adds0, 4),
                    "plain_us": round(p, 1),
                    "shared_us": round(s, 1),
                    "speedup": round(p / s, 3),
                }
            )
    report = {
        "what": "exact Stage A, shared-sum program vs plain route terms, same C kernel, one core",
        "evidence_tier": "MEASURED (wall time on this CPU; bit-identical G checked per batch)",
        "compiled": a.compiled,
        "layer": a.layer,
        "levels": a.levels,
        "cpu": cpu_info(),
        "tensors": out,
        "total": total,
    }
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(total))


if __name__ == "__main__":
    main()
