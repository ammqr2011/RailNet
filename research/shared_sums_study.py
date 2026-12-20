"""Shared activation sums on real compiled tensors: additions per weight before and after,
the virtual inputs it takes, the curve against a pair budget, and an exactness check.

For each tensor: compile the shared-sum program (railnet/compiler/shared_sums.py), evaluate
Stage A both ways on random 32-bit block-fixed activations and require the same integer G and
the same float32 outputs (the exact Stage B), then recompile under budgets of 10/20/40 % of the
virtual inputs. Counts are operations counted on the program (MEASURED as counts, not time).

    python research/shared_sums_study.py --compiled compiled_qwen --layer 0 \\
        --roles q_proj,k_proj,v_proj,o_proj --out results/shared_sums_qwen2_5_0_5b.json
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from railnet.compiler.shared_sums import (  # noqa: E402
    compile_shared_sums,
    load_compiled_tensor,
    stage_b,
)


def _rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def study(comp: Path, name: str, rows: int | None, levels: int, budgets, checks: int, seed: int):
    ids, routes, R, rails = load_compiled_tensor(comp, name)
    full_shape = list(ids.shape)
    if rows:
        ids = ids[:rows]
    plain = compile_shared_sums(ids, routes, R, levels=0)
    t0 = time.time()
    prog = compile_shared_sums(ids, routes, R, levels=levels)
    t_compile = time.time() - t0
    rng = np.random.default_rng(seed)
    n = ids.shape[1]
    exact = True
    for _ in range(checks):
        x = rng.integers(-(2**31) + 1, 2**31, size=n, dtype=np.int64)
        G = prog.stage_a(x)
        G0 = plain.stage_a(x)
        exact &= bool(np.array_equal(G, G0))
        k = min(64, len(G))
        exact &= bool(np.array_equal(stage_b(G[:k], rails), stage_b(G0[:k], rails)))
    per_level = []
    for L in range(1, prog.levels + 1):
        per_level.append(int((prog.pair_level == L).sum()))
    curve = []
    for frac in budgets:
        k = max(1, int(round(frac * prog.n_virtual)))
        p = compile_shared_sums(ids, routes, R, levels=levels, max_pairs=k)
        curve.append(
            {
                "budget_fraction": frac,
                "virtual_inputs": p.n_virtual,
                "adds_per_weight": p.stats()["adds_per_weight"],
                "reduction": p.stats()["reduction"],
            }
        )
    entry = json.loads((comp / "manifest.json").read_text())["tensors"][name]
    lanes = max(len(v) for v in (routes.values() if isinstance(routes, dict) else routes))
    route_map_bits = ids.size * int(entry.get("route_bit_width") or 16) + len(routes) * lanes * (
        max(1, int(np.ceil(np.log2(R)))) + 2
    )
    out = {
        "tensor": name,
        "shape": full_shape,
        "rows_used": int(ids.shape[0]),
        **prog.stats(),
        "virtual_inputs_per_level": per_level,
        "virtual_inputs_per_input": round(prog.n_virtual / n, 2),
        "budget_curve": curve,
        "storage_bytes": {
            "route_id_map": route_map_bits // 8,
            "plain_term_list": plain.encoded_bits() // 8,
            "shared_program": prog.encoded_bits() // 8,
        },
        "exact_G_and_outputs": exact,
        "checks": checks,
        "compile_s": round(t_compile, 1),
        "max_rss_gb": round(_rss_gb(), 2),
    }
    print(json.dumps(out), flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--compiled", required=True)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--roles", default="q_proj,k_proj,v_proj,o_proj")
    ap.add_argument("--rows", type=int, default=None, help="use only the first ROWS outputs")
    ap.add_argument("--levels", type=int, default=6)
    ap.add_argument("--budgets", default="0.1,0.2,0.4")
    ap.add_argument("--checks", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    comp = (ROOT / a.compiled) if not Path(a.compiled).is_absolute() else Path(a.compiled)
    man = json.loads((comp / "manifest.json").read_text())
    roles = a.roles.split(",")
    names = [
        k
        for k, e in man["tensors"].items()
        if e.get("layer") == a.layer and e.get("role") in roles and e.get("status") == "PASS"
    ]
    names.sort(key=lambda k: roles.index(man["tensors"][k]["role"]))
    budgets = [float(v) for v in a.budgets.split(",") if v]
    rows = [study(comp, k, a.rows, a.levels, budgets, a.checks, a.seed) for k in names]
    tot_before = sum(r["terms_before"] for r in rows)
    tot_after = sum(r["adds"] for r in rows)
    weights = sum(r["rows_used"] * r["shape"][1] for r in rows)
    report = {
        "what": "Stage A additions with shared activation sums (virtual inputs), counted",
        "evidence_tier": "MEASURED (operation counts on the compiled tensors; no timing)",
        "compiled": a.compiled,
        "layer": a.layer,
        "levels": a.levels,
        "cost_model": "one addition per accumulator term plus one per virtual input, per token",
        "tensors": rows,
        "total": {
            "weights": weights,
            "adds_before": tot_before,
            "adds_after": tot_after,
            "adds_per_weight_before": round(tot_before / weights, 4),
            "adds_per_weight_after": round(tot_after / weights, 4),
            "reduction": round(1 - tot_after / tot_before, 4),
            "all_exact": all(r["exact_G_and_outputs"] for r in rows),
        },
    }
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["total"]))


if __name__ == "__main__":
    main()
