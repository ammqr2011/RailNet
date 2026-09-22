"""Compare learn_basis stopping policies offline, on recorded checkpoint curves.

    python research/experiments/20_stop_policy_simulation.py

Reads every results/learn_basis_curve_*.json written by experiment 19 (one
traced, uninterrupted old-path run per tensor) and replays each policy against
the SAME recorded checkpoints -- so policies are compared on identical data,
not on separate noisy runs:

  old       every iteration, keep whatever the loop ends on (the previous
            compiler; may end NOT exact, which forces a rail-count escalation)
  first     first exhaustively exact checkpoint
  best-P    keep the exact checkpoint with the fewest terms per weight; stop
            after P consecutive checkpoints that do not improve on it
  cap-C     best exact checkpoint among iterations <= C, then stop (a fixed,
            predictable budget instead of a patience rule)
  all       best exact basis over every checkpoint and the end (an upper bound
            on quality for this loop; costs the full run)

Reported per policy: exact?, terms per weight, and wall time at the stop point
(from the traced run, so relative, not absolute: those runs shared the CPU).

Writes results/learn_basis_stop_policies.json.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATIENCES = (1, 2, 3)
CAPS = (16, 32, 64, 128)


def _points(curve: dict) -> list[dict]:
    pts = [dict(c) for c in curve["checkpoints"]]
    end = dict(curve["old_path_end"])
    end["is_end"] = True
    return pts + [end]


def _old(curve: dict) -> dict:
    end = curve["old_path_end"]
    return {"iteration": end["iteration"], "exact": end["exact"],
            "terms_per_weight": end["terms_per_weight"], "elapsed_s": end["elapsed_s"]}


def _first(curve: dict) -> dict:
    for p in _points(curve):
        if p["exact"]:
            return {k: p[k] for k in ("iteration", "exact", "terms_per_weight", "elapsed_s")}
    return {"iteration": None, "exact": False, "terms_per_weight": None,
            "elapsed_s": curve["old_path_end"]["elapsed_s"]}


def _best(curve: dict, patience: int | None) -> dict:
    best = None
    misses = 0
    stop_elapsed = curve["old_path_end"]["elapsed_s"]
    for p in _points(curve):
        improved = p["exact"] and (best is None or p["terms_per_weight"] < best["terms_per_weight"])
        if improved:
            best, misses = p, 0
        elif best is not None:
            misses += 1
            if patience is not None and misses >= patience:
                stop_elapsed = p["elapsed_s"]
                break
    if best is None:
        return _old(curve)
    return {"iteration": best["iteration"], "exact": True,
            "terms_per_weight": best["terms_per_weight"], "elapsed_s": stop_elapsed}


def _cap(curve: dict, cap: int) -> dict:
    pts = [p for p in curve["checkpoints"] if p["iteration"] <= cap]
    if not pts:
        return _old(curve)
    exact = [p for p in pts if p["exact"]]
    stop_elapsed = pts[-1]["elapsed_s"]
    if not exact:
        return {"iteration": None, "exact": False, "terms_per_weight": None,
                "elapsed_s": stop_elapsed}
    best = min(exact, key=lambda p: p["terms_per_weight"])
    return {"iteration": best["iteration"], "exact": True,
            "terms_per_weight": best["terms_per_weight"], "elapsed_s": stop_elapsed}


def main() -> int:
    curves = sorted((ROOT / "results").glob("learn_basis_curve_*.json"))
    if not curves:
        raise SystemExit("no results/learn_basis_curve_*.json -- run experiment 19 first")

    table = []
    for path in curves:
        curve = json.loads(path.read_text())
        row = {"tensor": curve["tensor"], "rails": curve["rails"], "policies": {}}
        row["policies"]["old"] = _old(curve)
        row["policies"]["first"] = _first(curve)
        for p in PATIENCES:
            row["policies"][f"best-{p}"] = _best(curve, p)
        for c in CAPS:
            row["policies"][f"cap-{c}"] = _cap(curve, c)
        row["policies"]["all"] = _best(curve, None)
        table.append(row)

    names = ["old", "first", *[f"best-{p}" for p in PATIENCES],
             *[f"cap-{c}" for c in CAPS], "all"]
    print(f"{'tensor':44} " + "  ".join(f"{n:>17}" for n in names))
    for row in table:
        cells = []
        for n in names:
            r = row["policies"][n]
            tpw = f"{r['terms_per_weight']:.3f}" if r["terms_per_weight"] else "NOT-EXACT"
            cells.append(f"{tpw:>9} @{r['elapsed_s']:>6.0f}s")
        print(f"{row['tensor']:44} " + "  ".join(cells))

    out = ROOT / "results/learn_basis_stop_policies.json"
    out.write_text(json.dumps({"rows": table}, indent=2), encoding="utf-8")
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
