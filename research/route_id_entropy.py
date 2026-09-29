"""How many bits per weight does the card really need to stream? Route-id statistics.

The resident card streams one route id per weight from card memory -- 13 bits (an
8,192-entry codebook address) -- and on an ECP5-85F with shared codebooks that stream, not
compute, bounds a token. A route id names a distinct weight value, and weight values are far
from uniform, so fewer bits should do. For every linear of a compiled model this measures:

* fixed      -- ceil(log2(distinct routes)): the tightest fixed width per layer;
* entropy    -- the order-0 Shannon entropy of the layer's route ids: no code that looks
                at one weight at a time does better;
* two-level  -- a code a card can decode at one weight per cycle: the 2^s most frequent
                routes get a flag bit and an s-bit index (the codebook ordered by frequency,
                so the index is their codebook address), every other route the flag and the
                full fixed-width address -- per layer, the best s;
* card code  -- the code the resident card decodes (hardware/rtl/route_code.py): one s for
                every layer (--short-bits, 10) and long codes of the card's full route_w
                (13), so 11 or 14 bits per weight.

Weighted over every weight of the model, against the 13 bits streamed today.

    python research/route_id_entropy.py [--artifact compiled] -> results/route_id_entropy.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def layer_stats(counts: np.ndarray, short_w: int = 10, route_w: int = 13) -> dict:
    n = int(counts.sum())
    k = int(np.count_nonzero(counts))
    p = np.sort(counts[counts > 0])[::-1] / n
    fixed = max(1, math.ceil(math.log2(k)))
    entropy = float(-(p * np.log2(p)).sum())
    cum = np.cumsum(p)
    best_s, best_bits = None, float(fixed)
    for s in range(1, fixed):
        cover = float(cum[min(len(cum), 1 << s) - 1])
        bits = 1 + s * cover + fixed * (1 - cover)
        if bits < best_bits:
            best_s, best_bits = s, bits
    return {
        "weights": n,
        "routes": k,
        "fixed_bits": fixed,
        "entropy_bits": round(entropy, 4),
        "two_level_bits": round(best_bits, 4),
        "two_level_short_bits": best_s,
        # the card's code: ranks below 2^short_w (the codebook ordered by frequency) short
        "card_code_bits": round(
            1
            + short_w * float(cum[min(len(cum), 1 << short_w) - 1])
            + route_w * (1 - float(cum[min(len(cum), 1 << short_w) - 1])),
            4,
        ),
        "top_256_cover": round(float(cum[min(len(cum), 256) - 1]), 4),
    }


def main() -> int:
    from railnet.artifacts.route_packing import load_route_ids

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", default=str(ROOT / "compiled"))
    ap.add_argument("--streamed-bits", type=int, default=13, help="today's route_w")
    ap.add_argument(
        "--short-bits", type=int, default=10, help="the card's short code (route_code_short)"
    )
    ap.add_argument("--out", default=str(ROOT / "results" / "route_id_entropy.json"))
    args = ap.parse_args()
    root = Path(args.artifact)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["tensors"]
    rows, tot = [], {"weights": 0, "fixed": 0.0, "entropy": 0.0, "two_level": 0.0, "card": 0.0}
    for name, e in manifest.items():
        ids = np.asarray(load_route_ids(str(root), e)).reshape(-1).astype(np.int64)
        row = {
            "tensor": name,
            **layer_stats(np.bincount(ids), args.short_bits, args.streamed_bits),
        }
        rows.append(row)
        w = row["weights"]
        tot["weights"] += w
        tot["fixed"] += w * row["fixed_bits"]
        tot["entropy"] += w * row["entropy_bits"]
        tot["two_level"] += w * row["two_level_bits"]
        tot["card"] += w * row["card_code_bits"]
    w = tot["weights"]
    summary = {
        "weights": w,
        "streamed_today_bits": args.streamed_bits,
        "fixed_per_layer_bits": round(tot["fixed"] / w, 4),
        "entropy_bits": round(tot["entropy"] / w, 4),
        "two_level_bits": round(tot["two_level"] / w, 4),
        "card_code_short_bits": args.short_bits,
        "card_code_bits": round(tot["card"] / w, 4),
    }
    for key in ("fixed_per_layer_bits", "entropy_bits", "two_level_bits", "card_code_bits"):
        summary[key.replace("_bits", "_vs_today")] = round(
            summary[key] / args.streamed_bits - 1.0, 4
        )
    print(json.dumps(summary, indent=2))
    by_role: dict[str, list] = {}
    for r in rows:
        by_role.setdefault(r["tensor"].split(".")[-2], []).append(r)
    for role, rs in sorted(by_role.items()):
        ww = sum(r["weights"] for r in rs)
        print(
            f"{role:10} routes {min(r['routes'] for r in rs)}-{max(r['routes'] for r in rs)}  "
            f"entropy {sum(r['entropy_bits'] * r['weights'] for r in rs) / ww:.2f}  "
            f"two-level {sum(r['two_level_bits'] * r['weights'] for r in rs) / ww:.2f}  "
            f"short {sorted({r['two_level_short_bits'] for r in rs})}  "
            f"top-256 cover {min(r['top_256_cover'] for r in rs):.2f}-"
            f"{max(r['top_256_cover'] for r in rs):.2f}"
        )
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "artifact": root.name,
        "summary": summary,
        "tensors": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
