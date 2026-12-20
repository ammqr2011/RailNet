"""How a two-term codebook word with a side table for third terms would fit every compiled tensor.

The card's codebook holds, for each route a layer uses, ``lanes`` = 3 terms (rail, sign,
active: ``term_width(rails)`` bits each). Most routes have one or two terms; a route with
three is rare (about 1-3% of weights). The two-term layout stores two terms per codebook
word and the third terms of a layer's three-term routes in a small side table: the driver
puts those routes last in the layer's codebook, so they sit at consecutive addresses and
the side table is addressed by the route id's low bits (hardware/rtl/bf16w_tile.py,
``cb_side``). A layer fits if it has no more three-term routes than the side table has
entries. "three last" moves every three-term route to the end of the codebook (the first
design); "two blocks" (the driver's, ``_side_layout``) keeps those among the coded
stream's short addresses in a block at the start, which costs the stream nothing.

For every compiled tensor of every model given, this counts the routes the tensor uses,
how many of them have three terms, the weight share they carry, and what moving the
three-term routes last does to the coded weight stream's short codes (``route_code_short``:
an address below 2^short costs 1 + short bits, any other 1 + route_w). It then gives the
codebook bits per tile for the three-term and two-term layouts at the card's depth.

    python3.13 research/codebook_two_term.py --out results/codebook_two_term.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from research.accumulator_width import DEFAULT_DIRS  # noqa: E402


def tensor_stats(comp: Path, entry: dict, short_w: int) -> dict:
    from railnet.artifacts.route_packing import load_route_ids

    art = json.loads((comp / entry["artifact"]).read_text(encoding="utf-8"))
    routes = art["routes"]
    n_ids = max(int(k) for k in routes) + 1
    n_terms = np.zeros(n_ids, dtype=np.int8)
    for k, v in routes.items():
        n_terms[int(k)] = len(v)
    ids = np.asarray(load_route_ids(comp, entry)).reshape(-1)
    counts = np.bincount(ids, minlength=n_ids)
    used = np.flatnonzero(counts)
    c = counts[used]
    t = n_terms[used]
    three = t >= 3
    total = int(c.sum())
    # the driver's frequency order (route_code_short): most frequent first, ties in route order
    freq = np.argsort(-c, kind="stable")
    # "three last": the same, three-term routes moved after every other route
    two = np.lexsort((np.arange(used.size), -c, three.astype(np.int8)))
    s = 1 << short_w
    # the driver's two blocks (pcie.py _side_layout): three-term routes among the 2^short most
    # frequent first, the others last -- each block reordered only within the short or the
    # long addresses
    key = np.where(three[freq], np.where(np.arange(used.size) < s, 0, 2), 1)
    blocks = freq[np.argsort(key, kind="stable")]

    def short_share(order):
        return float(c[order[:s]].sum() / total)

    return {
        "rails": int(art["rail_count"]),
        "used_routes": int(used.size),
        "three_term_routes": int(three.sum()),
        "three_term_weight_share": round(float(c[three].sum() / total), 5),
        "short_share_freq_order": round(short_share(freq), 5),
        "short_share_two_term_order": round(short_share(two), 5),
        "short_share_two_block_order": round(short_share(blocks), 5),
        "three_term_routes_in_short_block": int((three[freq][:s]).sum()),
    }


def term_width(rails: int) -> int:
    return max(9, max(1, (rails - 1).bit_length()) + 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="*", default=DEFAULT_DIRS)
    ap.add_argument("--short", type=int, default=10, help="route_code_short of the card")
    ap.add_argument("--route-w", type=int, default=13, help="route-id bits of the card")
    ap.add_argument("--depth", type=int, default=8192, help="codebook entries a tile holds")
    ap.add_argument("--rails", type=int, default=256, help="rails the card's terms address")
    ap.add_argument("--out", default="results/codebook_two_term.json")
    a = ap.parse_args()
    t0 = time.perf_counter()
    models = {}
    all_three = []
    for d in a.dirs:
        comp = Path(d)
        mf = comp / "manifest.json"
        if not mf.exists():
            print(f"skip {d}", flush=True)
            continue
        man = json.loads(mf.read_text(encoding="utf-8"))
        rows = {}
        s = time.perf_counter()
        for name, e in man["tensors"].items():
            if e.get("status") != "PASS" or "artifact" not in e:
                continue
            rows[name] = tensor_stats(comp, e, a.short)
        three = [r["three_term_routes"] for r in rows.values()]
        all_three += three
        lin = {n: r for n, r in rows.items() if man["tensors"][n].get("role") != "lm_head"}

        def bits(share):  # coded stream bits per weight
            return 1 + a.short + (a.route_w - a.short) * (1 - share)

        w = np.array([r["used_routes"] for r in rows.values()], dtype=float)
        sf = np.array([bits(r["short_share_freq_order"]) for r in rows.values()])
        st = np.array([bits(r["short_share_two_term_order"]) for r in rows.values()])
        sb = np.array([bits(r["short_share_two_block_order"]) for r in rows.values()])
        worst = max(rows.items(), key=lambda kv: kv[1]["three_term_routes"])
        models[d] = {
            "model": man.get("model"),
            "tensors": len(rows),
            "used_routes_max": max(r["used_routes"] for r in rows.values()),
            "three_term_routes_max": max(three),
            "three_term_routes_max_linears": max(
                (r["three_term_routes"] for r in lin.values()), default=0
            ),
            "three_term_routes_p99": int(np.percentile(three, 99)),
            "three_term_weight_share_mean": round(
                float(np.mean([r["three_term_weight_share"] for r in rows.values()])), 5
            ),
            "most_three_term": {"name": worst[0], **worst[1]},
            "stream_bits_per_weight_freq_order_mean": round(float(sf.mean()), 4),
            "stream_bits_per_weight_two_term_order_mean": round(float(st.mean()), 4),
            "stream_bits_per_weight_worst_increase": round(float((st - sf).max()), 4),
            "stream_bits_per_weight_two_block_order_mean": round(float(sb.mean()), 4),
            "stream_bits_per_weight_two_block_worst_increase": round(float((sb - sf).max()), 4),
            "s": round(time.perf_counter() - s, 1),
            "per_tensor": rows,
        }
        del w
        print(json.dumps({k: v for k, v in models[d].items() if k != "per_tensor"}), flush=True)
    tw = term_width(a.rails)
    side_need = max(all_three)
    side = 1 << max(0, (side_need - 1).bit_length())
    fits = {str(1 << b): int(sum(x <= (1 << b) for x in all_three)) for b in range(8, 14)}
    out = {
        "description": "Two-term codebook words plus a side table for third terms: per compiled tensor, the "
        "routes used, how many have three terms (the side-table entries the layer needs) and the coded weight "
        "stream's short-code share with the three-term routes moved last.",
        "evidence_tier": "MEASURED (compiled routes)",
        "card": {
            "depth": a.depth,
            "rails": a.rails,
            "term_bits": tw,
            "route_w": a.route_w,
            "short": a.short,
        },
        "tensors": len(all_three),
        "three_term_routes_max": side_need,
        "side_entries_needed_pow2": side,
        "tensors_fitting_side_entries": fits,
        "codebook_bits_per_tile": {
            "three_term_words": a.depth * 3 * tw,
            "two_term_words_plus_side": a.depth * 2 * tw + side * tw,
            "saving": round(1 - (a.depth * 2 * tw + side * tw) / (a.depth * 3 * tw), 4),
        },
        "models": models,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(
        json.dumps(
            {
                k: out[k]
                for k in (
                    "tensors",
                    "three_term_routes_max",
                    "side_entries_needed_pow2",
                    "tensors_fitting_side_entries",
                    "codebook_bits_per_tile",
                )
            }
        ),
        "->",
        a.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
