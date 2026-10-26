"""How far below the card's 11.39 bits a weight can a lossless route-id code go? Huffman
codes and contexts, measured on every linear of the compiled model.

The card streams each weight's route id in a two-level code (route_id_entropy.py: 11.39 bits
a weight on Gemma3 1B against an order-0 entropy of 10.44). Where weights stream from card
memory, a token's time is the weight bytes over the bandwidth (docs/MAIN_DESIGN.md), so
every bit saved is speed. For each linear this measures:

* huffman      -- a canonical Huffman code per tensor (a decoder reads a code a cycle from
                  a table of the tensor's lengths): its exact average length;
* entropy      -- the order-0 entropy, the floor of any code that looks at a weight alone;
* order-1 row  -- H(id | the same row's previous id): the stream's own predecessor (a tile
                  takes one row's weights in input order), the floor of a code with that
                  context -- but its tables are as many as there are routes;
* class-K row  -- H(id | the previous id's frequency class, K classes: the 2^j most frequent
                  routes, j = 0..K-2, and the rest): a context a decoder can hold (K tables);
* order-1 col  -- H(id | the previous row's id in the same column): the tile beside it;
* the table cost of each, in bits a weight (lengths of 5 bits a route a table).

    python research/route_id_coding.py [--artifact compiled] -> results/route_id_coding.json

MEASURED (on the compiled checkpoint's route ids).
"""

from __future__ import annotations

import argparse
import heapq
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def entropy(counts: np.ndarray) -> float:
    c = counts[counts > 0].astype(np.float64)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def huffman_lengths(counts: np.ndarray) -> np.ndarray:
    """Code lengths of a Huffman code for the nonzero counts (in their order)."""
    c = [int(x) for x in counts if x > 0]
    if len(c) == 1:
        return np.ones(1, dtype=np.int64)
    heap = [(x, i, (i,)) for i, x in enumerate(c)]
    heapq.heapify(heap)
    depth = np.zeros(len(c), dtype=np.int64)
    k = len(c)
    while len(heap) > 1:
        a, _, sa = heapq.heappop(heap)
        b, _, sb = heapq.heappop(heap)
        for s in sa + sb:
            depth[s] += 1
        heapq.heappush(heap, (a + b, k, sa + sb))
        k += 1
    return depth


def limited_lengths(counts: np.ndarray, max_len: int) -> np.ndarray:
    """Code lengths of an optimal prefix code no longer than ``max_len`` bits (package-merge)
    for the nonzero counts, in their order: a decoder's table of 2^max_len at most."""
    c = [int(x) for x in counts if x > 0]
    n = len(c)
    if n == 1:
        return np.ones(1, dtype=np.int64)
    if n > 1 << max_len:
        raise ValueError(f"{n} symbols need codes longer than {max_len} bits")
    leaves = sorted((w, (i,)) for i, w in enumerate(c))
    level = list(leaves)
    for _ in range(max_len - 1):
        packages = [(level[k][0] + level[k + 1][0], level[k][1] + level[k + 1][1])
                    for k in range(0, len(level) - 1, 2)]  # fmt: skip
        level = sorted(leaves + packages, key=lambda t: t[0])
    lengths = np.zeros(n, dtype=np.int64)
    for _, syms in level[: 2 * n - 2]:
        for sym in syms:
            lengths[sym] += 1
    return lengths


def conditional_entropy(x: np.ndarray, ctx: np.ndarray) -> float:
    """H(x | ctx) over the pairs, in bits."""
    pairs = ctx.astype(np.int64) << 20 | x.astype(np.int64)
    _, joint = np.unique(pairs, return_counts=True)
    _, marg = np.unique(ctx, return_counts=True)
    n = float(len(x))
    hj = -(joint / n * np.log2(joint / n)).sum()
    hc = -(marg / n * np.log2(marg / n)).sum()
    return float(hj - hc)


def tensor_stats(ids: np.ndarray, classes: int) -> dict:
    """ids: (out, in) route ids."""
    flat = ids.reshape(-1).astype(np.int64)
    counts = np.bincount(flat)
    n = len(flat)
    routes = int(np.count_nonzero(counts))
    lengths = huffman_lengths(counts)
    nz = counts[counts > 0]
    huff = float((nz * lengths).sum() / n)
    huff16 = float((nz * limited_lengths(counts, 16)).sum() / n)
    # frequency classes: rank 0 alone, ranks [1, 2), [2, 4), ... and the rest
    order = np.argsort(-counts, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    edges = [2**j for j in range(classes - 1)]
    cls = np.searchsorted(np.array(edges), rank, side="right")  # 0 .. classes - 1
    row_prev = ids[:, :-1].reshape(-1).astype(np.int64)
    row_next = ids[:, 1:].reshape(-1).astype(np.int64)
    col_prev = ids[:-1, :].reshape(-1).astype(np.int64)
    col_next = ids[1:, :].reshape(-1).astype(np.int64)
    table = routes * 5 / n  # a table of 5-bit lengths a context
    return {
        "weights": n,
        "routes": routes,
        "entropy_bits": round(entropy(counts), 4),
        "huffman_bits": round(huff, 4),
        "huffman_max_len": int(lengths.max()),
        "huffman16_bits": round(huff16, 4),  # no code longer than 16 bits
        "order1_row_bits": round(conditional_entropy(row_next, row_prev), 4),
        "order1_row_tables_bits": round(table * routes, 4),
        f"class{classes}_row_bits": round(conditional_entropy(row_next, cls[row_prev]), 4),
        f"class{classes}_row_tables_bits": round(table * classes, 4),
        "order1_col_bits": round(conditional_entropy(col_next, col_prev), 4),
        "table_bits": round(table, 4),
    }


def main() -> int:
    from railnet.artifacts.route_packing import load_tensor_route_ids

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", default=str(ROOT / "compiled"))
    ap.add_argument("--classes", type=int, default=16)
    ap.add_argument("--out", default=str(ROOT / "results" / "route_id_coding.json"))
    args = ap.parse_args()
    root = Path(args.artifact)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["tensors"]
    rows = []
    t0 = time.perf_counter()
    for name in manifest:
        ids = np.asarray(load_tensor_route_ids(str(root), name))
        if ids.ndim != 2:
            continue
        rows.append({"tensor": name, **tensor_stats(ids, args.classes)})
        print(name, rows[-1]["huffman_bits"], rows[-1]["entropy_bits"], flush=True)
    w = sum(r["weights"] for r in rows)
    keys = [k for k in rows[0] if k.endswith("_bits")]
    summary = {"weights": w, "tensors": len(rows)}
    for k in keys:
        summary[k] = round(sum(r[k] * r["weights"] for r in rows) / w, 4)
    card = json.loads((ROOT / "results" / "route_id_entropy.json").read_text())["summary"]
    summary["card_code_bits"] = card["card_code_bits"]
    summary["huffman_plus_table_bits"] = round(summary["huffman_bits"] + summary["table_bits"], 4)
    summary["class_plus_tables_bits"] = round(
        summary[f"class{args.classes}_row_bits"] + summary[f"class{args.classes}_row_tables_bits"],
        4,
    )
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "evidence_tier": "MEASURED (the compiled checkpoint's route ids)",
        "artifact": str(root),
        "wall_s": round(time.perf_counter() - t0, 1),
        "summary": summary,
        "tensors": rows,
    }
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
