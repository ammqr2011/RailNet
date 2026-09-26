"""How far does one tile-grid pass get on real Gemma3 1B rows?

The INT8 tile keeps a per-tile codebook of decoded routes. Real tensors use a
different route for almost every weight, so the codebook depth -- not the
route table -- decides how many inputs one pass can cover, and every pass
re-programs codebook and route table over AXI-Lite (3 CSR writes per entry,
RailNetPCIeDriver._program_pass). This measures that on the real layer-0
route ids with the driver's own chunk planner, for the RTL's default
codebook (64) and larger ones, to size the codebook a real card needs.

It is a planning computation on real route ids -- no simulation, no hardware,
and the tensors are BF16 (the tile grid is INT8), so only the routing
structure is measured, not arithmetic.

Run: python research/hw_codebook_pressure.py [--rows 64]
Writes results/hw_codebook_pressure.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", default=str(ROOT / "compiled"))
    ap.add_argument("--rows", type=int, default=64, help="rows sampled per tensor (16 groups of 4)")
    ap.add_argument("--tiles", type=int, default=4)
    ap.add_argument("--route-depth", type=int, default=512)
    ap.add_argument("--out", default=str(ROOT / "results" / "hw_codebook_pressure.json"))
    args = ap.parse_args()

    from railnet.runtime.pcie import RailNetPCIeDriver
    from railnet.runtime.transformer import RailNetModel

    model = RailNetModel.load(args.artifact, backend="numpy")
    layer = model._linears[0]
    depths = (64, 256, 1024, 2048, 8192)
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "artifact": "compiled (Gemma3 1B), layer 0",
        "tiles": args.tiles,
        "route_depth": args.route_depth,
        "rows_sampled_per_tensor": args.rows,
        "csr_writes_per_entry": 3,
        "tensors": {},
    }
    for role, c in layer.items():
        route_ids = np.asarray(c.route_ids).reshape(c.out_features, -1)
        rows_total = min(args.rows, c.out_features)
        entry = {
            "shape": [int(c.out_features), int(c.in_features)],
            "distinct_routes_in_tensor": int(np.unique(route_ids).size),
            "mean_distinct_routes_per_row": float(
                np.mean([np.unique(route_ids[j]).size for j in range(rows_total)])
            ),
            "by_codebook_depth": {},
        }
        for depth in depths:
            caps = {"route_depth": args.route_depth, "codebook_depth": depth}
            passes, writes = 0, 0
            for g0 in range(0, rows_total, args.tiles):
                rows = range(g0, min(g0 + args.tiles, rows_total))
                chunks = RailNetPCIeDriver._plan_chunks(route_ids, rows, c.in_features, caps)
                passes += len(chunks)
                for k0, k1 in chunks:
                    for j in rows:
                        writes += 3 * (np.unique(route_ids[j, k0:k1]).size + (k1 - k0))
            groups = -(-rows_total // args.tiles)
            entry["by_codebook_depth"][str(depth)] = {
                "passes_per_output_group": passes / groups,
                "mean_inputs_per_pass": c.in_features * groups / passes,
                "csr_writes_per_output_row": writes / rows_total,
                "csr_writes_per_weight": writes / (rows_total * c.in_features),
            }
        report["tensors"][role] = entry
        d64 = entry["by_codebook_depth"]["64"]
        print(
            f"{role:10s} {tuple(entry['shape'])}: distinct/row {entry['mean_distinct_routes_per_row']:7.1f} | "
            f"cb=64: {d64['passes_per_output_group']:5.1f} passes/group, "
            f"{d64['mean_inputs_per_pass']:5.1f} inputs/pass, "
            f"{d64['csr_writes_per_weight']:.2f} CSR writes/weight",
            flush=True,
        )

    report["interpretation"] = (
        "With the RTL's default 64-entry tile codebook a pass covers ~64 inputs of a real row "
        "(rows use a distinct route for most weights); a larger codebook cuts passes until the "
        "route table (route_depth) becomes the limit. But CSR writes per weight stay ~5.5-5.9 "
        "at every codebook depth, because each pass must also rewrite the route table -- one "
        "entry per weight. With in-band AXI-Lite programming, every token therefore re-sends "
        "~6 register writes per weight of the model (~4e9 for Gemma3 1B). The tile grid is a "
        "compute prototype; a card for real models needs the routing tables (~1.1 GB for Gemma3 "
        "1B at 12-13 bits per weight) resident in on-card memory and streamed to the tiles by "
        "DMA. That memory system is not designed yet."
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
