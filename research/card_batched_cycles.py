"""What an output group costs the batched exact card: cycles by tokens per pass.

research/card_layer_cycles.py fits one token's layer cost: a layer of G output groups costs
G x (in_features + per_group) + per_layer. A batched card (batch=B, hardware/rtl/resident.py)
streams each group's inputs once for B tokens but walks the rails once per token and sends B
results per tile, so a group's cost has two parts:

* without overlap, sequential: in_features + per_group(B);
* with overlap (Stage B under the next group's inputs): the longer of the input side,
  in_features + input_extra(B), and the output side, stage_b(B) -- a layer with few inputs
  per group becomes bound by Stage B once B x rails passes in_features.

For each B and mode this runs layers of 2, 4 and 6 output groups at a small and a large
input count through the real driver in cycle-accurate simulation (4 tiles, 256 rails,
3 lanes), checks every token's results against the golden model, and fits
cycles = groups x cycles_per_group + per_layer at each input count. The small input count
gives the output side, the large one the input side.

    python research/card_batched_cycles.py [--batches 1,2,4] -> results/card_batched_cycles.json

``--stage-b-rate R`` builds the card with Stage B walking R rails a cycle (the tiles'
``stage_b_rate``): the output side and the per-layer term's last walk R times shorter
(``--overlap-only`` measures the overlapped card alone).

SIMULATED (cycle-accurate RTL simulation through the real driver).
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

RAILS, LANES, TILES = 256, 3, 4


def measure(
    batch: int, overlap: bool, in_f: int, groups: int, seed: int, stage_b_rate: int = 1
) -> int:
    from hardware.rtl.cosim import RtlSimBridge
    from railnet.runtime.pcie import RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    rng = np.random.default_rng(seed)
    ct = bf16_tensor(rng, TILES * groups, in_f, rails=RAILS, routes=48, max_terms=LANES)
    bridge = RtlSimBridge(
        num_tiles=TILES,
        rails=RAILS,
        codebook_depth=64,
        resident_words=TILES * groups * in_f,
        x_depth=in_f,
        prog_words=RAILS + 64,
        datapath="bf16w",
        lanes=LANES,
        codebook_banks=1,
        overlap=overlap,
        batch=batch,
        max_wait_cycles=400_000,
        stage_b_rate=stage_b_rate,
    )
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        drv.load_resident(ct)
        cycles = []
        for _ in range(2):  # the second dispatch: the layer loaded, the card warm
            x = rng.standard_normal((batch, in_f)) * 2.0 ** rng.integers(-6, 3, (batch, 1))
            c0 = bridge.cycles
            y = drv.dispatch_linear(x, ct)
            cycles.append(bridge.cycles - c0)
            for r in range(batch):
                if not np.array_equal(y[r], golden(ct, x[r], lanes=LANES)):
                    raise SystemExit(f"batch={batch} overlap={overlap} in={in_f}: not golden")
    finally:
        bridge.close()
    return cycles[1]


def fit(pts):
    slope, const = np.polyfit([g for g, _ in pts], [c for _, c in pts], 1)
    resid = max(abs(c - (slope * g + const)) for g, c in pts)
    return round(float(slope), 1), round(float(const), 1), round(float(resid), 1)


def fits_from_rows(rows: list, small_in: int, large_in: int) -> dict:
    """Per (batch, overlap): the per-group and per-layer terms from the measured rows."""
    fits = {}
    for batch in sorted({r["batch"] for r in rows}):
        for overlap in (False, True):
            per_in = {}
            for in_f in (small_in, large_in):
                pts = [
                    (r["groups"], r["steady_cycles"])
                    for r in rows
                    if (r["batch"], r["overlap"], r["in_features"]) == (batch, overlap, in_f)
                ]
                if not pts:
                    continue
                slope, const, resid = fit(pts)
                per_in[in_f] = {
                    "cycles_per_group": slope,
                    "per_layer": const,
                    "max_residual": resid,
                }
            if len(per_in) < 2:
                continue
            small, large = per_in[small_in], per_in[large_in]
            fits[f"batch={batch}, overlap={overlap}"] = {
                "by_in_features": {str(k): v for k, v in per_in.items()},
                # without overlap: in + per_group at every input count
                "per_group_beyond_inputs": round(large["cycles_per_group"] - large_in, 1),
                # with overlap: max(in + input_extra, stage_b)
                "input_extra": round(large["cycles_per_group"] - large_in, 1),
                "stage_b_bound_cycles_per_group": small["cycles_per_group"],
                # the layer's first group takes the host's B x in beats, one per cycle: the
                # per-layer term grows with the input count when B > 1
                "per_layer_at_small_in": small["per_layer"],
                "per_layer_per_input": round(
                    (large["per_layer"] - small["per_layer"]) / (large_in - small_in), 3
                ),
                "small_in": small_in,
            }
    return fits


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--batches", default="1,2,4")
    ap.add_argument("--small-in", type=int, default=64)
    ap.add_argument("--large-in", type=int, default=2048)
    ap.add_argument("--groups", default="2,4,6")
    ap.add_argument("--stage-b-rate", type=int, default=1, help="Stage B's rails a cycle")
    ap.add_argument("--overlap-only", action="store_true")
    ap.add_argument(
        "--refit", action="store_true", help="refit the rows already in --out (no simulation)"
    )
    ap.add_argument("--out", default=str(ROOT / "results" / "card_batched_cycles.json"))
    args = ap.parse_args()
    batches = [int(b) for b in args.batches.split(",")]
    groups = [int(g) for g in args.groups.split(",")]

    if args.refit:
        old = json.loads(Path(args.out).read_text(encoding="utf-8"))
        rows = old["rows"]
    else:
        rows = []
        for batch in batches:
            for overlap in (True,) if args.overlap_only else (False, True):
                for in_f in (args.small_in, args.large_in):
                    for g in groups:
                        seed = 1000 * batch + 10 * g + overlap
                        c = measure(batch, overlap, in_f, g, seed, args.stage_b_rate)
                        rows.append(
                            {"batch": batch, "overlap": overlap, "in_features": in_f, "groups": g}
                            | {"steady_cycles": c}
                        )
                        print(json.dumps(rows[-1]), flush=True)
    fits = fits_from_rows(rows, args.small_in, args.large_in)
    for key, f in fits.items():
        print(json.dumps({key: f}), flush=True)

    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "design": (
            f"ResidentWeightTop(datapath='bf16w', num_tiles={TILES}, rails={RAILS}, "
            f"lanes={LANES}, codebook_banks=1, weight_port='onchip', batch=B"
            + (f", stage_b_rate={args.stage_b_rate}" if args.stage_b_rate > 1 else "")
            + "), layer sequencer"
        ),
        "method": (
            f"layers of {groups} output groups x {args.small_in} and {args.large_in} inputs, "
            "B tokens per dispatch, loaded resident; simulated cycles of the second of two "
            "dispatches (host writes, activation stream, results), every token's results equal "
            "to the golden model; fitted to groups x cycles_per_group + per_layer at each input "
            "count"
        ),
        "model": (
            "a layer of G groups: G x max(in + input_extra, stage_b_bound_cycles_per_group) "
            "+ per_layer_at_small_in + per_layer_per_input x (in - small_in); without overlap "
            "the first term is in + per_group_beyond_inputs at every input count"
        ),
        "rows": rows,
        "fits": fits,
        "evidence_tier": "SIMULATED (cycle-accurate RTL simulation through the real driver)",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
