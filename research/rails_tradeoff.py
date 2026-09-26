"""How many rails? Terms per weight and CPU time against the card's per-pass and area cost.

Rails are the per-tensor basis every weight is a signed sum of. More rails let the
learner route values in fewer terms -- less Stage A work, which is what the exact CPU
kernel's time is made of (railnet/csrc/rail_kernel.cpp, v3) -- but every rail is one
more Stage B product per output row, and on the card one more cycle in each of the two
walks over the rails that end a pass (the Stage A flush and the exact Stage B). This
measures, on real Gemma3 1B tensors, each side of that:

* cpu   -- compile_model at each starting rail count (the ladder escalates only when a
          count is not lossless; the count used is recorded): compile seconds, rails
          used, distinct routes, active terms per weight, v3 plan bytes per weight and
          the exact v3 kernel's time per call (warm, median), with the result checked
          bit for bit against the numpy reference (railnet/kernel.py: rail_linear);
* card  -- cycles per pass from the RTL's own counter (RailNetTop, datapath "bf16w",
          weight streaming) at several rail counts and two input lengths, fitted to
          cycles = in_features + fixed(rails), each result checked against the golden
          model;
* pnr   -- the exact BF16-weight tile placed and routed on ECP5-85F at each rail count
          (same flow as research/bf16w_tile_pnr.py): Fmax, LUT4, FF, DSP, block RAM.

    python research/rails_tradeoff.py [--parts cpu,card,pnr] [--rails 64,96,128,192,256]
        -> results/rails_tradeoff.json (a part rerun replaces only its own section)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_TENSORS = (
    "model.layers.0.self_attn.k_proj.weight",
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.0.self_attn.o_proj.weight",
    "model.layers.0.mlp.down_proj.weight",
)


def _terms_per_weight(c) -> float:
    """Active terms per weight: each route's non-zero-sign, in-range terms, weighted by use."""
    active = (c.term_sign != 0) & (c.term_rail >= 0) & (c.term_rail < c.rail_count)
    per_route = active.sum(axis=1)
    ids = np.asarray(c.route_ids).reshape(-1).astype(np.int64)
    return float(per_route[ids].mean())


def part_cpu(args) -> dict:
    from railnet.artifacts.route_packing import load_route_ids
    from railnet.compiler.model import compile_model
    from railnet.kernel import CompiledTensor, rail_linear
    from railnet.runtime.linear import cpp_rail_linear, v3_plan

    rows = []
    rng = np.random.default_rng(0)
    for name in args.tensors:
        for rails in args.rails:
            with tempfile.TemporaryDirectory() as tmp:
                t0 = time.perf_counter()
                man = compile_model(
                    args.model, out_dir=tmp, rails=rails, only=name, verbose=False, jobs=1
                )
                seconds = time.perf_counter() - t0
                entry = man["tensors"][name]
                if man["verdict"] != "PASS" or entry.get("status") != "PASS":
                    raise SystemExit(f"{name} at {rails} rails did not compile losslessly")
                c = CompiledTensor(
                    str(Path(tmp) / entry["artifact"]),
                    load_route_ids(tmp, entry),
                    tuple(entry["shape"]),
                )
            x = rng.standard_normal(c.in_features)
            want = rail_linear(x, c)
            got = cpp_rail_linear(x, c, precision="fp64")  # builds the v3 plan
            if not np.array_equal(got.view(np.uint64), want.view(np.uint64)):
                raise SystemExit(f"{name} at {rails} rails: v3 differs from the reference")
            plan = v3_plan(c, build=False)
            times = []
            for _ in range(args.repeat):
                t1 = time.perf_counter()
                cpp_rail_linear(x, c, precision="fp64")
                times.append((time.perf_counter() - t1) * 1000.0)
            weights = c.out_features * c.in_features
            row = {
                "tensor": name,
                "shape": [c.out_features, c.in_features],
                "rails_requested": rails,
                "rails_used": int(entry["rails"]),
                "compile_seconds": round(seconds, 1),
                "routes": int(c.term_rail.shape[0]),
                "terms_per_weight": round(_terms_per_weight(c), 4),
                "v3_plan_bytes_per_weight": round(plan[0].nbytes / weights, 3) if plan else None,
                "v3_ms_median": round(statistics.median(times), 3),
                "v3_bit_identical_to_reference": True,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    return {
        "method": (
            "compile_model(only=tensor, rails=R, jobs=1) into a temporary directory, the "
            "artifact loaded as the runtime loads it; terms per weight = active terms of each "
            f"weight's route; v3 kernel (all threads) timed warm, median of {args.repeat} "
            "calls, after checking its result bit for bit against rail_linear"
        ),
        "rows": rows,
    }


def part_card(args) -> dict:
    from hardware.rtl.cosim import RtlSimBridge
    from railnet.runtime.pcie import REG_CYCLE_COUNT, RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    tiles, lengths = 4, (32, 128)
    rng = np.random.default_rng(0)
    rows = []
    for rails in args.card_rails:
        card = RtlSimBridge(
            num_tiles=tiles,
            rails=rails,
            codebook_depth=64,
            route_depth=16,
            weight_stream=True,
            datapath="bf16w",
            lanes=4,
        )
        cycles = []
        try:
            for in_f in lengths:
                ct = bf16_tensor(rng, tiles, in_f, rails=rails, routes=48)
                x = rng.standard_normal(in_f)
                y = RailNetPCIeDriver(bridge=card).dispatch_linear(x, ct)
                if not np.array_equal(y, golden(ct, x)):
                    raise SystemExit(f"rails={rails}, in_features={in_f}: not the golden model")
                cycles.append(int(card.read_csr(REG_CYCLE_COUNT)))
        finally:
            card.close()
        per_input = (cycles[1] - cycles[0]) / (lengths[1] - lengths[0])
        fixed = cycles[0] - per_input * lengths[0]
        row = {
            "rails": rails,
            "pass_cycles": dict(zip([str(n) for n in lengths], cycles)),
            "cycles_per_input": per_input,
            "fixed_cycles": fixed,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    fit = np.polyfit([r["rails"] for r in rows], [r["fixed_cycles"] for r in rows], 1)
    return {
        "design": "RailNetTop(datapath='bf16w', weight_stream=True), 4 tiles, 4 lanes",
        "counter": "REG_CYCLE_COUNT (start to done; CSR programming excluded)",
        "rows": rows,
        "fixed_cycles_fit": {
            "per_rail": round(float(fit[0]), 3),
            "constant": round(float(fit[1]), 1),
        },
    }


def part_pnr(args) -> dict:
    import re

    from amaranth.back import rtlil

    from hardware.rtl.bf16w_tile import RailNetBf16wTile
    from hardware.rtl.timing import BUILD, _pnr_ecp5, _synth_ecp5

    BUILD.mkdir(exist_ok=True)
    rows = []
    for rails in args.pnr_rails:
        name = f"bf16w_exact_tile_r{rails}"
        t0 = time.perf_counter()
        (BUILD / f"{name}.il").write_text(
            rtlil.convert(
                RailNetBf16wTile(rails=rails, codebook_depth=256, stage_b="exact"), name=name
            ),
            encoding="utf-8",
            newline="\n",
        )
        res = _pnr_ecp5(name, _synth_ecp5(name), target_freq_mhz=100.0)
        log = (BUILD / f"{name}_pnr.log").read_text(encoding="utf-8", errors="replace")
        ebr = re.search(r"DP16KD:\s*(\d+)/", log)
        res["ecp5_ebr"] = int(ebr.group(1)) if ebr else 0
        res["rails"] = rails
        res["seconds"] = round(time.perf_counter() - t0, 1)
        rows.append(res)
        print(json.dumps(res), flush=True)
    return {
        "device": "LFE5U-85F-8CABGA381, speed 8, 100 MHz target, one seed",
        "tile": "RailNetBf16wTile(codebook_depth=256, stage_b='exact'), 3 lanes",
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=str(ROOT / "model_data" / "model.safetensors"))
    ap.add_argument("--parts", default="cpu,card,pnr")
    ap.add_argument("--rails", default="64,96,128,192,256", help="cpu part: starting rail counts")
    ap.add_argument("--card-rails", default="48,96,192")
    ap.add_argument("--pnr-rails", default="64,96,128,192,256")
    ap.add_argument("--tensor", action="append", help="cpu part (repeatable)")
    ap.add_argument("--repeat", type=int, default=21)
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default=str(ROOT / "results" / "rails_tradeoff.json"))
    args = ap.parse_args()
    args.rails = [int(r) for r in args.rails.split(",")]
    args.card_rails = [int(r) for r in args.card_rails.split(",")]
    args.pnr_rails = [int(r) for r in args.pnr_rails.split(",")]
    args.tensors = args.tensor or list(DEFAULT_TENSORS)

    out = Path(args.out)
    report = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    report.update(
        {
            "description": __doc__.split("\n\n")[0],
            "measured": time.strftime("%Y-%m-%d"),
            "machine": {
                "platform": platform.platform(),
                "cpu_count": os.cpu_count(),
                "numpy": np.__version__,
                "note": args.note,
            },
        }
    )
    parts = {"cpu": part_cpu, "card": part_card, "pnr": part_pnr}
    for part in args.parts.split(","):
        report[part] = parts[part](args)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
