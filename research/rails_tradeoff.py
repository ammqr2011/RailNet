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

DEFAULT_TENSORS = tuple(
    f"model.layers.0.{'self_attn' if r.endswith(('q_proj', 'k_proj', 'v_proj', 'o_proj')) else 'mlp'}.{r}.weight"
    for r in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
)


def _terms(c) -> np.ndarray:
    """Active terms of each weight's route (non-zero sign, rail in range)."""
    active = (c.term_sign != 0) & (c.term_rail >= 0) & (c.term_rail < c.rail_count)
    per_route = active.sum(axis=1)
    return per_route[np.asarray(c.route_ids).reshape(-1).astype(np.int64)]


def _terms_per_weight(c) -> float:
    return float(_terms(c).mean())


def _compile_variant(args, name, rails, max_terms):
    """compile_model(only=name) at (rails, max_terms): (manifest entry or None, seconds,
    directory). With --cache the directory is kept and reused by a later run."""
    from railnet.compiler.model import compile_model

    if args.cache:
        out = (
            Path(args.cache) / f"{name.split('.')[-2]}_l{name.split('.')[2]}_r{rails}_t{max_terms}"
        )
        done = out / "variant.json"
        if done.exists():
            meta = json.loads(done.read_text(encoding="utf-8"))
            return meta["entry"], meta["seconds"], out
    else:
        out = Path(tempfile.mkdtemp(prefix="rails_"))
    t0 = time.perf_counter()
    man = compile_model(
        args.model,
        out_dir=str(out),
        rails=rails,
        max_terms=max_terms,
        only=name,
        verbose=False,
        jobs=1,
    )
    seconds = round(time.perf_counter() - t0, 1)
    entry = man["tensors"][name]
    if man["verdict"] != "PASS" or entry.get("status") != "PASS":
        entry = None
    if args.cache:
        (out / "variant.json").write_text(
            json.dumps({"entry": entry, "seconds": seconds}), encoding="utf-8"
        )
    return entry, seconds, out


def part_cpu(args) -> dict:
    """Every (rails, terms) variant of a tensor is compiled and checked first, then all of
    them are timed interleaved -- one call each per round, the order rotating -- so that a
    slow stretch of a shared VM falls on every variant alike."""
    import shutil

    from railnet.artifacts.route_packing import load_route_ids
    from railnet.kernel import CompiledTensor, rail_linear
    from railnet.runtime.linear import cpp_rail_linear, rail_linear_batch, v3_plan

    rows = []
    rng = np.random.default_rng(0)
    for name in args.tensors:
        variants = []  # (row, compiled tensor)
        for rails, max_terms in [(r, t) for t in args.terms for r in args.rails]:
            entry, seconds, out = _compile_variant(args, name, rails, max_terms)
            if entry is None:
                row = {
                    "tensor": name,
                    "rails_requested": rails,
                    "max_terms_allowed": max_terms,
                    "lossless": False,
                    "compile_seconds": seconds,
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
                continue
            c = CompiledTensor(
                str(out / entry["artifact"]), load_route_ids(str(out), entry), tuple(entry["shape"])
            )
            artifact_bytes = (out / entry["artifact"]).stat().st_size
            route_map_bytes = (out / entry["route_map"]).stat().st_size
            if not args.cache:
                shutil.rmtree(out, ignore_errors=True)
            terms = _terms(c)
            x = rng.standard_normal(c.in_features)
            want = rail_linear(x, c)
            got = cpp_rail_linear(x, c, precision="fp64")  # builds the v3 plan
            if not np.array_equal(got.view(np.uint64), want.view(np.uint64)):
                raise SystemExit(f"{name} at {rails} rails: v3 differs from the reference")
            plan = v3_plan(c, build=False)
            weights = c.out_features * c.in_features
            hist = np.bincount(terms, minlength=5)
            variants.append(
                (
                    {
                        "tensor": name,
                        "shape": [c.out_features, c.in_features],
                        "rails_requested": rails,
                        "max_terms_allowed": max_terms,
                        "lossless": True,
                        "rails_used": int(entry["rails"]),
                        "compile_seconds": seconds,
                        "routes": int(c.term_rail.shape[0]),
                        "terms_per_weight": round(float(terms.mean()), 4),
                        "max_terms": int(terms.max()),
                        "weights_by_terms": {
                            str(k): int(hist[k]) for k in range(len(hist)) if hist[k]
                        },
                        "route_id_bits": int(entry["route_bit_width"]),
                        "artifact_json_bytes": int(artifact_bytes),
                        "route_map_bytes": int(route_map_bytes),
                        "v3_plan_bytes_per_weight": round(plan[0].nbytes / weights, 3)
                        if plan
                        else None,
                        "v3_bit_identical_to_reference": True,
                    },
                    c,
                )
            )
        if not variants:
            continue
        in_f = variants[0][1].in_features
        x = rng.standard_normal(in_f)
        X = rng.standard_normal((16, in_f))
        single = [[] for _ in variants]
        batch = [[] for _ in variants]
        n = len(variants)
        for rnd in range(args.repeat):
            for i in [(rnd + k) % n for k in range(n)]:
                t1 = time.perf_counter()
                cpp_rail_linear(x, variants[i][1], precision="fp64")
                single[i].append((time.perf_counter() - t1) * 1000.0)
        for rnd in range(max(5, args.repeat // 3)):
            for i in [(rnd + k) % n for k in range(n)]:
                t1 = time.perf_counter()
                rail_linear_batch(X, variants[i][1], backend="cpp", precision="fp64")
                batch[i].append((time.perf_counter() - t1) * 1000.0)
        for i, (row, _c) in enumerate(variants):
            q1, med, q3 = np.percentile(single[i], [25, 50, 75])
            row["v3_ms_median"] = round(float(med), 3)
            row["v3_ms_iqr"] = [round(float(q1), 3), round(float(q3), 3)]
            row["v3_prefill16_ms_median"] = round(statistics.median(batch[i]), 2)
            rows.append(row)
            print(json.dumps(row), flush=True)
        variants.clear()
    return {
        "method": (
            "compile_model(only=tensor, rails=R, max_terms=T, jobs=1), the artifact loaded as "
            "the runtime loads it; terms per weight = active terms of each weight's route; "
            "every variant's v3 result checked bit for bit against rail_linear; then all "
            f"variants of a tensor timed interleaved (all threads, warm): {args.repeat} rounds "
            "of one single-token call each (median, interquartile range) and "
            f"{max(5, args.repeat // 3)} rounds of one 16-token call each, the order rotating "
            "every round"
        ),
        "rows": rows,
    }


def part_card(args) -> dict:
    """Pass cycles by the RTL's counter: the first pass after reset flushes; every later
    one finds the accumulators cleared by the previous pass's Stage B (read-and-clear)."""
    from hardware.rtl.cosim import RtlSimBridge
    from railnet.runtime.pcie import REG_CYCLE_COUNT, RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    tiles, lengths = 4, (32, 128, 32)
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
            driver = RailNetPCIeDriver(bridge=card)
            for in_f in lengths:
                ct = bf16_tensor(rng, tiles, in_f, rails=rails, routes=48)
                x = rng.standard_normal(in_f)
                if not np.array_equal(driver.dispatch_linear(x, ct), golden(ct, x)):
                    raise SystemExit(f"rails={rails}, in_features={in_f}: not the golden model")
                cycles.append(int(card.read_csr(REG_CYCLE_COUNT)))
        finally:
            card.close()
        row = {
            "rails": rails,
            "pass_cycles": [{"in_features": n, "cycles": c} for n, c in zip(lengths, cycles)],
            "first_pass_fixed_cycles": cycles[0] - lengths[0],
            "steady_fixed_cycles": cycles[1] - lengths[1],
        }
        if cycles[2] - lengths[2] != row["steady_fixed_cycles"]:
            raise SystemExit(f"rails={rails}: steady passes disagree {cycles}")
        rows.append(row)
        print(json.dumps(row), flush=True)
    r = [row["rails"] for row in rows]
    first = np.polyfit(r, [row["first_pass_fixed_cycles"] for row in rows], 1)
    steady = np.polyfit(r, [row["steady_fixed_cycles"] for row in rows], 1)
    return {
        "design": "RailNetTop(datapath='bf16w', weight_stream=True), 4 tiles, 4 lanes",
        "counter": "REG_CYCLE_COUNT (start to done; CSR programming excluded)",
        "rows": rows,
        "first_pass_fixed_fit": {
            "per_rail": round(float(first[0]), 3),
            "constant": round(float(first[1]), 1),
        },
        "steady_fixed_fit": {
            "per_rail": round(float(steady[0]), 3),
            "constant": round(float(steady[1]), 1),
        },
    }


def part_pnr(args) -> dict:
    import re

    from amaranth.back import rtlil

    from hardware.rtl.bf16w_tile import RailNetBf16wTile
    from hardware.rtl.timing import BUILD, _pnr_ecp5, _synth_ecp5

    BUILD.mkdir(exist_ok=True)
    rows = []
    for lanes, rails in [(n, r) for n in args.pnr_lanes for r in args.pnr_rails]:
        name = f"bf16w_exact_tile_r{rails}_l{lanes}"
        t0 = time.perf_counter()
        tile = RailNetBf16wTile(rails=rails, codebook_depth=256, stage_b="exact", lanes=lanes)
        (BUILD / f"{name}.il").write_text(
            rtlil.convert(tile, name=name),
            encoding="utf-8",
            newline="\n",
        )
        res = _pnr_ecp5(name, _synth_ecp5(name), target_freq_mhz=100.0)
        log = (BUILD / f"{name}_pnr.log").read_text(encoding="utf-8", errors="replace")
        ebr = re.search(r"DP16KD:\s*(\d+)/", log)
        res["ecp5_ebr"] = int(ebr.group(1)) if ebr else 0
        res["rails"] = rails
        res["lanes"] = lanes
        res["seconds"] = round(time.perf_counter() - t0, 1)
        rows.append(res)
        print(json.dumps(res), flush=True)
    return {
        "device": "LFE5U-85F-8CABGA381, speed 8, 100 MHz target, one seed",
        "tile": "RailNetBf16wTile(codebook_depth=256, stage_b='exact', lanes=L)",
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=str(ROOT / "model_data" / "model.safetensors"))
    ap.add_argument("--parts", default="cpu,card,pnr")
    ap.add_argument(
        "--rails", default="96,128,192,256,384,512", help="cpu part: starting rail counts"
    )
    ap.add_argument(
        "--terms", default="4", help="cpu part: route terms allowed per weight (max_terms)"
    )
    ap.add_argument("--card-rails", default="48,96,192,256,512")
    ap.add_argument("--pnr-rails", default="96,128,192,256,384,512,1024")
    ap.add_argument("--pnr-lanes", default="3,4", help="pnr part: route terms per weight")
    ap.add_argument("--tensor", action="append", help="cpu part (repeatable)")
    ap.add_argument("--repeat", type=int, default=41)
    ap.add_argument(
        "--cache", default=None, help="cpu part: keep compiled variants here and reuse them"
    )
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default=str(ROOT / "results" / "rails_tradeoff.json"))
    args = ap.parse_args()
    args.rails = [int(r) for r in args.rails.split(",")]
    args.card_rails = [int(r) for r in args.card_rails.split(",")]
    args.pnr_rails = [int(r) for r in args.pnr_rails.split(",")]
    args.terms = [int(t) for t in args.terms.split(",")]
    args.pnr_lanes = [int(n) for n in args.pnr_lanes.split(",")]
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
