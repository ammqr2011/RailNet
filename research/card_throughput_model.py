"""What would a RailNet card do per token? A model built on measured numbers.

MODELLED, not measured on hardware. It combines:

* measured -- cycles per tile-grid pass from the RTL's own counter
  (results/pass_cycles.json: in_features + fixed), Fmax and LUT/FF/EBR per tile
  from nextpnr on ECP5-85F (results/fpga_scaling_stream_t*.json), and the real
  Gemma3 1B linear shapes (compiled/manifest.json);
* assumed, and stated per scenario -- the tile count N, the card's weight-memory
  bandwidth, and the cost of one host MMIO register write over PCIe.

For an INT8 (W8A16) Gemma3 1B token with resident weights, three costs:

* compute: sum over linears of ceil(out/N) passes x (in + fixed) cycles;
* weight memory: one 8-bit route id per weight streamed from card memory
  (an INT8 layer has <= 256 routes, so 8 bits address them all; the resident top
  packs them at ResidentWeightTop(route_w=8), co-simulated exact);
* host programming: rails + codebook per linear -- as the driver first did it
  (three writes per entry, every tile separately), with one broadcast
  REG_PROG_DATA_INC per entry (independent of N), and as it does now: the
  layer's rails + codebook sit in card program memory and an on-card engine
  programs the tiles after two register writes (REG_PLAYER_BASE, REG_PLAYER_GO),
  and an on-card layer sequencer runs every output group of the linear from four
  more (no per-pass control writes, no status reads).

The resident top already overlaps weight streaming with compute: its prefetch FIFO
fills while a pass runs, and results/dram_latency_sweep.json shows a 4-group layer at
half memory bandwidth taking 2,163 cycles against a 2,048-cycle memory bound (+5.6%),
not the 3,470 a serialized fetch would need. So "RTL as built" is the max of compute
(plus the on-card engine) and weight memory, plus the host's six writes per linear;
the serialized sum is kept as a conservative bound.

This is the INT8 path the tile grid implements, not RailNet's lossless BF16 CPU
path. Run: python research/card_throughput_model.py
Writes results/card_throughput_model.json.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAILS = 32
CODEBOOK = 256  # every int8 value has one route
CSR_PER_ENTRY = 3  # REG_PROG_ADDR, REG_PROG_DATA, REG_PROG_CTRL
CTRL_WRITES_PER_PASS = 6
STATUS_READS_PER_PASS = 1

SCENARIOS = {
    # name: (tiles, weight-memory GB/s, note)
    "ECP5-85F dev board, 4 tiles (as placed & routed)": (
        4,
        1.1,
        "DDR3 x16 @ 800 MT/s, ~70% efficiency",
    ),
    "ECP5-85F dev board, max tiles that fit": (None, 1.1, "tiles limited by LUTs; same DDR3"),
    "Mid-range PCIe FPGA card, 64 tiles": (64, 9.0, "DDR4 x64 @ 1600 MT/s, ~70% efficiency"),
    "Large PCIe FPGA card, 256 tiles": (256, 17.9, "2x DDR4 x64 @ 1600 MT/s, ~70% efficiency"),
}
MMIO_WRITE_US = 0.5  # one posted 32-bit register write over PCIe (assumed)
MMIO_READ_US = 1.0  # one non-posted read (status poll; assumed)
ECP5_85F_LUT4 = 83640


def linear_shapes():
    manifest = json.loads((ROOT / "compiled" / "manifest.json").read_text(encoding="utf-8"))
    return [tuple(e["shape"]) for e in manifest["tensors"].values() if e.get("status") == "PASS"]


def load_json(name):
    p = ROOT / "results" / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> int:
    shapes = linear_shapes()
    weights = sum(o * i for o, i in shapes)
    cyc = load_json("pass_cycles.json")
    per_input = cyc["fit"]["replayed_pass_cycles"]["cycles_per_input"]
    fixed = cyc["fit"]["replayed_pass_cycles"]["fixed_cycles"]

    scaling = {}
    for n in (1, 4, 8):
        r = load_json(f"fpga_scaling_stream_t{n}.json")
        if r and r.get("status") == "PNR_COMPLETED":
            scaling[n] = r
    if len(scaling) >= 2:
        ns = sorted(scaling)
        lut_per_tile = (
            scaling[ns[-1]]["resources"]["lut4"] - scaling[ns[0]]["resources"]["lut4"]
        ) / (ns[-1] - ns[0])
        lut_base = scaling[ns[0]]["resources"]["lut4"] - lut_per_tile * ns[0]
        fmax = min(r["achieved_fmax_mhz"] for r in scaling.values())
    else:
        raise SystemExit(
            "run the 1/4/8-tile harness P&R first (results/fpga_scaling_stream_t*.json)"
        )
    max_tiles_ecp5 = int((ECP5_85F_LUT4 * 0.85 - lut_base) // lut_per_tile)

    rows = {}
    for name, (tiles, bw_gbs, note) in SCENARIOS.items():
        n = tiles or max_tiles_ecp5
        f_hz = fmax * 1e6
        passes = sum(math.ceil(o / n) for o, _i in shapes)
        cycles = sum(math.ceil(o / n) * (per_input * i + fixed) for o, i in shapes)
        compute_s = cycles / f_hz
        memory_s = weights * 1.0 / (bw_gbs * 1e9)  # 1 byte per weight
        prog_entries = RAILS + CODEBOOK
        ctrl_s = (
            passes
            * (CTRL_WRITES_PER_PASS * MMIO_WRITE_US + STATUS_READS_PER_PASS * MMIO_READ_US)
            * 1e-6
        )
        csr_per_tile = (
            len(shapes) * n * prog_entries * CSR_PER_ENTRY * MMIO_WRITE_US * 1e-6 + ctrl_s
        )
        # one address write per block (rails, codebook) + one write per entry
        csr_today = len(shapes) * (2 + prog_entries) * MMIO_WRITE_US * 1e-6 + ctrl_s
        csr_engine = len(shapes) * 2 * MMIO_WRITE_US * 1e-6 + ctrl_s  # base + go per linear
        csr_seq = len(shapes) * 6 * MMIO_WRITE_US * 1e-6  # engine 2 + sequencer 4, no per-pass
        # the engine itself: one entry per cycle, per linear, on the card
        engine_s = len(shapes) * (prog_entries + 2) / f_hz

        def tok(parts, overlap):
            t = max(parts) if overlap else sum(parts)
            return {"ms_per_token": round(t * 1e3, 2), "tokens_per_s": round(1.0 / t, 3)}

        rows[name] = {
            "tiles": n,
            "weight_memory_GBps": bw_gbs,
            "memory_note": note,
            "clock_MHz": fmax,
            "est_lut4": int(lut_base + lut_per_tile * n),
            "passes_per_token": passes,
            "compute_ms": round(compute_s * 1e3, 2),
            "weight_memory_ms": round(memory_s * 1e3, 2),
            "host_programming_ms": {
                "before: 3 writes per entry per tile": round(csr_per_tile * 1e3, 2),
                "broadcast + auto-increment": round(csr_today * 1e3, 2),
                "on-card programming engine": round(csr_engine * 1e3, 2),
                "today: engine + layer sequencer": round(csr_seq * 1e3, 3),
            },
            "on_card_engine_ms": round(engine_s * 1e3, 3),
            "per_token": {
                "before: serialized, per-tile CSR": tok([compute_s, memory_s, csr_per_tile], False),
                "broadcast CSR, serialized": tok([compute_s, memory_s, csr_today], False),
                "engine, serialized": tok([compute_s, memory_s, csr_engine + engine_s], False),
                "today: engine + sequencer, serialized": tok(
                    [compute_s, memory_s, csr_seq + engine_s], False
                ),
                "target: overlapped": tok([compute_s + engine_s, memory_s, csr_seq], True),
                # what the RTL does (dram_latency_sweep): streaming overlaps compute, the
                # host's writes do not
                "rtl as built: overlapped streaming": tok(
                    [max(compute_s + engine_s, memory_s) + csr_seq], False
                ),
            },
            "bound_in_target": max(
                ("compute", compute_s),
                ("weight memory", memory_s),
                ("host programming", csr_seq),
                key=lambda kv: kv[1],
            )[0],
        }
        t = rows[name]["per_token"]
        print(
            f"{name}: N={n}, compute {rows[name]['compute_ms']} ms, memory {rows[name]['weight_memory_ms']} ms, "
            f"CSR before {rows[name]['host_programming_ms']['before: 3 writes per entry per tile']} ms, "
            f"today {rows[name]['host_programming_ms']['today: engine + layer sequencer']} ms -> "
            f"before {t['before: serialized, per-tile CSR']['tokens_per_s']} tok/s, "
            f"broadcast {t['broadcast CSR, serialized']['tokens_per_s']} tok/s, "
            f"serialized {t['today: engine + sequencer, serialized']['tokens_per_s']} tok/s, "
            f"RTL as built {t['rtl as built: overlapped streaming']['tokens_per_s']} tok/s, "
            f"target {t['target: overlapped']['tokens_per_s']} tok/s "
            f"({rows[name]['bound_in_target']}-bound)",
            flush=True,
        )

    report = {
        "description": __doc__.split("\n\n")[0],
        "evidence_tier": "MODELLED (inputs: measured RTL cycles + nextpnr Fmax/LUTs; assumed tile counts, memory bandwidth, MMIO cost)",
        "computed": time.strftime("%Y-%m-%d"),
        "model": "Gemma3 1B, INT8 W8A16, resident weights; 182 linears, "
        f"{weights:,} weights per token; LM head and attention math not included",
        "measured_inputs": {
            "pass_cycles": f"{per_input} x in_features + {fixed} (results/pass_cycles.json, rails={RAILS})",
            "fmax_MHz_min_over_1_4_8_tiles": fmax,
            "lut4_per_tile": round(lut_per_tile, 1),
            "lut4_base": round(lut_base, 1),
            "scaling_runs": {
                n: {k: r[k] for k in ("achieved_fmax_mhz", "resources")} for n, r in scaling.items()
            },
        },
        "assumptions": {
            "mmio_write_us": MMIO_WRITE_US,
            "mmio_read_us": MMIO_READ_US,
            "route_id_bytes_per_weight": 1,
            "clock_for_larger_grids": "same as the measured minimum Fmax (not measured above 8 tiles)",
            "ecp5_85f_usable_lut_fraction": 0.85,
        },
        "scenarios": rows,
        "reading": (
            "Per token the grid does one weight per tile per cycle, so compute time falls as 1/N; "
            "streaming ~0.7 GB of 8-bit route ids per token from card memory does not, so a card "
            "becomes memory-bound -- like every LLM accelerator. Per-tile CSR programming grew with "
            "N and dominated large grids (the model found it: 20 s per token at 256 tiles); broadcast "
            "auto-increment writes made it independent of N, the on-card programming engine and layer "
            "sequencer now reduce it to six register writes per linear. What remains between 'today' and "
            "'target' is overlapping compute with weight streaming. None of this has run on a board."
        ),
    }
    out = ROOT / "results" / "card_throughput_model.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
