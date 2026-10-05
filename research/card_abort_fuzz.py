"""Aborts at random points, on random cards: the next dispatches are exact every time.

tests/hardware/test_card_abort.py aborts a dispatch at chosen points. This draws them: for
each case a seed picks the tokens per pass (1 or 2), the card memory's latency (1-40
cycles), whether the host sits behind the card top's clock crossing, how the dispatch fails
-- the activation DMA stops after a random fraction of the inputs, or the results are never
read (the card backs them up, as the board's FramePad holds them) -- and where. The driver
times out, aborts (CTRL bit 1), and must find the card idle; two dispatches after it must
match the golden model bit for bit, with the model still loaded.

    python research/card_abort_fuzz.py [--cases 40] -> results/card_abort_fuzz.json

SIMULATED (the card's RTL, cycle-accurate, through the driver).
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


def run_case(seed: int) -> dict:
    """One random abort and what followed it."""
    from hardware.rtl.cosim import RtlDmaTransport, RtlSimBridge
    from railnet.cli import SIM_CARD
    from railnet.runtime.card_dma import CardDmaBridge
    from railnet.runtime.card_selftest import golden, synthetic_layer
    from railnet.runtime.pcie import CardTimeoutError, RailNetPCIeDriver

    pick = np.random.default_rng(seed)
    batch = int(pick.choice([1, 2]))
    latency = int(pick.choice([1, 5, 12, 40]))
    card_top = bool(pick.random() < 0.4)
    mode = str(pick.choice(["cut", "unread"]))
    fraction = float(pick.uniform(0.02, 0.98))
    case = {
        "seed": seed,
        "batch": batch,
        "dram_latency": latency,
        "card_top": card_top,
        "mode": mode,
    }
    if mode == "cut":
        case["fraction_sent"] = round(fraction, 3)
    rtl = RtlSimBridge(
        hold_results=True,
        card_top=card_top,
        **dict(
            SIM_CARD,
            weight_port="external",
            prog_port="external",
            dram_latency=latency,
            batch=batch,
        ),
    )
    try:
        bridge = CardDmaBridge(RtlDmaTransport(rtl)) if card_top else rtl
        drv = RailNetPCIeDriver(bridge=bridge)
        rng = np.random.default_rng(seed + 1000)
        ct = synthetic_layer(drv.card_caps(), rng)
        drv.load_resident(ct)

        def exact() -> bool:
            x = rng.standard_normal((batch, ct.in_features))
            x *= 2.0 ** rng.integers(-8, 8, (batch, 1))
            y = np.asarray(drv.dispatch_linear(x if batch > 1 else x[0], ct)).reshape(batch, -1)
            return all(np.array_equal(y[b], golden(ct, x[b], 3)) for b in range(batch))

        case["exact_before"] = exact()
        # the failure
        if mode == "cut" and card_top:
            transport = bridge.transport
            orig = transport.h2c

            def cut_h2c(channel, data, timeout=None):
                if channel:
                    return orig(channel, data, timeout=timeout)
                beats = transport._split(data, transport._beat, 8 * transport._beat)
                rtl._call("stream", beats[: int(len(beats) * fraction)], False)
                raise TimeoutError("the activation DMA stopped")

            transport.h2c = cut_h2c
        elif mode == "cut":

            def cut(x16, timeout=None):
                mask = (1 << rtl.dut.act_w) - 1
                beats = [int(v) & mask for v in np.asarray(x16).astype(np.int64)]
                rtl._call("stream", beats[: int(len(beats) * fraction)], False)
                raise TimeoutError("the activation DMA stopped")

            rtl.stream_activations = cut
        else:
            bridge.read_results = lambda *a, **k: (_ for _ in ()).throw(TimeoutError("no results"))
        x = rng.standard_normal((batch, ct.in_features))
        cycles0 = rtl.cycles
        try:
            drv.dispatch_linear(x if batch > 1 else x[0], ct)
            case["timed_out"] = False
        except CardTimeoutError as err:
            case["timed_out"] = True
            case["stopped_at"] = {
                k: err.state.get(k)
                for k in ("output_group", "output_groups", "inputs_taken", "activation_mode")
            }
        case["abort_cycles"] = rtl.cycles - cycles0
        # the failure is over: the host's own paths again
        if mode == "cut" and card_top:
            bridge.transport.h2c = orig
        elif mode == "cut":
            del rtl.stream_activations
        else:
            del bridge.read_results
        state = drv.card_state()
        case["idle_after"] = not (
            state.get("layer_running") or state.get("aborting") or state.get("fetch_armed")
        )
        case["exact_after"] = [exact(), exact()]
    finally:
        rtl.close()
    case["ok"] = bool(
        case["exact_before"]
        and case["timed_out"]
        and case["idle_after"]
        and all(case["exact_after"])
    )
    return case


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cases", type=int, default=40)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results" / "card_abort_fuzz.json"))
    args = ap.parse_args()
    rows = []
    t0 = time.perf_counter()
    for seed in range(args.first_seed, args.first_seed + args.cases):
        row = run_case(seed)
        rows.append(row)
        print(json.dumps(row), flush=True)
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "cases": len(rows),
        "all_ok": all(r["ok"] for r in rows),
        "failed_seeds": [r["seed"] for r in rows if not r["ok"]],
        "by_mode": {
            m: sum(1 for r in rows if r["mode"] == m) for m in sorted({r["mode"] for r in rows})
        },
        "card_top_cases": sum(1 for r in rows if r["card_top"]),
        "batch2_cases": sum(1 for r in rows if r["batch"] == 2),
        "wall_s": round(time.perf_counter() - t0, 1),
        "rows": rows,
        "evidence_tier": "SIMULATED (cycle-accurate RTL through the driver)",
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"-> {args.out}: {'all ok' if report['all_ok'] else report['failed_seeds']}")
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
