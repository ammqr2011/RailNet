"""A transformer generating with every linear on the card RTL, through the whole host stack.

A small Gemma3-architecture model (synthetic weights, the test suite's configuration) is
packed into an INT8 card image, loaded into the card's DRAM -- weights and every layer's
rails and codebook -- and run with ``RailNetModel(backend="card")`` on ``CardDevice``:

    RailNetModel -> CardDevice -> RailNetPCIeDriver -> CardDmaBridge (the card's bytes)
      -> RtlDmaTransport -> RailNetCardTop in simulation (100 MHz host clock, unrelated
         core clock, in-order DRAM model on the core clock)

and against the same model on ``CardEmulator`` (the bit-exact CPU model of the card that
ran Gemma3 1B, CLM-31): logits bit for bit and the generated tokens.

    python research/rtl_card_generation.py [--tokens 4]   -> results/rtl_card_generation.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CARD = dict(card_top=True, core_period=1.3e-8, num_tiles=4, rails=32, codebook_depth=256, resident_words=8192,
            x_depth=64, route_w=8, weight_port="external", prog_port="external", dram_latency=12, fifo_depth=32)


def run(prompt=(3, 1, 4, 1, 5), tokens: int = 4, workdir: Path | None = None) -> dict:
    from hardware.rtl.cosim import RtlDmaTransport, RtlSimBridge
    from railnet.artifacts.card_image import CardImage, pack_card_image
    from railnet.runtime.card_device import CardDevice
    from railnet.runtime.card_dma import CardDmaBridge
    from railnet.runtime.card_emulator import CardEmulator
    from railnet.runtime.pcie import RailNetPCIeDriver
    from railnet.runtime.transformer import RailNetModel
    from tests.exactness.test_end_to_end_runtime import CFG, _build_model

    # the card image stays memory-mapped while its layers are alive: leave cleanup best-effort
    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True) if workdir is None else None
    root = Path(tmp.name) if tmp else Path(workdir)
    try:
        src, _ = _build_model(np.random.default_rng(0), root)
        image_path = root / "model.rncard"
        pack_card_image(str(src), str(image_path), verbose=False)
        image = CardImage(str(image_path))

        emulated = RailNetModel.from_source(str(src))
        emulated.attach_card(CardEmulator(image))
        t0 = time.perf_counter()
        ref_logits = emulated.forward(list(prompt), backend="card")
        ref = emulated.generate(list(prompt), max_new_tokens=tokens, backend="card")
        t_emu = time.perf_counter() - t0

        rtl = RtlSimBridge(**CARD)
        bridge = CardDmaBridge(RtlDmaTransport(rtl), rtl.hw_caps)
        try:
            t0 = time.perf_counter()
            device = CardDevice(RailNetPCIeDriver(bridge=bridge), image)
            load = {"s": round(time.perf_counter() - t0, 2), "card_memory_bytes": bridge.bytes_card_mem,
                    "csr_writes": rtl.csr_writes}
            on_card = RailNetModel.from_source(str(src))
            on_card.attach_card(device)
            w0, r0, c0, h0, d0 = rtl.csr_writes, rtl.csr_reads, rtl.cycles, bridge.bytes_h2c, bridge.bytes_c2h
            t0 = time.perf_counter()
            logits = on_card.forward(list(prompt), backend="card")
            fwd = {"vectors": device.vectors, "csr_writes": rtl.csr_writes - w0, "csr_reads": rtl.csr_reads - r0,
                   "host_cycles": rtl.cycles - c0, "h2c_bytes": bridge.bytes_h2c - h0,
                   "c2h_bytes": bridge.bytes_c2h - d0, "s": round(time.perf_counter() - t0, 2)}
            v0 = device.vectors
            t0 = time.perf_counter()
            out = on_card.generate(list(prompt), max_new_tokens=tokens, backend="card")
            gen = {"vectors": device.vectors - v0, "s": round(time.perf_counter() - t0, 2)}
        finally:
            rtl.close()
        return {
            "description": __doc__.split("\n\n")[0],
            "evidence_tier": "SIMULATED (cycle-accurate RTL of the card top, two clocks, behavioural DRAM; "
                             "synthetic weights; no board)",
            "measured": time.strftime("%Y-%m-%d"),
            "model": {k: CFG[k] for k in ("model_type", "hidden_size", "intermediate_size", "num_hidden_layers",
                                          "num_attention_heads", "num_key_value_heads", "head_dim", "vocab_size")},
            "card": {k: v for k, v in CARD.items() if k != "card_top"},
            "linears_on_card": len(device.names),
            "prompt": list(prompt),
            "load": load,
            "forward": fwd,
            "logits_bit_identical_to_emulator": bool(np.array_equal(logits, ref_logits)),
            "max_abs_logit_diff": float(np.max(np.abs(logits - ref_logits))),
            "tokens_card_rtl": out["tokens"],
            "tokens_emulator": ref["tokens"],
            "tokens_identical": out["tokens"] == ref["tokens"],
            "generate": gen,
            "emulator_s": round(t_emu, 2),
        }
    finally:
        if tmp:
            tmp.cleanup()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tokens", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "results" / "rtl_card_generation.json"))
    args = ap.parse_args()
    res = run(tokens=args.tokens)
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("logits_bit_identical_to_emulator", "tokens_card_rtl", "tokens_emulator",
                                          "forward", "generate")}, indent=2))
    print(f"-> {args.out}")
    return 0 if res["logits_bit_identical_to_emulator"] and res["tokens_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
