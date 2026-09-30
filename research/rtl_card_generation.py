"""A transformer generating with every linear on the card RTL, through the whole host stack.

A small Gemma3-architecture model (synthetic weights, the test suite's configuration) runs
with ``RailNetModel(backend="card")`` on the card top in simulation:

    RailNetModel -> CardDevice / ExactCardDevice -> RailNetPCIeDriver -> CardDmaBridge (the
      card's bytes) -> RtlDmaTransport -> RailNetCardTop (100 MHz host clock, unrelated core
      clock, weights and every layer's rails + codebook in an in-order DRAM on the core clock)

* ``--datapath int8``: the model packed into an INT8 card image; compared with
  ``CardEmulator``, the bit-exact CPU model of the card that ran Gemma3 1B (CLM-31).
* ``--datapath bf16w``: the model compiled losslessly (``compile_model``) and its own BF16
  rails and routes loaded into the exact card; compared with ``Bf16wCardEmulator`` (CLM-36)
  and with the exact CPU rail path.

    python research/rtl_card_generation.py [--datapath bf16w] [--tokens 4]
      -> results/rtl_card_generation[_bf16w|_exact].json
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

CARD = dict(
    card_top=True,
    core_period=1.3e-8,
    num_tiles=4,
    rails=32,
    codebook_depth=256,
    resident_words=8192,
    x_depth=64,
    route_w=8,
    weight_port="external",
    prog_port="external",
    dram_latency=12,
    fifo_depth=32,
)
# 4 lanes (the compile allows 4-term routes), 36-bit codebook words in 9-bit x 4-tile card-memory words
CARD_BF16W = dict(CARD, datapath="bf16w", lanes=4, codebook_banks=1, codebook_depth=128, route_w=9)
# the exact card as placed and routed (export --exact-card), with memories sized for this
# model: 256 rails, 3 lanes, a codebook per pair of tiles, one rail memory, the coded stream,
# registered route terms
CARD_EXACT = dict(
    CARD,
    datapath="bf16w",
    rails=256,
    lanes=3,
    codebook_banks=1,
    codebook_depth=256,
    route_w=9,
    codebook_share=2,
    rail_share=True,
    route_code_short=5,
    term_reg=True,
)


def _bf16_bits(a: np.ndarray) -> np.ndarray:
    from railnet.dtypes.bf16 import fp32_array_to_bf16_bits

    return fp32_array_to_bf16_bits(np.asarray(a, dtype=np.float32))


def run(
    prompt=(3, 1, 4, 1, 5), tokens: int = 4, datapath: str = "int8", workdir: Path | None = None
) -> dict:
    from hardware.rtl.cosim import RtlDmaTransport, RtlSimBridge
    from railnet.runtime.card_dma import CardDmaBridge
    from railnet.runtime.pcie import RailNetPCIeDriver
    from railnet.runtime.transformer import RailNetModel
    from tests.exactness.test_end_to_end_runtime import CFG, _build_model

    # the card image stays memory-mapped while its layers are alive: leave cleanup best-effort
    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True) if workdir is None else None
    root = Path(tmp.name) if tmp else Path(workdir)
    extra: dict = {}
    try:
        src, _ = _build_model(np.random.default_rng(0), root)
        if datapath == "int8":
            from railnet.artifacts.card_image import CardImage, pack_card_image
            from railnet.runtime.card_device import CardDevice
            from railnet.runtime.card_emulator import CardEmulator

            image_path = root / "model.rncard"
            pack_card_image(str(src), str(image_path), verbose=False)
            image = CardImage(str(image_path))
            card_cfg = CARD
            emulated = RailNetModel.from_source(str(src))
            emulated.attach_card(CardEmulator(image))
            on_card = RailNetModel.from_source(str(src))

            def make_device(driver):
                return CardDevice(driver, image)
        elif datapath in ("bf16w", "exact"):
            from railnet.compiler.model import compile_model
            from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
            from railnet.runtime.card_device import ExactCardDevice

            t0 = time.perf_counter()
            manifest = compile_model(
                str(src),
                out_dir=str(root / "compiled"),
                rails=256 if datapath == "exact" else 32,
                max_terms=3 if datapath == "exact" else 4,
                max_iters=8,
                verbose=False,
            )
            extra["compile"] = {
                "verdict": manifest["verdict"],
                "linears": manifest["pass_count"],
                "s": round(time.perf_counter() - t0, 1),
            }
            card_cfg = CARD_EXACT if datapath == "exact" else CARD_BF16W
            emulated = RailNetModel.load(str(root / "compiled"))
            emulated.attach_card(Bf16wCardEmulator(str(src)))
            on_card = RailNetModel.load(str(root / "compiled"))

            def make_device(driver):
                return ExactCardDevice(driver, on_card)
        else:
            raise ValueError(f"unknown datapath {datapath!r}")

        t0 = time.perf_counter()
        ref_logits = emulated.forward(list(prompt), backend="card")
        ref = emulated.generate(list(prompt), max_new_tokens=tokens, backend="card")
        t_emu = time.perf_counter() - t0

        rtl = RtlSimBridge(**card_cfg)
        # the exact card as placed is driven from its own capability registers
        bridge = CardDmaBridge(RtlDmaTransport(rtl), None if datapath == "exact" else rtl.hw_caps)
        try:
            t0 = time.perf_counter()
            device = make_device(RailNetPCIeDriver(bridge=bridge))
            load = {
                "s": round(time.perf_counter() - t0, 2),
                "card_memory_bytes": bridge.bytes_card_mem,
                "csr_writes": rtl.csr_writes,
            }
            on_card.attach_card(device)
            w0, r0, c0, h0, d0 = (
                rtl.csr_writes,
                rtl.csr_reads,
                rtl.cycles,
                bridge.bytes_h2c,
                bridge.bytes_c2h,
            )
            t0 = time.perf_counter()
            logits = on_card.forward(list(prompt), backend="card")
            fwd = {
                "vectors": device.vectors,
                "csr_writes": rtl.csr_writes - w0,
                "csr_reads": rtl.csr_reads - r0,
                "host_cycles": rtl.cycles - c0,
                "h2c_bytes": bridge.bytes_h2c - h0,
                "c2h_bytes": bridge.bytes_c2h - d0,
                "s": round(time.perf_counter() - t0, 2),
            }
            v0 = device.vectors
            t0 = time.perf_counter()
            out = on_card.generate(list(prompt), max_new_tokens=tokens, backend="card")
            gen = {"vectors": device.vectors - v0, "s": round(time.perf_counter() - t0, 2)}
        finally:
            rtl.close()

        if datapath == "bf16w":
            exact = emulated.forward(list(prompt), backend="rail")  # the lossless CPU path, float64
            extra["vs_exact_cpu_rail_path"] = {
                "max_rel_logit_diff": float(np.max(np.abs(logits - exact)) / np.max(np.abs(exact))),
                "logits_on_different_bf16_bits": int(
                    np.count_nonzero(_bf16_bits(logits) != _bf16_bits(exact))
                ),
                "logits": int(np.asarray(logits).size),
                "greedy_tokens_rail": emulated.generate(
                    list(prompt), max_new_tokens=tokens, backend="rail"
                )["tokens"],
            }
        return {
            "description": __doc__.split("\n\n")[0],
            "datapath": datapath,
            "evidence_tier": "SIMULATED (cycle-accurate RTL of the card top, two clocks, behavioural DRAM; "
            "synthetic weights; no board)",
            "measured": time.strftime("%Y-%m-%d"),
            "model": {
                k: CFG[k]
                for k in (
                    "model_type",
                    "hidden_size",
                    "intermediate_size",
                    "num_hidden_layers",
                    "num_attention_heads",
                    "num_key_value_heads",
                    "head_dim",
                    "vocab_size",
                )
            },
            "card": {k: v for k, v in card_cfg.items() if k != "card_top"},
            "linears_on_card": len(device.names),
            "prompt": list(prompt),
            **extra,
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
    ap.add_argument(
        "--datapath",
        choices=("int8", "bf16w", "exact"),
        default="int8",
        help="exact: the exact card as placed and routed, driven from its capability registers",
    )
    ap.add_argument("--tokens", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    suffix = {"int8": "", "bf16w": "_bf16w", "exact": "_exact"}[args.datapath]
    out = args.out or str(ROOT / "results" / f"rtl_card_generation{suffix}.json")
    res = run(tokens=args.tokens, datapath=args.datapath)
    Path(out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    keys = [
        "logits_bit_identical_to_emulator",
        "tokens_card_rtl",
        "tokens_emulator",
        "forward",
        "generate",
    ]
    keys += ["vs_exact_cpu_rail_path"] if args.datapath == "bf16w" else []
    print(json.dumps({k: res[k] for k in keys}, indent=2))
    print(f"-> {out}")
    return 0 if res["logits_bit_identical_to_emulator"] and res["tokens_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
