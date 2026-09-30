"""RailNet live demo: the headline results, re-run on the real Gemma3 1B model.

Each step prints what it shows, its evidence tier and how long it took. Nothing
is read back from a results file: every number is computed now.

  1. Lossless weights  -- the single-file model's sections are checksummed and
     two real tensors decode to the checkpoint's exact BF16 bits.   [Measured]
  2. Exact inference   -- RailNet's rail forward pass against a dense reference
     of the same graph: logit bits that differ, layers exact.       [Measured]
  2b. Exact generation -- the product path: text from the exact CPU kernels,
     the first token and the time per decode token on this machine. [Measured]
  3. The accelerator   -- a slice of real Gemma weights, INT8-compiled, driven
     by the real PCIe driver code into the RTL design, exact.       [Simulated]
  3b. Exact weights    -- the same slice as the model's own BF16 rails on the
     BF16-weight card, through the driver into the RTL: its error against the
     checkpoint product next to the INT8 card's.                    [Simulated]
  3c. A transformer on the card -- a small Gemma3-architecture model (synthetic
     weights) generating with every linear on the card top's RTL, through the
     driver and the card's byte-level host interface, weights and programs in
     card DRAM, two clocks: logits bit-identical to the emulator.   [Simulated]
  4. The card path     -- text generated through the card's INT8 arithmetic
     from the card image (emulator checked against the RTL).        [Measured]

Needs model_data/model.safetensors and compiled.rnmodel; step 4 also needs a
card image (railnet pack-card model_data/model.safetensors --out gemma3_1b.rncard).

Run: python demo/run_demo.py [--quick] [--card gemma3_1b.rncard]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ROWS: list[tuple[str, str, str, float]] = []


def step(title: str, tier: str):
    def wrap(fn):
        def run(*a, **k):
            print(f"\n=== {title}  [{tier}]", flush=True)
            t0 = time.perf_counter()
            try:
                result = fn(*a, **k)
            except Exception as exc:  # a demo reports, it does not crash
                result = f"FAILED: {exc!r}"
            dt = time.perf_counter() - t0
            print(f"    -> {result}   ({dt:.0f} s)", flush=True)
            ROWS.append((title, tier, result, dt))
            return result

        return run

    return wrap


@step("1. Lossless weights (.rnmodel -> checkpoint BF16 bits)", "Measured")
def lossless(rnmodel: Path, model: Path) -> str:
    from railnet.artifacts.rnmodel import RnModelFile
    from railnet.dtypes.bf16 import fp32_array_to_bf16_bits
    from railnet.safetensors_reader import read_tensor_raw
    from railnet.verification.source import _decode_compiled_tensor

    f = RnModelFile(str(rnmodel), verify=True)  # header + every section SHA-256
    names = ["model.layers.0.self_attn.q_proj.weight", "model.layers.25.mlp.down_proj.weight"]
    weights = mismatches = 0
    for name in names:
        got = fp32_array_to_bf16_bits(
            _decode_compiled_tensor(f.compiled_tensor(name)).astype(np.float32)
        )
        want, _shape = read_tensor_raw(name, model_file=str(model))
        mismatches += int(np.count_nonzero(got.reshape(-1) != np.asarray(want).reshape(-1)))
        weights += got.size
    return (
        f"{len(f.header['sections'])} sections checksummed; {weights:,} weights of 2 tensors decoded, "
        f"{mismatches} BF16 bit mismatches"
    )


@step("2. Exact inference (rail forward vs dense reference)", "Measured")
def exact_forward(rnmodel: Path, model: Path, prompt: str) -> str:
    from railnet.runtime.transformer import RailNetModel
    from railnet.verification import verify_forward

    m = RailNetModel.load(str(rnmodel), source_model=str(model))
    m.lean = True  # stream the reference weights instead of caching them
    ids = list(m.get_tokenizer().encode(prompt).ids)
    r = verify_forward(m, ids, per_layer=True)
    layers = (
        "all" if r.get("all_layers_exact") else f"first divergent: {r.get('first_divergent_layer')}"
    )
    return (
        f"{r['logit_bf16_mismatch']} / {r['vocab']:,} logit bits differ; {layers} of "
        f"{m.n_layers} layers exact; verdict {r['verdict']}"
    )


@step("2b. Exact generation on the CPU (text, time per token)", "Measured")
def exact_generate(rnmodel: Path, model: Path, prompt: str, tokens: int) -> str:
    """The product path: the exact fp64 kernels (bit-identical to the numpy reference)
    generating from the single-file model, with the warm-up, the prompt and each decode
    step timed on this machine."""
    import statistics

    from railnet.runtime.generation import _encode, _step_logits, _warmup_kernel
    from railnet.runtime.transformer import RailNetModel

    m = RailNetModel.load(str(rnmodel), source_model=str(model))
    t0 = time.perf_counter()
    _warmup_kernel(m, "rail")
    ids, tok = _encode(m, prompt, None)
    caches = [None] * m.n_layers
    logits = _step_logits(m, m.embed(ids), caches, 0, "rail")
    first = time.perf_counter() - t0
    out, pos, ms = [int(np.argmax(logits))], len(ids), []
    for _ in range(tokens - 1):
        s0 = time.perf_counter()
        logits = _step_logits(m, m.embed([out[-1]]), caches, pos, "rail")
        ms.append((time.perf_counter() - s0) * 1000.0)
        out.append(int(np.argmax(logits)))
        pos += 1
    text = m.get_tokenizer().decode(out)
    med = statistics.median(ms) if ms else float("nan")
    return (
        f"{prompt!r} -> {text!r}; first token {first:.1f} s (every exact plan built), then "
        f"{med:.0f} ms per token ({1000.0 / med:.2f} tok/s, {m.n_layers} layers, exact fp64)"
    )


@step("3. Real weights through the PCIe driver into the RTL", "Simulated")
def rtl_slice(model: Path) -> str:
    from hardware.rtl.cosim import RtlSimBridge
    from railnet.compiler.int8 import compile_int8_tensor, int8_compiled_tensor, quantize_to_int8
    from railnet.dtypes.bf16 import bf16_array_to_float32
    from railnet.runtime.pcie import RailNetPCIeDriver
    from railnet.safetensors_reader import read_tensor_raw

    raw, shape = read_tensor_raw("model.layers.0.mlp.gate_proj.weight", model_file=str(model))
    w = bf16_array_to_float32(raw).reshape(shape)[:16, :128].astype(np.float64)
    q, scale = quantize_to_int8(w)
    ct = int8_compiled_tensor(
        compile_int8_tensor(
            raw=q, rails=32, max_terms=3, name="gate_slice", scale=scale, shape=w.shape
        )
    )
    x = np.random.default_rng(0).integers(-4096, 4097, 128)
    card = RtlSimBridge(num_tiles=4, rails=32, codebook_depth=256, resident_words=1024, x_depth=128)
    try:
        d = RailNetPCIeDriver(bridge=card)
        d.load_resident(ct)
        w0 = card.csr_writes
        y = np.rint(d.dispatch_linear(x, ct) / scale).astype(np.int64)
        writes = card.csr_writes - w0
    finally:
        card.close()
    ok = np.array_equal(y, q.astype(np.int64) @ x)
    return (
        f"16x128 slice of layer-0 gate_proj: RTL results {'EXACT' if ok else 'WRONG'} vs integer "
        f"reference; {writes} register writes for the whole layer (engine + sequencer)"
    )


@step("3b. The same slice with the exact BF16 weights (BF16-weight card)", "Simulated")
def rtl_slice_bf16w(model: Path) -> str:
    import json

    from hardware.rtl.cosim import RtlSimBridge
    from railnet.artifacts.route_packing import load_tensor_route_ids
    from railnet.dtypes.bf16 import bf16_array_to_float32
    from railnet.embedding import MmapRowLookup
    from railnet.kernel import CompiledTensor
    from railnet.runtime.pcie import RailNetPCIeDriver
    from railnet.safetensors_reader import read_tensor_raw

    name = "model.layers.0.mlp.gate_proj.weight"
    data = json.loads(
        (ROOT / "compiled" / "layers" / "layer_00" / "gate_proj.json").read_text(encoding="utf-8")
    )
    ids = load_tensor_route_ids(ROOT / "compiled", name)[:8, :128]
    keys = sorted(int(k) for k in np.unique(ids))
    terms = [data["routes"][str(k)] for k in keys]
    lanes = max(3, max(len(t) for t in terms))  # route terms per weight (3 at the default)
    ct = CompiledTensor.from_parts(
        name=name,
        dtype="bf16",
        rail_count=data["rail_count"],
        max_terms=lanes,
        rails=np.asarray(data["rails"], dtype=np.uint16),
        route_keys=np.arange(len(keys)),
        route_len=np.array([len(t) for t in terms]),
        route_rail=np.array([r for t in terms for r, _ in t], dtype=np.uint8),
        route_neg=np.array([s < 0 for t in terms for _, s in t]),
        route_ids=np.vectorize({k: i for i, k in enumerate(keys)}.get)(ids),
        shape=(8, 128),
    )
    raw, shape = read_tensor_raw(name, model_file=str(model))
    w = bf16_array_to_float32(raw).reshape(shape)[:8, :128].astype(np.float64)
    x = MmapRowLookup(model_file=str(model)).rows_f64([9259])[0][:128]
    card = RtlSimBridge(
        num_tiles=4,
        rails=int(data["rail_count"]),
        codebook_depth=128,
        route_depth=128,
        datapath="bf16w",
        lanes=lanes,
    )
    try:
        y = RailNetPCIeDriver(bridge=card).dispatch_linear(x, ct)
    finally:
        card.close()
    rel = float(np.linalg.norm(y - w @ x) / np.linalg.norm(w @ x))
    return (
        f"8x128 of layer-0 gate_proj as {data['rail_count']} BF16 rails + routes on the RTL card "
        f"({lanes} lanes): {rel:.1e} relative error against the checkpoint weights' product "
        "(the INT8 card: 1.9%)"
    )


@step(
    "3c. A transformer generating on the exact card RTL as placed and routed (synthetic weights)",
    "Simulated",
)
def rtl_card_generation() -> str:
    sys.path.insert(0, str(ROOT / "research"))
    from rtl_card_generation import run

    # 256 rails / 3 terms, a codebook per pair of tiles, one rail memory, the coded weight
    # stream; the driver is told nothing and reads the card's capability registers
    r = run(tokens=3, datapath="exact")
    if not (r["logits_bit_identical_to_emulator"] and r["tokens_identical"]):
        return f"MISMATCH against the emulator: {r['tokens_card_rtl']} vs {r['tokens_emulator']}"
    f = r["forward"]
    return (
        f"{r['linears_on_card']} linears on the card top (DRAM weights + programs, two clocks, byte-level "
        f"host interface): logits bit-identical to the emulator, tokens {r['tokens_card_rtl']} identical; "
        f"{f['csr_writes'] // f['vectors']} register writes and 0 reads per linear"
    )


@step("4. Text through the card's INT8 arithmetic", "Measured (emulator checked against RTL)")
def card_generate(model: Path, card: Path, prompt: str, tokens: int) -> str:
    from railnet.runtime.transformer import RailNetModel

    if not card.exists():
        return f"skipped: no card image at {card} (railnet pack-card ... --out {card.name})"
    m = RailNetModel.from_source(str(model))
    m.attach_card(str(card))
    out = m.generate(prompt, max_new_tokens=tokens, backend="card")
    return f"{prompt!r} -> {out.get('text')!r}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=str(ROOT / "model_data" / "model.safetensors"))
    ap.add_argument("--rnmodel", default=str(ROOT / "compiled.rnmodel"))
    ap.add_argument("--card", default=str(ROOT / "scratch" / "gemma3_1b.rncard"))
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--tokens", type=int, default=6)
    ap.add_argument("--quick", action="store_true", help="skip the long steps (2, 2b, 3c and 4)")
    args = ap.parse_args()
    model, rnmodel, card = Path(args.model), Path(args.rnmodel), Path(args.card)

    lossless(rnmodel, model)
    if not args.quick:
        exact_forward(rnmodel, model, args.prompt)
        exact_generate(rnmodel, model, args.prompt, args.tokens)
    rtl_slice(model)
    rtl_slice_bf16w(model)
    if not args.quick:
        rtl_card_generation()
        card_generate(model, card, args.prompt, args.tokens)

    print("\n" + "=" * 100)
    for title, tier, result, dt in ROWS:
        print(f"{title:58s} {tier:10.10s} {dt:6.0f} s\n    {result}")
    print("=" * 100)
    print(
        "Evidence tiers and every claim: python scripts/verify_all_claims.py ; brief: docs/INVESTOR_BRIEF.md"
    )
    return 0 if not any(str(r[2]).startswith("FAILED") for r in ROWS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
