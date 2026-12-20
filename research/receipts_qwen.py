"""Verifiable inference on Qwen2.5-0.5B: prove a greedy generation, verify its receipt.

    python research/receipts_qwen.py --model model_data_qwen/model.safetensors \
        --prompt "The capital of France is" --new 8 --out results/receipts_qwen2_5_0_5b.json

MEASURED on this machine (wall clock, one process): the exact card emulator's generation;
the prover (the same, recording every exact sum); the receipt's size; a designated
verifier's key setup and its verification; public (Fiat--Shamir) verification, key included;
and verification by re-execution (the whole sequence again in one teacher-forced pass on the
exact emulator), the baseline a receipt replaces. Then four forgeries, each of which must be
rejected: one flipped bit in one sum, a sum off by a multiple of one prime, a prover that ran
a weight one ulp off while claiming the model, and a changed token.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator  # noqa: E402
from railnet.runtime.transformer import RailNetModel  # noqa: E402
from railnet.verification import receipts as R  # noqa: E402


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def teacher_forced_tokens(model, card, prompt, tokens) -> tuple[list[int], float]:
    """Re-execution: prompt + tokens[:-1] in one pass on the exact emulator, the greedy
    token after each of the last len(tokens) positions."""
    from railnet.transformer import rms_norm, softcap

    t0 = time.perf_counter()
    model.attach_card(card)
    seq = list(prompt) + list(tokens[:-1])
    caches: list = [None] * model.n_layers
    h, _ = model.run_layers(model.embed(seq), caches, 0, backend="card")
    rows = h[len(prompt) - 1 :]
    hn = np.stack(
        [rms_norm(rows[j : j + 1], model._final_norm, model.ctx)[0] for j in range(len(rows))]
    )
    z = softcap(card.linear(R.lm_head_name(model), hn), model.ctx.final_softcap)
    return [int(t) for t in np.argmax(z, axis=1)], time.perf_counter() - t0


def expect_reject(label, fn) -> dict:
    t0 = time.perf_counter()
    try:
        fn()
    except R.VerificationError as e:
        print(f"  rejected ({label}): {e}", flush=True)
        return {
            "forgery": label,
            "rejected": True,
            "reason": str(e),
            "seconds": time.perf_counter() - t0,
        }
    print(f"  NOT REJECTED ({label})", flush=True)
    return {"forgery": label, "rejected": False, "seconds": time.perf_counter() - t0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model_data_qwen/model.safetensors")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--new", type=int, default=8)
    ap.add_argument("--out", default="results/receipts_qwen2_5_0_5b.json")
    ap.add_argument("--receipt", default=None, help="also save the receipt here")
    a = ap.parse_args()
    mf = str(Path(a.model).resolve())
    res: dict = {
        "model": a.model,
        "prompt": a.prompt,
        "new_tokens": a.new,
        "threads": os.cpu_count(),
    }

    t0 = time.perf_counter()
    digest = R.model_digest(mf)
    res["digest_seconds"] = time.perf_counter() - t0
    res["model_sha256"] = digest

    model = RailNetModel.from_source(mf)
    tok = model.get_tokenizer()
    prompt = tok.encode(a.prompt).ids
    res["prompt_ids"] = prompt
    print(f"prompt {prompt}", flush=True)

    # the exact card emulator's own generation (no receipt), weights cached
    emu = Bf16wCardEmulator(mf, cache=True)
    R.greedy_tokens(model, emu, prompt, 1)  # load the weights once
    t0 = time.perf_counter()
    plain = R.greedy_tokens(model, emu, prompt, a.new)
    res["generate_seconds"] = time.perf_counter() - t0
    res["tokens"] = plain
    res["text"] = tok.decode(plain)
    print(f"generate {res['generate_seconds']:.2f} s: {plain} {res['text']!r}", flush=True)

    card = R.ProvingCard(mf)
    card._bits.update(emu._bits)  # the same weights, already read
    card._e_range.update(emu._e_range)
    t0 = time.perf_counter()
    rc = R.prove(model, mf, prompt, a.new, digest=digest, card=card)
    res["prove_seconds"] = time.perf_counter() - t0
    assert rc.header["tokens"] == plain, "the prover's tokens are the emulator's"
    t0 = time.perf_counter()
    blob = rc.to_bytes()
    res["encode_seconds"] = time.perf_counter() - t0
    res["receipt"] = {
        "calls": len(rc.header["calls"]),
        "sums": int(sum(a.size for a in rc.s_lo)),
        "raw_bytes": rc.raw_nbytes(),
        "compressed_bytes": len(blob),
        "bytes_per_sum": len(blob) / sum(a.size for a in rc.s_lo),
        "commitment": rc.commitment().hex(),
    }
    steps = len(plain)  # prefill + steps - 1 decode steps
    from railnet.runtime.bf16w_card_emulator import join_s128

    bits_seen = 0
    for lo, hi in zip(rc.s_lo, rc.s_hi, strict=True):
        tot = join_s128(lo, hi)
        bits_seen = max(bits_seen, max(abs(int(v)).bit_length() for v in tot.flat))
    res["receipt"]["max_sum_bits_seen"] = bits_seen
    print(
        f"prove {res['prove_seconds']:.2f} s, receipt {len(blob) / 1e6:.2f} MB "
        f"({res['receipt']['raw_bytes'] / 1e6:.2f} MB raw, {res['receipt']['sums']} sums)",
        flush=True,
    )
    if a.receipt:
        Path(a.receipt).write_bytes(blob)
    rc = R.Receipt.from_bytes(blob)

    # designated verifier: key once, then verify
    key = R.make_key(mf, primes=R.DESIGNATED_PRIMES, digest=digest)
    sb = sorted(k.s_bits for k in key.linears.values())
    res["designated_key"] = {
        "primes": len(key.primes),
        "setup_seconds": key.setup_seconds,
        "key_bytes": key.nbytes(),
        "tensors": len(key.linears),
        "s_bits_min": sb[0],
        "s_bits_max": sb[-1],
        "soundness_bits": R.soundness_bits(key.primes, sb[-1]),
    }
    print(
        f"designated key {key.setup_seconds:.1f} s, {key.nbytes() / 1e6:.2f} MB, "
        f"s_bits {sb[0]}..{sb[-1]}",
        flush=True,
    )
    vmodel = RailNetModel.from_source(mf)
    t0 = time.perf_counter()
    v = R.verify(vmodel, rc, key)
    v["seconds"] = time.perf_counter() - t0
    res["designated_verify"] = v
    print(
        f"designated verify {v['seconds']:.2f} s (checks {v['check_seconds']:.2f} s), "
        f"2^-{v['soundness_bits']:.0f}",
        flush=True,
    )

    t0 = time.perf_counter()
    v = R.verify(vmodel, rc, None, mf, primes=R.PUBLIC_PRIMES, digest=digest)
    v["seconds"] = time.perf_counter() - t0
    res["public_verify"] = v
    print(
        f"public verify {v['seconds']:.2f} s (key {v['setup_seconds']:.1f} s), "
        f"2^-{v['soundness_bits']:.0f}",
        flush=True,
    )

    toks, sec = teacher_forced_tokens(vmodel, emu, prompt, plain)
    assert toks == plain, (toks, plain)
    res["reexecute_seconds"] = sec
    print(f"re-execution (teacher forced, one pass) {sec:.2f} s", flush=True)

    # forgeries
    forg = []
    mid = next(i for i, c in enumerate(rc.header["calls"]) if "layers.12.mlp.down_proj" in c[0])

    def flipped():
        bad = R.Receipt(rc.header, list(rc.s_lo), list(rc.s_hi))
        lo = bad.s_lo[mid].copy()
        lo[0, 7] ^= np.uint64(1 << 40)
        bad.s_lo[mid] = lo
        R.verify(vmodel, bad, key)

    def multiple_of_a_prime():
        bad = R.Receipt(rc.header, list(rc.s_lo), list(rc.s_hi))
        p = key.primes[0]
        lo = bad.s_lo[mid].copy()
        lo[0, 3] = lo[0, 3] + np.uint64(p)  # no carry out of 64 bits for these sums
        bad.s_lo[mid] = lo
        R.verify(vmodel, bad, key)

    def wrong_weight():
        name = "model.layers.5.self_attn.q_proj.weight"
        liar = R.ProvingCard(mf)
        liar._bits.update(emu._bits)
        w = emu._bits[name].copy()
        w[10, 20] += 1  # one weight one ulp off
        liar._bits[name] = w
        forged = R.prove(model, mf, prompt, a.new, digest=digest, card=liar)
        res["wrong_weight_tokens"] = forged.header["tokens"]
        R.verify(vmodel, forged, key)

    def changed_token():
        hdr = json.loads(json.dumps(rc.header))
        hdr["tokens"][-1] = (hdr["tokens"][-1] + 1) % 1000
        R.verify(vmodel, R.Receipt(hdr, rc.s_lo, rc.s_hi), key)

    for label, fn in (
        ("one bit of one sum", flipped),
        ("a sum off by a multiple of one prime", multiple_of_a_prime),
        ("a weight one ulp off, the model claimed", wrong_weight),
        ("a changed token", changed_token),
    ):
        forg.append(expect_reject(label, fn))
    res["forgeries"] = forg
    res["steps"] = steps
    res["peak_rss_gb"] = rss_gb()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(f"wrote {a.out}; peak RSS {res['peak_rss_gb']:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
