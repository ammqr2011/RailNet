"""The first thing to run on an exact card: does it compute exactly, end to end?

``run_selftest(driver)`` drives a card through the same driver inference uses and checks
every number it returns against the golden model:

1. the card's identity and capability registers (railnet/runtime/card_caps.py) -- a card
   without them, or not an exact (BF16-weight) card, fails here;
2. a synthetic layer shaped to the card it reports -- its rails, lanes, codebook depth,
   tile count (with a partial last output group) -- loaded into card memory as a model's
   layers are (``load_resident``);
3. random activation vectors over many binades dispatched through the layer sequencer, each
   result compared bit for bit with the golden model (the card's exact sum rounded once to
   float32, railnet/runtime/bf16_tile_model.py), and on a batched card a full batch in one
   pass;
4. how long the load and each dispatch took, as the host saw it.

It needs no model files: the layer is made from the card's own description. The same
function runs against the RTL in simulation (``RtlSimBridge``, ``VerilatorBridge``, or the
card top through ``CardDmaBridge``) and against a board (``LitePCIeCardTransport``).

    python -m railnet.cli card-selftest --sim rtl
    python -m railnet.cli card-selftest --litepcie /dev/litepcie0 /dev/litepcie1 csr.csv
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from railnet.runtime.bf16_tile_model import (
    encode_terms,
    exact_tile_row,
    f32_to_bf16_bits,
    term_width,
)


def synthetic_layer(caps: dict, rng: np.random.Generator, in_features: int = 96):
    """A BF16 layer the card described by ``caps`` can hold: its rail count, routes of up
    to ``lanes`` terms within its codebook, three full output groups and a partial one."""
    from railnet.kernel import CompiledTensor

    rails = int(caps["rails"])
    lanes = int(caps.get("lanes") or caps.get("max_terms") or 3)
    tiles = int(caps["num_tiles"])
    routes = int(min(int(caps.get("codebook_depth") or 64), 4 * rails, 240))
    out_f = 3 * tiles + max(1, tiles // 2)
    lens = rng.integers(1, lanes + 1, routes)
    route_rail = np.concatenate([rng.choice(rails, n, replace=False) for n in lens])
    vals = (
        rng.choice([-1, 1], rails) * rng.uniform(1, 2, rails) * 2.0 ** rng.integers(-20, 0, rails)
    ).astype(np.float32)
    # frequent routes first, as a real layer's (the coded stream's short codes)
    ids = np.minimum(rng.geometric(0.05, (out_f, in_features)) - 1, routes - 1)
    return CompiledTensor.from_parts(
        name="card_selftest",
        dtype="bf16",
        rail_count=rails,
        max_terms=lanes,
        rails=f32_to_bf16_bits(vals),
        route_keys=np.arange(routes),
        route_len=lens,
        route_rail=route_rail.astype(np.uint8 if rails <= 256 else np.uint16),
        route_neg=rng.random(int(lens.sum())) < 0.5,
        route_ids=ids,
        shape=(out_f, in_features),
    )


def golden(ct, x: np.ndarray, lanes: int) -> np.ndarray:
    """What an exact card returns for ``x``, from rails and routes: per row the exact sum
    of the weights times the 32-bit block-fixed activations, rounded once to float32, and
    the host's two powers of two."""
    from railnet.runtime.pcie import RailNetPCIeDriver

    q, scale = RailNetPCIeDriver._block_fixed(x, 32)
    bits = f32_to_bf16_bits(np.asarray(ct.rails_f64, dtype=np.float32))
    tw = term_width(ct.rail_count)
    words = [
        encode_terms(
            [
                (int(ct.term_rail[g, t]), int(ct.term_sign[g, t]))
                for t in np.flatnonzero(ct.term_active[g])
            ],
            tw,
        )
        for g in range(ct.term_rail.shape[0])
    ]
    base = int(np.maximum((bits.astype(np.int64) >> 7) & 0xFF, 1).min())
    rows = np.asarray(ct.route_ids)
    f32 = (
        np.array(
            [exact_tile_row(q, rows[j], words, bits, lanes=lanes) for j in range(ct.out_features)],
            dtype=np.uint32,
        )
        .view(np.float32)
        .astype(np.float64)
    )
    return f32 * 2.0 ** (base - 134) * scale


def run_selftest(driver: Any, vectors: int = 8, seed: int = 0, in_features: int = 96) -> dict:
    """Check a card through ``driver`` (a RailNetPCIeDriver on any bridge). Returns a report;
    ``report["verdict"]`` is "PASS" only if every result was exact."""
    report: dict = {"verdict": "FAIL", "checks": {}}
    checks = report["checks"]
    caps = driver.card_caps()
    checks["capability_registers"] = bool(caps)
    if not caps:
        report["reason"] = "the card does not report its configuration (CARD_ID does not read back)"
        return report
    report["caps"] = {k: v for k, v in caps.items() if v not in (None, 0, False)}
    if caps.get("datapath") != "bf16w":
        report["reason"] = f"not an exact card (datapath {caps.get('datapath')!r})"
        return report
    if not int(caps.get("resident_words") or 0) or not caps.get("layer_sequencer"):
        report["reason"] = "the card has no resident weight memory or layer sequencer"
        return report

    rng = np.random.default_rng(seed)
    lanes = int(caps.get("lanes") or 3)
    ct = synthetic_layer(caps, rng, in_features)
    report["layer"] = {
        "out_features": int(ct.out_features),
        "in_features": int(ct.in_features),
        "rails": int(ct.rail_count),
        "routes": int(ct.term_rail.shape[0]),
    }
    t0 = time.perf_counter()
    handle = driver.load_resident(ct)  # aborts whatever a previous run left on the card
    report["load_s"] = round(time.perf_counter() - t0, 4)
    found = getattr(driver, "last_abort", None)
    if found:  # what the card was doing when the self-test found it
        report["card_state_at_start"] = {k: v for k, v in found.items() if v}
    report["card_memory_words"] = int(handle.get("words", 0))
    report["coded_stream"] = bool(handle.get("code_short"))

    exact, times, worst = 0, [], None
    for _ in range(vectors):
        x = rng.standard_normal(ct.in_features) * 2.0 ** rng.integers(-12, 8, ct.in_features)
        t1 = time.perf_counter()
        y = np.asarray(driver.dispatch_linear(x, ct))
        times.append(time.perf_counter() - t1)
        want = golden(ct, x, lanes)
        if np.array_equal(y, want):
            exact += 1
        else:
            bad = int(np.count_nonzero(y != want))
            worst = max(worst or 0, bad)
    checks["dispatches_exact"] = f"{exact}/{vectors}"
    if worst:
        checks["worst_dispatch_rows_wrong"] = worst
    report["dispatch_ms"] = {
        "min": round(1e3 * min(times), 3),
        "median": round(1e3 * float(np.median(times)), 3),
        "max": round(1e3 * max(times), 3),
    }

    batch = int(caps.get("batch") or 1)
    batch_ok = True
    if batch > 1:
        xs = rng.standard_normal((batch, ct.in_features)) * 2.0 ** rng.integers(-12, 8, (batch, 1))
        ys = np.asarray(driver.dispatch_linear(xs, ct))
        rows_ok = sum(np.array_equal(ys[b], golden(ct, xs[b], lanes)) for b in range(batch))
        checks["batched_pass_tokens_exact"] = f"{rows_ok}/{batch}"
        batch_ok = rows_ok == batch
    if exact == vectors and batch_ok:
        report["verdict"] = "PASS"
    else:
        report["reason"] = "results differ from the golden model"
    return report


__all__ = ["golden", "run_selftest", "synthetic_layer"]
