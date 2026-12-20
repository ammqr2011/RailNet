"""The tied LM head on the real Gemma3 1B embedding: the defined-order kernel vs dgemv.

Per decode token the tied LM head computes E @ h over the (262,144 x 1,152) BF16
embedding. Until 2026-09-26 that was BLAS dgemv over 32,768-row chunks, each first
widened to a float64 copy (by the native table decode on every core, the day's first
step: ~300 MB written and read again per chunk). Now every backend sums each logit in
one defined order (railnet/embedding.py: LM_HEAD_ORDER_VERSION) with a kernel that
reads the BF16 table as stored.

Checked here on the real table before anything is timed: the kernel equals its numpy
reference (lm_head_reference) bit for bit, and differs from the dgemv logits only by
rounding (reported: the largest difference relative to the largest logit, and whether
the greedy token is the same).

Run: python benchmarks/benchmark_lm_head.py [--repeat 11] [--note ...]
Writes results/lm_head_benchmark.json.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def dgemv_lm_head(rows: np.ndarray, h: np.ndarray, buf: np.ndarray, chunk: int) -> np.ndarray:
    """The LM head before its defined order: widen each chunk to float64, then dgemv."""
    import railnet.embedding as E

    out = np.empty(rows.shape[0])
    for s in range(0, rows.shape[0], chunk):
        k = min(chunk, rows.shape[0] - s)
        E.decode_into(rows[s : s + k], buf[:k], "bf16")
        np.dot(buf[:k], h, out=out[s : s + k])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=str(ROOT / "model_data" / "model.safetensors"))
    ap.add_argument("--repeat", type=int, default=11)
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default=str(ROOT / "results" / "lm_head_benchmark.json"))
    args = ap.parse_args()

    import railnet.embedding as E

    if E._native_lm_head() is None or E._native_lut_decoder() is None:
        raise SystemExit("the native library (railnet_lm_head_fp64) is not available")
    emb = E.MmapRowLookup(model_file=args.model)
    rows = emb._rows
    rng = np.random.default_rng(0)
    h = rng.standard_normal(emb.hidden) * 4.0

    def timed(fn) -> tuple[np.ndarray, list[float]]:
        first = fn()  # warm: pages the table in
        times = []
        for _ in range(args.repeat):
            t0 = time.perf_counter()
            again = fn()
            times.append((time.perf_counter() - t0) * 1000.0)
            if not np.array_equal(again.view(np.uint64), first.view(np.uint64)):
                raise SystemExit("an LM head is not deterministic run to run")
        return first, times

    chunk = 32768  # the dgemv path's chunk (part of its numerics)
    buf = np.empty((chunk, emb.hidden))
    # the kernel first: OpenBLAS threads spin for a while after a dgemv and would take
    # cores from it (the runtime's LM head no longer calls BLAS)
    new, t_new = timed(lambda: emb.logits_chunked(h))
    old, t_old = timed(lambda: dgemv_lm_head(rows, h, buf, chunk))
    t0 = time.perf_counter()
    ref = E.lm_head_reference(rows, h, emb.fmt)
    t_ref = (time.perf_counter() - t0) * 1000.0
    identical = bool(np.array_equal(new.view(np.uint64), ref.view(np.uint64)))
    if not identical:
        raise SystemExit("the kernel differs from lm_head_reference on the real table")
    rel = float(np.max(np.abs(new - old)) / np.max(np.abs(old)))
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "table": {"vocab": emb.vocab, "hidden": emb.hidden, "format": emb.fmt},
        "lm_head_order_version": E.LM_HEAD_ORDER_VERSION,
        "kernel_equals_reference_bit_for_bit": identical,
        "vs_dgemv": {
            "max_abs_difference_over_max_abs_logit": rel,
            "logits_differing": int(np.count_nonzero(new != old)),
            "same_argmax": bool(int(np.argmax(new)) == int(np.argmax(old))),
        },
        "method": (
            f"one warm-up then {args.repeat} timed calls each (every call checked equal to "
            "the first), the defined-order kernel first; dgemv path = native table decode into a reused float64 chunk buffer "
            f"+ np.dot per {chunk}-row chunk (the runtime's LM head of commit ce7a578)"
        ),
        "lm_head_ms": {
            "dgemv_median": round(statistics.median(t_old), 1),
            "defined_order_kernel_median": round(statistics.median(t_new), 1),
            "numpy_reference_once": round(t_ref, 1),
            "dgemv_all": [round(t, 1) for t in t_old],
            "defined_order_kernel_all": [round(t, 1) for t in t_new],
        },
        "speedup": round(statistics.median(t_old) / statistics.median(t_new), 2),
        "machine": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "note": args.note,
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
