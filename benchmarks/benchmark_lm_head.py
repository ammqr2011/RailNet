"""The tied LM head on the real Gemma3 1B embedding: native table decode vs numpy.

Per decode token the tied LM head decodes the whole (262,144 x 1,152) BF16
embedding to float64 in 32,768-row chunks and runs BLAS dgemv on each. The decode
was numpy on one core; railnet_u16_to_f64_lut does it on every core through a table
the numpy decoder built. Both give dgemv the same doubles, so the logits must be
bit-identical -- checked here on the real table before anything is timed.

Run: python benchmarks/benchmark_lm_head.py [--repeat 5] [--note ...]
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=str(ROOT / "model_data" / "model.safetensors"))
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default=str(ROOT / "results" / "lm_head_benchmark.json"))
    args = ap.parse_args()

    import railnet.embedding as E

    native = E._native_lut_decoder()
    if native is None:
        raise SystemExit("the native library (railnet_u16_to_f64_lut) is not available")
    emb = E.MmapRowLookup(model_file=args.model)
    rng = np.random.default_rng(0)
    h = rng.standard_normal(emb.hidden) * 4.0

    def run(use_native: bool) -> tuple[np.ndarray, list[float]]:
        E._native_fn = native if use_native else None
        try:
            logits = emb.logits_chunked(h)  # warm: page the table in
            times = []
            for _ in range(args.repeat):
                t0 = time.perf_counter()
                again = emb.logits_chunked(h)
                times.append((time.perf_counter() - t0) * 1000.0)
                if not np.array_equal(again.view(np.uint64), logits.view(np.uint64)):
                    raise SystemExit("the LM head is not deterministic run to run")
            return logits, times
        finally:
            E._native_fn = native

    ref, t_numpy = run(False)
    fast, t_native = run(True)
    identical = bool(np.array_equal(ref.view(np.uint64), fast.view(np.uint64)))
    if not identical:
        raise SystemExit("native and numpy LM heads differ")

    # the parts of one chunk, native decode vs dgemv
    rows = emb._rows[: E.LOGITS_CHUNK_ROWS]
    buf = np.empty(rows.shape, dtype=np.float64)
    t0 = time.perf_counter()
    E.decode_into(rows, buf, emb.fmt)
    t_decode = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    buf @ h
    t_dgemv = (time.perf_counter() - t0) * 1000.0

    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "table": {"vocab": emb.vocab, "hidden": emb.hidden, "format": emb.fmt},
        "chunk_rows": E.LOGITS_CHUNK_ROWS,
        "logits_bit_identical": identical,
        "method": (
            f"emb.logits_chunked(h) on the mmap'd table, one warm-up then {args.repeat} "
            "timed calls per decoder (each checked equal to the first); numpy decoder first"
        ),
        "lm_head_ms": {
            "numpy_decode_median": round(statistics.median(t_numpy), 1),
            "native_decode_median": round(statistics.median(t_native), 1),
            "numpy_decode_all": [round(t, 1) for t in t_numpy],
            "native_decode_all": [round(t, 1) for t in t_native],
        },
        "speedup": round(statistics.median(t_numpy) / statistics.median(t_native), 2),
        "one_chunk_ms": {"native_decode": round(t_decode, 1), "dgemv": round(t_dgemv, 1)},
        "machine": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "note": args.note,
        },
    }
    del rows, buf
    emb.close()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
