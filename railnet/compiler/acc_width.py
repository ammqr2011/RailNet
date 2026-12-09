"""The Stage A rail-accumulator width a compiled tensor needs.

Lane t of a row's rail r adds one activation for every weight of the row whose route's
t-th term is on rail r. With ``act_bits``-bit signed activations the accumulator then holds
a sum of at most n of them, and n fixed by the routes alone bounds it: it never needs more
than ``act_bits + ceil(log2 n)`` bits, whatever the activations. The card's tiles are built
with 48 (hardware/rtl/bf16w_tile.py ACC_W: 32-bit activations over up to 2^15 inputs); a
card with narrower accumulators gives the same bits on every tensor whose width fits.
"""

import numpy as np

ACT_BITS = 32


def stage_a_acc_bits(route_ids, routes: dict, shape, act_bits: int = ACT_BITS, rails: int | None = None,
                     rows_a_chunk: int = 512) -> dict:
    """``{"max_terms": n, "acc_bits": act_bits + ceil(log2 n)}`` for a compiled tensor.

    ``route_ids``: the tensor's route index a weight (compact, 0..len(routes)-1);
    ``routes``: index -> [(rail, sign), ...]; ``shape``: (rows, inputs)."""
    keys = [int(k) for k in routes]
    if not keys:
        return {"max_terms": 0, "acc_bits": act_bits}
    lanes = max(len(v) for v in routes.values())
    term_rail = np.full((lanes, max(keys) + 1), -1, dtype=np.int64)
    for k, v in routes.items():
        for t, term in enumerate(v):
            term_rail[t, int(k)] = int(term[0])
    n_rails = int(rails) if rails else int(term_rail.max()) + 1
    ids = np.asarray(route_ids).reshape(shape)
    worst = 0
    for s in range(0, ids.shape[0], rows_a_chunk):
        block = ids[s : s + rows_a_chunk]
        base = (np.arange(block.shape[0], dtype=np.int64) * n_rails)[:, None]
        for t in range(lanes):
            r = term_rail[t][block]
            flat = (base + r)[r >= 0]
            if flat.size:
                worst = max(worst, int(np.bincount(flat, minlength=block.shape[0] * n_rails).max()))
    return {"max_terms": worst, "acc_bits": act_bits + max(1, int(np.ceil(np.log2(max(worst, 2)))))}
