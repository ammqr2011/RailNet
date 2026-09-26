import numpy as np

from .codec import current_codec

# Every bit pattern here -- rails and targets -- is in the current rail codec's
# format (railnet/rails/codec.py): BF16 unless a caller entered use_codec(...).


def _native_greedy():
    """The C++ greedy router, or None (no compiler / an older library)."""
    try:
        from railnet.csrc.builder import get_native_kernel

        dll = get_native_kernel()
    except Exception:
        return None
    return getattr(dll, "railnet_greedy_routes", None) if dll is not None else None


def greedy_routes(target_values, rails, max_terms):
    """Sparse greedy routing: each target as +-R1 +-R2 ... with at most max_terms rails.

    Runs the C++ router (railnet_greedy_routes) when the native library has it -- the
    learner's inner loop, ~10x faster -- and the numpy reference below otherwise. The
    two are bit-identical on finite inputs (tests/unit/test_greedy_routes_native.py);
    anything non-finite stays on numpy, whose argmin treats NaN its own way.
    """
    import ctypes

    fn = _native_greedy()
    targets = np.ascontiguousarray(target_values, dtype=np.float64)
    rail_values = np.ascontiguousarray(current_codec().to_f64(rails))
    n, r, t = targets.size, rail_values.size, int(max_terms)
    if (
        fn is None
        or not 0 < r <= 32767
        or not 0 < t <= 127
        or not (np.isfinite(targets).all() and np.isfinite(rail_values).all())
    ):
        return _greedy_routes_numpy(target_values, rails, max_terms)
    routes = np.zeros((n, t), dtype=np.int16)
    signs = np.zeros((n, t), dtype=np.int8)
    residual = np.empty(n, dtype=np.float64)
    active = np.zeros(n, dtype=np.int8)
    P = ctypes.c_void_p
    status = fn(
        targets.ctypes.data_as(P),
        ctypes.c_int64(n),
        rail_values.ctypes.data_as(P),
        ctypes.c_int32(r),
        ctypes.c_int32(t),
        routes.ctypes.data_as(P),
        signs.ctypes.data_as(P),
        residual.ctypes.data_as(P),
        active.ctypes.data_as(P),
    )
    if status != 0:
        raise RuntimeError(f"railnet_greedy_routes returned error code {status}")
    return (routes, signs, residual, active)


def _greedy_routes_numpy(target_values, rails, max_terms):
    """
    Vectorized sparse routing (the reference for the C++ router).

    Each target is represented as:

        target ≈ ±R1 ±R2 ...

    At most max_terms rails are used.
    """

    n = len(target_values)

    r = len(rails)

    rail_values = current_codec().to_f64(rails)

    residual = target_values.copy()

    routes = np.zeros((n, max_terms), dtype=np.int16)

    signs = np.zeros((n, max_terms), dtype=np.int8)

    used = np.zeros((n, r), dtype=bool)

    active_terms = np.zeros(n, dtype=np.int8)

    for term in range(max_terms):
        pos_error = np.abs(residual[:, None] - rail_values[None, :])

        neg_error = np.abs(residual[:, None] + rail_values[None, :])

        choose_positive = pos_error <= neg_error

        error = np.minimum(pos_error, neg_error)

        error[used] = np.inf

        best_rail = np.argmin(error, axis=1)

        rows = np.arange(n)

        best_error = error[rows, best_rail]

        valid = np.isfinite(best_error)

        if not np.any(valid):
            break

        # ----------------------------------------------------
        # Sparse: only add a rail if it strictly reduces
        # the absolute residual. This ensures `max_terms`
        # is an upper bound, not a forced count, and gives
        # monotonic improvement: more terms never worsens.
        # ----------------------------------------------------

        abs_residual = np.abs(residual)

        improves = best_error < abs_residual - 1e-12

        valid = valid & improves

        if not np.any(valid):
            break

        route_sign = np.where(choose_positive[rows, best_rail], 1, -1).astype(np.int8)

        routes[rows[valid], term] = best_rail[valid] + 1

        signs[rows[valid], term] = route_sign[valid]

        selected_values = rail_values[best_rail]

        residual[valid] -= route_sign[valid] * selected_values[valid]

        used[rows[valid], best_rail[valid]] = True

        active_terms[valid] += 1

    return (routes, signs, residual, active_terms)


# ============================================================
# ROUTE RECONSTRUCTION
# ============================================================


_NATIVE_CODEC_IDS = {"bf16": 0, "fp16": 1}


def _native_exhaustive():
    """The C++ route search (stages 2-4), or None."""
    try:
        from railnet.csrc.builder import get_native_kernel

        dll = get_native_kernel()
    except Exception:
        return None
    return getattr(dll, "railnet_exhaustive_routes", None) if dll is not None else None


def _one_term_routes(rails: np.ndarray, max_terms: int) -> dict:
    """Stage 1: every rail's value, positive and negative (a later rail with the same
    value overwrites an earlier one)."""
    codec = current_codec()
    routes: dict = {}
    if max_terms >= 1:
        for rid, bits in enumerate(rails):
            v = codec.bits_to_f64(int(bits))
            routes[int(codec.encode(v))] = ((rid, 1),)
            routes[int(codec.encode(-v))] = ((rid, -1),)
    return routes


def _native_exhaustive_search(unique_bits: np.ndarray, rails: np.ndarray, max_terms: int):
    """Stage 1 in Python, stages 2-4 in C++ (railnet_exhaustive_routes): the one-term
    route dict and, per target, whether stage 1 routed it and what stages 2-4 found
    (stage, route_len, route_rail, route_sign). None without the native search."""
    import ctypes

    codec = current_codec()
    fn = _native_exhaustive()
    codec_id = _NATIVE_CODEC_IDS.get(codec.name)
    if fn is None or codec_id is None or max_terms < 2:
        return None
    targets = np.ascontiguousarray(np.asarray(unique_bits).reshape(-1), dtype=np.uint16)
    rail_bits = np.ascontiguousarray(np.asarray(rails).reshape(-1), dtype=np.uint16)
    routes = _one_term_routes(rail_bits, max_terms)
    n = targets.size
    one_term = np.fromiter(routes.keys(), dtype=np.int64, count=len(routes))
    routed = np.isin(targets.astype(np.int64), one_term).astype(np.uint8)
    stage = np.zeros(n, dtype=np.int8)
    route_rail = np.zeros((n, 4), dtype=np.int32)
    route_sign = np.zeros((n, 4), dtype=np.int8)
    route_len = np.zeros(n, dtype=np.int8)
    P = ctypes.c_void_p
    status = fn(
        ctypes.c_int32(codec_id),
        targets.ctypes.data_as(P),
        routed.ctypes.data_as(P),
        ctypes.c_int64(n),
        rail_bits.ctypes.data_as(P),
        ctypes.c_int32(rail_bits.size),
        ctypes.c_int32(int(max_terms)),
        stage.ctypes.data_as(P),
        route_rail.ctypes.data_as(P),
        route_sign.ctypes.data_as(P),
        route_len.ctypes.data_as(P),
    )
    if status != 0:
        raise RuntimeError(f"railnet_exhaustive_routes returned error code {status}")
    return targets, routes, routed, stage, route_rail, route_sign, route_len


def compile_exact_routes_exhaustive(unique_bits: np.ndarray, rails: np.ndarray, max_terms: int):
    """Exact routes (up to 4 signed rails) for every target a search can find.

    Stage 1 here; stages 2-4 in C++ (railnet_exhaustive_routes) when the native
    library has them -- the compiler's hottest search after the greedy router -- else
    the Python reference below. Same routes, same dict order
    (tests/unit/test_exhaustive_routes_native.py).
    """
    found = _native_exhaustive_search(unique_bits, rails, max_terms)
    if found is None:
        return _compile_exact_routes_exhaustive_py(unique_bits, rails, max_terms)
    targets, routes, _routed, stage, route_rail, route_sign, route_len = found
    # insert in the reference's order: stage by stage, targets in order within a stage
    for st in (2, 3, 4):
        for t in np.flatnonzero(stage == st):
            k = int(route_len[t])
            routes[int(targets[t])] = tuple(
                (int(route_rail[t, a]), int(route_sign[t, a])) for a in range(k)
            )
    return routes


def exact_route_count(unique_bits: np.ndarray, rails: np.ndarray, max_terms: int) -> int:
    """How many of ``unique_bits`` ``compile_exact_routes_exhaustive`` routes (entries
    counted as ``sum(int(b) in table for b in unique_bits)``), without building the
    route table when the native search is there: a target is in the table iff stage 1
    or one of stages 2-4 routed it."""
    found = _native_exhaustive_search(unique_bits, rails, max_terms)
    if found is None:
        table = _compile_exact_routes_exhaustive_py(unique_bits, rails, max_terms)
        return sum(1 for b in np.asarray(unique_bits).reshape(-1) if int(b) in table)
    _targets, _routes, routed, stage, *_ = found
    return int(np.count_nonzero((routed != 0) | (stage != 0)))


def _compile_exact_routes_exhaustive_py(unique_bits: np.ndarray, rails: np.ndarray, max_terms: int):
    """The reference search the C++ one reproduces."""
    target_bits = [int(x) for x in unique_bits]
    pair_table = _build_pair_sum_table(rails)
    routes = _one_term_routes(rails, max_terms)
    codec = current_codec()
    if max_terms >= 2:
        for bits in target_bits:
            if bits in routes:
                continue
            tgt = _bits_to_f64(bits)
            cand = pair_table.get(tgt)
            if cand is None:
                continue
            if not _route_has_unique_rails(cand):
                continue
            if _exact_equal(bits, _route_value(cand, rails)):
                routes[bits] = cand
    if max_terms >= 3:
        rv = codec.to_f64(rails)
        for bits in target_bits:
            if bits in routes:
                continue
            tgt = _bits_to_f64(bits)
            found = None
            for rid in range(len(rails)):
                rvv = float(rv[rid])
                rem = tgt - rvv
                pr = pair_table.get(rem)
                if pr is not None:
                    cand = pr + ((rid, 1),)
                    if _route_has_unique_rails(cand) and _exact_equal(
                        bits, _route_value(cand, rails)
                    ):
                        found = cand
                        break
                rem = tgt + rvv
                pr = pair_table.get(rem)
                if pr is not None:
                    cand = pr + ((rid, -1),)
                    if _route_has_unique_rails(cand) and _exact_equal(
                        bits, _route_value(cand, rails)
                    ):
                        found = cand
                        break
            if found is not None:
                routes[bits] = found
    if max_terms >= 4:
        pair_items = list(pair_table.items())
        for bits in target_bits:
            if bits in routes:
                continue
            tgt = _bits_to_f64(bits)
            found = None
            for va, ra in pair_items:
                comp = tgt - va
                rb = pair_table.get(comp)
                if rb is None:
                    continue
                cand = ra + rb
                if len(cand) == 0 or len(cand) > max_terms:
                    continue
                if not _route_has_unique_rails(cand):
                    continue
                if _exact_equal(bits, _route_value(cand, rails)):
                    found = cand
                    break
            if found is not None:
                routes[bits] = found
    return routes


def exhaustive_exact_count(unique_bits: np.ndarray, rails: np.ndarray, max_terms: int) -> int:
    table = compile_exact_routes_exhaustive(unique_bits, rails, max_terms)
    cnt = 0
    for b in unique_bits:
        if (
            int(b) in table
            and table[int(b)] is not None
            # double-check exactness
            and _exact_equal(int(b), _route_value(table[int(b)], rails))
        ):
            cnt += 1
    return cnt


# ============================================================
# MISSING VALUE REPAIR (exhaustive, monotone best-so-far)
# ============================================================


def _add_candidate(table: dict, value: float, route: tuple):
    if value not in table:
        table[value] = route


def _build_pair_sum_table(rails: np.ndarray):
    rail_values = current_codec().to_f64(rails)
    table = {}
    table[0.0] = ()
    for i in range(len(rails)):
        vi = float(rail_values[i])
        _add_candidate(table, vi, ((i, 1),))
        _add_candidate(table, -vi, ((i, -1),))
    for i in range(len(rails)):
        vi = float(rail_values[i])
        for j in range(i + 1, len(rails)):
            vj = float(rail_values[j])
            _add_candidate(table, vi + vj, ((i, 1), (j, 1)))
            _add_candidate(table, vi - vj, ((i, 1), (j, -1)))
            _add_candidate(table, -vi + vj, ((i, -1), (j, 1)))
            _add_candidate(table, -vi - vj, ((i, -1), (j, -1)))
    return table


def _route_has_unique_rails(route: tuple) -> bool:
    ids = [int(t[0]) for t in route]
    return len(ids) == len(set(ids))


def _route_value(route: tuple, rails: np.ndarray) -> float:
    """Value a route reconstructs to.

    The first term *initializes* the accumulator instead of being added to a
    0.0 seed. For every route this is identical arithmetic (`0.0 + x == x`)
    except one case: a route that reconstructs -0.0, where the 0.0 seed would
    silently flip the sign (IEEE-754: `0.0 + -0.0 == +0.0`) and make a route
    encoding the BF16 pattern 0x8000 test as if it encoded 0x0000. Real
    checkpoints may contain signed zeros even though the Gemma3 1B one does
    not (measured: 0 of 697,761,792 weights), so the predicate is made correct
    rather than left to depend on that.
    """
    rv = current_codec().to_f64(rails)
    if not route:
        return 0.0
    terms = [int(sign) * float(rv[rid]) for rid, sign in route]
    total = terms[0]
    for term in terms[1:]:
        total += term
    return total


def _bits_to_f64(bits: int) -> float:
    return current_codec().bits_to_f64(int(bits))


def _exact_equal(bits: int, value: float) -> bool:
    """Whether a route's float64 value is exact for the target bits (current codec)."""
    return current_codec().exact(int(bits), value)


def reconstruct_routes(routes, signs, rails):

    n = routes.shape[0]

    max_terms = routes.shape[1]

    rail_values = current_codec().to_f64(rails)

    reconstructed = np.zeros(n, dtype=np.float64)

    for term in range(max_terms):
        ids = routes[:, term]

        active = ids > 0

        if not np.any(active):
            continue

        zero_based = ids[active] - 1

        reconstructed[active] += signs[active, term].astype(np.float64) * rail_values[zero_based]

    return reconstructed


# ============================================================
# EXACTNESS (in the current codec's format)
# ============================================================


def exact_mask(target_bits, reconstructed_values):

    return current_codec().exact_array(target_bits, reconstructed_values)


# ============================================================
# OBJECTIVE
# ============================================================


def calculate_objective(target_values, target_bits, counts, reconstructed_values):

    exact = exact_mask(target_bits, reconstructed_values)

    diff = target_values - reconstructed_values

    weighted_mse = np.sum(counts * (diff**2)) / np.sum(counts)

    exact_unique = int(np.count_nonzero(exact))

    weighted_exact = float(np.sum(counts[exact])) / float(np.sum(counts))

    return {
        "exact_mask": exact,
        "exact_unique": exact_unique,
        "weighted_exact": weighted_exact,
        "weighted_mse": float(weighted_mse),
        "rmse": float(np.sqrt(weighted_mse)),
        "max_error": float(np.max(np.abs(diff))),
    }


# ============================================================
# EXHAUSTIVE EXACT ROUTE SEARCH (for fair evaluation)
# ============================================================
# Greedy routing is heuristic and underestimates true
# exact capacity (e.g., 64/4 greedy 395 vs exhaustive 2317).
# For final reporting we use the same exhaustive search
# as 03_bf16_rail_compile.py to fairly compare learned
# basis vs quantile baseline.
# ============================================================
