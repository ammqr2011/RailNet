import numpy as np

from .codec import current_codec

from ._compile import (
    calculate_objective,
    compile_exact_routes_exhaustive,
    greedy_routes,
    reconstruct_routes,
)
from ._init import initialize_rails
from ._repair import repair_missing_values, repair_safe_slots

MAX_RAIL_REPAIRS_PER_ITER = 4
# Iteration budget exact_stop="best" spends REFINING an already-exact basis
# (shorter routes). It never limits the search for exactness itself. Chosen from
# traced checkpoint curves of real Gemma3 1B tensors
# (research/experiments/19_*, 20_stop_policy_simulation.py): the best exact
# checkpoint within 64 iterations matched or beat the full 300-iteration result
# on route cost (-5.3% .. +0.5% terms/weight) at 14-30% of the time; past ~64-128
# iterations the best-so-far basis stops changing at all.
REFINE_ITERS = 64
RESIDUAL_CANDIDATES = 64
REPAIR_COMPILE_BUDGET = 96


def update_basis(target_values, counts, rails, routes, signs, exact_mask_values):
    """
    Coordinate-descent update.

    For each rail, estimate the best shared rail value
    from all weights currently routed through that rail.

    The resulting value is quantized back to BF16.

    Important:
        - No per-weight coefficient is introduced.
        - Rails remain BF16 primitives.
        - `exact_mask_values` is kept in the signature for
          compatibility with the optimizer pipeline.
    """

    rail_count = len(rails)

    # Current BF16 rail values as float64 for optimization.
    rail_values = current_codec().to_f64(rails)

    max_terms = routes.shape[1]

    for rail_id in range(rail_count):
        numerator = 0.0
        denominator = 0.0

        # ----------------------------------------------------
        # Find all route positions that use this rail.
        # ----------------------------------------------------

        for term in range(max_terms):
            ids = routes[:, term]

            active = ids == rail_id + 1

            if not np.any(active):
                continue

            active_indices = np.flatnonzero(active)

            signs_active = signs[active_indices, term].astype(np.float64)

            # ------------------------------------------------
            # Reconstruct the contribution of all OTHER rails
            # for these targets.
            # ------------------------------------------------

            current = np.zeros(len(active_indices), dtype=np.float64)

            for other_term in range(max_terms):
                if other_term == term:
                    continue

                other_ids = routes[active_indices, other_term]

                other_signs = signs[active_indices, other_term].astype(np.float64)

                other_active = other_ids > 0

                # Exclude the current rail explicitly.
                other_active &= other_ids != rail_id + 1

                if not np.any(other_active):
                    continue

                other_zero_based = other_ids[other_active] - 1

                current[other_active] += other_signs[other_active] * rail_values[other_zero_based]

            # ------------------------------------------------
            # Desired total contribution of this rail:
            #
            #   target = current + sign * rail
            #
            # therefore:
            #
            #   rail = sign * (target - current)
            # ------------------------------------------------

            desired = target_values[active_indices] - current

            signed_desired = signs_active * desired

            weights = counts[active_indices]

            numerator += float(np.sum(weights * signed_desired))

            denominator += float(np.sum(weights))

        # ----------------------------------------------------
        # No weight currently uses this rail.
        # ----------------------------------------------------

        if denominator <= 0.0:
            continue

        # ----------------------------------------------------
        # Weighted optimal value for this rail.
        # ----------------------------------------------------

        new_value = numerator / denominator

        # ----------------------------------------------------
        # A rail stays a value of the tensor's own format (the codec).
        # ----------------------------------------------------

        new_bits = current_codec().encode(new_value)

        # ----------------------------------------------------
        # Update both representations.
        # ----------------------------------------------------

        rail_values[rail_id] = current_codec().bits_to_f64(new_bits)

        rails[rail_id] = np.uint16(new_bits)

    return rails


# ============================================================
# DUPLICATE RAIL REPAIR
# ============================================================


def score_objective(objective):
    """
    Spec section 29 ranking:

        1. exact_unique (full coverage first)
        2. weighted_exact
        3. -weighted_mse
    """

    return (
        int(objective["exact_unique"]),
        float(objective["weighted_exact"]),
        -float(objective["weighted_mse"]),
    )


# ============================================================
# LEARN ONE BASIS
# ============================================================


def repair_duplicate_rails(rails, target_values, counts, routes, signs, residual):
    """
    If two learned rails collapse to the same BF16 value,
    replace the least useful duplicate rail with a high-frequency
    residual candidate.
    """

    seen = {}

    duplicates = []

    for i, value in enumerate(rails):
        key = int(value)

        if key in seen:
            duplicates.append(i)
        else:
            seen[key] = i

    if not duplicates:
        return rails

    # Residual candidates:
    # values not currently well represented.
    score = counts * np.abs(residual)

    order = np.argsort(score)[::-1]

    used = {int(x) for x in rails}

    replacement_index = 0

    for rail_index in duplicates:
        while replacement_index < len(order):
            candidate_value = float(target_values[order[replacement_index]])

            replacement_index += 1

            candidate_bits = current_codec().encode(candidate_value)

            if candidate_bits in used:
                continue

            rails[rail_index] = np.uint16(candidate_bits)

            used.add(candidate_bits)

            break

    return rails


# ============================================================
# LOCAL RAIL REPAIR
# ============================================================

# Evaluate a repair trial by re-routing only the targets it can change (see
# _GreedyTrace). False: every trial re-routes every target (the reference; the
# tests compare the two, and whole compiles, for identity).
INCREMENTAL_REPAIRS = True


class _GreedyTrace:
    """What a greedy routing of ``target_values`` over ``rails`` decided, step by step,
    so a trial that replaces one rail can re-route only the targets it can change.

    The greedy router (``greedy_routes``) is per target: at step t it takes the free
    rail with the smallest ``min(|r_t - v|, |r_t + v|)`` (the first on ties) if that is
    below ``|r_t| - 1e-12``, and stops otherwise. Replacing rail j by value c leaves a
    target's route unchanged unless (a) the route uses rail j, (b) at a step it took,
    c's error is smaller than the taken rail's, or equal with j the lower index, or
    (c) at the step where it stopped, c's error is below ``|r| - 1e-12``. Otherwise
    every step picks the same rail with the same sign and error, by the same rules.
    The residuals are recomputed here with the router's own arithmetic
    (``r - sign * v``), so the conditions are evaluated on its exact doubles.
    """

    def __init__(self, target_values, rails, max_terms, base):
        routes, signs, residual, active = base
        self.targets = np.ascontiguousarray(target_values, dtype=np.float64)
        self.routes, self.signs = routes, signs
        self.max_terms = int(max_terms)
        rail_values = current_codec().to_f64(rails)
        n, t_max = routes.shape
        self.rail = routes.astype(np.int64) - 1  # (n, T): the rail taken at step t, or -1
        taken = self.rail >= 0
        r = np.empty((n, t_max), dtype=np.float64)  # the residual before step t
        err = np.full((n, t_max), np.inf)
        cur = self.targets.copy()
        for t in range(t_max):
            r[:, t] = cur
            v = rail_values[np.maximum(self.rail[:, t], 0)]
            err[:, t] = np.where(taken[:, t], np.minimum(np.abs(cur - v), np.abs(cur + v)), np.inf)
            cur = np.where(taken[:, t], cur - signs[:, t] * v, cur)
        if not np.array_equal(
            cur.view(np.uint64), np.asarray(residual, np.float64).view(np.uint64)
        ):
            raise AssertionError("the greedy trace does not reproduce the router's residuals")
        self.r, self.err, self.taken = r, err, taken
        steps = np.arange(t_max)[None, :]
        self.stop = steps == np.asarray(active, dtype=np.int64)[:, None]  # the step it stopped at
        self.stop_bound = np.abs(r) - 1e-12

    def affected(self, j: int, value: float) -> np.ndarray:
        """Targets whose route can change when rail ``j`` becomes ``value``."""
        ec = np.minimum(np.abs(self.r - value), np.abs(self.r + value))
        beat = self.taken & ((ec < self.err) | ((ec == self.err) & (j < self.rail)))
        start = self.stop & (ec < self.stop_bound)
        return (self.rail == j).any(axis=1) | beat.any(axis=1) | start.any(axis=1)

    def trial(self, trial_rails, j: int, value: float, base_reconstructed):
        """``(routes, signs, reconstructed)`` of routing every target over ``trial_rails``
        (rail ``j`` replaced by ``value``): equal to a full ``greedy_routes`` call."""
        aff = self.affected(j, value)
        routes, signs = self.routes.copy(), self.signs.copy()
        reconstructed = base_reconstructed.copy()
        if aff.any():
            sub_routes, sub_signs, _, _ = greedy_routes(
                self.targets[aff], trial_rails, self.max_terms
            )
            routes[aff], signs[aff] = sub_routes, sub_signs
            reconstructed[aff] = reconstruct_routes(sub_routes, sub_signs, trial_rails)
        return routes, signs, reconstructed


def try_residual_repairs(target_values, target_bits, counts, rails, max_terms, current_best_score):
    """
    Try a small number of high-value residual candidates.

    This is NOT brute force.

    Only a few rails are replaced and accepted if the objective
    improves.
    """

    base = greedy_routes(target_values, rails, max_terms)
    (current_routes, current_signs, residual, _) = base

    current_reconstructed = reconstruct_routes(current_routes, current_signs, rails)

    trace = None
    if INCREMENTAL_REPAIRS and np.isfinite(target_values).all():
        rail_values = current_codec().to_f64(rails)
        if np.isfinite(rail_values).all():
            try:
                trace = _GreedyTrace(target_values, rails, max_terms, base)
            except AssertionError:  # never seen; the full re-route is correct by definition
                import warnings

                warnings.warn(
                    "greedy trace does not reproduce the router; repair trials re-route all",
                    RuntimeWarning,
                    stacklevel=2,
                )

    current_objective = calculate_objective(
        target_values, target_bits, counts, current_reconstructed
    )

    candidate_score = (
        current_objective["exact_unique"],
        current_objective["weighted_exact"],
        -current_objective["weighted_mse"],
    )

    current_best_score = max(current_best_score, candidate_score)

    residual_score = counts * np.abs(residual)

    order = np.argsort(residual_score)[::-1]

    candidate_indices = order[: min(RESIDUAL_CANDIDATES, len(order))]

    existing = {int(x) for x in rails}

    # Least useful rails are those with low route frequency.
    # Filter zero entries (unused term slots) to avoid bincount
    # ValueError on negative values after sparse routing.
    active_mask = current_routes > 0

    if np.any(active_mask):
        rail_usage = np.bincount((current_routes[active_mask] - 1), minlength=len(rails))
    else:
        rail_usage = np.zeros(len(rails), dtype=np.int64)

    least_useful = np.argsort(rail_usage)[
        # Cap scanned rails: full scans on failing bases are
        # extremely slow (each candidate costs a greedy pass).
        :10
    ]

    accepted = 0

    best_rails = rails.copy()
    best_score = candidate_score

    for rail_index in least_useful:
        if accepted >= MAX_RAIL_REPAIRS_PER_ITER:
            break

        for candidate_index in candidate_indices:
            candidate_bits = int(target_bits[candidate_index])

            if candidate_bits in existing:
                continue

            trial = rails.copy()

            trial[rail_index] = np.uint16(candidate_bits)

            value = current_codec().bits_to_f64(candidate_bits)
            if trace is not None and np.isfinite(value):
                (_, _, trial_reconstructed) = trace.trial(
                    trial, int(rail_index), value, current_reconstructed
                )
            else:
                (trial_routes, trial_signs, _, _) = greedy_routes(target_values, trial, max_terms)
                trial_reconstructed = reconstruct_routes(trial_routes, trial_signs, trial)

            trial_objective = calculate_objective(
                target_values, target_bits, counts, trial_reconstructed
            )

            trial_score = (
                trial_objective["exact_unique"],
                trial_objective["weighted_exact"],
                -trial_objective["weighted_mse"],
            )

            if trial_score > best_score:
                best_score = trial_score
                best_rails = trial
                accepted += 1
                # Keep existing in sync with best_rails
                existing = {int(x) for x in best_rails}
                break

    return (best_rails, best_score)


# ============================================================
# SCORE
# ============================================================


def learn_basis(
    target_values,
    target_bits,
    counts,
    rail_count,
    max_terms,
    verbose=False,
    max_iters=300,
    exact_stop="best",
    trace=None,
    refine_iters=REFINE_ITERS,
):
    """Learn a rail basis by greedy coordinate descent, then close gaps exhaustively.

    `max_iters` caps the refinement loop. At power-of-two iterations the best-so-far
    basis is finalized (on a copy) and checked for EXHAUSTIVE exactness -- the check
    compile_tensor actually enforces. `exact_stop` picks what happens then:

    * "best" (default): among checkpoints up to `refine_iters`, keep the exact basis
      whose routes cost the fewest terms per weight (frequency-weighted: what
      rail_linear and a Stage-A gather execute) and stop there. If nothing is exact
      by then, keep searching up to `max_iters` and return the first exact
      checkpoint. The budget bounds refinement only, never the search for
      exactness, so the rail count can never end up worse than with False; and an
      exact checkpoint is never traded for a later non-exact end state.
    * "first": return the first exact checkpoint (fastest; longer routes).
    * False: the previous behavior -- run every iteration, finalize once at the end.
      (True is accepted as "best".)

    Whatever is returned from a checkpoint equals `learn_basis(max_iters=k,
    exact_stop=False)` for that checkpoint k (`stopped_at_iteration`); None means
    the loop ran to the cap and finalized there.

    `trace`, if a list, receives one record per checkpoint (iteration, exhaustive
    exact count, terms per weight) -- for research into stopping policies. It
    never changes the result: with exact_stop=False every checkpoint is evaluated
    and recorded but nothing returns early.
    """

    rails = initialize_rails(target_values, target_bits, counts, rail_count)

    best_rails = rails.copy()
    best_routes = None
    best_signs = None
    best_objective = None
    best_score = (-1.0, -1, -float("inf"))

    previous_mse = float("inf")

    history = []
    CONVERGENCE_TOL = 0

    MAX_ITERS = int(max_iters)
    mode = _stop_mode(exact_stop)
    best_exact = None
    if int(refine_iters) < 1:
        raise ValueError(f"refine_iters must be >= 1, got {refine_iters!r}")
    for iteration in range(1, MAX_ITERS + 1):
        if verbose:
            print(
                f"    [learn r={rail_count} t={max_terms}] iter {iteration}/{MAX_ITERS}", flush=True
            )

        # ----------------------------------------------------
        # Route
        # ----------------------------------------------------

        (routes, signs, residual, active_terms) = greedy_routes(target_values, rails, max_terms)

        # ----------------------------------------------------
        # Reconstruct
        # ----------------------------------------------------

        reconstructed = reconstruct_routes(routes, signs, rails)

        objective = calculate_objective(target_values, target_bits, counts, reconstructed)

        score = score_objective(objective)

        history.append(
            {
                "iteration": int(iteration),
                "exact_unique": int(objective["exact_unique"]),
                "weighted_exact": float(objective["weighted_exact"]),
                "weighted_mse": float(objective["weighted_mse"]),
                "max_error": float(objective["max_error"]),
                "active_terms": int(np.sum(active_terms)),
            }
        )

        # ----------------------------------------------------
        # Best-so-far
        # ----------------------------------------------------

        if score > best_score:
            best_score = score

            best_rails = rails.copy()

            best_routes = routes.copy()
            best_signs = signs.copy()

            best_objective = objective

        # ----------------------------------------------------
        # Convergence
        # ----------------------------------------------------

        current_mse = objective["weighted_mse"]

        improvement = previous_mse - current_mse

        previous_mse = current_mse

        if iteration > 1 and abs(improvement) < CONVERGENCE_TOL:
            # Still allow basis repair once.
            pass

        # ----------------------------------------------------
        # Update basis
        # ----------------------------------------------------

        updated_rails = update_basis(
            target_values, counts, rails.copy(), routes, signs, objective["exact_mask"]
        )

        updated_rails = repair_duplicate_rails(
            updated_rails, target_values, counts, routes, signs, residual
        )

        # ----------------------------------------------------
        # Evaluate new rails.
        # ----------------------------------------------------

        (next_routes, next_signs, _next_residual, _next_active) = greedy_routes(
            target_values, updated_rails, max_terms
        )

        next_reconstructed = reconstruct_routes(next_routes, next_signs, updated_rails)

        next_objective = calculate_objective(target_values, target_bits, counts, next_reconstructed)

        next_score = score_objective(next_objective)

        # ----------------------------------------------------
        # Accept update only if it improves.
        # This gives monotonic best-so-far behavior.
        # ----------------------------------------------------

        if next_score >= score:
            rails = updated_rails
        # else: keep current basis (no improvement).

        # ----------------------------------------------------
        # Small residual repair every second iteration.
        # ----------------------------------------------------

        if iteration % 2 == 0:
            repaired_rails, repaired_score = try_residual_repairs(
                target_values, target_bits, counts, rails, max_terms, best_score
            )

            if repaired_score > score:
                rails = repaired_rails

        # ----------------------------------------------------
        # Full exact stop.
        # ----------------------------------------------------

        if objective["exact_unique"] == len(target_values):
            break

        # ----------------------------------------------------
        # Exact stop, checked against the exhaustive search.
        #
        # The "Full exact stop" above tests GREEDY coverage,
        # which underestimates what the exhaustive route search
        # (the one that decides exactness in compile_tensor)
        # achieves -- on real Gemma3 1B tensors greedy sits near
        # half coverage while the finalized basis is already
        # exhaustively exact after ONE iteration. So that stop
        # never fired and every compile ran all MAX_ITERS.
        #
        # At power-of-two checkpoints, finalize a COPY of the
        # best-so-far basis exactly as the post-loop code would;
        # if it is exhaustively exact, return it. The result is
        # then identical to learn_basis(max_iters=iteration,
        # exact_stop=False). If it is not exact the loop state is
        # untouched, so a basis that never becomes exact at this
        # rail count is learned exactly as before.
        # ----------------------------------------------------

        if (
            (mode is not None or trace is not None)
            and iteration < MAX_ITERS
            and iteration & (iteration - 1) == 0
            and best_objective is not None
        ):
            final = _finalize(
                target_values,
                target_bits,
                counts,
                max_terms,
                best_rails.copy(),
                best_routes,
                best_signs,
                best_objective,
            )
            candidate = None
            if final["exhaustive_exact"] == len(target_bits):
                candidate = _result(final, best_score, history, iteration, target_bits, counts)
            if trace is not None:
                trace.append(
                    {
                        "iteration": iteration,
                        "exhaustive_exact": final["exhaustive_exact"],
                        "exact": candidate is not None,
                        "terms_per_weight": (
                            candidate["terms_per_weight"] if candidate is not None else None
                        ),
                    }
                )
            if mode is None:
                continue
            if candidate is not None:
                if mode == "first":
                    return candidate
                if (
                    best_exact is None
                    or candidate["terms_per_weight"] < best_exact["terms_per_weight"]
                ):
                    best_exact = candidate
            if best_exact is not None and iteration >= refine_iters:
                # Refinement budget spent (or the first exact basis arrived after
                # it): keep the cheapest exact basis seen.
                best_exact["iterations_run"] = iteration
                return best_exact

    # --------------------------------------------------------
    # Final targeted repair of missing values using
    # exhaustive evaluation (monotone best-so-far).
    # --------------------------------------------------------

    final = {}
    if best_rails is not None:
        final = _finalize(
            target_values,
            target_bits,
            counts,
            max_terms,
            best_rails,
            best_routes,
            best_signs,
            best_objective,
        )
        if final["table"] is not None and final["exhaustive_exact"] == len(target_bits):
            final["terms_per_weight"] = _terms_per_weight(final["table"], target_bits, counts)
        best_rails = final["rails"]
        best_routes = final["routes"]
        best_signs = final["signs"]
        best_objective = final["objective"]

    result = {
        "rails": best_rails,
        "routes": best_routes,
        "signs": best_signs,
        "objective": best_objective,
        "score": best_score,
        "history": history,
        "stopped_at_iteration": None,
        "iterations_run": len(history),
        "terms_per_weight": final.get("terms_per_weight") if best_rails is not None else None,
    }
    if best_exact is not None:
        # "best" mode ran to the cap: keep whichever exact basis is cheaper. An
        # end-of-loop basis that is not exact never beats an exact checkpoint.
        end_exact = final.get("exhaustive_exact") == len(target_bits)
        if not end_exact or best_exact["terms_per_weight"] <= result["terms_per_weight"]:
            best_exact["iterations_run"] = len(history)
            return best_exact
    return result


def _stop_mode(exact_stop):
    if exact_stop is False or exact_stop is None:
        return None
    if exact_stop is True:
        return "best"
    if exact_stop in ("best", "first"):
        return exact_stop
    raise ValueError(f"exact_stop must be 'best', 'first' or False, got {exact_stop!r}")


def _terms_per_weight(table, target_bits, counts):
    """Frequency-weighted route length: accumulates per weight at runtime."""
    total = float(np.sum(counts))
    if total <= 0:
        return 0.0
    terms = np.array([len(table[int(b)]) for b in target_bits], dtype=np.float64)
    return float(np.dot(terms, counts) / total)


def _result(final, score, history, iteration, target_bits, counts):
    return {
        "rails": final["rails"],
        "routes": final["routes"],
        "signs": final["signs"],
        "objective": final["objective"],
        "score": score,
        "history": list(history),
        "stopped_at_iteration": iteration,
        "iterations_run": iteration,
        "terms_per_weight": _terms_per_weight(final["table"], target_bits, counts),
    }


def _finalize(target_values, target_bits, counts, max_terms, rails, routes, signs, objective):
    """Targeted exhaustive repair of the missing values (monotone best-so-far).

    Returns the repaired basis when it is at least as exact as the input, else
    the input unchanged, together with its exhaustive exact count.
    """
    repaired_rails = repair_missing_values(target_values, target_bits, counts, rails, max_terms)

    # repair_safe_slots swaps rails in place while it scans; repaired_rails is
    # already a private copy (repair_missing_values copies its input).
    repaired_rails = repair_safe_slots(
        target_values, target_bits, counts, repaired_rails, max_terms
    )

    repaired_table = compile_exact_routes_exhaustive(target_bits, repaired_rails, max_terms)

    repaired_exact = sum(1 for b in target_bits if int(b) in repaired_table)

    current_best_exact = objective["exact_unique"] if objective is not None else -1

    if repaired_exact < current_best_exact:
        # Keep the unrepaired input. Its own exhaustive count was not computed,
        # so report None rather than the rejected repair's count.
        return {
            "rails": rails,
            "routes": routes,
            "signs": signs,
            "objective": objective,
            "exhaustive_exact": None,
            "table": None,
        }

    # Refresh greedy route/objective on final rails so
    # returned representation stays consistent.
    (final_routes, final_signs, _res, _act) = greedy_routes(
        target_values, repaired_rails, max_terms
    )

    final_reconstructed = reconstruct_routes(final_routes, final_signs, repaired_rails)

    final_objective = calculate_objective(target_values, target_bits, counts, final_reconstructed)

    return {
        "rails": repaired_rails,
        "routes": final_routes,
        "signs": final_signs,
        "objective": final_objective,
        "exhaustive_exact": repaired_exact,
        "table": repaired_table,
    }


# ============================================================
# REPRESENTATION
# ============================================================
