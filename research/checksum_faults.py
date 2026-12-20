"""Fault injection against the exact layer checksum (railnet/verification/checksums.py), and
the overclocking it would allow (MODELLED).

For each linear layer of one transformer layer: exact Stage A on random 32-bit activations
(native kernel), the clean check (must pass), then faults of six kinds, each as the error it
puts on the exact sums S:

  g_bit      one bit of one Stage A accumulator flipped (bits 0-43, the card's width)
  s_bit      one bit of one exact sum flipped (bits 0-111)
  late_carry one accumulator captures its previous value above bit k (a setup violation on
             the last add: e = (prev XOR new) restricted to bits >= k)
  burst      2-64 accumulators of one row block hit by late carries at once (a droop)
  route      one weight read with another route id
  act        one activation received with one bit flipped by a tile of 64 rows

The check is linear, so a fault is detected exactly when sum_j u_j e_j != 0 mod p for one of
the primes; every 50th trial is also re-run through the full check to confirm that.

The overclocking model takes the sky130 exact tile's slack at three corners: sign-off at the
slow corner, and the typical and fast corners as what most dies under nominal conditions
would meet. With every linear-layer error detected, a pass that fails is re-run at the
sign-off clock: time per pass f0/f + eps (relative to sign-off), for failure rate eps.

    python research/checksum_faults.py --compiled compiled_qwen --layer 0 \\
        --out results/checksum_faults_qwen2_5_0_5b_layer0.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from railnet.compiler.shared_sums import compile_shared_sums, load_compiled_tensor  # noqa: E402
from railnet.runtime.bf16_tile_model import rail_exp_base, rail_parts  # noqa: E402
from railnet.runtime.shared_sums_kernel import NativeSharedSums  # noqa: E402
from railnet.verification.checksums import LayerChecksum, exact_S  # noqa: E402

ACC_BITS = 44
KINDS = ("g_bit", "s_bit", "late_carry", "burst", "route", "act")


def _detected(ck: LayerChecksum, errors: dict[int, int]) -> bool:
    """errors: output -> exact error on S_j."""
    for p, u in zip(ck.primes, ck.u):
        if sum(int(u[j]) * (e % p) for j, e in errors.items()) % p:
            return True
    return False


def _two(v: int, bits: int) -> int:
    return v & ((1 << bits) - 1)


def _from_two(v: int, bits: int) -> int:
    return v - (1 << bits) if v >> (bits - 1) else v


def study(comp: Path, name: str, trials: int, seed: int):
    ids, routes, R, rails = load_compiled_tensor(comp, name)
    m, n = ids.shape
    plain = compile_shared_sums(ids, routes, R, levels=0)
    kern = NativeSharedSums(plain)
    rng = np.random.default_rng(seed)
    x = rng.integers(-(2**31) + 1, 2**31, size=n, dtype=np.int64)
    G = kern.stage_a(x)
    parts = rail_parts(rails, rail_exp_base(rails))
    rail_val = [s << k for s, k in parts]
    S = exact_S(G, rails)
    t0 = time.time()
    ck = LayerChecksum(ids, routes, rails, seed=seed + 1)
    t_setup = time.time() - t0
    clean = bool(ck.verify_S(x, S)) and bool(ck.verify_G(x, G))
    route_val = {}
    for k, terms in routes.items() if isinstance(routes, dict) else enumerate(routes):
        route_val[int(k)] = sum(int(s) * rail_val[r] for r, s in terms)
    # the last term of every group, for the late-carry model
    g_starts = np.flatnonzero(np.r_[True, plain.group[1:] != plain.group[:-1]])
    g_last = np.r_[g_starts[1:], len(plain.group)] - 1
    groups = plain.group[g_starts]
    group_rows = groups // R

    def late_carry_error(gi):
        g = int(groups[gi])
        j, r = divmod(g, R)
        t = int(g_last[gi])
        last = int(plain.sign[t]) * int(x[plain.item[t]])
        new, prev = int(G[j, r]), int(G[j, r]) - last
        k = int(rng.integers(1, ACC_BITS))
        hi = ~((1 << k) - 1)
        cap = _from_two((_two(new, ACC_BITS) & ~hi) | (_two(prev, ACC_BITS) & hi), ACC_BITS)
        return j, (cap - new) * rail_val[r]

    out = {"tensor": name, "shape": [m, n], "clean_check_passes": clean}
    rows = {}
    for kind in KINDS:
        injected = detected = 0
        confirmed = 0
        for t in range(trials):
            err: dict[int, int] = {}
            if kind == "g_bit":
                j, r = int(rng.integers(m)), int(rng.integers(R))
                b = int(rng.integers(ACC_BITS))
                g = int(G[j, r])
                e = _from_two(_two(g, ACC_BITS) ^ (1 << b), ACC_BITS) - g
                err[j] = e * rail_val[r]
            elif kind == "s_bit":
                j, b = int(rng.integers(m)), int(rng.integers(112))
                err[j] = (S[j] ^ (1 << b)) - S[j]
            elif kind == "late_carry":
                j, e = late_carry_error(int(rng.integers(len(groups))))
                err[j] = e
            elif kind == "burst":
                j0 = int(rng.integers(0, max(1, m - 64)))
                lo, hi = np.searchsorted(group_rows, [j0, j0 + 64])
                for _ in range(int(rng.integers(2, 65))):
                    j, e = late_carry_error(int(rng.integers(lo, hi)))
                    err[j] = err.get(j, 0) + e
            elif kind == "route":
                j, i = int(rng.integers(m)), int(rng.integers(n))
                old = int(ids[j, i])
                new = int(rng.integers(len(route_val)))
                err[j] = int(x[i]) * (route_val[new] - route_val[old])
            elif kind == "act":
                i, b = int(rng.integers(n)), int(rng.integers(32))
                j0 = int(rng.integers(0, max(1, m - 64)))
                d = (int(x[i]) ^ (1 << b)) - int(x[i])
                for j in range(j0, min(m, j0 + 64)):
                    w = route_val[int(ids[j, i])]
                    if w:
                        err[j] = w * d
            err = {j: e for j, e in err.items() if e}
            if not err:
                continue
            injected += 1
            hit = _detected(ck, err)
            detected += hit
            if t % 50 == 0:  # the full check agrees with the delta check
                T = list(S)
                for j, e in err.items():
                    T[j] += e
                assert (not ck.verify_S(x, T)) == hit
                confirmed += 1
        rows[kind] = {"injected": injected, "detected": detected, "full_check_confirmed": confirmed}
    out["faults"] = rows
    terms = int(len(plain.group))
    P = len(ck.primes)
    out["ops_per_token"] = {
        "stage_a_adds": terms,
        "checker_mod_mults": P * (n + m),
        "checker_reductions_of_S": P * m,
        "checker_vs_stage_a": round(P * (2 * m + n) / terms, 5),
    }
    out["setup_s"] = round(t_setup, 2)
    print(json.dumps(out), flush=True)
    return out


def overclock_model(sta_file: Path) -> dict:
    d = json.loads(sta_file.read_text())
    period = float(d["config"]["CLOCK_PERIOD"])
    t = d["timing_by_corner"]

    def path(c):
        return period - min(v for k, v in t.items() if "setup__ws" in k and c in k)

    paths = {c: round(path(c), 3) for c in ("ss_100C_1v60", "tt_025C_1v80", "ff_n40C_1v95")}
    f0 = 1000 / paths["ss_100C_1v60"]
    rows = []
    for c in ("tt_025C_1v80", "ff_n40C_1v95"):
        f = 1000 / paths[c]
        for eps in (0.0, 1e-6, 1e-3, 1e-2, 0.1, 0.3):
            rows.append(
                {
                    "corner": c,
                    "clock_mhz": round(f, 1),
                    "clock_vs_signoff": round(f / f0, 3),
                    "pass_failure_rate": eps,
                    "linear_layer_speedup": round(1 / (f0 / f + eps), 3),
                }
            )
    return {
        "source": str(sta_file.relative_to(ROOT)),
        "critical_path_ns": paths,
        "signoff_clock_mhz": round(f0, 1),
        "break_even_failure_rate": {
            c: round(1 - f0 / (1000 / paths[c]), 3) for c in ("tt_025C_1v80", "ff_n40C_1v95")
        },
        "rows": rows,
        "evidence_tier": "MODELLED (STA slack of a placed-and-routed tile; failure rates assumed)",
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--compiled", required=True)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--roles", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sta", default="results/sky130_exact_tile_sram.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    comp = Path(a.compiled) if Path(a.compiled).is_absolute() else ROOT / a.compiled
    man = json.loads((comp / "manifest.json").read_text())
    roles = a.roles.split(",")
    names = sorted(
        (
            k
            for k, e in man["tensors"].items()
            if e.get("layer") == a.layer and e.get("role") in roles and e.get("status") == "PASS"
        ),
        key=lambda k: roles.index(man["tensors"][k]["role"]),
    )
    tensors = [study(comp, k, a.trials, a.seed + 10 * i) for i, k in enumerate(names)]
    tot = {k: {"injected": 0, "detected": 0} for k in KINDS}
    for t in tensors:
        for k in KINDS:
            tot[k]["injected"] += t["faults"][k]["injected"]
            tot[k]["detected"] += t["faults"][k]["detected"]
    report = {
        "what": "exact layer checksum (two primes, Freivalds) under injected faults",
        "evidence_tier": "SIMULATED (faults injected into exact software sums of real tensors)",
        "compiled": a.compiled,
        "layer": a.layer,
        "primes": [2**31 - 1, 2**31 - 19],
        "tensors": tensors,
        "total": tot,
        "all_clean_checks_pass": all(t["clean_check_passes"] for t in tensors),
        "overclock": overclock_model(ROOT / a.sta),
    }
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"total": tot, "overclock": report["overclock"]["break_even_failure_rate"]}))


if __name__ == "__main__":
    main()
