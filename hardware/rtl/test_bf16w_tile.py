"""The BF16-weight tile (exact BF16 rails, block-fixed activations) against its golden model.

hardware/rtl/bf16w_tile.py is checked bit for bit against
railnet/runtime/bf16_tile_model.py:fixed_tile_row, on synthetic data and on a
real Gemma3 1B row.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from amaranth.sim import Simulator

from hardware.rtl.bf16w_tile import IntToFp32, IntToFp32Pipe, RailNetBf16wTile
from railnet.runtime.bf16_tile_model import (
    bf16_bits_to_f32,
    exact_tile_row,
    f32_to_bf16_bits,
    fixed_tile_row,
    int_to_f32_bits,
    rail_exp_base,
)

ROOT = Path(__file__).resolve().parents[2]


def _word(terms):
    """27-bit codebook word from [(rail, +1/-1), ...]."""
    w = 0
    for k, (rail, sgn) in enumerate(terms):
        w |= ((rail & 0x7F) | ((1 if sgn < 0 else 0) << 7) | (1 << 8)) << (9 * k)
    return w


@pytest.mark.parametrize("width", [42, 50])  # Stage B's sum width for 24- and 32-bit activations
def test_int_to_fp32_rounds_to_nearest_even(width):
    rng = np.random.default_rng(3)
    top = 2 ** (width - 1)
    vals = [0, 1, -1, top - 1, -top, 2**24 - 1, 2**24 + 1, 2**25 - 1, -(2**25 - 1),
            (2**24 + 1) * 2, (2**24 + 3) * 2**5 + 2**4, 3 * 2**30 + 2**6]
    vals += [int(v) for v in rng.integers(-top, top, 300)]
    vals += [int(v) for v in rng.integers(-(2**20), 2**20, 100)]
    dut = IntToFp32(width)
    got = []

    async def tb(ctx):
        for v in vals:
            ctx.set(dut.i, v)
            await ctx.delay(1e-9)
            got.append(ctx.get(dut.f))

    sim = Simulator(dut)
    sim.add_testbench(tb)
    sim.run()
    want = np.array(vals, dtype=np.int64).astype(np.float64).astype(np.float32).view(np.uint32)
    bad = [(v, hex(g), hex(int(w))) for v, g, w in zip(vals, got, want) if g != int(w)]
    assert not bad, f"{len(bad)} mismatches (int, got, want): {bad[:5]}"


def _run_rows(rails_bf16, codebook, x_int, rows, act_w=32, acc_w=48, stage_b="float", lanes=3, exp_base=0,
              errors=None):
    """Program the tile, then flush / stream / reduce once per row of route ids."""
    rails_cnt = len(rails_bf16)
    dut = RailNetBf16wTile(rails=rails_cnt, codebook_depth=max(2, len(codebook)), act_w=act_w, acc_w=acc_w,
                           stage_b=stage_b, lanes=lanes)
    out = []

    async def tb(ctx):
        ctx.set(dut.rail_exp_base, exp_base)
        for r, bits in enumerate(rails_bf16):
            ctx.set(dut.prog_rail_en, 1)
            ctx.set(dut.prog_rail_addr, r)
            ctx.set(dut.prog_rail_data, int(bits))
            await ctx.tick()
        ctx.set(dut.prog_rail_en, 0)
        for addr, word in enumerate(codebook):
            ctx.set(dut.prog_cb_en, 1)
            ctx.set(dut.prog_cb_addr, addr)
            ctx.set(dut.prog_cb_data, int(word))
            await ctx.tick()
        ctx.set(dut.prog_cb_en, 0)
        for route_ids in rows:
            ctx.set(dut.flush, 1)
            await ctx.tick()
            ctx.set(dut.flush, 0)
            for _ in range(rails_cnt + 2):
                await ctx.tick()
            for xv, rid in zip(x_int, route_ids):
                ctx.set(dut.x, int(xv))
                ctx.set(dut.route_id, int(rid))
                ctx.set(dut.valid_in, 1)
                await ctx.tick()
            ctx.set(dut.valid_in, 0)
            for _ in range(3):
                await ctx.tick()
            ctx.set(dut.start_reduction, 1)
            await ctx.tick()
            ctx.set(dut.start_reduction, 0)
            for _ in range(rails_cnt + 16):
                if ctx.get(dut.done):
                    out.append(ctx.get(dut.y))
                    if errors is not None:
                        errors.append(ctx.get(dut.range_error))
                    break
                await ctx.tick()
            else:
                raise AssertionError("tile never asserted done")
            while ctx.get(dut.busy):
                await ctx.tick()

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    return out


@pytest.mark.parametrize("act_w,acc_w", [(32, 48), (24, 40)])
def test_bf16w_tile_float_stage_b_bit_exact_vs_golden_model(act_w, acc_w):
    rng = np.random.default_rng(5)
    rails_cnt, n_routes, n_in = 16, 24, 40
    rails = (rng.choice([-1, 1], rails_cnt) * rng.uniform(1, 2, rails_cnt)
             * 2.0 ** rng.integers(-12, -1, rails_cnt)).astype(np.float32)
    rails_bf16 = f32_to_bf16_bits(rails)
    codebook = []
    for _ in range(n_routes):
        picked = rng.choice(rails_cnt, int(rng.integers(1, 4)), replace=False)
        codebook.append(_word([(int(r), int(rng.choice([-1, 1]))) for r in picked]))
    # Full act_w-bit range, both signs, zeros, and the extremes.
    top = 2 ** (act_w - 1)
    x = rng.integers(-top + 1, top, n_in)
    x[0], x[1], x[2] = top - 1, -top + 1, 0
    rows = [rng.integers(0, n_routes, n_in) for _ in range(4)]

    got = _run_rows(rails_bf16, codebook, x, rows, act_w=act_w, acc_w=acc_w, stage_b="float")
    for i, (route_ids, y) in enumerate(zip(rows, got)):
        want = int(fixed_tile_row(x, route_ids, codebook, rails_bf16))
        assert y == want, f"row {i}: {hex(y)} != golden {hex(want)}"


def test_bf16w_tile_float_stage_b_real_gemma_row():
    """Row 0 of layer-0 q_proj: real rails and routes (those with <= 3 terms),
    a real-scale activation vector as 32-bit block fixed point. Bit-exact to the
    golden model, and within float32 rounding of the exact float64 product."""
    base = ROOT / "compiled" / "layers" / "layer_00"
    if not (base / "q_proj.json").exists():
        pytest.skip("Gemma layer_00 q_proj not present")
    data = json.loads((base / "q_proj.json").read_text(encoding="utf-8"))
    in_f = data["shape"][1]
    row0 = np.asarray(np.load(base / "q_proj.routeids.npy", mmap_mode="r")[:in_f])
    rails_bf16 = np.asarray(data["rails"], dtype=np.uint16)

    picked, local, codebook = [], {}, []
    for key in row0:
        terms = data["routes"][str(int(key))]
        if len(terms) > 3:
            continue
        if int(key) not in local:
            local[int(key)] = len(codebook)
            codebook.append(_word(terms))
        picked.append((local[int(key)], terms))
        if len(picked) == 64:
            break

    rng = np.random.default_rng(12)
    xf = rng.standard_normal(len(picked)) * 2.0 ** rng.integers(-6, 3, len(picked))
    scale = 2.0 ** (np.floor(np.log2(np.max(np.abs(xf)))) + 1 - 31)
    x = np.rint(xf / scale).astype(np.int64)
    route_ids = np.array([loc for loc, _ in picked])

    (y,) = _run_rows(rails_bf16, codebook, x, [route_ids], stage_b="float")
    want = int(fixed_tile_row(x, route_ids, codebook, rails_bf16))
    assert y == want, f"{hex(y)} != golden {hex(want)}"

    rails = bf16_bits_to_f32(rails_bf16).astype(np.float64)
    w = np.array([sum(sgn * rails[r] for r, sgn in terms) for _, terms in picked])
    exact = float(np.dot(w, x.astype(np.float64)))
    got = float(np.array([y], dtype=np.uint32).view(np.float32)[0])
    assert abs(got - exact) <= 1e-5 * float(np.sum(np.abs(w * x))), (got, exact)


def test_int_to_fp32_pipe_rounds_wide_integers():
    """The exact Stage B's final conversion: 113-bit integers, 3 cycles of latency."""
    width = 113
    rng = np.random.default_rng(9)
    top = 2 ** (width - 1)
    vals = [0, 1, -1, top - 1, -top, 2**100 + 2**76, 2**100 + 2**76 + 1, -(2**100 + 3 * 2**76), 2**24 + 1]
    vals += [int(rng.integers(-(2**62), 2**62)) << int(rng.integers(0, 50)) for _ in range(200)]
    dut = IntToFp32Pipe(width)
    got = []

    async def tb(ctx):
        for v in vals + [0, 0, 0]:
            ctx.set(dut.i, v)
            ctx.set(dut.valid_in, 1)
            await ctx.tick()
            if ctx.get(dut.valid_out):
                got.append(ctx.get(dut.f))

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    got = got[: len(vals)]
    bad = [(v, hex(g), hex(int_to_f32_bits(v))) for v, g in zip(vals, got) if g != int_to_f32_bits(v)]
    assert len(got) == len(vals) and not bad, f"{len(bad)} mismatches: {bad[:4]}"


@pytest.mark.parametrize("lanes,tiny", [(3, False), (4, False), (4, True)])
def test_bf16w_tile_exact_stage_b_vs_golden_model(lanes, tiny):
    """Rails over ~40 binades, 1..lanes-term routes, full 32-bit activations: the
    exact Stage B equals round_to_nearest_even(exact sum). ``tiny`` moves every
    rail to the bottom of the BF16 range and makes two of them subnormal."""
    rng = np.random.default_rng(21 + lanes + tiny)
    rails_cnt, n_routes, n_in = 16, 24, 40
    lo, hi = (-133, -100) if tiny else (-20, 0)
    rails = (rng.choice([-1, 1], rails_cnt) * rng.uniform(1, 2, rails_cnt)
             * 2.0 ** rng.integers(lo, hi, rails_cnt)).astype(np.float32)
    if not tiny:
        rails[3] = np.float32(1.5 * 2.0**-40)
    rails_bf16 = f32_to_bf16_bits(rails)
    if tiny:
        rails_bf16[5], rails_bf16[6] = 0x0041, 0x8003  # subnormal BF16 rails, both signs
    codebook = []
    for _ in range(n_routes):
        picked = rng.choice(rails_cnt, int(rng.integers(1, lanes + 1)), replace=False)
        codebook.append(_word([(int(r), int(rng.choice([-1, 1]))) for r in picked]))
    top = 2**31
    x = rng.integers(-top + 1, top, n_in)
    x[0], x[1], x[2] = top - 1, -top + 1, 0
    rows = [rng.integers(0, n_routes, n_in) for _ in range(4)]
    base = rail_exp_base(rails_bf16)

    errors = []
    got = _run_rows(rails_bf16, codebook, x, rows, stage_b="exact", lanes=lanes, exp_base=base, errors=errors)
    assert errors == [0] * len(rows)
    for i, (route_ids, y) in enumerate(zip(rows, got)):
        want = int(exact_tile_row(x, route_ids, codebook, rails_bf16, lanes=lanes))
        assert y == want, f"row {i}: {hex(y)} != golden {hex(want)}"


def test_bf16w_tile_exact_stage_b_flags_a_rail_out_of_range():
    rails_bf16 = f32_to_bf16_bits(np.array([1.0, 2.0**-60], dtype=np.float32))  # 60 binades apart
    codebook = [_word([(0, 1)]), _word([(1, 1)])]
    errors = []
    _run_rows(rails_bf16, codebook, [5, 7], [[0, 1]], stage_b="exact", exp_base=rail_exp_base(rails_bf16),
              errors=errors)
    assert errors == [1]


def test_bf16w_tile_exact_stage_b_real_gemma_row_all_weights():
    """Row 0 of layer-0 q_proj over its first 64 inputs, every weight -- four-term
    routes included, through the 4-lane tile -- with 32-bit block-fixed activations.
    Bit-exact to the golden model, and equal to the exact rational dot product of
    the checkpoint weights with those integers, rounded once to float32."""
    base = ROOT / "compiled" / "layers" / "layer_00"
    if not (base / "q_proj.json").exists():
        pytest.skip("Gemma layer_00 q_proj not present")
    data = json.loads((base / "q_proj.json").read_text(encoding="utf-8"))
    row0 = np.asarray(np.load(base / "q_proj.routeids.npy", mmap_mode="r")[:64])
    rails_bf16 = np.asarray(data["rails"], dtype=np.uint16)
    local, codebook, route_ids, terms_of = {}, [], [], []
    for key in row0:
        terms = data["routes"][str(int(key))]
        if int(key) not in local:
            local[int(key)] = len(codebook)
            codebook.append(_word(terms))
        route_ids.append(local[int(key)])
        terms_of.append(terms)
    assert max(len(t) for t in terms_of) == 4, "the slice should exercise a four-term route"

    rng = np.random.default_rng(13)
    xf = rng.standard_normal(64) * 2.0 ** rng.integers(-6, 3, 64)
    scale = 2.0 ** (np.floor(np.log2(np.max(np.abs(xf)))) + 1 - 31)
    x = np.rint(xf / scale).astype(np.int64)
    eb = rail_exp_base(rails_bf16)

    errors = []
    (y,) = _run_rows(rails_bf16, codebook, x, [route_ids], stage_b="exact", lanes=4, exp_base=eb, errors=errors)
    assert errors == [0]
    assert y == int(exact_tile_row(x, route_ids, codebook, rails_bf16, lanes=4))

    # Independent check with exact rationals: the integer the card rounds is the
    # dot product times 2^(134 - base), and it must round to the same float32.
    from fractions import Fraction

    rails_q = [Fraction(float(v)) for v in bf16_bits_to_f32(rails_bf16)]
    exact = sum(Fraction(int(xi)) * sum(sgn * rails_q[r] for r, sgn in t) for xi, t in zip(x, terms_of))
    exact_int = exact * Fraction(2) ** (134 - eb)
    assert exact_int.denominator == 1
    assert y == int_to_f32_bits(int(exact_int))
