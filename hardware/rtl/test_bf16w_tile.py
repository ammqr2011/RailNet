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
    rail_scale_exp,
    term_width,
)

ROOT = Path(__file__).resolve().parents[2]


def _word(terms, tw=9):
    """Codebook word from [(rail, +1/-1), ...]: ``tw`` bits per term (term_width(rails):
    rail | negative | active from the low bits; 9 -- the 27-bit INT8 layout -- up to 128
    rails)."""
    w = 0
    rail_mask = (1 << (tw - 2)) - 1
    for k, (rail, sgn) in enumerate(terms):
        w |= ((rail & rail_mask) | ((1 if sgn < 0 else 0) << (tw - 2)) | (1 << (tw - 1))) << (
            tw * k
        )
    return w


@pytest.mark.parametrize("width", [42, 50])  # Stage B's sum width for 24- and 32-bit activations
def test_int_to_fp32_rounds_to_nearest_even(width):
    rng = np.random.default_rng(3)
    top = 2 ** (width - 1)
    vals = [
        0,
        1,
        -1,
        top - 1,
        -top,
        2**24 - 1,
        2**24 + 1,
        2**25 - 1,
        -(2**25 - 1),
        (2**24 + 1) * 2,
        (2**24 + 3) * 2**5 + 2**4,
        3 * 2**30 + 2**6,
    ]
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


def _run_rows(
    rails_bf16,
    codebook,
    x_int,
    rows,
    act_w=32,
    acc_w=48,
    stage_b="float",
    lanes=3,
    exp_base=0,
    errors=None,
    fp16=None,
):
    """Program the tile, then flush / stream / reduce once per row of route ids.
    ``fp16`` (None: a BF16-only tile) builds the tile with FP16 rail support and sets
    its rail_fp16 input to it."""
    rails_cnt = len(rails_bf16)
    dut = RailNetBf16wTile(
        rails=rails_cnt,
        codebook_depth=max(2, len(codebook)),
        act_w=act_w,
        acc_w=acc_w,
        stage_b=stage_b,
        lanes=lanes,
        fp16_rails=fp16 is not None,
    )
    out = []

    async def tb(ctx):
        ctx.set(dut.rail_exp_base, exp_base)
        if fp16 is not None:
            ctx.set(dut.rail_fp16, int(fp16))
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
    rails = (
        rng.choice([-1, 1], rails_cnt)
        * rng.uniform(1, 2, rails_cnt)
        * 2.0 ** rng.integers(-12, -1, rails_cnt)
    ).astype(np.float32)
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
    from railnet.artifacts.route_packing import load_tensor_route_ids

    data = json.loads((base / "q_proj.json").read_text(encoding="utf-8"))
    row0 = load_tensor_route_ids(ROOT / "compiled", "model.layers.0.self_attn.q_proj.weight")[0]
    rails_bf16 = np.asarray(data["rails"], dtype=np.uint16)
    tw = term_width(len(rails_bf16))

    picked, local, codebook, cols = [], {}, [], []
    for i, key in enumerate(row0):
        terms = data["routes"][str(int(key))]
        if len(terms) > 3:
            continue
        if int(key) not in local:
            local[int(key)] = len(codebook)
            codebook.append(_word(terms, tw))
        picked.append((local[int(key)], terms))
        cols.append(i)
        if len(picked) == 64:
            break
    _assert_real_weights(data, "q_proj", "self_attn", 0, cols, row0[cols])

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
    """The exact Stage B's final conversion: 113-bit integers, 4 cycles of latency."""
    width = 113
    rng = np.random.default_rng(9)
    top = 2 ** (width - 1)
    vals = [
        0,
        1,
        -1,
        top - 1,
        -top,
        2**100 + 2**76,
        2**100 + 2**76 + 1,
        -(2**100 + 3 * 2**76),
        2**24 + 1,
    ]
    vals += [int(rng.integers(-(2**62), 2**62)) << int(rng.integers(0, 50)) for _ in range(200)]
    dut = IntToFp32Pipe(width)
    got = []

    async def tb(ctx):
        for v in vals + [0, 0, 0, 0]:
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
    bad = [
        (v, hex(g), hex(int_to_f32_bits(v))) for v, g in zip(vals, got) if g != int_to_f32_bits(v)
    ]
    assert len(got) == len(vals) and not bad, f"{len(bad)} mismatches: {bad[:4]}"


@pytest.mark.parametrize("lanes,tiny", [(3, False), (4, False), (4, True)])
def test_bf16w_tile_exact_stage_b_vs_golden_model(lanes, tiny):
    """Rails over ~40 binades, 1..lanes-term routes, full 32-bit activations: the
    exact Stage B equals round_to_nearest_even(exact sum). ``tiny`` moves every
    rail to the bottom of the BF16 range and makes two of them subnormal."""
    rng = np.random.default_rng(21 + lanes + tiny)
    rails_cnt, n_routes, n_in = 16, 24, 40
    lo, hi = (-133, -100) if tiny else (-20, 0)
    rails = (
        rng.choice([-1, 1], rails_cnt)
        * rng.uniform(1, 2, rails_cnt)
        * 2.0 ** rng.integers(lo, hi, rails_cnt)
    ).astype(np.float32)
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
    got = _run_rows(
        rails_bf16, codebook, x, rows, stage_b="exact", lanes=lanes, exp_base=base, errors=errors
    )
    assert errors == [0] * len(rows)
    for i, (route_ids, y) in enumerate(zip(rows, got)):
        want = int(exact_tile_row(x, route_ids, codebook, rails_bf16, lanes=lanes))
        assert y == want, f"row {i}: {hex(y)} != golden {hex(want)}"


def test_bf16w_tile_exact_stage_b_flags_a_rail_out_of_range():
    rails_bf16 = f32_to_bf16_bits(np.array([1.0, 2.0**-60], dtype=np.float32))  # 60 binades apart
    codebook = [_word([(0, 1)]), _word([(1, 1)])]
    errors = []
    _run_rows(
        rails_bf16,
        codebook,
        [5, 7],
        [[0, 1]],
        stage_b="exact",
        exp_base=rail_exp_base(rails_bf16),
        errors=errors,
    )
    assert errors == [1]


def test_bf16w_tile_exact_stage_b_takes_a_palette_padded_with_zero_rails():
    """A compiler pads a palette with +0 / -0 rails when a tensor needs fewer values. They
    add nothing and must neither set the exponent base nor flag range_error: the non-zero
    rails here sit 2^-7..2^-3, and a zero's shift from that base is negative. Routes that
    name a zero rail are included; the output must equal the golden model."""
    vals = np.array([0.0078125, 0.03125, -0.0625, 0.140625, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    rails_bf16 = f32_to_bf16_bits(vals)
    rails_bf16[5] = 0x8000  # -0
    codebook = [
        _word([(0, 1), (1, -1)]),
        _word([(2, 1), (4, 1)]),
        _word([(3, -1), (5, 1), (0, 1)]),
        _word([(6, 1)]),
    ]
    x = [123456, -7, 2**30, -(2**29), 55]
    rows = [[0, 1, 2, 3, 1], [3, 3, 0, 2, 1]]
    base = rail_exp_base(rails_bf16)
    assert base == 120  # 2^-7: the zeros do not pull it down to 1
    errors = []
    got = _run_rows(
        rails_bf16, codebook, x, rows, stage_b="exact", lanes=3, exp_base=base, errors=errors
    )
    assert errors == [0, 0]
    for route_ids, y in zip(rows, got):
        assert y == int(exact_tile_row(x, route_ids, codebook, rails_bf16, lanes=3))


def test_bf16w_tile_exact_stage_b_real_gemma_row_all_weights():
    """64 consecutive weights of a layer-0 q_proj row -- every one, a route of the
    artifact's longest length included (3 terms at the default 256 rails, 4 in a 96-rail
    compile), through a tile with that many lanes -- with 32-bit block-fixed activations.
    Bit-exact to the golden model, and equal to the exact rational dot product of
    the checkpoint weights with those integers, rounded once to float32."""
    base = ROOT / "compiled" / "layers" / "layer_00"
    if not (base / "q_proj.json").exists():
        pytest.skip("Gemma layer_00 q_proj not present")
    from railnet.artifacts.route_packing import load_tensor_route_ids

    data = json.loads((base / "q_proj.json").read_text(encoding="utf-8"))
    ids = load_tensor_route_ids(ROOT / "compiled", "model.layers.0.self_attn.q_proj.weight")
    # The first row whose weights include a longest route, and a 64-input window around it.
    lens = np.array([len(data["routes"][str(k)]) for k in range(len(data["routes"]))])
    lanes = int(lens.max())
    row, col = next(
        (j, int(np.flatnonzero(lens[ids[j]] == lanes)[0]))
        for j in range(ids.shape[0])
        if (lens[ids[j]] == lanes).any()
    )
    c0 = min(max(0, col - 32), ids.shape[1] - 64)
    window = ids[row, c0 : c0 + 64]
    _assert_real_weights(data, "q_proj", "self_attn", row, list(range(c0, c0 + 64)), window)
    rails_bf16 = np.asarray(data["rails"], dtype=np.uint16)
    tw = term_width(len(rails_bf16))
    local, codebook, route_ids, terms_of = {}, [], [], []
    for key in window:
        terms = data["routes"][str(int(key))]
        if int(key) not in local:
            local[int(key)] = len(codebook)
            codebook.append(_word(terms, tw))
        route_ids.append(local[int(key)])
        terms_of.append(terms)
    assert max(len(t) for t in terms_of) == lanes, "the slice should hold a longest route"

    rng = np.random.default_rng(13)
    xf = rng.standard_normal(64) * 2.0 ** rng.integers(-6, 3, 64)
    scale = 2.0 ** (np.floor(np.log2(np.max(np.abs(xf)))) + 1 - 31)
    x = np.rint(xf / scale).astype(np.int64)
    eb = rail_exp_base(rails_bf16)

    errors = []
    (y,) = _run_rows(
        rails_bf16,
        codebook,
        x,
        [route_ids],
        stage_b="exact",
        lanes=max(3, lanes),
        exp_base=eb,
        errors=errors,
    )
    assert errors == [0]
    assert y == int(exact_tile_row(x, route_ids, codebook, rails_bf16, lanes=max(3, lanes)))

    # Independent check with exact rationals: the integer the card rounds is the
    # dot product times 2^(134 - base), and it must round to the same float32.
    from fractions import Fraction

    rails_q = [Fraction(float(v)) for v in bf16_bits_to_f32(rails_bf16)]
    exact = sum(
        Fraction(int(xi)) * sum(sgn * rails_q[r] for r, sgn in t) for xi, t in zip(x, terms_of)
    )
    exact_int = exact * Fraction(2) ** (134 - eb)
    assert exact_int.denominator == 1
    assert y == int_to_f32_bits(int(exact_int))


def test_bf16w_tile_exact_stage_b_beyond_128_rails():
    """160 rails: rail indices need 8 bits, so codebook terms are 10 bits wide
    (7 of Gemma3 1B's linears use 128-192 rails)."""
    from railnet.runtime.bf16_tile_model import encode_terms, term_width

    rng = np.random.default_rng(31)
    rails_cnt, n_routes, n_in = 160, 20, 24
    assert term_width(rails_cnt) == 10
    rails = (
        rng.choice([-1, 1], rails_cnt)
        * rng.uniform(1, 2, rails_cnt)
        * 2.0 ** rng.integers(-24, 0, rails_cnt)
    ).astype(np.float32)
    rails_bf16 = f32_to_bf16_bits(rails)
    codebook = []
    for _ in range(n_routes):
        picked = rng.choice(rails_cnt, int(rng.integers(1, 5)), replace=False)
        picked[0] = rng.integers(128, rails_cnt)  # at least one rail above index 127
        codebook.append(
            encode_terms([(int(r), int(rng.choice([-1, 1]))) for r in picked], term_w=10)
        )
    x = rng.integers(-(2**31) + 1, 2**31, n_in)
    rows = [rng.integers(0, n_routes, n_in) for _ in range(2)]
    errors = []
    got = _run_rows(
        rails_bf16,
        codebook,
        x,
        rows,
        stage_b="exact",
        lanes=4,
        exp_base=rail_exp_base(rails_bf16),
        errors=errors,
    )
    assert errors == [0, 0]
    for route_ids, y in zip(rows, got):
        assert y == int(exact_tile_row(x, route_ids, codebook, rails_bf16, lanes=4))


def _assert_real_weights(data, role, part, row, cols, ids_row):
    """The route ids must reproduce the checkpoint's weights (when it is present):
    a bare np.load of the bit-packed .routeids.npy once gave real routes on the wrong weights."""
    # the checkpoint compiled/ was built from (its manifest's source_model), else
    # model_data's -- a Git LFS pointer (135 bytes) is not a checkpoint
    paths = []
    manifest = ROOT / "compiled" / "manifest.json"
    if manifest.exists():
        src = json.loads(manifest.read_text(encoding="utf-8")).get("source_model")
        if src:
            paths.append(Path(src))
    paths.append(ROOT / "model_data" / "model.safetensors")
    model = next((p for p in paths if p.exists() and p.stat().st_size > 1 << 20), None)
    if model is None:
        return
    from railnet.dtypes.bf16 import bf16_array_to_float32
    from railnet.safetensors_reader import read_tensor_raw

    raw, shape = read_tensor_raw(f"model.layers.0.{part}.{role}.weight", model_file=str(model))
    w = bf16_array_to_float32(raw).reshape(shape)[row, cols].astype(np.float64)
    rails = bf16_array_to_float32(np.asarray(data["rails"], dtype=np.uint16)).astype(np.float64)
    got = np.array([sum(s * rails[r] for r, s in data["routes"][str(int(k))]) for k in ids_row])
    assert np.array_equal(got, w), "route ids do not reproduce the checkpoint weights"


def test_codebook_bank_one_with_a_non_power_of_two_depth():
    """Bank 1 of a 24-entry codebook: its addresses (bank bit above 5 address bits) run
    to 32 + 23, past a 2 x 24-entry memory -- the memory is sized per power of two."""
    from hardware.rtl.bf16w_tile import RouteDecoderN

    dut = RouteDecoderN(rails=16, depth=24, lanes=3)
    words = [_word([(i % 16, 1), ((i + 3) % 16, -1)]) for i in range(24)]
    got = []

    async def tb(ctx):
        ctx.set(dut.prog_bank, 1)
        for a, w in enumerate(words):
            ctx.set(dut.prog_en, 1)
            ctx.set(dut.prog_addr, a)
            ctx.set(dut.prog_data, w)
            await ctx.tick()
        ctx.set(dut.prog_en, 0)
        ctx.set(dut.active_bank, 1)
        for a in range(24):
            ctx.set(dut.route_id, a)
            ctx.set(dut.valid_in, 1)
            await ctx.tick()
            got.append((ctx.get(dut.t0_rail), ctx.get(dut.t1_rail), ctx.get(dut.t1_sign)))

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    assert got == [(a % 16, (a + 3) % 16, 1) for a in range(24)]


# ---- FP16 rails (fp16_rails=True: the format is chosen per layer by rail_fp16) ----


def _fp16_case(rng, lanes, rails_cnt=16, n_routes=24, n_in=40):
    """FP16 rails over the whole fp16 exponent range (normal and subnormal, both signs),
    1..lanes-term routes, full 32-bit activations."""
    exps = rng.integers(-24, 16, rails_cnt)
    rails = (rng.choice([-1, 1], rails_cnt) * rng.uniform(1, 2, rails_cnt) * 2.0**exps).astype(
        np.float16
    )
    bits = rails.view(np.uint16).copy()
    bits[5], bits[6], bits[7] = 0x0001, 0x83FF, 0x7BFF  # min subnormal, -max subnormal, max
    codebook = []
    for _ in range(n_routes):
        picked = rng.choice(rails_cnt, int(rng.integers(1, lanes + 1)), replace=False)
        codebook.append(_word([(int(r), int(rng.choice([-1, 1]))) for r in picked]))
    top = 2**31
    x = rng.integers(-top + 1, top, n_in)
    x[0], x[1] = top - 1, -top + 1
    rows = [rng.integers(0, n_routes, n_in) for _ in range(3)]
    return bits, codebook, x, rows


@pytest.mark.parametrize("lanes", [3, 4])
def test_exact_stage_b_with_fp16_rails_vs_golden_model(lanes):
    rng = np.random.default_rng(90 + lanes)
    bits, codebook, x, rows = _fp16_case(rng, lanes)
    base = rail_exp_base(bits, "fp16")
    errors = []
    got = _run_rows(
        bits, codebook, x, rows, stage_b="exact", lanes=lanes, exp_base=base, errors=errors, fp16=1
    )
    assert errors == [0] * len(rows)
    for route_ids, y in zip(rows, got):
        assert y == int(exact_tile_row(x, route_ids, codebook, bits, lanes=lanes, fmt="fp16"))


def test_fp16_result_times_its_scale_is_the_rounded_exact_sum():
    """Independent of the golden model: the tile's float32, times 2^(base - 25), is the
    float32 rounding of the exact rational sum over the FP16 rails' values."""
    from fractions import Fraction

    rng = np.random.default_rng(97)
    bits, codebook, x, rows = _fp16_case(rng, 3)
    base = rail_exp_base(bits, "fp16")
    (y,) = _run_rows(bits, codebook, x, rows[:1], stage_b="exact", exp_base=base, fp16=1)
    vals = [Fraction(float(v)) for v in bits.view(np.float16)]
    exact = Fraction(0)
    for xi, rid in zip(x, rows[0]):
        word = codebook[int(rid)]
        for k in range(3):
            t = (word >> (9 * k)) & 0x1FF
            if t >> 8:
                exact += Fraction(int(xi)) * vals[t & 0x7F] * (-1 if (t >> 7) & 1 else 1)
    scaled = exact / Fraction(2) ** (base - rail_scale_exp("fp16"))  # what the tile rounds
    assert scaled.denominator == 1  # an integer: nothing before the final rounding
    assert y == int_to_f32_bits(int(scaled))


def test_one_tile_switches_between_bf16_and_fp16_layers():
    """The same fp16-capable tile runs a BF16 layer, an FP16 layer, then BF16 again,
    reprogrammed in between; each matches its format's golden model, and the BF16
    results equal a BF16-only tile's."""
    from amaranth.sim import Simulator as Sim

    rng = np.random.default_rng(101)
    fbits, fcb, fx, frows = _fp16_case(rng, 3)
    brails = rng.choice([-1, 1], 16) * rng.uniform(1, 2, 16) * 2.0 ** rng.integers(-30, 0, 16)
    bbits = f32_to_bf16_bits(brails.astype(np.float32))
    layers = [(bbits, fcb, fx, frows, 0), (fbits, fcb, fx, frows, 1), (bbits, fcb, fx, frows, 0)]
    dut = RailNetBf16wTile(rails=16, codebook_depth=32, stage_b="exact", lanes=3, fp16_rails=True)
    out = []

    async def tb(ctx):
        for rails, codebook, x, rows, is_fp16 in layers:
            ctx.set(dut.rail_fp16, is_fp16)
            ctx.set(dut.rail_exp_base, rail_exp_base(rails, "fp16" if is_fp16 else "bf16"))
            for r, b in enumerate(rails):
                ctx.set(dut.prog_rail_en, 1)
                ctx.set(dut.prog_rail_addr, r)
                ctx.set(dut.prog_rail_data, int(b))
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
                for _ in range(18):
                    await ctx.tick()
                for xv, rid in zip(x, route_ids):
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
                while not ctx.get(dut.done):
                    await ctx.tick()
                out.append((ctx.get(dut.y), ctx.get(dut.range_error)))
                while ctx.get(dut.busy):
                    await ctx.tick()

    sim = Sim(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    got = iter(out)
    for rails, codebook, x, rows, is_fp16 in layers:
        fmt = "fp16" if is_fp16 else "bf16"
        for route_ids in rows:
            y, err = next(got)
            assert err == 0
            assert y == int(exact_tile_row(x, route_ids, codebook, rails, lanes=3, fmt=fmt)), fmt
    bf16_only = _run_rows(bbits, fcb, fx, frows, stage_b="exact", exp_base=rail_exp_base(bbits))
    assert [y for y, _ in out[: len(frows)]] == bf16_only


def test_fp16_rails_need_the_exact_stage_b():
    with pytest.raises(ValueError, match="exact"):
        RailNetBf16wTile(rails=8, stage_b="float", fp16_rails=True)


def _run_batched(
    rails_bf16,
    codebook,
    xs,
    rows,
    batch,
    lanes=3,
    exp_base=0,
    clear=False,
    rmw_reg=False,
    sram=None,
    tile_kw=None,
    flags=None,
    cycles=None,
    errors=None,
):
    """The batched tile: ``xs`` (batch, n_in) activations streamed together against each row
    of route ids; returns per row the batch results. ``clear``: flush once, then every pass
    reads-and-clears (acc_clear), so a wrong clear shows up in the next row. ``tile_kw``:
    more of the tile's parameters; ``flags`` collects each row's defer_overflow, ``cycles``
    each row's reduction (start to done)."""
    act_w = 32
    rails_cnt = len(rails_bf16)
    dut = RailNetBf16wTile(
        rails=rails_cnt,
        codebook_depth=max(2, len(codebook)),
        act_w=act_w,
        stage_b="exact",
        lanes=lanes,
        batch=batch,
        rmw_reg=rmw_reg,
        sram=sram,
        **(tile_kw or {}),
    )
    deep = int(bool((tile_kw or {}).get("term_reg")))
    mask = (1 << act_w) - 1
    if batch == 1:  # x is a signed activation
        beats = [int(v) for v in xs[0]]
    else:
        beats = [
            sum((int(xs[b][i]) & mask) << (b * act_w) for b in range(batch))
            for i in range(len(xs[0]))
        ]
    out = []

    async def tb(ctx):
        ctx.set(dut.rail_exp_base, exp_base)
        ctx.set(dut.acc_clear, int(clear))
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
        for n, route_ids in enumerate(rows):
            if n == 0 or not clear:
                ctx.set(dut.flush, 1)
                await ctx.tick()
                ctx.set(dut.flush, 0)
                for _ in range(rails_cnt + 2):
                    await ctx.tick()
            for beat, rid in zip(beats, route_ids):
                ctx.set(dut.x, beat)
                ctx.set(dut.route_id, int(rid))
                ctx.set(dut.valid_in, 1)
                await ctx.tick()
            ctx.set(dut.valid_in, 0)
            for _ in range(3 + int(rmw_reg) + deep):
                await ctx.tick()
            ctx.set(dut.start_reduction, 1)
            await ctx.tick()
            ctx.set(dut.start_reduction, 0)
            for c in range(batch * (rails_cnt + 16)):
                if ctx.get(dut.done):
                    y = ctx.get(dut.y)
                    out.append([(y >> (32 * b)) & 0xFFFFFFFF for b in range(batch)])
                    if flags is not None:
                        flags.append(ctx.get(dut.defer_overflow))
                    if cycles is not None:
                        cycles.append(c + 1)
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


@pytest.mark.parametrize("sram", [None, "model"])
@pytest.mark.parametrize("batch,clear", [(2, False), (3, True), (4, True)])
def test_bf16w_tile_batched_passes_equal_the_golden_model_per_token(batch, clear, sram):
    """B activation vectors per beat against one set of routes: every token's result is the
    single-token golden model's, and with read-and-clear the accumulators are cleared only
    once every token has been read (the next row starts from zero)."""
    rng = np.random.default_rng(100 + batch)
    rails_cnt, n_routes, n_in = 16, 24, 40
    rails = (
        rng.choice([-1, 1], rails_cnt)
        * rng.uniform(1, 2, rails_cnt)
        * 2.0 ** rng.integers(-20, 0, rails_cnt)
    ).astype(np.float32)
    rails_bf16 = f32_to_bf16_bits(rails)
    codebook = []
    for _ in range(n_routes):
        picked = rng.choice(rails_cnt, int(rng.integers(1, 4)), replace=False)
        codebook.append(_word([(int(r), int(rng.choice([-1, 1]))) for r in picked]))
    top = 2**31
    xs = rng.integers(-top + 1, top, (batch, n_in))
    xs[0, 0], xs[-1, 1] = top - 1, -top + 1
    rows = [rng.integers(0, n_routes, n_in) for _ in range(3)]
    base = rail_exp_base(rails_bf16)
    got = _run_batched(rails_bf16, codebook, xs, rows, batch, exp_base=base, clear=clear, sram=sram)
    for i, (route_ids, ys) in enumerate(zip(rows, got)):
        for b in range(batch):
            want = int(exact_tile_row(xs[b], route_ids, codebook, rails_bf16, lanes=3))
            assert ys[b] == want, f"row {i} token {b}: {hex(ys[b])} != golden {hex(want)}"


@pytest.mark.parametrize("sram", [None, "model"])
@pytest.mark.parametrize("batch,clear", [(1, False), (1, True), (2, True), (3, False)])
def test_bf16w_tile_registered_accumulator_writes_equal_the_golden_model(batch, clear, sram):
    """rmw_reg: each lane writes its accumulator a cycle after computing it, so a term's read
    misses the two writes before it and both are forwarded. Runs of one route, of two
    alternating routes and of routes sharing rails put the same rail in consecutive terms
    and one term apart: every token's result is the golden model's."""
    rng = np.random.default_rng(300 + 10 * batch + clear)
    rails_cnt, n_routes, n_in = 8, 12, 48
    rails = (
        rng.choice([-1, 1], rails_cnt)
        * rng.uniform(1, 2, rails_cnt)
        * 2.0 ** rng.integers(-20, 0, rails_cnt)
    ).astype(np.float32)
    rails_bf16 = f32_to_bf16_bits(rails)
    codebook = []
    for _ in range(n_routes):
        picked = rng.choice(rails_cnt, int(rng.integers(1, 4)), replace=False)
        codebook.append(_word([(int(r), int(rng.choice([-1, 1]))) for r in picked]))
    top = 2**31
    xs = rng.integers(-top + 1, top, (batch, n_in))
    same = np.full(n_in, 3)  # every term of a lane on the same rail, back to back
    alternating = np.tile([1, 5], n_in // 2)  # a rail one term apart
    rows = [same, alternating, rng.integers(0, n_routes, n_in)]
    base = rail_exp_base(rails_bf16)
    got = _run_batched(
        rails_bf16, codebook, xs, rows, batch, exp_base=base, clear=clear, rmw_reg=True, sram=sram
    )
    for i, (route_ids, ys) in enumerate(zip(rows, got)):
        for b in range(batch):
            want = int(exact_tile_row(xs[b], route_ids, codebook, rails_bf16, lanes=3))
            assert ys[b] == want, f"row {i} token {b}: {hex(ys[b])} != golden {hex(want)}"


@pytest.mark.parametrize(
    "rate,batch,kw",
    [
        (2, 1, {}),
        (4, 1, {"rmw_reg": True}),
        (8, 2, {}),
        (4, 3, {"sram": "model", "rmw_reg": True}),
        (4, 1, {"tile_kw": {"acc_lanes": 2, "defer_depth": 16}}),
        (2, 2, {"tile_kw": {"term_reg": True}}),
    ],
)
def test_stage_b_r_rails_a_cycle_equals_the_golden_model(rate, batch, kw):
    """stage_b_rate = R: the lanes' accumulators are R memories (rail r in memory r mod R)
    and Stage B reads, scales and sums R rails a cycle. Runs of one rail, rails one apart
    and R apart (the same memory back to back, then neighbours in different memories) and
    random routes: every token's result is the golden model's -- with read-and-clear, so a
    clear that missed a memory shows in the next row -- and the reduction is R times
    shorter, give or take a cycle of the summing stage."""
    rng = np.random.default_rng(500 + 10 * rate + batch)
    rails_cnt, n_routes, n_in = 32, 24, 48
    rails = (
        rng.choice([-1, 1], rails_cnt)
        * rng.uniform(1, 2, rails_cnt)
        * 2.0 ** rng.integers(-20, 0, rails_cnt)
    ).astype(np.float32)
    rails[5] = 0.0  # a zero rail in a group: never out of range
    rails_bf16 = f32_to_bf16_bits(rails)
    codebook = [_word([(3, 1)]), _word([(3, 1), (4, -1)]), _word([(1, -1), (1 + rate, 1)])]
    for _ in range(n_routes - len(codebook)):
        picked = rng.choice(rails_cnt, int(rng.integers(1, 4)), replace=False)
        codebook.append(_word([(int(r), int(rng.choice([-1, 1]))) for r in picked]))
    if (kw.get("tile_kw") or {}).get("acc_lanes") == 2:
        codebook.append(0)  # an empty entry: the bubble that empties the deferred FIFO
    top = 2**31
    xs = rng.integers(-top + 1, top, (batch, n_in))
    rows = [np.zeros(n_in, int), np.tile([1, 2], n_in // 2), rng.integers(0, n_routes, n_in)]
    if (kw.get("tile_kw") or {}).get("acc_lanes") == 2:  # bubbles after the three-term ones
        rows = [np.concatenate([r, np.full(8, len(codebook) - 1)]) for r in rows]
        xs = np.concatenate([xs, np.zeros((batch, 8), xs.dtype)], axis=1)
    base = rail_exp_base(rails_bf16)
    flags = [] if (kw.get("tile_kw") or {}).get("acc_lanes") == 2 else None
    ref, fast = [], []
    one_kw = dict(kw.get("tile_kw") or {})
    got1 = _run_batched(
        rails_bf16, codebook, xs, rows, batch, exp_base=base, clear=True, cycles=ref,
        **{**kw, "tile_kw": one_kw},
    )  # fmt: skip
    got = _run_batched(
        rails_bf16, codebook, xs, rows, batch, exp_base=base, clear=True, cycles=fast,
        flags=flags, **{**kw, "tile_kw": {**one_kw, "stage_b_rate": rate}},
    )  # fmt: skip
    assert got == got1
    for i, (route_ids, ys) in enumerate(zip(rows, got)):
        for b in range(batch):
            want = int(exact_tile_row(xs[b], route_ids, codebook, rails_bf16, lanes=3))
            assert ys[b] == want, f"row {i} token {b}: {hex(ys[b])} != golden {hex(want)}"
    if flags is not None:
        assert not any(flags)
    walk = batch * rails_cnt
    for c1, cr in zip(ref, fast):
        assert c1 - cr == walk - walk // rate - 1, (ref, fast)


@pytest.mark.parametrize("rate", [2, 4])
def test_stage_b_r_rails_a_cycle_flags_a_rail_out_of_range(rate):
    """A rail beyond Stage B's shift range is flagged wherever it sits in its group of R,
    and a pass without one is not."""
    ok = np.array([2.0**-3, 2.0**-7, 1.0, 0.5, 0.0, 0.25, 2.0, 4.0], dtype=np.float32)
    base = rail_exp_base(f32_to_bf16_bits(ok))
    codebook = [_word([(0, 1), (2, 1)])]
    xs, rows = np.ones((1, 4), int), [np.zeros(4, int)]
    for k in range(len(ok)):
        rails = ok.copy()
        rails[k] = 2.0**60  # 2^60 / 2^-7: beyond the 47 bits of shift
        errors = []
        _run_batched(f32_to_bf16_bits(rails), codebook, xs, rows, 1, exp_base=base,
                     tile_kw={"stage_b_rate": rate}, errors=errors)  # fmt: skip
        assert errors == [1], (k, errors)
    errors = []
    _run_batched(f32_to_bf16_bits(ok), codebook, xs, rows, 1, exp_base=base,
                 tile_kw={"stage_b_rate": rate}, errors=errors)  # fmt: skip
    assert errors == [0]


def test_the_sram_model_garbles_a_word_read_while_written():
    """The macro model is what makes the tests above mean something: the inferred memory
    returns a word's old value when it is read in the cycle it is written, the model an
    undefined one (the old value inverted) -- so a lane that relied on the old value would
    fail with the model, as Stage B's same-cycle read-and-clear did before its clear moved
    a cycle later."""
    from amaranth import Module, Signal
    from amaranth.sim import Simulator

    from hardware.rtl.bf16w_tile import _accumulator_memory

    got = {}
    for sram in (None, "model"):
        m = Module()
        rd, wr = _accumulator_memory(m, "mem", 16, 8, sram)
        out = Signal(16)
        m.d.comb += out.eq(rd.data)

        async def tb(ctx, rd=rd, wr=wr, out=out, sram=sram):
            ctx.set(wr.en, 1)
            ctx.set(wr.addr, 3)
            ctx.set(wr.data, 0x1234)
            await ctx.tick()
            ctx.set(wr.data, 0x5678)  # written while read
            ctx.set(rd.addr, 3)
            await ctx.tick()
            ctx.set(wr.en, 0)
            got[sram] = [ctx.get(out)]
            await ctx.tick()
            got[sram].append(ctx.get(out))  # read again: the written word

        sim = Simulator(m)
        sim.add_clock(1e-6)
        sim.add_testbench(tb)
        sim.run()
    assert got[None] == [0x1234, 0x5678]
    assert got["model"] == [0x1234 ^ 0xFFFF, 0x5678]


def _three_term_heavy(rng, rails_cnt, n_routes, empty=True):
    """A codebook where a third of the routes have three terms and a third one (so the
    deferred-term FIFO fills and drains), and one empty entry last (the bubble)."""
    codebook, terms = [], []
    for r in range(n_routes):
        n = (1, 2, 3)[r % 3]
        picked = rng.choice(rails_cnt, n, replace=False)
        codebook.append(
            _word([(int(q), int(rng.choice([-1, 1]))) for q in picked], tw=term_width(rails_cnt))
        )
        terms.append(n)
    if empty:
        codebook.append(0)
        terms.append(0)
    return codebook, np.array(terms, dtype=np.int8)


@pytest.mark.parametrize(
    "batch,term_reg,rmw_reg,sram,depth",
    [
        (1, False, False, None, 4),
        (1, True, False, None, 2),
        (2, False, True, "model", 4),
        (3, True, True, "model", 8),
    ],
)
def test_two_lane_tile_with_deferred_third_terms_equals_the_golden_model(
    batch, term_reg, rmw_reg, sram, depth
):
    """acc_lanes=2: a route's third term waits in the FIFO and a later weight's free lane
    adds it. With the driver's bubbles (railnet/runtime/defer_plan.py) placed for a FIFO
    of ``depth`` -- small, so rows overflow without them -- every token's result is the
    three-lane golden model's, and no pass flags an overflow."""
    from railnet.runtime.defer_plan import check_plan, insert_bubbles, plan_bubbles, route_terms

    rng = np.random.default_rng(700 + 10 * batch + depth)
    rails_cnt, n_routes, n_in = 32, 24, 48
    rails = (
        rng.choice([-1, 1], rails_cnt)
        * rng.uniform(1, 2, rails_cnt)
        * 2.0 ** rng.integers(-20, 0, rails_cnt)
    ).astype(np.float32)
    rails_bf16 = f32_to_bf16_bits(rails)
    codebook, n_terms = _three_term_heavy(rng, rails_cnt, n_routes)
    bubble = len(codebook) - 1
    top = 2**31
    xs = rng.integers(-top + 1, top, (batch, n_in))
    # a run of three-term weights (the FIFO fills), then mixed, then one-term weights
    rows = np.array(
        [
            np.concatenate([np.full(12, 2), rng.integers(0, n_routes, n_in - 12)]),
            rng.integers(0, n_routes, n_in),
            np.where(np.arange(n_in) % 2, 2, 5),
            # ends on a run of three-term weights: only the tail bubbles empty the FIFO
            np.concatenate([rng.integers(0, n_routes, n_in - 20), np.full(20, 2)]),
        ]
    )
    plan = plan_bubbles(route_terms(n_terms, rows), depth)
    assert len(plan) > 0  # the rows need bubbles at this depth
    assert check_plan(route_terms(n_terms, rows), depth, plan)["overflows"] == 0
    xs_b, rows_b = insert_bubbles(xs, rows, plan, bubble)
    base = rail_exp_base(rails_bf16)
    flags = []
    got = _run_batched(
        rails_bf16, codebook, xs_b, rows_b, batch, exp_base=base, clear=True, rmw_reg=rmw_reg,
        sram=sram, tile_kw={"acc_lanes": 2, "defer_depth": depth, "term_reg": term_reg},
        flags=flags,
    )  # fmt: skip
    assert flags == [0] * len(rows)
    for i, (route_ids, ys) in enumerate(zip(rows, got)):
        for b in range(batch):
            want = int(exact_tile_row(xs[b], route_ids, codebook, rails_bf16, lanes=3))
            assert ys[b] == want, f"row {i} token {b}: {hex(ys[b])} != golden {hex(want)}"


def test_two_lane_tile_flags_a_fifo_overflow():
    """Without bubbles, a run of three-term weights longer than the FIFO drops terms: the
    pass's defer_overflow is set (and the next, clean pass clears it)."""
    rng = np.random.default_rng(42)
    rails_cnt, n_routes, n_in = 32, 24, 16
    rails_bf16 = f32_to_bf16_bits(
        (rng.uniform(1, 2, rails_cnt) * 2.0 ** rng.integers(-10, 0, rails_cnt)).astype(np.float32)
    )
    codebook, _ = _three_term_heavy(rng, rails_cnt, n_routes)
    xs = rng.integers(-1000, 1000, (1, n_in))
    rows = np.array([np.full(n_in, 2), np.full(n_in, 1)])  # 3-term run; then 2-term weights
    flags = []
    _run_batched(
        rails_bf16, codebook, xs, rows, 1, exp_base=rail_exp_base(rails_bf16),
        tile_kw={"acc_lanes": 2, "defer_depth": 4}, flags=flags,
    )  # fmt: skip
    assert flags == [1, 0]


def test_two_lanes_need_three_term_routes_and_the_exact_stage_b():
    with pytest.raises(ValueError):
        RailNetBf16wTile(lanes=4, acc_lanes=2)
    with pytest.raises(ValueError):
        RailNetBf16wTile(lanes=3, acc_lanes=2, stage_b="float")
    with pytest.raises(ValueError):
        RailNetBf16wTile(lanes=3, acc_lanes=2, defer_depth=12)
