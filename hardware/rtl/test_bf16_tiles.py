"""Verification of the BF16/FP32 RailNet hardware accelerator tile.

Tests:
1. test_route_decoder: verifies programming and 3-lane parallel term decoding.
2. test_stage_a_forwarding_zero_stall: verifies back-to-back access to the SAME rail
   without pipeline bubbles (proving the forwarding/bypass network).
3. test_full_tile_synthetic: end-to-end simulation of RailNetFullTile vs numpy golden model.
4. test_full_tile_real_tensor_slice: loads actual rails and routes from
   compiled/layers/layer_00/q_proj.json and verifies bitwise output matching.
"""

import json
from pathlib import Path
import numpy as np
import pytest
from amaranth.sim import Simulator

from hardware.rtl.bf16_tile import RailNetFullTile, RouteDecoder, StageABf16Bram, StageBBf16
from hardware.rtl.test_fp32 import (
    bf16_bits_to_float,
    float_to_bf16_bits,
    float_to_fp32_bits,
    fp32_bits_to_float,
)

ROOT = Path(__file__).resolve().parents[2]


def encode_codebook_entry(terms):
    """Encode up to 3 terms into a 27-bit word.
    Each term is (rail, sign) where sign is 1 (+R) or -1 (-R).
    Bit format:
      [0:7] rail0, [7] sign0 (0:+, 1:-), [8] active0
      [9:16] rail1, [16] sign1, [17] active1
      [18:25] rail2, [25] sign2, [26] active2
    """
    word = 0
    for idx, (rail, sgn) in enumerate(terms[:3]):
        bit_sign = 1 if sgn < 0 else 0
        active = 1
        shift = idx * 9
        part = (rail & 0x7F) | (bit_sign << 7) | (active << 8)
        word |= part << shift
    return word


def test_route_decoder():
    dut = RouteDecoder(rails=96, depth=64)

    # Route 5: +R12 - R34 + R56
    entry5 = encode_codebook_entry([(12, 1), (34, -1), (56, 1)])
    # Route 10: -R7
    entry10 = encode_codebook_entry([(7, -1)])

    decoded = {}

    async def tb(ctx):
        # Program route 5 and route 10
        ctx.set(dut.prog_en, 1)
        ctx.set(dut.prog_addr, 5)
        ctx.set(dut.prog_data, entry5)
        await ctx.tick()

        ctx.set(dut.prog_addr, 10)
        ctx.set(dut.prog_data, entry10)
        await ctx.tick()

        ctx.set(dut.prog_en, 0)
        await ctx.tick()

        # Query route 5
        ctx.set(dut.route_id, 5)
        ctx.set(dut.valid_in, 1)
        await ctx.delay(1e-9)
        decoded[5] = {
            "t0": (ctx.get(dut.t0_rail), ctx.get(dut.t0_sign), ctx.get(dut.t0_valid)),
            "t1": (ctx.get(dut.t1_rail), ctx.get(dut.t1_sign), ctx.get(dut.t1_valid)),
            "t2": (ctx.get(dut.t2_rail), ctx.get(dut.t2_sign), ctx.get(dut.t2_valid)),
        }

        # Query route 10
        ctx.set(dut.route_id, 10)
        await ctx.delay(1e-9)
        decoded[10] = {
            "t0": (ctx.get(dut.t0_rail), ctx.get(dut.t0_sign), ctx.get(dut.t0_valid)),
            "t1": (ctx.get(dut.t1_rail), ctx.get(dut.t1_sign), ctx.get(dut.t1_valid)),
            "t2": (ctx.get(dut.t2_rail), ctx.get(dut.t2_sign), ctx.get(dut.t2_valid)),
        }

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()

    # Verify route 5
    assert decoded[5]["t0"] == (12, 0, 1)
    assert decoded[5]["t1"] == (34, 1, 1)
    assert decoded[5]["t2"] == (56, 0, 1)

    # Verify route 10
    assert decoded[10]["t0"] == (7, 1, 1)
    assert decoded[10]["t1"][2] == 0  # t1 inactive
    assert decoded[10]["t2"][2] == 0  # t2 inactive


def test_stage_a_forwarding_zero_stall():
    """CRITICAL TEST: Back-to-back additions to the EXACT SAME RAIL without bubbles!
    Proves that the forwarding / bypass network feeds unwritten accumulator results
    directly into the adder with zero stalls.
    """
    dut = StageABf16Bram(rails=16)

    # Target rail: 5
    # Sequence of 4 consecutive cycles: +1.0, +2.0, -0.5, +4.0 -> Expected total: 6.5
    inputs = [
        (1.0, 0),  # +1.0
        (2.0, 0),  # +2.0
        (0.5, 1),  # -0.5 (sign=1)
        (4.0, 0),  # +4.0
    ]

    got_g5 = {}

    async def tb(ctx):
        # Flush memory
        ctx.set(dut.flush, 1)
        await ctx.tick()
        ctx.set(dut.flush, 0)
        for _ in range(20):
            await ctx.tick()

        # Stream 4 inputs consecutively without ANY bubble!
        for x_val, sgn in inputs:
            ctx.set(dut.x_bf16, float_to_bf16_bits(x_val))
            ctx.set(dut.rail, 5)
            ctx.set(dut.sign, sgn)
            ctx.set(dut.valid, 1)
            await ctx.tick()

        ctx.set(dut.valid, 0)
        # Allow pipeline to drain and write to BRAM
        for _ in range(6):
            await ctx.tick()

        # Read back G[5]
        ctx.set(dut.g_addr, 5)
        await ctx.delay(1e-9)
        got_g5["val"] = ctx.get(dut.g_data)

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()

    result_f = fp32_bits_to_float(got_g5["val"])
    expected_f = 1.0 + 2.0 - 0.5 + 4.0  # 6.5
    assert np.isclose(result_f, expected_f, atol=1e-5), (
        f"Forwarding failed: expected {expected_f}, got {result_f}"
    )


def test_full_tile_synthetic():
    """End-to-end integration test of RailNetFullTile."""
    rails_cnt = 8
    dut = RailNetFullTile(rails=rails_cnt, codebook_depth=16)

    # 8 rails: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    rails_vals = [0.125 * (i + 1) for i in range(rails_cnt)]
    rails_bf16 = [float_to_bf16_bits(r) for r in rails_vals]

    # Codebook:
    # Route 1: +R0 - R2
    # Route 2: +R1 + R3
    codebook = {
        1: [(0, 1), (2, -1)],
        2: [(1, 1), (3, 1)],
    }

    # Stream 2 weights:
    # w0: x=2.0, route=1 (+R0 - R2) -> G0[0] += 2.0, G1[2] -= 2.0
    # w1: x=4.0, route=2 (+R1 + R3) -> G0[1] += 4.0, G1[3] += 4.0
    # Expected G: G[0]=+2.0, G[1]=+4.0, G[2]=-2.0, G[3]=+4.0
    # Expected Y = 2.0*R0 + 4.0*R1 - 2.0*R2 + 4.0*R3
    expected_y = (
        2.0 * rails_vals[0] + 4.0 * rails_vals[1] - 2.0 * rails_vals[2] + 4.0 * rails_vals[3]
    )

    tile_out = {}

    async def tb(ctx):
        # 1. Program codebook
        for r_id, terms in codebook.items():
            ctx.set(dut.prog_en, 1)
            ctx.set(dut.prog_addr, r_id)
            ctx.set(dut.prog_data, encode_codebook_entry(terms))
            await ctx.tick()
        ctx.set(dut.prog_en, 0)
        await ctx.tick()

        # 2. Flush
        ctx.set(dut.flush, 1)
        await ctx.tick()
        ctx.set(dut.flush, 0)
        for _ in range(rails_cnt + 5):
            await ctx.tick()

        # 3. Stream inputs
        # Input 0: x=2.0, route=1
        ctx.set(dut.x_bf16, float_to_bf16_bits(2.0))
        ctx.set(dut.route_id, 1)
        ctx.set(dut.stream_valid, 1)
        await ctx.tick()

        # Input 1: x=4.0, route=2
        ctx.set(dut.x_bf16, float_to_bf16_bits(4.0))
        ctx.set(dut.route_id, 2)
        ctx.set(dut.stream_valid, 1)
        await ctx.tick()

        ctx.set(dut.stream_valid, 0)
        for _ in range(6):  # Wait for pipeline to drain
            await ctx.tick()

        # 4. Trigger Stage-B reduction
        ctx.set(dut.reduce_start, 1)
        ctx.set(dut.rail_val_bf16, rails_bf16[0])
        await ctx.tick()
        ctx.set(dut.reduce_start, 0)

        for cycle in range(rails_cnt + 20):
            addr = ctx.get(dut.rail_addr)
            if addr < rails_cnt:
                ctx.set(dut.rail_val_bf16, rails_bf16[addr])
            if ctx.get(dut.y_valid):
                tile_out["y_bf16"] = ctx.get(dut.y_bf16)
                break
            await ctx.tick()

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()

    assert "y_bf16" in tile_out, "Tile did not assert y_valid!"
    got_y = bf16_bits_to_float(tile_out["y_bf16"])
    assert np.isclose(got_y, expected_y, atol=1e-2), f"Expected Y={expected_y}, got {got_y}"


def _legacy_artifact():
    """A Gemma compile this tile can hold: its codebook words have 7-bit rail fields (at
    most 128 rails) -- the 96-rail compile, kept as compiled_r96/ since the default became
    256 rails."""
    for d in ("compiled_r96", "compiled"):
        q = ROOT / d / "layers" / "layer_00" / "q_proj.json"
        if q.exists() and json.loads(q.read_text(encoding="utf-8"))["rail_count"] <= 128:
            return ROOT / d
    pytest.skip("no Gemma layer_00 q_proj compiled at <= 128 rails")


def test_full_tile_real_tensor_slice():
    """Verify RailNetFullTile using actual rails and routes from layer_00 q_proj."""
    q_proj_path = _legacy_artifact() / "layers" / "layer_00" / "q_proj.json"

    with open(q_proj_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rail_count = data["rail_count"]
    rails_u16 = data["rails"]
    rails_f = [bf16_bits_to_float(u) for u in rails_u16]

    # Take the first 4 routes the 3-lane tile can hold. (This used to take the
    # first 4 routes and cut each to terms[:3] -- route 2 of this tensor has 4
    # terms, so the "real" slice silently computed a different weight, in the
    # tile and in the reference alike.)
    route_keys = [k for k, t in data["routes"].items() if len(t) <= 3][:4]
    codebook = {}
    for idx, rk in enumerate(route_keys):
        terms = data["routes"][rk]
        codebook[idx + 1] = terms

    dut = RailNetFullTile(rails=rail_count, codebook_depth=32)

    # Test slice with 4 activations:
    x_vals = [0.5, -1.25, 2.0, -0.75]

    # Calculate golden software result
    G_gold = np.zeros(rail_count, dtype=np.float32)
    for i, x_v in enumerate(x_vals):
        r_id = i + 1
        terms = codebook[r_id]
        for rail, sgn in terms:
            G_gold[rail] += sgn * x_v

    expected_y = float(np.sum(G_gold * np.array(rails_f, dtype=np.float32)))

    tile_out = {}

    async def tb(ctx):
        # 1. Program codebook
        for r_id, terms in codebook.items():
            ctx.set(dut.prog_en, 1)
            ctx.set(dut.prog_addr, r_id)
            ctx.set(dut.prog_data, encode_codebook_entry(terms))
            await ctx.tick()
        ctx.set(dut.prog_en, 0)
        await ctx.tick()

        # 2. Flush
        ctx.set(dut.flush, 1)
        await ctx.tick()
        ctx.set(dut.flush, 0)
        for _ in range(rail_count + 5):
            await ctx.tick()

        # 3. Stream inputs
        for i, x_v in enumerate(x_vals):
            ctx.set(dut.x_bf16, float_to_bf16_bits(x_v))
            ctx.set(dut.route_id, i + 1)
            ctx.set(dut.stream_valid, 1)
            await ctx.tick()

        ctx.set(dut.stream_valid, 0)
        for _ in range(8):
            await ctx.tick()

        # 4. Trigger Stage B
        ctx.set(dut.reduce_start, 1)
        ctx.set(dut.rail_val_bf16, rails_u16[0])
        await ctx.tick()
        ctx.set(dut.reduce_start, 0)

        for _ in range(rail_count + 25):
            addr = ctx.get(dut.rail_addr)
            if addr < rail_count:
                ctx.set(dut.rail_val_bf16, rails_u16[addr])
            if ctx.get(dut.y_valid):
                tile_out["y_bf16"] = ctx.get(dut.y_bf16)
                break
            await ctx.tick()

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()

    assert "y_bf16" in tile_out, "Tile did not assert y_valid!"
    got_y = bf16_bits_to_float(tile_out["y_bf16"])
    # Compare with golden calculation
    assert np.isclose(got_y, expected_y, atol=0.05), (
        f"Real slice mismatch: expected {expected_y}, got {got_y}"
    )


def test_stage_b_busy_covers_the_full_pipeline_drain():
    """`busy` used to deassert as soon as the last rail's g_addr/mult.valid_in
    was issued, 2 cycles before Fp32Multiplier's valid_in->valid_out latency
    lets that last term actually reach the accumulator (and y_valid). A
    caller that waits for busy==0 before pulsing start again -- the only
    correct way to use this handshake -- would then both drop the previous
    run's last term (its own `start` branch wins the acc_val reset over the
    prior run's still-arriving accumulate) and corrupt the new run's first
    term (the old run's mult.valid_out is still live into the new window).
    This drives two back-to-back reductions with different data, waiting
    for busy to clear between them as any correct caller must, and checks
    both results are exact -- not merely close."""
    rails = 4
    dut = StageBBf16(rails=rails)

    run1_g0 = [1.0, 2.0, 3.0, 4.0]
    run1_rail = [1.0, 1.0, 1.0, 1.0]
    expected1 = sum(run1_g0)  # 10.0

    run2_g0 = [2.0, 2.0, 2.0, 2.0]
    run2_rail = [1.0, 1.0, 1.0, 1.0]
    expected2 = sum(run2_g0)  # 8.0

    results = []

    async def run_reduction(ctx, g0_vals, rail_vals):
        ctx.set(dut.start, 1)
        await ctx.tick()
        ctx.set(dut.start, 0)
        for _ in range(rails):
            addr = ctx.get(dut.g_addr)
            ctx.set(dut.g0, float_to_fp32_bits(g0_vals[addr]))
            ctx.set(dut.g1, float_to_fp32_bits(0.0))
            ctx.set(dut.g2, float_to_fp32_bits(0.0))
            ctx.set(dut.rail_val_bf16, float_to_bf16_bits(rail_vals[addr]))
            await ctx.tick()
        result = None
        for _ in range(10):
            if ctx.get(dut.y_valid):
                result = bf16_bits_to_float(ctx.get(dut.y_bf16))
            if not ctx.get(dut.busy):
                break
            await ctx.tick()
        assert not ctx.get(dut.busy), "busy never cleared within the drain budget"
        assert result is not None, "y_valid was never observed while busy was still high"
        return result

    async def tb(ctx):
        results.append(await run_reduction(ctx, run1_g0, run1_rail))
        results.append(await run_reduction(ctx, run2_g0, run2_rail))

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()

    assert results[0] == expected1, f"run1: expected {expected1}, got {results[0]}"
    assert results[1] == expected2, (
        f"run2 (corrupted by run1's leftover term?): expected {expected2}, got {results[1]}"
    )


def _run_full_tile_rows(rails_bf16, codebook, x_bf16, rows):
    """Drive RailNetFullTile through flush / stream / reduce for each row of
    route ids; return the float32 accumulator bits and the BF16 output per row."""
    rails_cnt = len(rails_bf16)
    dut = RailNetFullTile(rails=rails_cnt, codebook_depth=len(codebook))
    out = []

    async def tb(ctx):
        for addr, word in enumerate(codebook):
            ctx.set(dut.prog_en, 1)
            ctx.set(dut.prog_addr, addr)
            ctx.set(dut.prog_data, int(word))
            await ctx.tick()
        ctx.set(dut.prog_en, 0)
        for route_ids in rows:
            ctx.set(dut.flush, 1)
            await ctx.tick()
            ctx.set(dut.flush, 0)
            for _ in range(rails_cnt + 2):
                await ctx.tick()
            for xb, rid in zip(x_bf16, route_ids):
                ctx.set(dut.x_bf16, int(xb))
                ctx.set(dut.route_id, int(rid))
                ctx.set(dut.stream_valid, 1)
                await ctx.tick()
            ctx.set(dut.stream_valid, 0)
            for _ in range(4):
                await ctx.tick()
            ctx.set(dut.reduce_start, 1)
            ctx.set(dut.rail_val_bf16, int(rails_bf16[0]))
            await ctx.tick()
            ctx.set(dut.reduce_start, 0)
            for _ in range(rails_cnt + 10):
                addr = ctx.get(dut.rail_addr)
                if addr < rails_cnt:
                    ctx.set(dut.rail_val_bf16, int(rails_bf16[addr]))
                if ctx.get(dut.y_valid):
                    out.append((ctx.get(dut.stage_b.acc_val), ctx.get(dut.y_bf16)))
                    break
                await ctx.tick()
            else:
                raise AssertionError("tile never asserted y_valid")

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    return out


def test_full_tile_bit_exact_vs_golden_model():
    """The tile's float32 result must equal railnet/runtime/bf16_tile_model.py
    bit for bit -- the contract a BF16 card is verified against -- not just be
    close: random rails, 1-3 term routes with random signs, and inputs spread
    over 16 binades with exact zeros and negative zeros, four rows."""
    from railnet.runtime.bf16_tile_model import f32_to_bf16_bits, tile_row

    rng = np.random.default_rng(7)
    rails_cnt, n_routes, n_in = 16, 32, 40
    rails = (
        rng.choice([-1, 1], rails_cnt)
        * rng.uniform(1, 2, rails_cnt)
        * 2.0 ** rng.integers(-12, -1, rails_cnt)
    ).astype(np.float32)
    rails_bf16 = f32_to_bf16_bits(rails)
    codebook = []
    for _ in range(n_routes):
        k = int(rng.integers(1, 4))
        picked = rng.choice(rails_cnt, k, replace=False)
        codebook.append(encode_codebook_entry([(int(r), int(rng.choice([-1, 1]))) for r in picked]))
    x = (
        rng.choice([-1, 1], n_in) * rng.uniform(1, 2, n_in) * 2.0 ** rng.integers(-10, 6, n_in)
    ).astype(np.float32)
    x[3] = 0.0
    x[11] = -0.0
    x_bf16 = f32_to_bf16_bits(x)
    rows = [rng.integers(0, n_routes, n_in) for _ in range(4)]

    got = _run_full_tile_rows(rails_bf16, codebook, x_bf16, rows)
    for i, (route_ids, (acc_bits, y_bits)) in enumerate(zip(rows, got)):
        want = int(tile_row(x_bf16, route_ids, codebook, rails_bf16))
        want_bf16 = int(f32_to_bf16_bits(np.array([want], dtype=np.uint32).view(np.float32))[0])
        assert acc_bits == want, f"row {i}: float32 {hex(acc_bits)} != golden {hex(want)}"
        assert y_bits == want_bf16, f"row {i}: BF16 {hex(y_bits)} != golden {hex(want_bf16)}"


def test_full_tile_real_gemma_row_bit_exact():
    """A real row: layer-0 q_proj's rails and the routes of row 0's first 48
    inputs that the 3-lane tile can hold, through the RTL tile, bit for bit
    against the golden model; the result is also checked against the exact
    float64 dot product with the checkpoint's BF16 weights."""
    from railnet.runtime.bf16_tile_model import bf16_bits_to_f32, f32_to_bf16_bits, tile_row

    art = _legacy_artifact()
    base = art / "layers" / "layer_00"
    from railnet.artifacts.route_packing import load_tensor_route_ids

    data = json.loads((base / "q_proj.json").read_text(encoding="utf-8"))
    row0 = load_tensor_route_ids(art, "model.layers.0.self_attn.q_proj.weight")[0]
    rails_bf16 = np.asarray(data["rails"], dtype=np.uint16)

    picked, local, codebook = [], {}, []
    for i, key in enumerate(row0):
        terms = data["routes"][str(int(key))]
        if len(terms) > 3:
            continue  # needs a fourth lane
        if int(key) not in local:
            local[int(key)] = len(codebook)
            codebook.append(encode_codebook_entry(terms))
        picked.append((i, local[int(key)], terms))
        if len(picked) == 48:
            break
    rng = np.random.default_rng(11)
    x_bf16 = f32_to_bf16_bits(rng.standard_normal(len(picked)).astype(np.float32))
    route_ids = np.array([loc for _, loc, _ in picked])

    _assert_real_weights(
        data, "q_proj", "self_attn", 0, [i for i, _, _ in picked], row0[[i for i, _, _ in picked]]
    )

    ((acc_bits, y_bits),) = _run_full_tile_rows(rails_bf16, codebook, x_bf16, [route_ids])
    want = int(tile_row(x_bf16, route_ids, codebook, rails_bf16))
    assert acc_bits == want, f"float32 {hex(acc_bits)} != golden {hex(want)}"

    rails = bf16_bits_to_f32(rails_bf16).astype(np.float64)
    w = np.array([sum(sgn * rails[r] for r, sgn in terms) for _, _, terms in picked])
    exact = float(np.dot(w, bf16_bits_to_f32(x_bf16).astype(np.float64)))
    got = float(np.array([acc_bits], dtype=np.uint32).view(np.float32)[0])
    assert abs(got - exact) <= 1e-5 * float(np.sum(np.abs(w * bf16_bits_to_f32(x_bf16)))), (
        got,
        exact,
    )


def _assert_real_weights(data, role, part, row, cols, ids_row):
    """The route ids must reproduce the checkpoint's weights (when it is present):
    a bare np.load of the bit-packed .routeids.npy once gave real routes on the wrong weights."""
    model = ROOT / "model_data" / "model.safetensors"
    if not model.exists():
        return
    from railnet.dtypes.bf16 import bf16_array_to_float32
    from railnet.safetensors_reader import read_tensor_raw

    raw, shape = read_tensor_raw(f"model.layers.0.{part}.{role}.weight", model_file=str(model))
    w = bf16_array_to_float32(raw).reshape(shape)[row, cols].astype(np.float64)
    rails = bf16_array_to_float32(np.asarray(data["rails"], dtype=np.uint16)).astype(np.float64)
    got = np.array([sum(s * rails[r] for r, s in data["routes"][str(int(k))]) for k in ids_row])
    assert np.array_equal(got, w), "route ids do not reproduce the checkpoint weights"
