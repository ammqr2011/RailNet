"""hardware/rtl/layer_unit.py: the attention scores of the card's layer unit are the host's
(railnet/hostmath.py attn_scores_reference), bit for bit."""

import numpy as np
import pytest
from amaranth.sim import Simulator

from hardware.rtl.layer_unit import INTERLEAVE, LANES, AttnDot8
from railnet.hostmath import attn_scores_reference


def _scores(q, keys):
    """Every key's dot with q through AttnDot8: keys in groups of INTERLEAVE, a chunk of
    each in turn (a short last group padded with zero keys, their scores dropped)."""
    d = q.size
    assert d % LANES == 0
    chunks = d // LANES
    n = len(keys)
    pad = -n % INTERLEAVE
    ks = np.concatenate([keys, np.zeros((pad, d))]) if pad else keys
    dut = AttnDot8()
    out = []

    def word(v):
        return sum(
            int(b) << (64 * j)
            for j, b in enumerate(np.asarray(v, dtype=np.float64).view(np.uint64))
        )

    async def tb(ctx):
        for g in range(0, len(ks), INTERLEAVE):
            for i in range(chunks):
                for key in ks[g : g + INTERLEAVE]:
                    ctx.set(dut.q, word(q[i * LANES : (i + 1) * LANES]))
                    ctx.set(dut.k, word(key[i * LANES : (i + 1) * LANES]))
                    ctx.set(dut.first, int(i == 0))
                    ctx.set(dut.last, int(i == chunks - 1))
                    ctx.set(dut.valid_in, 1)
                    await ctx.tick()
                    if ctx.get(dut.valid_out):
                        out.append(ctx.get(dut.y))
        ctx.set(dut.valid_in, 0)
        for _ in range(40):
            await ctx.tick()
            if ctx.get(dut.valid_out):
                out.append(ctx.get(dut.y))

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    return np.array(out[:n], dtype=np.uint64)


@pytest.mark.parametrize("d,n_keys,seed", [(256, 6, 1), (64, 7, 2), (8, 3, 3)])
def test_attention_scores_are_the_hosts_bits(d, n_keys, seed):
    rng = np.random.default_rng(seed)
    q = rng.standard_normal(d) * 2.0 ** rng.integers(-8, 8, d)
    keys = rng.standard_normal((n_keys, d)) * 2.0 ** rng.integers(-8, 8, (n_keys, d))
    keys[0, : d // 2] = -q[: d // 2]  # cancellation inside the lanes
    want = attn_scores_reference(q[None, None, :], keys[None]).reshape(-1)
    got = _scores(q, keys)
    np.testing.assert_array_equal(got, want.view(np.uint64))


def _stream(dut, words, latency):
    out = []

    async def tb(ctx):
        for w in words:
            ctx.set(dut.a, int(w))
            if hasattr(dut, "valid_in"):
                ctx.set(dut.valid_in, 1)
            await ctx.tick()
            if hasattr(dut, "valid_out") and ctx.get(dut.valid_out):
                out.append(ctx.get(dut.y))
            elif not hasattr(dut, "valid_out"):
                out.append(ctx.get(dut.y))
        if hasattr(dut, "valid_in"):
            ctx.set(dut.valid_in, 0)
        for _ in range(latency + 2):
            await ctx.tick()
            if hasattr(dut, "valid_out") and ctx.get(dut.valid_out):
                out.append(ctx.get(dut.y))
            elif not hasattr(dut, "valid_out"):
                out.append(ctx.get(dut.y))

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    return out


def test_rint_is_numpys():
    from hardware.rtl.layer_unit import Fp64Rint

    rng = np.random.default_rng(5)
    x = np.concatenate(
        [
            rng.standard_normal(300) * 2.0 ** rng.integers(-3, 60, 300),
            np.arange(-6, 6) + 0.5,  # ties
            [0.0, -0.0, 0.5, -0.5, 0.49999999999999994, 1.5, 2.5, -2.5, 2.0**52 + 1,
             4.5e15 + 0.5, np.inf, -np.inf, 2.0**-1074, -(2.0**-1074), 1e300],
        ]
    )  # fmt: skip
    got = _stream(Fp64Rint(), x.view(np.uint64), 1)[: len(x)]
    np.testing.assert_array_equal(np.array(got, dtype=np.uint64), np.rint(x).view(np.uint64))


def test_exp_is_the_hosts():
    from hardware.rtl.layer_unit import Fp64Exp
    from railnet.hostmath import _EXP_HI, _EXP_LO, exp_reference

    rng = np.random.default_rng(6)
    x = np.concatenate(
        [
            rng.uniform(-30, 0, 200),  # softmax's range
            rng.uniform(-745, 710, 100),
            rng.standard_normal(100) * 1e-3,
            [0.0, -0.0, 1.0, -1.0, _EXP_HI, _EXP_LO, np.nextafter(_EXP_HI, 0), 709.9,
             -708.4, -720.0, -744.0, 800.0, -800.0, np.inf, -np.inf, np.nan],
        ]
    )  # fmt: skip
    got = np.array(_stream(Fp64Exp(), x.view(np.uint64), Fp64Exp.LATENCY), dtype=np.uint64)
    assert len(got) == len(x)
    want = exp_reference(x).view(np.uint64)
    bad = np.flatnonzero(got != want)
    assert not bad.size, [(x[i], hex(got[i]), hex(want[i])) for i in bad[:5]]


def test_softmax_is_the_hosts():
    """Rows of 1 to 256 values -- attention scores of every scale, masked keys (-inf) in the
    middle and at the end -- through the Softmax unit: hostmath.softmax_reference's bits."""
    from hardware.rtl.layer_unit import Softmax
    from railnet.hostmath import softmax_reference

    rng = np.random.default_rng(8)
    rows = [rng.standard_normal(n) * s for n, s in ((1, 1.0), (5, 3.0), (8, 10.0), (37, 0.1))]
    r = rng.standard_normal(256) * 8.0
    r[200:] = -np.inf  # a causal mask at the row's end
    r[17] = -np.inf
    rows.append(r)
    dut = Softmax(n_max=256)
    out = []

    async def tb(ctx):
        for row in rows:
            while not ctx.get(dut.ready):
                await ctx.tick()
            for j, v in enumerate(np.asarray(row, dtype=np.float64).view(np.uint64)):
                ctx.set(dut.x, int(v))
                ctx.set(dut.valid_in, 1)
                ctx.set(dut.last, int(j == len(row) - 1))
                await ctx.tick()
            ctx.set(dut.valid_in, 0)
            got = []
            while True:
                await ctx.tick()
                if ctx.get(dut.valid_out):
                    got.append(ctx.get(dut.y))
                    if ctx.get(dut.last_out):
                        break
            out.append(got)

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    for row, got in zip(rows, out):
        want = softmax_reference(row[None, :])[0].view(np.uint64)
        np.testing.assert_array_equal(np.array(got, dtype=np.uint64), want)


@pytest.mark.parametrize("n", [256, 1152])
def test_rms_norm_is_the_hosts(n):
    """Gemma3's two norm widths (a head: 256 = two leaves of 128; the hidden state: 1,152 =
    16 leaves of 72) through RmsNorm: railnet/transformer.py rms_norm's bits, numpy's
    pairwise sum of squares included."""
    from hardware.rtl.layer_unit import RmsNorm, pairwise_leaves

    assert pairwise_leaves(n) == {256: 128, 1152: 72}[n]
    rng = np.random.default_rng(n)
    rows = [rng.standard_normal(n) * 2.0 ** rng.integers(-6, 6, n) for _ in range(2)]
    w = rng.standard_normal(n) * 0.1
    scale = 1.0 + w  # Gemma's (1 + w), as rms_norm computes it
    eps = 1e-6
    dut = RmsNorm(n=n, eps=eps)
    out = []

    async def tb(ctx):
        for i, v in enumerate(scale.view(np.uint64)):
            ctx.set(dut.w_en, 1)
            ctx.set(dut.w_addr, i)
            ctx.set(dut.w_data, int(v))
            await ctx.tick()
        ctx.set(dut.w_en, 0)
        for row in rows:
            while not ctx.get(dut.ready):
                await ctx.tick()
            for j, v in enumerate(row.view(np.uint64)):
                ctx.set(dut.x, int(v))
                ctx.set(dut.valid_in, 1)
                ctx.set(dut.last, int(j == n - 1))
                await ctx.tick()
            ctx.set(dut.valid_in, 0)
            got = []
            for _ in range(20 * n):
                await ctx.tick()
                if ctx.get(dut.valid_out):
                    got.append(ctx.get(dut.y))
                    if ctx.get(dut.last_out):
                        break
            out.append(got)

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    for row, got in zip(rows, out):
        var = np.add.reduce((row * row)[None, :], axis=-1, keepdims=True) / n
        want = (row * (1.0 / np.sqrt(var + eps)) * scale)[0]
        np.testing.assert_array_equal(np.array(got, dtype=np.uint64), want.view(np.uint64))
