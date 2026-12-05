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


@pytest.mark.parametrize("n,gaps", [(256, False), (1152, False), (8, False), (24, True),
                                    (1152, True)])  # fmt: skip
def test_rms_norm_is_the_hosts(n, gaps):
    """Gemma3's two norm widths (a head: 256 = two leaves of 128; the hidden state: 1,152 =
    16 leaves of 72) through RmsNorm: railnet/transformer.py rms_norm's bits, numpy's
    pairwise sum of squares included; also one leaf of 8 (every value starts its lane) and
    of 24, and rows that arrive with gaps. A row takes about n cycles in, n out and a few
    hundred between (the sum accumulates as it arrives)."""
    from hardware.rtl.layer_unit import RmsNorm, pairwise_leaves

    assert pairwise_leaves(n) == {8: 8, 24: 24, 256: 128, 1152: 72}[n]
    rng = np.random.default_rng(n + gaps)
    rows = [rng.standard_normal(n) * 2.0 ** rng.integers(-6, 6, n) for _ in range(2)]
    w = rng.standard_normal(n) * 0.1
    scale = 1.0 + w  # Gemma's (1 + w), as rms_norm computes it
    eps = 1e-6
    dut = RmsNorm(n=n, eps=eps)
    out, cycles = [], []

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
            c = 0
            for j, v in enumerate(row.view(np.uint64)):
                if gaps and j % 5 == 3:  # a cycle without a value
                    ctx.set(dut.valid_in, 0)
                    await ctx.tick()
                    c += 1
                ctx.set(dut.x, int(v))
                ctx.set(dut.valid_in, 1)
                ctx.set(dut.last, int(j == n - 1))
                await ctx.tick()
                c += 1
            ctx.set(dut.valid_in, 0)
            got = []
            for _ in range(20 * n + 400):
                await ctx.tick()
                c += 1
                if ctx.get(dut.valid_out):
                    got.append(ctx.get(dut.y))
                    if ctx.get(dut.last_out):
                        break
            out.append(got)
            cycles.append(c)

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    for row, got in zip(rows, out):
        var = np.add.reduce((row * row)[None, :], axis=-1, keepdims=True) / n
        want = (row * (1.0 / np.sqrt(var + eps)) * scale)[0]
        np.testing.assert_array_equal(np.array(got, dtype=np.uint64), want.view(np.uint64))
    if not gaps:  # in, the leaves' tree and the scalars, out (it was ~3.7 n at 1,152)
        assert max(cycles) < 2 * n + 300, cycles


@pytest.mark.parametrize("n", [8, 24, 256, 1152])
def test_rms_norm8_is_the_hosts(n):
    """RmsNorm8, eight values a cycle, reading its row and scale itself as a banked memory's
    chunks: rms_norm's bits at Gemma3's widths (two leaves of 128; 16 leaves of 72, read
    three leaves at a time) and one leaf of 8 and of 24; a row in about n / 4 + 130 cycles."""
    from hardware.rtl.layer_unit import LANES, RmsNorm8

    from hardware.rtl.layer_unit import pairwise_leaves

    rng = np.random.default_rng(100 + n)

    def other_orders(x):
        """The sum of squares paired otherwise in the lanes' tree, and summed in order."""
        sq, leaf = x * x, pairwise_leaves(n)
        leaves = []
        for b in range(n // leaf):
            ln = [0.0] * LANES
            for e in range(leaf):
                ln[e % LANES] += sq[b * leaf + e]
            leaves.append(((ln[0] + ln[2]) + (ln[1] + ln[3])) + ((ln[4] + ln[6]) + (ln[5] + ln[7])))
        while len(leaves) > 1:
            leaves = [leaves[2 * i] + leaves[2 * i + 1] for i in range(len(leaves) // 2)]
        return leaves[0], float(np.cumsum(sq)[-1])

    scale = 1.0 + rng.standard_normal(n) * 0.1
    eps = 1e-6

    def normed(x, total):
        return (x * (1.0 / np.sqrt(total / n + eps))) * scale

    def telling(x):  # a row whose normed bits differ were its squares summed in those orders
        want = normed(x, np.add.reduce(x * x))
        return all((normed(x, o) != want).any() for o in other_orders(x))

    # mixed scales, and a row of one size picked so the order of the adds shows in its bits
    sensitive = next(x for x in (rng.uniform(1, 2, n) for _ in range(2000)) if telling(x))
    rows = [rng.standard_normal(n) * 2.0 ** rng.integers(-6, 6, n), sensitive]
    dut = RmsNorm8(n=n, eps=eps)
    out, cycles = [], []

    def chunk(vec, k):
        k = min(int(k), n // LANES - 1)
        bits = np.asarray(vec, np.float64)[k * LANES : (k + 1) * LANES].view(np.uint64)
        return sum(int(b) << (64 * j) for j, b in enumerate(bits))

    async def tb(ctx):
        for row in rows:
            while ctx.get(dut.busy):  # the last row's done: idle from the next cycle
                await ctx.tick()
            ctx.set(dut.start, 1)
            await ctx.tick()
            ctx.set(dut.start, 0)
            got, c = {}, 0
            while True:
                xa, wa = ctx.get(dut.x_addr), ctx.get(dut.w_addr)
                await ctx.tick()
                c += 1
                ctx.set(dut.x_data, chunk(row, xa))  # a synchronous read: next cycle
                ctx.set(dut.w_data, chunk(scale, wa))
                if ctx.get(dut.y_valid):
                    got[ctx.get(dut.y_chunk)] = ctx.get(dut.y)
                if ctx.get(dut.done):
                    break
                assert c < 20 * n + 2000
            out.append(got)
            cycles.append(c)

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    for row, got in zip(rows, out):
        var = np.add.reduce((row * row)[None, :], axis=-1, keepdims=True) / n
        want = (row * (1.0 / np.sqrt(var + eps)) * scale)[0].view(np.uint64)
        words = [
            (got[k] >> (64 * j)) & (2**64 - 1) for k in range(n // LANES) for j in range(LANES)
        ]
        np.testing.assert_array_equal(np.array(words, dtype=np.uint64), want)
    assert max(cycles) < n // 4 + 200, cycles  # RmsNorm: ~2 n + 140


def test_gelu_tanh_is_the_hosts():
    """GELU (tanh form) times the up projection: hostmath.gelu_tanh_reference's bits over
    the MLP's range, tiny values, both signs, and past tanh's saturation at 22."""
    from hardware.rtl.layer_unit import GeluTanh
    from railnet.hostmath import gelu_tanh_reference

    rng = np.random.default_rng(9)
    x = np.concatenate(
        [
            rng.standard_normal(200) * 3.0,
            rng.standard_normal(40) * 1e-6,
            rng.uniform(-60, 60, 40),
            [0.0, -0.0, 1.0, -1.0, 5.0, -5.0, 30.0, -30.0, 1e-300, 7.9, -7.9],
        ]
    )
    mul = np.concatenate([rng.standard_normal(len(x) - 10) * 2.0, np.ones(10)])
    want = gelu_tanh_reference(x, mul).view(np.uint64)
    dut = GeluTanh()
    out = []

    async def tb(ctx):
        for xv, mv in zip(x.view(np.uint64), mul.view(np.uint64)):
            ctx.set(dut.x, int(xv))
            ctx.set(dut.mul, int(mv))
            ctx.set(dut.valid_in, 1)
            await ctx.tick()
            if ctx.get(dut.valid_out):
                out.append(ctx.get(dut.y))
        ctx.set(dut.valid_in, 0)
        for _ in range(200):
            await ctx.tick()
            if ctx.get(dut.valid_out):
                out.append(ctx.get(dut.y))

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    got = np.array(out, dtype=np.uint64)
    assert len(got) == len(x)
    bad = np.flatnonzero(got != want)
    assert not bad.size, [(x[i], mul[i], hex(got[i]), hex(want[i])) for i in bad[:5]]


@pytest.mark.parametrize(
    "t_keys,d,seed,inter",
    [(37, 48, 1, 3), (5, 24, 2, 3), (64, 64, 3, 3), (37, 64, 4, 4), (9, 80, 5, 5)],
)
def test_attention_mix_is_the_hosts(t_keys, d, seed, inter):
    """The probabilities' weighted sum of the values through AttnMix8, column groups of
    eight interleaved ``inter`` at a time (a short last round padded with zero columns):
    hostmath.attn_mix_reference's bits."""
    from hardware.rtl.layer_unit import AttnMix8
    from railnet.hostmath import attn_mix_reference

    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(t_keys))
    p[-1] = 0.0  # a masked key's probability
    v = rng.standard_normal((t_keys, d)) * 2.0 ** rng.integers(-10, 10, (t_keys, d))
    want = attn_mix_reference(p[None, None, :], v[None])[0, 0].view(np.uint64)
    groups = -(-d // LANES)
    groups += -groups % inter
    vp = np.zeros((t_keys, groups * LANES))
    vp[:, :d] = v
    dut = AttnMix8(inter)
    out = []

    def word(vals):
        return sum(
            int(b) << (64 * j) for j, b in enumerate(np.asarray(vals, np.float64).view(np.uint64))
        )

    async def tb(ctx):
        for g0 in range(0, groups, inter):
            for t in range(t_keys):
                for g in range(g0, g0 + inter):
                    ctx.set(dut.p, int(np.float64(p[t]).view(np.uint64)))
                    ctx.set(dut.v, word(vp[t, g * LANES : (g + 1) * LANES]))
                    ctx.set(dut.first, int(t == 0))
                    ctx.set(dut.last, int(t == t_keys - 1))
                    ctx.set(dut.valid_in, 1)
                    await ctx.tick()
                    if ctx.get(dut.valid_out):
                        out.append(ctx.get(dut.y))
        ctx.set(dut.valid_in, 0)
        for _ in range(12):
            await ctx.tick()
            if ctx.get(dut.valid_out):
                out.append(ctx.get(dut.y))

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    got = np.array([(w >> (64 * j)) & (2**64 - 1) for w in out for j in range(LANES)], np.uint64)
    np.testing.assert_array_equal(got[:d], want)


@pytest.mark.parametrize("head_dim,base", [(256, 10000.0), (64, 1000000.0)])
def test_rope_is_the_hosts(head_dim, base):
    """Rope over whole heads at a few positions (rope_cos_sin's tables of the host's sin
    and cos): the bits of ``qh * cos + rotate_half(qh) * sin``."""
    from hardware.rtl.layer_unit import Rope
    from railnet.transformer import _rope_cos_sin, rotate_half

    rng = np.random.default_rng(head_dim)
    pos = np.array([0, 1, 7, 300, 32767])
    cos, sin = _rope_cos_sin(pos, head_dim, base, None)
    qh = rng.standard_normal((len(pos), head_dim)) * 2.0 ** rng.integers(-8, 8, (len(pos), 1))
    want = (qh * cos + rotate_half(qh) * sin).view(np.uint64).reshape(-1)
    h = head_dim // 2
    dut = Rope()
    out = []

    def u(x):
        return int(np.float64(x).view(np.uint64))

    async def tb(ctx):
        for r in range(len(pos)):
            for i in range(head_dim):
                ctx.set(dut.x, u(qh[r, i]))
                ctx.set(dut.other, u(qh[r, (i + h) % head_dim]))
                ctx.set(dut.first_half, int(i < h))
                ctx.set(dut.cos, u(cos[r, i]))
                ctx.set(dut.sin, u(sin[r, i]))
                ctx.set(dut.valid_in, 1)
                await ctx.tick()
                if ctx.get(dut.valid_out):
                    out.append(ctx.get(dut.y))
        ctx.set(dut.valid_in, 0)
        for _ in range(Rope.LATENCY + 2):
            await ctx.tick()
            if ctx.get(dut.valid_out):
                out.append(ctx.get(dut.y))

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    np.testing.assert_array_equal(np.array(out, dtype=np.uint64), want)


@pytest.mark.parametrize(
    "d,n,lo,seed,n_max",
    [
        (64, 13, 0, 1, 64),
        (24, 5, 0, 2, 64),
        (64, 40, 9, 3, 64),
        (256, 4, 0, 4, 64),
        (256, 1, 0, 5, 2),
        (256, 2, 0, 6, 2),
    ],  # fmt: skip
)
def test_attention_head_is_the_hosts_decode_step(d, n, lo, seed, n_max):
    """A decode step's attention for one query head through AttnHead -- scores, the query
    scale, a sliding window's masked keys (those before ``lo``), softmax, the mix -- against
    the host's attend() steps (hostmath.attn_scores, * q_scale, causal_mask, softmax_last,
    hostmath.attn_mix), bit for bit. ``n_max`` 2 with a 256-wide head: far more column
    groups than keys (Gemma3 1B's heads at the first positions; the group counter once held
    only n_max + 3 and the mix never ended)."""
    from hardware.rtl.layer_unit import AttnHead
    from railnet import hostmath
    from railnet.transformer import causal_mask, softmax_last

    rng = np.random.default_rng(seed)
    q = rng.standard_normal(d) * 3.0
    k = rng.standard_normal((n, d)) * 2.0 ** rng.integers(-3, 3, (n, 1))
    v = rng.standard_normal((n, d)) * 2.0 ** rng.integers(-6, 6, (n, d))
    q_scale = float(d**-0.5) if d != 24 else 0.3
    pos = n - 1  # the decode step's token is the last key
    window = n - lo if lo else None
    scores = hostmath.attn_scores(q[None, None, :], k[None]) * q_scale
    scores = causal_mask(scores, 1, n, pos, sliding_window=window)
    want = hostmath.attn_mix(softmax_last(scores), v[None])[0, 0].view(np.uint64)
    if lo:
        assert np.isinf(scores[0, 0, :lo]).all() and np.isfinite(scores[0, 0, lo:]).all()

    dut = AttnHead(d, n_max=n_max)
    out = {}

    def word(vals):
        return sum(
            int(b) << (64 * j) for j, b in enumerate(np.asarray(vals, np.float64).view(np.uint64))
        )

    async def tb(ctx):
        for t in range(n):
            for c in range(dut.chunks):
                for we, mat in ((1, k), (2, v)):
                    ctx.set(dut.kv_we, we)
                    ctx.set(dut.kv_key, t)
                    ctx.set(dut.kv_chunk, c)
                    ctx.set(dut.kv_data, word(mat[t, c * LANES : (c + 1) * LANES]))
                    await ctx.tick()
        ctx.set(dut.kv_we, 0)
        for c in range(dut.chunks):
            ctx.set(dut.q_we, 1)
            ctx.set(dut.q_chunk, c)
            ctx.set(dut.q_data, word(q[c * LANES : (c + 1) * LANES]))
            await ctx.tick()
        ctx.set(dut.q_we, 0)
        ctx.set(dut.n, n)
        ctx.set(dut.lo, lo)
        ctx.set(dut.scale, int(np.float64(q_scale).view(np.uint64)))
        ctx.set(dut.start, 1)
        await ctx.tick()
        ctx.set(dut.start, 0)
        cycles = 0
        while True:
            await ctx.tick()
            cycles += 1
            if ctx.get(dut.y_valid):
                out[ctx.get(dut.y_group)] = ctx.get(dut.y)
            if ctx.get(dut.done):
                break
            assert cycles < 20000
        out["cycles"] = cycles

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    got = np.array(
        [(out[g] >> (64 * j)) & (2**64 - 1) for g in range(dut.chunks) for j in range(LANES)],
        np.uint64,
    )
    np.testing.assert_array_equal(got, want)


def _attend_rtl(q, k, v, lo, q_scale, lanes=1, n_max=16, vbase=None, trim=True):
    """AttnHead(heads = len(q), lanes) on one key-value head's keys and values: each head's
    output bits and the run's cycles. ``vbase`` (a base a key): the values in 32 bits
    (``v32``), and whether any was lost too."""
    from hardware.rtl.layer_unit import AttnHead

    heads, d = q.shape
    n = len(k)
    dut = AttnHead(d, n_max=n_max, heads=heads, lanes=lanes, v32=vbase is not None, trim=trim)
    out = {}

    def word(vals):
        return sum(
            int(b) << (64 * j) for j, b in enumerate(np.asarray(vals, np.float64).view(np.uint64))
        )

    async def tb(ctx):
        for t in range(n):
            if vbase is not None:
                ctx.set(dut.kv_vbase, int(vbase[t]))
            for c in range(dut.chunks):
                for we, mat in ((1, k), (2, v)):
                    ctx.set(dut.kv_we, we)
                    ctx.set(dut.kv_key, t)
                    ctx.set(dut.kv_chunk, c)
                    ctx.set(dut.kv_data, word(mat[t, c * LANES : (c + 1) * LANES]))
                    await ctx.tick()
        ctx.set(dut.kv_we, 0)
        for h in range(heads):
            for c in range(dut.chunks):
                ctx.set(dut.q_we, 1)
                ctx.set(dut.q_head, h)
                ctx.set(dut.q_chunk, c)
                ctx.set(dut.q_data, word(q[h, c * LANES : (c + 1) * LANES]))
                await ctx.tick()
        ctx.set(dut.q_we, 0)
        ctx.set(dut.n, n)
        ctx.set(dut.lo, lo)
        ctx.set(dut.scale, int(np.float64(q_scale).view(np.uint64)))
        ctx.set(dut.start, 1)
        await ctx.tick()
        ctx.set(dut.start, 0)
        cycles = 0
        while True:
            await ctx.tick()
            cycles += 1
            if ctx.get(dut.y_valid):
                g = ctx.get(dut.y_group)
                assert g not in out, f"group {g} twice"
                out[g] = ctx.get(dut.y)
            if ctx.get(dut.done):
                break
            assert cycles < 20000
        out["cycles"] = cycles
        if vbase is not None:
            out["lost"] = ctx.get(dut.v_lost)

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    mask = 2**64 - 1
    got = np.array(
        [
            [
                (out[g] >> (64 * (LANES * h + j))) & mask
                for g in range(dut.chunks)
                for j in range(LANES)
            ]
            for h in range(heads)
        ],
        np.uint64,
    )
    if vbase is not None:
        return got, out["cycles"], out["lost"]
    return got, out["cycles"]


@pytest.mark.parametrize(
    "heads,lanes,d,n,lo,seed",
    [
        (2, 1, 64, 13, 0, 7),
        (4, 1, 24, 7, 3, 8),
        (1, 2, 64, 13, 0, 9),
        (2, 4, 64, 40, 9, 10),
        (4, 2, 24, 7, 3, 11),
        (1, 8, 64, 1, 0, 12),
    ],
)
def test_grouped_attention_heads_are_the_hosts(heads, lanes, d, n, lo, seed):
    """Grouped-query attention: ``heads`` query heads on one key-value head through one
    AttnHead, sharing each key and value read, with ``lanes`` dot products and mixes a head
    splitting the keys and the value columns -- every head's output the host's attend() for
    that head, bit for bit; the heads in the cycles one head takes, and D lanes in about
    1/D of one lane's scores and mix."""
    from railnet import hostmath
    from railnet.transformer import causal_mask, softmax_last

    rng = np.random.default_rng(seed)
    q = rng.standard_normal((heads, d)) * 3.0
    k = rng.standard_normal((n, d)) * 2.0 ** rng.integers(-3, 3, (n, 1))
    v = rng.standard_normal((n, d)) * 2.0 ** rng.integers(-6, 6, (n, d))
    q_scale = float(d**-0.5)
    window = n - lo if lo else None
    scores = hostmath.attn_scores(q[:, None, :], np.broadcast_to(k, (heads, n, d))) * q_scale
    scores = causal_mask(scores, 1, n, n - 1, sliding_window=window)
    want = hostmath.attn_mix(softmax_last(scores), np.broadcast_to(v, (heads, n, d)))[:, 0]
    want = want.view(np.uint64)

    got, cycles = _attend_rtl(q, k, v, lo, q_scale, lanes=lanes, n_max=max(16, n))
    for h in range(heads):
        np.testing.assert_array_equal(got[h], want[h], err_msg=f"head {h}")
    _, one = _attend_rtl(q[:1], k, v, lo, q_scale, lanes=1, n_max=max(16, n))
    if lanes == 1:
        assert cycles == one
    else:  # the scores and the mix, D x fewer; the softmax and the pipelines' fill stay
        ch = d // LANES
        lane_part = 2 * ch * n * (1 - 1 / lanes)
        assert cycles <= one - 0.7 * lane_part + 40, (cycles, one)


@pytest.mark.parametrize(
    "heads,lanes,d,n,lo,seed",
    [
        (2, 1, 24, 40, 27, 31),  # the scores from key 24 (a multiple of eight), the mix from 27
        (2, 4, 64, 48, 40, 32),  # lo a multiple of eight: nothing before it walked
        (1, 16, 128, 64, 37, 33),  # sixteen lanes: the scores from key 32, a multiple of 16
        (3, 2, 64, 33, 1, 34),  # a window that drops one key: the scores still from key 0
    ],
)
def test_a_windowed_run_walks_only_its_window_and_keeps_the_hosts_bits(heads, lanes, d, n, lo,
                                                                       seed):  # fmt: skip
    """A local layer's run (keys before ``lo`` outside the window): AttnHead(trim) walks the
    scores from ``lo`` rounded down to a multiple of max(8, lanes) and the mix from ``lo`` --
    every head the host's attend() over the whole cache, bit for bit, as the untrimmed unit's
    is -- in fewer cycles, about the keys it no longer walks. The keys outside the window
    hold what would most disturb a sum that saw them (huge values, a score far above the
    window's), and some of the window's values are -0.0, so a masked key added as anything
    but +0.0 would show."""
    from railnet import hostmath
    from railnet.transformer import causal_mask, softmax_last

    rng = np.random.default_rng(seed)
    q = rng.standard_normal((heads, d)) * 3.0
    k = rng.standard_normal((n, d)) * 2.0 ** rng.integers(-3, 3, (n, 1))
    v = rng.standard_normal((n, d)) * 2.0 ** rng.integers(-6, 6, (n, d))
    k[:lo] *= 64.0  # outside the window: scores far above the window's
    v[:lo] = 1e300 * rng.choice([-1.0, 1.0], (lo, d))
    v[lo:][rng.random((n - lo, d)) < 0.1] = -0.0
    q_scale = float(d**-0.5)
    scores = hostmath.attn_scores(q[:, None, :], np.broadcast_to(k, (heads, n, d))) * q_scale
    scores = causal_mask(scores, 1, n, n - 1, sliding_window=n - lo)
    want = hostmath.attn_mix(softmax_last(scores), np.broadcast_to(v, (heads, n, d)))[:, 0]
    want = want.view(np.uint64)

    got, cycles = _attend_rtl(q, k, v, lo, q_scale, lanes=lanes, n_max=n + 8)
    whole, whole_cycles = _attend_rtl(q, k, v, lo, q_scale, lanes=lanes, n_max=n + 8, trim=False)
    for h in range(heads):
        np.testing.assert_array_equal(got[h], want[h], err_msg=f"head {h}")
        np.testing.assert_array_equal(whole[h], want[h], err_msg=f"head {h}, untrimmed")
    s0 = lo // max(LANES, lanes) * max(LANES, lanes)
    if s0 == 0 and lo < 2:
        assert cycles <= whole_cycles, (cycles, whole_cycles)
    else:  # the mix's keys before lo and the scores' before s0, each about a cycle a lane
        ch = d // LANES
        saved = ch * (lo + s0) / lanes
        assert whole_cycles - cycles >= 0.6 * saved, (cycles, whole_cycles, saved)


def _attend_runs_rtl(runs, q_scale, lanes, banks, n_max):
    """AttnHead(banks) on several key-value heads' runs back to back, as the sequencer issues
    them: every run's keys and values into its own slot, then each run's queries (while
    ``q_ready``) and its start (while ``ready``), the outputs taken as they come. ``runs``:
    (q, k, v, lo) a key-value head. Each run's output bits, and the cycles from the first
    start to the last output."""
    from hardware.rtl.layer_unit import AttnHead

    heads, d = runs[0][0].shape
    dut = AttnHead(d, n_max=n_max, slots=len(runs), heads=heads, lanes=lanes, banks=banks)
    outs, valid = [], []

    def word(vals):
        return sum(
            int(b) << (64 * j) for j, b in enumerate(np.asarray(vals, np.float64).view(np.uint64))
        )

    async def collect(ctx):
        if ctx.get(dut.y_valid):
            outs.append(ctx.get(dut.y))

    async def tb(ctx):
        for s, (_, k, v, _) in enumerate(runs):
            for t in range(len(k)):
                for c in range(dut.chunks):
                    for we, mat in ((1, k), (2, v)):
                        ctx.set(dut.kv_slot, s)
                        ctx.set(dut.kv_we, we)
                        ctx.set(dut.kv_key, t)
                        ctx.set(dut.kv_chunk, c)
                        ctx.set(dut.kv_data, word(mat[t, c * LANES : (c + 1) * LANES]))
                        await ctx.tick()
        ctx.set(dut.kv_we, 0)
        cycles = 0
        for s, (q, k, _, lo) in enumerate(runs):
            while not ctx.get(dut.q_ready):
                await ctx.tick()
                cycles += 1 if s else 0
                await collect(ctx)
            for h in range(heads):
                for c in range(dut.chunks):
                    ctx.set(dut.q_we, 1)
                    ctx.set(dut.q_head, h)
                    ctx.set(dut.q_chunk, c)
                    ctx.set(dut.q_data, word(q[h, c * LANES : (c + 1) * LANES]))
                    await ctx.tick()
                    cycles += 1 if s else 0
                    await collect(ctx)
            ctx.set(dut.q_we, 0)
            ctx.set(dut.n, len(k))
            ctx.set(dut.lo, lo)
            ctx.set(dut.slot, s)
            ctx.set(dut.scale, int(np.float64(q_scale).view(np.uint64)))
            while not ctx.get(dut.ready):
                await ctx.tick()
                cycles += 1 if s else 0
                await collect(ctx)
            ctx.set(dut.start, 1)
            await ctx.tick()
            ctx.set(dut.start, 0)
            cycles += 1
            await collect(ctx)
        while ctx.get(dut.busy):
            await ctx.tick()
            cycles += 1
            await collect(ctx)
            assert cycles < 40000
        valid.append(cycles)

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    ch, mask = dut.chunks, 2**64 - 1
    assert len(outs) == ch * len(runs)
    got = [
        np.array(
            [
                [
                    (w >> (64 * (LANES * h + j))) & mask
                    for w in outs[r * ch : (r + 1) * ch]
                    for j in range(LANES)
                ]
                for h in range(heads)
            ],
            np.uint64,
        )  # fmt: skip
        for r in range(len(runs))
    ]
    return got, valid[0]


@pytest.mark.parametrize(
    "heads,lanes,d,n,seed", [(2, 2, 64, 24, 21), (3, 4, 64, 32, 22), (1, 1, 24, 9, 23)]
)
def test_key_value_heads_back_to_back_overlap_and_give_the_hosts_bits(heads, lanes, d, n, seed):
    """Three key-value heads' runs (a layer's, its own keys and values and queries each, one
    with a sliding window) through AttnHead with two runs in flight: every head of every run
    the host's attend() bits -- and the runs take less than one at a time (banks=1), a run's
    scores and softmax under the one before's mix."""
    from railnet import hostmath
    from railnet.transformer import causal_mask, softmax_last

    rng = np.random.default_rng(seed)
    q_scale = float(d**-0.5)
    runs = []
    for lo in (0, n // 3, 0):
        q = rng.standard_normal((heads, d)) * 3.0
        k = rng.standard_normal((n, d)) * 2.0 ** rng.integers(-3, 3, (n, 1))
        v = rng.standard_normal((n, d)) * 2.0 ** rng.integers(-6, 6, (n, d))
        runs.append((q, k, v, lo))
    got, cycles = _attend_runs_rtl(runs, q_scale, lanes, banks=2, n_max=n + 8)
    for r, (q, k, v, lo) in enumerate(runs):
        window = n - lo if lo else None
        scores = hostmath.attn_scores(q[:, None, :], np.broadcast_to(k, (heads, n, d))) * q_scale
        scores = causal_mask(scores, 1, n, n - 1, sliding_window=window)
        want = hostmath.attn_mix(softmax_last(scores), np.broadcast_to(v, (heads, n, d)))[:, 0]
        for h in range(heads):
            np.testing.assert_array_equal(got[r][h], want[h].view(np.uint64), err_msg=f"run {r}")
    _, serial = _attend_runs_rtl(runs, q_scale, lanes, banks=1, n_max=n + 8)
    assert cycles < serial, (cycles, serial)


def _v32_words(v, vbase):
    """A key's values as AttnHead(v32) keeps them: sign, exponent less the key's base, the
    23 fraction bits a float32 has (zero: all zero)."""
    bits = np.asarray(v, np.float64).view(np.uint64)
    e = ((bits >> np.uint64(52)) & np.uint64(0x7FF)).astype(np.int64)
    frac = (bits >> np.uint64(29)) & np.uint64((1 << 23) - 1)
    e8 = np.where(e == 0, 0, e - int(vbase)).astype(np.uint64) & np.uint64(0xFF)
    return (frac | (e8 << np.uint64(23)) | ((bits >> np.uint64(63)) << np.uint64(31))).astype(
        np.uint64
    )


def _attend_port_rtl(runs, q_scale, lanes, latency, ready_p, seed, banks=2, vbases=None,
                     fifo=16, n_max=None):  # fmt: skip
    """AttnHead(kv_port) on several key-value heads' runs back to back, the cache in a
    memory behind the port: it takes a request when its ready (each cycle with probability
    ``ready_p``) and answers it ``latency`` cycles later, in order; a beat's padded lanes
    (keys past n, groups past the head) carry noise. ``vbases``: a base a key a run (v32).
    Each run's output bits and the cycles from the first start to the last output."""
    from hardware.rtl.layer_unit import AttnHead

    heads, d = runs[0][0].shape
    n_max = n_max or max(len(r[1]) for r in runs) + 8
    dut = AttnHead(d, n_max=n_max, slots=len(runs), heads=heads, lanes=lanes, banks=banks,
                   v32=vbases is not None, kv_port=True, kv_fifo=fifo)  # fmt: skip
    ch, D = dut.chunks, lanes
    rng = np.random.default_rng(seed)
    outs, valid = [], []

    def word(vals, w=64):
        dt = np.uint64
        return sum(int(b) << (w * j) for j, b in enumerate(np.asarray(vals, dt)))

    def chunk(mat, t, c, w=64):
        return word(mat[t, c * LANES : (c + 1) * LANES], w)

    keys = [r[1].view(np.uint64) for r in runs]
    if vbases is None:
        vals, vw = [r[2].view(np.uint64) for r in runs], 64
    else:
        vals = [np.stack([_v32_words(r[2][t], vb[t]) for t in range(len(r[2]))])
                for r, vb in zip(runs, vbases)]  # fmt: skip
        vw = 32

    def k_beat(slot, key, c):
        n = len(keys[slot])
        return sum(
            (chunk(keys[slot], key + u, c) if key + u < n else int(rng.integers(0, 2**62)))
            << (64 * LANES * u)
            for u in range(D)
        )

    def v_beat(slot, key, g):
        return sum(
            (chunk(vals[slot], key, g + u, vw) if g + u < ch else int(rng.integers(0, 2**62)))
            << (vw * LANES * u)
            for u in range(D)
        )

    async def memory(ctx):
        cycle, kq, vq = 0, [], []
        while True:
            for side, q, beat in (("k", kq, k_beat), ("v", vq, v_beat)):
                ready = int(rng.random() < ready_p)
                ctx.set(getattr(dut, f"{side}_req_ready"), ready)
                if ready and ctx.get(getattr(dut, f"{side}_req_valid")):
                    slot = ctx.get(getattr(dut, f"{side}_req_slot"))
                    key = ctx.get(getattr(dut, f"{side}_req_key"))
                    third = ctx.get(dut.k_req_chunk if side == "k" else dut.v_req_group)
                    base = int(vbases[slot][key]) if side == "v" and vbases is not None else 0
                    q.append((cycle + latency, beat(slot, key, third), base))
                due = bool(q) and q[0][0] <= cycle
                ctx.set(getattr(dut, f"{side}_rsp_valid"), int(due))
                if due:
                    _, data, base = q.pop(0)
                    ctx.set(getattr(dut, f"{side}_rsp_data"), data)
                    if side == "v" and vbases is not None:
                        ctx.set(dut.v_rsp_base, base)
            await ctx.tick()
            cycle += 1

    async def collect(ctx):
        if ctx.get(dut.y_valid):
            outs.append(ctx.get(dut.y))

    async def tb(ctx):
        cycles = 0
        for s, (q, k, _, lo) in enumerate(runs):
            while not ctx.get(dut.q_ready):
                await ctx.tick()
                cycles += 1 if s else 0
                await collect(ctx)
            for h in range(heads):
                for c in range(ch):
                    ctx.set(dut.q_we, 1)
                    ctx.set(dut.q_head, h)
                    ctx.set(dut.q_chunk, c)
                    ctx.set(dut.q_data, chunk(q[h : h + 1].view(np.uint64), 0, c))
                    await ctx.tick()
                    cycles += 1 if s else 0
                    await collect(ctx)
            ctx.set(dut.q_we, 0)
            ctx.set(dut.n, len(k))
            ctx.set(dut.lo, lo)
            ctx.set(dut.slot, s)
            ctx.set(dut.scale, int(np.float64(q_scale).view(np.uint64)))
            while not ctx.get(dut.ready):
                await ctx.tick()
                cycles += 1 if s else 0
                await collect(ctx)
            ctx.set(dut.start, 1)
            await ctx.tick()
            ctx.set(dut.start, 0)
            cycles += 1
            await collect(ctx)
        while ctx.get(dut.busy):
            await ctx.tick()
            cycles += 1
            await collect(ctx)
            assert cycles < 200000, "the runs did not finish"
        valid.append(cycles)

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(memory, background=True)
    sim.add_testbench(tb)
    sim.run()
    mask = 2**64 - 1
    assert len(outs) == ch * len(runs)
    got = [
        np.array(
            [[(outs[r * ch + g] >> (64 * (LANES * h + j))) & mask for g in range(ch)
              for j in range(LANES)] for h in range(heads)],
            np.uint64,
        )
        for r in range(len(runs))
    ]  # fmt: skip
    return got, valid[0]


@pytest.mark.parametrize(
    "heads,lanes,d,n,latency,ready_p,v32,seed",
    [
        (2, 1, 24, 7, 1, 1.0, False, 41),  # the fastest memory
        (2, 2, 64, 13, 20, 0.7, False, 42),  # card memory: latency, and refusals
        (1, 4, 64, 11, 37, 0.5, True, 43),  # values in 32 bits, a slow and busy memory
        (4, 8, 64, 9, 5, 0.9, False, 44),  # a lane a column chunk, keys padded to the round
        (2, 2, 64, 40, 9, 0.8, False, 45),  # a window from key 13: keys asked for from 8
    ],
)
def test_the_cache_in_card_memory_gives_the_hosts_bits(heads, lanes, d, n, latency, ready_p,
                                                       v32, seed):  # fmt: skip
    """AttnHead(kv_port): the keys and values not in the unit but behind a port that answers
    in order after ``latency`` cycles and refuses requests at random; three key-value heads'
    runs back to back, one with a sliding window. Every head of every run is the host's
    attend() -- the units stop while a beat is missing and resume where they were -- and a
    memory that answers at once costs about what the on-chip cache does."""
    from railnet import hostmath
    from railnet.transformer import causal_mask, softmax_last

    rng = np.random.default_rng(seed)
    q_scale = float(d**-0.5)
    runs, bases = [], []
    for lo in (0, n // 3, 0):
        q = rng.standard_normal((heads, d)) * 3.0
        k = rng.standard_normal((n, d)) * 2.0 ** rng.integers(-3, 3, (n, 1))
        if v32:  # float32 integers times a key's power of two, as the card's linears give
            p = rng.integers(-60, -20, n)
            sig = rng.integers(1 << 23, 1 << 24, (n, d)) * rng.choice([-1, 1], (n, d))
            v = sig.astype(np.float64) * 2.0 ** (rng.integers(0, 40, (n, d)) + p[:, None])
            bases.append(896 + p)
        else:
            v = rng.standard_normal((n, d)) * 2.0 ** rng.integers(-6, 6, (n, d))
        runs.append((q, k, v, lo))
    got, cycles = _attend_port_rtl(runs, q_scale, lanes, latency, ready_p, seed,
                                   vbases=bases if v32 else None)  # fmt: skip
    for r, (q, k, v, lo) in enumerate(runs):
        window = n - lo if lo else None
        scores = hostmath.attn_scores(q[:, None, :], np.broadcast_to(k, (heads, n, d))) * q_scale
        scores = causal_mask(scores, 1, n, n - 1, sliding_window=window)
        want = hostmath.attn_mix(softmax_last(scores), np.broadcast_to(v, (heads, n, d)))[:, 0]
        for h in range(heads):
            np.testing.assert_array_equal(got[r][h], want[h].view(np.uint64), err_msg=f"run {r}")
    if latency == 1 and ready_p == 1.0:
        _, on_chip = _attend_runs_rtl(runs, q_scale, lanes, banks=2, n_max=n + 8)
        assert cycles <= on_chip + 3 * 8, (cycles, on_chip)


def test_silu_mul_is_the_hosts():
    """SwiGLU's silu(gate) * up (railnet/transformer.py's silu, hostmath.exp): the host's
    bits over the MLP's range, tiny values, both signs, and past the clip at +-60."""
    from hardware.rtl.layer_unit import SiluMul
    from railnet.transformer import silu

    rng = np.random.default_rng(19)
    x = np.concatenate(
        [
            rng.standard_normal(200) * 3.0,
            rng.standard_normal(40) * 1e-6,
            rng.uniform(-90, 90, 40),
            [0.0, -0.0, 1.0, -1.0, 60.0, -60.0, 61.0, -61.0, 1e-300, 700.0, -700.0],
        ]
    )
    mul = np.concatenate([rng.standard_normal(len(x) - 10) * 2.0, np.ones(10)])
    with np.errstate(all="ignore"):
        want = (silu(x) * mul).view(np.uint64)
    dut = SiluMul()
    out = []

    async def tb(ctx):
        for xv, mv in zip(x.view(np.uint64), mul.view(np.uint64)):
            ctx.set(dut.x, int(xv))
            ctx.set(dut.mul, int(mv))
            ctx.set(dut.valid_in, 1)
            await ctx.tick()
            if ctx.get(dut.valid_out):
                out.append(ctx.get(dut.y))
        ctx.set(dut.valid_in, 0)
        for _ in range(dut.LATENCY + 2):
            await ctx.tick()
            if ctx.get(dut.valid_out):
                out.append(ctx.get(dut.y))

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    got = np.array(out, dtype=np.uint64)
    assert len(got) == len(x)
    bad = np.flatnonzero(got != want)
    assert not bad.size, [(x[i], hex(got[i]), hex(want[i])) for i in bad[:5]]


@pytest.mark.parametrize("heads,lanes,d,n,seed", [(2, 2, 64, 13, 31), (1, 1, 24, 7, 32)])
def test_values_in_32_bits_give_the_hosts_bits(heads, lanes, d, n, seed):
    """AttnHead(v32): the cache's values kept in 32 bits each -- as the card's linears give
    them, an integer-valued float32 times the vector's power of two (896 + it the key's
    base) -- read back exactly: every head's output the host's attend() bits, nothing lost;
    a value with a bit those 32 cannot hold is flagged."""
    from railnet import hostmath
    from railnet.transformer import causal_mask, softmax_last

    rng = np.random.default_rng(seed)
    q_scale = float(d**-0.5)
    q = rng.standard_normal((heads, d)) * 3.0
    k = rng.standard_normal((n, d)) * 2.0 ** rng.integers(-3, 3, (n, 1))
    # a key's values: float32 integers (24-bit significands, Stage B's results) times 2^p
    p = rng.integers(-60, -20, n)
    sig = rng.integers(1 << 23, 1 << 24, (n, d)) * rng.choice([-1, 1], (n, d))
    f32 = sig.astype(np.float64) * 2.0 ** rng.integers(0, 40, (n, d))
    f32[rng.random((n, d)) < 0.05] = 0.0  # zeros among them
    v = f32 * 2.0 ** p[:, None]
    scores = hostmath.attn_scores(q[:, None, :], np.broadcast_to(k, (heads, n, d))) * q_scale
    scores = causal_mask(scores, 1, n, n - 1)
    want = hostmath.attn_mix(softmax_last(scores), np.broadcast_to(v, (heads, n, d)))[:, 0]
    got, _, lost = _attend_rtl(q, k, v, 0, q_scale, lanes=lanes, vbase=896 + p)
    np.testing.assert_array_equal(got, want.view(np.uint64))
    assert not lost
    v2 = v.copy()
    v2[n // 2, 3] = np.nextafter(v2[n // 2, 3], np.inf)  # a bit below a float32's
    _, _, lost = _attend_rtl(q, k, v2, 0, q_scale, lanes=lanes, vbase=896 + p)
    assert lost
