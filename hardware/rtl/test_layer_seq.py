"""hardware/rtl/layer_seq.py: a Gemma3 model's layers run on the layer unit's sequencer give
the host's hidden state bit for bit, token after token (its KV cache on the card)."""

import numpy as np
import pytest
from amaranth.lib import wiring
from amaranth.sim import Simulator

import tests.exactness.test_end_to_end_runtime as e2e
from hardware.rtl.layer_seq import INSTR_W, ROLES, Gemma3Layout, LayerSeq, gemma3_program

TINY = {
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 8,
    "query_pre_attn_scalar": 8,
    "sliding_window": 3,  # layer 0 local (a window of 3 keys), layer 1 global
    "sliding_window_pattern": 2,
    "rope_local_base_freq": 10000.0,
    "rope_theta": 1000000.0,
}


def _bits(x) -> int:
    return int(np.float64(x).view(np.uint64))


# four query heads of 16 on two key-value heads: two groups of two, a head two chunks wide
WIDE_HEADS = TINY | {"hidden_size": 32, "num_attention_heads": 4, "num_key_value_heads": 2,
                     "head_dim": 16, "query_pre_attn_scalar": 16}  # fmt: skip


def _compiled(tmp_path_factory, cfg, name):
    from railnet.compiler.model import compile_model

    root = tmp_path_factory.mktemp(name)
    saved = dict(e2e.CFG)
    e2e.CFG.update(cfg)
    try:
        src, _ = e2e._build_model(np.random.default_rng(3), root)
    finally:
        e2e.CFG.clear()
        e2e.CFG.update(saved)
    out = root / "compiled"
    report = compile_model(
        str(src), out_dir=str(out), rails=32, max_terms=4, max_iters=8, verbose=False
    )
    assert report["verdict"] == "PASS"
    return src, out


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return _compiled(tmp_path_factory, TINY, "layer_seq")


@pytest.fixture(scope="module")
def wide_heads(tmp_path_factory):
    return _compiled(tmp_path_factory, WIDE_HEADS, "layer_seq_wide")


def test_the_layers_on_the_sequencer_are_the_hosts(tiny):
    cycles = _layers_on_the_sequencer(tiny, TINY, [3, 1, 4, 1, 5, 9])
    print("cycles a token (both layers, linears answered at once):", cycles)


def test_grouped_heads_and_attention_lanes_on_the_sequencer_are_the_hosts(wide_heads):
    """Two key-value heads of two query heads each (the second group's queries, keys and
    output rows offset in vmem and the cache), each head of two chunks on two attention
    lanes: still the host's bits, past the local layer's window."""
    _layers_on_the_sequencer(wide_heads, WIDE_HEADS, [3, 1, 4, 1], attn_lanes=2)


def test_the_kv_cache_in_card_memory_gives_the_hosts_layers(wide_heads):
    """LayerSeq(kv_port): KVW writes every key and value chunk out to card memory -- here a
    memory that takes a write or a request when it is ready (at random), makes a write
    visible some cycles later and answers reads in order after 20 -- and the attention
    reads them back through it. Two key-value heads of two query heads, two attention lanes,
    past the local layer's window: the host's bits at every position."""
    _layers_on_the_sequencer(wide_heads, WIDE_HEADS, [3, 1, 4, 1], attn_lanes=2,
                             kv=dict(latency=20, ready_p=0.6, visible=9, seed=5))  # fmt: skip


def test_the_kv_cache_and_the_weights_share_one_card_memory_port(wide_heads):
    """LayerSeq(kv_port) behind CardMemory (hardware/rtl/card_mem.py): KVW's writes, the
    attention's key and value reads and a weight fetch reading all along go through one
    memory port -- in order, after 20 cycles, refusing at random, a memory word one 512-bit
    unit (two words a beat on two attention lanes). The host's bits at every position past
    the local layer's window, and every weight word read is the one at its address."""
    _layers_on_the_sequencer(wide_heads, WIDE_HEADS, [3, 1, 4, 1], attn_lanes=2,
                             kv=dict(latency=20, ready_p=0.6, seed=6, shared=True))  # fmt: skip


def _shared_memory(dut, kv):
    """The sequencer's KV ports on CardMemory, its port on a memory model, and a weight fetch
    of its own reading the weight region all along; returns the top and a check of the
    weight words read."""
    from amaranth import Module

    from hardware.rtl.card_mem import UNIT, CardMemory
    from tests.hardware.test_card_memory import memory_model

    rng = np.random.default_rng(kv["seed"])
    cm = CardMemory(dut.attn_probe(), weight_w=40, word_w=UNIT, kv_base=1 << 12)
    top = Module()
    top.submodules.seq, top.submodules.cm = dut, cm
    for name in cm.signature.members:
        if name.startswith(("kv_wr", "k_req", "k_rsp", "v_req", "v_rsp")):
            if dut.signature.members[name].flow == wiring.Out:
                top.d.comb += getattr(cm, name).eq(getattr(dut, name))
            else:
                top.d.comb += getattr(dut, name).eq(getattr(cm, name))
    weights = {a: int(rng.integers(0, 1 << 40)) for a in range(256)}
    got: dict = {"w": [], "k": [], "v": []}
    want: list = []

    async def fetch(ctx):
        while True:
            a = int(rng.integers(0, 256))
            ctx.set(cm.w_req_addr, a)
            ctx.set(cm.w_req_valid, 1)
            await ctx.tick().until(cm.w_req_ready)
            ctx.set(cm.w_req_valid, 0)
            want.append(weights[a])
            for _ in range(int(rng.integers(0, 6))):
                await ctx.tick()

    def check():
        assert len(got["w"]) > 100 and got["w"] == want[: len(got["w"])]

    def add(sim_):
        sim_.add_testbench(memory_model(cm, kv["latency"], kv["ready_p"], rng, weights, [], got,
                                        dut.kv_v32), background=True)  # fmt: skip
        sim_.add_testbench(fetch, background=True)

    return top, add, check


def _kv_memory(dut, lanes, latency, ready_p, visible, seed):
    """Card memory for LayerSeq(kv_port): a testbench that keeps what kv_wr_* writes (seen by
    reads ``visible`` cycles after it is taken; kv_wr_pending until then) and answers the
    attention's requests in order, ``latency`` cycles after it takes them, taking a write or
    a request in a cycle with probability ``ready_p`` each. A beat's lanes past the keys
    written (or the head's groups) carry noise."""
    rng = np.random.default_rng(seed)
    W = 8  # noqa: N806
    keys, values = {}, {}  # (slot, key, chunk) -> chunk bits

    async def memory(ctx):
        cycle, pending, kq, vq = 0, [], [], []
        while True:
            ready = int(rng.random() < ready_p)
            ctx.set(dut.kv_wr_ready, ready)
            if ready and ctx.get(dut.kv_wr_valid):
                where = (ctx.get(dut.kv_wr_slot), ctx.get(dut.kv_wr_key), ctx.get(dut.kv_wr_chunk))
                store = values if ctx.get(dut.kv_wr_value) else keys
                pending.append((cycle + visible, store, where, ctx.get(dut.kv_wr_data)))
            while pending and pending[0][0] <= cycle:
                _, store, where, data = pending.pop(0)
                store[where] = data
            ctx.set(dut.kv_wr_pending, int(bool(pending)))
            for side, q in (("k", kq), ("v", vq)):
                ready = int(rng.random() < ready_p)
                ctx.set(getattr(dut, f"{side}_req_ready"), ready)
                if ready and ctx.get(getattr(dut, f"{side}_req_valid")):
                    slot = ctx.get(getattr(dut, f"{side}_req_slot"))
                    key = ctx.get(getattr(dut, f"{side}_req_key"))
                    beat = 0
                    for u in range(lanes):
                        if side == "k":
                            got = keys.get((slot, key + u, ctx.get(dut.k_req_chunk)))
                        else:
                            got = values.get((slot, key, ctx.get(dut.v_req_group) + u))
                        word = got if got is not None else int(rng.integers(0, 2**62))
                        beat |= word << (64 * W * u)
                    q.append((cycle + latency, beat))
                due = bool(q) and q[0][0] <= cycle
                ctx.set(getattr(dut, f"{side}_rsp_valid"), int(due))
                if due:
                    ctx.set(getattr(dut, f"{side}_rsp_data"), q.pop(0)[1])
            await ctx.tick()
            cycle += 1

    return memory


def _layers_on_the_sequencer(compiled, cfg, tokens, attn_lanes=1, kv=None):
    from railnet.runtime.bf16_tile_model import rail_scale_exp
    from railnet.runtime.bf16w_card_emulator import (
        Bf16wCardEmulator,
        exact_linear_f32,
        exponent_range,
    )
    from railnet.runtime.transformer import RailNetModel, _weight_name
    from railnet.transformer import rope_cos_sin

    src, out = compiled
    model = RailNetModel.load(str(out))
    emu = Bf16wCardEmulator(str(src))
    model.attach_card(emu)
    ctx = model.ctx
    L = model.n_layers
    windows = [ctx.attn_window(b) for b in range(L)]
    assert windows == [3, None]
    lay = Gemma3Layout(ctx.hidden, cfg["intermediate_size"], ctx.heads, ctx.kv_heads,
                       ctx.head_dim, L)  # fmt: skip
    prog = gemma3_program(lay, ctx.q_scale, windows)
    vdepth = max(512, 1 << (lay.vwords - 1).bit_length())
    wdepth = max(256, 1 << (lay.wwords - 1).bit_length())
    dut = LayerSeq(ctx.hidden, cfg["intermediate_size"], ctx.heads, ctx.kv_heads,
                   ctx.head_dim, L, n_max=8, vdepth=vdepth, wdepth=wdepth, pdepth=64,
                   attn_lanes=attn_lanes, kv_port=kv is not None)  # fmt: skip
    assert lay.vwords <= dut.vdepth and lay.wwords <= dut.wdepth and len(prog) <= dut.pdepth
    # the host, token by token
    caches: list = [None] * L
    want = []
    for pos, t in enumerate(tokens):
        h, _ = model.run_layers(model.embed([t]), caches, pos, backend="card")
        want.append(h[0].copy())
    got, cycles = [], []

    def card_linear(lid, q=None):
        """The exact Stage B's float32 results for block-fixed integers q, and the linear's
        exponent offset (its weights' base - rail_scale_exp)."""
        name = _weight_name(lid // len(ROLES), ROLES[lid % len(ROLES)])
        bits = emu._weight_bits(name)
        fmt = "fp16" if bits.dtype == np.float16 else "bf16"
        bits = bits.view(np.uint16)
        e_range = exponent_range(bits, fmt)
        off = (e_range[0] if e_range[1] else 0) - rail_scale_exp(fmt)
        if q is None:
            return None, off
        f32, _ = exact_linear_f32(bits, q[None], fmt, e_range=e_range)
        return np.asarray(f32, dtype=np.float32).reshape(-1), off

    async def tb(ctx_):
        async def write(port_we, port_addr, port_data, addr, value):
            ctx_.set(port_we, 1)
            ctx_.set(port_addr, addr)
            ctx_.set(port_data, value)
            await ctx_.tick()
            ctx_.set(port_we, 0)

        for b in range(L):
            for name in (*lay.norms, "q_norm", "k_norm"):
                w = model._norms[b][name]
                scale = (1.0 + w) if ctx.norm_offset != 0.0 else w
                for k, s in enumerate(np.asarray(scale, dtype=np.float64)):
                    await write(dut.w_we, dut.w_addr, dut.w_data, lay.w(b, name) + k, _bits(s))
        for k, op in enumerate(prog):
            await write(dut.p_we, dut.p_addr, dut.p_data, k, op.word())
        for lid in range(L * len(ROLES)):  # each linear's exponent offset, as the driver's
            await write(dut.l_we, dut.l_addr, dut.l_data, lid, card_linear(lid)[1])
        for pos, t in enumerate(tokens):
            h0 = model.embed([t])[0]
            for k, x in enumerate(h0):
                await write(dut.host_we, dut.host_addr, dut.host_wdata, lay.v["h"] + k, _bits(x))
            for key, base in (("rope_local", ctx.rope_local_base),
                              ("rope_global", ctx.rope_global_base)):  # fmt: skip
                cos, sin = rope_cos_sin(np.array([pos]), ctx, base=base)
                table = np.concatenate([cos[0], sin[0]])
                for k, x in enumerate(table):
                    await write(dut.host_we, dut.host_addr, dut.host_wdata, lay.v[key] + k,
                                _bits(x))  # fmt: skip
            ctx_.set(dut.pos, pos)
            ctx_.set(dut.start, 1)
            await ctx_.tick()
            ctx_.set(dut.start, 0)
            n = 0
            words: list = []
            ctx_.set(dut.lin_ready, 1)
            while not ctx_.get(dut.done):
                valid, last = ctx_.get(dut.lin_valid), ctx_.get(dut.lin_last)
                if valid:  # taken at this edge (lin_ready is 1)
                    words.append(ctx_.get(dut.lin_data))
                    lid, rows = ctx_.get(dut.lin_id), ctx_.get(dut.lin_rows)
                await ctx_.tick()
                n += 1
                assert n < 200_000, "the program did not finish"
                if valid and last:  # the tile grid's job: the exact sum, float32, a word a cycle
                    q = np.array(words, dtype=np.uint32).view(np.int32).astype(np.int64)
                    f32 = card_linear(lid, q)[0]
                    assert f32.size == rows
                    words = []
                    for v in f32.view(np.uint32):
                        ctx_.set(dut.res_data, int(v))
                        ctx_.set(dut.res_valid, 1)
                        assert ctx_.get(dut.res_ready)
                        await ctx_.tick()
                        n += 1
                    ctx_.set(dut.res_valid, 0)
            await ctx_.tick()
            cycles.append(n)
            h = []
            for k in range(ctx.hidden):
                ctx_.set(dut.host_addr, lay.v["h"] + k)
                await ctx_.tick()
                h.append(ctx_.get(dut.host_rdata))
            got.append(np.array(h, dtype=np.uint64))

    shared = None
    if kv is not None and kv.get("shared"):
        shared = _shared_memory(dut, kv)
    sim = Simulator(shared[0] if shared else dut)
    sim.add_clock(1e-6)
    if shared:
        shared[1](sim)
    elif kv is not None:
        sim.add_testbench(_kv_memory(dut, attn_lanes, **kv), background=True)
    sim.add_testbench(tb)
    sim.run()
    if shared:
        shared[2]()
    for pos in range(len(tokens)):
        np.testing.assert_array_equal(got[pos], want[pos].view(np.uint64), err_msg=f"pos {pos}")
    assert INSTR_W == 188 and len(prog) == 1 + 20 * L
    return cycles


def test_the_linear_port_speaks_the_tile_grids_format():
    """LIN alone: the input leaves as block_fixed's 32-bit integers and power of two (ties,
    subnormals, zeros, the largest value's rounding up to the clip), and float32 results
    come back as float64 times 2^(exponent + the linear's offset) -- exactly."""
    from railnet.runtime.bf16_tile_model import block_fixed

    from hardware.rtl.layer_seq import END, LIN, Op

    rng = np.random.default_rng(8)
    vectors = [
        rng.standard_normal(24) * 2.0 ** rng.integers(-40, 40, 24),
        np.array([1.0, -1.0, 0.5, 2.0**-31, 3 * 2.0**-32, -(2.0**-32), 0.0, -0.0] * 3),
        np.array([np.nextafter(2.0, 0)] + [1e-310, -5e-324] + [0.0] * 21),  # clip, subnormal
        np.zeros(24),
    ]  # (a subnormal largest value is outside block_fixed's range: its scale underflows)
    rows = 6
    dut = LayerSeq(16, 32, 2, 1, 8, 1, n_max=4, vdepth=64, wdepth=64, pdepth=8, ldepth=8)
    seen = []

    async def tb(c):
        async def write(we, a, d, addr, val):
            c.set(we, 1)
            c.set(a, addr)
            c.set(d, val)
            await c.tick()
            c.set(we, 0)

        await write(
            dut.p_we, dut.p_addr, dut.p_data, 0, Op(LIN, a=0, n=24, c=32, m=rows, w=3).word()
        )
        await write(dut.p_we, dut.p_addr, dut.p_data, 1, Op(END).word())
        await write(dut.l_we, dut.l_addr, dut.l_data, 3, -133)
        for x in vectors:
            for k, v in enumerate(x):
                await write(dut.host_we, dut.host_addr, dut.host_wdata, k, _bits(v))
            c.set(dut.start, 1)
            await c.tick()
            c.set(dut.start, 0)
            words, exp = [], None
            f32 = (rng.standard_normal(rows) * 2.0 ** rng.integers(-20, 20, rows)).astype(
                np.float32
            )
            f32[0] = 0.0
            c.set(dut.lin_ready, 1)
            while not c.get(dut.done):
                valid, last = c.get(dut.lin_valid), c.get(dut.lin_last)
                if valid:
                    words.append(c.get(dut.lin_data))
                    exp = c.get(dut.lin_exp)
                await c.tick()
                if valid and last:
                    for v in f32.view(np.uint32):
                        c.set(dut.res_data, int(v))
                        c.set(dut.res_valid, 1)
                        await c.tick()
                    c.set(dut.res_valid, 0)
            await c.tick()
            back = []
            for k in range(rows):
                c.set(dut.host_addr, 32 + k)
                await c.tick()
                back.append(c.get(dut.host_rdata))
            seen.append((words, exp, f32, np.array(back, dtype=np.uint64)))

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    for x, (words, exp, f32, back) in zip(vectors, seen, strict=True):
        q, scale = block_fixed(x)
        got = np.array(words, dtype=np.uint32).view(np.int32)
        np.testing.assert_array_equal(got, q)
        assert 2.0**exp == scale, (exp, scale)
        want = f32.astype(np.float64) * 2.0 ** (exp - 133)
        np.testing.assert_array_equal(back, want.view(np.uint64))


@pytest.mark.parametrize("split,n", [(2, 24), (4, 40), (2, 16)])
def test_a_k_split_linear_goes_out_in_parts_on_one_scale(split, n):
    """LayerSeq(k_split=S): a linear's input leaves as S parts of L = 8 ceil(n / 8S) words, a
    beat carrying word k of each part -- part p's word k the input's word p L + k, 0 past n
    (the vector memory there holds other values) -- every part on the whole vector's one
    scale (block_fixed of the whole input); the results come back as unsplit."""
    from railnet.runtime.bf16_tile_model import block_fixed

    from hardware.rtl.layer_seq import END, LIN, Op

    rng = np.random.default_rng(40 + split + n)
    x = rng.standard_normal(n) * 2.0 ** rng.integers(-30, 30, n)
    rows = 6
    length = -(-n // (8 * split)) * 8
    dut = LayerSeq(16, 32, 2, 1, 8, 1, n_max=4, vdepth=128, wdepth=64, pdepth=8, ldepth=8,
                   k_split=split)  # fmt: skip
    beats, seen = [], {}
    f32 = (rng.standard_normal(rows) * 2.0 ** rng.integers(-20, 20, rows)).astype(np.float32)

    async def tb(c):
        async def write(we, a, d, addr, val):
            c.set(we, 1)
            c.set(a, addr)
            c.set(d, val)
            await c.tick()
            c.set(we, 0)

        await write(dut.p_we, dut.p_addr, dut.p_data, 0,
                    Op(LIN, a=0, n=n, c=96, m=rows, w=3).word())  # fmt: skip
        await write(dut.p_we, dut.p_addr, dut.p_data, 1, Op(END).word())
        await write(dut.l_we, dut.l_addr, dut.l_data, 3, -133)
        for k, v in enumerate(x):
            await write(dut.host_we, dut.host_addr, dut.host_wdata, k, _bits(v))
        for k in range(n, split * length):  # past the input: values that must not go out
            await write(dut.host_we, dut.host_addr, dut.host_wdata, k, _bits(1e300))
        c.set(dut.start, 1)
        await c.tick()
        c.set(dut.start, 0)
        c.set(dut.lin_ready, 1)
        while not c.get(dut.done):
            valid, last = c.get(dut.lin_valid), c.get(dut.lin_last)
            if valid:
                beats.append(c.get(dut.lin_data))
                seen["exp"] = c.get(dut.lin_exp)
            await c.tick()
            if valid and last:
                for v in f32.view(np.uint32):
                    c.set(dut.res_data, int(v))
                    c.set(dut.res_valid, 1)
                    await c.tick()
                c.set(dut.res_valid, 0)
        await c.tick()
        back = []
        for k in range(rows):
            c.set(dut.host_addr, 96 + k)
            await c.tick()
            back.append(c.get(dut.host_rdata))
        seen["back"] = np.array(back, dtype=np.uint64)

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    assert len(beats) == length
    q, scale = block_fixed(x)
    want = np.zeros(split * length, dtype=np.int64)
    want[:n] = q
    got = np.array([[(b >> (32 * p)) & 0xFFFFFFFF for b in beats] for p in range(split)],
                   dtype=np.uint32).view(np.int32).reshape(-1)  # fmt: skip
    np.testing.assert_array_equal(got, want)
    assert 2.0 ** seen["exp"] == scale
    back_want = f32.astype(np.float64) * 2.0 ** (seen["exp"] - 133)
    np.testing.assert_array_equal(seen["back"], back_want.view(np.uint64))


@pytest.mark.parametrize("res_words,raw,c", [(1, True, 32), (8, False, 35), (8, True, 37)])
def test_results_r_a_beat_and_raw_ones_land_where_they_belong(res_words, raw, c):
    """The results come back ``res_words`` a beat (the last beat short) and are written the
    same cycle across two vmem rows when ``c`` is not a row's first word; a raw linear (the
    top-k unit's words) keeps them as they came and writes its power of two -- a negative
    number, sign-extended to 64 bits -- after them."""
    from hardware.rtl.layer_seq import END, LIN, Op

    rng = np.random.default_rng(9 + c)
    rows = 13
    x = rng.standard_normal(24)
    f32 = (rng.standard_normal(rows) * 2.0 ** rng.integers(-20, 20, rows)).astype(np.float32)
    dut = LayerSeq(16, 32, 2, 1, 8, 1, n_max=4, vdepth=64, wdepth=64, pdepth=8, ldepth=8,
                   res_words=res_words)  # fmt: skip
    out = {}

    async def tb(t):
        async def write(we, a, d, addr, val):
            t.set(we, 1)
            t.set(a, addr)
            t.set(d, val)
            await t.tick()
            t.set(we, 0)

        op = Op(LIN, a=0, n=24, c=c, m=rows, w=3, aux=int(raw))
        await write(dut.p_we, dut.p_addr, dut.p_data, 0, op.word())
        await write(dut.p_we, dut.p_addr, dut.p_data, 1, Op(END).word())
        await write(dut.l_we, dut.l_addr, dut.l_data, 3, -133)
        for k, v in enumerate(x):
            await write(dut.host_we, dut.host_addr, dut.host_wdata, k, _bits(v))
        t.set(dut.start, 1)
        await t.tick()
        t.set(dut.start, 0)
        t.set(dut.lin_ready, 1)
        bits = f32.view(np.uint32)
        while not t.get(dut.done):
            valid, last = t.get(dut.lin_valid), t.get(dut.lin_last)
            if valid:
                out["exp"] = t.get(dut.lin_exp)
            await t.tick()
            if valid and last:
                for r0 in range(0, rows, res_words):
                    beat = bits[r0 : r0 + res_words]
                    t.set(dut.res_data, sum(int(b) << (32 * i) for i, b in enumerate(beat)))
                    t.set(dut.res_keep, (1 << beat.size) - 1)
                    t.set(dut.res_valid, 1)
                    await t.tick()
                t.set(dut.res_valid, 0)
        await t.tick()
        back = []
        for k in range(rows + 2):
            t.set(dut.host_addr, c + k)
            await t.tick()
            back.append(t.get(dut.host_rdata))
        out["back"] = back

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    back = np.array(out["back"], dtype=np.uint64)
    if raw:
        np.testing.assert_array_equal(back[:rows], f32.view(np.uint32).astype(np.uint64))
        assert int(back[rows : rows + 1].view(np.int64)[0]) == out["exp"] - 133
    else:
        want = f32.astype(np.float64) * 2.0 ** (out["exp"] - 133)
        np.testing.assert_array_equal(back[:rows], want.view(np.uint64))
    assert back[rows + 1] == 0 and (raw or back[rows] == 0)  # nothing past them


def test_gemma3_1b_program_fits_the_instruction_word():
    """Gemma3 1B's whole decode step, LM head and top-k included: every field of every
    instruction fits its width (its 26 layers' norm scales alone are 134,272 wmem words)."""
    L, K = 26, 8
    lay = Gemma3Layout(1152, 6912, 4, 1, 256, L, topk=K)
    windows = [None if (b + 1) % 6 == 0 else 512 for b in range(L)]
    prog = gemma3_program(lay, 256**-0.5, windows, head_id=L * len(ROLES))
    words = [op.word() for op in prog]
    assert lay.wwords == 134_272 and len(words) == 523
    assert all(0 <= w < 1 << INSTR_W for w in words)
