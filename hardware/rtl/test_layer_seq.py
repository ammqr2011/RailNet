"""hardware/rtl/layer_seq.py: a Gemma3 model's layers run on the layer unit's sequencer give
the host's hidden state bit for bit, token after token (its KV cache on the card)."""

import numpy as np
import pytest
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


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from railnet.compiler.model import compile_model

    root = tmp_path_factory.mktemp("layer_seq")
    saved = dict(e2e.CFG)
    e2e.CFG.update(TINY)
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


def test_the_layers_on_the_sequencer_are_the_hosts(tiny):
    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
    from railnet.runtime.transformer import RailNetModel, _weight_name
    from railnet.transformer import rope_cos_sin

    src, out = tiny
    model = RailNetModel.load(str(out))
    emu = Bf16wCardEmulator(str(src))
    model.attach_card(emu)
    ctx = model.ctx
    L = model.n_layers
    windows = [ctx.attn_window(b) for b in range(L)]
    assert windows == [3, None]
    lay = Gemma3Layout(ctx.hidden, TINY["intermediate_size"], ctx.heads, ctx.kv_heads,
                       ctx.head_dim, L)  # fmt: skip
    prog = gemma3_program(lay, ctx.q_scale, windows)
    tokens = [3, 1, 4, 1, 5, 9]
    dut = LayerSeq(ctx.hidden, TINY["intermediate_size"], ctx.heads, ctx.kv_heads,
                   ctx.head_dim, L, n_max=8, vdepth=512, wdepth=256, pdepth=64)  # fmt: skip
    assert lay.vwords <= dut.vdepth and lay.wwords <= dut.wdepth and len(prog) <= dut.pdepth
    # the host, token by token
    caches: list = [None] * L
    want = []
    for pos, t in enumerate(tokens):
        h, _ = model.run_layers(model.embed([t]), caches, pos, backend="card")
        want.append(h[0].copy())
    got, cycles = [], []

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
                if valid and last:  # the card's linear, its results back a word a cycle
                    name = _weight_name(lid // len(ROLES), ROLES[lid % len(ROLES)])
                    x = np.array(words, dtype=np.uint64).view(np.float64)
                    y = np.asarray(emu.linear(name, x)).reshape(-1)
                    assert y.size == rows
                    words = []
                    for v in y:
                        ctx_.set(dut.res_data, _bits(v))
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

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    for pos in range(len(tokens)):
        np.testing.assert_array_equal(got[pos], want[pos].view(np.uint64), err_msg=f"pos {pos}")
    assert INSTR_W == 180 and len(prog) == 1 + 20 * L
    print("cycles a token (both layers, linears answered at once):", cycles)
