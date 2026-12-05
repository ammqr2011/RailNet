"""hardware/rtl/layer_seq_array.py: P layer units side by side, B / P sequences each.

``LayerSeqArray`` behind a batched sequencer's ports: every sequence's hidden state is the
host's -- each sequence decoded alone -- token after token, whichever unit runs it; the
units meet at each linear (one beat of every sequence's word) and run apart in between. With
``kv_port`` their KV caches share one card-memory port (CardMemory, the batch's slots),
with a weight fetch reading through it all along; without, each unit keeps its own. A
prompt prefilled over the units (their caches in card memory) gives every position's bits.
"""

from __future__ import annotations

import numpy as np
import pytest
from amaranth.sim import Simulator

from hardware.rtl.layer_seq import ROLES, Gemma3Layout, gemma3_program
from hardware.rtl.layer_seq_array import LayerSeqArray
from hardware.rtl.test_layer_seq import WIDE_HEADS, _bits, wide_heads  # noqa: F401 (fixture)


def _model(compiled):
    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
    from railnet.runtime.transformer import RailNetModel

    src, out = compiled
    model = RailNetModel.load(str(out))
    emu = Bf16wCardEmulator(str(src))
    model.attach_card(emu)
    return model, emu


def _host(model, tokens):
    """The host's hidden state after each token of one sequence, decoded alone."""
    caches: list = [None] * model.n_layers
    want = []
    for pos, t in enumerate(tokens):
        h, _ = model.run_layers(model.embed([t]), caches, pos, backend="card")
        want.append(h[0].copy())
    return want


def _run_array(model, emu, units, batch, kv, passes, prefill=False):
    """Runs ``passes`` -- each a list of (token, position) a sequence of the batch -- on a
    LayerSeqArray, its linears answered by the exact card's arithmetic; returns each pass's
    hidden states (a sequence's vmem ``h``) as float64 bits."""
    from railnet.runtime.bf16_tile_model import rail_scale_exp
    from railnet.runtime.bf16w_card_emulator import exact_linear_f32, exponent_range
    from railnet.runtime.transformer import _weight_name
    from railnet.transformer import rope_cos_sin

    cfg = WIDE_HEADS
    ctx = model.ctx
    L = model.n_layers
    windows = [ctx.attn_window(b) for b in range(L)]
    lay = Gemma3Layout(ctx.hidden, cfg["intermediate_size"], ctx.heads, ctx.kv_heads,
                       ctx.head_dim, L)  # fmt: skip
    prog = gemma3_program(lay, ctx.q_scale, windows, prefill=prefill)
    vdepth = max(512, 1 << (lay.vwords - 1).bit_length())
    wdepth = max(256, 1 << (lay.wwords - 1).bit_length())
    dut = LayerSeqArray(units, batch, hidden=ctx.hidden, inter=cfg["intermediate_size"],
                        heads=ctx.heads, kv_heads=ctx.kv_heads, head_dim=ctx.head_dim,
                        layers=L, n_max=8, vdepth=vdepth, wdepth=wdepth, pdepth=64,
                        attn_lanes=2, kv_port=kv)  # fmt: skip

    def card_linear(lid, q=None):
        """The exact Stage B's float32 results for block-fixed integers q, and the linear's
        exponent offset."""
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

    got: list = []

    async def tb(sim):
        async def write(we, addr, data, a, v):
            sim.set(we, 1)
            sim.set(addr, a)
            sim.set(data, v)
            await sim.tick()
            sim.set(we, 0)

        for b in range(L):
            for name in (*lay.norms, "q_norm", "k_norm"):
                w = model._norms[b][name]
                scale = (1.0 + w) if ctx.norm_offset != 0.0 else w
                for k, s in enumerate(np.asarray(scale, dtype=np.float64)):
                    await write(dut.w_we, dut.w_addr, dut.w_data, lay.w(b, name) + k, _bits(s))
        for k, op in enumerate(prog):
            await write(dut.p_we, dut.p_addr, dut.p_data, k, op.word())
        for lid in range(L * len(ROLES)):
            await write(dut.l_we, dut.l_addr, dut.l_data, lid, card_linear(lid)[1])
        for pas in passes:
            for s, (token, pos) in enumerate(pas):  # each sequence's embedding and rotary
                base = s * vdepth
                for k, x in enumerate(model.embed([token])[0]):
                    await write(dut.host_we, dut.host_addr, dut.host_wdata,
                                base + lay.v["h"] + k, _bits(x))  # fmt: skip
                for key, rb in (("rope_local", ctx.rope_local_base),
                                ("rope_global", ctx.rope_global_base)):  # fmt: skip
                    cos, sin = rope_cos_sin(np.array([pos]), ctx, base=rb)
                    for k, x in enumerate(np.concatenate([cos[0], sin[0]])):
                        await write(dut.host_we, dut.host_addr, dut.host_wdata,
                                    base + lay.v[key] + k, _bits(x))  # fmt: skip
            sim.set(dut.pos, sum(pos << (16 * s) for s, (_, pos) in enumerate(pas)))
            sim.set(dut.start, 1)
            await sim.tick()
            sim.set(dut.start, 0)
            sim.set(dut.lin_ready, 1)
            beats, n = [], 0
            while not sim.get(dut.done):
                valid, last = sim.get(dut.lin_valid), sim.get(dut.lin_last)
                if valid:
                    beats.append(sim.get(dut.lin_data))
                    lid, rows = sim.get(dut.lin_id), sim.get(dut.lin_rows)
                await sim.tick()
                n += 1
                assert n < 400_000, "the program did not finish"
                if valid and last:  # every sequence's results, token by token
                    for s in range(batch):
                        q = np.array([(b >> (32 * s)) & 0xFFFFFFFF for b in beats],
                                     dtype=np.uint32).view(np.int32).astype(np.int64)  # fmt: skip
                        f32 = card_linear(lid, q)[0]
                        assert f32.size == rows
                        for v in f32.view(np.uint32):
                            sim.set(dut.res_data, int(v))
                            sim.set(dut.res_user, s)
                            sim.set(dut.res_valid, 1)
                            await sim.tick().until(dut.res_ready)
                    sim.set(dut.res_valid, 0)
                    beats = []
            await sim.tick()
            row = []
            for s in range(batch):
                h = []
                for k in range(ctx.hidden):
                    sim.set(dut.host_addr, s * vdepth + lay.v["h"] + k)
                    await sim.tick()
                    h.append(sim.get(dut.host_rdata))
                row.append(np.array(h, dtype=np.uint64))
            got.append(row)

    top, add, check = dut, None, None
    if kv:  # the batch's caches and a weight fetch on one card-memory port
        from hardware.rtl.test_layer_seq import _shared_memory

        top, add, check = _shared_memory(dut, dict(latency=20, ready_p=0.6, seed=7))
    sim = Simulator(top)
    sim.add_clock(1e-6)
    if add:
        add(sim)
    sim.add_testbench(tb)
    sim.run()
    if check:
        check()
    return got


@pytest.mark.parametrize(("batch", "units", "kv"), [(2, 2, True), (4, 2, True), (2, 2, False)])
def test_layer_units_side_by_side_give_each_sequence_the_hosts_bits(wide_heads, batch, units, kv):  # noqa: F811
    model, emu = _model(wide_heads)
    # each sequence its own tokens, past the local layer's window; the host decodes each alone
    tokens = [[3, 1, 4, 1], [2, 7, 1, 8], [5, 9, 2, 6], [6, 5, 3, 5]][:batch]
    want = [_host(model, t) for t in tokens]
    passes = [[(tokens[s][pos], pos) for s in range(batch)] for pos in range(len(tokens[0]))]
    got = _run_array(model, emu, units, batch, kv, passes)
    for pos in range(len(tokens[0])):
        for s in range(batch):
            np.testing.assert_array_equal(got[pos][s], want[s][pos].view(np.uint64),
                                          err_msg=f"sequence {s}, pos {pos}")  # fmt: skip


def test_a_prompt_prefilled_over_two_layer_units_is_the_hosts(wide_heads):  # noqa: F811
    """Prefill over two units, their caches in card memory: a pass's two tokens on two units,
    each writing its key into the one sequence's slots (kv_shared) and starting its attention
    only once the other has written its own (attn_go) -- the second token attends to the
    first's key, written by the other unit. Then a decode step (both units the same token, as
    a prompt of odd length pads its last pass). Every position's hidden state is the host's
    token-by-token decode."""
    model, emu = _model(wide_heads)
    tokens = [3, 1, 4, 1, 5, 9]  # a prompt of five (past the local window of 3), a decode step
    want = _host(model, tokens)
    pairs = [(0, 1), (2, 3), (4, 4), (5, 5)]
    passes = [[(tokens[p], p) for p in pair] for pair in pairs]
    got = _run_array(model, emu, 2, 2, True, passes, prefill=True)
    for k, pair in enumerate(pairs):
        for s, pos in enumerate(pair):
            np.testing.assert_array_equal(got[k][s], want[pos].view(np.uint64),
                                          err_msg=f"pass {k}, position {pos}")  # fmt: skip


def test_the_array_refuses_what_it_cannot_split():
    seq = dict(hidden=16, inter=32, heads=2, kv_heads=1, head_dim=8, layers=2, n_max=4)
    with pytest.raises(ValueError, match="units"):
        LayerSeqArray(2, 3, **seq)
    with pytest.raises(ValueError, match="units"):
        LayerSeqArray(1, 2, **seq)
