"""Batched decoding on the card's own sequencer: B sequences, one weight pass a linear.

``LayerCardTop`` on a batched card (``batch`` = B, results eight a beat): the layer sequencer
holds B sequences -- each its own vmem, KV slots and position -- runs every instruction but a
linear for each in turn, and dispatches each linear once for all of them: their inputs out
of its port B words a beat (word i of every sequence), the card's wide activation port
taking an input's B activations at once, the results back token by token into each
sequence's vector, the LM head's through a top-k unit a token. Every sequence's hidden
state, final norm and top-k words must be the host's -- each sequence decoded alone on the
host with the card's arithmetic -- token after token, and no host transaction in a step.
"""

from __future__ import annotations

import shutil

import numpy as np
import pytest

pytest.importorskip("amaranth")

from hardware.rtl.cosim import RtlSimBridge  # noqa: E402
from hardware.rtl.layer_card import dispatch_word, tab_word  # noqa: E402
from hardware.rtl.layer_seq import ROLES, Gemma3Layout, gemma3_program  # noqa: E402
from hardware.rtl.test_layer_seq import TINY, _bits  # noqa: E402
from tests.hardware.test_layer_card import tiny  # noqa: E402, F401 (the fixture)


@pytest.mark.parametrize(
    ("B", "units", "sim"),
    [(2, 1, "amaranth"), (1, 1, "amaranth"), (2, 2, "amaranth"), (4, 2, "amaranth"),
     (2, 2, "verilator-kv"), (2, 2, "amaranth-lanes"), (4, 2, "amaranth-lanes")],
)  # fmt: skip
def test_sequences_decoded_together_are_each_the_hosts(tiny, B, units, sim):  # noqa: F811
    """B = 2: two sequences decoded together; B = 1 the same card one sequence at a time,
    the cycles a step to compare (the test prints both). ``units`` = 2: two layer units side
    by side (``LayerSeqArray``), B / 2 sequences each, meeting at every linear -- each
    sequence's bits the same, the layer math of the batch's halves at once. ``verilator-kv``:
    the card compiled by Verilator with every unit's KV cache in card memory on the weights'
    one port (CardMemory, the batch's slots) -- the whole path, card memory 12 cycles away.
    ``amaranth-lanes``: the card's results a stream a unit (``result_lanes`` = units): a beat
    carries every unit's token's eight words, each unit taking its own the same cycle."""
    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
    from railnet.runtime.pcie import TOPK_ID_W, RailNetPCIeDriver
    from railnet.runtime.transformer import RailNetModel
    from railnet.transformer import rms_norm, rope_cos_sin

    src, out, rails = tiny
    model = RailNetModel.load(str(out))
    emu = Bf16wCardEmulator(str(src))
    model.attach_card(emu)
    ctx = model.ctx
    L = model.n_layers
    K = 4
    windows = [ctx.attn_window(b) for b in range(L)]
    lay = Gemma3Layout(ctx.hidden, TINY["intermediate_size"], ctx.heads, ctx.kv_heads,
                       ctx.head_dim, L, topk=K)  # fmt: skip
    head = model.lm_head_linear()
    head_id = L * len(ROLES)
    prog = gemma3_program(lay, ctx.q_scale, windows, head_id=head_id)
    # each sequence its own tokens; the host decodes each alone (its linears on the emulator)
    tokens = [[3, 1, 4], [2, 7, 1], [5, 9, 2], [6, 5, 3]][:B]
    want, want_hn, want_top = [], [], []
    for seq_tokens in tokens:
        caches: list = [None] * L
        w, w_hn, w_top = [], [], []
        for pos, t in enumerate(seq_tokens):
            h, _ = model.run_layers(model.embed([t]), caches, pos, backend="card")
            w.append(h[0].copy())
            hn = rms_norm(h[-1:], model._final_norm, ctx)[0]
            w_hn.append(hn.copy())
            w_top.append(emu.lm_head_topk(model._lm_head.name, hn[None], K))
        want.append(w)
        want_hn.append(w_hn)
        want_top.append(w_top)

    vdepth = 512
    seq = dict(hidden=ctx.hidden, inter=TINY["intermediate_size"], heads=ctx.heads,
               kv_heads=ctx.kv_heads, head_dim=ctx.head_dim, layers=L, n_max=4,
               vdepth=vdepth, wdepth=256, pdepth=64)  # fmt: skip
    if units > 1:
        seq["units"] = units
    card = dict(datapath="bf16w", lanes=3, num_tiles=4, rails=rails, codebook_depth=512,
                resident_words=4096, x_depth=128, prog_words=8192, topk=K, result_words=8,
                batch=B)  # fmt: skip
    if B == 1:  # (the batched card's wide port and token tags exist only batched)
        card.pop("batch")
    if sim == "amaranth-lanes":
        card["result_lanes"] = units
    if sim == "verilator-kv":
        if shutil.which("verilator") is None:
            pytest.skip("verilator is not installed")
        from hardware.rtl.verilator_sim import VerilatorBridge

        kv = dict(word_w=512, kv_base=1 << 20, windows=windows)
        bridge = VerilatorBridge(layer_seq=seq, kv_memory=kv, **card)
    else:
        bridge = RtlSimBridge(max_wait_cycles=200_000, layer_seq=seq, **card)
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        caps = drv.hw_caps()
        assert caps["batch"] == B and caps["layer_sequencer"]
        writes, bubbles, tab, offsets = [], [], [], []
        order = [model._linears[b][role] for b in range(L) for role in ROLES] + [head]
        for compiled in order:
            drv.load_resident(compiled)
        for n, compiled in enumerate(order):
            d = drv.resident_dispatch(compiled, topk=n == len(order) - 1)
            tab.append(tab_word(len(writes), len(d["writes"]), len(bubbles),
                                len(d["bubbles"]), d["beats"]))  # fmt: skip
            writes += [dispatch_word(o, v) for o, v in d["writes"]]
            bubbles += d["bubbles"]
            offsets.append(d["exp_offset"] & 0xFFFF)
        bridge.seq_write("t0", enumerate(tab))
        bridge.seq_write("t1", enumerate(writes))
        bridge.seq_write("t2", enumerate(bubbles))
        bridge.seq_write("l", enumerate(offsets))
        norms = []
        for b in range(L):
            for name in (*lay.norms, "q_norm", "k_norm"):
                w = model._norms[b][name]
                scale = (1.0 + w) if ctx.norm_offset != 0.0 else w
                norms += [(lay.w(b, name) + k, _bits(s))
                          for k, s in enumerate(np.asarray(scale, dtype=np.float64))]  # fmt: skip
        final = (1.0 + model._final_norm) if ctx.norm_offset != 0.0 else model._final_norm
        norms += [(lay.w(None, "final") + k, _bits(s))
                  for k, s in enumerate(np.asarray(final, dtype=np.float64))]  # fmt: skip
        bridge.seq_write("w", norms)
        bridge.seq_write("p", [(k, op.word()) for k, op in enumerate(prog)])

        got, got_hn, got_top, cycles = [], [], [], []
        for pos in range(len(tokens[0])):
            vec = []
            for sq in range(B):  # each sequence's embedding and rotary tables, in its vmem
                base = sq * vdepth
                emb = model.embed([tokens[sq][pos]])[0]
                vec += [(base + lay.v["h"] + k, _bits(x)) for k, x in enumerate(emb)]
                for key, rb in (("rope_local", ctx.rope_local_base),
                                ("rope_global", ctx.rope_global_base)):  # fmt: skip
                    cos, sin = rope_cos_sin(np.array([pos]), ctx, base=rb)
                    table = np.concatenate([cos[0], sin[0]])
                    vec += [(base + lay.v[key] + k, _bits(x)) for k, x in enumerate(table)]
            bridge.seq_write("host", vec)
            w0 = bridge.csr_writes + bridge.csr_reads + bridge.beats_in + bridge.beats_out
            cycles.append(bridge.seq_run([pos] * B))
            assert bridge.csr_writes + bridge.csr_reads + bridge.beats_in + bridge.beats_out == w0
            row = []
            for sq in range(B):
                base = sq * vdepth
                h = bridge.seq_read([base + lay.v["h"] + k for k in range(ctx.hidden)])
                hf = bridge.seq_read([base + lay.v["hf"] + k for k in range(ctx.hidden)])
                top = bridge.seq_read([base + lay.v["top"] + k for k in range(2 * K + 1)])
                row.append((np.array(h, dtype=np.uint64), np.array(hf, dtype=np.uint64), top))
            got.append([r[0] for r in row])
            got_hn.append([r[1] for r in row])
            got_top.append([r[2] for r in row])
        written = bridge.dram_writes if sim == "verilator-kv" else None
    finally:
        bridge.close()
    assert written is None or written > 0  # the keys and values went to card memory
    for pos in range(len(tokens[0])):
        for sq in range(B):
            msg = f"sequence {sq}, pos {pos}"
            np.testing.assert_array_equal(got[pos][sq], want[sq][pos].view(np.uint64), msg)
            np.testing.assert_array_equal(got_hn[pos][sq], want_hn[sq][pos].view(np.uint64), msg)
            words = np.array(got_top[pos][sq][: 2 * K], dtype=np.uint64).astype(np.uint32)
            scale = int(np.array(got_top[pos][sq][2 * K], dtype=np.uint64).view(np.int64))
            ids = (words[0::2] & ((1 << TOPK_ID_W) - 1)).astype(np.int64)
            vals = words[1::2].view(np.float32).astype(np.float64) * 2.0**scale
            np.testing.assert_array_equal(ids, want_top[sq][pos][0][0], msg)
            np.testing.assert_array_equal(vals, want_top[sq][pos][1][0], msg)
    print(f"cycles a step, {B} sequence(s) on {units} layer unit(s), {sim}:", cycles)


@pytest.mark.parametrize("sim", ["amaranth", "verilator-kv-units"])
def test_a_prompt_prefilled_B_tokens_a_weight_pass_is_the_hosts(tiny, sim):  # noqa: F811
    """Prefill on the card: a prompt's tokens B = 2 at a time through the batched card, the
    program's KVW and ATTN with n = 1 (``gemma3_program(prefill=True)``) -- each token its
    own position and vmem, every key in the one sequence's slots, a token attending only to
    the keys up to its own -- then a decode step the same way (both lanes the same token, as
    a prompt of odd length pads its last pass). Every position's hidden state and final norm
    are the host's token-by-token decode, bit for bit -- the five-token prompt in three
    weight passes (each linear dispatched once for two tokens) instead of five."""
    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
    from railnet.runtime.pcie import RailNetPCIeDriver
    from railnet.runtime.transformer import RailNetModel
    from railnet.transformer import rms_norm, rope_cos_sin

    B = 2  # noqa: N806
    src, out, rails = tiny
    model = RailNetModel.load(str(out))
    emu = Bf16wCardEmulator(str(src))
    model.attach_card(emu)
    ctx = model.ctx
    L = model.n_layers
    K = 4
    windows = [ctx.attn_window(b) for b in range(L)]
    lay = Gemma3Layout(ctx.hidden, TINY["intermediate_size"], ctx.heads, ctx.kv_heads,
                       ctx.head_dim, L, topk=K)  # fmt: skip
    head = model.lm_head_linear()
    prog = gemma3_program(lay, ctx.q_scale, windows, head_id=L * len(ROLES), prefill=True)
    tokens = [3, 1, 4, 1, 5, 9]  # a prompt of five, then a decode step
    caches: list = [None] * L
    want, want_hn = [], []
    for pos, t in enumerate(tokens):  # the host: one token at a time
        h, _ = model.run_layers(model.embed([t]), caches, pos, backend="card")
        want.append(h[0].copy())
        want_hn.append(rms_norm(h[-1:], model._final_norm, ctx)[0].copy())
    passes = [(0, 1), (2, 3), (4, 4), (5, 5)]  # the last two: one token each, padded

    vdepth = 512
    seq = dict(hidden=ctx.hidden, inter=TINY["intermediate_size"], heads=ctx.heads,
               kv_heads=ctx.kv_heads, head_dim=ctx.head_dim, layers=L, n_max=8,
               vdepth=vdepth, wdepth=256, pdepth=64)  # fmt: skip
    card = dict(datapath="bf16w", lanes=3, num_tiles=4, rails=rails, codebook_depth=512,
                resident_words=4096, x_depth=128, prog_words=8192, topk=K, result_words=8,
                batch=B)  # fmt: skip
    if sim == "verilator-kv-units":  # the pass's two tokens on two layer units, their keys
        # in the one sequence's slots in card memory (kv_shared), each attention started once
        # both are written (attn_go)
        if shutil.which("verilator") is None:
            pytest.skip("verilator is not installed")
        from hardware.rtl.verilator_sim import VerilatorBridge

        seq["units"] = 2
        bridge = VerilatorBridge(layer_seq=seq, kv_memory=dict(word_w=512, kv_base=1 << 20,
                                                               windows=windows), **card)  # fmt: skip
    else:
        bridge = RtlSimBridge(max_wait_cycles=200_000, layer_seq=seq, **card)
    got, got_hn = {}, {}
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        writes, bubbles, tab, offsets = [], [], [], []
        order = [model._linears[b][role] for b in range(L) for role in ROLES] + [head]
        for compiled in order:
            drv.load_resident(compiled)
        for n, compiled in enumerate(order):
            d = drv.resident_dispatch(compiled, topk=n == len(order) - 1)
            tab.append(tab_word(len(writes), len(d["writes"]), len(bubbles),
                                len(d["bubbles"]), d["beats"]))  # fmt: skip
            writes += [dispatch_word(o, v) for o, v in d["writes"]]
            bubbles += d["bubbles"]
            offsets.append(d["exp_offset"] & 0xFFFF)
        bridge.seq_write("t0", enumerate(tab))
        bridge.seq_write("t1", enumerate(writes))
        bridge.seq_write("t2", enumerate(bubbles))
        bridge.seq_write("l", enumerate(offsets))
        norms = []
        for b in range(L):
            for name in (*lay.norms, "q_norm", "k_norm"):
                w = model._norms[b][name]
                scale = (1.0 + w) if ctx.norm_offset != 0.0 else w
                norms += [(lay.w(b, name) + k, _bits(s))
                          for k, s in enumerate(np.asarray(scale, dtype=np.float64))]  # fmt: skip
        final = (1.0 + model._final_norm) if ctx.norm_offset != 0.0 else model._final_norm
        norms += [(lay.w(None, "final") + k, _bits(s))
                  for k, s in enumerate(np.asarray(final, dtype=np.float64))]  # fmt: skip
        bridge.seq_write("w", norms)
        bridge.seq_write("p", [(k, op.word()) for k, op in enumerate(prog)])
        for ps in passes:
            vec = []
            for s, pos in enumerate(ps):  # token s of the pass: its embedding and rotary
                base = s * vdepth
                emb = model.embed([tokens[pos]])[0]
                vec += [(base + lay.v["h"] + k, _bits(x)) for k, x in enumerate(emb)]
                for key, rb in (("rope_local", ctx.rope_local_base),
                                ("rope_global", ctx.rope_global_base)):  # fmt: skip
                    cos, sin = rope_cos_sin(np.array([pos]), ctx, base=rb)
                    table = np.concatenate([cos[0], sin[0]])
                    vec += [(base + lay.v[key] + k, _bits(x)) for k, x in enumerate(table)]
            bridge.seq_write("host", vec)
            bridge.seq_run(list(ps))
            for s, pos in enumerate(ps):
                base = s * vdepth
                got[pos] = np.array(
                    bridge.seq_read([base + lay.v["h"] + k for k in range(ctx.hidden)]), np.uint64
                )
                got_hn[pos] = np.array(
                    bridge.seq_read([base + lay.v["hf"] + k for k in range(ctx.hidden)]), np.uint64
                )
    finally:
        bridge.close()
    for pos in range(len(tokens)):
        np.testing.assert_array_equal(got[pos], want[pos].view(np.uint64), f"pos {pos}")
        np.testing.assert_array_equal(got_hn[pos], want_hn[pos].view(np.uint64), f"pos {pos}")
