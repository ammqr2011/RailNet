"""hardware/rtl/layer_card.py: the layer sequencer on the resident exact card. Every linear of
a Gemma3 model's layers is dispatched by the card itself -- the driver's own register writes
for that layer (``resident_dispatch``), replayed by the card, its activations with the
two-lane tiles' bubbles, its results back into the sequencer -- and the hidden state after
both layers is the host's bit for bit, token after token, with no host step in a token. Then
the final norm and the LM head through the card's top-k unit: the host's greedy token, from
the card's k (id, value) words and the error bound (CardArgmax), at every token."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

import tests.exactness.test_end_to_end_runtime as e2e
from hardware.rtl.cosim import RtlSimBridge
from hardware.rtl.layer_card import dispatch_word, tab_word
from hardware.rtl.layer_seq import ROLES, Gemma3Layout, gemma3_program
from hardware.rtl.test_layer_seq import TINY, _bits


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from railnet.compiler.model import compile_model

    root = tmp_path_factory.mktemp("layer_card")
    saved = dict(e2e.CFG)
    e2e.CFG.update(TINY)
    try:
        src, _ = e2e._build_model(np.random.default_rng(3), root)
    finally:
        e2e.CFG.clear()
        e2e.CFG.update(saved)
    out = root / "compiled"
    report = compile_model(
        str(src),
        out_dir=str(out),
        rails=8,
        max_terms=3,
        max_iters=8,
        verbose=False,
        lm_head=True,
    )  # 8 rails: a few weights take three route terms, deferred by the two-lane tiles
    assert report["verdict"] == "PASS"
    return src, out, max(int(e["rails"]) for e in report["tensors"].values())


@pytest.mark.parametrize(
    "sim", ["amaranth", "verilator", "amaranth-wide", "verilator-kv", "amaranth-ksplit"]
)
def test_the_card_runs_a_whole_token_layers_linears_and_lm_head(tiny, sim):
    """``sim``: the card in Amaranth's simulator (on-chip card memory) or compiled by Verilator
    (card memory behind its external port, 12 cycles away) -- the same host bits either way.
    ``verilator-kv``: the KV cache in card memory as well, on the weights' one port
    (CardMemory): the sequencer writes each key and value there and the attention reads them
    back through it, between the weight fetch's reads. ``amaranth-ksplit``: a K-split card
    (two parts a row, RailNetTop k_split): the sequencer sends each linear's input as two
    parts a beat, every row summed by two tiles and rounded once.
    ``amaranth-wide``: the card's results eight a beat to the sequencer (and the LM head's
    into an eight-lane top-k unit), and each linear's codebook loaded under the one before
    (two banks; the dispatcher's tables swap and load, the first preloaded)."""
    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
    from railnet.runtime.card_lm_head import CardArgmax
    from railnet.runtime.pcie import TOPK_ID_W, RailNetPCIeDriver
    from railnet.runtime.transformer import RailNetModel
    from railnet.transformer import rms_norm, rope_cos_sin

    src, out, rails = tiny
    model = RailNetModel.load(str(out))
    emu = Bf16wCardEmulator(str(src))
    model.attach_card(emu)
    ctx = model.ctx
    L = model.n_layers
    windows = [ctx.attn_window(b) for b in range(L)]
    K = 4  # the card's top-k unit
    lay = Gemma3Layout(ctx.hidden, TINY["intermediate_size"], ctx.heads, ctx.kv_heads,
                       ctx.head_dim, L, topk=K)  # fmt: skip
    head = model.lm_head_linear()
    head_id = L * len(ROLES)
    prog = gemma3_program(lay, ctx.q_scale, windows, head_id=head_id)
    tokens = [3, 1, 4]
    caches: list = [None] * L
    want, want_hn, want_tok, want_top = [], [], [], []
    for pos, t in enumerate(tokens):  # the host, its linears on the exact card's emulator
        h, _ = model.run_layers(model.embed([t]), caches, pos, backend="card")
        want.append(h[0].copy())
        hn = rms_norm(h[-1:], model._final_norm, ctx)[0]
        want_hn.append(hn.copy())
        want_tok.append(model.next_token(h))  # the host's own LM head
        want_top.append(emu.lm_head_topk(model._lm_head.name, hn[None], K))

    seq = dict(hidden=ctx.hidden, inter=TINY["intermediate_size"], heads=ctx.heads,
               kv_heads=ctx.kv_heads, head_dim=ctx.head_dim, layers=L, n_max=4, vdepth=512,
               wdepth=256, pdepth=64)  # fmt: skip
    card = dict(datapath="bf16w", lanes=3, acc_lanes=2, defer_depth=2, num_tiles=4,
                rails=rails, codebook_depth=512, resident_words=4096, x_depth=128,
                prog_words=8192, topk=K)  # fmt: skip
    wide = sim == "amaranth-wide"
    if sim == "amaranth-ksplit":  # every route term a lane (two-lane tiles are not split)
        card = {k: v for k, v in card.items() if k not in ("acc_lanes", "defer_depth")}
        card["k_split"] = 2
    if wide:  # and the KV cache's values in 32 bits (AttnHead(v32): Gemma's v is a linear's)
        card |= dict(result_words=8, prog_overlap=True, codebook_banks=2)
        seq["kv_v32"] = True
    if sim in ("verilator", "verilator-kv"):
        if shutil.which("verilator") is None:
            pytest.skip("verilator is not installed")
        from hardware.rtl.verilator_sim import VerilatorBridge

        kv = dict(word_w=512, kv_base=1 << 20, windows=windows) if sim == "verilator-kv" else None
        bridge = VerilatorBridge(layer_seq=seq, kv_memory=kv, **card)
    else:
        bridge = RtlSimBridge(max_wait_cycles=200_000, layer_seq=seq, **card)
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        caps = drv.hw_caps()
        assert caps["act_w"] == 32 and caps["layer_sequencer"]
        # load every linear resident, as for the host's own dispatch; then the card's tables:
        # each linear's writes, bubbles and stream length, and its exponent offset
        writes, bubbles, tab, offsets = [], [], [], []
        order = [model._linears[b][role] for b in range(L) for role in ROLES] + [head]
        for compiled in order:  # the LM head's results go through the top-k unit
            drv.load_resident(compiled)
        for n, compiled in enumerate(order[:-1]):
            nxt = order[n + 1] if wide else None  # its codebook loads under this one
            d = drv.resident_dispatch(compiled, next_compiled=nxt)
            n_in, parts = int(compiled.in_features), int(card.get("k_split", 1))
            want_beats = n_in if parts == 1 else -(-n_in // (8 * parts)) * 8  # a part's
            assert d["beats"] == want_beats + len(d["bubbles"])
            tab.append(tab_word(len(writes), len(d["writes"]), len(bubbles),
                                len(d["bubbles"]), d["beats"]))  # fmt: skip
            writes += [dispatch_word(o, v) for o, v in d["writes"]]
            bubbles += d["bubbles"]
            offsets.append(d["exp_offset"] & 0xFFFF)
        # (after the LM head, the next token's first linear)
        d = drv.resident_dispatch(head, topk=True, next_compiled=order[0] if wide else None)
        assert d["rows"] == 2 * K
        tab.append(tab_word(len(writes), len(d["writes"]), len(bubbles), len(d["bubbles"]),
                            d["beats"]))  # fmt: skip
        writes += [dispatch_word(o, v) for o, v in d["writes"]]
        bubbles += d["bubbles"]
        offsets.append(d["exp_offset"] & 0xFFFF)
        assert len(tab) == head_id + 1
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
        if wide:  # the first linear's codebook, before the first token
            for offset, value in drv.resident_preload(order[0]):
                drv.write_csr(offset, value)
            assert caps["result_words"] == 8 and caps["prog_overlap"]

        got, got_hn, got_top, cycles, perfs = [], [], [], [], []
        for pos, t in enumerate(tokens):
            vec = [(lay.v["h"] + k, _bits(x)) for k, x in enumerate(model.embed([t])[0])]
            for key, base in (("rope_local", ctx.rope_local_base),
                              ("rope_global", ctx.rope_global_base)):  # fmt: skip
                cos, sin = rope_cos_sin(np.array([pos]), ctx, base=base)
                table = np.concatenate([cos[0], sin[0]])
                vec += [(lay.v[key] + k, _bits(x)) for k, x in enumerate(table)]
            bridge.seq_write("host", vec)
            w0 = bridge.csr_writes + bridge.csr_reads + bridge.beats_in + bridge.beats_out
            cycles.append(bridge.seq_run(pos))
            perf = bridge.seq_perf()  # the step's cycles and of them those in its linears
            assert 0 < perf["lin"] < perf["run"] <= cycles[-1]
            perfs.append(perf)
            # nothing went over the host's interface during the token
            assert bridge.csr_writes + bridge.csr_reads + bridge.beats_in + bridge.beats_out == w0
            if sim == "verilator" and pos == 0:
                # the step again (its embedding again; the same key and value rewritten), a
                # thousand cycles at a time: the same count, and where it was each time
                bridge.seq_write("host", vec)
                seen: list = []
                assert bridge.seq_run(pos, progress=seen.append, every=1000) == cycles[-1]
                assert len(seen) == (cycles[-1] - 1) // 1000
                assert all(a["run"] < b["run"] for a, b in zip(seen, seen[1:]))
                assert all(0 <= p["pc"] < len(prog) for p in seen)
                assert bridge.seq_perf() == perf
            h = bridge.seq_read([lay.v["h"] + k for k in range(ctx.hidden)])
            got.append(np.array(h, dtype=np.uint64))
            hf = bridge.seq_read([lay.v["hf"] + k for k in range(ctx.hidden)])
            got_hn.append(np.array(hf, dtype=np.uint64))
            got_top.append(bridge.seq_read([lay.v["top"] + k for k in range(2 * K + 1)]))
        assert not drv.read_csr(0x04) & 0x20  # REG_STATUS bit 5: no deferred-term overflow
        if sim == "verilator-kv":  # every key and value chunk written to card memory
            per_token = 2 * L * ctx.kv_heads * (ctx.head_dim // 8)
            assert bridge.dram_writes == per_token * len(tokens), bridge.dram_writes
    finally:
        bridge.close()
    argmax = CardArgmax(model._lm_head._rows, model._lm_head.fmt, k=K)
    for pos in range(len(tokens)):
        np.testing.assert_array_equal(got[pos], want[pos].view(np.uint64), err_msg=f"pos {pos}")
        np.testing.assert_array_equal(got_hn[pos], want_hn[pos].view(np.uint64))
        # the top-k unit's words: (id | filled, value) pairs, then their power of two
        words = np.array(got_top[pos][: 2 * K], dtype=np.uint64).astype(np.uint32)
        scale = int(np.array(got_top[pos][2 * K], dtype=np.uint64).view(np.int64))
        assert (words[0::2] >> 31).all()  # all K filled (24 rows)
        ids = (words[0::2] & ((1 << TOPK_ID_W) - 1)).astype(np.int64)
        vals = words[1::2].view(np.float32).astype(np.float64) * 2.0**scale
        np.testing.assert_array_equal(ids, want_top[pos][0][0])  # the emulator's top-k
        np.testing.assert_array_equal(vals, want_top[pos][1][0])
        tok = argmax.token(want_hn[pos], ids, vals)
        assert tok == want_tok[pos], (pos, tok, want_tok[pos])  # certified: the host's token
    print("cycles a token, both layers, their 14 linears and the LM head on the card:", cycles)
    print("of them in the linears:", [p["lin"] for p in perfs])
