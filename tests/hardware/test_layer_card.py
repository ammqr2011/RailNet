"""hardware/rtl/layer_card.py: the layer sequencer on the resident exact card. Every linear of
a Gemma3 model's layers is dispatched by the card itself -- the driver's own register writes
for that layer (``resident_dispatch``), replayed by the card, its activations with the
two-lane tiles' bubbles, its results back into the sequencer -- and the hidden state after
both layers is the host's bit for bit, token after token, with no host step in a token."""

from __future__ import annotations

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
        str(src), out_dir=str(out), rails=8, max_terms=3, max_iters=8, verbose=False
    )  # 8 rails: a few weights take three route terms, deferred by the two-lane tiles
    assert report["verdict"] == "PASS"
    return src, out, max(int(e["rails"]) for e in report["tensors"].values())


def test_the_card_runs_the_layers_and_their_linears_itself(tiny):
    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
    from railnet.runtime.pcie import RailNetPCIeDriver
    from railnet.runtime.transformer import RailNetModel
    from railnet.transformer import rope_cos_sin

    src, out, rails = tiny
    model = RailNetModel.load(str(out))
    model.attach_card(Bf16wCardEmulator(str(src)))
    ctx = model.ctx
    L = model.n_layers
    windows = [ctx.attn_window(b) for b in range(L)]
    lay = Gemma3Layout(ctx.hidden, TINY["intermediate_size"], ctx.heads, ctx.kv_heads,
                       ctx.head_dim, L)  # fmt: skip
    prog = gemma3_program(lay, ctx.q_scale, windows)
    tokens = [3, 1, 4]
    caches: list = [None] * L
    want = []
    for pos, t in enumerate(tokens):  # the host, its linears on the exact card's emulator
        h, _ = model.run_layers(model.embed([t]), caches, pos, backend="card")
        want.append(h[0].copy())

    seq = dict(hidden=ctx.hidden, inter=TINY["intermediate_size"], heads=ctx.heads,
               kv_heads=ctx.kv_heads, head_dim=ctx.head_dim, layers=L, n_max=4, vdepth=512,
               wdepth=256, pdepth=64)  # fmt: skip
    bridge = RtlSimBridge(
        datapath="bf16w",
        lanes=3,
        acc_lanes=2,
        defer_depth=2,
        num_tiles=4,
        rails=rails,
        codebook_depth=512,
        resident_words=4096,
        x_depth=128,
        prog_words=8192,
        max_wait_cycles=200_000,
        layer_seq=seq,
    )
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        caps = drv.hw_caps()
        assert caps["act_w"] == 32 and caps["layer_sequencer"]
        # load every linear resident, as for the host's own dispatch; then the card's tables:
        # each linear's writes, bubbles and stream length, and its exponent offset
        writes, bubbles, tab, offsets = [], [], [], []
        for b in range(L):
            for role in ROLES:
                compiled = model._linears[b][role]
                drv.load_resident(compiled)
                d = drv.resident_dispatch(compiled)
                assert d["beats"] == int(compiled.in_features) + len(d["bubbles"])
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
        bridge.seq_write("w", norms)
        bridge.seq_write("p", [(k, op.word()) for k, op in enumerate(prog)])

        got, cycles = [], []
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
            # nothing went over the host's interface during the token
            assert bridge.csr_writes + bridge.csr_reads + bridge.beats_in + bridge.beats_out == w0
            h = bridge.seq_read([lay.v["h"] + k for k in range(ctx.hidden)])
            got.append(np.array(h, dtype=np.uint64))
        assert not drv.read_csr(0x04) & 0x20  # REG_STATUS bit 5: no deferred-term overflow
    finally:
        bridge.close()
    for pos in range(len(tokens)):
        np.testing.assert_array_equal(got[pos], want[pos].view(np.uint64), err_msg=f"pos {pos}")
    print("cycles a token, both layers and their 14 linears on the card:", cycles)
