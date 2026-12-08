"""A second and a third model family on the card's own sequencer: Qwen2 and Qwen3.

``LayerSeq(act="silu")`` with ``qwen2_program``: the input norm, q / k / v and their biases
(added from wmem), rotary, the KV cache with grouped-query attention (two query heads a
key-value head, two key-value heads -- the attention's two runs in flight), o and the
residual, the post-attention norm, gate and up, SiLU(gate) * up, down and the residual; then
the final norm and the LM head through the top-k unit. Every token's hidden state, final
norm and top-k words must be the host's (``QwenContext.forward_block`` with the card's
linear arithmetic), with no host step in a token. Qwen3 (``qwen3``): no biases, each query
and key head through an RMSNorm (q_norm, k_norm) before the rotary.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("amaranth")

from hardware.rtl.cosim import RtlSimBridge  # noqa: E402
from hardware.rtl.layer_card import dispatch_word, tab_word  # noqa: E402
from hardware.rtl.layer_seq import ROLES, Qwen2Layout, qwen2_program  # noqa: E402
from hardware.rtl.test_layer_seq import _bits  # noqa: E402


@pytest.fixture(scope="module", params=["qwen", "qwen3"])
def qwen_tiny(tmp_path_factory, request):
    from railnet.compiler.model import compile_model
    from tests.unit.test_transformer_multimodel import _generate_synthetic_model

    root = tmp_path_factory.mktemp("layer_card_" + request.param)
    st_path, _ = _generate_synthetic_model(root / "qwen_mini", model_type=request.param, hidden=64,
                                           intermediate=128, layers=2, heads=4, kv_heads=2,
                                           vocab=64)  # fmt: skip
    out = root / "compiled"
    report = compile_model(str(st_path), out_dir=str(out), rails=8, max_terms=3, max_iters=8,
                           verbose=False, lm_head=True)  # fmt: skip
    assert report["verdict"] == "PASS"
    return st_path, out, max(int(e["rails"]) for e in report["tensors"].values())


def test_a_qwen2_model_runs_on_the_card_with_the_hosts_bits(qwen_tiny):
    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
    from railnet.runtime.pcie import TOPK_ID_W, RailNetPCIeDriver
    from railnet.runtime.transformer import RailNetModel
    from railnet.transformer import Qwen3Context, QwenContext, rms_norm, rope_cos_sin

    src, out, rails = qwen_tiny
    model = RailNetModel.load(str(out))
    assert isinstance(model.ctx, QwenContext)
    emu = Bf16wCardEmulator(str(src))
    model.attach_card(emu)
    ctx = model.ctx
    L, K = model.n_layers, 4
    inter = 128
    qwen3 = isinstance(ctx, Qwen3Context)  # q / k head norms, no biases
    lay = Qwen2Layout(ctx.hidden, inter, ctx.heads, ctx.kv_heads, ctx.head_dim, L, topk=K,
                      biases=not qwen3, qk_norms=qwen3)  # fmt: skip
    head = model.lm_head_linear()
    head_id = L * len(ROLES)
    prog = qwen2_program(lay, ctx.q_scale, head_id=head_id)
    tokens = [3, 1, 4]
    caches: list = [None] * L
    want, want_hn, want_top = [], [], []
    for pos, t in enumerate(tokens):  # the host, its linears on the exact card's emulator
        h, _ = model.run_layers(model.embed([t]), caches, pos, backend="card")
        want.append(h[0].copy())
        hn = rms_norm(h[-1:], model._final_norm, ctx)[0]
        want_hn.append(hn.copy())
        want_top.append(emu.lm_head_topk(model._lm_head.name, hn[None], K))

    seq = dict(hidden=ctx.hidden, inter=inter, heads=ctx.heads, kv_heads=ctx.kv_heads,
               head_dim=ctx.head_dim, layers=L, n_max=4, vdepth=2048, wdepth=1024, pdepth=128,
               act="silu", eps=ctx.eps)  # fmt: skip
    card = dict(datapath="bf16w", lanes=3, num_tiles=4, rails=rails, codebook_depth=512,
                resident_words=32768, x_depth=256, prog_words=8192, topk=K)  # fmt: skip
    bridge = RtlSimBridge(max_wait_cycles=200_000, layer_seq=seq, **card)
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
        wm = []
        for b in range(L):
            for name in lay.norms:  # Qwen's scale is w itself (no 1 + w)
                wm += [(lay.w(b, name) + k, _bits(s))
                       for k, s in enumerate(np.asarray(model._norms[b][name], np.float64))]  # fmt: skip
            for role in lay.bias_roles:
                bias = np.asarray(model._biases[b][role], np.float64)
                wm += [(lay.w(b, role) + k, _bits(x)) for k, x in enumerate(bias)]
        wm += [(lay.w(None, "final") + k, _bits(s))
               for k, s in enumerate(np.asarray(model._final_norm, np.float64))]  # fmt: skip
        bridge.seq_write("w", wm)
        bridge.seq_write("p", [(k, op.word()) for k, op in enumerate(prog)])

        got, got_hn, got_top, cycles = [], [], [], []
        for pos, t in enumerate(tokens):
            vec = [(lay.v["h"] + k, _bits(x)) for k, x in enumerate(model.embed([t])[0])]
            cos, sin = rope_cos_sin(np.array([pos]), ctx, base=ctx.rope_base(0))
            table = np.concatenate([cos[0], sin[0]])
            vec += [(lay.v["rope"] + k, _bits(x)) for k, x in enumerate(table)]
            bridge.seq_write("host", vec)
            w0 = bridge.csr_writes + bridge.csr_reads + bridge.beats_in + bridge.beats_out
            cycles.append(bridge.seq_run(pos))
            assert bridge.csr_writes + bridge.csr_reads + bridge.beats_in + bridge.beats_out == w0
            got.append(np.array(bridge.seq_read([lay.v["h"] + k for k in range(ctx.hidden)]),
                                dtype=np.uint64))  # fmt: skip
            got_hn.append(np.array(bridge.seq_read([lay.v["hf"] + k for k in range(ctx.hidden)]),
                                   dtype=np.uint64))  # fmt: skip
            got_top.append(bridge.seq_read([lay.v["top"] + k for k in range(2 * K + 1)]))
    finally:
        bridge.close()
    for pos in range(len(tokens)):
        np.testing.assert_array_equal(got[pos], want[pos].view(np.uint64), err_msg=f"pos {pos}")
        np.testing.assert_array_equal(got_hn[pos], want_hn[pos].view(np.uint64))
        words = np.array(got_top[pos][: 2 * K], dtype=np.uint64).astype(np.uint32)
        scale = int(np.array(got_top[pos][2 * K], dtype=np.uint64).view(np.int64))
        ids = (words[0::2] & ((1 << TOPK_ID_W) - 1)).astype(np.int64)
        vals = words[1::2].view(np.float32).astype(np.float64) * 2.0**scale
        np.testing.assert_array_equal(ids, want_top[pos][0][0])
        np.testing.assert_array_equal(vals, want_top[pos][1][0])
    print("cycles a token, a two-layer Qwen2 model on the card:", cycles)
