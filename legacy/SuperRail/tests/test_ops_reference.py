"""PHASE 3: railnet op'lari vs HF transformers referansi (torch CPU).

Referans: transformers 5.17 modeling_gemma3.py (Gemma3RMSNorm, Gemma3MLP,
eager_attention_forward, repeat_kv, ACT2FN, apply_rotary_pos_emb).
torch/transformers yoksa skip (verification extras).
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from railnet_runtime import ops  # noqa: E402 -- after importorskip guards above

torch.manual_seed(0)
np.random.seed(0)


def _metrics(ref: np.ndarray, got: np.ndarray) -> dict:
    d = np.abs(ref - got)
    denom = np.maximum(np.abs(ref), 1e-6)
    return {
        "max_abs_error": float(d.max()),
        "mean_abs_error": float(d.mean()),
        "rms_error": float(np.sqrt((d * d).mean())),
        "max_relative_error": float((d / denom).max()),
        "cosine_similarity": float(
            (ref.ravel() @ got.ravel())
            / (np.linalg.norm(ref.ravel()) * np.linalg.norm(got.ravel()))
        ),
    }


def test_rmsnorm_matches_hf_including_one_plus_weight():
    from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm

    mod = Gemma3RMSNorm(dim=32, eps=1e-6).eval()
    with torch.no_grad():
        mod.weight.copy_(torch.randn(32) * 0.1)
        x = torch.randn(2, 5, 32, dtype=torch.float32)
        ref = mod(x).numpy()
    got = ops.rms_norm(x.numpy(), mod.weight.detach().numpy(), 1e-6)
    m = _metrics(ref, got)
    assert got.shape == ref.shape
    assert m["max_abs_error"] < 1e-5, m
    # Direkt-weight semantiği FARKLI sonuç verirdi (1+w kanıtı):
    wrong = (
        x.numpy()
        / np.sqrt((x.numpy() ** 2).mean(-1, keepdims=True) + 1e-6)
        * mod.weight.detach().numpy()
    )
    assert np.abs(ref - wrong).max() > 1e-3


def test_gelu_matches_act2fn():
    from transformers.activations import ACT2FN

    fn = ACT2FN["gelu_pytorch_tanh"]
    x = torch.randn(4, 16, dtype=torch.float32) * 3
    with torch.no_grad():
        ref = fn(x).numpy()
    got = ops.gelu_pytorch_tanh(x.numpy())
    assert np.abs(ref - got).max() < 1e-5


def test_mlp_matches_hf_module():
    from transformers.models.gemma3.modeling_gemma3 import Gemma3MLP
    from types import SimpleNamespace

    cfg = SimpleNamespace(
        hidden_size=32, intermediate_size=64, hidden_activation="gelu_pytorch_tanh"
    )
    mod = Gemma3MLP(cfg).eval()
    x = torch.randn(2, 3, 32, dtype=torch.float32)
    with torch.no_grad():
        ref = mod(x).numpy()

    def _w(m):
        return m.weight.detach().numpy()

    got = (
        ops.gelu_pytorch_tanh(x.numpy() @ _w(mod.gate_proj).T) * (x.numpy() @ _w(mod.up_proj).T)
    ) @ _w(mod.down_proj).T
    assert got.shape == ref.shape
    assert np.abs(ref - got).max() < 1e-4


def test_qk_norm_per_head_matches_hf():
    from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm

    qn = Gemma3RMSNorm(dim=256, eps=1e-6).eval()
    with torch.no_grad():
        qn.weight.copy_(torch.randn(256) * 0.1)
        q = torch.randn(1, 4, 8, 256, dtype=torch.float32)  # [B,H,S,D]
        ref = qn(q).numpy()
    got = ops.qk_norm_heads(q.numpy(), qn.weight.detach().numpy(), 1e-6)
    assert np.abs(ref - got).max() < 1e-5
    # Flat [B,S,1024] formu da ayni bloklara denk gelir:
    flat = q.numpy().transpose(0, 2, 1, 3).reshape(1, 8, 1024)
    got_flat = ops.qk_norm_heads(flat, qn.weight.detach().numpy(), 1e-6)
    assert np.allclose(got_flat.reshape(1, 8, 4, 256), ref.transpose(0, 2, 1, 3), atol=1e-5)


def test_attention_scaling_and_repeat_kv():
    from transformers.models.gemma3.modeling_gemma3 import eager_attention_forward, repeat_kv
    from types import SimpleNamespace

    assert abs(256**-0.5 - 0.0625) < 1e-12  # query_pre_attn_scalar=256
    kv = torch.randn(1, 1, 5, 8)
    rep = repeat_kv(kv, 4).numpy()
    assert rep.shape == (1, 4, 5, 8)
    assert np.array_equal(rep, np.repeat(kv.numpy(), 4, axis=1))

    mod = SimpleNamespace(head_dim=8, num_key_value_groups=4, training=False)
    q = torch.randn(1, 4, 5, 8)
    k = torch.randn(1, 1, 5, 8)
    v = torch.randn(1, 1, 5, 8)
    with torch.no_grad():
        out, _ = eager_attention_forward(mod, q, k, v, None, dropout=0.0, scaling=8**-0.5)
    ref = out.numpy()
    sc = (q.numpy() @ np.repeat(k.numpy(), 4, axis=1).transpose(0, 1, 3, 2)) * (8**-0.5)
    e = np.exp(sc - sc.max(-1, keepdims=True))
    pr = e / e.sum(-1, keepdims=True)
    got = (pr @ np.repeat(v.numpy(), 4, axis=1)).astype(np.float32)
    got = got.transpose(0, 2, 1, 3)  # eager [B,H,S,D] -> [B,S,H,D] dondurur
    assert ref.shape == (1, 5, 4, 8) == got.shape
    assert np.abs(ref - got).max() < 1e-5


def test_linear_layout_no_bias():
    lin = torch.nn.Linear(16, 32, bias=False)
    x = torch.randn(2, 3, 16)
    with torch.no_grad():
        ref = lin(x).numpy()
    got = ops.linear(x.numpy(), lin.weight.detach().numpy())
    assert got.shape == (2, 3, 32)
    assert np.abs(ref - got).max() < 1e-4


def test_rope_formula_parity_torch_vs_numpy():
    """PHASE 4 hedefi kilitle: ayni formül iki tarafta ayni sonucu verir."""
    from transformers.models.gemma3.modeling_gemma3 import apply_rotary_pos_emb

    dim, S = 16, 5
    inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, dim, 2).float() / dim))
    pos = torch.arange(S).float()
    angles = torch.outer(pos, inv_freq)
    emb = torch.cat((angles, angles), dim=-1)
    cos, sin = emb.cos()[None, None], emb.sin()[None, None]
    q = torch.randn(1, 2, S, dim)
    with torch.no_grad():
        rq, _ = apply_rotary_pos_emb(q, q, cos, sin)

    xn = q.numpy()
    x1, x2 = xn[..., : dim // 2], xn[..., dim // 2 :]
    rh = np.concatenate((-x2, x1), axis=-1)
    cn = emb.cos().numpy()[None, None, :, :]
    sn = emb.sin().numpy()[None, None, :, :]
    ref = xn * cn + rh * sn
    assert np.abs(rq.numpy() - ref).max() < 1e-5
