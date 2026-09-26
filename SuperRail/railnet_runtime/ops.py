"""Referans operatorler (numpy, BF16-aware).

Belirsizlikler Gemma implementasyonuyla doğrulanmadan assumption olarak işaretlenir:
- RMSNorm epsilon config'den (1e-6); scale davranışı: weight ile çarpım (varsayım: T5/Gemma stili).
- Q/K norm: head_dim=256 vektörüyle per-head normalize (sıra: proj→norm→split varsayımı IR ile tutarlı).
- RoPE: theta=1e6; local_base_freq=1e4 local layerlarda (atama + formül forward-trace ile doğrulanacak).
- Activation: gelu_pytorch_tanh.
- Softmax: causal mask, float32'de hesap (numerik not).
"""

from __future__ import annotations

import numpy as np

try:
    import ml_dtypes  # noqa: F401
except ImportError:
    pass


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Gemma3RMSNorm semantigi (HF transformers 5.17 modeling_gemma3.py:136-150).

    - variance fp32'de, `x * rsqrt(mean(x^2) + eps)`
    - olcekleme DIREKT weight DEGIL: `(1.0 + weight)` (agirliklar sifir-baslatmali)
    - cikti dtype'u girdiye geri dondurulur
    """
    xf = x.astype(np.float32)
    ms = np.mean(xf * xf, axis=-1, keepdims=True)
    normed = xf / np.sqrt(ms + eps)
    return (normed * (1.0 + weight.astype(np.float32))).astype(x.dtype)


def linear(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    # weight [out,in] @ x [...,in] -> [...,out]
    return (x.astype(np.float32) @ weight.astype(np.float32).T).astype(x.dtype)


def split_heads(x: np.ndarray, n_heads: int, head_dim: int) -> np.ndarray:
    B, S, D = x.shape
    assert D == n_heads * head_dim, f"split {D} != {n_heads}*{head_dim}"
    return x.reshape(B, S, n_heads, head_dim)


def merge_heads(x: np.ndarray) -> np.ndarray:
    B, S, H, D = x.shape
    return x.reshape(B, S, H * D)


def qk_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return rms_norm(x, weight, eps)


def qk_norm_heads(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Q/K norm: agirlik head_dim (256) ise head basina normalize.

    Sekil kaniti: q_proj ciktisi [B,S,1024] (4x256), q_norm agirligi [256].
    1024-dim vektorun 256'lik agirlikla tek secenegi head-bazlidir.
    Referans parity PHASE 5'te dogrulanacak.
    """
    xf = x.astype(np.float32)
    w = weight.astype(np.float32).reshape(-1)
    d = xf.shape[-1]
    if d == w.shape[0]:
        return rms_norm(x, weight, eps)
    if d % w.shape[0] != 0:
        raise ValueError(f"qk_norm: last dim {d} not a multiple of {w.shape[0]}")
    h = xf.reshape(xf.shape[:-1] + (d // w.shape[0], w.shape[0]))
    ms = np.mean(h * h, axis=-1, keepdims=True)
    out = (h / np.sqrt(ms + eps) * (1.0 + w)).reshape(xf.shape)
    return out.astype(x.dtype)


def rope(x: np.ndarray, theta: float = 1000000.0) -> np.ndarray:
    """Yer tutucu: rotary'nin varlığı modellenir, açı tablosu forward-trace ile doğrulanacak."""
    # v0.1 iskeleti: identity (geometri korunur, faz bilgisi Phase 4'te eklenecek).
    return x


def matmul(a: np.ndarray, b: np.ndarray, transpose_b: bool = False) -> np.ndarray:
    if transpose_b:
        b = np.swapaxes(b, -1, -2)
    return (a.astype(np.float32) @ b.astype(np.float32)).astype(a.dtype)


def scale(x: np.ndarray, s: float) -> np.ndarray:
    return (x.astype(np.float32) * s).astype(x.dtype)


def softmax_causal(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32)
    S = xf.shape[-1]
    mask = np.triu(np.ones((S, S), dtype=bool), k=1)
    xf = np.where(mask, -1e9, xf)
    xf -= xf.max(axis=-1, keepdims=True)
    e = np.exp(xf)
    return (e / e.sum(axis=-1, keepdims=True)).astype(x.dtype)


def elementwise_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a.astype(np.float32) * b.astype(np.float32)).astype(a.dtype)


def add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a.astype(np.float32) + b.astype(np.float32)).astype(a.dtype)


def gelu_pytorch_tanh(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32)
    return (0.5 * xf * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (xf + 0.044715 * xf**3)))).astype(
        x.dtype
    )


def embedding(ids: np.ndarray, table: np.ndarray) -> np.ndarray:
    return table[ids]


def transpose(x: np.ndarray, perm) -> np.ndarray:
    return np.transpose(x, axes=tuple(perm))
