"""Head-aware attention yardimcilari (GQA broadcast dahil).

Layout kanonigi: [B, H, S, D].
GQA: kv head sayisi q head sayisinden azsa (bu modelde 1'e 4) kv tekrarlanir.
Bu, model config'inden gelen gercek semantik; head sayilari IR node attr'larindan
veya agirlik sekillerinden degil, calisma anindaki tensor sekillerinden turetilir.
"""

from __future__ import annotations

import numpy as np


def broadcast_kv_heads(x: np.ndarray, n_heads: int) -> np.ndarray:
    """[B,Hkv,S,D] -> [B,Hq,S,D]. Hkv==Hq ise aynen dondurur (kopyasiz)."""
    if x.shape[1] == n_heads:
        return x
    if n_heads % x.shape[1] != 0:
        raise ValueError(f"GQA broadcast impossible: {x.shape[1]} -> {n_heads}")
    rep = n_heads // x.shape[1]
    return np.repeat(x, rep, axis=1)


def sdpa_scores(q: np.ndarray, k: np.ndarray) -> np.ndarray:
    """[B,Hq,S,D] x [B,Hk,S,D]^T -> [B,Hq,S,S]."""
    k = broadcast_kv_heads(k, q.shape[1])
    return np.matmul(q.astype(np.float32), np.swapaxes(k.astype(np.float32), -1, -2))


def sdpa_context(probs: np.ndarray, v: np.ndarray) -> np.ndarray:
    """[B,Hq,S,S] x [B,Hk,S,D] -> [B,Hq,S,D]."""
    v = broadcast_kv_heads(v, probs.shape[1])
    return np.matmul(probs.astype(np.float32), v.astype(np.float32))
