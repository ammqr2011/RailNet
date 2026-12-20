"""RoPE arayuzu (PLACEHOLDER — PHASE 4).

Gercek aci tablosu, interleave duzeni ve local/global etkilesim henuz
referansla dogrulanmadi. Bu yuzden bu modul su an identity dondurur ve
bunu gizlemez: `is_placeholder() is True` iken uretilen tum cikti
"rope-unverified" olarak isaretlenmelidir.
"""

from __future__ import annotations

import numpy as np

from . import ops


def is_placeholder() -> bool:
    return True


def apply_rope(x: np.ndarray, position_ids: np.ndarray, theta: float = 1000000.0) -> np.ndarray:
    if x.ndim != 4:
        raise ValueError(f"rope expects [B,H,S,D], got {x.shape}")
    if position_ids.shape[-1] != x.shape[2]:
        raise ValueError(f"position/sequence mismatch: {position_ids.shape} vs {x.shape}")
    return ops.rope(x, theta=theta)
