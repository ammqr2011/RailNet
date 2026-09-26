"""RuntimeConfig: executor davranisini belirleyen acik parametreler."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RuntimeConfig:
    compute_dtype: str = "float32"
    device: str = "cpu"
    verify_weights_on_load: bool = False
    strict_shapes: bool = True
    rms_norm_eps: float = 1e-6
    # True ise sliding-window layer'larda hata yukselt (maske henuz yok).
    # False (varsayilan): full-causal uygular, trace'e isaret duser.
    strict_sliding: bool = False
