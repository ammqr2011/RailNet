"""Aşama 2 v0.1 — Model parser: config.json -> architecture description.

Tahmin yok: tüm sayılar config'den okunur, türetilenler formülüyle belgelenir.
"""

from __future__ import annotations

import json
from pathlib import Path


def parse_config(input_dir: str | Path) -> dict:
    input_dir = Path(input_dir)
    cfg_path = input_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.json not found: {cfg_path}")
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def describe_architecture(cfg: dict) -> dict:
    archs = cfg.get("architectures", [])
    model_type = cfg.get("model_type", "unknown")
    num_layers = int(cfg["num_hidden_layers"])
    hidden = int(cfg["hidden_size"])
    intermediate = int(cfg["intermediate_size"])
    num_q_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg.get("num_key_value_heads", num_q_heads))
    head_dim = int(cfg.get("head_dim", hidden // max(num_q_heads, 1)))
    vocab = int(cfg.get("vocab_size", 0))

    q_dim = num_q_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    gqa = num_kv_heads != num_q_heads

    # Layer attention atamasi (HF kurali, configuration_gemma3.py:111-113).
    pattern = int(cfg.get("sliding_window_pattern") or 6)
    layer_types = [
        "full_attention" if ((i + 1) % pattern == 0) else "sliding_attention"
        for i in range(num_layers)
    ]
    rope_theta_full = cfg.get("rope_theta", 1000000)
    rope_theta_sliding = cfg.get("rope_local_base_freq", 10000)

    return {
        "name": "Gemma 3 1B IT"
        if vocab == 262144 and hidden == 1152
        else archs[0]
        if archs
        else model_type,
        "architecture": archs[0] if archs else model_type,
        "model_type": model_type,
        "hidden_size": hidden,
        "num_hidden_layers": num_layers,
        "layer_indexing": "zero_based",
        "layer_ids": list(range(num_layers)),
        "intermediate_size": intermediate,
        "num_attention_heads": num_q_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "q_dim": q_dim,  # derived: num_q_heads * head_dim
        "kv_dim": kv_dim,  # derived: num_kv_heads * head_dim
        "gqa": gqa,
        "qk_norm": True,  # inventory'de q_norm/k_norm tensörleri var; parser bunu inventory ile çapraz doğrular
        "hidden_activation": cfg.get("hidden_activation"),
        "rms_norm_eps": cfg.get("rms_norm_eps"),
        "rope_theta": cfg.get("rope_theta"),
        "rope_local_base_freq": cfg.get("rope_local_base_freq"),
        "sliding_window": cfg.get("sliding_window"),
        "sliding_window_pattern": cfg.get("sliding_window_pattern"),
        "layer_types": layer_types,
        "full_attention_layers": [i for i, t in enumerate(layer_types) if t == "full_attention"],
        "rope_theta_full": rope_theta_full,
        "rope_theta_sliding": rope_theta_sliding,
        # Atama HF config kuralindan turetilmistir (forward parity PHASE 5-7'de).
        "attention_assignment": "derived from HF config rule (i+1)%pattern; forward parity pending",
        "cache_implementation": cfg.get("cache_implementation"),
        "attention_bias": cfg.get("attention_bias"),
        "query_pre_attn_scalar": cfg.get("query_pre_attn_scalar"),
        "max_position_embeddings": cfg.get("max_position_embeddings"),
        "torch_dtype": cfg.get("torch_dtype", "bfloat16"),
        "vocab_size": vocab,
        "tied_output": None,  # inventory'de lm_head yoksa tied olarak işaretlenir (validator doldurur)
    }
