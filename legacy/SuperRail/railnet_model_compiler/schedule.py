"""Execution schedule + memory plan (v0.1: statik, symbolic)."""

from __future__ import annotations


def build_schedule(nodes: list[dict]) -> dict:
    sched = [
        {
            "sequence": i,
            "node_id": n["node_id"],
            "op": n["op"],
            "inputs": n.get("inputs"),
            "outputs": n.get("outputs"),
            "weights": (n.get("weight_ref") or {}).get("tensor_name", n.get("weights")),
        }
        for i, n in enumerate(nodes)
    ]
    return {
        "schedule_status": "generated",
        "execution_verified": False,
        "note": "Logical schedule only. Do NOT set verified=true without reference forward-trace logits comparison.",
        "length": len(sched),
        "schedule": sched,
    }


def build_memory_plan(arch: dict, inventory_tensors: list[dict]) -> dict:
    H, FFN, Q, KV = arch["hidden_size"], arch["intermediate_size"], arch["q_dim"], arch["kv_dim"]
    B, S = "B", "S"
    # Aktivasyonlar: sembolik element sayısı (B*S*D), dtype 2 byte (BF16 varsayımı).
    act_buffers = [
        {"buffer": "hidden", "elements": f"{B}*{S}*{H}", "bytes_per_token": H * 2},
        {"buffer": "q", "elements": f"{B}*{S}*{Q}", "bytes_per_token": Q * 2},
        {"buffer": "k/v", "elements": f"{B}*{S}*{KV} each", "bytes_per_token": KV * 2},
        {
            "buffer": "scores [nq,S,S]",
            "elements": f"{B}*{arch['num_attention_heads']}*{S}*{S}",
            "bytes_note": "causal+softmax, sequence-quadratic",
        },
        {"buffer": "gate/up/ffn", "elements": f"{B}*{S}*{FFN} each", "bytes_per_token": FFN * 2},
        {
            "buffer": "logits",
            "elements": f"{B}*{S}*{arch['vocab_size']}",
            "bytes_per_token": arch["vocab_size"] * 2,
        },
    ]
    weight_bytes = sum(t["original_bytes"] for t in inventory_tensors)
    # KV cache: K+V, kv_heads*head_dim, 2 byte.
    kv_per_token_layer = 2 * arch["num_key_value_heads"] * arch["head_dim"] * 2
    kv_total_per_token = kv_per_token_layer * arch["num_hidden_layers"]
    return {
        "weights": {"total_bytes": weight_bytes, "note": "streaming load, not all resident"},
        "activations_symbolic": act_buffers,
        "kv_cache": {
            "per_token_per_layer_bytes": kv_per_token_layer,
            "per_token_all_layers_bytes": kv_total_per_token,
            "sliding_window": arch.get("sliding_window"),
            "sliding_window_pattern": arch.get("sliding_window_pattern"),
            "note": "Sliding-window layers evict beyond window; exact per-layer local/global assignment unverified. KV cache is runtime state, NOT static weight payload.",
            "example_1k_tokens_bytes": kv_total_per_token * 1024,
        },
        "lifetime": "linear decoder stack; residuals alive across attn/mlp adds; scores freed after context matmul",
    }
