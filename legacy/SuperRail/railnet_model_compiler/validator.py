"""IR validator: role/shape/eksik-tensor/sıra kontrolleri."""

from __future__ import annotations


def validate(nodes: list[dict], arch: dict, inventory_by_name: dict) -> dict:
    errors, warnings = [], []

    # 1) Her layer 13 weight'e sahip mi?
    for L in range(arch["num_hidden_layers"]):
        from .graph_ir import expected_weights_per_layer

        for role, wname in expected_weights_per_layer(L).items():
            if wname not in inventory_by_name:
                errors.append(f"missing tensor L{L} {role}: {wname}")

    # 2) Boyut çapraz kontrolü (inventory gerçek şekilleri).
    H, Q, KV, FFN = arch["hidden_size"], arch["q_dim"], arch["kv_dim"], arch["intermediate_size"]
    for L in range(arch["num_hidden_layers"]):
        checks = {
            f"model.layers.{L}.self_attn.q_proj.weight": [Q, H],
            f"model.layers.{L}.self_attn.k_proj.weight": [KV, H],
            f"model.layers.{L}.self_attn.v_proj.weight": [KV, H],
            f"model.layers.{L}.self_attn.o_proj.weight": [H, Q],
            f"model.layers.{L}.mlp.gate_proj.weight": [FFN, H],
            f"model.layers.{L}.mlp.up_proj.weight": [FFN, H],
            f"model.layers.{L}.mlp.down_proj.weight": [H, FFN],
        }
        for wname, exp in checks.items():
            inv = inventory_by_name.get(wname)
            if inv and list(inv["shape"]) != exp:
                errors.append(f"shape mismatch {wname}: got {inv['shape']} expected {exp}")

    # 3) Q/K norm varlığı (GQA + qk_norm iddiası).
    qn = sum(1 for k in inventory_by_name if "q_norm" in k)
    kn = sum(1 for k in inventory_by_name if "k_norm" in k)
    if qn != arch["num_hidden_layers"] or kn != arch["num_hidden_layers"]:
        warnings.append(f"q_norm/k_norm count {qn}/{kn} != layers {arch['num_hidden_layers']}")

    # 4) lm_head yokluğu → tied varsayımı.
    if not any("lm_head" in k for k in inventory_by_name):
        warnings.append(
            "no lm_head weight: output_projection tied to embed_tokens (assumed, verify with forward trace)"
        )

    # 5) Schedule sırası: embedding ilk, final_norm+head son.
    ops = [n["node_id"] for n in nodes]
    if ops[1] != "embedding" or ops[-2] != "final_norm" or ops[-1] != "lm_head":
        errors.append("graph head/tail order broken")

    # 6) Softmax penceresi + layer tipi tutarliligi.
    from .graph_ir import layer_type_of as _lt

    def _lid(node_id: str) -> int:
        try:
            return int(node_id.split("_")[1])
        except (IndexError, ValueError):
            return -1

    full = [
        i
        for i in range(arch["num_hidden_layers"])
        if (i + 1) % int(arch.get("sliding_window_pattern") or 6) == 0
    ]
    if arch.get("full_attention_layers") != full:
        errors.append("full_attention_layers mismatch with (i+1)%pattern rule")
    for n in nodes:
        if n.get("op") != "softmax":
            continue
        lid = _lid(n["node_id"])
        exp_window = None if _lt(lid, arch) == "full_attention" else arch.get("sliding_window", 512)
        if n.get("sliding_window") != exp_window:
            errors.append(
                f"{n['node_id']}: sliding_window {n.get('sliding_window')} != {exp_window}"
            )
        if n.get("layer_type") != _lt(lid, arch):
            errors.append(f"{n['node_id']}: layer_type mismatch")

    # 7) GQA tutarlılığı.
    if arch["q_dim"] != arch["num_attention_heads"] * arch["head_dim"]:
        errors.append("q_dim != heads*head_dim")
    if arch["kv_dim"] != arch["num_key_value_heads"] * arch["head_dim"]:
        errors.append("kv_dim != kv_heads*head_dim")

    return {
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
    }
