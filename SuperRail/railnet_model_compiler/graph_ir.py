"""Graph extractor + operator lowering (Gemma3, decoder-only).

Her layer 31 primitive node'a indirgenir. Shape'ler shape_inference ile doldurulur.
post_feedforward norm yerleşimi varsayımdır (assumption flag) — forward trace ile doğrulanmadı.
Attention layout kanonigi: split sonrasi [B,S,H,D], transpose ile [B,H,S,D].
"""

from __future__ import annotations

SEQ_FIRST_TO_HEADS_FIRST = [0, 2, 1, 3]
HEADS_FIRST_TO_SEQ_FIRST = [0, 2, 1, 3]


def expected_weights_per_layer(layer: int) -> dict[str, str]:
    p = f"model.layers.{layer}"
    return {
        "input_layernorm": f"{p}.input_layernorm.weight",
        "q_proj": f"{p}.self_attn.q_proj.weight",
        "k_proj": f"{p}.self_attn.k_proj.weight",
        "v_proj": f"{p}.self_attn.v_proj.weight",
        "q_norm": f"{p}.self_attn.q_norm.weight",
        "k_norm": f"{p}.self_attn.k_norm.weight",
        "o_proj": f"{p}.self_attn.o_proj.weight",
        "post_attention_layernorm": f"{p}.post_attention_layernorm.weight",
        "pre_feedforward_layernorm": f"{p}.pre_feedforward_layernorm.weight",
        "gate_proj": f"{p}.mlp.gate_proj.weight",
        "up_proj": f"{p}.mlp.up_proj.weight",
        "down_proj": f"{p}.mlp.down_proj.weight",
        "post_feedforward_layernorm": f"{p}.post_feedforward_layernorm.weight",
    }


def layer_type_of(layer: int, arch: dict) -> str:
    """HF kuralı (transformers 5.17 configuration_gemma3.py:111-113):
    (i+1) % sliding_window_pattern == 0 -> full_attention, aksi halde sliding."""
    pattern = int(arch.get("sliding_window_pattern") or 6)
    return "full_attention" if ((layer + 1) % pattern == 0) else "sliding_attention"


def rope_theta_of(layer: int, arch: dict) -> float:
    if layer_type_of(layer, arch) == "sliding_attention":
        return float(arch.get("rope_local_base_freq", arch.get("rope_theta", 10000.0)))
    return float(arch.get("rope_theta", 1000000.0))


def build_layer_nodes(layer: int, arch: dict) -> list[dict]:
    """Sıralı primitive nodelar. inputs/outputs sembolik tensor adlarıdır."""
    h = f"h{layer}"
    hn = f"hidden_{layer}"
    w = expected_weights_per_layer(layer)
    nq, nkv, hd = arch["num_attention_heads"], arch["num_key_value_heads"], arch["head_dim"]
    ltype = layer_type_of(layer, arch)
    window = None if ltype == "full_attention" else arch.get("sliding_window", 512)
    theta = rope_theta_of(layer, arch)
    # Bu config'de 1/sqrt(head_dim) == query_pre_attn_scalar**-0.5 (256**-0.5);
    # HF karsilastirmasiyla dogrulanmadi (PHASE 5-7).
    scale_factor = float(arch["head_dim"] ** -0.5)
    N = [
        {
            "node_id": f"layer_{layer}_input_norm",
            "op": "rms_norm",
            "inputs": [hn],
            "outputs": [f"{h}_attn_in"],
            "weights": w["input_layernorm"],
        },
        {
            "node_id": f"layer_{layer}_q",
            "op": "linear",
            "inputs": [f"{h}_attn_in"],
            "outputs": [f"{h}_q"],
            "weights": w["q_proj"],
        },
        {
            "node_id": f"layer_{layer}_k",
            "op": "linear",
            "inputs": [f"{h}_attn_in"],
            "outputs": [f"{h}_k"],
            "weights": w["k_proj"],
        },
        {
            "node_id": f"layer_{layer}_v",
            "op": "linear",
            "inputs": [f"{h}_attn_in"],
            "outputs": [f"{h}_v"],
            "weights": w["v_proj"],
        },
        {
            "node_id": f"layer_{layer}_q_norm",
            "op": "qk_norm",
            "inputs": [f"{h}_q"],
            "outputs": [f"{h}_q_n"],
            "weights": w["q_norm"],
        },
        {
            "node_id": f"layer_{layer}_k_norm",
            "op": "qk_norm",
            "inputs": [f"{h}_k"],
            "outputs": [f"{h}_k_n"],
            "weights": w["k_norm"],
        },
        {
            "node_id": f"layer_{layer}_split_q",
            "op": "split_heads",
            "inputs": [f"{h}_q_n"],
            "outputs": [f"{h}_qh"],
            "weights": None,
            "n_heads": nq,
            "head_dim": hd,
        },
        {
            "node_id": f"layer_{layer}_split_k",
            "op": "split_heads",
            "inputs": [f"{h}_k_n"],
            "outputs": [f"{h}_kh"],
            "weights": None,
            "n_heads": nkv,
            "head_dim": hd,
        },
        {
            "node_id": f"layer_{layer}_split_v",
            "op": "split_heads",
            "inputs": [f"{h}_v"],
            "outputs": [f"{h}_vh"],
            "weights": None,
            "n_heads": nkv,
            "head_dim": hd,
        },
        {
            "node_id": f"layer_{layer}_transpose_q",
            "op": "transpose",
            "inputs": [f"{h}_qh"],
            "outputs": [f"{h}_qht"],
            "weights": None,
            "perm": SEQ_FIRST_TO_HEADS_FIRST,
        },
        {
            "node_id": f"layer_{layer}_transpose_k",
            "op": "transpose",
            "inputs": [f"{h}_kh"],
            "outputs": [f"{h}_kht"],
            "weights": None,
            "perm": SEQ_FIRST_TO_HEADS_FIRST,
        },
        {
            "node_id": f"layer_{layer}_transpose_v",
            "op": "transpose",
            "inputs": [f"{h}_vh"],
            "outputs": [f"{h}_vht"],
            "weights": None,
            "perm": SEQ_FIRST_TO_HEADS_FIRST,
        },
        {
            "node_id": f"layer_{layer}_rope_q",
            "op": "rope",
            "inputs": [f"{h}_qht", "position_ids"],
            "outputs": [f"{h}_qr"],
            "weights": None,
            "theta": theta,
            "layer_type": ltype,
        },
        {
            "node_id": f"layer_{layer}_rope_k",
            "op": "rope",
            "inputs": [f"{h}_kht", "position_ids"],
            "outputs": [f"{h}_kr"],
            "weights": None,
            "theta": theta,
            "layer_type": ltype,
        },
        {
            "node_id": f"layer_{layer}_scores",
            "op": "matmul",
            "inputs": [f"{h}_qr", f"{h}_kr"],
            "outputs": [f"{h}_scores"],
            "weights": None,
            "transpose_b": True,
            "layer_type": ltype,
        },
        {
            "node_id": f"layer_{layer}_scale",
            "op": "scale",
            "inputs": [f"{h}_scores"],
            "outputs": [f"{h}_scaled"],
            "weights": None,
            "factor": scale_factor,
            "factor_source": "1/sqrt(head_dim); unverified vs HF (PHASE 5-7)",
        },
        {
            "node_id": f"layer_{layer}_softmax",
            "op": "softmax",
            "inputs": [f"{h}_scaled"],
            "outputs": [f"{h}_probs"],
            "weights": None,
            "causal": True,
            "sliding_window": window,
            "layer_type": ltype,
        },
        {
            "node_id": f"layer_{layer}_context",
            "op": "matmul",
            "inputs": [f"{h}_probs", f"{h}_vht"],
            "outputs": [f"{h}_ctx"],
            "weights": None,
        },
        {
            "node_id": f"layer_{layer}_transpose_ctx",
            "op": "transpose",
            "inputs": [f"{h}_ctx"],
            "outputs": [f"{h}_ct"],
            "weights": None,
            "perm": HEADS_FIRST_TO_SEQ_FIRST,
        },
        {
            "node_id": f"layer_{layer}_merge",
            "op": "merge_heads",
            "inputs": [f"{h}_ct"],
            "outputs": [f"{h}_merged"],
            "weights": None,
            "n_heads": nq,
            "head_dim": hd,
        },
        {
            "node_id": f"layer_{layer}_o",
            "op": "linear",
            "inputs": [f"{h}_merged"],
            "outputs": [f"{h}_attn_out"],
            "weights": w["o_proj"],
        },
        # HF-verified siralama (modeling_gemma3.py Gemma3DecoderLayer:399-429):
        # post_attention norm ATTN CIKTISINA uygulanir, residual SONRA eklenir.
        {
            "node_id": f"layer_{layer}_post_attn_norm",
            "op": "rms_norm",
            "inputs": [f"{h}_attn_out"],
            "outputs": [f"{h}_attn_n"],
            "weights": w["post_attention_layernorm"],
        },
        {
            "node_id": f"layer_{layer}_res1",
            "op": "add",
            "inputs": [hn, f"{h}_attn_n"],
            "outputs": [f"{h}_post"],
            "weights": None,
        },
        {
            "node_id": f"layer_{layer}_pre_ffn_norm",
            "op": "rms_norm",
            "inputs": [f"{h}_post"],
            "outputs": [f"{h}_ffn_in"],
            "weights": w["pre_feedforward_layernorm"],
        },
        {
            "node_id": f"layer_{layer}_gate",
            "op": "linear",
            "inputs": [f"{h}_ffn_in"],
            "outputs": [f"{h}_gate"],
            "weights": w["gate_proj"],
        },
        {
            "node_id": f"layer_{layer}_up",
            "op": "linear",
            "inputs": [f"{h}_ffn_in"],
            "outputs": [f"{h}_up"],
            "weights": w["up_proj"],
        },
        {
            "node_id": f"layer_{layer}_act",
            "op": "activation",
            "inputs": [f"{h}_gate"],
            "outputs": [f"{h}_gated"],
            "weights": None,
            "activation": arch.get("hidden_activation", "gelu_pytorch_tanh"),
        },
        {
            "node_id": f"layer_{layer}_mul",
            "op": "elementwise_mul",
            "inputs": [f"{h}_gated", f"{h}_up"],
            "outputs": [f"{h}_ffn"],
            "weights": None,
        },
        {
            "node_id": f"layer_{layer}_down",
            "op": "linear",
            "inputs": [f"{h}_ffn"],
            "outputs": [f"{h}_down"],
            "weights": w["down_proj"],
        },
        # HF-verified: post_ffn norm MLP(down) ciktisina uygulanir, residual sonra (423-427).
        {
            "node_id": f"layer_{layer}_post_ffn_norm",
            "op": "rms_norm",
            "inputs": [f"{h}_down"],
            "outputs": [f"{h}_down_n"],
            "weights": w["post_feedforward_layernorm"],
        },
        {
            "node_id": f"layer_{layer}_res2",
            "op": "add",
            "inputs": [f"{h}_post", f"{h}_down_n"],
            "outputs": [f"hidden_{layer + 1}"],
            "weights": None,
        },
    ]
    return N


def build_model_graph(num_layers: int, arch: dict | None = None) -> list[dict]:
    arch = arch or {}
    nodes: list[dict] = [
        {
            "node_id": "input_ids",
            "op": "input",
            "inputs": ["token_ids"],
            "outputs": ["token_ids"],
            "weights": None,
        },
        {
            "node_id": "embedding",
            "op": "embedding",
            "inputs": ["token_ids"],
            "outputs": ["hidden_0"],
            "weights": "model.embed_tokens.weight",
        },
    ]
    for L in range(num_layers):
        nodes.extend(build_layer_nodes(L, arch))
    nodes.extend(
        [
            {
                "node_id": "final_norm",
                "op": "rms_norm",
                "inputs": [f"hidden_{num_layers}"],
                "outputs": ["hidden_norm"],
                "weights": "model.norm.weight",
            },
            # lm_head ağırlığı yok → tied embedding varsayımı (validator kontrol eder).
            {
                "node_id": "lm_head",
                "op": "output_projection",
                "inputs": ["hidden_norm"],
                "outputs": ["logits"],
                "weights": "model.embed_tokens.weight (tied, assumed)",
            },
        ]
    )
    for i, n in enumerate(nodes):
        n["order"] = i
    return nodes
