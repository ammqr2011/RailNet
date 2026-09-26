"""Katalog siralama unit testleri (dosya gerektirmez, saf fonksiyonlar)."""

from railnet_model_compiler.graph_ir import expected_weights_per_layer
from railnet_super_rail.tensor_catalog import (
    infer_category,
    infer_layer_id,
    infer_role,
    role_order,
)


def test_norm_roles_are_distinct():
    assert infer_role("model.layers.2.self_attn.q_norm.weight") == "self_attn.q_norm"
    assert infer_role("model.layers.2.self_attn.k_norm.weight") == "self_attn.k_norm"
    assert infer_role("model.layers.2.input_layernorm.weight") == "input_layernorm"
    assert (
        infer_role("model.layers.2.post_attention_layernorm.weight") == "post_attention_layernorm"
    )
    assert infer_role("model.norm.weight") == "norm"


def test_logical_order_q_norm_before_o_proj():
    order = [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.q_norm",
        "self_attn.k_norm",
        "self_attn.o_proj",
    ]
    ranks = [role_order(r) for r in order]
    assert ranks == sorted(ranks), ranks


def test_mlp_before_post_feedforward_norm():
    assert role_order("mlp.up_proj") < role_order("post_feedforward_layernorm")


def test_categories():
    assert infer_category("self_attn.q_proj") == "attention_projection"
    assert infer_category("self_attn.q_norm") == "attention_normalization"
    assert infer_category("mlp.up_proj") == "mlp_projection"
    assert infer_category("embed_tokens") == "embedding"


def test_layer_id_parsing_zero_based():
    assert infer_layer_id("model.layers.25.mlp.up_proj.weight") == 25
    assert infer_layer_id("model.embed_tokens.weight") == -1


def test_expected_weights_per_layer_count():
    assert len(expected_weights_per_layer(0)) == 13
