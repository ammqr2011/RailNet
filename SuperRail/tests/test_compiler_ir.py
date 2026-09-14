"""Compiler IR unit testleri: sentetik config, dosya gerektirmez."""

from railnet_model_compiler.graph_ir import build_model_graph
from railnet_model_compiler.model_parser import describe_architecture
from railnet_model_compiler.schedule import build_memory_plan, build_schedule

CFG = {
    "architectures": ["Gemma3ForCausalLM"],
    "model_type": "gemma3_text",
    "hidden_size": 1152,
    "num_hidden_layers": 26,
    "intermediate_size": 6912,
    "num_attention_heads": 4,
    "num_key_value_heads": 1,
    "head_dim": 256,
    "hidden_activation": "gelu_pytorch_tanh",
    "rms_norm_eps": 1e-06,
    "rope_theta": 1000000,
    "rope_local_base_freq": 10000,
    "sliding_window": 512,
    "sliding_window_pattern": 6,
    "cache_implementation": "hybrid",
    "attention_bias": False,
    "query_pre_attn_scalar": 256,
    "max_position_embeddings": 32768,
    "torch_dtype": "bfloat16",
    "vocab_size": 262144,
}


def test_architecture_derivation():
    arch = describe_architecture(CFG)
    assert arch["num_hidden_layers"] == 26
    assert arch["q_dim"] == 4 * 256 == 1024
    assert arch["kv_dim"] == 1 * 256 == 256
    assert arch["gqa"] is True
    assert arch["layer_ids"] == list(range(26))


def test_graph_node_count_and_tail():
    from railnet_model_compiler.model_parser import describe_architecture

    arch = describe_architecture(CFG)
    nodes = build_model_graph(26, arch)
    assert len(nodes) == 2 + 26 * 31 + 2 == 810
    assert nodes[1]["node_id"] == "embedding"
    assert nodes[-2]["node_id"] == "final_norm"
    assert nodes[-1]["node_id"] == "lm_head"
    assert nodes[0]["order"] == 0 and nodes[-1]["order"] == 809


def test_schedule_unverified_by_default():
    from railnet_model_compiler.model_parser import describe_architecture

    nodes = build_model_graph(2, describe_architecture(CFG))
    sched = build_schedule(nodes)
    assert sched["schedule_status"] == "generated"
    assert sched["execution_verified"] is False
    assert sched["length"] == len(nodes)


def test_kv_cache_math():
    arch = describe_architecture(CFG)
    mem = build_memory_plan(arch, [])
    kv = mem["kv_cache"]
    assert kv["per_token_per_layer_bytes"] == 2 * 1 * 256 * 2 == 1024
    assert kv["per_token_all_layers_bytes"] == 1024 * 26 == 26624
