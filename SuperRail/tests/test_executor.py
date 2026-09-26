"""PHASE 2 testleri: toy graph, gercek tek layer, hata yollari, trace."""

import numpy as np
import pytest

from railnet_runtime.config import RuntimeConfig
from railnet_runtime.context import RuntimeContext
from railnet_runtime.errors import MissingWeightError, ShapeMismatchError, UnknownOpError
from railnet_runtime.graph_executor import GraphExecutor
from railnet_runtime.tensor import TensorValue

CFG = RuntimeConfig(compute_dtype="float32")


class DictStore:
    """weight_ref.tensor_name -> float32 array."""

    def __init__(self, table):
        self.table = table

    def get_by_name(self, name, **kw):
        try:
            return self.table[name]
        except KeyError:
            raise KeyError(name) from None


def _ctx(**vals):
    ctx = RuntimeContext()
    for k, v in vals.items():
        v = np.ascontiguousarray(v)
        ctx.set(k, TensorValue(k, v, tuple(v.shape), str(v.dtype)))
    return ctx


def _run_all(ex, ctx, nodes):
    for nd in nodes:
        ctx.set(nd["outputs"][0], ex.execute_node(nd, ctx))
    return ctx


def test_toy_graph_vs_numpy():
    from railnet_runtime import ops

    rng = np.random.default_rng(3)
    W = rng.standard_normal((6, 4)).astype(np.float32)
    n = np.abs(rng.standard_normal(6)).astype(np.float32) + 0.5
    x = rng.standard_normal((2, 4)).astype(np.float32)

    nodes = [
        {"node_id": "in", "op": "input", "inputs": ["x"], "outputs": ["h0"], "weights": None},
        {
            "node_id": "lin",
            "op": "linear",
            "inputs": ["h0"],
            "outputs": ["h1"],
            "weights": "W",
            "weight_ref": {"tensor_name": "W"},
        },
        {"node_id": "ad", "op": "add", "inputs": ["h1", "h1"], "outputs": ["h2"], "weights": None},
        {
            "node_id": "nm",
            "op": "rms_norm",
            "inputs": ["h2"],
            "outputs": ["y"],
            "weights": "n",
            "weight_ref": {"tensor_name": "n"},
        },
    ]
    sched = {
        "schedule": [
            {"sequence": i, "node_id": n["node_id"], "op": n["op"]} for i, n in enumerate(nodes)
        ]
    }
    ex = GraphExecutor({}, {"nodes": nodes}, sched, DictStore({"W": W, "n": n}), CFG)
    got = _run_all(ex, _ctx(x=x), nodes).get("y").value

    ref = ops.rms_norm((x @ W.T) + (x @ W.T), n, CFG.rms_norm_eps)
    assert np.allclose(got, ref, atol=1e-5)


def test_forward_trace_on_mini_ir():
    rng = np.random.default_rng(4)
    table = {
        "E": rng.standard_normal((5, 4)).astype(np.float32),
        "n": (np.abs(rng.standard_normal(4)).astype(np.float32) + 0.5),
    }
    nodes = [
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
            "weights": "E",
            "weight_ref": {"tensor_name": "E"},
        },
        {
            "node_id": "final_norm",
            "op": "rms_norm",
            "inputs": ["hidden_0"],
            "outputs": ["hidden_norm"],
            "weights": "n",
            "weight_ref": {"tensor_name": "n"},
        },
        {
            "node_id": "lm_head",
            "op": "output_projection",
            "inputs": ["hidden_norm"],
            "outputs": ["logits"],
            "weights": "E",
            "weight_ref": {"tensor_name": "E"},
        },
    ]
    sched = {
        "schedule": [
            {"sequence": i, "node_id": n["node_id"], "op": n["op"]} for i, n in enumerate(nodes)
        ]
    }
    ex = GraphExecutor({}, {"nodes": nodes}, sched, DictStore(table), CFG)
    out = ex.forward(np.array([[1, 2, 3]]), return_trace=True)
    assert out["logits"].shape == (1, 3, 5)
    assert out["last_hidden_state"].shape == (1, 3, 4)
    assert len(out["trace"]) == 4
    assert [t["node_id"] for t in out["trace"]] == [
        "input_ids",
        "embedding",
        "final_norm",
        "lm_head",
    ]
    assert out["trace"][1]["output_shape"] == [1, 3, 4]


def test_single_layer_matches_independent_reference():
    """Bagimsiz numpy referans zincir vs executor (ayri yazilmis hesap)."""
    from railnet_runtime import ops

    rng = np.random.default_rng(5)
    H, Q, KV, FFN, nq, nkv, hd, S = 8, 8, 4, 16, 2, 1, 4, 3
    W = {
        k: (np.abs(rng.standard_normal(s)).astype(np.float32) + 0.5)
        for k, s in {
            "wq": (Q, H),
            "wk": (KV, H),
            "wv": (KV, H),
            "wqn": (Q,),
            "wkn": (KV,),
            "wo": (H, Q),
            "n1": (H,),
            "npa": (H,),
            "n2": (H,),
            "n3": (H,),
            "wg": (FFN, H),
            "wu": (FFN, H),
            "wd": (H, FFN),
            "n4": (H,),
        }.items()
    }
    x = (rng.standard_normal((1, S, H)) + 2).astype(np.float32)
    # Not: rms_norm artik (1+w) Gemma semantigi (PHASE 3). Referans ayni fonksiyonu
    # kullandigi icin bu test wiring tutarliligini dogrular; HF parity PHASE 5-7.

    # Bagimsiz referans zincir:
    h = ops.rms_norm(x, W["n1"], CFG.rms_norm_eps)
    q, k, v = h @ W["wq"].T, h @ W["wk"].T, h @ W["wv"].T
    qn, kn = (
        ops.rms_norm(q, W["wqn"], CFG.rms_norm_eps),
        ops.rms_norm(k, W["wkn"], CFG.rms_norm_eps),
    )
    qh = qn.reshape(1, S, nq, hd).transpose(0, 2, 1, 3)
    kh = kn.reshape(1, S, nkv, hd).transpose(0, 2, 1, 3)
    vh = v.reshape(1, S, nkv, hd).transpose(0, 2, 1, 3)
    sc = (qh @ kh.transpose(0, 1, 3, 2)) * (hd**-0.5)
    pr = ops.softmax_causal(sc)
    mg = ops.merge_heads((pr @ np.repeat(vh, nq // nkv, axis=1)).transpose(0, 2, 1, 3))
    r1 = x + ops.rms_norm(mg @ W["wo"].T, W["npa"], CFG.rms_norm_eps)
    f = ops.rms_norm(ops.rms_norm(r1, W["n2"], CFG.rms_norm_eps), W["n3"], CFG.rms_norm_eps)
    g, u = f @ W["wg"].T, f @ W["wu"].T
    ref = r1 + ops.rms_norm((ops.gelu_pytorch_tanh(g) * u) @ W["wd"].T, W["n4"], CFG.rms_norm_eps)

    # Executor uzerinden ayni hesap (IR konvansiyonunda node'lar):
    P = [0, 2, 1, 3]

    def _node(nid, op, i, o, **kw):
        return {"node_id": nid, "op": op, "inputs": i, "outputs": [o], "weights": None, **kw}

    def _linear(nid, i, o, w):
        return {
            "node_id": nid,
            "op": "linear",
            "inputs": [i],
            "outputs": [o],
            "weights": w,
            "weight_ref": {"tensor_name": w},
        }

    def _norm(nid, i, o, w):
        return {
            "node_id": nid,
            "op": "rms_norm",
            "inputs": [i],
            "outputs": [o],
            "weights": w,
            "weight_ref": {"tensor_name": w},
        }

    N, L, Rn = _node, _linear, _norm
    nodes = [
        N("in", "input", ["h"], "h"),
        Rn("n1", "h", "a", "n1"),
        L("q", "a", "q", "wq"),
        L("k", "a", "k", "wk"),
        L("v", "a", "v", "wv"),
        {
            "node_id": "qn",
            "op": "qk_norm",
            "inputs": ["q"],
            "outputs": ["qq"],
            "weights": "wqn",
            "weight_ref": {"tensor_name": "wqn"},
        },
        {
            "node_id": "kn",
            "op": "qk_norm",
            "inputs": ["k"],
            "outputs": ["kk"],
            "weights": "wkn",
            "weight_ref": {"tensor_name": "wkn"},
        },
        N("sq", "split_heads", ["qq"], "sq", n_heads=nq, head_dim=hd),
        N("sk", "split_heads", ["kk"], "sk", n_heads=nkv, head_dim=hd),
        N("sv", "split_heads", ["v"], "sv", n_heads=nkv, head_dim=hd),
        N("tq", "transpose", ["sq"], "tq", perm=P),
        N("tk", "transpose", ["sk"], "tk", perm=P),
        N("tv", "transpose", ["sv"], "tv", perm=P),
        N("rq", "rope", ["tq", "pos"], "rq", theta=1000000.0),
        N("rk", "rope", ["tk", "pos"], "rk", theta=1000000.0),
        N("sc", "matmul", ["rq", "rk"], "sm", transpose_b=True),
        N("sf", "scale", ["sm"], "ss", factor=hd**-0.5),
        N("sx", "softmax", ["ss"], "pr", causal=True),
        N("cx", "matmul", ["pr", "tv"], "cx"),
        N("tc", "transpose", ["cx"], "ct", perm=P),
        N("mg", "merge_heads", ["ct"], "mg", n_heads=nq, head_dim=hd),
        L("o", "mg", "ao", "wo"),
        Rn("pa", "ao", "an", "npa"),
        N("r1", "add", ["h", "an"], "p"),
        Rn("n2", "p", "pn", "n2"),
        Rn("n3", "pn", "fi", "n3"),
        L("g", "fi", "g", "wg"),
        L("u", "fi", "u", "wu"),
        N("ac", "activation", ["g"], "gd", activation="gelu_pytorch_tanh"),
        N("mu", "elementwise_mul", ["gd", "u"], "ff"),
        L("d", "ff", "dn", "wd"),
        Rn("n4", "dn", "dnn", "n4"),
        N("r2", "add", ["p", "dnn"], "y"),
    ]
    sched = {
        "schedule": [
            {"sequence": i, "node_id": n["node_id"], "op": n["op"]} for i, n in enumerate(nodes)
        ]
    }
    ex = GraphExecutor({}, {"nodes": nodes}, sched, DictStore(W), CFG)
    got = _run_all(ex, _ctx(h=x, pos=np.arange(S, dtype=np.int64)), nodes).get("y").value
    assert got.shape == (1, S, H)
    assert np.allclose(got, ref, atol=1e-5), float(np.abs(got - ref).max())


def test_real_ir_layer0_nodes_wellformed():
    """Uretilmis IR'daki layer_0 alt-graph'i: 31 node, beklenen op sirasi."""
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    ir = json.loads((root / "compiled_gemma3" / "tensors.ir.json").read_text())
    layer0 = [n for n in ir["nodes"] if n["node_id"].startswith("layer_0_")]
    assert len(layer0) == 31
    ops_seq = [n["op"] for n in layer0]
    assert ops_seq[:7] == [
        "rms_norm",
        "linear",
        "linear",
        "linear",
        "qk_norm",
        "qk_norm",
        "split_heads",
    ]
    assert "transpose" in ops_seq and "rope" in ops_seq and "softmax" in ops_seq
    split_q = next(n for n in layer0 if n["node_id"] == "layer_0_split_q")
    assert (split_q["n_heads"], split_q["head_dim"]) == (4, 256)
    scale = next(n for n in layer0 if n["node_id"] == "layer_0_scale")
    assert abs(scale["factor"] - 256**-0.5) < 1e-12


def test_missing_weight_raises():
    nodes = [
        {
            "node_id": "l",
            "op": "linear",
            "inputs": ["h"],
            "outputs": ["y"],
            "weights": "ghost",
            "weight_ref": {"tensor_name": "ghost"},
        }
    ]
    sched = {"schedule": [{"sequence": 0, "node_id": "l", "op": "linear"}]}
    ex = GraphExecutor({}, {"nodes": nodes}, sched, DictStore({}), CFG)
    with pytest.raises(MissingWeightError):
        ex.execute_node(nodes[0], _ctx(h=np.zeros((1, 2, 4), dtype=np.float32)))


def test_wrong_shape_raises():
    nodes = [
        {
            "node_id": "l",
            "op": "linear",
            "inputs": ["h"],
            "outputs": ["y"],
            "weights": "W",
            "weight_ref": {"tensor_name": "W"},
        }
    ]
    sched = {"schedule": [{"sequence": 0, "node_id": "l", "op": "linear"}]}
    ex = GraphExecutor(
        {}, {"nodes": nodes}, sched, DictStore({"W": np.zeros((5, 9), dtype=np.float32)}), CFG
    )
    with pytest.raises(ShapeMismatchError):
        ex.execute_node(nodes[0], _ctx(h=np.zeros((1, 2, 4), dtype=np.float32)))


def test_unknown_op_raises():
    nodes = [{"node_id": "z", "op": "teleport", "inputs": ["h"], "outputs": ["y"], "weights": None}]
    sched = {"schedule": [{"sequence": 0, "node_id": "z", "op": "teleport"}]}
    ex = GraphExecutor({}, {"nodes": nodes}, sched, DictStore({}), CFG)
    with pytest.raises(UnknownOpError):
        ex.execute_node(nodes[0], _ctx(h=np.zeros(3, dtype=np.float32)))


def test_schedule_order_enforced():
    nodes = [
        {"node_id": "a", "op": "input", "inputs": ["x"], "outputs": ["x"], "weights": None},
        {"node_id": "b", "op": "input", "inputs": ["x"], "outputs": ["y"], "weights": None},
    ]
    bad_sched = {
        "schedule": [
            {"sequence": 0, "node_id": "b", "op": "input"},
            {"sequence": 1, "node_id": "a", "op": "input"},
        ]
    }
    with pytest.raises(Exception):
        GraphExecutor({}, {"nodes": nodes}, bad_sched, DictStore({}), CFG)
