"""OpRegistry: op adi -> handler. Handler'lar node attr + store agirligi alir.

Sozlesmeler (girdi/çıktı sekilleri):
- input: ctx.token_ids'i aynen cikarir.
- embedding: [B,S] int -> [B,S,H]
- rms_norm/qk_norm: [...,D] + weight[D] -> ayni sekil
- linear/output_projection: [...,In] + [Out,In] -> [...,Out]
- split_heads: [B,S,D] + n_heads/head_dim -> [B,S,nH,hd]
- transpose: perm attr zorunlu
- rope: [B,H,S,D] + position_ids -> ayni sekil (placeholder, PHASE 4)
- matmul(+transpose_b): head-aware, GQA broadcast'li
- scale: factor attr zorunlu
- softmax: causal triu mask (sliding-window destegi yok, PHASE 4/9)
- merge_heads: [B,S,nH,hd] + n_heads/head_dim -> [B,S,nH*hd]
- activation: yalnizca gelu_pytorch_tanh (baska isim -> hata)
- elementwise_mul/add: birebir ayni sekil
"""

from __future__ import annotations

import numpy as np

from . import attention as _attn
from . import ops
from . import rope as _rope
from .errors import MissingWeightError, ShapeMismatchError, UnknownOpError, UnsupportedConfigError
from .tensor import TensorValue


def _need(node: dict, key: str):
    if key not in node or node[key] is None:
        raise ShapeMismatchError(f"{node['node_id']}: missing required attr '{key}'")
    return node[key]


def _weight(node: dict, store) -> np.ndarray:
    wref = node.get("weight_ref") or {}
    name = wref.get("tensor_name", node.get("weights"))
    if not name:
        raise MissingWeightError(f"{node['node_id']}: no weight reference")
    try:
        return np.ascontiguousarray(store.get_by_name(name))
    except KeyError:
        raise MissingWeightError(f"{node['node_id']}: missing weight '{name}'") from None


def _tv(name: str, arr: np.ndarray, device: str) -> TensorValue:
    arr = np.ascontiguousarray(arr)
    return TensorValue(
        name=name, value=arr, shape=tuple(arr.shape), dtype=str(arr.dtype), device=device
    )


class OpRegistry:
    def __init__(self, store, config):
        self.store = store
        self.config = config
        self.handlers = {
            "input": self._input,
            "embedding": self._embedding,
            "rms_norm": self._norm,
            "qk_norm": self._norm,
            "linear": self._linear,
            "output_projection": self._linear,
            "split_heads": self._split,
            "merge_heads": self._merge,
            "transpose": self._transpose,
            "rope": self._rope,
            "matmul": self._matmul,
            "scale": self._scale,
            "softmax": self._softmax,
            "elementwise_mul": self._mul,
            "add": self._add,
            "activation": self._activation,
        }

    def run(self, node: dict, ctx, device: str) -> TensorValue:
        op = node.get("op")
        if op not in self.handlers:
            raise UnknownOpError(f"{node['node_id']}: unknown op '{op}'")
        return self.handlers[op](node, ctx, device)

    def _input(self, node, ctx, device):
        t = ctx.get(node["inputs"][0])
        return _tv(node["outputs"][0], np.asarray(t.value), device)

    def _embedding(self, node, ctx, device):
        ids = np.asarray(ctx.get(node["inputs"][0]).value)
        table = _weight(node, self.store)
        if table.ndim != 2:
            raise ShapeMismatchError(f"{node['node_id']}: embedding table rank {table.ndim}")
        return _tv(node["outputs"][0], ops.embedding(ids, table).astype(np.float32), device)

    def _norm(self, node, ctx, device):
        x = np.asarray(ctx.get(node["inputs"][0]).value, dtype=np.float32)
        w = _weight(node, self.store).reshape(-1)
        try:
            if node.get("op") == "qk_norm":
                out = ops.qk_norm_heads(x, w, self.config.rms_norm_eps)
            else:
                if x.shape[-1] != w.shape[0]:
                    raise ShapeMismatchError(
                        f"{node['node_id']}: norm dim {x.shape[-1]} != {w.shape[0]}"
                    )
                out = ops.rms_norm(x, w, self.config.rms_norm_eps)
        except ValueError as e:
            raise ShapeMismatchError(f"{node['node_id']}: {e}") from None
        return _tv(node["outputs"][0], np.ascontiguousarray(out, dtype=np.float32), device)

    def _linear(self, node, ctx, device):
        x = np.asarray(ctx.get(node["inputs"][0]).value, dtype=np.float32)
        w = _weight(node, self.store)
        if w.ndim != 2 or x.shape[-1] != w.shape[1]:
            raise ShapeMismatchError(f"{node['node_id']}: linear {x.shape} x {w.shape}")
        return _tv(node["outputs"][0], ops.linear(x, w).astype(np.float32), device)

    def _split(self, node, ctx, device):
        x = np.asarray(ctx.get(node["inputs"][0]).value, dtype=np.float32)
        nh, hd = int(_need(node, "n_heads")), int(_need(node, "head_dim"))
        if x.ndim != 3 or x.shape[-1] != nh * hd:
            raise ShapeMismatchError(f"{node['node_id']}: split {x.shape} != [B,S,{nh * hd}]")
        return _tv(node["outputs"][0], ops.split_heads(x, nh, hd).astype(np.float32), device)

    def _merge(self, node, ctx, device):
        x = np.asarray(ctx.get(node["inputs"][0]).value, dtype=np.float32)
        nh, hd = int(_need(node, "n_heads")), int(_need(node, "head_dim"))
        if x.ndim != 4 or list(x.shape[2:]) != [nh, hd]:
            raise ShapeMismatchError(f"{node['node_id']}: merge {x.shape} != [B,S,{nh},{hd}]")
        return _tv(node["outputs"][0], ops.merge_heads(x).astype(np.float32), device)

    def _transpose(self, node, ctx, device):
        x = np.asarray(ctx.get(node["inputs"][0]).value)
        return _tv(
            node["outputs"][0], ops.transpose(x, _need(node, "perm")).astype(np.float32), device
        )

    def _rope(self, node, ctx, device):
        x = np.asarray(ctx.get(node["inputs"][0]).value, dtype=np.float32)
        pos = np.asarray(ctx.get(node["inputs"][1]).value)
        return _tv(
            node["outputs"][0],
            _rope.apply_rope(x, pos, float(node.get("theta", 1000000.0))).astype(np.float32),
            device,
        )

    def _matmul(self, node, ctx, device):
        a = np.asarray(ctx.get(node["inputs"][0]).value, dtype=np.float32)
        b = np.asarray(ctx.get(node["inputs"][1]).value, dtype=np.float32)
        if node.get("transpose_b"):
            if a.ndim != 4 or b.ndim != 4 or a.shape[2] != b.shape[2] or a.shape[3] != b.shape[3]:
                raise ShapeMismatchError(f"{node['node_id']}: scores {a.shape} x {b.shape}")
            out = _attn.sdpa_scores(a, b)
        else:
            if a.ndim != 4 or b.ndim != 4 or a.shape[3] != b.shape[2]:
                raise ShapeMismatchError(f"{node['node_id']}: context {a.shape} x {b.shape}")
            out = _attn.sdpa_context(a, b)
        return _tv(node["outputs"][0], out.astype(np.float32), device)

    def _scale(self, node, ctx, device):
        x = np.asarray(ctx.get(node["inputs"][0]).value, dtype=np.float32)
        return _tv(
            node["outputs"][0],
            ops.scale(x, float(_need(node, "factor"))).astype(np.float32),
            device,
        )

    def _softmax(self, node, ctx, device):
        x = np.asarray(ctx.get(node["inputs"][0]).value, dtype=np.float32)
        if x.ndim != 4 or x.shape[2] != x.shape[3]:
            raise ShapeMismatchError(
                f"{node['node_id']}: softmax expects square [B,H,S,S], got {x.shape}"
            )
        if node.get("sliding_window") and self.config.strict_sliding:
            raise UnsupportedConfigError(
                f"{node['node_id']}: sliding-window softmax not implemented (PHASE 4/9)"
            )
        return _tv(node["outputs"][0], ops.softmax_causal(x).astype(np.float32), device)

    def _mul(self, node, ctx, device):
        a = np.asarray(ctx.get(node["inputs"][0]).value, dtype=np.float32)
        b = np.asarray(ctx.get(node["inputs"][1]).value, dtype=np.float32)
        if a.shape != b.shape:
            raise ShapeMismatchError(f"{node['node_id']}: mul {a.shape} != {b.shape}")
        return _tv(node["outputs"][0], ops.elementwise_mul(a, b).astype(np.float32), device)

    def _add(self, node, ctx, device):
        a = np.asarray(ctx.get(node["inputs"][0]).value, dtype=np.float32)
        b = np.asarray(ctx.get(node["inputs"][1]).value, dtype=np.float32)
        if a.shape != b.shape:
            raise ShapeMismatchError(f"{node['node_id']}: add {a.shape} != {b.shape}")
        return _tv(node["outputs"][0], ops.add(a, b).astype(np.float32), device)

    def _activation(self, node, ctx, device):
        if node.get("activation", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
            raise UnsupportedConfigError(f"{node['node_id']}: activation {node.get('activation')}")
        x = np.asarray(ctx.get(node["inputs"][0]).value, dtype=np.float32)
        return _tv(node["outputs"][0], ops.gelu_pytorch_tanh(x).astype(np.float32), device)
