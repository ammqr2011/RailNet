"""GraphExecutor: uretilmis IR'i sirasiyla calistirir.

- IR disinda layer/tensor hardcode etmez; node'lar schedule sirasinda yurur.
- Agirliklar ArtifactTensorStore'dan `weight_ref.tensor_name` ile yuklenir.
- use_cache=True / attention_mask destegi henuz yok (PHASE 4/9) — sessizce
  yoksaymak yerine hata yukseltir.
"""

from __future__ import annotations

import numpy as np

from .context import RuntimeContext
from .errors import RuntimeError as _RE
from .op_registry import OpRegistry
from .tensor import TensorValue


class GraphExecutor:
    def __init__(self, model_ir: dict, tensors_ir: dict, schedule: dict, tensor_store, config):
        self.model_ir = model_ir
        self.nodes = list(tensors_ir["nodes"])
        self.schedule = schedule.get("schedule", [])
        self.store = tensor_store
        self.config = config
        self.registry = OpRegistry(tensor_store, config)
        node_ids = [n["node_id"] for n in self.nodes]
        sched_ids = [s["node_id"] for s in self.schedule]
        if node_ids != sched_ids:
            raise _RE("schedule/node list mismatch: executor call sirasini IR'dan alir")

    def forward(
        self, input_ids, attention_mask=None, position_ids=None, use_cache=False, return_trace=False
    ) -> dict:
        if use_cache:
            raise NotImplementedError("KV cache PHASE 9'da (use_cache=True desteklenmiyor)")
        if attention_mask is not None:
            raise NotImplementedError("overt attention_mask PHASE 4/9'da (varsayilan causal)")
        ids = np.asarray(input_ids, dtype=np.int64)
        if ids.ndim == 1:
            ids = ids.reshape(1, -1)
        if ids.ndim != 2:
            raise _RE(f"input_ids rank 2 olmali [B,S], got {ids.shape}")
        B, S = ids.shape
        pos = (
            np.asarray(position_ids).reshape(-1)
            if position_ids is not None
            else np.arange(S, dtype=np.int64)
        )
        if pos.shape != (S,):
            raise _RE(f"position_ids shape {pos.shape} != ({S},)")

        ctx = RuntimeContext()
        ctx.position_ids = pos
        ctx.set(
            "token_ids",
            TensorValue("token_ids", ids, tuple(ids.shape), "int64", self.config.device),
        )
        ctx.set(
            "position_ids",
            TensorValue("position_ids", pos, tuple(pos.shape), "int64", self.config.device),
        )

        by_id = {n["node_id"]: n for n in self.nodes}
        for step in self.schedule:
            node = by_id[step["node_id"]]
            if node.get("op") != step["op"]:
                raise _RE(f"op mismatch at {node['node_id']}")
            in_shapes = {
                k: tuple(ctx.get(k).shape) for k in node.get("inputs", []) if k in ctx.values
            }
            out = self.registry.run(node, ctx, self.config.device)
            if len(node.get("outputs", [])) != 1:
                raise _RE(f"{node['node_id']}: single-output contract violated")
            out_name = node["outputs"][0]
            if out_name not in ("token_ids", "position_ids"):
                ctx.set(
                    out_name,
                    TensorValue(out_name, out.value, out.shape, out.dtype, self.config.device),
                )
            entry = {
                "order": step["sequence"],
                "node_id": node["node_id"],
                "op": node["op"],
                "input_shapes": {k: list(v) for k, v in in_shapes.items()},
                "output_shape": list(out.shape),
                "dtype": out.dtype,
            }
            if node.get("op") == "softmax" and node.get("sliding_window"):
                entry["mask_applied"] = (
                    f"causal-full (sliding window {node['sliding_window']} pending PHASE 4/9)"
                )
            ctx.trace.append(entry)

        result = {
            "logits": ctx.get("logits").value,
            "last_hidden_state": ctx.get(self._last_hidden_name()).value,
            "trace": ctx.trace if return_trace else None,
            "rope_placeholder": True,  # PHASE 4'e kadar tum ciktilar rope-unverified
        }
        return result

    def _last_hidden_name(self) -> str:
        for n in reversed(self.nodes):
            if n["node_id"] == "final_norm":
                return n["outputs"][0]
        raise _RE("final_norm node missing in IR")

    def execute_node(self, node: dict, ctx: RuntimeContext) -> TensorValue:
        return self.registry.run(node, ctx, self.config.device)
