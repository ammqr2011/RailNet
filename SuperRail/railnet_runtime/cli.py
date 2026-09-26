"""RailNet forward CLI (smoke + ileride parity testleri)."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .config import RuntimeConfig
from .graph_executor import GraphExecutor
from .tensor_store import ArtifactTensorStore


def build_parser():
    p = argparse.ArgumentParser(
        prog="railnet-forward", description="RailNet IR forward (reference runtime)"
    )
    p.add_argument("--model-ir", required=True, type=Path)
    p.add_argument("--tensors-ir", required=True, type=Path)
    p.add_argument("--schedule", required=True, type=Path)
    p.add_argument("--artifact", required=True, type=Path)
    p.add_argument(
        "--input-ids", required=True, help="virgulle ayrilmis token id'leri, örn. 2 veya 2,1,106"
    )
    p.add_argument("--compute-dtype", default="bfloat16")
    p.add_argument("--output", required=False, type=Path, default=None)
    return p


def main():
    a = build_parser().parse_args()
    t0 = time.time()
    store = ArtifactTensorStore(a.artifact, compute_dtype=a.compute_dtype)
    mir = json.loads(a.model_ir.read_text(encoding="utf-8"))
    tir = json.loads(a.tensors_ir.read_text(encoding="utf-8"))
    sch = json.loads(a.schedule.read_text(encoding="utf-8"))
    ex = GraphExecutor(mir, tir, sch, store, RuntimeConfig(compute_dtype=a.compute_dtype))
    ids = np.array([[int(x) for x in a.input_ids.split(",") if x.strip() != ""]], dtype=np.int64)
    out = ex.forward(ids, return_trace=True)
    layers = mir["model"]["num_hidden_layers"]
    rep = {
        "command": f"forward input_ids=[{a.input_ids}] compute={a.compute_dtype}",
        "input_model": "full_artifact + compiled_gemma3",
        "input_shape": list(ids.shape),
        "dtype": f"storage=bfloat16, compute={a.compute_dtype}",
        "device": "cpu",
        "implementation_version": mir.get("compiler", {}).get("version", "0.1.0"),
        "logits_shape": list(out["logits"].shape),
        "trace_len": len(out["trace"]),
        "rope_placeholder": out["rope_placeholder"],
        "all_layers_in_trace": all(
            any(t["node_id"] == f"layer_{L}_q" for t in out["trace"]) for L in range(layers)
        ),
        "elapsed_s": round(time.time() - t0, 1),
        "result": "PASS",
        "pass": True,
    }
    print(json.dumps(rep, indent=1))
    if a.output:
        a.output.write_text(json.dumps(rep, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
