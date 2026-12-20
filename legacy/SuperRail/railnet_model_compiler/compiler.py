"""Orchestrator: model_data + inventory + (opsiyonel) artifact → compiled_* IR."""

from __future__ import annotations

import json
from pathlib import Path

from . import __version__ as COMPILER_VERSION
from .model_parser import parse_config, describe_architecture
from .graph_ir import build_model_graph
from .shape_inference import infer_shapes
from .binding import load_inventory, bind_tensors
from .schedule import build_schedule, build_memory_plan
from .validator import validate


def compile_model(
    input_dir: str | Path,
    inventory_path: str | Path,
    artifact_dir: str | Path | None,
    output_dir: str | Path,
) -> dict:
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    inv_data = load_inventory(inventory_path)
    inventory_tensors: list[dict] = inv_data["tensors"]

    cfg = parse_config(input_dir)
    arch = describe_architecture(cfg)
    inv_by = {t["name"]: t for t in inventory_tensors}
    # tied-output tespiti.
    arch["tied_output"] = not any("lm_head" in k for k in inv_by)

    nodes = build_model_graph(arch["num_hidden_layers"], arch)
    nodes, shape_errors = infer_shapes(nodes, arch, inv_by)
    nodes, bind_stats = bind_tensors(nodes, inventory_tensors, artifact_dir)
    sched = build_schedule(nodes)
    mem = build_memory_plan(arch, inventory_tensors)
    val = validate(nodes, arch, inv_by)
    val["shape_errors"] = shape_errors
    if shape_errors:
        val["passed"] = False

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "validation").mkdir(exist_ok=True)

    model_ir = {
        "format": "railnet-model-ir",
        "version": "0.1.0",
        "compiler": {
            "name": "railnet-model-compiler",
            "version": COMPILER_VERSION,
            "ordering_version": "gemma3-logical-v1",
            "ordering_is_execution_verified": False,
        },
        "model": arch,
        "execution": {"mode": "decoder_only", "causal": True, "verified": False},
        "graph": {
            "node_count": len(nodes),
            "per_layer_nodes": (len(nodes) - 4) // max(arch["num_hidden_layers"], 1),
            "assumptions": [
                "residual order HF-verified (post_attn/post_ffn norm pre-residual)",
                "per-layer local/global assignment derived from HF config rule; mask parity pending",
                "scale factor 1/sqrt(head_dim); HF parity pending",
                "tied lm_head assumed (no lm_head tensor)",
            ],
        },
    }
    (output_dir / "model.ir.json").write_text(json.dumps(model_ir, indent=2), encoding="utf-8")
    # Tum node attr'lari export edilir (n_heads/factor/perm/theta/...).
    # Executor IR disinda bilgi kullanmaz; eksik attr sese dusurulmez.
    (output_dir / "tensors.ir.json").write_text(
        json.dumps({"nodes": [dict(n) for n in nodes]}, indent=2), encoding="utf-8"
    )
    (output_dir / "execution_schedule.json").write_text(
        json.dumps(sched, indent=2), encoding="utf-8"
    )
    (output_dir / "memory_plan.json").write_text(json.dumps(mem, indent=2), encoding="utf-8")
    (output_dir / "validation" / "shape_report.json").write_text(
        json.dumps({"errors": shape_errors, "count": len(shape_errors)}, indent=2), encoding="utf-8"
    )
    (output_dir / "validation" / "graph_report.json").write_text(
        json.dumps(
            {
                "validation": val,
                "binding": bind_stats,
                "inventory": {
                    "tensors": len(inventory_tensors),
                    "ordering_version": inv_data.get("ordering", {}).get("ordering_version"),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if not val["passed"]:
        raise RuntimeError(f"IR validation failed: {val['errors'][:5]} + shape {shape_errors[:3]}")
    return {
        "output": str(output_dir.resolve()),
        "nodes": len(nodes),
        "validation": val,
        "binding": bind_stats,
        "arch": arch,
    }
