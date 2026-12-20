"""Tensor binding: IR weight ref → inventory + artifact payload."""

from __future__ import annotations

import json
from pathlib import Path


def load_inventory(inventory_path: str | Path) -> dict:
    return json.loads(Path(inventory_path).read_text(encoding="utf-8"))


def load_artifact_table(artifact_dir: str | Path | None) -> dict:
    if not artifact_dir:
        return {}
    t = Path(artifact_dir) / "tensor_table.json"
    if not t.exists():
        return {}
    return {r["name"]: r for r in json.loads(t.read_text(encoding="utf-8"))}


def bind_tensors(
    nodes: list[dict], inventory_tensors: list[dict], artifact_dir: str | Path | None
) -> tuple[list[dict], dict]:
    inv = {t["name"]: t for t in inventory_tensors}
    art = load_artifact_table(artifact_dir)
    stats: dict = {
        "bound": 0,
        "unbound_artifact": 0,
        "missing_inventory": [],
        "tied": 0,
        "aliases": [],
    }
    for n in nodes:
        w = n.get("weights")
        if not w:
            n["weight_ref"] = None
            continue
        if "tied" in w:
            # Tied head ayrı payload taşımaz; embed storage'u paylaşır (shared_storage).
            base = "model.embed_tokens.weight"
            base_art = art.get(base)
            n["weight_ref"] = {
                "tensor_name": base,
                "tied": True,
                "tensor_id": inv.get(base, {}).get("tensor_id"),
                "alias_of": inv.get(base, {}).get("tensor_id"),
                "binding_mode": "shared_storage",
                "artifact": str(artifact_dir) if artifact_dir else None,
                "payload": base_art.get("payload") if base_art else None,
                "block_count": base_art.get("block_count") if base_art else None,
                "sha256": base_art.get("sha256_original") if base_art else None,
                "binding": "tied-embedding-assumed" if base in inv else "missing",
            }
            stats["tied"] += 1
            continue
        if w not in inv:
            n["weight_ref"] = {"tensor_name": w, "binding": "missing-in-inventory"}
            stats["missing_inventory"].append(w)
            continue
        a = art.get(w)
        n["weight_ref"] = {
            "tensor_name": w,
            "tensor_id": inv[w].get("tensor_id"),
            "execution_sequence": inv[w].get("execution_sequence"),
            "dtype": inv[w].get("dtype"),
            "shape": inv[w].get("shape"),
            "artifact": str(artifact_dir) if artifact_dir else None,
            "payload": a.get("payload") if a else None,
            "block_count": a.get("block_count") if a else None,
            "sha256": a.get("sha256_original") if a else inv[w].get("sha256"),
            "binding": "bound" if a else "inventory-only (artifact missing)",
        }
        if a:
            stats["bound"] += 1
        else:
            stats["unbound_artifact"] += 1
    # Tied alias kaydı: ayrı tensor_id tüketmez, embed'in storage'unu paylaşır.
    if "model.embed_tokens.weight" in inv:
        stats["aliases"] = [
            {
                "alias": "lm_head (tied)",
                "alias_of": inv["model.embed_tokens.weight"].get("tensor_id"),
                "tensor_name": "model.embed_tokens.weight",
                "binding_mode": "shared_storage",
            }
        ]
    return nodes, stats
