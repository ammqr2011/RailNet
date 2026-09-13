"""Hızlı artifact bütünlük kontrolü (decode yok).

Kontroller (Phase 2 başarı kriterleri):
- tensor sayısı inventory ile eşleşiyor
- her tensor shape/dtype eşleşiyor
- payload dosyası var, blok header'ları tutarlı
- blok tablosu (offset/size/sha) monoton ve eksiksiz
- tied alias ayrıca raporlanır (binding tarafında)
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

from .container import MAGIC, VERSION


def check_artifact(input_dir: str | Path, encoded_dir: str | Path) -> dict:
    from .tensor_catalog import build_tensor_catalog

    input_dir, encoded_dir = Path(input_dir), Path(encoded_dir)
    catalog = build_tensor_catalog(input_dir)
    inv_by = {t["name"]: t for t in catalog}
    manifest = json.loads((encoded_dir / "manifest.json").read_text(encoding="utf-8"))
    table = json.loads((encoded_dir / "tensor_table.json").read_text(encoding="utf-8"))
    tab_by = {r["name"]: r for r in table}

    errors: list[str] = []
    if len(catalog) != len(table):
        errors.append(f"tensor count: inventory={len(catalog)} artifact={len(table)}")

    checked_blocks = 0
    for item in catalog:
        name = item["name"]
        rec = tab_by.get(name)
        if rec is None:
            errors.append(f"missing in artifact: {name}")
            continue
        if list(rec.get("shape", [])) != list(item["shape"]):
            errors.append(f"shape mismatch: {name}")
        if rec.get("dtype", rec.get("logical_dtype")) != item["dtype"]:
            errors.append(f"dtype mismatch: {name}")
        if not rec.get("sha256_original"):
            errors.append(f"missing sha: {name}")
        blocks = rec.get("blocks", [])
        if len(blocks) != int(rec.get("block_count", -1)):
            errors.append(f"block_count table mismatch: {name}")
        # payload dosyası + blok header zinciri
        p = encoded_dir / rec["payload"]
        if not p.exists():
            errors.append(f"missing payload file: {name}")
            continue
        with p.open("rb") as f:
            hdr = f.read(16)
            if len(hdr) != 16:
                errors.append(f"truncated file header: {name}")
                continue
            magic, ver, nblocks = struct.unpack("<4sIQ", hdr)
            if magic != MAGIC or ver != VERSION or nblocks != len(blocks):
                errors.append(f"payload header mismatch: {name}")
                continue
            pos = 16
            for b in blocks:
                bh = f.read(25)
                if len(bh) != 25:
                    errors.append(f"truncated block header: {name} id={b.get('block_id')}")
                    break
                mode, start, count, plen = struct.unpack("<BQQQ", bh)
                if b.get("payload_offset") != pos + 25 or b.get("payload_size") != plen:
                    errors.append(f"block offset/size mismatch: {name} id={b.get('block_id')}")
                    break
                if b.get("element_start") != start or b.get("element_count") != count:
                    errors.append(f"block range mismatch: {name} id={b.get('block_id')}")
                    break
                if not b.get("sha256"):
                    errors.append(f"missing block sha: {name} id={b.get('block_id')}")
                    break
                f.seek(plen, 1)
                pos += 25 + plen
                checked_blocks += 1

    return {
        "passed": len(errors) == 0,
        "inventory_tensors": len(catalog),
        "artifact_tensors": len(table),
        "checked_blocks": checked_blocks,
        "error_count": len(errors),
        "errors": errors[:20],
        "manifest": {"tensors": manifest.get("tensors"), "ratio": manifest.get("compression_ratio")},
    }


def build_parser():
    import argparse

    p = argparse.ArgumentParser(
        prog="railnet-artifact-check",
        description="Hizli artifact butunluk kontrolu (decode yok; header/offset/sha/shape tutarliligi)",
    )
    p.add_argument("--input", required=True, type=Path, help="model_data dir")
    p.add_argument("--encoded", required=True, type=Path, help="artifact dir (full_artifact)")
    return p


def main():
    import json

    args = build_parser().parse_args()
    result = check_artifact(args.input, args.encoded)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
