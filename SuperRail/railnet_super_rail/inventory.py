try:
    import ml_dtypes  # noqa: F401  registers bfloat16 with numpy
except ImportError:
    pass

import json
from pathlib import Path
from .model_discovery import discover_model
from .tensor_catalog import (
    build_tensor_catalog,
    summarize_catalog,
    ORDERING_VERSION,
    ORDERING_IS_EXECUTION_VERIFIED,
)


def create_inventory(input_dir: Path, output_path: Path | None = None) -> dict:
    discovery = discover_model(input_dir)
    catalog = build_tensor_catalog(input_dir)

    dtype_counts = {}
    total_bytes = 0
    total_elements = 0

    for item in catalog:
        dtype_counts[item["dtype"]] = dtype_counts.get(item["dtype"], 0) + 1
        total_bytes += item["original_bytes"]
        total_elements += item["element_count"]

    groups = summarize_catalog(catalog)

    result = {
        "discovery": discovery,
        "ordering": {
            "ordering_version": ORDERING_VERSION,
            "ordering_is_execution_verified": ORDERING_IS_EXECUTION_VERIFIED,
            "storage_sequence": "safe_tensors_discovery_order",
            "execution_sequence": "logical_model_execution_order",
            "sequence_id_scope": "global_model (execution_sequence alias, backward compat)",
            "data_offsets_scope": "safetensors_data_section_relative; absolute=file_offsets=data_start+data_offsets",
            "layer_indexing": "zero_based (source tensor name derived, no +1)",
            "note": "Logical ordering != verified execution ordering. Do not set verified=true without reference forward trace.",
        },
        "summary": {
            "tensor_count": len(catalog),
            "total_elements": total_elements,
            "total_bytes": total_bytes,
            "dtype_tensor_counts": dtype_counts,
            "by_category": groups["by_category"],
            "by_role": groups["by_role"],
        },
        "tensors": catalog,
    }

    if output_path:
        Path(output_path).write_text(
            json.dumps(result, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return result
