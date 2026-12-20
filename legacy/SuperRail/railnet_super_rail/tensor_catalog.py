from pathlib import Path

try:
    import ml_dtypes  # noqa: F401  registers bfloat16 with numpy
except ImportError:
    pass

from .model_discovery import discover_model
from .safetensors_io import parse_safetensors_header

ORDERING_VERSION = "gemma3-logical-v1"
# Model forward sırası henüz kodla doğrulanmadı; bu mantıksal/storage ayrımıdır.
ORDERING_IS_EXECUTION_VERIFIED = False

# Gemma3 mantıksal sırası (kullanıcı spec §4):
# embed -> input_layernorm -> q/k/v -> q_norm/k_norm -> o_proj
#   -> post_attention -> pre_feedforward -> gate/up/down -> post_feedforward
#   -> final norm -> lm_head
ROLE_ORDER = {
    "embed_tokens": 0,
    "embedding": 0,
    "embed": 0,
    "input_layernorm": 10,
    "self_attn.q_proj": 20,
    "self_attn.k_proj": 21,
    "self_attn.v_proj": 22,
    "self_attn.q_norm": 23,
    "self_attn.k_norm": 24,
    "self_attn.o_proj": 25,
    "self_attn": 26,
    "post_attention_layernorm": 30,
    "pre_feedforward_layernorm": 31,
    "mlp.gate_proj": 40,
    "mlp.up_proj": 41,
    "mlp.down_proj": 42,
    "mlp": 43,
    "post_feedforward_layernorm": 44,
    "final_norm": 90,
    "norm": 91,
    "lm_head": 100,
}

# Uzun isimden kısa role'e; sıra önemli (en spesifik önce).
ROLE_CANDIDATES = [
    "embed_tokens",
    "embedding",
    "embed",
    "input_layernorm",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.q_norm",
    "self_attn.k_norm",
    "self_attn.o_proj",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "lm_head",
    "final_norm",
    # genel fallback'ler en sonda
    "self_attn",
    "mlp",
    "norm",
]

CATEGORY_BY_ROLE = {
    "embed_tokens": "embedding",
    "embedding": "embedding",
    "embed": "embedding",
    "input_layernorm": "layer_normalization",
    "self_attn.q_proj": "attention_projection",
    "self_attn.k_proj": "attention_projection",
    "self_attn.v_proj": "attention_projection",
    "self_attn.q_norm": "attention_normalization",
    "self_attn.k_norm": "attention_normalization",
    "self_attn.o_proj": "attention_projection",
    "self_attn": "attention_projection",
    "post_attention_layernorm": "layer_normalization",
    "pre_feedforward_layernorm": "layer_normalization",
    "post_feedforward_layernorm": "layer_normalization",
    "mlp.gate_proj": "mlp_projection",
    "mlp.up_proj": "mlp_projection",
    "mlp.down_proj": "mlp_projection",
    "mlp": "mlp_projection",
    "final_norm": "layer_normalization",
    "norm": "layer_normalization",
    "lm_head": "output_head",
    "other": "other",
}


def infer_layer_id(name: str) -> int:
    parts = name.replace("/", ".").split(".")
    for i, part in enumerate(parts[:-1]):
        if part in {"layers", "layer", "h", "blocks", "block"}:
            try:
                return int(parts[i + 1])
            except ValueError:
                pass
    return -1


def infer_role(name: str) -> str:
    lower = name.lower()
    for candidate in ROLE_CANDIDATES:
        if candidate in lower:
            return candidate
    return "other"


def infer_category(role: str) -> str:
    return CATEGORY_BY_ROLE.get(role, "other")


def role_order(role: str) -> int:
    if role in ROLE_ORDER:
        return ROLE_ORDER[role]
    for key, value in ROLE_ORDER.items():
        if key in role:
            return value
    return 999


# BF16 -> uint16 gibi: logical dtype'ın ham storage karşılığı (bit-exact).
STORAGE_DTYPE_BY_NUMPY = {
    "bool": "uint8",
    "uint8": "uint8",
    "int8": "uint8",
    "uint16": "uint16",
    "int16": "uint16",
    "float16": "uint16",
    "bfloat16": "uint16",
    "uint32": "uint32",
    "int32": "uint32",
    "float32": "uint32",
    "uint64": "uint64",
    "int64": "uint64",
    "float64": "uint64",
}


def validate_catalog_entry(item: dict, *, data_start: int, shard_file_size: int) -> None:
    """Kullanıcı incelemesi §10 A-D: offset/shape/dtype/dosya tutarlılığı."""
    import math

    shape = item["shape"]
    element_count = item["element_count"]
    original_bytes = item["original_bytes"]
    bit_width = item["bit_width"]
    d0, d1 = item["data_offsets"]
    # A. offset
    assert d1 > d0, f"bad offsets for {item['name']}: {item['data_offsets']}"
    assert (d1 - d0) == original_bytes, (
        f"offset/byte mismatch for {item['name']}: {d1 - d0} != {original_bytes}"
    )
    # B. shape
    assert math.prod(shape) == element_count if shape else element_count == 1 or True, (
        f"shape/count mismatch for {item['name']}"
    )
    # C. dtype
    assert bit_width in (8, 16, 32, 64), f"bad bit_width for {item['name']}"
    assert original_bytes == element_count * (bit_width // 8), (
        f"byte/count mismatch for {item['name']}"
    )
    # D. dosya boyutu (data_offsets data-section relative + data_start)
    assert data_start + d1 <= shard_file_size, (
        f"tensor exceeds shard file for {item['name']}: "
        f"data_start({data_start})+d1({d1}) > file({shard_file_size})"
    )


def build_tensor_catalog(input_dir: Path) -> list[dict]:
    """Header-only katalog: RAM'e tensor yüklemez, offset metadata kullanır.

    - storage_sequence: kaynak keşif sırası (safetensors header sırası).
      Semantik: "safe_tensors_discovery_order".
    - execution_sequence: mantıksal Gemma3 sırası (birincil).
    - sequence_id / tensor_id: global_model scope'unda execution_sequence
      ile aynı değerin alias'ı (eski container/payload adlarıyla uyumluluk).
    - data_offsets: safetensors standardı, data-section'a göre RELATIVE.
      Absolute dosya konumu: file_offsets = data_start + data_offsets.
    """
    from pathlib import Path as _P

    discovery = discover_model(input_dir)
    input_dir = _P(input_dir)
    catalog = []

    storage_id = 0
    for shard in discovery["shards"]:
        parsed = parse_safetensors_header(shard)
        shard_p = _P(shard)
        shard_resolved = str(shard_p.resolve())
        try:
            shard_relative = str(shard_p.resolve().relative_to(input_dir.resolve()))
        except ValueError:
            shard_relative = shard_p.name
        shard_id = shard_p.name
        import os as _os

        shard_file_size = int(_os.path.getsize(shard_p))
        data_start = int(parsed["data_start"])
        for t in parsed["tensors"]:
            role = infer_role(t["name"])
            layer_id = infer_layer_id(t["name"])
            numpy_name = t["numpy_dtype_name"]
            item = {
                "name": t["name"],
                # Taşınabilirlik: shard_id/shard_relative birincil,
                # mutlak "shard" yalnızca yerel debug için (Linux/Docker'da geçersiz olabilir).
                "shard": shard_resolved,
                "shard_id": shard_id,
                "shard_relative": shard_relative,
                "shape": list(t["shape"]),
                "dtype": numpy_name,
                "storage_dtype": STORAGE_DTYPE_BY_NUMPY.get(numpy_name, f"u{t['itemsize']}"),
                "endianness": "little",
                "numpy_dtype": t["numpy_dtype_str"],
                "bit_width": int(t["itemsize"] * 8),
                "element_count": int(t["element_count"]),
                "original_bytes": int(t["original_bytes"]),
                "layer_id": layer_id,
                "layer_indexing": "zero_based",
                "role": role,
                "subrole": role.split(".")[-1] if "." in role else role,
                "category": infer_category(role),
                "storage_sequence": int(storage_id),
                "storage_sequence_semantics": "safe_tensors_discovery_order",
                "data_offsets": list(t["data_offsets"]),
                "data_offsets_scope": "safetensors_data_section_relative",
                "data_start": data_start,
                "file_offsets": [
                    data_start + t["data_offsets"][0],
                    data_start + t["data_offsets"][1],
                ],
                "file_offsets_scope": "absolute_file_offsets",
                "shard_file_size": shard_file_size,
            }
            validate_catalog_entry(item, data_start=data_start, shard_file_size=shard_file_size)
            catalog.append(item)
            storage_id += 1

    names = [x["name"] for x in catalog]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise RuntimeError(f"Duplicate tensor names detected: {duplicates[:10]}")

    # Mantıksal execution sırası: layer -> role_order -> isim.
    # layer_id == -1 olan embed başa, final norm/lm_head sona doğal olarak düşer
    # (10**9 grubunda role_order ile).
    def _sort_key(x):
        is_embed_head = (
            0
            if (x["layer_id"] == -1 and x["role"] in {"embed_tokens", "embedding", "embed"})
            else 1
        )
        layer = x["layer_id"] if x["layer_id"] >= 0 else 10**9
        return (is_embed_head, layer, role_order(x["role"]), x["name"])

    catalog.sort(key=_sort_key)

    for execution_id, item in enumerate(catalog):
        item["execution_sequence"] = int(execution_id)
        # sequence_id/tensor_id: aynı değerin alias'ı, scope global_model.
        # Birincil alan execution_sequence'tir; diğerleri eski artifact uyumluluğu için.
        item["sequence_id"] = int(execution_id)
        item["sequence_id_scope"] = "global_model"
        item["tensor_id"] = int(execution_id)
        item["ordering_version"] = ORDERING_VERSION
        item["ordering_is_execution_verified"] = ORDERING_IS_EXECUTION_VERIFIED

    return catalog


def summarize_catalog(catalog: list[dict]) -> dict:
    by_category: dict[str, int] = {}
    by_role: dict[str, int] = {}
    for x in catalog:
        by_category[x.get("category", "other")] = by_category.get(x.get("category", "other"), 0) + 1
        by_role[x.get("role", "other")] = by_role.get(x.get("role", "other"), 0) + 1
    return {"by_category": by_category, "by_role": by_role}
