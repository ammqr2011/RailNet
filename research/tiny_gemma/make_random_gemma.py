"""Generate a random, untrained Gemma3-architecture model with ~1M parameters.

    py -3 research/tiny_gemma/make_random_gemma.py --out research/tiny_gemma/model --seed 0

Writes ``model.safetensors`` (every tensor BF16) and ``config.json`` in the
layout RailNet's compiler and runtime already read for Gemma3 1B, so the same
compile -> verify path runs unchanged.

The weights are the model: they are drawn once from a seeded normal
distribution, truncated to BF16 bits, and never trained. Initialisation follows
HF Gemma3 (linears and embedding ~ N(0, initializer_range), RMSNorm weights 0,
applied as 1 + w).

Caveat: an untrained model's value distribution is not a trained model's, so
bits-per-weight measured here say nothing about Gemma3 1B.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

from railnet.dtypes.bf16 import fp32_array_to_bf16_bits

# Gemma3 layout scaled down. The vocabulary is the only real departure: 262144
# rows would be 33M parameters on their own at hidden 128.
CONFIG = {
    "architectures": ["Gemma3ForCausalLM"],
    "model_type": "gemma3_text",
    "vocab_size": 512,
    "hidden_size": 128,
    "intermediate_size": 512,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "query_pre_attn_scalar": 32,
    "hidden_activation": "gelu_pytorch_tanh",
    "rms_norm_eps": 1e-06,
    "rope_theta": 1000000,
    "rope_local_base_freq": 10000,
    "rope_scaling": None,
    # Short window and pattern 2 so a short prompt exercises both local
    # (layers 0, 2) and global (layers 1, 3) attention.
    "sliding_window": 16,
    "sliding_window_pattern": 2,
    "attn_logit_softcapping": None,
    "final_logit_softcapping": None,
    "initializer_range": 0.02,
    "tie_word_embeddings": True,
    "bos_token_id": 2,
    "eos_token_id": [1],
    "pad_token_id": 0,
    "torch_dtype": "bfloat16",
}

NORM_KEYS = (
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
)


def tensor_shapes(cfg: dict) -> dict[str, tuple[int, ...]]:
    h, inter = cfg["hidden_size"], cfg["intermediate_size"]
    hd = cfg["head_dim"]
    q_out = cfg["num_attention_heads"] * hd
    kv_out = cfg["num_key_value_heads"] * hd
    shapes = {"model.embed_tokens.weight": (cfg["vocab_size"], h)}
    for b in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{b}"
        shapes[f"{p}.self_attn.q_proj.weight"] = (q_out, h)
        shapes[f"{p}.self_attn.k_proj.weight"] = (kv_out, h)
        shapes[f"{p}.self_attn.v_proj.weight"] = (kv_out, h)
        shapes[f"{p}.self_attn.o_proj.weight"] = (h, q_out)
        shapes[f"{p}.self_attn.q_norm.weight"] = (hd,)
        shapes[f"{p}.self_attn.k_norm.weight"] = (hd,)
        shapes[f"{p}.mlp.gate_proj.weight"] = (inter, h)
        shapes[f"{p}.mlp.up_proj.weight"] = (inter, h)
        shapes[f"{p}.mlp.down_proj.weight"] = (h, inter)
        for key in NORM_KEYS:
            shapes[f"{p}.{key}.weight"] = (h,)
    shapes["model.norm.weight"] = (h,)
    return shapes


def generate_bits(cfg: dict, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    std = cfg["initializer_range"]
    out = {}
    # Sorted so the draw order, and therefore every bit, depends only on the seed.
    for name, shape in sorted(tensor_shapes(cfg).items()):
        if len(shape) == 1:
            values = np.zeros(shape, dtype=np.float32)
        else:
            values = rng.normal(0.0, std, size=shape).astype(np.float32)
        out[name] = fp32_array_to_bf16_bits(values).reshape(shape)
    return out


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name in sorted(tensors):
        arr = tensors[name]
        nbytes = arr.size * 2
        header[name] = {
            "dtype": "BF16",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob += b" " * (-len(blob) % 8)  # safetensors pads the header to 8 bytes
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        for name in sorted(tensors):
            f.write(np.ascontiguousarray(tensors[name], dtype="<u2").tobytes())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "model"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tensors = generate_bits(CONFIG, args.seed)
    write_safetensors(out / "model.safetensors", tensors)
    (out / "config.json").write_text(json.dumps(CONFIG, indent=2), encoding="utf-8")

    total = sum(t.size for t in tensors.values())
    linear = sum(t.size for n, t in tensors.items() if t.ndim == 2 and "embed" not in n)
    print(
        f"seed={args.seed} tensors={len(tensors)} parameters={total:,} "
        f"(linear {linear:,}, embedding {tensors['model.embed_tokens.weight'].size:,})"
    )
    print(f"-> {out / 'model.safetensors'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
