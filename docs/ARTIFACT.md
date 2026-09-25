# RailNet Artifact

## Compiled directory (the working format)

`railnet compile model.safetensors --out compiled/` produces:

```
compiled/
  manifest.json                      # config, source_model, tokenizer, constants, per-tensor index, verdict, sha256
  layers/layer_00/q_proj.json        # rail table + routing table + shape + sha256
  layers/layer_00/q_proj.routeids.npy  # per-weight route index, bit-packed at
                                       # ceil(log2 K) bits (K = distinct values used)
  ...
```

`RailNetModel.load("compiled/")` runs from this. Norm vectors and the tied
embedding are **not** in the artifact — they are streamed from `source_model`
(the original safetensors) at runtime (compression not claimed for those,
spec 50). So the compiled directory is only runnable next to its safetensors.

`verify_checksum` (manifest + each tensor JSON) and `compiler.model.verify_compiled`
(structure, shapes, rail-id bounds) validate a directory.

## Single-file `.rnmodel` (format version 2) — runnable

```bash
railnet pack compiled --out model.rnmodel --source model_data/model.safetensors
railnet verify model.rnmodel                 # header + every section's SHA-256
railnet verify-source model.rnmodel          # decode every weight vs the checkpoint
railnet generate model.rnmodel --prompt "Hello"
```

`RailNetModel.load("model.rnmodel")` runs straight from the file
(`railnet/artifacts/rnmodel.py`). Layout:

```
b"RNET"  u32 version=2  u64 header_len  <header JSON>  <pad to 64>
<section 0> <pad to 64> <section 1> ...
```

Each section is a raw little-endian array at a 64-byte-aligned offset, read
back with `np.memmap`, so opening the file costs nothing until a tensor is
touched. The header records each section's offset, length, dtype, shape and
SHA-256, and carries its own SHA-256 over the rest of itself: header hash →
section hashes → bytes.

How the three questions this section used to list were answered:

1. **Norms + embedding.** Every non-compiled tensor of the checkpoint except the
   embedding (norm weights, attention biases) is copied in raw — they are tiny
   (0.27 MB for Gemma3 1B). The embedding (~604 MB; compression is not claimed
   for it) is **referenced** by default: the header pins its name, shape and
   SHA-256, and the loader checks the external safetensors against that hash,
   refusing a checkpoint that does not match. `--include-embedding` copies it in
   and the file needs nothing else at all.
2. **Route maps.** Binary sections, not base64 in the header: the bit-packed
   route-id map exactly as the compiled directory stores it, plus the routing
   table as arrays (`route_keys`, `route_len`, flat `route_rail`, packed
   `route_neg` sign bits). This is what makes the file smaller than the
   directory — the directory's `indent=2` JSON routing table is ~51× larger
   than the same table packed binary (docs/MEMORY.md).
3. **Config + tokenizer.** The HF config lives in the header; `tokenizer.json`
   is embedded by default (`--no-tokenizer` to skip) and used directly.

Measured on the real Gemma3 1B artifact (`results/rnmodel_verification.json`):

| | bytes | vs dense BF16 |
|---|---:|---|
| compiled linears inside the file | 1,122,363,520 | **0.804×** |
| the same content as a compiled directory | 1,208,062,224 | 0.866× |
| whole file (+ norms, config, tokenizer; embedding referenced) | 1,156,331,448 | — |

**Load time** (`compiled_v2.rnmodel`, `benchmarks/benchmark_loading_times.py --repeat 3`, medians,
a desktop with other applications running — `results/model_loading_benchmark.json` also holds the
previous code measured the same way):

| | now | before 2026-09-25 |
|---|---:|---:|
| open, `verify=False` (sections and embedding mapped, nothing read) | **0.057 s**, +3 MB | 3.55 s, +1,155 MB |
| open, `verify=True` (every section and the referenced embedding hashed) | 8.0 s | 9.6 s |
| every layer's route ids unpacked | 10.5 s | 86.2 s |
| open, then the first token's logits | **16.0 s** | 98.5 s |

`railnet run` / `railnet generate` verify by default; `--no-verify` opens fast (run `railnet verify`
on the file once instead).

Packing is lossless by construction and verified: `research/verify_rnmodel.py`
rebuilds every `CompiledTensor` from both the file and the directory and
requires identical term tables, route ids, rails, scale and shape — so the
file inherits the directory's forward-pass results — then decodes every weight
and checks it against the checkpoint's BF16 bits.

The compiled directory remains the compiler's working output and the format
`--resume` operates on; `.rnmodel` is the distribution/runtime artifact.

## Card image (`.rncard`) — the INT8 model for the RailNet card

`.rnmodel` carries the lossless BF16 model for the CPU runtime. The card's tile grid is INT8
W8A16, so it gets its own artifact (`railnet/artifacts/card_image.py`):

```bash
railnet pack-card model_data/model.safetensors --out model.rncard   # --per-tensor for one scale per tensor
python research/verify_card_image.py model.rncard --all              # hashes + decode every weight
```

It uses the same container (magic, version, self-checksummed JSON header, 64-byte-aligned
sections, each with its own SHA-256), with `"kind": "card-int8"` in the header. For every
linear it stores:
- the integer rails (≤ 32, each fitting the tile's signed 8-bit rail memory);
- the 27-bit codebook words of the routes the tensor uses (≤ 256: one per int8 value);
- a **one-byte codebook index per weight**;
- the dequantization scales (per output row by default).

It does not depend on the tile count; `RailNetPCIeDriver.load_card_image()` packs the
per-group words for the card it is talking to, and `dispatch_layer(name, x)` runs a layer by
name.

Measured on Gemma3 1B: 182 linears, **701,825,024 bytes** (~0.50× the dense BF16 linears),
packed in ~205 s. All 697,761,792 weights decode exactly to an independent per-row int8
quantization of the checkpoint (`results/card_image_verification.json`). What the image gives
up against BF16 is quantization. On a small sample, per-row int8 with full-range int16
activations left Gemma3 1B's greedy output identical to BF16 (`results/int8_quality.json`).
Per-tensor scales did measurably worse.

### Legacy v1 container

`artifacts.write_rnmodel` writes the old JSON-header-only container (version 1),
which was never runnable. `RailNetModel.load` still detects it and reports the
old `NotImplementedError`; `railnet verify` reads its header. Kept so existing
files and tests stay valid.
