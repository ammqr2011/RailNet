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

Packing is lossless by construction and verified: `research/verify_rnmodel.py`
rebuilds every `CompiledTensor` from both the file and the directory and
requires identical term tables, route ids, rails, scale and shape — so the
file inherits the directory's forward-pass results — then decodes every weight
and checks it against the checkpoint's BF16 bits.

The compiled directory remains the compiler's working output and the format
`--resume` operates on; `.rnmodel` is the distribution/runtime artifact.

### Legacy v1 container

`artifacts.write_rnmodel` writes the old JSON-header-only container (version 1),
which was never runnable. `RailNetModel.load` still detects it and reports the
old `NotImplementedError`; `railnet verify` reads its header. Kept so existing
files and tests stay valid.
