# RailNet — Gemma 3 Lossless Artifact + Model IR + Reference Runtime

Gemma 3 1B IT (`model_data/`, SafeTensors, BF16) için:

- tensor inventory (header-only, streaming),
- blok bazlı adaptive lossless artifact (RAW / dictionary / XOR-RLE / bit-plane),
- bit-exact doğrulama,
- validated Model IR (graph + shape + schedule + binding),
- doğruluk odaklı CPU reference runtime iskeleti.

## Durum

| Component | Status | Verification |
|---|---|---|
| Inventory (340 tensor, 26 layer) | Complete | PASS |
| Lossless artifact `full_artifact/` (340/340) | Complete | Bit-exact PASS, ratio ~1.37x |
| Fast artifact check (`check`) | Complete | 15477 blok header/sha PASS |
| Full binding (340 bound + tied alias) | Complete | 340/340 |
| Model IR `compiled_gemma3/` (706 node) | Complete | validator PASS |
| Runtime tensor store (`ArtifactTensorStore`) | Complete | 25 test PASS, 10-tensor byte proof PASS |
| Graph executor (810 node, 26 layer forward) | Implemented | smoke PASS (logits [1,1,262144]); rope placeholder, parity yok |
| Real Gemma ops (1+w norm, residual duzeni, GQA) | Reference-verified | HF 5.17 karsilastirmasi PASS (max err ~5e-7) |
| RoPE / sliding-window mask | Missing (identity + full-causal) | PHASE 4 |
| Graph executor | Missing | PHASE 2 |
| Real RoPE | Missing (identity placeholder) | PHASE 4 |
| Single-layer / full forward parity | Missing | PHASE 5-7 |
| Real memory planner | Missing (sembolik) | PHASE 8 |
| Super Rail / approximate runtime | Missing | PHASE 10-11 (runtime parity sonrası) |
| Rail RTL | Missing (temsili hedef) | PHASE 12 |

`ordering_is_execution_verified=false` — schedule forward-trace ile doğrulanmadan `true` yapılmaz.
Lossless ve approximate (Super Rail) modları ayrı tutulur.

## Kurulum

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-test.txt  # testler icin
```

## Kullanim

```powershell
# 1. Envanter
python -m railnet_super_rail.cli inventory --input model_data --output inventory.json

# 2. Encode (tam artifact)
.\run_encode.ps1

# 3. Hizli butunluk kontrolu (decode yok)
.\run_check.ps1

# 4. Bit-exact dogrulama (yavas, tum modeli decode eder)
.\run_verify.ps1

# 5. Model IR derle
.\run_compile_ir.ps1

# 6. Testler
python -m pytest tests/ -q
```

Tekil komutlar:

```powershell
python -m railnet_super_rail.check_artifact --input model_data --encoded full_artifact
python -m railnet_model_compiler.cli --help
```

## Klasorler

- `railnet_super_rail/` — inventory, streaming encoder, codec'ler, container, verifier, check
- `railnet_model_compiler/` — Model IR v0.1 (parser, graph, shape, binding, schedule, memory-isaret, validator)
- `railnet_runtime/` — reference runtime iskeleti (`ops.py`); executor PHASE 2
- `model_data/` — kaynak model (repo disi veri)
- `full_artifact/` — tam lossless artifact (340 payload)
- `artifact_single/` — tek tensor (`up_proj`) kanit artifact'i
- `compiled_gemma3/` — uretilmis Model IR
- `tests/` — unit + integration testleri

## Notlar

- Blok birimi ELEMENT'tir (dtype-bağımsız); BF16'da 65536 element = 128 KiB.
- `data_offsets` safetensors standardinda data-section relative; absolute konum `file_offsets = data_start + data_offsets`.
- İlk sürüm SafeTensors odaklıdır. `.bin`, `.pt`, `.pth`, GGUF bilinçli olarak desteklenmez.
