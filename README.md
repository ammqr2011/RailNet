# RailNet

**Bit-exact LLM inference from a checkpoint's own weights.** RailNet writes every weight of an
unmodified BF16 or FP16 checkpoint as an exact signed sum of at most three shared values, the
*rails*. A dot product then needs one multiplication per rail instead of one per weight: the
weights' contributions are summed as integers, the rails are combined exactly, and the result is
rounded once. The output is the correctly rounded exact dot product of the original weights: no
quantization, nothing to re-evaluate for accuracy, and the same bits for any tile count, pass
order or batch.

| | |
|---|---|
| **Paper** | *RailNet: Bit-Exact LLM Inference in Hardware via Lossless Weight Decomposition*, A. Negm and M. Negm, SCIBT 2027 (Paper 243, accepted). Camera-ready: [`paper/railnet_ieee_v3.pdf`](paper/railnet_ieee_v3.pdf) · response to the reviewers: [`paper/response_to_reviewers.pdf`](paper/response_to_reviewers.pdf) |
| **Verified on** | 11 open models from 5 families: 18.0 G weights decoded to the checkpoint's exact bits, 0 mismatches |
| **Hardware** | Amaranth RTL of an exact card (12 tiles), whole decode steps bit-identical to the host for three model families; placed and routed on ECP5 and Artix-7, sky130 tile DRC/LVS clean |
| **Status** | Pre-silicon: no physical card has been built yet. Every number below carries its evidence tier |
| **License** | Apache-2.0 |

## Contents

- [How it works](#how-it-works)
- [Evidence tiers](#evidence-tiers)
- [Results at a glance](#results-at-a-glance)
- [Model campaign: 11 models, 5 families](#model-campaign-11-models-5-families)
- [Hardware implementation](#hardware-implementation)
- [Projection to a large card](#projection-to-a-large-card)
- [What is not claimed](#what-is-not-claimed)
- [Repository layout](#repository-layout)
- [Getting started](#getting-started)
- [Reproducing the results](#reproducing-the-results)
- [Documentation](#documentation)
- [Citation](#citation)

## How it works

For a weight matrix $W$ with distinct values $v_k$, the compiler picks rails $R_1,\dots,R_K$ and,
for every value, a route of at most three signed rails with $v_k=\sum_t s_{k,t}R_{r_{k,t}}$
**exactly**. Then

$$
y_j=\sum_{i} w_{ij}x_i=\sum_{r=1}^{K} R_r\,G_{jr},\qquad G_{jr}=\sum_i c_{ijr}\,x_i ,
$$

where $c_{ijr}$ is the signed number of times rail $r$ appears in the route of $w_{ij}$.

| Stage | What it computes | Arithmetic |
|---|---|---|
| **Compile** (once per model) | Rails per tensor (frequency-weighted *k*-means, then coordinate descent) and an exact route of ≤ 3 terms for every distinct value; every weight is then decoded and compared with the checkpoint's bits | Host, offline; a tensor without exact routes is marked `FAILED` and nothing is loaded |
| **Activations** | Each activation block is converted to 32-bit block-fixed integers ($e=\lfloor\log_2\max\lvert x\rvert\rfloor-30$) | The one approximation in the pipeline |
| **Stage A** (per weight) | $G_{jr}$: the activations added into one accumulator per rail and output row | Integer additions only, 44-bit accumulators (no tensor of the 11 models needs more) |
| **Stage B** (per row) | $S_j=\sum_r R_r G_{jr}$ as one integer ($\lvert S_j\rvert<2^{112}$), then **one** round-to-nearest-even to float32 | Exact; one rounding |

Per Gemma 3 1B token the linear layers need **117.6 M rail multiplications instead of 697.8 M
multiply-adds (83.2 % fewer)**, but also 1.31 G integer additions (1.881 route terms per weight),
697.8 M codebook lookups and 117.6 M Stage B shift-and-add steps. In silicon the accumulators
take what the multipliers gave up: 16.0–19.0 pJ per weight in sky130, 0.65–0.78× an exact dense
multiply-accumulate and 1.26–1.46× a non-exact BF16 one.

## Evidence tiers

| Tier | Meaning |
|---|---|
| **MEASURED** | CPU runs on real checkpoints downloaded from Hugging Face |
| **SIMULATED** | RTL simulated cycle by cycle (Amaranth or Verilator); results compared bit for bit with the host |
| **PLACED AND ROUTED** | Open-source implementation flows (Yosys, nextpnr, OpenROAD/OpenLane 2) |
| **MODELLED** | Equations fitted to RTL cycles, with every assumption stated and varied |

All claims are recorded in [`scripts/verify_all_claims.py`](scripts/verify_all_claims.py)
(123 entries, each with its reproduction command, tier and current status) and guarded by over
1,600 tests.

## Results at a glance

Gemma 3 1B unless named (the paper's Table I).

| Tier | Result |
|---|---|
| MEASURED | 18.0 G weights of 11 models exact; 768/768 greedy tokens of the card's arithmetic equal the CPU path's; 384/384 LM-head decisions certified |
| SIMULATED (RTL) | 12-tile card, whole decode steps bit-identical: Gemma 3 1B 100.49 M cycles, Qwen2.5-0.5B 52.09 M, Qwen3-0.6B 61.81 M; 14/14 tokens certified; 10⁹ operator cases, 0 mismatches |
| PLACED AND ROUTED, FPGA | 12 tiles: ECP5-85F 62.89 MHz (+4.10 ns at 50 MHz), 57 % LUT, 80 % BRAM; XC7A200T 63.08 MHz, bitstream at 54.69 MHz |
| PLACED AND ROUTED, ASIC | sky130 tile: 50 MHz at 9 corners, DRC/LVS clean; 16.0–19.0 pJ/weight |
| SIMULATED × P&R | 12 tiles: 100.49 M cycles/token at 62.89 / 50 MHz ⇒ 0.63 / 0.50 tokens/s |
| MODELLED | 4,096 tiles at an assumed 1 GHz: 1,787 tokens/s (weights on die), 453 (one HBM3 stack); model vs. RTL −0.08 % |

## Model campaign: 11 models, 5 families

Every weight compiled, decoded and compared with the checkpoint's BF16 bits; logits and every
layer's hidden state compared with the dense reference; greedy generation compared token for
token (MEASURED, [`research/model_campaign_stats.py`](research/model_campaign_stats.py) →
`results/model_campaign.json`).

| Model | Family | Params | Tensors | Route terms / weight | Weights checked | Bit mismatches | Logits compared | Greedy | Hugging Face |
|---|---|---:|---:|---:|---:|---:|---:|:---:|:---:|
| SmolLM2-135M | llama | 0.13 B | 211 | 1.850 | 134,479,872 | 0 | 147,456 | identical | PASS 3/3 |
| Gemma 3 270M | gemma3 | 0.27 B | 127 | 1.859 | 268,042,240 | 0 | 786,432 | identical | PASS 3/3 |
| SmolLM2-360M | llama | 0.36 B | 225 | 1.873 | 361,758,720 | 0 | 147,456 | identical | PASS 3/3 |
| Qwen2.5-0.5B | qwen2 | 0.49 B | 169 | 1.880 | 357,826,560 | 0 | 455,808 | identical | PASS 3/3 |
| Qwen3-0.6B | qwen3 | 0.60 B | 197 | 1.876 | 595,984,384 | 0 | 455,808 | identical | PASS 3/3 |
| Gemma 3 1B | gemma3 | 1.00 B | 183 | 1.881 | 999,751,680 | 0 | 786,432 | identical | PASS 3/3 |
| TinyLlama 1.1B | llama | 1.10 B | 155 | 1.896 | 1,034,420,224 | 0 | 96,000 | identical | PASS 3/3 |
| Qwen2.5-1.5B | qwen2 | 1.54 B | 197 | 1.900 | 1,543,569,408 | 0 | 303,872 | identical | PASS 3/3 |
| Qwen3-1.7B | qwen3 | 1.72 B | 197 | 1.897 | 1,720,451,072 | 0 | 303,872 | identical | PASS 3/3 |
| Gemma 3 4B | gemma3 | 3.88 B | 239 | 1.906 | 3,879,895,040 | 0 | 524,416 | identical | PASS 3/3 |
| Mistral 7B | mistral | 7.25 B | 225 | 1.928 | 7,113,539,584 | 0 | 65,536 | identical | not run¹ |
| **Total** | **5 families** | **18.35 B** | **2,125** | | **18,009,718,784** | **0** | **4,073,088** | **11/11** | **10/10** |

¹ The float32 Hugging Face reference of Mistral 7B needs about 14.5 GB of RAM, more than the
machine had. "Hugging Face" is RailNet's float64 reference against `transformers`: argmax and
greedy continuation on three prompts each, logit cosine ≥ 0.999 (Qwen2.5-1.5B 0.9990, the others ≥ 0.99998).

All 2,125 tensors compiled at 256 rails with routes of at most three terms; three-term routes are
rare (0.13–1.27 % of a linear layer's weights, 2.38 % in Gemma 3 1B's LM head). A route id
carries 10.4–10.6 bits of information per weight against BF16's 16.

## Hardware implementation

PLACED AND ROUTED with open-source tools (the paper's Table VII). Slack at 50 MHz; WNS at the slow
corner; power at the typical corner.

| FPGA, 12 tiles | Flow | f<sub>max</sub> (MHz) | Slack | LUT | BRAM | DSP |
|---|---|---:|---:|---:|---:|---:|
| Lattice ECP5-85F | Yosys + nextpnr | 62.89 | +4.10 ns | 47,885 (57 %) | 167 / 208 | 37 / 156 |
| Xilinx XC7A200T | Yosys + nextpnr-xilinx | 63.08 | — | 45,686 (17 %) | 129 | 37 / 740 |
| Xilinx XC7A200T | bitstream | 54.69 | +1.72 ns | 43,788 (16 %) | 129 | 37 / 740 |

| sky130A, 50 MHz, 9 corners | Die (mm²) | WNS | DRC / LVS | Power |
|---|---:|---:|:---:|---:|
| Stage B | 0.233 | +0.150 ns | 0 / 0 | 9.4 mW |
| Exact tile, 3 lanes | 2.400 | +0.032 ns | 0 / 0 | 20.5 mW |
| Exact tile, 2 lanes | 1.605 | +3.126 ns | 0 / 0 | 22.0 mW |

Whole decode steps on the 12-tile card RTL (SIMULATED, hidden state and final norm compared bit for
bit with the host, top-8 logits and certified tokens equal):

| Model | Positions (token ids) | Cycles per step | Note |
|---|---|---:|---|
| Gemma 3 1B | 2, 9259 | 103.5 M / 102.7 M / 100.5 M | 1-wide, faster and 8-wide layer unit; 100.49 M is the design point |
| Qwen2.5-0.5B | 785, 6722 | 52.08 M / 52.09 M / 52.09 M | KV cache on chip, KV in card memory, two-term codebooks |
| Qwen3-0.6B | 785, 6722 | 61.81 M | KV in card memory; q/k-norm program on the layer sequencer |

## Projection to a large card

MODELLED (the paper's Eqs. 6–9 and Table VIII). A token takes
$T=\max\big(C/f,\ (W\bar b/8+M_{\mathrm{KV}})/B_{\mathrm{mem}}\big)$ with
$C=C_{\mathrm{pass}}+C_{\mathrm{fix}}+C_{\mathrm{LU}}$; the pass, fixed and layer-unit terms are
fitted to RTL cycles (model vs. RTL: −0.08 %). Single-sequence Gemma 3 1B, one change from the
design point per row:

| Configuration | Tokens/s |
|---|---:|
| (a) 12 tiles as simulated, 62.89 / 50 MHz (SIMULATED cycles at P&R clocks) | 0.63 / 0.50 |
| (b) the same 100.49 M cycles at 1 GHz | 9.95 |
| (c) 12 tiles with the design options, 84.21 M cycles | 11.9 |
| **(d) 4,096 tiles, 1 GHz, weights resident, 256 keys** | **1,787** |
| Layer unit and LM head on the host / one result word per cycle / 4 rails per cycle | 35.2 / 938 / 1,852 |
| Weights streamed at 75 / 50 / 25 % of the 2.59 TB/s needed | 1,342 / 896 / 448 |
| One HBM3 stack: RailNet / dense BF16 / RailNet at 32,768 keys | 453 / 324 / 352 |
| 1,024 / 4,096 / 32,768 keys, 8 attention lanes | 1,550 / 1,306 / 528 |
| the same, 16 attention lanes | 1,667 / 1,461 / 679 |
| Clock 50 / 250 / 500 MHz | 90 / 448 / 896 |
| 1,024 / 8,192 tiles | 774 / 2,315 |

The design point keeps the 11.39 Gbit of coded weights resident (2.78 Mbit per tile); power is
estimated at about 40–69 W at 1,787 tokens/s (sky130 arithmetic energy as an upper bound plus
literature memory energies).

## What is not claimed

- **No physical card.** All hardware results are pre-silicon: RTL simulation, placement and
  routing, and a model. Card memory and PCIe are simulated; the layer unit is not yet placed and
  routed.
- **The 1 GHz clock and the memory bandwidths are assumptions** about a modern node, not
  extrapolations of sky130; the table above varies them.
- **One approximation remains:** the conversion of activations to block-fixed integers. It moved 3
  of 317,952 outputs of 21 Gemma 3 1B layers across a BF16 boundary.
- **Whole RTL decode steps cover two positions per model**; the 768-token and 384-decision results
  run the card's arithmetic on the CPU.
- **The `--precision fp32` CPU backend is not exact** (about 3·10⁻⁵ relative); the default
  (`--backend auto --precision fp64`) is.
- Mistral 7B was not cross-checked against Hugging Face (memory); its RailNet run is exact.

## Repository layout

| Path | Contents |
|---|---|
| [`railnet/`](railnet) | Python package: compiler (`compiler/`, `rails/`, `topology/`), artifact format (`artifacts/`), exact CPU runtime and kernels (`runtime/`, `csrc/`), model adapters (`models/`), serving (`serve.py`), verification (`verification/`), card driver and simulator (`hardware/`, `sim/`), CLI (`cli.py`) |
| [`hardware/rtl/`](hardware/rtl) | Amaranth RTL: exact tiles (`bf16w_tile.py`), card (`card.py`, `card_mem.py`), layer unit and sequencer (`layer_unit.py`, `layer_seq*.py`), NoC, AXI; RTL tests (`test_*.py`) |
| [`hardware/fpga/`](hardware/fpga) | FPGA builds for ECP5 and Artix-7 (`build_fpga.py`, `pnr_harness.py`), PCIe and card wrappers, pin constraints, board simulation |
| [`hardware/asic/`](hardware/asic) | sky130 flows: OpenLane 2 (`ol2/`), OpenLane (`openlane/`), SRAM macros, Caravel wrapper |
| [`hardware/research/`](hardware/research) | Hardware studies: accumulators, timing, KV cache, PPA model, gate-level energy |
| [`research/`](research) | One script per measurement; each writes a JSON file into `results/` and names its evidence tier |
| [`results/`](results) | The measured, simulated and modelled results the paper and the claims database cite (JSON) |
| [`scripts/`](scripts) | `verify_all_claims.py` (the claims database), `fetch_model.py` (download a checkpoint), `rebuild_campaign.py` (download and compile the campaign's models), tool setup |
| [`tests/`](tests) | `unit/`, `exactness/` (bit-exactness end to end), `hardware/` (RTL and driver) |
| [`benchmarks/`](benchmarks) | CPU kernel, first-token, LM-head, loading and FPGA-prototype benchmarks |
| [`paper/`](paper) | SCIBT 2027 camera-ready paper and response to the reviewers (LaTeX + PDF); earlier versions in `paper/earlier/` |
| [`docs/`](docs) | Reference documents; research notes in `docs/research/`, slides in `docs/presentation/`, superseded documents in `docs/archive/` ([index](docs/README.md)) |
| [`examples/`](examples), [`demo/`](demo) | Small usage examples and a demo script |
| [`model_data/`](model_data) | The Gemma 3 1B checkpoint (`model.safetensors`, 1.9 GB) with its config and tokenizer, stored in Git LFS: a plain clone holds only small pointer files, `git lfs install && git lfs pull` fetches the weights, and tests that need them skip without them. Other checkpoints go into `model_data_<name>/` and compiled models into `compiled_<name>/`; both are git-ignored and regenerated with the commands below |
| [`legacy/SuperRail/`](legacy/SuperRail) | An earlier experimental branch of the compiler and runtime, kept for reference |

## Getting started

Requires Python ≥ 3.10.

```bash
git clone https://github.com/ammqr2011/RailNet && cd RailNet
pip install -e ".[dev]"            # + [gemma] for the tokenizer, [hf] for the Hugging Face cross-check,
                                   #   [rtl] for Amaranth and Yosys
pytest -q tests                    # unit and exactness tests on the synthetic model, no download needed
git lfs install && git lfs pull    # optional: the Gemma 3 1B checkpoint in model_data/ (1.9 GB)
```

Without Git LFS, `model_data/` holds small pointer files and the tests that need the real Gemma
weights or a compiled Gemma model skip. Compiled models (`compiled*/`, `*.rnmodel`) are never in git:
`railnet compile` regenerates them.

Download, compile and check a real model (Qwen2.5-0.5B shown; any model of the campaign works):

```bash
python scripts/fetch_model.py Qwen/Qwen2.5-0.5B-Instruct model_data_qwen
railnet compile model_data_qwen/model.safetensors --out compiled_qwen --jobs 4
railnet verify compiled_qwen/manifest.json
railnet verify-source compiled_qwen --source model_data_qwen/model.safetensors   # every weight vs. its BF16 bits
railnet generate compiled_qwen --prompt "The capital of Turkey is" --max-tokens 32
railnet serve compiled_qwen --port 8000 --max-batch 8                           # OpenAI-style HTTP API
```

Gated models (Gemma) need a Hugging Face token in `HF_TOKEN` or `~/.cache/huggingface/token`;
`fetch_model.py` sends it only to huggingface.co. `railnet compile` uses `--rails-policy energy`
by default (rows shorter than 3,000 inputs start at 128 rails, the rest at 256);
`--rails-policy fixed --rails 256` reproduces the campaign. The campaign's compile times are in
`results/model_campaign.json` (11–41 minutes for the seven models timed there); the end-to-end
checks of the larger models need most of 14 GB of RAM.

From Python:

```python
from railnet.compiler.model import compile_model
from railnet.runtime import RailNetModel

compile_model("model_data_qwen/model.safetensors", out_dir="compiled_qwen")
model = RailNetModel.load("compiled_qwen")
logits = model.forward([785, 6722])          # final-token logits, exact, no dense weights
print(model.generate("Merhaba", max_new_tokens=32))
```

## Reproducing the results

| What | Command | Output |
|---|---|---|
| Every claim, rerun and compared with what was recorded | `python scripts/verify_all_claims.py` | `results/claim_verification_matrix.json` |
| The campaign's checkpoints and compiled models (about 33 GB) | `python scripts/rebuild_campaign.py all --jobs 4 --verify` (`--list` names them) | `model_data_<name>/`, `compiled_<name>/` |
| The 11-model campaign table | `python research/model_campaign_stats.py` | `results/model_campaign.json` |
| One model end to end (weights, logits, every layer, greedy, chats) | `python research/second_model_family.py --compiled compiled_qwen --source model_data_qwen/model.safetensors` | `results/<model>_end_to_end.json` |
| Hugging Face cross-check | `python research/crosscheck_hf.py` | `results/crosscheck_hf_*.json` |
| Whole decode step on the card RTL (Verilator, hours) | `python research/rtl_full_model_verilator.py` | `results/rtl_full_model_verilator*.json` |
| Replayable decode trace (the paper's Table VI) | `python research/decode_trace.py` | `results/decode_trace_qwen2_5_0_5b.json` |
| Projection and its sensitivity (Table VIII) | `python research/projection_sensitivity.py` | `results/projection_sensitivity.json` |
| FPGA place and route | `python hardware/fpga/build_fpga.py --help` | `hardware/fpga/build/` |
| sky130 flow | `scripts/setup_sky130_tools.sh`, then [`hardware/asic/ol2/README.md`](hardware/asic/ol2/README.md) | `results/sky130_*.json` |
| The paper | `cd paper && latexmk -pdf railnet_ieee_v3.tex` | `paper/railnet_ieee_v3.pdf` |

Each script's header gives its exact arguments. Heavy runs (large compiles, Verilator steps) need
up to about 14 GB of RAM; run them one at a time.

## Documentation

| Document | What it covers |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/SPEC.md`](docs/SPEC.md) | The representation, compiler and runtime; the technical rules (no hidden dense weights, status labels) |
| [`docs/EXACTNESS.md`](docs/EXACTNESS.md) | What "exact" means at each stage, and how it is checked |
| [`docs/RAILS.md`](docs/RAILS.md) | How many rails, and the measurements behind the default |
| [`docs/ARTIFACT.md`](docs/ARTIFACT.md) | The compiled-model format |
| [`docs/MAIN_DESIGN.md`](docs/MAIN_DESIGN.md), [`docs/CARD_INTERFACE.md`](docs/CARD_INTERFACE.md) | The large card's design; the host interface and board integration |
| [`docs/SERVING.md`](docs/SERVING.md), [`docs/LONG_CONTEXT.md`](docs/LONG_CONTEXT.md) | Serving several users; long contexts and the KV cache |
| [`CHANGELOG.md`](CHANGELOG.md) | Every change, with its evidence |
| [`docs/README.md`](docs/README.md) | Index of all documents |

## Citation

```bibtex
@inproceedings{negm2027railnet,
  author    = {Negm, Ammar and Negm, Mohamed},
  title     = {{RailNet}: Bit-Exact {LLM} Inference in Hardware via Lossless Weight Decomposition},
  booktitle = {Proc. SCIBT 2027},
  year      = {2027},
  note      = {Code: https://github.com/ammqr2011/RailNet}
}
```

See also [`CITATION.cff`](CITATION.cff). Contributions: [`CONTRIBUTING.md`](CONTRIBUTING.md);
security reports: [`SECURITY.md`](SECURITY.md); code of conduct:
[`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).

## License

Apache-2.0, see [`LICENSE`](LICENSE).
