# RailNet — Project Reality Audit

Phase 0 deliverable of `.claude/loop.md` (§4, §18). One table mapping each
load-bearing claim to the evidence that actually exists, its status, the risk it
carries, and what would raise it.

**Audit basis:** everything below was re-derived by running things on
2026-09-11/12, not by reading the documents. Where a claim could not be
reproduced, it says so. **Updated 2026-09-14/15** (see rows marked "Updated"
below and `docs/LOOP_LOG.md`'s newest entry for the full turn) — re-derived the
same way, not by reading the prior version of this table.

| | |
|---|---|
| Base commits | `1965b04` → `411cd1a` → `a4216a4` → `9058fdc` → `cc24e7f` |
| Host | Windows 11, Python 3.14, no FPGA board, no commercial PDK, no silicon |
| EDA (native) | Yosys 0.38, OpenROAD, Magic 8.3.483, Netgen 1.5.270, KLayout 0.29.1 — inside `efabless/openlane:latest` (`sha256:26719ced90c3…`) |
| EDA (host) | `yowasp-yosys` 0.68 / `yowasp-nextpnr-ecp5` 0.11.1 (WebAssembly) |
| PDK | sky130A via `volare` `c6d73a35f524070e85faff4a6a9eef49553ebc2b` |
| Liberty | `sky130_fd_sc_hd__tt_025C_1v80.lib` (334 usable cells, 94 skipped) |

## Evidence classes

Per `.claude/loop.md` §3.2: `MEASURED`, `SIMULATED`, `FORMALLY_VERIFIED`,
`ANALYTICAL`, `ESTIMATED`, `PROJECTED`, `NOT_IMPLEMENTED`, `BLOCKED`.
Nothing in this repository is `SILICON-MEASURED`, and nothing is
`FPGA-MEASURED`: there is no board.

---

## 1. Claim table

| Claim | Evidence | Status | Risk | Required next step |
|---|---|---|---|---|
| Rail decomposition is bit-exact vs a dense reference | Full test suite green (`pytest -q`, exit 0); 9 new ASIC tests added this session | `SIMULATED` | Low | Keep; extend property/fuzz coverage (loop.md §12) |
| Gemma3 1B full-model rail ≡ dense, 26/26 layers, 0/262144 logit-bit mismatch | **RE-RUN 2026-09-12 AND IT FAILS HERE.** `verify_compiled` PASS (182/182), `verify_generation` PASS (`token_sequence_exact: true`), but `verify_forward` **FAIL**: `logit_bf16_mismatch: 281` of 262,144 (~0.1%), `all_layers_exact: false`. Profile: `first_divergent_layer: 2` — layers 0 and 1 are exact — then 20 of 26 layers differ by only 2–6 bf16 values each | `MEASURED` (this host) | Medium — the *number* does not reproduce here, but the cause is now known and is not RailNet's math | **Resolved as a platform effect, not a defect.** The Fraction oracle (`docs/EXACTNESS.md` Tier 2) was run on layer 2, the first divergent layer: in exact rational arithmetic with no rounding until the final cast, `rail_oracle` and `dense_oracle` agree **bit-for-bit**. The rail representation and kernel are mathematically exact, so the 281 bits come from floating-point evaluation differing between this host (Windows/NumPy) and the one that produced the published result (almost certainly macOS). Caveat: the oracle covered 4 output rows of one layer, not the whole model. Restate the claim as platform-dependent, or pin the reference platform |
| The compiled artifact was built from the weights in `model_data/` | Verified bit-exact: `routeids` equals the source bf16 bit array element-for-element across 3 tensors in 2 layers (≈17 M elements, 0 mismatches) | `MEASURED` | Low | None — this is what rules out "wrong checkpoint" as the cause of the 281 bits |
| A compiled artifact is portable between machines | **It was not.** `compiled/manifest.json` records `/Volumes/SSD/…` absolute macOS paths, and `_resolve()` returned any absolute path unchecked, so `RailNetModel.load()` raised `FileNotFoundError` on every other host. Fixed this session; regression test added | `MEASURED` → fixed | Medium (was: nobody but the original author could reproduce anything) | Recompiles should record paths relative to the artifact |
| **Generation attends to the prompt — Updated 2026-09-14/15** | **It did not, for every token generated before this fix.** The KV-cache fix (commit `5a75fd6`) existed in the repo but had never been merged to `main`; every decoded token attended only to itself. Merged this turn, re-verified against real Gemma3 1B (`--backend numpy`): 182/182 tensors, 26/26 layers, 262,144/262,144 logit bits, greedy generation all identical to dense | `MEASURED` → fixed | Was **Critical** (generation looked plausible but was structurally broken) | None — merged and reproduced |
| **`railnet` CLI runs at all — Updated 2026-09-14/15** | **It did not.** `pip install -e .` pointed at `F:\Projects\...`, the project's location before a drive move to `D:` that predates this session — every `railnet` invocation raised `ModuleNotFoundError`. Fixed by re-running the editable install; the documented Quick Demo (`inspect`/`compile`/`verify`/`generate`) was then exercised end-to-end against the real checkpoint and produced correct output | `MEASURED` → fixed | Was **Critical** (the CLI in the README's own Quick Demo did not run) | None — fixed |
| **RTL: FP32 rounding, CDC ordering, StageB busy timing — Updated 2026-09-14/15** | 6 real bugs found by a 4-agent audit and fixed, each with a regression test verified failing on pre-fix code: `Fp32ToBf16` collapsed Inf/NaN into a large finite value; the FP32 adders truncated instead of rounding (systematic 1 ULP error) and lost bits in alignment shifts; `Fp32Multiplier` turned `0×Inf` into `0.0`; the CDC AXI-Lite bridge dropped writes or livelocked when W arrived before/independently of AW; `StageBBf16.busy` deasserted before the pipeline drained | `SIMULATED` (Amaranth sim, `pytest hardware/rtl/`) | Was Medium-High (silent numeric/protocol corruption) | None — fixed, tested |
| Multiply reduction ≥93% | `railnet.analysis.compute_cost`, analytic over real routing tables | `ANALYTICAL` | Low | None |
| Route-map does not compress (≈1.003× dense) | zlib/RLE/block probes + train-in-rail-basis experiment | `MEASURED` (software) | Low | None — this is a negative result and should stay documented |
| **4-tile grid runs at 83.79 MHz on ECP5** | **NOT REPRODUCED.** `railnet_top_2x2` does not route: `ERROR: IO 's_axis_tvalid' is unconstrained in LPF`. `ecp5_versa.lpf` constrains only clocks, reset, 4 LEDs, PCIe refclk/perst | `BLOCKED` | **High — was published as FPGA-MEASURED** | Either constrain the AXI pins or run out-of-context with `--lpf-allow-unconstrained` and label it an internal-block estimate |
| Per-tile ECP5 P&R timing | `stagea_bram` 209.12 MHz (0 DSP), `stageb_int8` 157.80 MHz, `full_int8_tile` 95.50 MHz — reproduced 2026-09-12 | `MEASURED` (tool estimate, Tier 5; no board) | Low | None |
| Stage-A gather uses 0 DSPs | Reproduced in the same P&R run | `MEASURED` (synthesis) | Low | None — this is RailNet's strongest hardware result |
| **Sky130 synthesis "passed", 1,383 / 327,884 cells** | **FALSE AS STATED.** Those were generic Yosys RTLIL primitives; `abc -liberty` had never run | — | — | Superseded, see next row |
| **Sky130 standard-cell mapping** | `railnet_top`: **39,706 `sky130_fd_sc_hd__*` cells (55 types), 245,247.712 µm² (0.245 mm²)**, 24 `$mem_v2` unmapped. `hardware/asic/gate3_evidence.json` | `MEASURED` (Tier 4, pre-layout) | Low | Gate 5 P&R |
| **Memories cost 9.4× the logic area** | Same design, `memory` vs `memory -nomap`: 317,850 cells / 2,309,721.456 µm² vs 39,706 / 245,247.712. Δ ≈ **2.06 mm²**. `hardware/asic/gate4_memory_area.json` | `MEASURED` | **High — earlier area claims never carried this cost** | **Done 2026-09-14/15** — wired to `sky130_sram_1kbyte_1rw1r_8x1024_8` (`046c0b0`); see updated Gate 5/6/7 row below |
| SRAM macros "zero LEF/LIB/GDS/SPICE exist" | **No longer true.** sky130A ships complete artifacts for `sky130_sram_1kbyte_1rw1r_32x256_8` and `2kbyte_1rw1r_32x512_8`; the `4kbyte_1rw1r_32x1024_8` the repo models is absent | `OPEN` (shape mismatch, not missing files) | High | See row above |
| `hardware/asic/sky130_sram_macros.v` is integrated | Dead code: no module instantiates it; the RTL infers 24 `$mem_v2` memories instead | `NOT_IMPLEMENTED` | Medium — implies an integration that does not exist | Delete or replace with real macro blackboxes when Gate 4 lands |
| PCIe DMA 720× faster than MMIO | Analytical ratio; no hardware | `ANALYTICAL` | Medium if quoted as measured | Label consistently; needs a board |
| PCIe endpoint works | `MockPCIeBridge` / BFM only; `is_hardware == False` | `SIMULATED` | Medium | Needs a board |
| 200 MHz in sky130 | SDC target only; no STA has ever run | `PROJECTED` | High | Gate 6 — an OpenSTA run at 5 ns is the actual test |
| ReRAM density / energy / TCO | Literature and datasheet assumptions, no PDK or IP | `ESTIMATED` | High — the whole "reprogrammable weight-in-silicon" thesis rests here | A real NVM IP or PDK, or restate as a scenario |
| **Gate 5/6 (P&R, routing), 1-tile SRAM-macro design — Updated 2026-09-14/15** | Real OpenLane run, `railnet_top_1tile_sram`: TritonRoute completes global+detailed routing with **0 router-side DRC violations** (`tritonRoute_violations=0` in `results/sky130_sram_1tile_pnr.json`). The `GRT-0119` congestion failure that the flip-flop route table hit (see row above) does not occur with the SRAM macro | `MEASURED` (Tier 5, tool P&R) | Low for this narrow claim | 4-tile grid — never attempted (see next row) |
| **Gate 7 (DRC/LVS sign-off), same design — Updated 2026-09-14/15, root cause narrowed 2026-09-15** | Same runs: Magic DRC **708,145 violations**, LVS **3,831 errors** ("Netlists do not match"). Neither run reached a clean flow exit (both interrupted by Docker OOM/crash at the DRC step). **Root-cause narrowing (log/script forensics, no Docker used):** DRC violation *message text* names "SRAM core" explicitly, and this OpenLane clone's `scripts/magic/gds/drc_batch.tcl` runs one flat `select top cell; drc check` with no macro-exclusion mechanism (`configuration/general.tcl` has none) — consistent with the macro's full-detail GDS being checked as generic digital layout. LVS: both circuits report an **identical 149,689 devices before netgen's merge step**; only after "Circuit was modified by parallel/series device merging" do they diverge to 45,696 vs 45,103 (593-device gap) — decap/fill/tap filler cells are >half the design's device count and are the class most prone to this kind of merge asymmetry. Neither explanation has been fixed or re-verified by an actual re-run | `MEASURED` (Tier 5) — **and it fails**; root-cause hypotheses are evidence-based but unconfirmed by a fix | **High — do not read the routing result above as "P&R passed"** | Re-run with (a) the SRAM macro as a filled-abstract for the DRC pass only, (b) decap/fill/tap excluded from the LVS comparison — needs Docker + D: drive sharing, neither available this turn. See `results/sky130_sram_1tile_pnr.json` and `docs/LOOP_LOG.md` newest entries |
| 4-tile SRAM-macro grid | Config exists (`hardware/asic/openlane/railnet_top_4tile_sram/`), never run — Docker instability every session so far | `NOT_IMPLEMENTED` | Medium | Attempt once the 1-tile sign-off issues above are understood |

---

## 2. Defects found and fixed this session

1. **`build_fpga.py` swallowed nextpnr failures.** nextpnr signals failure with
   `SystemExit`; it was caught and ignored, so an unroutable design was recorded
   like a clean run, tagged `FPGA-MEASURED`, and the script exited 0. Status is
   now derived from exit code, `ERROR:` lines and routing completion; a failed
   run publishes no Fmax and the build exits non-zero.
2. **`verify_all_claims.py` fabricated confirmations.** It ran each reproduction,
   kept the exit code, discarded the output, then printed a stored string as
   that run's observation — CLM-05 printed `Execution: FAIL (code 1)` and
   `confirmed via yowasp-nextpnr-ecp5` on consecutive lines. It now prints what
   the run observed and pins `hardware_verified` to `False` throughout.
3. **`benchmark_fpga_prototype.py` could not fail.** `load_routed_fmax()` fell
   back to the target frequency, then to any other target's Fmax, then to a
   hardcoded 83.79 labelled "measured". It now returns `None` unless a target
   actually completed, and the clock carries its provenance.
4. **A hardcoded `"bit_exact_numerical_match": True`** was printed as
   `PASS (100%)` while nothing was ever compared to a hardware output. Removed.
5. **Dry runs overwrote real evidence.** `build_fpga.py --dry-run` wrote to
   `results/fpga_pnr_results.json`, and the test suite runs dry-run builds.
   Dry runs now write elsewhere.
6. **`synth_asic.py` could not run on a clean clone** — its inputs live under
   `hardware/rtl/build/`, which is gitignored. It now regenerates them.

## 3. Structural findings

- **Evidence is gitignored.** Both `build/` and `results/` are excluded, so
  every synthesis artifact the claims cite is untracked. This is the mechanism
  by which the old claims drifted unchallenged. Gate 3 and Gate 4 numbers are
  therefore committed as `hardware/asic/gate3_evidence.json` and
  `gate4_memory_area.json`.
- **`yowasp-yosys` cannot do standard-cell mapping at this scale.** It is
  WebAssembly; Yosys 0.4x there re-parses the 12.8 MB Liberty once per module
  (20+ times observed), and a flattened attempt ran 40+ minutes without
  finishing. Native Yosys in the container does the same work in ~11 s.
- **Docker Desktop will not bind-mount the drive this repo lives on**
  (`mkdir /run/desktop/mnt/host/f: file exists`), so container runs stage inputs
  into a temp directory on C:.

## 4. Honest bottom line

RailNet's software and verification layer is mature and its negative results
(route maps do not compress) are documented rather than buried — that is real
research hygiene. The hardware story is earlier than the documents implied: as
of this audit the project has **one** genuine ASIC-flow result (Gate 3), a
quantified but unbuilt Gate 4, no physical hardware of any kind, and an
FPGA headline figure that does not reproduce. The reprogrammable
weight-in-silicon thesis still rests entirely on ReRAM assumptions with no PDK
or IP behind them.

**Update 2026-09-14/15:** Gate 4's fix landed — the SRAM macro is wired in —
and it does what it was meant to: the routing-congestion failure is gone for
one tile. That is a genuine, narrow, positive result. It does not make the
design manufacturable: DRC and LVS both fail on the same runs, unexplained.
Separately, this turn also found and fixed two things that would have
undercut *any* presentation of this project regardless of hardware status —
the flagship generation demo was structurally broken (no KV-cache attention to
the prompt) until a merge, and the CLI in the README's own Quick Demo did not
run at all until a stale editable-install path was fixed. Both are fixed and
re-verified now, but their having been broken and undetected until asked to
look is itself the finding worth remembering: verify by running things, not by
reading what a prior turn wrote down.
