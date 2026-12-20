# RailNet — Autonomous Engineering Loop Log

Newest entry first. One entry per loop turn: what changed, what was run, the
numbers, what failed, what risk remains, and the single most valuable next job.
Technical report register — no marketing language, no claim promoted above the
evidence behind it.

---

## 2026-09-14/15 — Local overnight turn: SRAM macro wired (routing fixed, sign-off not clean), 6 RTL bugs, 8 branches consolidated, CLI unbroken

**Base:** `9058fdc` → **head:** `cc24e7f` (+ uncommitted doc/README/claims work
from this turn, to be committed after this entry). Executed the previous
entry's own "next most valuable job" (wire the SRAM macro), plus a general
correctness sweep the user asked for across the whole tree.

### Changed

| File | Change |
|---|---|
| `hardware/rtl/fp32.py` | `Fp32ToBf16` no longer collapses Inf/NaN into a large finite number; `PipelinedFp32Adder`/`CombFp32Adder` gained real RNE rounding (guard/round/sticky), an alignment-shift sticky bit, subtraction borrow, and exponent-overflow saturation — all previously silently wrong; `Fp32Multiplier` gained Inf/NaN propagation (`0×Inf` was silently `0.0`) |
| `hardware/rtl/cdc.py` (`AxiLiteCDCBridge`) | host FSM no longer drops write data when W arrives before AW; core FSM's combined AW+W state (which livelocked when W completed alone) replaced with independent per-channel done-latches |
| `hardware/rtl/bf16_tile.py` (`StageBBf16`) | `busy` now stays asserted through pipeline drain, not just while issuing |
| `railnet/compiler/compiler.py`, `railnet/compiler/int8.py`, `railnet/compiler/gemma_streamer.py` | fixed a `NameError` in the unsupported-dtype error path; `compile_int8_tensor(..., exact=True)` now actually verifies every route reconstructs its target value instead of silently returning a nearest-2-term approximation |
| `railnet/transformer.py` | merged the pre-existing but never-integrated KV-cache fix (`5a75fd6`) — keys are rotated at their own position before caching; every generated token could previously only attend to itself |
| `hardware/asic/openlane/railnet_top_1tile_sram/` | real OpenLane run artifacts from wiring `sky130_sram_1kbyte_1rw1r_8x1024_8` into the route table (see Measured) |
| 8 branches (`hardware/sram-macro-route-table`, `fix/fp32-arithmetic-correctness`, `fix/cdc-axi-lite-bridge`, `fix/fp32-multiplier-inf-nan`, `fix/bf16-stageb-busy-timing`, `fix/kv-cache-rope-tiny-gemma`, `fix/compiler-error-message-nameerror`, `chore/superrail-scaffolding-and-project-config`) | consolidated into `main` with verified ancestry; one real conflict (`.gitignore`), resolved |
| `pip install -e .` | re-run — the editable install pointed at `F:\Projects\...` (the project's old drive before a move to `D:`), so `railnet` the CLI was `ModuleNotFoundError` for anyone who didn't happen to still have the F: mount. This was silently breaking the documented Quick Demo. |
| `scripts/verify_all_claims.py` | added `CLM-17` (the SRAM-macro P&R result below), rest left as-is (CLM-05 is a distinct, still-unfixed ECP5 pin-constraint problem, not this session's work — do not conflate them) |
| `results/sky130_sram_1tile_pnr.json` | new — the captured signoff numbers behind CLM-17 |
| `README.md` | test count 229→366→**432**; added a Problem section, a Mermaid pipeline diagram, and the CLM-17 result (both the positive and negative halves); removed two stray literal `"# RailNet"` lines that had been appended to the end of the file (a real, if harmless, file-corruption bug) |
| `docs/STATUS.md`, `docs/CURRENT_STATE_AND_NEXT_STEPS.md`, `docs/EVIDENCE_CLASSIFICATION_AND_REALITY_AUDIT.md`, `MASTER_ACTION_PLAN.md`, `hardware/research/taalas_vs_railnet_ppa.md` | fixed 58 stale `F:\Projects\...` / `file:///f:/...` links left over from the same drive move that broke the CLI |

### Measured

- **Routing congestion, the thing this run set out to test: fixed.** 1-tile
  `railnet_top_1tile_sram`, real OpenLane classic flow (`ghcr.io/the-openroad-project/openlane:ff5509f6...`,
  sky130 PDK `0fe599b2...`): TritonRoute completes global+detailed routing with
  **0 router-side DRC violations** (short/metspc/offgrid/minhole/other all 0).
  The flip-flop route table's `GRT-0119` congestion failure does not occur.
- **Full sign-off: not clean, not root-caused.** Same runs — Magic's independent
  post-layout DRC: **708,145 violations**, overwhelmingly inside SRAM-macro-internal
  layers (`li.*`, `diff/tap.*`, `licon.*`, `poly.*`), consistent with (but not
  confirmed as) Magic not black-boxing the hard macro. LVS: **3,831 errors**,
  "Netlists do not match" (device/net count mismatch in `run3`; pin-name
  mismatches on `s_axi_*`/`s_axis_*`/`prog_*` in `run4`). Both runs ended
  abnormally at the DRC step (Docker OOM/crash), not at a clean flow exit.
  4-tile grid (`hardware/asic/openlane/railnet_top_4tile_sram/`, config exists)
  was never attempted. Full detail: `results/sky130_sram_1tile_pnr.json`.
- **Gemma3 1B exactness reconfirmed after the KV-cache merge:** 182/182 tensors,
  26/26 layers, 262,144/262,144 logit bits identical, greedy generation
  identical — `--backend numpy` only, same caveat as last time about the
  default `auto` C++/SIMD backend being a separate, unproven path.
  `results/gemma_repro.json`, 2026-09-14.
- **432/432 tests pass, 0 failures** (`pytest tests/ hardware/rtl/ -q`,
  confirmed via `--junit-xml` after `-q` stopped printing its own final summary
  line in this environment for reasons not tracked down — not a test failure,
  just a reporting quirk worth knowing about if it recurs).
- **CLI was broken and is fixed:** `railnet inspect/compile/verify/generate`
  all exercised against the real Gemma3 1B checkpoint this session and produced
  correct output end-to-end, after the stale editable-install fix above.

### Failed / abandoned

- **Universal/canonical BF16 rail basis** (the INT8-style fixed-basis idea,
  requested explicitly this session): joint coordinate-descent over the full
  pooled dataset (6,790 unique values, 697M weighted elements, 150 iterations,
  ~55 min) gave **56.7% coverage** — *worse* than just reusing one tensor's
  already-learned 96-rail basis on other tensors (99.1–100% coverage measured
  earlier). Read as a real negative result, not a bug: the single-tensor basis
  generalizes; the pooled joint optimizer does not (likely a local optimum in a
  much larger, more oddly-shaped search space). **No code changed** — this
  stays a documented open question, not a shipped feature.
- 4-tile SRAM-macro P&R: not attempted (Docker instability all night — crashes,
  file-sharing resets, one full daemon failure requiring a GUI restart).
- DRC/LVS root cause: not investigated this session; flagged instead of guessed at.

### Risks remaining

1. Sign-off on the 1-tile SRAM-macro design is not clean (708K DRC violations,
   3,831 LVS errors) and neither has been root-caused — see CLM-17. Until this
   is understood, "SRAM macro fixes the SRAM problem" should be stated exactly
   that narrowly: it fixes *routing congestion*, nothing more.
2. Default runtime backend (`auto`) exactness is still unproven (same risk as
   the previous entry — untouched this session).
3. Everything from the previous entry's risk list that wasn't specifically
   addressed here (ReRAM density/energy/TCO assumptions, CLM-05's dead 83.79 MHz
   figure) is unchanged.

### Next most valuable job

**Root-cause the LVS mismatch and the Magic DRC violation flood on the 1-tile
SRAM-macro design** (`results/sky130_sram_1tile_pnr.json`, `run3`/`run4` logs
staged under the scratchpad this session used). The routing-congestion result
is real progress; a sign-off-clean single tile is the next concrete milestone
before a 4-tile attempt is worth Docker's instability tax.

---

## 2026-09-15 — Local turn (addendum): CLM-17 DRC/LVS root cause narrowed without Docker

Docker's D: drive share was still broken this turn (`docker run -v "D:/...:/x"`
hangs indefinitely, reconfirmed), so instead of another blocked P&R attempt,
read the already-captured `run3`/`run4` logs from the previous turn's SRAM-macro
P&R alongside OpenLane's own Tcl scripts (both already staged in the
scratchpad from earlier sessions). Two separate, evidence-backed findings,
neither yet fixed or re-verified by an actual re-run:

- **DRC:** the violation *message text* itself says "SRAM core" (e.g.
  `P-Transistor in SRAM core width < 0.14um`), and `scripts/magic/gds/drc_batch.tcl`
  in this OpenLane checkout runs one flat `select top cell; drc check` over the
  whole merged GDS — there is no `DRC_EXCLUDE_CELL_LIST` or equivalent in
  `configuration/general.tcl`. The macro's full-detail internal geometry is
  being checked as if it were generic digital-cell layout.
- **LVS:** `run3`'s `38-lvs.lef.log` shows both circuits at an **identical**
  149,689 devices *before* netgen's own "parallel/series device merging" pass;
  the reported 45,696-vs-45,103 split only appears *after* that pass. Decap/
  fill/tap filler cells (`tapvpwrvgnd_1`, `decap_12`, `fill_1/2`, …) are over
  half the design's device count and are exactly the class prone to asymmetric
  merging between a physically-extracted layout and an idealized schematic —
  which also explains why the reported pin "mismatches" look semantically
  arbitrary (e.g. an SRAM `prog_route_data[4]` paired against `s_axi_rdata[30]`):
  once device counts diverge, net correspondence becomes best-effort noise,
  not 3,831 independent defects.

Updated `results/sky130_sram_1tile_pnr.json` (new `drc_root_cause_evidence` /
`lvs_root_cause_evidence` fields) and `CLM-17`. **Not claimed:** that either
hypothesis is confirmed, or that a fix exists — both need an actual re-run
(SRAM macro as a DRC-only abstract; decap/fill/tap excluded from LVS
comparison) once Docker + D: sharing cooperate.

### Next most valuable job

Same as last entry, now sharper: get the D: drive shared with Docker Desktop,
then test the two fixes above directly rather than guessing further from logs.

---

## 2026-09-12 — Local turn: Gate 3 closed, Gate 4 quantified

**Base:** `1965b04` → **head:** `9058fdc`. Run locally (the scheduled cloud
routine is paused: the Claude GitHub App has read-only access to the repo, so
three overnight turns did real work and could not push any of it).

### Changed

| File | Change |
|---|---|
| `hardware/fpga/build_fpga.py` | nextpnr's `SystemExit` is caught and classified; `_derive_pnr_status()` derives status from exit code, `ERROR:` lines and routing completion; failed runs publish no Fmax; dry runs write to a separate file; `main()` exits non-zero on failure; evidence tier corrected from Tier 6 to Tier 5 |
| `scripts/verify_all_claims.py` | prints what the run observed instead of a stored string; `hardware_verified` pinned `False`; CLM-05, CLM-09, CLM-10 rewritten against measurement |
| `benchmarks/benchmark_fpga_prototype.py` | `load_routed_fmax()` can now fail instead of inventing 83.79; clock provenance stamped into output; removed a hardcoded bit-exact claim printed as `PASS (100%)` |
| `hardware/asic/synth_asic.py` | real `dfflibmap` + `abc -fast -liberty` mapping; runs native Yosys in the OpenLane container (staging into temp because Docker cannot mount this drive); area read from `stat -liberty -json`; honest `BLOCKED` path when no Liberty |
| `hardware/asic/gate3_evidence.json`, `gate4_memory_area.json` | new, committed on purpose — `build/` and `results/` are gitignored |
| `tests/unit/test_asic_synth.py` | new, 9 tests |
| `tests/hardware/test_physical_pcie_readiness.py` | regression test that a failed P&R is not reported as a completed run |
| `docs/PROJECT_REALITY_AUDIT.md` | new — the Phase 0 deliverable, missing until now |
| 5 documents | 83.79 MHz corrected wherever it was presented as measured |

### Measured

- **Gate 3 (new):** `railnet_top` → **39,706 `sky130_fd_sc_hd__*` cells (55 types),
  245,247.712 µm² (0.245 mm²)**, 24 `$mem_v2` left unmapped. Native Yosys 0.38,
  `abc -fast`, ~11 s. First real standard-cell mapping in the project's history.
- **Gate 4 (new):** memories as flip-flops → 317,850 cells / 2,309,721.456 µm².
  Memories are **9.4× the logic area**; real macros would displace **≈2.06 mm²**.
- **ECP5 re-run:** `stagea_bram` 209.12 MHz (0 DSP), `stageb_int8` 157.80 MHz,
  `full_int8_tile` 95.50 MHz. `railnet_top_2x2` **does not route**.
- Full test suite: exit 0 after every change. New ASIC tests: 9/9.

### Failed / abandoned

- `yowasp-yosys` (WASM) cannot complete standard-cell mapping: per-module it
  re-parses the 12.8 MB Liberty (20+ times), flattened it ran 40+ minutes with
  no result. Abandoned in favour of native Yosys in the container.
- Two of my own bugs cost a run each: the Liberty referenced by absolute host
  path inside the container, and the area read from a log line Yosys 0.38 never
  prints. Both now covered by tests.

### Risks remaining

1. **The Gemma3 1B exactness claim does not reproduce on this host.** Correcting
   myself twice here. I first wrote that the weights were missing; they are not —
   `model_data/model.safetensors` is a real 2 GB file. The reproduction was
   unrunnable for a different reason: `compiled/manifest.json` records
   `/Volumes/SSD/…` macOS absolute paths and `_resolve()` trusted any absolute
   path without checking it existed, so `RailNetModel.load()` failed on every
   machine but the original author's. With that fixed (and a regression test
   added), the run completes and **fails**: `verify_compiled` PASS 182/182,
   `verify_generation` PASS, but `verify_forward` reports
   `logit_bf16_mismatch: 281`, `all_layers_exact: false` against a documented
   claim of 0/262144.
   The cause is not a wrong checkpoint: `routeids` matches the source bf16 bits
   element-for-element across 3 tensors in 2 layers (~17 M elements, 0
   mismatches), so the artifact was compiled from exactly these weights.
   The profile points at drift rather than breakage: `first_divergent_layer: 2`
   (layers 0 and 1 exact), then 20 of 26 layers off by only 2–6 bf16 values
   each, ending at 281 of 262,144 logit bits (~0.1%), with greedy generation
   still token-identical. A wrong checkpoint or a broken kernel would diverge at
   layer 0 and grow fast; this does not.
   **Settled the same session, and in the project's favour.** The Fraction
   oracle was run on layer 2, the first divergent layer: in exact rational
   arithmetic `rail_oracle` and `dense_oracle` agree bit-for-bit. The rail
   representation and kernel are mathematically exact, so the 281 bits are a
   floating-point evaluation difference between this host (Windows/NumPy) and
   the one that produced the published result (almost certainly macOS), not a
   defect. Caveat: 4 output rows of one layer, not the whole model.
   The claim should be restated as platform-dependent, or the reference
   platform pinned — "0/262144" is true somewhere, just not everywhere.
2. **ReRAM density, energy and TCO remain assumptions.** The entire
   "reprogrammable weight-in-silicon" thesis rests on them and no PDK or IP
   backs them.
3. **The 83.79 MHz grid figure is dead** until the LPF constrains the AXI pins
   or the grid is timed out-of-context.
4. The scheduled cloud loop cannot persist anything until the GitHub App is
   granted write access.

### In flight at time of writing

OpenLane flow on `railnet_top` at 20 ns (Gates 5/6/7). Note it is placing the
**flip-flop** variant — 317,850 cells, 2.31 mm² — because no macro is wired in,
so congestion trouble would itself be evidence for Gate 4.

### Next most valuable job

**Wire the four 16b×1024 route memories to `sky130_sram_1kbyte_1rw1r_8x1024_8`
macro pairs.** They are the only clean geometric fit in the PDK and they carry
most of the 2.06 mm² the memories currently cost, so this is the single change
that most improves the design's physical reality — and it unblocks a meaningful
Gate 5 run instead of placing a quarter-million flip-flops.
