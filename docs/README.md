# RailNet documents

The [top-level README](../README.md) is the overview; the camera-ready paper
([`paper/railnet_ieee_v3.pdf`](../paper/railnet_ieee_v3.pdf)) holds the current results. The
documents below go deeper. Dates in a title mark a snapshot: such a document is kept as written,
and later corrections live in [`CHANGELOG.md`](../CHANGELOG.md) and in the claims database
([`scripts/verify_all_claims.py`](../scripts/verify_all_claims.py)).

## Reference

| Document | What it covers |
|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | The rail representation, compiler and runtime |
| [`SPEC.md`](SPEC.md) | Technical rules: no hidden dense weights, status labels |
| [`EXACTNESS.md`](EXACTNESS.md) | What "exact" means at each stage and how it is checked |
| [`RAILS.md`](RAILS.md) | How many rails, and the measurements behind the default |
| [`EXACT_CHECKSUMS.md`](EXACT_CHECKSUMS.md) | Exact layer checksums: equality checks of every linear layer, faults injected, area, overclocking modelled |
| [`VERIFIABLE_INFERENCE.md`](VERIFIABLE_INFERENCE.md) | Verifiable inference: receipts of exact generation, checked without matrix products; Qwen2.5-0.5B measured |
| [`SHARED_SUMS.md`](SHARED_SUMS.md) | Shared activation sums: exact regrouping of Stage A's additions, counted and timed |
| [`ARTIFACT.md`](ARTIFACT.md) | The compiled-model format |
| [`MEMORY.md`](MEMORY.md) | Route maps and storage |
| [`MAIN_DESIGN.md`](MAIN_DESIGN.md) | The large card: a few thousand exact tiles |
| [`CARD_INTERFACE.md`](CARD_INTERFACE.md) | The card's host interface and board integration |
| [`HARDWARE.md`](HARDWARE.md) | Hardware research directions |
| [`SERVING.md`](SERVING.md) | `railnet serve`: several users at once, each with the tokens it gets alone |
| [`LONG_CONTEXT.md`](LONG_CONTEXT.md) | Long contexts and the KV cache |
| [`REPRODUCTION.md`](REPRODUCTION.md) | Compiling a tensor and checking it (see the README for whole models) |
| [`adr/`](adr) | Architecture decision records |

## Project records

The running work record, hand-off notes and plans are working notes in Turkish, kept outside the
public repository (`docs/project/`, git-ignored). [`CHANGELOG.md`](../CHANGELOG.md) records every
published change with its evidence.

| Document | What it covers |
|---|---|
| [`LOOP_LOG.md`](LOOP_LOG.md), [`PROJECT_REALITY_AUDIT.md`](PROJECT_REALITY_AUDIT.md) | The autonomous loop's log and its claim audit |

## Research notes (`research/`), story and slides

| Document | What it covers |
|---|---|
| [`research/RESULTS_SINCE_PAPER_2026-12-05.md`](research/RESULTS_SINCE_PAPER_2026-12-05.md) | Results added after the submitted paper |
| [`research/ENGINEERING_RESEARCH_2026-09-15.md`](research/ENGINEERING_RESEARCH_2026-09-15.md) | Engineering survey of September 2026 |
| [`research/COMPILER_EXACT_STOP_2026-09-22.md`](research/COMPILER_EXACT_STOP_2026-09-22.md) | Why the compiler's exact stop never fired, and the fix |
| [`STORY.md`](STORY.md) | The research journey, step by step |
| [`INVESTOR_BRIEF.md`](INVESTOR_BRIEF.md) | Technical brief of September 2026 |
| [`presentation/railnet_story_en.html`](presentation/railnet_story_en.html) | Slides: the research story |

## Archive (`archive/`)

Superseded documents, kept for their history: the README of 2026-12-05 and the status and audit
reports of September 2026. Several of their claims were later corrected.
