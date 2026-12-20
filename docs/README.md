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
| [`ARTIFACT.md`](ARTIFACT.md) | The compiled-model format |
| [`MEMORY.md`](MEMORY.md) | Route maps and storage |
| [`MAIN_DESIGN.md`](MAIN_DESIGN.md) | The large card: a few thousand exact tiles |
| [`CARD_INTERFACE.md`](CARD_INTERFACE.md) | The card's host interface and board integration |
| [`HARDWARE.md`](HARDWARE.md) | Hardware research directions |
| [`HARDWARE_ACORN_SETUP.md`](HARDWARE_ACORN_SETUP.md) | Setting up the Acorn CLE-215+ (Artix-7) board and its bitstream (Turkish) |
| [`SERVING.md`](SERVING.md) | `railnet serve`: several users at once, each with the tokens it gets alone |
| [`LONG_CONTEXT.md`](LONG_CONTEXT.md) | Long contexts and the KV cache |
| [`REPRODUCTION.md`](REPRODUCTION.md) | Compiling a tensor and checking it (see the README for whole models) |
| [`adr/`](adr) | Architecture decision records |

## Project records (`project/`)

| Document | What it covers |
|---|---|
| [`project/PROGRESS.md`](project/PROGRESS.md) | The running record of the work and the remaining priorities (Turkish) |
| [`project/HANDOFF.md`](project/HANDOFF.md) | Hand-off notes for whoever continues the work (Turkish) |
| [`project/ROADMAP.md`](project/ROADMAP.md), [`project/MASTER_ACTION_PLAN.md`](project/MASTER_ACTION_PLAN.md) | Plans of September 2026 (the action plan opens with a table of corrections) |
| [`project/Checklist.md`](project/Checklist.md), [`project/HARDENING_DETAILED.md`](project/HARDENING_DETAILED.md) | Board-free checklists of September 2026 (Turkish) |
| [`LOOP_LOG.md`](LOOP_LOG.md), [`PROJECT_REALITY_AUDIT.md`](PROJECT_REALITY_AUDIT.md) | The autonomous loop's log and its claim audit |

## Research notes (`research/`), story and slides

| Document | What it covers |
|---|---|
| [`research/RESULTS_SINCE_PAPER_2026-12-05.md`](research/RESULTS_SINCE_PAPER_2026-12-05.md) | Results added after the submitted paper |
| [`research/ENGINEERING_RESEARCH_2026-09-15.md`](research/ENGINEERING_RESEARCH_2026-09-15.md) | Engineering survey of September 2026 |
| [`research/COMPILER_EXACT_STOP_2026-09-22.md`](research/COMPILER_EXACT_STOP_2026-09-22.md) | Why the compiler's exact stop never fired, and the fix |
| [`STORY.md`](STORY.md) | The research journey, step by step |
| [`INVESTOR_BRIEF.md`](INVESTOR_BRIEF.md) | Technical brief of September 2026 |
| [`presentation/`](presentation) | Slides: `railnet_story_en.html` (English), `railnet_hikaye.html` (Turkish) |

## Archive (`archive/`)

Superseded documents, kept for their history: the README of 2026-12-05 and the status and audit
reports of September 2026. Several of their claims were later corrected.
