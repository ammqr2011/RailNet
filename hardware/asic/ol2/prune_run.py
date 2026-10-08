"""Keep an OpenLane 2 run's disk use down while it runs: delete superseded design files.

Every step of a run writes its own copy of the design (ODB, DEF, netlists, SPEF, SDF...);
a large block's run fills a small disk long before it ends (the exact tile's first run
did). A step reads only the views its input state names, and the state passed on names
each view's latest file, so a file in an earlier step's directory that the newest state
(and the input state of a step still running) no longer names is never read again. This
deletes those, above a size, and keeps every report, log and metric. OpenLane resuming a
run (``--from <step>``) loads every finished step's input and output states and rejects
one naming a missing file, so the views of a deleted file become null in the older states
(as OpenLane writes a view no step has made).

    python hardware/asic/ol2/prune_run.py hardware/asic/ol2/<block>/runs/<tag> [--watch PID]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

DESIGN_SUFFIXES = (
    ".odb",
    ".def",
    ".v",
    ".spef",
    ".sdf",
    ".gds",
    ".mag",
    ".lib",
    ".nl.v.json",  # Yosys's netlist as JSON
    ".dot",  # Yosys's hierarchy and technology-mapping graphs
)
STEP = re.compile(r"^(\d+)-")


def _paths(obj) -> set[str]:
    """Every string in a state that names a file."""
    out: set[str] = set()
    if isinstance(obj, str):
        if "/" in obj:
            out.add(os.path.realpath(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            out |= _paths(v)
    elif isinstance(obj, list):
        for v in obj:
            out |= _paths(v)
    return out


def _steps(run: Path) -> list[Path]:
    """The run's step directories (and their sub-steps), oldest first."""
    found = []
    for d in run.rglob("*"):
        if d.is_dir() and STEP.match(d.name) and "tmp" not in d.relative_to(run).parts:
            found.append(d)
    return sorted(
        found,
        key=lambda d: [int(STEP.match(p).group(1)) for p in d.relative_to(run).parts],
    )


def prune(run: Path, min_bytes: int = 1 << 20) -> int:
    """Delete the design files no state still names; returns the bytes freed."""
    steps = _steps(run)
    keep: set[str] = set()
    done = [d for d in steps if (d / "state_out.json").exists()]
    for d in done[-2:]:  # the newest finished states
        keep |= _paths(json.loads((d / "state_out.json").read_text()))
    for d in steps:  # steps still running read their input state
        if (d / "state_in.json").exists() and not (d / "state_out.json").exists():
            keep |= _paths(json.loads((d / "state_in.json").read_text()))
    newest = done[-1] if done else None
    freed = 0
    for d in steps:
        if d == newest or not (d / "state_out.json").exists():
            continue
        # the step's files and its subdirectories' (an STA step's per-corner views), not
        # a sub-step's
        for f in d.rglob("*"):
            if any(STEP.match(p) for p in f.relative_to(d).parts[:-1]):
                continue
            if not f.is_file() or not f.name.endswith(DESIGN_SUFFIXES):
                continue
            if os.path.realpath(f) in keep or f.stat().st_size < min_bytes:
                continue
            freed += f.stat().st_size
            f.unlink()
    # a resume loads every finished step's input and output states (the newest name only
    # kept files, so they do not change)
    for d in done:
        _forget_missing(d / "state_in.json")
        _forget_missing(d / "state_out.json")
    return freed


def _forget_missing(state_path: Path) -> None:
    """Null the views of a state that name files no longer there (so a resume loads it)."""
    if not state_path.exists():
        return
    state = json.loads(state_path.read_text())

    def scrub(obj):
        if isinstance(obj, str) and "/" in obj and not os.path.exists(obj):
            return None
        if isinstance(obj, dict):
            return {k: scrub(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [scrub(v) for v in obj]
        return obj

    views = {k: v for k, v in state.items() if k != "metrics"}
    scrubbed = scrub(views)
    if scrubbed != views:
        state.update(scrubbed)
        # the same modification time: a resume starts from the newest state_out.json
        times = state_path.stat()
        tmp = state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(state_path)
        os.utime(state_path, ns=(times.st_atime_ns, times.st_mtime_ns))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--watch", type=int, help="prune every --every s until this PID exits")
    ap.add_argument("--every", type=float, default=30.0)
    args = ap.parse_args()
    total = prune(args.run)
    while args.watch:
        try:
            os.kill(args.watch, 0)
        except OSError:
            break
        time.sleep(args.every)
        total += prune(args.run)
    print(f"freed {total / 2**20:.0f} MB in {args.run}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
