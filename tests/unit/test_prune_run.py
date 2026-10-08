"""hardware/asic/ol2/prune_run.py: an OpenLane run's superseded design files go, nothing else."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "hardware" / "asic" / "ol2"))

import prune_run  # noqa: E402


def _step(run: Path, name: str, files: dict, state_out=None, state_in=None) -> Path:
    d = run / name
    d.mkdir(parents=True)
    for rel, size in files.items():
        f = d / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * size)
    if state_in is not None:
        (d / "state_in.json").write_text(json.dumps(state_in))
    if state_out is not None:
        (d / "state_out.json").write_text(json.dumps(state_out))
    return d


def test_only_files_no_current_state_names_are_deleted(tmp_path):
    run = tmp_path / "runs" / "t1"
    big = 2 << 20
    s1 = _step(
        run,
        "01-yosys-synthesis",
        {"top.nl.v": big, "top.nl.v.json": big, "graph.dot": big, "top.log": big},
        state_out={"views": {}},
    )
    s1_views = {"nl": str(s1 / "top.nl.v")}
    (s1 / "state_out.json").write_text(json.dumps({"views": s1_views}))
    s2 = _step(
        run,
        "02-openroad-floorplan",
        {"top.odb": big, "top.def": big, "small.odb": 100, "corner/top.sdf": big},
    )
    (s2 / "state_out.json").write_text(
        json.dumps({"views": {"nl": str(s1 / "top.nl.v"), "odb": str(s2 / "top.odb")}})
    )
    # every state names every view (OpenLane's states are cumulative)
    nl = str(s1 / "top.nl.v")
    s3 = _step(
        run,
        "03-openroad-placement",
        {"top.odb": big, "top.def": big},
        state_in={"views": {"nl": nl, "odb": str(s2 / "top.odb")}},
    )
    (s3 / "state_out.json").write_text(
        json.dumps({"views": {"nl": nl, "odb": str(s3 / "top.odb"), "def": str(s3 / "top.def")}})
    )
    # a composite still running: its first sub-step done, the second reading its input
    s4 = _step(run, "04-openroad-repairantennas", {})
    s4a = _step(s4, "1-diodeinsertion", {"top.odb": big})
    (s4a / "state_out.json").write_text(
        json.dumps({"views": {"nl": nl, "odb": str(s4a / "top.odb"), "def": str(s3 / "top.def")}})
    )
    _step(
        s4,
        "2-openroad-checkantennas",
        {},
        state_in={"views": {"nl": nl, "odb": str(s4a / "top.odb"), "def": str(s3 / "top.def")}},
    )

    s2_mtime = (s2 / "state_out.json").stat().st_mtime_ns
    freed = prune_run.prune(run)

    gone = {
        s1 / "top.nl.v.json",  # Yosys's JSON netlist and graph, never read again
        s1 / "graph.dot",
        s2 / "top.odb",  # superseded by later steps'
        s2 / "top.def",
        s2 / "corner" / "top.sdf",  # in a step's own subdirectory
    }
    kept = {
        s1 / "top.nl.v",  # still the current netlist
        s1 / "top.log",  # logs and reports stay
        s2 / "small.odb",  # under the size limit
        s3 / "top.def",  # still the current DEF, read by the running sub-step
        s3 / "top.odb",  # superseded, but named by the second-newest finished state (margin)
        s4a / "top.odb",  # the newest
    }
    for f in gone:
        assert not f.exists(), f
    for f in kept:
        assert f.exists(), f
    assert freed == len(gone) * big
    # an older state naming a deleted file names nothing there now (a resume loads it)
    s2_state = json.loads((s2 / "state_out.json").read_text())
    assert s2_state["views"] == {"nl": str(s1 / "top.nl.v"), "odb": None}
    # its modification time kept: a resume starts from the newest state_out.json
    assert (s2 / "state_out.json").stat().st_mtime_ns == s2_mtime
    s3_in = json.loads((s3 / "state_in.json").read_text())  # input states too
    assert s3_in["views"]["odb"] is None
    s4a_state = json.loads((s4a / "state_out.json").read_text())
    assert s4a_state["views"]["odb"] == str(s4a / "top.odb")  # the newest untouched


def test_nothing_is_deleted_before_a_step_finishes(tmp_path):
    run = tmp_path / "runs" / "t1"
    s1 = _step(run, "01-yosys-synthesis", {"top.nl.v": 2 << 20})
    _step(run, "02-openroad-floorplan", {}, state_in={"views": {"nl": str(s1 / "top.nl.v")}})
    assert prune_run.prune(run) == 0
    assert (s1 / "top.nl.v").exists()
