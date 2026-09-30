"""The placement seed reaches nextpnr and the result records it (hardware/fpga/build_fpga.py).

One seed's achieved clock varies by a few percent between placements, so a claim resting
on it names the seed and a sweep (pnr_harness.py --seeds) reports the spread. The tools are
stubbed: this checks the plumbing, not the tools.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("amaranth")

from amaranth import Module, Signal  # noqa: E402
from amaranth.lib import wiring  # noqa: E402
from amaranth.lib.wiring import Out  # noqa: E402


class _Counter(wiring.Component):
    def __init__(self):
        super().__init__({"q": Out(4)})

    def elaborate(self, platform):
        m = Module()
        c = Signal(4)
        m.d.sync += c.eq(c + 1)
        m.d.comb += self.q.eq(c)
        return m


@pytest.mark.parametrize("seed", [None, 7])
def test_the_seed_reaches_nextpnr_and_the_result(monkeypatch, seed):
    from hardware.fpga import build_fpga

    seen = {}

    def fake_yosys(argv):
        script = Path(build_fpga.ROOT / argv[argv.index("-s") + 1]).read_text()
        out = script.split("-json ")[1].split()[0]
        (build_fpga.ROOT / out).write_text("{}")

    def fake_nextpnr(argv):
        seen["argv"] = list(argv)
        log = build_fpga.ROOT / argv[argv.index("-l") + 1]
        log.write_text(
            "Info: Max frequency for clock 'clk': 123.45 MHz (PASS at 20.00 MHz)\n"
            "Info: Routing complete.\n"
        )

    monkeypatch.setattr(build_fpga, "HAVE_YOWASP", True, raising=False)
    monkeypatch.setattr(build_fpga, "run_yosys", fake_yosys, raising=False)
    monkeypatch.setattr(build_fpga, "run_nextpnr_ecp5", fake_nextpnr, raising=False)
    res = build_fpga.synth_and_pnr_ecp5(
        f"seed_plumbing_{seed}", _Counter(), target_freq_mhz=20.0, seed=seed
    )
    argv = seen["argv"]
    if seed is None:
        assert "--seed" not in argv
    else:
        assert argv[argv.index("--seed") + 1] == "7"
    assert res["seed"] == seed
    assert res["routed_success"]


_MISSED = """Info: Max frequency for clock '$glbnet$core_clk': 50.00 MHz (FAIL at 62.50 MHz)
Info: Max frequency for clock '$glbnet$clk': 140.00 MHz (PASS at 100.00 MHz)
Info: Routing complete.
Info: Critical path report for clock '$glbnet$core_clk' (posedge -> posedge):
Info:   clk-to-q  0.40  0.40 Source card.dec.buf_TRELLIS_FF_Q.Q
Info:    routing  3.00  3.40 Net card.dec.x (1,1) -> (2,2)
Info:                          Sink card.dec.out_TRELLIS_FF_Q_3.DI
Info: 4.00 ns logic, 16.00 ns routing

Info: Critical path report for clock '$glbnet$clk' (posedge -> posedge):
Info:   clk-to-q  0.40  0.40 Source card.cdc.a_TRELLIS_FF_Q.Q
Info:                          Sink card.cdc.b_TRELLIS_FF_Q.DI
Info: 2.00 ns logic, 5.14 ns routing

Info: Critical path report for cross-domain path '<async>' -> 'posedge $glbnet$clk':
Info: 0.47 ns logic, 6.05 ns routing
ERROR: Max frequency for clock '$glbnet$core_clk': 50.00 MHz (FAIL at 62.50 MHz)
"""


def test_a_routed_card_that_misses_its_clock_keeps_its_timing(monkeypatch):
    """A card that routes but misses the target clock is still a measurement: the clock it
    reached and its critical path go into the result (the 12-tile card's first builds lost
    them, and a later build of the same name overwrote the log)."""
    from hardware.fpga import build_fpga

    def fake_yosys(argv):
        script = Path(build_fpga.ROOT / argv[argv.index("-s") + 1]).read_text()
        (build_fpga.ROOT / script.split("-json ")[1].split()[0]).write_text("{}")

    def fake_nextpnr(argv):
        (build_fpga.ROOT / argv[argv.index("-l") + 1]).write_text(_MISSED)

    monkeypatch.setattr(build_fpga, "HAVE_YOWASP", True, raising=False)
    monkeypatch.setattr(build_fpga, "run_yosys", fake_yosys, raising=False)
    monkeypatch.setattr(build_fpga, "run_nextpnr_ecp5", fake_nextpnr, raising=False)
    res = build_fpga.synth_and_pnr_ecp5("missed_clock", _Counter(), target_freq_mhz=62.5)
    assert res["status"] == "PNR_FAILED" and not res["timing_met"]
    assert res["clocks"]["$glbnet$core_clk"]["post_route_mhz"] == 50.0
    assert res["clocks"]["$glbnet$core_clk"]["pass"] is False
    core = res["critical_paths"]["$glbnet$core_clk"]
    assert (core["total_ns"], core["logic_ns"], core["routing_ns"]) == (20.0, 4.0, 16.0)
    assert (core["source"], core["sink"]) == (
        "card.dec.buf_TRELLIS_FF_Q",
        "card.dec.out_TRELLIS_FF_Q_3",
    )
    assert set(res["critical_paths"]) == {"$glbnet$core_clk", "$glbnet$clk"}
    assert res["evidence_tier"].startswith("PLACED & ROUTED, TIMING MISSED")
