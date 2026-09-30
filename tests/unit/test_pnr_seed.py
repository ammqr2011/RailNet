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
