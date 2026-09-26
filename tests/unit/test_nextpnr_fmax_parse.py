"""Fmax is read from nextpnr's post-route timing report, not its post-placement estimate."""

from hardware.fpga.build_fpga import parse_nextpnr_clocks, parse_nextpnr_fmax

_LOG = """Info: Device utilisation:
Info:           TRELLIS_COMB:  7984/83640     9%
Info: Max frequency for clock '$glbnet$clk': 71.89 MHz (PASS at 20.00 MHz)
Info: Routing globals...
Info: Routing..
Info: Routing complete.
Info: Critical path report for clock '$glbnet$clk' (posedge -> posedge):
Info: Max frequency for clock '$glbnet$clk': 88.44 MHz (PASS at 20.00 MHz)
Info: Program finished normally.
"""


def test_takes_the_post_route_report():
    assert parse_nextpnr_fmax(_LOG) == (88.44, 71.89)


def test_failing_target_is_still_reported():
    log = _LOG.replace(
        "Info: Max frequency for clock '$glbnet$clk': 88.44 MHz (PASS at 20.00 MHz)",
        "ERROR: Max frequency for clock '$glbnet$clk': 70.87 MHz (FAIL at 100.00 MHz)",
    )
    assert parse_nextpnr_fmax(log) == (70.87, 71.89)


def test_unrouted_log_has_no_post_route_fmax():
    # A run that stopped during routing: only the estimate exists, and it is not a result.
    head = _LOG.split("Info: Routing complete.")[0]
    assert parse_nextpnr_fmax(head) == (None, 71.89)


_TWO_CLOCKS = """Info: Max frequency for clock '$glbnet$clk$TRELLIS_IO_IN': 120.10 MHz (PASS at 100.00 MHz)
Info: Max frequency for clock '$glbnet$core_clk': 70.00 MHz (FAIL at 75.00 MHz)
Info: Routing complete.
Info: Max frequency for clock '$glbnet$clk$TRELLIS_IO_IN': 118.50 MHz (PASS at 100.00 MHz)
Info: Max frequency for clock '$glbnet$core_clk': 81.20 MHz (PASS at 75.00 MHz)
"""


def test_each_clock_keeps_its_own_post_route_fmax_and_verdict():
    clocks = parse_nextpnr_clocks(_TWO_CLOCKS)
    assert clocks == {
        "$glbnet$clk$TRELLIS_IO_IN": {
            "post_placement_mhz": 120.10,
            "post_route_mhz": 118.50,
            "constraint_mhz": 100.0,
            "pass": True,
        },
        "$glbnet$core_clk": {
            "post_placement_mhz": 70.00,
            "post_route_mhz": 81.20,
            "constraint_mhz": 75.0,
            "pass": True,
        },
    }
    # the single-number parser would report whichever clock came last
    assert parse_nextpnr_fmax(_TWO_CLOCKS)[0] == 81.20


def test_unrouted_multi_clock_log_has_no_verdicts():
    head = _TWO_CLOCKS.split("Info: Routing complete.")[0]
    assert all(
        c["post_route_mhz"] is None and c["pass"] is None
        for c in parse_nextpnr_clocks(head).values()
    )
