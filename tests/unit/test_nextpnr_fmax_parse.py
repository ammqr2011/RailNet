"""Fmax is read from nextpnr's post-route timing report, not its post-placement estimate."""

from hardware.fpga.build_fpga import parse_nextpnr_fmax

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
    log = _LOG.replace("Info: Max frequency for clock '$glbnet$clk': 88.44 MHz (PASS at 20.00 MHz)",
                       "ERROR: Max frequency for clock '$glbnet$clk': 70.87 MHz (FAIL at 100.00 MHz)")
    assert parse_nextpnr_fmax(log) == (70.87, 71.89)


def test_unrouted_log_has_no_post_route_fmax():
    # A run that stopped during routing: only the estimate exists, and it is not a result.
    head = _LOG.split("Info: Routing complete.")[0]
    assert parse_nextpnr_fmax(head) == (None, 71.89)
