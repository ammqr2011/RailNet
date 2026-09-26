"""Physical FPGA & PCIe Hardware Prototyping Readiness Verification Suite.

Validates:
1. Hardware constraint files (.xdc and .lpf) against Verilog wrapper port definitions.
2. Timing constraints, clock declarations, and clock domain crossing false paths.
3. Host PCIe driver bridge architecture (LitePCIe, FTDI USB, Mock fallback).
4. Multi-target FPGA build engine CLI and script generation.
"""

from pathlib import Path
import re
import pytest

from railnet.runtime.pcie import (
    FtdiUsbBridge,
    LitePCIeBridge,
    MockPCIeBridge,
    RailNetPCIeDriver,
    REG_CTRL,
    REG_STATUS,
    REG_IN_FEATURES,
    REG_OUT_FEATURES,
    REG_TILE_MASK,
    REG_CYCLE_COUNT,
)
from hardware.fpga.build_fpga import build_fpga, get_default_targets

ROOT = Path(__file__).resolve().parents[2]
WRAPPER_V = ROOT / "hardware" / "fpga" / "railnet_card_wrapper.v"
LEGACY_WRAPPER_V = ROOT / "hardware" / "fpga" / "railnet_pcie_wrapper.v"
XDC_PATH = ROOT / "hardware" / "fpga" / "qmtech_artix7_pcie.xdc"
LPF_PATH = ROOT / "hardware" / "fpga" / "ecp5_versa.lpf"
# pins of the board top (PCIe IP, clocking) that the constraint files are written for;
# everything else they name must be a card-wrapper port
BOARD_TOP_PINS = {
    "sys_clk",
    "pcie_refclk_p",
    "pcie_refclk_n",
    "pcie_rx_p",
    "pcie_rx_n",
    "pcie_tx_p",
    "pcie_tx_n",
    "clk_100_p",
    "clk_100_n",
    "rst_n",
    "pcie_perst_n",
}


def _wrapper_ports(path: Path) -> set:
    text = path.read_text(encoding="utf-8")
    return set(re.findall(r"\b(?:input|output)\s+wire\s+(?:\[[^\]]+\]\s*)?(\w+)", text))


def test_card_wrapper_declares_the_board_facing_ports():
    """railnet_card_wrapper.v: the card's PCIe-side streams, CSR, IRQ and DRAM port."""
    assert WRAPPER_V.exists(), f"Missing wrapper at {WRAPPER_V}"
    ports = _wrapper_ports(WRAPPER_V)
    expected_ports = {
        "pcie_clk",
        "pcie_rst_n",
        "core_clk",
        "core_rst_n",
        "s_axi_awaddr",
        "s_axi_wdata",
        "s_axi_rdata",
        "s_axis_act_tdata",
        "s_axis_act_tvalid",
        "s_axis_act_tready",
        "s_axis_load_tdata",
        "s_axis_load_tvalid",
        "s_axis_load_tready",
        "m_axis_res_tdata",
        "m_axis_res_tvalid",
        "m_axis_res_tready",
        "w_req_addr",
        "w_req_valid",
        "w_req_ready",
        "w_resp_data",
        "w_resp_valid",
        "irq_out",
        "debug_leds",
    }
    assert expected_ports <= ports, sorted(expected_ports - ports)


def test_the_route_table_wrapper_is_marked_legacy():
    text = LEGACY_WRAPPER_V.read_text(encoding="utf-8")
    assert "LEGACY" in text.split("module railnet_pcie_wrapper")[0]
    assert "railnet_card_wrapper.v" in text


def _constrained_ports(text: str) -> set:
    names = set(re.findall(r"get_ports\s+\{?([A-Za-z_]\w*)", text))
    names |= set(re.findall(r'(?:COMP|PORT)\s+"([A-Za-z_]\w*)', text))
    return names


@pytest.mark.parametrize("path", [XDC_PATH, LPF_PATH], ids=["xdc", "lpf"])
def test_constraint_files_name_card_wrapper_ports_or_board_top_pins(path):
    """Every port a pin file constrains is a card-wrapper port or a named board-top pin."""
    stray = (
        _constrained_ports(path.read_text(encoding="utf-8"))
        - _wrapper_ports(WRAPPER_V)
        - BOARD_TOP_PINS
    )
    assert not stray, sorted(stray)


def test_artix7_xdc_syntax_and_port_alignment():
    """Verify QMTech Artix-7 XDC constraints match wrapper ports and declare valid timing."""
    assert XDC_PATH.exists(), f"Missing XDC constraint file at {XDC_PATH}"
    xdc_text = XDC_PATH.read_text(encoding="utf-8")

    # 1. Check fundamental reset and clock pins
    assert "get_ports pcie_rst_n" in xdc_text
    assert "get_ports sys_clk" in xdc_text
    assert "get_ports {debug_leds[" in xdc_text

    # 2. Check timing constraints exist
    assert "create_clock -period 10.000" in xdc_text  # 100 MHz PCIe refclk
    assert "create_clock -period 20.000" in xdc_text  # 50 MHz system clock
    assert "set_clock_groups -asynchronous" in xdc_text  # CDC false path

    # 3. Check IOSTANDARD definitions
    assert "IOSTANDARD LVCMOS33" in xdc_text
    assert "PULLUP true" in xdc_text  # For PERST# reset line


def test_ecp5_lpf_syntax_and_port_alignment():
    """Verify Lattice ECP5 Versa LPF preferences define pins and clocks."""
    assert LPF_PATH.exists(), f"Missing LPF file at {LPF_PATH}"
    lpf_text = LPF_PATH.read_text(encoding="utf-8")

    assert 'LOCATE COMP "clk_100_p"' in lpf_text
    assert 'LOCATE COMP "rst_n"' in lpf_text
    assert 'LOCATE COMP "pcie_perst_n"' in lpf_text
    assert 'LOCATE COMP "debug_leds[0]"' in lpf_text
    assert 'FREQUENCY PORT "clk_100_p" 100.0 MHz' in lpf_text


def test_pcie_driver_auto_discovery():
    """Test RailNetPCIeDriver automatically falls back to Mock when no hardware card is plugged in."""
    driver = RailNetPCIeDriver(backend="auto")
    assert not driver.is_hardware
    assert driver.hardware_backend == "mock"

    # Verify CSR read/write via Mock bridge
    driver.write_csr(REG_IN_FEATURES, 256)
    driver.write_csr(REG_OUT_FEATURES, 64)
    assert driver.read_csr(REG_IN_FEATURES) == 256
    assert driver.read_csr(REG_OUT_FEATURES) == 64


def test_pcie_driver_explicit_mock_backend():
    """Test explicitly specifying mock backend."""
    driver = RailNetPCIeDriver(backend="mock")
    assert not driver.is_hardware
    assert isinstance(driver.bridge, MockPCIeBridge)


def test_pcie_driver_invalid_backend_raises():
    """Test passing invalid backend raises ValueError."""
    with pytest.raises(ValueError, match="Unknown backend"):
        RailNetPCIeDriver(backend="quantum_bus")


def test_litepcie_bridge_offline_behavior():
    """Test LitePCIeBridge when /dev/litepcie node is absent (graceful exception)."""
    bridge = LitePCIeBridge(dev_path="/dev/nonexistent_litepcie_test")
    assert not bridge.is_connected

    with pytest.raises(RuntimeError, match="LitePCIe device.*not open"):
        bridge.write_csr(0x00, 0x1234)

    with pytest.raises(RuntimeError, match="LitePCIe device.*not open"):
        bridge.read_csr(0x00)


def test_ftdi_usb_bridge_packet_protocol():
    """Test FTDI USB packet creation, framing, and command encoding."""
    bridge = FtdiUsbBridge(baudrate=3000000)
    assert not bridge.is_connected

    # Test CSR Write Packet Framing: [0x01, addr_hi, addr_lo, b0, b1, b2, b3]
    pkt_w = bridge._build_csr_write_packet(0x0010, 0xAABBCCDD)
    assert len(pkt_w) == 7
    assert pkt_w[0] == bridge.CMD_WRITE_CSR
    assert pkt_w[1] == 0x00
    assert pkt_w[2] == 0x10
    assert pkt_w[3:7] == (0xAABBCCDD).to_bytes(4, byteorder="little")

    # Test CSR Read Packet Framing: [0x02, addr_hi, addr_lo]
    pkt_r = bridge._build_csr_read_packet(0x0024)
    assert len(pkt_r) == 3
    assert pkt_r[0] == bridge.CMD_READ_CSR
    assert pkt_r[1] == 0x00
    assert pkt_r[2] == 0x24

    # Test DMA H2C Packet Framing: [0x03, len_hi, len_lo, payload...]
    payload = bytes([0x11, 0x22, 0x33, 0x44])
    pkt_dma = bridge._build_dma_h2c_packet(payload)
    assert len(pkt_dma) == 3 + len(payload)
    assert pkt_dma[0] == bridge.CMD_DMA_H2C
    assert int.from_bytes(pkt_dma[1:3], byteorder="big") == len(payload)
    assert pkt_dma[3:] == payload


def test_card_wrapper_build_elaborates_and_writes_an_out_of_context_script(tmp_path):
    """--with-wrapper on Artix-7: the card wrapper is elaborated around the exported card
    top (port widths checked) and the Vivado script synthesizes it out of context with the
    card's widths as generics; nothing is claimed about timing in a dry run."""
    res = build_fpga(
        target_platform="artix7", dry_run=True, with_wrapper=True, results_path=tmp_path / "a.json"
    )
    card = res["targets"]["railnet_card_wrapper_artix7"]
    check = res["wrapper_validation"]
    assert check["syntax_ok"] and not check["width_mismatches"], check
    assert card["status"] == "DRY_RUN_SCRIPTS_GENERATED" and res["build_status"] == "OK"
    tcl = Path(card["generated_files"][0]).read_text(encoding="utf-8")
    assert "synth_design -top railnet_card_wrapper" in tcl and "-mode out_of_context" in tcl
    for k, v in check["params"].items():
        assert f"-generic {k}={v}" in tcl
    assert "write_bitstream" not in tcl
    assert "pnr_harness --card" in res["card_pnr"]


def test_synthesis_without_timing_reports_no_fmax():
    """Yosys synth_xilinx maps cells but runs no timing analysis: no Fmax, no timing
    verdict (the flow used to report the target clock as achieved)."""
    from hardware.fpga.build_fpga import synth_and_pnr_artix7
    from hardware.rtl.tiles import StageABram

    res = synth_and_pnr_artix7("stagea8_synth_only", StageABram(8), target_freq_mhz=50.0)
    if res.get("vivado_found"):
        pytest.skip("Vivado installed: this checks the Yosys-only path")
    assert res["achieved_fmax_mhz"] is None and res["timing_met"] is None
    assert res["evidence_tier"].startswith("SYNTHESIZED") and "no timing" in res["evidence_tier"]
    assert res["resources"]["lut"] > 0 and res["resources"]["ff"] > 0


def test_fpga_build_cli_dryrun(tmp_path):
    """Test multi-target FPGA build engine dry-run mode for both ECP5 and Artix-7."""
    # Report goes to tmp_path: a dry run must never overwrite
    # results/fpga_pnr_results.json, which holds the real P&R evidence.
    res_ecp5 = build_fpga(target_platform="ecp5", dry_run=True, results_path=tmp_path / "ecp5.json")
    assert res_ecp5["platform_selection"] == "ecp5"
    assert res_ecp5["dry_run"] is True
    assert "railnet_top_2x2_ecp5" in res_ecp5["targets"]
    assert res_ecp5["targets"]["railnet_top_2x2_ecp5"]["status"] == "DRY_RUN_SCRIPTS_GENERATED"

    res_artix7 = build_fpga(
        target_platform="artix7", dry_run=True, results_path=tmp_path / "artix7.json"
    )
    assert res_artix7["platform_selection"] == "artix7"
    assert "railnet_top_2x2_artix7" in res_artix7["targets"]
    assert res_artix7["targets"]["railnet_top_2x2_artix7"]["status"] == "DRY_RUN_SCRIPTS_GENERATED"


def test_failed_pnr_is_not_reported_as_a_completed_run():
    """A P&R that aborts must classify as PNR_FAILED.

    Regression: nextpnr signals failure by raising SystemExit, which was caught
    and ignored. An unroutable design was then recorded with the same shape as a
    clean run (and tagged FPGA-MEASURED), while the build still exited 0. The
    real failure this guards against is railnet_top_2x2 aborting with
    "ERROR: IO 's_axis_tvalid' is unconstrained in LPF".
    """
    from hardware.fpga.build_fpga import _derive_pnr_status

    unconstrained_io = ["ERROR: IO 's_axis_tvalid' is unconstrained in LPF"]

    # Tool aborted, and it logged an error.
    assert _derive_pnr_status(1, unconstrained_io, routed_success=False) == "PNR_FAILED"
    # Exit code alone is enough.
    assert _derive_pnr_status(1, [], routed_success=True) == "PNR_FAILED"
    # An ERROR line alone is enough, even on a zero exit.
    assert _derive_pnr_status(0, unconstrained_io, routed_success=True) == "PNR_FAILED"
    # No "Routing complete." in the log is enough.
    assert _derive_pnr_status(0, [], routed_success=False) == "PNR_FAILED"
    # Only a clean, routed run counts.
    assert _derive_pnr_status(0, [], routed_success=True) == "PNR_COMPLETED"
