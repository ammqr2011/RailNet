// =============================================================================
// RailNet card wrapper: RailNetCardTop between a PCIe endpoint/DMA and a DRAM
// controller.
// =============================================================================
// railnet_card_top is generated from hardware/rtl/card.py:
//
//   python -m hardware.rtl.export --card [--datapath bf16w] [--route-w 16] ...
//
// which writes hardware/rtl/build/railnet_card_top.v and, next to it,
// railnet_card_top.json with the LOAD_W / WORD_W / RESULT_W values to set on
// this wrapper (tests/hardware/test_card_wrapper_verilog.py elaborates the two
// together and fails on any port-width mismatch).
//
// What a board integration connects:
//
//   pcie_clk domain (the PCIe endpoint's user clock, e.g. LitePCIe / XDMA):
//     s_axi_*           AXI4-Lite CSR on BAR0 (hardware/rtl/axi.py register map)
//     s_axis_act_*      H2C DMA channel 0: activations, 32-bit beats
//     s_axis_load_*     H2C DMA channel 1: model load (LOAD_W-bit words into card
//                       weight memory / program memory, REG_LOAD_* selects which)
//     m_axis_res_*      C2H DMA channel: results, one 32-bit word per output row
//                       (INT8: signed accumulator; BF16-weight: FP32 bit pattern)
//     irq_out           level interrupt -> MSI
//
//   core_clk domain (the accelerator clock; any frequency, unrelated to pcie_clk):
//     w_req_* / w_resp_*  weight-memory read port toward the card DRAM controller:
//                         address in WORD_W-bit words, responses in request order
//
// Every crossing between the two clocks is inside railnet_card_top (Gray-coded
// asynchronous FIFOs, hardware/rtl/cdc.py); constrain the clocks as asynchronous
// groups. PERST# (pcie_rst_n) resets both domains; core_rst_n additionally resets
// the core (e.g. until its PLL locks). Each reset is asserted asynchronously and
// released synchronously to its own clock.
//
// NOT included (board-dependent): the PCIe hard IP + DMA engine and the DRAM
// controller. No board has been programmed with this wrapper.
// =============================================================================

`timescale 1ns / 1ps

module railnet_card_wrapper #(
    parameter integer LOAD_W   = 64,   // railnet_card_top.json "LOAD_W"
    parameter integer WORD_W   = 64,   // railnet_card_top.json "WORD_W"
    parameter integer RESULT_W = 32    // railnet_card_top.json "RESULT_W"
)(
    input  wire                pcie_clk,
    input  wire                pcie_rst_n,       // PERST#, active low
    input  wire                core_clk,
    input  wire                core_rst_n,       // e.g. PLL locked, active low

    // AXI4-Lite CSR (pcie_clk)
    input  wire [11:0]         s_axi_awaddr,
    input  wire                s_axi_awvalid,
    output wire                s_axi_awready,
    input  wire [31:0]         s_axi_wdata,
    input  wire [3:0]          s_axi_wstrb,
    input  wire                s_axi_wvalid,
    output wire                s_axi_wready,
    output wire [1:0]          s_axi_bresp,
    output wire                s_axi_bvalid,
    input  wire                s_axi_bready,
    input  wire [11:0]         s_axi_araddr,
    input  wire                s_axi_arvalid,
    output wire                s_axi_arready,
    output wire [31:0]         s_axi_rdata,
    output wire [1:0]          s_axi_rresp,
    output wire                s_axi_rvalid,
    input  wire                s_axi_rready,

    // H2C 0: activations (pcie_clk)
    input  wire [31:0]         s_axis_act_tdata,
    input  wire                s_axis_act_tvalid,
    output wire                s_axis_act_tready,
    input  wire                s_axis_act_tlast,

    // H2C 1: model load (pcie_clk)
    input  wire [LOAD_W-1:0]   s_axis_load_tdata,
    input  wire                s_axis_load_tvalid,
    output wire                s_axis_load_tready,

    // C2H: results (pcie_clk)
    output wire [RESULT_W-1:0] m_axis_res_tdata,
    output wire                m_axis_res_tvalid,
    input  wire                m_axis_res_tready,
    output wire                m_axis_res_tlast,

    output wire                irq_out,

    // card weight memory read port (core_clk) -> DRAM controller
    output wire [31:0]         w_req_addr,
    output wire                w_req_valid,
    input  wire                w_req_ready,
    input  wire [WORD_W-1:0]   w_resp_data,
    input  wire                w_resp_valid,

    output wire [3:0]          debug_leds
);

    // -------------------------------------------------------------------------
    // Resets: asynchronous assert, synchronous release, one per clock domain
    // -------------------------------------------------------------------------
    reg [1:0] host_rst_sync = 2'b11;
    always @(posedge pcie_clk or negedge pcie_rst_n)
        if (!pcie_rst_n) host_rst_sync <= 2'b11;
        else             host_rst_sync <= {host_rst_sync[0], 1'b0};
    wire host_rst = host_rst_sync[1];

    wire core_arst_n = pcie_rst_n & core_rst_n;
    reg [1:0] core_rst_sync = 2'b11;
    always @(posedge core_clk or negedge core_arst_n)
        if (!core_arst_n) core_rst_sync <= 2'b11;
        else              core_rst_sync <= {core_rst_sync[0], 1'b0};
    wire core_rst = core_rst_sync[1];

    // -------------------------------------------------------------------------
    // The accelerator (generated): CSR, streams and irq in pcie_clk,
    // everything else in core_clk
    // -------------------------------------------------------------------------
    railnet_card_top u_card (
        .host_clk           (pcie_clk),
        .host_rst           (host_rst),
        .core_clk           (core_clk),
        .core_rst           (core_rst),

        .s_axi_awaddr       (s_axi_awaddr),
        .s_axi_awvalid      (s_axi_awvalid),
        .s_axi_awready      (s_axi_awready),
        .s_axi_wdata        (s_axi_wdata),
        .s_axi_wstrb        (s_axi_wstrb),
        .s_axi_wvalid       (s_axi_wvalid),
        .s_axi_wready       (s_axi_wready),
        .s_axi_bresp        (s_axi_bresp),
        .s_axi_bvalid       (s_axi_bvalid),
        .s_axi_bready       (s_axi_bready),
        .s_axi_araddr       (s_axi_araddr),
        .s_axi_arvalid      (s_axi_arvalid),
        .s_axi_arready      (s_axi_arready),
        .s_axi_rdata        (s_axi_rdata),
        .s_axi_rresp        (s_axi_rresp),
        .s_axi_rvalid       (s_axi_rvalid),
        .s_axi_rready       (s_axi_rready),
        .irq                (irq_out),

        .s_axis_tdata       (s_axis_act_tdata),
        .s_axis_tvalid      (s_axis_act_tvalid),
        .s_axis_tready      (s_axis_act_tready),
        .s_axis_tlast       (s_axis_act_tlast),

        .s_axis_load_tdata  (s_axis_load_tdata),
        .s_axis_load_tvalid (s_axis_load_tvalid),
        .s_axis_load_tready (s_axis_load_tready),

        .m_axis_tdata       (m_axis_res_tdata),
        .m_axis_tvalid      (m_axis_res_tvalid),
        .m_axis_tready      (m_axis_res_tready),
        .m_axis_tlast       (m_axis_res_tlast),

        .w_req_addr         (w_req_addr),
        .w_req_valid        (w_req_valid),
        .w_req_ready        (w_req_ready),
        .w_resp_data        (w_resp_data),
        .w_resp_valid       (w_resp_valid)
    );

    // -------------------------------------------------------------------------
    // Bring-up LEDs: activation beat, result beat, irq, out of reset
    // -------------------------------------------------------------------------
    assign debug_leds[0] = s_axis_act_tvalid & s_axis_act_tready;
    assign debug_leds[1] = m_axis_res_tvalid & m_axis_res_tready;
    assign debug_leds[2] = irq_out;
    assign debug_leds[3] = ~host_rst;

endmodule
