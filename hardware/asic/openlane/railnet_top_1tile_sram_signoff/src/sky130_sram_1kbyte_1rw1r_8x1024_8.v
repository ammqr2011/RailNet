// Pure blackbox stub for sky130_sram_1kbyte_1rw1r_8x1024_8 hard macro
(* blackbox *)
module sky130_sram_1kbyte_1rw1r_8x1024_8(
`ifdef USE_POWER_PINS
    vccd1,
    vssd1,
`endif
    clk0, csb0, web0, wmask0, addr0, din0, dout0,
    clk1, csb1, addr1, dout1
);
`ifdef USE_POWER_PINS
    inout vccd1;
    inout vssd1;
`endif
    input clk0;
    input csb0;
    input web0;
    input [0:0] wmask0;
    input [9:0] addr0;
    input [7:0] din0;
    output [7:0] dout0;
    input clk1;
    input csb1;
    input [9:0] addr1;
    output [7:0] dout1;
endmodule
