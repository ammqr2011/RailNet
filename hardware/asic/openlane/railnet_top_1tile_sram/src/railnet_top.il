attribute \generator "Amaranth"
attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:98"
attribute \top 1
module \railnet_top

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:60"
  wire width 12 \awaddr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:61"
  wire width 1 \awvalid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:62"
  wire width 1 \awready

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:64"
  wire width 32 \wdata

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:65"
  wire width 4 \wstrb

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:66"
  wire width 1 \wvalid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:67"
  wire width 1 \wready

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:69"
  wire width 2 \bresp

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:70"
  wire width 1 \bvalid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:71"
  wire width 1 \bready

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:73"
  wire width 12 \araddr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:74"
  wire width 1 \arvalid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:75"
  wire width 1 \arready

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:77"
  wire width 32 \rdata

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:78"
  wire width 2 \rresp

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:79"
  wire width 1 \rvalid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:80"
  wire width 1 \rready

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:91"
  wire width 1 \irq$55

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:57"
  wire width 1 \prog_tile_idx$56

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:103"
  wire width 1 \prog_strobe

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:99"
  wire width 1 \prog_tile_idx$58

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:61"
  wire width 1 \prog_route_en$59

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:100"
  wire width 2 \prog_mem_type

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:62"
  wire width 9 \prog_route_addr$61

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:101"
  wire width 16 \prog_addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:63"
  wire width 16 \prog_route_data$63

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:102"
  wire width 32 \prog_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:65"
  wire width 1 \prog_cb_en$65

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:66"
  wire width 16 \prog_cb_addr$66

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:67"
  wire width 27 \prog_cb_data$67

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:69"
  wire width 1 \prog_rail_en$68

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:70"
  wire width 5 \prog_rail_addr$69

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:71"
  wire width 8 signed \prog_rail_data$70

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:58"
  wire width 1 \active_bank

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:93"
  wire width 1 \active_bank$72

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:59"
  wire width 1 \prog_bank

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:94"
  wire width 1 \prog_bank$74

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:76"
  wire width 16 signed \in_x_0

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:34"
  wire width 16 signed \out_x_0

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:77"
  wire width 1 \in_valid_0

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:35"
  wire width 1 \out_valid_0

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:98"
  wire width 1 \tile_done_0

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:78"
  wire width 1 \tile_done_0$80

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:99"
  wire width 32 signed \tile_y_0

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:80"
  wire width 32 signed \tile_y_0$82

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:92"
  wire width 32 signed \m_axis_tdata$83

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:93"
  wire width 1 \m_axis_tvalid$84

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:95"
  wire width 1 \m_axis_tlast$85

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:94"
  wire width 1 \m_axis_tready$86

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:88"
  wire width 1 \tile_mask

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:89"
  wire width 1 \tile_mask$88

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:85"
  attribute \init 1'0
  wire width 1 \status_busy

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:203"
  attribute \init 1'0
  wire width 1 \busy_sig

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:86"
  attribute \init 1'0
  wire width 1 \status_done

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:204"
  attribute \init 1'0
  wire width 1 \done_sig

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:90"
  attribute \init 32'00000000000000000000000000000000
  wire width 32 \cycle_count

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:199"
  attribute \init 32'00000000000000000000000000000000
  wire width 32 \cycle_counter

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:53"
  wire width 1 \flush

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:54"
  wire width 1 \start_reduction

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:29"
  wire width 1 \in_valid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:30"
  wire width 1 \in_flush

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:31"
  wire width 1 \in_start_reduction

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:28"
  wire width 16 signed \in_x

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:89"
  wire width 1 \start_gather

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:97"
  wire width 1 \hw_bank_swap

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:83"
  wire width 1 \ctrl_soft_reset

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:189"
  attribute \init 3'000
  wire width 3 \state

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:200"
  attribute \init 6'000000
  wire width 6 \flush_counter

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:55"
  wire width 1 \all_done

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:96"
  wire width 1 \auto_swap_en

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:95"
  wire width 1 \bank_ready

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:82"
  wire width 1 \ctrl_start

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:201"
  attribute \init 2'00
  wire width 2 \drain_counter

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:202"
  attribute \init 16'0000000000000000
  wire width 16 \input_counter

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:84"
  wire width 1 \ctrl_accumulate

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:87"
  wire width 16 \in_features

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:91"
  wire width 1 \all_gathered

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:60"
  wire width 12 input 0  \s_axi_awaddr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:61"
  wire width 1 input 1  \s_axi_awvalid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:64"
  wire width 32 input 2  \s_axi_wdata

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:65"
  wire width 4 input 3  \s_axi_wstrb

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:66"
  wire width 1 input 4  \s_axi_wvalid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:71"
  wire width 1 input 5  \s_axi_bready

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:73"
  wire width 12 input 6  \s_axi_araddr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:74"
  wire width 1 input 7  \s_axi_arvalid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:80"
  wire width 1 input 8  \s_axi_rready

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:70"
  wire width 32 input 9  \s_axis_tdata

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:71"
  wire width 1 input 10  \s_axis_tvalid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:73"
  wire width 1 input 11  \s_axis_tlast

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:94"
  wire width 1 input 12  \m_axis_tready

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:84"
  wire width 1 input 13  \prog_tile_idx

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:85"
  wire width 1 input 14  \prog_route_en

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:86"
  wire width 9 input 15  \prog_route_addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:87"
  wire width 16 input 16  \prog_route_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:88"
  wire width 1 input 17  \prog_cb_en

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:89"
  wire width 16 input 18  \prog_cb_addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:90"
  wire width 27 input 19  \prog_cb_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:91"
  wire width 1 input 20  \prog_rail_en

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:92"
  wire width 5 input 21  \prog_rail_addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:93"
  wire width 8 input 22  signed \prog_rail_data

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\hdl\\_ir.py:283"
  wire width 1 input 23  \clk

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\hdl\\_ir.py:283"
  wire width 1 input 24  \rst

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:62"
  wire width 1 output 25  \s_axi_awready

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:67"
  wire width 1 output 26  \s_axi_wready

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:78"
  wire width 2 output 27  \s_axi_bresp

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:70"
  wire width 1 output 28  \s_axi_bvalid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:75"
  wire width 1 output 29  \s_axi_arready

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:77"
  wire width 32 output 30  \s_axi_rdata

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:78"
  wire width 2 output 31  \s_axi_rresp

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:79"
  wire width 1 output 32  \s_axi_rvalid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:91"
  wire width 1 output 33  \irq

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:72"
  wire width 1 output 34  \s_axis_tready

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:92"
  wire width 32 output 35  signed \m_axis_tdata

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:93"
  wire width 1 output 36  \m_axis_tvalid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:95"
  wire width 1 output 37  \m_axis_tlast

  wire width 1 $1

  wire width 1 $2

  wire width 1 $3

  wire width 1 $4

  wire width 1 $5

  wire width 1 $6

  wire width 1 $7

  wire width 1 $8

  wire width 1 $9

  wire width 1 $10

  wire width 1 $11

  wire width 1 $12

  wire width 1 $13

  wire width 1 $14

  wire width 1 $15

  wire width 1 $16

  wire width 1 $17

  wire width 1 $18

  wire width 1 $19

  wire width 1 $20

  wire width 1 $21

  wire width 33 $22

  wire width 1 $23

  wire width 1 $24

  wire width 7 $25

  wire width 33 $26

  wire width 17 $27

  wire width 17 $28

  wire width 1 $29

  wire width 1 $30

  wire width 33 $31

  wire width 1 $32

  wire width 3 $33

  wire width 33 $34

  wire width 33 $35

  wire width 33 $36

  wire width 1 $37

  wire width 3 $38

  wire width 1 $39

  wire width 1 $40

  wire width 32 $41

  wire width 6 $42

  wire width 2 $43

  wire width 16 $44

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:102"
  cell \railnet_top.csr \csr
    connect \awaddr \s_axi_awaddr [11:0]
    connect \awvalid \s_axi_awvalid [0]
    connect \wdata \s_axi_wdata [31:0]
    connect \wvalid \s_axi_wvalid [0]
    connect \bready \s_axi_bready [0]
    connect \araddr \s_axi_araddr [11:0]
    connect \arvalid \s_axi_arvalid [0]
    connect \rready \s_axi_rready [0]
    connect \clk \clk [0]
    connect \rst \rst [0]
    connect \irq \irq [0]
    connect \prog_bank \prog_bank [0]
    connect \awready \s_axi_awready [0]
    connect \wready \s_axi_wready [0]
    connect \arready \s_axi_arready [0]
    connect \hw_bank_swap \hw_bank_swap [0]
    connect \status_busy \status_busy [0]
    connect \status_done \status_done [0]
    connect \cycle_count \cycle_count [31:0]
    connect \ctrl_start \ctrl_start [0]
    connect \prog_strobe \prog_strobe [0]
    connect \active_bank \active_bank [0]
    connect \bank_ready \bank_ready [0]
    connect \bvalid \s_axi_bvalid [0]
    connect \ctrl_soft_reset \ctrl_soft_reset [0]
    connect \ctrl_accumulate \ctrl_accumulate [0]
    connect \reg_auto_swap_en \auto_swap_en [0]
    connect \in_features \in_features [15:0]
    connect \tile_mask \tile_mask [0]
    connect \prog_tile_idx \prog_tile_idx$58 [0]
    connect \prog_mem_type \prog_mem_type [1:0]
    connect \prog_addr \prog_addr [15:0]
    connect \prog_data \prog_data [31:0]
    connect \rvalid \s_axi_rvalid [0]
    connect \rdata \s_axi_rdata [31:0]
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:111"
  cell \railnet_top.grid \grid
    connect \clk \clk [0]
    connect \rst \rst [0]
    connect \prog_tile_idx \prog_tile_idx$56 [0]
    connect \prog_route_en \prog_route_en$59 [0]
    connect \prog_route_addr \prog_route_addr$61 [8:0]
    connect \route_wr_data \prog_route_data$63 [15:0]
    connect \prog_cb_en$32 \prog_cb_en$65 [0]
    connect \prog_cb_addr \prog_cb_addr$66 [15:0]
    connect \prog_cb_data \prog_cb_data$67 [26:0]
    connect \prog_rail_en$38 \prog_rail_en$68 [0]
    connect \prog_rail_addr \prog_rail_addr$69 [4:0]
    connect \prog_rail_data \prog_rail_data$70 [7:0]
    connect \prog_bank \prog_bank [0]
    connect \all_d \all_done [0]
    connect \flush \flush [0]
    connect \start_reduction \start_reduction [0]
    connect \active_bank \active_bank [0]
    connect \tile_y_0 \tile_y_0 [31:0]
    connect \tile_done_0 \tile_done_0 [0]
    connect \in_x_0 \in_x_0 [15:0]
    connect \in_valid_0 \in_valid_0 [0]
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:114"
  cell \railnet_top.broadcaster \broadcaster
    connect \clk \clk [0]
    connect \rst \rst [0]
    connect \in_valid \in_valid [0]
    connect \in_flush \in_flush [0]
    connect \in_start_reduction \in_start_reduction [0]
    connect \in_x \in_x [15:0]
    connect \pipe_x \in_x_0 [15:0]
    connect \pipe_valid \in_valid_0 [0]
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:117"
  cell \railnet_top.gather \gather
    connect \m_axis_tready \m_axis_tready [0]
    connect \clk \clk [0]
    connect \rst \rst [0]
    connect \start_gather \start_gather [0]
    connect \tile_mask \tile_mask [0]
    connect \tile_y_0 \tile_y_0 [31:0]
    connect \all_gathered \all_gathered [0]
    connect \m_axis_tvalid \m_axis_tvalid [0]
    connect \m_axis_tlast \m_axis_tlast [0]
    connect \m_axis_tdata \m_axis_tdata [31:0]
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:151"
  cell $mux $45
    parameter \WIDTH 1
    connect \S \prog_strobe [0]
    connect \A \prog_tile_idx [0]
    connect \B \prog_tile_idx$58 [0]
    connect \Y \prog_tile_idx$56
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:143"
  cell $eq $46
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 2
    parameter \B_WIDTH 0
    parameter \Y_WIDTH 1
    connect \A \prog_mem_type [1:0]
    connect \B {  }
    connect \Y $1
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:152"
  cell $and $47
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \prog_strobe [0]
    connect \B $1 [0]
    connect \Y $2
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:152"
  cell $or $48
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \prog_route_en [0]
    connect \B $2 [0]
    connect \Y \prog_route_en$59
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:143"
  cell $eq $49
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 2
    parameter \B_WIDTH 0
    parameter \Y_WIDTH 1
    connect \A \prog_mem_type [1:0]
    connect \B {  }
    connect \Y $3
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:153"
  cell $and $50
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \prog_strobe [0]
    connect \B $3 [0]
    connect \Y $4
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:153"
  cell $mux $51
    parameter \WIDTH 9
    connect \S $4 [0]
    connect \A \prog_route_addr [8:0]
    connect \B \prog_addr [8:0]
    connect \Y \prog_route_addr$61
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:143"
  cell $eq $52
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 2
    parameter \B_WIDTH 0
    parameter \Y_WIDTH 1
    connect \A \prog_mem_type [1:0]
    connect \B {  }
    connect \Y $5
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:154"
  cell $and $53
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \prog_strobe [0]
    connect \B $5 [0]
    connect \Y $6
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:154"
  cell $mux $54
    parameter \WIDTH 16
    connect \S $6 [0]
    connect \A \prog_route_data [15:0]
    connect \B \prog_data [15:0]
    connect \Y \prog_route_data$63
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:144"
  cell $eq $55
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 2
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \prog_mem_type [1:0]
    connect \B 1'1
    connect \Y $7
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:155"
  cell $and $56
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \prog_strobe [0]
    connect \B $7 [0]
    connect \Y $8
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:155"
  cell $or $57
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \prog_cb_en [0]
    connect \B $8 [0]
    connect \Y \prog_cb_en$65
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:144"
  cell $eq $58
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 2
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \prog_mem_type [1:0]
    connect \B 1'1
    connect \Y $9
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:156"
  cell $and $59
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \prog_strobe [0]
    connect \B $9 [0]
    connect \Y $10
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:156"
  cell $mux $60
    parameter \WIDTH 16
    connect \S $10 [0]
    connect \A \prog_cb_addr [15:0]
    connect \B \prog_addr [15:0]
    connect \Y \prog_cb_addr$66
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:144"
  cell $eq $61
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 2
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \prog_mem_type [1:0]
    connect \B 1'1
    connect \Y $11
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:157"
  cell $and $62
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \prog_strobe [0]
    connect \B $11 [0]
    connect \Y $12
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:157"
  cell $mux $63
    parameter \WIDTH 27
    connect \S $12 [0]
    connect \A \prog_cb_data [26:0]
    connect \B \prog_data [26:0]
    connect \Y \prog_cb_data$67
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:145"
  cell $eq $64
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 2
    parameter \B_WIDTH 2
    parameter \Y_WIDTH 1
    connect \A \prog_mem_type [1:0]
    connect \B 2'10
    connect \Y $13
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:158"
  cell $and $65
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \prog_strobe [0]
    connect \B $13 [0]
    connect \Y $14
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:158"
  cell $or $66
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \prog_rail_en [0]
    connect \B $14 [0]
    connect \Y \prog_rail_en$68
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:145"
  cell $eq $67
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 2
    parameter \B_WIDTH 2
    parameter \Y_WIDTH 1
    connect \A \prog_mem_type [1:0]
    connect \B 2'10
    connect \Y $15
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:159"
  cell $and $68
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \prog_strobe [0]
    connect \B $15 [0]
    connect \Y $16
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:159"
  cell $mux $69
    parameter \WIDTH 5
    connect \S $16 [0]
    connect \A \prog_rail_addr [4:0]
    connect \B \prog_addr [4:0]
    connect \Y \prog_rail_addr$69
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:145"
  cell $eq $70
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 2
    parameter \B_WIDTH 2
    parameter \Y_WIDTH 1
    connect \A \prog_mem_type [1:0]
    connect \B 2'10
    connect \Y $17
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:160"
  cell $and $71
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \prog_strobe [0]
    connect \B $17 [0]
    connect \Y $18
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:160"
  cell $mux $72
    parameter \WIDTH 8
    connect \S $18 [0]
    connect \A \prog_rail_data [7:0]
    connect \B \prog_data [7:0]
    connect \Y \prog_rail_data$70
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:263"
  cell $eq $73
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 6
    parameter \B_WIDTH 0
    parameter \Y_WIDTH 1
    connect \A \flush_counter [5:0]
    connect \B {  }
    connect \Y $19
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:269"
  cell $lt $74
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 6
    parameter \B_WIDTH 6
    parameter \Y_WIDTH 1
    connect \A \flush_counter [5:0]
    connect \B 6'100011
    connect \Y $20
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:329"
  cell $and $75
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \auto_swap_en [0]
    connect \B \bank_ready [0]
    connect \Y $21
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:262"
  cell $add $76
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 32
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 33
    connect \A \cycle_count [31:0]
    connect \B 1'1
    connect \Y $22
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:263"
  cell $eq $77
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 6
    parameter \B_WIDTH 0
    parameter \Y_WIDTH 1
    connect \A \flush_counter [5:0]
    connect \B {  }
    connect \Y $23
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:269"
  cell $lt $78
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 6
    parameter \B_WIDTH 6
    parameter \Y_WIDTH 1
    connect \A \flush_counter [5:0]
    connect \B 6'100011
    connect \Y $24
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:270"
  cell $add $79
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 6
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 7
    connect \A \flush_counter [5:0]
    connect \B 1'1
    connect \Y $25
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:278"
  cell $add $80
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 32
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 33
    connect \A \cycle_count [31:0]
    connect \B 1'1
    connect \Y $26
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:287"
  cell $add $81
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 16
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 17
    connect \A \input_counter [15:0]
    connect \B 1'1
    connect \Y $27
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:290"
  cell $add $82
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 16
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 17
    connect \A \input_counter [15:0]
    connect \B 1'1
    connect \Y $28
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:290"
  cell $ge $83
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 17
    parameter \B_WIDTH 16
    parameter \Y_WIDTH 1
    connect \A $28 [16:0]
    connect \B \in_features [15:0]
    connect \Y $29
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:290"
  cell $or $84
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \s_axis_tlast [0]
    connect \B $29 [0]
    connect \Y $30
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:297"
  cell $add $85
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 32
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 33
    connect \A \cycle_count [31:0]
    connect \B 1'1
    connect \Y $31
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:299"
  cell $lt $86
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 2
    parameter \B_WIDTH 2
    parameter \Y_WIDTH 1
    connect \A \drain_counter [1:0]
    connect \B 2'10
    connect \Y $32
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:300"
  cell $add $87
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 2
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 3
    connect \A \drain_counter [1:0]
    connect \B 1'1
    connect \Y $33
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:305"
  cell $add $88
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 32
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 33
    connect \A \cycle_count [31:0]
    connect \B 1'1
    connect \Y $34
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:313"
  cell $add $89
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 32
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 33
    connect \A \cycle_count [31:0]
    connect \B 1'1
    connect \Y $35
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:319"
  cell $add $90
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 32
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 33
    connect \A \cycle_count [31:0]
    connect \B 1'1
    connect \Y $36
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:329"
  cell $and $91
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \auto_swap_en [0]
    connect \B \bank_ready [0]
    connect \Y $37
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:53"
  process $92
    assign \flush [0] 1'0
    switch \ctrl_soft_reset [0]
      case 1'1
      case
        switch \state [2:0]
          case 3'000
          case 3'001
            switch { $20 [0] $19 [0] }
              case 2'-1
                assign \flush [0] 1'1
              case 2'1-
              case
            end
          case 3'010
          case 3'011
          case 3'100
          case 3'101
          case 3'110
          case 3'111
        end
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:54"
  process $93
    assign \start_reduction [0] 1'0
    switch \ctrl_soft_reset [0]
      case 1'1
      case
        switch \state [2:0]
          case 3'000
          case 3'001
          case 3'010
          case 3'011
          case 3'100
            assign \start_reduction [0] 1'1
          case 3'101
          case 3'110
          case 3'111
        end
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:29"
  process $94
    assign \in_valid [0] 1'0
    switch \ctrl_soft_reset [0]
      case 1'1
      case
        switch \state [2:0]
          case 3'000
          case 3'001
          case 3'010
            switch \s_axis_tvalid [0]
              case 1'1
                assign \in_valid [0] 1'1
            end
          case 3'011
          case 3'100
          case 3'101
          case 3'110
          case 3'111
        end
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:30"
  process $95
    assign \in_flush [0] 1'0
    switch \ctrl_soft_reset [0]
      case 1'1
      case
        switch \state [2:0]
          case 3'000
          case 3'001
            switch { $20 [0] $19 [0] }
              case 2'-1
                assign \in_flush [0] 1'1
              case 2'1-
              case
            end
          case 3'010
          case 3'011
          case 3'100
          case 3'101
          case 3'110
          case 3'111
        end
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:31"
  process $96
    assign \in_start_reduction [0] 1'0
    switch \ctrl_soft_reset [0]
      case 1'1
      case
        switch \state [2:0]
          case 3'000
          case 3'001
          case 3'010
          case 3'011
          case 3'100
            assign \in_start_reduction [0] 1'1
          case 3'101
          case 3'110
          case 3'111
        end
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:28"
  process $97
    assign \in_x [15:0] \s_axis_tdata [15:0]
    switch \ctrl_soft_reset [0]
      case 1'1
      case
        switch \state [2:0]
          case 3'000
          case 3'001
          case 3'010
            switch \s_axis_tvalid [0]
              case 1'1
                assign \in_x [15:0] \s_axis_tdata [15:0]
            end
          case 3'011
          case 3'100
          case 3'101
          case 3'110
          case 3'111
        end
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:89"
  process $98
    assign \start_gather [0] 1'0
    switch \ctrl_soft_reset [0]
      case 1'1
      case
        switch \state [2:0]
          case 3'000
          case 3'001
          case 3'010
          case 3'011
          case 3'100
          case 3'101
            switch \all_done [0]
              case 1'1
                assign \start_gather [0] 1'1
            end
          case 3'110
          case 3'111
        end
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:72"
  process $99
    assign \s_axis_tready [0] 1'0
    switch \ctrl_soft_reset [0]
      case 1'1
      case
        switch \state [2:0]
          case 3'000
          case 3'001
          case 3'010
            assign \s_axis_tready [0] 1'1
          case 3'011
          case 3'100
          case 3'101
          case 3'110
          case 3'111
        end
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:97"
  process $100
    assign \hw_bank_swap [0] 1'0
    switch \ctrl_soft_reset [0]
      case 1'1
      case
        switch \state [2:0]
          case 3'000
          case 3'001
          case 3'010
          case 3'011
          case 3'100
          case 3'101
          case 3'110
          case 3'111
            switch { \ctrl_start [0] $21 [0] }
              case 2'-1
                assign \hw_bank_swap [0] 1'1
              case 2'1-
            end
        end
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:189"
  process $101
    assign $38 [2:0] \state [2:0]
    switch \ctrl_soft_reset [0]
      case 1'1
        assign $38 [2:0] 3'000
      case
        switch \state [2:0]
          case 3'000
            switch \ctrl_start [0]
              case 1'1
                switch \ctrl_accumulate [0]
                  case 1'1
                    assign $38 [2:0] 3'010
                  case
                    assign $38 [2:0] 3'001
                end
            end
          case 3'001
            switch { $24 [0] $23 [0] }
              case 2'-1
              case 2'1-
              case
                assign $38 [2:0] 3'010
            end
          case 3'010
            switch \s_axis_tvalid [0]
              case 1'1
                switch $30 [0]
                  case 1'1
                    assign $38 [2:0] 3'011
                end
            end
          case 3'011
            switch $32 [0]
              case 1'1
              case
                assign $38 [2:0] 3'100
            end
          case 3'100
            assign $38 [2:0] 3'101
          case 3'101
            switch \all_done [0]
              case 1'1
                assign $38 [2:0] 3'110
            end
          case 3'110
            switch \all_gathered [0]
              case 1'1
                assign $38 [2:0] 3'111
            end
          case 3'111
            switch { \ctrl_start [0] $37 [0] }
              case 2'-1
                switch \ctrl_accumulate [0]
                  case 1'1
                    assign $38 [2:0] 3'010
                  case
                    assign $38 [2:0] 3'001
                end
              case 2'1-
                switch \ctrl_accumulate [0]
                  case 1'1
                    assign $38 [2:0] 3'010
                  case
                    assign $38 [2:0] 3'001
                end
            end
        end
    end
    switch \rst [0]
      case 1'1
        assign $38 [2:0] 3'000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:189"
  cell $dff $102
    parameter \WIDTH 3
    parameter \CLK_POLARITY 1
    connect \D $38 [2:0]
    connect \CLK \clk [0]
    connect \Q \state
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:203"
  process $103
    assign $39 [0] \status_busy [0]
    switch \ctrl_soft_reset [0]
      case 1'1
        assign $39 [0] 1'0
      case
        switch \state [2:0]
          case 3'000
            assign $39 [0] 1'0
            switch \ctrl_start [0]
              case 1'1
                switch \ctrl_accumulate [0]
                  case 1'1
                    assign $39 [0] 1'1
                  case
                    assign $39 [0] 1'1
                end
            end
          case 3'001
          case 3'010
          case 3'011
          case 3'100
          case 3'101
          case 3'110
            switch \all_gathered [0]
              case 1'1
                assign $39 [0] 1'0
            end
          case 3'111
            switch { \ctrl_start [0] $37 [0] }
              case 2'-1
                switch \ctrl_accumulate [0]
                  case 1'1
                    assign $39 [0] 1'1
                  case
                    assign $39 [0] 1'1
                end
              case 2'1-
                switch \ctrl_accumulate [0]
                  case 1'1
                    assign $39 [0] 1'1
                  case
                    assign $39 [0] 1'1
                end
            end
        end
    end
    switch \rst [0]
      case 1'1
        assign $39 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:203"
  cell $dff $104
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $39 [0]
    connect \CLK \clk [0]
    connect \Q \status_busy
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:204"
  process $105
    assign $40 [0] \status_done [0]
    switch \ctrl_soft_reset [0]
      case 1'1
        assign $40 [0] 1'0
      case
        switch \state [2:0]
          case 3'000
            assign $40 [0] 1'0
          case 3'001
          case 3'010
          case 3'011
          case 3'100
          case 3'101
          case 3'110
            switch \all_gathered [0]
              case 1'1
                assign $40 [0] 1'1
            end
          case 3'111
            switch { \ctrl_start [0] $37 [0] }
              case 2'-1
                switch \ctrl_accumulate [0]
                  case 1'1
                    assign $40 [0] 1'0
                  case
                    assign $40 [0] 1'0
                end
              case 2'1-
                switch \ctrl_accumulate [0]
                  case 1'1
                    assign $40 [0] 1'0
                  case
                    assign $40 [0] 1'0
                end
            end
        end
    end
    switch \rst [0]
      case 1'1
        assign $40 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:204"
  cell $dff $106
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $40 [0]
    connect \CLK \clk [0]
    connect \Q \status_done
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:199"
  process $107
    assign $41 [31:0] \cycle_count [31:0]
    switch \ctrl_soft_reset [0]
      case 1'1
        assign $41 [31:0] 32'00000000000000000000000000000000
      case
        switch \state [2:0]
          case 3'000
            switch \ctrl_start [0]
              case 1'1
                switch \ctrl_accumulate [0]
                  case 1'1
                    assign $41 [31:0] 32'00000000000000000000000000000000
                  case
                    assign $41 [31:0] 32'00000000000000000000000000000000
                end
            end
          case 3'001
            assign $41 [31:0] $22 [31:0]
          case 3'010
            assign $41 [31:0] $26 [31:0]
          case 3'011
            assign $41 [31:0] $31 [31:0]
          case 3'100
            assign $41 [31:0] $34 [31:0]
          case 3'101
            assign $41 [31:0] $35 [31:0]
          case 3'110
            assign $41 [31:0] $36 [31:0]
          case 3'111
            switch { \ctrl_start [0] $37 [0] }
              case 2'-1
                switch \ctrl_accumulate [0]
                  case 1'1
                    assign $41 [31:0] 32'00000000000000000000000000000000
                  case
                    assign $41 [31:0] 32'00000000000000000000000000000000
                end
              case 2'1-
                switch \ctrl_accumulate [0]
                  case 1'1
                    assign $41 [31:0] 32'00000000000000000000000000000000
                  case
                    assign $41 [31:0] 32'00000000000000000000000000000000
                end
            end
        end
    end
    switch \rst [0]
      case 1'1
        assign $41 [31:0] 32'00000000000000000000000000000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:199"
  cell $dff $108
    parameter \WIDTH 32
    parameter \CLK_POLARITY 1
    connect \D $41 [31:0]
    connect \CLK \clk [0]
    connect \Q \cycle_count
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:200"
  process $109
    assign $42 [5:0] \flush_counter [5:0]
    switch \ctrl_soft_reset [0]
      case 1'1
        assign $42 [5:0] 6'000000
      case
        switch \state [2:0]
          case 3'000
            switch \ctrl_start [0]
              case 1'1
                switch \ctrl_accumulate [0]
                  case 1'1
                  case
                    assign $42 [5:0] 6'000000
                end
            end
          case 3'001
            switch { $24 [0] $23 [0] }
              case 2'-1
                assign $42 [5:0] 6'000001
              case 2'1-
                assign $42 [5:0] $25 [5:0]
              case
            end
          case 3'010
          case 3'011
          case 3'100
          case 3'101
          case 3'110
          case 3'111
            switch { \ctrl_start [0] $37 [0] }
              case 2'-1
                switch \ctrl_accumulate [0]
                  case 1'1
                  case
                    assign $42 [5:0] 6'000000
                end
              case 2'1-
                switch \ctrl_accumulate [0]
                  case 1'1
                  case
                    assign $42 [5:0] 6'000000
                end
            end
        end
    end
    switch \rst [0]
      case 1'1
        assign $42 [5:0] 6'000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:200"
  cell $dff $110
    parameter \WIDTH 6
    parameter \CLK_POLARITY 1
    connect \D $42 [5:0]
    connect \CLK \clk [0]
    connect \Q \flush_counter
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:201"
  process $111
    assign $43 [1:0] \drain_counter [1:0]
    switch \ctrl_soft_reset [0]
      case 1'1
        assign $43 [1:0] 2'00
      case
        switch \state [2:0]
          case 3'000
          case 3'001
          case 3'010
            switch \s_axis_tvalid [0]
              case 1'1
                switch $30 [0]
                  case 1'1
                    assign $43 [1:0] 2'00
                end
            end
          case 3'011
            switch $32 [0]
              case 1'1
                assign $43 [1:0] $33 [1:0]
              case
            end
          case 3'100
          case 3'101
          case 3'110
          case 3'111
        end
    end
    switch \rst [0]
      case 1'1
        assign $43 [1:0] 2'00
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:201"
  cell $dff $112
    parameter \WIDTH 2
    parameter \CLK_POLARITY 1
    connect \D $43 [1:0]
    connect \CLK \clk [0]
    connect \Q \drain_counter
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:202"
  process $113
    assign $44 [15:0] \input_counter [15:0]
    switch \ctrl_soft_reset [0]
      case 1'1
        assign $44 [15:0] 16'0000000000000000
      case
        switch \state [2:0]
          case 3'000
            switch \ctrl_start [0]
              case 1'1
                switch \ctrl_accumulate [0]
                  case 1'1
                    assign $44 [15:0] 16'0000000000000000
                  case
                    assign $44 [15:0] 16'0000000000000000
                end
            end
          case 3'001
            switch { $24 [0] $23 [0] }
              case 2'-1
              case 2'1-
              case
                assign $44 [15:0] 16'0000000000000000
            end
          case 3'010
            switch \s_axis_tvalid [0]
              case 1'1
                assign $44 [15:0] $27 [15:0]
            end
          case 3'011
          case 3'100
          case 3'101
          case 3'110
          case 3'111
            switch { \ctrl_start [0] $37 [0] }
              case 2'-1
                switch \ctrl_accumulate [0]
                  case 1'1
                    assign $44 [15:0] 16'0000000000000000
                  case
                    assign $44 [15:0] 16'0000000000000000
                end
              case 2'1-
                switch \ctrl_accumulate [0]
                  case 1'1
                    assign $44 [15:0] 16'0000000000000000
                  case
                    assign $44 [15:0] 16'0000000000000000
                end
            end
        end
    end
    switch \rst [0]
      case 1'1
        assign $44 [15:0] 16'0000000000000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\top.py:202"
  cell $dff $114
    parameter \WIDTH 16
    parameter \CLK_POLARITY 1
    connect \D $44 [15:0]
    connect \CLK \clk [0]
    connect \Q \input_counter
  end

connect \awaddr \s_axi_awaddr [11:0]
connect \awvalid \s_axi_awvalid [0]
connect \awready \s_axi_awready [0]
connect \wdata \s_axi_wdata [31:0]
connect \wstrb \s_axi_wstrb [3:0]
connect \wvalid \s_axi_wvalid [0]
connect \wready \s_axi_wready [0]
connect \bresp 2'00
connect \bvalid \s_axi_bvalid [0]
connect \bready \s_axi_bready [0]
connect \araddr \s_axi_araddr [11:0]
connect \arvalid \s_axi_arvalid [0]
connect \arready \s_axi_arready [0]
connect \rdata \s_axi_rdata [31:0]
connect \rresp 2'00
connect \rvalid \s_axi_rvalid [0]
connect \rready \s_axi_rready [0]
connect \irq$55 \irq [0]
connect \active_bank$72 \active_bank [0]
connect \prog_bank$74 \prog_bank [0]
connect \out_x_0 \in_x_0 [15:0]
connect \out_valid_0 \in_valid_0 [0]
connect \tile_done_0$80 \tile_done_0 [0]
connect \tile_y_0$82 \tile_y_0 [31:0]
connect \m_axis_tdata$83 \m_axis_tdata [31:0]
connect \m_axis_tvalid$84 \m_axis_tvalid [0]
connect \m_axis_tlast$85 \m_axis_tlast [0]
connect \m_axis_tready$86 \m_axis_tready [0]
connect \tile_mask$88 \tile_mask [0]
connect \busy_sig \status_busy [0]
connect \done_sig \status_done [0]
connect \cycle_counter \cycle_count [31:0]
connect \s_axi_bresp 2'00
connect \s_axi_rresp 2'00

end

attribute \generator "Amaranth"
attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:108"
module \railnet_top.csr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:113"
  attribute \init 16'0000000010000000
  wire width 16 \reg_in_feat

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:88"
  attribute \init 16'0000000000000001
  wire width 16 \out_features

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:114"
  attribute \init 16'0000000000000001
  wire width 16 \reg_out_feat

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:115"
  attribute \init 1'1
  wire width 1 \reg_tile_mask

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:116"
  attribute \init 1'0
  wire width 1 \reg_ctrl_start

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:117"
  attribute \init 1'0
  wire width 1 \reg_ctrl_soft_reset

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:118"
  attribute \init 1'0
  wire width 1 \reg_ctrl_accumulate

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:119"
  attribute \init 1'0
  wire width 1 \reg_ctrl_ie

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:69"
  wire width 2 \bresp

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:78"
  wire width 2 \rresp

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:122"
  attribute \init 1'0
  wire width 1 \reg_active_bank

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:123"
  attribute \init 1'0
  wire width 1 \reg_bank_ready

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:96"
  attribute \init 1'0
  wire width 1 \auto_swap_en

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:126"
  attribute \init 1'0
  wire width 1 \reg_prog_tile_idx

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:127"
  attribute \init 2'00
  wire width 2 \reg_prog_mem_type

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:128"
  attribute \init 16'0000000000000000
  wire width 16 \reg_prog_addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:129"
  attribute \init 32'00000000000000000000000000000000
  wire width 32 \reg_prog_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:130"
  attribute \init 1'0
  wire width 1 \reg_prog_strobe

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:170"
  attribute \init 1'0
  wire width 1 \aw_latched

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:171"
  attribute \init 1'0
  wire width 1 \w_latched

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:238"
  attribute \init 1'0
  wire width 1 \ar_latched

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:172"
  attribute \init 12'000000000000
  wire width 12 \write_addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:173"
  attribute \init 32'00000000000000000000000000000000
  wire width 32 \write_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:239"
  attribute \init 12'000000000000
  wire width 12 \read_addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:60"
  wire width 12 input 0  \awaddr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:61"
  wire width 1 input 1  \awvalid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:64"
  wire width 32 input 2  \wdata

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:66"
  wire width 1 input 3  \wvalid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:71"
  wire width 1 input 4  \bready

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:73"
  wire width 12 input 5  \araddr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:74"
  wire width 1 input 6  \arvalid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:80"
  wire width 1 input 7  \rready

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\hdl\\_ir.py:283"
  wire width 1 input 8  \clk

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\hdl\\_ir.py:283"
  wire width 1 input 9  \rst

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:91"
  wire width 1 output 10  \irq

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:94"
  wire width 1 output 11  \prog_bank

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:62"
  wire width 1 output 12  \awready

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:67"
  wire width 1 output 13  \wready

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:75"
  wire width 1 output 14  \arready

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:97"
  wire width 1 input 15  \hw_bank_swap

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:85"
  wire width 1 input 16  \status_busy

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:86"
  wire width 1 input 17  \status_done

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:90"
  wire width 32 input 18  \cycle_count

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:116"
  attribute \init 1'0
  wire width 1 output 19  \ctrl_start

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:130"
  attribute \init 1'0
  wire width 1 output 20  \prog_strobe

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:122"
  attribute \init 1'0
  wire width 1 output 21  \active_bank

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:123"
  attribute \init 1'0
  wire width 1 output 22  \bank_ready

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:70"
  attribute \init 1'0
  wire width 1 output 23  \bvalid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:117"
  attribute \init 1'0
  wire width 1 output 24  \ctrl_soft_reset

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:118"
  attribute \init 1'0
  wire width 1 output 25  \ctrl_accumulate

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:96"
  attribute \init 1'0
  wire width 1 output 26  \reg_auto_swap_en

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:113"
  attribute \init 16'0000000010000000
  wire width 16 output 27  \in_features

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:115"
  attribute \init 1'1
  wire width 1 output 28  \tile_mask

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:126"
  attribute \init 1'0
  wire width 1 output 29  \prog_tile_idx

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:127"
  attribute \init 2'00
  wire width 2 output 30  \prog_mem_type

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:128"
  attribute \init 16'0000000000000000
  wire width 16 output 31  \prog_addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:129"
  attribute \init 32'00000000000000000000000000000000
  wire width 32 output 32  \prog_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:79"
  attribute \init 1'0
  wire width 1 output 33  \rvalid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:77"
  attribute \init 32'00000000000000000000000000000000
  wire width 32 output 34  \rdata

  wire width 1 $1

  wire width 1 $2

  wire width 1 $3

  wire width 1 $4

  wire width 1 $5

  wire width 1 $6

  wire width 1 $7

  wire width 1 $8

  wire width 1 $9

  wire width 1 $10

  wire width 1 $11

  wire width 1 $12

  wire width 1 $13

  wire width 1 $14

  wire width 1 $15

  wire width 1 $16

  wire width 1 $17

  wire width 1 $18

  wire width 1 $19

  wire width 1 $20

  wire width 1 $21

  wire width 12 $22

  wire width 1 $23

  wire width 32 $24

  wire width 1 $25

  wire width 1 $26

  wire width 1 $27

  wire width 1 $28

  wire width 1 $29

  wire width 16 $30

  wire width 16 $31

  wire width 1 $32

  wire width 1 $33

  wire width 2 $34

  wire width 16 $35

  wire width 32 $36

  wire width 1 $37

  wire width 12 $38

  wire width 1 $39

  wire width 32 $40

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:140"
  cell $and $41
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \status_done [0]
    connect \B \reg_ctrl_ie [0]
    connect \Y \irq
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:144"
  cell $not $42
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \active_bank [0]
    connect \Y $1
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:144"
  cell $mux $43
    parameter \WIDTH 1
    connect \S \reg_auto_swap_en [0]
    connect \A \active_bank [0]
    connect \B $1 [0]
    connect \Y \prog_bank
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:177"
  cell $not $44
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \aw_latched [0]
    connect \Y \awready
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:178"
  cell $not $45
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \w_latched [0]
    connect \Y \wready
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:241"
  cell $not $46
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \ar_latched [0]
    connect \Y \arready
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:163"
  cell $not $47
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \active_bank [0]
    connect \Y $2
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:181"
  cell $not $48
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \aw_latched [0]
    connect \Y $3
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:181"
  cell $and $49
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \awvalid [0]
    connect \B $3 [0]
    connect \Y $4
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:186"
  cell $not $50
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \w_latched [0]
    connect \Y $5
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:186"
  cell $and $51
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \wvalid [0]
    connect \B $5 [0]
    connect \Y $6
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:192"
  cell $and $52
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \aw_latched [0]
    connect \B \w_latched [0]
    connect \Y $7
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:192"
  cell $not $53
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \bvalid [0]
    connect \Y $8
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:192"
  cell $and $54
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A $7 [0]
    connect \B $8 [0]
    connect \Y $9
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:228"
  cell $and $55
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \bvalid [0]
    connect \B \bready [0]
    connect \Y $10
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:210"
  cell $not $56
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \active_bank [0]
    connect \Y $11
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:243"
  cell $not $57
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \ar_latched [0]
    connect \Y $12
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:243"
  cell $and $58
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \arvalid [0]
    connect \B $12 [0]
    connect \Y $13
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:249"
  cell $not $59
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \rvalid [0]
    connect \Y $14
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:249"
  cell $and $60
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \ar_latched [0]
    connect \B $14 [0]
    connect \Y $15
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:301"
  cell $and $61
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \rvalid [0]
    connect \B \rready [0]
    connect \Y $16
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:116"
  process $62
    assign $17 [0] \ctrl_start [0]
    switch \ctrl_start [0]
      case 1'1
        assign $17 [0] 1'0
    end
    switch { $10 [0] $9 [0] }
      case 2'-1
        switch \write_addr [7:0]
          case 8'00000000
            assign $17 [0] \write_data [0]
          case 8'00001000
          case 8'00001100
          case 8'00010000
          case 8'00011000
          case 8'00011100
          case 8'00100000
        end
      case 2'1-
    end
    switch \rst [0]
      case 1'1
        assign $17 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:116"
  cell $dff $63
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $17 [0]
    connect \CLK \clk [0]
    connect \Q \ctrl_start
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:130"
  process $64
    assign $18 [0] \prog_strobe [0]
    switch \prog_strobe [0]
      case 1'1
        assign $18 [0] 1'0
    end
    switch { $10 [0] $9 [0] }
      case 2'-1
        switch \write_addr [7:0]
          case 8'00000000
          case 8'00001000
          case 8'00001100
          case 8'00010000
          case 8'00011000
          case 8'00011100
          case 8'00100000
            assign $18 [0] \write_data [0]
        end
      case 2'1-
    end
    switch \rst [0]
      case 1'1
        assign $18 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:130"
  cell $dff $65
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $18 [0]
    connect \CLK \clk [0]
    connect \Q \prog_strobe
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:122"
  process $66
    assign $19 [0] \active_bank [0]
    switch \hw_bank_swap [0]
      case 1'1
        assign $19 [0] $2 [0]
    end
    switch { $10 [0] $9 [0] }
      case 2'-1
        switch \write_addr [7:0]
          case 8'00000000
            switch \write_data [6]
              case 1'1
                assign $19 [0] $11 [0]
            end
          case 8'00001000
          case 8'00001100
          case 8'00010000
          case 8'00011000
          case 8'00011100
          case 8'00100000
        end
      case 2'1-
    end
    switch \rst [0]
      case 1'1
        assign $19 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:122"
  cell $dff $67
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $19 [0]
    connect \CLK \clk [0]
    connect \Q \active_bank
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:123"
  process $68
    assign $20 [0] \bank_ready [0]
    switch \hw_bank_swap [0]
      case 1'1
        assign $20 [0] 1'0
    end
    switch { $10 [0] $9 [0] }
      case 2'-1
        switch \write_addr [7:0]
          case 8'00000000
            switch \write_data [4]
              case 1'1
                assign $20 [0] 1'1
            end
          case 8'00001000
          case 8'00001100
          case 8'00010000
          case 8'00011000
          case 8'00011100
          case 8'00100000
        end
      case 2'1-
    end
    switch \rst [0]
      case 1'1
        assign $20 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:123"
  cell $dff $69
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $20 [0]
    connect \CLK \clk [0]
    connect \Q \bank_ready
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:170"
  process $70
    assign $21 [0] \aw_latched [0]
    switch $4 [0]
      case 1'1
        assign $21 [0] 1'1
    end
    switch { $10 [0] $9 [0] }
      case 2'-1
      case 2'1-
        assign $21 [0] 1'0
    end
    switch \rst [0]
      case 1'1
        assign $21 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:170"
  cell $dff $71
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $21 [0]
    connect \CLK \clk [0]
    connect \Q \aw_latched
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:172"
  process $72
    assign $22 [11:0] \write_addr [11:0]
    switch $4 [0]
      case 1'1
        assign $22 [11:0] \awaddr [11:0]
    end
    switch \rst [0]
      case 1'1
        assign $22 [11:0] 12'000000000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:172"
  cell $dff $73
    parameter \WIDTH 12
    parameter \CLK_POLARITY 1
    connect \D $22 [11:0]
    connect \CLK \clk [0]
    connect \Q \write_addr
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:171"
  process $74
    assign $23 [0] \w_latched [0]
    switch $6 [0]
      case 1'1
        assign $23 [0] 1'1
    end
    switch { $10 [0] $9 [0] }
      case 2'-1
      case 2'1-
        assign $23 [0] 1'0
    end
    switch \rst [0]
      case 1'1
        assign $23 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:171"
  cell $dff $75
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $23 [0]
    connect \CLK \clk [0]
    connect \Q \w_latched
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:173"
  process $76
    assign $24 [31:0] \write_data [31:0]
    switch $6 [0]
      case 1'1
        assign $24 [31:0] \wdata [31:0]
    end
    switch \rst [0]
      case 1'1
        assign $24 [31:0] 32'00000000000000000000000000000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:173"
  cell $dff $77
    parameter \WIDTH 32
    parameter \CLK_POLARITY 1
    connect \D $24 [31:0]
    connect \CLK \clk [0]
    connect \Q \write_data
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:70"
  process $78
    assign $25 [0] \bvalid [0]
    switch { $10 [0] $9 [0] }
      case 2'-1
        assign $25 [0] 1'1
      case 2'1-
        assign $25 [0] 1'0
    end
    switch \rst [0]
      case 1'1
        assign $25 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:70"
  cell $dff $79
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $25 [0]
    connect \CLK \clk [0]
    connect \Q \bvalid
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:117"
  process $80
    assign $26 [0] \ctrl_soft_reset [0]
    switch { $10 [0] $9 [0] }
      case 2'-1
        switch \write_addr [7:0]
          case 8'00000000
            assign $26 [0] \write_data [1]
          case 8'00001000
          case 8'00001100
          case 8'00010000
          case 8'00011000
          case 8'00011100
          case 8'00100000
        end
      case 2'1-
    end
    switch \rst [0]
      case 1'1
        assign $26 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:117"
  cell $dff $81
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $26 [0]
    connect \CLK \clk [0]
    connect \Q \ctrl_soft_reset
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:118"
  process $82
    assign $27 [0] \ctrl_accumulate [0]
    switch { $10 [0] $9 [0] }
      case 2'-1
        switch \write_addr [7:0]
          case 8'00000000
            assign $27 [0] \write_data [2]
          case 8'00001000
          case 8'00001100
          case 8'00010000
          case 8'00011000
          case 8'00011100
          case 8'00100000
        end
      case 2'1-
    end
    switch \rst [0]
      case 1'1
        assign $27 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:118"
  cell $dff $83
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $27 [0]
    connect \CLK \clk [0]
    connect \Q \ctrl_accumulate
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:119"
  process $84
    assign $28 [0] \reg_ctrl_ie [0]
    switch { $10 [0] $9 [0] }
      case 2'-1
        switch \write_addr [7:0]
          case 8'00000000
            assign $28 [0] \write_data [3]
          case 8'00001000
          case 8'00001100
          case 8'00010000
          case 8'00011000
          case 8'00011100
          case 8'00100000
        end
      case 2'1-
    end
    switch \rst [0]
      case 1'1
        assign $28 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:119"
  cell $dff $85
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $28 [0]
    connect \CLK \clk [0]
    connect \Q \reg_ctrl_ie
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:124"
  process $86
    assign $29 [0] \reg_auto_swap_en [0]
    switch { $10 [0] $9 [0] }
      case 2'-1
        switch \write_addr [7:0]
          case 8'00000000
            assign $29 [0] \write_data [5]
          case 8'00001000
          case 8'00001100
          case 8'00010000
          case 8'00011000
          case 8'00011100
          case 8'00100000
        end
      case 2'1-
    end
    switch \rst [0]
      case 1'1
        assign $29 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:124"
  cell $dff $87
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $29 [0]
    connect \CLK \clk [0]
    connect \Q \reg_auto_swap_en
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:113"
  process $88
    assign $30 [15:0] \in_features [15:0]
    switch { $10 [0] $9 [0] }
      case 2'-1
        switch \write_addr [7:0]
          case 8'00000000
          case 8'00001000
            assign $30 [15:0] \write_data [15:0]
          case 8'00001100
          case 8'00010000
          case 8'00011000
          case 8'00011100
          case 8'00100000
        end
      case 2'1-
    end
    switch \rst [0]
      case 1'1
        assign $30 [15:0] 16'0000000010000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:113"
  cell $dff $89
    parameter \WIDTH 16
    parameter \CLK_POLARITY 1
    connect \D $30 [15:0]
    connect \CLK \clk [0]
    connect \Q \in_features
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:114"
  process $90
    assign $31 [15:0] \out_features [15:0]
    switch { $10 [0] $9 [0] }
      case 2'-1
        switch \write_addr [7:0]
          case 8'00000000
          case 8'00001000
          case 8'00001100
            assign $31 [15:0] \write_data [15:0]
          case 8'00010000
          case 8'00011000
          case 8'00011100
          case 8'00100000
        end
      case 2'1-
    end
    switch \rst [0]
      case 1'1
        assign $31 [15:0] 16'0000000000000001
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:114"
  cell $dff $91
    parameter \WIDTH 16
    parameter \CLK_POLARITY 1
    connect \D $31 [15:0]
    connect \CLK \clk [0]
    connect \Q \out_features
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:115"
  process $92
    assign $32 [0] \tile_mask [0]
    switch { $10 [0] $9 [0] }
      case 2'-1
        switch \write_addr [7:0]
          case 8'00000000
          case 8'00001000
          case 8'00001100
          case 8'00010000
            assign $32 [0] \write_data [0]
          case 8'00011000
          case 8'00011100
          case 8'00100000
        end
      case 2'1-
    end
    switch \rst [0]
      case 1'1
        assign $32 [0] 1'1
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:115"
  cell $dff $93
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $32 [0]
    connect \CLK \clk [0]
    connect \Q \tile_mask
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:126"
  process $94
    assign $33 [0] \prog_tile_idx [0]
    switch { $10 [0] $9 [0] }
      case 2'-1
        switch \write_addr [7:0]
          case 8'00000000
          case 8'00001000
          case 8'00001100
          case 8'00010000
          case 8'00011000
            assign $33 [0] \write_data [0]
          case 8'00011100
          case 8'00100000
        end
      case 2'1-
    end
    switch \rst [0]
      case 1'1
        assign $33 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:126"
  cell $dff $95
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $33 [0]
    connect \CLK \clk [0]
    connect \Q \prog_tile_idx
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:127"
  process $96
    assign $34 [1:0] \prog_mem_type [1:0]
    switch { $10 [0] $9 [0] }
      case 2'-1
        switch \write_addr [7:0]
          case 8'00000000
          case 8'00001000
          case 8'00001100
          case 8'00010000
          case 8'00011000
            assign $34 [1:0] \write_data [9:8]
          case 8'00011100
          case 8'00100000
        end
      case 2'1-
    end
    switch \rst [0]
      case 1'1
        assign $34 [1:0] 2'00
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:127"
  cell $dff $97
    parameter \WIDTH 2
    parameter \CLK_POLARITY 1
    connect \D $34 [1:0]
    connect \CLK \clk [0]
    connect \Q \prog_mem_type
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:128"
  process $98
    assign $35 [15:0] \prog_addr [15:0]
    switch { $10 [0] $9 [0] }
      case 2'-1
        switch \write_addr [7:0]
          case 8'00000000
          case 8'00001000
          case 8'00001100
          case 8'00010000
          case 8'00011000
            assign $35 [15:0] \write_data [31:16]
          case 8'00011100
          case 8'00100000
        end
      case 2'1-
    end
    switch \rst [0]
      case 1'1
        assign $35 [15:0] 16'0000000000000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:128"
  cell $dff $99
    parameter \WIDTH 16
    parameter \CLK_POLARITY 1
    connect \D $35 [15:0]
    connect \CLK \clk [0]
    connect \Q \prog_addr
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:129"
  process $100
    assign $36 [31:0] \prog_data [31:0]
    switch { $10 [0] $9 [0] }
      case 2'-1
        switch \write_addr [7:0]
          case 8'00000000
          case 8'00001000
          case 8'00001100
          case 8'00010000
          case 8'00011000
          case 8'00011100
            assign $36 [31:0] \write_data [31:0]
          case 8'00100000
        end
      case 2'1-
    end
    switch \rst [0]
      case 1'1
        assign $36 [31:0] 32'00000000000000000000000000000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:129"
  cell $dff $101
    parameter \WIDTH 32
    parameter \CLK_POLARITY 1
    connect \D $36 [31:0]
    connect \CLK \clk [0]
    connect \Q \prog_data
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:238"
  process $102
    assign $37 [0] \ar_latched [0]
    switch $13 [0]
      case 1'1
        assign $37 [0] 1'1
    end
    switch { $16 [0] $15 [0] }
      case 2'-1
      case 2'1-
        assign $37 [0] 1'0
    end
    switch \rst [0]
      case 1'1
        assign $37 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:238"
  cell $dff $103
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $37 [0]
    connect \CLK \clk [0]
    connect \Q \ar_latched
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:239"
  process $104
    assign $38 [11:0] \read_addr [11:0]
    switch $13 [0]
      case 1'1
        assign $38 [11:0] \araddr [11:0]
    end
    switch \rst [0]
      case 1'1
        assign $38 [11:0] 12'000000000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:239"
  cell $dff $105
    parameter \WIDTH 12
    parameter \CLK_POLARITY 1
    connect \D $38 [11:0]
    connect \CLK \clk [0]
    connect \Q \read_addr
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:79"
  process $106
    assign $39 [0] \rvalid [0]
    switch { $16 [0] $15 [0] }
      case 2'-1
        assign $39 [0] 1'1
      case 2'1-
        assign $39 [0] 1'0
    end
    switch \rst [0]
      case 1'1
        assign $39 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:79"
  cell $dff $107
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $39 [0]
    connect \CLK \clk [0]
    connect \Q \rvalid
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:77"
  process $108
    assign $40 [31:0] \rdata [31:0]
    switch { $16 [0] $15 [0] }
      case 2'-1
        switch \read_addr [7:0]
          case 8'00000000
            assign $40 [31:0] { 26'00000000000000000000000000 \reg_auto_swap_en [0] \bank_ready [0] \reg_ctrl_ie [0] \ctrl_accumulate [0] \ctrl_soft_reset [0] \ctrl_start [0] }
          case 8'00000100
            assign $40 [31:0] { 28'0000000000000000000000010000 \bank_ready [0] \active_bank [0] \status_done [0] \status_busy [0] }
          case 8'00001000
            assign $40 [31:0] { 16'0000000000000000 \in_features [15:0] }
          case 8'00001100
            assign $40 [31:0] { 16'0000000000000000 \out_features [15:0] }
          case 8'00010000
            assign $40 [31:0] { 31'0000000000000000000000000000000 \tile_mask [0] }
          case 8'00010100
            assign $40 [31:0] \cycle_count [31:0]
          case 8'00011000
            assign $40 [31:0] { \prog_addr [15:0] 6'000000 \prog_mem_type [1:0] 7'0000000 \prog_tile_idx [0] }
          case 8'00011100
            assign $40 [31:0] \prog_data [31:0]
          case 8'00100000
            assign $40 [31:0] { 31'0000000000000000000000000000000 \prog_strobe [0] }
          case
            assign $40 [31:0] 32'00000000000000000000000000000000
        end
      case 2'1-
    end
    switch \rst [0]
      case 1'1
        assign $40 [31:0] 32'00000000000000000000000000000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\axi.py:77"
  cell $dff $109
    parameter \WIDTH 32
    parameter \CLK_POLARITY 1
    connect \D $40 [31:0]
    connect \CLK \clk [0]
    connect \Q \rdata
  end

connect \reg_in_feat \in_features [15:0]
connect \reg_out_feat \out_features [15:0]
connect \reg_tile_mask \tile_mask [0]
connect \reg_ctrl_start \ctrl_start [0]
connect \reg_ctrl_soft_reset \ctrl_soft_reset [0]
connect \reg_ctrl_accumulate \ctrl_accumulate [0]
connect \bresp 2'00
connect \rresp 2'00
connect \reg_active_bank \active_bank [0]
connect \reg_bank_ready \bank_ready [0]
connect \auto_swap_en \reg_auto_swap_en [0]
connect \reg_prog_tile_idx \prog_tile_idx [0]
connect \reg_prog_mem_type \prog_mem_type [1:0]
connect \reg_prog_addr \prog_addr [15:0]
connect \reg_prog_data \prog_data [31:0]
connect \reg_prog_strobe \prog_strobe [0]

end

attribute \generator "Amaranth"
attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:85"
module \railnet_top.grid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:96"
  wire width 16 \route_rd_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:109"
  attribute \keep "true"
  wire width 8 \route_dout_0_lo

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:109"
  attribute \keep "true"
  wire width 8 \route_dout_0_hi

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:95"
  wire width 10 \route_rd_addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:145"
  attribute \init 9'000000000
  wire width 9 \k_counter

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:97"
  wire width 10 \route_wr_addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:63"
  wire width 16 \prog_route_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:99"
  wire width 1 \route_wr_en

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:375"
  attribute \init 16'0000000000000000
  wire width 16 signed \x

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:150"
  attribute \init 16'0000000000000000
  wire width 16 signed \x_q

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:376"
  wire width 16 \route_id

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:377"
  attribute \init 1'0
  wire width 1 \valid_in

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:151"
  attribute \init 1'0
  wire width 1 \valid_q

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:53"
  wire width 1 \flush$20

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:54"
  wire width 1 \start_reduction$22

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:391"
  wire width 1 \active_bank$23

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:392"
  wire width 1 \prog_bank$24

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:382"
  wire width 1 \done

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:79"
  wire width 1 \tile_busy_0

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:381"
  wire width 1 \busy

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:383"
  wire width 32 signed \y

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:385"
  wire width 1 \prog_cb_en

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:66"
  wire width 16 \prog_cb_addr$34

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:67"
  wire width 27 \prog_cb_data$36

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:388"
  wire width 1 \prog_rail_en

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:70"
  wire width 5 \prog_rail_addr$40

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:71"
  wire width 8 signed \prog_rail_data$42

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:55"
  wire width 1 \all_done

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\hdl\\_ir.py:283"
  wire width 1 input 0  \clk

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\hdl\\_ir.py:283"
  wire width 1 input 1  \rst

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:57"
  wire width 1 input 2  \prog_tile_idx

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:61"
  wire width 1 input 3  \prog_route_en

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:62"
  wire width 9 input 4  \prog_route_addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:63"
  wire width 16 input 5  \route_wr_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:65"
  wire width 1 input 6  \prog_cb_en$32

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:66"
  wire width 16 input 7  \prog_cb_addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:67"
  wire width 27 input 8  \prog_cb_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:69"
  wire width 1 input 9  \prog_rail_en$38

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:70"
  wire width 5 input 10  \prog_rail_addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:71"
  wire width 8 input 11  signed \prog_rail_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:392"
  wire width 1 input 12  \prog_bank

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:55"
  wire width 1 output 13  \all_d

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:53"
  wire width 1 input 14  \flush

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:54"
  wire width 1 input 15  \start_reduction

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:391"
  wire width 1 input 16  \active_bank

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:383"
  wire width 32 output 17  signed \tile_y_0

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:382"
  wire width 1 output 18  \tile_done_0

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:76"
  wire width 16 input 19  signed \in_x_0

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:77"
  wire width 1 input 20  \in_valid_0

  wire width 1 $1

  wire width 1 $2

  wire width 1 $3

  wire width 1 $4

  wire width 1 $5

  wire width 10 $6

  wire width 1 $7

  wire width 1 $8

  wire width 8 $9

  wire width 1 $10

  wire width 1 $11

  wire width 8 $12

  wire width 9 $13

  wire width 1 $14

  wire width 16 $15

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:182"
  cell \railnet_top.grid.tile_0 \tile_0
    connect \clk \clk [0]
    connect \rst \rst [0]
    connect \prog_addr \prog_cb_addr [15:0]
    connect \prog_data \prog_cb_data [26:0]
    connect \rail_prog_addr \prog_rail_addr [4:0]
    connect \rail_prog_data \prog_rail_data [7:0]
    connect \prog_bank \prog_bank [0]
    connect \prog_en \prog_cb_en [0]
    connect \rail_prog_en \prog_rail_en [0]
    connect \busy \tile_busy_0 [0]
    connect \flush \flush [0]
    connect \start \start_reduction [0]
    connect \active_bank \active_bank [0]
    connect \route_id \route_rd_data [15:0]
    connect \valid_in \valid_in [0]
    connect \x \x [15:0]
    connect \y \tile_y_0 [31:0]
    connect \done \tile_done_0 [0]
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:173"
  cell $eq $16
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 0
    parameter \Y_WIDTH 1
    connect \A \prog_tile_idx [0]
    connect \B {  }
    connect \Y $1
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:177"
  cell $and $17
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \prog_route_en [0]
    connect \B $1 [0]
    connect \Y \route_wr_en
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:173"
  cell $eq $18
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 0
    parameter \Y_WIDTH 1
    connect \A \prog_tile_idx [0]
    connect \B {  }
    connect \Y $2
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:197"
  cell $and $19
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \prog_cb_en$32 [0]
    connect \B $2 [0]
    connect \Y \prog_cb_en
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:173"
  cell $eq $20
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 0
    parameter \Y_WIDTH 1
    connect \A \prog_tile_idx [0]
    connect \B {  }
    connect \Y $3
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:200"
  cell $and $21
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \prog_rail_en$38 [0]
    connect \B $3 [0]
    connect \Y \prog_rail_en
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:209"
  cell $reduce_and $22
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \tile_done_0 [0]
    connect \Y \all_d
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:153"
  cell $or $23
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \flush [0]
    connect \B \start_reduction [0]
    connect \Y $4
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:159"
  cell $lt $24
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 9
    parameter \B_WIDTH 9
    parameter \Y_WIDTH 1
    connect \A \k_counter [8:0]
    connect \B 9'111111111
    connect \Y $5
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:160"
  cell $add $25
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 9
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 10
    connect \A \k_counter [8:0]
    connect \B 1'1
    connect \Y $6
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:117"
  cell $not $26
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \route_wr_en [0]
    connect \Y $7
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:118"
  cell $not $27
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \route_wr_en [0]
    connect \Y $8
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:113"
  attribute \keep 1
  cell \sky130_sram_1kbyte_1rw1r_8x1024_8 \route_sram_0_lo
    connect \clk0 \clk [0]
    connect \csb0 $7 [0]
    connect \web0 $8 [0]
    connect \wmask0 1'1
    connect \addr0 { \prog_bank [0] \prog_route_addr [8:0] }
    connect \din0 \route_wr_data [7:0]
    connect \clk1 \clk [0]
    connect \csb1 1'0
    connect \addr1 { \active_bank [0] \k_counter [8:0] }
    connect \dout0 $9
    connect \dout1 \route_dout_0_lo
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:117"
  cell $not $28
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \route_wr_en [0]
    connect \Y $10
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:118"
  cell $not $29
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \route_wr_en [0]
    connect \Y $11
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:113"
  attribute \keep 1
  cell \sky130_sram_1kbyte_1rw1r_8x1024_8 \route_sram_0_hi
    connect \clk0 \clk [0]
    connect \csb0 $10 [0]
    connect \web0 $11 [0]
    connect \wmask0 1'1
    connect \addr0 { \prog_bank [0] \prog_route_addr [8:0] }
    connect \din0 \route_wr_data [15:8]
    connect \clk1 \clk [0]
    connect \csb1 1'0
    connect \addr1 { \active_bank [0] \k_counter [8:0] }
    connect \dout0 $12
    connect \dout1 \route_dout_0_hi
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:96"
  process $30
    assign \route_rd_data [15:0] 16'0000000000000000
    assign \route_rd_data [7:0] \route_dout_0_lo [7:0]
    assign \route_rd_data [15:8] \route_dout_0_hi [7:0]
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:145"
  process $31
    assign $13 [8:0] \k_counter [8:0]
    switch { \in_valid_0 [0] $4 [0] }
      case 2'-1
        assign $13 [8:0] 9'000000000
      case 2'1-
        switch $5 [0]
          case 1'1
            assign $13 [8:0] $6 [8:0]
          case
            assign $13 [8:0] 9'000000000
        end
      case
    end
    switch \rst [0]
      case 1'1
        assign $13 [8:0] 9'000000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:145"
  cell $dff $32
    parameter \WIDTH 9
    parameter \CLK_POLARITY 1
    connect \D $13 [8:0]
    connect \CLK \clk [0]
    connect \Q \k_counter
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:151"
  process $33
    assign $14 [0] \valid_in [0]
    switch { \in_valid_0 [0] $4 [0] }
      case 2'-1
        assign $14 [0] 1'0
      case 2'1-
        assign $14 [0] 1'1
      case
        assign $14 [0] 1'0
    end
    switch \rst [0]
      case 1'1
        assign $14 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:151"
  cell $dff $34
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $14 [0]
    connect \CLK \clk [0]
    connect \Q \valid_in
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:150"
  process $35
    assign $15 [15:0] \x [15:0]
    switch { \in_valid_0 [0] $4 [0] }
      case 2'-1
      case 2'1-
        assign $15 [15:0] \in_x_0 [15:0]
      case
    end
    switch \rst [0]
      case 1'1
        assign $15 [15:0] 16'0000000000000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\grid.py:150"
  cell $dff $36
    parameter \WIDTH 16
    parameter \CLK_POLARITY 1
    connect \D $15 [15:0]
    connect \CLK \clk [0]
    connect \Q \x
  end

connect \route_rd_addr { \active_bank [0] \k_counter [8:0] }
connect \route_wr_addr { \prog_bank [0] \prog_route_addr [8:0] }
connect \prog_route_data \route_wr_data [15:0]
connect \x_q \x [15:0]
connect \route_id \route_rd_data [15:0]
connect \valid_q \valid_in [0]
connect \flush$20 \flush [0]
connect \start_reduction$22 \start_reduction [0]
connect \active_bank$23 \active_bank [0]
connect \prog_bank$24 \prog_bank [0]
connect \done \tile_done_0 [0]
connect \busy \tile_busy_0 [0]
connect \y \tile_y_0 [31:0]
connect \prog_cb_addr$34 \prog_cb_addr [15:0]
connect \prog_cb_data$36 \prog_cb_data [26:0]
connect \prog_rail_addr$40 \prog_rail_addr [4:0]
connect \prog_rail_data$42 \prog_rail_data [7:0]
connect \all_done \all_d [0]

end

attribute \generator "Amaranth"
attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:397"
module \railnet_top.grid.tile_0

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:376"
  wire width 16 \route_id$1

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:377"
  wire width 1 \valid_in$3

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:385"
  wire width 1 \prog_cb_en

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:386"
  wire width 16 \prog_cb_addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:387"
  wire width 27 \prog_cb_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:391"
  wire width 1 \active_bank$11

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:392"
  wire width 1 \prog_bank$13

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:375"
  wire width 16 signed \x$15

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:113"
  wire width 5 \rail

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:52"
  wire width 5 \t0_rail

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:114"
  wire width 1 \sign

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:53"
  wire width 1 \t0_sign

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:115"
  wire width 1 \valid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:54"
  wire width 1 \t0_valid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:378"
  wire width 1 \flush$23

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:112"
  wire width 16 signed \x$24

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:113"
  wire width 5 \rail$25

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:55"
  wire width 5 \t1_rail

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:114"
  wire width 1 \sign$27

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:56"
  wire width 1 \t1_sign

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:115"
  wire width 1 \valid$29

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:57"
  wire width 1 \t1_valid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:116"
  wire width 1 \flush$31

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:112"
  wire width 16 signed \x$32

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:113"
  wire width 5 \rail$33

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:58"
  wire width 5 \t2_rail

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:114"
  wire width 1 \sign$35

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:59"
  wire width 1 \t2_sign

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:115"
  wire width 1 \valid$37

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:60"
  wire width 1 \t2_valid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:116"
  wire width 1 \flush$39

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:379"
  wire width 1 \flushing

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:117"
  wire width 1 \flushing$41

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:117"
  wire width 1 \flushing$42

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:117"
  wire width 1 \flushing$43

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:380"
  wire width 1 \start_reduction

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:118"
  wire width 5 \g_addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:225"
  wire width 5 \g_addr$47

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:118"
  wire width 5 \g_addr$48

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:118"
  wire width 5 \g_addr$49

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:226"
  wire width 32 signed \g0_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:119"
  wire width 32 signed \g_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:227"
  wire width 32 signed \g1_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:119"
  wire width 32 signed \g_data$53

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:228"
  wire width 32 signed \g2_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:119"
  wire width 32 signed \g_data$55

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:388"
  wire width 1 \prog_rail_en

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:389"
  wire width 5 \prog_rail_addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:390"
  wire width 8 signed \prog_rail_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:232"
  wire width 1 \active_bank$62

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:233"
  wire width 1 \prog_bank$63

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:223"
  wire width 1 \busy$65

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:224"
  wire width 1 \done$67

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:234"
  wire width 32 signed \y_out

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\hdl\\_ir.py:283"
  wire width 1 input 0  \clk

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\hdl\\_ir.py:283"
  wire width 1 input 1  \rst

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:386"
  wire width 16 input 2  \prog_addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:387"
  wire width 27 input 3  \prog_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:389"
  wire width 5 input 4  \rail_prog_addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:390"
  wire width 8 input 5  signed \rail_prog_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:233"
  wire width 1 input 6  \prog_bank

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:385"
  wire width 1 input 7  \prog_en

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:388"
  wire width 1 input 8  \rail_prog_en

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:223"
  wire width 1 output 9  \busy

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:116"
  wire width 1 input 10  \flush

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:380"
  wire width 1 input 11  \start

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:232"
  wire width 1 input 12  \active_bank

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:376"
  wire width 16 input 13  \route_id

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:377"
  wire width 1 input 14  \valid_in

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:112"
  wire width 16 input 15  signed \x

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:234"
  wire width 32 output 16  signed \y

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:224"
  wire width 1 output 17  \done

  wire width 1 $1

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:401"
  cell \railnet_top.grid.tile_0.dec \dec
    connect \clk \clk [0]
    connect \rst \rst [0]
    connect \prog_addr \prog_addr [15:0]
    connect \wr__data \prog_data [26:0]
    connect \prog_bank \prog_bank [0]
    connect \wr__en \prog_en [0]
    connect \t0_valid \valid [0]
    connect \t1_valid \valid$29 [0]
    connect \t2_valid \valid$37 [0]
    connect \t0_rail \rail [4:0]
    connect \t0_sign \sign [0]
    connect \t1_rail \rail$25 [4:0]
    connect \t1_sign \sign$27 [0]
    connect \t2_rail \rail$33 [4:0]
    connect \t2_sign \sign$35 [0]
    connect \active_bank \active_bank [0]
    connect \route_id \route_id [15:0]
    connect \valid_in \valid_in [0]
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:416"
  cell \railnet_top.grid.tile_0.lane0 \lane0
    connect \clk \clk [0]
    connect \rst \rst [0]
    connect \valid \valid [0]
    connect \rd_sync__addr \rail [4:0]
    connect \sign \sign [0]
    connect \g_data \g0_data [31:0]
    connect \flush \flush [0]
    connect \x \x [15:0]
    connect \flushing \flushing$41 [0]
    connect \rd_b_sync__addr \g_addr [4:0]
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:417"
  cell \railnet_top.grid.tile_0.lane1 \lane1
    connect \clk \clk [0]
    connect \rst \rst [0]
    connect \valid \valid$29 [0]
    connect \rd_sync__addr \rail$25 [4:0]
    connect \sign \sign$27 [0]
    connect \g_data \g1_data [31:0]
    connect \flush \flush [0]
    connect \x \x [15:0]
    connect \flushing \flushing$42 [0]
    connect \rd_b_sync__addr \g_addr [4:0]
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:418"
  cell \railnet_top.grid.tile_0.lane2 \lane2
    connect \clk \clk [0]
    connect \rst \rst [0]
    connect \valid \valid$37 [0]
    connect \rd_sync__addr \rail$33 [4:0]
    connect \sign \sign$35 [0]
    connect \g_data \g2_data [31:0]
    connect \flush \flush [0]
    connect \x \x [15:0]
    connect \flushing \flushing$43 [0]
    connect \rd_b_sync__addr \g_addr [4:0]
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:444"
  cell \railnet_top.grid.tile_0.stg_b \stg_b
    connect \clk \clk [0]
    connect \rst \rst [0]
    connect \rail_prog_addr \rail_prog_addr [4:0]
    connect \r_wr__data \rail_prog_data [7:0]
    connect \prog_bank \prog_bank [0]
    connect \r_wr__en \rail_prog_en [0]
    connect \g0_data \g0_data [31:0]
    connect \g1_data \g1_data [31:0]
    connect \g2_data \g2_data [31:0]
    connect \busy \busy [0]
    connect \start \start [0]
    connect \active_bank \active_bank [0]
    connect \saturated_y \y [31:0]
    connect \done_sig \done [0]
    connect \g_addr \g_addr [4:0]
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:439"
  cell $or $2
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \flushing$41 [0]
    connect \B \flushing$42 [0]
    connect \Y $1
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:439"
  cell $or $3
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A $1 [0]
    connect \B \flushing$43 [0]
    connect \Y \flushing
  end

connect \route_id$1 \route_id [15:0]
connect \valid_in$3 \valid_in [0]
connect \prog_cb_en \prog_en [0]
connect \prog_cb_addr \prog_addr [15:0]
connect \prog_cb_data \prog_data [26:0]
connect \active_bank$11 \active_bank [0]
connect \prog_bank$13 \prog_bank [0]
connect \x$15 \x [15:0]
connect \t0_rail \rail [4:0]
connect \t0_sign \sign [0]
connect \t0_valid \valid [0]
connect \flush$23 \flush [0]
connect \x$24 \x [15:0]
connect \t1_rail \rail$25 [4:0]
connect \t1_sign \sign$27 [0]
connect \t1_valid \valid$29 [0]
connect \flush$31 \flush [0]
connect \x$32 \x [15:0]
connect \t2_rail \rail$33 [4:0]
connect \t2_sign \sign$35 [0]
connect \t2_valid \valid$37 [0]
connect \flush$39 \flush [0]
connect \start_reduction \start [0]
connect \g_addr$47 \g_addr [4:0]
connect \g_addr$48 \g_addr [4:0]
connect \g_addr$49 \g_addr [4:0]
connect \g_data \g0_data [31:0]
connect \g_data$53 \g1_data [31:0]
connect \g_data$55 \g2_data [31:0]
connect \prog_rail_en \rail_prog_en [0]
connect \prog_rail_addr \rail_prog_addr [4:0]
connect \prog_rail_data \rail_prog_data [7:0]
connect \active_bank$62 \active_bank [0]
connect \prog_bank$63 \prog_bank [0]
connect \busy$65 \busy [0]
connect \done$67 \done [0]
connect \y_out \y [31:0]

end

attribute \generator "Amaranth"
attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:65"
module \railnet_top.grid.tile_0.dec

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:67"
  memory width 27 size 128 \cb

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:47"
  wire width 1 \prog_en

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:401"
  wire width 7 \wr__addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:49"
  wire width 27 \prog_data

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:240"
  wire width 7 \rd__addr

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:241"
  wire width 27 \rd__data

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\hdl\\_ir.py:283"
  wire width 1 input 0  \clk

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\hdl\\_ir.py:283"
  wire width 1 input 1  \rst

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:48"
  wire width 16 input 2  \prog_addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:49"
  wire width 27 input 3  \wr__data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:51"
  wire width 1 input 4  \prog_bank

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:47"
  wire width 1 input 5  \wr__en

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:54"
  wire width 1 output 6  \t0_valid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:57"
  wire width 1 output 7  \t1_valid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:60"
  wire width 1 output 8  \t2_valid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:52"
  wire width 5 output 9  \t0_rail

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:53"
  wire width 1 output 10  \t0_sign

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:55"
  wire width 5 output 11  \t1_rail

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:56"
  wire width 1 output 12  \t1_sign

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:58"
  wire width 5 output 13  \t2_rail

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:59"
  wire width 1 output 14  \t2_sign

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:50"
  wire width 1 input 15  \active_bank

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:45"
  wire width 16 input 16  \route_id

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:46"
  wire width 1 input 17  \valid_in

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:86"
  cell $and $1
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \rd__data [8]
    connect \B \valid_in [0]
    connect \Y \t0_valid
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:89"
  cell $and $2
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \rd__data [17]
    connect \B \valid_in [0]
    connect \Y \t1_valid
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:92"
  cell $and $3
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \rd__data [26]
    connect \B \valid_in [0]
    connect \Y \t2_valid
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:67"
  cell $meminit_v2 $4
    parameter \MEMID "\\cb"
    parameter \ABITS 0
    parameter \WIDTH 27
    parameter \WORDS 128
    parameter \PRIORITY 0
    connect \ADDR {  }
    connect \DATA 3456'000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
    connect \EN 27'111111111111111111111111111
  end

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:402"
  cell $memwr_v2 $5
    parameter \MEMID "\\cb"
    parameter \ABITS 7
    parameter \WIDTH 27
    parameter \CLK_ENABLE 1
    parameter \CLK_POLARITY 1
    parameter \PORTID 0
    parameter \PRIORITY_MASK 0
    connect \ADDR { \prog_bank [0] \prog_addr [5:0] }
    connect \DATA \wr__data [26:0]
    connect \EN { \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] }
    connect \CLK \clk [0]
  end

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:241"
  cell $memrd_v2 $6
    parameter \MEMID "\\cb"
    parameter \ABITS 7
    parameter \WIDTH 27
    parameter \TRANSPARENCY_MASK 1'0
    parameter \COLLISION_X_MASK 1'0
    parameter \ARST_VALUE 27'xxxxxxxxxxxxxxxxxxxxxxxxxxx
    parameter \SRST_VALUE 27'xxxxxxxxxxxxxxxxxxxxxxxxxxx
    parameter \INIT_VALUE 27'xxxxxxxxxxxxxxxxxxxxxxxxxxx
    parameter \CE_OVER_SRST 0
    parameter \CLK_ENABLE 0
    parameter \CLK_POLARITY 1
    connect \ADDR { \active_bank [0] \route_id [5:0] }
    connect \DATA \rd__data
    connect \ARST 1'0
    connect \SRST 1'0
    connect \EN 1'1
    connect \CLK 1'0
  end

connect \prog_en \wr__en [0]
connect \wr__addr { \prog_bank [0] \prog_addr [5:0] }
connect \prog_data \wr__data [26:0]
connect \rd__addr { \active_bank [0] \route_id [5:0] }
connect \t0_rail \rd__data [4:0]
connect \t0_sign \rd__data [7]
connect \t1_rail \rd__data [13:9]
connect \t1_sign \rd__data [16]
connect \t2_rail \rd__data [22:18]
connect \t2_sign \rd__data [25]

end

attribute \generator "Amaranth"
attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:124"
module \railnet_top.grid.tile_0.lane0

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:126"
  memory width 32 size 32 \mem

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:118"
  wire width 5 \g_addr

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:241"
  wire width 32 signed \rd_b_sync__data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:140"
  attribute \init 1'0
  wire width 1 \flushing_sig

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:113"
  wire width 5 \rail

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:171"
  wire width 32 signed \effective_old

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:167"
  attribute \init 1'0
  wire width 1 \r2_written_valid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:165"
  attribute \init 5'00000
  wire width 5 \r2_written_rail

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:151"
  attribute \init 5'00000
  wire width 5 \r1_rail

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:241"
  wire width 32 signed \rd_sync__data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:166"
  attribute \init 32'00000000000000000000000000000000
  wire width 32 signed \r2_written_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:174"
  wire width 32 signed \delta

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:152"
  attribute \init 1'0
  wire width 1 \r1_sign

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:153"
  attribute \init 16'0000000000000000
  wire width 16 signed \r1_x

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:176"
  wire width 32 signed \new_val

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:154"
  attribute \init 1'0
  wire width 1 \r1_valid

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:400"
  wire width 1 \wr__en

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:401"
  wire width 5 \wr__addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:139"
  attribute \init 6'000000
  wire width 6 \fcnt

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:402"
  wire width 32 signed \wr__data

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\hdl\\_ir.py:283"
  wire width 1 input 0  \clk

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\hdl\\_ir.py:283"
  wire width 1 input 1  \rst

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:115"
  wire width 1 input 2  \valid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:113"
  wire width 5 input 3  \rd_sync__addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:114"
  wire width 1 input 4  \sign

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:241"
  wire width 32 output 5  signed \g_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:116"
  wire width 1 input 6  \flush

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:112"
  wire width 16 input 7  signed \x

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:140"
  attribute \init 1'0
  wire width 1 output 8  \flushing

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:118"
  wire width 5 input 9  \rd_b_sync__addr

  wire width 1 $1

  wire width 1 $2

  wire width 17 $3

  wire width 17 $4

  wire width 33 $5

  wire width 7 $6

  wire width 1 $7

  wire width 1 $8

  wire width 1 $9

  wire width 1 $10

  wire width 1 $11

  wire width 1 $12

  wire width 6 $13

  wire width 5 $14

  wire width 1 $15

  wire width 16 $16

  wire width 1 $17

  wire width 1 $18

  wire width 5 $19

  wire width 32 $20

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:170"
  cell $eq $21
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 5
    parameter \B_WIDTH 5
    parameter \Y_WIDTH 1
    connect \A \r2_written_rail [4:0]
    connect \B \r1_rail [4:0]
    connect \Y $1
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:170"
  cell $and $22
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \r2_written_valid [0]
    connect \B $1 [0]
    connect \Y $2
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:172"
  cell $mux $23
    parameter \WIDTH 32
    connect \S $2 [0]
    connect \A \rd_sync__data [31:0]
    connect \B \r2_written_data [31:0]
    connect \Y \effective_old
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:175"
  cell $neg $24
    parameter \A_SIGNED 1
    parameter \A_WIDTH 16
    parameter \Y_WIDTH 17
    connect \A \r1_x [15:0]
    connect \Y $3
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:175"
  cell $mux $25
    parameter \WIDTH 17
    connect \S \r1_sign [0]
    connect \A { \r1_x [15] \r1_x [15:0] }
    connect \B $3 [16:0]
    connect \Y $4
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:177"
  cell $add $26
    parameter \A_SIGNED 1
    parameter \B_SIGNED 1
    parameter \A_WIDTH 32
    parameter \B_WIDTH 17
    parameter \Y_WIDTH 33
    connect \A \effective_old [31:0]
    connect \B $4 [16:0]
    connect \Y $5
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:146"
  cell $add $27
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 6
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 7
    connect \A \fcnt [5:0]
    connect \B 1'1
    connect \Y $6
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:147"
  cell $eq $28
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 6
    parameter \B_WIDTH 5
    parameter \Y_WIDTH 1
    connect \A \fcnt [5:0]
    connect \B 5'11111
    connect \Y $7
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:161"
  cell $not $29
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \flushing [0]
    connect \Y $8
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:161"
  cell $and $30
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \valid [0]
    connect \B $8 [0]
    connect \Y $9
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:161"
  cell $not $31
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \flush [0]
    connect \Y $10
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:161"
  cell $and $32
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A $9 [0]
    connect \B $10 [0]
    connect \Y $11
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:126"
  cell $meminit_v2 $33
    parameter \MEMID "\\mem"
    parameter \ABITS 0
    parameter \WIDTH 32
    parameter \WORDS 32
    parameter \PRIORITY 0
    connect \ADDR {  }
    connect \DATA 1024'0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
    connect \EN 32'11111111111111111111111111111111
  end

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:402"
  cell $memwr_v2 $34
    parameter \MEMID "\\mem"
    parameter \ABITS 5
    parameter \WIDTH 32
    parameter \CLK_ENABLE 1
    parameter \CLK_POLARITY 1
    parameter \PORTID 0
    parameter \PRIORITY_MASK 0
    connect \ADDR \wr__addr [4:0]
    connect \DATA \wr__data [31:0]
    connect \EN { \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] }
    connect \CLK \clk [0]
  end

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:241"
  cell $memrd_v2 $35
    parameter \MEMID "\\mem"
    parameter \ABITS 5
    parameter \WIDTH 32
    parameter \TRANSPARENCY_MASK 1'0
    parameter \COLLISION_X_MASK 1'0
    parameter \ARST_VALUE 32'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    parameter \SRST_VALUE 32'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    parameter \INIT_VALUE 32'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    parameter \CE_OVER_SRST 0
    parameter \CLK_ENABLE 1
    parameter \CLK_POLARITY 1
    connect \ADDR \rd_sync__addr [4:0]
    connect \DATA \rd_sync__data
    connect \ARST 1'0
    connect \SRST 1'0
    connect \EN 1'1
    connect \CLK \clk [0]
  end

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:241"
  cell $memrd_v2 $36
    parameter \MEMID "\\mem"
    parameter \ABITS 5
    parameter \WIDTH 32
    parameter \TRANSPARENCY_MASK 1'0
    parameter \COLLISION_X_MASK 1'0
    parameter \ARST_VALUE 32'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    parameter \SRST_VALUE 32'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    parameter \INIT_VALUE 32'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    parameter \CE_OVER_SRST 0
    parameter \CLK_ENABLE 1
    parameter \CLK_POLARITY 1
    connect \ADDR \rd_b_sync__addr [4:0]
    connect \DATA \g_data
    connect \ARST 1'0
    connect \SRST 1'0
    connect \EN 1'1
    connect \CLK \clk [0]
  end

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:400"
  process $37
    assign \wr__en [0] 1'0
    switch { \r1_valid [0] \flushing [0] }
      case 2'-1
        assign \wr__en [0] 1'1
      case 2'1-
        assign \wr__en [0] 1'1
      case
        assign \wr__en [0] 1'0
    end
  end

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:401"
  process $38
    assign \wr__addr [4:0] 5'00000
    switch { \r1_valid [0] \flushing [0] }
      case 2'-1
        assign \wr__addr [4:0] \fcnt [4:0]
      case 2'1-
        assign \wr__addr [4:0] \r1_rail [4:0]
      case
    end
  end

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:402"
  process $39
    assign \wr__data [31:0] 32'00000000000000000000000000000000
    switch { \r1_valid [0] \flushing [0] }
      case 2'-1
        assign \wr__data [31:0] 32'00000000000000000000000000000000
      case 2'1-
        assign \wr__data [31:0] $5 [31:0]
      case
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:140"
  process $40
    assign $12 [0] \flushing [0]
    switch { \flushing [0] \flush [0] }
      case 2'-1
        assign $12 [0] 1'1
      case 2'1-
        switch $7 [0]
          case 1'1
            assign $12 [0] 1'0
        end
    end
    switch \rst [0]
      case 1'1
        assign $12 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:140"
  cell $dff $41
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $12 [0]
    connect \CLK \clk [0]
    connect \Q \flushing
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:139"
  process $42
    assign $13 [5:0] \fcnt [5:0]
    switch { \flushing [0] \flush [0] }
      case 2'-1
        assign $13 [5:0] 6'000000
      case 2'1-
        assign $13 [5:0] $6 [5:0]
    end
    switch \rst [0]
      case 1'1
        assign $13 [5:0] 6'000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:139"
  cell $dff $43
    parameter \WIDTH 6
    parameter \CLK_POLARITY 1
    connect \D $13 [5:0]
    connect \CLK \clk [0]
    connect \Q \fcnt
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:151"
  process $44
    assign $14 [4:0] \rd_sync__addr [4:0]
    switch \rst [0]
      case 1'1
        assign $14 [4:0] 5'00000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:151"
  cell $dff $45
    parameter \WIDTH 5
    parameter \CLK_POLARITY 1
    connect \D $14 [4:0]
    connect \CLK \clk [0]
    connect \Q \r1_rail
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:152"
  process $46
    assign $15 [0] \sign [0]
    switch \rst [0]
      case 1'1
        assign $15 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:152"
  cell $dff $47
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $15 [0]
    connect \CLK \clk [0]
    connect \Q \r1_sign
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:153"
  process $48
    assign $16 [15:0] \x [15:0]
    switch \rst [0]
      case 1'1
        assign $16 [15:0] 16'0000000000000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:153"
  cell $dff $49
    parameter \WIDTH 16
    parameter \CLK_POLARITY 1
    connect \D $16 [15:0]
    connect \CLK \clk [0]
    connect \Q \r1_x
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:154"
  process $50
    assign $17 [0] $11 [0]
    switch \rst [0]
      case 1'1
        assign $17 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:154"
  cell $dff $51
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $17 [0]
    connect \CLK \clk [0]
    connect \Q \r1_valid
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:167"
  process $52
    assign $18 [0] \r2_written_valid [0]
    switch { \r1_valid [0] \flushing [0] }
      case 2'-1
        assign $18 [0] 1'0
      case 2'1-
        assign $18 [0] 1'1
      case
        assign $18 [0] 1'0
    end
    switch \rst [0]
      case 1'1
        assign $18 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:167"
  cell $dff $53
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $18 [0]
    connect \CLK \clk [0]
    connect \Q \r2_written_valid
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:165"
  process $54
    assign $19 [4:0] \r2_written_rail [4:0]
    switch { \r1_valid [0] \flushing [0] }
      case 2'-1
      case 2'1-
        assign $19 [4:0] \r1_rail [4:0]
      case
    end
    switch \rst [0]
      case 1'1
        assign $19 [4:0] 5'00000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:165"
  cell $dff $55
    parameter \WIDTH 5
    parameter \CLK_POLARITY 1
    connect \D $19 [4:0]
    connect \CLK \clk [0]
    connect \Q \r2_written_rail
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:166"
  process $56
    assign $20 [31:0] \r2_written_data [31:0]
    switch { \r1_valid [0] \flushing [0] }
      case 2'-1
      case 2'1-
        assign $20 [31:0] $5 [31:0]
      case
    end
    switch \rst [0]
      case 1'1
        assign $20 [31:0] 32'00000000000000000000000000000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:166"
  cell $dff $57
    parameter \WIDTH 32
    parameter \CLK_POLARITY 1
    connect \D $20 [31:0]
    connect \CLK \clk [0]
    connect \Q \r2_written_data
  end

connect \g_addr \rd_b_sync__addr [4:0]
connect \rd_b_sync__data \g_data [31:0]
connect \flushing_sig \flushing [0]
connect \rail \rd_sync__addr [4:0]
connect \delta { $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16:0] }
connect \new_val $5 [31:0]

end

attribute \generator "Amaranth"
attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:124"
module \railnet_top.grid.tile_0.lane1

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:126"
  memory width 32 size 32 \mem

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:118"
  wire width 5 \g_addr

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:241"
  wire width 32 signed \rd_b_sync__data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:140"
  attribute \init 1'0
  wire width 1 \flushing_sig

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:113"
  wire width 5 \rail

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:171"
  wire width 32 signed \effective_old

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:167"
  attribute \init 1'0
  wire width 1 \r2_written_valid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:165"
  attribute \init 5'00000
  wire width 5 \r2_written_rail

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:151"
  attribute \init 5'00000
  wire width 5 \r1_rail

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:241"
  wire width 32 signed \rd_sync__data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:166"
  attribute \init 32'00000000000000000000000000000000
  wire width 32 signed \r2_written_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:174"
  wire width 32 signed \delta

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:152"
  attribute \init 1'0
  wire width 1 \r1_sign

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:153"
  attribute \init 16'0000000000000000
  wire width 16 signed \r1_x

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:176"
  wire width 32 signed \new_val

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:154"
  attribute \init 1'0
  wire width 1 \r1_valid

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:400"
  wire width 1 \wr__en

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:401"
  wire width 5 \wr__addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:139"
  attribute \init 6'000000
  wire width 6 \fcnt

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:402"
  wire width 32 signed \wr__data

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\hdl\\_ir.py:283"
  wire width 1 input 0  \clk

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\hdl\\_ir.py:283"
  wire width 1 input 1  \rst

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:115"
  wire width 1 input 2  \valid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:113"
  wire width 5 input 3  \rd_sync__addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:114"
  wire width 1 input 4  \sign

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:241"
  wire width 32 output 5  signed \g_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:116"
  wire width 1 input 6  \flush

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:112"
  wire width 16 input 7  signed \x

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:140"
  attribute \init 1'0
  wire width 1 output 8  \flushing

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:118"
  wire width 5 input 9  \rd_b_sync__addr

  wire width 1 $1

  wire width 1 $2

  wire width 17 $3

  wire width 17 $4

  wire width 33 $5

  wire width 7 $6

  wire width 1 $7

  wire width 1 $8

  wire width 1 $9

  wire width 1 $10

  wire width 1 $11

  wire width 1 $12

  wire width 6 $13

  wire width 5 $14

  wire width 1 $15

  wire width 16 $16

  wire width 1 $17

  wire width 1 $18

  wire width 5 $19

  wire width 32 $20

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:170"
  cell $eq $21
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 5
    parameter \B_WIDTH 5
    parameter \Y_WIDTH 1
    connect \A \r2_written_rail [4:0]
    connect \B \r1_rail [4:0]
    connect \Y $1
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:170"
  cell $and $22
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \r2_written_valid [0]
    connect \B $1 [0]
    connect \Y $2
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:172"
  cell $mux $23
    parameter \WIDTH 32
    connect \S $2 [0]
    connect \A \rd_sync__data [31:0]
    connect \B \r2_written_data [31:0]
    connect \Y \effective_old
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:175"
  cell $neg $24
    parameter \A_SIGNED 1
    parameter \A_WIDTH 16
    parameter \Y_WIDTH 17
    connect \A \r1_x [15:0]
    connect \Y $3
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:175"
  cell $mux $25
    parameter \WIDTH 17
    connect \S \r1_sign [0]
    connect \A { \r1_x [15] \r1_x [15:0] }
    connect \B $3 [16:0]
    connect \Y $4
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:177"
  cell $add $26
    parameter \A_SIGNED 1
    parameter \B_SIGNED 1
    parameter \A_WIDTH 32
    parameter \B_WIDTH 17
    parameter \Y_WIDTH 33
    connect \A \effective_old [31:0]
    connect \B $4 [16:0]
    connect \Y $5
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:146"
  cell $add $27
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 6
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 7
    connect \A \fcnt [5:0]
    connect \B 1'1
    connect \Y $6
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:147"
  cell $eq $28
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 6
    parameter \B_WIDTH 5
    parameter \Y_WIDTH 1
    connect \A \fcnt [5:0]
    connect \B 5'11111
    connect \Y $7
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:161"
  cell $not $29
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \flushing [0]
    connect \Y $8
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:161"
  cell $and $30
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \valid [0]
    connect \B $8 [0]
    connect \Y $9
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:161"
  cell $not $31
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \flush [0]
    connect \Y $10
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:161"
  cell $and $32
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A $9 [0]
    connect \B $10 [0]
    connect \Y $11
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:126"
  cell $meminit_v2 $33
    parameter \MEMID "\\mem"
    parameter \ABITS 0
    parameter \WIDTH 32
    parameter \WORDS 32
    parameter \PRIORITY 0
    connect \ADDR {  }
    connect \DATA 1024'0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
    connect \EN 32'11111111111111111111111111111111
  end

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:402"
  cell $memwr_v2 $34
    parameter \MEMID "\\mem"
    parameter \ABITS 5
    parameter \WIDTH 32
    parameter \CLK_ENABLE 1
    parameter \CLK_POLARITY 1
    parameter \PORTID 0
    parameter \PRIORITY_MASK 0
    connect \ADDR \wr__addr [4:0]
    connect \DATA \wr__data [31:0]
    connect \EN { \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] }
    connect \CLK \clk [0]
  end

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:241"
  cell $memrd_v2 $35
    parameter \MEMID "\\mem"
    parameter \ABITS 5
    parameter \WIDTH 32
    parameter \TRANSPARENCY_MASK 1'0
    parameter \COLLISION_X_MASK 1'0
    parameter \ARST_VALUE 32'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    parameter \SRST_VALUE 32'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    parameter \INIT_VALUE 32'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    parameter \CE_OVER_SRST 0
    parameter \CLK_ENABLE 1
    parameter \CLK_POLARITY 1
    connect \ADDR \rd_sync__addr [4:0]
    connect \DATA \rd_sync__data
    connect \ARST 1'0
    connect \SRST 1'0
    connect \EN 1'1
    connect \CLK \clk [0]
  end

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:241"
  cell $memrd_v2 $36
    parameter \MEMID "\\mem"
    parameter \ABITS 5
    parameter \WIDTH 32
    parameter \TRANSPARENCY_MASK 1'0
    parameter \COLLISION_X_MASK 1'0
    parameter \ARST_VALUE 32'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    parameter \SRST_VALUE 32'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    parameter \INIT_VALUE 32'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    parameter \CE_OVER_SRST 0
    parameter \CLK_ENABLE 1
    parameter \CLK_POLARITY 1
    connect \ADDR \rd_b_sync__addr [4:0]
    connect \DATA \g_data
    connect \ARST 1'0
    connect \SRST 1'0
    connect \EN 1'1
    connect \CLK \clk [0]
  end

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:400"
  process $37
    assign \wr__en [0] 1'0
    switch { \r1_valid [0] \flushing [0] }
      case 2'-1
        assign \wr__en [0] 1'1
      case 2'1-
        assign \wr__en [0] 1'1
      case
        assign \wr__en [0] 1'0
    end
  end

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:401"
  process $38
    assign \wr__addr [4:0] 5'00000
    switch { \r1_valid [0] \flushing [0] }
      case 2'-1
        assign \wr__addr [4:0] \fcnt [4:0]
      case 2'1-
        assign \wr__addr [4:0] \r1_rail [4:0]
      case
    end
  end

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:402"
  process $39
    assign \wr__data [31:0] 32'00000000000000000000000000000000
    switch { \r1_valid [0] \flushing [0] }
      case 2'-1
        assign \wr__data [31:0] 32'00000000000000000000000000000000
      case 2'1-
        assign \wr__data [31:0] $5 [31:0]
      case
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:140"
  process $40
    assign $12 [0] \flushing [0]
    switch { \flushing [0] \flush [0] }
      case 2'-1
        assign $12 [0] 1'1
      case 2'1-
        switch $7 [0]
          case 1'1
            assign $12 [0] 1'0
        end
    end
    switch \rst [0]
      case 1'1
        assign $12 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:140"
  cell $dff $41
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $12 [0]
    connect \CLK \clk [0]
    connect \Q \flushing
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:139"
  process $42
    assign $13 [5:0] \fcnt [5:0]
    switch { \flushing [0] \flush [0] }
      case 2'-1
        assign $13 [5:0] 6'000000
      case 2'1-
        assign $13 [5:0] $6 [5:0]
    end
    switch \rst [0]
      case 1'1
        assign $13 [5:0] 6'000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:139"
  cell $dff $43
    parameter \WIDTH 6
    parameter \CLK_POLARITY 1
    connect \D $13 [5:0]
    connect \CLK \clk [0]
    connect \Q \fcnt
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:151"
  process $44
    assign $14 [4:0] \rd_sync__addr [4:0]
    switch \rst [0]
      case 1'1
        assign $14 [4:0] 5'00000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:151"
  cell $dff $45
    parameter \WIDTH 5
    parameter \CLK_POLARITY 1
    connect \D $14 [4:0]
    connect \CLK \clk [0]
    connect \Q \r1_rail
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:152"
  process $46
    assign $15 [0] \sign [0]
    switch \rst [0]
      case 1'1
        assign $15 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:152"
  cell $dff $47
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $15 [0]
    connect \CLK \clk [0]
    connect \Q \r1_sign
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:153"
  process $48
    assign $16 [15:0] \x [15:0]
    switch \rst [0]
      case 1'1
        assign $16 [15:0] 16'0000000000000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:153"
  cell $dff $49
    parameter \WIDTH 16
    parameter \CLK_POLARITY 1
    connect \D $16 [15:0]
    connect \CLK \clk [0]
    connect \Q \r1_x
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:154"
  process $50
    assign $17 [0] $11 [0]
    switch \rst [0]
      case 1'1
        assign $17 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:154"
  cell $dff $51
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $17 [0]
    connect \CLK \clk [0]
    connect \Q \r1_valid
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:167"
  process $52
    assign $18 [0] \r2_written_valid [0]
    switch { \r1_valid [0] \flushing [0] }
      case 2'-1
        assign $18 [0] 1'0
      case 2'1-
        assign $18 [0] 1'1
      case
        assign $18 [0] 1'0
    end
    switch \rst [0]
      case 1'1
        assign $18 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:167"
  cell $dff $53
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $18 [0]
    connect \CLK \clk [0]
    connect \Q \r2_written_valid
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:165"
  process $54
    assign $19 [4:0] \r2_written_rail [4:0]
    switch { \r1_valid [0] \flushing [0] }
      case 2'-1
      case 2'1-
        assign $19 [4:0] \r1_rail [4:0]
      case
    end
    switch \rst [0]
      case 1'1
        assign $19 [4:0] 5'00000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:165"
  cell $dff $55
    parameter \WIDTH 5
    parameter \CLK_POLARITY 1
    connect \D $19 [4:0]
    connect \CLK \clk [0]
    connect \Q \r2_written_rail
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:166"
  process $56
    assign $20 [31:0] \r2_written_data [31:0]
    switch { \r1_valid [0] \flushing [0] }
      case 2'-1
      case 2'1-
        assign $20 [31:0] $5 [31:0]
      case
    end
    switch \rst [0]
      case 1'1
        assign $20 [31:0] 32'00000000000000000000000000000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:166"
  cell $dff $57
    parameter \WIDTH 32
    parameter \CLK_POLARITY 1
    connect \D $20 [31:0]
    connect \CLK \clk [0]
    connect \Q \r2_written_data
  end

connect \g_addr \rd_b_sync__addr [4:0]
connect \rd_b_sync__data \g_data [31:0]
connect \flushing_sig \flushing [0]
connect \rail \rd_sync__addr [4:0]
connect \delta { $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16:0] }
connect \new_val $5 [31:0]

end

attribute \generator "Amaranth"
attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:124"
module \railnet_top.grid.tile_0.lane2

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:126"
  memory width 32 size 32 \mem

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:118"
  wire width 5 \g_addr

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:241"
  wire width 32 signed \rd_b_sync__data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:140"
  attribute \init 1'0
  wire width 1 \flushing_sig

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:113"
  wire width 5 \rail

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:171"
  wire width 32 signed \effective_old

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:167"
  attribute \init 1'0
  wire width 1 \r2_written_valid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:165"
  attribute \init 5'00000
  wire width 5 \r2_written_rail

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:151"
  attribute \init 5'00000
  wire width 5 \r1_rail

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:241"
  wire width 32 signed \rd_sync__data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:166"
  attribute \init 32'00000000000000000000000000000000
  wire width 32 signed \r2_written_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:174"
  wire width 32 signed \delta

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:152"
  attribute \init 1'0
  wire width 1 \r1_sign

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:153"
  attribute \init 16'0000000000000000
  wire width 16 signed \r1_x

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:176"
  wire width 32 signed \new_val

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:154"
  attribute \init 1'0
  wire width 1 \r1_valid

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:400"
  wire width 1 \wr__en

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:401"
  wire width 5 \wr__addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:139"
  attribute \init 6'000000
  wire width 6 \fcnt

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:402"
  wire width 32 signed \wr__data

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\hdl\\_ir.py:283"
  wire width 1 input 0  \clk

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\hdl\\_ir.py:283"
  wire width 1 input 1  \rst

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:115"
  wire width 1 input 2  \valid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:113"
  wire width 5 input 3  \rd_sync__addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:114"
  wire width 1 input 4  \sign

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:241"
  wire width 32 output 5  signed \g_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:116"
  wire width 1 input 6  \flush

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:112"
  wire width 16 input 7  signed \x

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:140"
  attribute \init 1'0
  wire width 1 output 8  \flushing

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:118"
  wire width 5 input 9  \rd_b_sync__addr

  wire width 1 $1

  wire width 1 $2

  wire width 17 $3

  wire width 17 $4

  wire width 33 $5

  wire width 7 $6

  wire width 1 $7

  wire width 1 $8

  wire width 1 $9

  wire width 1 $10

  wire width 1 $11

  wire width 1 $12

  wire width 6 $13

  wire width 5 $14

  wire width 1 $15

  wire width 16 $16

  wire width 1 $17

  wire width 1 $18

  wire width 5 $19

  wire width 32 $20

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:170"
  cell $eq $21
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 5
    parameter \B_WIDTH 5
    parameter \Y_WIDTH 1
    connect \A \r2_written_rail [4:0]
    connect \B \r1_rail [4:0]
    connect \Y $1
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:170"
  cell $and $22
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \r2_written_valid [0]
    connect \B $1 [0]
    connect \Y $2
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:172"
  cell $mux $23
    parameter \WIDTH 32
    connect \S $2 [0]
    connect \A \rd_sync__data [31:0]
    connect \B \r2_written_data [31:0]
    connect \Y \effective_old
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:175"
  cell $neg $24
    parameter \A_SIGNED 1
    parameter \A_WIDTH 16
    parameter \Y_WIDTH 17
    connect \A \r1_x [15:0]
    connect \Y $3
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:175"
  cell $mux $25
    parameter \WIDTH 17
    connect \S \r1_sign [0]
    connect \A { \r1_x [15] \r1_x [15:0] }
    connect \B $3 [16:0]
    connect \Y $4
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:177"
  cell $add $26
    parameter \A_SIGNED 1
    parameter \B_SIGNED 1
    parameter \A_WIDTH 32
    parameter \B_WIDTH 17
    parameter \Y_WIDTH 33
    connect \A \effective_old [31:0]
    connect \B $4 [16:0]
    connect \Y $5
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:146"
  cell $add $27
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 6
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 7
    connect \A \fcnt [5:0]
    connect \B 1'1
    connect \Y $6
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:147"
  cell $eq $28
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 6
    parameter \B_WIDTH 5
    parameter \Y_WIDTH 1
    connect \A \fcnt [5:0]
    connect \B 5'11111
    connect \Y $7
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:161"
  cell $not $29
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \flushing [0]
    connect \Y $8
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:161"
  cell $and $30
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \valid [0]
    connect \B $8 [0]
    connect \Y $9
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:161"
  cell $not $31
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \flush [0]
    connect \Y $10
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:161"
  cell $and $32
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A $9 [0]
    connect \B $10 [0]
    connect \Y $11
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:126"
  cell $meminit_v2 $33
    parameter \MEMID "\\mem"
    parameter \ABITS 0
    parameter \WIDTH 32
    parameter \WORDS 32
    parameter \PRIORITY 0
    connect \ADDR {  }
    connect \DATA 1024'0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
    connect \EN 32'11111111111111111111111111111111
  end

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:402"
  cell $memwr_v2 $34
    parameter \MEMID "\\mem"
    parameter \ABITS 5
    parameter \WIDTH 32
    parameter \CLK_ENABLE 1
    parameter \CLK_POLARITY 1
    parameter \PORTID 0
    parameter \PRIORITY_MASK 0
    connect \ADDR \wr__addr [4:0]
    connect \DATA \wr__data [31:0]
    connect \EN { \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] \wr__en [0] }
    connect \CLK \clk [0]
  end

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:241"
  cell $memrd_v2 $35
    parameter \MEMID "\\mem"
    parameter \ABITS 5
    parameter \WIDTH 32
    parameter \TRANSPARENCY_MASK 1'0
    parameter \COLLISION_X_MASK 1'0
    parameter \ARST_VALUE 32'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    parameter \SRST_VALUE 32'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    parameter \INIT_VALUE 32'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    parameter \CE_OVER_SRST 0
    parameter \CLK_ENABLE 1
    parameter \CLK_POLARITY 1
    connect \ADDR \rd_sync__addr [4:0]
    connect \DATA \rd_sync__data
    connect \ARST 1'0
    connect \SRST 1'0
    connect \EN 1'1
    connect \CLK \clk [0]
  end

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:241"
  cell $memrd_v2 $36
    parameter \MEMID "\\mem"
    parameter \ABITS 5
    parameter \WIDTH 32
    parameter \TRANSPARENCY_MASK 1'0
    parameter \COLLISION_X_MASK 1'0
    parameter \ARST_VALUE 32'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    parameter \SRST_VALUE 32'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    parameter \INIT_VALUE 32'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    parameter \CE_OVER_SRST 0
    parameter \CLK_ENABLE 1
    parameter \CLK_POLARITY 1
    connect \ADDR \rd_b_sync__addr [4:0]
    connect \DATA \g_data
    connect \ARST 1'0
    connect \SRST 1'0
    connect \EN 1'1
    connect \CLK \clk [0]
  end

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:400"
  process $37
    assign \wr__en [0] 1'0
    switch { \r1_valid [0] \flushing [0] }
      case 2'-1
        assign \wr__en [0] 1'1
      case 2'1-
        assign \wr__en [0] 1'1
      case
        assign \wr__en [0] 1'0
    end
  end

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:401"
  process $38
    assign \wr__addr [4:0] 5'00000
    switch { \r1_valid [0] \flushing [0] }
      case 2'-1
        assign \wr__addr [4:0] \fcnt [4:0]
      case 2'1-
        assign \wr__addr [4:0] \r1_rail [4:0]
      case
    end
  end

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:402"
  process $39
    assign \wr__data [31:0] 32'00000000000000000000000000000000
    switch { \r1_valid [0] \flushing [0] }
      case 2'-1
        assign \wr__data [31:0] 32'00000000000000000000000000000000
      case 2'1-
        assign \wr__data [31:0] $5 [31:0]
      case
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:140"
  process $40
    assign $12 [0] \flushing [0]
    switch { \flushing [0] \flush [0] }
      case 2'-1
        assign $12 [0] 1'1
      case 2'1-
        switch $7 [0]
          case 1'1
            assign $12 [0] 1'0
        end
    end
    switch \rst [0]
      case 1'1
        assign $12 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:140"
  cell $dff $41
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $12 [0]
    connect \CLK \clk [0]
    connect \Q \flushing
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:139"
  process $42
    assign $13 [5:0] \fcnt [5:0]
    switch { \flushing [0] \flush [0] }
      case 2'-1
        assign $13 [5:0] 6'000000
      case 2'1-
        assign $13 [5:0] $6 [5:0]
    end
    switch \rst [0]
      case 1'1
        assign $13 [5:0] 6'000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:139"
  cell $dff $43
    parameter \WIDTH 6
    parameter \CLK_POLARITY 1
    connect \D $13 [5:0]
    connect \CLK \clk [0]
    connect \Q \fcnt
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:151"
  process $44
    assign $14 [4:0] \rd_sync__addr [4:0]
    switch \rst [0]
      case 1'1
        assign $14 [4:0] 5'00000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:151"
  cell $dff $45
    parameter \WIDTH 5
    parameter \CLK_POLARITY 1
    connect \D $14 [4:0]
    connect \CLK \clk [0]
    connect \Q \r1_rail
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:152"
  process $46
    assign $15 [0] \sign [0]
    switch \rst [0]
      case 1'1
        assign $15 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:152"
  cell $dff $47
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $15 [0]
    connect \CLK \clk [0]
    connect \Q \r1_sign
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:153"
  process $48
    assign $16 [15:0] \x [15:0]
    switch \rst [0]
      case 1'1
        assign $16 [15:0] 16'0000000000000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:153"
  cell $dff $49
    parameter \WIDTH 16
    parameter \CLK_POLARITY 1
    connect \D $16 [15:0]
    connect \CLK \clk [0]
    connect \Q \r1_x
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:154"
  process $50
    assign $17 [0] $11 [0]
    switch \rst [0]
      case 1'1
        assign $17 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:154"
  cell $dff $51
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $17 [0]
    connect \CLK \clk [0]
    connect \Q \r1_valid
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:167"
  process $52
    assign $18 [0] \r2_written_valid [0]
    switch { \r1_valid [0] \flushing [0] }
      case 2'-1
        assign $18 [0] 1'0
      case 2'1-
        assign $18 [0] 1'1
      case
        assign $18 [0] 1'0
    end
    switch \rst [0]
      case 1'1
        assign $18 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:167"
  cell $dff $53
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $18 [0]
    connect \CLK \clk [0]
    connect \Q \r2_written_valid
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:165"
  process $54
    assign $19 [4:0] \r2_written_rail [4:0]
    switch { \r1_valid [0] \flushing [0] }
      case 2'-1
      case 2'1-
        assign $19 [4:0] \r1_rail [4:0]
      case
    end
    switch \rst [0]
      case 1'1
        assign $19 [4:0] 5'00000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:165"
  cell $dff $55
    parameter \WIDTH 5
    parameter \CLK_POLARITY 1
    connect \D $19 [4:0]
    connect \CLK \clk [0]
    connect \Q \r2_written_rail
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:166"
  process $56
    assign $20 [31:0] \r2_written_data [31:0]
    switch { \r1_valid [0] \flushing [0] }
      case 2'-1
      case 2'1-
        assign $20 [31:0] $5 [31:0]
      case
    end
    switch \rst [0]
      case 1'1
        assign $20 [31:0] 32'00000000000000000000000000000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:166"
  cell $dff $57
    parameter \WIDTH 32
    parameter \CLK_POLARITY 1
    connect \D $20 [31:0]
    connect \CLK \clk [0]
    connect \Q \r2_written_data
  end

connect \g_addr \rd_b_sync__addr [4:0]
connect \rd_b_sync__data \g_data [31:0]
connect \flushing_sig \flushing [0]
connect \rail \rd_sync__addr [4:0]
connect \delta { $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16] $4 [16:0] }
connect \new_val $5 [31:0]

end

attribute \generator "Amaranth"
attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:239"
module \railnet_top.grid.tile_0.stg_b

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:242"
  memory width 8 size 64 \rail_mem

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:229"
  wire width 1 \rail_prog_en

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:401"
  wire width 6 \r_wr__addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:231"
  wire width 8 signed \rail_prog_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:268"
  attribute \init 48'000000000000000000000000000000000000000000000000
  wire width 48 signed \accum

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:259"
  attribute \init 5'00000
  wire width 5 \issue_idx

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:240"
  wire width 6 \r_rd__addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:260"
  attribute \init 1'0
  wire width 1 \issuing

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:261"
  attribute \init 1'0
  wire width 1 \p1_valid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:263"
  attribute \init 1'0
  wire width 1 \p2_valid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:224"
  attribute \init 1'0
  wire width 1 \done

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:234"
  wire width 32 signed \y_out

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:291"
  wire width 34 signed \g_sum

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:294"
  wire width 42 signed \product_comb

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:241"
  wire width 8 signed \r_rd__data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:264"
  attribute \init 1'0
  wire width 1 \p2_last

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:262"
  attribute \init 1'0
  wire width 1 \p1_last

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:267"
  attribute \init 42'000000000000000000000000000000000000000000
  wire width 42 signed \product_reg

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\hdl\\_ir.py:283"
  wire width 1 input 0  \clk

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\hdl\\_ir.py:283"
  wire width 1 input 1  \rst

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:230"
  wire width 5 input 2  \rail_prog_addr

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:231"
  wire width 8 input 3  signed \r_wr__data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:233"
  wire width 1 input 4  \prog_bank

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:229"
  wire width 1 input 5  \r_wr__en

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:226"
  wire width 32 input 6  signed \g0_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:227"
  wire width 32 input 7  signed \g1_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:228"
  wire width 32 input 8  signed \g2_data

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:223"
  wire width 1 output 9  \busy

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:222"
  wire width 1 input 10  \start

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:232"
  wire width 1 input 11  \active_bank

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:234"
  wire width 32 output 12  signed \saturated_y

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:224"
  attribute \init 1'0
  wire width 1 output 13  \done_sig

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:259"
  attribute \init 5'00000
  wire width 5 output 14  \g_addr

  wire width 1 $1

  wire width 1 $2

  wire width 1 $3

  wire width 1 $4

  wire width 33 $5

  wire width 1 $6

  wire width 1 $7

  wire width 6 $8

  wire width 1 $9

  wire width 6 $10

  wire width 49 $11

  wire width 1 $12

  wire width 48 $13

  wire width 1 $14

  wire width 1 $15

  wire width 1 $16

  wire width 1 $17

  wire width 5 $18

  wire width 1 $19

  wire width 42 $20

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:273"
  cell $gt $21
    parameter \A_SIGNED 1
    parameter \B_SIGNED 1
    parameter \A_WIDTH 48
    parameter \B_WIDTH 32
    parameter \Y_WIDTH 1
    connect \A \accum [47:0]
    connect \B 32'01111111111111111111111111111111
    connect \Y $1
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:275"
  cell $lt $22
    parameter \A_SIGNED 1
    parameter \B_SIGNED 1
    parameter \A_WIDTH 48
    parameter \B_WIDTH 32
    parameter \Y_WIDTH 1
    connect \A \accum [47:0]
    connect \B 32'10000000000000000000000000000000
    connect \Y $2
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:283"
  cell $or $23
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \issuing [0]
    connect \B \p1_valid [0]
    connect \Y $3
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:283"
  cell $or $24
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A $3 [0]
    connect \B \p2_valid [0]
    connect \Y $4
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:283"
  cell $or $25
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A $4 [0]
    connect \B \done_sig [0]
    connect \Y \busy
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:292"
  cell $add $26
    parameter \A_SIGNED 1
    parameter \B_SIGNED 1
    parameter \A_WIDTH 32
    parameter \B_WIDTH 32
    parameter \Y_WIDTH 33
    connect \A \g0_data [31:0]
    connect \B \g1_data [31:0]
    connect \Y $5
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:292"
  cell $add $27
    parameter \A_SIGNED 1
    parameter \B_SIGNED 1
    parameter \A_WIDTH 33
    parameter \B_WIDTH 32
    parameter \Y_WIDTH 34
    connect \A $5 [32:0]
    connect \B \g2_data [31:0]
    connect \Y \g_sum
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:295"
  cell $mul $28
    parameter \A_SIGNED 1
    parameter \B_SIGNED 1
    parameter \A_WIDTH 34
    parameter \B_WIDTH 8
    parameter \Y_WIDTH 42
    connect \A \g_sum [33:0]
    connect \B \r_rd__data [7:0]
    connect \Y \product_comb
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:298"
  cell $not $29
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \busy [0]
    connect \Y $6
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:298"
  cell $and $30
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \start [0]
    connect \B $6 [0]
    connect \Y $7
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:318"
  cell $add $31
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 5
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 6
    connect \A \g_addr [4:0]
    connect \B 1'1
    connect \Y $8
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:318"
  cell $eq $32
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 6
    parameter \B_WIDTH 6
    parameter \Y_WIDTH 1
    connect \A $8 [5:0]
    connect \B 6'100000
    connect \Y $9
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:327"
  cell $add $33
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 5
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 6
    connect \A \g_addr [4:0]
    connect \B 1'1
    connect \Y $10
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:352"
  cell $add $34
    parameter \A_SIGNED 1
    parameter \B_SIGNED 1
    parameter \A_WIDTH 48
    parameter \B_WIDTH 42
    parameter \Y_WIDTH 49
    connect \A \accum [47:0]
    connect \B \product_reg [41:0]
    connect \Y $11
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:242"
  cell $meminit_v2 $35
    parameter \MEMID "\\rail_mem"
    parameter \ABITS 0
    parameter \WIDTH 8
    parameter \WORDS 64
    parameter \PRIORITY 0
    connect \ADDR {  }
    connect \DATA 512'00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
    connect \EN 8'11111111
  end

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:402"
  cell $memwr_v2 $36
    parameter \MEMID "\\rail_mem"
    parameter \ABITS 6
    parameter \WIDTH 8
    parameter \CLK_ENABLE 1
    parameter \CLK_POLARITY 1
    parameter \PORTID 0
    parameter \PRIORITY_MASK 0
    connect \ADDR { \prog_bank [0] \rail_prog_addr [4:0] }
    connect \DATA \r_wr__data [7:0]
    connect \EN { \r_wr__en [0] \r_wr__en [0] \r_wr__en [0] \r_wr__en [0] \r_wr__en [0] \r_wr__en [0] \r_wr__en [0] \r_wr__en [0] }
    connect \CLK \clk [0]
  end

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\lib\\memory.py:241"
  cell $memrd_v2 $37
    parameter \MEMID "\\rail_mem"
    parameter \ABITS 6
    parameter \WIDTH 8
    parameter \TRANSPARENCY_MASK 1'0
    parameter \COLLISION_X_MASK 1'0
    parameter \ARST_VALUE 8'xxxxxxxx
    parameter \SRST_VALUE 8'xxxxxxxx
    parameter \INIT_VALUE 8'xxxxxxxx
    parameter \CE_OVER_SRST 0
    parameter \CLK_ENABLE 1
    parameter \CLK_POLARITY 1
    connect \ADDR { \active_bank [0] \g_addr [4:0] }
    connect \DATA \r_rd__data
    connect \ARST 1'0
    connect \SRST 1'0
    connect \EN 1'1
    connect \CLK \clk [0]
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:272"
  process $38
    assign \saturated_y [31:0] 32'00000000000000000000000000000000
    switch { $2 [0] $1 [0] }
      case 2'-1
        assign \saturated_y [31:0] 32'01111111111111111111111111111111
      case 2'1-
        assign \saturated_y [31:0] 32'10000000000000000000000000000000
      case
        assign \saturated_y [31:0] \accum [31:0]
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:269"
  process $39
    assign $12 [0] 1'0
    switch \p2_valid [0]
      case 1'1
        switch \p2_last [0]
          case 1'1
            assign $12 [0] 1'1
        end
    end
    switch \rst [0]
      case 1'1
        assign $12 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:269"
  cell $dff $40
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $12 [0]
    connect \CLK \clk [0]
    connect \Q \done_sig
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:268"
  process $41
    assign $13 [47:0] \accum [47:0]
    switch { \issuing [0] $7 [0] }
      case 2'-1
        assign $13 [47:0] 48'000000000000000000000000000000000000000000000000
      case 2'1-
      case
    end
    switch \p2_valid [0]
      case 1'1
        assign $13 [47:0] $11 [47:0]
    end
    switch \rst [0]
      case 1'1
        assign $13 [47:0] 48'000000000000000000000000000000000000000000000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:268"
  cell $dff $42
    parameter \WIDTH 48
    parameter \CLK_POLARITY 1
    connect \D $13 [47:0]
    connect \CLK \clk [0]
    connect \Q \accum
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:263"
  process $43
    assign $14 [0] \p2_valid [0]
    switch { \issuing [0] $7 [0] }
      case 2'-1
        assign $14 [0] 1'0
      case 2'1-
      case
    end
    switch \p1_valid [0]
      case 1'1
        assign $14 [0] 1'1
      case
        assign $14 [0] 1'0
    end
    switch \rst [0]
      case 1'1
        assign $14 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:263"
  cell $dff $44
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $14 [0]
    connect \CLK \clk [0]
    connect \Q \p2_valid
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:264"
  process $45
    assign $15 [0] \p2_last [0]
    switch { \issuing [0] $7 [0] }
      case 2'-1
        assign $15 [0] 1'0
      case 2'1-
      case
    end
    switch \p1_valid [0]
      case 1'1
        assign $15 [0] \p1_last [0]
      case
        assign $15 [0] 1'0
    end
    switch \rst [0]
      case 1'1
        assign $15 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:264"
  cell $dff $46
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $15 [0]
    connect \CLK \clk [0]
    connect \Q \p2_last
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:261"
  process $47
    assign $16 [0] \p1_valid [0]
    switch { \issuing [0] $7 [0] }
      case 2'-1
        assign $16 [0] 1'1
      case 2'1-
        switch $9 [0]
          case 1'1
            assign $16 [0] 1'1
          case
            assign $16 [0] 1'1
        end
      case
        assign $16 [0] 1'0
    end
    switch \rst [0]
      case 1'1
        assign $16 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:261"
  cell $dff $48
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $16 [0]
    connect \CLK \clk [0]
    connect \Q \p1_valid
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:260"
  process $49
    assign $17 [0] \issuing [0]
    switch { \issuing [0] $7 [0] }
      case 2'-1
        assign $17 [0] 1'1
      case 2'1-
        switch $9 [0]
          case 1'1
            assign $17 [0] 1'0
          case
        end
      case
    end
    switch \rst [0]
      case 1'1
        assign $17 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:260"
  cell $dff $50
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $17 [0]
    connect \CLK \clk [0]
    connect \Q \issuing
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:259"
  process $51
    assign $18 [4:0] \g_addr [4:0]
    switch { \issuing [0] $7 [0] }
      case 2'-1
        assign $18 [4:0] 5'00001
      case 2'1-
        switch $9 [0]
          case 1'1
            assign $18 [4:0] 5'00000
          case
            assign $18 [4:0] $10 [4:0]
        end
      case
    end
    switch \rst [0]
      case 1'1
        assign $18 [4:0] 5'00000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:259"
  cell $dff $52
    parameter \WIDTH 5
    parameter \CLK_POLARITY 1
    connect \D $18 [4:0]
    connect \CLK \clk [0]
    connect \Q \g_addr
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:262"
  process $53
    assign $19 [0] \p1_last [0]
    switch { \issuing [0] $7 [0] }
      case 2'-1
        assign $19 [0] 1'0
      case 2'1-
        switch $9 [0]
          case 1'1
            assign $19 [0] 1'1
          case
            assign $19 [0] 1'0
        end
      case
        assign $19 [0] 1'0
    end
    switch \rst [0]
      case 1'1
        assign $19 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:262"
  cell $dff $54
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $19 [0]
    connect \CLK \clk [0]
    connect \Q \p1_last
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:267"
  process $55
    assign $20 [41:0] \product_reg [41:0]
    switch \p1_valid [0]
      case 1'1
        assign $20 [41:0] \product_comb [41:0]
      case
    end
    switch \rst [0]
      case 1'1
        assign $20 [41:0] 42'000000000000000000000000000000000000000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\int8_tile.py:267"
  cell $dff $56
    parameter \WIDTH 42
    parameter \CLK_POLARITY 1
    connect \D $20 [41:0]
    connect \CLK \clk [0]
    connect \Q \product_reg
  end

connect \rail_prog_en \r_wr__en [0]
connect \r_wr__addr { \prog_bank [0] \rail_prog_addr [4:0] }
connect \rail_prog_data \r_wr__data [7:0]
connect \issue_idx \g_addr [4:0]
connect \r_rd__addr { \active_bank [0] \g_addr [4:0] }
connect \done \done_sig [0]
connect \y_out \saturated_y [31:0]

end

attribute \generator "Amaranth"
attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:42"
module \railnet_top.broadcaster

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:47"
  attribute \init 1'0
  wire width 1 \pipe_flush

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:48"
  attribute \init 1'0
  wire width 1 \pipe_start_red

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:34"
  attribute \init 16'0000000000000000
  wire width 16 signed \out_x_0

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:35"
  attribute \init 1'0
  wire width 1 \out_valid_0

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:36"
  attribute \init 1'0
  wire width 1 \out_flush_0

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:37"
  attribute \init 1'0
  wire width 1 \out_start_reduction_0

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\hdl\\_ir.py:283"
  wire width 1 input 0  \clk

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\hdl\\_ir.py:283"
  wire width 1 input 1  \rst

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:29"
  wire width 1 input 2  \in_valid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:30"
  wire width 1 input 3  \in_flush

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:31"
  wire width 1 input 4  \in_start_reduction

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:28"
  wire width 16 input 5  signed \in_x

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:34"
  attribute \init 16'0000000000000000
  wire width 16 output 6  signed \pipe_x

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:35"
  attribute \init 1'0
  wire width 1 output 7  \pipe_valid

  wire width 16 $1

  wire width 1 $2

  wire width 1 $3

  wire width 1 $4

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:45"
  process $5
    assign $1 [15:0] \in_x [15:0]
    switch \rst [0]
      case 1'1
        assign $1 [15:0] 16'0000000000000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:45"
  cell $dff $6
    parameter \WIDTH 16
    parameter \CLK_POLARITY 1
    connect \D $1 [15:0]
    connect \CLK \clk [0]
    connect \Q \pipe_x
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:46"
  process $7
    assign $2 [0] \in_valid [0]
    switch \rst [0]
      case 1'1
        assign $2 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:46"
  cell $dff $8
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $2 [0]
    connect \CLK \clk [0]
    connect \Q \pipe_valid
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:47"
  process $9
    assign $3 [0] \in_flush [0]
    switch \rst [0]
      case 1'1
        assign $3 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:47"
  cell $dff $10
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $3 [0]
    connect \CLK \clk [0]
    connect \Q \pipe_flush
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:48"
  process $11
    assign $4 [0] \in_start_reduction [0]
    switch \rst [0]
      case 1'1
        assign $4 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:48"
  cell $dff $12
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $4 [0]
    connect \CLK \clk [0]
    connect \Q \pipe_start_red
  end

connect \out_x_0 \pipe_x [15:0]
connect \out_valid_0 \pipe_valid [0]
connect \out_flush_0 \pipe_flush [0]
connect \out_start_reduction_0 \pipe_start_red [0]

end

attribute \generator "Amaranth"
attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:104"
module \railnet_top.gather

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:90"
  attribute \init 1'0
  wire width 1 \busy

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:107"
  attribute \init 1'0
  wire width 1 \gathering

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:108"
  attribute \init 1'0
  wire width 1 \tvalid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:109"
  attribute \init 1'0
  wire width 1 \tlast

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:110"
  attribute \init 32'00000000000000000000000000000000
  wire width 32 signed \tdata

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:111"
  attribute \init 1'0
  wire width 1 \done_pulse

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:124"
  wire width 0 \last_active_idx

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:106"
  attribute \init 1'0
  wire width 1 \idx

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:130"
  wire width 32 signed \current_y

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:94"
  wire width 1 input 0  \m_axis_tready

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\hdl\\_ir.py:283"
  wire width 1 input 1  \clk

  attribute \src "C:\\Users\\HighTech\\AppData\\Local\\Python\\pythoncore-3.14-64\\Lib\\site-packages\\amaranth\\hdl\\_ir.py:283"
  wire width 1 input 2  \rst

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:89"
  wire width 1 input 3  \start_gather

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:88"
  wire width 1 input 4  \tile_mask

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:99"
  wire width 32 input 5  signed \tile_y_0

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:111"
  attribute \init 1'0
  wire width 1 output 6  \all_gathered

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:108"
  attribute \init 1'0
  wire width 1 output 7  \m_axis_tvalid

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:109"
  attribute \init 1'0
  wire width 1 output 8  \m_axis_tlast

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:110"
  attribute \init 32'00000000000000000000000000000000
  wire width 32 output 9  signed \m_axis_tdata

  wire width 1 $1

  wire width 1 $2

  wire width 1 $3

  wire width 1 $4

  wire width 1 $5

  wire width 1 $6

  wire width 1 $7

  wire width 1 $8

  wire width 2 $9

  wire width 2 $10

  wire width 1 $11

  wire width 1 $12

  wire width 1 $13

  wire width 1 $14

  wire width 1 $15

  wire width 32 $16

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:132"
  cell $eq $17
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 0
    parameter \Y_WIDTH 1
    connect \A \idx [0]
    connect \B {  }
    connect \Y $1
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:135"
  cell $not $18
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \busy [0]
    connect \Y $2
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:135"
  cell $and $19
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \start_gather [0]
    connect \B $2 [0]
    connect \Y $3
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:145"
  cell $not $20
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \m_axis_tvalid [0]
    connect \Y $4
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:145"
  cell $or $21
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A $4 [0]
    connect \B \m_axis_tready [0]
    connect \Y $5
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:146"
  cell $lt $22
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \idx [0]
    connect \B 1'1
    connect \Y $6
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:148"
  cell $shift $23
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \tile_mask [0]
    connect \B \idx [0]
    connect \Y $7
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:153"
  cell $eq $24
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 0
    parameter \Y_WIDTH 1
    connect \A \idx [0]
    connect \B {  }
    connect \Y $8
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:154"
  cell $add $25
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 2
    connect \A \idx [0]
    connect \B 1'1
    connect \Y $9
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:161"
  cell $add $26
    parameter \A_SIGNED 0
    parameter \B_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 2
    connect \A \idx [0]
    connect \B 1'1
    connect \Y $10
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:130"
  process $27
    assign \current_y [31:0] 32'00000000000000000000000000000000
    switch $1 [0]
      case 1'1
        assign \current_y [31:0] \tile_y_0 [31:0]
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:111"
  process $28
    assign $11 [0] 1'0
    switch { \busy [0] $3 [0] }
      case 2'-1
      case 2'1-
        switch $5 [0]
          case 1'1
            switch $6 [0]
              case 1'1
              case
                assign $11 [0] 1'1
            end
        end
    end
    switch \rst [0]
      case 1'1
        assign $11 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:111"
  cell $dff $29
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $11 [0]
    connect \CLK \clk [0]
    connect \Q \all_gathered
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:107"
  process $30
    assign $12 [0] \busy [0]
    switch { \busy [0] $3 [0] }
      case 2'-1
        assign $12 [0] 1'1
      case 2'1-
        switch $5 [0]
          case 1'1
            switch $6 [0]
              case 1'1
              case
                assign $12 [0] 1'0
            end
        end
    end
    switch \rst [0]
      case 1'1
        assign $12 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:107"
  cell $dff $31
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $12 [0]
    connect \CLK \clk [0]
    connect \Q \busy
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:106"
  process $32
    assign $13 [0] \idx [0]
    switch { \busy [0] $3 [0] }
      case 2'-1
        assign $13 [0] 1'0
      case 2'1-
        switch $5 [0]
          case 1'1
            switch $6 [0]
              case 1'1
                switch $7 [0]
                  case 1'1
                    assign $13 [0] $9 [0]
                  case
                    assign $13 [0] $10 [0]
                end
              case
            end
        end
    end
    switch \rst [0]
      case 1'1
        assign $13 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:106"
  cell $dff $33
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $13 [0]
    connect \CLK \clk [0]
    connect \Q \idx
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:108"
  process $34
    assign $14 [0] \m_axis_tvalid [0]
    switch { \busy [0] $3 [0] }
      case 2'-1
        assign $14 [0] 1'0
      case 2'1-
        switch $5 [0]
          case 1'1
            switch $6 [0]
              case 1'1
                switch $7 [0]
                  case 1'1
                    assign $14 [0] 1'1
                  case
                    assign $14 [0] 1'0
                end
              case
                assign $14 [0] 1'0
            end
        end
    end
    switch \rst [0]
      case 1'1
        assign $14 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:108"
  cell $dff $35
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $14 [0]
    connect \CLK \clk [0]
    connect \Q \m_axis_tvalid
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:109"
  process $36
    assign $15 [0] \m_axis_tlast [0]
    switch { \busy [0] $3 [0] }
      case 2'-1
        assign $15 [0] 1'0
      case 2'1-
        switch $5 [0]
          case 1'1
            switch $6 [0]
              case 1'1
                switch $7 [0]
                  case 1'1
                    assign $15 [0] $8 [0]
                  case
                    assign $15 [0] 1'0
                end
              case
                assign $15 [0] 1'0
            end
        end
    end
    switch \rst [0]
      case 1'1
        assign $15 [0] 1'0
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:109"
  cell $dff $37
    parameter \WIDTH 1
    parameter \CLK_POLARITY 1
    connect \D $15 [0]
    connect \CLK \clk [0]
    connect \Q \m_axis_tlast
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:110"
  process $38
    assign $16 [31:0] \m_axis_tdata [31:0]
    switch { \busy [0] $3 [0] }
      case 2'-1
      case 2'1-
        switch $5 [0]
          case 1'1
            switch $6 [0]
              case 1'1
                switch $7 [0]
                  case 1'1
                    assign $16 [31:0] \current_y [31:0]
                  case
                end
              case
            end
        end
    end
    switch \rst [0]
      case 1'1
        assign $16 [31:0] 32'00000000000000000000000000000000
    end
  end

  attribute \src "F:\\Projects\\2026\\Ongoing\\RailNet\\hardware\\rtl\\noc.py:110"
  cell $dff $39
    parameter \WIDTH 32
    parameter \CLK_POLARITY 1
    connect \D $16 [31:0]
    connect \CLK \clk [0]
    connect \Q \m_axis_tdata
  end

connect \gathering \busy [0]
connect \tvalid \m_axis_tvalid [0]
connect \tlast \m_axis_tlast [0]
connect \tdata \m_axis_tdata [31:0]
connect \done_pulse \all_gathered [0]
connect \last_active_idx {  }

end

