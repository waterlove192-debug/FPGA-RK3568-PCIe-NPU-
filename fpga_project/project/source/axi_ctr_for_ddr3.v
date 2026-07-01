/*
*
*  Single channel DDR frame buffer controller
*  AXI write path + AXI read path
*
*/
module axi_ctr_for_ddr3(
    input  wire                 i_axi_clk         ,
    input  wire                 i_axi_reset       ,
    
    output       [3:0]      o_axi_awid        ,
    output       [27:0]      o_axi_awaddr      ,
    output       [ 3:0]      o_axi_awlen       ,
    output       [ 2:0]      o_axi_awsize      ,
    output       [ 1:0]      o_axi_awburst     ,
    output                   o_axi_awlock      ,
    output       [ 3:0]      o_axi_awcache     ,
    output       [ 2:0]      o_axi_awprot      ,
    output       [ 3:0]      o_axi_awqos       ,
    output reg                  o_axi_awvalid     ,
    input  wire                 i_axi_awready     ,
    
    output       [127:0]      o_axi_wdata       ,
    output       [15:0]      o_axi_wstrb       ,
    output                   o_axi_wlast       ,
    output reg                  o_axi_wvalid      ,
    input  wire                 i_axi_wready      ,
    
    input  wire     [3:0]      i_axi_bid         ,
    input  wire     [ 1:0]      i_axi_bresp       ,
    input  wire                 i_axi_bvalid      ,
    output                   o_axi_bready      ,
    
    output       [3:0]      o_axi_arid        ,
    output       [31:0]      o_axi_araddr      ,
    output       [ 3:0]      o_axi_arlen       ,
    output       [ 2:0]      o_axi_arsize      ,
    output       [ 1:0]      o_axi_arburst     ,
    output                   o_axi_arlock      ,
    output       [ 3:0]      o_axi_arcache     ,
    output       [ 2:0]      o_axi_arprot      ,
    output       [ 3:0]      o_axi_arqos       ,
    output reg                  o_axi_arvalid     ,
    input  wire                 i_axi_arready     ,
    
    input  wire     [3:0]      i_axi_rid         ,
    input  wire     [127:0]      i_axi_rdata       ,
    input  wire     [ 1:0]      i_axi_rresp       ,
    input  wire                 i_axi_rlast       ,
    input  wire                 i_axi_rvalid      ,
    output                   o_axi_rready      ,
    
    input  wire                 i_wframe_pclk     ,
    input  wire                 i_wframe_vsync    ,		//	Writer VSYNC. Flush on falling edge (connect to EOF). 
    input  wire                 i_wframe_data_en  ,
    input  wire     [15:0]      i_wframe_data     ,
    
    input  wire                 i_rframe_pclk     ,
    input  wire                 i_rframe_vsync    ,		//	Reader VSYNC. Flush on falling edge (connect to ~EOF). 
    input  wire                 i_rframe_data_en  ,
	output reg                  o_rframe_data_valid,
    output wire     [127:0]      o_rframe_data     ,
    
    output 		[31:0] 	o_tp_o
);

	localparam C_ID_LEN      = 4;
	localparam C_DATA_LEN    = 128;
	localparam C_DATA_SIZE   = 3'b100; 	//	C_DATA_LEN=8:0, 16:1, 32:2, 64:3, 128:4, 256:5, 512:6, 1024:7
	localparam C_BURST_LEN   = 16;
	localparam C_STRB_LEN    = C_DATA_LEN / 8;
	localparam C_ADDR_INC    = C_BURST_LEN * C_STRB_LEN;
	localparam C_BASE_ADDR   = 32'h00000000; 	//	Start at 0x00000000 by default
	localparam C_BUF_SIZE    = 22; 			//	Allocate 2^22 bytes (4MB) by default. The module takes 4*4MB by default.
	localparam C_RD_END_ADDR = 640*640*2;      // current config: RESHAPE_H_OUT*RESHAPE_V_OUT*2

	initial begin
		o_axi_awvalid <= 0; 
		o_axi_wvalid <= 0; 
		o_axi_arvalid <= 0; 
	end

	assign o_axi_awid    = {C_ID_LEN{1'b0}};
	assign o_axi_awlen   = C_BURST_LEN - 1'b1;
	assign o_axi_awsize  = C_DATA_SIZE;
	assign o_axi_awburst = 2'b01;	//	INCR
	assign o_axi_awlock  = 1'b0;
	assign o_axi_awcache = 0;
	assign o_axi_awprot  = 3'b0;
	assign o_axi_awqos   = 4'b0;
	assign o_axi_wstrb   = 32'hFFFFFFFF;
	assign o_axi_bready  = 1; 
	    
	assign o_axi_arid    = {C_ID_LEN{1'b0}};
	assign o_axi_arlen   = C_BURST_LEN - 1'b1;
	assign o_axi_arsize  = C_DATA_SIZE;
	assign o_axi_arburst = 2'b01;	//	INCR
	assign o_axi_arlock  = 1'b0;
	assign o_axi_arcache = 0;
	assign o_axi_arprot  = 3'b0;
	assign o_axi_arqos   = 4'b0;
	assign o_axi_rready  = 1; 
	
	
	
	
	////////////////////////////////////////////////////////////////
	//	Read and Write Schedule
	reg	[1:0] 	rc_wframe_index;
	reg	[1:0] 	rc_rframe_index;

	//	Use 4 data buffers to simplify control. 
	wire 	[1:0] 	w_wframe_index_p1 = rc_wframe_index + 1; 
	wire 	[1:0] 	w_wframe_index_next = (w_wframe_index_p1 == rc_rframe_index) ? rc_wframe_index + 2 : rc_wframe_index + 1; 

	reg 	[1:0] 	r_wframe_index_last = 0; 
	
	reg 			r_wframe_inc = 0, r_rframe_inc = 0; 

	always @(posedge i_axi_clk) begin
		if(i_axi_reset) begin
			rc_wframe_index <= 2'b0;
			rc_rframe_index <= 2'd2;
			r_wframe_index_last <= 0; 
			
		end else begin
			rc_wframe_index <= rc_wframe_index; 
			rc_rframe_index <= rc_rframe_index; 
			
			//	When wfifo_rd_rst_busy_neg, write pointer increments. When rfifo_wr_rst_busy_neg, read pointer increments. 
			case ({r_rframe_inc, r_wframe_inc})
				2'b01: begin
						//	Write increment only. 
						rc_wframe_index <= w_wframe_index_next; 	//	Use 4 buffers. 
						r_wframe_index_last <= rc_wframe_index; 
					end
				2'b10: begin
						//	Use r_wframe_index_last. 
						rc_rframe_index <= r_wframe_index_last; 
					end
				2'b11: begin
						//	Update write & read pointer simultaneously. 
						rc_wframe_index <= w_wframe_index_next; 	//	Use 4 buffers. 
						rc_rframe_index <= rc_wframe_index; 		
					end
			endcase
			
		end
	end
	
	
	
	////////////////////////////////////////////////////////////////
	//	AXI Write Side

	wire 				w_wfifo_empty; 
	wire [10:0] 		w_wfifo_rd_water_level;
	wire 				w_wfifo_pempty;
	wire 				w_wfifo_ren; 
	wire 	[C_DATA_LEN-1:0] 	w_wfifo_rdata; 

	//	On EOF when ~empty, flush the last data then reset FIFO. 
	reg 	[3:0] 	rs_w = 0; 
	wire 	[3:0] 	ws_w_idle = 0; 
	wire 	[3:0] 	ws_w_wdata = 1; 
	wire 	[3:0] 	ws_w_winc = 2; 
	wire 	[3:0] 	ws_w_eof = 3; 

	//	Write Pointer. Burst bytes is always C_ADDR_INC. 
	reg 	[C_BUF_SIZE-1:0] 	rc_w_ptr = 0; 
	reg 	[0:0] 		rc_w_eof = 0; 
	reg 				r_w_rst = 1; 
	
	//	Burst Control
	reg 	[7:0] 	rc_burst = 0; 	//	Compare to C_BURST_LEN - 1. 
	
	//	EOF Monitor. 
	reg 	[1:0] 	r_wframe_sync = 0; 	
	reg 			r_weof_pending = 0; 

	always @(posedge i_axi_clk or posedge i_axi_reset) begin
		if(i_axi_reset) begin
			rs_w <= 0; 
			rc_w_ptr <= 0; 
			rc_w_eof <= 0; 
			r_w_rst <= 1; 
			o_axi_awvalid <= 0; 
			o_axi_wvalid <= 0; 
			r_wframe_sync <= 0; 
			r_weof_pending <= 0; 
			r_wframe_inc <= 0; 
			
		end else begin
			rc_w_eof <= 0; 
			r_wframe_inc <= 0; 
			
			//	Raise EOF on falling edge of VSYNC. 
			r_wframe_sync <= {r_wframe_sync, i_wframe_vsync}; 
			if(r_wframe_sync == 2'b10) begin
				r_weof_pending <= 1; 
			end else begin
			end
			
			if(i_axi_awready) begin
				o_axi_awvalid <= 0; 
			end else begin
			end
			
			case (rs_w)
				ws_w_idle: begin
						rc_burst <= 0; 
						r_w_rst <= 0; 
						
						if(~w_wfifo_pempty) begin
							o_axi_awvalid <= 1; 
							o_axi_wvalid <= 1; 
							rs_w <= ws_w_wdata; 
						
						end else if(r_weof_pending && (~w_wfifo_empty)) begin
							//	There's some data in the FIFO. write last. 
							o_axi_awvalid <= 1; 
							o_axi_wvalid <= 1; 
							rs_w <= ws_w_wdata; 
							
						end else if(r_weof_pending) begin
							//	EOF. Reset FIFO. Increment write pointer. 
							r_w_rst <= 1; 
							r_wframe_inc <= 1; 
							rs_w <= ws_w_eof; 
							
						end else begin
						end
					end
					
				ws_w_eof: begin
						//	Wait for some cycles to release reset. 
						r_weof_pending <= 0; 
						rc_w_ptr <= 0; 
						
						rc_w_eof <= rc_w_eof + 1; 
						if(&rc_w_eof)
							rs_w <= ws_w_idle; 
						else begin
						end
					end
					
				ws_w_wdata: begin
						rc_burst <= rc_burst + i_axi_wready; 
						
						//	On last transaction terminate write. 
						if(o_axi_wlast && i_axi_wready) begin
							o_axi_wvalid <= 0; 
							rs_w <= ws_w_winc; 
						end else begin
						end
					end
					
				ws_w_winc: begin
						rc_w_ptr <= rc_w_ptr + C_ADDR_INC; 
						rs_w <= ws_w_idle; 
					end
			endcase
		end
	end
	assign o_axi_awaddr = C_BASE_ADDR + {rc_wframe_index, rc_w_ptr}; 
	assign o_axi_wdata = w_wfifo_rdata; 
	assign o_axi_wlast = (rc_burst >= C_BURST_LEN - 1); 
	
	assign w_wfifo_ren = o_axi_wvalid && i_axi_wready; 
	
	
	assign o_tp_o[1:0] = {rs_w[1:0]}; 
	assign o_tp_o[2] = o_axi_wvalid; 
	assign o_tp_o[3] = i_wframe_data_en; 
	



	afifo_16i_128o_512 afifo_16i_128o_512_u0 (
	.wr_clk(i_wframe_pclk),                    // input
	.wr_rst(r_w_rst),                    // input
	.wr_en(i_wframe_data_en),                      // input
	.wr_data(i_wframe_data),                  // input [15:0]
	// .wr_full(wr_full),                  // output
	// .almost_full(almost_full),          // output
	.rd_clk(i_axi_clk),                    // input
	.rd_rst(r_w_rst),                    // input
	.rd_en(w_wfifo_ren),                      // input
	.rd_data(w_wfifo_rdata),                  // output [255:0]
	.rd_empty(w_wfifo_empty),                // output
	.rd_water_level(w_wfifo_rd_water_level),    // output [10:0]
	.almost_empty()         // output
	);
	assign w_wfifo_pempty = (w_wfifo_rd_water_level <= 11'd15);




reg                             rframe_vsync_dly;

always @(posedge i_rframe_pclk)
begin
    if(i_axi_reset == 1'b1)
        rframe_vsync_dly <= 1'b0;
    else
        rframe_vsync_dly <= i_rframe_vsync;
end

wire                            rframe_vsync_neg;
assign rframe_vsync_neg =  rframe_vsync_dly & ~i_rframe_vsync;

localparam [7:0] RFIFO_RST_HOLD      = 8'd127;
localparam [7:0] READ_DDR_DELAY_HOLD = 8'd127;

reg             [7:0]           rfifo_cnt;

always @(posedge i_rframe_pclk)
begin
    if(i_axi_reset == 1'b1)
        rfifo_cnt <= RFIFO_RST_HOLD;
    else
    begin
        if(rframe_vsync_neg == 1'b1)
            rfifo_cnt <= RFIFO_RST_HOLD;
        else if(rfifo_cnt > 8'd0)
            rfifo_cnt <= rfifo_cnt - 1'b1;
        else
            rfifo_cnt <= 8'd0;
    end
end

reg                             rfifo_rst;

always @(posedge i_rframe_pclk)
begin
    if(i_axi_reset == 1'b1)
        rfifo_rst <= 1'b1;
    else
    begin
        if(rfifo_cnt == 8'd0)
            rfifo_rst <= 1'b0;
        else
            rfifo_rst <= 1'b1;
    end
end


wire 			w_rfifo_rst = i_axi_reset || rfifo_rst; 

reg                             rfifo_wenb;
reg             [C_DATA_LEN-1:0]          rfifo_wdata;
wire            [ 9:0]          rfifo_wcnt;
wire            [10:0]    w_rfifo_wr_water_level;
wire 					  rfifo_wfull; 
wire                            rfifo_wr_rst_busy;
wire 					w_rfifo_aempty; 
wire 					w_rfifo_empty; 




	afifo_128i_128o_512 afifo_128i_128o_512_u0 (
	.wr_clk(i_axi_clk),                    // input
	.wr_rst(w_rfifo_rst),                    // input
	.wr_en(rfifo_wenb),                      // input
	.wr_data(rfifo_wdata),                  // input [255:0]
	// .wr_full(wr_full),                  // output
	.wr_water_level(w_rfifo_wr_water_level),    // output [10:0]
	.almost_full(),          // output
	.rd_clk(i_rframe_pclk),                    // input
	.rd_rst(w_rfifo_rst),                    // input
	.rd_en(i_rframe_data_en),                      // input
	.rd_data(o_rframe_data)                  // output [15:0]
	// .rd_empty(rd_empty),                // output
	// .almost_empty(almost_empty)         // output
	);
	assign rfifo_wfull = (w_rfifo_wr_water_level >= 11'd128);


always @(posedge i_rframe_pclk)begin
	if (w_rfifo_rst)begin
		o_rframe_data_valid <= 0;
	end
	else begin
		o_rframe_data_valid <= i_rframe_data_en;
	end
end
		
reg r_rfifo_rst = 0; 
always @(posedge i_axi_clk)
begin
	r_rfifo_rst <= w_rfifo_rst; 
end

//assign o_tp_o[7:0] = {w_rfifo_empty, rfifo_wfull, i_rframe_data_en, rfifo_wenb, rfifo_rst, i_axi_reset, i_rframe_pclk, i_axi_clk}; 

reg             [15:0]               rfifo_wr_rst_busy_dly = 2'b0;

always @(posedge i_axi_clk or posedge r_rfifo_rst)
begin
    if(r_rfifo_rst == 1'b1)
        rfifo_wr_rst_busy_dly <= 0;
    else
        rfifo_wr_rst_busy_dly <= {rfifo_wr_rst_busy_dly,1'b1};
end

wire                                rfifo_wr_rst_busy_neg;
assign rfifo_wr_rst_busy_neg = (rfifo_wr_rst_busy_dly[1:0] == 2'b01) ? 1'b1 : 1'b0;

reg             [7:0]               read_ddr_delay_cnt;

always @(posedge i_axi_clk or posedge r_rfifo_rst)
begin
    if(r_rfifo_rst == 1'b1)
        read_ddr_delay_cnt <= 8'd0;
    else
    begin
        if(rfifo_wr_rst_busy_neg == 1'b1)
            read_ddr_delay_cnt <= READ_DDR_DELAY_HOLD;
        else if(read_ddr_delay_cnt > 8'd0)
            read_ddr_delay_cnt <= read_ddr_delay_cnt - 1'b1;
        else
            read_ddr_delay_cnt <= 8'd0;
    end
end

always @(posedge i_axi_clk or posedge i_axi_reset) begin
	if(i_axi_reset)
		r_rframe_inc <= 0; 
	else
		r_rframe_inc <= rfifo_wr_rst_busy_neg; 
end


wire                                read_ddr_init_flag;
assign read_ddr_init_flag = (read_ddr_delay_cnt == 8'd1) ? 1'b1 : 1'b0;

//----------------------------------------------------------------------




//----------------------------------------------------------------------
localparam S_READ_IDLE = 2'd0;
localparam S_READ_ADDR = 2'd1;
localparam S_READ_DATA = 2'd2;

reg             [ 1:0]          rd_state;
reg             [ 8:0]          rdata_cnt;
reg             [C_BUF_SIZE-1:0]          araddr;
reg 					r_rd_pend = 0; 


always @(posedge i_axi_clk or posedge r_rfifo_rst)
begin
    if(r_rfifo_rst) begin
        rd_state <= S_READ_IDLE;
	  o_axi_arvalid <= 0; 
	  r_rd_pend <= 0; 
    end else
    begin
	
	
	
	if(i_axi_arready) begin
		o_axi_arvalid <= 0; 
	end else begin
	end
	if(i_axi_rvalid && i_axi_rlast) begin
		 r_rd_pend <= 0; 
	end else begin
	end
	
        case(rd_state)
            S_READ_IDLE : 
            begin
			//	Continue if RFIFO ~Full. 
                if(rfifo_wr_rst_busy_dly[15] && (araddr < C_RD_END_ADDR)&&(~rfifo_wfull)) begin	//	rfifo_wcnt < 10'd256))
                    rd_state <= S_READ_ADDR;
                end else
                    rd_state <= S_READ_IDLE;
            end
		
            S_READ_ADDR : 
            begin
				o_axi_arvalid <= 1; 
				r_rd_pend <= 1; 
                rd_state <= S_READ_DATA;
            end
            S_READ_DATA : 
            begin
			//	Return when ~arvalid && ~rd_pend. 
			if((~o_axi_arvalid) && (~r_rd_pend))
                //if((i_axi_rvalid == 1'b1)&&(o_axi_rready == 1'b1)&&(rdata_cnt == C_BURST_LEN))
                    rd_state <= S_READ_IDLE;
                else
                    rd_state <= S_READ_DATA;
            end
            default : 
            begin
                rd_state <= S_READ_IDLE;
            end
        endcase
    end
end

always @(posedge i_axi_clk or posedge r_rfifo_rst)
begin
    if(r_rfifo_rst == 1'b1)
        araddr <= 0;
    else
    begin
        if((o_axi_arvalid == 1'b1)&&(i_axi_arready == 1'b1))
            araddr <= araddr + C_ADDR_INC;
        else
            araddr <= araddr;
    end
end

assign o_axi_araddr = C_BASE_ADDR + {rc_rframe_index, araddr};


reg             [8:0]           rdata_cnt_dly;

always @(posedge i_axi_clk)
begin
    rdata_cnt_dly <= rdata_cnt;
end

always @(*)
begin
    if(rd_state == S_READ_DATA)
        begin
        if((i_axi_rvalid == 1'b1)&&(o_axi_rready == 1'b1))
            rdata_cnt = rdata_cnt_dly + 1'b1;
        else
            rdata_cnt = rdata_cnt_dly;
        end
    else
        rdata_cnt = 9'b0;
end

assign o_axi_rready = 1; 

always @(posedge i_axi_clk)
begin
    if(i_axi_reset == 1'b1)
        rfifo_wenb <= 1'b0;
    else
    begin
        if((i_axi_rvalid == 1'b1)&&(o_axi_rready == 1'b1))
            rfifo_wenb <= 1'b1;
        else
            rfifo_wenb <= 1'b0;
    end
end

always @(posedge i_axi_clk)
begin
    rfifo_wdata <= i_axi_rdata;
end

endmodule
