module image_reshap_640 #(
   parameter [15:0] H_IN  = 16'd1920,
   parameter [15:0] V_IN  = 16'd1080,
   parameter [15:0] H_OUT = 16'd640,
   parameter [15:0] V_OUT = 16'd640
)(
   input             i_clk             ,
   input             i_rst_n           ,
   input             i_video_vsync     ,
   input             i_video_hsync     ,
   input             i_video_de        ,
   input  [15:0]     i_rgb565          ,
   output            o_video_de        ,
   output [15:0]     o_rgb565
   );

/* sync */
reg i_video_vsync_d1       /*synthesis PAP_MARK_DEBUG="1"*/;
reg i_video_hsync_d1       /*synthesis PAP_MARK_DEBUG="1"*/;
reg i_video_de_d1          /*synthesis PAP_MARK_DEBUG="1"*/;
reg line_start_arm         /*synthesis PAP_MARK_DEBUG="1"*/;
always @(posedge i_clk or negedge i_rst_n) begin
   if(!i_rst_n)begin
      i_video_vsync_d1 <= 1'b0;
      i_video_hsync_d1 <= 1'b0;
      i_video_de_d1    <= 1'b0;
      line_start_arm   <= 1'b0;
   end
   else begin
      i_video_vsync_d1 <= i_video_vsync;
      i_video_hsync_d1 <= i_video_hsync;
      i_video_de_d1    <= i_video_de;
      if(video_vsync_pos)
         line_start_arm <= 1'b0;
      else if(hsync_pos)
         line_start_arm <= 1'b1;
      else if(line_start)
         line_start_arm <= 1'b0;
   end
end
wire video_vsync_pos        /*synthesis PAP_MARK_DEBUG="1"*/;
wire line_start             /*synthesis PAP_MARK_DEBUG="1"*/;
wire hsync_pos              /*synthesis PAP_MARK_DEBUG="1"*/;
wire de_pos                 /*synthesis PAP_MARK_DEBUG="1"*/;
assign video_vsync_pos = i_video_vsync & (~i_video_vsync_d1);
assign hsync_pos      = i_video_hsync & (~i_video_hsync_d1);
assign de_pos         = i_video_de & (~i_video_de_d1);
assign line_start     = de_pos & (line_start_arm | (~i_video_hsync));

/* active-pixel counter in one line */
reg [15:0] in_x_cnt         /*synthesis PAP_MARK_DEBUG="1"*/;

/* ratio accumulators */
reg [15:0] h_acc            /*synthesis PAP_MARK_DEBUG="1"*/;
reg [15:0] v_acc            /*synthesis PAP_MARK_DEBUG="1"*/;
reg        line_keep        /*synthesis PAP_MARK_DEBUG="1"*/;

wire keep_this_line         /*synthesis PAP_MARK_DEBUG="1"*/;
assign keep_this_line = ((v_acc + V_OUT) >= V_IN);
wire line_keep_eff          /*synthesis PAP_MARK_DEBUG="1"*/;
wire [15:0] in_x_cnt_eff    /*synthesis PAP_MARK_DEBUG="1"*/;
wire [15:0] h_acc_eff       /*synthesis PAP_MARK_DEBUG="1"*/;
assign line_keep_eff = line_start ? keep_this_line : line_keep;
assign in_x_cnt_eff  = line_start ? 16'd0 : in_x_cnt;
assign h_acc_eff     = line_start ? 16'd0 : h_acc;

reg        o_video_de_r     /*synthesis PAP_MARK_DEBUG="1"*/;
reg [15:0] o_rgb565_r       /*synthesis PAP_MARK_DEBUG="1"*/;

assign o_video_de = o_video_de_r;
assign o_rgb565   = o_rgb565_r;

always @(posedge i_clk or negedge i_rst_n) begin
   if(!i_rst_n)begin
      in_x_cnt     <= 16'd0;
      h_acc        <= 16'd0;
      v_acc        <= 16'd0;
      line_keep    <= 1'b0;
      o_video_de_r <= 1'b0;
      o_rgb565_r   <= 16'd0;
   end
   else begin
      // default no output
      o_video_de_r <= 1'b0;

      // reset frame accumulators at frame start
      if(video_vsync_pos)begin
         in_x_cnt  <= 16'd0;
         h_acc     <= 16'd0;
         v_acc     <= 16'd0;
         line_keep <= 1'b0;
      end
      else begin
         // count valid input lines only
         if(line_start)begin
            // Always clear horizontal counters at line boundary.
            // This avoids phase mismatch when hsync rises one cycle before de.
            in_x_cnt  <= 16'd0;
            h_acc     <= 16'd0;
            if(keep_this_line)begin
               v_acc     <= v_acc + V_OUT - V_IN;
               line_keep <= 1'b1;
            end
            else begin
               v_acc     <= v_acc + V_OUT;
               line_keep <= 1'b0;
            end
         end

         if(i_video_de)begin
            // horizontal downsample on valid pixels
            if(line_keep_eff && (in_x_cnt_eff < H_IN))begin
               if((h_acc_eff + H_OUT) >= H_IN)begin
                  h_acc        <= h_acc_eff + H_OUT - H_IN;
                  o_video_de_r <= 1'b1;
                  o_rgb565_r   <= i_rgb565;
               end
               else begin
                  h_acc <= h_acc_eff + H_OUT;
               end
            end

            // pixel index in one active line
            if(in_x_cnt_eff < H_IN)
               in_x_cnt <= in_x_cnt_eff + 16'd1;
         end
      end
   end
end

endmodule
