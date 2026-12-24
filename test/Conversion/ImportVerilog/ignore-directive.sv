// REQUIRES: slang
// UNSUPPORTED: valgrind
// RUN: not circt-verilog --ir-moore %s 2>&1 | FileCheck %s --check-prefix=ERR
// ERR: unknown macro or compiler directive '`mycustom_directive'
// RUN: circt-verilog --ir-moore --ignore-directive mycustom_directive %s | FileCheck %s
// CHECK: moore.module @counter
`mycustom_directive

module counter(input logic clk, input logic rst, output logic [7:0] count);
  always_ff @(posedge clk or posedge rst)
    if (rst) count <= 8'd0;
    else     count <= count + 8'd1;
endmodule
