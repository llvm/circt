// RUN: circt-verilog --ir-moore %s | \
// RUN:   FileCheck %s --check-prefix=TYP
// RUN: circt-verilog --ir-moore --timing=min %s | \
// RUN:   FileCheck %s --check-prefix=MIN
// RUN: circt-verilog --ir-moore --timing=typ %s | \
// RUN:   FileCheck %s --check-prefix=TYP
// RUN: circt-verilog --ir-moore --timing=max %s | \
// RUN:   FileCheck %s --check-prefix=MAX
// REQUIRES: slang
// UNSUPPORTED: valgrind

// Use a localparam so Slang selects the value during elaboration.
module Timing
    (output int value);
  localparam int selected = (100 : 200 : 300);
  // MIN: moore.constant 100 : i32
  // TYP: moore.constant 200 : i32
  // MAX: moore.constant 300 : i32
  assign value = selected;
endmodule
