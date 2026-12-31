// REQUIRES: slang
// UNSUPPORTED: valgrind
// RUN: circt-verilog %s --parse-only --std=1800-2017
// RUN: circt-verilog %s --parse-only --std=1800-2023

// RUN: not circt-verilog %s --parse-only --std=1234 2>&1 | FileCheck %s --check-prefix=INVALID
// INVALID: invalid value for --std option: '1234'


module Foo(input logic a, output logic b);
  assign b = a;
endmodule
