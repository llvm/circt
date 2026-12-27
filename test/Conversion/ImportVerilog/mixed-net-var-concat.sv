// RUN: circt-verilog --import-only %s | FileCheck %s
// RUN: circt-verilog --ir-moore %s -o /dev/null
// REQUIRES: slang
// UNSUPPORTED: valgrind

// CHECK-LABEL: moore.module @NetFirst
module NetFirst(input logic [1:0] in);
  wire a;
  logic b;
  // CHECK: [[NET_FIRST:%.+]] = moore.concat_ref %a, %b : (!moore.net<l1>, !moore.ref<l1>) -> net<l2>
  // CHECK: moore.assign [[NET_FIRST]],
  assign {a, b} = in;
endmodule

// CHECK-LABEL: moore.module @VarFirst
module VarFirst(input logic [1:0] in);
  wire a;
  logic b;
  // CHECK: [[VAR_FIRST:%.+]] = moore.concat_ref %b, %a : (!moore.ref<l1>, !moore.net<l1>) -> net<l2>
  // CHECK: moore.assign [[VAR_FIRST]],
  assign {b, a} = in;
endmodule
