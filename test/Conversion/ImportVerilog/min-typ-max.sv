// RUN: circt-verilog --ir-moore %s | FileCheck %s --check-prefixes=CHECK,TYP
// RUN: circt-verilog --ir-moore -Xslang=--timing=min %s | FileCheck %s --check-prefixes=CHECK,MIN
// RUN: circt-verilog --ir-moore -Xslang=--timing=typ %s | FileCheck %s --check-prefixes=CHECK,TYP
// RUN: circt-verilog --ir-moore -Xslang=--timing=max %s | FileCheck %s --check-prefixes=CHECK,MAX
// REQUIRES: slang
// UNSUPPORTED: valgrind

`timescale 1fs/1fs

// Check the selected delay and the non-constant expression evaluated after it.
// CHECK-LABEL: moore.module @MinTypMax
module MinTypMax(input int a, b, c, output int result);
  // MIN-DAG: [[DELAY:%.+]] = moore.constant_time 100 fs
  // TYP-DAG: [[DELAY:%.+]] = moore.constant_time 200 fs
  // MAX-DAG: [[DELAY:%.+]] = moore.constant_time 300 fs
  // MIN-DAG: [[INPUT:%.+]] = moore.net name "a"
  // TYP-DAG: [[INPUT:%.+]] = moore.net name "b"
  // MAX-DAG: [[INPUT:%.+]] = moore.net name "c"
  // CHECK: moore.wait_delay [[DELAY]]
  // CHECK: [[VALUE:%.+]] = moore.read [[INPUT]]
  // CHECK: moore.blocking_assign %result, [[VALUE]]
  initial #(100:200:300) result = (a:b:c);
endmodule
