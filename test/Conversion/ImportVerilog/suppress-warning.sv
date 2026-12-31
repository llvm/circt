// REQUIRES: slang
// UNSUPPORTED: valgrind
// RUN: circt-verilog %s --ir-moore 2>&1 | FileCheck %s --check-prefix=WARN
// RUN: circt-verilog %s --ir-moore --suppress-warnings=%s 2>&1 | FileCheck %s --allow-empty --implicit-check-not=warning

// WARN: warning:



module Foo;
  $warning("you can suppress this warning");
endmodule
