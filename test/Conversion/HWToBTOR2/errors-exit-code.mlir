// RUN: split-file %s %t
// RUN: not circt-opt %t/nullary-variadic.mlir --convert-hw-to-btor2 -o /dev/null 2>&1 | FileCheck %s --check-prefix=NULLARY-VARIADIC
// RUN: not circt-opt %t/multiclock-compreg.mlir --convert-hw-to-btor2 -o /dev/null 2>&1 | FileCheck %s --check-prefix=MULTICLOCK-COMPREG
// RUN: not circt-opt %t/multiclock-firreg.mlir --convert-hw-to-btor2 -o /dev/null 2>&1 | FileCheck %s --check-prefix=MULTICLOCK-FIRREG
// RUN: not circt-opt %t/reg-invalid-input.mlir --convert-hw-to-btor2 -o /dev/null 2>&1 | FileCheck %s --check-prefix=REG-INVALID-INPUT
// RUN: not circt-opt %t/non-const-reset.mlir --convert-hw-to-btor2="assume-init-reset" -o /dev/null 2>&1 | FileCheck %s --check-prefix=NON-CONST-RESET
// RUN: not circt-opt %t/non-seq-initial.mlir --convert-hw-to-btor2 -o /dev/null 2>&1 | FileCheck %s --check-prefix=NON-SEQ-INITIAL
// RUN: not circt-opt %t/non-const-initial.mlir --convert-hw-to-btor2 -o /dev/null 2>&1 | FileCheck %s --check-prefix=NON-CONST-INITIAL
// RUN: not circt-opt %t/toclock-non-arg.mlir --convert-hw-to-btor2 -o /dev/null 2>&1 | FileCheck %s --check-prefix=TOCLOCK-NON-ARG

// Verify that ConvertHWToBTOR2 signals pass failure (non-zero exit code)
// when diagnostics are emitted without --verify-diagnostics.

//--- nullary-variadic.mlir
// NULLARY-VARIADIC: error: variadic operations with no operands are not supported
hw.module @nullary_variadic() {
  %0 = "comb.concat"() : () -> i0
}

//--- multiclock-compreg.mlir
// MULTICLOCK-COMPREG: error: Multi-clock designs are not currently supported.
hw.module @dual_clock_compreg(in %in : i32, in %clk0 : !seq.clock, in %clk1 : !seq.clock) {
  %0 = seq.compreg %in, %clk0 : i32
  %1 = seq.compreg %in, %clk1 : i32
}

//--- multiclock-firreg.mlir
// MULTICLOCK-FIRREG: error: Multi-clock designs are not currently supported.
hw.module @dual_clock_firreg(in %in : i32, in %clk0 : !seq.clock, in %clk1 : !seq.clock) {
  %0 = seq.firreg %in clock %clk0 : i32
  %1 = seq.firreg %in clock %clk1 : i32
}

//--- reg-invalid-input.mlir
// REG-INVALID-INPUT: error: Register input does not point to a valid op!
hw.module @reg_invalid_input(in %clk : !seq.clock, out out : i32) {
  %0 = sv.verbatim.expr "0" : () -> i32
  %1 = seq.compreg %0, %clk : i32
  hw.output %1 : i32
}

//--- non-const-reset.mlir
// NON-CONST-RESET: error: Reset value must be emitted directly by a hw.constant op when --assume-init-reset is in use.
hw.module @non_const_reset(in %in : i32, in %clk : !seq.clock, in %rst : i1, out out : i32) {
  %0 = seq.compreg %in, %clk reset %rst, %in : i32
  hw.output %0 : i32
}

//--- non-seq-initial.mlir
// NON-SEQ-INITIAL: error: Initial value must be emitted directly by a seq.initial op
hw.module @non_seq_initial(in %clk : !seq.clock, in %in : i32, in %init : !seq.immutable<i32>, out out : i32) {
  %0 = seq.compreg %in, %clk initial %init : i32
  hw.output %0 : i32
}

//--- non-const-initial.mlir
// NON-CONST-INITIAL: error: initial value must be constant
hw.module @non_const_initial(in %clk : !seq.clock, in %in : i32, out out : i32) {
  %init = seq.initial () {
    %c1_i32 = hw.constant 1 : i32
    %sum = comb.add %c1_i32, %c1_i32 : i32
    seq.yield %sum : i32
  } : () -> !seq.immutable<i32>
  %0 = seq.compreg %in, %clk initial %init : i32
  hw.output %0 : i32
}

//--- toclock-non-arg.mlir
// TOCLOCK-NON-ARG: error: This pass only supports seq.to_clock operations that take a top-level input as their argument.
hw.module @toclock_non_arg(in %a : i1, in %b : i1) {
  %0 = comb.and %a, %b : i1
  %1 = seq.to_clock %0
}
