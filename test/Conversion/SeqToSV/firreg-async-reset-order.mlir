// RUN: circt-opt --lower-seq-to-sv %s | FileCheck %s

// The async reset of %a is a register that is lowered after %a.
// CHECK-LABEL: hw.module @AsyncResetFromLaterReg
// CHECK: %b = sv.var
// CHECK-NEXT: [[B:%.+]] = sv.read_inout %b
// CHECK: sv.initial
// CHECK: sv.if [[B]]
hw.module @AsyncResetFromLaterReg(in %clock: !seq.clock, in %d: i1, in %r: i1, out o: i1, out p: i1) {
  %c0_i1 = hw.constant false
  %a = seq.firreg %d clock %clock reset async %b, %c0_i1 : i1
  %b = seq.firreg %r clock %clock : i1
  hw.output %a, %b : i1, i1
}
