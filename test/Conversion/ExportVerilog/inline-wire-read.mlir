// RUN: circt-opt %s --export-verilog -o /dev/null | FileCheck %s

// CHECK-LABEL: module T(
// CHECK:       wire _GEN = a | b;
// CHECK-NEXT:  wire foo = _GEN;
// CHECK-NEXT:  wire bar = _GEN;
hw.module @T(in %a : i1, in %b : i1, out x : i1, out y : i1) {
  %0 = comb.or %a, %b : i1
  %foo = sv.wire sym @foo : !hw.inout<i1>
  sv.assign %foo, %0 : i1
  %bar = sv.wire sym @bar : !hw.inout<i1>
  sv.assign %bar, %0 : i1
  %r1 = sv.read_inout %foo : !hw.inout<i1>
  %r2 = sv.read_inout %bar : !hw.inout<i1>
  hw.output %r1, %r2 : i1, i1
}
