// RUN: circt-opt --export-verilog %s | FileCheck %s --check-prefixes=CHECK,ALLOW
// RUN: circt-opt --test-apply-lowering-options='options=disallowDeclAssignments' --export-verilog %s | FileCheck %s --check-prefixes=CHECK,DISALLOW

// CHECK-LABEL: module test(
hw.module @test(in %v: i1) {
  // ALLOW:         wire w = v;
  // DISALLOW:      wire w;
  // DISALLOW-NEXT: wire u;
  // DISALLOW-NEXT: wire x;
  // DISALLOW-NEXT: assign w = v;
  // DISALLOW-NEXT: assign u = v;
  %w = sv.wire : !sv.net<i1>
  sv.assign %w, %v : !sv.net<i1>, i1
  %u = sv.wire : !sv.net<i1>
  sv.assign %u, %v : !sv.net<i1>, i1
  // CHECK: initial begin
  sv.initial {
    // ALLOW:         automatic logic l = v;
    // DISALLOW:      automatic logic l;
    // DISALLOW-NEXT: l = v;
    %l = sv.var : !sv.var<i1>
    sv.bpassign %l, %v : !sv.var<i1>, i1
  }
  // ALLOW:         wire x = v;
  // DISALLOW:      assign x = v;
  %x = sv.wire : !sv.net<i1>
  sv.assign %x, %v : !sv.net<i1>, i1
}

sv.macro.decl @M
// CHECK-LABEL: module AssignUnderIfdef(
hw.module @AssignUnderIfdef(in %a : i8, out o : i8) {
  // CHECK:      wire [7:0] w;
  // CHECK-NEXT: `ifdef M
  // CHECK-NEXT:   assign w = a;
  // CHECK-NEXT: `endif // M
  %w = sv.wire : !sv.net<i8>
  sv.ifdef @M {
    sv.assign %w, %a : !sv.net<i8>, i8
  }
  %r = sv.read_inout %w : !sv.net<i8>
  hw.output %r : i8
}

// CHECK-LABEL: module BPAssignUnderIfdef(
hw.module @BPAssignUnderIfdef(in %a : i8) {
  %fd = hw.constant 1 : i32
  sv.initial {
    // CHECK:      automatic logic [7:0] v;
    // CHECK-NEXT: `ifdef M
    // CHECK-NEXT:   v = a;
    %v = sv.var : !sv.var<i8>
    sv.ifdef.procedural @M {
      sv.bpassign %v, %a : !sv.var<i8>, i8
      %r = sv.read_inout %v : !sv.var<i8>
      sv.fwrite %fd, "%x"(%r) : i8
    }
  }
}
