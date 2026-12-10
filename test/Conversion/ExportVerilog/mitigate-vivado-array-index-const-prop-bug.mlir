// RUN: circt-opt --export-verilog %s | FileCheck %s
// RUN: circt-opt --test-apply-lowering-options='options=mitigateVivadoArrayIndexConstPropBug' --export-verilog %s | FileCheck %s --check-prefix=FIXED

// CHECK-LABEL: module Simple(
// FIXED-LABEL: module Simple(
hw.module @Simple(in %a : !hw.array<16xi1>, in %b : i4, out c: i1) {
  // CHECK: assign c = a[b + 4'h1];

  // FIXED:      (* keep = "true" *)
  // FIXED-NEXT: wire [3:0] [[IDX0:.+]] = b + 4'h1;
  // FIXED-NEXT: assign c = a[[[IDX0]]];

  %c1_i4 = hw.constant 1 : i4
  %0 = comb.add %b, %c1_i4 : i4
  %1 = hw.array_get %a[%0] : !hw.array<16xi1>, i4
  hw.output %1 : i1
}
// CHECK: endmodule
// FIXED: endmodule


// CHECK-LABEL: module ExistingWire(
// FIXED-LABEL: module ExistingWire(
hw.module @ExistingWire(in %a: !hw.array<16xi1>, in %b : i4, out c: i1) {
  // CHECK:      wire [3:0] existingWire = b + 4'h3;
  // CHECK-NEXT: assign c = a[existingWire];

  // FIXED:      (* keep = "true" *)
  // FIXED-NEXT: wire [3:0] existingWire = b + 4'h3;
  // FIXED-NEXT: assign c = a[existingWire];

  %c1_i4 = hw.constant 3 : i4
  %0 = comb.add %b, %c1_i4 : i4
  %existingWire = sv.wire : !sv.net<i4>
  sv.assign %existingWire, %0 : !sv.net<i4>, i4
  %1 = sv.read_inout %existingWire : !sv.net<i4>
  %2 = hw.array_get %a[%1] : !hw.array<16xi1>, i4
  hw.output %2 : i1
}
// CHECK: endmodule
// FIXED: endmodule


// CHECK-LABEL: module ProceduralRegion(
// FIXED-LABEL: module ProceduralRegion(
hw.module @ProceduralRegion(in %a: !hw.array<16xi1>, in %b : i4) {
  // CHECK:      magic(a[b + 4'h1]);

  // FIXED:      initial begin
  // FIXED-NEXT:   (* keep = "true" *)
  // FIXED-NEXT:   automatic logic [3:0] [[IDX0:.+]] = b + 4'h1;
  // FIXED-NEXT:   magic(a[[[IDX0]]]);
  // FIXED-NEXT: end

  %c1_i4 = hw.constant 1 : i4
  %0 = comb.add %b, %c1_i4 : i4
  sv.initial {
    %1 = hw.array_get %a[%0] : !hw.array<16xi1>, i4
    sv.verbatim "magic({{0}});" (%1): i1
  }
}
// CHECK: endmodule
// FIXED: endmodule


// A variable is not reused as the index wire.
// The `keep` goes on a fresh wire, never on the register.
// CHECK-LABEL: module ExistingVar(
// FIXED-LABEL: module ExistingVar(
hw.module @ExistingVar(in %clock : i1, in %a : !hw.array<4xi8>, in %d : i2, out q : i8) {
  // CHECK:      var logic [1:0] idx;
  // CHECK:      assign q = a[idx];

  // FIXED-NOT:  keep
  // FIXED:      var logic [1:0] idx;
  // FIXED:      (* keep = "true" *)
  // FIXED-NEXT: wire [1:0] [[IDX0:.+]] = idx;
  // FIXED-NEXT: assign q = a[[[IDX0]]];

  %idx = sv.var : !sv.var<i2>
  sv.always posedge %clock {
    sv.passign %idx, %d : !sv.var<i2>, i2
  }
  %0 = sv.read_inout %idx : !sv.var<i2>
  %1 = hw.array_get %a[%0] : !hw.array<4xi8>, i2
  hw.output %1 : i8
}
// CHECK: endmodule
// FIXED: endmodule
