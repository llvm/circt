// RUN: circt-opt %s --verify-roundtrip | FileCheck %s
// RUN: circt-opt %s --export-verilog -o %t.mlir | FileCheck %s --check-prefix=SV --implicit-check-not=LeafInfo --implicit-check-not=SourceLeaf

// CHECK-LABEL: hw.module @Top
// SV-LABEL: module Top
// SV: endmodule
hw.module @Top(in %a: i8) {
  // CHECK: [[HERE:%.+]] = dbg.current_scope
  // CHECK-NEXT: [[LEFT:%.+]] = dbg.instance "left", @LeafInfo scope [[HERE]]
  // CHECK-NEXT: [[RIGHT:%.+]] = dbg.instance "right", @LeafInfo
  // CHECK-NEXT: [[INNER:%.+]] = dbg.scope "inner", "Inner" scope [[LEFT]]
  // CHECK-NEXT: dbg.variable "x", %a scope [[INNER]] : i8
  // CHECK-NEXT: dbg.variable "x", %a scope [[RIGHT]] : i8
  %here = dbg.current_scope
  %left = dbg.instance "left", @LeafInfo scope %here
  %right = dbg.instance "right", @LeafInfo
  %inner = dbg.scope "inner", "Inner" scope %left
  dbg.variable "x", %a scope %inner : i8
  dbg.variable "x", %a scope %right : i8
}

// CHECK: dbg.module @LeafInfo {name = "SourceLeaf"}
dbg.module @LeafInfo {name = "SourceLeaf"}
