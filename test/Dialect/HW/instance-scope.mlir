// RUN: circt-opt %s --verify-roundtrip | FileCheck %s
// RUN: circt-opt %s --export-verilog -o %t.mlir | FileCheck %s --check-prefix=SV

hw.module @Leaf(in %a: i1) {}

// The scope may be used before it is defined, with no Debug op before it.
// CHECK-LABEL: hw.module @ForwardRef
hw.module @ForwardRef(in %a: i1) {
  // CHECK-NEXT: hw.instance "x" @Leaf(a: %a: i1) -> () scope [[SCOPE:%.+]]{{$}}
  // CHECK-NEXT: [[SCOPE]] = dbg.scope "c", "C"
  hw.instance "x" @Leaf(a: %a: i1) -> () scope %0
  %0 = dbg.scope "c", "C"
}

dbg.module @LeafInfo {name = "SourceLeaf"}

// SV-LABEL: module Scope
// SV: Leaf x (
// SV-NEXT: .a (a)
// SV-NEXT: );
// SV: Leaf y (
// SV: Leaf z (
// SV: Leaf outlined (
// CHECK-LABEL: hw.module @Scope
hw.module @Scope(in %a: i1) {
  // CHECK-NEXT: [[SCOPE:%.+]] = dbg.scope "c", "C"
  // CHECK-NEXT: hw.instance "x" @Leaf(a: %a: i1) -> () scope [[SCOPE]] {sv.namehint = "x"}
  // CHECK-NEXT: hw.instance "y" @Leaf(a: %a: i1) -> (){{$}}
  // CHECK-NEXT: [[LEFT:%.+]] = dbg.instance "left", @LeafInfo
  // CHECK-NEXT: hw.instance "z" @Leaf(a: %a: i1) -> () scope [[LEFT]]
  // CHECK-NEXT: [[HERE:%.+]] = dbg.current_scope
  // CHECK-NEXT: hw.instance "outlined" @Leaf(a: %a: i1) -> () scope [[HERE]]
  %0 = dbg.scope "c", "C"
  hw.instance "x" @Leaf(a: %a: i1) -> () scope %0 {sv.namehint = "x"}
  hw.instance "y" @Leaf(a: %a: i1) -> ()
  %left = dbg.instance "left", @LeafInfo
  hw.instance "z" @Leaf(a: %a: i1) -> () scope %left
  %here = dbg.current_scope
  hw.instance "outlined" @Leaf(a: %a: i1) -> () scope %here
}
