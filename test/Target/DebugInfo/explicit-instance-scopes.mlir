// RUN: circt-opt %s --hw-flatten-modules | FileCheck %s --check-prefix=FLAT
// RUN: circt-opt %s | circt-translate --emit-uhdi --uhdi-indent=0 | FileCheck %s
// RUN: circt-opt %s --hw-flatten-modules | circt-translate --emit-uhdi --uhdi-indent=0 | FileCheck %s --check-prefix=FLATJSON
// RUN: circt-translate %s --emit-hgldd | FileCheck %s --check-prefix=HGLDD

dbg.module @Alu.debuginfo typeName "Alu"

hw.module private @Child(in %signal: i8) {
  dbg.moduleinfo "Child"
  dbg.variable "x", %signal : i8
}

hw.module @Top(in %a: i8) {
  dbg.variable "a", %a : i8
  hw.instance "plain" @Child(signal: %a: i8) -> ()
  %scope = dbg.scope "unit", "SourceUnit"
  hw.instance "u1" @Child(signal: %a: i8) -> () scope %scope
  %alu = dbg.instance "alu" @Alu.debuginfo
  hw.instance "u2" @Child(signal: %a: i8) -> () scope %alu
  %self = dbg.current_scope
  hw.instance "outlined" @Child(signal: %a: i8) -> () scope %self
}

// CHECK: "bindings":[
// CHECK-SAME: "original":"Top","generated":"Top"
// CHECK-SAME: "x":"outlined.signal"
// CHECK-SAME: "plain":{"$inst":"plain","module":"Child"}
// CHECK-SAME: "inline_path":["unit"],"vars":{"x":"u1.signal"}
// CHECK-SAME: "inline_path":["alu"],"vars":{"x":"u2.signal"}

// FLAT-LABEL: hw.module @Top
// FLAT: %[[PLAIN:.*]] = dbg.scope "plain", "Child"
// FLAT: dbg.variable "x", %a scope %[[PLAIN]]
// FLAT: %[[UNIT:.*]] = dbg.scope "unit", "SourceUnit"
// FLAT: dbg.variable "x", %a scope %[[UNIT]]
// FLAT: %[[ALU:.*]] = dbg.instance "alu" @Alu.debuginfo
// FLAT: dbg.variable "x", %a scope %[[ALU]]
// FLAT: %[[HERE:.*]] = dbg.current_scope
// FLAT: dbg.variable "x", %a scope %[[HERE]]

// FLATJSON: "original":"Top","generated":"Top","vars":{"a":"a","x":"a"
// FLATJSON-SAME: "plain":{"$inline":["plain"]}
// FLATJSON-SAME: "unit":{"$inline":["unit"]}
// FLATJSON-SAME: "alu":{"$inline":["alu"]}

// HGLDD: "sig_name":"outlined.signal"
// HGLDD: "sig_name":"u1.signal"
// HGLDD: "sig_name":"u2.signal"
