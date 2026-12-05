// RUN: circt-opt %s --export-verilog -verify-diagnostics | FileCheck %s

// Division and modulo share the precedence of multiplication but do not
// distribute over it, so a divide or modulo on the RHS of a multiply needs
// explicit parentheses: `a * (b / c)` is not `a * b / c`.

// CHECK-LABEL: module MulDivU(
// CHECK: assign o = a * (b / c);
hw.module @MulDivU(in %a: i4, in %b: i4, in %c: i4, out o: i4) {
  %d = comb.divu %b, %c : i4
  %r = comb.mul %a, %d : i4
  hw.output %r : i4
}

// CHECK-LABEL: module MulModU(
// CHECK: assign o = a * (b % c);
hw.module @MulModU(in %a: i4, in %b: i4, in %c: i4, out o: i4) {
  %m = comb.modu %b, %c : i4
  %r = comb.mul %a, %m : i4
  hw.output %r : i4
}

// CHECK-LABEL: module MulDivS(
// CHECK: assign o = a * $signed($signed(b) / $signed(c));
hw.module @MulDivS(in %a: i4, in %b: i4, in %c: i4, out o: i4) {
  %d = comb.divs %b, %c : i4
  %r = comb.mul %a, %d : i4
  hw.output %r : i4
}

// CHECK-LABEL: module MulModS(
// CHECK: assign o = a * $signed($signed(b) % $signed(c));
hw.module @MulModS(in %a: i4, in %b: i4, in %c: i4, out o: i4) {
  %m = comb.mods %b, %c : i4
  %r = comb.mul %a, %m : i4
  hw.output %r : i4
}

// Multiplication still associates with a nested multiply.
// CHECK-LABEL: module MulNested(
// CHECK: assign o = a * b * c;
hw.module @MulNested(in %a: i4, in %b: i4, in %c: i4, out o: i4) {
  %x = comb.mul %b, %c : i4
  %r = comb.mul %a, %x : i4
  hw.output %r : i4
}

// A division on the left-hand side already binds tighter than the multiply.
// CHECK-LABEL: module DivMul(
// CHECK: assign o = b / c * a;
hw.module @DivMul(in %a: i4, in %b: i4, in %c: i4, out o: i4) {
  %d = comb.divu %b, %c : i4
  %r = comb.mul %d, %a : i4
  hw.output %r : i4
}

// A division as the RHS of a modulo was already parenthesized.
// CHECK-LABEL: module DivMod(
// CHECK: assign o = a % (b / c);
hw.module @DivMod(in %a: i4, in %b: i4, in %c: i4, out o: i4) {
  %d = comb.divu %b, %c : i4
  %m = comb.modu %a, %d : i4
  hw.output %m : i4
}

// Parameter expressions follow the same rule.
// CHECK-LABEL: module ParamMulDiv
// CHECK: assign o = ($unsigned(param) / $unsigned(2)) * param;
hw.module @ParamMulDiv<param: i32>(out o: i32) {
  %m = hw.param.value i32 = #hw.param.expr.mul<#hw.param.decl.ref<"param">, #hw.param.expr.divu<#hw.param.decl.ref<"param">, 2>>
  hw.output %m : i32
}

// CHECK-LABEL: module ParamMulMod
// CHECK: assign o = ($unsigned(param) % $unsigned(2)) * param;
hw.module @ParamMulMod<param: i32>(out o: i32) {
  %m = hw.param.value i32 = #hw.param.expr.mul<#hw.param.expr.modu<#hw.param.decl.ref<"param">, 2>, #hw.param.decl.ref<"param">>
  hw.output %m : i32
}

// Two divisions as operands both need parentheses; canonicalization puts the
// higher-arity expression first, so neither order is assumed.
// CHECK-LABEL: module ParamMulTwoDivs
// CHECK: assign o = ($unsigned(other) / $unsigned(3)) * ($unsigned(param) / $unsigned(2));
hw.module @ParamMulTwoDivs<param: i32, other: i32>(out o: i32) {
  %m = hw.param.value i32 = #hw.param.expr.mul<#hw.param.expr.divu<#hw.param.decl.ref<"param">, 2>, #hw.param.expr.divu<#hw.param.decl.ref<"other">, 3>>
  hw.output %m : i32
}

// CHECK-LABEL: module ParamMulMul
// CHECK: assign o = param * param * 2;
hw.module @ParamMulMul<param: i32>(out o: i32) {
  %m = hw.param.value i32 = #hw.param.expr.mul<#hw.param.decl.ref<"param">, #hw.param.expr.mul<#hw.param.decl.ref<"param">, 2>>
  hw.output %m : i32
}
