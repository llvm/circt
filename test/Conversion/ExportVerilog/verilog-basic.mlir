// RUN: circt-opt %s -test-apply-lowering-options='options=emitBindComments' -export-verilog -verify-diagnostics | FileCheck %s --strict-whitespace

sv.macro.decl @SYNTHESIS

// CHECK-LABEL: module inputs_only(
// CHECK-NEXT:   input a,{{.*}}
// CHECK-NEXT:         b
// CHECK-NEXT:  );
hw.module @inputs_only(in %a: i1, in %b: i1) {
  hw.output
}

// CHECK-LABEL: module no_ports();
hw.module @no_ports() {
  hw.output
}

// CHECK-LABEL: module Expressions(
// CHECK-NEXT:    input  [7:0]  in8,
// CHECK-NEXT:    input  [3:0]  in4,
// CHECK-NEXT:    input         clock,
// CHECK-NEXT:    output        out1a,
// CHECK-NEXT:                  out1b,
// CHECK-NEXT:                  out1c,
// CHECK-NEXT:                  out1d,
// CHECK-NEXT:                  out1e,
// CHECK-NEXT:                  out1f,
// CHECK-NEXT:                  out1g,
// CHECK-NEXT:    output [3:0]  out4,
// CHECK-NEXT:                  out4s,
// CHECK-NEXT:    output [15:0] out16,
// CHECK-NEXT:                  out16s,
// CHECK-NEXT:    output [16:0] sext17,
// CHECK-NEXT:    output [1:0]  orvout,
// CHECK-NEXT:    output [7:0]  out_reverse,
// CHECK-NEXT:           [63:0] outTime,
// CHECK-NEXT:           [31:0] outSTime
// CHECK-NEXT:  );
hw.module @Expressions(in %in8: i8, in %in4: i4, in %clock: i1,
  out out1a: i1, out out1b: i1, out out1c: i1,
  out out1d: i1, out out1e: i1, out out1f: i1, out out1g: i1,
  out out4: i4, out out4s: i4, out out16: i16, out out16s: i16,
  out sext17: i17, out orvout: i2, out out_reverse: i8, out outTime: i64, out outSTime:i32) {
  %c1_i4 = hw.constant 1 : i4
  %c2_i4 = hw.constant 2 : i4
  %c3_i4 = hw.constant 3 : i4
  %c-1_i4 = hw.constant -1 : i4
  %c0_i4 = hw.constant 0 : i4
  %false = hw.constant false
  %c0_i2 = hw.constant 0 : i2
  %c0_i5 = hw.constant 0 : i5
  %c0_i6 = hw.constant 0 : i6
  %c0_i10 = hw.constant 0 : i10

  // CHECK: wire [3:0]  _GEN = in4 >> in4;
  %7 = comb.extract %in4 from 2 : (i4) -> i1

  %10 = comb.shru %in4, %in4 : i4

  // CHECK: assign w1 = ~in4;
  %3 = comb.xor %in4, %c-1_i4 : i4

  // CHECK: assign w1 = in4 % 4'h1;
  %4 = comb.modu %in4, %c1_i4 : i4

  // CHECK: assign w1 = {2'h0, in4[1:0]};
  %5 = comb.extract %in4 from 0 : (i4) -> i2

  // CHECK: assign w1 = {2'h0, in4[3:2] | {in4[2], 1'h0}};
  %6 = comb.extract %in4 from 2 : (i4) -> i2
  %8 = comb.concat %7, %false : i1, i1
  %9 = comb.or %6, %8 : i2

  // CHECK: assign w1 = _GEN;
  // CHECK: assign w1 = clock ? (clock ? 4'h1 : 4'h2) : 4'h3;
  // CHECK: assign w1 = clock ? 4'h1 : clock ? 4'h2 : 4'h3;
  %11 = comb.shrs %in4, %in4 : i4
  %12 = comb.concat %false, %in4, %in4 : i1, i4, i4
  %13 = comb.mux %clock, %c1_i4, %c2_i4 : i4
  %14 = comb.mux %clock, %13, %c3_i4 : i4
  %15 = comb.mux %clock, %c2_i4, %c3_i4 : i4
  %16 = comb.mux %clock, %c1_i4, %15 : i4

  // CHECK: assign w1 = {2'h0, in4[3:2] | in4[1:0]};
  %17 = comb.or %6, %5 : i2
  %18 = comb.concat %c0_i2, %in4 : i2, i4

  // CHECK: wire [15:0] w2;
  // CHECK: assign w2 = {6'h0, in4, clock, clock, in4};
  // CHECK: assign w2 = {10'h0, {2'h0, in4} ^ {{..}}2{in4[3]}}, in4} ^ {6{clock}}};
  %tmp = comb.extract %in4 from 3 : (i4) -> i1
  %tmp2 = comb.replicate %tmp : (i1) -> i2
  %19 = comb.concat %tmp2, %in4 : i2, i4
  %20 = comb.replicate %clock : (i1) -> i6
  %21 = comb.xor %18, %19, %20 : i6
  %tmp3 = comb.extract %in4 from 3 : (i4) -> i1
  %22 = comb.concat %tmp3, %in4 : i1, i4
  %23 = comb.sub %c0_i5, %22 : i5
  %25 = comb.concat %c0_i2, %5 : i2, i2
  %26 = comb.concat %c0_i2, %9 : i2, i2
  %27 = comb.concat %c0_i2, %17 : i2, i2

  %w1 = sv.wire : !sv.net<i4>
  %w1_use = sv.read_inout %w1 : !sv.net<i4>

  sv.assign %w1, %3 : !sv.net<i4>, i4
  sv.assign %w1, %4 : !sv.net<i4>, i4
  sv.assign %w1, %25 : !sv.net<i4>, i4
  sv.assign %w1, %26 : !sv.net<i4>, i4
  sv.assign %w1, %10 : !sv.net<i4>, i4
  sv.assign %w1, %14 : !sv.net<i4>, i4
  sv.assign %w1, %16 : !sv.net<i4>, i4
  sv.assign %w1, %27 : !sv.net<i4>, i4
  sv.assign %w1, %10 : !sv.net<i4>, i4

  %29 = comb.concat %c0_i6, %in4, %clock, %clock, %in4 : i6, i4, i1, i1, i4
  %30 = comb.concat %c0_i10, %21 : i10, i6

  %w2 = sv.wire : !sv.net<i16>
  %w2_use = sv.read_inout %w2 : !sv.net<i16>
  sv.assign %w2, %29 : !sv.net<i16>, i16
  sv.assign %w2, %30 : !sv.net<i16>, i16

  %w3 = sv.wire : !sv.net<i16>
  %w3_use = sv.read_inout %w3 : !sv.net<i16>

  // CHECK-DAG: assign out1a = ^in4;
  %p_res = comb.parity %in4 : i4
  // CHECK-DAG: assign out1b = &in4;
  %and_res = comb.icmp eq %in4, %c-1_i4 : i4
  // CHECK-DAG: assign out1c = |in4;
  %or_res = comb.icmp ne %in4, %c0_i4 : i4

  // CHECK-DAG: assign out1d = in4 === 4'h0;
  %cmp3 = comb.icmp ceq %in4, %c0_i4 : i4
  // CHECK-DAG: assign out1e = in4 !== 4'h0;
  %cmp4 = comb.icmp cne %in4, %c0_i4 : i4
  // CHECK-DAG: assign out1f = in4 ==? 4'h0;
  %cmp5 = comb.icmp weq %in4, %c0_i4 : i4
  // CHECK-DAG: assign out1g = in4 !=? 4'h0;
  %cmp6 = comb.icmp wne %in4, %c0_i4 : i4

  // CHECK-DAG: assign out4s = $unsigned($signed(in4) >>> in4);
  // CHECK-DAG: assign sext17 = {w3[15], w3};
  %36 = comb.extract %w3_use from 15 : (i16) -> i1
  %35 = comb.concat %36, %w3_use : i1, i16

  // Variadic with name attribute lowers
  // CHECK-DAG: assign orvout = in4[1:0] | in4[3:2] | in4[2:1];
  %orpre1 = comb.extract %in4 from 0 : (i4) -> i2
  %orpre2 = comb.extract %in4 from 2 : (i4) -> i2
  %orpre3 = comb.extract %in4 from 1 : (i4) -> i2
  %orv = comb.or %orpre1, %orpre2, %orpre3 {sv.namehint = "hintyhint"}: i2

  // Test for comb.reverse
  // CHECK-DAG: assign out_reverse = {<<{in8}};
  %rev8 = comb.reverse %in8 : i8

  // Time system functions
  // CHECK-DAG: assign outTime = $time;
  %time = sv.system.time : i64
  // CHECK-DAG: assign outSTime = $stime;
  %stime = sv.system.stime : i32

  hw.output %p_res, %and_res, %or_res, %cmp3, %cmp4, %cmp5, %cmp6, %w1_use, %11, %w2_use, %w3_use, %35, %orv, %rev8, %time, %stime : i1, i1, i1, i1, i1, i1, i1, i4, i4, i16, i16, i17, i2, i8, i64, i32
}

// Streaming concatenation (`{<<{...}}`) is only valid in assignment-like
// contexts (IEEE 1800 11.4.14.1). Direct assignment can stay inline, while
// uses inside compound expressions must spill to a temporary wire.
// CHECK-LABEL: module ReverseExpr(
hw.module @ReverseExpr(in %a: i8, in %b: i8, in %sel: i1,
                       out out_direct: i8, out out_xor: i8,
                       out out_shrs: i8, out out_mux: i8) {
  // CHECK-DAG: wire [7:0] _GEN = {<<{a}};
  // CHECK-DAG: wire [7:0] _GEN_0 = {<<{a}};
  // CHECK-DAG: wire [7:0] _GEN_1 = {<<{a}};
  // CHECK-DAG: assign out_direct = {<<{a}};
  // CHECK-DAG: assign out_xor = _GEN ^ b;
  // CHECK-DAG: assign out_shrs = $unsigned($signed(_GEN_0) >>> b);
  // CHECK-DAG: assign out_mux = sel ? _GEN_1 : b;
  %r_direct = comb.reverse %a : i8
  %r_xor_in = comb.reverse %a : i8
  %xor = comb.xor %r_xor_in, %b : i8
  %r_shrs_in = comb.reverse %a : i8
  %shrs = comb.shrs %r_shrs_in, %b : i8
  %r_mux_in = comb.reverse %a : i8
  %mux = comb.mux %sel, %r_mux_in, %b : i8
  hw.output %r_direct, %xor, %shrs, %mux : i8, i8, i8, i8
}

// CHECK-LABEL: module Precedence(
hw.module @Precedence(in %a: i4, in %b: i4, in %c: i4, out out1: i1, out out: i10) {
  %false = hw.constant false
  %c0_i2 = hw.constant 0 : i2
  %c0_i4 = hw.constant 0 : i4
  %c0_i5 = hw.constant 0 : i5
  %c0_i3 = hw.constant 0 : i3
  %c0_i6 = hw.constant 0 : i6
  %_out1_output = sv.wire  : !sv.net<i1>
  %_out_output = sv.wire  : !sv.net<i10>

  // CHECK: wire [4:0] _zext_b = {1'h0, b};
  // CHECK: wire [4:0] _GEN = _zext_b + {1'h0, c};
  // CHECK: wire [5:0] _zext_a = {2'h0, a};
  // CHECK: wire [5:0] _GEN_0 = {1'h0, _GEN};
  // CHECK: assign _out_output = {4'h0, _zext_a + _GEN_0};
  // CHECK: wire [4:0] _GEN_1 = {1'h0, a} + _zext_b;
  // CHECK: assign _out_output = {4'h0, {1'h0, _GEN_1} - {2'h0, c}};
  // CHECK: assign _out_output = {4'h0, _zext_a - _GEN_0};
  // CHECK: wire [7:0] _zext_b_0 = {4'h0, b};
  // CHECK: wire [8:0] _zext_a_0 = {5'h0, a};
  // CHECK: assign _out_output = {1'h0, _zext_a_0 + {1'h0, _zext_b_0 * {4'h0, c}}};
  // CHECK: wire [8:0] _zext_c = {5'h0, c};
  // CHECK: assign _out_output = {1'h0, {1'h0, {4'h0, a} * _zext_b_0} + _zext_c};
  // CHECK: assign _out_output = {1'h0, {4'h0, _GEN_1} * _zext_c};
  // CHECK: assign _out_output = {1'h0, _zext_a_0 * {4'h0, _GEN}};
  // CHECK: assign _out_output = {5'h0, _GEN_1} * {5'h0, _GEN};
  // CHECK: assign _out1_output = ^_GEN;
  // CHECK: assign _out1_output = b < c | b > c;
  // CHECK: assign _out_output = {6'h0, (b ^ c) & {3'h0, _out1_output}};
  // CHECK: assign _out_output = {2'h0, _out_output[9:2]};
  // CHECK: assign _out1_output = _out_output < {6'h0, a};
  %0 = comb.concat %false, %b : i1, i4
  %1 = comb.concat %false, %c : i1, i4
  %2 = comb.add %0, %1 : i5
  %3 = comb.concat %c0_i2, %a : i2, i4
  %4 = comb.concat %false, %2 : i1, i5
  %5 = comb.add %3, %4 : i6
  %6 = comb.concat %c0_i4, %5 : i4, i6
  sv.assign %_out_output, %6 : !sv.net<i10>, i10
  %7 = comb.concat %false, %a : i1, i4
  %8 = comb.add %7, %0 : i5
  %9 = comb.concat %false, %8 : i1, i5
  %10 = comb.concat %c0_i2, %c : i2, i4
  %11 = comb.sub %9, %10 : i6
  %12 = comb.concat %c0_i4, %11 : i4, i6
  sv.assign %_out_output, %12 : !sv.net<i10>, i10
  %13 = comb.sub %3, %4 : i6
  %14 = comb.concat %c0_i4, %13 : i4, i6
  sv.assign %_out_output, %14 : !sv.net<i10>, i10
  %15 = comb.concat %c0_i4, %b : i4, i4
  %16 = comb.concat %c0_i4, %c : i4, i4
  %17 = comb.mul %15, %16 : i8
  %18 = comb.concat %c0_i5, %a : i5, i4
  %19 = comb.concat %false, %17 : i1, i8
  %20 = comb.add %18, %19 : i9
  %21 = comb.concat %false, %20 : i1, i9
  sv.assign %_out_output, %21 : !sv.net<i10>, i10
  %22 = comb.concat %c0_i4, %a : i4, i4
  %23 = comb.mul %22, %15 : i8
  %24 = comb.concat %false, %23 : i1, i8
  %25 = comb.concat %c0_i5, %c : i5, i4
  %26 = comb.add %24, %25 : i9
  %27 = comb.concat %false, %26 : i1, i9
  sv.assign %_out_output, %27 : !sv.net<i10>, i10
  %28 = comb.concat %c0_i4, %8 : i4, i5
  %29 = comb.mul %28, %25 : i9
  %30 = comb.concat %false, %29 : i1, i9
  sv.assign %_out_output, %30 : !sv.net<i10>, i10
  %31 = comb.concat %c0_i4, %2 : i4, i5
  %32 = comb.mul %18, %31 : i9
  %33 = comb.concat %false, %32 : i1, i9
  sv.assign %_out_output, %33 : !sv.net<i10>, i10
  %34 = comb.concat %c0_i5, %8 : i5, i5
  %35 = comb.concat %c0_i5, %2 : i5, i5
  %36 = comb.mul %34, %35 : i10
  sv.assign %_out_output, %36 : !sv.net<i10>, i10
  %37 = comb.parity %2 : i5
  sv.assign %_out1_output, %37 : !sv.net<i1>, i1
  %38 = comb.icmp ult %b, %c : i4
  %39 = comb.icmp ugt %b, %c : i4
  %40 = comb.or %38, %39 : i1
  sv.assign %_out1_output, %40 : !sv.net<i1>, i1
  %41 = comb.xor %b, %c : i4
  %42 = sv.read_inout %_out1_output : !sv.net<i1>
  %43 = comb.concat %c0_i3, %42 : i3, i1
  %44 = comb.and %41, %43 : i4
  %45 = comb.concat %c0_i6, %44 : i6, i4
  sv.assign %_out_output, %45 : !sv.net<i10>, i10
  %46 = sv.read_inout %_out_output : !sv.net<i10>
  %47 = comb.extract %46 from 2 : (i10) -> i8
  %48 = comb.concat %c0_i2, %47 : i2, i8
  sv.assign %_out_output, %48 : !sv.net<i10>, i10
  %49 = comb.concat %c0_i6, %a : i6, i4
  %50 = comb.icmp ult %46, %49 : i10
  sv.assign %_out1_output, %50 : !sv.net<i1>, i1
  hw.output %42, %46 : i1, i10
}

// CHECK-LABEL: module CmpSign(
hw.module @CmpSign(in %a: i4, in %b: i4, in %c: i4, in %d: i4,
  out o0: i1, out o1: i1, out o2: i1, out o3: i1,
  out o4: i1, out o5: i1, out o6: i1, out o7: i1,
  out o8: i1, out o9: i1, out o10: i1, out o11: i1,
  out o12: i1, out o13: i1, out o14: i1, out o15: i1) {
  // CHECK: assign o0 = a < b;
  %0 = comb.icmp ult %a, %b : i4
  // CHECK-NEXT: assign o1 = $signed(c) < $signed(d);
  %1 = comb.icmp slt %c, %d : i4
  // CHECK-NEXT: assign o2 = $signed(a) < $signed(b);
  %2 = comb.icmp slt %a, %b : i4
  // CHECK-NEXT: assign o3 = a <= b;
  %3 = comb.icmp ule %a, %b : i4
  // CHECK-NEXT: assign o4 = $signed(c) <= $signed(d);
  %4 = comb.icmp sle %c, %d : i4
  // CHECK-NEXT: assign o5 = $signed(a) <= $signed(b);
  %5 = comb.icmp sle %a, %b : i4
  // CHECK-NEXT: assign o6 = a > b;
  %6 = comb.icmp ugt %a, %b : i4
  // CHECK-NEXT: assign o7 = $signed(c) > $signed(d);
  %7 = comb.icmp sgt %c, %d : i4
  // CHECK-NEXT: assign o8 = $signed(a) > $signed(b);
  %8 = comb.icmp sgt %a, %b : i4
  // CHECK-NEXT: assign o9 = a >= b;
  %9 = comb.icmp uge %a, %b : i4
  // CHECK-NEXT: assign o10 = $signed(c) >= $signed(d);
  // CHECK-NEXT: assign o11 = $signed(a) >= $signed(b);
  %10 = comb.icmp sge %c, %d : i4
  %11 = comb.icmp sge %a, %b : i4
  // CHECK-NEXT: assign o12 = a == b;
  %12 = comb.icmp eq %a, %b : i4
  // CHECK-NEXT: assign o13 = c == d;
  %13 = comb.icmp eq %c, %d : i4
  // CHECK-NEXT: assign o14 = a != b;
  %14 = comb.icmp ne %a, %b : i4
  // CHECK-NEXT: assign o15 = c != d;
  %15 = comb.icmp ne %c, %d : i4

  hw.output %0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
}

// CHECK-LABEL: module Wires(
hw.hierpath @myWirePath [@Wires::@myWire]
hw.module @Wires(in %a: i4, out x: i4, out y: i4) {
  // CHECK-DAG: wire [3:0] wire1 = a;
  // CHECK-DAG: assign x = wire1;
  %wire1 = hw.wire %a : i4

  // Use before def
  // CHECK-DAG: wire [3:0] wire2 = wire1;
  // CHECK-DAG: assign y = wire2 * wire2;
  %0 = comb.mul %wire2, %wire2 : i4
  %wire2 = hw.wire %wire1 : i4

  // Nested use before def
  // CHECK-DAG: wire [3:0] wire4 = a;
  sv.always {
    // CHECK-DAG: logic [3:0] wire3 = a;
    %wire3 = hw.wire %a : i4
    // CHECK-DAG: assert(wire3 == wire4);
    %1 = comb.icmp eq %wire3, %wire4 : i4
    sv.assert %1, immediate
  }
  %wire4 = hw.wire %a : i4

  // Inner symbol references
  // CHECK-DAG: wire [3:0] wire5 = a;
  // CHECK-DAG: symRef1(wire5);
  // CHECK-DAG: symRef2(Wires.wire5);
  %wire5 = hw.wire %a sym @myWire : i4
  sv.verbatim "symRef1({{0}});" {symbols = [#hw.innerNameRef<@Wires::@myWire>]}
  %2 = sv.xmr.ref @myWirePath : !sv.net<i4>
  %3 = sv.read_inout %2 : !sv.net<i4>
  sv.verbatim "symRef2({{0}});"(%3) : i4

  hw.output %wire1, %0 : i4, i4
}

// CHECK-LABEL: module Vars(
hw.hierpath @myVarPath [@Vars::@myVar]
hw.module @Vars() {
  // sv.var with an inner symbol is a valid XMR target
  // CHECK: var logic [3:0] v;
  // CHECK: symRef1(Vars.v);
  %v = sv.var sym @myVar : !sv.var<i4>
  %xmr = sv.xmr.ref @myVarPath : !sv.var<i4>
  %value = sv.read_inout %xmr : !sv.var<i4>
  sv.verbatim "symRef1({{0}});"(%value) : i4
}

// CHECK-LABEL: module MultiUseExpr
hw.module @MultiUseExpr(in %a: i4, out b0: i1, out b1: i1, out b2: i1, out b3: i1, out b4: i2) {
  %false = hw.constant false
  %c1_i5 = hw.constant 1 : i5
  %c-1_i5 = hw.constant -1 : i5
  %c-1_i4 = hw.constant -1 : i4

  // CHECK: wire {{ *}}_GEN = ^a;
  %0 = comb.parity %a : i4
  // CHECK-NEXT: wire [4:0] _GEN_0 = {1'h0, a} << 5'h1;
  %1 = comb.concat %false, %a : i1, i4
  %2 = comb.shl %1, %c1_i5 : i5

  // CHECK-NEXT: wire [3:0] _not_a = ~a;
  // CHECK-NEXT: assign b0 = _GEN;
  // CHECK-NEXT: assign b1 = ^_GEN;
  // CHECK-NEXT: assign b2 = &_GEN_0;
  // CHECK-NEXT: assign b3 = ^_GEN_0;
  // CHECK-NEXT: assign b4 = _not_a[3:2];
  %3 = comb.parity %0 : i1
  %4 = comb.icmp eq %2, %c-1_i5 : i5
  %5 = comb.parity %2 : i5
  %6 = comb.xor %a, %c-1_i4 : i4
  %7 = comb.extract %6 from 2 : (i4) -> i2
  hw.output %0, %3, %4, %5, %7 : i1, i1, i1, i1, i2
}

// CHECK-LABEL: module SimpleConstPrint(
// CHECK-NEXT:    input  [3:0] in4,
// CHECK-NEXT:    output [3:0] out4
// CHECK-NEXT: );
// CHECK:  wire [3:0] w = 4'h1;
// CHECK:  assign out4 = in4 + 4'h1;
// CHECK-NEXT: endmodule
hw.module @SimpleConstPrint(in %in4: i4, out out4: i4) {
  %w = sv.wire : !sv.net<i4>
  %c1_i4 = hw.constant 1 : i4
  sv.assign %w, %c1_i4 : !sv.net<i4>, i4
  %1 = comb.add %in4, %c1_i4 : i4
  hw.output %1 : i4
}

// Use constants, don't fold them into wires
// CHECK-LABEL: module SimpleConstPrintReset(
// CHECK:  q <= 4'h1;
hw.module @SimpleConstPrintReset(in %clock: i1, in %reset: i1, in %in4: i4) {
  %w = sv.wire : !sv.net<i4>
  %q = sv.var : !sv.var<i4>
  %c1_i4 = hw.constant 1 : i4
  sv.assign %w, %c1_i4 : !sv.net<i4>, i4
  sv.always posedge %clock, posedge %reset {
    sv.if %reset {
        sv.passign %q, %c1_i4 : !sv.var<i4>, i4
      } else {
        sv.passign %q, %in4 : !sv.var<i4>, i4
      }
    }
    hw.output

}

// CHECK-LABEL: module InlineDeclAssignment
hw.module @InlineDeclAssignment(in %a: i1) {
  // CHECK: wire b = a;
  %b = sv.wire : !sv.net<i1>
  sv.assign %b, %a : !sv.net<i1>, i1

  // CHECK: wire c = a + a;
  %0 = comb.add %a, %a : i1
  %c = sv.wire : !sv.net<i1>
  sv.assign %c, %0 : !sv.net<i1>, i1
}

sv.macro.decl @foo
sv.macro.decl @bar

// CHECK-LABEL: module ordered_region
// CHECK-NEXT: input a
// CHECK-NEXT: );
// CHECK-EMPTY:
hw.module @ordered_region(in %a: i1) {
  sv.ordered {
    // CHECK-NEXT: `ifdef foo
    sv.ifdef @foo {
      // CHECK-NEXT: wire_0 = a;
      %wire = sv.wire : !sv.net<i1>
      sv.assign %wire, %a : !sv.net<i1>, i1
    }
    // CHECK-NEXT: `endif
    // CHECK-NEXT: `ifdef bar
    sv.ifdef @bar {
      // CHECK-NEXT: wire_1 = a;
      %wire = sv.wire : !sv.net<i1>
      sv.assign %wire, %a : !sv.net<i1>, i1
    }
    // CHECK-NEXT: `endif
  }
}


hw.module.extern @MyExtModule(in %in: i8, out out: i1) attributes {verilogName = "FooExtModule"}
hw.module.extern @AParameterizedExtModule<CFG: none>(in %in: i8, out out: i1)

// CHECK-LABEL: module ExternMods
hw.module @ExternMods(in %a_in: i8) {
  // CHECK: AParameterizedExtModule #(
  // CHECK:   .CFG(FOO)
  // CHECK: ) xyz2
  hw.instance "xyz2" @AParameterizedExtModule<CFG: none = #hw.param.verbatim<"FOO">>(in: %a_in: i8) -> (out: i1)
  // CHECK: AParameterizedExtModule #(
  // CHECK:   .CFG("STRING")
  // CHECK: ) xyz3
  hw.instance "xyz3" @AParameterizedExtModule<CFG: none = #hw.param.verbatim<"\"STRING\"">>(in: %a_in: i8) -> (out: i1)
  // CHECK: AParameterizedExtModule #(
  // CHECK:   .CFG()
  // CHECK: ) xyz4
  hw.instance "xyz4" @AParameterizedExtModule<CFG: none = #hw.param.verbatim<"">>(in: %a_in: i8) -> (out: i1)
}

hw.module.extern @MyParameterizedExtModule<DEFAULT: i32, DEPTH: f64, FORMAT: none,
     WIDTH: i8>(in %in: i8, out out: i1)

// CHECK-LABEL: module UseInstances
hw.module @UseInstances(in %a_in: i8, out a_out1: i1, out a_out2: i1) {
  // CHECK: FooExtModule xyz (
  // CHECK:   .in  (a_in),
  // CHECK:   .out (a_out1)
  // CHECK: );
  // CHECK: MyParameterizedExtModule #(
  // CHECK:   .DEFAULT(0),
  // CHECK:   .DEPTH(3.500000e+00),
  // CHECK:   .FORMAT("xyz_timeout=%d\n"),
  // CHECK:   .WIDTH(32)
  // CHECK: ) xyz2 (
  // CHECK:   .in  (a_in),
  // CHECK:   .out (a_out2)
  // CHECK: );
  %xyz.out = hw.instance "xyz" @MyExtModule(in: %a_in: i8) -> (out: i1)
  %xyz2.out = hw.instance "xyz2" @MyParameterizedExtModule<
     DEFAULT: i32 = 0, DEPTH: f64 = 3.500000e+00, FORMAT: none = "xyz_timeout=%d\0A",
     WIDTH: i8 = 32
  >(in: %a_in: i8) -> (out: i1)
  hw.output %xyz.out, %xyz2.out : i1, i1
}

// CHECK-LABEL: module ArrayParams
hw.module @ArrayParams<param: i32>(
  in %arr: !hw.array<#hw.param.decl.ref<"param"> x i8>,
  in %uarr: !hw.uarray<#hw.param.decl.ref<"param"> x i8>) {}
// CHECK:        #(parameter /*integer*/ param) (
// CHECK:        input [param - 64'd1:0][7:0] arr,
// CHECK:        input [7:0]                  uarr[0:param - 64'd1]
// CHECK:      );
// CHECK:     endmodule

// CHECK-LABEL: module ArrayParamsInst();
hw.module @ArrayParamsInst() {
  %arr = hw.aggregate_constant [1 : i8, 2 : i8] : !hw.array<2 x i8>
  %uarr = hw.aggregate_constant [1 : i8, 2 : i8] : !hw.uarray<2 x i8>
  hw.instance "arrays" @ArrayParams<param: i32 = 2>(
    arr: %arr : !hw.array<2 x i8>,
    uarr: %uarr : !hw.uarray<2 x i8>) -> ()
}
// CHECK:       wire [1:0][7:0] [[G0:_.*]] = '{8'h1, 8'h2};
// CHECK:       wire [7:0]      [[G1:_.*]][0:1];
// CHECK:       assign [[G1]] = '{8'h1, 8'h2};
// CHECK:       ArrayParams #(
// CHECK:         .param(2)
// CHECK:       ) arrays (
// CHECK:         .arr  ([[G0]]),
// CHECK:         .uarr ([[G1]])
// CHECK:       );
// CHECK:     endmodule

// Instantiate a parametric module using parameters from its parent module
hw.module.extern @ExternParametricWidth<width: i32>
  (in %in: !hw.int<#hw.param.decl.ref<"width">>, out out: !hw.int<#hw.param.decl.ref<"width">>)
// CHECK-LABEL: module NestedParameterUsage
hw.module @NestedParameterUsage<param: i32>(
  in %in: !hw.int<#hw.param.decl.ref<"param">>, out out: !hw.int<#hw.param.decl.ref<"param">>) {
  // CHECK: #(parameter /*integer*/ param) (
  // CHECK: input  [param - 1:0] in,
  // CHECK: output [param - 1:0] out
  // CHECK: );
  // CHECK: ExternParametricWidth #(
  // CHECK:   .width(param)
  // CHECK: ) externWidth (
  // CHECK:   .in  (in),
  // CHECK:   .out (out)
  // CHECK: );
  // CHECK: endmodule
  %externWidth.out = hw.instance "externWidth"
    @ExternParametricWidth<width: i32 = #hw.param.decl.ref<"param">>(
      in: %in : !hw.int<#hw.param.decl.ref<"param">>) -> (out: !hw.int<#hw.param.decl.ref<"param">>)
  hw.output %externWidth.out : !hw.int<#hw.param.decl.ref<"param">>
}

// CHECK-LABEL: module Stop(
hw.module @Stop(in %clock: i1, in %reset: i1) {
  // CHECK: always @(posedge clock) begin
  // CHECK:   `ifndef SYNTHESIS
  // CHECK:     if (`STOP_COND_ & reset)
  // CHECK:       $fatal;
  // CHECK:   `endif
  // CHECK: end // always @(posedge)
  sv.always posedge %clock  {
    sv.ifdef.procedural @SYNTHESIS {
    } else  {
      %0 = sv.verbatim.expr "`STOP_COND_" : () -> i1
      %1 = comb.and %0, %reset : i1
      sv.if %1  {
        sv.fatal.procedural 1
      }
    }
  }
  hw.output
}

sv.macro.decl @PRINTF_COND_

// CHECK-LABEL: module Print
hw.module @Print(in %clock: i1, in %reset: i1, in %a: i4, in %b: i4) {
  %fd = hw.constant 0x80000002 : i32
  %false = hw.constant false
  %c1_i5 = hw.constant 1 : i5

  // CHECK: always @(posedge clock) begin
  // CHECK:   if ((`PRINTF_COND_) & reset)
  // CHECK:     $fwrite(32'h80000002, "Hi %x %x\n", {1'h0, a} << 5'h1, b);
  // CHECK: end // always @(posedge)
  %0 = comb.concat %false, %a : i1, i4
  %1 = comb.shl %0, %c1_i5 : i5
  sv.always posedge %clock  {
    %2 = sv.macro.ref.expr @PRINTF_COND_() : () -> i1
    %3 = comb.and %2, %reset : i1
    sv.if %3  {
      sv.fwrite %fd, "Hi %x %x\0A"(%1, %b) : i5, i4
    }
  }
  hw.output
}

// CHECK-LABEL: module ReadMem()
hw.module @ReadMem() {
  // CHECK:      var logic [31:0] mem[0:7];
  %mem = sv.var sym @mem : !sv.var<!hw.uarray<8xi32>>
  // CHECK-NEXT: initial begin
  // CHECK-NEXT:   $readmemb("file1.txt", mem);
  // CHECK-NEXT:   $readmemh("file2.txt", mem);
  // CHECK-NEXT: end
  sv.initial {
    sv.readmem %mem, "file1.txt", MemBaseBin : !sv.var<!hw.uarray<8xi32>>
    sv.readmem %mem, "file2.txt", MemBaseHex : !sv.var<!hw.uarray<8xi32>>
  }

}

// CHECK: module ReadMemXMR()
hw.hierpath @ReadMemXMRPath  [@ReadMem::@mem]
hw.module @ReadMemXMR() {
  hw.instance "ReadMem" sym @ReadMem_sym @ReadMem() -> ()
  // CHECK:      initial
  // CHECK-NEXT:   $readmemb("file3.txt", ReadMem.mem)
  sv.initial {
    %xmr = sv.xmr.ref @ReadMemXMRPath {} : !sv.var<!hw.uarray<8xi32>>
    sv.readmem %xmr, "file3.txt", MemBaseBin : !sv.var<!hw.uarray<8xi32>>
  }
}

hw.hierpath @ReadMem_path [@ReadMemXMRHierPath::@ReadMemXMR_sym, @ReadMemXMR::@ReadMem_sym, @ReadMem::@mem]
// CHECK: module ReadMemXMRHierPath()
hw.module @ReadMemXMRHierPath() {
  hw.instance "ReadMemXMR" sym @ReadMemXMR_sym @ReadMemXMR() -> ()
  // CHECK:      initial
  // CHECK-NEXT:   $readmemb("file4.txt", ReadMemXMRHierPath.ReadMemXMR.ReadMem.mem)
  sv.initial {
    %xmr = sv.xmr.ref @ReadMem_path : !sv.var<!hw.uarray<8xi32>>
    sv.readmem %xmr, "file4.txt", MemBaseBin : !sv.var<!hw.uarray<8xi32>>
  }
}

// CHECK: // VERB: hierpath ReadMemXMR|ReadMem|mem
sv.verbatim "// VERB: hierpath {{0:|}}" {symbols = [@ReadMem_path]}

// CHECK-LABEL: module UninitReg1(
hw.module @UninitReg1(in %clock: i1, in %reset: i1, in %cond: i1, in %value: i2) {
  %c-1_i2 = hw.constant -1 : i2
  %count = sv.var  : !sv.var<i2>

  // CHECK: always_ff @(posedge clock)
  // CHECK-NEXT:   count <= ~{2{reset}} & (cond ? value : count);

  %0 = sv.read_inout %count : !sv.var<i2>
  %1 = comb.mux %cond, %value, %0 : i2
  %2 = comb.replicate %reset : (i1) -> i2
  %3 = comb.xor %2, %c-1_i2 : i2
  %4 = comb.and %3, %1 : i2
  sv.alwaysff(posedge %clock)  {
    sv.passign %count, %4 : !sv.var<i2>, i2
  }
  hw.output
}

// https://github.com/llvm/circt/issues/2168
// CHECK-LABEL: module shrs_parens(
hw.module @shrs_parens(in %a: i18, in %b: i18, in %c: i1, out o: i18) {
  // CHECK: assign o = a + $signed($signed(b) >>> c);
  %c0_i17 = hw.constant 0 : i17
  %0 = comb.concat %c0_i17, %c : i17, i1
  %1 = comb.shrs %b, %0 : i18
  %2 = comb.add %a, %1 : i18
  hw.output %2 : i18
}

// https://github.com/llvm/circt/issues/755
// CHECK-LABEL: module UnaryParensIssue755(
// CHECK: assign b = |(~a);
hw.module @UnaryParensIssue755(in %a: i8, out b: i1) {
  %c-1_i8 = hw.constant -1 : i8
  %c0_i8 = hw.constant 0 : i8
  %0 = comb.xor %a, %c-1_i8 : i8
  %1 = comb.icmp ne %0, %c0_i8 : i8
  hw.output %1 : i1
}

// Inner name references to ports which are renamed to avoid collisions with
// reserved Verilog keywords.
hw.module.extern @VerbatimModuleExtern(in %foo: i1 {hw.exportPort = #hw<innerSym@symA>}, out bar: i1 {hw.exportPort = #hw<innerSym@symB>})
// CHECK-LABEL: module VerbatimModule(
// CHECK-NEXT:    input  signed_0
// CHECK-NEXT:    output unsigned_0
hw.module @VerbatimModule(in %signed: i1 {hw.exportPort = #hw<innerSym@symA>}, out unsigned: i1 {hw.exportPort = #hw<innerSym@symB>}) {
  %parameter = sv.wire sym @symC : !sv.net<i4>
  %localparam = sv.var sym @symD : !sv.var<i4>
  %shortint = sv.interface.instance sym @symE : !sv.interface<@Interface>
  // CHECK: wire      [3:0] parameter_0;
  // CHECK: var logic [3:0] localparam_0;
  // CHECK: Interface shortint_0();
  hw.output %signed : i1
}
sv.verbatim "VERB: module symA `{{0}}`" {symbols = [#hw.innerNameRef<@VerbatimModule::@symA>]}
sv.verbatim "VERB: module symB `{{0}}`" {symbols = [#hw.innerNameRef<@VerbatimModule::@symB>]}
sv.verbatim "VERB: module symC `{{0}}`" {symbols = [#hw.innerNameRef<@VerbatimModule::@symC>]}
sv.verbatim "VERB: module symD `{{0}}`" {symbols = [#hw.innerNameRef<@VerbatimModule::@symD>]}
sv.verbatim "VERB: module symE `{{0}}`" {symbols = [#hw.innerNameRef<@VerbatimModule::@symE>]}
sv.verbatim "VERB: module.extern symA `{{0}}`" {symbols = [#hw.innerNameRef<@VerbatimModuleExtern::@symA>]}
sv.verbatim "VERB: module.extern symB `{{0}}`" {symbols = [#hw.innerNameRef<@VerbatimModuleExtern::@symB>]}
// CHECK: VERB: module symA `signed_0`
// CHECK: VERB: module symB `unsigned_0`
// CHECK: VERB: module symC `parameter_0`
// CHECK: VERB: module symD `localparam_0`
// CHECK: VERB: module symE `shortint_0`
// CHECK: VERB: module.extern symA `foo`
// CHECK: VERB: module.extern symB `bar`


// Should be able to nest interpolated symbols in extra braces
hw.module @CheckNestedBracesSymbol() { hw.output }
sv.verbatim "{{0}} {{{0}}}" {symbols = [@CheckNestedBracesSymbol]}
// CHECK-LABEL: module CheckNestedBracesSymbol();
// CHECK: CheckNestedBracesSymbol {CheckNestedBracesSymbol}


sv.bind #hw.innerNameRef<@BindEmission::@__BindEmissionInstance__> {output_file = #hw.output_file<"BindTest/BindEmissionInstance.sv", excludeFromFileList>}
// CHECK-LABEL: module BindEmissionInstance()
hw.module @BindEmissionInstance() {
  hw.output
}
// CHECK-LABEL: module BindEmission()
hw.module @BindEmission() {
  // CHECK-NEXT: /* This instance is elsewhere emitted as a bind statement
  // CHECK-NEXT:    BindEmissionInstance BindEmissionInstance ();
  // CHECK-NEXT: */
  hw.instance "BindEmissionInstance" sym @__BindEmissionInstance__ @BindEmissionInstance() -> ()  {doNotPrint}
  hw.output
}

// Check for instance name matching module name
sv.bind #hw.innerNameRef<@BindEmission2::@BindEmissionInstance> {output_file = #hw.output_file<"BindTest/BindEmissionInstance2.sv", excludeFromFileList>}
// CHECK-LABEL: module BindEmission2()
hw.module @BindEmission2() {
  // CHECK-NEXT: /* This instance is elsewhere emitted as a bind statement
  // CHECK-NEXT:    BindEmissionInstance BindEmissionInstance ();
  // CHECK-NEXT: */
  hw.instance "BindEmissionInstance" sym @BindEmissionInstance @BindEmissionInstance() -> ()  {doNotPrint}
  hw.output
}

hw.module @rename_port(in %r: i1 {hw.verilogName = "w"}) {
// CHECK-LABEL: module rename_port
// CHECK:  input w
// CHECK:  wire [3:0] w_0;
    %w = sv.wire : !sv.net<i4>
    hw.output
}

hw.module @bind_rename_port(in %.io_req_ready.output: i1, in %reset: i1 { hw.verilogName = "resetSignalName" }, in %clock: i1) {
  // CHECK-LABEL: module bind_rename_port
  // CHECK-NEXT: input _io_req_ready_output,
  // CHECK-NEXT:       resetSignalName,
  // CHECK-NEXT:       clock
  hw.output
}

// CHECK-LABEL: module SiFive_MulDiv
hw.module @SiFive_MulDiv(in %clock: i1, in %reset: i1, out io_req_ready: i1) {
  %false = hw.constant false
  hw.instance "InvisibleBind_assert" sym @__ETC_SiFive_MulDiv_assert @bind_rename_port(".io_req_ready.output": %false: i1, reset: %reset: i1, clock: %clock: i1) -> () {doNotPrint}
  hw.output %false : i1
  //      CHECK: bind_rename_port InvisibleBind_assert (
  // CHECK-NEXT:   ._io_req_ready_output (1'h0),
  // CHECK-NEXT:   .resetSignalName      (reset),
  // CHECK-NEXT:   .clock                (clock)
  // CHECK-NEXT: );
}

emit.file "BindTest/BindInterface.sv" {
  sv.bind.interface <@BindInterface::@__Interface__>
}

sv.interface @Interface {
  sv.interface.signal @a : i1
  sv.interface.signal @b : i1
}

hw.module.extern @W422_Bar(out clock: i1, out reset: i1)

hw.module.extern @W422_Baz(out q: i1)

// CHECK-LABEL: module W422_Foo
// CHECK-NOT: GEN
hw.module @W422_Foo() {
  %false = hw.constant false
  %bar.clock, %bar.reset = hw.instance "bar" @W422_Bar() -> (clock: i1, reset: i1)
  %baz.q = hw.instance "baz" @W422_Baz() -> (q: i1)
  %q = sv.var sym @__q__  : !sv.var<i1>
  sv.always posedge %bar.clock, posedge %bar.reset {
    sv.if %bar.reset {
      sv.passign %q, %false : !sv.var<i1>, i1
    } else {
      sv.passign %q, %baz.q : !sv.var<i1>, i1
    }
  }
  hw.output
}

sv.macro.decl @MacroWithoutVerilogName
sv.macro.decl @MacroWithVerilogName["A"]
// CHECK-LABEL: module ModuleUsingMacroWithVerilogName(
hw.module @ModuleUsingMacroWithVerilogName(in %a : i1) {
  // CHECK: `ifdef MacroWithoutVerilogName
  sv.ifdef @MacroWithoutVerilogName {
    %b = hw.wire %a : i1
  }
  // CHECK: `ifdef A
  sv.ifdef @MacroWithVerilogName {
    %b = hw.wire %a : i1
  }
}

// CHECK-LABEL: module PrecedenceEqualityRelational(
// CHECK-NEXT:   input  [3:0] a,{{.*}}
// CHECK-NEXT:                b,{{.*}}
// CHECK-NEXT:   input        c,{{.*}}
// CHECK-NEXT:   output       out_eq,{{.*}}
// CHECK-NEXT:                out_ne,{{.*}}
// CHECK-NEXT:                out_ceq,{{.*}}
// CHECK-NEXT:                out_cne,{{.*}}
// CHECK-NEXT:                out_weq,{{.*}}
// CHECK-NEXT:                out_wne{{.*}}
// CHECK-NEXT:  );
// CHECK-DAG:     assign out_eq = (a == b) < c;
// CHECK-DAG:     assign out_ne = (a != b) < c;
// CHECK-DAG:     assign out_ceq = (a === b) < c;
// CHECK-DAG:     assign out_cne = (a !== b) < c;
// CHECK-DAG:     assign out_weq = (a ==? b) < c;
// CHECK-DAG:     assign out_wne = (a !=? b) < c;
// CHECK-NEXT:  endmodule
hw.module @PrecedenceEqualityRelational(in %a: i4, in %b: i4, in %c: i1,
  out out_eq: i1, out out_ne: i1, out out_ceq: i1, out out_cne: i1, out out_weq: i1, out out_wne: i1) {
  %eq = comb.icmp eq %a, %b : i4
  %out_eq = comb.icmp ult %eq, %c : i1

  %ne = comb.icmp ne %a, %b : i4
  %out_ne = comb.icmp ult %ne, %c : i1

  %ceq = comb.icmp ceq %a, %b : i4
  %out_ceq = comb.icmp ult %ceq, %c : i1

  %cne = comb.icmp cne %a, %b : i4
  %out_cne = comb.icmp ult %cne, %c : i1

  %weq = comb.icmp weq %a, %b : i4
  %out_weq = comb.icmp ult %weq, %c : i1

  %wne = comb.icmp wne %a, %b : i4
  %out_wne = comb.icmp ult %wne, %c : i1

  hw.output %out_eq, %out_ne, %out_ceq, %out_cne, %out_weq, %out_wne : i1, i1, i1, i1, i1, i1
}

hw.module @BindInterface() {
  %bar = sv.interface.instance sym @__Interface__ {doNotPrint} : !sv.interface<@Interface>
  hw.output
}

// CHECK-LABEL: FILE "BindTest{{[/\]}}BindEmissionInstance.sv"
// CHECK: bind BindEmission BindEmissionInstance BindEmissionInstance ();

// CHECK-LABEL: FILE "BindTest{{[/\]}}BindInterface.sv"
// CHECK: bind BindInterface Interface bar (.*);

sv.bind #hw.innerNameRef<@SiFive_MulDiv::@__ETC_SiFive_MulDiv_assert>
// CHECK-LABEL: bind SiFive_MulDiv bind_rename_port InvisibleBind_assert
// CHECK-NEXT:  ._io_req_ready_output (1'h0)
// CHECK-NEXT:  .resetSignalName      (reset),
// CHECK-NEXT:  .clock                (clock)

// CHECK: `include "foo/bar"
sv.include local "foo/bar"

// CHECK: `include <foo/bar>
sv.include system "foo/bar"
