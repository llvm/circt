// RUN: circt-opt --pass-pipeline='builtin.module(firrtl.circuit(firrtl-infer-widths{warn-on-implicit-truncation=true}))' --verify-diagnostics %s | FileCheck %s

firrtl.circuit "Foo" {
  // CHECK-LABEL: @InferConstant
  // CHECK-SAME: out %out0: !firrtl.uint<42>
  // CHECK-SAME: out %out1: !firrtl.sint<42>
  firrtl.module @InferConstant(out %out0: !firrtl.uint, out %out1: !firrtl.sint) {
    %0 = firrtl.constant 1 : !firrtl.uint<42>
    %1 = firrtl.constant 2 : !firrtl.sint<42>
    // CHECK: {{.+}} = firrtl.constant 0 : !firrtl.uint<1>
    // CHECK: {{.+}} = firrtl.constant 0 : !firrtl.sint<1>
    // CHECK: {{.+}} = firrtl.constant 200 : !firrtl.uint<8>
    // CHECK: {{.+}} = firrtl.constant 200 : !firrtl.sint<9>
    // CHECK: {{.+}} = firrtl.constant -200 : !firrtl.sint<9>
    %2 = firrtl.constant 0 : !firrtl.uint
    %3 = firrtl.constant 0 : !firrtl.sint
    %4 = firrtl.constant 200 : !firrtl.uint
    %5 = firrtl.constant 200 : !firrtl.sint
    %6 = firrtl.constant -200 : !firrtl.sint
    firrtl.connect %out0, %0 : !firrtl.uint, !firrtl.uint<42>
    firrtl.connect %out1, %1 : !firrtl.sint, !firrtl.sint<42>
  }

  // CHECK-LABEL: @InferSpecialConstant
  firrtl.module @InferSpecialConstant() {
    // CHECK: %c0_clock = firrtl.specialconstant 0 : !firrtl.clock
    %c0_clock = firrtl.specialconstant 0 : !firrtl.clock
  }

  // CHECK-LABEL: @InferInvalidValue
  firrtl.module @InferInvalidValue(out %out: !firrtl.uint) {
    // CHECK: %invalid_ui6 = firrtl.invalidvalue : !firrtl.uint<6>
    %invalid_ui = firrtl.invalidvalue : !firrtl.uint
    %c42_ui = firrtl.constant 42 : !firrtl.uint
    firrtl.connect %out, %invalid_ui : !firrtl.uint, !firrtl.uint
    firrtl.connect %out, %c42_ui : !firrtl.uint, !firrtl.uint

    // Check that invalid values are inferred to width zero if not used in a
    // connect.
    // CHECK: firrtl.invalidvalue : !firrtl.uint<0>
    // CHECK: firrtl.invalidvalue : !firrtl.bundle<x: uint<0>>
    // CHECK: firrtl.invalidvalue : !firrtl.vector<uint<0>, 2>
    %invalid_0 = firrtl.invalidvalue : !firrtl.uint
    %invalid_1 = firrtl.invalidvalue : !firrtl.bundle<x: uint>
    %invalid_2 = firrtl.invalidvalue : !firrtl.vector<uint, 2>
  }

  // CHECK-LABEL: @InferOutput
  // CHECK-SAME: out %out: !firrtl.uint<2>
  firrtl.module @InferOutput(in %in: !firrtl.uint<2>, out %out: !firrtl.uint) {
    firrtl.connect %out, %in : !firrtl.uint, !firrtl.uint<2>
  }

  // CHECK-LABEL: @InferOutput2
  // CHECK-SAME: out %out: !firrtl.uint<2>
  firrtl.module @InferOutput2(in %in: !firrtl.uint<2>, out %out: !firrtl.uint) {
    firrtl.connect %out, %in : !firrtl.uint, !firrtl.uint<2>
  }

  firrtl.module @InferNode() {
    %w = firrtl.wire : !firrtl.uint
    %c2_ui3 = firrtl.constant 2 : !firrtl.uint<3>
    firrtl.connect %w, %c2_ui3 : !firrtl.uint, !firrtl.uint<3>
    // CHECK: %node = firrtl.node %w : !firrtl.uint<3>
    %node = firrtl.node %w : !firrtl.uint
  }

  firrtl.module @InferNode2() {
    %c2_ui3 = firrtl.constant 2 : !firrtl.uint<3>
    %w = firrtl.wire : !firrtl.uint
    firrtl.connect %w, %c2_ui3 : !firrtl.uint, !firrtl.uint<3>

    %node2 = firrtl.node %w : !firrtl.uint

    %w1 = firrtl.wire : !firrtl.uint
    firrtl.connect %w1, %node2 : !firrtl.uint, !firrtl.uint
  }

  // CHECK-LABEL: @AddSubOp
  firrtl.module @AddSubOp() {
    // CHECK: %0 = firrtl.wire : !firrtl.uint<2>
    // CHECK: %1 = firrtl.wire : !firrtl.uint<3>
    // CHECK: %2 = firrtl.add {{.*}} -> !firrtl.uint<4>
    // CHECK: %3 = firrtl.sub {{.*}} -> !firrtl.uint<5>
    %0 = firrtl.wire : !firrtl.uint
    %1 = firrtl.wire : !firrtl.uint
    %2 = firrtl.add %0, %1 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    %3 = firrtl.sub %0, %2 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    %c1_ui2 = firrtl.constant 1 : !firrtl.uint<2>
    %c2_ui3 = firrtl.constant 2 : !firrtl.uint<3>
    firrtl.connect %0, %c1_ui2 : !firrtl.uint, !firrtl.uint<2>
    firrtl.connect %1, %c2_ui3 : !firrtl.uint, !firrtl.uint<3>
  }

  // CHECK-LABEL: @MulDivRemOp
  firrtl.module @MulDivRemOp() {
    // CHECK: %0 = firrtl.wire : !firrtl.uint<2>
    // CHECK: %1 = firrtl.wire : !firrtl.uint<3>
    // CHECK: %2 = firrtl.wire : !firrtl.sint<2>
    // CHECK: %3 = firrtl.wire : !firrtl.sint<3>
    // CHECK: %4 = firrtl.mul {{.*}} -> !firrtl.uint<5>
    // CHECK: %5 = firrtl.div {{.*}} -> !firrtl.uint<3>
    // CHECK: %6 = firrtl.div {{.*}} -> !firrtl.sint<4>
    // CHECK: %7 = firrtl.rem {{.*}} -> !firrtl.uint<2>
    %0 = firrtl.wire : !firrtl.uint
    %1 = firrtl.wire : !firrtl.uint
    %2 = firrtl.wire : !firrtl.sint
    %3 = firrtl.wire : !firrtl.sint
    %4 = firrtl.mul %1, %0 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    %5 = firrtl.div %1, %0 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    %6 = firrtl.div %3, %2 : (!firrtl.sint, !firrtl.sint) -> !firrtl.sint
    %7 = firrtl.rem %1, %0 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    %c1_ui2 = firrtl.constant 1 : !firrtl.uint<2>
    %c2_ui3 = firrtl.constant 2 : !firrtl.uint<3>
    %c1_si2 = firrtl.constant 1 : !firrtl.sint<2>
    %c2_si3 = firrtl.constant 2 : !firrtl.sint<3>
    firrtl.connect %0, %c1_ui2 : !firrtl.uint, !firrtl.uint<2>
    firrtl.connect %1, %c2_ui3 : !firrtl.uint, !firrtl.uint<3>
    firrtl.connect %2, %c1_si2 : !firrtl.sint, !firrtl.sint<2>
    firrtl.connect %3, %c2_si3 : !firrtl.sint, !firrtl.sint<3>
  }

  // CHECK-LABEL: @AndOrXorOp
  firrtl.module @AndOrXorOp() {
    // CHECK: %0 = firrtl.wire : !firrtl.uint<2>
    // CHECK: %1 = firrtl.wire : !firrtl.uint<3>
    // CHECK: %2 = firrtl.and {{.*}} -> !firrtl.uint<3>
    // CHECK: %3 = firrtl.or {{.*}} -> !firrtl.uint<3>
    // CHECK: %4 = firrtl.xor {{.*}} -> !firrtl.uint<3>
    %0 = firrtl.wire : !firrtl.uint
    %1 = firrtl.wire : !firrtl.uint
    %2 = firrtl.and %0, %1 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    %3 = firrtl.or %0, %1 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    %4 = firrtl.xor %0, %1 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    %c1_ui2 = firrtl.constant 1 : !firrtl.uint<2>
    %c2_ui3 = firrtl.constant 2 : !firrtl.uint<3>
    firrtl.connect %0, %c1_ui2 : !firrtl.uint, !firrtl.uint<2>
    firrtl.connect %1, %c2_ui3 : !firrtl.uint, !firrtl.uint<3>
  }

  // CHECK-LABEL: @ComparisonOp
  firrtl.module @ComparisonOp(in %a: !firrtl.uint<2>, in %b: !firrtl.uint<3>) {
    // CHECK: %6 = firrtl.wire : !firrtl.uint<1>
    // CHECK: %7 = firrtl.wire : !firrtl.uint<1>
    // CHECK: %8 = firrtl.wire : !firrtl.uint<1>
    // CHECK: %9 = firrtl.wire : !firrtl.uint<1>
    // CHECK: %10 = firrtl.wire : !firrtl.uint<1>
    // CHECK: %11 = firrtl.wire : !firrtl.uint<1>
    %0 = firrtl.leq %a, %b : (!firrtl.uint<2>, !firrtl.uint<3>) -> !firrtl.uint<1>
    %1 = firrtl.lt %a, %b : (!firrtl.uint<2>, !firrtl.uint<3>) -> !firrtl.uint<1>
    %2 = firrtl.geq %a, %b : (!firrtl.uint<2>, !firrtl.uint<3>) -> !firrtl.uint<1>
    %3 = firrtl.gt %a, %b : (!firrtl.uint<2>, !firrtl.uint<3>) -> !firrtl.uint<1>
    %4 = firrtl.eq %a, %b : (!firrtl.uint<2>, !firrtl.uint<3>) -> !firrtl.uint<1>
    %5 = firrtl.neq %a, %b : (!firrtl.uint<2>, !firrtl.uint<3>) -> !firrtl.uint<1>
    %6 = firrtl.wire : !firrtl.uint
    %7 = firrtl.wire : !firrtl.uint
    %8 = firrtl.wire : !firrtl.uint
    %9 = firrtl.wire : !firrtl.uint
    %10 = firrtl.wire : !firrtl.uint
    %11 = firrtl.wire : !firrtl.uint
    firrtl.connect %6, %0 : !firrtl.uint, !firrtl.uint<1>
    firrtl.connect %7, %1 : !firrtl.uint, !firrtl.uint<1>
    firrtl.connect %8, %2 : !firrtl.uint, !firrtl.uint<1>
    firrtl.connect %9, %3 : !firrtl.uint, !firrtl.uint<1>
    firrtl.connect %10, %4 : !firrtl.uint, !firrtl.uint<1>
    firrtl.connect %11, %5 : !firrtl.uint, !firrtl.uint<1>
  }

  // CHECK-LABEL: @CatDynShiftOp
  firrtl.module @CatDynShiftOp() {
    // CHECK: %0 = firrtl.wire : !firrtl.uint<2>
    // CHECK: %1 = firrtl.wire : !firrtl.uint<3>
    // CHECK: %2 = firrtl.wire : !firrtl.sint<2>
    // CHECK: %3 = firrtl.wire : !firrtl.sint<3>
    // CHECK: %4 = firrtl.cat {{.*}} -> !firrtl.uint<8>
    // CHECK: %5 = firrtl.cat {{.*}} -> !firrtl.uint<8>
    // CHECK: %6 = firrtl.dshl {{.*}} -> !firrtl.uint<10>
    // CHECK: %7 = firrtl.dshl {{.*}} -> !firrtl.sint<10>
    // CHECK: %8 = firrtl.dshlw {{.*}} -> !firrtl.uint<3>
    // CHECK: %9 = firrtl.dshlw {{.*}} -> !firrtl.sint<3>
    // CHECK: %10 = firrtl.dshr {{.*}} -> !firrtl.uint<3>
    // CHECK: %11 = firrtl.dshr {{.*}} -> !firrtl.sint<3>
    %0 = firrtl.wire : !firrtl.uint
    %1 = firrtl.wire : !firrtl.uint
    %2 = firrtl.wire : !firrtl.sint
    %3 = firrtl.wire : !firrtl.sint
    %4 = firrtl.cat %0, %1, %1 : (!firrtl.uint, !firrtl.uint, !firrtl.uint) -> !firrtl.uint
    %5 = firrtl.cat %2, %3, %3 : (!firrtl.sint, !firrtl.sint, !firrtl.sint) -> !firrtl.uint
    %6 = firrtl.dshl %1, %1 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    %7 = firrtl.dshl %3, %1 : (!firrtl.sint, !firrtl.uint) -> !firrtl.sint
    %8 = firrtl.dshlw %1, %1 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    %9 = firrtl.dshlw %3, %1 : (!firrtl.sint, !firrtl.uint) -> !firrtl.sint
    %10 = firrtl.dshr %1, %1 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    %11 = firrtl.dshr %3, %1 : (!firrtl.sint, !firrtl.uint) -> !firrtl.sint
    %c1_ui2 = firrtl.constant 1 : !firrtl.uint<2>
    %c2_ui3 = firrtl.constant 2 : !firrtl.uint<3>
    %c1_si2 = firrtl.constant 1 : !firrtl.sint<2>
    %c2_si3 = firrtl.constant 2 : !firrtl.sint<3>
    firrtl.connect %0, %c1_ui2 : !firrtl.uint, !firrtl.uint<2>
    firrtl.connect %1, %c2_ui3 : !firrtl.uint, !firrtl.uint<3>
    firrtl.connect %2, %c1_si2 : !firrtl.sint, !firrtl.sint<2>
    firrtl.connect %3, %c2_si3 : !firrtl.sint, !firrtl.sint<3>
  }

  // CHECK-LABEL: @CastOp
  firrtl.module @CastOp() {
    %c0_ui1 = firrtl.constant 0 : !firrtl.uint<1>
    // CHECK: %0 = firrtl.wire : !firrtl.uint<2>
    // CHECK: %1 = firrtl.wire : !firrtl.sint<3>
    // CHECK: %4 = firrtl.asSInt {{.*}} -> !firrtl.sint<2>
    // CHECK: %5 = firrtl.asUInt {{.*}} -> !firrtl.uint<3>
    %0 = firrtl.wire : !firrtl.uint
    %1 = firrtl.wire : !firrtl.sint
    %2 = firrtl.wire : !firrtl.clock
    %3 = firrtl.wire : !firrtl.asyncreset
    %4 = firrtl.asSInt %0 : (!firrtl.uint) -> !firrtl.sint
    %5 = firrtl.asUInt %1 : (!firrtl.sint) -> !firrtl.uint
    %6 = firrtl.asUInt %2 : (!firrtl.clock) -> !firrtl.uint<1>
    %7 = firrtl.asUInt %3 : (!firrtl.asyncreset) -> !firrtl.uint<1>
    %8 = firrtl.asClock %c0_ui1 : (!firrtl.uint<1>) -> !firrtl.clock
    %9 = firrtl.asAsyncReset %c0_ui1 : (!firrtl.uint<1>) -> !firrtl.asyncreset
    %10 = firrtl.asReset %c0_ui1 : (!firrtl.uint<1>) -> !firrtl.reset
    %c1_ui2 = firrtl.constant 1 : !firrtl.uint<2>
    %c2_si3 = firrtl.constant 2 : !firrtl.sint<3>
    firrtl.connect %0, %c1_ui2 : !firrtl.uint, !firrtl.uint<2>
    firrtl.connect %1, %c2_si3 : !firrtl.sint, !firrtl.sint<3>
  }

  // CHECK-LABEL: @ConstCastOp
  firrtl.module @ConstCastOp() {
    %c0_ui1 = firrtl.constant 0 : !firrtl.const.uint<1>
    // CHECK: %0 = firrtl.wire : !firrtl.uint<2>
    // CHECK: %1 = firrtl.wire : !firrtl.sint<3>
    %0 = firrtl.wire : !firrtl.uint
    %1 = firrtl.wire : !firrtl.sint
    %c1 = firrtl.constant 1 : !firrtl.const.uint<2>
    %c2 = firrtl.constant 2 : !firrtl.const.sint<3>
    %3 = firrtl.constCast %c1 : (!firrtl.const.uint<2>) -> !firrtl.uint<2>
    %4 = firrtl.constCast %c2 : (!firrtl.const.sint<3>) -> !firrtl.sint<3>
    firrtl.connect %0, %3 : !firrtl.uint, !firrtl.uint<2>
    firrtl.connect %1, %4 : !firrtl.sint, !firrtl.sint<3>
  }

  // CHECK-LABEL: @CvtOp
  firrtl.module @CvtOp() {
    // CHECK: %0 = firrtl.wire : !firrtl.uint<2>
    // CHECK: %1 = firrtl.wire : !firrtl.sint<3>
    // CHECK: %2 = firrtl.cvt {{.*}} -> !firrtl.sint<3>
    // CHECK: %3 = firrtl.cvt {{.*}} -> !firrtl.sint<3>
    %0 = firrtl.wire : !firrtl.uint
    %1 = firrtl.wire : !firrtl.sint
    %2 = firrtl.cvt %0 : (!firrtl.uint) -> !firrtl.sint
    %3 = firrtl.cvt %1 : (!firrtl.sint) -> !firrtl.sint
    %c1_ui2 = firrtl.constant 1 : !firrtl.uint<2>
    %c2_si3 = firrtl.constant 2 : !firrtl.sint<3>
    firrtl.connect %0, %c1_ui2 : !firrtl.uint, !firrtl.uint<2>
    firrtl.connect %1, %c2_si3 : !firrtl.sint, !firrtl.sint<3>
  }

  // CHECK-LABEL: @NegOp
  firrtl.module @NegOp() {
    // CHECK: %0 = firrtl.wire : !firrtl.uint<2>
    // CHECK: %1 = firrtl.wire : !firrtl.sint<3>
    // CHECK: %2 = firrtl.neg {{.*}} -> !firrtl.sint<3>
    // CHECK: %3 = firrtl.neg {{.*}} -> !firrtl.sint<4>
    %0 = firrtl.wire : !firrtl.uint
    %1 = firrtl.wire : !firrtl.sint
    %2 = firrtl.neg %0 : (!firrtl.uint) -> !firrtl.sint
    %3 = firrtl.neg %1 : (!firrtl.sint) -> !firrtl.sint
    %c1_ui2 = firrtl.constant 1 : !firrtl.uint<2>
    %c2_si3 = firrtl.constant 2 : !firrtl.sint<3>
    firrtl.connect %0, %c1_ui2 : !firrtl.uint, !firrtl.uint<2>
    firrtl.connect %1, %c2_si3 : !firrtl.sint, !firrtl.sint<3>
  }

  // CHECK-LABEL: @NotOp
  firrtl.module @NotOp() {
    // CHECK: %0 = firrtl.wire : !firrtl.uint<2>
    // CHECK: %1 = firrtl.wire : !firrtl.sint<3>
    // CHECK: %2 = firrtl.not {{.*}} -> !firrtl.uint<2>
    // CHECK: %3 = firrtl.not {{.*}} -> !firrtl.uint<3>
    %0 = firrtl.wire : !firrtl.uint
    %1 = firrtl.wire : !firrtl.sint
    %2 = firrtl.not %0 : (!firrtl.uint) -> !firrtl.uint
    %3 = firrtl.not %1 : (!firrtl.sint) -> !firrtl.uint
    %c1_ui2 = firrtl.constant 1 : !firrtl.uint<2>
    %c2_si3 = firrtl.constant 2 : !firrtl.sint<3>
    firrtl.connect %0, %c1_ui2 : !firrtl.uint, !firrtl.uint<2>
    firrtl.connect %1, %c2_si3 : !firrtl.sint, !firrtl.sint<3>
  }

  // CHECK-LABEL: @AndOrXorReductionOp
  firrtl.module @AndOrXorReductionOp() {
    // CHECK: %0 = firrtl.wire : !firrtl.uint<1>
    // CHECK: %1 = firrtl.wire : !firrtl.uint<1>
    // CHECK: %2 = firrtl.wire : !firrtl.uint<1>
    // CHECK: %3 = firrtl.andr {{.*}} -> !firrtl.uint<1>
    // CHECK: %4 = firrtl.orr {{.*}} -> !firrtl.uint<1>
    // CHECK: %5 = firrtl.xorr {{.*}} -> !firrtl.uint<1>
    %c0_ui16 = firrtl.constant 0 : !firrtl.uint<16>
    %0 = firrtl.wire : !firrtl.uint
    %1 = firrtl.wire : !firrtl.uint
    %2 = firrtl.wire : !firrtl.uint
    %3 = firrtl.andr %c0_ui16 : (!firrtl.uint<16>) -> !firrtl.uint<1>
    %4 = firrtl.orr %c0_ui16 : (!firrtl.uint<16>) -> !firrtl.uint<1>
    %5 = firrtl.xorr %c0_ui16 : (!firrtl.uint<16>) -> !firrtl.uint<1>
    firrtl.connect %0, %3 : !firrtl.uint, !firrtl.uint<1>
    firrtl.connect %1, %4 : !firrtl.uint, !firrtl.uint<1>
    firrtl.connect %2, %5 : !firrtl.uint, !firrtl.uint<1>
  }

  // CHECK-LABEL: @BitsHeadTailPadOp
  firrtl.module @BitsHeadTailPadOp() {
    // CHECK: %0 = firrtl.wire : !firrtl.uint<3>
    // CHECK: %1 = firrtl.wire : !firrtl.uint<3>
    // CHECK: %2 = firrtl.wire : !firrtl.uint<5>
    // CHECK: %3 = firrtl.wire : !firrtl.uint<5>
    // CHECK: %8 = firrtl.tail {{.*}} -> !firrtl.uint<12>
    // CHECK: %9 = firrtl.tail {{.*}} -> !firrtl.uint<12>
    // CHECK: %10 = firrtl.pad {{.*}} -> !firrtl.uint<42>
    // CHECK: %11 = firrtl.pad {{.*}} -> !firrtl.sint<42>
    // CHECK: %12 = firrtl.pad {{.*}} -> !firrtl.uint<99>
    // CHECK: %13 = firrtl.pad {{.*}} -> !firrtl.sint<99>
    %ui = firrtl.wire : !firrtl.uint
    %si = firrtl.wire : !firrtl.sint
    %0 = firrtl.wire : !firrtl.uint
    %1 = firrtl.wire : !firrtl.uint
    %2 = firrtl.wire : !firrtl.uint
    %3 = firrtl.wire : !firrtl.uint

    %4 = firrtl.bits %ui 3 to 1 : (!firrtl.uint) -> !firrtl.uint<3>
    %5 = firrtl.bits %si 3 to 1 : (!firrtl.sint) -> !firrtl.uint<3>
    %6 = firrtl.head %ui, 5 : (!firrtl.uint) -> !firrtl.uint<5>
    %7 = firrtl.head %si, 5 : (!firrtl.sint) -> !firrtl.uint<5>
    %8 = firrtl.tail %ui, 30 : (!firrtl.uint) -> !firrtl.uint
    %9 = firrtl.tail %si, 30 : (!firrtl.sint) -> !firrtl.uint
    %10 = firrtl.pad %ui, 13 : (!firrtl.uint) -> !firrtl.uint
    %11 = firrtl.pad %si, 13 : (!firrtl.sint) -> !firrtl.sint
    %12 = firrtl.pad %ui, 99 : (!firrtl.uint) -> !firrtl.uint
    %13 = firrtl.pad %si, 99 : (!firrtl.sint) -> !firrtl.sint

    firrtl.connect %0, %4 : !firrtl.uint, !firrtl.uint<3>
    firrtl.connect %1, %5 : !firrtl.uint, !firrtl.uint<3>
    firrtl.connect %2, %6 : !firrtl.uint, !firrtl.uint<5>
    firrtl.connect %3, %7 : !firrtl.uint, !firrtl.uint<5>

    %c0_ui42 = firrtl.constant 0 : !firrtl.uint<42>
    %c0_si42 = firrtl.constant 0 : !firrtl.sint<42>
    firrtl.connect %ui, %c0_ui42 : !firrtl.uint, !firrtl.uint<42>
    firrtl.connect %si, %c0_si42 : !firrtl.sint, !firrtl.sint<42>
  }

  // CHECK-LABEL: @MuxOp
  firrtl.module @MuxOp() {
    // CHECK: %0 = firrtl.wire : !firrtl.uint<2>
    // CHECK: %1 = firrtl.wire : !firrtl.uint<3>
    // CHECK: %2 = firrtl.wire : !firrtl.uint<0>
    // CHECK: %3 = firrtl.mux{{.*}} -> !firrtl.uint<3>
    %0 = firrtl.wire : !firrtl.uint
    %1 = firrtl.wire : !firrtl.uint
    %2 = firrtl.wire : !firrtl.uint
    %3 = firrtl.mux(%2, %0, %1) : (!firrtl.uint, !firrtl.uint, !firrtl.uint) -> !firrtl.uint
    %c1_ui2 = firrtl.constant 1 : !firrtl.uint<2>
    %c2_ui3 = firrtl.constant 2 : !firrtl.uint<3>
    %c0_ui0 = firrtl.constant 0 : !firrtl.uint<0>
    firrtl.connect %0, %c1_ui2 : !firrtl.uint, !firrtl.uint<2>
    firrtl.connect %1, %c2_ui3 : !firrtl.uint, !firrtl.uint<3>
    firrtl.connect %2, %c0_ui0 : !firrtl.uint, !firrtl.uint<0>
  }

  // see https://github.com/llvm/circt/issues/3070
  // CHECK-LABEL: @MuxBundle
  firrtl.module @MuxBundleOperands(in %a: !firrtl.bundle<a: uint<8>>, in %p: !firrtl.uint<1>, out %c: !firrtl.bundle<a: uint>) {
    // CHECK: %w = firrtl.wire  : !firrtl.bundle<a: uint<8>>
    %w = firrtl.wire  : !firrtl.bundle<a: uint>
    %0 = firrtl.subfield %w[a] : !firrtl.bundle<a: uint>
    %1 = firrtl.subfield %a[a] : !firrtl.bundle<a: uint<8>>
    firrtl.connect %0, %1 : !firrtl.uint, !firrtl.uint<8>
    // CHECK: %2 = firrtl.mux(%p, %a, %w) : (!firrtl.uint<1>, !firrtl.bundle<a: uint<8>>, !firrtl.bundle<a: uint<8>>) -> !firrtl.bundle<a: uint<8>>
    %2 = firrtl.mux(%p, %a, %w) : (!firrtl.uint<1>, !firrtl.bundle<a: uint<8>>, !firrtl.bundle<a: uint>) -> !firrtl.bundle<a: uint>
    firrtl.connect %c, %2 : !firrtl.bundle<a: uint>, !firrtl.bundle<a: uint>
  }

  // CHECK-LABEL: @ShlShrOp
  firrtl.module @ShlShrOp() {
    // CHECK: %0 = firrtl.shl {{.*}} -> !firrtl.uint<8>
    // CHECK: %1 = firrtl.shl {{.*}} -> !firrtl.sint<8>
    // CHECK: %2 = firrtl.shr {{.*}} -> !firrtl.uint<2>
    // CHECK: %3 = firrtl.shr {{.*}} -> !firrtl.sint<2>
    // CHECK: %4 = firrtl.shr {{.*}} -> !firrtl.uint<0>
    // CHECK: %5 = firrtl.shr {{.*}} -> !firrtl.sint<1>
    %ui = firrtl.wire : !firrtl.uint
    %si = firrtl.wire : !firrtl.sint

    %0 = firrtl.shl %ui, 3 : (!firrtl.uint) -> !firrtl.uint
    %1 = firrtl.shl %si, 3 : (!firrtl.sint) -> !firrtl.sint
    %2 = firrtl.shr %ui, 3 : (!firrtl.uint) -> !firrtl.uint
    %3 = firrtl.shr %si, 3 : (!firrtl.sint) -> !firrtl.sint
    %4 = firrtl.shr %ui, 9 : (!firrtl.uint) -> !firrtl.uint
    %5 = firrtl.shr %si, 9 : (!firrtl.sint) -> !firrtl.sint

    %c0_ui5 = firrtl.constant 0 : !firrtl.uint<5>
    %c0_si5 = firrtl.constant 0 : !firrtl.sint<5>
    firrtl.connect %ui, %c0_ui5 : !firrtl.uint, !firrtl.uint<5>
    firrtl.connect %si, %c0_si5 : !firrtl.sint, !firrtl.sint<5>

    // CHECK: firrtl.connect %u0, %0 : !firrtl.uint<8>
    %u0 = firrtl.wire : !firrtl.uint
    firrtl.connect %u0, %0 : !firrtl.uint, !firrtl.uint
    // CHECK: firrtl.connect %s1, %1 : !firrtl.sint<8>
    %s1 = firrtl.wire : !firrtl.sint
    firrtl.connect %s1, %1 : !firrtl.sint, !firrtl.sint
    // CHECK: firrtl.connect %u2, %2 : !firrtl.uint<2>
    %u2 = firrtl.wire : !firrtl.uint
    firrtl.connect %u2, %2 : !firrtl.uint, !firrtl.uint
    // CHECK: firrtl.connect %s3, %3 : !firrtl.sint<2>
    %s3 = firrtl.wire : !firrtl.sint
    firrtl.connect %s3, %3 : !firrtl.sint, !firrtl.sint
    // CHECK: firrtl.connect %u4, %4 : !firrtl.uint<0>
    %u4 = firrtl.wire : !firrtl.uint
    firrtl.connect %u4, %4 : !firrtl.uint, !firrtl.uint
    // CHECK: firrtl.connect %s5, %5 : !firrtl.sint<1>
    %s5 = firrtl.wire : !firrtl.sint
    firrtl.connect %s5, %5 : !firrtl.sint, !firrtl.sint
  }

  // CHECK-LABEL: @PassiveCastOp
  firrtl.module @PassiveCastOp() {
    // CHECK: %0 = firrtl.wire : !firrtl.uint<5>
    // CHECK: %1 = builtin.unrealized_conversion_cast %ui : !firrtl.uint<5> to !firrtl.uint<5>
    %ui = firrtl.wire : !firrtl.uint
    %0 = firrtl.wire : !firrtl.uint
    %1 = builtin.unrealized_conversion_cast %ui : !firrtl.uint to !firrtl.uint
    firrtl.connect %0, %1 : !firrtl.uint, !firrtl.uint
    %c0_ui5 = firrtl.constant 0 : !firrtl.uint<5>
    firrtl.connect %ui, %c0_ui5 : !firrtl.uint, !firrtl.uint<5>
  }

  firrtl.domain @ClockDomain

  // CHECK-LABEL: @TransparentOps
  firrtl.module @TransparentOps(
    in %clk: !firrtl.clock,
    in %a: !firrtl.uint<1>,
    in %A: !firrtl.domain<@ClockDomain()>,
    out %B: !firrtl.domain<@ClockDomain()>
  ) {
    %false = firrtl.constant 0 : !firrtl.uint<1>
    %true = firrtl.constant 1 : !firrtl.uint<1>
    %c0_ui4 = firrtl.constant 0 : !firrtl.uint<4>
    %c0_ui5 = firrtl.constant 0 : !firrtl.uint<5>

    // CHECK: %ui = firrtl.wire : !firrtl.uint<5>
    %ui = firrtl.wire : !firrtl.uint

    firrtl.printf %clk, %false, "foo" : !firrtl.clock, !firrtl.uint<1>
    firrtl.skip
    firrtl.stop %clk, %false, 0 : !firrtl.clock, !firrtl.uint<1>
    firrtl.when %a : !firrtl.uint<1> {
      firrtl.connect %ui, %c0_ui4 : !firrtl.uint, !firrtl.uint<4>
    } else  {
      firrtl.connect %ui, %c0_ui5 : !firrtl.uint, !firrtl.uint<5>
    }
    firrtl.assert %clk, %true, %true, "foo" : !firrtl.clock, !firrtl.uint<1>, !firrtl.uint<1>
    firrtl.assume %clk, %true, %true, "foo" : !firrtl.clock, !firrtl.uint<1>, !firrtl.uint<1>
    firrtl.int.unclocked_assume %true, %true, "foo" : !firrtl.uint<1>, !firrtl.uint<1>
    firrtl.cover %clk, %true, %true, "foo" : !firrtl.clock, !firrtl.uint<1>, !firrtl.uint<1>
    firrtl.domain.define %B, %A : !firrtl.domain<@ClockDomain()>
  }

  // unsafe_domain_cast is node-like and should be looked through during width
  // inference.
  // https://github.com/llvm/circt/issues/10654
  // CHECK-LABEL: @UnsafeDomainCast
  firrtl.module @UnsafeDomainCast(
    in %A: !firrtl.domain<@ClockDomain()>,
    in %B: !firrtl.domain<@ClockDomain()>
  ) {
    // CHECK: %a = firrtl.wire : !firrtl.uint<1>
    %a = firrtl.wire : !firrtl.uint
    %b = firrtl.wire : !firrtl.uint<1>
    %c = firrtl.wire : !firrtl.uint<1>
    %invalid_ui1 = firrtl.invalidvalue : !firrtl.uint<1>
    firrtl.connect %c, %invalid_ui1 : !firrtl.uint<1>, !firrtl.uint<1>
    // CHECK: %0 = firrtl.unsafe_domain_cast %a domains[%B] : !firrtl.uint<1> domains[!firrtl.domain<@ClockDomain()>]
    %0 = firrtl.unsafe_domain_cast %a domains[%B] : !firrtl.uint domains[!firrtl.domain<@ClockDomain()>]
    firrtl.connect %b, %0 : !firrtl.uint<1>, !firrtl.uint
    firrtl.connect %a, %c : !firrtl.uint, !firrtl.uint<1>
  }

  // Issue #1088
  // CHECK-LABEL: @Issue1088
  firrtl.module @Issue1088(out %y: !firrtl.sint<4>) {
    // CHECK: %x = firrtl.wire : !firrtl.sint<9>
    // CHECK: %c200_si9 = firrtl.constant 200 : !firrtl.sint<9>
    // CHECK: %0 = firrtl.tail %x, 5 : (!firrtl.sint<9>) -> !firrtl.uint<4>
    // CHECK: %1 = firrtl.asSInt %0 : (!firrtl.uint<4>) -> !firrtl.sint<4>
    // CHECK: firrtl.connect %y, %1 : !firrtl.sint<4>
    // CHECK: firrtl.connect %x, %c200_si9 : !firrtl.sint<9>
    %x = firrtl.wire : !firrtl.sint
    %c200_si = firrtl.constant 200 : !firrtl.sint
    // expected-warning @+1 {{RHS width 9 exceeds LHS width 4, inserting implicit truncation}}
    firrtl.connect %y, %x : !firrtl.sint<4>, !firrtl.sint
    firrtl.connect %x, %c200_si : !firrtl.sint, !firrtl.sint
  }

  // Should truncate all the way to 0 bits if its has to.
  // CHECK-LABEL: @TruncateConnect
  firrtl.module @TruncateConnect() {
    %w = firrtl.wire  : !firrtl.uint
    %c1_ui1 = firrtl.constant 1 : !firrtl.uint<1>
    firrtl.connect %w, %c1_ui1 : !firrtl.uint, !firrtl.uint<1>
    %w1 = firrtl.wire  : !firrtl.uint<0>
    // CHECK: %0 = firrtl.tail %w, 1 : (!firrtl.uint<1>) -> !firrtl.uint<0>
    // CHECK: firrtl.connect %w1, %0 : !firrtl.uint<0>
    // expected-warning @+1 {{RHS width 1 exceeds LHS width 0, inserting implicit truncation}}
    firrtl.connect %w1, %w : !firrtl.uint<0>, !firrtl.uint
  }

  // Issue #1110: Width inference should infer 0 width when appropriate
  // CHECK-LABEL: @Issue1110
  // CHECK-SAME: out %y: !firrtl.uint<0>
  firrtl.module @Issue1110(in %x: !firrtl.uint<0>, out %y: !firrtl.uint) {
    firrtl.connect %y, %x : !firrtl.uint, !firrtl.uint<0>
  }

  // Issue #1118: Width inference should infer 0 width when appropriate
  // CHECK-LABEL: @Issue1118
  // CHECK-SAME: out %x: !firrtl.sint<13>
  firrtl.module @Issue1118(out %x: !firrtl.sint) {
    %c4232_ui = firrtl.constant 4232 : !firrtl.uint
    %0 = firrtl.asSInt %c4232_ui : (!firrtl.uint) -> !firrtl.sint
    firrtl.connect %x, %0 : !firrtl.sint, !firrtl.sint
  }

  // CHECK-LABEL: @RegSimple
  firrtl.module @RegSimple(in %clk: !firrtl.clock, in %x: !firrtl.uint<6>) {
    // CHECK: %0 = firrtl.reg %clk : !firrtl.clock, !firrtl.uint<6>
    // CHECK: %1 = firrtl.reg %clk : !firrtl.clock, !firrtl.uint<6>
    %0 = firrtl.reg %clk : !firrtl.clock, !firrtl.uint
    %1 = firrtl.reg %clk : !firrtl.clock, !firrtl.uint
    %2 = firrtl.wire : !firrtl.uint
    %3 = firrtl.xor %1, %2 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %0, %x : !firrtl.uint, !firrtl.uint<6>
    firrtl.connect %1, %3 : !firrtl.uint, !firrtl.uint
    firrtl.connect %2, %x : !firrtl.uint, !firrtl.uint<6>
  }

  // CHECK-LABEL: @RegShr
  firrtl.module @RegShr(in %clk: !firrtl.clock, in %x: !firrtl.uint<6>) {
    // CHECK: %0 = firrtl.reg %clk : !firrtl.clock, !firrtl.uint<6>
    // CHECK: %1 = firrtl.reg %clk : !firrtl.clock, !firrtl.uint<6>
    %0 = firrtl.reg %clk : !firrtl.clock, !firrtl.uint
    %1 = firrtl.reg %clk : !firrtl.clock, !firrtl.uint
    %2 = firrtl.shr %0, 0 : (!firrtl.uint) -> !firrtl.uint
    %3 = firrtl.shr %1, 3 : (!firrtl.uint) -> !firrtl.uint
    firrtl.connect %0, %x : !firrtl.uint, !firrtl.uint<6>
    firrtl.connect %1, %x : !firrtl.uint, !firrtl.uint<6>
    firrtl.connect %0, %2 : !firrtl.uint, !firrtl.uint
    firrtl.connect %1, %3 : !firrtl.uint, !firrtl.uint
  }

  // CHECK-LABEL: @RegShl
  firrtl.module @RegShl(in %clk: !firrtl.clock, in %x: !firrtl.uint<6>) {
    // CHECK: %0 = firrtl.reg %clk : !firrtl.clock, !firrtl.uint<6>
    %0 = firrtl.reg %clk : !firrtl.clock, !firrtl.uint
    %1 = firrtl.reg %clk : !firrtl.clock, !firrtl.uint
    %2 = firrtl.reg %clk : !firrtl.clock, !firrtl.uint
    %3 = firrtl.shl %0, 0 : (!firrtl.uint) -> !firrtl.uint
    %4 = firrtl.shl %1, 3 : (!firrtl.uint) -> !firrtl.uint
    %5 = firrtl.shr %4, 3 : (!firrtl.uint) -> !firrtl.uint
    %6 = firrtl.shr %1, 3 : (!firrtl.uint) -> !firrtl.uint
    %7 = firrtl.shl %6, 3 : (!firrtl.uint) -> !firrtl.uint
    firrtl.connect %0, %x : !firrtl.uint, !firrtl.uint<6>
    firrtl.connect %1, %x : !firrtl.uint, !firrtl.uint<6>
    firrtl.connect %2, %x : !firrtl.uint, !firrtl.uint<6>
    firrtl.connect %0, %2 : !firrtl.uint, !firrtl.uint
    firrtl.connect %1, %5 : !firrtl.uint, !firrtl.uint
    firrtl.connect %2, %7 : !firrtl.uint, !firrtl.uint
  }

  // CHECK-LABEL: @RegResetSimple
  firrtl.module @RegResetSimple(
    in %clk: !firrtl.clock,
    in %rst: !firrtl.asyncreset,
    in %x: !firrtl.uint<6>
  ) {
    // CHECK: %0 = firrtl.regreset %clk, %rst, %c0_ui1 : !firrtl.clock, !firrtl.asyncreset, !firrtl.uint<1>, !firrtl.uint<6>
    // CHECK: %1 = firrtl.regreset %clk, %rst, %c0_ui1 : !firrtl.clock, !firrtl.asyncreset, !firrtl.uint<1>, !firrtl.uint<6>
    // CHECK: %2:2 = firrtl.regreset %clk, %rst, %c0_ui17 forceable : !firrtl.clock, !firrtl.asyncreset, !firrtl.uint<17>, !firrtl.uint<17>, !firrtl.rwprobe<uint<17>>
    // CHECK: %3 = firrtl.regreset %clk, %rst, %c0_ui17 : !firrtl.clock, !firrtl.asyncreset, !firrtl.uint<17>, !firrtl.uint<17>
    %c0_ui = firrtl.constant 0 : !firrtl.uint
    %c0_ui17 = firrtl.constant 0 : !firrtl.uint<17>
    %0 = firrtl.regreset %clk, %rst, %c0_ui : !firrtl.clock, !firrtl.asyncreset, !firrtl.uint, !firrtl.uint
    %1 = firrtl.regreset %clk, %rst, %c0_ui : !firrtl.clock, !firrtl.asyncreset, !firrtl.uint, !firrtl.uint
    %2:2 = firrtl.regreset %clk, %rst, %c0_ui17 forceable : !firrtl.clock, !firrtl.asyncreset, !firrtl.uint<17>, !firrtl.uint, !firrtl.rwprobe<uint>
    %3 = firrtl.regreset %clk, %rst, %c0_ui17 : !firrtl.clock, !firrtl.asyncreset, !firrtl.uint<17>, !firrtl.uint
    %4 = firrtl.wire : !firrtl.uint
    %5 = firrtl.xor %1, %4 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %0, %x : !firrtl.uint, !firrtl.uint<6>
    firrtl.connect %1, %5 : !firrtl.uint, !firrtl.uint
    firrtl.connect %2, %x : !firrtl.uint, !firrtl.uint<6>
    firrtl.connect %3, %5 : !firrtl.uint, !firrtl.uint
    firrtl.connect %4, %x : !firrtl.uint, !firrtl.uint<6>
  }

  // Inter-module width inference for one-to-one module-instance correspondence.
  // CHECK-LABEL: @InterModuleSimpleFoo
  // CHECK-SAME: in %in: !firrtl.uint<42>
  // CHECK-SAME: out %out: !firrtl.uint<43>
  // CHECK-LABEL: @InterModuleSimpleBar
  // CHECK-SAME: in %in: !firrtl.uint<42>
  // CHECK-SAME: out %out: !firrtl.uint<44>
  firrtl.module @InterModuleSimpleFoo(in %in: !firrtl.uint, out %out: !firrtl.uint) {
    %0 = firrtl.add %in, %in : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %out, %0 : !firrtl.uint, !firrtl.uint
  }
  firrtl.module @InterModuleSimpleBar(in %in: !firrtl.uint<42>, out %out: !firrtl.uint) {
    %inst_in, %inst_out = firrtl.instance inst @InterModuleSimpleFoo(in in: !firrtl.uint, out out: !firrtl.uint)
    %0 = firrtl.add %inst_out, %inst_out : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %inst_in, %in : !firrtl.uint, !firrtl.uint<42>
    firrtl.connect %out, %0 : !firrtl.uint, !firrtl.uint
  }

  // Inter-module width inference for multiple instances per module.
  // CHECK-LABEL: @InterModuleMultipleFoo
  // CHECK-SAME: in %in: !firrtl.uint<42>
  // CHECK-SAME: out %out: !firrtl.uint<43>
  // CHECK-LABEL: @InterModuleMultipleBar
  // CHECK-SAME: in %in1: !firrtl.uint<17>
  // CHECK-SAME: in %in2: !firrtl.uint<42>
  // CHECK-SAME: out %out: !firrtl.uint<43>
  firrtl.module @InterModuleMultipleFoo(in %in: !firrtl.uint, out %out: !firrtl.uint) {
    %0 = firrtl.add %in, %in : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %out, %0 : !firrtl.uint, !firrtl.uint
  }
  firrtl.module @InterModuleMultipleBar(in %in1: !firrtl.uint<17>, in %in2: !firrtl.uint<42>, out %out: !firrtl.uint) {
    %inst1_in, %inst1_out = firrtl.instance inst1 @InterModuleMultipleFoo(in in: !firrtl.uint, out out: !firrtl.uint)
    %inst2_in, %inst2_out = firrtl.instance inst2 @InterModuleMultipleFoo(in in: !firrtl.uint, out out: !firrtl.uint)
    %0 = firrtl.xor %inst1_out, %inst2_out : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %inst1_in, %in1 : !firrtl.uint, !firrtl.uint<17>
    firrtl.connect %inst2_in, %in2 : !firrtl.uint, !firrtl.uint<42>
    firrtl.connect %out, %0 : !firrtl.uint, !firrtl.uint
  }

  // CHECK-LABEL: @InferBundle
  firrtl.module @InferBundle(in %in : !firrtl.uint<3>, in %clk : !firrtl.clock) {
    // CHECK: firrtl.wire : !firrtl.bundle<a: uint<3>>
    // CHECK: firrtl.reg %clk : !firrtl.clock, !firrtl.bundle<a: uint<3>>
    %w = firrtl.wire : !firrtl.bundle<a: uint>
    %r = firrtl.reg %clk : !firrtl.clock, !firrtl.bundle<a: uint>
    %w_a = firrtl.subfield %w[a] : !firrtl.bundle<a: uint>
    %r_a = firrtl.subfield %r[a] : !firrtl.bundle<a: uint>
    firrtl.connect %w_a, %in : !firrtl.uint, !firrtl.uint<3>
    firrtl.connect %r_a, %in : !firrtl.uint, !firrtl.uint<3>
  }

  // CHECK-LABEL: @InferEmptyBundle
  firrtl.module @InferEmptyBundle(in %in : !firrtl.uint<3>) {
    // CHECK: %w = firrtl.wire : !firrtl.bundle<a: bundle<>, b: uint<3>>
    %w = firrtl.wire : !firrtl.bundle<a: bundle<>, b: uint>
    %w_a = firrtl.subfield %w[a] : !firrtl.bundle<a: bundle<>, b: uint>
    %w_b = firrtl.subfield %w[b] : !firrtl.bundle<a: bundle<>, b: uint>
    firrtl.connect %w_b, %in : !firrtl.uint, !firrtl.uint<3>
  }

  // CHECK-LABEL: @InferBundlePort
  firrtl.module @InferBundlePort(in %in: !firrtl.bundle<a: uint<2>, b: uint<3>>, out %out: !firrtl.bundle<a: uint, b: uint>) {
    // CHECK: firrtl.connect %out, %in : !firrtl.bundle<a: uint<2>, b: uint<3>>
    firrtl.connect %out, %in : !firrtl.bundle<a: uint, b: uint>, !firrtl.bundle<a: uint<2>, b: uint<3>>
  }

  // CHECK-LABEL: @InferVectorSubindex
  firrtl.module @InferVectorSubindex(in %in : !firrtl.uint<4>, in %clk : !firrtl.clock) {
    // CHECK: firrtl.wire : !firrtl.vector<uint<4>, 10>
    // CHECK: firrtl.reg %clk : !firrtl.clock, !firrtl.vector<uint<4>, 10>
    %w = firrtl.wire : !firrtl.vector<uint, 10>
    %r = firrtl.reg %clk : !firrtl.clock, !firrtl.vector<uint, 10>
    %w_5 = firrtl.subindex %w[5] : !firrtl.vector<uint, 10>
    %r_5 = firrtl.subindex %r[5] : !firrtl.vector<uint, 10>
    firrtl.connect %w_5, %in : !firrtl.uint, !firrtl.uint<4>
    firrtl.connect %r_5, %in : !firrtl.uint, !firrtl.uint<4>
  }

  // CHECK-LABEL: @InferVectorSubaccess
  firrtl.module @InferVectorSubaccess(in %in : !firrtl.uint<4>, in %addr : !firrtl.uint<32>, in %clk : !firrtl.clock) {
    // CHECK: firrtl.wire : !firrtl.vector<uint<4>, 10>
    // CHECK: firrtl.reg %clk : !firrtl.clock, !firrtl.vector<uint<4>, 10>
    %w = firrtl.wire : !firrtl.vector<uint, 10>
    %r = firrtl.reg %clk : !firrtl.clock, !firrtl.vector<uint, 10>
    %w_addr = firrtl.subaccess %w[%addr] : !firrtl.vector<uint, 10>, !firrtl.uint<32>
    %r_addr = firrtl.subaccess %r[%addr] : !firrtl.vector<uint, 10>, !firrtl.uint<32>
    firrtl.connect %w_addr, %in : !firrtl.uint, !firrtl.uint<4>
    firrtl.connect %r_addr, %in : !firrtl.uint, !firrtl.uint<4>
  }

  // CHECK-LABEL: @InferVectorPort
  firrtl.module @InferVectorPort(in %in: !firrtl.vector<uint<4>, 2>, out %out: !firrtl.vector<uint, 2>) {
    // CHECK: firrtl.connect %out, %in : !firrtl.vector<uint<4>, 2>
    firrtl.connect %out, %in : !firrtl.vector<uint, 2>, !firrtl.vector<uint<4>, 2>
  }

  // CHECK-LABEL: @InferVectorFancy
  firrtl.module @InferVectorFancy(in %in : !firrtl.uint<4>) {
    // CHECK: firrtl.wire : !firrtl.vector<uint<4>, 10>
    %wv = firrtl.wire : !firrtl.vector<uint, 10>
    %wv_5 = firrtl.subindex %wv[5] : !firrtl.vector<uint, 10>
    firrtl.connect %wv_5, %in : !firrtl.uint, !firrtl.uint<4>

    // CHECK: firrtl.wire : !firrtl.bundle<a: uint<4>>
    %wb = firrtl.wire : !firrtl.bundle<a: uint>
    %wb_a = firrtl.subfield %wb[a] : !firrtl.bundle<a: uint>

    %wv_2 = firrtl.subindex %wv[2] : !firrtl.vector<uint, 10>
    firrtl.connect %wb_a, %wv_2 : !firrtl.uint, !firrtl.uint
  }

  // CHECK-LABEL: InferElementAfterVector
  firrtl.module @InferElementAfterVector() {
    // CHECK: %w = firrtl.wire : !firrtl.bundle<a: vector<uint<10>, 10>, b: uint<3>>
    %w = firrtl.wire : !firrtl.bundle<a: vector<uint<10>, 10>, b :uint>
    %w_a = firrtl.subfield %w[b] : !firrtl.bundle<a: vector<uint<10>, 10>, b: uint>
    %c2_ui3 = firrtl.constant 2 : !firrtl.uint<3>
    firrtl.connect %w_a, %c2_ui3 : !firrtl.uint, !firrtl.uint<3>
  }

  // CHECK-LABEL: InferComplexBundles
  firrtl.module @InferComplexBundles() {
    // CHECK: %w = firrtl.wire : !firrtl.bundle<a: bundle<v: vector<uint<3>, 10>>, b: bundle<v: vector<uint<3>, 10>>>
    %w = firrtl.wire : !firrtl.bundle<a: bundle<v: vector<uint, 10>>, b: bundle <v: vector<uint, 10>>>
    %w_a = firrtl.subfield %w[a] : !firrtl.bundle<a: bundle<v: vector<uint, 10>>, b: bundle <v: vector<uint, 10>>>
    %w_a_v = firrtl.subfield %w_a[v] : !firrtl.bundle<v : vector<uint, 10>>
    %w_b = firrtl.subfield %w[b] : !firrtl.bundle<a: bundle<v: vector<uint, 10>>, b: bundle <v: vector<uint, 10>>>
    %w_b_v = firrtl.subfield %w_b[v] : !firrtl.bundle<v : vector<uint, 10>>
    firrtl.connect %w_a_v, %w_b_v : !firrtl.vector<uint, 10>, !firrtl.vector<uint, 10>
    %w_b_v_2 = firrtl.subindex %w_b_v[2] : !firrtl.vector<uint, 10>
    %c2_ui3 = firrtl.constant 2 : !firrtl.uint<3>
    firrtl.connect %w_b_v_2, %c2_ui3 : !firrtl.uint, !firrtl.uint<3>
  }

  // CHECK-LABEL: InferComplexVectors
  firrtl.module @InferComplexVectors() {
    // CHECK: %w = firrtl.wire : !firrtl.vector<bundle<a: uint<3>, b: uint<3>>, 10>
    %w = firrtl.wire : !firrtl.vector<bundle<a: uint, b:uint>, 10>
    %w_2 = firrtl.subindex %w[2] : !firrtl.vector<bundle<a: uint, b:uint>, 10>
    %w_2_a = firrtl.subfield %w_2[a] : !firrtl.bundle<a: uint, b: uint>
    %w_4 = firrtl.subindex %w[4] : !firrtl.vector<bundle<a: uint, b:uint>, 10>
    %w_4_b = firrtl.subfield %w_4[b] : !firrtl.bundle<a: uint, b: uint>
    firrtl.connect %w_4_b, %w_2_a : !firrtl.uint, !firrtl.uint
    %c2_ui3 = firrtl.constant 2 : !firrtl.uint<3>
    firrtl.connect %w_2_a, %c2_ui3 : !firrtl.uint, !firrtl.uint<3>
  }

  // CHECK-LABEL: @AttachOne
  // CHECK-SAME: in %a0: !firrtl.analog<8>
  firrtl.module @AttachOne(in %a0: !firrtl.analog<8>) {
    firrtl.attach %a0 : !firrtl.analog<8>
  }

  // CHECK-LABEL: @AttachTwo
  // CHECK-SAME: in %a0: !firrtl.analog<8>
  // CHECK-SAME: in %a1: !firrtl.analog<8>
  firrtl.module @AttachTwo(in %a0: !firrtl.analog<8>, in %a1: !firrtl.analog) {
    firrtl.attach %a0, %a1 : !firrtl.analog<8>, !firrtl.analog
  }

  // CHECK-LABEL: @AttachMany
  // CHECK-SAME: in %a0: !firrtl.analog<8>
  // CHECK-SAME: in %a1: !firrtl.analog<8>
  // CHECK-SAME: in %a2: !firrtl.analog<8>
  // CHECK-SAME: in %a3: !firrtl.analog<8>
  firrtl.module @AttachMany(
    in %a0: !firrtl.analog<8>,
    in %a1: !firrtl.analog,
    in %a2: !firrtl.analog<8>,
    in %a3: !firrtl.analog) {
    firrtl.attach %a0, %a1, %a2, %a3 : !firrtl.analog<8>, !firrtl.analog, !firrtl.analog<8>, !firrtl.analog
  }

  // CHECK-LABEL: @MemScalar
  // CHECK-SAME: out %out: !firrtl.uint<7>
  // CHECK-SAME: out %dbg: !firrtl.probe<vector<uint<7>, 8>>
  firrtl.module @MemScalar(out %out: !firrtl.uint, out %dbg: !firrtl.probe<vector<uint, 8>>) {
    // CHECK: firrtl.mem
    // CHECK-SAME: !firrtl.probe<vector<uint<7>, 8>>
    // CHECK-SAME: data flip: uint<7>
    // CHECK-SAME: data: uint<7>
    // CHECK-SAME: data: uint<7>
    %m_dbg, %m_p0, %m_p1, %m_p2 = firrtl.mem Undefined {
      depth = 8 : i64,
      name = "m",
      portNames = ["dbg", "p0", "p1", "p2"],
      readLatency = 0 : i32,
      writeLatency = 1 : i32} :
      !firrtl.probe<vector<uint, 8>>,
      !firrtl.bundle<addr: uint<3>, en: uint<1>, clk: clock, data flip: uint>,
      !firrtl.bundle<addr: uint<3>, en: uint<1>, clk: clock, data: uint, mask: uint<1>>,
      !firrtl.bundle<addr: uint<3>, en: uint<1>, clk: clock, rdata flip: uint, wmode: uint<1>, wdata: uint, wmask: uint<1>>
    %m_p0_data = firrtl.subfield %m_p0[data] : !firrtl.bundle<addr: uint<3>, en: uint<1>, clk: clock, data flip: uint>
    %m_p1_data = firrtl.subfield %m_p1[data] : !firrtl.bundle<addr: uint<3>, en: uint<1>, clk: clock, data: uint, mask: uint<1>>
    %m_p2_wdata = firrtl.subfield %m_p2[wdata] : !firrtl.bundle<addr: uint<3>, en: uint<1>, clk: clock, rdata flip: uint, wmode: uint<1>, wdata: uint, wmask: uint<1>>
    %c0_ui5 = firrtl.constant 0 : !firrtl.uint<5>
    %c0_ui7 = firrtl.constant 0 : !firrtl.uint<7>
    firrtl.connect %m_p1_data, %c0_ui5 : !firrtl.uint, !firrtl.uint<5>
    firrtl.connect %m_p2_wdata, %c0_ui7 : !firrtl.uint, !firrtl.uint<7>
    firrtl.connect %out, %m_p0_data : !firrtl.uint, !firrtl.uint
    firrtl.ref.define %dbg, %m_dbg : !firrtl.probe<vector<uint, 8>>
    // CHECK:  firrtl.ref.define %dbg, %m_dbg : !firrtl.probe<vector<uint<7>, 8>>
  }

  // CHECK-LABEL: @MemBundle
  // CHECK-SAME: out %out: !firrtl.bundle<a: uint<7>>
  firrtl.module @MemBundle(out %out: !firrtl.bundle<a: uint>) {
    // CHECK: firrtl.mem
    // CHECK-SAME: data flip: bundle<a: uint<7>>
    // CHECK-SAME: data: bundle<a: uint<7>>
    // CHECK-SAME: data: bundle<a: uint<7>>
    %m_p0, %m_p1, %m_p2 = firrtl.mem Undefined {
      depth = 8 : i64,
      name = "m",
      portNames = ["p0", "p1", "p2"],
      readLatency = 0 : i32,
      writeLatency = 1 : i32} :
      !firrtl.bundle<addr: uint<3>, en: uint<1>, clk: clock, data flip: bundle<a: uint>>,
      !firrtl.bundle<addr: uint<3>, en: uint<1>, clk: clock, data: bundle<a: uint>, mask: bundle<a: uint<1>>>,
      !firrtl.bundle<addr: uint<3>, en: uint<1>, clk: clock, rdata flip: bundle<a: uint>, wmode: uint<1>, wdata: bundle<a: uint>, wmask: bundle<a: uint<1>>>
    %m_p0_data = firrtl.subfield %m_p0[data] : !firrtl.bundle<addr: uint<3>, en: uint<1>, clk: clock, data flip: bundle<a: uint>>
    %m_p1_data = firrtl.subfield %m_p1[data] : !firrtl.bundle<addr: uint<3>, en: uint<1>, clk: clock, data: bundle<a: uint>, mask: bundle<a: uint<1>>>
    %m_p2_wdata = firrtl.subfield %m_p2[wdata] : !firrtl.bundle<addr: uint<3>, en: uint<1>, clk: clock, rdata flip: bundle<a: uint>, wmode: uint<1>, wdata: bundle<a: uint>, wmask: bundle<a: uint<1>>>
    %m_p1_data_a = firrtl.subfield %m_p1_data[a] : !firrtl.bundle<a: uint>
    %m_p2_wdata_a = firrtl.subfield %m_p2_wdata[a] : !firrtl.bundle<a: uint>
    %c0_ui5 = firrtl.constant 0 : !firrtl.uint<5>
    %c0_ui7 = firrtl.constant 0 : !firrtl.uint<7>
    firrtl.connect %m_p1_data_a, %c0_ui5 : !firrtl.uint, !firrtl.uint<5>
    firrtl.connect %m_p2_wdata_a, %c0_ui7 : !firrtl.uint, !firrtl.uint<7>
    firrtl.connect %out, %m_p0_data : !firrtl.bundle<a: uint>, !firrtl.bundle<a: uint>
  }

  // Breakable cycles in inter-module width inference.
  // CHECK-LABEL: @InterModuleGoodCycleFoo
  // CHECK-SAME: in %in: !firrtl.uint<42>
  // CHECK-SAME: out %out: !firrtl.uint<39>
  firrtl.module @InterModuleGoodCycleFoo(in %in: !firrtl.uint, out %out: !firrtl.uint) {
    %0 = firrtl.shr %in, 3 : (!firrtl.uint) -> !firrtl.uint
    firrtl.connect %out, %0 : !firrtl.uint, !firrtl.uint
  }
  // CHECK-LABEL: @InterModuleGoodCycleBar
  // CHECK-SAME: out %out: !firrtl.uint<39>
  firrtl.module @InterModuleGoodCycleBar(in %in: !firrtl.uint<42>, out %out: !firrtl.uint) {
    %inst_in, %inst_out = firrtl.instance inst  @InterModuleGoodCycleFoo(in in: !firrtl.uint, out out: !firrtl.uint)
    firrtl.connect %inst_in, %in : !firrtl.uint, !firrtl.uint<42>
    firrtl.connect %inst_in, %inst_out : !firrtl.uint, !firrtl.uint
    firrtl.connect %out, %inst_out : !firrtl.uint, !firrtl.uint
  }

  // CHECK-LABEL: @Issue1271
  firrtl.module @Issue1271(in %clock: !firrtl.clock, in %cond: !firrtl.uint<1>) {
    // CHECK: %a = firrtl.reg %clock  : !firrtl.clock, !firrtl.uint<2>
    // CHECK: %b = firrtl.node %0  : !firrtl.uint<3>
    // CHECK: %c = firrtl.node %1  : !firrtl.uint<2>
    %a = firrtl.reg %clock  : !firrtl.clock, !firrtl.uint
    %c0_ui1 = firrtl.constant 0 : !firrtl.uint<1>
    %0 = firrtl.add %a, %c0_ui1 : (!firrtl.uint, !firrtl.uint<1>) -> !firrtl.uint
    %b = firrtl.node %0  : !firrtl.uint
    %1 = firrtl.tail %b, 1 : (!firrtl.uint) -> !firrtl.uint
    %c = firrtl.node %1  : !firrtl.uint
    %c0_ui2 = firrtl.constant 0 : !firrtl.uint<2>
    %2 = firrtl.mux(%cond, %c0_ui2, %c) : (!firrtl.uint<1>, !firrtl.uint<2>, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %a, %2 : !firrtl.uint, !firrtl.uint
  }

  firrtl.module @Foo() {}

  // CHECK-LABEL: @SubRef
  // CHECK-SAME: out %x: !firrtl.probe<uint<2>>
  // CHECK-SAME: out %y: !firrtl.rwprobe<uint<2>>
  // CHECK-SAME: out %bov_ref: !firrtl.rwprobe<bundle<a: vector<uint<2>, 2>, b: uint<2>>>
  firrtl.module private @SubRef(out %x: !firrtl.probe<uint>, out %y : !firrtl.rwprobe<uint>, out %bov_ref : !firrtl.rwprobe<bundle<a: vector<uint, 2>, b : uint>>) {
    // CHECK: firrtl.wire forceable : !firrtl.uint<2>, !firrtl.rwprobe<uint<2>>
    %w, %w_rw = firrtl.wire forceable : !firrtl.uint, !firrtl.rwprobe<uint>
    %bov, %bov_rw = firrtl.wire forceable : !firrtl.bundle<a: vector<uint, 2>, b flip: uint>, !firrtl.rwprobe<bundle<a: vector<uint, 2>, b : uint>>
    firrtl.ref.define %bov_ref, %bov_rw : !firrtl.rwprobe<bundle<a: vector<uint, 2>, b : uint>>

    %ref_w = firrtl.ref.send %w : !firrtl.uint
    %cast_ref_w = firrtl.ref.cast %ref_w : (!firrtl.probe<uint>) -> !firrtl.probe<uint>
    firrtl.ref.define %x, %cast_ref_w : !firrtl.probe<uint>
    firrtl.ref.define %y, %w_rw : !firrtl.rwprobe<uint>
    // CHECK: firrtl.ref.cast %w_ref : (!firrtl.rwprobe<uint<2>>) -> !firrtl.probe<uint<2>>
    %cast_w_ro = firrtl.ref.cast %w_rw : (!firrtl.rwprobe<uint>) -> !firrtl.probe<uint>

    %c0_ui2 = firrtl.constant 0 : !firrtl.uint<2>
    firrtl.connect %w, %c0_ui2 : !firrtl.uint, !firrtl.uint<2>

    %bov_a = firrtl.subfield %bov[a] : !firrtl.bundle<a: vector<uint, 2>, b flip: uint>
    %bov_a_1 = firrtl.subindex %bov_a[1] : !firrtl.vector<uint, 2>
    %bov_b = firrtl.subfield %bov[b] : !firrtl.bundle<a: vector<uint, 2>, b flip: uint>

    firrtl.connect %w, %c0_ui2 : !firrtl.uint, !firrtl.uint<2>
    firrtl.connect %bov_a_1, %c0_ui2 : !firrtl.uint, !firrtl.uint<2>
    firrtl.connect %bov_b, %c0_ui2 : !firrtl.uint, !firrtl.uint<2>
  }
  // CHECK-LABEL: @Ref
  // CHECK: out x: !firrtl.probe<uint<2>>
  // CHECK-SAME: out y: !firrtl.rwprobe<uint<2>>
  // CHECK: firrtl.ref.resolve %sub_x : !firrtl.probe<uint<2>>
  // CHECK: firrtl.ref.resolve %sub_y : !firrtl.rwprobe<uint<2>>
  firrtl.module @Ref(out %r : !firrtl.uint, out %s : !firrtl.uint) {
    %sub_x, %sub_y, %sub_bov_ref = firrtl.instance sub @SubRef(out x: !firrtl.probe<uint>, out y: !firrtl.rwprobe<uint>, out bov_ref : !firrtl.rwprobe<bundle<a: vector<uint, 2>, b : uint>>)
    %res_x = firrtl.ref.resolve %sub_x : !firrtl.probe<uint>
    %res_y = firrtl.ref.resolve %sub_y : !firrtl.rwprobe<uint>
    firrtl.connect %r, %res_x : !firrtl.uint, !firrtl.uint
    firrtl.connect %s, %res_y : !firrtl.uint, !firrtl.uint

    // CHECK: !firrtl.rwprobe<bundle<a: vector<uint<2>, 2>, b: uint<2>>>
    %read_bov = firrtl.ref.resolve %sub_bov_ref : !firrtl.rwprobe<bundle<a: vector<uint, 2>, b : uint>>
    // CHECK: !firrtl.rwprobe<bundle<a: vector<uint<2>, 2>, b: uint<2>>>
    %bov_ref_a = firrtl.ref.sub %sub_bov_ref[0] : !firrtl.rwprobe<bundle<a: vector<uint, 2>, b : uint>>
    // CHECK: !firrtl.rwprobe<vector<uint<2>, 2>>
    %bov_ref_a_1 = firrtl.ref.sub %bov_ref_a[1] : !firrtl.rwprobe<vector<uint, 2>>
    // CHECK: !firrtl.rwprobe<bundle<a: vector<uint<2>, 2>, b: uint<2>>>
    %bov_ref_b  = firrtl.ref.sub %sub_bov_ref[1] : !firrtl.rwprobe<bundle<a: vector<uint, 2>, b : uint>>

    // CHECK: !firrtl.rwprobe<vector<uint<2>, 2>>
    %bov_a = firrtl.ref.resolve %bov_ref_a : !firrtl.rwprobe<vector<uint,2>>
    // CHECK: !firrtl.rwprobe<uint<2>>
    %bov_a_1 = firrtl.ref.resolve %bov_ref_a_1 : !firrtl.rwprobe<uint>
    // CHECK: !firrtl.rwprobe<uint<2>>
    %bov_b = firrtl.ref.resolve %bov_ref_b : !firrtl.rwprobe<uint>
  }

  // CHECK-LABEL: @ForeignTypes
  firrtl.module @ForeignTypes(in %a: !firrtl.uint<42>, out %b: !firrtl.uint) {
    %0 = firrtl.wire : index
    %1 = firrtl.wire : index
    firrtl.matchingconnect %0, %1 : index
    firrtl.connect %b, %a : !firrtl.uint, !firrtl.uint<42>
    // CHECK-NEXT: [[W0:%.+]] = firrtl.wire : index
    // CHECK-NEXT: [[W1:%.+]] = firrtl.wire : index
    // CHECK-NEXT: firrtl.matchingconnect [[W0]], [[W1]] : index
  }

  // CHECK-LABEL: @Issue4859
  firrtl.module @Issue4859() {
    %invalid = firrtl.invalidvalue : !firrtl.bundle<a: vector<uint, 2>>
    %0 = firrtl.subfield %invalid[a] : !firrtl.bundle<a: vector<uint, 2>>
    %1 = firrtl.subindex %0[0] : !firrtl.vector<uint, 2>
  }

  // CHECK-LABEL: @InferConst
  // CHECK-SAME: out %out: !firrtl.const.bundle<a: uint<1>, b: sint<2>, c: analog<3>, d: vector<uint<4>, 2>>
  firrtl.module @InferConst(in %a: !firrtl.const.uint<1>, in %b: !firrtl.const.sint<2>, in %c: !firrtl.const.analog<3>, in %d: !firrtl.const.vector<uint<4>, 2>,
    out %out: !firrtl.const.bundle<a: uint, b: sint, c: analog, d: vector<uint, 2>>) {
    %0 = firrtl.subfield %out[a] : !firrtl.const.bundle<a: uint, b: sint, c: analog, d: vector<uint, 2>>
    %1 = firrtl.subfield %out[b] : !firrtl.const.bundle<a: uint, b: sint, c: analog, d: vector<uint, 2>>
    %2 = firrtl.subfield %out[c] : !firrtl.const.bundle<a: uint, b: sint, c: analog, d: vector<uint, 2>>
    %3 = firrtl.subfield %out[d] : !firrtl.const.bundle<a: uint, b: sint, c: analog, d: vector<uint, 2>>

    firrtl.connect %0, %a : !firrtl.const.uint, !firrtl.const.uint<1>
    firrtl.connect %1, %b : !firrtl.const.sint, !firrtl.const.sint<2>
    firrtl.attach %2, %c : !firrtl.const.analog, !firrtl.const.analog<3>
    firrtl.connect %3, %d : !firrtl.const.vector<uint, 2>, !firrtl.const.vector<uint<4>, 2>
  }

  // Should not crash when encountering property types.
  // CHECK: firrtl.module @Property(in %a: !firrtl.string)
  firrtl.module @Property(in %a: !firrtl.string) { }

  // CHECK-LABEL: module @MuxIntrinsics
  firrtl.module @MuxIntrinsics(in %sel_0w: !firrtl.uint<0>, in %sel_1w: !firrtl.uint<1>, in %high: !firrtl.uint<1>, in %low: !firrtl.uint<1>, out %out1: !firrtl.uint, out %out2: !firrtl.uint) {
    %c3_ui4 = firrtl.constant 3 : !firrtl.uint<4>
    %c3_ui3 = firrtl.constant 3 : !firrtl.uint<3>
    %c2_ui2 = firrtl.constant 2 : !firrtl.uint<2>
    %c1_ui1 = firrtl.constant 1 : !firrtl.uint<1>
    %c1_ui2 = firrtl.constant 1 : !firrtl.uint<2>
    %c0_ui1 = firrtl.constant 0 : !firrtl.uint<1>
    %c1 = firrtl.constant 0: !firrtl.uint
    %sel = firrtl.wire : !firrtl.uint
    firrtl.connect %sel, %sel_0w : !firrtl.uint, !firrtl.uint<0>
    // CHECK: firrtl.int.mux2cell
    // CHECK-SAME: (!firrtl.uint<0>, !firrtl.uint<1>, !firrtl.uint<1>) -> !firrtl.uint<1>
    %0 = firrtl.int.mux2cell(%sel, %c0_ui1, %c1) : (!firrtl.uint, !firrtl.uint<1>, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %out1, %0: !firrtl.uint, !firrtl.uint
    %sel2 = firrtl.wire : !firrtl.uint
    firrtl.connect %sel2, %sel_1w : !firrtl.uint, !firrtl.uint<1>
    // CHECK: firrtl.int.mux4cell
    // CHECK-SAME: (!firrtl.uint<1>, !firrtl.uint<1>, !firrtl.uint<2>, !firrtl.uint<3>, !firrtl.uint<1>) -> !firrtl.uint<3>
    %1 = firrtl.int.mux4cell(%sel2, %c1_ui1, %c2_ui2, %c3_ui3, %c1) : (!firrtl.uint, !firrtl.uint<1>, !firrtl.uint<2>, !firrtl.uint<3>, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %out2, %1: !firrtl.uint, !firrtl.uint
  }

  // CHECK-LABEL: module @RWProbePort
  // CHECK-SAME: rwprobe<uint<1>>
  // CHECK-SAME: rwprobe<uint<2>>
  firrtl.module @RWProbePort(in %in: !firrtl.bundle<a: vector<uint<1>, 2>, b: uint<2>>,
                             out %p: !firrtl.rwprobe<uint>,
                             out %p2: !firrtl.rwprobe<uint>) {
    // CHECK-NEXT: bundle<a: vector<uint<1>, 2>, b: uint<2>>
    // CHECK-SAME: rwprobe<uint<1>>
    // CHECK-SAME: rwprobe<uint<2>>
    %c_in, %c_p, %c_p2 = firrtl.instance c @RWProbePortChild(in in: !firrtl.bundle<a: vector<uint, 2>, b: uint>, out p: !firrtl.rwprobe<uint>, out p2: !firrtl.rwprobe<uint>)
    // CHECK-NEXT: firrtl.connect %c_in, %in : !firrtl.bundle<a: vector<uint<1>, 2>, b: uint<2>>
   firrtl.connect %c_in, %in : !firrtl.bundle<a: vector<uint, 2>, b: uint>, !firrtl.bundle<a: vector<uint<1>, 2>, b: uint<2>>
    // CHECK-NEXT: rwprobe<uint<1>>
    firrtl.ref.define %p, %c_p : !firrtl.rwprobe<uint>
    // CHECK-NEXT: rwprobe<uint<2>>
    firrtl.ref.define %p2, %c_p2 : !firrtl.rwprobe<uint>
  }
  // CHECK-LABEL: module private @RWProbePortChild(
  // CHECK-SAME: %in: !firrtl.bundle<a: vector<uint<1>, 2>, b: uint<2>>
  // CHECK-SAME: %p: !firrtl.rwprobe<uint<1>>
  // CHECK-SAME: %p2: !firrtl.rwprobe<uint<2>>
  // CHECK-NEXT: ref.rwprobe {{.+}} : !firrtl.rwprobe<uint<1>>
  // CHECK-NEXT: ref.rwprobe {{.+}} : !firrtl.rwprobe<uint<2>>
  firrtl.module private @RWProbePortChild(in %in: !firrtl.bundle<a: vector<uint, 2>, b: uint> sym [<@in_a_1,3,public>,<@in_b,4,public>],
                                          out %p: !firrtl.rwprobe<uint>,
                                          out %p2: !firrtl.rwprobe<uint>) {
    %0 = firrtl.ref.rwprobe <@RWProbePortChild::@in_a_1> : !firrtl.rwprobe<uint>
    %1 = firrtl.ref.rwprobe <@RWProbePortChild::@in_b> : !firrtl.rwprobe<uint>
    firrtl.ref.define %p, %0 : !firrtl.rwprobe<uint>
    firrtl.ref.define %p2, %1 : !firrtl.rwprobe<uint>
  }

  // https://github.com/llvm/circt/issues/5983
  // Just check propassign doesn't cause an error.
  firrtl.module private @StringAndUInt(in %x: !firrtl.uint<5>,
                                      out %y: !firrtl.uint,
                                      out %s: !firrtl.string) {
    firrtl.connect %y, %x : !firrtl.uint, !firrtl.uint<5>
    %0 = firrtl.string "test"
    firrtl.propassign %s, %0 : !firrtl.string
  }

  // Make sure it doesn't crash.
  firrtl.module private @NullaryCat() {
    %0 = firrtl.cat : () -> !firrtl.uint<0>
  }

  // https://github.com/llvm/circt/issues/6742
  // Deep diamond width-constraint DAG should complete in linear time rather
  // than exponential O(2^D) during cycle checking.
  // CHECK-LABEL: firrtl.module private @Issue6742DiamondShlXor
  // CHECK-SAME: out %out: !firrtl.uint<66>
  firrtl.module private @Issue6742DiamondShlXor(in %data: !firrtl.uint<2>, out %out: !firrtl.uint) {
    %w_0 = firrtl.wire : !firrtl.uint
    %w_1 = firrtl.wire : !firrtl.uint
    %w_2 = firrtl.wire : !firrtl.uint
    %w_3 = firrtl.wire : !firrtl.uint
    %w_4 = firrtl.wire : !firrtl.uint
    %w_5 = firrtl.wire : !firrtl.uint
    %w_6 = firrtl.wire : !firrtl.uint
    %w_7 = firrtl.wire : !firrtl.uint
    %w_8 = firrtl.wire : !firrtl.uint
    %w_9 = firrtl.wire : !firrtl.uint
    %w_10 = firrtl.wire : !firrtl.uint
    %w_11 = firrtl.wire : !firrtl.uint
    %w_12 = firrtl.wire : !firrtl.uint
    %w_13 = firrtl.wire : !firrtl.uint
    %w_14 = firrtl.wire : !firrtl.uint
    %w_15 = firrtl.wire : !firrtl.uint
    %w_16 = firrtl.wire : !firrtl.uint
    %w_17 = firrtl.wire : !firrtl.uint
    %w_18 = firrtl.wire : !firrtl.uint
    %w_19 = firrtl.wire : !firrtl.uint
    %w_20 = firrtl.wire : !firrtl.uint
    %w_21 = firrtl.wire : !firrtl.uint
    %w_22 = firrtl.wire : !firrtl.uint
    %w_23 = firrtl.wire : !firrtl.uint
    %w_24 = firrtl.wire : !firrtl.uint
    %w_25 = firrtl.wire : !firrtl.uint
    %w_26 = firrtl.wire : !firrtl.uint
    %w_27 = firrtl.wire : !firrtl.uint
    %w_28 = firrtl.wire : !firrtl.uint
    %w_29 = firrtl.wire : !firrtl.uint
    %w_30 = firrtl.wire : !firrtl.uint
    %w_31 = firrtl.wire : !firrtl.uint
    %w_32 = firrtl.wire : !firrtl.uint
    %w_33 = firrtl.wire : !firrtl.uint
    %w_34 = firrtl.wire : !firrtl.uint
    %w_35 = firrtl.wire : !firrtl.uint
    %w_36 = firrtl.wire : !firrtl.uint
    %w_37 = firrtl.wire : !firrtl.uint
    %w_38 = firrtl.wire : !firrtl.uint
    %w_39 = firrtl.wire : !firrtl.uint
    %w_40 = firrtl.wire : !firrtl.uint
    %w_41 = firrtl.wire : !firrtl.uint
    %w_42 = firrtl.wire : !firrtl.uint
    %w_43 = firrtl.wire : !firrtl.uint
    %w_44 = firrtl.wire : !firrtl.uint
    %w_45 = firrtl.wire : !firrtl.uint
    %w_46 = firrtl.wire : !firrtl.uint
    %w_47 = firrtl.wire : !firrtl.uint
    %w_48 = firrtl.wire : !firrtl.uint
    %w_49 = firrtl.wire : !firrtl.uint
    %w_50 = firrtl.wire : !firrtl.uint
    %w_51 = firrtl.wire : !firrtl.uint
    %w_52 = firrtl.wire : !firrtl.uint
    %w_53 = firrtl.wire : !firrtl.uint
    %w_54 = firrtl.wire : !firrtl.uint
    %w_55 = firrtl.wire : !firrtl.uint
    %w_56 = firrtl.wire : !firrtl.uint
    %w_57 = firrtl.wire : !firrtl.uint
    %w_58 = firrtl.wire : !firrtl.uint
    %w_59 = firrtl.wire : !firrtl.uint
    %w_60 = firrtl.wire : !firrtl.uint
    %w_61 = firrtl.wire : !firrtl.uint
    %w_62 = firrtl.wire : !firrtl.uint
    %w_63 = firrtl.wire : !firrtl.uint
    %s_0 = firrtl.shl %data, 1 : (!firrtl.uint<2>) -> !firrtl.uint<3>
    %x_0 = firrtl.xor %data, %s_0 : (!firrtl.uint<2>, !firrtl.uint<3>) -> !firrtl.uint<3>
    firrtl.connect %w_0, %x_0 : !firrtl.uint, !firrtl.uint<3>
    %s_1 = firrtl.shl %w_0, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_1 = firrtl.xor %w_0, %s_1 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_1, %x_1 : !firrtl.uint, !firrtl.uint
    %s_2 = firrtl.shl %w_1, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_2 = firrtl.xor %w_1, %s_2 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_2, %x_2 : !firrtl.uint, !firrtl.uint
    %s_3 = firrtl.shl %w_2, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_3 = firrtl.xor %w_2, %s_3 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_3, %x_3 : !firrtl.uint, !firrtl.uint
    %s_4 = firrtl.shl %w_3, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_4 = firrtl.xor %w_3, %s_4 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_4, %x_4 : !firrtl.uint, !firrtl.uint
    %s_5 = firrtl.shl %w_4, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_5 = firrtl.xor %w_4, %s_5 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_5, %x_5 : !firrtl.uint, !firrtl.uint
    %s_6 = firrtl.shl %w_5, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_6 = firrtl.xor %w_5, %s_6 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_6, %x_6 : !firrtl.uint, !firrtl.uint
    %s_7 = firrtl.shl %w_6, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_7 = firrtl.xor %w_6, %s_7 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_7, %x_7 : !firrtl.uint, !firrtl.uint
    %s_8 = firrtl.shl %w_7, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_8 = firrtl.xor %w_7, %s_8 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_8, %x_8 : !firrtl.uint, !firrtl.uint
    %s_9 = firrtl.shl %w_8, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_9 = firrtl.xor %w_8, %s_9 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_9, %x_9 : !firrtl.uint, !firrtl.uint
    %s_10 = firrtl.shl %w_9, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_10 = firrtl.xor %w_9, %s_10 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_10, %x_10 : !firrtl.uint, !firrtl.uint
    %s_11 = firrtl.shl %w_10, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_11 = firrtl.xor %w_10, %s_11 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_11, %x_11 : !firrtl.uint, !firrtl.uint
    %s_12 = firrtl.shl %w_11, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_12 = firrtl.xor %w_11, %s_12 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_12, %x_12 : !firrtl.uint, !firrtl.uint
    %s_13 = firrtl.shl %w_12, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_13 = firrtl.xor %w_12, %s_13 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_13, %x_13 : !firrtl.uint, !firrtl.uint
    %s_14 = firrtl.shl %w_13, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_14 = firrtl.xor %w_13, %s_14 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_14, %x_14 : !firrtl.uint, !firrtl.uint
    %s_15 = firrtl.shl %w_14, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_15 = firrtl.xor %w_14, %s_15 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_15, %x_15 : !firrtl.uint, !firrtl.uint
    %s_16 = firrtl.shl %w_15, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_16 = firrtl.xor %w_15, %s_16 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_16, %x_16 : !firrtl.uint, !firrtl.uint
    %s_17 = firrtl.shl %w_16, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_17 = firrtl.xor %w_16, %s_17 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_17, %x_17 : !firrtl.uint, !firrtl.uint
    %s_18 = firrtl.shl %w_17, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_18 = firrtl.xor %w_17, %s_18 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_18, %x_18 : !firrtl.uint, !firrtl.uint
    %s_19 = firrtl.shl %w_18, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_19 = firrtl.xor %w_18, %s_19 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_19, %x_19 : !firrtl.uint, !firrtl.uint
    %s_20 = firrtl.shl %w_19, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_20 = firrtl.xor %w_19, %s_20 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_20, %x_20 : !firrtl.uint, !firrtl.uint
    %s_21 = firrtl.shl %w_20, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_21 = firrtl.xor %w_20, %s_21 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_21, %x_21 : !firrtl.uint, !firrtl.uint
    %s_22 = firrtl.shl %w_21, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_22 = firrtl.xor %w_21, %s_22 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_22, %x_22 : !firrtl.uint, !firrtl.uint
    %s_23 = firrtl.shl %w_22, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_23 = firrtl.xor %w_22, %s_23 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_23, %x_23 : !firrtl.uint, !firrtl.uint
    %s_24 = firrtl.shl %w_23, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_24 = firrtl.xor %w_23, %s_24 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_24, %x_24 : !firrtl.uint, !firrtl.uint
    %s_25 = firrtl.shl %w_24, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_25 = firrtl.xor %w_24, %s_25 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_25, %x_25 : !firrtl.uint, !firrtl.uint
    %s_26 = firrtl.shl %w_25, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_26 = firrtl.xor %w_25, %s_26 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_26, %x_26 : !firrtl.uint, !firrtl.uint
    %s_27 = firrtl.shl %w_26, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_27 = firrtl.xor %w_26, %s_27 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_27, %x_27 : !firrtl.uint, !firrtl.uint
    %s_28 = firrtl.shl %w_27, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_28 = firrtl.xor %w_27, %s_28 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_28, %x_28 : !firrtl.uint, !firrtl.uint
    %s_29 = firrtl.shl %w_28, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_29 = firrtl.xor %w_28, %s_29 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_29, %x_29 : !firrtl.uint, !firrtl.uint
    %s_30 = firrtl.shl %w_29, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_30 = firrtl.xor %w_29, %s_30 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_30, %x_30 : !firrtl.uint, !firrtl.uint
    %s_31 = firrtl.shl %w_30, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_31 = firrtl.xor %w_30, %s_31 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_31, %x_31 : !firrtl.uint, !firrtl.uint
    %s_32 = firrtl.shl %w_31, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_32 = firrtl.xor %w_31, %s_32 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_32, %x_32 : !firrtl.uint, !firrtl.uint
    %s_33 = firrtl.shl %w_32, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_33 = firrtl.xor %w_32, %s_33 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_33, %x_33 : !firrtl.uint, !firrtl.uint
    %s_34 = firrtl.shl %w_33, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_34 = firrtl.xor %w_33, %s_34 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_34, %x_34 : !firrtl.uint, !firrtl.uint
    %s_35 = firrtl.shl %w_34, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_35 = firrtl.xor %w_34, %s_35 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_35, %x_35 : !firrtl.uint, !firrtl.uint
    %s_36 = firrtl.shl %w_35, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_36 = firrtl.xor %w_35, %s_36 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_36, %x_36 : !firrtl.uint, !firrtl.uint
    %s_37 = firrtl.shl %w_36, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_37 = firrtl.xor %w_36, %s_37 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_37, %x_37 : !firrtl.uint, !firrtl.uint
    %s_38 = firrtl.shl %w_37, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_38 = firrtl.xor %w_37, %s_38 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_38, %x_38 : !firrtl.uint, !firrtl.uint
    %s_39 = firrtl.shl %w_38, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_39 = firrtl.xor %w_38, %s_39 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_39, %x_39 : !firrtl.uint, !firrtl.uint
    %s_40 = firrtl.shl %w_39, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_40 = firrtl.xor %w_39, %s_40 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_40, %x_40 : !firrtl.uint, !firrtl.uint
    %s_41 = firrtl.shl %w_40, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_41 = firrtl.xor %w_40, %s_41 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_41, %x_41 : !firrtl.uint, !firrtl.uint
    %s_42 = firrtl.shl %w_41, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_42 = firrtl.xor %w_41, %s_42 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_42, %x_42 : !firrtl.uint, !firrtl.uint
    %s_43 = firrtl.shl %w_42, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_43 = firrtl.xor %w_42, %s_43 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_43, %x_43 : !firrtl.uint, !firrtl.uint
    %s_44 = firrtl.shl %w_43, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_44 = firrtl.xor %w_43, %s_44 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_44, %x_44 : !firrtl.uint, !firrtl.uint
    %s_45 = firrtl.shl %w_44, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_45 = firrtl.xor %w_44, %s_45 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_45, %x_45 : !firrtl.uint, !firrtl.uint
    %s_46 = firrtl.shl %w_45, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_46 = firrtl.xor %w_45, %s_46 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_46, %x_46 : !firrtl.uint, !firrtl.uint
    %s_47 = firrtl.shl %w_46, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_47 = firrtl.xor %w_46, %s_47 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_47, %x_47 : !firrtl.uint, !firrtl.uint
    %s_48 = firrtl.shl %w_47, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_48 = firrtl.xor %w_47, %s_48 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_48, %x_48 : !firrtl.uint, !firrtl.uint
    %s_49 = firrtl.shl %w_48, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_49 = firrtl.xor %w_48, %s_49 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_49, %x_49 : !firrtl.uint, !firrtl.uint
    %s_50 = firrtl.shl %w_49, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_50 = firrtl.xor %w_49, %s_50 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_50, %x_50 : !firrtl.uint, !firrtl.uint
    %s_51 = firrtl.shl %w_50, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_51 = firrtl.xor %w_50, %s_51 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_51, %x_51 : !firrtl.uint, !firrtl.uint
    %s_52 = firrtl.shl %w_51, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_52 = firrtl.xor %w_51, %s_52 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_52, %x_52 : !firrtl.uint, !firrtl.uint
    %s_53 = firrtl.shl %w_52, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_53 = firrtl.xor %w_52, %s_53 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_53, %x_53 : !firrtl.uint, !firrtl.uint
    %s_54 = firrtl.shl %w_53, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_54 = firrtl.xor %w_53, %s_54 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_54, %x_54 : !firrtl.uint, !firrtl.uint
    %s_55 = firrtl.shl %w_54, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_55 = firrtl.xor %w_54, %s_55 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_55, %x_55 : !firrtl.uint, !firrtl.uint
    %s_56 = firrtl.shl %w_55, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_56 = firrtl.xor %w_55, %s_56 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_56, %x_56 : !firrtl.uint, !firrtl.uint
    %s_57 = firrtl.shl %w_56, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_57 = firrtl.xor %w_56, %s_57 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_57, %x_57 : !firrtl.uint, !firrtl.uint
    %s_58 = firrtl.shl %w_57, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_58 = firrtl.xor %w_57, %s_58 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_58, %x_58 : !firrtl.uint, !firrtl.uint
    %s_59 = firrtl.shl %w_58, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_59 = firrtl.xor %w_58, %s_59 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_59, %x_59 : !firrtl.uint, !firrtl.uint
    %s_60 = firrtl.shl %w_59, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_60 = firrtl.xor %w_59, %s_60 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_60, %x_60 : !firrtl.uint, !firrtl.uint
    %s_61 = firrtl.shl %w_60, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_61 = firrtl.xor %w_60, %s_61 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_61, %x_61 : !firrtl.uint, !firrtl.uint
    %s_62 = firrtl.shl %w_61, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_62 = firrtl.xor %w_61, %s_62 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_62, %x_62 : !firrtl.uint, !firrtl.uint
    %s_63 = firrtl.shl %w_62, 1 : (!firrtl.uint) -> !firrtl.uint
    %x_63 = firrtl.xor %w_62, %s_63 : (!firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_63, %x_63 : !firrtl.uint, !firrtl.uint
    firrtl.connect %out, %w_63 : !firrtl.uint, !firrtl.uint
  }

  // Intra-SCC breakable cyclic diamond should complete in polynomial time via
  // per-variable memoization.
  // CHECK-LABEL: firrtl.module private @Issue6742BreakableCyclicDiamond
  // CHECK-SAME: out %out: !firrtl.uint<8>
  firrtl.module private @Issue6742BreakableCyclicDiamond(
      in %clk: !firrtl.clock, in %sel: !firrtl.uint<1>,
      in %data: !firrtl.uint<8>, out %out: !firrtl.uint) {
    %r = firrtl.reg %clk : !firrtl.clock, !firrtl.uint
    %w_0 = firrtl.wire : !firrtl.uint
    %w_1 = firrtl.wire : !firrtl.uint
    %w_2 = firrtl.wire : !firrtl.uint
    %w_3 = firrtl.wire : !firrtl.uint
    %w_4 = firrtl.wire : !firrtl.uint
    %w_5 = firrtl.wire : !firrtl.uint
    %w_6 = firrtl.wire : !firrtl.uint
    %w_7 = firrtl.wire : !firrtl.uint
    %w_8 = firrtl.wire : !firrtl.uint
    %w_9 = firrtl.wire : !firrtl.uint
    %w_10 = firrtl.wire : !firrtl.uint
    %w_11 = firrtl.wire : !firrtl.uint
    %w_12 = firrtl.wire : !firrtl.uint
    %w_13 = firrtl.wire : !firrtl.uint
    %w_14 = firrtl.wire : !firrtl.uint
    %w_15 = firrtl.wire : !firrtl.uint
    %m_0 = firrtl.mux(%sel, %r, %r) : (!firrtl.uint<1>, !firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_0, %m_0 : !firrtl.uint, !firrtl.uint
    %m_1 = firrtl.mux(%sel, %w_0, %w_0) : (!firrtl.uint<1>, !firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_1, %m_1 : !firrtl.uint, !firrtl.uint
    %m_2 = firrtl.mux(%sel, %w_1, %w_1) : (!firrtl.uint<1>, !firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_2, %m_2 : !firrtl.uint, !firrtl.uint
    %m_3 = firrtl.mux(%sel, %w_2, %w_2) : (!firrtl.uint<1>, !firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_3, %m_3 : !firrtl.uint, !firrtl.uint
    %m_4 = firrtl.mux(%sel, %w_3, %w_3) : (!firrtl.uint<1>, !firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_4, %m_4 : !firrtl.uint, !firrtl.uint
    %m_5 = firrtl.mux(%sel, %w_4, %w_4) : (!firrtl.uint<1>, !firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_5, %m_5 : !firrtl.uint, !firrtl.uint
    %m_6 = firrtl.mux(%sel, %w_5, %w_5) : (!firrtl.uint<1>, !firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_6, %m_6 : !firrtl.uint, !firrtl.uint
    %m_7 = firrtl.mux(%sel, %w_6, %w_6) : (!firrtl.uint<1>, !firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_7, %m_7 : !firrtl.uint, !firrtl.uint
    %m_8 = firrtl.mux(%sel, %w_7, %w_7) : (!firrtl.uint<1>, !firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_8, %m_8 : !firrtl.uint, !firrtl.uint
    %m_9 = firrtl.mux(%sel, %w_8, %w_8) : (!firrtl.uint<1>, !firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_9, %m_9 : !firrtl.uint, !firrtl.uint
    %m_10 = firrtl.mux(%sel, %w_9, %w_9) : (!firrtl.uint<1>, !firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_10, %m_10 : !firrtl.uint, !firrtl.uint
    %m_11 = firrtl.mux(%sel, %w_10, %w_10) : (!firrtl.uint<1>, !firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_11, %m_11 : !firrtl.uint, !firrtl.uint
    %m_12 = firrtl.mux(%sel, %w_11, %w_11) : (!firrtl.uint<1>, !firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_12, %m_12 : !firrtl.uint, !firrtl.uint
    %m_13 = firrtl.mux(%sel, %w_12, %w_12) : (!firrtl.uint<1>, !firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_13, %m_13 : !firrtl.uint, !firrtl.uint
    %m_14 = firrtl.mux(%sel, %w_13, %w_13) : (!firrtl.uint<1>, !firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_14, %m_14 : !firrtl.uint, !firrtl.uint
    %m_15 = firrtl.mux(%sel, %w_14, %w_14) : (!firrtl.uint<1>, !firrtl.uint, !firrtl.uint) -> !firrtl.uint
    firrtl.connect %w_15, %m_15 : !firrtl.uint, !firrtl.uint
    %fb = firrtl.mux(%sel, %w_15, %data) : (!firrtl.uint<1>, !firrtl.uint, !firrtl.uint<8>) -> !firrtl.uint
    firrtl.connect %r, %fb : !firrtl.uint, !firrtl.uint
    firrtl.connect %out, %r : !firrtl.uint, !firrtl.uint
  }
}
