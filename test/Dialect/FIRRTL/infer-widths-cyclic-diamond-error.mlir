// RUN: not circt-opt --pass-pipeline='builtin.module(firrtl.circuit(firrtl-infer-widths))' %s 2>&1 | FileCheck %s

// Unbreakable cyclic diamond of depth 16 should report errors and deduplicated
// notes in polynomial time rather than exploding into millions of duplicate
// diagnostic lines.
// CHECK: error: 'firrtl.reg' op is constrained to be wider than itself
// CHECK: note: constrained width W >= W+1 here:
// CHECK: %shl = firrtl.shl %w_15, 1
// CHECK: note: constrained width W >= W+1 here:
// CHECK: %fb = firrtl.mux(%sel, %shl, %data)
// CHECK: note: constrained width W >= W+1 here:
// CHECK: firrtl.connect %r, %fb
// CHECK: error: 'firrtl.wire' op is constrained to be wider than itself
// CHECK: %w_0 = firrtl.wire

firrtl.circuit "UnbreakableCyclicDiamond" {
  firrtl.module @UnbreakableCyclicDiamond(in %clk: !firrtl.clock, in %sel: !firrtl.uint<1>, in %data: !firrtl.uint<8>, out %out: !firrtl.uint) {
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
    %shl = firrtl.shl %w_15, 1 : (!firrtl.uint) -> !firrtl.uint
    %fb = firrtl.mux(%sel, %shl, %data) : (!firrtl.uint<1>, !firrtl.uint, !firrtl.uint<8>) -> !firrtl.uint
    firrtl.connect %r, %fb : !firrtl.uint, !firrtl.uint
    firrtl.connect %out, %r : !firrtl.uint, !firrtl.uint
  }
}
