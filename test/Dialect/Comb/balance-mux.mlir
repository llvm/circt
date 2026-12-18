// RUN: circt-opt %s --pass-pipeline='builtin.module(hw.module(comb-balance-mux{mux-chain-threshold=4}))' | FileCheck %s
// RUN: circt-opt %s --pass-pipeline='builtin.module(hw.module(comb-balance-mux{mux-chain-threshold=2}))' | FileCheck %s --check-prefix=MIN2
// RUN: circt-opt %s --pass-pipeline='builtin.module(hw.module(comb-balance-mux{mux-chain-threshold=1}))' | FileCheck %s --check-prefix=MIN1
// RUN: circt-opt %s --pass-pipeline='builtin.module(hw.module(comb-balance-mux{mux-chain-threshold=4 max-dense-index-width=0}))' | FileCheck %s --check-prefix=BINARYTREE

// CHECK-LABEL: hw.module @priori_mux_false_side_chain
hw.module @priori_mux_false_side_chain(in %cond0: i1, in %cond1: i1, in %cond2: i1, in %cond3: i1, in %cond4: i1, out output: i32) {
  %c0_i32 = hw.constant 0 : i32
  %c1_i32 = hw.constant 1 : i32
  %c2_i32 = hw.constant 2 : i32
  %c3_i32 = hw.constant 3 : i32
  %c4_i32 = hw.constant 4 : i32
  %c5_i32 = hw.constant 5 : i32
  // Create a long chain of muxes (false-side chain)
  // mux(c0, r0, mux(c1, r1, mux(c2, r2, ...)))
  // => mux(or(c0, c1, c2), mux(or(c0, c1), mux(c0, r0, r1), r2), mux(..))
  %mux5 = comb.mux %cond4, %c5_i32, %c0_i32 : i32
  %mux4 = comb.mux %cond3, %c4_i32, %mux5 : i32
  %mux3 = comb.mux %cond2, %c3_i32, %mux4 : i32
  %mux2 = comb.mux %cond1, %c2_i32, %mux3 : i32
  %mux1 = comb.mux %cond0, %c1_i32, %mux2 : i32
  // CHECK:      %[[MUX0:.*]] = comb.mux %cond0, %c1_i32, %c2_i32 : i32
  // CHECK-NEXT: %[[OR1:.*]] = comb.or bin %cond0, %cond1 : i1
  // CHECK-NEXT: %[[MUX1:.*]] = comb.mux %[[OR1]], %[[MUX0]], %c3_i32 : i32
  // CHECK-NEXT: %[[MUX2:.*]] = comb.mux %cond4, %c5_i32, %c0_i32 : i32
  // CHECK-NEXT: %[[MUX3:.*]] = comb.mux %cond3, %c4_i32, %[[MUX2]] : i32
  // CHECK-NEXT: %[[OR2:.*]] = comb.or bin %cond0, %cond1, %cond2 : i1
  // CHECK-NEXT: %[[MUX4:.*]] = comb.mux %[[OR2]], %[[MUX1]], %[[MUX3]] : i32
  // CHECK-NEXT: hw.output %[[MUX4]] : i32
  hw.output %mux1 : i32
}

// CHECK-LABEL: hw.module @priori_mux_true_side_chain
hw.module @priori_mux_true_side_chain(in %cond0: i1, in %cond1: i1, in %cond2: i1, in %cond3: i1, in %cond4: i1, in %cond5: i1, out output: i32) {
  %c0_i32 = hw.constant 0 : i32
  %c1_i32 = hw.constant 1 : i32
  %c2_i32 = hw.constant 2 : i32
  %c3_i32 = hw.constant 3 : i32
  %c4_i32 = hw.constant 4 : i32
  %c5_i32 = hw.constant 5 : i32

  // Create a long chain of muxes (true-side chain)
  // mux(c0, mux(c1, mux(c2, ...), r1), r0)
  // => mux(or(!c0, !c1, !c2), mux(or(!c0, !c1), mux(!c0, r0, r1), r2), mux(...))
  // CHECK:      %[[XOR0:.*]] = comb.xor bin %cond0, %true : i1
  // CHECK-NEXT: %[[XOR1:.*]] = comb.xor bin %cond1, %true : i1
  // CHECK-NEXT: %[[XOR2:.*]] = comb.xor bin %cond2, %true : i1
  // CHECK-NEXT: %[[XOR3:.*]] = comb.xor bin %cond3, %true : i1
  // CHECK-NEXT: %[[XOR4:.*]] = comb.xor bin %cond4, %true : i1
  // CHECK-NEXT: %[[MUX0:.*]] = comb.mux %[[XOR0]], %c1_i32, %c2_i32 : i32
  // CHECK-NEXT: %[[OR0:.*]] = comb.or bin %[[XOR0]], %[[XOR1]] : i1
  // CHECK-NEXT: %[[MUX1:.*]] = comb.mux %[[OR0]], %[[MUX0]], %c3_i32 : i32
  // CHECK-NEXT: %[[MUX2:.*]] = comb.mux %[[XOR4]], %c0_i32, %c5_i32 : i32
  // CHECK-NEXT: %[[MUX3:.*]] = comb.mux %[[XOR3]], %c4_i32, %[[MUX2]] : i32
  // CHECK-NEXT: %[[OR1:.*]] = comb.or bin %[[XOR0]], %[[XOR1]], %[[XOR2]] : i1
  %mux5 = comb.mux %cond4, %c5_i32, %c0_i32 : i32
  %mux4 = comb.mux %cond3, %mux5, %c4_i32 : i32
  %mux3 = comb.mux %cond2, %mux4, %c3_i32 : i32
  %mux2 = comb.mux %cond1, %mux3, %c2_i32 : i32
  %mux1 = comb.mux %cond0, %mux2, %c1_i32 : i32

  hw.output %mux1 : i32
}


// CHECK-LABEL: hw.module @test_duplicate
hw.module @test_duplicate(in %cond0: i1, in %cond1: i1, in %cond2: i1, in %cond3: i1, in %cond4: i1, in %cond5: i1, in %cond6: i1, out output: i32) {
  %c0_i32 = hw.constant 0 : i32
  %c1_i32 = hw.constant 1 : i32
  %c2_i32 = hw.constant 2 : i32
  %c3_i32 = hw.constant 3 : i32
  %c4_i32 = hw.constant 4 : i32

  // mux2_dup's condition is duplicated in the tree.
  // Ensure that the duplicated condition is only evaluated once.
  // CHECK:      %[[MUX0:.*]] = comb.mux %cond0, %c1_i32, %c2_i32 : i32
  // CHECK-NEXT: %[[MUX1:.*]] = comb.mux %cond3, %c4_i32, %c0_i32 : i32
  // CHECK-NEXT: %[[MUX2:.*]] = comb.mux %cond2, %c3_i32, %[[MUX1]] : i32
  // CHECK-NEXT: %[[OR:.*]] = comb.or bin %cond0, %cond1 : i1
  // CHECK-NEXT: %[[MUX3:.*]] = comb.mux %[[OR]], %[[MUX0]], %[[MUX2]] : i32
  // CHECK-NEXT: hw.output %[[MUX3]] : i32
  %mux4 = comb.mux %cond3, %c4_i32, %c0_i32 : i32
  %mux2_dup = comb.mux %cond0, %c3_i32, %mux4 : i32
  %mux3 = comb.mux %cond2, %c3_i32, %mux2_dup : i32
  %mux2 = comb.mux %cond1, %c2_i32, %mux3 : i32
  %mux1 = comb.mux %cond0, %c1_i32, %mux2 : i32
  hw.output %mux1 : i32
}

// CHECK-LABEL: hw.module @test_index_comparison
// BINARYTREE-LABEL: hw.module @test_index_comparison
hw.module @test_index_comparison(in %index: i4, out output: i32) {
  %c0_i4 = hw.constant 0 : i4
  %c1_i4 = hw.constant 1 : i4
  %c2_i4 = hw.constant 2 : i4
  %c3_i4 = hw.constant 3 : i4
  %c4_i4 = hw.constant 4 : i4
  %c0_i32 = hw.constant 0 : i32
  %c1_i32 = hw.constant 1 : i32
  %c2_i32 = hw.constant 2 : i32
  %c3_i32 = hw.constant 3 : i32
  %c4_i32 = hw.constant 4 : i32

  // Create a mux chain that compares index against constants
  // This represents:
  //   if (index == 0) 0
  //   else if (index == 1) 1
  //   else if (index == 2) 2
  //   else if (index == 3) 3
  //   else 4
  %cmp0 = comb.icmp eq %index, %c0_i4 : i4
  %cmp1 = comb.icmp eq %index, %c1_i4 : i4
  %cmp2 = comb.icmp eq %index, %c2_i4 : i4
  %cmp3 = comb.icmp eq %index, %c3_i4 : i4
  %mux4 = comb.mux %cmp3, %c3_i32, %c4_i32 : i32
  %mux3 = comb.mux %cmp2, %c2_i32, %mux4 : i32
  %mux2 = comb.mux %cmp1, %c1_i32, %mux3 : i32
  %mux1 = comb.mux %cmp0, %c0_i32, %mux2 : i32
  // CHECK:     %[[EXTRACT0:.*]] = comb.extract %index from 0 : (i4) -> i1
  // CHECK-NEXT: %[[EXTRACT1:.*]] = comb.extract %index from 1 : (i4) -> i1
  // CHECK-NEXT: %[[EXTRACT2:.*]] = comb.extract %index from 2 : (i4) -> i1
  // CHECK-NEXT: %[[EXTRACT3:.*]] = comb.extract %index from 3 : (i4) -> i1
  // CHECK-NEXT: %[[MUX0:.*]] = comb.mux %[[EXTRACT0]], %c3_i32, %c2_i32 : i32
  // CHECK-NEXT: %[[MUX1:.*]] = comb.mux %[[EXTRACT0]], %c1_i32, %c0_i32 : i32
  // CHECK-NEXT: %[[MUX2:.*]] = comb.mux %[[EXTRACT1]], %[[MUX0]], %[[MUX1]] : i32
  // CHECK-NEXT: %[[OR:.*]] = comb.or bin %[[EXTRACT3]], %[[EXTRACT2]] : i1
  // CHECK-NEXT: %[[MUX3:.*]] = comb.mux %[[OR]], %c4_i32, %[[MUX2]] : i32

  // When max-dense-index-width=0, binary search tree is used instead of bit extraction:
  // BINARYTREE-NOT: comb.extract
  // BINARYTREE:     %[[IS_RIGHT:.*]] = comb.icmp uge %index, %c2_i4 : i4
  // BINARYTREE:     comb.mux %[[IS_RIGHT]]

  hw.output %mux1 : i32
}

// CHECK-LABEL: hw.module @test_min_conditions_2
// CHECK-NOT: comb.or
// MIN2-LABEL: hw.module @test_min_conditions_2
// MIN2: [[OR:%.*]] = comb.or
// MIN2: comb.mux [[OR]]
hw.module @test_min_conditions_2(in %cond0: i1, in %cond1: i1, in %cond2: i1, out output: i32) {
  %c0_i32 = hw.constant 0 : i32
  %c1_i32 = hw.constant 1 : i32
  %c2_i32 = hw.constant 2 : i32
  %c3_i32 = hw.constant 3 : i32

  // Chain with 3 conditions - should be rebalanced with --balance-mux='min-conditions=2'
  %mux3 = comb.mux %cond2, %c3_i32, %c0_i32 : i32
  %mux2 = comb.mux %cond1, %c2_i32, %mux3 : i32
  %mux1 = comb.mux %cond0, %c1_i32, %mux2 : i32

  hw.output %mux1 : i32
}

// CHECK-LABEL: hw.module @sparse_wide_mux_4way
hw.module @sparse_wide_mux_4way(in %opcode: i32, in %vA: i16, in %vB: i16, in %vC: i16, in %vD: i16, in %vDef: i16, out res: i16) {
  // Sparse 32-bit constants that cause dense table allocation to fail:
  %c_100 = hw.constant 100 : i32
  %c_250 = hw.constant 250 : i32
  %c_500 = hw.constant 500 : i32
  %c_999 = hw.constant 999 : i32

  %cmpD = comb.icmp eq %opcode, %c_999 : i32
  %mD = comb.mux %cmpD, %vD, %vDef : i16
  %cmpC = comb.icmp eq %opcode, %c_500 : i32
  %mC = comb.mux %cmpC, %vC, %mD : i16
  %cmpB = comb.icmp eq %opcode, %c_250 : i32
  %mB = comb.mux %cmpB, %vB, %mC : i16
  %cmpA = comb.icmp eq %opcode, %c_100 : i32
  %mA = comb.mux %cmpA, %vA, %mB : i16

  // Balanced tree synthesis handles arbitrary bitwidths (i32) via median-split binary search:
  // CHECK-NOT: comb.or
  // CHECK:      %[[IS_RIGHT:.*]] = comb.icmp uge %opcode, %c500_i32 : i32
  // CHECK:      %[[ROOT_SPARSE:.*]] = comb.mux %[[IS_RIGHT]],
  // CHECK:      hw.output %[[ROOT_SPARSE]] : i16
  hw.output %mA : i16
}

// CHECK-LABEL: hw.module @sparse_wide_mux_duplicate_constant
// CHECK-SAME:  {
hw.module @sparse_wide_mux_duplicate_constant(in %opcode: i32, in %vOuter: i16, in %vShadowed: i16, in %vB: i16, in %vC: i16, in %vD: i16, in %vDef: i16, out res: i16) {
  // Duplicate constant 100 materialized via two distinct hw.constant ops;
  // the outermost match (%vOuter) must win and %vShadowed must be dropped.
  %c100_a = hw.constant 100 : i32
  %c100_b = hw.constant 100 : i32
  %c250 = hw.constant 250 : i32
  %c500 = hw.constant 500 : i32
  %c999 = hw.constant 999 : i32

  %cmpD = comb.icmp eq %opcode, %c999 : i32
  %mD = comb.mux %cmpD, %vD, %vDef : i16
  %cmpC = comb.icmp eq %opcode, %c500 : i32
  %mC = comb.mux %cmpC, %vC, %mD : i16
  %cmpDup = comb.icmp eq %opcode, %c100_b : i32
  %mDup = comb.mux %cmpDup, %vShadowed, %mC : i16
  %cmpB = comb.icmp eq %opcode, %c250 : i32
  %mB = comb.mux %cmpB, %vB, %mDup : i16
  %cmpA = comb.icmp eq %opcode, %c100_a : i32
  %mA = comb.mux %cmpA, %vOuter, %mB : i16

  // CHECK-NOT: comb.or
  // CHECK-NOT: %vShadowed
  // CHECK:      %[[CMP999:.*]] = comb.icmp eq %opcode, %c999_i32 : i32
  // CHECK-NEXT: %[[CMP500:.*]] = comb.icmp eq %opcode, %c500_i32 : i32
  // CHECK-NEXT: %[[CMP250:.*]] = comb.icmp eq %opcode, %c250_i32 : i32
  // CHECK-NEXT: %[[CMP100:.*]] = comb.icmp eq %opcode, %c100_i32 : i32
  // CHECK-NEXT: %[[IS_RIGHT:.*]] = comb.icmp uge %opcode, %c500_i32 : i32
  // CHECK-NEXT: %[[IS_250:.*]] = comb.icmp uge %opcode, %c250_i32 : i32
  // CHECK-NEXT: %[[LEAF_100:.*]] = comb.mux %[[CMP100]], %vOuter, %vDef : i16
  // CHECK-NEXT: %[[LEAF_250:.*]] = comb.mux %[[CMP250]], %vB, %vDef : i16
  // CHECK-NEXT: %[[LEFT:.*]] = comb.mux %[[IS_250]], %[[LEAF_250]], %[[LEAF_100]] : i16
  // CHECK-NEXT: %[[IS_999:.*]] = comb.icmp uge %opcode, %c999_i32 : i32
  // CHECK-NEXT: %[[LEAF_500:.*]] = comb.mux %[[CMP500]], %vC, %vDef : i16
  // CHECK-NEXT: %[[LEAF_999:.*]] = comb.mux %[[CMP999]], %vD, %vDef : i16
  // CHECK-NEXT: %[[RIGHT:.*]] = comb.mux %[[IS_999]], %[[LEAF_999]], %[[LEAF_500]] : i16
  // CHECK-NEXT: %[[ROOT:.*]] = comb.mux %[[IS_RIGHT]], %[[RIGHT]], %[[LEFT]] : i16
  // CHECK-NEXT: hw.output %[[ROOT]] : i16
  hw.output %mA : i16
}

// CHECK-LABEL: hw.module @sparse_wide_mux_duplicate_below_threshold
hw.module @sparse_wide_mux_duplicate_below_threshold(in %opcode: i32, in %vA: i16, in %vB: i16, in %vShadowedA: i16, in %vShadowedB: i16, in %vDef: i16, out res: i16) {
  %c100 = hw.constant 100 : i32
  %c250 = hw.constant 250 : i32

  %cmpA = comb.icmp eq %opcode, %c100 : i32
  %cmpB = comb.icmp eq %opcode, %c250 : i32
  %m3 = comb.mux %cmpB, %vShadowedB, %vDef : i16
  %m2 = comb.mux %cmpA, %vShadowedA, %m3 : i16
  %m1 = comb.mux %cmpB, %vB, %m2 : i16
  %m0 = comb.mux %cmpA, %vA, %m1 : i16

  // Only 2 unique constants (< threshold 4), so BST synthesis must not trigger.
  // CHECK-NOT: comb.icmp uge
  // CHECK:     hw.output %{{.*}} : i16
  hw.output %m0 : i16
}

// CHECK-LABEL: hw.module @sparse_wide_mux_two_state
hw.module @sparse_wide_mux_two_state(in %opcode: i32, in %vA: i16, in %vB: i16, in %vC: i16, in %vD: i16, in %vDef: i16, out res: i16) {
  %c_100 = hw.constant 100 : i32
  %c_250 = hw.constant 250 : i32
  %c_500 = hw.constant 500 : i32
  %c_999 = hw.constant 999 : i32

  %cmpD = comb.icmp bin eq %opcode, %c_999 : i32
  %mD = comb.mux bin %cmpD, %vD, %vDef : i16
  %cmpC = comb.icmp bin eq %opcode, %c_500 : i32
  %mC = comb.mux bin %cmpC, %vC, %mD : i16
  %cmpB = comb.icmp bin eq %opcode, %c_250 : i32
  %mB = comb.mux bin %cmpB, %vB, %mC : i16
  %cmpA = comb.icmp bin eq %opcode, %c_100 : i32
  %mA = comb.mux bin %cmpA, %vA, %mB : i16

  // Preserve two-state (`bin`) attribute across synthesized BST ops.
  // CHECK:      %[[IS_RIGHT:.*]] = comb.icmp bin uge %opcode, %c500_i32 : i32
  // CHECK-NEXT: %[[IS_250:.*]] = comb.icmp bin uge %opcode, %c250_i32 : i32
  // CHECK-NEXT: %[[LEAF_100:.*]] = comb.mux bin %{{.*}}, %vA, %vDef : i16
  // CHECK-NEXT: %[[LEAF_250:.*]] = comb.mux bin %{{.*}}, %vB, %vDef : i16
  // CHECK-NEXT: %[[LEFT:.*]] = comb.mux bin %[[IS_250]], %[[LEAF_250]], %[[LEAF_100]] : i16
  // CHECK-NEXT: %[[IS_999:.*]] = comb.icmp bin uge %opcode, %c999_i32 : i32
  // CHECK-NEXT: %[[LEAF_500:.*]] = comb.mux bin %{{.*}}, %vC, %vDef : i16
  // CHECK-NEXT: %[[LEAF_999:.*]] = comb.mux bin %{{.*}}, %vD, %vDef : i16
  // CHECK-NEXT: %[[RIGHT:.*]] = comb.mux bin %[[IS_999]], %[[LEAF_999]], %[[LEAF_500]] : i16
  // CHECK-NEXT: %[[ROOT:.*]] = comb.mux bin %[[IS_RIGHT]], %[[RIGHT]], %[[LEFT]] : i16
  // CHECK-NEXT: hw.output %[[ROOT]] : i16
  hw.output %mA : i16
}

// CHECK-LABEL: hw.module @sparse_wide_mux_cycle
hw.module @sparse_wide_mux_cycle(in %opcode: i32, in %vA: i16, in %vB: i16, in %vC: i16, out res: i16) {
  %c_100 = hw.constant 100 : i32
  %c_250 = hw.constant 250 : i32
  %c_500 = hw.constant 500 : i32
  %cmpA = comb.icmp eq %opcode, %c_100 : i32
  %cmpB = comb.icmp eq %opcode, %c_250 : i32
  %cmpC = comb.icmp eq %opcode, %c_500 : i32
  // Combinational feedback loop in a graph region must not hang collectMuxChain.
  %m0 = comb.mux %cmpA, %vA, %m1 : i16
  %m1 = comb.mux %cmpB, %vB, %m2 : i16
  %m2 = comb.mux %cmpC, %vC, %m0 : i16

  // CHECK-NOT: comb.icmp uge
  // CHECK:     hw.output %{{.*}} : i16
  hw.output %m0 : i16
}

// MIN1-LABEL: hw.module @sparse_wide_mux_single_case
hw.module @sparse_wide_mux_single_case(in %opcode: i32, in %vA: i16, in %vDef: i16, out res: i16) {
  %c_100 = hw.constant 100 : i32
  %cmpA = comb.icmp eq %opcode, %c_100 : i32
  %mA = comb.mux %cmpA, %vA, %vDef : i16

  // Single-case mux must not loop infinitely when mux-chain-threshold=1.
  // MIN1-NOT: comb.icmp uge
  // MIN1:     %[[CMP:.*]] = comb.icmp eq %opcode, %c100_i32 : i32
  // MIN1:     %[[MUX:.*]] = comb.mux %[[CMP]], %vA, %vDef : i16
  // MIN1:     hw.output %[[MUX]] : i16
  hw.output %mA : i16
}

// CHECK-LABEL: hw.module @sparse_wide_mux_ne_true_side
hw.module @sparse_wide_mux_ne_true_side(in %opcode: i32, in %vA: i16, in %vB: i16, in %vC: i16, in %vD: i16, in %vDef: i16, out res: i16) {
  %c_100 = hw.constant 100 : i32
  %c_250 = hw.constant 250 : i32
  %c_500 = hw.constant 500 : i32
  %c_999 = hw.constant 999 : i32

  // True-side `icmp ne` chain should synthesize a BST with swapped leaf arms.
  %cmpD = comb.icmp ne %opcode, %c_999 : i32
  %mD = comb.mux %cmpD, %vDef, %vD : i16
  %cmpC = comb.icmp ne %opcode, %c_500 : i32
  %mC = comb.mux %cmpC, %mD, %vC : i16
  %cmpB = comb.icmp ne %opcode, %c_250 : i32
  %mB = comb.mux %cmpB, %mC, %vB : i16
  %cmpA = comb.icmp ne %opcode, %c_100 : i32
  %mA = comb.mux %cmpA, %mB, %vA : i16

  // CHECK-NOT: comb.xor
  // CHECK-NOT: comb.or
  // CHECK:      %[[CMP999:.*]] = comb.icmp ne %opcode, %c999_i32 : i32
  // CHECK-NEXT: %[[CMP500:.*]] = comb.icmp ne %opcode, %c500_i32 : i32
  // CHECK-NEXT: %[[CMP250:.*]] = comb.icmp ne %opcode, %c250_i32 : i32
  // CHECK-NEXT: %[[CMP100:.*]] = comb.icmp ne %opcode, %c100_i32 : i32
  // CHECK-NEXT: %[[IS_RIGHT:.*]] = comb.icmp uge %opcode, %c500_i32 : i32
  // CHECK-NEXT: %[[IS_250:.*]] = comb.icmp uge %opcode, %c250_i32 : i32
  // CHECK-NEXT: %[[LEAF_100:.*]] = comb.mux %[[CMP100]], %vDef, %vA : i16
  // CHECK-NEXT: %[[LEAF_250:.*]] = comb.mux %[[CMP250]], %vDef, %vB : i16
  // CHECK-NEXT: %[[LEFT:.*]] = comb.mux %[[IS_250]], %[[LEAF_250]], %[[LEAF_100]] : i16
  // CHECK-NEXT: %[[IS_999:.*]] = comb.icmp uge %opcode, %c999_i32 : i32
  // CHECK-NEXT: %[[LEAF_500:.*]] = comb.mux %[[CMP500]], %vDef, %vC : i16
  // CHECK-NEXT: %[[LEAF_999:.*]] = comb.mux %[[CMP999]], %vDef, %vD : i16
  // CHECK-NEXT: %[[RIGHT:.*]] = comb.mux %[[IS_999]], %[[LEAF_999]], %[[LEAF_500]] : i16
  // CHECK-NEXT: %[[ROOT:.*]] = comb.mux %[[IS_RIGHT]], %[[RIGHT]], %[[LEFT]] : i16
  // CHECK-NEXT: hw.output %[[ROOT]] : i16
  hw.output %mA : i16
}

// CHECK-LABEL: hw.module @sparse_wide_mux_or_cond
hw.module @sparse_wide_mux_or_cond(in %opcode: i32, in %vA: i16, in %vB: i16, in %vC: i16, in %vD: i16, in %vDef: i16, out res: i16) {
  %c_100 = hw.constant 100 : i32
  %c_250 = hw.constant 250 : i32
  %c_500 = hw.constant 500 : i32
  %c_750 = hw.constant 750 : i32
  %c_999 = hw.constant 999 : i32

  // Compound `comb.or` of equalities in a 4-mux chain decomposes into
  // individual leaf comparisons in the BST.
  %cmpD = comb.icmp eq %opcode, %c_999 : i32
  %mD = comb.mux %cmpD, %vD, %vDef : i16
  %cmpC = comb.icmp eq %opcode, %c_500 : i32
  %mC = comb.mux %cmpC, %vC, %mD : i16
  %cmpB = comb.icmp eq %opcode, %c_250 : i32
  %mB = comb.mux %cmpB, %vB, %mC : i16
  %cmpA0 = comb.icmp eq %opcode, %c_100 : i32
  %cmpA1 = comb.icmp eq %opcode, %c_750 : i32
  %orA = comb.or %cmpA0, %cmpA1 : i1
  %mA = comb.mux %orA, %vA, %mB : i16

  // CHECK-NOT: comb.or
  // CHECK:     %[[IS_RIGHT:.*]] = comb.icmp uge %opcode, %c500_i32 : i32
  // CHECK:     %[[ROOT:.*]] = comb.mux %[[IS_RIGHT]],
  // CHECK:     hw.output %[[ROOT]] : i16
  hw.output %mA : i16
}

// CHECK-LABEL: hw.module @sparse_wide_mux_single_or_no_expand
hw.module @sparse_wide_mux_single_or_no_expand(in %opcode: i32, in %vA: i16, in %vDef: i16, out res: i16) {
  %c_100 = hw.constant 100 : i32
  %c_250 = hw.constant 250 : i32
  %c_500 = hw.constant 500 : i32
  %c_999 = hw.constant 999 : i32

  %cmp0 = comb.icmp eq %opcode, %c_100 : i32
  %cmp1 = comb.icmp eq %opcode, %c_250 : i32
  %cmp2 = comb.icmp eq %opcode, %c_500 : i32
  %cmp3 = comb.icmp eq %opcode, %c_999 : i32
  %or = comb.or %cmp0, %cmp1, %cmp2, %cmp3 : i1
  %m = comb.mux %or, %vA, %vDef : i16

  // A single mux with a 4-way OR must not expand into a deeper BST.
  // CHECK-NOT: comb.icmp uge
  // CHECK:     %[[OR:.*]] = comb.or
  // CHECK:     %[[MUX:.*]] = comb.mux %[[OR]], %vA, %vDef : i16
  // CHECK:     hw.output %[[MUX]] : i16
  hw.output %m : i16
}

// CHECK-LABEL: hw.module @sparse_wide_mux_commuted_const
hw.module @sparse_wide_mux_commuted_const(in %opcode: i32, in %vA: i16, in %vB: i16, in %vC: i16, in %vD: i16, in %vDef: i16, out res: i16) {
  %c_100 = hw.constant 100 : i32
  %c_250 = hw.constant 250 : i32
  %c_500 = hw.constant 500 : i32
  %c_999 = hw.constant 999 : i32

  // Uncanonicalized constant-on-LHS equalities should still synthesize a BST.
  %cmpD = comb.icmp eq %c_999, %opcode : i32
  %mD = comb.mux %cmpD, %vD, %vDef : i16
  %cmpC = comb.icmp eq %c_500, %opcode : i32
  %mC = comb.mux %cmpC, %vC, %mD : i16
  %cmpB = comb.icmp eq %c_250, %opcode : i32
  %mB = comb.mux %cmpB, %vB, %mC : i16
  %cmpA = comb.icmp eq %c_100, %opcode : i32
  %mA = comb.mux %cmpA, %vA, %mB : i16

  // CHECK-NOT: comb.or
  // CHECK:     %[[IS_RIGHT:.*]] = comb.icmp uge %opcode, %c500_i32 : i32
  // CHECK:     %[[ROOT:.*]] = comb.mux %[[IS_RIGHT]],
  // CHECK:     hw.output %[[ROOT]] : i16
  hw.output %mA : i16
}

// CHECK-LABEL: hw.module @sparse_wide_mux_partial_or_no_leak
hw.module @sparse_wide_mux_partial_or_no_leak(in %opcode: i32, in %extra: i1, in %vA: i16, in %vB: i16, in %vC: i16, in %vD: i16, in %vDef: i16, out res: i16) {
  %c_100 = hw.constant 100 : i32
  %c_250 = hw.constant 250 : i32
  %c_500 = hw.constant 500 : i32
  %c_999 = hw.constant 999 : i32

  // The inner mux has a non-constant OR operand, so it must stop collection
  // atomically without leaking %c_999 into the chain (leaving 3 < threshold 4).
  %cmpD = comb.icmp eq %opcode, %c_999 : i32
  %orD = comb.or %cmpD, %extra : i1
  %mD = comb.mux %orD, %vD, %vDef : i16
  %cmpC = comb.icmp eq %opcode, %c_500 : i32
  %mC = comb.mux %cmpC, %vC, %mD : i16
  %cmpB = comb.icmp eq %opcode, %c_250 : i32
  %mB = comb.mux %cmpB, %vB, %mC : i16
  %cmpA = comb.icmp eq %opcode, %c_100 : i32
  %mA = comb.mux %cmpA, %vA, %mB : i16

  // CHECK-NOT: comb.icmp uge
  // CHECK:     hw.output %{{.*}} : i16
  hw.output %mA : i16
}
