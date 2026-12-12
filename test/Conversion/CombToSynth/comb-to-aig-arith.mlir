// RUN: circt-opt %s --pass-pipeline="builtin.module(hw.module(convert-comb-to-synth{additional-legal-ops=comb.xor,comb.or,comb.and,comb.mux},cse))" | FileCheck %s
// RUN: circt-opt %s --pass-pipeline="builtin.module(hw.module(convert-comb-to-synth{additional-legal-ops=comb.xor,comb.or,comb.and,comb.mux,comb.add},cse))" | FileCheck %s --check-prefix=ALLOW_ADD
// RUN: circt-opt %s --pass-pipeline="builtin.module(hw.module(convert-comb-to-synth{additional-legal-ops=comb.xor,comb.or,comb.and,comb.mux,comb.icmp}))" | FileCheck %s --check-prefix=ALLOW_ICMP
// RUN: circt-opt %s --pass-pipeline="builtin.module(hw.module(convert-comb-to-synth{additional-legal-ops=comb.xor,comb.or,comb.and,comb.mux,comb.add,comb.mul,comb.sub max-emulation-unknown-bits=7},cse))" | FileCheck %s --check-prefix=ALLOW_ARITH
// RUN: circt-opt %s --pass-pipeline="builtin.module(hw.module(convert-comb-to-synth{additional-legal-ops=comb.xor,comb.or,comb.and,comb.mux adder-architecture=ripple-carry},cse))" | FileCheck %s --check-prefix=PASS_ARCH

// CHECK-LABEL: @parity
hw.module @parity(in %arg0: i4, out out: i1) {
  // CHECK-NEXT: %[[ext0:.+]] = comb.extract %arg0 from 0 : (i4) -> i1
  // CHECK-NEXT: %[[ext1:.+]] = comb.extract %arg0 from 1 : (i4) -> i1
  // CHECK-NEXT: %[[ext2:.+]] = comb.extract %arg0 from 2 : (i4) -> i1
  // CHECK-NEXT: %[[ext3:.+]] = comb.extract %arg0 from 3 : (i4) -> i1
  // CHECK-NEXT: %[[xor:.+]] = comb.xor bin %[[ext0]], %[[ext1]], %[[ext2]], %[[ext3]] : i1
  // CHECK-NEXT: hw.output %[[xor]] : i1
  %0 = comb.parity %arg0 : i4
  hw.output %0 : i1
}

// CHECK-LABEL: @add
hw.module @add(in %lhs: i2, in %rhs: i2, out out: i2) {
  // CHECK:      %[[lhs0:.*]] = comb.extract %lhs from 0 : (i2) -> i1
  // CHECK-NEXT: %[[lhs1:.*]] = comb.extract %lhs from 1 : (i2) -> i1
  // CHECK-NEXT: %[[rhs0:.*]] = comb.extract %rhs from 0 : (i2) -> i1
  // CHECK-NEXT: %[[rhs1:.*]] = comb.extract %rhs from 1 : (i2) -> i1
  // CHECK-NEXT: %[[sum0:.*]] = comb.xor bin %[[lhs0]], %[[rhs0]] : i1
  // CHECK-NEXT: %[[carry0:.*]] = comb.and bin %[[lhs0]], %[[rhs0]] : i1
  // CHECK-NEXT: %[[sum1:.*]] = comb.xor bin %[[lhs1]], %[[rhs1]], %[[carry0]] : i1
  // CHECK-NEXT: %[[concat:.*]] = comb.concat %[[sum1]], %[[sum0]] : i1, i1
  // CHECK-NEXT: hw.output %[[concat]] : i2
  %0 = comb.add %lhs, %rhs {synth.test.arch = "RIPPLE-CARRY"} : i2
  hw.output %0 : i2
}

// CHECK-LABEL: @add_sklanskey
hw.module @add_sklanskey(in %lhs: i3, in %rhs: i3, out out: i3) {
  // CHECK-NEXT: %[[LHS0:.+]] = comb.extract %lhs from 0 : (i3) -> i1
  // CHECK-NEXT: %[[LHS1:.+]] = comb.extract %lhs from 1 : (i3) -> i1
  // CHECK-NEXT: %[[LHS2:.+]] = comb.extract %lhs from 2 : (i3) -> i1
  // CHECK-NEXT: %[[RHS0:.+]] = comb.extract %rhs from 0 : (i3) -> i1
  // CHECK-NEXT: %[[RHS1:.+]] = comb.extract %rhs from 1 : (i3) -> i1
  // CHECK-NEXT: %[[RHS2:.+]] = comb.extract %rhs from 2 : (i3) -> i1
  // CHECK-NEXT: %[[P0:.+]] = comb.xor %[[LHS0]], %[[RHS0]] : i1
  // CHECK-NEXT: %[[G0:.+]] = comb.and %[[LHS0]], %[[RHS0]] : i1
  // CHECK-NEXT: %[[P1:.+]] = comb.xor %[[LHS1]], %[[RHS1]] : i1
  // CHECK-NEXT: %[[G1:.+]] = comb.and %[[LHS1]], %[[RHS1]] : i1
  // CHECK-NEXT: %[[P2:.+]] = comb.xor %[[LHS2]], %[[RHS2]] : i1
  // CHECK-NEXT: %[[G2:.+]] = comb.and %[[LHS2]], %[[RHS2]] : i1
  // Reduction Tree
  // CHECK-NEXT: %[[G10PRE:.+]] = comb.and %[[P1]], %[[G0]] : i1
  // CHECK-NEXT: %[[G10:.+]] = comb.or %[[G1]], %[[G10PRE]] : i1
  // CHECK-NEXT: comb.and %[[P1]], %[[P0]] : i1
  // CHECK-NEXT: comb.and %[[P2]], %[[G10]] : i1
  // Sum Completion
  // CHECK-NEXT: %[[S1:.+]] = comb.xor %[[P1]], %[[G0]] : i1
  // CHECK-NEXT: %[[S2:.+]] = comb.xor %[[P2]], %[[G10]] : i1
  // CHECK-NEXT: %[[RES:.+]] = comb.concat %[[S2]], %[[S1]], %[[P0]] : i1, i1, i1
  // CHECK-NEXT: hw.output %[[RES]] : i3
  %0 = comb.add %lhs, %rhs {synth.test.arch = "SKLANSKEY"} : i3
  hw.output %0 : i3
}

// CHECK-LABEL: @add_kogge_stone
hw.module @add_kogge_stone(in %lhs: i3, in %rhs: i3, out out: i3) {
  // CHECK-NEXT: %[[LHS0:.+]] = comb.extract %lhs from 0 : (i3) -> i1
  // CHECK-NEXT: %[[LHS1:.+]] = comb.extract %lhs from 1 : (i3) -> i1
  // CHECK-NEXT: %[[LHS2:.+]] = comb.extract %lhs from 2 : (i3) -> i1
  // CHECK-NEXT: %[[RHS0:.+]] = comb.extract %rhs from 0 : (i3) -> i1
  // CHECK-NEXT: %[[RHS1:.+]] = comb.extract %rhs from 1 : (i3) -> i1
  // CHECK-NEXT: %[[RHS2:.+]] = comb.extract %rhs from 2 : (i3) -> i1
  // CHECK-NEXT: %[[P0:.+]] = comb.xor %[[LHS0]], %[[RHS0]] : i1
  // CHECK-NEXT: %[[G0:.+]] = comb.and %[[LHS0]], %[[RHS0]] : i1
  // CHECK-NEXT: %[[P1:.+]] = comb.xor %[[LHS1]], %[[RHS1]] : i1
  // CHECK-NEXT: %[[G1:.+]] = comb.and %[[LHS1]], %[[RHS1]] : i1
  // CHECK-NEXT: %[[P2:.+]] = comb.xor %[[LHS2]], %[[RHS2]] : i1
  // CHECK-NEXT: %[[G2:.+]] = comb.and %[[LHS2]], %[[RHS2]] : i1
  // Reduction Tree
  // CHECK-NEXT: %[[G10PRE:.+]] = comb.and %[[P1]], %[[G0]] : i1
  // CHECK-NEXT: %[[G10:.+]] = comb.or %[[G1]], %[[G10PRE]] : i1
  // CHECK-NEXT: %[[G21PRE:.+]] = comb.and %[[P2]], %[[G1]] : i1
  // CHECK-NEXT: comb.or %[[G2]], %[[G21PRE]] : i1
  // CHECK-NEXT: %[[P21:.+]] = comb.and %[[P2]], %[[P1]] : i1
  // CHECK-NEXT: comb.and %[[P21]], %[[G0]] : i1
  // Sum Completion
  // CHECK-NEXT: %[[S1:.+]] = comb.xor %[[P1]], %[[G0]] : i1
  // CHECK-NEXT: %[[S2:.+]] = comb.xor %[[P2]], %[[G10]] : i1
  // CHECK-NEXT: %[[RES:.+]] = comb.concat %[[S2]], %[[S1]], %[[P0]] : i1, i1, i1
  // CHECK-NEXT: hw.output %[[RES]] : i3
  %0 = comb.add %lhs, %rhs {synth.test.arch = "KOGGE-STONE"} : i3
  hw.output %0 : i3
}

// CHECK-LABEL: @add_brent_kung
hw.module @add_brent_kung(in %lhs: i4, in %rhs: i4, out out: i4) {
  // CHECK-NEXT: %[[LHS0:.+]] = comb.extract %lhs from 0 : (i4) -> i1
  // CHECK-NEXT: %[[LHS1:.+]] = comb.extract %lhs from 1 : (i4) -> i1
  // CHECK-NEXT: %[[LHS2:.+]] = comb.extract %lhs from 2 : (i4) -> i1
  // CHECK-NEXT: %[[LHS3:.+]] = comb.extract %lhs from 3 : (i4) -> i1
  // CHECK-NEXT: %[[RHS0:.+]] = comb.extract %rhs from 0 : (i4) -> i1
  // CHECK-NEXT: %[[RHS1:.+]] = comb.extract %rhs from 1 : (i4) -> i1
  // CHECK-NEXT: %[[RHS2:.+]] = comb.extract %rhs from 2 : (i4) -> i1
  // CHECK-NEXT: %[[RHS3:.+]] = comb.extract %rhs from 3 : (i4) -> i1
  //
  // CHECK-NEXT: %[[P0:.+]] = comb.xor %[[LHS0]], %[[RHS0]] : i1
  // CHECK-NEXT: %[[G0:.+]] = comb.and %[[LHS0]], %[[RHS0]] : i1
  // CHECK-NEXT: %[[P1:.+]] = comb.xor %[[LHS1]], %[[RHS1]] : i1
  // CHECK-NEXT: %[[G1:.+]] = comb.and %[[LHS1]], %[[RHS1]] : i1
  // CHECK-NEXT: %[[P2:.+]] = comb.xor %[[LHS2]], %[[RHS2]] : i1
  // CHECK-NEXT: %[[G2:.+]] = comb.and %[[LHS2]], %[[RHS2]] : i1
  // CHECK-NEXT: %[[P3:.+]] = comb.xor %[[LHS3]], %[[RHS3]] : i1
  // CHECK-NEXT: %[[G3:.+]] = comb.and %[[LHS3]], %[[RHS3]] : i1
  // Reduction Tree
  // CHECK-NEXT: %[[G10PRE:.+]] = comb.and %[[P1]], %[[G0]] : i1
  // CHECK-NEXT: %[[G10:.+]] = comb.or %[[G1]], %[[G10PRE]] : i1
  // CHECK-NEXT: comb.and %[[P1]], %[[P0]] : i1
  // CHECK-NEXT: %[[G32PRE:.+]] = comb.and %[[P3]], %[[G2]] : i1
  // CHECK-NEXT: comb.or %[[G3]], %[[G32PRE]] : i1
  // CHECK-NEXT: %[[P32:.+]] = comb.and %[[P3]], %[[P2]] : i1
  // CHECK-NEXT: comb.and %[[P32]], %[[G10]] : i1
  // CHECK-NEXT: %[[G20PRE:.+]] = comb.and %[[P2]], %[[G10]] : i1
  // CHECK-NEXT: %[[G20:.+]] = comb.or %[[G2]], %[[G20PRE]] : i1
  // Sum Completion
  // CHECK-NEXT: %[[S1:.+]] = comb.xor %[[P1]], %[[G0]] : i1
  // CHECK-NEXT: %[[S2:.+]] = comb.xor %[[P2]], %[[G10]] : i1
  // CHECK-NEXT: %[[S3:.+]] = comb.xor %[[P3]], %[[G20]] : i1
  // CHECK-NEXT: %[[RES:.+]] = comb.concat %[[S3]], %[[S2]], %[[S1]], %[[P0]] : i1, i1, i1, i1
  // CHECK-NEXT: hw.output %[[RES]] : i4
  %0 = comb.add %lhs, %rhs {synth.test.arch = "BRENT-KUNG"} : i4
  hw.output %0 : i4
}

// Testing optimisations when lowering parallel prefix adds with constant bits
// CHECK-LABEL: @dec_sklanskey
hw.module @dec_sklanskey(in %lhs: i3, out out: i3) {
  // CHECK-NEXT: %[[LHS0:.+]] = comb.extract %lhs from 0 : (i3) -> i1
  // CHECK-NEXT: %[[LHS1:.+]] = comb.extract %lhs from 1 : (i3) -> i1
  // CHECK-NEXT: %[[LHS2:.+]] = comb.extract %lhs from 2 : (i3) -> i1
  // CHECK-NEXT: %[[TRUE:.+]] = hw.constant true
  // Generate & Propagate Signals
  // CHECK-NEXT: %[[P0:.+]] = comb.xor %[[LHS0]], %[[TRUE]] : i1
  // CHECK-NEXT: %[[G0:.+]] = comb.and %[[LHS0]], %[[TRUE]] : i1
  // CHECK-NEXT: %[[P1:.+]] = comb.xor %[[LHS1]], %[[TRUE]] : i1
  // CHECK-NEXT: %[[G1:.+]] = comb.and %[[LHS1]], %[[TRUE]] : i1
  // CHECK-NEXT: %[[P2:.+]] = comb.xor %[[LHS2]], %[[TRUE]] : i1
  // CHECK-NEXT: comb.and %[[LHS2]], %[[TRUE]] : i1
  // Reduction Tree
  // CHECK-NEXT: %[[G10PRE:.+]] = comb.and %[[TRUE]], %[[G0]] : i1
  // CHECK-NEXT: %[[G10:.+]] = comb.or %[[G1]], %[[G10PRE]] : i1
  // CHECK-NEXT: comb.and %[[TRUE]], %[[TRUE]] : i1
  // CHECK-NEXT: comb.and %[[TRUE]], %[[G10]] : i1
  // Sum Completion
  // CHECK-NEXT: %[[S1:.+]] = comb.xor %[[P1]], %[[G0]] : i1
  // CHECK-NEXT: %[[S2:.+]] = comb.xor %[[P2]], %[[G10]] : i1
  // CHECK-NEXT: %[[RES:.+]] = comb.concat %[[S2]], %[[S1]], %[[P0]] : i1, i1, i1
  // CHECK-NEXT: hw.output %[[RES]] : i3
  %c-1_i3 = hw.constant -1 : i3
  %0 = comb.add %lhs, %c-1_i3 {synth.test.arch = "SKLANSKEY"} : i3
  hw.output %0 : i3
}

// CHECK-LABEL: @add_17
hw.module @add_17(in %lhs: i17, in %rhs: i17, out out: i17) {
  %0 = comb.add %lhs, %rhs : i17
  hw.output %0 : i17
}

// CHECK-LABEL: @add_35
hw.module @add_35(in %lhs: i35, in %rhs: i35, out out: i35) {
  %0 = comb.add %lhs, %rhs : i35
  hw.output %0 : i35
}

// CHECK-LABEL: @add_64
hw.module @add_64(in %lhs: i64, in %rhs: i64, out out: i64) {
  %0 = comb.add %lhs, %rhs : i64
  hw.output %0 : i64
}

// CHECK-LABEL: @sub
// ALLOW_ADD-LABEL: @sub
// ALLOW_ADD-NEXT: %[[C_NEG1:.+]] = hw.constant -1 : i4
// ALLOW_ADD-NEXT: %[[NOT_RHS:.+]] = comb.xor %rhs, %[[C_NEG1]] : i4
// ALLOW_ADD-NEXT: %[[CONST:.+]] = hw.constant 1 : i4
// ALLOW_ADD-NEXT: %[[ADD:.+]] = comb.add %lhs, %[[NOT_RHS]], %[[CONST]] {sv.namehint = "sub"}
// ALLOW_ADD-NEXT: hw.output %[[ADD]]
hw.module @sub(in %lhs: i4, in %rhs: i4, out out: i4) {
  %0 = comb.sub %lhs, %rhs {sv.namehint = "sub"} : i4
  hw.output %0 : i4
}


// CHECK-LABEL: @mul
// ALLOW_ADD-LABEL:  hw.module @mul(in %lhs : i3, in %rhs : i3, out out : i3) {
// ALLOW_ADD-NEXT: %[[LHS0:.+]] = comb.extract %lhs from 0 : (i3) -> i1
// ALLOW_ADD-NEXT: %[[LHS1:.+]] = comb.extract %lhs from 1 : (i3) -> i1
// ALLOW_ADD-NEXT: %[[LHS2:.+]] = comb.extract %lhs from 2 : (i3) -> i1
// ALLOW_ADD-NEXT: %[[RHS0:.+]] = comb.extract %rhs from 0 : (i3) -> i1
// ALLOW_ADD-NEXT: %[[RHS1:.+]] = comb.extract %rhs from 1 : (i3) -> i1
// ALLOW_ADD-NEXT: %[[RHS2:.+]] = comb.extract %rhs from 2 : (i3) -> i1
//                  Partial Products
// ALLOW_ADD-NEXT: %[[P_0_0:.+]] = comb.and %[[LHS0]], %[[RHS0]] : i1
// ALLOW_ADD-NEXT: %[[P_1_0:.+]] = comb.and %[[LHS1]], %[[RHS0]] : i1
// ALLOW_ADD-NEXT: %[[P_2_0:.+]] = comb.and %[[LHS2]], %[[RHS0]] : i1
// ALLOW_ADD-NEXT: %[[P_0_1:.+]] = comb.and %[[LHS0]], %[[RHS1]] : i1
// ALLOW_ADD-NEXT: %[[P_1_1:.+]] = comb.and %[[LHS1]], %[[RHS1]] : i1
// ALLOW_ADD-NEXT: %[[P_0_2:.+]] = comb.and %[[LHS0]], %[[RHS2]] : i1
//                    Wallace Tree Reduction
// ALLOW_ADD-NEXT: %[[XOR0:.+]] = comb.xor bin %[[P_0_2]], %[[P_1_1]] : i1
// ALLOW_ADD-NEXT: %[[XOR1:.+]] = comb.xor bin %[[XOR0]], %[[P_2_0]] : i1
// ALLOW_ADD-NEXT: %[[AND0:.+]] = comb.and bin %[[P_0_2]], %[[P_1_1]] : i1
// ALLOW_ADD-NEXT: %[[AND1:.+]] = comb.and bin %[[XOR0]], %[[P_2_0]] : i1
// ALLOW_ADD-NEXT: %false = hw.constant false
// ALLOW_ADD-NEXT: %[[SUM_ROW:.+]] = comb.concat %[[XOR1]], %[[P_1_0]], %[[P_0_0]] : i1, i1, i1
// ALLOW_ADD-NEXT: %[[CARRY_ROW:.+]] = comb.concat %false, %[[P_0_1]], %false : i1, i1, i1
// ALLOW_ADD-NEXT: comb.add bin %[[SUM_ROW]], %[[CARRY_ROW]] : i3
hw.module @mul(in %lhs: i3, in %rhs: i3, out out: i3) {
  %0 = comb.mul %lhs, %rhs : i3
  hw.output %0 : i3
}

// CHECK-LABEL: @mul_0
// CHECK-NEXT: %[[C0:.+]] = hw.constant 0 : i0
// CHECK-NEXT: hw.output %[[C0]] : i0
hw.module @mul_0(in %lhs: i0, in %rhs: i0, out out: i0) {
  %0 = comb.mul %lhs, %rhs : i0
  hw.output %0 : i0
}

// CHECK-LABEL: @mul_1
// CHECK-NEXT: %[[AND:.+]] = comb.and %lhs, %rhs : i1
// CHECK-NEXT: hw.output %[[AND]] : i1
hw.module @mul_1(in %lhs: i1, in %rhs: i1, out out: i1) {
  %0 = comb.mul %lhs, %rhs : i1
  hw.output %0 : i1
}

// CHECK-LABEL: @mul_17
hw.module @mul_17(in %lhs: i17, in %rhs: i17, out out: i17) {
  %0 = comb.mul %lhs, %rhs : i17
  hw.output %0 : i17
}

// CHECK-LABEL: @icmp_eq_ne
hw.module @icmp_eq_ne(in %lhs: i2, in %rhs: i2, out out_eq: i1, out out_ne: i1) {
  %eq = comb.icmp eq %lhs, %rhs : i2
  %ne = comb.icmp ne %lhs, %rhs : i2
  // CHECK-NEXT:   %[[XOR:.+]] = comb.xor %lhs, %rhs
  // CHECK-NEXT:   %[[XOR_0:.+]] = comb.extract %[[XOR]] from 0 : (i2) -> i1
  // CHECK-NEXT:   %[[XOR_1:.+]] = comb.extract %[[XOR]] from 1 : (i2) -> i1
  // CHECK-NEXT:   %[[EQ:.+]] = synth.aig.and_inv not %[[XOR_0]], not %[[XOR_1]]
  // CHECK-NEXT:   %[[NEQ:.+]] = comb.or bin %[[XOR_0]], %[[XOR_1]]
  // CHECK-NEXT:   hw.output %[[EQ]], %[[NEQ]]
  // CHECK-NEXT: }
  hw.output %eq, %ne : i1, i1
}

// CHECK-LABEL: @icmp_unsigned_compare
hw.module @icmp_unsigned_compare(in %lhs: i2, in %rhs: i2, out out_ugt: i1, out out_uge: i1, out out_ult: i1, out out_ule: i1) {
  %ugt = comb.icmp ugt %lhs, %rhs : i2
  %uge = comb.icmp uge %lhs, %rhs : i2
  %ult = comb.icmp ult %lhs, %rhs : i2
  %ule = comb.icmp ule %lhs, %rhs : i2
  // CHECK-NEXT:   %[[RHS_0:.+]] = comb.extract %rhs from 0 : (i2) -> i1
  // CHECK-NEXT:   %[[RHS_1:.+]] = comb.extract %rhs from 1 : (i2) -> i1
  // CHECK-NEXT:   %[[LHS_0:.+]] = comb.extract %lhs from 0 : (i2) -> i1
  // CHECK-NEXT:   %[[LHS_1:.+]] = comb.extract %lhs from 1 : (i2) -> i1
  // CHECK-NEXT:   %[[LSB_NEQ:.+]] = comb.xor bin %[[RHS_0]], %[[LHS_0]] : i1
  // CHECK-NEXT:   %[[LSB_GT:.+]] = synth.aig.and_inv not %[[RHS_0]], %[[LHS_0]] : i1
  // CHECK-NEXT:   %[[MSB_NEQ:.+]] = comb.xor bin %[[RHS_1]], %[[LHS_1]] : i1
  // CHECK-NEXT:   %[[MSB_EQ:.+]] = synth.aig.and_inv not %[[MSB_NEQ]] : i1
  // CHECK-NEXT:   %[[MSB_GT:.+]] = synth.aig.and_inv not %[[RHS_1]], %[[LHS_1]] : i1
  // CHECK-NEXT:   %[[MSB_EQ_AND_LSB_GT:.+]] = comb.and bin %[[MSB_EQ]], %[[LSB_GT]] : i1
  // CHECK-NEXT:   %[[UGT:.+]] = comb.or bin %[[MSB_GT]], %[[MSB_EQ_AND_LSB_GT]] : i1
  // CHECK-NEXT:   %[[LSB_EQ:.+]] = synth.aig.and_inv not %[[LSB_NEQ]] : i1
  // CHECK-NEXT:   %[[LSB_UGE:.+]] = comb.or bin %[[LSB_GT]], %[[LSB_EQ]] : i1
  // CHECK-NEXT:   %[[MSB_EQ_AND_LSB_UGE:.+]] = comb.and bin %[[MSB_EQ]], %[[LSB_UGE]] : i1
  // CHECK-NEXT:   %[[UGE:.+]] = comb.or bin %[[MSB_GT]], %[[MSB_EQ_AND_LSB_UGE]] : i1
  // CHECK-NEXT:   %[[LSB_LT:.+]] = synth.aig.and_inv not %[[LHS_0]], %[[RHS_0]] : i1
  // CHECK-NEXT:   %[[MSB_LT:.+]] = synth.aig.and_inv not %[[LHS_1]], %[[RHS_1]] : i1
  // CHECK-NEXT:   %[[MSB_EQ_AND_LSB_LT:.+]] = comb.and bin %[[MSB_EQ]], %[[LSB_LT]] : i1
  // CHECK-NEXT:   %[[ULT:.+]] = comb.or bin %[[MSB_LT]], %[[MSB_EQ_AND_LSB_LT]] : i1
  // CHECK-NEXT:   %[[LSB_LE:.+]] = comb.or bin %[[LSB_LT]], %[[LSB_EQ]] : i1
  // CHECK-NEXT:   %[[MSB_EQ_AND_LSB_LE:.+]] = comb.and bin %[[MSB_EQ]], %[[LSB_LE]] : i1
  // CHECK-NEXT:   %[[ULE:.+]] = comb.or bin %[[MSB_LT]], %[[MSB_EQ_AND_LSB_LE]] : i1
  // CHECK-NEXT:   hw.output %[[UGT]], %[[UGE]], %[[ULT]], %[[ULE]] : i1, i1, i1, i1
  // CHECK-NEXT: }
  hw.output %ugt, %uge, %ult, %ule : i1, i1, i1, i1
}

// CHECK-LABEL: @icmp_unsigned_compare_prefix_tree
hw.module @icmp_unsigned_compare_prefix_tree(in %lhs: i3, in %rhs: i3, out out_ult: i1) {
  %ult = comb.icmp ult %lhs, %rhs {synth.test.arch = "SKLANSKEY"}: i3
  // CHECK:      %[[LHS_0:.+]] = comb.extract %lhs from 0 : (i3) -> i1
  // CHECK-NEXT: %[[LHS_1:.+]] = comb.extract %lhs from 1 : (i3) -> i1
  // CHECK-NEXT: %[[LHS_2:.+]] = comb.extract %lhs from 2 : (i3) -> i1
  // CHECK-NEXT: %[[RHS_0:.+]] = comb.extract %rhs from 0 : (i3) -> i1
  // CHECK-NEXT: %[[RHS_1:.+]] = comb.extract %rhs from 1 : (i3) -> i1
  // CHECK-NEXT: %[[RHS_2:.+]] = comb.extract %rhs from 2 : (i3) -> i1
  // CHECK-NEXT: %[[TRUE:.+]] = hw.constant true
  // CHECK-NEXT: %[[LSB_NEQ:.+]] = comb.xor %[[LHS_0]], %[[RHS_0]] : i1
  // CHECK-NEXT: %[[LSB_EQ:.+]] = comb.xor %[[LSB_NEQ]], %[[TRUE]] : i1
  // CHECK-NEXT: %[[LHS_0_NOT:.+]] = comb.xor %[[LHS_0]], %[[TRUE]] : i1
  // CHECK-NEXT: %[[LSB_LT:.+]] = comb.and %[[LHS_0_NOT]], %[[RHS_0]] : i1
  // CHECK-NEXT: %[[BIT1_NEQ:.+]] = comb.xor %[[LHS_1]], %[[RHS_1]] : i1
  // CHECK-NEXT: %[[BIT1_EQ:.+]] = comb.xor %[[BIT1_NEQ]], %[[TRUE]] : i1
  // CHECK-NEXT: %[[LHS_1_NOT:.+]] = comb.xor %[[LHS_1]], %[[TRUE]] : i1
  // CHECK-NEXT: %[[BIT1_LT:.+]] = comb.and %[[LHS_1_NOT]], %[[RHS_1]] : i1
  // CHECK-NEXT: %[[MSB_NEQ:.+]] = comb.xor %[[LHS_2]], %[[RHS_2]] : i1
  // CHECK-NEXT: %[[MSB_EQ:.+]] = comb.xor %[[MSB_NEQ]], %[[TRUE]] : i1
  // CHECK-NEXT: %[[LHS_2_NOT:.+]] = comb.xor %[[LHS_2]], %[[TRUE]] : i1
  // CHECK-NEXT: %[[MSB_LT:.+]] = comb.and %[[LHS_2_NOT]], %[[RHS_2]] : i1
  // CHECK-NEXT: %[[BIT1_EQ_AND_LSB_LT:.+]] = comb.and %[[BIT1_EQ]], %[[LSB_LT]] : i1
  // CHECK-NEXT: %[[BIT10_LT:.+]] = comb.or %[[BIT1_LT]], %[[BIT1_EQ_AND_LSB_LT]] : i1
  // CHECK:      %[[MSB_EQ_AND_BIT10_LT:.+]] = comb.and %[[MSB_EQ]], %[[BIT10_LT]] : i1
  // CHECK-NEXT: %[[ULT:.+]] = comb.or %[[MSB_LT]], %[[MSB_EQ_AND_BIT10_LT]] : i1
  // CHECK-NEXT: hw.output %[[ULT]] : i1
  hw.output %ult : i1
}

// CHECK-LABEL: @icmp_signed_compare
hw.module @icmp_signed_compare(in %lhs: i2, in %rhs: i2, out out_sgt: i1, out out_sge: i1, out out_slt: i1, out out_sle: i1) {
  %sgt = comb.icmp sgt %lhs, %rhs : i2
  %sge = comb.icmp sge %lhs, %rhs : i2
  %slt = comb.icmp slt %lhs, %rhs : i2
  %sle = comb.icmp sle %lhs, %rhs : i2
  // CHECK-NEXT:   %[[LHS_1:.+]] = comb.extract %lhs from 1 : (i2) -> i1
  // CHECK-NEXT:   %[[RHS_1:.+]] = comb.extract %rhs from 1 : (i2) -> i1
  // CHECK-NEXT:   %[[LHS_0:.+]] = comb.extract %lhs from 0 : (i2) -> i1
  // CHECK-NEXT:   %[[RHS_0:.+]] = comb.extract %rhs from 0 : (i2) -> i1
  // CHECK-NEXT:   %[[LSB_NEQ:.+]] = comb.xor bin %[[RHS_0]], %[[LHS_0]]
  // CHECK-NEXT:   %[[LSB_GT:.+]] = synth.aig.and_inv not %[[RHS_0]], %[[LHS_0]]
  // CHECK-NEXT:   %[[SIGN_NEQ:.+]] = comb.xor %[[LHS_1]], %[[RHS_1]]
  // CHECK-NEXT:   %[[SGT:.+]] = comb.mux %[[SIGN_NEQ]], %[[RHS_1]], %[[LSB_GT]]
  // CHECK-NEXT:   %[[LSB_EQ:.+]] = synth.aig.and_inv not %[[LSB_NEQ]]
  // CHECK-NEXT:   %[[LSB_GE:.+]] = comb.or bin %[[LSB_GT]], %[[LSB_EQ]]
  // CHECK-NEXT:   %[[SGE:.+]] = comb.mux %[[SIGN_NEQ]], %[[RHS_1]], %[[LSB_GE]]
  // CHECK-NEXT:   %[[LSB_LT:.+]] = synth.aig.and_inv not %[[LHS_0]], %[[RHS_0]]
  // CHECK-NEXT:   %[[SLT:.+]] = comb.mux %[[SIGN_NEQ]], %[[LHS_1]], %[[LSB_LT]]
  // CHECK-NEXT:   %[[LSB_LE:.+]] = comb.or bin %[[LSB_LT]], %[[LSB_EQ]]
  // CHECK-NEXT:   %[[SLE:.+]] = comb.mux %[[SIGN_NEQ]], %[[LHS_1]], %[[LSB_LE]]
  // CHECK-NEXT:   hw.output %[[SGT]], %[[SGE]], %[[SLT]], %[[SLE]]
  // CHECK-NEXT: }
  hw.output %sgt, %sge, %slt, %sle : i1, i1, i1, i1
}

// CHECK-LABEL: @shift2
// ALLOW_ICMP-LABEL: @shift2
hw.module @shift2(in %lhs: i2, in %rhs: i2, out out_shl: i2, out out_shr: i2, out out_shrs: i2) {
  // ALLOW_ICMP-NEXT: %[[RHS_0:.+]] = comb.extract %rhs from 0 : (i2) -> i1
  // ALLOW_ICMP-NEXT: %[[RHS_1:.+]] = comb.extract %rhs from 1 : (i2) -> i1
  // ALLOW_ICMP-NEXT: %[[LHS_0:.+]] = comb.extract %lhs from 0 : (i2) -> i1
  // ALLOW_ICMP-NEXT: %[[FALSE:.+]] = hw.constant false
  // ALLOW_ICMP-NEXT: %[[L_SHIFT_BY_1:.+]] = comb.concat %[[LHS_0]], %[[FALSE]]
  // ALLOW_ICMP-NEXT: %[[C0_I2:.+]] = hw.constant 0
  // ALLOW_ICMP-NEXT: %[[L_SHIFT:.+]] = comb.mux %[[RHS_0]], %[[L_SHIFT_BY_1]], %lhs
  // ALLOW_ICMP-NEXT: %[[C3_I2:.+]] = hw.constant -2
  // ALLOW_ICMP-NEXT: %[[ICMP:.+]] = comb.icmp ult %rhs, %[[C3_I2]]
  // ALLOW_ICMP-NEXT: %[[L_SHIFT_WITH_BOUND_CHECK:.+]] = comb.mux %[[ICMP]], %[[L_SHIFT]], %[[C0_I2]]
  %0 = comb.shl %lhs, %rhs : i2

  // ALLOW_ICMP-NEXT: %[[RHS_0:.+]] = comb.extract %rhs from 0 : (i2) -> i1
  // ALLOW_ICMP-NEXT: %[[RHS_1:.+]] = comb.extract %rhs from 1 : (i2) -> i1
  // ALLOW_ICMP-NEXT: %[[LHS_1:.+]] = comb.extract %lhs from 1 : (i2) -> i1
  // ALLOW_ICMP-NEXT: %[[FALSE:.+]] = hw.constant false
  // ALLOW_ICMP-NEXT: %[[R_SHIFT_BY_1:.+]] = comb.concat %[[FALSE]], %[[LHS_1]]
  // ALLOW_ICMP-NEXT: %[[C0_I2:.+]] = hw.constant 0
  // ALLOW_ICMP-NEXT: %[[R_SHIFT:.+]] = comb.mux %[[RHS_0]], %[[R_SHIFT_BY_1]], %lhs
  // ALLOW_ICMP-NEXT: %[[C3_I2:.+]] = hw.constant -2
  // ALLOW_ICMP-NEXT: %[[ICMP:.+]] = comb.icmp ult %rhs, %[[C3_I2]]
  // ALLOW_ICMP-NEXT: %[[R_SHIFT_WITH_BOUND_CHECK:.+]] = comb.mux %[[ICMP]], %[[R_SHIFT]], %[[C0_I2]]
  %1 = comb.shru %lhs, %rhs : i2

  // ALLOW_ICMP-NEXT: %[[LHS_1:.+]] = comb.extract %lhs from 1 : (i2) -> i1
  // ALLOW_ICMP-NEXT: %[[RHS_0:.+]] = comb.extract %rhs from 0 : (i2) -> i1
  // ALLOW_ICMP-NEXT: %[[RHS_1:.+]] = comb.extract %rhs from 1 : (i2) -> i1
  // ALLOW_ICMP-NEXT: %[[LHS_0:.+]] = comb.extract %lhs from 0 : (i2) -> i1
  // ALLOW_ICMP-NEXT: %[[CONCAT:.+]] = comb.concat %[[LHS_1]], %[[LHS_0]]
  // ALLOW_ICMP-NEXT: %[[SIGN_REPLICATE:.+]] = comb.replicate %[[LHS_1]] : (i1) -> i2
  // ALLOW_ICMP-NEXT: %[[C1_I2:.+]] = hw.constant 1
  // ALLOW_ICMP-NEXT: %[[ICMP:.+]] = comb.icmp ult %rhs, %[[C1_I2]]
  // ALLOW_ICMP-NEXT: %[[R_SIGNED_SHIFT:.*]] = comb.mux %[[ICMP]], %[[CONCAT]], %[[SIGN_REPLICATE]]
  %2 = comb.shrs %lhs, %rhs : i2

  // ALLOW_ICMP-NEXT: hw.output %[[L_SHIFT_WITH_BOUND_CHECK]], %[[R_SHIFT_WITH_BOUND_CHECK]], %[[R_SIGNED_SHIFT]]
  hw.output %0, %1, %2 : i2, i2, i2
}

// CHECK-LABEL: @divmod
// ALLOW_ICMP-LABEL: @divmod
hw.module @divmod(in %in: i1, in %rhs: i2, out out_divu: i2, out out_modu: i2, out out_divs: i2, out out_mods: i2) {
  %false = hw.constant false
  %lhs = comb.concat %false, %in : i1, i1
  // =DIVU===================================
  // | in | rhs[1] | rhs[0] | divu(=in/rhs) |
  // | ------------------------------------ |
  // | 0  |   0    |   0    |  undef(=0)    |
  // | 0  |   0    |   1    |  0            |
  // | 0  |   1    |   0    |  0            |
  // | 0  |   1    |   1    |  0            |
  // | 1  |   0    |   0    |  undef(=0)    |
  // | 1  |   0    |   1    |  1            |
  // | 1  |   1    |   0    |  0            |
  // | 1  |   1    |   1    |  0            |
  // ========================================
  // ALLOW_ICMP:      %[[C0_I2:.+]] = hw.constant 0 : i2
  // ALLOW_ICMP-NEXT: %[[C1_I2:.+]] = hw.constant 1 : i2
  // ALLOW_ICMP-NEXT: %[[RHS_0:.+]] = comb.extract %rhs from 0 : (i2) -> i1
  // ALLOW_ICMP-NEXT: %[[RHS_1:.+]] = comb.extract %rhs from 1 : (i2) -> i1
  // ALLOW_ICMP-NEXT: %[[MUX1:.+]] = comb.mux %[[RHS_0]], %[[C1_I2]], %[[C0_I2]] : i2
  // ALLOW_ICMP-NEXT: %[[MUX2:.+]] = comb.mux %[[RHS_1]], %[[C0_I2]], %[[MUX1]] : i2
  // ALLOW_ICMP-NEXT: %[[DIVU:.+]] = comb.mux %in, %[[MUX2]], %[[C0_I2]] : i2
  %0 = comb.divu %lhs, %rhs : i2

  // =MODU===================================
  // | in | rhs[1] | rhs[0] | modu(=in%rhs) |
  // | ------------------------------------ |
  // | 0  |   0    |   0    |  undef(=0)    |
  // | 0  |   0    |   1    |  0            |
  // | 0  |   1    |   0    |  0            |
  // | 0  |   1    |   1    |  0            |
  // | 1  |   0    |   0    |  undef(=0)    |
  // | 1  |   0    |   1    |  0            |
  // | 1  |   1    |   0    |  1            |
  // | 1  |   1    |   1    |  1            |
  // ========================================
  // ALLOW_ICMP: %[[C0_I2:.+]] = hw.constant 0 : i2
  // ALLOW_ICMP-NEXT: %[[C1_I2:.+]] = hw.constant 1 : i2
  // ALLOW_ICMP-NEXT: %[[RHS_0:.+]] = comb.extract %rhs from 0 : (i2) -> i1
  // ALLOW_ICMP-NEXT: %[[RHS_1:.+]] = comb.extract %rhs from 1 : (i2) -> i1
  // ALLOW_ICMP-NEXT: %[[MUX1:.+]] = comb.mux %[[RHS_1]], %[[C1_I2]], %[[C0_I2]] : i2
  // ALLOW_ICMP-NEXT: %[[MODU:.+]] = comb.mux %in, %[[MUX1]], %[[C0_I2]] : i2
  %1 = comb.modu %lhs, %rhs : i2

  // =DIVS===================================
  // | in | rhs[1] | rhs[0] | divs(=in/rhs) |
  // | ------------------------------------ |
  // | 0  |   0    |   0    |  undef(=0)    |
  // | 0  |   0    |   1    |  0            |
  // | 0  |   1    |   0    |  0            |
  // | 0  |   1    |   1    |  0            |
  // | 1  |   0    |   0    |  undef(=0)    |
  // | 1  |   0    |   1    |  1            |
  // | 1  |   1    |   0    |  0            |
  // | 1  |   1    |   1    |  -1           |
  // ========================================
  // ALLOW_ICMP:      %[[C0_I2:.+]] = hw.constant 0 : i2
  // ALLOW_ICMP-NEXT: %[[C1_I2:.+]] = hw.constant 1 : i2
  // ALLOW_ICMP-NEXT: %[[C_MINUS_1_I2:.+]] = hw.constant -1 : i2
  // ALLOW_ICMP-NEXT: %[[RHS_0:.+]] = comb.extract %rhs from 0 : (i2) -> i1
  // ALLOW_ICMP-NEXT: %[[RHS_1:.+]] = comb.extract %rhs from 1 : (i2) -> i1
  // ALLOW_ICMP-NEXT: %[[MUX1:.+]] = comb.mux %[[RHS_0]], %[[C_MINUS_1_I2]], %[[C0_I2]] : i2
  // ALLOW_ICMP-NEXT: %[[MUX2:.+]] = comb.mux %[[RHS_0]], %[[C1_I2]], %[[C0_I2]] : i2
  // ALLOW_ICMP-NEXT: %[[MUX3:.+]] = comb.mux %[[RHS_1]], %[[MUX1]], %[[MUX2]] : i2
  // ALLOW_ICMP-NEXT: %[[DIVS:.+]] = comb.mux %in, %[[MUX3]], %[[C0_I2]] : i2
  %2 = comb.divs %lhs, %rhs : i2

  // =MODS===================================
  // | in | rhs[1] | rhs[0] | mods(=in%rhs) |
  // | ------------------------------------ |
  // | 0  |   0    |   0    |  undef(=0)    |
  // | 0  |   0    |   1    |  0            |
  // | 0  |   1    |   0    |  0            |
  // | 0  |   1    |   1    |  0            |
  // | 1  |   0    |   0    |  undef(=0)    |
  // | 1  |   0    |   1    |  0            |
  // | 1  |   1    |   0    |  1            |
  // | 1  |   1    |   1    |  0            |
  // ========================================
  // ALLOW_ICMP:      %[[C0_I2:.+]] = hw.constant 0 : i2
  // ALLOW_ICMP-NEXT: %[[C1_I2:.+]] = hw.constant 1 : i2
  // ALLOW_ICMP-NEXT: %[[RHS_0:.+]] = comb.extract %rhs from 0 : (i2) -> i1
  // ALLOW_ICMP-NEXT: %[[RHS_1:.+]] = comb.extract %rhs from 1 : (i2) -> i1
  // ALLOW_ICMP-NEXT: %[[MUX1:.+]] = comb.mux %[[RHS_0]], %[[C0_I2]], %[[C1_I2]] : i2
  // ALLOW_ICMP-NEXT: %[[MUX2:.+]] = comb.mux %[[RHS_1]], %[[MUX1]], %[[C0_I2]] : i2
  // ALLOW_ICMP-NEXT: %[[MODS:.+]] = comb.mux %in, %[[MUX2]], %[[C0_I2]] : i2
  %3 = comb.mods %lhs, %rhs : i2

  // ALLOW_ICMP-NEXT: hw.output %[[DIVU]], %[[MODU]], %[[DIVS]], %[[MODS]]
  hw.output %0, %1, %2, %3 : i2, i2, i2, i2
}

// CHECK-LABEL: @divmodu_power_of_two
// ALLOW_ICMP-LABEL: @divmodu_power_of_two
hw.module @divmodu_power_of_two(in %lhs: i8, out out_divu: i8, out out_modu: i8) {
  %rhs = hw.constant 8 : i8
  %0 = comb.divu %lhs, %rhs : i8
  %1 = comb.modu %lhs, %rhs : i8
  // ALLOW_ICMP:      %[[UPPER_5:.+]] = comb.extract %lhs from 3 : (i8) -> i5
  // ALLOW_ICMP-NEXT: %[[C0_I3:.+]] = hw.constant 0 : i3
  // ALLOW_ICMP-NEXT: %[[DIVU:.+]] = comb.concat %[[C0_I3]], %[[UPPER_5]] : i3, i5
  // ALLOW_ICMP-NEXT: %[[LOWER_3:.+]] = comb.extract %lhs from 0 : (i8) -> i3
  // ALLOW_ICMP-NEXT: %[[C0_I5:.+]] = hw.constant 0 : i5
  // ALLOW_ICMP-NEXT: %[[MODU:.+]] = comb.concat %[[C0_I5]], %[[LOWER_3]] : i5, i3
  // ALLOW_ICMP-NEXT: hw.output %[[DIVU]], %[[MODU]] : i8, i8
  hw.output %0, %1 : i8, i8
}

// CHECK-LABEL: @mul_two_bit
// ALLOW_ADD-LABEL: @mul_two_bit
// ALLOW_ADD: %[[LHS_0:.+]] = comb.extract %lhs from 0 : (i2) -> i1
// ALLOW_ADD: %[[LHS_1:.+]] = comb.extract %lhs from 1 : (i2) -> i1
// ALLOW_ADD: %[[RHS_0:.+]] = comb.extract %rhs from 0 : (i2) -> i1
// ALLOW_ADD: %[[RHS_1:.+]] = comb.extract %rhs from 1 : (i2) -> i1
// ALLOW_ADD: %[[AND_00:.+]] = comb.and %[[LHS_0]], %[[RHS_0]] : i1
// ALLOW_ADD: %[[AND_10:.+]] = comb.and %[[LHS_1]], %[[RHS_0]] : i1
// ALLOW_ADD: %[[AND_01:.+]] = comb.and %[[LHS_0]], %[[RHS_1]] : i1
// ALLOW_ADD: %false = hw.constant false
// ALLOW_ADD: %[[ROW_0:.+]] = comb.concat %[[AND_10]], %[[AND_00]] : i1, i1
// ALLOW_ADD: %[[ROW_1:.+]] = comb.concat %[[AND_01]], %false : i1, i1
// ALLOW_ADD: %[[ADD:.+]] = comb.add bin %[[ROW_0]], %[[ROW_1]] : i2
// ALLOW_ADD: hw.output %[[ADD]] : i2
hw.module @mul_two_bit(in %lhs: i2, in %rhs: i2, out out: i2) {
  %0 = comb.mul %lhs, %rhs : i2
  hw.output %0 : i2
}

// CHECK-LABEL: @divmodu_const_3
// CHECK-NOT: comb.divu
// CHECK-NOT: comb.modu
// CHECK: hw.output
// ALLOW_ARITH-LABEL: @divmodu_const_3
// ALLOW_ARITH-NOT: comb.divu
// ALLOW_ARITH-NOT: comb.modu
// ALLOW_ARITH: %[[C3:.+]] = hw.constant 3 : i8
// ALLOW_ARITH: %[[C0:.+]] = hw.constant 0 : i8
// ALLOW_ARITH: %[[WIDE:.+]] = comb.concat %[[C0]], %lhs : i8, i8
// ALLOW_ARITH: %[[MAGIC:.+]] = hw.constant 171 : i16
// ALLOW_ARITH: %[[PROD:.+]] = comb.mul bin %[[WIDE]], %[[MAGIC]] : i16
// ALLOW_ARITH: %[[HI:.+]] = comb.extract %[[PROD]] from 8 : (i16) -> i8
// ALLOW_ARITH: %[[Q_BITS:.+]] = comb.extract %[[HI]] from 1 : (i8) -> i7
// ALLOW_ARITH: %[[FALSE:.+]] = hw.constant false
// ALLOW_ARITH: %[[Q:.+]] = comb.concat %[[FALSE]], %[[Q_BITS]] : i1, i7
// ALLOW_ARITH: %[[Q_MUL_RHS:.+]] = comb.mul %[[Q]], %[[C3]] : i8
// ALLOW_ARITH: %[[REM:.+]] = comb.sub %lhs, %[[Q_MUL_RHS]] : i8
// ALLOW_ARITH: hw.output %[[Q]], %[[REM]] : i8, i8
hw.module @divmodu_const_3(in %lhs: i8, out out_div: i8, out out_mod: i8) {
  %rhs = hw.constant 3 : i8
  %div = comb.divu %lhs, %rhs : i8
  %mod = comb.modu %lhs, %rhs : i8
  hw.output %div, %mod : i8, i8
}

// CHECK-LABEL: @divu_const_7
// CHECK-NOT: comb.divu
// CHECK: hw.output
// ALLOW_ARITH-LABEL: @divu_const_7
// ALLOW_ARITH-NOT: comb.divu
// ALLOW_ARITH: %[[C0:.+]] = hw.constant 0 : i8
// ALLOW_ARITH: %[[WIDE:.+]] = comb.concat %[[C0]], %lhs : i8, i8
// ALLOW_ARITH: %[[MAGIC:.+]] = hw.constant 37 : i16
// ALLOW_ARITH: %[[PROD:.+]] = comb.mul bin %[[WIDE]], %[[MAGIC]] : i16
// ALLOW_ARITH: %[[HI:.+]] = comb.extract %[[PROD]] from 8 : (i16) -> i8
// ALLOW_ARITH: %[[DIFF:.+]] = comb.sub %lhs, %[[HI]] : i8
// ALLOW_ARITH: %[[DIFF_BITS:.+]] = comb.extract %[[DIFF]] from 1 : (i8) -> i7
// ALLOW_ARITH: %[[FALSE:.+]] = hw.constant false
// ALLOW_ARITH: %[[DIFF_SHR:.+]] = comb.concat %[[FALSE]], %[[DIFF_BITS]] : i1, i7
// ALLOW_ARITH: %[[ADJUSTED:.+]] = comb.add %[[HI]], %[[DIFF_SHR]] : i8
// ALLOW_ARITH: %[[Q_BITS:.+]] = comb.extract %[[ADJUSTED]] from 2 : (i8) -> i6
// ALLOW_ARITH: %[[Q:.+]] = comb.concat {{.+}}, %[[Q_BITS]] : i2, i6
// ALLOW_ARITH: hw.output %[[Q]] : i8
hw.module @divu_const_7(in %lhs: i8, out out: i8) {
  %rhs = hw.constant 7 : i8
  %div = comb.divu %lhs, %rhs : i8
  hw.output %div : i8
}

// CHECK-LABEL: @divu_const_10
// CHECK-NOT: comb.divu
// CHECK: hw.output
// ALLOW_ARITH-LABEL: @divu_const_10
// ALLOW_ARITH-NOT: comb.divu
// ALLOW_ARITH: %[[C0:.+]] = hw.constant 0 : i8
// ALLOW_ARITH: %[[WIDE:.+]] = comb.concat %[[C0]], %lhs : i8, i8
// ALLOW_ARITH: %[[MAGIC:.+]] = hw.constant 205 : i16
// ALLOW_ARITH: %[[PROD:.+]] = comb.mul bin %[[WIDE]], %[[MAGIC]] : i16
// ALLOW_ARITH: %[[HI:.+]] = comb.extract %[[PROD]] from 8 : (i16) -> i8
// ALLOW_ARITH: %[[Q_BITS:.+]] = comb.extract %[[HI]] from 3 : (i8) -> i5
// ALLOW_ARITH: %[[C0_I3:.+]] = hw.constant 0 : i3
// ALLOW_ARITH: %[[Q:.+]] = comb.concat %[[C0_I3]], %[[Q_BITS]] : i3, i5
// ALLOW_ARITH: hw.output %[[Q]] : i8
hw.module @divu_const_10(in %lhs: i8, out out: i8) {
  %rhs = hw.constant 10 : i8
  %div = comb.divu %lhs, %rhs : i8
  hw.output %div : i8
}

// CHECK-LABEL: @divmods_const_3
// CHECK-NOT: comb.divs
// CHECK-NOT: comb.mods
// CHECK: hw.output
// ALLOW_ARITH-LABEL: @divmods_const_3
// ALLOW_ARITH-NOT: comb.divs
// ALLOW_ARITH-NOT: comb.mods
// ALLOW_ARITH: %[[C3:.+]] = hw.constant 3 : i8
// ALLOW_ARITH: %[[SIGN:.+]] = comb.extract %lhs from 7 : (i8) -> i1
// ALLOW_ARITH: %[[PAD:.+]] = comb.replicate %[[SIGN]] : (i1) -> i8
// ALLOW_ARITH: %[[WIDE:.+]] = comb.concat %[[PAD]], %lhs : i8, i8
// ALLOW_ARITH: %[[MAGIC:.+]] = hw.constant 86 : i16
// ALLOW_ARITH: %[[PROD:.+]] = comb.mul bin %[[WIDE]], %[[MAGIC]] : i16
// ALLOW_ARITH: %[[HI:.+]] = comb.extract %[[PROD]] from 8 : (i16) -> i8
// ALLOW_ARITH: %[[SIGNBIT:.+]] = comb.extract %[[HI]] from 7 : (i8) -> i1
// ALLOW_ARITH: %[[C0_I7:.+]] = hw.constant 0 : i7
// ALLOW_ARITH: %[[SIGNPAD:.+]] = comb.concat %[[C0_I7]], %[[SIGNBIT]] : i7, i1
// ALLOW_ARITH: %[[Q:.+]] = comb.add %[[HI]], %[[SIGNPAD]] : i8
// ALLOW_ARITH: %[[Q_MUL_RHS:.+]] = comb.mul %[[Q]], %[[C3]] : i8
// ALLOW_ARITH: %[[REM:.+]] = comb.sub %lhs, %[[Q_MUL_RHS]] : i8
// ALLOW_ARITH: hw.output %[[Q]], %[[REM]] : i8, i8
hw.module @divmods_const_3(in %lhs: i8, out out_div: i8, out out_mod: i8) {
  %rhs = hw.constant 3 : i8
  %div = comb.divs %lhs, %rhs : i8
  %mod = comb.mods %lhs, %rhs : i8
  hw.output %div, %mod : i8, i8
}

// CHECK-LABEL: @divmods_const_neg3
// CHECK-NOT: comb.divs
// CHECK-NOT: comb.mods
// CHECK: hw.output
// ALLOW_ARITH-LABEL: @divmods_const_neg3
// ALLOW_ARITH-NOT: comb.divs
// ALLOW_ARITH-NOT: comb.mods
// ALLOW_ARITH: %[[C_NEG3:.+]] = hw.constant -3 : i8
// ALLOW_ARITH: %[[SIGN:.+]] = comb.extract %lhs from 7 : (i8) -> i1
// ALLOW_ARITH: %[[PAD:.+]] = comb.replicate %[[SIGN]] : (i1) -> i8
// ALLOW_ARITH: %[[WIDE:.+]] = comb.concat %[[PAD]], %lhs : i8, i8
// ALLOW_ARITH: %[[MAGIC:.+]] = hw.constant 85 : i16
// ALLOW_ARITH: %[[PROD:.+]] = comb.mul bin %[[WIDE]], %[[MAGIC]] : i16
// ALLOW_ARITH: %[[HI:.+]] = comb.extract %[[PROD]] from 8 : (i16) -> i8
// ALLOW_ARITH: %[[ADJUST:.+]] = comb.sub %[[HI]], %lhs : i8
// ALLOW_ARITH: %[[SHIFT_SIGN:.+]] = comb.extract %[[ADJUST]] from 7 : (i8) -> i1
// ALLOW_ARITH: %[[SHIFT_BITS:.+]] = comb.extract %[[ADJUST]] from 1 : (i8) -> i6
// ALLOW_ARITH: %[[SHIFT_PAD:.+]] = comb.replicate %[[SHIFT_SIGN]] : (i1) -> i2
// ALLOW_ARITH: %[[SHIFTED:.+]] = comb.concat %[[SHIFT_PAD]], %[[SHIFT_BITS]] : i2, i6
// ALLOW_ARITH: %[[SIGNBIT:.+]] = comb.extract %[[SHIFTED]] from 7 : (i8) -> i1
// ALLOW_ARITH: %[[C0_I7:.+]] = hw.constant 0 : i7
// ALLOW_ARITH: %[[SIGNPAD:.+]] = comb.concat %[[C0_I7]], %[[SIGNBIT]] : i7, i1
// ALLOW_ARITH: %[[Q:.+]] = comb.add %[[SHIFTED]], %[[SIGNPAD]] : i8
// ALLOW_ARITH: %[[Q_MUL_RHS:.+]] = comb.mul %[[Q]], %[[C_NEG3]] : i8
// ALLOW_ARITH: %[[REM:.+]] = comb.sub %lhs, %[[Q_MUL_RHS]] : i8
// ALLOW_ARITH: hw.output %[[Q]], %[[REM]] : i8, i8
hw.module @divmods_const_neg3(in %lhs: i8, out out_div: i8, out out_mod: i8) {
  %rhs = hw.constant -3 : i8
  %div = comb.divs %lhs, %rhs : i8
  %mod = comb.mods %lhs, %rhs : i8
  hw.output %div, %mod : i8, i8
}

// CHECK-LABEL: @divs_const_1
// CHECK-NOT: comb.divs
// CHECK-NOT: comb.mul
// CHECK-NOT: comb.replicate
// CHECK: hw.output %lhs
// ALLOW_ARITH-LABEL: @divs_const_1
// ALLOW_ARITH-NOT: comb.divs
// ALLOW_ARITH-NOT: comb.mul
// ALLOW_ARITH-NOT: comb.replicate
// ALLOW_ARITH: hw.output %lhs
hw.module @divs_const_1(in %lhs: i8, out out: i8) {
  %rhs = hw.constant 1 : i8
  %div = comb.divs %lhs, %rhs : i8
  hw.output %div : i8
}

// CHECK-LABEL: @divs_const_neg1
// CHECK-NOT: comb.divs
// CHECK: hw.constant -1 : i8
// ALLOW_ARITH-LABEL: @divs_const_neg1
// ALLOW_ARITH-NOT: comb.divs
// ALLOW_ARITH: %[[C0:.+]] = hw.constant 0 : i8
// ALLOW_ARITH: %[[NEG:.+]] = comb.sub %[[C0]], %lhs : i8
// ALLOW_ARITH: hw.output %[[NEG]] : i8
hw.module @divs_const_neg1(in %lhs: i8, out out: i8) {
  %rhs = hw.constant -1 : i8
  %div = comb.divs %lhs, %rhs : i8
  hw.output %div : i8
}

// CHECK-LABEL: @divmodu_const_0
// CHECK: hw.constant 0 : i8
// ALLOW_ARITH-LABEL: @divmodu_const_0
// ALLOW_ARITH: %[[C0:.+]] = hw.constant 0 : i8
// ALLOW_ARITH: hw.output %[[C0]], %[[C0]] : i8, i8
hw.module @divmodu_const_0(in %lhs: i8, out out_div: i8, out out_mod: i8) {
  %rhs = hw.constant 0 : i8
  %div = comb.divu %lhs, %rhs : i8
  %mod = comb.modu %lhs, %rhs : i8
  hw.output %div, %mod : i8, i8
}

// CHECK-LABEL: @const_divmod_mods_neg1_i3
// CHECK-NOT: comb.mods
// CHECK: hw.constant 0 : i3
// ALLOW_ARITH-LABEL: @const_divmod_mods_neg1_i3
// ALLOW_ARITH-NOT: comb.mods
// ALLOW_ARITH: %[[C0:.+]] = hw.constant 0 : i3
// ALLOW_ARITH: hw.output %[[C0]] : i3
hw.module @const_divmod_mods_neg1_i3(in %lhs: i3, out out: i3) {
  %c_neg1_i3 = hw.constant -1 : i3
  %0 = comb.mods %lhs, %c_neg1_i3 : i3
  hw.output %0 : i3
}

// A non-constant divisor that is too wide to be emulated with a mux tree is
// lowered to a restoring array divider: one trial subtraction per dividend bit
// on a `width + 1` bit partial remainder, where the MSB of the difference is
// the borrow. The quotient and remainder share the same divider.
// CHECK-LABEL: @divmodu_dynamic
// CHECK-NOT: comb.divu
// CHECK-NOT: comb.modu
// CHECK: hw.output
// ALLOW_ARITH-LABEL: @divmodu_dynamic
// ALLOW_ARITH-NOT: comb.divu
// ALLOW_ARITH-NOT: comb.modu
// ALLOW_ARITH: %[[FALSE:.+]] = hw.constant false
// ALLOW_ARITH: %[[WIDE_RHS:.+]] = comb.concat %[[FALSE]], %rhs : i1, i4
// ALLOW_ARITH-DAG: %[[LHS0:.+]] = comb.extract %lhs from 0 : (i4) -> i1
// ALLOW_ARITH-DAG: %[[LHS3:.+]] = comb.extract %lhs from 3 : (i4) -> i1
// ALLOW_ARITH: %[[C0:.+]] = hw.constant 0 : i4
// ALLOW_ARITH: %[[REM0:.+]] = comb.concat %[[C0]], %[[LHS3]] : i4, i1
// ALLOW_ARITH: %[[DIFF0:.+]] = comb.sub %[[REM0]], %[[WIDE_RHS]] : i5
// ALLOW_ARITH: %[[BORROW0:.+]] = comb.extract %[[DIFF0]] from 4 : (i5) -> i1
// ALLOW_ARITH: %[[TRUE:.+]] = hw.constant true
// ALLOW_ARITH: %[[Q3:.+]] = comb.xor %[[BORROW0]], %[[TRUE]] : i1
// ALLOW_ARITH: %[[REM1:.+]] = comb.mux %[[BORROW0]], %[[REM0]], %[[DIFF0]] : i5
// ALLOW_ARITH: %[[REM1_LO:.+]] = comb.extract %[[REM1]] from 0 : (i5) -> i4
// ALLOW_ARITH: comb.concat %[[REM1_LO]], %{{.+}} : i4, i1
// ALLOW_ARITH: %[[REM3:.+]] = comb.concat %{{.+}}, %[[LHS0]] : i4, i1
// ALLOW_ARITH: %[[DIFF3:.+]] = comb.sub %[[REM3]], %[[WIDE_RHS]] : i5
// ALLOW_ARITH: %[[BORROW3:.+]] = comb.extract %[[DIFF3]] from 4 : (i5) -> i1
// ALLOW_ARITH: %[[Q0:.+]] = comb.xor %[[BORROW3]], %[[TRUE]] : i1
// ALLOW_ARITH: %[[REM4:.+]] = comb.mux %[[BORROW3]], %[[REM3]], %[[DIFF3]] : i5
// ALLOW_ARITH: %[[Q:.+]] = comb.concat %[[Q3]], %{{.+}}, %[[Q0]] : i1, i1, i1, i1
// ALLOW_ARITH: %[[REM:.+]] = comb.extract %[[REM4]] from 0 : (i5) -> i4
// ALLOW_ARITH: hw.output %[[Q]], %[[REM]] : i4, i4
hw.module @divmodu_dynamic(in %lhs: i4, in %rhs: i4, out out_div: i4, out out_mod: i4) {
  %div = comb.divu %lhs, %rhs : i4
  %mod = comb.modu %lhs, %rhs : i4
  hw.output %div, %mod : i4, i4
}

// Signed division divides the magnitudes with the unsigned divider and then
// fixes up the signs: the quotient is negative iff the operand signs differ,
// the remainder takes the sign of the dividend.
// CHECK-LABEL: @divmods_dynamic
// CHECK-NOT: comb.divs
// CHECK-NOT: comb.mods
// CHECK: hw.output
// ALLOW_ARITH-LABEL: @divmods_dynamic
// ALLOW_ARITH-NOT: comb.divs
// ALLOW_ARITH-NOT: comb.mods
// ALLOW_ARITH: %[[C0:.+]] = hw.constant 0 : i4
// ALLOW_ARITH: %[[LHS_NEG:.+]] = comb.extract %lhs from 3 : (i4) -> i1
// ALLOW_ARITH: %[[RHS_NEG:.+]] = comb.extract %rhs from 3 : (i4) -> i1
// ALLOW_ARITH: %[[LHS_NEGATED:.+]] = comb.sub %[[C0]], %lhs : i4
// ALLOW_ARITH: %[[LHS_ABS:.+]] = comb.mux %[[LHS_NEG]], %[[LHS_NEGATED]], %lhs : i4
// ALLOW_ARITH: %[[RHS_NEGATED:.+]] = comb.sub %[[C0]], %rhs : i4
// ALLOW_ARITH: %[[RHS_ABS:.+]] = comb.mux %[[RHS_NEG]], %[[RHS_NEGATED]], %rhs : i4
// ALLOW_ARITH: %[[FALSE:.+]] = hw.constant false
// ALLOW_ARITH: %[[WIDE_RHS:.+]] = comb.concat %[[FALSE]], %[[RHS_ABS]] : i1, i4
// ALLOW_ARITH: comb.extract %[[LHS_ABS]] from 0 : (i4) -> i1
// ALLOW_ARITH: comb.sub %{{.+}}, %[[WIDE_RHS]] : i5
// ALLOW_ARITH: %[[Q:.+]] = comb.concat %{{.+}} : i1, i1, i1, i1
// ALLOW_ARITH: %[[REM:.+]] = comb.extract %{{.+}} from 0 : (i5) -> i4
// ALLOW_ARITH: %[[Q_NEG:.+]] = comb.xor bin %[[LHS_NEG]], %[[RHS_NEG]] : i1
// ALLOW_ARITH: %[[Q_NEGATED:.+]] = comb.sub %[[C0]], %[[Q]] : i4
// ALLOW_ARITH: %[[Q_SIGNED:.+]] = comb.mux %[[Q_NEG]], %[[Q_NEGATED]], %[[Q]] : i4
// ALLOW_ARITH: %[[REM_NEGATED:.+]] = comb.sub %[[C0]], %[[REM]] : i4
// ALLOW_ARITH: %[[REM_SIGNED:.+]] = comb.mux %[[LHS_NEG]], %[[REM_NEGATED]], %[[REM]] : i4
// ALLOW_ARITH: hw.output %[[Q_SIGNED]], %[[REM_SIGNED]] : i4, i4
hw.module @divmods_dynamic(in %lhs: i4, in %rhs: i4, out out_div: i4, out out_mod: i4) {
  %div = comb.divs %lhs, %rhs : i4
  %mod = comb.mods %lhs, %rhs : i4
  hw.output %div, %mod : i4, i4
}

// By default, an 8-bit adder lowers to a Sklansky prefix tree (2-input XORs),
// whereas adder-architecture=ripple-carry lowers it to a 3-input XOR + majority
// chain. An op-level synth.test.arch attribute still overrides the pass option.
// PASS_ARCH-LABEL: @add_8_pass_arch
// PASS_ARCH: comb.xor bin %{{.+}}, %{{.+}} : i1
// PASS_ARCH: comb.xor bin %{{.+}}, %{{.+}}, %{{.+}} : i1
// CHECK-LABEL: @icmp_8_pass_arch
// CHECK-NOT: synth.aig.and_inv
// CHECK: hw.output
// PASS_ARCH-LABEL: @icmp_8_pass_arch
// PASS_ARCH: synth.aig.and_inv not
// PASS_ARCH: comb.or bin
// PASS_ARCH-LABEL: @add_8_op_overrides_pass_arch
// PASS_ARCH-NOT: comb.xor bin %{{.+}}, %{{.+}}, %{{.+}} : i1
// PASS_ARCH: hw.output
hw.module @add_8_pass_arch(in %lhs: i8, in %rhs: i8, out out: i8) {
  %0 = comb.add %lhs, %rhs : i8
  hw.output %0 : i8
}

hw.module @icmp_8_pass_arch(in %lhs: i8, in %rhs: i8, out out: i1) {
  %0 = comb.icmp ult %lhs, %rhs : i8
  hw.output %0 : i1
}

hw.module @add_8_op_overrides_pass_arch(in %lhs: i8, in %rhs: i8, out out: i8) {
  %0 = comb.add %lhs, %rhs {synth.test.arch = "SKLANSKEY"} : i8
  hw.output %0 : i8
}

// An unrecognized synth.test.arch attribute falls back to the pass option
// (and to the width heuristic when the pass option is default) instead of
// crashing.
// CHECK-LABEL: @add_8_invalid_op_arch
// CHECK-NOT: comb.xor bin %{{.+}}, %{{.+}}, %{{.+}} : i1
// CHECK: hw.output
// PASS_ARCH-LABEL: @add_8_invalid_op_arch
// PASS_ARCH: comb.xor bin %{{.+}}, %{{.+}}, %{{.+}} : i1
// PASS_ARCH: hw.output
hw.module @add_8_invalid_op_arch(in %lhs: i8, in %rhs: i8, out out: i8) {
  %0 = comb.add %lhs, %rhs {synth.test.arch = "UNKNOWN"} : i8
  hw.output %0 : i8
}

// CHECK-LABEL: @barrel_shifts
// CHECK-NOT: comb.shl
// CHECK-NOT: comb.shru
// CHECK-NOT: comb.shrs
// CHECK-DAG: comb.extract %amt from 0 : (i3) -> i1
// CHECK-DAG: comb.extract %amt from 1 : (i3) -> i1
// CHECK-DAG: comb.extract %amt from 2 : (i3) -> i1
// CHECK: comb.mux
// ALLOW_ICMP-LABEL: @barrel_shifts
// ALLOW_ICMP-NOT: comb.icmp {{.*}} : i8
// ALLOW_ICMP: comb.icmp ult %amt, %{{.+}} : i3
hw.module @barrel_shifts(in %lhs: i8, in %amt: i3, out shl_out: i8, out shru_out: i8, out shrs_out: i8) {
  %c0_i5 = hw.constant 0 : i5
  %rhs = comb.concat %c0_i5, %amt : i5, i3
  %shl = comb.shl %lhs, %rhs : i8
  %shru = comb.shru %lhs, %rhs : i8
  %shrs = comb.shrs %lhs, %rhs : i8
  hw.output %shl, %shru, %shrs : i8, i8, i8
}

// Verify that a non-zero constant MSB chunk at a bit position >= maxShiftAmount
// folds the shift directly to its out-of-bounds value without comparators or
// multiplexers.
// CHECK-LABEL: @barrel_shifts_oob_msb
// CHECK-NOT: comb.shl
// CHECK-NOT: comb.shru
// CHECK-NOT: comb.shrs
// CHECK-NOT: comb.mux
// CHECK: %[[C0:.+]] = hw.constant 0 : i8
// CHECK: %[[SIGN:.+]] = comb.extract %lhs from 7 : (i8) -> i1
// CHECK: %[[REP:.+]] = comb.replicate %[[SIGN]] : (i1) -> i8
// CHECK: hw.output %[[C0]], %[[C0]], %[[REP]] : i8, i8, i8
// ALLOW_ICMP-LABEL: @barrel_shifts_oob_msb
// ALLOW_ICMP-NOT: comb.icmp
// ALLOW_ICMP-NOT: comb.mux
hw.module @barrel_shifts_oob_msb(in %lhs: i8, in %amt: i3, out shl_out: i8, out shru_out: i8, out shrs_out: i8) {
  %c1_i5 = hw.constant 1 : i5
  %rhs = comb.concat %c1_i5, %amt : i5, i3
  %shl = comb.shl %lhs, %rhs : i8
  %shru = comb.shru %lhs, %rhs : i8
  %shrs = comb.shrs %lhs, %rhs : i8
  hw.output %shl, %shru, %shrs : i8, i8, i8
}

// Verify that trailing constant-zero LSB chunks are peeled from the bounds
// check using ceiling division (`(amt << 2) <u 7` <=> `amt <u 2`).
// CHECK-LABEL: @barrel_shifts_lsb_peel
// CHECK-NOT: comb.shrs
// ALLOW_ICMP-LABEL: @barrel_shifts_lsb_peel
// ALLOW_ICMP-NOT: comb.icmp {{.*}} : i8
// ALLOW_ICMP: %[[C2:.+]] = hw.constant -2 : i2
// ALLOW_ICMP: comb.icmp ult %amt, %[[C2]] : i2
hw.module @barrel_shifts_lsb_peel(in %lhs: i8, in %amt: i2, out shrs_out: i8) {
  %c0_i4 = hw.constant 0 : i4
  %c0_i2 = hw.constant 0 : i2
  %rhs = comb.concat %c0_i4, %amt, %c0_i2 : i4, i2, i2
  %shrs = comb.shrs %lhs, %rhs : i8
  hw.output %shrs : i8
}

// Verify constant shift amounts fold directly to slices and padding without
// comparators or multiplexers.
// CHECK-LABEL: @const_shifts
// CHECK-NEXT: %[[L_EXT:.+]] = comb.extract %lhs from 0 : (i8) -> i6
// CHECK-NEXT: %[[C0_I2:.+]] = hw.constant 0 : i2
// CHECK-NEXT: %[[L_RES:.+]] = comb.concat %[[L_EXT]], %[[C0_I2]] : i6, i2
// CHECK-NEXT: %[[RU_EXT:.+]] = comb.extract %lhs from 2 : (i8) -> i6
// CHECK-NEXT: %[[RU_RES:.+]] = comb.concat %[[C0_I2]], %[[RU_EXT]] : i2, i6
// CHECK-NEXT: %[[SIGN:.+]] = comb.extract %lhs from 7 : (i8) -> i1
// CHECK-NEXT: %[[RS_EXT:.+]] = comb.extract %lhs from 2 : (i8) -> i5
// CHECK-NEXT: %[[RS_PAD:.+]] = comb.replicate %[[SIGN]] : (i1) -> i3
// CHECK-NEXT: %[[RS_RES:.+]] = comb.concat %[[RS_PAD]], %[[RS_EXT]] : i3, i5
// CHECK-NEXT: %[[C0_I8:.+]] = hw.constant 0 : i8
// CHECK-NEXT: %[[RS_OOB:.+]] = comb.replicate %[[SIGN]] : (i1) -> i8
// CHECK-NEXT: hw.output %lhs, %[[L_RES]], %[[RU_RES]], %[[RS_RES]], %[[C0_I8]], %[[RS_OOB]] : i8, i8, i8, i8, i8, i8
hw.module @const_shifts(in %lhs: i8, out s0: i8, out shl2: i8, out shru2: i8, out shrs2: i8, out shl8: i8, out shrs7: i8) {
  %c0 = hw.constant 0 : i8
  %c2 = hw.constant 2 : i8
  %c7 = hw.constant 7 : i8
  %c8 = hw.constant 8 : i8
  %s0 = comb.shl %lhs, %c0 : i8
  %shl2 = comb.shl %lhs, %c2 : i8
  %shru2 = comb.shru %lhs, %c2 : i8
  %shrs2 = comb.shrs %lhs, %c2 : i8
  %shl8 = comb.shl %lhs, %c8 : i8
  %shrs7 = comb.shrs %lhs, %c7 : i8
  hw.output %s0, %shl2, %shru2, %shrs2, %shl8, %shrs7 : i8, i8, i8, i8, i8, i8
}

// Verify non-power-of-two width retains the narrowed bounds check.
// CHECK-LABEL: @barrel_shifts_non_pow2
// CHECK-NOT: comb.shl
// ALLOW_ICMP-LABEL: @barrel_shifts_non_pow2
// ALLOW_ICMP-NOT: comb.icmp {{.*}} : i6
// ALLOW_ICMP: %[[C6:.+]] = hw.constant -2 : i3
// ALLOW_ICMP: comb.icmp ult %amt, %[[C6]] : i3
hw.module @barrel_shifts_non_pow2(in %lhs: i6, in %amt: i3, out shl_out: i6) {
  %c0_i3 = hw.constant 0 : i3
  %rhs = comb.concat %c0_i3, %amt : i3, i3
  %shl = comb.shl %lhs, %rhs : i6
  hw.output %shl : i6
}

// Verify replicate peeling in shift amount bit extraction.
// CHECK-LABEL: @barrel_shifts_replicate_peel
// CHECK-NOT: comb.shl
// CHECK-NOT: comb.extract %rep
// CHECK: comb.mux %b
hw.module @barrel_shifts_replicate_peel(in %lhs: i4, in %b: i1, out shl_out: i4) {
  %c0_i2 = hw.constant 0 : i2
  %rep = comb.replicate %b : (i1) -> i2
  %rhs = comb.concat %c0_i2, %rep : i2, i2
  %shl = comb.shl %lhs, %rhs : i4
  hw.output %shl : i4
}

// Verify i1 signed right shift folds directly to %lhs without crashing.
// CHECK-LABEL: @i1_shrs
// CHECK-NEXT: hw.output %lhs : i1
hw.module @i1_shrs(in %lhs: i1, in %rhs: i1, out out: i1) {
  %shrs = comb.shrs %lhs, %rhs : i1
  hw.output %shrs : i1
}
