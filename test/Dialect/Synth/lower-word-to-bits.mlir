// RUN: circt-opt %s --synth-lower-word-to-bits | FileCheck %s
// CHECK: hw.module @Basic
hw.module @Basic(in %a: i2, in %b: i2, out f: i2) {
  %0 = synth.aig.and_inv not %a, %b : i2
  %1 = synth.aig.and_inv not %0, not %0 : i2
  // CHECK-DAG: %[[EXTRACT_A_1:.+]] = comb.extract %a from 1
  // CHECK-DAG: %[[EXTRACT_B_1:.+]] = comb.extract %b from 1
  // CHECK-DAG: %[[AND_INV_0:.+]] = synth.aig.and_inv not %[[EXTRACT_A_1]], %[[EXTRACT_B_1]]
  // CHECK-DAG: %[[EXTRACT_A_0:.+]] = comb.extract %a from 0
  // CHECK-DAG: %[[EXTRACT_B_0:.+]] = comb.extract %b from 0
  // CHECK-DAG: %[[AND_INV_1:.+]] = synth.aig.and_inv not %[[EXTRACT_A_0]], %[[EXTRACT_B_0]]
  // CHECK-DAG: %[[AND_INV_2:.+]] = synth.aig.and_inv not %[[AND_INV_0]], not %[[AND_INV_0]]
  // CHECK-DAG: %[[AND_INV_3:.+]] = synth.aig.and_inv not %[[AND_INV_1]], not %[[AND_INV_1]]
  // CHECK-DAG: %[[CONCAT:.+]] = comb.concat %[[AND_INV_2]], %[[AND_INV_3]]
  hw.output %1 : i2
}

// CHECK-LABEL: hw.module @Basic_Comb
hw.module @Basic_Comb(in %cond: i1, in %a: i2, in %b: i2, out f: i2, out g: i2, out h: i2, out i: i2) {
  %0 = comb.and %a, %b : i2
  %1 = comb.or %a, %b : i2
  %2 = comb.xor %a, %b : i2
  %3 = comb.mux %cond, %a, %b : i2
  // CHECK-DAG: %[[A0:.+]] = comb.extract %a from 0 : (i2) -> i1
  // CHECK-DAG: %[[A1:.+]] = comb.extract %a from 1 : (i2) -> i1
  // CHECK-DAG: %[[B0:.+]] = comb.extract %b from 0 : (i2) -> i1
  // CHECK-DAG: %[[B1:.+]] = comb.extract %b from 1 : (i2) -> i1
  // CHECK-DAG: %[[AND0:.+]] = comb.and %[[A0]], %[[B0]] : i1
  // CHECK-DAG: %[[AND1:.+]] = comb.and %[[A1]], %[[B1]] : i1
  // CHECK-DAG: %[[AND:.+]] = comb.concat %[[AND1]], %[[AND0]] : i1, i1
  // CHECK-DAG: %[[OR0:.+]] = comb.or %[[A0]], %[[B0]] : i1
  // CHECK-DAG: %[[OR1:.+]] = comb.or %[[A1]], %[[B1]] : i1
  // CHECK-DAG: %[[OR:.+]] = comb.concat %[[OR1]], %[[OR0]] : i1, i1
  // CHECK-DAG: %[[XOR0:.+]] = comb.xor %[[A0]], %[[B0]] : i1
  // CHECK-DAG: %[[XOR1:.+]] = comb.xor %[[A1]], %[[B1]] : i1
  // CHECK-DAG: %[[XOR:.+]] = comb.concat %[[XOR1]], %[[XOR0]] : i1, i1
  // CHECK-DAG: %[[MUX0:.+]] = comb.mux %cond, %[[A0]], %[[B0]] : i1
  // CHECK-DAG: %[[MUX1:.+]] = comb.mux %cond, %[[A1]], %[[B1]] : i1
  // CHECK-DAG: %[[MUX:.+]] = comb.concat %[[MUX1]], %[[MUX0]] : i1, i1
  // CHECK-DAG: hw.output %[[AND]], %[[OR]], %[[XOR]], %[[MUX]] : i2, i2, i2, i2
  hw.output %0, %1, %2, %3 : i2, i2, i2, i2
}

// CHECK-LABEL: hw.module @Constant_Propagation
hw.module @Constant_Propagation(in %a: i2, out f: i2) {
  // Create a scenario where some bits are known constants
  %c0_i2 = hw.constant 0 : i2
  %0 = synth.aig.and_inv %a, %c0_i2 : i2
  // CHECK-NOT: synth.aig.and_inv
  hw.output %0 : i2
}


// CHECK-LABEL: hw.module @Complex_Constant_Patterns
hw.module @Complex_Constant_Patterns(in %a: i2, in %b: i2, out f: i2) {
  // Test with mixed constant patterns
  %c1_i2 = hw.constant 1 : i2 // 0b0101
  %c2_i2 = hw.constant 2 : i2 // 0b1010
  %0 = synth.aig.and_inv %a, %c1_i2 : i2 // should keep bits 0 'a', bits 1 is zero
  %1 = synth.aig.and_inv not %b, not %c2_i2 : i2 // should keep bits 0 not 'b', bits 1 is zero
  %2 = comb.or %c2_i2, %0, %1 : i2
  // CHECK-DAG: %false = hw.constant false
  // CHECK-DAG: %[[EXTRACT_A_0:.+]] = comb.extract %a from 0 : (i2) -> i1
  // CHECK-DAG: %[[EXTRACT_B_0:.+]] = comb.extract %b from 0 : (i2) -> i1
  // CHECK-DAG: %[[AND_INV_0:.+]] = synth.aig.and_inv not %[[EXTRACT_B_0]], not %false : i1
  // CHECK-DAG: %[[OR_0:.+]] = comb.or %[[EXTRACT_A_0]], %[[AND_INV_0]], %false : i1
  // CHECK-DAG: %[[CONCAT:.+]] = comb.concat %true, %[[OR_0]] : i1, i1
  // CHECK-DAG: hw.output %[[CONCAT]]
  hw.output %2 : i2
}

// CHECK-LABEL: hw.module @Namehint
hw.module @Namehint(in %a: i2, in %b: i2, out f: i2) {
  %0 = synth.aig.and_inv %a, %b {sv.namehint = "foo"}: i2
  // CHECK:      %[[AND_INV_0:.+]] = synth.aig.and_inv
  // CHECK-SAME:  {sv.namehint = "foo[0]"} : i1
  // CHECK-NEXT: %[[AND_INV_1:.+]] = synth.aig.and_inv
  // CHECK-SAME:  {sv.namehint = "foo[1]"} : i1
  hw.output %0 : i2
}

// CHECK-LABEL: hw.module @Choice
hw.module @Choice(in %a: i2, in %b: i2, in %c: i2, out f: i2, out g: i2) {
  %0 = synth.choice %a, %b, %c : i2
  %c1_i2 = hw.constant 1 : i2
  %c0_i2 = hw.constant 0 : i2
  // bit 0 is not equal so it's allowed to choose whatever value we want.
  %1 = synth.choice %c0_i2, %c1_i2 : i2
  // CHECK-DAG: %[[A0:.+]] = comb.extract %a from 0
  // CHECK-DAG: %[[A1:.+]] = comb.extract %a from 1
  // CHECK-DAG: %[[B0:.+]] = comb.extract %b from 0
  // CHECK-DAG: %[[B1:.+]] = comb.extract %b from 1
  // CHECK-DAG: %[[C0:.+]] = comb.extract %c from 0
  // CHECK-DAG: %[[C1:.+]] = comb.extract %c from 1
  // CHECK-NEXT: %[[CH0:.+]] = synth.choice %[[A0]], %[[B0]], %[[C0]]
  // CHECK-NEXT: %[[CH1:.+]] = synth.choice %[[A1]], %[[B1]], %[[C1]]
  // CHECK-NEXT: %[[CONCAT1:.+]] = comb.concat %[[CH1]], %[[CH0]]
  // CHECK:      %[[CONCAT2:.+]] = comb.concat %false, %true
  // CHECK-NEXT: hw.output %[[CONCAT1]], %[[CONCAT2]]
  hw.output %0, %1 : i2, i2
}

// CHECK-LABEL: func.func @Basic_No_Module
func.func @Basic_No_Module(%arg0: i2, %arg1: i2) -> i2 {
  // CHECK: comb.extract
  // CHECK: synth.aig.and_inv
  // CHECK-SAME: i1
  // CHECK: comb.concat
  %0 = synth.aig.and_inv not %arg0, %arg1 : i2
  %1 = synth.aig.and_inv not %0, not %0 : i2
  return %1 : i2
}

// CHECK-LABEL: hw.module @Other
// Other operation with BooleanLogicOpInterface
// Only check that they are lowered.
hw.module @Other(in %a: i2, in %b: i2, in %c: i2, out x: i2, out y: i2, out z: i2, out w: i2, out v: i2, out u: i2) {
  %0 = synth.xor_inv %a, not %b, %c : i2
  %1 = synth.dot %a, not %b, %c : i2
  %2 = synth.majority %a, not %b, %c : i2
  %3 = synth.onehot %a, not %b, %c : i2
  %4 = synth.mux_inv %a, not %b, %c : i2
  %5 = synth.gamble %a, not %b, %c : i2
  // CHECK-COUNT-2: synth.xor_inv %{{.+}}, not %{{.+}}, %{{.+}} : i1
  // CHECK-COUNT-2: synth.dot %{{.+}}, not %{{.+}}, %{{.+}} : i1
  // CHECK-COUNT-2: synth.majority %{{.+}}, not %{{.+}}, %{{.+}} : i1
  // CHECK-COUNT-2: synth.onehot %{{.+}}, not %{{.+}}, %{{.+}} : i1
  // CHECK-COUNT-2: synth.mux_inv %{{.+}}, not %{{.+}}, %{{.+}} : i1
  // CHECK-COUNT-2: synth.gamble %{{.+}}, not %{{.+}}, %{{.+}} : i1
  hw.output %0, %1, %2, %3, %4, %5 : i2, i2, i2, i2, i2, i2
}

// CHECK-LABEL: hw.module @KnownBitsThroughCombConcatMux
// Upper 2 bits of %mux are statically 0, so only the lower 2 bits require
// `synth.aig.and_inv` gates after bit-blasting.
// CHECK-COUNT-2: synth.aig.and_inv
// CHECK-NOT: synth.aig.and_inv
hw.module @KnownBitsThroughCombConcatMux(in %cond: i1, in %a: i2, in %b: i2, in %mask: i4, out f: i4) {
  %c0_i2 = hw.constant 0 : i2
  %za = comb.concat %c0_i2, %a : i2, i2
  %zb = comb.concat %c0_i2, %b : i2, i2
  %mux = comb.mux %cond, %za, %zb : i4
  %res = synth.aig.and_inv %mux, %mask : i4
  hw.output %res : i4
}

// Verify that lazy per-bit caching on a wide (>16-operand) `comb.concat` does
// not eagerly bit-blast operands whose bit positions are masked to 0.
// CHECK-LABEL: hw.module @WideConcatLazyExtract
// CHECK-NOT: comb.extract %x2
// CHECK-NOT: comb.extract %x19
// CHECK: comb.concat %x19
// CHECK-NOT: comb.extract %x2
// CHECK-COUNT-4: synth.aig.and_inv
// CHECK-NOT: synth.aig.and_inv
// CHECK: hw.output
hw.module @WideConcatLazyExtract(
    in %x0: i2, in %x1: i2, in %x2: i2, in %x3: i2, in %x4: i2,
    in %x5: i2, in %x6: i2, in %x7: i2, in %x8: i2, in %x9: i2,
    in %x10: i2, in %x11: i2, in %x12: i2, in %x13: i2, in %x14: i2,
    in %x15: i2, in %x16: i2, in %x17: i2, in %x18: i2, in %x19: i2,
    in %m0: i2, in %m1: i2, out f: i40, out g: i2) {
  %c0_i38 = hw.constant 0 : i38
  %cat = comb.concat %x19, %x18, %x17, %x16, %x15, %x14, %x13, %x12, %x11, %x10,
                     %x9, %x8, %x7, %x6, %x5, %x4, %x3, %x2, %x1, %x0
      : i2, i2, i2, i2, i2, i2, i2, i2, i2, i2,
        i2, i2, i2, i2, i2, i2, i2, i2, i2, i2
  %mask = comb.concat %c0_i38, %m0 : i38, i2
  %res = synth.aig.and_inv %cat, %mask : i40
  %slice1 = comb.extract %cat from 2 : (i40) -> i2
  %res_slice = synth.aig.and_inv %slice1, %m1 : i2
  hw.output %res, %res_slice : i40, i2
}

// Verify chained `comb.extract` peeling and `comb.replicate` known-bit
// propagation: bit 1 of %pair is statically 0, so replicating it twice yields
// 2 known-zero bits and only 2 `synth.aig.and_inv` gates.
// CHECK-LABEL: hw.module @ChainedExtractAndReplicateKnownBits
// CHECK-COUNT-2: synth.aig.and_inv
// CHECK-NOT: synth.aig.and_inv
// CHECK: hw.output
hw.module @ChainedExtractAndReplicateKnownBits(in %x: i8, in %mask: i4, out f: i4) {
  %false = hw.constant false
  %ext1 = comb.extract %x from 2 : (i8) -> i4
  %ext2 = comb.extract %ext1 from 1 : (i4) -> i1
  %pair = comb.concat %false, %ext2 : i1, i1
  %rep = comb.replicate %pair : (i2) -> i4
  %res = synth.aig.and_inv %rep, %mask : i4
  hw.output %res : i4
}

