// RUN: circt-opt %s -canonicalize='top-down=true region-simplify=disabled' --allow-unregistered-dialect | FileCheck %s

func.func private @use_i10(%arg0: i10)

// CHECK-LABEL: @bailOnRecursiveOps
hw.module @bailOnRecursiveOps(in %a: i1, in %b: i1, out z0: i42, out z1: i1) {
  %c1_i42 = hw.constant 1 : i42
  %false = hw.constant false

  // CHECK: [[TMP:%.+]] = comb.add [[TMP]], %c1_i42 : i42
  %0 = comb.add %0, %c1_i42 : i42
  // CHECK: [[TMP:%.+]] = comb.sub [[TMP]], %c1_i42 : i42
  %1 = comb.sub %1, %c1_i42 : i42
  // CHECK: [[TMP:%.+]] = comb.mul [[TMP]], %c1_i42 : i42
  %2 = comb.mul %2, %c1_i42 : i42
  // CHECK: [[TMP:%.+]] = comb.shl [[TMP]], %c1_i42 : i42
  %3 = comb.shl %3, %c1_i42 : i42
  // CHECK: [[TMP:%.+]] = comb.shru [[TMP]], %c1_i42 : i42
  %4 = comb.shru %4, %c1_i42 : i42
  // CHECK: [[TMP:%.+]] = comb.shrs [[TMP]], %c1_i42 : i42
  %5 = comb.shrs %5, %c1_i42 : i42
  // CHECK: [[TMP:%.+]] = comb.and [[TMP]], %c1_i42 : i42
  %6 = comb.and %6, %c1_i42 : i42
  // CHECK: [[TMP:%.+]] = comb.or [[TMP]], %c1_i42 : i42
  %7 = comb.or %7, %c1_i42 : i42
  // CHECK: [[TMP:%.+]] = comb.xor [[TMP]], %c1_i42 : i42
  %8 = comb.xor %8, %c1_i42 : i42
  // CHECK: [[TMP:%.+]] = comb.extract [[TMP]] from 0 : (i42) -> i42
  %9 = comb.extract %9 from 0 : (i42) -> i42
  // CHECK: [[TMP:%.+]] = comb.concat [[TMP]] : i42
  %10 = comb.concat %10 : i42
  // CHECK: [[TMP:%.+]] = comb.icmp eq [[TMP]], %false : i1
  %11 = comb.icmp eq %11, %false : i1
  // CHECK: [[TMP:%.+]] = comb.divu [[TMP]], %c1_i42 : i42
  %12 = comb.divu %12, %c1_i42 : i42
  // CHECK: [[TMP:%.+]] = comb.divs [[TMP]], %c1_i42 : i42
  %13 = comb.divs %13, %c1_i42 : i42
  // CHECK: [[TMP:%.+]] = comb.modu [[TMP]], %c1_i42 : i42
  %14 = comb.modu %14, %c1_i42 : i42
  // CHECK: [[TMP:%.+]] = comb.mods [[TMP]], %c1_i42 : i42
  %15 = comb.mods %15, %c1_i42 : i42
  // CHECK: [[TMP:%.+]] = comb.mux %a, [[TMP]], [[TMP]] : i42
  %16 = comb.mux %a, %16, %16 : i42
  // CHECK: [[TMP:%.+]] = comb.mux [[TMP]], %a, %b : i1
  %17 = comb.mux %17, %a, %b : i1
  // CHECK: [[TMP:%.+]] = comb.parity [[TMP]] : i1
  %18 = comb.parity %18 : i1
  // CHECK: [[TMP:%.+]] = comb.replicate [[TMP]] : (i42) -> i42
  %19 = comb.replicate %19 : (i42) -> i42

  %z0 = comb.xor %0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %12, %13, %14, %15, %16, %19 : i42
  %z1 = comb.xor %11, %17, %18 : i1
  hw.output %z0, %z1 : i42, i1
}

// CHECK-LABEL: @narrowMux
hw.module @narrowMux(in %a: i8, in %b: i8, in %c: i1, out o: i4) {
// CHECK-NEXT: %0 = comb.extract %a from 1 : (i8) -> i4
// CHECK-NEXT: %1 = comb.extract %b from 1 : (i8) -> i4
// CHECK-NEXT: %2 = comb.mux %c, %0, %1 : i4
  %0 = comb.mux %c, %a, %b : i8
  %1 = comb.extract %0 from 1 : (i8) -> i4
  hw.output %1 : i4
}

// CHECK-LABEL: @muxConstantInputs
hw.module @muxConstantInputs(in %cond: i1, out o: i2) {
// CHECK-NEXT: %false = hw.constant false
// CHECK-NEXT: %0 = comb.concat %cond, %false : i1, i1
  %c0 = hw.constant 2 : i2
  %c1 = hw.constant 0 : i2
  %0 = comb.mux %cond, %c0, %c1 : i2
  hw.output %0 : i2
}

// CHECK-LABEL: @muxConstantInputs2
hw.module @muxConstantInputs2(in %cond: i1, out o: i2) {
// CHECK-NEXT: %false = hw.constant false
// CHECK-NEXT: %true = hw.constant true
// CHECK-NEXT: %0 = comb.xor %cond, %true : i1
// CHECK-NEXT: %1 = comb.concat %0, %false : i1, i1
  %c0 = hw.constant 0 : i2
  %c1 = hw.constant 2 : i2
  %0 = comb.mux %cond, %c0, %c1: i2
  hw.output %0 : i2
}

// CHECK-LABEL: @muxTF
hw.module @muxTF(in %cond: i1, out o: i1) {
// CHECK-NEXT: hw.output %cond
  %c0 = hw.constant 0 : i1
  %c1 = hw.constant 1 : i1
  %0 = comb.mux %cond, %c1, %c0: i1
  hw.output %0 : i1
}

// CHECK-LABEL: @muxConstantInputsNegated
hw.module @muxConstantInputsNegated(in %cond: i1, out o: i2) {
// CHECK-NEXT: %true = hw.constant true
// CHECK-NEXT: %0 = comb.xor %cond, %true : i1
// CHECK-NEXT: %1 = comb.concat %true, %0 : i1, i1
  %c0 = hw.constant 2 : i2
  %c1 = hw.constant 3 : i2
  %0 = comb.mux %cond, %c0, %c1: i2
  hw.output %0 : i2
}

// CHECK-LABEL: @notMux
hw.module @notMux(in %a: i4, in %b: i4, in %cond: i1, in %cond2: i1, out o: i4, out o2: i4) {
  // CHECK-NEXT: comb.mux bin %cond, %b, %a : i4
  %c1 = hw.constant 1 : i1
  %0 = comb.xor %cond, %c1 : i1
  %1 = comb.mux bin %0, %a, %b : i4

  // CHECK-NEXT: %1 = comb.and %cond, %cond2 : i1
  // CHECK-NEXT: %2 = comb.mux %1, %b, %a : i4
  %2 = comb.xor %cond2, %c1 : i1
  %3 = comb.or %0, %2 : i1
  %4 = comb.mux %3, %a, %b : i4

  hw.output %1, %4 : i4, i4
}

// mux(a, 0, 1) -> ~a
// CHECK-LABEL: @notMuxResult
hw.module @notMuxResult(in %a: i1, out o: i1) {
  // CHECK-NEXT: %true = hw.constant true
  // CHECK-NEXT: %0 = comb.xor %a, %true : i1
  // CHECK-NEXT: hw.output %0
  %c0 = hw.constant 0 : i1
  %c1 = hw.constant 1 : i1
  %0 = comb.mux %a, %c0, %c1 : i1
  hw.output %0 : i1
}

// mux(a, 0, b) -> and(~a, b)
// CHECK-LABEL: @muxSingleBitConstantInputs
hw.module @muxSingleBitConstantInputs(in %a: i1, in %b: i1, out o: i1) {
  // CHECK-NEXT: %true = hw.constant true
  // CHECK-NEXT: %0 = comb.xor %a, %true : i1
  // CHECK-NEXT: %1 = comb.and %0, %b : i1
  // CHECK-NEXT: hw.output %1
  %c0 = hw.constant 0 : i1
  %0 = comb.mux %a, %c0, %b : i1
  hw.output %0 : i1
}

// mux(a, 1, b) -> or(a, b)
// CHECK-LABEL: @muxSingleBitConstantInputs2
hw.module @muxSingleBitConstantInputs2(in %a: i1, in %b: i1, out o: i1) {
  // CHECK-NEXT: %0 = comb.or %a, %b : i1
  // CHECK-NEXT: hw.output %0
  %c0 = hw.constant 1 : i1
  %0 = comb.mux %a, %c0, %b : i1
  hw.output %0 : i1
}

// mux(a, b, 0) -> and(a, b)
// CHECK-LABEL: @muxSingleBitConstantInputs3
hw.module @muxSingleBitConstantInputs3(in %a: i1, in %b: i1, out o: i1) {
  // CHECK-NEXT: %0 = comb.and %a, %b : i1
  // CHECK-NEXT: hw.output %0
  %c0 = hw.constant 0 : i1
  %0 = comb.mux %a, %b, %c0 : i1
  hw.output %0 : i1
}

// mux(a, b, 1) -> or(~a, b)
// CHECK-LABEL: @muxSingleBitConstantInputs4
hw.module @muxSingleBitConstantInputs4(in %cond: i1, in %arg0 : i1, out o: i1) {
  // CHECK-NEXT: %true = hw.constant true
  // CHECK-NEXT: %0 = comb.xor %cond, %true : i1
  // CHECK-NEXT: %1 = comb.or %0, %arg0 : i1
  // CHECK-NEXT: hw.output %1
  %c0 = hw.constant 1 : i1
  %0 = comb.mux %cond, %arg0, %c0 : i1
  hw.output %0 : i1
}


// CHECK-LABEL: @notNot
hw.module @notNot(in %a: i1, out o: i1) {
// CHECK-NEXT: hw.output %a
  %c1 = hw.constant 1 : i1
  %0 = comb.xor %a, %c1 : i1
  %1 = comb.xor %0, %c1 : i1
  hw.output %1 : i1
}


// CHECK-LABEL: @andCancel
hw.module @andCancel(in %a: i4, in %b : i4, out o1: i4, out o2: i4) {
// CHECK-NEXT: hw.constant 0 : i4
// CHECK-NEXT: hw.output %c0_i4, %c0_i4 : i4, i4
  %c1 = hw.constant 15 : i4
  %anot = comb.xor %a, %c1 : i4
  %1 = comb.and %a, %anot : i4
  %2 = comb.and %b, %a, %b, %anot, %b : i4
  hw.output %1, %2 : i4, i4
}


// CHECK-LABEL: hw.module @idempotentDeduped1
hw.module @idempotentDeduped1(in %arg0 : i7, in %arg1 : i7, out resAnd: i7, out resOr: i7) {
// CHECK-NEXT:    %0 = comb.and %arg0, %arg1 : i7
// CHECK-NEXT:    %1 = comb.or %arg0, %arg1 : i7
// CHECK-NEXT:    hw.output %0, %1 : i7, i7
  %0 = comb.and %arg0    : i7
  %1 = comb.and %0, %arg1 : i7
  %2 = comb.or %arg0    : i7
  %3 = comb.or %0, %arg1 : i7
  hw.output %1, %3 : i7, i7
}

// CHECK-LABEL: hw.module @idempotentDeduped2
hw.module @idempotentDeduped2(in %arg0 : i7, in %arg1 : i7, out resAnd: i7, out resOr: i7) {
// CHECK-NEXT:    %0 = comb.and %arg0, %arg1 : i7
// CHECK-NEXT:    %1 = comb.or %arg0, %arg1 : i7
// CHECK-NEXT:    hw.output %0, %1 : i7, i7
  %0 = comb.and %arg0, %arg0 : i7
  %1 = comb.and %0, %arg1 : i7
  %2 = comb.or %arg0, %arg0 : i7
  %3 = comb.or %0, %arg1 : i7
  hw.output %1, %3 : i7, i7
}

// CHECK-LABEL: hw.module @dedupLong
hw.module @dedupLong(in %arg0 : i7, in %arg1 : i7, in %arg2: i7, out resAnd: i7, out resOr: i7) {
// CHECK-NEXT:    %0 = comb.and %arg0, %arg1, %arg2 : i7
// CHECK-NEXT:    %1 = comb.or %arg0, %arg1, %arg2 : i7
// CHECK-NEXT:    hw.output %0, %1 : i7, i7
  %0 = comb.and %arg0, %arg1, %arg2, %arg0 : i7
  %1 = comb.or %arg0, %arg1, %arg2, %arg0 : i7
  hw.output %0, %1 : i7, i7
}

// CHECK-LABEL: @extractNested
hw.module @extractNested(in %0: i5, out o1 : i1) {
// Multiple layers of nested extract is a weak evidence that the cannonicalization
// operates recursively.
// CHECK-NEXT: %1 = comb.extract %0 from 4 : (i5) -> i1
  %1 = comb.extract %0 from 1 : (i5) -> i4
  %2 = comb.extract %1 from 2 : (i4) -> i2
  %3 = comb.extract %2 from 1 : (i2) -> i1
  hw.output %3 : i1
}

// CHECK-LABEL: @flattenMuxTrue
hw.module @flattenMuxTrue(in %arg0 : i1, in %arg1 : i8, in %arg2: i8, in %arg3: i8, in %arg4 : i8, out o1 : i8) {
// CHECK-NEXT:    [[RET:%[0-9]+]] = comb.mux %arg0, %arg1, %arg4
// CHECK-NEXT:    hw.output [[RET]]
  %0 = comb.mux %arg0, %arg1, %arg2 : i8
  %1 = comb.mux %arg0, %0   , %arg3 : i8
  %2 = comb.mux %arg0, %1   , %arg4 : i8
  hw.output %2 : i8
}

// CHECK-LABEL: @flattenMuxFalse
hw.module @flattenMuxFalse(in %arg0 : i1, in %arg1 : i8, in %arg2: i8, in %arg3: i8, in %arg4 : i8, out o1 : i8) {
// CHECK-NEXT:    [[RET:%[0-9]+]] = comb.mux %arg0, %arg4, %arg2
// CHECK-NEXT:    hw.output [[RET]]
  %0 = comb.mux %arg0, %arg1, %arg2 : i8
  %1 = comb.mux %arg0, %arg3, %0    : i8
  %2 = comb.mux %arg0, %arg4, %1    : i8
  hw.output %2 : i8
}

// CHECK-LABEL: @flattenMuxMixed
hw.module @flattenMuxMixed(in %arg0 : i1, in %arg1 : i8, in %arg2: i8, in %arg3: i8, in %arg4 : i8, out o1 : i8) {
// CHECK-NEXT:    [[RET:%[0-9]+]] = comb.mux %arg0, %arg1, %arg4
// CHECK-NEXT:    hw.output [[RET]]
  %0 = comb.mux %arg0, %arg1, %arg2 : i8
  %1 = comb.mux %arg0, %arg3, %arg4 : i8
  %2 = comb.mux %arg0, %0   , %1    : i8
  hw.output %2 : i8
}

// CHECK-LABEL: @flattenNotOnDifferentCond
hw.module @flattenNotOnDifferentCond(in %arg0 : i1, in %arg1 : i1, in %arg2: i1,
 in %arg3: i8, in %arg4 : i8, in %arg5: i8, in %arg6: i8,
 out o1 : i8) {
// CHECK-NEXT:    %0 = comb.mux %arg0, %arg3, %arg4 : i8
// CHECK-NEXT:    %1 = comb.mux %arg1, %0, %arg5 : i8
// CHECK-NEXT:    %2 = comb.mux %arg2, %1, %arg6 : i8
// CHECK-NEXT:    hw.output %2 : i8
  %0 = comb.mux %arg0, %arg3, %arg4 : i8
  %1 = comb.mux %arg1, %0,    %arg5 : i8
  %2 = comb.mux %arg2, %1,    %arg6 : i8
  hw.output %2 : i8
}

// CHECK-LABEL: @subCst
hw.module @subCst(in %a: i4, out o1: i4) {
// CHECK-NEXT: %c-4_i4 = hw.constant -4 : i4
// CHECK-NEXT: %0 = comb.add %a, %c-4_i4 : i4
  %c1 = hw.constant 4 : i4
  %b = comb.sub %a, %c1 : i4
  hw.output %b : i4
}

// CHECK-LABEL: @addConstAndConst
hw.module @addConstAndConst(in %a: i4, out o1: i4, out o2: i4) {
// CHECK: %c3_i4 = hw.constant 3 : i4
// CHECK: [[RESULT:%.+]] = comb.add %a, %c3_i4 : i4
// CHECK: hw.output [[RESULT]]
  %c1 = hw.constant 1 : i4
  %c2 = hw.constant 2 : i4
  %b = comb.add %a, %c1 : i4
  %c = comb.add %b, %c2 : i4
  hw.output %c, %b : i4, i4
}

// Validates that when there is a matching suffix, and prefix, both of them are removed
// appropriately, and strips of an unnecessary Cat where possible.
// CHECK-LABEL: hw.module @compareStrengthReductionRemoveSuffixAndPrefix
// CHECK-NEXT:    [[RES:%[0-9]+]] = comb.icmp uge %arg0, %arg1 : i9
// CHECK-NEXT:    hw.output [[RES]] : i1
hw.module @compareStrengthReductionRemoveSuffixAndPrefix(in %arg0 : i9, in %arg1 : i9, out o : i1) {
  %0 = comb.concat %arg0, %arg0, %arg1 : i9, i9, i9
  %1 = comb.concat %arg0, %arg1, %arg1 : i9, i9, i9
  %2 = comb.icmp uge %0, %1 : i27
  hw.output %2 : i1
}

// Validates that comparison strength reduction will retain the concatenation operator
// when there is >1 elements left in one of them, and doens't spuriously remove all non-matching
// suffices
// CHECK-LABEL: hw.module @compareStrengthReductionRetainCat
// CHECK-NEXT:    [[ARG0:%[0-9]+]] = comb.concat %arg0, %arg1 : i9, i9
// CHECK-NEXT:    [[ARG1:%[0-9]+]] = comb.concat %arg1, %arg0 : i9, i9
// CHECK-NEXT:    [[RES:%[0-9]+]] = comb.icmp uge [[ARG0]], [[ARG1]] : i18
// CHECK-NEXT:    hw.output [[RES]] : i1
hw.module @compareStrengthReductionRetainCat(in %arg0 : i9, in %arg1 : i9, out o : i1) {
  %0 = comb.concat %arg0, %arg0, %arg1 : i9, i9, i9
  %1 = comb.concat %arg0, %arg1, %arg0 : i9, i9, i9
  %2 = comb.icmp uge %0, %1 : i27
  hw.output %2 : i1
}

// Validates that narrowing signed comparisons without stripping the common suffix
// must not pad an additional sign bit.
// CHECK-LABEL: hw.module @compareStrengthSignedCommonSuffix
// CHECK-NEXT:    [[ARG0:%[0-9]+]] = comb.replicate %arg0 : (i9) -> i18
// CHECK-NEXT:    [[ARG1:%[0-9]+]] = comb.replicate %arg1 : (i9) -> i18
// CHECK-NEXT:    [[RES:%[0-9]+]] = comb.icmp sge [[ARG0]], [[ARG1]] : i18
// CHECK-NEXT:    hw.output [[RES]] : i1
hw.module @compareStrengthSignedCommonSuffix(in %arg0 : i9, in %arg1 : i9, out o : i1) {
  %0 = comb.concat %arg0, %arg0, %arg1 : i9, i9, i9
  %1 = comb.replicate %arg1 : (i9) -> i27
  %2 = comb.icmp sge %0, %1 : i27
  hw.output %2 : i1
}

// Validates that narrowing signed comparisons that strips of the common suffix
// must add the sign-bit.
// CHECK-LABEL: hw.module @compareStrengthSignedCommonPrefix
// CHECK-NEXT:    [[SIGNBIT:%[0-9]+]] = comb.extract %arg0 from 2 : (i3) -> i1
// CHECK-NEXT:    [[ARG1:%[0-9]+]] = comb.concat [[SIGNBIT]], %arg1 : i1, i9
// CHECK-NEXT:    [[ARG2:%[0-9]+]] = comb.concat [[SIGNBIT]], %arg2 : i1, i9
// CHECK-NEXT:    [[RES:%[0-9]+]] = comb.icmp sge [[ARG1]], [[ARG2]] : i10
// CHECK-NEXT:    hw.output [[RES]] : i1
hw.module @compareStrengthSignedCommonPrefix(in %arg0 : i3, in %arg1 : i9, in %arg2: i9, out o : i1) {
  %0 = comb.concat %arg0, %arg1 : i3, i9
  %1 = comb.concat %arg0, %arg2 : i3, i9
  %2 = comb.icmp sge %0, %1 : i12
  hw.output %2 : i1
}

// Validates that narrowing signed comparisons that strips of the common suffix
// must add the sign-bit. The sign bit if the leading common element has a length of 1.
// CHECK-LABEL: hw.module @compareStrengthSignedCommonPrefixNoExtract
// CHECK-NEXT:    [[ARG1:%[0-9]+]] = comb.concat %arg0, %arg2 : i1, i9
// CHECK-NEXT:    [[ARG2:%[0-9]+]] = comb.concat %arg0, %arg3 : i1, i9
// CHECK-NEXT:    [[RES:%[0-9]+]] = comb.icmp sge [[ARG1]], [[ARG2]] : i10
// CHECK-NEXT:    hw.output [[RES]] : i1
hw.module @compareStrengthSignedCommonPrefixNoExtract(in %arg0 : i1, in %arg1 : i3, in %arg2: i9, in %arg3: i9, out o : i1) {
  %0 = comb.concat %arg0, %arg1, %arg2 : i1, i3, i9
  %1 = comb.concat %arg0, %arg1, %arg3 : i1, i3, i9
  %2 = comb.icmp sge %0, %1 : i13
  hw.output %2 : i1
}

// Validates that cmp(concat(..), concat(...)) that should be simplified to true
// are indeed so.
// CHECK-LABEL: hw.module @compareConcatEliminationTrueCases
// CHECK-NEXT:    %true = hw.constant true
// CHECK-NEXT:    hw.output %true : i1
hw.module @compareConcatEliminationTrueCases(in %arg0 : i4, in %arg1 : i9, in %arg2: i7, out o : i1) {
  %0 = comb.concat %arg0, %arg1, %arg2 : i4, i9, i7
  %1 = comb.concat %arg0, %arg1, %arg2 : i4, i9, i7
  %2 = comb.icmp sle %0, %1 : i20
  %3 = comb.icmp sge %0, %1 : i20
  %4 = comb.icmp ule %0, %1 : i20
  %5 = comb.icmp uge %0, %1 : i20
  %6 = comb.icmp  eq %0, %1 : i20
  %o = comb.and %2, %3, %4, %5, %6 : i1
  hw.output %o : i1
}

// Validates cases of cmp(concat(..), concat(...)) that should be simplified to false
// are indeed so.
// CHECK-LABEL: hw.module @compareConcatEliminationFalseCases
// CHECK-NEXT:    %false = hw.constant false
// CHECK-NEXT:    hw.output %false : i1
hw.module @compareConcatEliminationFalseCases(in %arg0 : i4, in %arg1 : i9, in %arg2: i7, out o : i1) {
  %0 = comb.concat %arg0, %arg1, %arg2 : i4, i9, i7
  %1 = comb.concat %arg0, %arg1, %arg2 : i4, i9, i7
  %2 = comb.icmp slt %0, %1 : i20
  %3 = comb.icmp sgt %0, %1 : i20
  %4 = comb.icmp ult %0, %1 : i20
  %5 = comb.icmp ugt %0, %1 : i20
  %6 = comb.icmp  ne %0, %1 : i20
  %o = comb.or %2, %3, %4, %5, %6 : i1
  hw.output %o : i1
}

// CHECK-LABEL: @compareExtractFold
hw.module @compareExtractFold(in %arg0 : i8, out o1: i1, out o2: i1, out o3: i1) {
  // x > 0b00000011 -> extract(x, 2..8) != 0b000000
  %c3_i8 = hw.constant 3 : i8
  %0 = comb.icmp ugt %arg0, %c3_i8 : i8
  // CHECK: %0 = comb.extract %arg0 from 2 : (i8) -> i6
  // CHECK: %1 = comb.icmp ne %0, %c0_i6 : i6 

  // x < 0b11000000 -> extract(x, 6..8) != 0b11
  %c192_i8 = hw.constant 192 : i8
  %1 = comb.icmp ult %arg0, %c192_i8 : i8
  // CHECK: %2 = comb.extract %arg0 from 6 : (i8) -> i2
  // CHECK: %3 = comb.icmp ne %2, %c-1_i2 : i2

  // The following used to be erroneously folded to `%arg0`.
  %c0_i2 = hw.constant 0 : i2
  %2 = comb.concat %c0_i2, %arg0 : i2, i8
  %c768_i10 = hw.constant 768 : i10
  %3 = comb.icmp ult %2, %c768_i10 : i10

  // CHECK: hw.output %1, %3, %true :
  hw.output %0, %1, %3 : i1, i1, i1
}


// Validates that extract(cat(a, b, c)) -> cat(b, c) when it aligns with the exact elements, or simply
// a when it is a single full element.
// CHECK-LABEL: hw.module @extractCatAlignWithExactElements
hw.module @extractCatAlignWithExactElements(in %arg0 : i8, in %arg1 : i9, in %arg2: i10, out o1 : i17, out o2: i19, out o3: i9, out o4: i10) {
  %0 = comb.concat %arg0, %arg1, %arg2 : i8, i9, i10

  // CHECK-NEXT:    [[R0:%.+]] = comb.concat %arg0, %arg1
  %1 = comb.extract %0 from 10 : (i27) -> i17

  // CHECK-NEXT:    [[R1:%.+]] = comb.concat %arg1, %arg2
  %2 = comb.extract %0 from 0 : (i27) -> i19
  %3 = comb.extract %0 from 10 : (i27) -> i9
  %4 = comb.extract %0 from 0 : (i27) -> i10

  // CHECK-NEXT:    hw.output [[R0]], [[R1]], %arg1, %arg2
  hw.output %1, %2, %3, %4 : i17, i19, i9, i10
}

// Validates that extract(cat(a, b, c)) -> cat(extract(b)) when it matches only on a single
// partial element
// CHECK-LABEL: hw.module @extractCatOnSinglePartialElement
hw.module @extractCatOnSinglePartialElement(in %arg0 : i8, in %arg1 : i9, in %arg2: i10, out o1 : i1, out o2: i1, out o3: i1, out o4: i1) {
  %0 = comb.concat %arg0, %arg1, %arg2 : i8, i9, i10

  // From the first bit position
  // CHECK-NEXT:    [[R0:%.+]] = comb.extract %arg2 from 0 : (i10) -> i1
  %1 = comb.extract %0 from 0 : (i27) -> i1

  // From the last bit position
  // CHECK-NEXT:    [[R1:%.+]] = comb.extract %arg2 from 9 : (i10) -> i1
  %2 = comb.extract %0 from 9 : (i27) -> i1

  // From some middling position
  // CHECK-NEXT:    [[R2:%.+]] = comb.extract %arg2 from 5 : (i10) -> i1
  %3 = comb.extract %0 from 5 : (i27) -> i1

  // From the first bit position on non-first element.
  // CHECK-NEXT:    [[R3:%.]] = comb.extract %arg1 from 0 : (i9) -> i1
  %4 = comb.extract %0 from 10 : (i27) -> i1

  // CHECK-NEXT:    hw.output [[R0]], [[R1]], [[R2]], [[R3]]
  hw.output %1, %2, %3, %4 : i1, i1, i1, i1
}

// Validates that extract(cat(a, b, c)) -> cat(extract(..), .., extract(..))
// containing a mix of full elements and extract elements.
// A few things to look out here:
// - extract is only inserted at elements that require it
// - no zero-elements introduced
// - the order of the elements are correct.
// CHECK-LABEL: hw.module @extractCatOnMultiplePartialElements
hw.module @extractCatOnMultiplePartialElements(in %arg0 : i8, in %arg1 : i9, in %arg2: i10, out o1 : i11, out o2 : i5) {
  %0 = comb.concat %arg0, %arg1, %arg2 : i8, i9, i10

  // Part of arg0, all of arg1, part of arg2
  // CHECK-NEXT: [[FROMARG2:%.+]] = comb.extract %arg2 from 9 : (i10) -> i1
  // CHECK-NEXT: [[FROMARG0:%.+]] = comb.extract %arg0 from 0 : (i8) -> i1
  // CHECK-NEXT: [[RESULT1:%.+]] = comb.concat [[FROMARG0]], %arg1, [[FROMARG2]] : i1, i9, i1
  %1 = comb.extract %0 from 9 : (i27) -> i11

  // Part of arg1 and part of arg2
  // CHECK-NEXT: [[FROMARG2:%.+]] = comb.extract %arg2 from 9 : (i10) -> i1
  // CHECK-NEXT: [[FROMARG1:%.+]] = comb.extract %arg1 from 0 : (i9) -> i4
  // CHECK-NEXT: [[RESULT2:%.+]] = comb.concat [[FROMARG1]], [[FROMARG2]] : i4, i1
  %2 = comb.extract %0 from 9 : (i27) -> i5

  // CHECK-NEXT: hw.output [[RESULT1:%.+]], [[RESULT2:%.+]]
  hw.output %1, %2 : i11, i5
}

// Validates that addition narrows the operand widths to the width of the
// single extract usage.
// CHECK-LABEL: hw.module @narrowAdditionSingleExtractUse
hw.module @narrowAdditionSingleExtractUse(in %x: i8, in %y: i8, out z1: i6) {
  // CHECK-NEXT: [[RX:%.+]] = comb.extract %x from 0 : (i8) -> i6
  // CHECK-NEXT: [[RY:%.+]] = comb.extract %y from 0 : (i8) -> i6
  // CHECK-NEXT: [[RESULT:%.+]] = comb.add [[RX]], [[RY]] : i6
  // CHECK-NEXT: hw.output [[RESULT]]

  %false = hw.constant false
  %0 = comb.concat %false, %x : i1, i8
  %1 = comb.concat %false, %y : i1, i8
  %2 = comb.add %0, %1 : i9
  %3 = comb.extract %2 from 0 : (i9) -> i6
  hw.output %3 : i6
}

// Validates that addition narrows to the element itself without an extract
// where possible.
// CHECK-LABEL: hw.module @narrowAdditionToDirectAddition
hw.module @narrowAdditionToDirectAddition(in %x: i8, in %y: i8, out z1: i8) {
  // CHECK-NEXT: [[RESULT:%.+]] = comb.add %x, %y : i8
  // CHECK-NEXT: hw.output [[RESULT]]

  %false = hw.constant false
  %0 = comb.concat %x, %x : i8, i8
  %1 = comb.concat %y, %y : i8, i8
  %2 = comb.add %0, %1 : i16
  %3 = comb.extract %2 from 0 : (i16) -> i8
  hw.output %3 : i8
}

// Validates that narrowing preserves the two-state attribute.
// CHECK-LABEL: hw.module @narrowAdditionToDirectAdditionTwoState
hw.module @narrowAdditionToDirectAdditionTwoState(in %x: i8, in %y: i8, out z1: i8) {
  // CHECK-NEXT: [[RESULT:%.+]] = comb.add bin %x, %y : i8
  // CHECK-NEXT: hw.output [[RESULT]]

  %false = hw.constant false
  %0 = comb.concat %x, %x : i8, i8
  %1 = comb.concat %y, %y : i8, i8
  %2 = comb.add bin %0, %1 : i16
  %3 = comb.extract %2 from 0 : (i16) -> i8
  hw.output %3 : i8
}

// Validates that addition narrow to the widest extract
// CHECK-LABEL: hw.module @narrowAdditionToWidestExtract
hw.module @narrowAdditionToWidestExtract(in %x: i8, in %y: i8, out z1: i3, out z2: i4) {
  // CHECK-NEXT: [[RX:%.+]] = comb.extract %x from 0 : (i8) -> i4
  // CHECK-NEXT: [[RY:%.+]] = comb.extract %y from 0 : (i8) -> i4
  // CHECK-NEXT: [[RESULT2:%.+]] = comb.add [[RX]], [[RY]] : i4
  // CHECK-NEXT: [[RESULT1:%.+]] = comb.extract [[RESULT2]] from 0 : (i4) -> i3
  // CHECK-NEXT: hw.output [[RESULT1]], [[RESULT2]]

  %0 = comb.concat %x, %x : i8, i8
  %1 = comb.concat %y, %y : i8, i8
  %2 = comb.add %0, %1 : i16
  %3 = comb.extract %2 from 0 : (i16) -> i3
  %4 = comb.extract %2 from 0 : (i16) -> i4
  hw.output %3, %4 : i3, i4
}

// Validates that addition narrow to the widest extract
// CHECK-LABEL: hw.module @narrowAdditionStripLeadingZero
hw.module @narrowAdditionStripLeadingZero(in %x: i8, in %y: i8, out z: i8) {
  // CHECK-NEXT: [[RESULT:%.+]] = comb.add %x, %y : i8
  // CHECK-NEXT: hw.output [[RESULT]]

  %false = hw.constant false
  %0 = comb.concat %false, %x : i1, i8
  %1 = comb.concat %false, %y : i1, i8
  %2 = comb.add %0, %1 : i9
  %3 = comb.extract %2 from 0 : (i9) -> i8
  hw.output %3 : i8
}

// Validates that addition narrowing does not happen when the width of the
// largest use is as wide as the addition result itself.
// CHECK-LABEL: hw.module @narrowAdditionRetainOriginal
hw.module @narrowAdditionRetainOriginal(in %x: i8, in %y: i8, out z0: i9, out z1: i8) {
  // CHECK-NEXT: false = hw.constant false
  // CHECK-NEXT: %0 = comb.concat %false, %x : i1, i8
  // CHECK-NEXT: %1 = comb.concat %false, %y : i1, i8
  // CHECK-NEXT: %2 = comb.add %0, %1 : i9
  // CHECK-NEXT: %3 = comb.extract %2 from 0 : (i9) -> i8
  // CHECK-NEXT: hw.output %2, %3 : i9, i8

  %false = hw.constant false
  %0 = comb.concat %false, %x : i1, i8
  %1 = comb.concat %false, %y : i1, i8
  %2 = comb.add %0, %1 : i9
  %3 = comb.extract %2 from 0 : (i9) -> i8
  hw.output %2, %3 : i9, i8
}

// Validates that addition narrowing retains the lower bits when not extracting from
// zero.
// CHECK-LABEL: hw.module @narrowAdditionExtractFromNoneZero
hw.module @narrowAdditionExtractFromNoneZero(in %x: i8, in %y: i8, out z0: i4) {
  // CHECK-NEXT: [[RX:%.+]] = comb.extract %x from 0 : (i8) -> i5
  // CHECK-NEXT: [[RY:%.+]] = comb.extract %y from 0 : (i8) -> i5
  // CHECK-NEXT: [[ADD:%.+]] = comb.add [[RX]], [[RY]] : i5
  // CHECK-NEXT: [[RET:%.+]] = comb.extract [[ADD]] from 1 : (i5) -> i4
  // CHECK-NEXT: hw.output [[RET]]

  %0 = comb.add %x, %y : i8
  %1 = comb.extract %0 from 1 : (i8) -> i4
  hw.output %1 : i4
}

// Validates that subtraction narrowing retains the lower bits when not extracting from
// zero.
// CHECK-LABEL: hw.module @narrowSubExtractFromNoneZero
hw.module @narrowSubExtractFromNoneZero(in %x: i8, in %y: i8, out z0: i4) {
  // CHECK-NEXT: [[RX:%.+]] = comb.extract %x from 0 : (i8) -> i5
  // CHECK-NEXT: [[RY:%.+]] = comb.extract %y from 0 : (i8) -> i5
  // CHECK-NEXT: [[ADD:%.+]] = comb.sub [[RX]], [[RY]] : i5
  // CHECK-NEXT: [[RET:%.+]] = comb.extract [[ADD]] from 1 : (i5) -> i4
  // CHECK-NEXT: hw.output [[RET]]

  %0 = comb.sub %x, %y : i8
  %1 = comb.extract %0 from 1 : (i8) -> i4
  hw.output %1 : i4
}

// Narrow trailing bits of comb.add when the unused low bits cannot carry into
// the lowest demanded bit.
// CHECK-LABEL: hw.module @narrowAddTrailingZerosConstant(
// CHECK-DAG:     %[[FALSE:.+]] = hw.constant false
// CHECK-DAG:     %[[C1:.+]] = hw.constant 1 : i25
// CHECK-NEXT:    %[[X_HI:.+]] = comb.extract %x from 3 : (i27) -> i24
// CHECK-NEXT:    %[[LHS:.+]] = comb.concat %[[FALSE]], %[[X_HI]] : i1, i24
// CHECK-NEXT:    %[[ADD:.+]] = comb.add %[[LHS]], %[[C1]] : i25
// CHECK-NEXT:    hw.output %[[ADD]] : i25
hw.module @narrowAddTrailingZerosConstant(in %x: i27, out o: i25) {
  %false = hw.constant false
  %c8_i28 = hw.constant 8 : i28
  %lhs = comb.concat %false, %x : i1, i27
  %add = comb.add %lhs, %c8_i28 : i28
  %res = comb.extract %add from 3 : (i28) -> i25
  hw.output %res : i25
}

// Narrow both upper and trailing bits of comb.add across multiple extract users
// and preserve twoState (bin).
// CHECK-LABEL: hw.module @narrowAddTrailingZerosMultiExtractTwoState(
// CHECK-DAG:     %[[FALSE:.+]] = hw.constant false
// CHECK-DAG:     %[[X_SLICE:.+]] = comb.extract %x from 3 : (i16) -> i9
// CHECK-DAG:     %[[Y_SLICE:.+]] = comb.extract %y from 0 : (i12) -> i8
// CHECK-DAG:     %[[RHS_SLICE:.+]] = comb.concat %[[Y_SLICE]], %[[FALSE]] : i8, i1
// CHECK-NEXT:    %[[ADD:.+]] = comb.add bin %[[X_SLICE]], %[[RHS_SLICE]] : i9
// CHECK-NEXT:    %[[E0:.+]] = comb.extract %[[ADD]] from 0 : (i9) -> i4
// CHECK-NEXT:    %[[E1:.+]] = comb.extract %[[ADD]] from 3 : (i9) -> i6
// CHECK-NEXT:    hw.output %[[E0]], %[[E1]] : i4, i6
hw.module @narrowAddTrailingZerosMultiExtractTwoState(in %x: i16, in %y: i12, out o0: i4, out o1: i6) {
  %c0_i4 = hw.constant 0 : i4
  %rhs = comb.concat %y, %c0_i4 : i12, i4
  %add = comb.add bin %x, %rhs : i16
  %e0 = comb.extract %add from 3 : (i16) -> i4
  %e1 = comb.extract %add from 6 : (i16) -> i6
  hw.output %e0, %e1 : i4, i6
}

// Narrow trailing bits of comb.add when multiple operands have non-zero low
// bits whose maximum possible sum (2 + 1 = 3 < 8) still fits without carrying
// into bit 3.
// CHECK-LABEL: hw.module @narrowAddBoundedLowBitsSum(
// CHECK-NEXT:    %[[ADD:.+]] = comb.add %x, %y : i13
// CHECK-NEXT:    hw.output %[[ADD]] : i13
hw.module @narrowAddBoundedLowBitsSum(in %x: i13, in %y: i13, in %s: i1, in %t: i1, out o: i13) {
  %false = hw.constant false
  %c0_i2 = hw.constant 0 : i2
  %lhs = comb.concat %x, %false, %s, %false : i13, i1, i1, i1
  %rhs = comb.concat %y, %c0_i2, %t : i13, i2, i1
  %add = comb.add %lhs, %rhs : i16
  %res = comb.extract %add from 3 : (i16) -> i13
  hw.output %res : i13
}

// Negative test: when trailing zeros cover fewer bits than the lowest demanded
// bit (3 < 4), bit 3 can still carry into bit 4 and must not be dropped.
// CHECK-LABEL: hw.module @narrowAddPartialTrailingZerosNegative(
// CHECK-NEXT:    %[[C0:.+]] = hw.constant 0 : i3
// CHECK-NEXT:    %[[RHS:.+]] = comb.concat %y, %[[C0]] : i13, i3
// CHECK-NEXT:    %[[ADD:.+]] = comb.add %x, %[[RHS]] : i16
// CHECK-NEXT:    %[[RES:.+]] = comb.extract %[[ADD]] from 4 : (i16) -> i12
// CHECK-NEXT:    hw.output %[[RES]] : i12
hw.module @narrowAddPartialTrailingZerosNegative(in %x: i16, in %y: i13, out o: i12) {
  %c0_i3 = hw.constant 0 : i3
  %rhs = comb.concat %y, %c0_i3 : i13, i3
  %add = comb.add %x, %rhs : i16
  %res = comb.extract %add from 4 : (i16) -> i12
  hw.output %res : i12
}

// Negative test: variadic 3-input add where two operands have unknown low bits
// can still carry into bit 3 even if the third operand's low bits are zero.
// CHECK-LABEL: hw.module @narrowAddVariadicOverflowLowBitsNegative(
// CHECK-NEXT:    %[[C8:.+]] = hw.constant 8 : i16
// CHECK-NEXT:    %[[ADD:.+]] = comb.add %x, %y, %[[C8]] : i16
// CHECK-NEXT:    %[[RES:.+]] = comb.extract %[[ADD]] from 3 : (i16) -> i13
// CHECK-NEXT:    hw.output %[[RES]] : i13
hw.module @narrowAddVariadicOverflowLowBitsNegative(in %x: i16, in %y: i16, out o: i13) {
  %c8_i16 = hw.constant 8 : i16
  %add = comb.add %x, %y, %c8_i16 : i16
  %res = comb.extract %add from 3 : (i16) -> i13
  hw.output %res : i13
}

// Narrow trailing bits of comb.sub when rhs has known-zero low bits (cannot
// borrow from bit 3).
// CHECK-LABEL: hw.module @narrowSubRhsTrailingZeros(
// CHECK-NEXT:    %[[X_HI:.+]] = comb.extract %x from 3 : (i16) -> i13
// CHECK-NEXT:    %[[SUB:.+]] = comb.sub %[[X_HI]], %y : i13
// CHECK-NEXT:    hw.output %[[SUB]] : i13
hw.module @narrowSubRhsTrailingZeros(in %x: i16, in %y: i13, out o: i13) {
  %c0_i3 = hw.constant 0 : i3
  %rhs = comb.concat %y, %c0_i3 : i13, i3
  %sub = comb.sub %x, %rhs : i16
  %res = comb.extract %sub from 3 : (i16) -> i13
  hw.output %res : i13
}

// Narrow both upper and trailing bits of comb.sub when lhs has known-one low
// bits (cannot borrow from bit 3) across multiple extract users and preserve
// twoState (bin).
// CHECK-LABEL: hw.module @narrowSubLhsTrailingOnesMultiExtractTwoState(
// CHECK-DAG:     %[[TRUE:.+]] = hw.constant true
// CHECK-DAG:     %[[X_SLICE:.+]] = comb.extract %x from 0 : (i12) -> i8
// CHECK-DAG:     %[[LHS_SLICE:.+]] = comb.concat %[[X_SLICE]], %[[TRUE]] : i8, i1
// CHECK-DAG:     %[[Y_SLICE:.+]] = comb.extract %y from 3 : (i16) -> i9
// CHECK-NEXT:    %[[SUB:.+]] = comb.sub bin %[[LHS_SLICE]], %[[Y_SLICE]] : i9
// CHECK-NEXT:    %[[E0:.+]] = comb.extract %[[SUB]] from 0 : (i9) -> i4
// CHECK-NEXT:    %[[E1:.+]] = comb.extract %[[SUB]] from 3 : (i9) -> i6
// CHECK-NEXT:    hw.output %[[E0]], %[[E1]] : i4, i6
hw.module @narrowSubLhsTrailingOnesMultiExtractTwoState(in %x: i12, in %y: i16, out o0: i4, out o1: i6) {
  %c-1_i4 = hw.constant -1 : i4
  %lhs = comb.concat %x, %c-1_i4 : i12, i4
  %sub = comb.sub bin %lhs, %y : i16
  %e0 = comb.extract %sub from 3 : (i16) -> i4
  %e1 = comb.extract %sub from 6 : (i16) -> i6
  hw.output %e0, %e1 : i4, i6
}

// Narrow trailing bits of comb.sub when min(lhs[2:0]) = 4 >= max(rhs[2:0]) = 3
// guarantees no borrow into bit 3.
// CHECK-LABEL: hw.module @narrowSubBoundedLowBitsNoBorrow(
// CHECK-NEXT:    %[[SUB:.+]] = comb.sub %x, %y : i13
// CHECK-NEXT:    hw.output %[[SUB]] : i13
hw.module @narrowSubBoundedLowBitsNoBorrow(in %x: i13, in %y: i13, in %s: i1, in %t: i2, out o: i13) {
  %true = hw.constant true
  %false = hw.constant false
  %lhs = comb.concat %x, %true, %s, %false : i13, i1, i1, i1
  %rhs = comb.concat %y, %false, %t : i13, i1, i2
  %sub = comb.sub %lhs, %rhs : i16
  %res = comb.extract %sub from 3 : (i16) -> i13
  hw.output %res : i13
}

// Negative test (asymmetry): trailing zeros on lhs (0 - y[2:0]) can borrow from
// bit 3 when y[2:0] != 0 and must not be dropped.
// CHECK-LABEL: hw.module @narrowSubLhsTrailingZerosNegative(
// CHECK-NEXT:    %[[C0:.+]] = hw.constant 0 : i3
// CHECK-NEXT:    %[[LHS:.+]] = comb.concat %x, %[[C0]] : i13, i3
// CHECK-NEXT:    %[[SUB:.+]] = comb.sub %[[LHS]], %y : i16
// CHECK-NEXT:    %[[RES:.+]] = comb.extract %[[SUB]] from 3 : (i16) -> i13
// CHECK-NEXT:    hw.output %[[RES]] : i13
hw.module @narrowSubLhsTrailingZerosNegative(in %x: i13, in %y: i16, out o: i13) {
  %c0_i3 = hw.constant 0 : i3
  %lhs = comb.concat %x, %c0_i3 : i13, i3
  %sub = comb.sub %lhs, %y : i16
  %res = comb.extract %sub from 3 : (i16) -> i13
  hw.output %res : i13
}

// Negative test (asymmetry): trailing ones on rhs (x[2:0] - 3'b111) can borrow
// from bit 3 when x[2:0] != 3'b111 and must not be dropped.
// CHECK-LABEL: hw.module @narrowSubRhsTrailingOnesNegative(
// CHECK-NEXT:    %[[ONES:.+]] = hw.constant -1 : i3
// CHECK-NEXT:    %[[RHS:.+]] = comb.concat %y, %[[ONES]] : i13, i3
// CHECK-NEXT:    %[[SUB:.+]] = comb.sub %x, %[[RHS]] : i16
// CHECK-NEXT:    %[[RES:.+]] = comb.extract %[[SUB]] from 3 : (i16) -> i13
// CHECK-NEXT:    hw.output %[[RES]] : i13
hw.module @narrowSubRhsTrailingOnesNegative(in %x: i16, in %y: i13, out o: i13) {
  %c-1_i3 = hw.constant -1 : i3
  %rhs = comb.concat %y, %c-1_i3 : i13, i3
  %sub = comb.sub %x, %rhs : i16
  %res = comb.extract %sub from 3 : (i16) -> i13
  hw.output %res : i13
}

// Validates that subtraction narrowing retains the lower bits when not extracting from
// zero.
// CHECK-LABEL: hw.module @narrowMulExtractFromNoneZero
hw.module @narrowMulExtractFromNoneZero(in %x: i8, in %y: i8, out z0: i4) {
  // CHECK-NEXT: [[RX:%.+]] = comb.extract %x from 0 : (i8) -> i5
  // CHECK-NEXT: [[RY:%.+]] = comb.extract %y from 0 : (i8) -> i5
  // CHECK-NEXT: [[ADD:%.+]] = comb.mul [[RX]], [[RY]] : i5
  // CHECK-NEXT: [[RET:%.+]] = comb.extract [[ADD]] from 1 : (i5) -> i4
  // CHECK-NEXT: hw.output [[RET]]

  %0 = comb.mul %x, %y : i8
  %1 = comb.extract %0 from 1 : (i8) -> i4
  hw.output %1 : i4
}

// Validates that bitwise operation does not retain the lower bit when extracting from
// non-zero.
// CHECK-LABEL: hw.module @narrowBitwiseOpsExtractFromNoneZero
hw.module @narrowBitwiseOpsExtractFromNoneZero(in %a: i8, in %b: i8, in %c: i8, in %d: i1, out w: i4, out x: i4, out y: i4, out z: i4) {
  // CHECK-NEXT: [[RA:%.+]] = comb.extract %a from 1 : (i8) -> i4
  // CHECK-NEXT: [[RB:%.+]] = comb.extract %b from 1 : (i8) -> i4
  // CHECK-NEXT: [[RC:%.+]] = comb.extract %c from 1 : (i8) -> i4
  // CHECK-NEXT: [[AND:%.+]] = comb.and [[RA]], [[RB]], [[RC]] : i4
  %0 = comb.and %a, %b, %c : i8
  %1 = comb.extract %0 from 1 : (i8) -> i4

  // CHECK-NEXT: [[RA:%.+]] = comb.extract %a from 1 : (i8) -> i4
  // CHECK-NEXT: [[RB:%.+]] = comb.extract %b from 1 : (i8) -> i4
  // CHECK-NEXT: [[RC:%.+]] = comb.extract %c from 1 : (i8) -> i4
  // CHECK-NEXT: [[OR:%.+]] = comb.or [[RA]], [[RB]], [[RC]] : i4
  %2 = comb.or %a, %b, %c : i8
  %3 = comb.extract %2 from 1 : (i8) -> i4

  // CHECK-NEXT: [[RA:%.+]] = comb.extract %a from 1 : (i8) -> i4
  // CHECK-NEXT: [[RB:%.+]] = comb.extract %b from 1 : (i8) -> i4
  // CHECK-NEXT: [[RC:%.+]] = comb.extract %c from 1 : (i8) -> i4
  // CHECK-NEXT: [[XOR:%.+]] = comb.xor [[RA]], [[RB]], [[RC]] : i4
  %4 = comb.xor %a, %b, %c : i8
  %5 = comb.extract %4 from 1 : (i8) -> i4

  // CHECK-NEXT: [[RA:%.+]] = comb.extract %a from 1 : (i8) -> i4
  // CHECK-NEXT: [[RB:%.+]] = comb.extract %b from 1 : (i8) -> i4
  // CHECK-NEXT: [[MUX:%.+]] = comb.mux %d, [[RA]], [[RB]] : i4
  %6 = comb.mux %d, %a, %b : i8
  %7 = comb.extract %6 from 1 : (i8) -> i4

  // CHECK-NEXT: hw.output [[AND]], [[OR]], [[XOR]], [[MUX]]
  hw.output %1, %3, %5, %7 : i4, i4, i4, i4
}

// A regression test case that checks if the narrowed bitwise optimization sets
// insertion points appropriately on rewriting operations.
// CHECK-LABEL: hw.module @narrowBitwiseOpsInsertionPointRegression
hw.module @narrowBitwiseOpsInsertionPointRegression(in %a: i8, out out: i1) {
  // CHECK-NEXT: [[A1:%.+]] = comb.extract %a from 4 : (i8) -> i3
  // CHECK-NEXT: [[A2:%.+]] = comb.extract %a from 0 : (i8) -> i3
  // CHECK-NEXT: [[AR:%.+]] = comb.or [[A1]], [[A2]] : i3
  %0 = comb.extract %a from 4 : (i8) -> i4
  %1 = comb.extract %a from 0 : (i8) -> i4
  %2 = comb.or %0, %1 : i4

  // CHECK-NEXT: [[B1:%.+]] = comb.extract %2 from 2 : (i3) -> i1
  // CHECK-NEXT: [[B2:%.+]] = comb.extract %2 from 0 : (i3) -> i1
  // CHECK-NEXT: [[BR:%.+]] = comb.or [[B1]], [[B2]] : i1
  %3 = comb.extract %2 from 2 : (i4) -> i2
  %4 = comb.extract %2 from 0 : (i4) -> i2
  %5 = comb.or %3, %4 : i2

  // CHECK-NEXT: hw.output [[BR]] : i1
  %6 = comb.extract %5 from 0 : (i2) -> i1
  hw.output %6 : i1
}

// CHECK-LABEL: hw.module @extract_from_replicate
hw.module @extract_from_replicate(in %x: i8, out r0: i16, out r1: i4, out r2: i8) {
  // CHECK-NEXT: %0 = comb.replicate %x : (i8) -> i24
  %0 = comb.replicate %x : (i8) -> i24

  // CHECK-NEXT: %1 = comb.replicate %x : (i8) -> i16
  %r1 = comb.extract %0 from 8 : (i24) -> i16

  // CHECK-NEXT: %2 = comb.extract %x from 2 : (i8) -> i4
  %r2 = comb.extract %0 from 2 : (i24) -> i4

  // We don't know how to simplify this (yet?)
  // CHECK-NEXT: %3 = comb.extract %0 from 2 : (i24) -> i8
  %r3 = comb.extract %0 from 2 : (i24) -> i8

  // CHECK-NEXT: hw.output %1, %2, %3 : 
  hw.output %r1, %r2, %r3 : i16, i4, i8
}


// CHECK-LABEL: hw.module @narrow_extract_from_and
hw.module @narrow_extract_from_and(in %arg0 : i32, out o1: i8, out o2: i14, out o3: i8, out o4: i8) {
  %c240_i32 = hw.constant 240 : i32  // 0xF0
  %0 = comb.and %arg0, %c240_i32 : i32
  %1 = comb.extract %0 from 3 : (i32) -> i8

  %2 = comb.extract %0 from 2 : (i32) -> i14

  // CHECK: %0 = comb.extract %arg0 from 4 : (i32) -> i4
  // CHECK: %1 = comb.concat %c0_i3, %0, %false : i3, i4, i1
  // CHECK: %2 = comb.concat %c0_i8, %0, %c0_i2 : i8, i4, i2

  %c42_i32 = hw.constant 42 : i32  // 0b101010
  %3 = comb.and %arg0, %c42_i32 : i32
  %4 = comb.extract %3 from 1 : (i32) -> i8  
  // CHECK: %3 = comb.extract %arg0 from 1 : (i32) -> i5
  // CHECK: %4 = comb.and %3, %c-11_i5 : i5
  // CHECK: %5 = comb.concat %c0_i3, %4 : i3, i5

  %c12_i8 = hw.constant 12 : i8
  %5 = comb.extract %arg0 from 23 : (i32) -> i8
  %6 = comb.and %5, %c12_i8 : i8
  // CHECK: %6 = comb.extract %arg0 from 25 : (i32) -> i2
  // CHECK: %7 = comb.concat %c0_i4, %6, %c0_i2 : i4, i2, i2
 
  hw.output %1, %2, %4, %6 : i8, i14, i8, i8
  // CHECK: hw.output %1, %2, %5, %7 : i8, i14, i8, i8
}

// CHECK-LABEL: hw.module @fold_mux_tree1
hw.module @fold_mux_tree1(in %sel: i2, in %a: i8, in %b: i8, in %c: i8, in %d: i8, out y: i8) {
  // CHECK-NEXT: %0 = hw.array_create %d, %c, %b, %a : i8
  // CHECK-NEXT: %1 = hw.array_get %0[%sel]
  // CHECK-NEXT: hw.output %1
  %c2_i2 = hw.constant 2 : i2
  %0 = comb.icmp eq %sel, %c2_i2 : i2
  %1 = comb.mux %0, %c, %d : i8

  %c1_i2 = hw.constant 1 : i2
  %2 = comb.icmp eq %sel, %c1_i2 : i2
  %3 = comb.mux %2, %b, %1 : i8

  %c0_i2 = hw.constant 0 : i2
  %4 = comb.icmp eq %sel, %c0_i2 : i2
  %5 = comb.mux %4, %a, %3 : i8
  hw.output %5 : i8
}

// CHECK-LABEL: hw.module @fold_mux_tree1r
hw.module @fold_mux_tree1r(in %sel: i2, in %a: i8, in %b: i8, in %c: i8, in %d: i8, out y: i8) {
  // CHECK-NEXT: %0 = hw.array_create %d, %c, %b, %a : i8
  // CHECK-NEXT: %1 = hw.array_get %0[%sel]
  // CHECK-NEXT: hw.output %1
  %c2_i2 = hw.constant 2 : i2
  %c1_i2 = hw.constant 1 : i2
  %c3_i2 = hw.constant 3 : i2

  %0 = comb.icmp eq %sel, %c1_i2 : i2
  %1 = comb.mux %0, %b, %a : i8

  %2 = comb.icmp eq %sel, %c2_i2 : i2
  %3 = comb.mux %2, %c, %1 : i8

  %4 = comb.icmp eq %sel, %c3_i2 : i2
  %5 = comb.mux %4, %d, %3 : i8
  hw.output %5 : i8
}

// CHECK-LABEL: hw.module @parameter
hw.module @parameter<in: i8> (in %a: i8, out o1: i8) {
  %param = hw.param.value i8 = #hw.param.decl.ref<"in">
  // CHECK-NEXT: %[[PARAM:.+]] = hw.param.value i8 = #hw.param.decl.ref<"in">
  // CHECK-NEXT: comb.and %a, %[[PARAM]]
  // CHECK-NEXT: comb.or %a, %[[PARAM]]
  // CHECK-NEXT: comb.xor %a, %[[PARAM]]
  // CHECK-NEXT: comb.mul %a, %[[PARAM]]
  %0 = comb.and %a, %param : i8
  %1 = comb.or %a, %param : i8
  %2 = comb.xor %a, %param : i8
  %3 = comb.mul %a, %param : i8
  %result = comb.add %0, %1, %2, %3 : i8
  hw.output %result : i8
}

// CHECK-LABEL: hw.module @fold_mux_tree2
// This is a sparse tree with 5/8ths load.
hw.module @fold_mux_tree2(in %sel: i3, in %a: i8, in %b: i8, in %c: i8, in %d: i8, out y: i8) {
  // CHECK-NEXT: %0 = hw.array_create %d, %d, %d, %b, %a, %c, %b, %a : i8
  // CHECK-NEXT: %1 = hw.array_get %0[%sel]
  // CHECK-NEXT: hw.output %1
  %c2_i2 = hw.constant 2 : i3
  %0 = comb.icmp eq %sel, %c2_i2 : i3
  %1 = comb.mux %0, %c, %d : i8

  %c1_i2 = hw.constant 1 : i3
  %2 = comb.icmp eq %sel, %c1_i2 : i3
  %3 = comb.mux %2, %b, %1 : i8

  %c0_i2 = hw.constant 0 : i3
  %4 = comb.icmp eq %sel, %c0_i2 : i3
  %5 = comb.mux %4, %a, %3 : i8

  %c3_i2 = hw.constant 3 : i3
  %6 = comb.icmp eq %sel, %c3_i2 : i3
  %7 = comb.mux %6, %a, %5 : i8

  %c4_i2 = hw.constant 4 : i3
  %8 = comb.icmp eq %sel, %c4_i2 : i3
  %9 = comb.mux %8, %b, %7 : i8
  hw.output %9 : i8
}

// CHECK-LABEL: hw.module @fold_mux_tree3
// This has two selectors for the same index value. Make sure we get the
// right one.  "%c" should not be used.
hw.module @fold_mux_tree3(in %sel: i2, in %a: i8, in %b: i8, in %c: i8, in %d: i8, out y: i8) {
  // CHECK-NEXT: %0 = hw.array_create %d, %d, %b, %a : i8
  // CHECK-NEXT: %1 = hw.array_get %0[%sel]
  // CHECK-NEXT: hw.output %1
  %c2_i2 = hw.constant 0 : i2
  %0 = comb.icmp eq %sel, %c2_i2 : i2
  %1 = comb.mux %0, %c, %d : i8

  %c1_i2 = hw.constant 1 : i2
  %2 = comb.icmp eq %sel, %c1_i2 : i2
  %3 = comb.mux %2, %b, %1 : i8

  %c0_i2 = hw.constant 0 : i2
  %4 = comb.icmp eq %sel, %c0_i2 : i2
  %5 = comb.mux %4, %a, %3 : i8
  hw.output %5 : i8
}

// CHECK-LABEL: hw.module @fold_mux_tree4
hw.module @fold_mux_tree4(in %sel: i2, in %a: i8, in %b: i8, in %c: i8, out y: i8) {
  // CHECK-NEXT: %c-1_i8 = hw.constant -1 : i8
  // CHECK-NEXT: %0 = hw.array_create %c-1_i8, %c, %b, %a : i8
  // CHECK-NEXT: %1 = hw.array_get %0[%sel]
  // CHECK-NEXT: hw.output %1

  %c0_i2 = hw.constant 0 : i2
  %c1_i2 = hw.constant 1 : i2
  %c-1_i8 = hw.constant -1 : i8
  %c-2_i2 = hw.constant -2 : i2
  %0 = comb.icmp eq %sel, %c-2_i2 : i2
  %1 = comb.mux %0, %c, %c-1_i8 : i8
  %2 = comb.icmp eq %sel, %c1_i2 : i2
  %3 = comb.mux %2, %b, %1 : i8
  %4 = comb.icmp eq %sel, %c0_i2 : i2
  %5 = comb.mux %4, %a, %3 : i8
  hw.output %5 : i8
}

// CHECK-LABEL: hw.module @fold_mux_tree5
// This mux tree has an "and" of two selectors.
hw.module @fold_mux_tree5(in %sel: i3, in %a: i8, in %b: i8, in %c: i8, in %d: i8, out y: i8) {
  // CHECK-NEXT: %0 = hw.array_create %d, %d, %d, %b, %a, %c, %b, %a : i8
  // CHECK-NEXT: %1 = hw.array_get %0[%sel]
  // CHECK-NEXT: hw.output %1
  %c-4_i3 = hw.constant -4 : i3
  %c3_i3 = hw.constant 3 : i3
  %c0_i3 = hw.constant 0 : i3
  %c1_i3 = hw.constant 1 : i3
  %c2_i3 = hw.constant 2 : i3
  %0 = comb.icmp eq %sel, %c2_i3 : i3
  %1 = comb.mux %0, %c, %d : i8
  %2 = comb.icmp eq %sel, %c1_i3 : i3
  %3 = comb.mux %2, %b, %1 : i8
  %4 = comb.icmp eq %sel, %c0_i3 : i3
  %5 = comb.icmp eq %sel, %c3_i3 : i3
  %6 = comb.or %5, %4 : i1
  %7 = comb.mux %6, %a, %3 : i8
  %8 = comb.icmp eq %sel, %c-4_i3 : i3
  %9 = comb.mux %8, %b, %7 : i8
  hw.output %9 : i8
}

// CHECK-LABEL: hw.module @dont_fold_mux_tree1
// This shouldn't be turned into an array because it is too sparse.
hw.module @dont_fold_mux_tree1(in %sel: i7, in %a: i8, in %b: i8, in %c: i8, in %d: i8, out y: i8) {
  // CHECK-NOT: array_create
  // CHECK: hw.output
  %c0_i2 = hw.constant 0 : i7
  %c1_i2 = hw.constant 1 : i7
  %c2_i2 = hw.constant 2 : i7
  %0 = comb.icmp eq %sel, %c2_i2 : i7
  %1 = comb.mux %0, %c, %d : i8
  %2 = comb.icmp eq %sel, %c1_i2 : i7
  %3 = comb.mux %2, %b, %1 : i8
  %4 = comb.icmp eq %sel, %c0_i2 : i7
  %5 = comb.mux %4, %a, %3 : i8
  hw.output %5 : i8
}

// CHECK-LABEL: hw.module @dont_fold_mux_tree2
// This shouldn't be turned into a mux tree because its too large.
hw.module @dont_fold_mux_tree2(in %sel: i64, out o: i3) {
  // CHECK-NOT: array_create
  // CHECK: hw.output
  %c-3_i3 = hw.constant -3 : i3
  %c-4_i3 = hw.constant -4 : i3
  %c3_i3 = hw.constant 3 : i3
  %c0_i3 = hw.constant 0 : i3
  %c14_i64 = hw.constant 14 : i64
  %0 = comb.icmp eq %sel, %c14_i64 : i64
  %1 = comb.mux %0, %c3_i3, %c0_i3 : i3
  %c15_i64 = hw.constant 15 : i64
  %2 = comb.icmp eq %sel, %c15_i64 : i64
  %3 = comb.mux %2, %c-4_i3, %1 : i3
  %c13_i64 = hw.constant 13 : i64
  %4 = comb.icmp eq %sel, %c13_i64 : i64
  %5 = comb.mux %4, %c-3_i3, %3 : i3
  hw.output %5: i3
}

// Issue 675: https://github.com/llvm/circt/issues/675
// CHECK-LABEL: hw.module @SevenSegmentDecoder
hw.module @SevenSegmentDecoder(in %in: i4, out out: i7) {
  %c1_i4 = hw.constant 1 : i4
  %c6_i6 = hw.constant 6 : i6
  %c-1_i6 = hw.constant -1 : i6
  %c2_i4 = hw.constant 2 : i4
  %c-37_i7 = hw.constant -37 : i7
  %c3_i4 = hw.constant 3 : i4
  %c-49_i7 = hw.constant -49 : i7
  %c4_i4 = hw.constant 4 : i4
  %c-26_i7 = hw.constant -26 : i7
  %c5_i4 = hw.constant 5 : i4
  %c-19_i7 = hw.constant -19 : i7
  %c6_i4 = hw.constant 6 : i4
  %c-3_i7 = hw.constant -3 : i7
  %c7_i4 = hw.constant 7 : i4
  %c7_i7 = hw.constant 7 : i7
  %c-8_i4 = hw.constant -8 : i4
  %c-1_i7 = hw.constant -1 : i7
  %c-7_i4 = hw.constant -7 : i4
  %c-17_i7 = hw.constant -17 : i7
  %c-6_i4 = hw.constant -6 : i4
  %c-9_i7 = hw.constant -9 : i7
  %c-5_i4 = hw.constant -5 : i4
  %c-4_i7 = hw.constant -4 : i7
  %c-4_i4 = hw.constant -4 : i4
  %c57_i7 = hw.constant 57 : i7
  %c-3_i4 = hw.constant -3 : i4
  %c-34_i7 = hw.constant -34 : i7
  %c-2_i4 = hw.constant -2 : i4
  %c-7_i7 = hw.constant -7 : i7
  %c-15_i7 = hw.constant -15 : i7
  %false = hw.constant false
  %c-1_i4 = hw.constant -1 : i4
  %0 = comb.icmp eq %in, %c1_i4 : i4
  %1 = comb.mux %0, %c6_i6, %c-1_i6 : i6
  %2 = comb.icmp eq %in, %c2_i4 : i4
  %3 = comb.concat %false, %1 : i1, i6
  %4 = comb.mux %2, %c-37_i7, %3 : i7
  %5 = comb.icmp eq %in, %c3_i4 : i4
  %6 = comb.mux %5, %c-49_i7, %4 : i7
  %7 = comb.icmp eq %in, %c4_i4 : i4
  %8 = comb.mux %7, %c-26_i7, %6 : i7
  %9 = comb.icmp eq %in, %c5_i4 : i4
  %10 = comb.mux %9, %c-19_i7, %8 : i7
  %11 = comb.icmp eq %in, %c6_i4 : i4
  %12 = comb.mux %11, %c-3_i7, %10 : i7
  %13 = comb.icmp eq %in, %c7_i4 : i4
  %14 = comb.mux %13, %c7_i7, %12 : i7
  %15 = comb.icmp eq %in, %c-8_i4 : i4
  %16 = comb.mux %15, %c-1_i7, %14 : i7
  %17 = comb.icmp eq %in, %c-7_i4 : i4
  %18 = comb.mux %17, %c-17_i7, %16 : i7
  %19 = comb.icmp eq %in, %c-6_i4 : i4
  %20 = comb.mux %19, %c-9_i7, %18 : i7
  %21 = comb.icmp eq %in, %c-5_i4 : i4
  %22 = comb.mux %21, %c-4_i7, %20 : i7
  %23 = comb.icmp eq %in, %c-4_i4 : i4
  %24 = comb.mux %23, %c57_i7, %22 : i7
  %25 = comb.icmp eq %in, %c-3_i4 : i4
  %26 = comb.mux %25, %c-34_i7, %24 : i7
  %27 = comb.icmp eq %in, %c-2_i4 : i4
  %28 = comb.mux %27, %c-7_i7, %26 : i7
  %29 = comb.icmp eq %in, %c-1_i4 : i4
  %30 = comb.mux %29, %c-15_i7, %28 : i7
  // CHECK: %0 = comb.icmp eq %in, %c1_i4 : i4
  // CHECK: %1 = comb.mux %0, %c6_i6, %c-1_i6 : i6
  // CHECK: %2 = comb.concat %false, %1 : i1, i6
  // CHECK: %3 = hw.array_create %c-15_i7, %c-7_i7, %c-34_i7, %c57_i7, %c-4_i7, %c-9_i7, %c-17_i7, %c-1_i7, %c7_i7, %c-3_i7, %c-19_i7, %c-26_i7, %c-49_i7, %c-37_i7, %2, %2 : i7
  // CHECK: %4 = hw.array_get %3[%in]
  hw.output %30 : i7
}

// CHECK-LABEL: hw.module @shru_zero
// This shouldn't crash canonicalize.
hw.module @shru_zero(in %a: i8, out y: i8) {
  // CHECK: hw.output %a : i8
  %c = hw.constant 0 : i8
  %0 = comb.shru %a, %c : i8
  hw.output %0 : i8
}

// CHECK-LABEL: hw.module @logical_concat_cst1
hw.module @logical_concat_cst1(in %v1: i38, in %v2: i39, out a: i39) {
  %true = hw.constant true
  %0 = comb.concat %true, %v1 : i1, i38

  %c255_i39 = hw.constant 255 : i39
  %1 = comb.and %0, %v2, %c255_i39 : i39
  hw.output %1 : i39

  // CHECK-NEXT: %c0_i31 = hw.constant 0 : i31
  // CHECK-NEXT: [[TMP1:%.+]] = comb.extract %v1 from 0 : (i38) -> i8
  // CHECK-NEXT: [[TMP2:%.+]] = comb.extract %v2 from 0 : (i39) -> i8
  // CHECK-NEXT: [[TMP3:%.+]] = comb.and [[TMP1]], [[TMP2]] : i8
  // CHECK-NEXT: [[TMP4:%.+]] = comb.concat %c0_i31, [[TMP3]] : i31, i8
  // CHECK-NEXT: hw.output [[TMP4]] : i39
}

// CHECK-LABEL: hw.module @logical_concat_cst2
hw.module @logical_concat_cst2(in %v1: i8, in %v2: i16, out a: i16) {
  %c15_i8 = hw.constant 15 : i8
  %0 = comb.and %v1, %c15_i8 : i8

  %1 = comb.concat %v1, %0 : i8, i8

  %c7_i16 = hw.constant 7 : i16
  %2 = comb.and %v2, %1, %c7_i16 : i16
  hw.output %2 : i16

  // CHECK-NEXT: %c0_i13 = hw.constant 0 : i13
  // CHECK-NEXT: [[TMP1:%.+]] = comb.extract %v2 from 0 : (i16) -> i3
  // CHECK-NEXT: [[TMP2:%.+]] = comb.extract %v1 from 0 : (i8) -> i3
  // CHECK-NEXT: [[TMP3:%.+]] = comb.and [[TMP1]], [[TMP2]] : i3
  // CHECK-NEXT: [[TMP4:%.+]] = comb.concat %c0_i13, [[TMP3]] : i13, i3
  // CHECK-NEXT: hw.output [[TMP4]] : i16
}

// CHECK-LABEL: hw.module @concat_fold
hw.module @concat_fold(in %value: i8, out a: i8) {
  // CHECK: hw.output %value : i8
  %0 = comb.concat %value : i8
  hw.output %0 : i8
}


// CHECK-LABEL: hw.module @combine_icmp_compare_concat0
hw.module @combine_icmp_compare_concat0(in %thing: i3, out a: i1) {
  %false = hw.constant false
  %0 = comb.concat %thing, %false, %thing : i3, i1, i3

  %c0 = hw.constant 0 : i7
  %1 = comb.icmp ne %0, %c0 : i7

  // CHECK: %c0_i3 = hw.constant 0 : i3
  // CHECK: %0 = comb.icmp ne %thing, %c0_i3 : i3
  // CHECK: hw.output %0 : i1
  hw.output %1 : i1
}

// CHECK-LABEL: hw.module @combine_icmp_compare_concat1
hw.module @combine_icmp_compare_concat1(in %thing: i3, out a: i1) {
  %true = hw.constant true
  %0 = comb.concat %thing, %true, %thing : i3, i1, i3

  %c0 = hw.constant 0 : i7
  %1 = comb.icmp ne %0, %c0 : i7

  // CHECK: hw.output %true : i1
  hw.output %1 : i1
}

// CHECK-LABEL: hw.module @combine_icmp_compare_concat2
hw.module @combine_icmp_compare_concat2(in %thing: i3, out a: i1) {
  %false = hw.constant false
  %0 = comb.concat %thing, %false, %thing, %false : i3, i1, i3, i1

  %c0 = hw.constant 0 : i8
  %1 = comb.icmp eq %0, %c0 : i8
  hw.output %1 : i1

  // CHECK: %c0_i3 = hw.constant 0 : i3
  // CHECK: %0 = comb.icmp eq %thing, %c0_i3 : i3
  // CHECK: hw.output %0 : i1
}

// CHECK-LABEL: hw.module @combine_icmp_compare_known_bits0
hw.module @combine_icmp_compare_known_bits0(in %thing: i4, out a: i1) {
  %c5 = hw.constant 13 : i4
  %0 = comb.and %thing, %c5 : i4
  %c0 = hw.constant 0 : i4
  %1 = comb.icmp eq %0, %c0 : i4
  hw.output %1 : i1

  // CHECK:   %0 = comb.extract %thing from 2 : (i4) -> i2
  // CHECK:   %1 = comb.extract %thing from 0 : (i4) -> i1
  // CHECK:   %2 = comb.concat %0, %1 : i2, i1
  // CHECK:   %3 = comb.icmp eq %2, %c0_i3 : i3
  // CHECK:   hw.output %3 : i1
  // CHECK: }
}

// CHECK-LABEL: hw.module @not_icmp
hw.module @not_icmp(in %a: i3, in %b: i4, in %c: i1, out x: i1, out y: i1) {
  %true = hw.constant true

  %c0 = hw.constant 0 : i3
  %2 = comb.icmp ne %a, %c0 : i3
  %3 = comb.xor %2, %true : i1
  // CHECK: %0 = comb.icmp eq %a, %c0_i3 : i3

  %c1 = hw.constant 1 : i4
  %4 = comb.icmp slt %b, %c1 : i4
  %5 = comb.xor %4, %c, %true : i1
  // CHECK: %1 = comb.icmp sgt %b, %c0_i4 : i4
  // CHECK: %2 = comb.xor %c, %1 : i1

  hw.output %3, %5 : i1, i1
  // CHECK: hw.output %0, %2 : i1, i1
}

// CHECK-LABEL: hw.module @xorICmpConstant
hw.module @xorICmpConstant(in %value: i9, in %bit: i1, out a: i1, out b: i1) {
  // This is an integration test for the testcase in Issue #1560.
  %c2_i9 = hw.constant 2 : i9
  %c0_i9 = hw.constant 0 : i9
  %1 = comb.xor %value, %c2_i9 : i9
  %2 = comb.icmp eq %1, %c0_i9 : i9
  // CHECK: %0 = comb.icmp eq %value, %c2_i9 : i9

  // Check KnownBitAnalysis for mux.
  %6 = comb.and %value, %c2_i9 : i9
  %7 = comb.mux %bit, %6, %c0_i9 : i9
  %8 = comb.icmp eq %7, %c2_i9 : i9
  // CHECK: %1 = comb.extract %value from 1 : (i9) -> i1
  // CHECK: %2 = comb.and %bit, %1 : i1

  hw.output %2, %8 : i1, i1
  // CHECK: hw.output %0, %2 : i1
}

// CHECK-LABEL: hw.module @xorICmpConstant2
// This is an integration test for the testcase in Issue #1560.
hw.module @xorICmpConstant2(in %value: i9, in %value2: i9, out a: i1, out b: i9) {
  %c2_i9 = hw.constant 2 : i9
  %c0_i9 = hw.constant 0 : i9
  %1 = comb.xor %value, %value2, %c2_i9 : i9
  %2 = comb.icmp eq %1, %c0_i9 : i9
  hw.output %2, %1 : i1, i9
  // CHECK: %0 = comb.xor %value, %value2 : i9
  // CHECK: %1 = comb.xor %0, %c2_i9 : i9
  // CHECK: %2 = comb.icmp eq %0, %c2_i9 : i9
  // CHECK: hw.output %2, %1 : i1, i9
}

// CHECK-LABEL: func.func @xorICmpConstant3
// Regression check for a dominance issue in icmp(xor) refactoring.
func.func @xorICmpConstant3(%arg0 : i9, %arg1 : i9) -> i1 {
  %c2_i9 = hw.constant 2 : i9
  %c0_i9 = hw.constant 0 : i9
  %1 = comb.xor %arg0, %arg1, %c2_i9 : i9
  call @xorICmpConstant3Keep(%1) : (i9) -> ()
  %2 = comb.icmp eq %1, %c0_i9 : i9
  return %2 : i1
  // CHECK: %0 = comb.xor %arg0, %arg1 : i9
  // CHECK: %1 = comb.xor %0, %c2_i9 : i9
  // CHECK: call @xorICmpConstant3Keep(%1)
  // CHECK: %2 = comb.icmp eq %0, %c2_i9 : i9
  // CHECK: return %2 : i1
}

func.func private @xorICmpConstant3Keep(%arg0 : i9)

// CHECK-LABEL: hw.module @test1560
// This is an integration test for the testcase in Issue #1560.
hw.module @test1560(in %value: i38, out a: i1) {
  %c1073741824_i38 = hw.constant 1073741824 : i38
  %253 = comb.xor %value, %c1073741824_i38 : i38

  %false = hw.constant false
  %true = hw.constant true
  %254 = comb.concat %false, %253 : i1, i38

  %c-536870912_i39 = hw.constant -536870912 : i39
  %255 = comb.and %254, %c-536870912_i39 : i39

  %c0_i39 = hw.constant 0 : i39
  %256 = comb.icmp ne %255, %c0_i39 : i39
  %257 = comb.xor %256, %true : i1
  hw.output %257: i1

  // CHECK:   %0 = comb.extract %value from 29 : (i38) -> i9
  // CHECK:   %1 = comb.icmp eq %0, %c2_i9 : i9
  // CHECK:   hw.output %1 : i1
  // CHECK: }
}

// CHECK-LABEL: hw.module @extractShift
hw.module @extractShift(in %arg0 : i4, out o1 : i1, out o2: i1, out o3: i1, out o4: i1) {
  %c1 = hw.constant 1: i4
  %0 = comb.shl %c1, %arg0 : i4
  %1 = comb.shl %c1, %arg0 : i4
  %2 = comb.shl %c1, %arg0 : i4

  // CHECK: %[[O1:.+]] = comb.icmp eq %arg0, %c0_i4 : i4
  %3 = comb.extract %0 from 0 : (i4) -> i1

  // CHECK: %[[O2:.+]] = comb.icmp eq %arg0, %c2_i4 : i4
  %4 = comb.extract %1 from 2 : (i4) -> i1

  // CHECK: %[[O3:.+]] = comb.extract
  %5 = comb.extract %2 from 2 : (i4) -> i1

  // CHECK: %[[O4:.+]] = comb.extract
  %6 = comb.extract %2 from 2 : (i4) -> i1

  // CHECK: hw.output %[[O1]], %[[O2]], %[[O3]], %[[O4]]
  hw.output %3, %4, %5, %6: i1, i1, i1, i1
}

// CHECK-LABEL: hw.module @extractAddCarryAllOnesTwoState
hw.module @extractAddCarryAllOnesTwoState(in %x : i8, out o : i1) {
  // CHECK-NEXT: %[[ZERO:.+]] = hw.constant 0 : i8
  // CHECK-NEXT: %[[CMP:.+]] = comb.icmp bin ne %x, %[[ZERO]] {sv.namehint = "carry_out"} : i8
  // CHECK-NEXT: hw.output %[[CMP]] : i1
  %false = hw.constant false
  %c255_i9 = hw.constant 255 : i9
  %lhs = comb.concat %false, %x : i1, i8
  %add = comb.add bin %lhs, %c255_i9 : i9
  %res = comb.extract %add from 8 {sv.namehint = "carry_out"} : (i9) -> i1
  hw.output %res : i1
}

// CHECK-LABEL: hw.module @extractAddCarryGeneralConstant
hw.module @extractAddCarryGeneralConstant(in %x : i8, out o : i1) {
  // CHECK-NEXT: %[[C117:.+]] = hw.constant 117 : i8
  // CHECK-NEXT: %[[CMP:.+]] = comb.icmp ugt %x, %[[C117]] : i8
  // CHECK-NEXT: hw.output %[[CMP]] : i1
  %false = hw.constant false
  %c138_i9 = hw.constant 138 : i9
  %lhs = comb.concat %false, %x : i1, i8
  %add = comb.add %lhs, %c138_i9 : i9
  %res = comb.extract %add from 8 : (i9) -> i1
  hw.output %res : i1
}

// CHECK-LABEL: hw.module @extractAddBorrowParityFlip
hw.module @extractAddBorrowParityFlip(in %x : i8, out o1 : i1, out o2 : i1) {
  // CHECK-DAG: %[[C5:.+]] = hw.constant 5 : i8
  // CHECK-DAG: %[[C0:.+]] = hw.constant 0 : i8
  // CHECK-NEXT: %[[CMP1:.+]] = comb.icmp ult %x, %[[C5]] : i8
  // CHECK-NEXT: %[[CMP2:.+]] = comb.icmp eq %x, %[[C0]] : i8
  // CHECK-NEXT: hw.output %[[CMP1]], %[[CMP2]] : i1, i1
  %false = hw.constant false
  %c5_i9 = hw.constant 5 : i9
  %c_neg1_i9 = hw.constant -1 : i9
  %lhs = comb.concat %false, %x : i1, i8
  %sub = comb.sub %lhs, %c5_i9 : i9
  %e1 = comb.extract %sub from 8 : (i9) -> i1
  %add = comb.add %lhs, %c_neg1_i9 : i9
  %e2 = comb.extract %add from 8 : (i9) -> i1
  hw.output %e1, %e2 : i1, i1
}

// CHECK-LABEL: hw.module @extractAddCarryNegative
hw.module @extractAddCarryNegative(in %x : i8, in %y : i8, in %a : i9, out o1 : i1, out o2 : i8, out o3 : i1, out o4 : i1, out o5 : i1) {
  %false = hw.constant false
  %c255_i9 = hw.constant 255 : i9
  %zx = comb.concat %false, %x : i1, i8
  %zy = comb.concat %false, %y : i1, i8

  // Multi-use add (both carry bit [8] and low bits [7:0] are extracted).
  // CHECK: %[[ADD1:.+]] = comb.add %{{.+}}, %c255_i9 : i9
  // CHECK-NEXT: %[[E1:.+]] = comb.extract %[[ADD1]] from 8 : (i9) -> i1
  // CHECK-NEXT: %[[E2:.+]] = comb.extract %[[ADD1]] from 0 : (i9) -> i8
  %add1 = comb.add %zx, %c255_i9 : i9
  %e1 = comb.extract %add1 from 8 : (i9) -> i1
  %e2 = comb.extract %add1 from 0 : (i9) -> i8

  // Bit 8 of %a is unknown.
  // CHECK-NEXT: %[[ADD2:.+]] = comb.add %a, %c255_i9 : i9
  // CHECK-NEXT: %[[E3:.+]] = comb.extract %[[ADD2]] from 8 : (i9) -> i1
  %add2 = comb.add %a, %c255_i9 : i9
  %e3 = comb.extract %add2 from 8 : (i9) -> i1

  // Neither operand has constant low bits.
  // CHECK-NEXT: %[[ADD3:.+]] = comb.add %{{.+}}, %{{.+}} : i9
  // CHECK-NEXT: %[[E4:.+]] = comb.extract %[[ADD3]] from 8 : (i9) -> i1
  %add3 = comb.add %zx, %zy : i9
  %e4 = comb.extract %add3 from 8 : (i9) -> i1

  // Variadic 3-operand add.
  // CHECK-NEXT: %[[ADD4:.+]] = comb.add %{{.+}}, %{{.+}}, %c255_i9 : i9
  // CHECK-NEXT: %[[E5:.+]] = comb.extract %[[ADD4]] from 8 : (i9) -> i1
  %add4 = comb.add %zx, %zy, %c255_i9 : i9
  %e5 = comb.extract %add4 from 8 : (i9) -> i1

  // CHECK-NEXT: hw.output %[[E1]], %[[E2]], %[[E3]], %[[E4]], %[[E5]]
  hw.output %e1, %e2, %e3, %e4, %e5 : i1, i8, i1, i1, i1
}

// CHECK-LABEL: hw.module @moduloZeroDividend
hw.module @moduloZeroDividend(in %arg0 : i32, out o1: i32, out o2: i32) {
  // CHECK: [[ZERO:%.*]] = hw.constant 0 : i32
  %zero = hw.constant 0 : i32
  %0 = comb.mods %zero, %arg0 : i32
  %1 = comb.modu %zero, %arg0 : i32

  // CHECK: hw.output [[ZERO]], [[ZERO]]
  hw.output %0, %1 : i32, i32
}

// CHECK-LABEL: hw.module @divuPowerOfTwo
hw.module @divuPowerOfTwo(in %arg0 : i8, out o1: i8, out o2: i8, out o3: i8, out o4: i8, out o5: i8) {
  // divu(x, 2) -> concat(0, extract(x, 1, 7))
  // CHECK: [[EXT1:%.+]] = comb.extract %arg0 from 1 : (i8) -> i7
  // CHECK-NEXT: [[RES1:%.+]] = comb.concat %false, [[EXT1]] : i1, i7
  %c2 = hw.constant 2 : i8
  %0 = comb.divu bin %arg0, %c2 : i8

  // divu(x, 4) -> concat(00, extract(x, 2, 6))
  // CHECK-NEXT: [[EXT2:%.+]] = comb.extract %arg0 from 2 : (i8) -> i6
  // CHECK-NEXT: [[RES2:%.+]] = comb.concat %c0_i2, [[EXT2]] : i2, i6
  %c4 = hw.constant 4 : i8
  %1 = comb.divu bin %arg0, %c4 : i8

  // divu(x, 16) -> concat(0000, extract(x, 4, 4))
  // CHECK-NEXT: [[EXT4:%.+]] = comb.extract %arg0 from 4 : (i8) -> i4
  // CHECK-NEXT: [[RES3:%.+]] = comb.concat %c0_i4, [[EXT4]] : i4, i4
  %c16 = hw.constant 16 : i8
  %2 = comb.divu bin %arg0, %c16 : i8

  // divu(x, 3) -> not canonicalized (not power of two)
  // CHECK-NEXT: [[RES4:%.+]] = comb.divu bin %arg0, %c3_i8 : i8
  %c3 = hw.constant 3 : i8
  %3 = comb.divu bin %arg0, %c3 : i8

  // Make sure canonicalization does not happen if there is no bin flag.
  // CHECK-NEXT: [[RES5:%.+]] = comb.divu %arg0, %c2_i8 : i8
  %4 = comb.divu %arg0, %c2 : i8

  // CHECK: hw.output [[RES1]], [[RES2]], [[RES3]], [[RES4]], [[RES5]]
  hw.output %0, %1, %2, %3, %4 : i8, i8, i8, i8, i8
}

// CHECK-LABEL: hw.module @moduPowerOfTwo
hw.module @moduPowerOfTwo(in %arg0 : i8, out o1: i8, out o2: i8, out o3: i8, out o4: i8, out o5: i8) {
  // modu(x, 2) -> concat(0000000, extract(x, 0, 1))
  // CHECK:      [[EXT1:%.+]] = comb.extract %arg0 from 0 : (i8) -> i1
  // CHECK-NEXT: [[RES1:%.+]] = comb.concat %c0_i7, [[EXT1]] : i7, i1
  %c2 = hw.constant 2 : i8
  %0 = comb.modu bin %arg0, %c2 : i8

  // modu(x, 4) -> concat(000000, extract(x, 0, 2))
  // CHECK-NEXT: [[EXT2:%.+]] = comb.extract %arg0 from 0 : (i8) -> i2
  // CHECK-NEXT: [[RES2:%.+]] = comb.concat %c0_i6, [[EXT2]] : i6, i2
  %c4 = hw.constant 4 : i8
  %1 = comb.modu bin %arg0, %c4 : i8

  // modu(x, 16) -> concat(0000, extract(x, 0, 4))
  // CHECK-NEXT: [[EXT4:%.+]] = comb.extract %arg0 from 0 : (i8) -> i4
  // CHECK-NEXT: [[RES3:%.+]] = comb.concat %c0_i4, [[EXT4]] : i4, i4
  %c16 = hw.constant 16 : i8
  %2 = comb.modu bin %arg0, %c16 : i8

  // modu(x, 3) -> not canonicalized (not power of two)
  // CHECK-NEXT: [[RES4:%.+]] = comb.modu bin %arg0, %c3_i8 : i8
  %c3 = hw.constant 3 : i8
  %3 = comb.modu bin %arg0, %c3 : i8

  // Make sure canonicalization does not happen if there is no bin flag.
  // CHECK-NEXT: [[RES5:%.+]] = comb.modu %arg0, %c2_i8 : i8
  %4 = comb.modu %arg0, %c2 : i8
  // CHECK: hw.output [[RES1]], [[RES2]], [[RES3]], [[RES4]], [[RES5]]
  hw.output %0, %1, %2, %3, %4 : i8, i8, i8, i8, i8
}

// CHECK-LABEL: hw.module @orWithNegation
hw.module @orWithNegation(in %arg0 : i32, out o1: i32) {
  // CHECK: [[ALLONES:%.*]] = hw.constant -1 : i32
  %allones = hw.constant -1 : i32
  %0 = comb.xor %arg0, %allones : i32
  %1 = comb.or %arg0, %0 : i32

  // CHECK: hw.output [[ALLONES]]
  hw.output %1 : i32
}

// CHECK-LABEL: hw.module @addSubParam
hw.module @addSubParam<p1: i4>(in %a: i4, out o1: i4, out o2: i4, out o3: i4) {
  // CHECK-DAG: [[ADD:%.*]] = hw.param.value i4 = #hw.param.expr.add<#hw.param.expr.mul<#hw.param.decl.ref<"p1">, 2>, 4>
  %c1 = hw.constant 4 : i4
  %p = hw.param.value i4 = #hw.param.decl.ref<"p1">
  %b = comb.add %p, %c1, %p : i4

  // CHECK-DAG: [[SUB1:%.*]] = hw.param.value i4 = #hw.param.expr.add<#hw.param.decl.ref<"p1">, -4>
  %c = comb.sub %p, %c1 : i4

  // CHECK-DAG: [[SUB2:%.*]] = hw.param.value i4 = #hw.param.expr.add<#hw.param.expr.mul<#hw.param.decl.ref<"p1">, -1>, 4>
  %d = comb.sub %c1, %p : i4

  // CHECK: hw.output [[ADD]], [[SUB1]], [[SUB2]]
  hw.output %b, %c, %d : i4, i4, i4
}

// CHECK-LABEL: muxConstantsFold
hw.module @muxConstantsFold(in %cond: i1, out o: i25) {
  // CHECK-NEXT: %0 = comb.replicate %cond : (i1) -> i25
  %c0_i25 = hw.constant 0 : i25
  %c-1_i25 = hw.constant -1 : i25
  %0 = comb.mux %cond, %c-1_i25, %c0_i25 : i25
  // CHECK-NEXT: hw.output %0
  hw.output %0 : i25
}

// CHECK-LABEL: hw.module @muxCommon
// This handles various cases of mux(cond, x, someop(x, y, z)).
hw.module @muxCommon(in %cond: i1, in %cond2: i1, in %cond3: i1,
                     in %arg0 : i32, in %arg1 : i32, in %arg2: i32, in %arg3: i32,
  out o1: i32, out o2: i32, out o3: i32, out o4: i32, out o5: i32,
  out orResult: i32, out o6: i32, out o7: i32, out o8 : i1, out o9: i32,
  out o10: i32, out o11: i1, out o12: i32, out o13: i32) {
  // CHECK: [[TRUE:%.+]] = hw.constant true
  // CHECK: [[FALSE:%.+]] = hw.constant false
  %true = hw.constant true
  %false = hw.constant false
  %allones = hw.constant -1 : i32
  %notArg0 = comb.xor %arg0, %allones : i32

  // CHECK: [[CONDEXT:%.*]] = comb.replicate %cond : (i1) -> i32
  // CHECK: [[O1:%.*]] = comb.xor [[CONDEXT]], %arg0 : i32
  %o1 = comb.mux %cond, %notArg0, %arg0 : i32

  // CHECK: [[CONDNOT:%.*]] = comb.xor %cond, %true : i1
  // CHECK: [[CONDEXT:%.*]] = comb.replicate [[CONDNOT]] : (i1) -> i32
  // CHECK: [[O2:%.*]] = comb.xor [[CONDEXT]], %arg0 : i32
  %o2 = comb.mux %cond, %arg0, %notArg0 : i32

  // CHECK: [[OR_PARTIAL:%.*]] = comb.or %arg1, %arg2 : i32
  // CHECK: [[CONDEXT:%.*]] = comb.replicate %cond : (i1) -> i32
  // CHECK: [[OR_PARTIAL2:%.*]] = comb.and [[CONDEXT]], [[OR_PARTIAL]] : i32
  // CHECK: [[O3:%.*]] = comb.or [[OR_PARTIAL2]], %arg0 : i32
  %or = comb.or %arg0, %arg1, %arg2 : i32
  %o3 = comb.mux %cond, %or, %arg0 : i32

  // CHECK: [[AND_PARTIAL:%.*]] = comb.and %arg1, %arg2 : i32
  // CHECK: [[CONDEXT:%.*]] = comb.replicate %cond : (i1) -> i32
  // CHECK: [[AND_PARTIAL2:%.*]] = comb.or [[CONDEXT]], [[AND_PARTIAL]] : i32
  // CHECK: [[O4:%.*]] = comb.and [[AND_PARTIAL2]], %arg0 : i32
  %and = comb.and %arg0, %arg1, %arg2 : i32
  %o4 = comb.mux %cond, %arg0, %and : i32

  // CHECK: [[OR1:%.*]] = comb.or %arg1, %arg2, %arg3 : i32
  // CHECK: [[ORRESULT:%.*]] = comb.or [[OR1]], %arg0 : i32
  // CHECK: [[CONDEXT:%.*]] = comb.replicate %cond : (i1) -> i32
  // CHECK: [[MASKED_OR:%.*]] = comb.and [[CONDEXT]], [[OR1]] : i32
  // CHECK: [[O5:%.*]] = comb.or [[MASKED_OR]], %arg0 : i32
  %orResult = comb.or %arg0, %arg1, %arg2, %arg3 : i32
  %o5 = comb.mux %cond, %orResult, %arg0 : i32

  // CHECK: [[CONDS:%.*]] = comb.or %cond2, %cond : i1
  // CHECK: [[O6:%.*]] = comb.mux [[CONDS]], %arg0, %arg1 : i32
  %0 = comb.mux %cond, %arg0, %arg1 : i32
  %o6 = comb.mux %cond2, %arg0, %0 : i32
  
  // CHECK: [[CONDS:%.*]] = comb.and %cond2, %cond : i1
  // CHECK: [[O7:%.*]] = comb.mux [[CONDS]], %arg1, %arg0 : i32
  %1 = comb.mux %cond, %arg1, %arg0 : i32
  %o7 = comb.mux %cond2, %1, %arg0 : i32

  // CHECK: [[O8:%.+]] = comb.mux [[O8]], [[O8]], [[O8]] : i1
  %o8 = comb.mux %o8, %o8, %o8 : i1

  // CHECK: [[O9:%.+]] = comb.mux [[TRUE]], [[O9]], %arg0 : i32
  // CHECK: [[O10:%.+]] = comb.mux [[FALSE]], %arg0, [[O10]] : i32
  %o9 = comb.mux %true, %o9, %arg0 : i32
  %o10 = comb.mux %false, %arg0, %o10 : i32

  // CHECK: [[O11:%.+]] = comb.mux [[O11]], %cond, %cond2 : i1
  %o11 = comb.mux %o11, %cond, %cond2 : i1

  // Avoid a non-terminating case
  // CHECK: [[LOOPMUX:%.+]] = comb.mux %cond, %arg1, %2
  // CHECK: [[TMP:%.+]] = comb.or %cond3, %cond2 : i1
  // CHECK: [[O12:%.+]] = comb.mux [[TMP]], %arg0, [[LOOPMUX]] : i32
  %2 = comb.mux %cond, %arg1, %2 : i32
  %3 = comb.mux %cond2, %arg0, %2 : i32
  %o12 = comb.mux %cond3, %arg0, %3 : i32

  // CHECK: [[O13:%.+]] = comb.mux %cond, %arg0, [[LOOPMUX]] : i32
  %o13 = comb.mux %cond, %arg0, %2 : i32

  // CHECK: hw.output [[O1]], [[O2]], [[O3]], [[O4]], [[O5]], [[ORRESULT]],
  // CHECK: [[O6]], [[O7]], [[O8]], [[O9]], [[O10]]
  hw.output %o1, %o2, %o3, %o4, %o5, %orResult, %o6, %o7, %o8, %o9, %o10, %o11, %o12, %o13
    : i32, i32, i32, i32, i32, i32, i32, i32, i1, i32, i32, i1, i32, i32
}

// Regression check for SSACFG dominance when splitting a multi-use variadic
// associative op in foldCommonMuxValue.
// CHECK-LABEL: func.func @muxCommonMultiUseDominance(
// CHECK-NEXT:    %[[TRUE:.+]] = hw.constant true
// CHECK-NEXT:    %[[SUB:.+]] = comb.and %arg0, %arg1 : i10
// CHECK-NEXT:    %[[FULL:.+]] = comb.and %[[SUB]], %arg2 : i10
// CHECK-NEXT:    call @use_i10(%[[FULL]]) : (i10) -> ()
// CHECK-NEXT:    %[[NOT:.+]] = comb.xor %arg3, %[[TRUE]] : i1
// CHECK-NEXT:    %[[REPL:.+]] = comb.replicate %[[NOT]] : (i1) -> i10
// CHECK-NEXT:    %[[MASK:.+]] = comb.or %[[REPL]], %[[SUB]] : i10
// CHECK-NEXT:    %[[RES:.+]] = comb.and %[[MASK]], %arg2 : i10
// CHECK-NEXT:    return %[[RES]] : i10
func.func @muxCommonMultiUseDominance(%arg0: i10, %arg1: i10, %arg2: i10, %arg3: i1) -> i10 {
  %0 = comb.and %arg0, %arg1, %arg2 : i10
  call @use_i10(%0) : (i10) -> ()
  %1 = comb.mux %arg3, %0, %arg2 : i10
  return %1 : i10
}

// CHECK-LABEL: @flatten_multi_use_and
hw.module @flatten_multi_use_and(
  in %arg0: i8, in %arg1: i8, in %arg2: i8,
  out o1: i8, out o2: i8
) {
  // CHECK-NEXT: %c0_i5 = hw.constant 0 : i5
  // CHECK-NEXT: %c0_i4 = hw.constant 0 : i4

  %c15_i8 = hw.constant 15 : i8
  %0 = comb.and %arg0, %c15_i8 : i8
  // CHECK-NEXT: [[TMP1:%.+]] = comb.extract %arg0 from 0 : (i8) -> i4
  // CHECK-NEXT: [[TMP2:%.+]] = comb.concat %c0_i4, [[TMP1]] : i4, i4

  %c7_i8 = hw.constant 7 : i8
  %1 = comb.and %arg1, %0, %arg2, %c7_i8 : i8
  // CHECK-NEXT: [[TMP3:%.+]] = comb.extract %arg1 from 0 : (i8) -> i3
  // CHECK-NEXT: [[TMP4:%.+]] = comb.extract %arg0 from 0 : (i8) -> i3
  // CHECK-NEXT: [[TMP5:%.+]] = comb.extract %arg2 from 0 : (i8) -> i3
  // CHECK-NEXT: [[TMP6:%.+]] = comb.and [[TMP3]], [[TMP4]], [[TMP5]] : i3
  // CHECK-NEXT: [[TMP7:%.+]] = comb.concat %c0_i5, [[TMP6]] : i5, i3

  // CHECK-NEXT: hw.output [[TMP2]], [[TMP7]]
  hw.output %0, %1 : i8, i8
}

// CHECK-LABEL: hw.module @muxCommonOp(
// This handles various cases of mux(cond, someop(...), someop(...)).
hw.module @muxCommonOp(in %cond: i1,
                       in %arg0 : i32, in %arg1 : i32, in %arg2: i32, in %arg3: i32,
  out o1: i128, out o2: i128, out o3: i128) {
  %allones = hw.constant -1 : i32
  %0 = comb.concat %allones, %arg1, %arg2, %arg3 : i32, i32, i32, i32
  %1 = comb.concat %arg0, %arg2, %arg2, %arg3 : i32, i32, i32, i32
  %o1 = comb.mux %cond, %0, %1 : i128
  // CHECK: %0 = comb.concat %c-1_i32, %arg1 : i32, i32 
  // CHECK: %1 = comb.concat %arg0, %arg2 : i32, i32 
  // CHECK: %2 = comb.mux %cond, %0, %1 : i64 
  // CHECK: [[O1:%.*]] = comb.concat %2, %arg2, %arg3 : i64, i32, i32 

  %2 = comb.concat %allones, %arg1, %arg2, %arg3 : i32, i32, i32, i32
  %3 = comb.concat %allones, %arg1, %arg2, %arg3 : i32, i32, i32, i32
  %o2 = comb.mux %cond, %2, %3 : i128
  // CHECK: [[O2:%.*]] = comb.concat %c-1_i32, %arg1, %arg2, %arg3 : i32, i32, i32, i32 

  %4 = comb.concat %allones, %arg1, %arg2, %arg3 : i32, i32, i32, i32
  %5 = comb.concat %allones, %arg2, %arg2, %arg3 : i32, i32, i32, i32
  %o3 = comb.mux %cond, %4, %5 : i128
  // CHECK: [[M3:%.*]] = comb.mux %cond, %arg1, %arg2 : i32 
  // CHECK: [[O3:%.*]] = comb.concat %c-1_i32, [[M3]], %arg2, %arg3 : i32, i32, i32, i32 
 
  // CHECK: hw.output [[O1]], [[O2]], [[O3]]
  hw.output %o1, %o2, %o3 : i128, i128, i128
}

// CHECK-LABEL: hw.module @ReductionReplicate(
hw.module @ReductionReplicate(in %r: i4, out a:i1, out b:i1, out c:i1, out d:i1) {
  %allones = hw.constant -1 : i32
  %zero = hw.constant 0 : i32
  %0 = comb.replicate %r : (i4) -> i32
  // CHECK:      %c0_i4 = hw.constant 0 : i4
  // CHECK-NEXT: %c-1_i4 = hw.constant -1 : i4
  // CHECK-NEXT: [[A:%.+]] = comb.icmp eq %r, %c-1_i4
  // CHECK-NEXT: [[B:%.+]] = comb.icmp eq %r, %c0_i4
  // CHECK-NEXT: [[C:%.+]] = comb.icmp ne %r, %c-1_i4
  // CHECK-NEXT: [[D:%.+]] = comb.icmp ne %r, %c0_i4
  %a = comb.icmp eq %0, %allones : i32
  %b = comb.icmp eq %0, %zero : i32
  %c = comb.icmp ne %0, %allones : i32
  %d = comb.icmp ne %0, %zero : i32
  // CHECK-NEXT: hw.output [[A]], [[B]], [[C]], [[D]]
  hw.output %a, %b, %c, %d: i1, i1, i1, i1
}

// CHECK-LABEL: @propagateNamehint
hw.module @propagateNamehint(in %x: i16, out o: i1) {
  %c0_i16 = hw.constant 0 : i16
  // swap %x and %c0_i16
  // CHECK: %0 = comb.icmp eq %x, %c0_i16 {sv.namehint = "hint"}
  %0 = comb.icmp eq %c0_i16, %x {sv.namehint = "hint"}: i16
  hw.output %0 : i1
}

// CHECK-LABEL: @extractToReductionOps
hw.module @extractToReductionOps(in %a: i1, in %b: i2, out c: i1, out d: i1, out e: i1) {
  // CHECK-NEXT: %c-1_i2 = hw.constant -1 : i2
  // CHECK-NEXT: %c0_i2 = hw.constant 0 : i2
  // CHECK-NEXT: %0 = comb.icmp ne %b, %c0_i2 : i2
  // CHECK-NEXT: %1 = comb.icmp eq %b, %c-1_i2 : i2
  // CHECK-NEXT: %2 = comb.parity %b : i2
  // CHECK-NEXT: hw.output %0, %1, %2 : i1, i1, i1
  %0 = comb.extract %b from 1 : (i2) -> i1
  %1 = comb.extract %b from 0 : (i2) -> i1
  %2 = comb.or %0, %1 : i1
  %3 = comb.and %0, %1 : i1
  %4 = comb.xor %0, %1 : i1

  hw.output %2, %3, %4 : i1, i1, i1
}

// https://github.com/llvm/circt/issues/2546
// CHECK-LABEL: @Issue2546
hw.module @Issue2546(out b: i1) {
  %true = hw.constant true
  %0 = comb.xor %0, %true : i1
  hw.output %0 : i1
}

// CHECK-LABEL: hw.module @ArrayConcatFlatten
hw.module @ArrayConcatFlatten(in %a: !hw.array<3xi1>, out b: i3) {
  // CHECK-NEXT:  %0 = hw.bitcast %a : (!hw.array<3xi1>) -> i3
  // CHECK-NEXT: hw.output %0 : i3
  %c-2_i2 = hw.constant -2 : i2
  %c1_i2 = hw.constant 1 : i2
  %c0_i2 = hw.constant 0 : i2
  %0 = hw.array_get %a[%c0_i2] : !hw.array<3xi1>, i2
  %1 = hw.array_get %a[%c1_i2] : !hw.array<3xi1>, i2
  %2 = hw.array_get %a[%c-2_i2] : !hw.array<3xi1>, i2
  %3 = comb.concat %1, %0 : i1, i1
  %4 = comb.concat %2, %3 : i1, i2
  hw.output %4 : i3
}

// CHECK-LABEL: hw.module @MuxSimplify
hw.module @MuxSimplify(in %index: i1, in %a: i1, in %foo_0: i2, in %foo_1: i2, out r_0: i2, out r_1: i2, out r_2 : i2, out r_3: i2, out r_4 : i2, out r_5: i2, out r_6 : i2) {
  %true = hw.constant true
  %c-2_i2 = hw.constant -2 : i2
  %c1_i2 = hw.constant 1 : i2
  %0 = comb.xor bin %index, %true : i1
  %1 = comb.mux bin %0, %c1_i2, %foo_0 : i2
  %2 = comb.mux bin %index, %c1_i2, %foo_1 : i2
  %3 = comb.mux bin %0, %c-2_i2, %foo_0 : i2
  %4 = comb.mux bin %a, %1, %3 : i2
  %5 = comb.mux bin %index, %c-2_i2, %foo_1 : i2
  %6 = comb.mux bin %a, %2, %5 : i2
  
  %7 = comb.mux bin %a, %foo_0, %foo_1 : i2
  %8 = comb.mux bin %index, %foo_0, %foo_1 : i2
  %9 = comb.xor %a, %index : i1
  %10 = comb.mux bin %9, %7, %8 : i2
  
  %11 = comb.mux bin %index, %foo_0, %foo_1 : i2
  %12 = comb.mux bin %a, %foo_0, %11 : i2

  %13 = comb.mux bin %index, %foo_1, %foo_0 : i2
  %14 = comb.mux bin %a, %foo_0, %11 : i2

  %15 = comb.mux bin %index, %foo_1, %foo_0 : i2
  %16 = comb.mux bin %a, %11, %foo_0 : i2

  %17 = comb.mux bin %index, %foo_0, %foo_1 : i2
  %18 = comb.mux bin %a, %11, %foo_0 : i2

  hw.output %4, %6, %10, %12, %14, %16, %18 : i2, i2, i2, i2, i2, i2, i2
}
// CHECK:  %0 = comb.mux %a, %c1_i2, %c-2_i2 : i2
// CHECK-NEXT:  %1 = comb.mux bin %index, %foo_0, %0 : i2
// CHECK-NEXT:  %2 = comb.mux %a, %c1_i2, %c-2_i2 : i2
// CHECK-NEXT:  %3 = comb.mux bin %index, %2, %foo_1 : i2
// CHECK-NEXT:  %4 = comb.xor %a, %index : i1 
// CHECK-NEXT:  %5 = comb.mux %4, %a, %index : i1 
// CHECK-NEXT:  %6 = comb.mux bin %5, %foo_0, %foo_1 : i2 
// CHECK-NEXT:  %7 = comb.or %a, %index : i1
// CHECK-NEXT:  %8 = comb.mux bin %7, %foo_0, %foo_1 : i2
// CHECK-NEXT:  %9 = comb.or %a, %index : i1
// CHECK-NEXT:  %10 = comb.mux bin %9, %foo_0, %foo_1 : i2
// CHECK-NEXT:  %11 = comb.xor %a, %true : i1
// CHECK-NEXT:  %12 = comb.or %11, %index : i1
// CHECK-NEXT:  %13 = comb.mux bin %12, %foo_0, %foo_1 : i2
// CHECK-NEXT:  %14 = comb.xor %a, %true : i1
// CHECK-NEXT:  %15 = comb.or %14, %index : i1
// CHECK-NEXT:  %16 = comb.mux bin %15, %foo_0, %foo_1 : i2
// CHECK-NEXT:  hw.output %1, %3, %6, %8, %10, %13, %16

// CHECK-LABEL: @twoStateICmp
hw.module @twoStateICmp(in %arg: i4, out cond: i1) {
  // CHECK: %0 = comb.icmp bin eq %arg, %c-1_i4
  %c-1_i4 = hw.constant -1 : i4
  %0 = comb.icmp bin eq %c-1_i4, %arg : i4
  hw.output %0 : i1
}

// https://github.com/llvm/circt/issues/5531
// CHECK-LABEL: @Issue5531
hw.module @Issue5531(in %arg0 : i64, in %arg1 : i64, out out: i32) {
  // CHECK:  %2 = comb.mul %0, %1 {sv.namehint = "hint"} : i32
  %2 = comb.mul %arg0, %arg1 {sv.namehint = "hint"} : i64
  %3 = comb.extract %2 from 0 : (i64) -> i32
  hw.output %3 : i32
}

// or(mux(c_1, a, 0), mux(c_2, a, 0), ..., mux(c_n, a, 0)) -> mux(or(c_1, c_2, .., c_n), a, 0)
// CHECK-LABEL: OrMuxSameTrueValueAndZero
// CHECK:      %[[OR:.+]] = comb.or bin %tag_0, %tag_1, %tag_2, %tag_3 : i1
// CHECK-NEXT: %[[RESULT:.+]] = comb.mux bin %[[OR]], %in, %c0_i4 : i4
// CHECK-NEXT: hw.output %[[RESULT]]
hw.module @OrMuxSameTrueValueAndZero(in %tag_0: i1, in %tag_1: i1, in %tag_2: i1, in %tag_3: i1, in %in: i4, out out: i4) {
  %c0_i4 = hw.constant 0 : i4
  %0 = comb.mux bin %tag_0, %in, %c0_i4 : i4
  %1 = comb.mux bin %tag_1, %in, %c0_i4 : i4
  %2 = comb.mux bin %tag_2, %in, %c0_i4 : i4
  %3 = comb.mux bin %tag_3, %in, %c0_i4 : i4
  %4 = comb.or bin %0, %1, %2, %3 : i4
  hw.output %4 : i4
}

// CHECK-LABEL:   "test.acrossBlockCanonicalizationBarrier"() ({
// CHECK:         ^bb0(%[[A:.*]]: i32, %[[B:.*]]: i32, %[[C:.*]]: i32):
// CHECK:           %[[ADD1:.*]] = comb.add %[[A]], %[[B]] : i32
// CHECK:           "terminator"()[^bb1] : () -> ()
// CHECK:         ^bb1:
// CHECK:           %[[ADD2:.*]] = comb.add %[[ADD1]], %[[C]] : i32
// CHECK:           "terminator"(%[[ADD2]]) : (i32) -> ()
// CHECK:         }) : () -> ()
"test.acrossBlockCanonicalizationBarrier"() ({
  ^bb0(%a : i32, %b : i32, %c : i32):
    %add1 = comb.add %a, %b : i32
    "terminator"()[^bb1] : () -> ()
  ^bb1:
    // Canonicalization should _not_ pull %add1 into a combined add op when %add1
    // is defined in another block.
    %add2 = comb.add %add1, %c : i32
    "terminator"(%add2) : (i32) -> ()
}) : () -> ()

// CHECK-LABEL: "test.acrossBlockCanonicalizationBarrierFlattenAndIdem"
// CHECK: ^bb1:
// CHECK-NEXT: %[[OUT:.+]] = comb.or %0, %1, %2 : i32
// CHECK-NEXT: "terminator"(%[[OUT]]) : (i32) -> ()
"test.acrossBlockCanonicalizationBarrierFlattenAndIdem"() ({
^bb0(%arg0: i32, %arg1: i32, %arg2: i32):
  %0 = comb.or %arg0, %arg1 : i32
  %1 = comb.or %arg1, %arg2 : i32
  %2 = comb.or %arg0, %arg2 : i32
  "terminator"()[^bb1] : () -> ()
^bb1:
  // Flatten and unique, but not across blocks.
  %3 = comb.or %0, %1 : i32
  %4 = comb.or %1, %2 : i32
  %5 = comb.or %3, %4, %0, %1, %1, %2 : i32

  "terminator"(%5) : (i32) -> ()
}) : () -> ()

// CHECK-LABEL: "test.acrossBlockCanonicalizationBarrierIdem"
// CHECK: ^bb1:
// CHECK-NEXT: %[[OUT1:.+]] = comb.or %0, %1 : i32
// CHECK-NEXT: %[[OUT2:.+]] = comb.or %[[OUT1]], %arg0 : i32
// CHECK-NEXT: "terminator"(%[[OUT1]], %[[OUT2]]) : (i32, i32) -> ()
"test.acrossBlockCanonicalizationBarrierIdem"() ({
^bb0(%arg0: i32, %arg1: i32, %arg2: i32):
  %0 = comb.or %arg0, %arg1 : i32
  %1 = comb.or %arg1, %arg2 : i32
  "terminator"()[^bb1] : () -> ()
^bb1:
  %2 = comb.or %0, %1, %1 : i32
  %3 = comb.or %2, %0, %1, %arg0 : i32

  "terminator"(%2, %3) : (i32, i32) -> ()
}) : () -> ()

// Check multi-operation idempotent operand deduplication.
// CHECK-LABEL: @IdemTwoState
// CHECK-NEXT: %[[ZERO:.+]] = comb.or bin %cond, %val1
// CHECK-NEXT: %[[ONE:.+]] = comb.or bin %val1, %val2
// Don't allow dropping these (%0/%1) due to two-state differences.
// CHECK-NEXT: %[[TWO:.+]] = comb.or %[[ZERO]], %[[ONE]]
// New operation should preserve two-state-ness.
// CHECK-NEXT: %[[THREE:.+]] = comb.or bin %[[TWO]], %[[ZERO]], %[[ONE]]
// CHECK-NEXT: hw.output %[[ZERO]], %[[ONE]], %[[TWO]], %[[THREE]]
hw.module @IdemTwoState(in %cond: i32, in %val1: i32, in %val2: i32, out o1: i32, out o2: i32, out o3: i32, out o4: i32) {
  %0 = comb.or bin %cond, %val1 : i32
  %1 = comb.or bin %val1, %val2: i32
  %2 = comb.or %0, %1 : i32
  %3 = comb.or bin %cond, %val1, %val2, %2, %0, %1 : i32
  hw.output %0, %1, %2, %3: i32, i32, i32, i32
}

// CHECK-LABEL: hw.module @combineOppositeBinCmpIntoConstant
// CHECK: %[[TRUE:.+]] = hw.constant true
// CHECK: %[[FALSE:.+]] = hw.constant false
// CHECK: %[[ALL_ONES:.+]] = hw.constant -1 : i4
// CHECK: %[[ALL_ZEROS:.+]] = hw.constant 0 : i4
// CHECK-NEXT: hw.output %[[TRUE]], %[[FALSE]], %[[TRUE]], %[[FALSE]], %[[TRUE]], %[[FALSE]], %[[TRUE]], %[[FALSE]], %[[TRUE]], %[[FALSE]], %[[ALL_ONES]], %[[ALL_ZEROS]]
hw.module @combineOppositeBinCmpIntoConstant(in %tag_0: i4, in %tag_1: i4, out o0: i1, out o1: i1, out o2: i1, out o3: i1, out o4: i1, out o5: i1, out o6: i1, out o7: i1, out o8: i1, out o9: i1, out o10: i4, out o11: i4) {
  %op_ne = comb.icmp bin ne %tag_0, %tag_1 : i4
  %op_eq = comb.icmp bin eq %tag_0, %tag_1 : i4
  %eq_ne_or = comb.or %op_ne, %op_eq : i1
  %eq_ne_and = comb.and %op_ne, %op_eq : i1

  %op_slt = comb.icmp bin slt %tag_0, %tag_1 : i4
  %op_sge = comb.icmp bin sge %tag_0, %tag_1 : i4
  %slt_sge_or = comb.or %op_slt, %op_sge : i1
  %slt_sge_and = comb.and %op_slt, %op_sge : i1

  %op_sle = comb.icmp bin sle %tag_0, %tag_1 : i4
  %op_sgt = comb.icmp bin sgt %tag_0, %tag_1 : i4
  %sle_sgt_or = comb.or %op_sle, %op_sgt : i1
  %sle_sgt_and = comb.and %op_sle, %op_sgt : i1

  %op_ult = comb.icmp bin ult %tag_0, %tag_1 : i4
  %op_uge = comb.icmp bin uge %tag_0, %tag_1 : i4
  %ult_uge_or = comb.or %op_ult, %op_uge : i1
  %ult_uge_and = comb.and %op_ult, %op_uge : i1

  %op_ule = comb.icmp bin ule %tag_0, %tag_1 : i4
  %op_ugt = comb.icmp bin ugt %tag_0, %tag_1 : i4
  %ule_ugt_or = comb.or %op_ule, %op_ugt : i1
  %ule_ugt_and = comb.and %op_ule, %op_ugt : i1

  %op_neg_one = hw.constant -1 : i4
  %op_xor = comb.xor bin %tag_1, %op_neg_one : i4
  %opposite_xor_or = comb.or %tag_1, %op_xor : i4
  %opposite_xor_and = comb.and %tag_1, %op_xor : i4

  hw.output %eq_ne_or, %eq_ne_and,
            %slt_sge_or, %slt_sge_and,
            %sle_sgt_or, %sle_sgt_and,
            %ult_uge_or, %ult_uge_and,
            %ule_ugt_or, %ule_ugt_and,
            %opposite_xor_or, %opposite_xor_and :
            i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i4, i4
}

// CHECK-LABEL: hw.module @cantCombineOppositeNonBinCmpIntoConstant
// CHECK: %[[ALL_ZEROS:.+]] = hw.constant 0 : i4
// CHECK: %[[ALL_ONES:.+]] = hw.constant -1 : i4
// CHECK: %[[OP_NE:.+]] = comb.icmp ne %tag_0, %tag_1 : i4
// CHECK: %[[OP_EQ:.+]] = comb.icmp eq %tag_0, %tag_1 : i4
// CHECK: %[[EQ_NE_OR:.+]] = comb.or %[[OP_NE]], %[[OP_EQ]] : i1
// CHECK: %[[EQ_NE_AND:.+]] = comb.and %[[OP_NE]], %[[OP_EQ]] : i1
// CHECK: %[[OP_SLT:.+]] = comb.icmp slt %tag_0, %tag_1 : i4
// CHECK: %[[OP_SGE:.+]] = comb.icmp sge %tag_0, %tag_1 : i4
// CHECK: %[[SLT_SGE_OR:.+]] = comb.or %[[OP_SLT]], %[[OP_SGE]] : i1
// CHECK: %[[SLT_SGE_AND:.+]] = comb.and %[[OP_SLT]], %[[OP_SGE]] : i1
// CHECK: %[[OP_SLE:.+]] = comb.icmp sle %tag_0, %tag_1 : i4
// CHECK: %[[OP_SGT:.+]] = comb.icmp sgt %tag_0, %tag_1 : i4
// CHECK: %[[SLE_SGT_OR:.+]] = comb.or %[[OP_SLE]], %[[OP_SGT]] : i1
// CHECK: %[[SLE_SGT_AND:.+]] = comb.and %[[OP_SLE]], %[[OP_SGT]] : i1
// CHECK: %[[OP_ULT:.+]] = comb.icmp ult %tag_0, %tag_1 : i4
// CHECK: %[[OP_UGE:.+]] = comb.icmp uge %tag_0, %tag_1 : i4
// CHECK: %[[ULT_UGE_OR:.+]] = comb.or %[[OP_ULT]], %[[OP_UGE]] : i1
// CHECK: %[[ULT_UGE_AND:.+]] = comb.and %[[OP_ULT]], %[[OP_UGE]] : i1
// CHECK: %[[OP_ULE:.+]] = comb.icmp ule %tag_0, %tag_1 : i4
// CHECK: %[[OP_UGT:.+]] = comb.icmp ugt %tag_0, %tag_1 : i4
// CHECK: %[[ULE_UGT_OR:.+]] = comb.or %[[OP_ULE]], %[[OP_UGT]] : i1
// CHECK: %[[ULE_UGT_AND:.+]] = comb.and %[[OP_ULE]], %[[OP_UGT]] : i1
// CHECK-NEXT: hw.output %[[EQ_NE_OR]], %[[EQ_NE_AND]], %[[SLT_SGE_OR]], %[[SLT_SGE_AND]], %[[SLE_SGT_OR]], %[[SLE_SGT_AND]], %[[ULT_UGE_OR]], %[[ULT_UGE_AND]], %[[ULE_UGT_OR]], %[[ULE_UGT_AND]], %[[ALL_ONES]], %[[ALL_ZEROS]] : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i4, i4
hw.module @cantCombineOppositeNonBinCmpIntoConstant(in %tag_0: i4, in %tag_1: i4, out o0: i1, out o1: i1, out o2: i1, out o3: i1, out o4: i1, out o5: i1, out o6: i1, out o7: i1, out o8: i1, out o9: i1, out o10: i4, out o11: i4) {
  %op_ne = comb.icmp ne %tag_0, %tag_1 : i4
  %op_eq = comb.icmp eq %tag_0, %tag_1 : i4
  %eq_ne_or = comb.or %op_ne, %op_eq : i1
  %eq_ne_and = comb.and %op_ne, %op_eq : i1

  %op_slt = comb.icmp slt %tag_0, %tag_1 : i4
  %op_sge = comb.icmp sge %tag_0, %tag_1 : i4
  %slt_sge_or = comb.or %op_slt, %op_sge : i1
  %slt_sge_and = comb.and %op_slt, %op_sge : i1

  %op_sle = comb.icmp sle %tag_0, %tag_1 : i4
  %op_sgt = comb.icmp sgt %tag_0, %tag_1 : i4
  %sle_sgt_or = comb.or %op_sle, %op_sgt : i1
  %sle_sgt_and = comb.and %op_sle, %op_sgt : i1

  %op_ult = comb.icmp ult %tag_0, %tag_1 : i4
  %op_uge = comb.icmp uge %tag_0, %tag_1 : i4
  %ult_uge_or = comb.or %op_ult, %op_uge : i1
  %ult_uge_and = comb.and %op_ult, %op_uge : i1

  %op_ule = comb.icmp ule %tag_0, %tag_1 : i4
  %op_ugt = comb.icmp ugt %tag_0, %tag_1 : i4
  %ule_ugt_or = comb.or %op_ule, %op_ugt : i1
  %ule_ugt_and = comb.and %op_ule, %op_ugt : i1

  %op_neg_one = hw.constant -1 : i4
  %op_xor = comb.xor %tag_1, %op_neg_one : i4
  %opposite_xor_or = comb.or %tag_1, %op_xor : i4
  %opposite_xor_and = comb.and %tag_1, %op_xor : i4

  hw.output %eq_ne_or, %eq_ne_and,
            %slt_sge_or, %slt_sge_and,
            %sle_sgt_or, %sle_sgt_and,
            %ult_uge_or, %ult_uge_and,
            %ule_ugt_or, %ule_ugt_and,
            %opposite_xor_or, %opposite_xor_and :
            i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i4, i4
}

// Ensure canonicalization is not confused by i0.
// CHECK-LABEL: hw.module @i0checks
// CHECK-SAME: in %[[I32_VAL:[^ ]*]] : i32, in %[[I1_VAL:[^ ]*]] : i1, in %[[I0_VAL:[^ ]*]] : i0
// CHECK-DAG: %[[FALSE:.*]] = hw.constant false
// CHECK-DAG: %[[ZERO:.*]] = hw.constant 0 : i0
// CHECK-DAG: %[[CONCAT:.*]] = comb.concat %[[I0_VAL]], %[[I32_VAL]] : i0, i32
// CHECK-DAG: %[[CONCAT_REVERSE:.*]] = comb.concat %[[I32_VAL]], %[[I0_VAL]] : i32, i0
// CHECK-DAG: %[[CONCAT_REMAINS:.*]] = comb.concat %[[I32_VAL]], %[[I0_VAL]], %i1_val : i32, i0, i1
// CHECK-DAG: %[[CONCAT_ITSELF:.*]] = comb.concat %[[I0_VAL]], %[[ZERO]] : i0, i0
// CHECK-DAG: %[[DIVS:.*]] = comb.divs %[[I0_VAL]], %[[ZERO]] : i0
// CHECK-DAG: %[[DIVU:.*]] = comb.divu %[[I0_VAL]], %[[ZERO]] : i0
// CHECK-DAG: %[[ICMP_EQ:.*]] = comb.icmp eq %[[I0_VAL]], %[[ZERO]] : i0
// CHECK-DAG: %[[ICMP_NE:.*]] = comb.icmp ne %[[I0_VAL]], %[[ZERO]] : i0
// CHECK-DAG: %[[MODS:.*]] = comb.mods %[[I0_VAL]], %[[ZERO]] : i0
// CHECK-DAG: %[[MODU:.*]] = comb.modu %[[I0_VAL]], %[[ZERO]] : i0
// CHECK-DAG: hw.output %[[I0_VAL]], %[[I0_VAL]], %[[ZERO]], %[[ZERO]], %[[I0_VAL]], %[[ZERO]], %[[CONCAT]], %[[CONCAT_REVERSE]], %[[CONCAT_REMAINS]], %[[CONCAT_ITSELF]], %[[DIVS]], %[[DIVU]], %[[ICMP_EQ]], %[[ICMP_NE]], %[[MODS]], %[[MODU]], %[[FALSE]], %[[ZERO]], %[[ZERO]], %[[I0_VAL]], %[[I0_VAL]], %[[I0_VAL]] : i0, i0, i0, i0, i0, i0, i32, i32, i33, i0, i0, i0, i1, i1, i0, i0, i1, i0, i0, i0, i0, i0
hw.module @i0checks(in %i32_val: i32, in %i1_val: i1, in %i0_val: i0, out add: i0, out sub: i0, out mul: i0, out or: i0, out xor: i0, out and: i0, out concat: i32, out concat_reverse: i32, out concat_remains: i33, out concat_itself: i0, out divs: i0, out divu: i0, out icmp_eq: i1, out icmp_ne: i1, out mods: i0, out modu: i0, out parity: i1, out replicate: i0, out extract: i0, out shl: i0, out shrs: i0, out shru: i0) {
  %zero = hw.constant 0 : i0

  %add = comb.add %i0_val, %zero : i0
  %sub = comb.sub %i0_val, %zero : i0
  %mul = comb.mul %i0_val, %zero : i0

  %or = comb.or %i0_val, %zero : i0
  %xor = comb.xor %i0_val, %zero : i0
  %and = comb.and %i0_val, %zero : i0

  %concat = comb.concat %i0_val, %i32_val : i0, i32
  %concat_reverse = comb.concat %i32_val, %i0_val : i32, i0
  %concat_remains = comb.concat %i32_val, %i0_val, %i1_val : i32, i0, i1
  %concat_itself = comb.concat %i0_val, %zero : i0, i0

  %divs = comb.divs %i0_val, %zero : i0
  %divu = comb.divu %i0_val, %zero : i0

  %icmp_eq = comb.icmp eq %i0_val, %zero : i0
  %icmp_ne = comb.icmp ne %i0_val, %zero : i0

  %mods = comb.mods %i0_val, %zero : i0
  %modu = comb.modu %i0_val, %zero : i0

  %parity = comb.parity %zero : i0
  %replicate = comb.replicate %zero : (i0) -> i0
  %extract = comb.extract %zero from 0 : (i0) -> i0

  %shl = comb.shl %i0_val, %zero : i0
  %shrs = comb.shrs %i0_val, %zero : i0
  %shru = comb.shru %i0_val, %zero : i0

  hw.output %add, %sub, %mul, %or, %xor, %and, %concat,
            %concat_reverse, %concat_remains, %concat_itself,
            %divs, %divu, %icmp_eq, %icmp_ne, %mods, %modu,
            %parity, %replicate, %extract, %shl, %shrs, %shru :
            i0, i0, i0, i0, i0, i0, i32, i32, i33, i0, i0,
            i0, i1, i1, i0, i0, i1, i0, i0, i0, i0, i0
}

// CHECK-LABEL: hw.module @mul_0
hw.module @mul_0(in %arg0: i0, in %arg1: i0, out out: i0) {
  // CHECK: %[[C0:.+]] = hw.constant 0 : i0
  // CHECK: hw.output %[[C0]]
  %0 = comb.mul %arg0, %arg1 : i0
  hw.output %0 : i0
}

// CHECK-LABEL: @assumeMuxCondInOperand
func.func @assumeMuxCondInOperand(%arg0: i1, %arg1: i1) -> i2 {
  // CHECK: [[TV:%.+]] = comb.concat %true, %arg1
  // CHECK: [[FV:%.+]] = comb.concat %arg1, %false
  // CHECK: comb.mux %arg0, [[TV]], [[FV]]
  %0 = comb.concat %arg0, %arg1 : i1, i1
  %1 = comb.concat %arg1, %arg0 : i1, i1
  %2 = comb.mux %arg0, %0, %1 : i2
  return %2 : i2
}

// CHECK-LABEL: @dontAssumeMuxCondIfOperandHasOtherUses
func.func @dontAssumeMuxCondIfOperandHasOtherUses(%arg0: i1, %arg1: i1) -> (i2, i2, i2) {
  // CHECK: [[TV:%.+]] = comb.concat %arg0, %arg1
  // CHECK: [[FV:%.+]] = comb.concat %arg1, %arg0
  // CHECK: comb.mux %arg0, [[TV]], [[FV]]
  %0 = comb.concat %arg0, %arg1 : i1, i1
  %1 = comb.concat %arg1, %arg0 : i1, i1
  %2 = comb.mux %arg0, %0, %1 : i2
  return %0, %1, %2 : i2, i2, i2
}

// CHECK-LABEL: @dontAssumeMuxCondIfOperandIsOtherwiseObservable
func.func @dontAssumeMuxCondIfOperandIsOtherwiseObservable(%arg0: i1, %arg1: i1) -> i1 {
  // CHECK: [[TV:%.+]] = hw.wire %arg0
  // CHECK: [[FV:%.+]] = hw.wire %arg0
  // CHECK: comb.mux %arg0, [[TV]], [[FV]]
  %0 = hw.wire %arg0 sym @s0 : i1
  %1 = hw.wire %arg0 sym @s1 : i1
  %2 = comb.mux %arg0, %0, %1 : i1
  return %2 : i1
}

// See https://github.com/llvm/circt/issues/8695
// CHECK-LABEL: @ShlTotalShiftOut
hw.module @ShlTotalShiftOut(in %a: i4, out y: i4) {
  // CHECK: [[TMP1:%.+]] = hw.constant 0
  // CHECK: hw.output [[TMP1]]
  %0 = hw.constant 7 : i4
  %1 = comb.shl %a, %0 : i4
  hw.output %1 : i4
}

// See https://github.com/llvm/circt/issues/8695
// CHECK-LABEL: @ShrUTotalShiftOut
hw.module @ShrUTotalShiftOut(in %a: i4, out y: i4) {
  // CHECK: [[TMP1:%.+]] = hw.constant 0
  // CHECK: hw.output [[TMP1]]
  %0 = hw.constant 7 : i4
  %1 = comb.shru %a, %0 : i4
  hw.output %1 : i4
}

// See https://github.com/llvm/circt/issues/8695
// CHECK-LABEL: @ShrSTotalShiftOut
hw.module @ShrSTotalShiftOut(in %a: i4, out y: i4) {
  // CHECK: [[TMP1:%.+]] = comb.extract %a from 3
  // CHECK: [[TMP2:%.+]] = comb.replicate [[TMP1]] : (i1) -> i4
  %0 = hw.constant 7 : i4
  %1 = comb.shrs %a, %0 : i4
  hw.output %1 : i4
}

// See https://github.com/llvm/circt/issues/8695
// CHECK-LABEL: @ShlExcessiveShiftConst
hw.module @ShlExcessiveShiftConst(in %a: i1000, out y: i1000) {
  // CHECK: [[TMP1:%.+]] = hw.constant 0
  // CHECK: hw.output [[TMP1]]
  %0 = hw.constant -1 : i1000
  %1 = comb.shl %a, %0 : i1000
  hw.output %1 : i1000
}

// See https://github.com/llvm/circt/issues/8695
// CHECK-LABEL: @ShrUExcessiveShiftConst
hw.module @ShrUExcessiveShiftConst(in %a: i1000, out y: i1000) {
  // CHECK: [[TMP1:%.+]] = hw.constant 0
  // CHECK: hw.output [[TMP1]]
  %0 = hw.constant -1 : i1000
  %1 = comb.shru %a, %0 : i1000
  hw.output %1 : i1000
}

// See https://github.com/llvm/circt/issues/8695
// CHECK-LABEL: @ShrSExcessiveShiftConst
hw.module @ShrSExcessiveShiftConst(in %a: i1000, out y: i1000) {
  // CHECK: [[TMP1:%.+]] = comb.extract %a from 999
  // CHECK: [[TMP2:%.+]] = comb.replicate [[TMP1]] : (i1) -> i1000
  %0 = hw.constant -1 : i1000
  %1 = comb.shrs %a, %0 : i1000
  hw.output %1 : i1000
}

// See https://github.com/llvm/circt/issues/8695
// CHECK-LABEL: @ShlWideZeroShift
hw.module @ShlWideZeroShift(in %a: i1000, out y: i1000) {
  // CHECK: hw.output %a
  %0 = hw.constant 0 : i1000
  %1 = comb.shl %a, %0 : i1000
  hw.output %1 : i1000
}

// See https://github.com/llvm/circt/issues/8695
// CHECK-LABEL: @ShrUWideZeroShift
hw.module @ShrUWideZeroShift(in %a: i1000, out y: i1000) {
  // CHECK: hw.output %a
  %0 = hw.constant 0 : i1000
  %1 = comb.shru %a, %0 : i1000
  hw.output %1 : i1000
}

// See https://github.com/llvm/circt/issues/8695
// CHECK-LABEL: @ShrSWideZeroShift
hw.module @ShrSWideZeroShift(in %a: i1000, out y: i1000) {
  // CHECK: hw.output %a
  %0 = hw.constant 0 : i1000
  %1 = comb.shrs %a, %0 : i1000
  hw.output %1 : i1000
}

// This test checks two things for comb.reverse:
// 1. Constant folding: reversing a constant should be done at compile time.
// 2. Canonicalization: the pattern reverse(reverse(x)) should be simplified to x.

// CHECK-LABEL: hw.module @test_reverse_canonicalize
// CHECK-SAME: (in %[[IN:.*]] : i8, out out_double_rev : i8, out out_const_rev : i8)

// After canonicalization, there should be NO comb.reverse operations,
// since reverse(reverse(x)) simplifies to x, and reverse(const) should be folded.
// Therefore, we ensure there are no comb.reverse ops in the output:
// CHECK-NOT: comb.reverse

hw.module @test_reverse_canonicalize(in %in : i8, out out_double_rev : i8, out out_const_rev : i8) {

  // Apply reverse twice to test canonicalization
  %rev1 = comb.reverse %in : i8
  %rev2 = comb.reverse %rev1 : i8

  // Apply reverse on a constant to test folding
  %c13 = hw.constant 13 : i8
  %rev_const = comb.reverse %c13 : i8

  // Check outputs: after canonicalization,
  // out_double_rev should be wired directly to %in,
  // and out_const_rev should be wired to the folded constant (which is -80 in i8)
  hw.output %rev2, %rev_const : i8, i8
}

// CHECK: %[[CST:.*]] = hw.constant -80 : i8
// CHECK: hw.output %[[IN]], %[[CST]] : i8, i8

// CHECK-LABEL: @AndMaskToConcat
func.func @AndMaskToConcat(%arg0: i10, %arg1: i10, %arg2: i20) {
  %b0000111100 = hw.constant 60 : i10   // 0b0000111100
  %b0000001111 = hw.constant 15 : i10   // 0b0000001111
  %b1111000000 = hw.constant 960 : i10  // 0b1111000000
  %b0000101100 = hw.constant 44 : i10   // 0b0000101100

  // Contiguous masks.
  // CHECK:      [[TMP:%.+]] = comb.extract %arg0 from 2 : (i10) -> i4
  // CHECK-NEXT: comb.concat %c0_i4, [[TMP]], %c0_i2
  %a = comb.and %arg0, %b0000111100 : i10
  // CHECK-NEXT: [[TMP:%.+]] = comb.extract %arg0 from 0 : (i10) -> i4
  // CHECK-NEXT: comb.concat %c0_i6, [[TMP]]
  %b = comb.and %arg0, %b0000001111 : i10
  // CHECK-NEXT: [[TMP:%.+]] = comb.extract %arg0 from 6 : (i10) -> i4
  // CHECK-NEXT: comb.concat [[TMP]], %c0_i6
  %c = comb.and %arg0, %b1111000000 : i10

  // Non-contiguous mask.
  // CHECK-NEXT: [[TMP1:%.+]] = comb.extract %arg0 from 2 : (i10) -> i4
  // CHECK-NEXT: [[TMP2:%.+]] = comb.and [[TMP1]], %c-5_i4
  // CHECK-NEXT: comb.concat %c0_i4, [[TMP2]], %c0_i2
  %d = comb.and %arg0, %b0000101100 : i10

  // Multiple operands.
  // CHECK-NEXT: [[TMP1:%.+]] = comb.extract %arg0 from 2 : (i10) -> i4
  // CHECK-NEXT: [[TMP2:%.+]] = comb.extract %arg1 from 2 : (i10) -> i4
  // CHECK-NEXT: [[TMP3:%.+]] = comb.and [[TMP1]], [[TMP2]]
  // CHECK-NEXT: comb.concat %c0_i4, [[TMP3]], %c0_i2
  %e = comb.and %arg0, %arg1, %b0000111100 : i10

  // look through extracts.
  // CHECK-NEXT: [[TMP:%.+]] = comb.extract %arg2 from 6 : (i20) -> i4
  // CHECK-NEXT: comb.concat %c0_i4, [[TMP]], %c0_i2
  %f0 = comb.extract %arg2 from 1 : (i20) -> i15
  %f1 = comb.extract %f0 from 3 : (i15) -> i10
  %f2 = comb.and %f1, %b0000111100 : i10

  call @use_i10(%a) : (i10) -> ()
  call @use_i10(%b) : (i10) -> ()
  call @use_i10(%c) : (i10) -> ()
  call @use_i10(%d) : (i10) -> ()
  call @use_i10(%e) : (i10) -> ()
  call @use_i10(%f2) : (i10) -> ()
  return
}

hw.module @issue9403(in %sel: i1, out out1: ui1) {
  %true = hwarith.constant 1 : ui1
  %false = hwarith.constant 0 : ui1
  %mux1 = comb.mux %sel, %true, %false : ui1
  hw.output %mux1 : ui1
}

// CHECK-LABEL: @notSext
// ~sext(a) -> sext(~a)
hw.module @notSext(in %a : i3, out negsext : i8) {
  // CHECK-NEXT: %c-1_i3 = hw.constant -1 : i3
  // CHECK-NEXT: %[[NOTA:.+]] = comb.xor bin %a, %c-1_i3 : i3
  // CHECK-NEXT: %[[NOTASIGN:.+]] = comb.extract %[[NOTA]] from 2 : (i3) -> i1
  // CHECK-NEXT: %[[SIGNBITS:.+]] = comb.replicate %[[NOTASIGN]] : (i1) -> i5
  // CHECK-NEXT: %[[NEGSEXT:.+]] = comb.concat %[[SIGNBITS]], %[[NOTA]] : i5, i3
  // CHECK-NEXT: hw.output %[[NEGSEXT]] : i8
  %c-1_i8 = hw.constant -1 : i8
  // sext(a)
  %0 = comb.extract %a from 2 : (i3) -> i1
  %1 = comb.replicate %0 : (i1) -> i5
  %2 = comb.concat %1, %a : i5, i3
  // ~sext(a)
  %3 = comb.xor %2, %c-1_i8 : i8
  hw.output %3 : i8
}

// CHECK-LABEL: @notSextSingleBit
// ~sext(a) -> sext(~a)
hw.module @notSextSingleBit(in %a : i3, out negsext : i4) {
  // CHECK-NEXT: %c-1_i3 = hw.constant -1 : i3
  // CHECK-NEXT: %[[NOTA:.+]] = comb.xor bin %a, %c-1_i3 : i3
  // CHECK-NEXT: %[[NOTASIGN:.+]] = comb.extract %[[NOTA]] from 2 : (i3) -> i1
  // CHECK-NEXT: %[[NEGSEXT:.+]] = comb.concat %[[NOTASIGN]], %[[NOTA]] : i1, i3
  // CHECK-NEXT: hw.output %[[NEGSEXT]] : i4
  %c-1_i4 = hw.constant -1 : i4
  // sext(a) with single sign bit
  %0 = comb.extract %a from 2 : (i3) -> i1
  %1 = comb.concat %0, %a : i1, i3
  // ~sext(a)
  %2 = comb.xor %1, %c-1_i4 : i4
  hw.output %2 : i4
}

// CHECK-LABEL: hw.module private @SextMatcherBlockArguments
// Test that SextMatcher doesn't crash on block arguments (module ports)
hw.module private @SextMatcherBlockArguments(in %a : i6, in %b : i2, in %c : i27) {
  %c-1_i35 = hw.constant -1 : i35
  %0 = comb.concat %a, %c, %b : i6, i27, i2
  %wire = hw.wire %0  : i35
  %1 = comb.xor bin %wire, %c-1_i35 : i35
  %2 = comb.extract %1 from 34 : (i35) -> i1
  %3 = comb.extract %1 from 26 : (i35) -> i1
  hw.output
}

// CHECK-LABEL: hw.module @AndOfReplicate
// CHECK: %c0_i4 = hw.constant 0 : i4
// CHECK: %[[X:.*]] = comb.mux bin %p, %x, %c0_i4
// CHECK: hw.output %[[X]]
hw.module @AndOfReplicate(in %p: i1, in %x: i4, out y: i4) {
  %r = comb.replicate %p : (i1) -> i4
  %and = comb.and bin %x, %r : i4
  hw.output %and : i4
}

// CHECK-LABEL: hw.module @AndOfReplicateNot2State
// CHECK: comb.replicate
// CHECK: comb.and
hw.module @AndOfReplicateNot2State(in %p: i1, in %x: i4, out y: i4) {
  %r = comb.replicate %p : (i1) -> i4
  %and = comb.and %x, %r : i4
  hw.output %and : i4
}

// CHECK-LABEL: @paritySingleBit
hw.module @paritySingleBit(in %a: i1, out o: i1) {
  // CHECK-NEXT: hw.output %a : i1
  %0 = comb.parity %a : i1
  hw.output %0 : i1
}

// Ensure known-bits analysis on comb.shl and comb.shru accounts for shift
// amounts >= bitWidth producing zero, rather than folding icmp against zero.
// No IR change is the expected behavior here (https://github.com/llvm/circt/pull/11259).
// CHECK-LABEL: hw.module @shlOvershiftKnownBits(
// CHECK-DAG:     %[[C_NEG1:.+]] = hw.constant -1 : i4
// CHECK-DAG:     %[[C0:.+]] = hw.constant 0 : i4
// CHECK-NEXT:    %[[SHL:.+]] = comb.shl %[[C_NEG1]], %s : i4
// CHECK-NEXT:    %[[NE:.+]] = comb.icmp ne %[[SHL]], %[[C0]] : i4
// CHECK-NEXT:    %[[EQ:.+]] = comb.icmp eq %[[SHL]], %[[C0]] : i4
// CHECK-NEXT:    hw.output %[[NE]], %[[EQ]] : i1, i1
hw.module @shlOvershiftKnownBits(in %s: i4, out ne_zero: i1, out eq_zero: i1) {
  %c-1_i4 = hw.constant -1 : i4
  %c0_i4 = hw.constant 0 : i4
  %0 = comb.shl %c-1_i4, %s : i4
  %1 = comb.icmp ne %0, %c0_i4 : i4
  %2 = comb.icmp eq %0, %c0_i4 : i4
  hw.output %1, %2 : i1, i1
}

// CHECK-LABEL: hw.module @shruOvershiftKnownBits(
// CHECK-DAG:     %[[C_NEG1:.+]] = hw.constant -1 : i4
// CHECK-DAG:     %[[C0:.+]] = hw.constant 0 : i4
// CHECK-NEXT:    %[[SHRU:.+]] = comb.shru %[[C_NEG1]], %s : i4
// CHECK-NEXT:    %[[NE:.+]] = comb.icmp ne %[[SHRU]], %[[C0]] : i4
// CHECK-NEXT:    %[[EQ:.+]] = comb.icmp eq %[[SHRU]], %[[C0]] : i4
// CHECK-NEXT:    hw.output %[[NE]], %[[EQ]] : i1, i1
hw.module @shruOvershiftKnownBits(in %s: i4, out ne_zero: i1, out eq_zero: i1) {
  %c-1_i4 = hw.constant -1 : i4
  %c0_i4 = hw.constant 0 : i4
  %0 = comb.shru %c-1_i4, %s : i4
  %1 = comb.icmp ne %0, %c0_i4 : i4
  %2 = comb.icmp eq %0, %c0_i4 : i4
  hw.output %1, %2 : i1, i1
}

// Narrow comb.shl to the highest demanded bit when the dropped upper bits of
// the shift amount are known zero.
// CHECK-LABEL: hw.module @narrowShlZeroExtendedLhs(
// CHECK-NEXT:    %[[C0:.+]] = hw.constant 0 : i23
// CHECK-NEXT:    %[[RHS:.+]] = comb.concat %[[C0]], %s : i23, i5
// CHECK-NEXT:    %[[SHL:.+]] = comb.shl %x, %[[RHS]] : i28
// CHECK-NEXT:    %[[RES:.+]] = comb.extract %[[SHL]] from 1 : (i28) -> i27
// CHECK-NEXT:    hw.output %[[RES]] : i27
hw.module @narrowShlZeroExtendedLhs(in %x: i28, in %s: i5, out o: i27) {
  %false = hw.constant false
  %c0_i24 = hw.constant 0 : i24
  %lhs = comb.concat %false, %x : i1, i28
  %rhs = comb.concat %c0_i24, %s : i24, i5
  %shl = comb.shl %lhs, %rhs : i29
  %res = comb.extract %shl from 1 : (i29) -> i27
  hw.output %res : i27
}

// Narrow comb.shl with a constant LHS and a non-zero lowBit extract (low bits
// [10:0] must be kept because they can shift into [26:11]).
// CHECK-LABEL: hw.module @narrowShlConstantLhs(
// CHECK-DAG:     %[[MASK:.+]] = hw.constant -1 : i27
// CHECK-DAG:     %[[C0:.+]] = hw.constant 0 : i22
// CHECK-NEXT:    %[[RHS:.+]] = comb.concat %[[C0]], %s : i22, i5
// CHECK-NEXT:    %[[SHL:.+]] = comb.shl %[[MASK]], %[[RHS]] : i27
// CHECK-NEXT:    %[[EXT:.+]] = comb.extract %[[SHL]] from 11 : (i27) -> i16
// CHECK-NEXT:    hw.output %[[EXT]] : i16
hw.module @narrowShlConstantLhs(in %s: i5, out o: i16) {
  %mask = hw.constant -1 : i28
  %c0_i23 = hw.constant 0 : i23
  %rhs = comb.concat %c0_i23, %s : i23, i5
  %shl = comb.shl %mask, %rhs : i28
  %ext = comb.extract %shl from 11 : (i28) -> i16
  hw.output %ext : i16
}

// Narrow comb.shl across multiple extract users and preserve twoState (bin).
// CHECK-LABEL: hw.module @narrowShlMultipleExtractsTwoState(
// CHECK-DAG:     %[[C0:.+]] = hw.constant 0 : i8
// CHECK-DAG:     %[[LHS:.+]] = comb.extract %x from 0 : (i16) -> i12
// CHECK-DAG:     %[[RHS:.+]] = comb.concat %[[C0]], %s : i8, i4
// CHECK-NEXT:    %[[SHL:.+]] = comb.shl bin %[[LHS]], %[[RHS]] : i12
// CHECK-NEXT:    %[[HI:.+]] = comb.extract %[[SHL]] from 4 : (i12) -> i6
// CHECK-NEXT:    hw.output %[[SHL]], %[[HI]] : i12, i6
hw.module @narrowShlMultipleExtractsTwoState(in %x: i16, in %s: i4, out lo: i12, out hi: i6) {
  %c0_i12 = hw.constant 0 : i12
  %rhs = comb.concat %c0_i12, %s : i12, i4
  %shl = comb.shl bin %x, %rhs : i16
  %0 = comb.extract %shl from 0 : (i16) -> i12
  %1 = comb.extract %shl from 4 : (i16) -> i6
  hw.output %0, %1 : i12, i6
}

// Negative test: when the MSB of comb.shl is demanded, no narrowing occurs.
// CHECK-LABEL: hw.module @narrowShlMsbDemandedNegative(
// CHECK-NEXT:    %[[C0:.+]] = hw.constant 0 : i12
// CHECK-NEXT:    %[[RHS:.+]] = comb.concat %[[C0]], %s : i12, i4
// CHECK-NEXT:    %[[SHL:.+]] = comb.shl %x, %[[RHS]] : i16
// CHECK-NEXT:    %[[RES:.+]] = comb.extract %[[SHL]] from 1 : (i16) -> i15
// CHECK-NEXT:    hw.output %[[RES]] : i15
hw.module @narrowShlMsbDemandedNegative(in %x: i16, in %s: i4, out o: i15) {
  %c0_i12 = hw.constant 0 : i12
  %rhs = comb.concat %c0_i12, %s : i12, i4
  %shl = comb.shl %x, %rhs : i16
  %res = comb.extract %shl from 1 : (i16) -> i15
  hw.output %res : i15
}

// Negative test: when the dropped upper bits of rhs are not known zero,
// truncating rhs could change out-of-range shift behavior and must not fire.
// CHECK-LABEL: hw.module @narrowShlUnknownRhsUpperBitsNegative(
// CHECK-NEXT:    %[[SHL:.+]] = comb.shl %x, %rhs : i16
// CHECK-NEXT:    %[[RES:.+]] = comb.extract %[[SHL]] from 0 : (i16) -> i12
// CHECK-NEXT:    hw.output %[[RES]] : i12
hw.module @narrowShlUnknownRhsUpperBitsNegative(in %x: i16, in %rhs: i16, out o: i12) {
  %shl = comb.shl %x, %rhs : i16
  %res = comb.extract %shl from 0 : (i16) -> i12
  hw.output %res : i12
}

// Ensure a single-bit extract from bit 0 of `shl(1, zext(s))` still folds to
// an equality comparison rather than narrowing to a 1-bit `comb.shl`.
// CHECK-LABEL: hw.module @narrowShlSingleBitExtractToICmp(
// CHECK-NEXT:    %[[C0:.+]] = hw.constant 0 : i4
// CHECK-NEXT:    %[[CMP:.+]] = comb.icmp eq %s, %[[C0]] : i4
// CHECK-NEXT:    hw.output %[[CMP]] : i1
hw.module @narrowShlSingleBitExtractToICmp(in %s: i4, out o: i1) {
  %c1_i8 = hw.constant 1 : i8
  %c0_i4 = hw.constant 0 : i4
  %rhs = comb.concat %c0_i4, %s : i4, i4
  %shl = comb.shl %c1_i8, %rhs : i8
  %res = comb.extract %shl from 0 : (i8) -> i1
  hw.output %res : i1
}

// CHECK-LABEL: hw.module @muxOfArrayInjectSameConstIdx(
// CHECK-DAG: %[[C1:.+]] = hw.constant 1 : i2
// CHECK-DAG: %[[OLD:.+]] = hw.array_get %arr[%[[C1]]] : !hw.array<4xi8>, i2
// CHECK-DAG: %[[ELEM:.+]] = comb.mux %c, %v, %[[OLD]] : i8
// CHECK: %[[INJ:.+]] = hw.array_inject %arr[%[[C1]]], %[[ELEM]] {sv.namehint = "picked"} : !hw.array<4xi8>, i2
// CHECK-NEXT: hw.output %[[INJ]] : !hw.array<4xi8>
hw.module @muxOfArrayInjectSameConstIdx(in %c: i1, in %arr: !hw.array<4xi8>, in %v: i8, out o: !hw.array<4xi8>) {
  %c1_i2 = hw.constant 1 : i2
  %inj = hw.array_inject %arr[%c1_i2], %v : !hw.array<4xi8>, i2
  %res = comb.mux %c, %inj, %arr {sv.namehint = "picked"} : !hw.array<4xi8>
  hw.output %res : !hw.array<4xi8>
}

// CHECK-LABEL: hw.module @muxOfArrayInjectFalseBranchConstIdx(
// CHECK-DAG: %[[C1:.+]] = hw.constant 1 : i2
// CHECK-DAG: %[[OLD:.+]] = hw.array_get %arr[%[[C1]]] : !hw.array<4xi8>, i2
// CHECK-DAG: %[[ELEM:.+]] = comb.mux %c, %[[OLD]], %v : i8
// CHECK: %[[INJ:.+]] = hw.array_inject %arr[%[[C1]]], %[[ELEM]] : !hw.array<4xi8>, i2
// CHECK-NEXT: hw.output %[[INJ]] : !hw.array<4xi8>
hw.module @muxOfArrayInjectFalseBranchConstIdx(in %c: i1, in %arr: !hw.array<4xi8>, in %v: i8, out o: !hw.array<4xi8>) {
  %c1_i2 = hw.constant 1 : i2
  %inj = hw.array_inject %arr[%c1_i2], %v : !hw.array<4xi8>, i2
  %res = comb.mux %c, %arr, %inj : !hw.array<4xi8>
  hw.output %res : !hw.array<4xi8>
}

// CHECK-LABEL: hw.module @muxOfTwoArrayInjectsSameDynIdx(
// CHECK-NEXT: %[[ELEM:.+]] = comb.mux %c, %v1, %v2 : i8
// CHECK-NEXT: %[[INJ:.+]] = hw.array_inject %arr[%idx], %[[ELEM]] : !hw.array<4xi8>, i2
// CHECK-NEXT: hw.output %[[INJ]] : !hw.array<4xi8>
hw.module @muxOfTwoArrayInjectsSameDynIdx(in %c: i1, in %arr: !hw.array<4xi8>, in %idx: i2, in %v1: i8, in %v2: i8, out o: !hw.array<4xi8>) {
  %inj1 = hw.array_inject %arr[%idx], %v1 : !hw.array<4xi8>, i2
  %inj2 = hw.array_inject %arr[%idx], %v2 : !hw.array<4xi8>, i2
  %res = comb.mux %c, %inj1, %inj2 : !hw.array<4xi8>
  hw.output %res : !hw.array<4xi8>
}

// Verify that sinking the mux unblocks downstream struct_extract forwarding
// on other fields even when the original struct_inject has multiple uses.
// CHECK-LABEL: hw.module @muxOfStructInjectMultiUseForwardExtract(
// CHECK-NEXT: %[[INJ:.+]] = hw.struct_inject %s["a"], %v : !hw.struct<a: i8, b: i4>
// CHECK-NEXT: %[[B:.+]] = hw.struct_extract %s["b"] : !hw.struct<a: i8, b: i4>
// CHECK-NEXT: hw.output %[[INJ]], %[[B]] : !hw.struct<a: i8, b: i4>, i4
// CHECK-NOT: comb.mux
hw.module @muxOfStructInjectMultiUseForwardExtract(in %c: i1, in %s: !hw.struct<a: i8, b: i4>, in %v: i8, out o_inj: !hw.struct<a: i8, b: i4>, out o_b: i4) {
  %inj = hw.struct_inject %s["a"], %v : !hw.struct<a: i8, b: i4>
  %res = comb.mux %c, %inj, %s : !hw.struct<a: i8, b: i4>
  %b = hw.struct_extract %res["b"] : !hw.struct<a: i8, b: i4>
  hw.output %inj, %b : !hw.struct<a: i8, b: i4>, i4
}

// CHECK-LABEL: hw.module @muxOfStructInjectTrueBranch(
// CHECK-NEXT: %[[OLD:.+]] = hw.struct_extract %s["a"] : !hw.struct<a: i8, b: i4>
// CHECK-NEXT: %[[FIELD:.+]] = comb.mux %c, %v, %[[OLD]] : i8
// CHECK-NEXT: %[[INJ:.+]] = hw.struct_inject %s["a"], %[[FIELD]] {sv.namehint = "picked"} : !hw.struct<a: i8, b: i4>
// CHECK-NEXT: hw.output %[[INJ]] : !hw.struct<a: i8, b: i4>
hw.module @muxOfStructInjectTrueBranch(in %c: i1, in %s: !hw.struct<a: i8, b: i4>, in %v: i8, out o: !hw.struct<a: i8, b: i4>) {
  %inj = hw.struct_inject %s["a"], %v : !hw.struct<a: i8, b: i4>
  %res = comb.mux %c, %inj, %s {sv.namehint = "picked"} : !hw.struct<a: i8, b: i4>
  hw.output %res : !hw.struct<a: i8, b: i4>
}

// CHECK-LABEL: hw.module @muxOfStructInjectFalseBranch(
// CHECK-NEXT: %[[OLD:.+]] = hw.struct_extract %s["b"] : !hw.struct<a: i8, b: i4>
// CHECK-NEXT: %[[FIELD:.+]] = comb.mux %c, %[[OLD]], %v : i4
// CHECK-NEXT: %[[INJ:.+]] = hw.struct_inject %s["b"], %[[FIELD]] : !hw.struct<a: i8, b: i4>
// CHECK-NEXT: hw.output %[[INJ]] : !hw.struct<a: i8, b: i4>
hw.module @muxOfStructInjectFalseBranch(in %c: i1, in %s: !hw.struct<a: i8, b: i4>, in %v: i4, out o: !hw.struct<a: i8, b: i4>) {
  %inj = hw.struct_inject %s["b"], %v : !hw.struct<a: i8, b: i4>
  %res = comb.mux %c, %s, %inj : !hw.struct<a: i8, b: i4>
  hw.output %res : !hw.struct<a: i8, b: i4>
}

// CHECK-LABEL: hw.module @muxOfTwoStructInjectsSameField(
// CHECK-NEXT: %[[FIELD:.+]] = comb.mux %c, %v1, %v2 : i8
// CHECK-NEXT: %[[INJ:.+]] = hw.struct_inject %s["a"], %[[FIELD]] : !hw.struct<a: i8, b: i4>
// CHECK-NEXT: hw.output %[[INJ]] : !hw.struct<a: i8, b: i4>
hw.module @muxOfTwoStructInjectsSameField(in %c: i1, in %s: !hw.struct<a: i8, b: i4>, in %v1: i8, in %v2: i8, out o: !hw.struct<a: i8, b: i4>) {
  %inj1 = hw.struct_inject %s["a"], %v1 : !hw.struct<a: i8, b: i4>
  %inj2 = hw.struct_inject %s["a"], %v2 : !hw.struct<a: i8, b: i4>
  %res = comb.mux %c, %inj1, %inj2 : !hw.struct<a: i8, b: i4>
  hw.output %res : !hw.struct<a: i8, b: i4>
}

// CHECK-LABEL: hw.module @multiUseWideConcatExtracts(
// CHECK-NOT: comb.concat
// CHECK-NOT: comb.extract
// CHECK: hw.output %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7, %x8, %x9, %x10, %x11, %x12, %x13, %x14, %x15
hw.module @multiUseWideConcatExtracts(
    in %x0: i2, in %x1: i2, in %x2: i2, in %x3: i2,
    in %x4: i2, in %x5: i2, in %x6: i2, in %x7: i2,
    in %x8: i2, in %x9: i2, in %x10: i2, in %x11: i2,
    in %x12: i2, in %x13: i2, in %x14: i2, in %x15: i2,
    out o0: i2, out o1: i2, out o2: i2, out o3: i2,
    out o4: i2, out o5: i2, out o6: i2, out o7: i2,
    out o8: i2, out o9: i2, out o10: i2, out o11: i2,
    out o12: i2, out o13: i2, out o14: i2, out o15: i2) {
  %cat = comb.concat %x15, %x14, %x13, %x12, %x11, %x10, %x9, %x8, %x7, %x6, %x5, %x4, %x3, %x2, %x1, %x0 : i2, i2, i2, i2, i2, i2, i2, i2, i2, i2, i2, i2, i2, i2, i2, i2
  %e0 = comb.extract %cat from 0 : (i32) -> i2
  %e1 = comb.extract %cat from 2 : (i32) -> i2
  %e2 = comb.extract %cat from 4 : (i32) -> i2
  %e3 = comb.extract %cat from 6 : (i32) -> i2
  %e4 = comb.extract %cat from 8 : (i32) -> i2
  %e5 = comb.extract %cat from 10 : (i32) -> i2
  %e6 = comb.extract %cat from 12 : (i32) -> i2
  %e7 = comb.extract %cat from 14 : (i32) -> i2
  %e8 = comb.extract %cat from 16 : (i32) -> i2
  %e9 = comb.extract %cat from 18 : (i32) -> i2
  %e10 = comb.extract %cat from 20 : (i32) -> i2
  %e11 = comb.extract %cat from 22 : (i32) -> i2
  %e12 = comb.extract %cat from 24 : (i32) -> i2
  %e13 = comb.extract %cat from 26 : (i32) -> i2
  %e14 = comb.extract %cat from 28 : (i32) -> i2
  %e15 = comb.extract %cat from 30 : (i32) -> i2
  hw.output %e0, %e1, %e2, %e3, %e4, %e5, %e6, %e7, %e8, %e9, %e10, %e11, %e12, %e13, %e14, %e15 : i2, i2, i2, i2, i2, i2, i2, i2, i2, i2, i2, i2, i2, i2, i2, i2
}

// CHECK-LABEL: hw.module @multiUseWideConcatExtractsAllOneBit(
// CHECK-NOT: comb.concat
// CHECK-NOT: comb.extract
// CHECK: hw.output %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7, %x8, %x9, %x10, %x11, %x12, %x13, %x14, %x15
hw.module @multiUseWideConcatExtractsAllOneBit(
    in %x0: i1, in %x1: i1, in %x2: i1, in %x3: i1,
    in %x4: i1, in %x5: i1, in %x6: i1, in %x7: i1,
    in %x8: i1, in %x9: i1, in %x10: i1, in %x11: i1,
    in %x12: i1, in %x13: i1, in %x14: i1, in %x15: i1,
    out o0: i1, out o1: i1, out o2: i1, out o3: i1,
    out o4: i1, out o5: i1, out o6: i1, out o7: i1,
    out o8: i1, out o9: i1, out o10: i1, out o11: i1,
    out o12: i1, out o13: i1, out o14: i1, out o15: i1) {
  %cat = comb.concat %x15, %x14, %x13, %x12, %x11, %x10, %x9, %x8, %x7, %x6, %x5, %x4, %x3, %x2, %x1, %x0 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
  %e0 = comb.extract %cat from 0 : (i16) -> i1
  %e1 = comb.extract %cat from 1 : (i16) -> i1
  %e2 = comb.extract %cat from 2 : (i16) -> i1
  %e3 = comb.extract %cat from 3 : (i16) -> i1
  %e4 = comb.extract %cat from 4 : (i16) -> i1
  %e5 = comb.extract %cat from 5 : (i16) -> i1
  %e6 = comb.extract %cat from 6 : (i16) -> i1
  %e7 = comb.extract %cat from 7 : (i16) -> i1
  %e8 = comb.extract %cat from 8 : (i16) -> i1
  %e9 = comb.extract %cat from 9 : (i16) -> i1
  %e10 = comb.extract %cat from 10 : (i16) -> i1
  %e11 = comb.extract %cat from 11 : (i16) -> i1
  %e12 = comb.extract %cat from 12 : (i16) -> i1
  %e13 = comb.extract %cat from 13 : (i16) -> i1
  %e14 = comb.extract %cat from 14 : (i16) -> i1
  %e15 = comb.extract %cat from 15 : (i16) -> i1
  hw.output %e0, %e1, %e2, %e3, %e4, %e5, %e6, %e7, %e8, %e9, %e10, %e11, %e12, %e13, %e14, %e15 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
}

// CHECK-LABEL: hw.module @extractConcatWithZeroWidthOperands(
// CHECK-NEXT: %[[ZERO:.+]] = hw.constant 0 : i0
// CHECK-NEXT: %[[E0:.+]] = comb.extract %a from 0 : (i2) -> i1
// CHECK-NEXT: %[[E1:.+]] = comb.extract %a from 1 : (i2) -> i1
// CHECK-NEXT: %[[E2:.+]] = comb.extract %a from 0 : (i2) -> i1
// CHECK-NEXT: %[[B1:.+]] = comb.extract %b from 1 : (i2) -> i1
// CHECK-NEXT: %[[A0:.+]] = comb.extract %a from 0 : (i2) -> i1
// CHECK-NEXT: %[[SPAN:.+]] = comb.concat %[[A0]], %[[B1]] : i1, i1
// CHECK-NEXT: hw.output %[[E0]], %[[E1]], %[[E2]], %[[SPAN]], %[[ZERO]] : i1, i1, i1, i2, i0
hw.module @extractConcatWithZeroWidthOperands(
    in %a: i2, in %b: i2, in %z: i0,
    out o0: i1, out o1: i1, out o2: i1, out o3: i2, out o4: i0) {
  %cat_lsb_i0 = comb.concat %a, %z : i2, i0
  %e0 = comb.extract %cat_lsb_i0 from 0 : (i2) -> i1
  %e1 = comb.extract %cat_lsb_i0 from 1 : (i2) -> i1

  %cat_msb_i0 = comb.concat %z, %a : i0, i2
  %e2 = comb.extract %cat_msb_i0 from 0 : (i2) -> i1

  %cat_mid_i0 = comb.concat %a, %z, %b : i2, i0, i2
  %e3 = comb.extract %cat_mid_i0 from 1 : (i4) -> i2

  %e4 = comb.extract %cat_lsb_i0 from 2 : (i2) -> i0
  hw.output %e0, %e1, %e2, %e3, %e4 : i1, i1, i1, i2, i0
}

// CHECK-LABEL: hw.module @multiUseWideConcatExtractsWithZeroWidth(
// CHECK-NOT: comb.concat
// CHECK-DAG: %[[X0_0:.+]] = comb.extract %x0 from 0 : (i2) -> i1
// CHECK-DAG: %[[X0_1:.+]] = comb.extract %x0 from 1 : (i2) -> i1
// CHECK-DAG: %[[X7_0:.+]] = comb.extract %x7 from 0 : (i2) -> i1
// CHECK-DAG: %[[X7_1:.+]] = comb.extract %x7 from 1 : (i2) -> i1
// CHECK: hw.output %[[X0_0]], %[[X0_1]], {{.+}}, %[[X7_0]], %[[X7_1]] :
hw.module @multiUseWideConcatExtractsWithZeroWidth(
    in %x0: i2, in %x1: i2, in %x2: i2, in %x3: i2,
    in %x4: i2, in %x5: i2, in %x6: i2, in %x7: i2,
    in %z: i0,
    out o0: i1, out o1: i1, out o2: i1, out o3: i1,
    out o4: i1, out o5: i1, out o6: i1, out o7: i1,
    out o8: i1, out o9: i1, out o10: i1, out o11: i1,
    out o12: i1, out o13: i1, out o14: i1, out o15: i1) {
  %cat = comb.concat %x7, %z, %x6, %z, %x5, %z, %x4, %z, %x3, %z, %x2, %z, %x1, %z, %x0, %z : i2, i0, i2, i0, i2, i0, i2, i0, i2, i0, i2, i0, i2, i0, i2, i0
  %e0 = comb.extract %cat from 0 : (i16) -> i1
  %e1 = comb.extract %cat from 1 : (i16) -> i1
  %e2 = comb.extract %cat from 2 : (i16) -> i1
  %e3 = comb.extract %cat from 3 : (i16) -> i1
  %e4 = comb.extract %cat from 4 : (i16) -> i1
  %e5 = comb.extract %cat from 5 : (i16) -> i1
  %e6 = comb.extract %cat from 6 : (i16) -> i1
  %e7 = comb.extract %cat from 7 : (i16) -> i1
  %e8 = comb.extract %cat from 8 : (i16) -> i1
  %e9 = comb.extract %cat from 9 : (i16) -> i1
  %e10 = comb.extract %cat from 10 : (i16) -> i1
  %e11 = comb.extract %cat from 11 : (i16) -> i1
  %e12 = comb.extract %cat from 12 : (i16) -> i1
  %e13 = comb.extract %cat from 13 : (i16) -> i1
  %e14 = comb.extract %cat from 14 : (i16) -> i1
  %e15 = comb.extract %cat from 15 : (i16) -> i1
  hw.output %e0, %e1, %e2, %e3, %e4, %e5, %e6, %e7, %e8, %e9, %e10, %e11, %e12, %e13, %e14, %e15 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
}

// Verify batched wide-concat extract rewriting preserves SSA dominance when
// extract users span multiple blocks and materialize new extract/concat ops.
// CHECK-LABEL: func.func @multiUseWideConcatExtractsDominance(
// CHECK-NEXT:    cf.cond_br %{{.+}}, ^bb1, ^bb2
// CHECK-NEXT:  ^bb1:
// CHECK:         comb.concat
// CHECK:         return
// CHECK-NEXT:  ^bb2:
// CHECK:         comb.concat
// CHECK:         return
func.func @multiUseWideConcatExtractsDominance(
    %cond: i1,
    %x0: i2, %x1: i2, %x2: i2, %x3: i2,
    %x4: i2, %x5: i2, %x6: i2, %x7: i2,
    %x8: i2, %x9: i2, %x10: i2, %x11: i2,
    %x12: i2, %x13: i2, %x14: i2, %x15: i2) -> i2 {
  %cat = comb.concat %x15, %x14, %x13, %x12, %x11, %x10, %x9, %x8, %x7, %x6, %x5, %x4, %x3, %x2, %x1, %x0 : i2, i2, i2, i2, i2, i2, i2, i2, i2, i2, i2, i2, i2, i2, i2, i2
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %e0 = comb.extract %cat from 1 : (i32) -> i2
  %e1 = comb.extract %cat from 3 : (i32) -> i2
  %e2 = comb.extract %cat from 5 : (i32) -> i2
  %e3 = comb.extract %cat from 7 : (i32) -> i2
  %e4 = comb.extract %cat from 9 : (i32) -> i2
  %e5 = comb.extract %cat from 11 : (i32) -> i2
  %e6 = comb.extract %cat from 13 : (i32) -> i2
  %e7 = comb.extract %cat from 15 : (i32) -> i2
  %r1 = comb.xor %e0, %e1, %e2, %e3, %e4, %e5, %e6, %e7 : i2
  return %r1 : i2
^bb2:
  %e8 = comb.extract %cat from 17 : (i32) -> i2
  %e9 = comb.extract %cat from 19 : (i32) -> i2
  %e10 = comb.extract %cat from 21 : (i32) -> i2
  %e11 = comb.extract %cat from 23 : (i32) -> i2
  %e12 = comb.extract %cat from 25 : (i32) -> i2
  %e13 = comb.extract %cat from 27 : (i32) -> i2
  %e14 = comb.extract %cat from 29 : (i32) -> i2
  %e15 = comb.extract %cat from 1 : (i32) -> i2
  %r2 = comb.xor %e8, %e9, %e10, %e11, %e12, %e13, %e14, %e15 : i2
  return %r2 : i2
}
