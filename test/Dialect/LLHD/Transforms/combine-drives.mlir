// RUN: circt-opt --llhd-combine-drives %s | FileCheck %s

// Basic aggregation of drives through multiple layers of aggregates.
// CHECK-LABEL: @Basic
hw.module @Basic(in %u0: i42, in %u1: i42, in %u2: i42, in %u3: i20, in %u4: i22) {
  %c0_i2 = hw.constant 0 : i2
  %c1_i2 = hw.constant 1 : i2
  %false = hw.constant false
  %true = hw.constant true
  %c0_i6 = hw.constant 0 : i6
  %c20_i6 = hw.constant 20 : i6
  %0 = builtin.unrealized_conversion_cast to !hw.struct<a: !hw.array<3xi42>, b: i42>
  // CHECK: %s = llhd.sig
  // CHECK-NEXT: [[STRUCT:%.+]] = hw.struct_create ([[A:%.+]], [[B:%.+]])
  // CHECK-NEXT: llhd.assign %s, [[STRUCT]]
  %s = llhd.sig %0 : <!hw.struct<a: !hw.array<3xi42>, b: i42>>
  // CHECK-NEXT: [[A]] = hw.array_create %u2, %u1, %u0
  %a = llhd.sig.struct_extract %s["a"] : <!hw.struct<a: !hw.array<3xi42>, b: i42>>
  %a12 = llhd.sig.array_slice %a at %c1_i2 : <!hw.array<3xi42>> -> <!hw.array<2xi42>>
  %a0 = llhd.sig.array_get %a[%c0_i2] : <!hw.array<3xi42>>
  %a1 = llhd.sig.array_get %a12[%false] : <!hw.array<2xi42>>
  %a2 = llhd.sig.array_get %a12[%true] : <!hw.array<2xi42>>
  llhd.assign %a0, %u0 : i42  // s.a[0] = u0
  llhd.assign %a1, %u1 : i42  // s.a[2:1][0] = u1
  llhd.assign %a2, %u2 : i42  // s.a[2:1][1] = u2
  // CHECK-NEXT: [[B]] = comb.concat %u4, %u3
  %bX = llhd.sig.struct_extract %s["b"] : <!hw.struct<a: !hw.array<3xi42>, b: i42>>
  %bY = llhd.sig.struct_extract %s["b"] : <!hw.struct<a: !hw.array<3xi42>, b: i42>>
  %b0 = llhd.sig.extract %bX from %c0_i6 : <i42> -> <i20>
  %b1 = llhd.sig.extract %bY from %c20_i6 : <i42> -> <i22>
  llhd.assign %b0, %u3 : i20  // s.b[19:0] = u3
  llhd.assign %b1, %u4 : i22  // s.b[41:20] = u4
}

// CHECK-LABEL: @DriveParameters
hw.module @DriveParameters(in %u: i21, in %v: i21, in %e: i1) {
  %c0_i42 = hw.constant 0 : i42
  %c0_i6 = hw.constant 0 : i6
  %c21_i6 = hw.constant 21 : i6
  // CHECK: [[T1:%.+]] = llhd.constant_time <0ns, 1d>
  %1 = llhd.constant_time <0ns, 1d>
  // CHECK-NEXT: %a = llhd.sig
  %a = llhd.sig %c0_i42 : <i42>
  // CHECK-NEXT: [[TMP:%.+]] = comb.concat %v, %u
  // CHECK-NEXT: llhd.assign %a, [[TMP]] :
  // CHECK-NEXT: [[TMP:%.+]] = comb.concat %u, %v
  // CHECK-NEXT: llhd.assign %a, [[TMP]] if %e :
  // CHECK-NEXT: [[TMP:%.+]] = comb.concat %u, %u
  // CHECK-NEXT: llhd.drv %a, [[TMP]] after [[T1]] :
  // CHECK-NEXT: [[TMP:%.+]] = comb.concat %v, %v
  // CHECK-NEXT: llhd.drv %a, [[TMP]] after [[T1]] if %e :
  %a0 = llhd.sig.extract %a from %c0_i6 : <i42> -> <i21>
  %a1 = llhd.sig.extract %a from %c21_i6 : <i42> -> <i21>
  llhd.assign %a0, %u : i21
  llhd.assign %a1, %v : i21
  llhd.assign %a0, %v if %e : i21
  llhd.assign %a1, %u if %e : i21
  llhd.drv %a0, %u after %1 : i21
  llhd.drv %a1, %u after %1 : i21
  llhd.drv %a0, %v after %1 if %e : i21
  llhd.drv %a1, %v after %1 if %e : i21
}

// CHECK-LABEL: @DrivesToBlockArgSignals
hw.module @DrivesToBlockArgSignals(in %a: !llhd.ref<i42>, in %u: i20, in %v: i22) {
  // CHECK-DAG: [[TMP:%.+]] = comb.concat %v, %u
  // CHECK-DAG: llhd.assign %a, [[TMP]]
  %c0_i6 = hw.constant 0 : i6
  %c20_i6 = hw.constant 20 : i6
  %1 = llhd.sig.extract %a from %c0_i6 : <i42> -> <i20>
  %2 = llhd.sig.extract %a from %c20_i6 : <i42> -> <i22>
  llhd.assign %1, %u : i20
  llhd.assign %2, %v : i22
}

// CHECK-LABEL: @DrivesToOpaqueSignals
hw.module @DrivesToOpaqueSignals(in %u: i20, in %v: i22) {
  // CHECK-DAG: [[A:%.+]] = builtin.unrealized_conversion_cast
  // CHECK-DAG: [[TMP:%.+]] = comb.concat %v, %u
  // CHECK-DAG: llhd.assign [[A]], [[TMP]]
  %c0_i6 = hw.constant 0 : i6
  %c20_i6 = hw.constant 20 : i6
  %a = builtin.unrealized_conversion_cast to !llhd.ref<i42>
  %1 = llhd.sig.extract %a from %c0_i6 : <i42> -> <i20>
  %2 = llhd.sig.extract %a from %c20_i6 : <i42> -> <i22>
  llhd.assign %1, %u : i20
  llhd.assign %2, %v : i22
}

// CHECK-LABEL: @SkipDynamicExtract
hw.module @SkipDynamicExtract(in %u: i6, in %v: i8) {
  %1 = builtin.unrealized_conversion_cast to i42
  %a = llhd.sig %1 : <i42>
  // CHECK: [[TMP:%.+]] = llhd.sig.extract %a from %u
  // CHECK: llhd.assign [[TMP]], %v
  %2 = llhd.sig.extract %a from %u : <i42> -> <i8>
  llhd.assign %2, %v : i8
}

// CHECK-LABEL: @SkipDynamicArraySlice
hw.module @SkipDynamicArraySlice(in %u: i6, in %v: !hw.array<8xi42>) {
  %1 = builtin.unrealized_conversion_cast to !hw.array<42xi42>
  %a = llhd.sig %1 : <!hw.array<42xi42>>
  // CHECK: [[TMP:%.+]] = llhd.sig.array_slice %a at %u
  // CHECK: llhd.assign [[TMP]], %v
  %2 = llhd.sig.array_slice %a at %u : <!hw.array<42xi42>> -> <!hw.array<8xi42>>
  llhd.assign %2, %v : !hw.array<8xi42>
}

// CHECK-LABEL: @SkipDynamicArrayGet
hw.module @SkipDynamicArrayGet(in %u: i6, in %v: i42) {
  %1 = builtin.unrealized_conversion_cast to !hw.array<42xi42>
  %a = llhd.sig %1 : <!hw.array<42xi42>>
  // CHECK: [[TMP:%.+]] = llhd.sig.array_get %a[%u]
  // CHECK: llhd.assign [[TMP]], %v
  %2 = llhd.sig.array_get %a[%u] : <!hw.array<42xi42>>
  llhd.assign %2, %v : i42
}

// CHECK-LABEL: @SkipIfGapsPresentAndDefaultValueUnknown
hw.module @SkipIfGapsPresentAndDefaultValueUnknown(in %a: !llhd.ref<i42>, in %u: i11, in %v: i30) {
  %c0_i6 = hw.constant 0 : i6
  %c12_i6 = hw.constant 12 : i6
  // Bit 11 is not covered.
  // CHECK: [[TMP1:%.+]] = llhd.sig.extract %a from %c0_i6
  // CHECK: [[TMP2:%.+]] = llhd.sig.extract %a from %c12_i6
  // CHECK: llhd.assign [[TMP1]], %u
  // CHECK: llhd.assign [[TMP2]], %v
  %2 = llhd.sig.extract %a from %c0_i6 : <i42> -> <i11>
  %3 = llhd.sig.extract %a from %c12_i6 : <i42> -> <i30>
  llhd.assign %2, %u : i11
  llhd.assign %3, %v : i30
}

// CHECK-LABEL: @SkipIfOverlapsPresent
hw.module @SkipIfOverlapsPresent(in %u: i13, in %v: i30) {
  %c0_i6 = hw.constant 0 : i6
  %c12_i6 = hw.constant 12 : i6
  %1 = builtin.unrealized_conversion_cast to i42
  %a = llhd.sig %1 : <i42>
  // Bit 12 is covered twice.
  // CHECK: [[TMP1:%.+]] = llhd.sig.extract %a from %c0_i6
  // CHECK: [[TMP2:%.+]] = llhd.sig.extract %a from %c12_i6
  // CHECK: llhd.assign [[TMP1]], %u
  // CHECK: llhd.assign [[TMP2]], %v
  %2 = llhd.sig.extract %a from %c0_i6 : <i42> -> <i13>
  %3 = llhd.sig.extract %a from %c12_i6 : <i42> -> <i30>
  llhd.assign %2, %u : i13
  llhd.assign %3, %v : i30
}

// CHECK-LABEL: @RegressionOverlappingDrives
hw.module @RegressionOverlappingDrives(in %u: i153, in %v: i5) {
  %c42_i8 = hw.constant 42 : i8
  %a = llhd.sig %u : <i153>
  // CHECK: llhd.assign %a, %u
  llhd.assign %a, %u : i153
  // CHECK: [[TMP:%.+]] = llhd.sig.extract
  // CHECK: llhd.assign [[TMP]], %v
  %1 = llhd.sig.extract %a from %c42_i8 : <i153> -> <i5>
  llhd.assign %1, %v : i5
}

// CHECK-LABEL: @IgnoreNestedSignalUsers
hw.module @IgnoreNestedSignalUsers(in %u: i20, in %v: i22) {
  %c0_i6 = hw.constant 0 : i6
  %c20_i6 = hw.constant 20 : i6
  %1 = builtin.unrealized_conversion_cast to i42

  %a = llhd.sig %1 : <i42>
  // CHECK: [[TMP1:%.+]] = llhd.sig.extract %a from %c0_i6
  // CHECK: [[TMP2:%.+]] = llhd.sig.extract %a from %c20_i6
  %2 = llhd.sig.extract %a from %c0_i6 : <i42> -> <i20>
  %3 = llhd.sig.extract %a from %c20_i6 : <i42> -> <i22>
  // CHECK: llhd.assign [[TMP1]], %u
  llhd.assign %2, %u : i20
  llhd.process {
    // CHECK: llhd.assign [[TMP2]], %v
    llhd.assign %3, %v : i22
    llhd.halt
  }

  %b = llhd.sig %1 : <i42>
  // CHECK: [[TMP1:%.+]] = llhd.sig.extract %b from %c0_i6
  %4 = llhd.sig.extract %b from %c0_i6 : <i42> -> <i20>
  // CHECK: llhd.assign [[TMP1]], %u
  llhd.assign %4, %u : i20
  llhd.process {
    // CHECK: [[TMP2:%.+]] = llhd.sig.extract %b from %c20_i6
    %5 = llhd.sig.extract %b from %c20_i6 : <i42> -> <i22>
    // CHECK: llhd.assign [[TMP2]], %v
    llhd.assign %5, %v : i22
    llhd.halt
  }
}

// Driving a single array element still requires an aggregate to be created.
// CHECK-LABEL: @RegressionSingleElementArray
hw.module @RegressionSingleElementArray(in %u: i1) {
  %c0_i0 = hw.constant 0 : i0
  %0 = builtin.unrealized_conversion_cast to !hw.array<1xi1>
  // CHECK: %a = llhd.sig
  // CHECK-NEXT: [[TMP:%.+]] = hw.array_create %u
  // CHECK-NEXT: llhd.assign %a, [[TMP]] :
  %a = llhd.sig %0 : <!hw.array<1xi1>>
  %2 = llhd.sig.array_get %a[%c0_i0] : <!hw.array<1xi1>>
  llhd.assign %2, %u : i1
}

// Driving a single struct field still requires an aggregate to be created.
// CHECK-LABEL: @RegressionSingleFieldStruct
hw.module @RegressionSingleFieldStruct(in %u: i1) {
  %c0_i0 = hw.constant 0 : i0
  %0 = builtin.unrealized_conversion_cast to !hw.struct<x: i1>
  // CHECK: %a = llhd.sig
  // CHECK-NEXT: [[TMP:%.+]] = hw.struct_create (%u)
  // CHECK-NEXT: llhd.assign %a, [[TMP]] :
  %a = llhd.sig %0 : <!hw.struct<x: i1>>
  %2 = llhd.sig.struct_extract %a["x"] : <!hw.struct<x: i1>>
  llhd.assign %2, %u : i1
}

// Partially driven signals with no unknown uses and a known default value use
// the default value to fill in gaps.
// CHECK-LABEL: @FillIntegerGaps
hw.module @FillIntegerGaps(in %u: i42) {
  %c0_i7 = hw.constant 0 : i7
  %c0_i126 = hw.constant 0 : i126
  // CHECK: %a = llhd.sig %c0_i126 :
  // CHECK-NEXT: [[TMP:%.+]] = comb.concat [[DEFAULT:%.+]], %u
  // CHECK-NEXT: llhd.assign %a, [[TMP]] :
  // CHECK-NEXT: [[DEFAULT]] = comb.extract %c0_i126 from 42 : (i126) -> i84
  %a = llhd.sig %c0_i126 : <i126>
  %1 = llhd.sig.extract %a from %c0_i7 : <i126> -> <i42>
  llhd.assign %1, %u : i42
}

// Partially driven signals with no unknown uses and a known default value use
// the default value to fill in gaps.
// CHECK-LABEL: @FillStructGaps
hw.module @FillStructGaps(in %u: i42) {
  %c0_i7 = hw.constant 0 : i7
  %c0_i126 = hw.constant 0 : i126
  %0 = hw.bitcast %c0_i126 : (i126) -> !hw.struct<a: i42, b: i41, c: i43>
  // CHECK: %x = llhd.sig [[INIT:%.+]] :
  // CHECK-NEXT: [[TMP:%.+]] = hw.struct_create (%u, [[DEFAULT_B:%.+]], [[DEFAULT_C:%.+]])
  // CHECK-NEXT: llhd.assign %x, [[TMP]] :
  // CHECK-NEXT: [[DEFAULT_B]] = hw.struct_extract [[INIT]]["b"]
  // CHECK-NEXT: [[DEFAULT_C]] = hw.struct_extract [[INIT]]["c"]
  %x = llhd.sig %0 : <!hw.struct<a: i42, b: i41, c: i43>>
  %2 = llhd.sig.struct_extract %x["a"] : <!hw.struct<a: i42, b: i41, c: i43>>
  llhd.assign %2, %u : i42
}

// Partially driven signals with no unknown uses and a known default value use
// the default value to fill in gaps.
// CHECK-LABEL: @FillArrayGaps
hw.module @FillArrayGaps(in %u: i42) {
  %c0_i2 = hw.constant 0 : i2
  %c0_i126 = hw.constant 0 : i126
  %0 = hw.bitcast %c0_i126 : (i126) -> !hw.array<3xi42>
  // CHECK: %a = llhd.sig [[INIT:%.+]] :
  // CHECK-NEXT: [[TMP1:%.+]] = hw.array_create %u
  // CHECK-NEXT: [[TMP2:%.+]] = hw.array_concat [[DEFAULT:%.+]], [[TMP1]]
  // CHECK-NEXT: llhd.assign %a, [[TMP2]] :
  // CHECK-NEXT: %c1_i2 = hw.constant 1 : i2
  // CHECK-NEXT: [[DEFAULT]] = hw.array_slice [[INIT]][%c1_i2]
  %a = llhd.sig %0 : <!hw.array<3xi42>>
  %2 = llhd.sig.array_get %a[%c0_i2] : <!hw.array<3xi42>>
  llhd.assign %2, %u : i42
}

// Don't use default value to fill gaps if there are unknown signal uses. These
// might drive a signal value that would conflict with the additional default
// value drive.
// CHECK-LABEL: @SkipGapsOnUnknownUse
hw.module @SkipGapsOnUnknownUse(in %u: i42) {
  %c0_i7 = hw.constant 0 : i7
  %c42_i7 = hw.constant 42 : i7
  %c0_i126 = hw.constant 0 : i126
  %a = llhd.sig %c0_i126 : <i126>
  // CHECK: [[TMP1:%.+]] = llhd.sig.extract %a from %c0_i7
  // CHECK: [[TMP2:%.+]] = llhd.sig.extract %a from %c42_i7
  // CHECK: llhd.assign [[TMP1]], %u
  // CHECK: func.call @useSigI42([[TMP2]])
  %1 = llhd.sig.extract %a from %c0_i7 : <i126> -> <i42>
  %2 = llhd.sig.extract %a from %c42_i7 : <i126> -> <i42>
  llhd.assign %1, %u : i42
  func.call @useSigI42(%2) : (!llhd.ref<i42>) -> ()
}

// CHECK-LABEL: @Unions
hw.module @Unions(in %u : i42, in %v : i1337) {
  %c0_i1337 = hw.constant 0 : i1337
  %0 = hw.bitcast %c0_i1337 : (i1337) -> !hw.union<x: i42, y: i1337>
  // CHECK: %a = llhd.sig
  // CHECK-NEXT: [[A:%.+]] = hw.union_create "x", %u
  // CHECK-NEXT: llhd.assign %a, [[A]]
  %a = llhd.sig %0 : <!hw.union<x: i42, y: i1337>>
  %2 = llhd.sig.struct_extract %a["x"] : <!hw.union<x: i42, y: i1337>>
  llhd.assign %2, %u : i42
  // CHECK: %b = llhd.sig
  // CHECK-NEXT: [[B:%.+]] = hw.union_create "y", %v
  // CHECK-NEXT: llhd.assign %b, [[B]]
  %b = llhd.sig %0 : <!hw.union<x: i42, y: i1337>>
  %3 = llhd.sig.struct_extract %b["y"] : <!hw.union<x: i42, y: i1337>>
  llhd.assign %3, %v : i1337
}

// CHECK-LABEL: @UnionDefault
hw.module @UnionDefault(in %v: i1337) {
  %c0_i1337 = hw.constant 0 : i1337
  %0 = hw.bitcast %c0_i1337 : (i1337) -> !hw.union<x: i42, y: i1337>
  %1 = hw.struct_create (%0, %c0_i1337) : !hw.struct<u: !hw.union<x: i42, y: i1337>, v: i1337>
  // CHECK: %a = llhd.sig [[INIT:%.+]] :
  // CHECK-NEXT: [[TMP:%.+]] = hw.struct_create ([[DEFAULT:%.+]], %v)
  // CHECK-NEXT: llhd.assign %a, [[TMP]]
  // CHECK-NEXT: [[DEFAULT]] = hw.struct_extract [[INIT]]["u"]
  %a = llhd.sig %1 : <!hw.struct<u: !hw.union<x: i42, y: i1337>, v: i1337>>
  %3 = llhd.sig.struct_extract %a["v"] : <!hw.struct<u: !hw.union<x: i42, y: i1337>, v: i1337>>
  llhd.assign %3, %v : i1337
}

// CHECK-LABEL: @UnionConflict
hw.module @UnionConflict(in %u : i42, in %v : i1337) {
  %c0_i1337 = hw.constant 0 : i1337
  %0 = hw.bitcast %c0_i1337 : (i1337) -> !hw.union<x: i42, y: i1337>
  %a = llhd.sig %0 : <!hw.union<x: i42, y: i1337>>
  // Union covered twice via different variants.
  // CHECK: [[TMP1:%.+]] = llhd.sig.struct_extract %a["x"]
  // CHECK: [[TMP2:%.+]] = llhd.sig.struct_extract %a["y"]
  // CHECK: llhd.assign [[TMP1]], %u
  // CHECK: llhd.assign [[TMP2]], %v
  %2 = llhd.sig.struct_extract %a["x"] : <!hw.union<x: i42, y: i1337>>
  %3 = llhd.sig.struct_extract %a["y"] : <!hw.union<x: i42, y: i1337>>
  llhd.assign %2, %u : i42
  llhd.assign %3, %v : i1337
}

// A single whole-signal drive to a union (with a field projection so
// `CombineDrives` traces the signal) needs no `hw.union_create` wrapping and
// must be preserved as-is.
// CHECK-LABEL: @UnionSingleWholeDrive
hw.module @UnionSingleWholeDrive(in %u : !hw.union<x: i42, y: i1337>, out o : i42) {
  %c0_i1337 = hw.constant 0 : i1337
  %0 = hw.bitcast %c0_i1337 : (i1337) -> !hw.union<x: i42, y: i1337>
  // CHECK: %a = llhd.sig
  // CHECK-NEXT: llhd.assign %a, %u : !hw.union<x: i42, y: i1337>
  // CHECK-NEXT: %[[X_REF:.+]] = llhd.sig.struct_extract %a["x"]
  // CHECK-NEXT: %[[X_VAL:.+]] = llhd.prb %[[X_REF]] : i42
  // CHECK-NEXT: hw.output %[[X_VAL]] : i42
  %a = llhd.sig %0 : <!hw.union<x: i42, y: i1337>>
  llhd.assign %a, %u : !hw.union<x: i42, y: i1337>
  %1 = llhd.sig.struct_extract %a["x"] : <!hw.union<x: i42, y: i1337>>
  %2 = llhd.prb %1 : i42
  hw.output %2 : i42
}

// Whole-union drives to array elements must populate `completeDrives` on each
// union subsignal so the enclosing array signal can combine them.
// CHECK-LABEL: @UnionArrayElementWholeDrives
hw.module @UnionArrayElementWholeDrives(in %u0 : !hw.union<x: i42, y: i1337>, in %u1 : !hw.union<x: i42, y: i1337>) {
  %false = hw.constant false
  %true = hw.constant true
  %c0_i1337 = hw.constant 0 : i1337
  %u_zero = hw.bitcast %c0_i1337 : (i1337) -> !hw.union<x: i42, y: i1337>
  %arr_zero = hw.array_create %u_zero, %u_zero : !hw.union<x: i42, y: i1337>
  // CHECK: %arr = llhd.sig
  // CHECK-NEXT: %[[AGG:.+]] = hw.array_create %u1, %u0 : !hw.union<x: i42, y: i1337>
  // CHECK-NEXT: llhd.assign %arr, %[[AGG]] : !hw.array<2xunion<x: i42, y: i1337>>
  %arr = llhd.sig %arr_zero : <!hw.array<2x!hw.union<x: i42, y: i1337>>>
  %e0 = llhd.sig.array_get %arr[%false] : <!hw.array<2x!hw.union<x: i42, y: i1337>>>
  %e1 = llhd.sig.array_get %arr[%true] : <!hw.array<2x!hw.union<x: i42, y: i1337>>>
  llhd.assign %e0, %u0 : !hw.union<x: i42, y: i1337>
  llhd.assign %e1, %u1 : !hw.union<x: i42, y: i1337>
}

func.func private @useSigI42(%arg0: !llhd.ref<i42>)

hw.type_scope @WholeUnionTypes {
  hw.typedecl @U : !hw.union<x: i32>
}
!U = !hw.typealias<@WholeUnionTypes::@U, !hw.union<x: i32>>

// A whole drive to an aliased union needs only the array constructor.
// CHECK-LABEL: @WholeAliasedUnionArrayElement
hw.module @WholeAliasedUnionArrayElement(in %u : !U, out result : !hw.array<1x!U>) {
  %idx = hw.constant 0 : i0
  // CHECK: %a = llhd.sig
  // CHECK-NEXT: [[ARRAY:%.+]] = hw.array_create %u
  // CHECK-NEXT: llhd.assign %a, [[ARRAY]]
  %a = llhd.sig : <!hw.array<1x!U>>
  %element = llhd.sig.array_get %a[%idx] : <!hw.array<1x!U>>
  llhd.assign %element, %u : !U
  %value = llhd.prb %a : !hw.array<1x!U>
  hw.output %value : !hw.array<1x!U>
}

// CHECK-LABEL: @NetIntegerSlices
hw.module @NetIntegerSlices(in %a : i12, in %b : i13, out o : i25) {
  %c0_i5 = hw.constant 0 : i5
  %c12_i5 = hw.constant 12 : i5
  // CHECK: %n = llhd.net wire
  // CHECK-NEXT: %[[AGG:.+]] = comb.concat %b, %a : i13, i12
  // CHECK-NEXT: llhd.assign_net %n, %[[AGG]] : i25
  %n = llhd.net wire : <i25>
  %0 = llhd.net.extract %n from %c0_i5 : <i25> -> <i12>
  llhd.assign_net %0, %a : i12
  %1 = llhd.net.extract %n from %c12_i5 : <i25> -> <i13>
  llhd.assign_net %1, %b : i13
  %2 = llhd.prb_net %n : i25
  hw.output %2 : i25
}

// CHECK-LABEL: @ProjectionCycle
hw.module @ProjectionCycle(in %a : i8) {
  %c0 = hw.constant 0 : i3
  %t = llhd.constant_time <0ns, 1d>
  // CHECK: llhd.drv
  %0 = llhd.sig.extract %0 from %c0 : <i8> -> <i8>
  llhd.drv %0, %a after %t : i8
}

// Partially driven nets with no unknown uses fill the gaps with zero.
// CHECK-LABEL: @NetFillIntegerGaps
hw.module @NetFillIntegerGaps(in %a : i12, out o : i25) {
  %c0_i5 = hw.constant 0 : i5
  // CHECK: [[NET:%.+]] = llhd.net wire
  // CHECK: [[AGG:%.+]] = comb.concat [[GAP:%.+]], %a : i13, i12
  // CHECK: llhd.assign_net [[NET]], [[AGG]] : i25
  // CHECK: [[DEFAULT:%.+]] = hw.constant 0 : i25
  // CHECK: [[GAP]] = comb.extract [[DEFAULT]] from 12 : (i25) -> i13
  %n = llhd.net wire : <i25>
  %0 = llhd.net.extract %n from %c0_i5 : <i25> -> <i12>
  llhd.assign_net %0, %a : i12
  %1 = llhd.prb_net %n : i25
  hw.output %1 : i25
}

// CHECK-LABEL: @NetFillStructGaps
hw.module @NetFillStructGaps(in %u : i42) {
  // CHECK: [[NET:%.+]] = llhd.net wire
  // CHECK: [[TMP:%.+]] = hw.struct_create (%u, [[DEFAULT_B:%.+]], [[DEFAULT_C:%.+]])
  // CHECK: llhd.assign_net [[NET]], [[TMP]]
  // CHECK: [[ZERO:%.+]] = hw.constant 0 : i126
  // CHECK: [[INIT:%.+]] = hw.bitcast [[ZERO]] : (i126) -> !hw.struct<a: i42, b: i41, c: i43>
  // CHECK: [[DEFAULT_B]] = hw.struct_extract [[INIT]]["b"]
  // CHECK: [[DEFAULT_C]] = hw.struct_extract [[INIT]]["c"]
  %x = llhd.net wire : <!hw.struct<a: i42, b: i41, c: i43>>
  %0 = llhd.net.struct_extract %x["a"] : <!hw.struct<a: i42, b: i41, c: i43>>
  llhd.assign_net %0, %u : i42
}

// Don't fill gaps if there are unknown net uses.
// CHECK-LABEL: @NetSkipGapsOnUnknownUse
hw.module @NetSkipGapsOnUnknownUse(in %u : i42) {
  %c0_i7 = hw.constant 0 : i7
  %c42_i7 = hw.constant 42 : i7
  %n = llhd.net wire : <i126>
  // CHECK-NOT: hw.constant 0 : i126
  // CHECK-NOT: comb.concat
  %0 = llhd.net.extract %n from %c0_i7 : <i126> -> <i42>
  %1 = llhd.net.extract %n from %c42_i7 : <i126> -> <i42>
  llhd.assign_net %0, %u : i42
  func.call @useNetI42(%1) : (!llhd.net<i42>) -> ()
}

// Net kinds that don't resolve undriven bits to zero are left alone.
// CHECK-LABEL: @NetSkipGapsOnUnsupportedKind
hw.module @NetSkipGapsOnUnsupportedKind(in %a : i12) {
  %c0_i5 = hw.constant 0 : i5
  // CHECK-NOT: hw.constant 0 : i25
  // CHECK-NOT: comb.concat
  %n = llhd.net tri1 : <i25>
  %0 = llhd.net.extract %n from %c0_i5 : <i25> -> <i12>
  llhd.assign_net %0, %a : i12
}

func.func private @useNetI42(%arg0: !llhd.net<i42>)
