// RUN: circt-opt %s --convert-moore-to-core --verify-diagnostics | FileCheck %s

// CHECK-LABEL: func @FuncArgsAndReturns
// CHECK-SAME: (%arg0: i8, %arg1: i32, %arg2: i1) -> i8
func.func @FuncArgsAndReturns(%arg0: !moore.i8, %arg1: !moore.i32, %arg2: !moore.i1) -> !moore.i8 {
  // CHECK-NEXT: return %arg0 : i8
  return %arg0 : !moore.i8
}

// CHECK-LABEL: func @ControlFlow
// CHECK-SAME: (%arg0: i32, %arg1: i1)
func.func @ControlFlow(%arg0: !moore.i32, %arg1: i1) {
  // CHECK-NEXT:   cf.br ^bb1(%arg0 : i32)
  // CHECK-NEXT: ^bb1([[TMP:%.+]]: i32):
  // CHECK-NEXT:   cf.cond_br %arg1, ^bb1([[TMP]] : i32), ^bb2(%arg0 : i32)
  // CHECK-NEXT: ^bb2([[TMP:%.+]]: i32):
  // CHECK-NEXT:   return
  cf.br ^bb1(%arg0: !moore.i32)
^bb1(%0: !moore.i32):
  cf.cond_br %arg1, ^bb1(%0 : !moore.i32), ^bb2(%arg0 : !moore.i32)
^bb2(%1: !moore.i32):
  return
}

// CHECK-LABEL: func @Calls
// CHECK-SAME: (%arg0: i8, %arg1: i32, %arg2: i1) -> i8
func.func @Calls(%arg0: !moore.i8, %arg1: !moore.i32, %arg2: !moore.i1) -> !moore.i8 {
  // CHECK-NEXT: %true =
  // CHECK-NEXT: call @ControlFlow(%arg1, %true) : (i32, i1) -> ()
  // CHECK-NEXT: [[TMP:%.+]] = call @FuncArgsAndReturns(%arg0, %arg1, %arg2) : (i8, i32, i1) -> i8
  // CHECK-NEXT: return [[TMP]] : i8
  %true = hw.constant true
  call @ControlFlow(%arg1, %true) : (!moore.i32, i1) -> ()
  %0 = call @FuncArgsAndReturns(%arg0, %arg1, %arg2) : (!moore.i8, !moore.i32, !moore.i1) -> !moore.i8
  return %0 : !moore.i8
}

// CHECK-LABEL: func @UnrealizedConversionCast
func.func @UnrealizedConversionCast(%arg0: !moore.i8) -> !moore.i16 {
  // CHECK-NEXT: [[TMP:%.+]] = comb.concat %arg0, %arg0 : i8, i8
  // CHECK-NEXT: return [[TMP]] : i16
  %0 = builtin.unrealized_conversion_cast %arg0 : !moore.i8 to i8
  %1 = comb.concat %0, %0 : i8, i8
  %2 = builtin.unrealized_conversion_cast %1 : i16 to !moore.i16
  return %2 : !moore.i16
}

// CHECK-LABEL: func @Expressions
func.func @Expressions(%arg0: !moore.i1, %arg1: !moore.l1, %arg2: !moore.i6, %arg3: !moore.i5, %arg4: !moore.i1, %arg5: !moore.array<5 x i32>, %arg6: !moore.ref<i1>, %arg7: !moore.ref<!moore.array<5 x i32>>, %arg8: !moore.net<i1>, %arg9: !moore.net<!moore.array<5 x i32>>) {
  // CHECK-NEXT: comb.concat %arg0, %arg0 : i1, i1
  // CHECK-NEXT: comb.concat %arg1, %arg1 : i1, i1
  moore.concat %arg0, %arg0 : (!moore.i1, !moore.i1) -> !moore.i2
  moore.concat %arg1, %arg1 : (!moore.l1, !moore.l1) -> !moore.l2

  // CHECK-NEXT: comb.replicate %arg0 : (i1) -> i2
  // CHECK-NEXT: comb.replicate %arg1 : (i1) -> i2
  moore.replicate %arg0 : i1 -> i2
  moore.replicate %arg1 : l1 -> l2

  // CHECK-NEXT: %name = hw.wire %arg0 : i1
  %name = moore.assigned_variable %arg0 : !moore.i1

  // CHECK-NEXT: %c12_i32 = hw.constant 12 : i32
  // CHECK-NEXT: %c3_i6 = hw.constant 3 : i6
  moore.constant 12 : !moore.i32
  moore.constant 3 : !moore.i6

  // CHECK-NEXT: [[V0:%.+]] = hw.constant 0 : i5
  // CHECK-NEXT: [[V1:%.+]] = comb.concat [[V0]], %arg0 : i5, i1
  // CHECK-NEXT: comb.shl %arg2, [[V1]] : i6
  moore.shl %arg2, %arg0 : !moore.i6, !moore.i1

  // CHECK-NEXT: [[V2:%.+]] = comb.extract %arg2 from 5 : (i6) -> i1
  // CHECK-NEXT: [[V3:%.+]] = hw.constant false
  // CHECK-NEXT: [[V4:%.+]] = comb.icmp eq [[V2]], [[V3]] : i1
  // CHECK-NEXT: [[V5:%.+]] = comb.extract %arg2 from 0 : (i6) -> i5
  // CHECK-NEXT: [[V6:%.+]] = hw.constant -1 : i5
  // CHECK-NEXT: [[V7:%.+]] = comb.mux [[V4]], [[V5]], [[V6]] : i5
  // CHECK-NEXT: comb.shl %arg3, [[V7]] : i5
  moore.shl %arg3, %arg2 : !moore.i5, !moore.i6

  // CHECK-NEXT: [[V8:%.+]] = hw.constant 0 : i5
  // CHECK-NEXT: [[V9:%.+]] = comb.concat [[V8]], %arg0 : i5, i1
  // CHECK-NEXT: comb.shru %arg2, [[V9]] : i6
  moore.shr %arg2, %arg0 : !moore.i6, !moore.i1

  // CHECK-NEXT: comb.shrs %arg2, %arg2 : i6
  moore.ashr %arg2, %arg2 : !moore.i6, !moore.i6

  // CHECK-NEXT: [[V10:%.+]] = comb.extract %arg2 from 5 : (i6) -> i1
  // CHECK-NEXT: [[V11:%.+]] = hw.constant false
  // CHECK-NEXT: [[V12:%.+]] = comb.icmp eq [[V10]], [[V11]] : i1
  // CHECK-NEXT: [[V13:%.+]] = comb.extract %arg2 from 0 : (i6) -> i5
  // CHECK-NEXT: [[V14:%.+]] = hw.constant -1 : i5
  // CHECK-NEXT: [[V15:%.+]] = comb.mux [[V12]], [[V13]], [[V14]] : i5
  // CHECK-NEXT: comb.shrs %arg3, [[V15]] : i5
  moore.ashr %arg3, %arg2 : !moore.i5, !moore.i6

  // CHECK-NEXT: %c2_i32 = hw.constant 2 : i32
  %2 = moore.constant 2 : !moore.i32
  // CHECK-NEXT: %c0_i32 = hw.constant 0 : i32
  %c0 = moore.constant 0 : !moore.i32

  // CHECK-NEXT: comb.extract %arg2 from 2 : (i6) -> i2
  moore.extract %arg2 from 2 : !moore.i6 -> !moore.i2
  // CHECK-NEXT: [[V0:%.+]] = hw.constant 2 : i3
  // CHECK-NEXT: hw.array_slice %arg5[[[V0]]] : (!hw.array<5xi32>) -> !hw.array<2xi32>
  moore.extract %arg5 from 2 : !moore.array<5 x i32> -> !moore.array<2 x i32>
  // CHECK-NEXT: [[V0:%.+]] = hw.constant 2 : i3
  // CHECK-NEXT: hw.array_get %arg5[[[V0]]] : !hw.array<5xi32>
  moore.extract %arg5 from 2 : !moore.array<5 x i32> -> i32

  // CHECK-NEXT: [[C0:%.+]] = hw.constant 0 : i2
  // CHECK-NEXT: [[C1:%.+]] = hw.constant 0 : i2
  // CHECK-NEXT: comb.concat [[C0]], %arg2, [[C1]] : i2, i6, i2
  moore.extract %arg2 from -2 : !moore.i6 -> !moore.i10

  // CHECK-NEXT: [[C0:%.+]] = hw.constant 0 : i2
  // CHECK-NEXT: [[V0:%.+]] = comb.extract %arg2 from 4 : (i6) -> i2
  // CHECK-NEXT: comb.concat [[C0]], [[V0]] : i2, i2
  moore.extract %arg2 from 4 : !moore.i6 -> !moore.i4

  // CHECK-NEXT: [[V0:%.+]] = comb.extract %arg2 from 0 : (i6) -> i2
  // CHECK-NEXT: [[C0:%.+]] = hw.constant 0 : i2
  // CHECK-NEXT: comb.concat [[V0]], [[C0]] : i2, i2
  moore.extract %arg2 from -2 : !moore.i6 -> !moore.i4

  // CHECK-NEXT: hw.constant 0 : i4
  moore.extract %arg2 from -6 : !moore.i6 -> !moore.i4

  // CHECK-NEXT: hw.constant 0 : i4
  moore.extract %arg2 from 6 : !moore.i6 -> !moore.i4

  // CHECK-NEXT: [[V0:%.+]] = comb.extract %arg2 from 0 : (i6) -> i2
  // CHECK-NEXT: [[C0:%.+]] = hw.constant 0 : i2
  // CHECK-NEXT: [[V1:%.+]] = comb.concat [[V0]], [[C0]] : i2, i2
  // CHECK-NEXT: hw.bitcast [[V1]] : (i4) -> !hw.struct<a: i2, b: i2>
  moore.extract %arg2 from -2 : !moore.i6 -> !moore.struct<{a: i2, b: i2}>

  // CHECK-NEXT: [[V0:%.+]] = comb.extract %arg2 from 0 : (i6) -> i2
  // CHECK-NEXT: [[C0:%.+]] = hw.constant 0 : i2
  // CHECK-NEXT: [[V1:%.+]] = comb.concat [[V0]], [[C0]] : i2, i2
  // CHECK-NEXT: hw.bitcast [[V1]] : (i4) -> !hw.array<2xi2>
  moore.extract %arg2 from -2 : !moore.i6 -> !moore.array<2 x i2>

  // CHECK-NEXT: [[V0:%.+]] = comb.extract %arg2 from 0 : (i6) -> i4
  // CHECK-NEXT: hw.bitcast [[V0]] : (i4) -> !hw.struct<a: i2, b: i2>
  moore.extract %arg2 from 0 : !moore.i6 -> !moore.struct<{a: i2, b: i2}>

  // CHECK-NEXT: [[V0:%.+]] = comb.extract %arg2 from 1 : (i6) -> i4
  // CHECK-NEXT: hw.bitcast [[V0]] : (i4) -> !hw.struct<a: i2, b: i2>
  moore.extract %arg2 from 1 : !moore.i6 -> !moore.struct<{a: i2, b: i2}>

  // CHECK-NEXT: [[C0:%.+]] = hw.constant 0 : i2
  // CHECK-NEXT: [[V0:%.+]] = comb.extract %arg2 from 4 : (i6) -> i2
  // CHECK-NEXT: [[V1:%.+]] = comb.concat [[C0]], [[V0]] : i2, i2
  // CHECK-NEXT: hw.bitcast [[V1]] : (i4) -> !hw.struct<a: i2, b: i2>
  moore.extract %arg2 from 4 : !moore.i6 -> !moore.struct<{a: i2, b: i2}>

  // CHECK:      [[C0:%.+]] = hw.aggregate_constant [0 : i32, 0 : i32] : !hw.array<2xi32>
  // CHECK:      [[C1:%.+]] = hw.aggregate_constant [0 : i32, 0 : i32] : !hw.array<2xi32>
  // CHECK-NEXT: hw.array_concat [[C0]], %arg5, [[C1]] : !hw.array<2xi32>, !hw.array<5xi32>, !hw.array<2xi32>
  moore.extract %arg5 from -2 : !moore.array<5 x i32> -> !moore.array<9 x i32>

  // CHECK:      [[C0:%.+]] = hw.aggregate_constant [0 : i32] : !hw.array<1xi32>
  // CHECK-NEXT: [[IDX:%.+]] = hw.constant 2 : i3
  // CHECK-NEXT: [[V0:%.+]] = hw.array_slice %arg5[[[IDX]]] : (!hw.array<5xi32>) -> !hw.array<3xi32>
  // CHECK-NEXT: hw.array_concat [[C0]], [[V0]] : !hw.array<1xi32>, !hw.array<3xi32>
  moore.extract %arg5 from 2 : !moore.array<5 x i32> -> !moore.array<4 x i32>

  // CHECK-NEXT: [[IDX:%.+]] = hw.constant 0 : i3
  // CHECK-NEXT: [[V0:%.+]] = hw.array_slice %arg5[[[IDX]]] : (!hw.array<5xi32>) -> !hw.array<1xi32>
  // CHECK:      [[C0:%.+]] = hw.aggregate_constant [0 : i32] : !hw.array<1xi32>
  // CHECK-NEXT: hw.array_concat [[V0]], [[C0]] : !hw.array<1xi32>, !hw.array<1xi32>
  moore.extract %arg5 from -1 : !moore.array<5 x i32> -> !moore.array<2 x i32>

  // CHECK: hw.aggregate_constant [0 : i32, 0 : i32] : !hw.array<2xi32>
  moore.extract %arg5 from -2 : !moore.array<5 x i32> -> !moore.array<2 x i32>

  // CHECK: hw.aggregate_constant [0 : i32, 0 : i32] : !hw.array<2xi32>
  moore.extract %arg5 from 5 : !moore.array<5 x i32> -> !moore.array<2 x i32>

  // CHECK-NEXT: hw.constant 0 : i32
  moore.extract %arg5 from -2 : !moore.array<5 x i32> -> i32
  // CHECK-NEXT: hw.constant 0 : i32
  moore.extract %arg5 from 6 : !moore.array<5 x i32> -> i32

  // CHECK-NEXT: [[V0:%.+]] = hw.constant 0 : i0
  // CHECK-NEXT: llhd.sig.extract %arg6 from [[V0]] : <i1> -> <i1>
  moore.extract_ref %arg6 from 0 : !moore.ref<!moore.i1> -> !moore.ref<!moore.i1>
  // CHECK-NEXT: [[V0:%.+]] = hw.constant 2 : i3
  // CHECK-NEXT: llhd.sig.array_slice %arg7 at [[V0]] : <!hw.array<5xi32>> -> <!hw.array<2xi32>>
  moore.extract_ref %arg7 from 2 : !moore.ref<!moore.array<5 x i32>> -> !moore.ref<!moore.array<2 x i32>>
  // CHECK-NEXT: [[V0:%.+]] = hw.constant 2 : i3
  // CHECK-NEXT: llhd.sig.array_get %arg7[[[V0]]] : <!hw.array<5xi32>>
  moore.extract_ref %arg7 from 2 : !moore.ref<!moore.array<5 x i32>> -> !moore.ref<i32>

  // CHECK-NEXT: [[C0:%.+]] = hw.constant 0 : i0
  // CHECK-NEXT: llhd.net.extract %arg8 from [[C0]] : <i1> -> <i1>
  moore.extract_ref %arg8 from 0 : !moore.net<!moore.i1> -> !moore.net<!moore.i1>
  // CHECK-NEXT: [[C2:%.+]] = hw.constant 2 : i3
  // CHECK-NEXT: llhd.net.array_slice %arg9 at [[C2]] : <!hw.array<5xi32>> -> <!hw.array<2xi32>>
  moore.extract_ref %arg9 from 2 : !moore.net<!moore.array<5 x i32>> -> !moore.net<!moore.array<2 x i32>>
  // CHECK-NEXT: [[C2:%.+]] = hw.constant 2 : i3
  // CHECK-NEXT: llhd.net.array_get %arg9[[[C2]]] : <!hw.array<5xi32>>
  moore.extract_ref %arg9 from 2 : !moore.net<!moore.array<5 x i32>> -> !moore.net<i32>

  // CHECK-NEXT: [[V21:%.+]] = comb.extract %c2_i32 from 6 : (i32) -> i26
  // CHECK-NEXT: [[CONST_0:%.+]] = hw.constant 0 : i26
  // CHECK-NEXT: [[V22:%.+]] = comb.icmp eq [[V21]], [[CONST_0]] : i26
  // CHECK-NEXT: [[V23:%.+]] = comb.extract %c2_i32 from 0 : (i32) -> i6
  // CHECK-NEXT: [[MAX:%.+]] = hw.constant -1 : i6
  // CHECK-NEXT: [[V24:%.+]] = comb.mux [[V22]], [[V23]], [[MAX]] : i6
  // CHECK-NEXT: [[V25:%.+]] = comb.shru %arg2, [[V24]] : i6
  // CHECK-NEXT: comb.extract [[V25]] from 0 : (i6) -> i1
  moore.dyn_extract %arg2 from %2 : !moore.i6, !moore.i32 -> !moore.i1
  // CHECK-NEXT: [[V21:%.+]] = comb.extract %c2_i32 from 3 : (i32) -> i29
  // CHECK-NEXT: [[CONST_0:%.+]] = hw.constant 0 : i29
  // CHECK-NEXT: [[V22:%.+]] = comb.icmp eq [[V21]], [[CONST_0]] : i29
  // CHECK-NEXT: [[V23:%.+]] = comb.extract %c2_i32 from 0 : (i32) -> i3
  // CHECK-NEXT: [[MAX:%.+]] = hw.constant -1 : i3
  // CHECK-NEXT: [[V24:%.+]] = comb.mux [[V22]], [[V23]], [[MAX]] : i3
  // CHECK-NEXT: hw.array_slice %arg5[[[V24]]] : (!hw.array<5xi32>) -> !hw.array<2xi32>
  moore.dyn_extract %arg5 from %2 : !moore.array<5 x i32>, !moore.i32 -> !moore.array<2 x i32>
  // CHECK-NEXT: [[V21:%.+]] = comb.extract %c2_i32 from 3 : (i32) -> i29
  // CHECK-NEXT: [[CONST_0:%.+]] = hw.constant 0 : i29
  // CHECK-NEXT: [[V22:%.+]] = comb.icmp eq [[V21]], [[CONST_0]] : i29
  // CHECK-NEXT: [[V23:%.+]] = comb.extract %c2_i32 from 0 : (i32) -> i3
  // CHECK-NEXT: [[MAX:%.+]] = hw.constant -1 : i3
  // CHECK-NEXT: [[V24:%.+]] = comb.mux [[V22]], [[V23]], [[MAX]] : i3
  // CHECK-NEXT: hw.array_get %arg5[[[V24]]] : !hw.array<5xi32>
  moore.dyn_extract %arg5 from %2 : !moore.array<5 x i32>, !moore.i32 -> !moore.i32

  // CHECK-NEXT: [[V21:%.+]] = comb.extract %c0_i32 from 0 : (i32) -> i32
  // CHECK-NEXT: [[CONST_0:%.+]] = hw.constant 0 : i32
  // CHECK-NEXT: [[V22:%.+]] = comb.icmp eq [[V21]], [[CONST_0]] : i32
  // CHECK-NEXT: [[V23:%.+]] = comb.extract %c0_i32 from 0 : (i32) -> i0
  // CHECK-NEXT: [[MAX:%.+]] = hw.constant 0 : i0
  // CHECK-NEXT: [[V24:%.+]] = comb.mux [[V22]], [[V23]], [[MAX]] : i0
  // CHECK-NEXT: llhd.sig.extract %arg6 from [[V24]] : <i1> -> <i1>
  moore.dyn_extract_ref %arg6 from %c0 : !moore.ref<!moore.i1>, !moore.i32 -> !moore.ref<!moore.i1>
  // CHECK-NEXT: [[V21:%.+]] = comb.extract %c2_i32 from 3 : (i32) -> i29
  // CHECK-NEXT: [[CONST_0:%.+]] = hw.constant 0 : i29
  // CHECK-NEXT: [[V22:%.+]] = comb.icmp eq [[V21]], [[CONST_0]] : i29
  // CHECK-NEXT: [[V23:%.+]] = comb.extract %c2_i32 from 0 : (i32) -> i3
  // CHECK-NEXT: [[MAX:%.+]] = hw.constant -1 : i3
  // CHECK-NEXT: [[V24:%.+]] = comb.mux [[V22]], [[V23]], [[MAX]] : i3
  // CHECK-NEXT: llhd.sig.array_slice %arg7 at [[V24]] : <!hw.array<5xi32>> -> <!hw.array<2xi32>>
  moore.dyn_extract_ref %arg7 from %2 : !moore.ref<!moore.array<5 x i32>>, !moore.i32 -> !moore.ref<!moore.array<2 x i32>>
  // CHECK-NEXT: [[V21:%.+]] = comb.extract %c2_i32 from 3 : (i32) -> i29
  // CHECK-NEXT: [[CONST_0:%.+]] = hw.constant 0 : i29
  // CHECK-NEXT: [[V22:%.+]] = comb.icmp eq [[V21]], [[CONST_0]] : i29
  // CHECK-NEXT: [[V23:%.+]] = comb.extract %c2_i32 from 0 : (i32) -> i3
  // CHECK-NEXT: [[MAX:%.+]] = hw.constant -1 : i3
  // CHECK-NEXT: [[V24:%.+]] = comb.mux [[V22]], [[V23]], [[MAX]] : i3
  // CHECK-NEXT: llhd.sig.array_get %arg7[[[V24]]] : <!hw.array<5xi32>>
  moore.dyn_extract_ref %arg7 from %2 : !moore.ref<!moore.array<5 x i32>>, !moore.i32 -> !moore.ref<!moore.i32>

  // CHECK-NEXT: [[HIGH_BITS:%.+]] = comb.extract %c0_i32 from 0 : (i32) -> i32
  // CHECK-NEXT: [[ZERO:%.+]] = hw.constant 0 : i32
  // CHECK-NEXT: [[IN_RANGE:%.+]] = comb.icmp eq [[HIGH_BITS]], [[ZERO]] : i32
  // CHECK-NEXT: [[LOW_BITS:%.+]] = comb.extract %c0_i32 from 0 : (i32) -> i0
  // CHECK-NEXT: [[MAX_INDEX:%.+]] = hw.constant 0 : i0
  // CHECK-NEXT: [[INDEX:%.+]] = comb.mux [[IN_RANGE]], [[LOW_BITS]], [[MAX_INDEX]] : i0
  // CHECK-NEXT: llhd.net.extract %arg8 from [[INDEX]] : <i1> -> <i1>
  moore.dyn_extract_ref %arg8 from %c0 : !moore.net<!moore.i1>, !moore.i32 -> !moore.net<!moore.i1>
  // CHECK-NEXT: [[HIGH_BITS:%.+]] = comb.extract %c2_i32 from 3 : (i32) -> i29
  // CHECK-NEXT: [[ZERO:%.+]] = hw.constant 0 : i29
  // CHECK-NEXT: [[IN_RANGE:%.+]] = comb.icmp eq [[HIGH_BITS]], [[ZERO]] : i29
  // CHECK-NEXT: [[LOW_BITS:%.+]] = comb.extract %c2_i32 from 0 : (i32) -> i3
  // CHECK-NEXT: [[MAX_INDEX:%.+]] = hw.constant -1 : i3
  // CHECK-NEXT: [[INDEX:%.+]] = comb.mux [[IN_RANGE]], [[LOW_BITS]], [[MAX_INDEX]] : i3
  // CHECK-NEXT: llhd.net.array_slice %arg9 at [[INDEX]] : <!hw.array<5xi32>> -> <!hw.array<2xi32>>
  moore.dyn_extract_ref %arg9 from %2 : !moore.net<!moore.array<5 x i32>>, !moore.i32 -> !moore.net<!moore.array<2 x i32>>
  // CHECK-NEXT: [[HIGH_BITS:%.+]] = comb.extract %c2_i32 from 3 : (i32) -> i29
  // CHECK-NEXT: [[ZERO:%.+]] = hw.constant 0 : i29
  // CHECK-NEXT: [[IN_RANGE:%.+]] = comb.icmp eq [[HIGH_BITS]], [[ZERO]] : i29
  // CHECK-NEXT: [[LOW_BITS:%.+]] = comb.extract %c2_i32 from 0 : (i32) -> i3
  // CHECK-NEXT: [[MAX_INDEX:%.+]] = hw.constant -1 : i3
  // CHECK-NEXT: [[INDEX:%.+]] = comb.mux [[IN_RANGE]], [[LOW_BITS]], [[MAX_INDEX]] : i3
  // CHECK-NEXT: llhd.net.array_get %arg9[[[INDEX]]] : <!hw.array<5xi32>>
  moore.dyn_extract_ref %arg9 from %2 : !moore.net<!moore.array<5 x i32>>, !moore.i32 -> !moore.net<!moore.i32>

  // CHECK-NEXT: [[V26:%.+]] = hw.constant -1 : i6
  // CHECK-NEXT: comb.icmp eq %arg2, [[V26]] : i6
  moore.reduce_and %arg2 : !moore.i6 -> !moore.i1

  // CHECK-NEXT: [[V27:%.+]] = hw.constant false
  // CHECK-NEXT: comb.icmp ne %arg0, [[V27]] : i1
  moore.reduce_or %arg0 : !moore.i1 -> !moore.i1

  // CHECK-NEXT: comb.parity %arg1 : i1
  moore.reduce_xor %arg1 : !moore.l1 -> !moore.l1

  // CHECK-NEXT: [[V28:%.+]] = hw.constant 0 : i6
  // CHECK-NEXT: comb.icmp ne %arg2, [[V28]] : i6
  moore.bool_cast %arg2 : !moore.i6 -> !moore.i1

  // CHECK-NEXT: [[V29:%.+]] = hw.constant -1 : i6
  // CHECK-NEXT: comb.xor %arg2, [[V29]] : i6
  moore.not %arg2 : !moore.i6

  // CHECK-NEXT: [[ZERO:%.+]] = hw.constant 0 : i6
  // CHECK-NEXT: comb.sub [[ZERO]], %arg2 : i6
  moore.neg %arg2 : !moore.i6

  // CHECK-NEXT: comb.add %arg1, %arg1 : i1
  // CHECK-NEXT: comb.sub %arg1, %arg1 : i1
  // CHECK-NEXT: comb.mul %arg1, %arg1 : i1
  // CHECK-NEXT: comb.divu %arg0, %arg0 : i1
  // CHECK-NEXT: comb.divs %arg4, %arg4 : i1
  // CHECK-NEXT: comb.modu %arg0, %arg0 : i1
  // CHECK-NEXT: comb.mods %arg4, %arg4 : i1
  // CHECK-NEXT: comb.and %arg0, %arg0 : i1
  // CHECK-NEXT: comb.or %arg0, %arg0 : i1
  // CHECK-NEXT: comb.xor %arg0, %arg0 : i1
  moore.add %arg1, %arg1 : !moore.l1
  moore.sub %arg1, %arg1 : !moore.l1
  moore.mul %arg1, %arg1 : !moore.l1
  moore.divu %arg0, %arg0 : !moore.i1
  moore.divs %arg4, %arg4 : !moore.i1
  moore.modu %arg0, %arg0 : !moore.i1
  moore.mods %arg4, %arg4 : !moore.i1
  moore.and %arg0, %arg0 : !moore.i1
  moore.or %arg0, %arg0 : !moore.i1
  moore.xor %arg0, %arg0 : !moore.i1

  // CHECK-NEXT: comb.icmp ult %arg1, %arg1 : i1
  // CHECK-NEXT: comb.icmp ule %arg0, %arg0 : i1
  // CHECK-NEXT: comb.icmp ugt %arg0, %arg0 : i1
  // CHECK-NEXT: comb.icmp uge %arg0, %arg0 : i1
  moore.ult %arg1, %arg1 : !moore.l1 -> !moore.l1
  moore.ule %arg0, %arg0 : !moore.i1 -> !moore.i1
  moore.ugt %arg0, %arg0 : !moore.i1 -> !moore.i1
  moore.uge %arg0, %arg0 : !moore.i1 -> !moore.i1

  // CHECK-NEXT: comb.icmp slt %arg4, %arg4 : i1
  // CHECK-NEXT: comb.icmp sle %arg4, %arg4 : i1
  // CHECK-NEXT: comb.icmp sgt %arg4, %arg4 : i1
  // CHECK-NEXT: comb.icmp sge %arg4, %arg4 : i1
  moore.slt %arg4, %arg4 : !moore.i1 -> !moore.i1
  moore.sle %arg4, %arg4 : !moore.i1 -> !moore.i1
  moore.sgt %arg4, %arg4 : !moore.i1 -> !moore.i1
  moore.sge %arg4, %arg4 : !moore.i1 -> !moore.i1

  // CHECK-NEXT: comb.icmp eq %arg1, %arg1 : i1
  // CHECK-NEXT: comb.icmp ne %arg0, %arg0 : i1
  // CHECK-NEXT: comb.icmp ceq %arg0, %arg0 : i1
  // CHECK-NEXT: comb.icmp cne %arg0, %arg0 : i1
  // CHECK-NEXT: comb.icmp weq %arg0, %arg0 : i1
  // CHECK-NEXT: comb.icmp wne %arg0, %arg0 : i1
  moore.eq %arg1, %arg1 : !moore.l1 -> !moore.l1
  moore.ne %arg0, %arg0 : !moore.i1 -> !moore.i1
  moore.case_eq %arg0, %arg0 : !moore.i1
  moore.case_ne %arg0, %arg0 : !moore.i1
  moore.wildcard_eq %arg0, %arg0 : !moore.i1 -> !moore.i1
  moore.wildcard_ne %arg0, %arg0 : !moore.i1 -> !moore.i1

  // CHECK-NEXT: [[TMP:%.+]] = hw.constant 19 : i6
  // CHECK-NEXT: [[RES:%.+]] = comb.mux %arg0, %arg2, [[TMP]]
  // CHECK-NEXT: comb.parity [[RES]] : i6
  %k0 = moore.conditional %arg0 : i1 -> i6 {
    moore.yield %arg2 : i6
  } {
    %0 = moore.constant 19 : i6
    moore.yield %0 : i6
  }
  moore.reduce_xor %k0 : i6 -> i1

  // CHECK-NEXT: [[RES:%.+]] = scf.if %arg1 -> (i6) {
  // CHECK-NEXT:   [[TMP:%.+]] = hw.constant 0 : i6
  // CHECK:        %var_l6 = llhd.sig
  // CHECK:        llhd.assign %var_l6, [[TMP]]
  // CHECK-NEXT:   scf.yield [[TMP]] : i6
  // CHECK-NEXT: } else {
  // CHECK-NEXT:   [[TMP:%.+]] = hw.constant 19 : i6
  // CHECK-NEXT:   scf.yield [[TMP]] : i6
  // CHECK-NEXT: }
  // CHECK-NEXT: comb.parity [[RES]] : i6
  %k1 = moore.conditional %arg1 : l1 -> l6 {
    %0 = moore.constant bXXXXXX : l6
    %var_l6 = moore.variable : <l6>
    moore.blocking_assign %var_l6, %0 : l6
    moore.yield %0 : l6
  } {
    %0 = moore.constant 19 : l6
    moore.yield %0 : l6
  }
  moore.reduce_xor %k1 : l6 -> l1

  // CHECK-NEXT: return
  return
}

// CHECK-LABEL: ExtractRefArrayElement
func.func @ExtractRefArrayElement(%j: !moore.ref<array<1 x array<1 x l3>>>) -> (!moore.ref<array<1 x l3>>) {
  // CHECK: llhd.sig.array_get
  %0 = moore.extract_ref %j from 0 : ref<array<1 x array<1 x l3>>> -> ref<array<1 x l3>>
  return %0 : !moore.ref<array<1 x l3>>
}

// CHECK-LABEL: ExtractNetArrayElement
func.func @ExtractNetArrayElement(%j: !moore.net<array<1 x array<1 x l3>>>) -> (!moore.net<array<1 x l3>>) {
  // CHECK: [[C0:%.+]] = hw.constant 0 : i0
  // CHECK: llhd.net.array_get %arg0[[[C0]]] : <!hw.array<1xarray<1xi3>>>
  %0 = moore.extract_ref %j from 0 : net<array<1 x array<1 x l3>>> -> net<array<1 x l3>>
  return %0 : !moore.net<array<1 x l3>>
}

// CHECK-LABEL: DynExtractArrayElement
func.func @DynExtractArrayElement(%j: !moore.array<2 x array<1 x l3>>, %idx: !moore.l1) -> (!moore.array<1 x l3>) {
  // CHECK: hw.array_get
  %0 = moore.dyn_extract %j from %idx : !moore.array<2 x array<1 x l3>>, !moore.l1 -> !moore.array<1 x l3>
  return %0 : !moore.array<1 x l3>
}

// CHECK-LABEL: DynExtractRefArrayElement
func.func @DynExtractRefArrayElement(%j: !moore.ref<array<2 x array<1 x l3>>>, %idx: !moore.l1) -> (!moore.ref<array<1 x l3>>) {
  // CHECK: llhd.sig.array_get
  %0 = moore.dyn_extract_ref %j from %idx : ref<array<2 x array<1 x l3>>>, !moore.l1 -> ref<array<1 x l3>>
  return %0 : !moore.ref<array<1 x l3>>
}

// CHECK-LABEL: DynExtractNetArrayElement
func.func @DynExtractNetArrayElement(%j: !moore.net<array<2 x array<1 x l3>>>, %idx: !moore.l1) -> (!moore.net<array<1 x l3>>) {
  // CHECK: llhd.net.array_get %arg0[%arg1] : <!hw.array<2xarray<1xi3>>>
  %0 = moore.dyn_extract_ref %j from %idx : net<array<2 x array<1 x l3>>>, !moore.l1 -> net<array<1 x l3>>
  return %0 : !moore.net<array<1 x l3>>
}

// CHECK-LABEL: DynExtractRefSingleFieldStruct
func.func @DynExtractRefSingleFieldStruct(%j: !moore.ref<struct<{p: struct<{d: l16}>}>>, %idx: !moore.l4) -> (!moore.ref<l4>) {
  // CHECK: [[P:%.+]] = llhd.sig.struct_extract %arg0["p"] : <!hw.struct<p: !hw.struct<d: i16>>>
  // CHECK: [[D:%.+]] = llhd.sig.struct_extract [[P]]["d"] : <!hw.struct<d: i16>>
  // CHECK: llhd.sig.extract [[D]] from %arg1 : <i16> -> <i4>
  %0 = moore.dyn_extract_ref %j from %idx : ref<struct<{p: struct<{d: l16}>}>>, !moore.l4 -> ref<l4>
  return %0 : !moore.ref<l4>
}

// CHECK-LABEL: DynExtractNetSingleFieldStruct
func.func @DynExtractNetSingleFieldStruct(%j: !moore.net<struct<{p: struct<{d: l16}>}>>, %idx: !moore.l4) -> (!moore.net<l4>) {
  // CHECK: [[P:%.+]] = llhd.net.struct_extract %arg0["p"] : <!hw.struct<p: !hw.struct<d: i16>>>
  // CHECK: [[D:%.+]] = llhd.net.struct_extract [[P]]["d"] : <!hw.struct<d: i16>>
  // CHECK: llhd.net.extract [[D]] from %arg1 : <i16> -> <i4>
  %0 = moore.dyn_extract_ref %j from %idx : net<struct<{p: struct<{d: l16}>}>>, !moore.l4 -> net<l4>
  return %0 : !moore.net<l4>
}

// CHECK-LABEL: func @AdvancedConversion
func.func @AdvancedConversion(%arg0: !moore.array<5 x struct<{exp_bits: i32, man_bits: i32}>>) -> (!moore.array<5 x struct<{exp_bits: i32, man_bits: i32}>>, !moore.i320) {
  // CHECK: [[V0:%.+]] = hw.constant 3978585893941511189997889893581765703992223160870725712510875979948892565035285336817671 : i320
  %0 = moore.constant 3978585893941511189997889893581765703992223160870725712510875979948892565035285336817671 : i320
  // CHECK: [[V1:%.+]] = hw.bitcast [[V0]] : (i320) -> !hw.array<5xstruct<exp_bits: i32, man_bits: i32>>
  %1 = moore.sbv_to_packed %0 : array<5 x struct<{exp_bits: i32, man_bits: i32}>>
  // CHECK: [[V2:%.+]] = hw.bitcast %arg0 : (!hw.array<5xstruct<exp_bits: i32, man_bits: i32>>) -> i320
  %2 = moore.packed_to_sbv %arg0 : array<5 x struct<{exp_bits: i32, man_bits: i32}>>
  // CHECK: return [[V1]], [[V2]]
  return %1, %2 : !moore.array<5 x struct<{exp_bits: i32, man_bits: i32}>>, !moore.i320
}

// CHECK-LABEL: func @Statements
func.func @Statements(%arg0: !moore.i42) {
  // CHECK: %x = llhd.sig
  %x = moore.variable : <i42>
  // CHECK: llhd.assign %x, %arg0 : i42
  moore.blocking_assign %x, %arg0 : i42
  // CHECK: [[TMP:%.+]] = llhd.constant_time <0ns, 1d>
  // CHECK: llhd.drv %x, %arg0 after [[TMP]] : i42
  moore.nonblocking_assign %x, %arg0 : i42
  // CHECK-NEXT: return
  return
}

// CHECK-LABEL: func @FormatStrings
func.func @FormatStrings(%arg0: !moore.i42, %arg1: !moore.f32, %arg2: !moore.f64, %arg3: !moore.string, %arg4: !moore.i8) {
  // CHECK: [[TMP:%.+]] = sim.fmt.literal "hello"
  %0 = moore.fmt.literal "hello"
  // CHECK: sim.fmt.concat ([[TMP]], [[TMP]])
  %1 = moore.fmt.concat (%0, %0)
  // CHECK:  sim.fmt.dec %arg0 specifierWidth 42 : i42
  moore.fmt.int decimal %arg0, align right, pad space width 42 : i42
  // CHECK: sim.fmt.dec %arg0 isLeftAligned true paddingChar 48 : i42
  moore.fmt.int decimal %arg0, align left, pad zero : i42
  // CHECK: sim.fmt.dec %arg0 signed : i42
  moore.fmt.int decimal %arg0, align right, pad space signed : i42
  // CHECK: sim.fmt.bin %arg0 paddingChar 32 specifierWidth 42 : i42
  moore.fmt.int binary %arg0, align right, pad space width 42 : i42
  // CHECK: sim.fmt.bin %arg0 isLeftAligned true : i42
  moore.fmt.int binary %arg0, align left, pad zero : i42
  // CHECK: sim.fmt.oct %arg0 paddingChar 32 specifierWidth 42 : i42
  moore.fmt.int octal %arg0, align right, pad space width 42 : i42
  // CHECK: sim.fmt.oct %arg0 specifierWidth 42 : i42
  moore.fmt.int octal %arg0, align right, pad zero width 42 : i42
  // CHECK: sim.fmt.hex %arg0, isUpper false paddingChar 32 specifierWidth 42 : i42
  moore.fmt.int hex_lower %arg0, align right, pad space width 42 : i42
  // CHECK: sim.fmt.hex %arg0, isUpper false : i42
  moore.fmt.int hex_lower %arg0, align right, pad zero : i42
  // CHECK: sim.fmt.hex %arg0, isUpper true paddingChar 32 specifierWidth 42 : i42
  moore.fmt.int hex_upper %arg0, align right, pad space width 42 : i42

  // CHECK: sim.fmt.flt %arg1 isLeftAligned true : f32
  moore.fmt.real float %arg1, align left : f32
  // CHECK: sim.fmt.exp %arg2 isLeftAligned true : f64
  moore.fmt.real exponential %arg2, align left : f64
  // CHECK: sim.fmt.gen %arg1 isLeftAligned true : f32
  moore.fmt.real general %arg1, align left fracDigits 6 : f32
  // CHECK: sim.fmt.flt %arg2 isLeftAligned true fracDigits 10 : f64
  moore.fmt.real float %arg2, align left fracDigits 10 : f64
  // CHECK: sim.fmt.exp %arg1 fieldWidth 9 fracDigits 8 : f32
  moore.fmt.real exponential %arg1, align right fieldWidth 9 fracDigits 8 : f32
  // CHECK: sim.fmt.gen %arg2 : f64
  moore.fmt.real general %arg2, align right : f64
  // CHECK: sim.fmt.flt %arg1 fieldWidth 15 : f32
  moore.fmt.real float %arg1, align right fieldWidth 15 : f32

  // CHECK: sim.fmt.string %arg3 specifierWidth 16 : !sim.dstring
  moore.fmt.string %arg3, width 16, alignment right, padding space
  // CHECK: sim.fmt.string %arg3 isLeftAligned true paddingChar 48 specifierWidth 8 : !sim.dstring
  moore.fmt.string %arg3, width 8, alignment left, padding zero

  // CHECK: sim.fmt.hier_path
  // CHECK-NOT: escaped
  moore.fmt.hier_path
  // CHECK: sim.fmt.hier_path escaped
  moore.fmt.hier_path escaped

  // CHECK: sim.proc.print [[TMP]]
  moore.builtin.display %0

  // CHECK: sim.fmt.char %arg0 : i42
  moore.fmt.char %arg0 : i42
  // CHECK: sim.fmt.char %arg4 : i8
  moore.fmt.char %arg4 : i8
  return
}

// CHECK-LABEL: hw.module @InstanceNull() {
moore.module @InstanceNull() {

  // CHECK-NEXT: hw.instance "null_instance" @Null() -> ()
  moore.instance "null_instance" @Null() -> ()

  // CHECK-NEXT: hw.output
  moore.output
}

// CHECK-LABEL: hw.module private @Null() {
moore.module private @Null() {

  // CHECK-NEXT: hw.output
  moore.output
}

// CHECK-LABEL: hw.module @Top(in
// CHECK-SAME: %[[V0:.*]] : i1, in
// CHECK-SAME: %[[V1:.*]] : i1, out out0 : i1) {
moore.module @Top(in %arg0 : !moore.l1, in %arg1 : !moore.l1, out out0 : !moore.l1) {
  // CHECK-NEXT: %[[V2:.*]] = hw.instance "inst_0" @SubModule_0(a: %[[V0]]: i1, b: %[[V1]]: i1) -> (c: i1)
  %inst_0.c = moore.instance "inst_0" @SubModule_0(a: %arg0 : !moore.l1, b: %arg1 : !moore.l1) -> (c: !moore.l1)

  // CHECK-NEXT: %[[V3:.*]] = hw.instance "inst_1" @SubModule_0(a: %[[V2]]: i1, b: %[[V1]]: i1) -> (c: i1)
  %inst_1.c = moore.instance "inst_1" @SubModule_0(a: %inst_0.c : !moore.l1, b: %arg1 : !moore.l1) -> (c: !moore.l1)

  // CHECK-NEXT: hw.output %[[V3]] : i1
  moore.output %inst_1.c : !moore.l1
}

// CHECK-LABEL: hw.module private @SubModule_0(in
// CHECK-SAME: %[[V0:.*]] : i1, in
// CHECK-SAME: %[[V1:.*]] : i1, out c : i1) {
moore.module private @SubModule_0(in %a : !moore.l1, in %b : !moore.l1, out c : !moore.l1) {
  // CHECK-NEXT: %[[V2:.*]] = comb.and %[[V0]], %[[V1]] : i1
  %0 = moore.and %a, %b : !moore.l1

  // CHECK-NEXT: hw.output %[[V2]] : i1
  moore.output %0 : !moore.l1
}

// CHECK-LABEL: hw.module @PreservePortOrderTop(
// CHECK-SAME:    out a : i42,
// CHECK-SAME:    in %b : i42
// CHECK-SAME:  ) {
moore.module @PreservePortOrderTop(out a: !moore.i42, in %b: !moore.i42) {
  // CHECK: [[TMP:%.+]] = hw.instance "inst" @PreservePortOrder(x: %b: i42, z: %b: i42) -> (y: i42)
  // CHECK: hw.output [[TMP]] : i42
  %0 = moore.instance "inst" @PreservePortOrder(x: %b: !moore.i42, z: %b: !moore.i42) -> (y: !moore.i42)
  moore.output %0 : !moore.i42
}

// CHECK-LABEL: hw.module private @PreservePortOrder(
// CHECK-SAME:    in %x : i42,
// CHECK-SAME:    out y : i42,
// CHECK-SAME:    in %z : i42
// CHECK-SAME:  ) {
moore.module private @PreservePortOrder(in %x: !moore.i42, out y: !moore.i42, in %z: !moore.i42) {
  moore.output %x : !moore.i42
}

// CHECK-LABEL: hw.module @AssocArrayInputPort
// CHECK-SAME: (in %assoc_array_port : !sim.assoc_array<i32, !sim.dstring>)
moore.module @AssocArrayInputPort(in %assoc_array_port : !moore.assoc_array<i32, string>) {
  moore.output
}

// CHECK-LABEL: hw.module @MixedPortsWithAssocArray
// CHECK-SAME: (in %valid : i1, in %data : !sim.assoc_array<i32, !sim.dstring>, out out : i1)
moore.module @MixedPortsWithAssocArray(in %valid : !moore.l1, in %data : !moore.assoc_array<i32, string>, out out : !moore.l1) {
  moore.output %valid : !moore.l1
}

// CHECK-LABEL: hw.module @Variable
moore.module @Variable() {
  // CHECK: [[TMP0:%.+]] = hw.constant 0 : i32
  // CHECK: %a = llhd.sig [[TMP0]] : <i32>
  %a = moore.variable : <i32>

  // CHECK: [[TMP1:%.+]] = hw.constant 0 : i8
  // CHECK: %b1 = llhd.sig [[TMP1]] : <i8>
  %b1 = moore.variable : <i8>

  // CHECK: [[PRB:%.+]] = llhd.prb %b1 : i8
  %0 = moore.read %b1 : ref<i8>
  // CHECK: %b2 = llhd.sig [[PRB]] : <i8>
  %b2 = moore.variable %0 : <i8>

  // CHECK: %true = hw.constant true
  %1 = moore.constant 1 : l1
  // CHECK: %l = llhd.sig %true : <i1>
  %l = moore.variable %1 : <l1>
  // CHECK: %m = llhd.sig : <i19>
  %m = moore.variable : <l19>

  // CHECK: [[TMP2:%.+]] = hw.constant 10 : i32
  %3 = moore.constant 10 : i32

  // CHECK: llhd.assign %a, [[TMP2]] : i32
  moore.assign %a, %3 : ref<i32>

  // CHECK: [[TMP:%.+]] = llvm.mlir.zero : !llvm.ptr
  // CHECK: llhd.sig [[TMP]] : <!llvm.ptr>
  moore.variable : <!moore.chandle>

  // CHECK: llhd.sig : <!llhd.time>
  moore.variable : <!moore.time>

  // CHECK: [[TMP:%.+]] = llhd.constant_time
  // CHECK: llhd.sig [[TMP]] : <!llhd.time>
  %c42_fs = moore.constant_time 42 fs
  moore.variable %c42_fs : <!moore.time>

  // CHECK: [[TMP:%.+]] = arith.constant {{0.*}} : f32
  // CHECK: llhd.sig [[TMP]] : <f32>
  moore.variable : <!moore.f32>

  // CHECK: [[TMP:%.+]] = arith.constant {{0.*}} : f64
  // CHECK: llhd.sig [[TMP]] : <f64>
  moore.variable : <!moore.f64>

  // CHECK: hw.output
  moore.output
}

// CHECK-LABEL: hw.module @Net
moore.module @Net() {
  // CHECK: [[TMP:%.+]] = hw.constant 0 : i32
  // CHECK: %a = llhd.sig [[TMP]] : <i32>
  %a = moore.net wire : <i32>

  // CHECK: [[PRB:%.+]] = llhd.prb %a : i32
  %0 = moore.read %a : ref<i32>

  // CHECK: [[TMP:%.+]] = hw.constant 0 : i32
  // CHECK: %b = llhd.sig [[TMP]] : <i32>
  // CHECK: llhd.assign %b, [[PRB]] : i32
  %b = moore.net wire %0 : <i32>

  // CHECK: [[TMP:%.+]] = hw.constant 10 : i32
  %3 = moore.constant 10 : i32
  // CHECK: llhd.assign %a, [[TMP]] : i32
  moore.assign %a, %3 : ref<i32>
}

// FIXME: this can be merged with the above once moore.net ops emit moore.net
// types
// CHECK-LABEL: hw.module @NetType
// CHECK-SAME: in [[I1NET:%.+]] : !llhd.net<i1>
// CHECK-SAME: in [[STRUCTNET:%.+]] : !llhd.net<!hw.struct<a: i8, b: i8>>
// CHECK-SAME: in [[TIME:%.+]] : !llhd.time
moore.module @NetType(in %i1net : !moore.net<!moore.i1>, in %structnet : !moore.net<struct<{a: i8, b: i8}>>, in %time : !moore.time) {
  // CHECK: [[C0_I1:%.+]] = hw.constant false
  %c0_i1 = moore.constant 0 : i1
  %c0_i8 = moore.constant 0 : i8
  // CHECK: llhd.prb_net [[I1NET]] : i1
  %0 = moore.read %i1net : net<i1>
  // CHECK: llhd.prb_net [[STRUCTNET]] : !hw.struct<a: i8, b: i8>
  %1 = moore.read %structnet : net<struct<{a: i8, b: i8}>>
  // CHECK: llhd.assign_net [[I1NET]], {{%.+}} : i1
  moore.assign %i1net, %c0_i1 : net<i1>
  // CHECK: llhd.assign_net [[STRUCTNET]], {{%.+}} : !hw.struct<a: i8, b: i8>
  %2 = moore.struct_create %c0_i8, %c0_i8 : !moore.i8, !moore.i8 -> struct<{a: i8, b: i8}>
  moore.assign %structnet, %2 : net<struct<{a: i8, b: i8}>>
  // CHECK: [[DELAYED:%.+]] = llhd.delay [[C0_I1]] by [[TIME]]
  // CHECK: llhd.assign_net [[I1NET]], [[DELAYED]] : i1
  moore.delayed_assign %i1net, %c0_i1, %time : net<i1>
}

// CHECK-LABEL: hw.module @WaitEventObservesNet
moore.module @WaitEventObservesNet(in %a : !moore.net<i1>) {
  // CHECK: [[PRB:%.+]] = llhd.prb_net %a : i1
  // CHECK: llhd.process {
  moore.procedure initial {
    // CHECK: llhd.wait ([[PRB]] : i1)
    moore.wait_event {
      %0 = moore.read %a : net<i1>
      moore.detect_event any %0 : i1
    }
    moore.return
  }
}

// CHECK-LABEL: hw.module @UnpackedArray
moore.module @UnpackedArray(in %arr : !moore.uarray<2 x i32>, in %sel : !moore.i1, out c : !moore.i32) {
  // CHECK: hw.array_get %arr[%sel] : !hw.array<2xi32>, i1
  %0 = moore.dyn_extract %arr from %sel : !moore.uarray<2 x i32>, !moore.i1 -> !moore.i32

  // CHECK: [[TRUE:%.+]] = hw.constant true
  // CHECK: hw.array_get %arr[[[TRUE]]] : !hw.array<2xi32>, i1
  %1 = moore.extract %arr from 1 : !moore.uarray<2 x i32> -> !moore.i32

  // CHECK: hw.aggregate_constant [0 : i32, 0 : i32] : !hw.array<2xi32>
  %oob = moore.extract %arr from 5 : !moore.uarray<2 x i32> -> !moore.uarray<2 x i32>

  // CHECK: [[C0:%.+]] = hw.aggregate_constant [0 : i32] : !hw.array<1xi32>
  // CHECK: [[IDX:%.+]] = hw.constant true
  // CHECK: [[V0:%.+]] = hw.array_slice %arr[[[IDX]]] : (!hw.array<2xi32>) -> !hw.array<1xi32>
  // CHECK: hw.array_concat [[C0]], [[V0]] : !hw.array<1xi32>, !hw.array<1xi32>
  %pover = moore.extract %arr from 1 : !moore.uarray<2 x i32> -> !moore.uarray<2 x i32>

  // CHECK: [[IDX:%.+]] = hw.constant false
  // CHECK: [[V0:%.+]] = hw.array_slice %arr[[[IDX]]] : (!hw.array<2xi32>) -> !hw.array<1xi32>
  // CHECK: [[C0:%.+]] = hw.aggregate_constant [0 : i32] : !hw.array<1xi32>
  // CHECK: hw.array_concat [[V0]], [[C0]] : !hw.array<1xi32>, !hw.array<1xi32>
  %punder = moore.extract %arr from -1 : !moore.uarray<2 x i32> -> !moore.uarray<2 x i32>

  // CHECK: [[INIT:%.+]] = hw.aggregate_constant [0 : i32, 0 : i32, 0 : i32, 0 : i32] : !hw.array<4xi32>
  // CHECK: [[SIG_0:%.+]] = llhd.sig [[INIT]] : <!hw.array<4xi32>>
  %2 = moore.variable : <uarray<4 x i32>>

  // CHECK: [[C1:%.+]] = hw.constant 1 : i2
  // CHECK: llhd.sig.array_get [[SIG_0]][[[C1]]] : <!hw.array<4xi32>>
  %3 = moore.extract_ref %2 from 1 : !moore.ref<!moore.uarray<4 x i32>> -> !moore.ref<!moore.i32>
  moore.assign %3, %0 : ref<i32>

  // CHECK: [[INIT:%.+]] = hw.aggregate_constant
  // CHECK-SAME{LITERAL}: [[[0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4]], [[0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4]], [[0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4]], [[0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4], [0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4, 0 : i4]]] : !hw.array<4xarray<8xarray<8xi4>>>
  // CHECK: [[SIG_1:%.+]] = llhd.sig [[INIT]] : <!hw.array<4xarray<8xarray<8xi4>>>>
  %4 = moore.variable : <uarray<4 x uarray<8 x array<8 x i4>>>>

  moore.output %0 : !moore.i32
}

// CHECK-LABEL: hw.module private @QueueRefPort(out mem : !llhd.ref<!sim.queue<i8, 0>>)
moore.module private @QueueRefPort(out mem : !moore.ref<queue<i8, 0>>) {
  // CHECK: [[EMPTY:%.+]] = sim.queue.empty : <i8, 0>
  // CHECK: [[SIG:%.+]] = llhd.sig [[EMPTY]] : <!sim.queue<i8, 0>>
  %mem = moore.variable : <queue<i8, 0>>
  // CHECK: hw.output [[SIG]] : !llhd.ref<!sim.queue<i8, 0>>
  moore.output %mem : !moore.ref<queue<i8, 0>>
}

// CHECK-LABEL: hw.module @QueueHierRef()
moore.module @QueueHierRef() {
  // CHECK: [[INST:%.+]] = hw.instance "u_leaf" @QueueRefPort() -> (mem: !llhd.ref<!sim.queue<i8, 0>>)
  %u_leaf.mem = moore.instance "u_leaf" @QueueRefPort() -> (mem: !moore.ref<queue<i8, 0>>)
  // CHECK: llhd.prb [[INST]] : !sim.queue<i8, 0>
  %0 = moore.read %u_leaf.mem : ref<queue<i8, 0>>
  moore.output
}

// CHECK-LABEL: hw.module @Struct
moore.module @Struct(in %a : !moore.i32, in %b : !moore.i32, in %arg0 : !moore.struct<{exp_bits: i32, man_bits: i32}>, in %arg1 : !moore.ref<!moore.struct<{exp_bits: i32, man_bits: i32}>>, in %arg2 : !moore.net<!moore.struct<{exp_bits: i32, man_bits: i32}>>, out a : !moore.i32, out b : !moore.struct<{exp_bits: i32, man_bits: i32}>, out c : !moore.struct<{exp_bits: i32, man_bits: i32}>) {
  // CHECK: hw.struct_extract %arg0["exp_bits"] : !hw.struct<exp_bits: i32, man_bits: i32>
  %0 = moore.struct_extract %arg0, "exp_bits" : !moore.struct<{exp_bits: i32, man_bits: i32}> -> i32

  // CHECK: llhd.sig.struct_extract %arg1["exp_bits"] : <!hw.struct<exp_bits: i32, man_bits: i32>>
  %ref = moore.struct_extract_ref %arg1, "exp_bits" : ref<!moore.struct<{exp_bits: i32, man_bits: i32}>> -> ref<i32>
  moore.assign %ref, %0 : ref<i32>

  // CHECK: llhd.net.struct_extract %arg2["exp_bits"] : <!hw.struct<exp_bits: i32, man_bits: i32>>
  %net = moore.struct_extract_ref %arg2, "exp_bits" : net<!moore.struct<{exp_bits: i32, man_bits: i32}>> -> net<i32>

  // CHECK: [[INIT:%.+]] = hw.aggregate_constant [0 : i32, 0 : i32] : !hw.struct<exp_bits: i32, man_bits: i32>
  // CHECK: llhd.sig [[INIT]] : <!hw.struct<exp_bits: i32, man_bits: i32>>
  // CHECK: llhd.sig %arg0 : <!hw.struct<exp_bits: i32, man_bits: i32>>
  %1 = moore.variable : <struct<{exp_bits: i32, man_bits: i32}>>
  %2 = moore.variable %arg0 : <struct<{exp_bits: i32, man_bits: i32}>>

  %3 = moore.read %1 : ref<struct<{exp_bits: i32, man_bits: i32}>>
  %4 = moore.read %2 : ref<struct<{exp_bits: i32, man_bits: i32}>>

  // CHECK; hw.struct_create %a, %b : !hw.struct<a: i32, b: i32>
  moore.struct_create %a, %b : !moore.i32, !moore.i32 -> struct<{a: i32, b: i32}>

  moore.output %0, %3, %4 : !moore.i32, !moore.struct<{exp_bits: i32, man_bits: i32}>, !moore.struct<{exp_bits: i32, man_bits: i32}>
}

// CHECK-LABEL: hw.module @Union
moore.module @Union(in %a : !moore.i32, in %arg0 : !moore.union<{x: i32, y: i32}>, in %arg1 : !moore.ref<union<{x: i32, y: i32}>>, in %arg2 : !moore.net<union<{x: i32, y: i32}>>, out o : !moore.i32, out p : !moore.union<{x: i32, y: i32}>) {
  // CHECK: hw.union_extract %arg0["x"] : !hw.union<x: i32, y: i32>
  %0 = moore.union_extract %arg0, "x" : !moore.union<{x: i32, y: i32}> -> !moore.i32

  // CHECK: llhd.sig.struct_extract %arg1["x"] : <!hw.union<x: i32, y: i32>>
  %ref = moore.union_extract_ref %arg1, "x" : ref<union<{x: i32, y: i32}>> -> ref<i32>
  moore.assign %ref, %0 : ref<i32>

  // CHECK: llhd.net.struct_extract %arg2["x"] : <!hw.union<x: i32, y: i32>>
  %net = moore.union_extract_ref %arg2, "x" : net<union<{x: i32, y: i32}>> -> net<i32>

  // CHECK: hw.union_create "x", %a : !hw.union<x: i32, y: i32>
  %1 = moore.union_create %a {fieldName = "x"} : !moore.i32 -> union<{x: i32, y: i32}>

  moore.output %0, %1 : !moore.i32, !moore.union<{x: i32, y: i32}>
}

// CHECK-LABEL: func @ArrayCreate
// CHECK-SAME: () ->  !hw.array<2xi8>
func.func @ArrayCreate() -> !moore.array<2x!moore.i8> {
  // CHECK-NEXT: %c42_i8 = hw.constant 42 : i8
  %c0 = moore.constant 42 : !moore.i8
  // CHECK-NEXT: [[ARR:%.*]] = hw.array_create %c42_i8, %c42_i8 : i8
  %arr = moore.array_create %c0, %c0 : !moore.i8, !moore.i8 -> !moore.array<2x!moore.i8>
  // CHECK-NEXT: return [[ARR:%.*]] : !hw.array<2xi8>
  return %arr : !moore.array<2x!moore.i8>
}

// CHECK-LABEL: func @UnpackedArrayCreate
// CHECK-SAME: () ->  !hw.array<2xi8>
func.func @UnpackedArrayCreate() -> !moore.uarray<2x!moore.i8> {
  // CHECK-NEXT: %c7_i8 = hw.constant 7 : i8
  %a = moore.constant 7 : !moore.i8
  // CHECK-NEXT: [[ARR:%.*]] = hw.array_create %c7_i8, %c7_i8 : i8
  %arr = moore.array_create %a, %a : !moore.i8, !moore.i8 -> !moore.uarray<2x!moore.i8>
  // CHECK-NEXT: return [[ARR:%.*]] : !hw.array<2xi8>
  return %arr : !moore.uarray<2x!moore.i8>
}

// CHECK-LABEL:   hw.module @UnpackedStruct
moore.module @UnpackedStruct() {
  // CHECK: %[[C1_32:.*]] = hw.constant 1 : i32
  // CHECK: %[[C0_32:.*]] = hw.constant 0 : i32
  %0 = moore.constant 1 : i32
  %1 = moore.constant 0 : i32

  // CHECK: %[[INIT:.*]] = hw.aggregate_constant [0 : i32, 0 : i32] : !hw.struct<a: i32, b: i32>
  // CHECK: %[[USTRUCT:.*]] = llhd.sig %[[INIT]] : <!hw.struct<a: i32, b: i32>>
  %ms = moore.variable : <ustruct<{a: i32, b: i32}>>

// CHECK: llhd.process {
  moore.procedure initial {
    // CHECK: %[[STRUCT_0:.*]] = hw.struct_create (%[[C0_32]], %[[C1_32]]) : !hw.struct<a: i32, b: i32>
    %2 = moore.struct_create %1, %0 : !moore.i32, !moore.i32 -> ustruct<{a: i32, b: i32}>

    // CHECK: llhd.assign %[[USTRUCT]], %[[STRUCT_0]] : !hw.struct<a: i32, b: i32>
    moore.blocking_assign %ms, %2 : ustruct<{a: i32, b: i32}>

    // CHECK: %[[STRUCT_1:.*]] = hw.struct_create (%[[C1_32]], %[[C1_32]]) : !hw.struct<a: i32, b: i32>
    %3 = moore.struct_create %0, %0 : !moore.i32, !moore.i32 -> ustruct<{a: i32, b: i32}>

    // CHECK: llhd.assign %[[USTRUCT]], %[[STRUCT_1]] : !hw.struct<a: i32, b: i32>
    moore.blocking_assign %ms, %3 : ustruct<{a: i32, b: i32}>

    // CHECK: llhd.assign %[[USTRUCT]], %[[STRUCT_1]] : !hw.struct<a: i32, b: i32>
    moore.blocking_assign %ms, %3 : ustruct<{a: i32, b: i32}>

    // CHECK: llhd.halt
    moore.return
  }
  moore.output
}

// CHECK-LABEL: func.func @CaseXZ(
func.func @CaseXZ(%arg0: !moore.l8, %arg1: !moore.l8) {
  // CHECK: hw.constant -124 : i8
  // CHECK: hw.constant -120 : i8
  %0 = moore.constant b10XX01ZZ : l8
  %1 = moore.constant b1XX01ZZ0 : l8

  // CHECK: comb.icmp ceq %arg0, %arg1 : i8
  moore.casez_eq %arg0, %arg1 : l8
  // casez skips only Z bits. %1 and %0 have X bits outside them, and a
  // non-constant operand has no X bit in the two-valued lowering, so these
  // never match (IEEE 1800 12.5.1; they used to compare the X bits as 0).
  // CHECK: hw.constant false
  moore.casez_eq %arg0, %1 : l8
  // CHECK: hw.constant false
  moore.casez_eq %0, %arg1 : l8
  // Two constants compare exactly outside the skipped Z bits: bit 6 is 0 in %0
  // and X in %1.
  // CHECK: hw.constant false
  moore.casez_eq %0, %1 : l8

  // CHECK: comb.icmp ceq %arg0, %arg1 : i8
  moore.casexz_eq %arg0, %arg1 : l8
  // CHECK: [[MASK:%.+]] = hw.constant -103 : i8
  // CHECK: [[TMP1:%.+]] = comb.and %arg0, [[MASK]]
  // CHECK: [[TMP2:%.+]] = hw.constant -120 : i8
  // CHECK: comb.icmp ceq [[TMP1]], [[TMP2]] : i8
  moore.casexz_eq %arg0, %1 : l8
  // CHECK: [[MASK:%.+]] = hw.constant -52 : i8
  // CHECK: [[TMP1:%.+]] = comb.and %arg1, [[MASK]]
  // CHECK: [[TMP2:%.+]] = hw.constant -124 : i8
  // CHECK: comb.icmp ceq [[TMP1]], [[TMP2]] : i8
  moore.casexz_eq %0, %arg1 : l8
  // Outside the X and Z bits of both, bit 3 is 0 in %0 and 1 in %1.
  // CHECK: hw.constant false
  moore.casexz_eq %0, %1 : l8

  return
}

// `===`, `!==`, `==?` and `!=?` against a constant with X and Z bits. The
// two-valued lowering gives a non-constant operand no X or Z bit, so it is never
// case-equal to such a constant; `==?` skips the right operand's X and Z bits.
// These used to compare the X and Z bits as 0.
// CHECK-LABEL: func.func @CaseEqUnknown(
func.func @CaseEqUnknown(%arg0: !moore.l4, %arg1: !moore.l4) {
  %0 = moore.constant b1X0Z : l4
  %1 = moore.constant b1100 : l4
  // CHECK: hw.constant -8 : i4
  // CHECK: hw.constant false
  moore.case_eq %arg0, %0 : l4
  // CHECK: hw.constant true
  moore.case_ne %0, %arg0 : l4
  // CHECK: hw.constant true
  moore.case_eq %0, %0 : l4
  // CHECK: comb.icmp ceq %arg0, {{%.+}} : i4
  moore.case_eq %arg0, %1 : l4
  // CHECK: [[MASK:%.+]] = hw.constant -6 : i4
  // CHECK: [[TMP:%.+]] = comb.and %arg0, [[MASK]] : i4
  // CHECK: [[TMP2:%.+]] = hw.constant -8 : i4
  // CHECK: comb.icmp weq [[TMP]], [[TMP2]] : i4
  moore.wildcard_eq %arg0, %0 : l4 -> l1
  // CHECK: [[MASK:%.+]] = hw.constant -6 : i4
  // CHECK: [[TMP:%.+]] = comb.and %arg1, [[MASK]] : i4
  // CHECK: [[TMP2:%.+]] = hw.constant -8 : i4
  // CHECK: comb.icmp wne [[TMP]], [[TMP2]] : i4
  moore.wildcard_ne %arg1, %0 : l4 -> l1
  // CHECK: comb.icmp weq %arg0, %arg1 : i4
  moore.wildcard_eq %arg0, %arg1 : l4 -> l1
  return
}

// `a inside {8'b1???_0000}` is a `==?` against a constant with Z bits. Without
// masking them out of both sides it was `a == 8'h80`, false for a = 8'h90,
// where the standard (and Verilator) say true.
// CHECK-LABEL: func.func @WildcardEquality
func.func @WildcardEquality(%arg0: !moore.l8) -> !moore.l1 {
  // 8'b1zzz_0000: bits 4..6 are wildcards.
  %0 = moore.constant b1ZZZ0000 : l8
  // CHECK: [[MASK:%.+]] = hw.constant -113 : i8
  // CHECK-NEXT: [[LHS:%.+]] = comb.and %arg0, [[MASK]] : i8
  // CHECK-NEXT: [[RHS:%.+]] = hw.constant -128 : i8
  // CHECK-NEXT: [[EQ:%.+]] = comb.icmp weq [[LHS]], [[RHS]] : i8
  %1 = moore.wildcard_eq %arg0, %0 : !moore.l8 -> !moore.l1
  // CHECK: return [[EQ]]
  return %1 : !moore.l1
}

// CHECK-LABEL: func.func @CmpReal
func.func @CmpReal(%arg0: !moore.f32, %arg1: !moore.f32) {
  // CHECK: arith.cmpf une, %arg0, %arg1 : f32
  moore.fne %arg0, %arg1 : f32 -> i1
  // CHECK: arith.cmpf olt, %arg0, %arg1 : f32
  moore.flt %arg0, %arg1 : f32 -> i1
  // CHECK: arith.cmpf ole, %arg0, %arg1 : f32
  moore.fle %arg0, %arg1 : f32 -> i1
  // CHECK: arith.cmpf ogt, %arg0, %arg1 : f32
  moore.fgt %arg0, %arg1 : f32 -> i1
  // CHECK: arith.cmpf oge, %arg0, %arg1 : f32
  moore.fge %arg0, %arg1 : f32 -> i1
  // CHECK: arith.cmpf oeq, %arg0, %arg1 : f32
  moore.feq %arg0, %arg1 : f32 -> i1

  return
}

// CHECK-LABEL: func.func @UnaryRealOps
func.func @UnaryRealOps(%arg0: !moore.f32) {
  // CHECK: arith.negf %arg0 : f32
  moore.fneg %arg0 : f32

  return
}

// CHECK-LABEL: func.func @BinaryRealOps
func.func @BinaryRealOps(%arg0: !moore.f32, %arg1: !moore.f32) {
  // CHECK: arith.addf %arg0, %arg1 : f32
  moore.fadd %arg0, %arg1 : f32
  // CHECK: arith.subf %arg0, %arg1 : f32
  moore.fsub %arg0, %arg1 : f32
  // CHECK: arith.divf %arg0, %arg1 : f32
  moore.fdiv %arg0, %arg1 : f32
  // CHECK: arith.mulf %arg0, %arg1 : f32
  moore.fmul %arg0, %arg1 : f32
  // CHECK: math.powf %arg0, %arg1 : f32
  moore.fpow %arg0, %arg1 : f32

  return
}

// CHECK-LABEL: func.func @MathBuiltins
func.func @MathBuiltins(%arg0: !moore.i32, %arg1: !moore.l42,
                            %arg2: !moore.f64, %arg3: !moore.f64) {
    // CHECK-DAG: %c0_i32 = hw.constant 0 : i32
    // CHECK-DAG: %c32_i32 = hw.constant 32 : i32
    // CHECK-DAG: %c1_i32 = hw.constant 1 : i32
    // CHECK-DAG: [[V0:%.+]] = comb.sub %arg0, %c1_i32 : i32
    // CHECK-DAG: [[V1:%.+]] = math.ctlz [[V0:%.+]] : i32
    // CHECK-DAG: [[V2:%.+]] = comb.sub %c32_i32, [[V1:%.+]] : i32
    // CHECK-DAG: [[V3:%.+]] = comb.icmp eq %arg0, %c0_i32  : i32
    // CHECK: [[V4:%.+]] = comb.mux [[V3:%.+]], %c0_i32, [[V2:%.+]]: i32
    moore.builtin.clog2 %arg0 : i32
    // CHECK-DAG: %c0_i42 = hw.constant 0 : i42
    // CHECK-DAG: %c42_i42 = hw.constant 42 : i42
    // CHECK-DAG: %c1_i42 = hw.constant 1 : i42
    // CHECK-DAG: [[V5:%.+]] = comb.sub %arg1, %c1_i42 : i42
    // CHECK-DAG: [[V6:%.+]] = math.ctlz [[V5:%.+]] : i42
    // CHECK-DAG: [[V7:%.+]] = comb.sub %c42_i42, [[V5:%.+]] : i42
    // CHECK-DAG: [[V8:%.+]] = comb.icmp eq %arg1, %c0_i42 : i42
    // CHECK: [[V9:%.+]] = comb.mux [[V14:%.+]], %c0_i42, [[V7:%.+]]: i42
    moore.builtin.clog2 %arg1 : l42
    // CHECK: math.log %arg2 : f64
    moore.builtin.ln %arg2 : f64
    // CHECK: math.log10 %arg2 : f64
    moore.builtin.log10 %arg2 : f64
    // CHECK: math.powf %arg2, %arg3 : f64
    moore.fpow %arg2, %arg3 : f64
    // CHECK: math.exp %arg2 : f64
    moore.builtin.exp %arg2 : f64
    // CHECK: math.floor %arg2 : f64
    moore.builtin.floor %arg2 : f64
    // CHECK: math.ceil %arg2 : f64
    moore.builtin.ceil %arg2 : f64
    // CHECK: math.sin %arg2 : f64
    moore.builtin.sin %arg2 : f64
    // CHECK: math.cos %arg2 : f64
    moore.builtin.cos %arg2 : f64
    // CHECK: math.tan %arg2 : f64
    moore.builtin.tan %arg2 : f64
    // CHECK: math.asin %arg2 : f64
    moore.builtin.asin %arg2 : f64
    // CHECK: math.acos %arg2 : f64
    moore.builtin.acos %arg2 : f64
    // CHECK: math.atan %arg2 : f64
    moore.builtin.atan %arg2 : f64
    // CHECK: math.atan2 %arg2, %arg3 : f64
    moore.builtin.atan2 %arg2, %arg3  : f64
    // CHECK-DAG: [[V6:%.+]] = arith.mulf %arg2, %arg2 : f64
    // CHECK-DAG: [[V7:%.+]] = arith.mulf %arg3, %arg3 : f64
    // CHECK-DAG: [[V8:%.+]] = arith.addf [[V6]], [[V7]] : f64
    // CHECK: math.sqrt [[V8]] : f64
    moore.builtin.hypot %arg2, %arg3  : f64
    // CHECK: math.sinh %arg2 : f64
    moore.builtin.sinh %arg2 : f64
    // CHECK: math.cosh %arg2 : f64
    moore.builtin.cosh %arg2 : f64
    // CHECK: math.tanh %arg2 : f64
    moore.builtin.tanh %arg2 : f64
    // CHECK: math.asinh %arg2 : f64
    moore.builtin.asinh %arg2 : f64
    // CHECK: math.acosh %arg2 : f64
    moore.builtin.acosh %arg2 : f64
    // CHECK: math.atanh %arg2 : f64
    moore.builtin.atanh %arg2 : f64
  return
}

// CHECK-LABEL: hw.module @Procedures
moore.module @Procedures() {
  // CHECK: llhd.process {
  // CHECK:   func.call @dummyA()
  // CHECK:   llhd.halt
  // CHECK: }
  moore.procedure initial {
    func.call @dummyA() : () -> ()
    moore.return
  }

  // CHECK: llhd.final {
  // CHECK:   func.call @dummyA()
  // CHECK:   llhd.halt
  // CHECK: }
  moore.procedure final {
    func.call @dummyA() : () -> ()
    moore.return
  }

  // CHECK: llhd.process {
  // CHECK:   cf.br ^[[BB:.+]]
  // CHECK: ^[[BB]]:
  // CHECK:   func.call @dummyA()
  // CHECK:   cf.br ^[[BB]]
  // CHECK: }
  moore.procedure always {
    func.call @dummyA() : () -> ()
    moore.return
  }

  // CHECK: llhd.process {
  // CHECK:   cf.br ^[[BB:.+]]
  // CHECK: ^[[BB]]:
  // CHECK:   func.call @dummyA()
  // CHECK:   cf.br ^[[BB]]
  // CHECK: }
  moore.procedure always_ff {
    func.call @dummyA() : () -> ()
    moore.return
  }

  // TODO: moore.procedure always_comb
  // TODO: moore.procedure always_latch
}

func.func private @dummyA() -> ()
func.func private @dummyB() -> ()
func.func private @dummyC() -> ()

// CHECK-LABEL: hw.module @WaitEvent
moore.module @WaitEvent() {
  // CHECK: %a = llhd.sig
  // CHECK: [[PRB_A6:%.+]] = llhd.prb %a
  // CHECK: [[PRB_A5:%.+]] = llhd.prb %a
  // CHECK: [[PRB_A4:%.+]] = llhd.prb %a
  // CHECK: [[PRB_A3:%.+]] = llhd.prb %a
  // CHECK: [[PRB_A2:%.+]] = llhd.prb %a
  // CHECK: [[PRB_A1:%.+]] = llhd.prb %a
  // CHECK: [[PRB_A0:%.+]] = llhd.prb %a
  // CHECK: %b = llhd.sig
  // CHECK: [[PRB_B2:%.+]] = llhd.prb %b
  // CHECK: [[PRB_B1:%.+]] = llhd.prb %b
  // CHECK: [[PRB_B0:%.+]] = llhd.prb %b
  // CHECK: %c = llhd.sig
  // CHECK: [[PRB_C:%.+]] = llhd.prb %c
  // CHECK: %d = llhd.sig
  // CHECK: [[PRB_D4:%.+]] = llhd.prb %d
  // CHECK: [[PRB_D3:%.+]] = llhd.prb %d
  // CHECK: [[PRB_D2:%.+]] = llhd.prb %d
  // CHECK: [[PRB_D1:%.+]] = llhd.prb %d
  %a = moore.variable : <i1>
  %b = moore.variable : <i1>
  %c = moore.variable : <i1>
  %d = moore.variable : <i4>

  // A `wait_event` without any `detect_event` ops never resumes, so the
  // process halts.
  // CHECK: llhd.process {
  // CHECK:   func.call @dummyA()
  // CHECK-NEXT: llhd.halt
  // CHECK: }
  moore.procedure initial {
    func.call @dummyA() : () -> ()
    moore.wait_event {
      func.call @dummyB() : () -> ()
    }
    func.call @dummyC() : () -> ()
    moore.read %a : ref<i1>
    moore.return
  }

  // CHECK: llhd.process {
  moore.procedure initial {
    // CHECK:   [[BEFORE:%.+]] = llhd.prb %a
    // CHECK:   llhd.wait ([[PRB_A0]] : {{.+}}), ^[[CHECK:.+]]
    // CHECK: ^[[CHECK]]:
    // CHECK:   cf.br ^[[RESUME:.+]]
    // CHECK: ^[[RESUME]]:
    moore.wait_event {
      %0 = moore.read %a : ref<i1>
      moore.detect_event any %0 : i1
    }
    moore.return
  }

  // CHECK: llhd.process {
  moore.procedure initial {
    // CHECK:   [[BEFORE_A:%.+]] = llhd.prb %a
    // CHECK:   [[BEFORE_B:%.+]] = llhd.prb %b
    // CHECK:   llhd.wait ([[PRB_A1]], [[PRB_B0]] : {{.+}}), ^[[CHECK:.+]]
    // CHECK: ^[[CHECK]]:
    // CHECK:   [[AFTER_A:%.+]] = llhd.prb %a
    // CHECK:   [[AFTER_B:%.+]] = llhd.prb %b
    // CHECK:   [[TMP1:%.+]] = comb.icmp bin ne [[BEFORE_A]], [[AFTER_A]]
    // CHECK:   [[TMP2:%.+]] = comb.and bin [[TMP1]], [[AFTER_B]]
    // CHECK:   cf.cond_br [[TMP2]]
    moore.wait_event {
      %0 = moore.read %a : ref<i1>
      %1 = moore.read %b : ref<i1>
      moore.detect_event any %0 if %1 : i1
    }
    moore.return
  }

  // CHECK: llhd.process {
  moore.procedure initial {
    // CHECK:   llhd.wait ([[PRB_A2]], [[PRB_B1]], [[PRB_C]], [[PRB_D1]] : {{.+}}), ^[[CHECK:.+]]
    // CHECK: ^[[CHECK]]:
    // CHECK:   cf.br
    moore.wait_event {
      %0 = moore.read %a : ref<i1>
      %1 = moore.read %b : ref<i1>
      %2 = moore.read %c : ref<i1>
      %3 = moore.read %d : ref<i4>
      moore.detect_event any %0 : i1
      moore.detect_event any %1 : i1
      moore.detect_event any %2 : i1
      moore.detect_event any %3 : i4
    }
    moore.return
  }

  // CHECK: llhd.process {
  moore.procedure initial {
    // CHECK:   [[BEFORE:%.+]] = llhd.prb %a
    // CHECK:   llhd.wait ([[PRB_A3]] : {{.+}}), ^[[CHECK:.+]]
    // CHECK: ^[[CHECK]]:
    // CHECK:   [[AFTER:%.+]] = llhd.prb %a
    // CHECK:   [[TRUE:%.+]] = hw.constant true
    // CHECK:   [[TMP1:%.+]] = comb.xor bin [[BEFORE]], [[TRUE]]
    // CHECK:   [[TMP2:%.+]] = comb.and bin [[TMP1]], [[AFTER]]
    // CHECK:   cf.cond_br [[TMP2]]
    moore.wait_event {
      %0 = moore.read %a : ref<i1>
      moore.detect_event posedge %0 : i1
    }
    moore.return
  }

  // CHECK: llhd.process {
  moore.procedure initial {
    // CHECK:   [[BEFORE:%.+]] = llhd.prb %a
    // CHECK:   llhd.wait ([[PRB_A4]] : {{.+}}), ^[[CHECK:.+]]
    // CHECK: ^[[CHECK]]:
    // CHECK:   [[AFTER:%.+]] = llhd.prb %a
    // CHECK:   [[TRUE:%.+]] = hw.constant true
    // CHECK:   [[TMP1:%.+]] = comb.xor bin [[AFTER]], [[TRUE]]
    // CHECK:   [[TMP2:%.+]] = comb.and bin [[BEFORE]], [[TMP1]]
    // CHECK:   cf.cond_br [[TMP2]]
    moore.wait_event {
      %0 = moore.read %a : ref<i1>
      moore.detect_event negedge %0 : i1
    }
    moore.return
  }

  // CHECK: llhd.process {
  moore.procedure initial {
    // CHECK:   [[BEFORE:%.+]] = llhd.prb %a
    // CHECK:   llhd.wait ([[PRB_A5]] : {{.+}}), ^[[CHECK:.+]]
    // CHECK: ^[[CHECK]]:
    // CHECK:   [[AFTER:%.+]] = llhd.prb %a
    // CHECK:   [[TRUE:%.+]] = hw.constant true
    // CHECK:   [[TMP1:%.+]] = comb.xor bin [[BEFORE]], [[TRUE]]
    // CHECK:   [[TMP2:%.+]] = comb.and bin [[TMP1]], [[AFTER]]
    // CHECK:   [[TMP3:%.+]] = comb.xor bin [[AFTER]], [[TRUE]]
    // CHECK:   [[TMP4:%.+]] = comb.and bin [[BEFORE]], [[TMP3]]
    // CHECK:   [[TMP5:%.+]] = comb.or bin [[TMP2]], [[TMP4]]
    // CHECK:   cf.cond_br [[TMP5]]
    moore.wait_event {
      %0 = moore.read %a : ref<i1>
      moore.detect_event edge %0 : i1
    }
    moore.return
  }

  // CHECK: llhd.process {
  moore.procedure initial {
    // CHECK:   [[BEFORE:%.+]] = llhd.prb %d
    // CHECK:   llhd.wait ([[PRB_D2]] : {{.+}}), ^[[CHECK:.+]]
    // CHECK: ^[[CHECK]]:
    // CHECK:   [[AFTER:%.+]] = llhd.prb %d
    // CHECK:   [[TMP1:%.+]] = comb.extract [[BEFORE]] from 0 : (i4) -> i1
    // CHECK:   [[TMP2:%.+]] = comb.extract [[AFTER]] from 0 : (i4) -> i1
    // CHECK:   [[TRUE:%.+]] = hw.constant true
    // CHECK:   [[TMP3:%.+]] = comb.xor bin [[TMP1]], [[TRUE]]
    // CHECK:   [[TMP4:%.+]] = comb.and bin [[TMP3]], [[TMP2]]
    // CHECK:   cf.cond_br [[TMP4]]
    moore.wait_event {
      %0 = moore.read %d : ref<i4>
      moore.detect_event posedge %0 : i4
    }
    moore.return
  }

  // CHECK: llhd.process {
  moore.procedure initial {
    // CHECK:   [[BEFORE:%.+]] = llhd.prb %d
    // CHECK:   llhd.wait ([[PRB_D3]] : {{.+}}), ^[[CHECK:.+]]
    // CHECK: ^[[CHECK]]:
    // CHECK:   [[AFTER:%.+]] = llhd.prb %d
    // CHECK:   [[TMP1:%.+]] = comb.extract [[BEFORE]] from 0 : (i4) -> i1
    // CHECK:   [[TMP2:%.+]] = comb.extract [[AFTER]] from 0 : (i4) -> i1
    // CHECK:   [[TRUE:%.+]] = hw.constant true
    // CHECK:   [[TMP3:%.+]] = comb.xor bin [[TMP2]], [[TRUE]]
    // CHECK:   [[TMP4:%.+]] = comb.and bin [[TMP1]], [[TMP3]]
    // CHECK:   cf.cond_br [[TMP4]]
    moore.wait_event {
      %0 = moore.read %d : ref<i4>
      moore.detect_event negedge %0 : i4
    }
    moore.return
  }

  // CHECK: llhd.process {
  moore.procedure initial {
    // CHECK:   [[BEFORE:%.+]] = llhd.prb %d
    // CHECK:   llhd.wait ([[PRB_D4]] : {{.+}}), ^[[CHECK:.+]]
    // CHECK: ^[[CHECK]]:
    // CHECK:   [[AFTER:%.+]] = llhd.prb %d
    // CHECK:   [[TMP1:%.+]] = comb.extract [[BEFORE]] from 0 : (i4) -> i1
    // CHECK:   [[TMP2:%.+]] = comb.extract [[AFTER]] from 0 : (i4) -> i1
    // CHECK:   [[TRUE:%.+]] = hw.constant true
    // CHECK:   [[TMP3:%.+]] = comb.xor bin [[TMP1]], [[TRUE]]
    // CHECK:   [[TMP4:%.+]] = comb.and bin [[TMP3]], [[TMP2]]
    // CHECK:   [[TMP5:%.+]] = comb.xor bin [[TMP2]], [[TRUE]]
    // CHECK:   [[TMP6:%.+]] = comb.and bin [[TMP1]], [[TMP5]]
    // CHECK:   [[TMP7:%.+]] = comb.or bin [[TMP4]], [[TMP6]]
    // CHECK:   cf.cond_br [[TMP7]]
    moore.wait_event {
      %0 = moore.read %d : ref<i4>
      moore.detect_event edge %0 : i4
    }
    moore.return
  }

  // CHECK: [[PRB_A:%.+]] = llhd.prb %a
  // CHECK: [[PRB_B:%.+]] = llhd.prb %b
  // CHECK: llhd.process {
  %cond = moore.constant 0 : i1
  moore.procedure always_comb {
    // CHECK:   cf.br ^[[BB1:.+]]
    // CHECK: ^[[BB1]]:
    // CHECK:   llhd.prb %a
    // CHECK:   llhd.prb %b
    // CHECK:   cf.br ^[[BB2:.+]]
    // CHECK: ^[[BB2]]:
    // CHECK:   llhd.wait ([[PRB_A]], [[PRB_B]] : {{.*}}), ^[[BB1]]
    %1 = moore.conditional %cond : i1 -> i1 {
      %2 = moore.read %a : ref<i1>
      moore.yield %2 : !moore.i1
    } {
      %3 = moore.read %b : ref<i1>
      moore.yield %3 : !moore.i1
    }
    moore.return
  }

  // CHECK: [[PRB_E:%.+]] = llhd.prb %e
  // CHECK: llhd.process {
  // CHECK:   cf.br ^[[BB1:.+]]
  // CHECK: ^[[BB1]]:
  // CHECK:   llhd.prb %e
  // CHECK:   cf.br ^[[BB2:.+]]
  // CHECK: ^[[BB2]]:
  // CHECK:   llhd.wait ([[PRB_E]] : {{.*}}), ^[[BB1]]
  moore.procedure always_latch {
    %3 = moore.read %e : ref<i1>
    moore.return
  }

  // CHECK: %e = llhd.sig %false
  %e = moore.variable : <i1>

  // CHECK: llhd.process {
  moore.procedure initial {
    // CHECK: llhd.wait ([[PRB_A6]], [[PRB_B2]] :
    moore.wait_event {
      %0 = moore.constant 0 : i1
      %1 = moore.conditional %0 : i1 -> i1 {
        %2 = moore.read %a : ref<i1>
        moore.yield %2 : !moore.i1
      } {
        %3 = moore.read %b : ref<i1>
        moore.yield %3 : !moore.i1
      }
      moore.detect_event any %1 : i1
    }
    moore.return
  }
}

// CHECK-LABEL: hw.module @EmptyWaitEvent(
moore.module @EmptyWaitEvent(out out : !moore.l32) {
  // CHECK: [[OUT:%.+]] = llhd.sig : <i32>
  // CHECK: llhd.process {
  // CHECK:   cf.br
  // CHECK: ^bb
  // CHECK:   llhd.halt
  // CHECK: ^bb{{.*}} // no predecessors
  // CHECK: }
  // CHECK: [[PRB:%.+]] = llhd.prb [[OUT]] : i32
  // CHECK: hw.output [[PRB]] : i32
  %0 = moore.constant 0 : l32
  %out = moore.variable : <l32>
  moore.procedure always {
    moore.wait_event {
    }
    moore.blocking_assign %out, %0 : l32
    moore.return
  }
  %1 = moore.read %out : ref<l32>
  moore.output %1 : !moore.l32
}

// CHECK-LABEL: hw.module @WaitLevel(
moore.module @WaitLevel() {
  %a = moore.variable : <i1>
  %b = moore.variable : <i8>

  // A level wait on a single signal.
  // CHECK: llhd.process {
  // CHECK:   cf.br ^[[CHECK:[a-z0-9]+]]
  // CHECK: ^[[CHECK]]:
  // CHECK:   [[V:%.+]] = llhd.prb
  // CHECK:   cf.cond_br [[V]], ^[[RESUME:[a-z0-9]+]], ^[[WAIT:[a-z0-9]+]]
  // CHECK: ^[[WAIT]]:
  // CHECK:   llhd.wait ({{.+}} : i1), ^[[CHECK]]
  // CHECK: ^[[RESUME]]:
  // CHECK:   func.call @dummyA()
  // CHECK:   llhd.halt
  moore.procedure initial {
    moore.wait_level {
      %0 = moore.read %a : ref<i1>
      moore.detect_level %0 : i1
    }
    func.call @dummyA() : () -> ()
    moore.return
  }

  // A level wait on a condition computed from multiple signals.
  // CHECK: llhd.process {
  // CHECK: ^[[CHECK2:[a-z0-9]+]]:
  // CHECK:   comb.icmp
  // CHECK:   comb.and
  // CHECK:   cf.cond_br
  // CHECK:   llhd.wait ({{.+}}, {{.+}} : i1, i8), ^[[CHECK2]]
  moore.procedure initial {
    moore.wait_level {
      %0 = moore.read %a : ref<i1>
      %1 = moore.read %b : ref<i8>
      %2 = moore.bool_cast %1 : i8 -> i1
      %3 = moore.and %0, %2 : i1
      moore.detect_level %3 : i1
    }
    moore.return
  }
}

// CHECK-LABEL: hw.module @WaitLevelConstant
moore.module @WaitLevelConstant() {
  // A constant condition has nothing to observe, and resumes immediately.
  // CHECK: llhd.process {
  // CHECK:   cf.br ^[[CHECK:[a-z0-9]+]]
  // CHECK: ^[[CHECK]]:
  // CHECK:   [[TRUE:%.+]] = hw.constant true
  // CHECK:   cf.cond_br [[TRUE]], ^[[RESUME:[a-z0-9]+]], ^[[WAIT:[a-z0-9]+]]
  // CHECK: ^[[WAIT]]:
  // CHECK:   llhd.wait ^[[CHECK]]
  // CHECK: ^[[RESUME]]:
  // CHECK:   llhd.halt
  moore.procedure initial {
    moore.wait_level {
      %c = moore.constant 1 : i1
      moore.detect_level %c : i1
    }
    moore.return
  }
}

// CHECK-LABEL: hw.module @WaitLevelFourState
moore.module @WaitLevelFourState(in %in : !moore.l1) {
  %x = moore.variable : <l1>
  // 4-state variable condition, probed inside the body and observed outside.
  // CHECK: [[OBS:%.+]] = llhd.prb %x : i1
  // CHECK: llhd.process {
  // CHECK:   cf.br ^[[CHECK:[a-z0-9]+]]
  // CHECK: ^[[CHECK]]:
  // CHECK:   [[V:%.+]] = llhd.prb %x : i1
  // CHECK:   cf.cond_br [[V]], ^[[RESUME:[a-z0-9]+]], ^[[WAIT:[a-z0-9]+]]
  // CHECK: ^[[WAIT]]:
  // CHECK:   llhd.wait ([[OBS]] : i1), ^[[CHECK]]
  moore.procedure initial {
    moore.wait_level {
      %0 = moore.read %x : ref<l1>
      moore.detect_level %0 : l1
    }
    moore.return
  }

  // Condition defined outside the process (module port).
  // CHECK: llhd.process {
  // CHECK:   cf.br ^[[CHECK:[a-z0-9]+]]
  // CHECK: ^[[CHECK]]:
  // CHECK:   cf.cond_br %in, ^[[RESUME:[a-z0-9]+]], ^[[WAIT:[a-z0-9]+]]
  // CHECK: ^[[WAIT]]:
  // CHECK:   llhd.wait (%in : i1), ^[[CHECK]]
  moore.procedure initial {
    moore.wait_level {
      moore.detect_level %in : l1
    }
    moore.return
  }
}

// CHECK-LABEL: hw.module @WaitLevelMultiple
moore.module @WaitLevelMultiple(in %a : !moore.i1, in %b : !moore.i1) {
  // Several waits in one process, with code in between and after.
  // CHECK: llhd.process {
  // CHECK:   call @dummyA()
  // CHECK:   cf.br ^[[A_CHECK:[a-z0-9]+]]
  // CHECK: ^[[A_CHECK]]:
  // CHECK:   call @dummyB()
  // CHECK:   call @dummyC()
  // CHECK:   cf.cond_br %a, ^[[A_RESUME:[a-z0-9]+]], ^[[A_WAIT:[a-z0-9]+]]
  // CHECK: ^[[A_WAIT]]:
  // CHECK:   llhd.wait (%a : i1), ^[[A_CHECK]]
  // CHECK: ^[[A_RESUME]]:
  // CHECK:   call @dummyA()
  // CHECK:   cf.br ^[[B_CHECK:[a-z0-9]+]]
  // CHECK: ^[[B_CHECK]]:
  // CHECK:   call @dummyB()
  // CHECK:   call @dummyC()
  // CHECK:   cf.cond_br %b, ^[[B_RESUME:[a-z0-9]+]], ^[[B_WAIT:[a-z0-9]+]]
  // CHECK: ^[[B_WAIT]]:
  // CHECK:   llhd.wait (%b : i1), ^[[B_CHECK]]
  // CHECK: ^[[B_RESUME]]:
  // CHECK:   call @dummyA()
  // CHECK:   llhd.halt
  moore.procedure initial {
    func.call @dummyA() : () -> ()
    moore.wait_level {
      func.call @dummyB() : () -> ()
      moore.detect_level %a : i1
      func.call @dummyC() : () -> ()
    }
    func.call @dummyA() : () -> ()
    moore.wait_level {
      func.call @dummyB() : () -> ()
      moore.detect_level %b : i1
      func.call @dummyC() : () -> ()
    }
    func.call @dummyA() : () -> ()
    moore.return
  }

  // In a looping procedure the resume block branches back to the start.
  // CHECK: llhd.process {
  // CHECK:   cf.br ^[[LOOP:[a-z0-9]+]]
  // CHECK: ^[[LOOP]]:
  // CHECK:   cf.br ^[[CHECK:[a-z0-9]+]]
  // CHECK: ^[[CHECK]]:
  // CHECK:   cf.cond_br %a, ^[[RESUME:[a-z0-9]+]], ^[[WAIT:[a-z0-9]+]]
  // CHECK: ^[[WAIT]]:
  // CHECK:   llhd.wait (%a : i1), ^[[CHECK]]
  // CHECK: ^[[RESUME]]:
  // CHECK:   cf.br ^[[LOOP]]
  moore.procedure always {
    moore.wait_level {
      moore.detect_level %a : i1
    }
    moore.return
  }
}

// CHECK-LABEL: hw.module @WaitLevelNoDetect
moore.module @WaitLevelNoDetect() {
  // Without any `detect_level` op the process can never resume, and halts.
  // CHECK: llhd.process {
  // CHECK-NEXT: llhd.halt
  moore.procedure initial {
    moore.wait_level {
    }
    moore.return
  }
}

// CHECK-LABEL: hw.module @WaitLevelMultipleDetects
moore.module @WaitLevelMultipleDetects(in %a : !moore.i1, in %b : !moore.i1) {
  // Multiple levels resume the process if any of them is true.
  // CHECK: llhd.process {
  // CHECK:   cf.br ^[[CHECK:[a-z0-9]+]]
  // CHECK: ^[[CHECK]]:
  // CHECK:   [[OR:%.+]] = comb.or bin %a, %b
  // CHECK:   cf.cond_br [[OR]], ^[[RESUME:[a-z0-9]+]], ^[[WAIT:[a-z0-9]+]]
  // CHECK: ^[[WAIT]]:
  // CHECK:   llhd.wait (%a, %b : i1, i1), ^[[CHECK]]
  moore.procedure initial {
    moore.wait_level {
      moore.detect_level %a : i1
      moore.detect_level %b : i1
    }
    moore.return
  }
}

// CHECK-LABEL: hw.module @WaitDelay
moore.module @WaitDelay(in %d: !moore.time) {
  // CHECK: llhd.process {
  // CHECK:   [[TMP:%.+]] = llhd.constant_time <1000000fs, 0d>
  // CHECK:   func.call @dummyA()
  // CHECK:   llhd.wait delay [[TMP]], ^[[RESUME1:.+]]
  // CHECK: ^[[RESUME1]]:
  // CHECK:   func.call @dummyB()
  // CHECK:   llhd.wait delay %d, ^[[RESUME2:.+]]
  // CHECK: ^[[RESUME2]]:
  // CHECK:   func.call @dummyC()
  // CHECK:   llhd.halt
  // CHECK: }
  moore.procedure initial {
    %0 = moore.constant_time 1000000 fs
    func.call @dummyA() : () -> ()
    moore.wait_delay %0
    func.call @dummyB() : () -> ()
    moore.wait_delay %d
    func.call @dummyC() : () -> ()
    moore.return
  }
}

// Just check that block without predecessors are handled without crashing
// CHECK-LABEL: @NoPredecessorBlockErasure
moore.module @NoPredecessorBlockErasure(in %clk_i : !moore.l1, in %raddr_i : !moore.array<2 x l5>, out rdata_o : !moore.array<2 x l32>, in %waddr_i : !moore.array<1 x l5>, in %wdata_i : !moore.array<1 x l32>, in %we_i : !moore.l1) {
  %0 = moore.constant 0 : l32
  %1 = moore.constant 1 : i32
  %2 = moore.constant 0 : i32
  %rdata_o = moore.variable : <array<2 x l32>>
  %mem = moore.variable : <array<32 x l32>>
  moore.procedure always_ff {
    cf.br ^bb1(%2 : !moore.i32)
  ^bb1(%4: !moore.i32):  // 2 preds: ^bb0, ^bb8
    moore.return
  ^bb2:  // no predecessors
    cf.br ^bb3(%2 : !moore.i32)
  ^bb3(%5: !moore.i32):  // 2 preds: ^bb2, ^bb6
    cf.br ^bb8
  ^bb4:  // no predecessors
    cf.br ^bb6
  ^bb5:  // no predecessors
    cf.br ^bb6
  ^bb6:  // 2 preds: ^bb4, ^bb5
    %6 = moore.add %5, %1 : i32
    cf.br ^bb3(%6 : !moore.i32)
  ^bb7:  // no predecessors
    %7 = moore.extract_ref %mem from 0 : ref<array<32 x l32>> -> ref<l32>
    moore.nonblocking_assign %7, %0 : l32
    cf.br ^bb8
  ^bb8:  // 2 preds: ^bb3, ^bb7
    %8 = moore.add %4, %1 : i32
    cf.br ^bb1(%8 : !moore.i32)
  }
  %3 = moore.read %rdata_o : ref<array<2 x l32>>
  moore.output %3 : !moore.array<2 x l32>
}

// CHECK: [[TMP:%.+]] = hw.constant 42 : i32
%dbg0 = moore.constant 42 : l32
// CHECK: dbg.variable "a", [[TMP]] : i32
dbg.variable "a", %dbg0 : !moore.l32
// CHECK: [[SCOPE:%.+]] = dbg.scope
%dbg1 = dbg.scope "foo", "bar"
// CHECK: dbg.variable "b", [[TMP]] scope [[SCOPE]] : i32
dbg.variable "b", %dbg0 scope %dbg1 : !moore.l32
// CHECK: dbg.array [[[TMP]]] : i32
dbg.array [%dbg0] : !moore.l32
// CHECK: dbg.struct {"q": [[TMP]]} : i32
dbg.struct {"q": %dbg0} : !moore.l32

// CHECK-LABEL: hw.module @Assert
moore.module @Assert(in %cond : !moore.l1)  {
  moore.procedure always {
  // CHECK: verif.assert %cond label "cond" : i1
  moore.assert immediate %cond label "cond" : l1
  // CHECK: verif.assume %cond label "" : i1
  moore.assume observed %cond  : l1
  // CHECK: verif.cover %cond label "" : i1
  moore.cover final %cond : l1
  moore.return
  }
}

// CHECK-LABEL: func.func @ConstantString
func.func @ConstantString() {
  // CHECK: hw.constant 1415934836 : i32
  %str = moore.constant_string "Test" : i32
  // CHECK: hw.constant 1415934836 : i36
  %str1 = moore.constant_string "Test" : i36
  // CHECK: hw.constant 116 : i8
  %str2 = moore.constant_string "Test" : i8
  // CHECK: hw.constant 0 : i7
  %str_trunc = moore.constant_string "Test" : i7
  // CHECK: hw.constant 29556 : i17
  %str_trunc1 = moore.constant_string "Test" : i17
  // CHECK: hw.constant 0 : i0
  %str_empty = moore.constant_string "" : i0
  // CHECK: hw.constant 0 : i8
  %str_empty_zext = moore.constant_string "" : i8
  return
}

// CHECK-LABEL: func.func @RecurciveConditional
func.func @RecurciveConditional(%arg0 : !moore.l1, %arg1 : !moore.l1) {
  // CHECK: [[C_2:%.+]] = hw.constant -2 : i2
  // CHECK: [[C_1:%.+]] = hw.constant 1 : i2
  // CHECK: [[C_0:%.+]] = hw.constant 0 : i2
  %c_2 = moore.constant -2 : l2
  %c_1 = moore.constant 1 : l2
  %c_0 = moore.constant 0 : l2

  // CHECK: [[MUX0:%.+]] = comb.mux %arg1, [[C_0]], [[C_1]] : i2
  // CHECK: [[MUX1:%.+]] = comb.mux %arg0, [[MUX0]], [[C_2]] : i2
  %0 = moore.conditional %arg0 : l1 -> l2 {
    %1 = moore.conditional %arg1 : l1 -> l2 {
      moore.yield %c_0 : l2
    } {
      moore.yield %c_1 : l2
    }
    moore.yield %1 : l2
  } {
    moore.yield %c_2 : l2
  }

  return
}

// CHECK-LABEL: func.func @Conversions
func.func @Conversions(%arg0: !moore.i16, %arg1: !moore.l16) {
  // CHECK: [[TMP:%.+]] = comb.extract %arg0 from 0 : (i16) -> i8
  // CHECK: dbg.variable "trunc", [[TMP]]
  %0 = moore.trunc %arg0 : i16 -> i8
  dbg.variable "trunc", %0 : !moore.i8

  // CHECK: [[ZEXT:%.+]] = hw.constant 0 : i16
  // CHECK: [[TMP:%.+]] = comb.concat [[ZEXT]], %arg0 : i16, i16
  // CHECK: dbg.variable "zext", [[TMP]]
  %1 = moore.zext %arg0 : i16 -> i32
  dbg.variable "zext", %1 : !moore.i32

  // CHECK: [[SIGN:%.+]] = comb.extract %arg0 from 15 : (i16) -> i1
  // CHECK: [[SEXT:%.+]] = comb.replicate [[SIGN]] : (i1) -> i16
  // CHECK: [[TMP:%.+]] = comb.concat [[SEXT]], %arg0 : i16, i16
  // CHECK: dbg.variable "sext", [[TMP]]
  %2 = moore.sext %arg0 : i16 -> i32
  dbg.variable "sext", %2 : !moore.i32

  // CHECK: dbg.variable "i2l", %arg0 : i16
  %3 = moore.int_to_logic %arg0 : i16
  dbg.variable "i2l", %3 : !moore.l16

  // CHECK: dbg.variable "l2i", %arg1 : i16
  %4 = moore.logic_to_int %arg1 : l16
  dbg.variable "l2i", %4 : !moore.i16

  // CHECK: dbg.variable "builtin_bool", %arg1 : i16
  %5 = moore.logic_to_int %arg1 : l16
  %6 = moore.to_builtin_int %5 : i16
  dbg.variable "builtin_bool", %6 : i16

  // CHECK: dbg.variable "builtin2moore", %arg0 : i16
  %7 = moore.to_builtin_int %arg0 : !moore.i16
  %8 = moore.from_builtin_int %7 : i16
  dbg.variable "builtin2moore", %8 : !moore.i16

  return
}

// CHECK-LABEL: func.func @PowUOp
func.func @PowUOp(%arg0: !moore.l32, %arg1: !moore.l32) {
  // CHECK: %[[ZEROVAL:.*]] = hw.constant false
  // CHECK: %[[CONCATA:.*]] = comb.concat %[[ZEROVAL]], %arg0 : i1, i32
  // CHECK: %[[CONCATB:.*]] = comb.concat %[[ZEROVAL]], %arg1 : i1, i32
  // CHECK: %[[RES:.*]] = math.ipowi %[[CONCATA]], %[[CONCATB]] : i33
  // CHECK: comb.extract %[[RES]] from 0 : (i33) -> i32
  %0 = moore.powu %arg0, %arg1 : l32
  return
}

// CHECK-LABEL: func.func @PowSOp
func.func @PowSOp(%arg0: !moore.i32, %arg1: !moore.i32) {
  // CHECK: %[[RES:.*]] = math.ipowi %arg0, %arg1 : i32
  %0 = moore.pows %arg0, %arg1 : i32
  return
}

// CHECK-LABEL: func.func @Clog2
func.func @Clog2(%arg0: !moore.i32) {
  // CHECK: [[C0:%.+]] = hw.constant 0 : i32
  // CHECK: [[C1:%.+]] = hw.constant 1 : i32
  // CHECK: [[WIDTH:%.+]] = hw.constant 32 : i32
  // CHECK: [[VALMINUS1:%.+]] = comb.sub %arg0, [[C1]] : i32
  // CHECK: [[NZEROS:%.+]] = math.ctlz [[VALMINUS1]] : i32
  // CHECK: [[SUB:%.+]] = comb.sub [[WIDTH]], [[NZEROS]] : i32
  // CHECK: [[ISZERO:%.+]] = comb.icmp eq %arg0, [[C0]] : i32
  // CHECK: comb.mux [[ISZERO]], [[C0]], [[SUB]] : i32
  %0 = moore.builtin.clog2 %arg0 : i32
  return
}

// CHECK-LABEL: @scfInsideProcess
moore.module @scfInsideProcess(in %in0: !moore.i32, in %in1: !moore.i32) {
  %var = moore.variable : <!moore.i32>
  // CHECK: llhd.process
  // CHECK-NOT: scf.for
  moore.procedure initial {
    %0 = moore.pows %in0, %in1 : !moore.i32
    moore.blocking_assign %var, %0 : !moore.i32
    moore.return
  }
}

// CHECK-LABEL: @blockArgAsObservedValue
moore.module @blockArgAsObservedValue(in %in0: !moore.i32, in %in1: !moore.i32) {
  %var = moore.variable : <!moore.i32>
  // CHECK: [[PRB:%.+]] = llhd.prb %var : i32
  // CHECK: llhd.process
  moore.procedure always_comb {
      %0 = moore.add %in0, %in1 : !moore.i32
      moore.blocking_assign %var, %0 : !moore.i32
      // CHECK:   llhd.wait (%in0, %in1, [[PRB]] : i32, i32, i32), ^bb1
      moore.return
  }
}

// CHECK-LABEL: hw.module @StringAssignInAlwaysComb
moore.module @StringAssignInAlwaysComb(in %cond: !moore.i1) {
  %str = moore.variable : <!moore.string>
  // CHECK: llhd.process
  moore.procedure always_comb {
    %on = moore.constant_string "on" : i16
    %on_s = moore.int_to_string %on : i16
    %off = moore.constant_string "off" : i24
    %off_s = moore.int_to_string %off : i24
    %c = moore.to_builtin_int %cond :i1
    cf.cond_br %c, ^bb1, ^bb2
  ^bb1:
    moore.blocking_assign %str, %on_s : string
    cf.br ^bb3
  ^bb2:
    moore.blocking_assign %str, %off_s : string
    cf.br ^bb3
  ^bb3:
    // CHECK: llhd.wait (%cond : i1), ^bb1
    moore.return
  }
}

// CHECK-LABEL: @Time
// CHECK-SAME: (%arg0: !llhd.time) -> (!llhd.time, !llhd.time)
func.func @Time(%arg0: !moore.time) -> (!moore.time, !moore.time) {
  // CHECK-NEXT: [[TMP:%.+]] = llhd.constant_time <1234000fs, 0d>
  %0 = moore.constant_time 1234000 fs
  // CHECK-NEXT: return %arg0, [[TMP]] : !llhd.time, !llhd.time
  return %arg0, %0 : !moore.time, !moore.time
}

// CHECK-LABEL: @Unreachable
moore.module @Unreachable() {
  // CHECK: llhd.process
  moore.procedure initial {
    // CHECK-NEXT: ub.unreachable
    moore.unreachable
  }
}

// CHECK-LABEL: @UnreachableInFunction
func.func @UnreachableInFunction() {
  // CHECK-NEXT: ub.unreachable
  moore.unreachable
}

// CHECK-LABEL: @SimulationControl
func.func @SimulationControl() {
  // CHECK-NOT: moore.builtin.finish_message
  moore.builtin.finish_message false
  moore.builtin.finish_message true

  // CHECK-NEXT: sim.pause quiet
  moore.builtin.stop

  // CHECK-NEXT: sim.terminate success, quiet
  moore.builtin.finish 0
  // CHECK-NEXT: sim.terminate failure, quiet
  moore.builtin.finish 42

  return
}

// CHECK-LABEL: @SeverityToPrint
func.func @SeverityToPrint() {
  // CHECK: [[MSG:%.*]] = sim.fmt.literal "Fatal condition met!"
  // CHECK-NEXT: [[PFX:%.*]] = sim.fmt.literal "Fatal: "
  // CHECK-NEXT: [[CONCAT:%.*]] = sim.fmt.concat ([[PFX]], [[MSG]])
  // CHECK-NEXT: sim.proc.print [[CONCAT]]
  %0 = moore.fmt.literal "Fatal condition met!"
  moore.builtin.severity fatal %0

  // CHECK: [[MSG:%.*]] = sim.fmt.literal "Error condition met!"
  // CHECK-NEXT: [[PFX:%.*]] = sim.fmt.literal "Error: "
  // CHECK-NEXT: [[CONCAT:%.*]] = sim.fmt.concat ([[PFX]], [[MSG]])
  // CHECK-NEXT: sim.proc.print [[CONCAT]]
  %1 = moore.fmt.literal "Error condition met!"
  moore.builtin.severity error %1

  // CHECK: [[MSG:%.*]] = sim.fmt.literal "Warning condition met!"
  // CHECK-NEXT: [[PFX:%.*]] = sim.fmt.literal "Warning: "
  // CHECK-NEXT: [[CONCAT:%.*]] = sim.fmt.concat ([[PFX]], [[MSG]])
  // CHECK-NEXT: sim.proc.print [[CONCAT]]
  %2 = moore.fmt.literal "Warning condition met!"
  moore.builtin.severity warning %2

  // CHECK: [[MSG:%.*]] = sim.fmt.literal "Info condition met!"
  // CHECK-NEXT: [[PFX:%.*]] = sim.fmt.literal "Info: "
  // CHECK-NEXT: [[CONCAT:%.*]] = sim.fmt.concat ([[PFX]], [[MSG]])
  // CHECK-NEXT: sim.proc.print [[CONCAT]]
  %3 = moore.fmt.literal "Info condition met!"
  moore.builtin.severity info %3

  return
}

// CHECK-LABEL: func.func @CHandle(%arg0: !llvm.ptr)
func.func @CHandle(%arg0: !moore.chandle) {
    return
}

// CHECK-LABEL: @MultiDimensionalSlice
moore.module @MultiDimensionalSlice(in %in : !moore.array<2 x array<2 x l2>>, out out : !moore.array<2 x l2>) {
  // CHECK-NEXT: [[IDX:%.*]] = hw.constant false
  // CHECK-NEXT: [[V:%.*]] = hw.array_get %in[[[IDX]]]
  // CHECK-NEXT: hw.output [[V]] : !hw.array<2xi2>
  %0 = moore.extract %in from 0 : array<2 x array<2 x l2>> -> array<2 x l2>
  moore.output %0 : !moore.array<2 x l2>
}

// CHECK-LABEL: hw.module @ContinuousAssignment
// CHECK-SAME: in %a : !llhd.ref<i42>
// CHECK-SAME: in %b : i42
// CHECK-SAME: in %c : !llhd.time
moore.module @ContinuousAssignment(in %a: !moore.ref<i42>, in %b: !moore.i42, in %c: !moore.time) {
  // CHECK-NEXT: llhd.assign %a, %b
  moore.assign %a, %b : ref<i42>
  // CHECK-NEXT: llhd.drv %a, %b after %c
  moore.delayed_assign %a, %b, %c : ref<i42>
}

// CHECK-LABEL: func.func @NonBlockingAssignment
// CHECK-SAME: %arg0: !llhd.ref<i42>
// CHECK-SAME: %arg1: i42
// CHECK-SAME: %arg2: !llhd.time
func.func @NonBlockingAssignment(%arg0: !moore.ref<i42>, %arg1: !moore.i42, %arg2: !moore.time) {
  // CHECK-NEXT: [[DELTA:%.+]] = llhd.constant_time <0ns, 1d>
  // CHECK-NEXT: llhd.drv %arg0, %arg1 after [[DELTA]]
  moore.nonblocking_assign %arg0, %arg1 : i42
  // CHECK-NEXT: llhd.drv %arg0, %arg1 after %arg2
  moore.delayed_nonblocking_assign %arg0, %arg1, %arg2 : i42
  return
}

// CHECK-LABEL: func.func @ConstantReals
func.func @ConstantReals() {
  // CHECK: arith.constant 1.234500e+00 : f32
  moore.constant_real 1.234500e+00 : f32
  // CHECK: arith.constant 1.234500e+00 : f64
  moore.constant_real 1.234500e+00 : f64
  return
}

// CHECK-LABEL: func.func @IntToRealLowering
func.func @IntToRealLowering(%arg0: !moore.i32, %arg1: !moore.i42) {
  // CHECK-NEXT: arith.sitofp {{%.*}} : i32 to f32
  // CHECK-NEXT: arith.uitofp {{%.*}} : i42 to f64
  %0 = moore.sint_to_real %arg0 : i32 -> f32
  %1 = moore.uint_to_real %arg1 : i42 -> f64
  return
}

// CHECK-LABEL: func.func @RealToIntLowering
func.func @RealToIntLowering(%arg0: !moore.f32, %arg1: !moore.f64) {
  // CHECK-NEXT: arith.fptosi %arg0 : f32 to i42
  // CHECK-NEXT: arith.fptosi %arg1 : f64 to i42
  %0 = moore.real_to_int %arg0 : f32 -> i42
  %1 = moore.real_to_int %arg1 : f64 -> i42
  return
}

// CHECK-LABEL: func.func @CurrentTime
func.func @CurrentTime() -> !moore.time {
  // CHECK-NEXT: [[TMP:%.+]] = llhd.current_time
  %0 = moore.builtin.time
  // CHECK-NEXT: return [[TMP]] : !llhd.time
  return %0 : !moore.time
}

// CHECK-LABEL: func.func @TimeConversion
func.func @TimeConversion(%arg0: !moore.l64, %arg1: !moore.time) -> (!moore.time, !moore.l64) {
  // CHECK-NEXT: [[TMP0:%.+]] = llhd.int_to_time %arg0
  %0 = moore.logic_to_time %arg0
  // CHECK-NEXT: [[TMP1:%.+]] = llhd.time_to_int %arg1
  %1 = moore.time_to_logic %arg1
  // CHECK-NEXT: return [[TMP0]], [[TMP1]]
  return %0, %1 : !moore.time, !moore.l64
}

// CHECK-LABEL: func.func @BoolCastAggregates
func.func @BoolCastAggregates(%arg0: !moore.struct<{valid: l1, is_read: l1}>, %arg1: !moore.array<4 x i8>) -> (!moore.l1, !moore.i1) {
  // CHECK-NEXT: [[CAST0:%.+]] = hw.bitcast %arg0 : (!hw.struct<valid: i1, is_read: i1>) -> i2
  // CHECK-NEXT: [[ZERO0:%.+]] = hw.constant 0 : i2
  // CHECK-NEXT: [[NE0:%.+]] = comb.icmp ne [[CAST0]], [[ZERO0]] : i2
  %0 = moore.bool_cast %arg0 : !moore.struct<{valid: l1, is_read: l1}> -> !moore.l1
  // CHECK-NEXT: [[CAST1:%.+]] = hw.bitcast %arg1 : (!hw.array<4xi8>) -> i32
  // CHECK-NEXT: [[ZERO1:%.+]] = hw.constant 0 : i32
  // CHECK-NEXT: [[NE1:%.+]] = comb.icmp ne [[CAST1]], [[ZERO1]] : i32
  %1 = moore.bool_cast %arg1 : !moore.array<4 x i8> -> !moore.i1
  // CHECK-NEXT: return [[NE0]], [[NE1]]
  return %0, %1 : !moore.l1, !moore.i1
}

// CHECK-LABEL: func.func @IntToStringConversion
func.func @IntToStringConversion(%arg0: !moore.i45) {
  // CHECK-NEXT: sim.string.int_to_string %arg0 : i45
  moore.int_to_string %arg0 : i45
  return
}

// CHECK-LABEL: func.func @StringToIntConversion
func.func @StringToIntConversion(%arg0: !moore.string) {
  // CHECK-NEXT: sim.string.string_to_int %arg0 : i45
  moore.string_to_int %arg0 : i45
  return
}

// CHECK-LABEL: func.func @FormatStringToStringConversion
func.func @FormatStringToStringConversion(%arg0: !moore.format_string) {
  // CHECK-NEXT: sim.string.format_to_string %arg0
  %0 = moore.fstring_to_string %arg0
  return
}

// CHECK-LABEL: func.func @ConvertRealOperations
func.func @ConvertRealOperations(%arg0: !moore.f32, %arg1: !moore.f64) {
  // CHECK: arith.extf %arg0 : f32 to f64
  moore.convert_real %arg0 : f32 -> f64

  // CHECK: arith.truncf %arg1 : f64 to f32
  moore.convert_real %arg1 : f64 -> f32

  return
}

// CHECK-LABEL: func.func @RealBitsLowering
func.func @RealBitsLowering(%arg0: !moore.f64, %arg1: !moore.i64, %arg2: !moore.f32, %arg3: !moore.i32) {
  // CHECK-NEXT: arith.bitcast %arg0 : f64 to i64
  %0 = moore.builtin.realtobits %arg0

  // CHECK-NEXT: arith.bitcast %arg1 : i64 to f64
  %1 = moore.builtin.bitstoreal %arg1 : i64

  // CHECK-NEXT: arith.bitcast %arg2 : f32 to i32
  %2 = moore.builtin.shortrealtobits %arg2

  // CHECK-NEXT: arith.bitcast %arg3 : i32 to f32
  %3 = moore.builtin.bitstoshortreal %arg3 : i32
  return
}

// CHECK-LABEL: func.func @StringOperations
// CHECK-SAME: %arg0: i32
// CHECK-SAME: %arg1: !sim.dstring
// CHECK-SAME: %arg2: !sim.dstring
func.func @StringOperations(%arg0: !moore.i32, %arg1: !moore.string, %arg2: !moore.string) {
  // CHECK: sim.string.int_to_string %arg0 : i32
  moore.int_to_string %arg0 : i32
  // CHECK: sim.string.concat ()
  moore.string.concat ()
  // CHECK: sim.string.concat (%arg1)
  moore.string.concat (%arg1)
  // CHECK: sim.string.concat (%arg1, %arg2)
  moore.string.concat (%arg1, %arg2)
  // CHECK: sim.string.length %arg1
  moore.string.len %arg1
  // CHECK: sim.string.cmp eq %arg1, %arg2 : !sim.dstring
  moore.string_cmp eq %arg1, %arg2 : string -> i1
  // CHECK: sim.string.cmp ne %arg1, %arg2 : !sim.dstring
  moore.string_cmp ne %arg1, %arg2 : string -> i1
  // CHECK: sim.string.cmp le %arg1, %arg2 : !sim.dstring
  moore.string_cmp le %arg1, %arg2 : string -> i1
  // CHECK: sim.string.cmp lt %arg1, %arg2 : !sim.dstring
  moore.string_cmp lt %arg1, %arg2 : string -> i1
  // CHECK: sim.string.cmp ge %arg1, %arg2 : !sim.dstring
  moore.string_cmp ge %arg1, %arg2 : string -> i1
  // CHECK: sim.string.cmp gt %arg1, %arg2 : !sim.dstring
  moore.string_cmp gt %arg1, %arg2 : string -> i1
  // CHECK: sim.string.compare %arg1, %arg2
  moore.string.compare %arg1, %arg2
  // CHECK: [[LOWER_LHS:%.+]] = sim.string.tolower %arg1
  // CHECK: [[LOWER_RHS:%.+]] = sim.string.tolower %arg2
  // CHECK: sim.string.compare [[LOWER_LHS]], [[LOWER_RHS]]
  moore.string.icompare %arg1, %arg2
  // CHECK: sim.string.tolower %arg1
  moore.string.tolower %arg1
  // CHECK: sim.string.toupper %arg1
  moore.string.toupper %arg1
  return
}

// CHECK-LABEL: func.func @StringIndexing
// CHECK-SAME: %arg0: !sim.dstring
// CHECK-SAME: %arg1: i32
func.func @StringIndexing(%arg0: !moore.string, %arg1: !moore.i32) {
  // CHECK: sim.string.get %arg0[%arg1]
  %0 = moore.string.get %arg0[%arg1]
  return
}

// CHECK-LABEL: func.func @StringSubstr
// CHECK-SAME: %arg0: !sim.dstring
// CHECK-SAME: %arg1: i32
// CHECK-SAME: %arg2: i32
func.func @StringSubstr(%arg0: !moore.string, %arg1: !moore.i32, %arg2: !moore.i32) {
  // CHECK:      [[ZERO:%.+]] = hw.constant 0 : i32
  // CHECK-NEXT: [[EMPTY:%.+]] = sim.string.literal ""
  // CHECK-NEXT: [[LEN:%.+]] = sim.string.length %arg0
  // CHECK-NEXT: [[STARTGE0:%.+]]   = arith.cmpi sge, %arg1, [[ZERO]] : i32
  // CHECK-NEXT: [[ENDGESTART:%.+]] = arith.cmpi sge, %arg2, %arg1 : i32
  // CHECK-NEXT: [[ENDLELEN:%.+]]   = arith.cmpi sle, %arg2, [[LEN]] : i32
  // CHECK-NEXT: [[AND0:%.+]] = arith.andi [[STARTGE0]], [[ENDGESTART]] : i1
  // CHECK-NEXT: [[AND1:%.+]] = arith.andi [[ENDLELEN]], [[AND0]] : i1
  // CHECK-NEXT: [[SUBSTR:%.+]] = sim.string.substr %arg0[%arg1 : %arg2]
  // CHECK-NEXT: arith.select [[AND1]], [[SUBSTR]], [[EMPTY]] : !sim.dstring
  %0 = moore.string.substr %arg0[%arg1 : %arg2]
  return
}

// CHECK-LABEL: func.func @QueueOperations
func.func @QueueOperations(%arg0: !moore.i32, %arg1: !moore.i32) {
  // CHECK: [[EMPTY:%.+]] = sim.queue.empty : <i32, 10>
  // CHECK: [[Q:%.+]] = llhd.sig [[EMPTY]] : <!sim.queue<i32, 10>>
  %q = moore.variable : <!moore.queue<i32, 10>>
  // CHECK: [[QR:%.+]] = llhd.prb [[Q]]
  // CHECK: [[NEWQ:%.+]] = sim.queue.push_back %arg0 into [[QR]] : <i32, 10>
  // CHECK: llhd.assign [[Q]], [[NEWQ]]
  moore.push_back %arg0 into %q : <!moore.queue<i32, 10>>

  // CHECK: [[QR:%.+]] = llhd.prb [[Q]]
  // CHECK: [[NEWQ:%.+]] = sim.queue.push_front %arg0 into [[QR]] : <i32, 10>
  // CHECK: llhd.assign [[Q]], [[NEWQ]]
  moore.push_front %arg0 into %q : <!moore.queue<i32, 10>>

  // CHECK: [[QR:%.+]] = llhd.prb [[Q]]
  // CHECK: [[NEWQ:%.+]], [[POPPED:%.+]] = sim.queue.pop_back from [[QR]] : <i32, 10>
  // CHECK: llhd.assign [[Q]], [[NEWQ]]
  moore.pop_back from %q : <!moore.queue<i32, 10>>

  // CHECK: [[QR:%.+]] = llhd.prb [[Q]]
  // CHECK: [[NEWQ:%.+]], [[POPPED:%.+]] = sim.queue.pop_front from [[QR]] : <i32, 10>
  // CHECK: llhd.assign [[Q]], [[NEWQ]]
  moore.pop_front from %q : <!moore.queue<i32, 10>>

  // CHECK: [[QR:%.+]] = llhd.prb [[Q]]
  // CHECK: [[NEWQ:%.+]] = sim.queue.delete index %arg0 of [[QR]] : <i32, 10>
  // CHECK: llhd.assign [[Q]], [[NEWQ]]
  moore.queue.delete index %arg0 of %q : <!moore.queue<i32, 10>>

  // CHECK: [[QR:%.+]] = llhd.prb [[Q]]
  // CHECK: [[NEWQ:%.+]] = sim.queue.insert %arg0 into [[QR]] at %arg1 : <i32, 10>
  // CHECK: llhd.assign [[Q]], [[NEWQ]]
  moore.queue.insert %arg0 into %q at %arg1 : <!moore.queue<i32, 10>>

  // CHECK: [[QR:%.+]] = llhd.prb [[Q]]
  // CHECK: [[NEWQ:%.+]] = sim.queue.set [[QR]][%arg1] = %arg0 : <i32, 10>
  // CHECK: llhd.assign [[Q]], [[NEWQ]]
  moore.queue.set %q[%arg1] = %arg0 : <!moore.queue<i32, 10>>

  // CHECK: [[QR:%.+]] = llhd.prb [[Q]]
  %qr = moore.read %q : ref<!moore.queue<i32, 10>>

  // CHECK: [[NEWQ:%.+]] = sim.queue.empty : <i32, 10>
  // CHECK: llhd.assign [[Q]], [[NEWQ]]
  moore.queue.clear %q : <!moore.queue<i32, 10>>

  // CHECK: sim.queue.size [[QR]]
  moore.builtin.size %qr : <i32, 10>

  // CHECK: [[QEL:%.+]] = sim.queue.get %arg0 of [[QR]] : <i32, 10>
  %el = moore.dyn_queue_extract %qr from %arg0 to %arg0 : <i32, 10>, i32 -> i32

  // CHECK: [[NEWQ:%.+]] = sim.queue.slice [[QR]] from %arg0 to %arg1 : <i32, 10>
  %newq = moore.dyn_queue_extract %qr from %arg0 to %arg1 : <i32, 10>, i32 -> queue<i32, 10>

  // CHECK: [[DIFFB:%.+]] = sim.queue.resize [[QR]] : <i32, 10> -> <i32, 0>
  %diffbounds = moore.queue.resize %qr : <i32, 10> -> <i32, 0>

  // CHECK: [[EMPTY:%.+]] = sim.queue.empty : <i32, 10>
  // CHECK: [[Q:%.+]] = llhd.sig [[EMPTY]] : <!sim.queue<i32, 10>>
  %q2 = moore.variable : <!moore.queue<i32, 10>>

  // CHECK: [[QR2:%.+]] = llhd.prb [[Q]]
  %qr2 = moore.read %q2 : ref<!moore.queue<i32, 10>>

  // CHECK: [[CMPR:%.+]] = sim.queue.cmp eq [[QR]], [[QR2]] : <i32, 10>
  moore.queue.cmp eq %qr, %qr2 : <i32, 10>

  // CHECK: [[CMPR:%.+]] = sim.queue.cmp ne [[QR]], [[QR2]] : <i32, 10>
  moore.queue.cmp ne %qr, %qr2 : <i32, 10>

  // CHECK: [[UPARR:%.+]] = hw.aggregate_constant [0 : i32, 0 : i32, 0 : i32, 0 : i32] : !hw.array<4xi32>
  // CHECK: [[UPVAR:%.+]] = llhd.sig [[UPARR]] : <!hw.array<4xi32>>
  %uparray = moore.variable : <!moore.uarray<4 x i32>>
  // CHECK: [[UPR:%.+]] = llhd.prb [[UPVAR]]
  %upr = moore.read %uparray : ref<!moore.uarray<4 x i32>>

  // CHECK: [[LHSI:%.+]] = hw.bitcast [[UPR]] : (!hw.array<4xi32>) -> i128
  // CHECK: [[RHSI:%.+]] = hw.bitcast [[UPR]] : (!hw.array<4xi32>) -> i128
  // CHECK: comb.icmp eq [[LHSI]], [[RHSI]] : i128
  moore.uarray_cmp eq %upr, %upr : !moore.uarray<4 x i32> -> i1

  // CHECK: [[LHSI2:%.+]] = hw.bitcast [[UPR]] : (!hw.array<4xi32>) -> i128
  // CHECK: [[RHSI2:%.+]] = hw.bitcast [[UPR]] : (!hw.array<4xi32>) -> i128
  // CHECK: comb.icmp ne [[LHSI2]], [[RHSI2]] : i128
  moore.uarray_cmp ne %upr, %upr : !moore.uarray<4 x i32> -> i1

  // CHECK: [[QFROMUP:%.+]] = sim.queue.from_array [[UPR]] : !hw.array<4xi32> -> <i32, 0>
  %2 = moore.queue.from_unpacked_array %upr : !moore.uarray<4 x i32> -> <i32, 0>

  // CHECK: [[CONCAT:%.+]] = sim.queue.concat ([[QR]], [[DIFFB]]) : (!sim.queue<i32, 10>, !sim.queue<i32, 0>) <i32, 5>
  %concatres = moore.queue.concat (%qr, %diffbounds) : (!moore.queue<i32, 10>, !moore.queue<i32, 0>) <i32, 5>

  return
}

// CHECK-LABEL: func.func @AssocArrayOperations
func.func @AssocArrayOperations(%arg0: !moore.i32, %arg1: !moore.i8) {
  // CHECK: [[EMPTY:%.+]] = sim.assoc_array.empty : <i8, i32>
  // CHECK: [[AA:%.+]] = llhd.sig [[EMPTY]] : <!sim.assoc_array<i8, i32>>
  %aa = moore.variable : <!moore.assoc_array<i8, i32>>

  // CHECK: [[AAR:%.+]] = llhd.prb [[AA]]
  %aar = moore.read %aa : ref<!moore.assoc_array<i8, i32>>

  // CHECK: [[ZERO:%.+]] = hw.constant 0 : i8
  // CHECK: [[RAW:%.+]] = sim.assoc_array.get [[AAR]][%arg0] : <i8, i32>
  // CHECK: [[FOUND:%.+]] = sim.assoc_array.exists %arg0 in [[AAR]] : <i8, i32>
  // CHECK: [[C0:%.+]] = hw.constant 0 : i32
  // CHECK: [[EXISTSBIT:%.+]] = comb.icmp ne [[FOUND]], [[C0]] : i32
  // CHECK: [[EL:%.+]] = comb.mux [[EXISTSBIT]], [[RAW]], [[ZERO]] : i8
  %el = moore.assoc_array_extract %aar[%arg0] : <i8, i32>

  // CHECK: [[AAR2:%.+]] = llhd.prb [[AA]]
  // CHECK: [[NEWAA:%.+]] = sim.assoc_array.set [[AAR2]][%arg0] = %arg1 : <i8, i32>
  // CHECK: llhd.assign [[AA]], [[NEWAA]]
  moore.assoc_array.set %aa[%arg0] = %arg1 : <!moore.assoc_array<i8, i32>>

  // CHECK: [[AAR3:%.+]] = llhd.prb [[AA]]
  // CHECK: [[NEWAA2:%.+]] = sim.assoc_array.delete index %arg0 of [[AAR3]] : <i8, i32>
  // CHECK: llhd.assign [[AA]], [[NEWAA2]]
  moore.assoc_array.delete index %arg0 from %aa : <!moore.assoc_array<i8, i32>>

  // CHECK: [[NEWAA3:%.+]] = sim.assoc_array.empty : <i8, i32>
  // CHECK: llhd.assign [[AA]], [[NEWAA3]]
  moore.assoc_array.clear %aa : <!moore.assoc_array<i8, i32>>

  // CHECK: [[AAR4:%.+]] = llhd.prb [[AA]]
  // CHECK: sim.assoc_array.size [[AAR4]] : <i8, i32>
  moore.assoc_array.size %aa : <!moore.assoc_array<i8, i32>>

  // CHECK: [[AAR5:%.+]] = llhd.prb [[AA]]
  // CHECK: sim.assoc_array.exists %arg0 in [[AAR5]] : <i8, i32>
  moore.assoc_array.exists %arg0 in %aa : <!moore.assoc_array<i8, i32>>

  %idx = moore.variable : <i32>

  // CHECK: [[AAR6:%.+]] = llhd.prb [[AA]]
  // CHECK: sim.assoc_array.first [[AAR6]] : <i8, i32>
  moore.assoc_array.first to %idx from %aa : <!moore.assoc_array<i8, i32>>

  // CHECK: [[AAR7:%.+]] = llhd.prb [[AA]]
  // CHECK: sim.assoc_array.last [[AAR7]] : <i8, i32>
  moore.assoc_array.last to %idx from %aa : <!moore.assoc_array<i8, i32>>

  // CHECK: [[AAR8:%.+]] = llhd.prb [[AA]]
  // CHECK: [[CURIDX1:%.+]] = llhd.prb
  // CHECK: sim.assoc_array.next [[AAR8]][[[CURIDX1]]] : <i8, i32>
  moore.assoc_array.next to %idx from %aa : <!moore.assoc_array<i8, i32>>

  // CHECK: [[AAR9:%.+]] = llhd.prb [[AA]]
  // CHECK: [[CURIDX2:%.+]] = llhd.prb
  // CHECK: sim.assoc_array.prev [[AAR9]][[[CURIDX2]]] : <i8, i32>
  moore.assoc_array.prev to %idx from %aa : <!moore.assoc_array<i8, i32>>

  return
}

// CHECK-LABEL: llhd.global_signal @GlobalFoo
// CHECK-SAME: : i42 init {
moore.global_variable @GlobalFoo : !moore.i42 init {
  // CHECK: [[TMP:%.+]] = hw.constant 1337 : i42
  %0 = moore.constant 1337 : i42
  // CHECK: llhd.yield [[TMP]] : i42
  moore.yield %0 : i42
}

// CHECK-LABEL: @GlobalFooUse
moore.module @GlobalFooUse() {
  // CHECK: llhd.process
  moore.procedure initial {
    // CHECK: [[REF:%.+]] = llhd.get_global_signal @GlobalFoo : <i42>
    %0 = moore.get_global_variable @GlobalFoo : <i42>
    // CHECK: [[TMP:%.+]] = llhd.prb [[REF]]
    %1 = moore.read %0 : ref<i42>
    // CHECK: llhd.assign [[REF]], [[TMP]]
    moore.blocking_assign %0, %1 : i42
    moore.return
  }
}

// CHECK-LABEL: @Nets
moore.module @Nets(out o1 : !moore.l1, out o2 : !moore.l2, out o3 : !moore.l1, out o4 : !moore.l2, out o5 : !moore.l1, out o6 : !moore.l2, out o7 : !moore.l1, out o8 : !moore.l2, out o9 : !moore.l1, out o10 : !moore.l2, out o11 : !moore.l1, out o12 : !moore.l2, out o13 : !moore.l1, out o14 : !moore.l2, out o15 : !moore.l1, out o16 : !moore.l2, out o17 : !moore.l1, out o18 : !moore.l2, out o19 : !moore.l1, out o20 : !moore.l2, out o21 : !moore.l1, out o22 : !moore.l2, out o23 : !moore.l1, out o24 : !moore.l2) {
  // CHECK: [[N1:%.*]] = llhd.sig %false : <i1>
  %n1 = moore.net wire : <l1>
  // CHECK: [[C0:%.*]] = hw.constant 0 : i2
  // CHECK-NEXT: [[N2:%.*]] = llhd.sig [[C0]] : <i2>
  %n2 = moore.net wire : <l2>
  // CHECK: [[N3:%.*]] = llhd.sig %false{{.*}} : <i1>
  %n3 = moore.net tri : <l1>
  // CHECK: [[C0_1:%.*]] = hw.constant 0 : i2
  // CHECK-NEXT: [[N4:%.*]] = llhd.sig [[C0_1]] : <i2>
  %n4 = moore.net tri : <l2>
  // CHECK: [[N5:%.*]] = llhd.sig %false{{.*}} : <i1>
  %n5 = moore.net uwire : <l1>
  // CHECK: [[C0_2:%.*]] = hw.constant 0 : i2
  // CHECK-NEXT: [[N6:%.*]] = llhd.sig [[C0_2]] : <i2>
  %n6 = moore.net uwire : <l2>
  // CHECK: [[N7:%.*]] = llhd.sig %false{{.*}} : <i1>
  %n7 = moore.net supply0 : <l1>
  // CHECK: [[C0_3:%.*]] = hw.constant 0 : i2
  // CHECK-NEXT: [[N8:%.*]] = llhd.sig [[C0_3]] : <i2>
  %n8 = moore.net supply0 : <l2>
  // CHECK: [[N9:%.*]] = llhd.sig %true : <i1>
  %n9 = moore.net supply1 : <l1>
  // CHECK: [[C1:%.*]] = hw.constant -1 : i2
  // CHECK-NEXT: [[N10:%.*]] = llhd.sig [[C1]] : <i2>
  %n10 = moore.net supply1 : <l2>
  // CHECK: [[N11:%.*]] = llhd.sig %false{{.*}} : <i1>
  %n11 = moore.net tri0 : <l1>
  // CHECK: [[C0_4:%.*]] = hw.constant 0 : i2
  // CHECK-NEXT: [[N12:%.*]] = llhd.sig [[C0_4]] : <i2>
  %n12 = moore.net tri0 : <l2>
  // CHECK: [[N13:%.*]] = llhd.sig %true{{.*}} : <i1>
  %n13 = moore.net tri1 : <l1>
  // CHECK: [[C1_1:%.*]] = hw.constant -1 : i2
  // CHECK-NEXT: [[N14:%.*]] = llhd.sig [[C1_1]] : <i2>
  %n14 = moore.net tri1 : <l2>
  // CHECK: [[N15:%.*]] = llhd.sig %false{{.*}} : <i1>
  %n15 = moore.net wand : <l1>
  // CHECK: [[C0_5:%.*]] = hw.constant 0 : i2
  // CHECK-NEXT: [[N16:%.*]] = llhd.sig [[C0_5]] : <i2>
  %n16 = moore.net wand : <l2>
  // CHECK: [[N17:%.*]] = llhd.sig %false{{.*}} : <i1>
  %n17 = moore.net triand : <l1>
  // CHECK: [[C0_6:%.*]] = hw.constant 0 : i2
  // CHECK-NEXT: [[N18:%.*]] = llhd.sig [[C0_6]] : <i2>
  %n18 = moore.net triand : <l2>
  // CHECK: [[N19:%.*]] = llhd.sig %false{{.*}} : <i1>
  %n19 = moore.net wor : <l1>
  // CHECK: [[C0_7:%.*]] = hw.constant 0 : i2
  // CHECK-NEXT: [[N20:%.*]] = llhd.sig [[C0_7]] : <i2>
  %n20 = moore.net wor : <l2>
  // CHECK: [[N21:%.*]] = llhd.sig %false{{.*}} : <i1>
  %n21 = moore.net trior : <l1>
  // CHECK: [[C0_8:%.*]] = hw.constant 0 : i2
  // CHECK-NEXT: [[N22:%.*]] = llhd.sig [[C0_8]] : <i2>
  %n22 = moore.net trior : <l2>
  // CHECK: [[N23:%.*]] = llhd.sig %false{{.*}} : <i1>
  %n23 = moore.net trireg : <l1>
  // CHECK: [[C0_9:%.*]] = hw.constant 0 : i2
  // CHECK-NEXT: [[N24:%.*]] = llhd.sig [[C0_9]] : <i2>
  %n24 = moore.net trireg : <l2>

  // CHECK: llhd.prb [[N1]] : i1
  %0 = moore.read %n1 : ref<l1>
  // CHECK: llhd.prb [[N2]] : i2
  %1 = moore.read %n2 : ref<l2>
  // CHECK: llhd.prb [[N3]] : i1
  %2 = moore.read %n3 : ref<l1>
  // CHECK: llhd.prb [[N4]] : i2
  %3 = moore.read %n4 : ref<l2>
  // CHECK: llhd.prb [[N5]] : i1
  %4 = moore.read %n5 : ref<l1>
  // CHECK: llhd.prb [[N6]] : i2
  %5 = moore.read %n6 : ref<l2>
  // CHECK: llhd.prb [[N7]] : i1
  %6 = moore.read %n7 : ref<l1>
  // CHECK: llhd.prb [[N8]] : i2
  %7 = moore.read %n8 : ref<l2>
  // CHECK: llhd.prb [[N9]] : i1
  %8 = moore.read %n9 : ref<l1>
  // CHECK: llhd.prb [[N10]] : i2
  %9 = moore.read %n10 : ref<l2>
  // CHECK: llhd.prb [[N11]] : i1
  %10 = moore.read %n11 : ref<l1>
  // CHECK: llhd.prb [[N12]] : i2
  %11 = moore.read %n12 : ref<l2>
  // CHECK: llhd.prb [[N13]] : i1
  %12 = moore.read %n13 : ref<l1>
  // CHECK: llhd.prb [[N14]] : i2
  %13 = moore.read %n14 : ref<l2>
  // CHECK: llhd.prb [[N15]] : i1
  %14 = moore.read %n15 : ref<l1>
  // CHECK: llhd.prb [[N16]] : i2
  %15 = moore.read %n16 : ref<l2>
  // CHECK: llhd.prb [[N17]] : i1
  %16 = moore.read %n17 : ref<l1>
  // CHECK: llhd.prb [[N18]] : i2
  %17 = moore.read %n18 : ref<l2>
  // CHECK: llhd.prb [[N19]] : i1
  %18 = moore.read %n19 : ref<l1>
  // CHECK: llhd.prb [[N20]] : i2
  %19 = moore.read %n20 : ref<l2>
  // CHECK: llhd.prb [[N21]] : i1
  %20 = moore.read %n21 : ref<l1>
  // CHECK: llhd.prb [[N22]] : i2
  %21 = moore.read %n22 : ref<l2>
  // CHECK: llhd.prb [[N23]] : i1
  %22 = moore.read %n23 : ref<l1>
  // CHECK: llhd.prb [[N24]] : i2
  %23 = moore.read %n24 : ref<l2>

  moore.output %0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23 : !moore.l1, !moore.l2, !moore.l1, !moore.l2, !moore.l1, !moore.l2, !moore.l1, !moore.l2, !moore.l1, !moore.l2, !moore.l1, !moore.l2, !moore.l1, !moore.l2, !moore.l1, !moore.l2, !moore.l1, !moore.l2, !moore.l1, !moore.l2, !moore.l1, !moore.l2, !moore.l1, !moore.l2
}

// CHECK-LABEL: func.func @QueuePopBack
func.func @QueuePopBack() -> !moore.i16 {
  %q = moore.variable : <queue<i16, 0>>
  // CHECK: [[QUEUE:%.+]], [[POPPED:%.+]] = sim.queue.pop_back from
  // CHECK: llhd.assign %q, [[QUEUE]]
  %v = moore.pop_back from %q : <queue<i16, 0>>
  // CHECK: return [[POPPED]] : i16
  return %v : !moore.i16
}

// CHECK-LABEL: func.func @QueuePopFront
func.func @QueuePopFront() -> !moore.i16 {
  %q = moore.variable : <queue<i16, 0>>
  // CHECK: [[QUEUE:%.+]], [[POPPED:%.+]] = sim.queue.pop_front from
  // CHECK: llhd.assign %q, [[QUEUE]]
  %v = moore.pop_front from %q : <queue<i16, 0>>
  // CHECK: return [[POPPED]] : i16
  return %v : !moore.i16
}

// CHECK-LABEL: llhd.coroutine private @myTask
// CHECK-SAME: (%arg0: !llhd.ref<i1>)
moore.coroutine private @myTask(%arg0: !moore.ref<l1>) {
  // CHECK: llhd.return
  moore.return
}

// CHECK-LABEL: hw.module @CoroutineLowering
moore.module @CoroutineLowering() {
  %clk = moore.variable : <l1>
  moore.procedure initial {
    // CHECK: llhd.call_coroutine @myTask(%clk) : (!llhd.ref<i1>) -> ()
    moore.call_coroutine @myTask(%clk) : (!moore.ref<l1>) -> ()
    moore.return
  }
  moore.output
}

// CHECK-LABEL: func.func @FOpenNoMode
func.func @FOpenNoMode(%arg0: !moore.string) {
  // CHECK: [[FD:%.+]] = sim.sv.fopen %arg0
  %fd = moore.builtin.fopen %arg0
  return
}

// CHECK-LABEL: func.func @FOpenWithMode
func.func @FOpenWithMode(%arg0: !moore.string) {
  // CHECK: [[FD:%.+]] = sim.sv.fopen %arg0 mode = w
  %fd = moore.builtin.fopen %arg0 mode = w
  return
}

// CHECK-LABEL: func.func @FClose
func.func @FClose(%arg0: !moore.i32) {
  // CHECK: sim.sv.fclose %arg0
  moore.builtin.fclose %arg0
  return
}

// CHECK-LABEL: func.func @FDisplay
func.func @FDisplay(%arg0: !moore.i32) {
  // CHECK: [[MSG:%.+]] = sim.fmt.literal "hello"
  %msg = moore.fmt.literal "hello"
  // CHECK: [[STREAM:%.+]] = sim.sv.channel_to_output_stream %arg0
  // CHECK: sim.proc.print [[MSG]] to [[STREAM]]
  moore.builtin.fdisplay %arg0, %msg
  return
}

// CHECK-LABEL: func.func @PlusArgs
func.func @PlusArgs() {
  // CHECK: sim.plusargs.test "FOO"
  %0 = moore.builtin.plusargs_test "FOO" : i1
  // CHECK: %{{.+}}, %{{.+}} = sim.plusargs.value "BAR=%d" : i32
  %found, %result = moore.builtin.plusargs_value "BAR=%d" : i1, i32
  return
}

// CHECK-LABEL: hw.module @MooreTypedArithSelect
moore.module @MooreTypedArithSelect(in %s: i1, in %a: !moore.i8, in %b: !moore.i8, out o: !moore.i8) {
  // CHECK-NOT: !moore.i8
  %sel = arith.select %s, %a, %b : !moore.i8
  moore.output %sel : !moore.i8
}

// CHECK-LABEL: func.func @FFlushNoArg
func.func @FFlushNoArg() {
  // CHECK: sim.sv.fflush_all
  moore.builtin.fflush
  return
}

// CHECK-LABEL: func.func @FFlushWithArg
func.func @FFlushWithArg(%arg0: !moore.i32) {
  // CHECK: [[STREAM:%.+]] = sim.sv.channel_to_output_stream %arg0
  // CHECK-NEXT: sim.flush [[STREAM]]
  moore.builtin.fflush %arg0
  return
}

// CHECK-LABEL: hw.module @ReadMem
moore.module @ReadMem() {
  %mem = moore.variable : <uarray<256 x l8>>
  %mem3 = moore.variable : <uarray<3 x uarray<5 x uarray<4 x l32>>>>
  %qmem = moore.variable : <queue<l8, 0>>
  %emem = moore.variable : <uarray<8 x l2>>
  moore.procedure initial {
    %0 = moore.constant_string "mem.data" : i64
    %1 = moore.int_to_string %0 : i64
    %start = moore.constant 16 : i32
    %finish = moore.constant 128 : i32
    // CHECK: [[M1:%.+]] = llhd.prb %mem
    // CHECK: [[L1:%.+]] = sim.sv.readmem %{{.+}}, [[M1]] {dimDescending = array<i1: false>, dimLows = array<i64: 1>} : !hw.array<256xi8>
    // CHECK: llhd.assign %mem, [[L1]]
    moore.builtin.readmem hex %1, %mem {dimDescending = array<i1: false>, dimLows = array<i64: 1>} : !moore.ref<uarray<256 x l8>>
    // CHECK: [[M2:%.+]] = llhd.prb %mem
    // CHECK: [[L2:%.+]] = sim.sv.readmem %{{.+}}, [[M2]] start = %{{.+}} {dimDescending = array<i1: false>, dimLows = array<i64: 1>, isBinary = true} : !hw.array<256xi8>
    // CHECK: llhd.assign %mem, [[L2]]
    moore.builtin.readmem bin %1, %mem start = %start {dimDescending = array<i1: false>, dimLows = array<i64: 1>} : !moore.ref<uarray<256 x l8>>
    // CHECK: [[M3:%.+]] = llhd.prb %mem
    // CHECK: [[L3:%.+]] = sim.sv.readmem %{{.+}}, [[M3]] start = %{{.+}} finish = %{{.+}} {dimDescending = array<i1: false>, dimLows = array<i64: 1>} : !hw.array<256xi8>
    // CHECK: llhd.assign %mem, [[L3]]
    moore.builtin.readmem hex %1, %mem start = %start finish = %finish {dimDescending = array<i1: false>, dimLows = array<i64: 1>} : !moore.ref<uarray<256 x l8>>
    // CHECK: [[M4:%.+]] = llhd.prb %mem
    // CHECK: [[L4:%.+]] = sim.sv.readmem %{{.+}}, [[M4]] slice[%{{.+}}, %{{.+}}] {dimDescending = array<i1: false>, dimLows = array<i64: 1>} : !hw.array<256xi8>
    // CHECK: llhd.assign %mem, [[L4]]
    moore.builtin.readmem hex %1, %mem slice[%start, %finish] {dimDescending = array<i1: false>, dimLows = array<i64: 1>} : !moore.ref<uarray<256 x l8>>
    // CHECK: [[M5:%.+]] = llhd.prb %mem3
    // CHECK: [[L5:%.+]] = sim.sv.readmem %{{.+}}, [[M5]] {dimDescending = array<i1: false, false, false>, dimLows = array<i64: 0, 0, 5>} : !hw.array<3xarray<5xarray<4xi32>>>
    // CHECK: llhd.assign %mem3, [[L5]]
    moore.builtin.readmem hex %1, %mem3 {dimDescending = array<i1: false, false, false>, dimLows = array<i64: 0, 0, 5>} : !moore.ref<uarray<3 x uarray<5 x uarray<4 x l32>>>>
    // CHECK: [[M6:%.+]] = llhd.prb %qmem
    // CHECK: [[L6:%.+]] = sim.sv.readmem %{{.+}}, [[M6]] {dimDescending = array<i1: false>, dimLows = array<i64: 0>} : !sim.queue<i8, 0>
    // CHECK: llhd.assign %qmem, [[L6]]
    moore.builtin.readmem hex %1, %qmem {dimDescending = array<i1: false>, dimLows = array<i64: 0>} : !moore.ref<queue<l8, 0>>
    // CHECK: [[M7:%.+]] = llhd.prb %emem
    // CHECK: [[L7:%.+]] = sim.sv.readmem %{{.+}}, [[M7]] {dimDescending = array<i1: false>, dimLows = array<i64: 0>, enumValues = array<i64: 0, 1, 2>} : !hw.array<8xi2>
    // CHECK: llhd.assign %emem, [[L7]]
    moore.builtin.readmem hex %1, %emem {dimDescending = array<i1: false>, dimLows = array<i64: 0>, enumValues = array<i64: 0, 1, 2>} : !moore.ref<uarray<8 x l2>>
    moore.return
  }
  moore.output
}

// CHECK-LABEL: hw.module @StringArrayVariable
moore.module @StringArrayVariable() {
  // CHECK-NEXT: [[ZERO:%.+]] = sim.string.literal ""
  // CHECK-NEXT: [[INIT:%.+]] = hw.array_create [[ZERO]], [[ZERO]] : !sim.dstring
  // CHECK-NEXT: [[SIG:%.+]] = llhd.sig [[INIT]] : <!hw.array<2x!sim.dstring>>
  %names = moore.variable : <uarray<2 x string>>

  // CHECK-NEXT: llhd.process
  moore.procedure initial {
    // CHECK-NEXT: [[LIT:%.+]] = hw.constant {{.*}} : i32
    %0 = moore.constant_string "zero" : i32
    // CHECK-NEXT: [[STR:%.+]] = sim.string.int_to_string [[LIT]] : i32
    %1 = moore.int_to_string %0 : i32
    // CHECK-NEXT: [[IDX:%.+]] = hw.constant false
    // CHECK-NEXT: [[ELEM:%.+]] = llhd.sig.array_get [[SIG]]{{\[}}[[IDX]]{{\]}} : <!hw.array<2x!sim.dstring>>
    %ref = moore.extract_ref %names from 0 : !moore.ref<!moore.uarray<2 x string>> -> !moore.ref<!moore.string>
    // CHECK-NEXT: llhd.assign [[ELEM]], [[STR]] : !sim.dstring
    moore.blocking_assign %ref, %1 : string

    // CHECK-NEXT: [[READ:%.+]] = llhd.prb [[ELEM]] : !sim.dstring
    %2 = moore.read %ref : ref<string>
    // CHECK-NEXT: [[FMT:%.+]] = sim.fmt.string [[READ]] : !sim.dstring
    %3 = moore.fmt.string %2
    // CHECK-NEXT: sim.proc.print [[FMT]]
    moore.builtin.display %3
    // CHECK-NEXT: llhd.halt
    moore.return
  }
}

// CHECK-LABEL: func.func @UArrayCmpElementFallback
func.func @UArrayCmpElementFallback(
  %s1: !moore.uarray<2 x string>, %s2: !moore.uarray<2 x string>,
  %q1: !moore.uarray<2 x queue<i32, 0>>, %q2: !moore.uarray<2 x queue<i32, 0>>,
  %a1: !moore.uarray<2 x assoc_array<i32, string>>,
  %a2: !moore.uarray<2 x assoc_array<i32, string>>,
  %r1: !moore.uarray<2 x f64>, %r2: !moore.uarray<2 x f64>) {

  // CHECK: arith.cmpf oeq, %{{.+}}, %{{.+}} : f64
  // CHECK: arith.cmpf oeq, %{{.+}}, %{{.+}} : f64
  // CHECK: comb.and bin %{{.+}}, %{{.+}} : i1
  %0 = moore.uarray_cmp eq %r1, %r2 : !moore.uarray<2 x f64> -> i1

  // CHECK: [[SL0:%.+]] = hw.array_get %{{.+}}[%{{.+}}] : !hw.array<2x!sim.dstring>
  // CHECK: [[SR0:%.+]] = hw.array_get %{{.+}}[%{{.+}}] : !hw.array<2x!sim.dstring>
  // CHECK: [[SEQ0:%.+]] = sim.string.cmp eq [[SL0]], [[SR0]] : !sim.dstring
  // CHECK: [[SL1:%.+]] = hw.array_get %{{.+}}[%{{.+}}] : !hw.array<2x!sim.dstring>
  // CHECK: [[SR1:%.+]] = hw.array_get %{{.+}}[%{{.+}}] : !hw.array<2x!sim.dstring>
  // CHECK: [[SEQ1:%.+]] = sim.string.cmp eq [[SL1]], [[SR1]] : !sim.dstring
  // CHECK: comb.and bin [[SEQ0]], [[SEQ1]] : i1
  %1 = moore.uarray_cmp eq %s1, %s2 : !moore.uarray<2 x string> -> i1

  // CHECK: sim.string.cmp ne %{{.+}}, %{{.+}} : !sim.dstring
  // CHECK: sim.string.cmp ne %{{.+}}, %{{.+}} : !sim.dstring
  // CHECK: comb.or bin %{{.+}}, %{{.+}} : i1
  %2 = moore.uarray_cmp ne %s1, %s2 : !moore.uarray<2 x string> -> i1

  // CHECK: sim.queue.cmp eq %{{.+}}, %{{.+}} : <i32, 0>
  // CHECK: sim.queue.cmp eq %{{.+}}, %{{.+}} : <i32, 0>
  // CHECK: comb.and bin %{{.+}}, %{{.+}} : i1
  %3 = moore.uarray_cmp eq %q1, %q2 : !moore.uarray<2 x queue<i32, 0>> -> i1

  // CHECK: sim.assoc_array.cmp eq %{{.+}}, %{{.+}}
  // CHECK: sim.assoc_array.cmp eq %{{.+}}, %{{.+}}
  // CHECK: comb.and bin %{{.+}}, %{{.+}} : i1
  %4 = moore.uarray_cmp eq %a1, %a2 : !moore.uarray<2 x assoc_array<i32, string>> -> i1

  func.return
}

// CHECK-LABEL: hw.module @ModuleWithAttrs() attributes {sv.attributes = [#sv.attribute<"flag_attr">, #sv.attribute<"str_attr" = "\22hello\22">, #sv.attribute<"int_attr" = "42">]}
moore.module @ModuleWithAttrs() attributes {sv.attributes = [#sv.attribute<"flag_attr">, #sv.attribute<"str_attr" = "\22hello\22">, #sv.attribute<"int_attr" = "42">]} {
  moore.output
}

// CHECK-LABEL: hw.module @InstanceWithAttrs()
// CHECK-NEXT:    hw.instance "u0" @ModuleWithAttrs() -> () {sv.attributes = [#sv.attribute<"keep_hierarchy">, #sv.attribute<"mark" = "\22val\22">]}
// CHECK-NEXT:    hw.output
moore.module @InstanceWithAttrs() {
  moore.instance "u0" @ModuleWithAttrs() -> () {sv.attributes = [#sv.attribute<"keep_hierarchy">, #sv.attribute<"mark" = "\22val\22">]}
  moore.output
}

// Exercise `InstanceOpConversion` and `HWInstanceOpConversion` with non-core
// `moore` port types so `sv.attributes` propagation through both patterns is
// verified.
// CHECK-LABEL: hw.module private @TypedChild(in %in : i1, out out : i1)
moore.module private @TypedChild(in %in : !moore.l1, out out : !moore.l1) {
  moore.output %in : !moore.l1
}

// CHECK-LABEL: hw.module @TypedInstanceWithAttrs(in %a : i1, out y : i1)
// CHECK-NEXT:    %u0.out = hw.instance "u0" @TypedChild(in: %a: i1) -> (out: i1) {sv.attributes = [#sv.attribute<"keep_hierarchy">]}
// CHECK-NEXT:    hw.output %u0.out : i1
moore.module @TypedInstanceWithAttrs(in %a : !moore.l1, out y : !moore.l1) {
  %y = moore.instance "u0" @TypedChild(in: %a: !moore.l1) -> (out: !moore.l1) {sv.attributes = [#sv.attribute<"keep_hierarchy">]}
  moore.output %y : !moore.l1
}

// CHECK-LABEL: hw.module.extern @PublicExtern(in %d : i8, out q : i8)
moore.module.extern @PublicExtern(in %d : !moore.l8, out q : !moore.l8)

// CHECK-LABEL: hw.module.extern private @ParamExtern<W: si32, MASK: ui8, MODE: none, T: none>(in %addr : i4, out rdata : i8) attributes {sv.attributes = [#sv.attribute<"blackbox">], verilogName = "orig_sram"}
moore.module.extern private @ParamExtern<W: si32 = 16, MASK: ui8 = 255, MODE: none = "fast", T: none = #hw.param.verbatim<"logic[7:0]">>(in %addr : !moore.l4, out rdata : !moore.l8) attributes {sv.attributes = [#sv.attribute<"blackbox">], verilogName = "orig_sram"}

// CHECK-LABEL: hw.module @ExternInstantiation(in %a : i4, in %d : i8, out y0 : i8, out y1 : i8)
moore.module @ExternInstantiation(in %a : !moore.l4, in %d : !moore.l8, out y0 : !moore.l8, out y1 : !moore.l8) {
  // CHECK: %[[U0_Q:.*]] = hw.instance "u0" @PublicExtern(d: %d: i8) -> (q: i8)
  %0 = moore.instance "u0" @PublicExtern(d: %d: !moore.l8) -> (q: !moore.l8)
  // CHECK: %[[U1_RDATA:.*]] = hw.instance "u1" @ParamExtern<W: si32 = 16, MASK: ui8 = 255, MODE: none = "fast", T: none = #hw.param.verbatim<"logic[7:0]">>(addr: %a: i4) -> (rdata: i8) {sv.attributes = [#sv.attribute<"keep_hierarchy">]}
  %1 = moore.instance "u1" @ParamExtern(addr: %a: !moore.l4) -> (rdata: !moore.l8) {sv.attributes = [#sv.attribute<"keep_hierarchy">]}
  // CHECK: hw.instance "u2" @ForwardParamExtern<DEPTH: si32 = 8>() -> ()
  moore.instance "u2" @ForwardParamExtern() -> ()
  moore.output %0, %1 : !moore.l8, !moore.l8
}

// CHECK-LABEL: hw.module.extern private @ForwardParamExtern<DEPTH: si32>()
moore.module.extern private @ForwardParamExtern<DEPTH: si32 = 8>()
