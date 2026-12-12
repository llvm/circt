// REQUIRES: z3

// RUN: circt-opt %s --hw-aggregate-to-comb --convert-comb-to-synth -o %t.mlir
// RUN: circt-lec.sh %t.mlir %s -c1=bit_logical -c2=bit_logical
hw.module @bit_logical(in %arg0: i4, in %arg1: i4, in %arg2: i4, in %arg3: i4,
                in %cond: i1, out out0: i4, out out1: i4, out out2: i4, out out3: i4) {
  %0 = comb.or %arg0, %arg1, %arg2, %arg3 : i4
  %1 = comb.and %arg0, %arg1, %arg2, %arg3 : i4
  %2 = comb.xor %arg0, %arg1, %arg2, %arg3 : i4
  %3 = comb.mux %cond, %arg0, %arg1 : i4

  hw.output %0, %1, %2, %3 : i4, i4, i4, i4
}

// RUN: circt-lec.sh %t.mlir %s -c1=parity -c2=parity
hw.module @parity(in %arg0: i4, out out: i1) {
  %0 = comb.parity %arg0 : i4
  hw.output %0 : i1
}

// RUN: circt-lec.sh %t.mlir %s -c1=sub -c2=sub
hw.module @sub(in %lhs: i4, in %rhs: i4, out out: i4) {
  %0 = comb.sub %lhs, %rhs : i4
  hw.output %0 : i4
}


// RUN: circt-lec.sh %t.mlir %s -c1=shift5 -c2=shift5
hw.module @shift5(in %lhs: i5, in %rhs: i5, out out_shl: i5, out out_shr: i5, out out_shrs: i5) {
  %0 = comb.shl %lhs, %rhs : i5
  %1 = comb.shru %lhs, %rhs : i5
  %2 = comb.shrs %lhs, %rhs : i5
  hw.output %0, %1, %2 : i5, i5, i5
}

// RUN: circt-lec.sh %t.mlir %s -c1=shift_narrow -c2=shift_narrow
hw.module @shift_narrow(in %l1: i1, in %r1: i1, in %l2: i2, in %r2: i2, in %l3: i3, in %r3: i3,
                        out o1_shl: i1, out o1_shru: i1, out o1_shrs: i1,
                        out o2_shl: i2, out o2_shru: i2, out o2_shrs: i2,
                        out o3_shl: i3, out o3_shru: i3, out o3_shrs: i3) {
  %s1_l = comb.shl %l1, %r1 : i1
  %s1_u = comb.shru %l1, %r1 : i1
  %s1_s = comb.shrs %l1, %r1 : i1
  %s2_l = comb.shl %l2, %r2 : i2
  %s2_u = comb.shru %l2, %r2 : i2
  %s2_s = comb.shrs %l2, %r2 : i2
  %s3_l = comb.shl %l3, %r3 : i3
  %s3_u = comb.shru %l3, %r3 : i3
  %s3_s = comb.shrs %l3, %r3 : i3
  hw.output %s1_l, %s1_u, %s1_s, %s2_l, %s2_u, %s2_s, %s3_l, %s3_u, %s3_s : i1, i1, i1, i2, i2, i2, i3, i3, i3
}

// RUN: circt-lec.sh %t.mlir %s -c1=shift_widths -c2=shift_widths
hw.module @shift_widths(in %l6: i6, in %r6: i6, in %l8: i8, in %r8: i8,
                        out o6_shl: i6, out o6_shru: i6, out o6_shrs: i6,
                        out o8_shl: i8, out o8_shru: i8, out o8_shrs: i8) {
  %s6_l = comb.shl %l6, %r6 : i6
  %s6_u = comb.shru %l6, %r6 : i6
  %s6_s = comb.shrs %l6, %r6 : i6
  %s8_l = comb.shl %l8, %r8 : i8
  %s8_u = comb.shru %l8, %r8 : i8
  %s8_s = comb.shrs %l8, %r8 : i8
  hw.output %s6_l, %s6_u, %s6_s, %s8_l, %s8_u, %s8_s : i6, i6, i6, i8, i8, i8
}

// RUN: circt-lec.sh %t.mlir %s -c1=shift_const -c2=shift_const
hw.module @shift_const(in %l8: i8, in %l65: i65,
                       out o0: i8, out o1: i8, out o2: i8, out o3: i8, out o4: i8,
                       out o5: i65, out o6: i65, out o7: i65) {
  %c0 = hw.constant 0 : i8
  %c7 = hw.constant 7 : i8
  %c8 = hw.constant 8 : i8
  %c255 = hw.constant 255 : i8
  %c64_65 = hw.constant 64 : i65
  %c65_65 = hw.constant 65 : i65
  %c_big = hw.constant 18446744073709551616 : i65
  %0 = comb.shl %l8, %c0 : i8
  %1 = comb.shl %l8, %c7 : i8
  %2 = comb.shl %l8, %c8 : i8
  %3 = comb.shru %l8, %c7 : i8
  %4 = comb.shrs %l8, %c255 : i8
  %5 = comb.shl %l65, %c64_65 : i65
  %6 = comb.shrs %l65, %c65_65 : i65
  %7 = comb.shru %l65, %c_big : i65
  hw.output %0, %1, %2, %3, %4, %5, %6, %7 : i8, i8, i8, i8, i8, i65, i65, i65
}

// RUN: circt-lec.sh %t.mlir %s -c1=shift_concat_peel -c2=shift_concat_peel
hw.module @shift_concat_peel(in %l7: i7, in %l8: i8, in %l16: i16,
                             in %amt2: i2, in %amt3: i3, in %b: i1,
                             out o0: i8, out o1: i7, out o2: i8, out o3: i16, out o4: i16, out o5: i8) {
  %c0_5 = hw.constant 0 : i5
  %c0_4 = hw.constant 0 : i4
  %c0_1 = hw.constant 0 : i1
  %c1_5 = hw.constant 1 : i5
  %c0_11 = hw.constant 0 : i11
  %c1_1 = hw.constant 1 : i1
  %c0_12 = hw.constant 0 : i12
  %r_zext = comb.concat %c0_5, %amt3 : i5, i3
  %r_lsb = comb.concat %c0_4, %amt2, %c0_1 : i4, i2, i1
  %r_oob_msb = comb.concat %c1_5, %amt3 : i5, i3
  %r_in_msb = comb.concat %c0_12, %c1_1, %amt3 : i12, i1, i3
  %r_mid = comb.concat %c0_11, %c1_1, %c1_1, %amt2, %c0_1 : i11, i1, i1, i2, i1
  %rep = comb.replicate %b : (i1) -> i3
  %r_rep = comb.concat %c0_5, %rep : i5, i3
  %0 = comb.shrs %l8, %r_zext : i8
  %1 = comb.shrs %l7, %r_lsb : i7
  %2 = comb.shrs %l8, %r_oob_msb : i8
  %3 = comb.shl %l16, %r_in_msb : i16
  %4 = comb.shrs %l16, %r_mid : i16
  %5 = comb.shrs %l8, %r_rep : i8
  hw.output %0, %1, %2, %3, %4, %5 : i8, i7, i8, i16, i16, i8
}

// RUN: circt-lec.sh %t.mlir %s -c1=shift_wide -c2=shift_wide
hw.module @shift_wide(in %l65: i65, in %l66: i66, in %l128: i128,
                      in %amt2: i2, in %amt4: i4, in %amt63: i63, in %amt64: i64,
                      out o0: i65, out o1: i66, out o2: i128, out o3: i128, out o4: i128) {
  %c1_1 = hw.constant 1 : i1
  %c2_3 = hw.constant 2 : i3
  %c0_1 = hw.constant 0 : i1
  %c0_62 = hw.constant 0 : i62
  %c0_63 = hw.constant 0 : i63
  %c0_64 = hw.constant 0 : i64
  %r65_oob = comb.concat %c1_1, %amt64 : i1, i64
  %r66_oob = comb.concat %c2_3, %amt63 : i3, i63
  %r128_peel62 = comb.concat %c0_62, %amt4, %c0_62 : i62, i4, i62
  %r128_peel63 = comb.concat %c0_63, %amt2, %c0_63 : i63, i2, i63
  %r128_wide64 = comb.concat %c0_63, %amt64, %c0_1 : i63, i64, i1
  %0 = comb.shl %l65, %r65_oob : i65
  %1 = comb.shru %l66, %r66_oob : i66
  %2 = comb.shl %l128, %r128_peel62 : i128
  %3 = comb.shrs %l128, %r128_peel63 : i128
  %4 = comb.shl %l128, %r128_wide64 : i128
  hw.output %0, %1, %2, %3, %4 : i65, i66, i128, i128, i128
}
