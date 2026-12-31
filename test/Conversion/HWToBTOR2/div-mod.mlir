// RUN: circt-opt %s --convert-hw-to-btor2 -o %t | FileCheck %s

// CHECK: [[S8:[0-9]+]] sort bitvec 8
// CHECK: [[A:[0-9]+]] input [[S8]] a
// CHECK: [[B:[0-9]+]] input [[S8]] b
// CHECK: [[S1:[0-9]+]] sort bitvec 1
// CHECK: [[ZERO:[0-9]+]] zero [[S8]]
// CHECK: [[Z0:[0-9]+]] eq [[S1]] [[B]] [[ZERO]]
// CHECK: [[U0:[0-9]+]] input [[S8]] div_zero_undef
// CHECK: [[DIVS:[0-9]+]] sdiv [[S8]] [[A]] [[B]]
// CHECK: [[R0:[0-9]+]] ite [[S8]] [[Z0]] [[U0]] [[DIVS]]
// CHECK: [[Z1:[0-9]+]] eq [[S1]] [[B]] [[ZERO]]
// CHECK: [[U1:[0-9]+]] input [[S8]] div_zero_undef_0
// CHECK: [[DIVU:[0-9]+]] udiv [[S8]] [[A]] [[B]]
// CHECK: [[R1:[0-9]+]] ite [[S8]] [[Z1]] [[U1]] [[DIVU]]
// CHECK: [[Z2:[0-9]+]] eq [[S1]] [[B]] [[ZERO]]
// CHECK: [[U2:[0-9]+]] input [[S8]] div_zero_undef_1
// CHECK: [[MODS:[0-9]+]] srem [[S8]] [[A]] [[B]]
// CHECK: [[R2:[0-9]+]] ite [[S8]] [[Z2]] [[U2]] [[MODS]]
// CHECK: [[Z3:[0-9]+]] eq [[S1]] [[B]] [[ZERO]]
// CHECK: [[U3:[0-9]+]] input [[S8]] div_zero_undef_2
// CHECK: [[MODU:[0-9]+]] urem [[S8]] [[A]] [[B]]
// CHECK: [[R3:[0-9]+]] ite [[S8]] [[Z3]] [[U3]] [[MODU]]
module {
  hw.module @div_mod(in %a : i8, in %b : i8,
                     out ds : i8, out du : i8, out ms : i8, out mu : i8) {
    %0 = comb.divs %a, %b : i8
    %1 = comb.divu %a, %b : i8
    %2 = comb.mods %a, %b : i8
    %3 = comb.modu %a, %b : i8
    hw.output %0, %1, %2, %3 : i8, i8, i8, i8
  }
}
