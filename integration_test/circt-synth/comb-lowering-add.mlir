// REQUIRES: z3

// RUN: circt-opt %s --convert-comb-to-synth -o %t.mlir
// RUN: circt-lec.sh %t.mlir %s -c1=add -c2=add
hw.module @add(in %arg0: i4, in %arg1: i4, in %arg2: i4,  out add: i4) {
  %0 = comb.add %arg0, %arg1, %arg2 : i4
  hw.output %0 : i4
}

// RUN: circt-lec.sh %t.mlir %s -c1=add_ripple_carry -c2=add_ripple_carry
hw.module @add_ripple_carry(in %arg0: i4, in %arg1: i4, in %arg2: i4,  out add: i4) {
  %0 = comb.add %arg0, %arg1, %arg2 {synth.test.arch = "RIPPLE-CARRY"} : i4
  hw.output %0 : i4
}

// RUN: circt-lec.sh %t.mlir %s -c1=add_sklanskey -c2=add_sklanskey
hw.module @add_sklanskey(in %arg0: i4, in %arg1: i4, in %arg2: i4,  out add: i4) {
  %0 = comb.add %arg0, %arg1, %arg2 {synth.test.arch = "SKLANSKEY"} : i4
  hw.output %0 : i4
}

// RUN: circt-lec.sh %t.mlir %s -c1=add_kogge_stone -c2=add_kogge_stone
hw.module @add_kogge_stone(in %arg0: i4, in %arg1: i4, in %arg2: i4,  out add: i4) {
  %0 = comb.add %arg0, %arg1, %arg2 {synth.test.arch = "KOGGE-STONE"} : i4
  hw.output %0 : i4
}

// RUN: circt-lec.sh %t.mlir %s -c1=add_brent_kung -c2=add_brent_kung
hw.module @add_brent_kung(in %arg0: i4, in %arg1: i4, in %arg2: i4,  out add: i4) {
  %0 = comb.add %arg0, %arg1, %arg2 {synth.test.arch = "BRENT-KUNG"} : i4
  hw.output %0 : i4
}

// RUN: circt-lec.sh %t.mlir %s -c1=add_ripple_carry_with_carry -c2=add_ripple_carry_with_carry
hw.module @add_ripple_carry_with_carry(in %arg0: i4, in %arg1: i4, out add: i4) {
  %c1_i4 = hw.constant 1 : i4
  %0 = comb.add %arg0, %arg1, %c1_i4 {synth.test.arch = "RIPPLE-CARRY"} : i4
  hw.output %0 : i4
}

// RUN: circt-lec.sh %t.mlir %s -c1=add_kogge_stone_with_carry -c2=add_kogge_stone_with_carry
hw.module @add_kogge_stone_with_carry(in %arg0: i4, in %arg1: i4, in %arg2: i4,  out add: i4) {
  %c1_i4 = hw.constant 1 : i4
  %0 = comb.add %arg0, %arg1, %c1_i4 {synth.test.arch = "KOGGE-STONE"} : i4
  hw.output %0 : i4
}


// Adds with constant bits that get optimized
// RUN: circt-lec.sh %t.mlir %s -c1=dec_kogge_stone -c2=dec_kogge_stone
hw.module @dec_kogge_stone(in %arg0: i8, out add: i8) {
  %c-1_i8 = hw.constant -1 : i8
  %0 = comb.add %arg0, %c-1_i8 {synth.test.arch = "KOGGE-STONE"} : i8
  hw.output %0 : i8
}

// RUN: circt-lec.sh %t.mlir %s -c1=add_mixed_const_sklanskey -c2=add_mixed_const_sklanskey
hw.module @add_mixed_const_sklanskey(in %arg0: i8, out add: i8) {
  %c-91_i8 = hw.constant 0xA5 : i8
  %0 = comb.add %arg0, %c-91_i8 {synth.test.arch = "SKLANSKEY"} : i8
  hw.output %0 : i8
}

// RUN: circt-lec.sh %t.mlir %s -c1=dec_carry_kogge_stone -c2=dec_carry_kogge_stone
hw.module @dec_carry_kogge_stone(in %arg0: i8, in %ci: i1, out add: i8) {
  %c0_i7 = hw.constant 0 : i7
  %c1_i8 = hw.constant 1 : i8
  %c-1_i8 = hw.constant -1 : i8
  %0 = comb.concat %c0_i7, %ci : i7, i1
  %1 = comb.xor %0, %c-1_i8 : i8
  %2 = comb.add %arg0, %1, %c1_i8 {synth.test.arch = "KOGGE-STONE"} : i8
  hw.output %2 : i8
}
