// RUN: circt-opt --canonicalize %s | FileCheck %s

func.func @dummy(%arg0: !rtg.isa.label) -> () {return}
func.func @dummy1(%arg0: !rtg.string) -> () {return}
func.func @dummy2(%arg0: !rtg.array<index>) -> () {return}
func.func @dummy3(%arg0: !rtg.array<i8>) -> () {return}
func.func @dummy6(%arg0: index) -> () {return}
func.func @dummy7(%arg0: !rtgtest.ireg) -> () {return}

// CHECK-LABEL: @interleaveSequences
rtg.test @interleaveSequences(seq0 = %seq0: !rtg.randomized_sequence) {
  // CHECK-NEXT: rtg.embed_sequence %seq0
  %0 = rtg.interleave_sequences %seq0
  rtg.embed_sequence %0
}

// CHECK-LABEL: @immediates
rtg.target @immediates : !rtg.dict<imm0: i64, imm1: i2> {
  %0 = rtg.constant -1 : i32
  %1 = rtg.constant 0 : i32
  %3 = rtg.isa.concat_immediate %1, %0 : i32, i32
  %4 = rtg.isa.slice_immediate %3 from 31 : i64 -> i2
  
  // CHECK-NEXT: [[V0:%.+]] = rtg.constant 4294967295 : i64
  // CHECK-NEXT: [[V1:%.+]] = rtg.constant 1 : i2
  // CHECK-NEXT: rtg.yield [[V0]], [[V1]] :
  rtg.yield %3, %4 : i64, i2
}

// CHECK-LABEL: @labels
rtg.test @labels() {
  %str = rtg.constant "label" : !rtg.string
  %0 = rtg.string_to_label %str 
  // CHECK: [[V0:%.+]] = rtg.constant #rtg.isa.label<"label">
  // CHECK: func.call @dummy([[V0]])
  func.call @dummy(%0) : (!rtg.isa.label) -> ()
}

// CHECK-LABEL: @constraints
rtg.test @constraints() {
  // CHECK: [[V0:%.+]] = rtg.constant false
  // CHECK: rtg.constraint [[V0]]
  %false = rtg.constant false
  rtg.constraint %false
  // CHECK-NOT: rtg.constraint
  %true = rtg.constant true
  rtg.constraint %true
}

// CHECK-LABEL: rtg.test @strings
rtg.test @strings() {
  // CHECK-DAG: [[V2:%.+]] = rtg.constant "" : !rtg.string
  // CHECK-DAG: [[V1:%.+]] = rtg.constant "23" : !rtg.string
  // CHECK-DAG: [[V0:%.+]] = rtg.constant "hellohello" : !rtg.string
  // CHECK-DAG: [[V3:%.+]] = rtg.constant "0x2A" : !rtg.string
  // CHECK-DAG: [[V4:%.+]] = rtg.constant "t0" : !rtg.string

  %0 = rtg.constant "hello" : !rtg.string
  %1 = rtg.string_concat %0, %0
  // CHECK-NEXT: func.call @dummy1([[V0]])
  func.call @dummy1(%1) : (!rtg.string) -> ()

  %2 = rtg.constant 23 : index
  %3 = rtg.int_format %2
  // CHECK-NEXT: func.call @dummy1([[V1]])
  func.call @dummy1(%3) : (!rtg.string) -> ()

  %4 = rtg.string_concat
  // CHECK-NEXT: func.call @dummy1([[V2]])
  func.call @dummy1(%4) : (!rtg.string) -> ()

  %imm = rtg.constant 42 : i8
  %5 = rtg.immediate_format %imm : i8
  // CHECK-NEXT: func.call @dummy1([[V3]])
  func.call @dummy1(%5) : (!rtg.string) -> ()

  %reg = rtg.constant #rtgtest.t0 : !rtgtest.ireg
  %6 = rtg.register_format %reg : !rtgtest.ireg
  // CHECK-NEXT: func.call @dummy1([[V4]])
  func.call @dummy1(%6) : (!rtg.string) -> ()
}

// CHECK-LABEL: @arrays
rtg.test @arrays() {
  // CHECK-NEXT: [[IDX:%.+]] = index.constant 1
  %idx1 = index.constant 1
  %1 = rtg.array_create : index
  %2 = rtg.array_append %1, %idx1 : !rtg.array<index>
  // CHECK-NEXT: [[V1:%.+]] = rtg.array_create [[IDX]] : index
  // CHECK-NEXT: func.call @dummy2([[V1]])
  func.call @dummy2(%2) : (!rtg.array<index>) -> ()

  // CHECK-NEXT: [[V2:%.+]] = rtg.array_create [[IDX]], [[IDX]], [[IDX]] : index
  // CHECK-NEXT: func.call @dummy2([[V2]])
  %3 = rtg.array_create %idx1, %idx1 : index
  %4 = rtg.array_append %3, %idx1 : !rtg.array<index>
  func.call @dummy2(%4) : (!rtg.array<index>) -> ()
}

// CHECK-LABEL: @stringToASCIIArray
rtg.test @stringToASCIIArray(str = %str: !rtg.string) {
  // CHECK-NEXT: [[C104:%.+]] = rtg.constant 104 : i8
  // CHECK-NEXT: [[C105:%.+]] = rtg.constant 105 : i8
  // CHECK-NEXT: [[V0:%.+]] = rtg.array_create [[C104]], [[C105]] : i8
  // CHECK-NEXT: func.call @dummy3([[V0]])
  %0 = rtg.constant "hi" : !rtg.string
  %1 = rtg.string_to_ascii_array %0 : !rtg.array<i8>
  func.call @dummy3(%1) : (!rtg.array<i8>) -> ()

  // CHECK-NEXT: [[V1:%.+]] = rtg.string_to_ascii_array %str : !rtg.array<i8>
  // CHECK-NEXT: func.call @dummy3([[V1]])
  %2 = rtg.string_to_ascii_array %str : !rtg.array<i8>
  func.call @dummy3(%2) : (!rtg.array<i8>) -> ()
}

// CHECK-LABEL: @testRegisterToIndex
rtg.test @testRegisterToIndex() {
  %0 = rtg.constant #rtgtest.t0 : !rtgtest.ireg
  // CHECK-NEXT: [[V0:%.+]] = rtg.constant 5 : index
  // CHECK-NEXT: func.call @dummy6([[V0]])
  %1 = rtg.isa.register_to_index %0 : !rtgtest.ireg
  func.call @dummy6(%1) : (index) -> ()
}

// CHECK-LABEL: @testIndexToRegister
rtg.test @testIndexToRegister() {
  // CHECK-NEXT: [[T6:%.+]] = rtg.constant #rtgtest.t6 : !rtgtest.ireg
  // CHECK-NEXT: [[T5:%.+]] = rtg.constant #rtgtest.t5 : !rtgtest.ireg
  // CHECK-NEXT: [[T4:%.+]] = rtg.constant #rtgtest.t4 : !rtgtest.ireg
  // CHECK-NEXT: [[T3:%.+]] = rtg.constant #rtgtest.t3 : !rtgtest.ireg
  // CHECK-NEXT: [[S11:%.+]] = rtg.constant #rtgtest.s11 : !rtgtest.ireg
  // CHECK-NEXT: [[S10:%.+]] = rtg.constant #rtgtest.s10 : !rtgtest.ireg
  // CHECK-NEXT: [[S9:%.+]] = rtg.constant #rtgtest.s9 : !rtgtest.ireg
  // CHECK-NEXT: [[S8:%.+]] = rtg.constant #rtgtest.s8 : !rtgtest.ireg
  // CHECK-NEXT: [[S7:%.+]] = rtg.constant #rtgtest.s7 : !rtgtest.ireg
  // CHECK-NEXT: [[S6:%.+]] = rtg.constant #rtgtest.s6 : !rtgtest.ireg
  // CHECK-NEXT: [[S5:%.+]] = rtg.constant #rtgtest.s5 : !rtgtest.ireg
  // CHECK-NEXT: [[S4:%.+]] = rtg.constant #rtgtest.s4 : !rtgtest.ireg
  // CHECK-NEXT: [[S3:%.+]] = rtg.constant #rtgtest.s3 : !rtgtest.ireg
  // CHECK-NEXT: [[S2:%.+]] = rtg.constant #rtgtest.s2 : !rtgtest.ireg
  // CHECK-NEXT: [[A7:%.+]] = rtg.constant #rtgtest.a7 : !rtgtest.ireg
  // CHECK-NEXT: [[A6:%.+]] = rtg.constant #rtgtest.a6 : !rtgtest.ireg
  // CHECK-NEXT: [[A5:%.+]] = rtg.constant #rtgtest.a5 : !rtgtest.ireg
  // CHECK-NEXT: [[A4:%.+]] = rtg.constant #rtgtest.a4 : !rtgtest.ireg
  // CHECK-NEXT: [[A3:%.+]] = rtg.constant #rtgtest.a3 : !rtgtest.ireg
  // CHECK-NEXT: [[A2:%.+]] = rtg.constant #rtgtest.a2 : !rtgtest.ireg
  // CHECK-NEXT: [[A1:%.+]] = rtg.constant #rtgtest.a1 : !rtgtest.ireg
  // CHECK-NEXT: [[A0:%.+]] = rtg.constant #rtgtest.a0 : !rtgtest.ireg
  // CHECK-NEXT: [[S1:%.+]] = rtg.constant #rtgtest.s1 : !rtgtest.ireg
  // CHECK-NEXT: [[S0:%.+]] = rtg.constant #rtgtest.s0 : !rtgtest.ireg
  // CHECK-NEXT: [[T2:%.+]] = rtg.constant #rtgtest.t2 : !rtgtest.ireg
  // CHECK-NEXT: [[T1:%.+]] = rtg.constant #rtgtest.t1 : !rtgtest.ireg
  // CHECK-NEXT: [[T0:%.+]] = rtg.constant #rtgtest.t0 : !rtgtest.ireg
  // CHECK-NEXT: [[TP:%.+]] = rtg.constant #rtgtest.tp : !rtgtest.ireg
  // CHECK-NEXT: [[GP:%.+]] = rtg.constant #rtgtest.gp : !rtgtest.ireg
  // CHECK-NEXT: [[SP:%.+]] = rtg.constant #rtgtest.sp : !rtgtest.ireg
  // CHECK-NEXT: [[RA:%.+]] = rtg.constant #rtgtest.ra : !rtgtest.ireg
  // CHECK-NEXT: [[ZERO:%.+]] = rtg.constant #rtgtest.zero : !rtgtest.ireg
  // CHECK-NEXT: func.call @dummy7([[ZERO]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[RA]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[SP]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[GP]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[TP]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[T0]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[T1]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[T2]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[S0]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[S1]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[A0]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[A1]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[A2]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[A3]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[A4]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[A5]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[A6]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[A7]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[S2]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[S3]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[S4]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[S5]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[S6]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[S7]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[S8]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[S9]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[S10]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[S11]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[T3]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[T4]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[T5]]) : (!rtgtest.ireg) -> ()
  // CHECK-NEXT: func.call @dummy7([[T6]]) : (!rtgtest.ireg) -> ()

  %c0 = index.constant 0
  %c1 = index.constant 1
  %c2 = index.constant 2
  %c3 = index.constant 3
  %c4 = index.constant 4
  %c5 = index.constant 5
  %c6 = index.constant 6
  %c7 = index.constant 7
  %c8 = index.constant 8
  %c9 = index.constant 9
  %c10 = index.constant 10
  %c11 = index.constant 11
  %c12 = index.constant 12
  %c13 = index.constant 13
  %c14 = index.constant 14
  %c15 = index.constant 15
  %c16 = index.constant 16
  %c17 = index.constant 17
  %c18 = index.constant 18
  %c19 = index.constant 19
  %c20 = index.constant 20
  %c21 = index.constant 21
  %c22 = index.constant 22
  %c23 = index.constant 23
  %c24 = index.constant 24
  %c25 = index.constant 25
  %c26 = index.constant 26
  %c27 = index.constant 27
  %c28 = index.constant 28
  %c29 = index.constant 29
  %c30 = index.constant 30
  %c31 = index.constant 31
  %0 = rtg.isa.index_to_register %c0 : !rtgtest.ireg
  func.call @dummy7(%0) : (!rtgtest.ireg) -> ()
  %1 = rtg.isa.index_to_register %c1 : !rtgtest.ireg
  func.call @dummy7(%1) : (!rtgtest.ireg) -> ()
  %2 = rtg.isa.index_to_register %c2 : !rtgtest.ireg
  func.call @dummy7(%2) : (!rtgtest.ireg) -> ()
  %3 = rtg.isa.index_to_register %c3 : !rtgtest.ireg
  func.call @dummy7(%3) : (!rtgtest.ireg) -> ()
  %4 = rtg.isa.index_to_register %c4 : !rtgtest.ireg
  func.call @dummy7(%4) : (!rtgtest.ireg) -> ()
  %5 = rtg.isa.index_to_register %c5 : !rtgtest.ireg
  func.call @dummy7(%5) : (!rtgtest.ireg) -> ()
  %6 = rtg.isa.index_to_register %c6 : !rtgtest.ireg
  func.call @dummy7(%6) : (!rtgtest.ireg) -> ()
  %7 = rtg.isa.index_to_register %c7 : !rtgtest.ireg
  func.call @dummy7(%7) : (!rtgtest.ireg) -> ()
  %8 = rtg.isa.index_to_register %c8 : !rtgtest.ireg
  func.call @dummy7(%8) : (!rtgtest.ireg) -> ()
  %9 = rtg.isa.index_to_register %c9 : !rtgtest.ireg
  func.call @dummy7(%9) : (!rtgtest.ireg) -> ()
  %10 = rtg.isa.index_to_register %c10 : !rtgtest.ireg
  func.call @dummy7(%10) : (!rtgtest.ireg) -> ()
  %11 = rtg.isa.index_to_register %c11 : !rtgtest.ireg
  func.call @dummy7(%11) : (!rtgtest.ireg) -> ()
  %12 = rtg.isa.index_to_register %c12 : !rtgtest.ireg
  func.call @dummy7(%12) : (!rtgtest.ireg) -> ()
  %13 = rtg.isa.index_to_register %c13 : !rtgtest.ireg
  func.call @dummy7(%13) : (!rtgtest.ireg) -> ()
  %14 = rtg.isa.index_to_register %c14 : !rtgtest.ireg
  func.call @dummy7(%14) : (!rtgtest.ireg) -> ()
  %15 = rtg.isa.index_to_register %c15 : !rtgtest.ireg
  func.call @dummy7(%15) : (!rtgtest.ireg) -> ()
  %16 = rtg.isa.index_to_register %c16 : !rtgtest.ireg
  func.call @dummy7(%16) : (!rtgtest.ireg) -> ()
  %17 = rtg.isa.index_to_register %c17 : !rtgtest.ireg
  func.call @dummy7(%17) : (!rtgtest.ireg) -> ()
  %18 = rtg.isa.index_to_register %c18 : !rtgtest.ireg
  func.call @dummy7(%18) : (!rtgtest.ireg) -> ()
  %19 = rtg.isa.index_to_register %c19 : !rtgtest.ireg
  func.call @dummy7(%19) : (!rtgtest.ireg) -> ()
  %20 = rtg.isa.index_to_register %c20 : !rtgtest.ireg
  func.call @dummy7(%20) : (!rtgtest.ireg) -> ()
  %21 = rtg.isa.index_to_register %c21 : !rtgtest.ireg
  func.call @dummy7(%21) : (!rtgtest.ireg) -> ()
  %22 = rtg.isa.index_to_register %c22 : !rtgtest.ireg
  func.call @dummy7(%22) : (!rtgtest.ireg) -> ()
  %23 = rtg.isa.index_to_register %c23 : !rtgtest.ireg
  func.call @dummy7(%23) : (!rtgtest.ireg) -> ()
  %24 = rtg.isa.index_to_register %c24 : !rtgtest.ireg
  func.call @dummy7(%24) : (!rtgtest.ireg) -> ()
  %25 = rtg.isa.index_to_register %c25 : !rtgtest.ireg
  func.call @dummy7(%25) : (!rtgtest.ireg) -> ()
  %26 = rtg.isa.index_to_register %c26 : !rtgtest.ireg
  func.call @dummy7(%26) : (!rtgtest.ireg) -> ()
  %27 = rtg.isa.index_to_register %c27 : !rtgtest.ireg
  func.call @dummy7(%27) : (!rtgtest.ireg) -> ()
  %28 = rtg.isa.index_to_register %c28 : !rtgtest.ireg
  func.call @dummy7(%28) : (!rtgtest.ireg) -> ()
  %29 = rtg.isa.index_to_register %c29 : !rtgtest.ireg
  func.call @dummy7(%29) : (!rtgtest.ireg) -> ()
  %30 = rtg.isa.index_to_register %c30 : !rtgtest.ireg
  func.call @dummy7(%30) : (!rtgtest.ireg) -> ()
  %31 = rtg.isa.index_to_register %c31 : !rtgtest.ireg
  func.call @dummy7(%31) : (!rtgtest.ireg) -> ()
}

// Tuple operations are the first aggregate cases in the ADT tests.
// CHECK-LABEL: func.func @tuple_create_constant
func.func @tuple_create_constant() -> !rtg.tuple<index, i1> {
  %x = index.constant 4
  %y = index.bool.constant true
  // CHECK-NEXT: %{{.*}} = rtg.constant #rtg.tuple<4 : index, true> : !rtg.tuple<index, i1>
  %tuple = rtg.tuple_create %x, %y : index, i1
  func.return %tuple : !rtg.tuple<index, i1>
}

// CHECK-LABEL: func.func @tuple_extract_constant
func.func @tuple_extract_constant() -> i1 {
  %tuple = rtg.constant #rtg.tuple<3 : index, true> : !rtg.tuple<index, i1>
  // CHECK-NEXT: %{{.*}} = rtg.constant true
  %value = rtg.tuple_extract %tuple at 1 : !rtg.tuple<index, i1>
  func.return %value : i1
}

// CHECK-LABEL: func.func @tuple_extract_from_create
// CHECK-SAME: ([[FIRST:%.*]]: index, [[SECOND:%.*]]: i1)
func.func @tuple_extract_from_create(%first: index, %second: i1) -> i1 {
  %tuple = rtg.tuple_create %first, %second : index, i1
  // CHECK: return [[SECOND]] : i1
  %value = rtg.tuple_extract %tuple at 1 : !rtg.tuple<index, i1>
  func.return %value : i1
}

// CHECK-LABEL: func.func @tuple_recreate_from_extracts
// CHECK-SAME: ([[TUPLE:%.*]]: !rtg.tuple<index, i1>)
func.func @tuple_recreate_from_extracts(%tuple: !rtg.tuple<index, i1>) -> !rtg.tuple<index, i1> {
  %first = rtg.tuple_extract %tuple at 0 : !rtg.tuple<index, i1>
  %second = rtg.tuple_extract %tuple at 1 : !rtg.tuple<index, i1>
  %recreated = rtg.tuple_create %first, %second : index, i1
  // CHECK: return [[TUPLE]] : !rtg.tuple<index, i1>
  func.return %recreated : !rtg.tuple<index, i1>
}

// CHECK-LABEL: func.func @tuple_recreate_from_three_extracts
// CHECK-SAME: ([[TUPLE:%.*]]: !rtg.tuple<index, i1, i8>)
func.func @tuple_recreate_from_three_extracts(%tuple: !rtg.tuple<index, i1, i8>) -> !rtg.tuple<index, i1, i8> {
  %first = rtg.tuple_extract %tuple at 0 : !rtg.tuple<index, i1, i8>
  %second = rtg.tuple_extract %tuple at 1 : !rtg.tuple<index, i1, i8>
  %third = rtg.tuple_extract %tuple at 2 : !rtg.tuple<index, i1, i8>
  %recreated = rtg.tuple_create %first, %second, %third : index, i1, i8
  // CHECK: return [[TUPLE]] : !rtg.tuple<index, i1, i8>
  func.return %recreated : !rtg.tuple<index, i1, i8>
}

// Rebuilding only a prefix must not be replaced by the larger source tuple.
// CHECK-LABEL: func.func @tuple_prefix_not_reduced
// CHECK-SAME: ([[TUPLE:%.*]]: !rtg.tuple<index, i1, i8>)
func.func @tuple_prefix_not_reduced(%tuple: !rtg.tuple<index, i1, i8>) -> !rtg.tuple<index, i1> {
  %first = rtg.tuple_extract %tuple at 0 : !rtg.tuple<index, i1, i8>
  %second = rtg.tuple_extract %tuple at 1 : !rtg.tuple<index, i1, i8>
  %prefix = rtg.tuple_create %first, %second : index, i1
  // CHECK-NEXT: [[FIRST:%.+]] = rtg.tuple_extract [[TUPLE]] at 0 : !rtg.tuple<index, i1, i8>
  // CHECK-NEXT: [[SECOND:%.+]] = rtg.tuple_extract [[TUPLE]] at 1 : !rtg.tuple<index, i1, i8>
  // CHECK-NEXT: [[PREFIX:%.+]] = rtg.tuple_create [[FIRST]], [[SECOND]] : index, i1
  // CHECK-NEXT: return [[PREFIX]] : !rtg.tuple<index, i1>
  func.return %prefix : !rtg.tuple<index, i1>
}

rtg.struct.decl @Point { x: index, y: i1 }

// CHECK-LABEL: func.func @struct_create_constant
func.func @struct_create_constant() -> !rtg.struct<@Point> {
  %x = index.constant 4
  %y = index.bool.constant true
  // CHECK-NEXT: %{{.*}} = rtg.constant #rtg.struct<4 : index, true> : !rtg.struct<@Point>
  %value = rtg.struct_create %x, %y : (index, i1) -> !rtg.struct<@Point>
  func.return %value : !rtg.struct<@Point>
}

// CHECK-LABEL: func.func @struct_project_constant
func.func @struct_project_constant() -> i1 {
  %value = rtg.constant #rtg.struct<3 : index, 1 : i1> : !rtg.struct<@Point>
  // CHECK-NEXT: %{{.*}} = rtg.constant true
  %field = rtg.struct_extract %value[y] : !rtg.struct<@Point> -> i1
  func.return %field : i1
}

// CHECK-LABEL: func.func @construct_project
func.func @construct_project(%x: index, %y: i1) -> i1 {
  // The projection forwards the non-constant input directly.
  // CHECK-NEXT: return %arg1 : i1
  %value = rtg.struct_create %x, %y : (index, i1) -> !rtg.struct<@Point>
  %field = rtg.struct_extract %value[y] : !rtg.struct<@Point> -> i1
  func.return %field : i1
}

rtg.variant.decl @Maybe {
  None: !rtg.tuple,
  Some: index
}

// CHECK-LABEL: func.func @variant_create_constant
func.func @variant_create_constant() -> !rtg.variant<@Maybe> {
  %nine = index.constant 9
  // CHECK: %[[SOME:.*]] = rtg.constant #rtg.variant<Some, 9 : index> : !rtg.variant<@Maybe>
  %some = rtg.variant_create Some(%nine) : (index) -> !rtg.variant<@Maybe>
  // CHECK: return %[[SOME]] : !rtg.variant<@Maybe>
  func.return %some : !rtg.variant<@Maybe>
}

// CHECK-LABEL: func.func @variant_match_constant
func.func @variant_match_constant() -> index {
  %some = rtg.constant #rtg.variant<Some, 9 : index> : !rtg.variant<@Maybe>
  %matched = rtg.match %some : !rtg.variant<@Maybe> -> index {
    case Some(%payload: index) {
      rtg.yield %payload : index
    }
    case None(%unit: !rtg.tuple) {
      %zero = index.constant 0
      rtg.yield %zero : index
    }
  }
  // CHECK: %[[MATCHED:.*]] = rtg.constant 9 : index
  // CHECK: return %[[MATCHED]] : index
  func.return %matched : index
}

// Matching a constructed variant selects its case even when the payload is
// non-constant, which cannot be handled by folding to an attribute.
// CHECK-LABEL: func.func @construct_and_match_variant
func.func @construct_and_match_variant(%payload: index) -> index {
  %some = rtg.variant_create Some(%payload) : (index) -> !rtg.variant<@Maybe>
  %matched = rtg.match %some : !rtg.variant<@Maybe> -> index {
    case Some(%value: index) {
      rtg.yield %value : index
    }
    case None(%unit: !rtg.tuple) {
      %zero = index.constant 0
      rtg.yield %zero : index
    }
  }
  // CHECK-NEXT: return %arg0 : index
  func.return %matched : index
}

// Folders: box first, then unbox.
// CHECK-LABEL: func.func @env_box_constant
func.func @env_box_constant() -> !rtg.env {
  // CHECK-NEXT: %[[ENV:.*]] = rtg.constant #rtg.env<5 : index> : !rtg.env
  // CHECK-NEXT: return %[[ENV]] : !rtg.env
  %value = index.constant 5
  %env = rtg.env_box %value : index
  func.return %env : !rtg.env
}

// CHECK-LABEL: func.func @env_unbox_constant
func.func @env_unbox_constant() -> index {
  // CHECK-NEXT: %[[VALUE:.*]] = rtg.constant 7 : index
  // CHECK-NEXT: return %[[VALUE]] : index
  %env = rtg.constant #rtg.env<7 : index> : !rtg.env
  %value = rtg.env_unbox %env : index
  func.return %value : index
}

// A constant environment with a mismatched dynamic type must not fold away.
// CHECK-LABEL: func.func @env_unbox_constant_mismatched_type
func.func @env_unbox_constant_mismatched_type() -> i32 {
  // CHECK-NEXT: %[[ENV:.*]] = rtg.constant #rtg.env<7 : index> : !rtg.env
  // CHECK-NEXT: %[[VALUE:.*]] = rtg.env_unbox %[[ENV]] : i32
  // CHECK-NEXT: return %[[VALUE]] : i32
  %env = rtg.constant #rtg.env<7 : index> : !rtg.env
  %value = rtg.env_unbox %env : i32
  func.return %value : i32
}

// Canonicalizers: simplify round trips, then check a mismatched round trip.
// CHECK-LABEL: func.func @env_unbox_box(
// CHECK-SAME: %[[INPUT:.*]]: index
func.func @env_unbox_box(%value: index) -> index {
  // CHECK-NEXT: return %[[INPUT]] : index
  %env = rtg.env_box %value : index
  %unboxed = rtg.env_unbox %env : index
  func.return %unboxed : index
}

// CHECK-LABEL: func.func @env_box_unbox(
// CHECK-SAME: %[[ENV:.*]]: !rtg.env
func.func @env_box_unbox(%env: !rtg.env) -> !rtg.env {
  // CHECK-NEXT: return %[[ENV]] : !rtg.env
  %value = rtg.env_unbox %env : index
  %boxed = rtg.env_box %value : index
  func.return %boxed : !rtg.env
}

// A mismatched unbox is invalid at elaboration time and must not fold away.
// CHECK-LABEL: func.func @env_unbox_mismatched_type(
// CHECK-SAME: %[[INPUT:.*]]: index
func.func @env_unbox_mismatched_type(%value: index) -> i32 {
  // CHECK: %[[ENV:.*]] = rtg.env_box %[[INPUT]] : index
  // CHECK-NEXT: %[[VALUE:.*]] = rtg.env_unbox %[[ENV]] : i32
  // CHECK-NEXT: return %[[VALUE]] : i32
  %env = rtg.env_box %value : index
  %unboxed = rtg.env_unbox %env : i32
  func.return %unboxed : i32
}

// Set operations
// CHECK-LABEL: func.func @set_create_constants
func.func @set_create_constants() -> !rtg.set<i32> {
  // CHECK-NEXT: %[[SET:.*]] = rtg.constant #rtg.set<1 : i32, 2 : i32> : !rtg.set<i32>
  // CHECK-NEXT: return %[[SET]] : !rtg.set<i32>
  %one = rtg.constant 1 : i32
  %two = rtg.constant 2 : i32
  %set = rtg.set_create %one, %two, %one : i32
  func.return %set : !rtg.set<i32>
}

// CHECK-LABEL: func.func @set_create_empty
func.func @set_create_empty() -> !rtg.set<i32> {
  // CHECK-NEXT: %[[SET:.*]] = rtg.constant #rtg.set<> : !rtg.set<i32>
  // CHECK-NEXT: return %[[SET]] : !rtg.set<i32>
  %set = rtg.set_create : i32
  func.return %set : !rtg.set<i32>
}

// CHECK-LABEL: func.func @set_create_duplicate_values(
// CHECK-SAME: %[[VALUE:.*]]: i32
func.func @set_create_duplicate_values(%value: i32) -> !rtg.set<i32> {
  // CHECK-NEXT: %[[SET:.*]] = rtg.set_create %[[VALUE]] : i32
  // CHECK-NEXT: return %[[SET]] : !rtg.set<i32>
  %set = rtg.set_create %value, %value : i32
  func.return %set : !rtg.set<i32>
}

// CHECK-LABEL: func.func @set_difference
func.func @set_difference() -> !rtg.set<i32> {
  // CHECK-NEXT: %[[RESULT:.*]] = rtg.constant #rtg.set<1 : i32, 3 : i32> : !rtg.set<i32>
  // CHECK-NEXT: return %[[RESULT]] : !rtg.set<i32>
  %original = rtg.constant #rtg.set<1 : i32, 2 : i32, 3 : i32> : !rtg.set<i32>
  %diff = rtg.constant #rtg.set<2 : i32> : !rtg.set<i32>
  %result = rtg.set_difference %original, %diff : !rtg.set<i32>
  func.return %result : !rtg.set<i32>
}

// CHECK-LABEL: func.func @set_difference_same_operand
func.func @set_difference_same_operand(%set: !rtg.set<i32>) -> !rtg.set<i32> {
  // CHECK-NEXT: %[[RESULT:.*]] = rtg.constant #rtg.set<> : !rtg.set<i32>
  // CHECK-NEXT: return %[[RESULT]] : !rtg.set<i32>
  %result = rtg.set_difference %set, %set : !rtg.set<i32>
  func.return %result : !rtg.set<i32>
}

// CHECK-LABEL: func.func @set_difference_empty_rhs(
// CHECK-SAME: %[[SET:.*]]: !rtg.set<i32>
func.func @set_difference_empty_rhs(%set: !rtg.set<i32>) -> !rtg.set<i32> {
  // CHECK-NEXT: return %[[SET]] : !rtg.set<i32>
  %empty = rtg.constant #rtg.set<> : !rtg.set<i32>
  %result = rtg.set_difference %set, %empty : !rtg.set<i32>
  func.return %result : !rtg.set<i32>
}

// CHECK-LABEL: func.func @set_union_constants
func.func @set_union_constants() -> !rtg.set<i32> {
  // CHECK-NEXT: %[[RESULT:.*]] = rtg.constant #rtg.set<1 : i32, 2 : i32, 3 : i32> : !rtg.set<i32>
  // CHECK-NEXT: return %[[RESULT]] : !rtg.set<i32>
  %left = rtg.constant #rtg.set<1 : i32, 2 : i32> : !rtg.set<i32>
  %right = rtg.constant #rtg.set<2 : i32, 3 : i32> : !rtg.set<i32>
  %result = rtg.set_union %left, %right : !rtg.set<i32>
  func.return %result : !rtg.set<i32>
}

// CHECK-LABEL: func.func @set_union_identities(
// CHECK-SAME: %[[SET:.*]]: !rtg.set<i32>
func.func @set_union_identities(%set: !rtg.set<i32>) -> !rtg.set<i32> {
  // CHECK-NEXT: return %[[SET]] : !rtg.set<i32>
  %empty = rtg.constant #rtg.set<> : !rtg.set<i32>
  %result = rtg.set_union %set, %empty, %set : !rtg.set<i32>
  func.return %result : !rtg.set<i32>
}

// CHECK-LABEL: func.func @set_union_empty
func.func @set_union_empty() -> !rtg.set<i32> {
  // CHECK-NEXT: %[[RESULT:.*]] = rtg.constant #rtg.set<> : !rtg.set<i32>
  // CHECK-NEXT: return %[[RESULT]] : !rtg.set<i32>
  %empty = rtg.constant #rtg.set<> : !rtg.set<i32>
  %result = rtg.set_union %empty, %empty : !rtg.set<i32>
  func.return %result : !rtg.set<i32>
}

// CHECK-LABEL: func.func @set_size
func.func @set_size() -> index {
  // CHECK-NEXT: %[[SIZE:.*]] = rtg.constant 3 : index
  // CHECK-NEXT: return %[[SIZE]] : index
  %set = rtg.constant #rtg.set<1 : i32, 2 : i32, 3 : i32> : !rtg.set<i32>
  %size = rtg.set_size %set : !rtg.set<i32>
  func.return %size : index
}

// CHECK-LABEL: func.func @set_cartesian_product
func.func @set_cartesian_product() -> !rtg.set<!rtg.tuple<i32, i64>> {
  // CHECK-NEXT: %[[RESULT:.*]] = rtg.constant #rtg.set<#rtg.tuple<1 : i32, 3 : i64> : !rtg.tuple<i32, i64>, #rtg.tuple<2 : i32, 3 : i64> : !rtg.tuple<i32, i64>> : !rtg.set<!rtg.tuple<i32, i64>>
  // CHECK-NEXT: return %[[RESULT]] : !rtg.set<!rtg.tuple<i32, i64>>
  %left = rtg.constant #rtg.set<1 : i32, 2 : i32> : !rtg.set<i32>
  %right = rtg.constant #rtg.set<3 : i64> : !rtg.set<i64>
  %result = rtg.set_cartesian_product %left, %right : !rtg.set<i32>, !rtg.set<i64>
  func.return %result : !rtg.set<!rtg.tuple<i32, i64>>
}

// CHECK-LABEL: func.func @empty_set_cartesian_product
func.func @empty_set_cartesian_product() -> !rtg.set<!rtg.tuple<i32, i64>> {
  // CHECK-NEXT: %[[RESULT:.*]] = rtg.constant #rtg.set<> : !rtg.set<!rtg.tuple<i32, i64>>
  // CHECK-NEXT: return %[[RESULT]] : !rtg.set<!rtg.tuple<i32, i64>>
  %empty = rtg.constant #rtg.set<> : !rtg.set<i32>
  %other = rtg.constant #rtg.set<3 : i64> : !rtg.set<i64>
  %result = rtg.set_cartesian_product %empty, %other : !rtg.set<i32>, !rtg.set<i64>
  func.return %result : !rtg.set<!rtg.tuple<i32, i64>>
}

// CHECK-LABEL: func.func @set_convert_to_bag
func.func @set_convert_to_bag() -> !rtg.bag<i32> {
  // CHECK-NEXT: [[ELEMENT:%.+]] = rtg.constant 5 : i32
  // CHECK-NEXT: [[ONE:%.+]] = rtg.constant 1 : index
  // CHECK-NEXT: %[[BAG:.*]] = rtg.bag_create ([[ONE]] x [[ELEMENT]]) : i32
  // CHECK-NEXT: return %[[BAG]] : !rtg.bag<i32>
  %set = rtg.constant #rtg.set<5 : i32> : !rtg.set<i32>
  %bag = rtg.set_convert_to_bag %set : !rtg.set<i32>
  func.return %bag : !rtg.bag<i32>
}
