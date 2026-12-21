// RUN: circt-opt %s --verify-roundtrip | FileCheck %s

// CHECK-LABEL: @constants
rtg.test @constants() {
  // CHECK-NEXT: [[STR:%.+]] = rtg.constant "hello" : !rtg.string
  %str = rtg.constant "hello" : !rtg.string

  // CHECK-NEXT: rtg.constant -1 : i2
  %0 = rtg.constant -1 : i2

  // CHECK-NEXT: [[V0:%.+]] = index.constant 5
  // CHECK-NEXT: rtg.isa.int_to_immediate [[V0]] : i32
  %1 = index.constant 5
  %2 = rtg.isa.int_to_immediate %1 : i32

  // CHECK-NEXT: rtg.comment [[STR]]
  rtg.comment %str

  // CHECK-NEXT: rtg.isa.space [[V0]]
  rtg.isa.space %1

  // CHECK-NEXT: rtg.isa.string_data [[STR]]
  rtg.isa.string_data %str

  // CHECK-NEXT: rtg.isa.segment data {
  // CHECK-NEXT: }
  rtg.isa.segment data { }
  // CHECK-NEXT: rtg.isa.segment text {
  // CHECK-NEXT: }
  rtg.isa.segment text { }

  // CHECK-NEXT: rtg.constant #rtg.set<> : !rtg.set<i32>
  rtg.constant #rtg.set<> : !rtg.set<i32>

  // Test that set elements are printed in lexicographic order
  // CHECK-NEXT: rtg.constant #rtg.set<#rtgtest.a0 : !rtgtest.ireg, #rtgtest.a1 : !rtgtest.ireg, #rtgtest.a2 : !rtgtest.ireg> : !rtg.set<!rtgtest.ireg>
  rtg.constant #rtg.set<#rtgtest.a1, #rtgtest.a0, #rtgtest.a2> : !rtg.set<!rtgtest.ireg>

  // Test set type inference 
  // CHECK-NEXT: rtg.constant #rtg.set<0 : i32, 1 : i32, 2 : i32> : !rtg.set<i32>
  rtg.constant #rtg.set<1 : i32, 0 : i32, 2 : i32>

  // CHECK-NEXT: rtg.constant #rtg.tuple<0 : i32, 1 : index> : !rtg.tuple<i32, index>
  rtg.constant #rtg.tuple<0 : i32, 1 : index> : !rtg.tuple<i32, index>

  // Test set type inference
  // CHECK-NEXT: rtg.constant #rtg.tuple<0 : i32, 1 : index> : !rtg.tuple<i32, index>
  rtg.constant #rtg.tuple<0 : i32, 1 : index>

  // CHECK-NEXT: rtg.constant #rtg.tuple<> : !rtg.tuple
  rtg.constant #rtg.tuple<>

  // CHECK-NEXT: rtg.constant #rtg.map<> : !rtg.map<i32 -> i32>
  rtg.constant #rtg.map<> : !rtg.map<i32 -> i32>

  // Test that map entries are printed in lexicographic order
  // CHECK-NEXT: rtg.constant #rtg.map<#rtgtest.a0 : !rtgtest.ireg -> 0 : i32, #rtgtest.a1 : !rtgtest.ireg -> 1 : i32, #rtgtest.a2 : !rtgtest.ireg -> 2 : i32> : !rtg.map<!rtgtest.ireg -> i32>
  rtg.constant #rtg.map<#rtgtest.a1 -> 1 : i32, #rtgtest.a0 -> 0 : i32, #rtgtest.a2 -> 2 : i32> : !rtg.map<!rtgtest.ireg -> i32>

  // Test map type inference
  // CHECK-NEXT: rtg.constant #rtg.map<0 : i32 -> 10 : i32, 1 : i32 -> 11 : i32, 2 : i32 -> 12 : i32> : !rtg.map<i32 -> i32>
  rtg.constant #rtg.map<1 : i32 -> 11 : i32, 0 : i32 -> 10 : i32, 2 : i32 -> 12 : i32>

  // CHECK-NEXT: rtg.constant #rtg.env<7 : index> : !rtg.env
  rtg.constant #rtg.env<7 : index> : !rtg.env
}

// CHECK-LABEL: rtg.sequence @ranomizedSequenceType
// CHECK-SAME: (%{{.*}}: !rtg.randomized_sequence)
rtg.sequence @ranomizedSequenceType(%seq: !rtg.randomized_sequence) {}

// CHECK-LABEL: rtg.sequence @seq
rtg.sequence @seq0() {
  %arg = arith.constant 1 : index
  // CHECK: [[LBL0:%.*]] = rtg.constant #rtg.isa.label<"label_string">
  %0 = rtg.constant #rtg.isa.label<"label_string">

  // CHECK: [[PREFIX:%.+]] = rtg.constant "label_string" : !rtg.string 
  // CHECK: [[LBL1:%.+]] = rtg.label_unique_decl [[PREFIX]]
  %prefix = rtg.constant "label_string" : !rtg.string
  %1 = rtg.label_unique_decl %prefix

  // CHECK: rtg.label local [[LBL0]]
  rtg.label local %0
  // CHECK: rtg.label global [[LBL1]]
  rtg.label global %1
  // CHECK: rtg.label external [[LBL0]]
  rtg.label external %0
}

// CHECK-LABEL: rtg.sequence @seqAttrsAndTypeElements
// CHECK-SAME: (%arg0: !rtg.sequence<!rtg.sequence<!rtg.isa.label, !rtg.set<index>>>) attributes {rtg.some_attr} {
rtg.sequence @seqAttrsAndTypeElements(%arg0: !rtg.sequence<!rtg.sequence<!rtg.isa.label, !rtg.set<index>>>) attributes {rtg.some_attr} {}

// CHECK-LABEL: rtg.sequence @seq1
// CHECK-SAME: (%arg0: i32, %arg1: !rtg.sequence)
rtg.sequence @seq1(%arg0: i32, %arg1: !rtg.sequence) { }

// CHECK-LABEL: rtg.sequence @seqRandomizationAndEmbedding
rtg.sequence @seqRandomizationAndEmbedding() {
  // CHECK: [[V0:%.+]] = rtg.get_sequence @seq0
  // CHECK: [[C0:%.+]] = arith.constant 0 : i32
  // CHECK: [[V1:%.+]] = rtg.get_sequence @seq1
  // CHECK: [[V2:%.+]] = rtg.substitute_sequence [[V1]]([[C0]], [[V0]]) : !rtg.sequence<i32, !rtg.sequence>
  // CHECK: [[V3:%.+]] = rtg.randomize_sequence [[V0]]
  // CHECK: [[V4:%.+]] = rtg.randomize_sequence [[V2]]
  // CHECK: rtg.embed_sequence [[V3]]
  // CHECK: rtg.embed_sequence [[V4]]
  %0 = rtg.get_sequence @seq0 : !rtg.sequence
  %c0_i32 = arith.constant 0 : i32
  %1 = rtg.get_sequence @seq1 : !rtg.sequence<i32, !rtg.sequence>
  %2 = rtg.substitute_sequence %1(%c0_i32, %0) : !rtg.sequence<i32, !rtg.sequence>
  %3 = rtg.randomize_sequence %0
  %4 = rtg.randomize_sequence %2
  rtg.embed_sequence %3
  rtg.embed_sequence %4
}

// CHECK-LABEL: @sets
func.func @sets(%arg0: i32, %arg1: i32) -> !rtg.set<!rtg.tuple<i32, i32>> {
  // CHECK: [[SET:%.+]] = rtg.set_create %arg0, %arg1 : i32
  // CHECK: [[R:%.+]] = rtg.set_select_random [[SET]] : !rtg.set<i32>
  // CHECK: [[EMPTY:%.+]] = rtg.set_create : i32
  // CHECK: [[DIFF:%.+]] = rtg.set_difference [[SET]], [[EMPTY]] : !rtg.set<i32>
  // CHECK: rtg.set_union [[SET]], [[DIFF]] : !rtg.set<i32>
  // CHECK: rtg.set_size [[SET]] : !rtg.set<i32>
  // CHECK: rtg.set_cartesian_product [[SET]], [[SET]] : !rtg.set<i32>, !rtg.set<i32>
  // CHECK: rtg.set_convert_to_bag [[SET]] : !rtg.set<i32>
  %set = rtg.set_create %arg0, %arg1 : i32
  %r = rtg.set_select_random %set : !rtg.set<i32>
  %empty = rtg.set_create : i32
  %diff = rtg.set_difference %set, %empty : !rtg.set<i32>
  %union = rtg.set_union %set, %diff : !rtg.set<i32>
  %size = rtg.set_size %set : !rtg.set<i32>
  %prod = rtg.set_cartesian_product %set, %set : !rtg.set<i32>, !rtg.set<i32>
  %bag = rtg.set_convert_to_bag %set : !rtg.set<i32>

  return %prod : !rtg.set<!rtg.tuple<i32, i32>>
}

// CHECK-LABEL: @bags
rtg.sequence @bags(%arg0: i32, %arg1: i32, %arg2: index) {
  // CHECK: [[BAG:%.+]] = rtg.bag_create (%arg2 x %arg0, %arg2 x %arg1) : i32 {rtg.some_attr}
  // CHECK: [[R:%.+]] = rtg.bag_select_random [[BAG]] : !rtg.bag<i32> {rtg.some_attr}
  // CHECK: [[EMPTY:%.+]] = rtg.bag_create : i32
  // CHECK: [[DIFF:%.+]] = rtg.bag_difference [[BAG]], [[EMPTY]] : !rtg.bag<i32> {rtg.some_attr}
  // CHECK: rtg.bag_difference [[BAG]], [[EMPTY]] inf : !rtg.bag<i32>
  // CHECK: rtg.bag_union [[BAG]], [[EMPTY]], [[DIFF]] : !rtg.bag<i32>
  // CHECK: rtg.bag_unique_size [[BAG]] : !rtg.bag<i32>
  // CHECK: rtg.bag_convert_to_set [[BAG]] : !rtg.bag<i32>
  %bag = rtg.bag_create (%arg2 x %arg0, %arg2 x %arg1) : i32 {rtg.some_attr}
  %r = rtg.bag_select_random %bag : !rtg.bag<i32> {rtg.some_attr}
  %empty = rtg.bag_create : i32
  %diff = rtg.bag_difference %bag, %empty : !rtg.bag<i32> {rtg.some_attr}
  %diff2 = rtg.bag_difference %bag, %empty inf : !rtg.bag<i32>
  %union = rtg.bag_union %bag, %empty, %diff : !rtg.bag<i32>
  %size = rtg.bag_unique_size %bag : !rtg.bag<i32>
  %set = rtg.bag_convert_to_set %bag : !rtg.bag<i32>
}

// CHECK-LABEL: rtg.target @empty_target : !rtg.dict<> {
// CHECK-NOT: rtg.yield
rtg.target @empty_target : !rtg.dict<> {
  rtg.yield
}

// CHECK-LABEL: rtg.test @empty_test() {
rtg.test @empty_test() { }

// CHECK-LABEL: rtg.target @target : !rtg.dict<num_cpus: i32, num_modes: i32> {
// CHECK:   rtg.yield %{{.*}}, %{{.*}} : i32, i32
// CHECK: }
rtg.target @target : !rtg.dict<num_cpus: i32, num_modes: i32> {
  %1 = arith.constant 4 : i32
  rtg.yield %1, %1 : i32, i32
}

// CHECK-LABEL: rtg.sequence @switch_seq
// CHECK-SAME: (%{{.*}}: !rtgtest.cpu, %{{.*}}: !rtgtest.cpu, %{{.*}}: !rtg.sequence)
rtg.sequence @switch_seq(%from: !rtgtest.cpu, %to: !rtgtest.cpu, %seq: !rtg.sequence) { }

// CHECK-LABEL: rtg.target @context_switch
rtg.target @context_switch : !rtg.dict<> {
  // CHECK: [[V0:%.+]] = rtg.get_sequence
  // CHECK: rtg.context_switch #rtg.default : !rtgtest.cpu -> #rtgtest.cpu<1> : !rtgtest.cpu, [[V0]] : !rtg.sequence<!rtgtest.cpu, !rtgtest.cpu, !rtg.sequence>
  %0 = rtg.get_sequence @switch_seq : !rtg.sequence<!rtgtest.cpu, !rtgtest.cpu, !rtg.sequence>
  rtg.context_switch #rtg.default : !rtgtest.cpu -> #rtgtest.cpu<1>, %0 : !rtg.sequence<!rtgtest.cpu, !rtgtest.cpu, !rtg.sequence>

  rtg.yield
}

// CHECK-LABEL: @contexts
rtg.test @contexts(ctxt0 = %ctxt0: !rtgtest.cpu) {
  // CHECK: rtg.on_context {{%.+}}, {{%.+}} : !rtgtest.cpu
  %seq = rtg.get_sequence @seq0 : !rtg.sequence
  rtg.on_context %ctxt0, %seq : !rtgtest.cpu

  // CHECK: rtg.constant #rtg.any_context : !rtgtest.cpu
  rtg.constant #rtg.any_context : !rtgtest.cpu
}

// CHECK-LABEL: rtg.test @test0
// CHECK-SAME: (num_cpus = %num_cpus: i32, num_modes = %num_modes: i32) {
rtg.test @test0(num_cpus = %num_cpus: i32, num_modes = %num_modes: i32) { }

// CHECK-LABEL: rtg.test @test1
// CHECK-SAME: (num_cpus = %num_cpus: i32, num_modes = %num_modes: i32) {
rtg.test @test1(num_cpus = %a: i32, num_modes = %b: i32) { }

// CHECK-LABEL: rtg.sequence @integerHandlingOps
rtg.sequence @integerHandlingOps(%arg0: index, %arg1: index) {
  // CHECK: rtg.random_number_in_range [%arg0, %arg1]
  rtg.random_number_in_range [%arg0, %arg1]
}

// CHECK-LABEL: rtg.test @interleaveSequences
rtg.test @interleaveSequences(seq0 = %seq0: !rtg.randomized_sequence, seq1 = %seq1: !rtg.randomized_sequence) {
  // CHECK: rtg.interleave_sequences %seq0 {rtg.some_attr}
  rtg.interleave_sequences %seq0 {rtg.some_attr}
  // CHECK: rtg.interleave_sequences %seq0, %seq1 batch 4 {rtg.some_attr}
  rtg.interleave_sequences %seq0, %seq1 batch 4 {rtg.some_attr}
}

// CHECK-LABEL: rtg.test @arrays
// CHECK-SAME: (arr = [[ARR:%.+]]: !rtg.array<index>)
rtg.test @arrays(arr = %arr: !rtg.array<index>) {
  // CHECK-NEXT: [[IDX1:%.+]] = index.constant 1
  // CHECK-NEXT: [[V0:%.+]] = rtg.array_create [[ARR]], [[ARR]] : !rtg.array<index>
  // CHECK-NEXT: [[V1:%.+]] = rtg.array_create : index
  // CHECK-NEXT: [[V2:%.+]] = rtg.array_extract [[V0]][[[IDX1]]] : !rtg.array<!rtg.array<index>>
  // CHECK-NEXT: [[V3:%.+]] = rtg.array_inject [[V2]][[[IDX1]]], [[IDX1]] : !rtg.array<index>
  // CHECK-NEXT: rtg.array_size [[V3]] : !rtg.array<index>
  %idx1 = index.constant 1
  %0 = rtg.array_create %arr, %arr : !rtg.array<index>
  %1 = rtg.array_create : index
  %2 = rtg.array_extract %0[%idx1] : !rtg.array<!rtg.array<index>>
  %3 = rtg.array_inject %2[%idx1], %idx1 : !rtg.array<index>
  %4 = rtg.array_size %3 : !rtg.array<index>

  // CHECK-NEXT: [[V5:%.+]] = rtg.array_create : index
  %5 = rtg.array_create : index
  // CHECK-NEXT: rtg.array_append [[V5]], [[IDX1]] : !rtg.array<index>
  %6 = rtg.array_append %5, %idx1 : !rtg.array<index>
}

// CHECK-LABEL: rtg.test @tuples
// CHECK-SAME: (tup = %{{.*}}: !rtg.tuple)
rtg.test @tuples(tup = %tup: !rtg.tuple) {
  // CHECK-NEXT: [[IDX0:%.+]] = index.constant 0
  // CHECK-NEXT: [[TRUE:%.+]] = index.bool.constant true
  // CHECK-NEXT: [[TUPLE:%.+]] = rtg.tuple_create [[IDX0]], [[TRUE]] : index, i1
  // CHECK-NEXT: rtg.tuple_extract [[TUPLE]] at 1 : !rtg.tuple<index, i1>
  // CHECK-NEXT: rtg.tuple_create
  %idx0 = index.constant 0
  %true = index.bool.constant true
  %0 = rtg.tuple_create %idx0, %true : index, i1
  %1 = rtg.tuple_extract %0 at 1 : !rtg.tuple<index, i1>
  rtg.tuple_create
}

// Struct declaration and round-trip coverage is kept next to its users.
// CHECK: rtg.struct.decl @Point {
// CHECK-NEXT:   x: index,
// CHECK-NEXT:   y: i1
// CHECK-NEXT: }
rtg.struct.decl @Point { x: index, y: i1 }

// CHECK-LABEL: func.func @construct
func.func @construct(%x: index, %y: i1) -> !rtg.struct<@Point> {
  // CHECK-NEXT: %{{.*}} = rtg.struct_create %arg0, %arg1 : (index, i1) -> !rtg.struct<@Point>
  %value = rtg.struct_create %x, %y : (index, i1) -> !rtg.struct<@Point>
  // CHECK-NEXT: return %0 : !rtg.struct<@Point>
  func.return %value : !rtg.struct<@Point>
}

// CHECK-LABEL: func.func @project_constant
func.func @project_constant() -> i1 {
  // CHECK-NEXT: [[POINT:%.+]] = rtg.constant #rtg.struct<3 : index, true> : !rtg.struct<@Point>
  %value = rtg.constant #rtg.struct<3 : index, 1 : i1> : !rtg.struct<@Point>
  // CHECK-NEXT: %{{.*}} = rtg.struct_extract [[POINT]][y] : !rtg.struct<@Point> -> i1
  %field = rtg.struct_extract %value[y] : !rtg.struct<@Point> -> i1
  // CHECK-NEXT: return %1 : i1
  func.return %field : i1
}

// CHECK-LABEL: func.func @construct_project
func.func @construct_project(%x: index, %y: i1) -> index {
  // CHECK-NEXT: %{{.*}} = rtg.struct_create %arg0, %arg1 : (index, i1) -> !rtg.struct<@Point>
  %value = rtg.struct_create %x, %y : (index, i1) -> !rtg.struct<@Point>
  // CHECK-NEXT: %{{.*}} = rtg.struct_extract %0[x] : !rtg.struct<@Point> -> index
  %field = rtg.struct_extract %value[x] : !rtg.struct<@Point> -> index
  func.return %field : index
}

// CHECK: rtg.struct.decl @Unit {}
rtg.struct.decl @Unit {}

// CHECK-LABEL: func.func @empty_struct
func.func @empty_struct() -> !rtg.struct<@Unit> {
  // CHECK-NEXT: %{{.*}} = rtg.struct_create -> !rtg.struct<@Unit>
  %value = rtg.struct_create -> !rtg.struct<@Unit>
  func.return %value : !rtg.struct<@Unit>
}

// CHECK-LABEL: func.func @empty_struct_constant
func.func @empty_struct_constant() -> !rtg.struct<@Unit> {
  // CHECK-NEXT: %{{.*}} = rtg.constant #rtg.struct<> : !rtg.struct<@Unit>
  %value = rtg.constant #rtg.struct<> : !rtg.struct<@Unit>
  func.return %value : !rtg.struct<@Unit>
}

// CHECK: rtg.struct.decl @Inner {
// CHECK-NEXT:   value: i8
// CHECK-NEXT: }
rtg.struct.decl @Inner { value: i8 }
// CHECK: rtg.struct.decl @Outer {
// CHECK-NEXT:   child: !rtg.struct<@Inner>,
// CHECK-NEXT:   enabled: i1
// CHECK-NEXT: }
rtg.struct.decl @Outer {
  child: !rtg.struct<@Inner>,
  enabled: i1
}

// CHECK-LABEL: func.func @nested_constant
func.func @nested_constant() -> !rtg.struct<@Outer> {
  // CHECK-NEXT: %{{.*}} = rtg.constant #rtg.struct<#rtg.struct<7 : i8> : !rtg.struct<@Inner>, true> : !rtg.struct<@Outer>
  %value = rtg.constant #rtg.struct<#rtg.struct<7 : i8> : !rtg.struct<@Inner>, true> : !rtg.struct<@Outer>
  func.return %value : !rtg.struct<@Outer>
}

// Recursive, mutually recursive, nested-container, and quoted field syntax.
// CHECK: rtg.struct.decl @Node {
// CHECK-NEXT:   value: i32,
// CHECK-NEXT:   next: !rtg.struct<@Node>
// CHECK-NEXT: }
rtg.struct.decl @Node { value: i32, next: !rtg.struct<@Node> }
// CHECK: rtg.struct.decl @Left {
// CHECK-NEXT:   right: !rtg.struct<@Right>
// CHECK-NEXT: }
rtg.struct.decl @Left { right: !rtg.struct<@Right> }
// CHECK: rtg.struct.decl @Right {
// CHECK-NEXT:   left: !rtg.struct<@Left>
// CHECK-NEXT: }
rtg.struct.decl @Right { left: !rtg.struct<@Left> }
// CHECK: rtg.struct.decl @ArrayNested {
// CHECK-NEXT:   children: !rtg.array<!rtg.struct<@Inner>>
// CHECK-NEXT: }
rtg.struct.decl @ArrayNested { children: !rtg.array<!rtg.struct<@Inner>> }
// CHECK: rtg.struct.decl @Quoted {
// CHECK-NEXT:   "field name": i1
// CHECK-NEXT: }
rtg.struct.decl @Quoted { "field name": i1 }

// CHECK-LABEL: func.func @environment_ops
// CHECK: %[[ENV:.*]] = rtg.env_box {{.*}} : !rtg.tuple<index, i1>
// CHECK-NEXT: %[[VALUE:.*]] = rtg.env_unbox {{.*}} : !rtg.tuple<index, i1>
// CHECK-NEXT: return %[[ENV]] : !rtg.env
func.func @environment_ops(%payload: !rtg.tuple<index, i1>, %env: !rtg.env) -> !rtg.env {
  %boxed = rtg.env_box %payload : !rtg.tuple<index, i1>
  %unboxed = rtg.env_unbox %env : !rtg.tuple<index, i1>
  func.return %boxed : !rtg.env
}

// CHECK-LABEL: @memoryBlocks : !rtg.dict<mem_base_address: i32, mem_block: !rtg.isa.memory_block<32>, mem_size: index>
rtg.target @memoryBlocks : !rtg.dict<mem_base_address: i32, mem_block: !rtg.isa.memory_block<32>, mem_size: index> {
  // CHECK: rtg.isa.memory_block_declare [0x0 - 0x8] : !rtg.isa.memory_block<32>
  %0 = rtg.isa.memory_block_declare [0x0 - 0x8] : !rtg.isa.memory_block<32>

  // CHECK: [[IDX8:%.+]] = index.constant 8
  // CHECK: [[V1:%.+]] = rtg.isa.memory_alloc %0, [[IDX8]], [[IDX8]] : !rtg.isa.memory_block<32>
  // CHECK: [[V2:%.+]] = rtg.isa.memory_base_address [[V1]] : !rtg.isa.memory<32>
  // CHECK: [[V3:%.+]] = rtg.isa.memory_size [[V1]] : !rtg.isa.memory<32>
  %idx8 = index.constant 8
  %1 = rtg.isa.memory_alloc %0, %idx8, %idx8 : !rtg.isa.memory_block<32>
  %2 = rtg.isa.memory_base_address %1 : !rtg.isa.memory<32>
  %3 = rtg.isa.memory_size %1 : !rtg.isa.memory<32>
  
  rtg.yield %2, %0, %3 : i32, !rtg.isa.memory_block<32>, index
}

// CHECK-LABEL: rtg.test @template() template "temp_name" target @target {
rtg.test @template() template "temp_name" target @target { }

// CHECK-LABEL: rtg.test @validation()
rtg.test @validation() {
  // CHECK: [[V0:%.+]] = rtg.constant #rtgtest.t0
  // CHECK: [[V1:%.+]] = rtg.constant 0 : i32
  %0 = rtg.constant #rtgtest.t0
  %1 = rtg.constant 0 : i32
  // CHECK: rtg.validate [[V0]], [[V1]], "some_id" : !rtgtest.ireg -> i32
  %2 = rtg.validate %0, %1, "some_id" : !rtgtest.ireg -> i32

  // CHECK: rtg.validate [[V0]], [[V1]] : !rtgtest.ireg -> i32
  %3 = rtg.validate %0, %1 : !rtgtest.ireg -> i32

  // CHECK: rtg.validate [[V0]], [[V1]] ([[V1]], [[V1]] else [[V1]], [[V1]] : i32, i32) : !rtgtest.ireg -> i32
  %4:3 = rtg.validate %0, %1 (%1, %1 else %1, %1 : i32, i32) : !rtgtest.ireg -> i32
  
  // CHECK: rtg.validate [[V0]], [[V1]], "some_id" ([[V1]], [[V1]] else [[V1]], [[V1]] : i32, i32) : !rtgtest.ireg -> i32
  %5:3 = rtg.validate %0, %1, "some_id" (%1, %1 else %1, %1 : i32, i32) : !rtgtest.ireg -> i32
}
// CHECK-LABEL: @immediateOps
rtg.test @immediateOps() {
  // CHECK: rtg.isa.concat_immediate {{.*}}, {{.*}} : i4, i8
  %0 = rtg.constant 15 : i4
  %1 = rtg.constant 175 : i8
  %2 = rtg.isa.concat_immediate %0, %1 : i4, i8

  // CHECK: rtg.isa.slice_immediate {{.*}} from 4 : i8 -> i2
  %3 = rtg.constant 175 : i8
  %4 = rtg.isa.slice_immediate %3 from 4 : i8 -> i2
}

// CHECK-LABEL: rtg.test @testReportOps
rtg.test @testReportOps() {
  // CHECK-NEXT: [[STR:%.+]] = rtg.constant "hello" : !rtg.string
  %str = rtg.constant "hello" : !rtg.string
  // CHECK-NEXT: rtg.test.success
  rtg.test.success
  // CHECK-NEXT: rtg.test.failure [[STR]]
  rtg.test.failure %str
}

// CHECK-LABEL: rtg.test @testConstraints
rtg.test @testConstraints() {
  // CHECK-NEXT: [[V0:%.+]] = index.bool.constant true
  // CHECK-NEXT: rtg.constraint [[V0]]
  %0 = index.bool.constant 1
  rtg.constraint %0
}

// CHECK-LABEL: rtg.test @strings
rtg.test @strings() {
  %1 = rtg.constant 23 : index
  // CHECK: [[V3:%.+]] = rtg.int_format {{%.+}}
  rtg.int_format %1

  // CHECK-NEXT: [[IMM:%.+]] = rtg.constant 42 : i8
  %imm = rtg.constant 42 : i8
  // CHECK-NEXT: rtg.immediate_format [[IMM]] : i8
  rtg.immediate_format %imm : i8

  // CHECK-NEXT: [[REG:%.+]] = rtg.constant #rtgtest.t0
  %reg = rtg.constant #rtgtest.t0 : !rtgtest.ireg
  // CHECK-NEXT: rtg.register_format [[REG]] : !rtgtest.ireg
  rtg.register_format %reg : !rtgtest.ireg

  // CHECK-NEXT: [[V0:%.+]] = rtg.constant "hello" : !rtg.string
  %0 = rtg.constant "hello" : !rtg.string
  // CHECK-NEXT: rtg.string_concat [[V0]], [[V0]]
  %5 = rtg.string_concat %0, %0

  // CHECK-NEXT: rtg.string_concat
  rtg.string_concat

  // CHECK-NEXT: rtg.string_to_ascii_array [[V0]] : !rtg.array<i8>
  rtg.string_to_ascii_array %0 : !rtg.array<i8>
}

// CHECK-LABEL: rtg.test @registerConversion
rtg.test @registerConversion(idx = %arg0: index, reg = %arg1: !rtgtest.ireg) {
  // CHECK-NEXT: rtg.isa.index_to_register %idx : !rtgtest.ireg
  // CHECK-NEXT: rtg.isa.register_to_index %reg : !rtgtest.ireg
  rtg.isa.index_to_register %arg0 : !rtgtest.ireg
  rtg.isa.register_to_index %arg1 : !rtgtest.ireg
}

// CHECK-LABEL: rtg.test @randomScope
rtg.test @randomScope() {
  // CHECK: %{{.*}}:2 = rtg.random_scope attributes {rtg.test = 0 : i64} : index, index {
  %0:2 = rtg.random_scope attributes {rtg.test = 0 : i64} : index, index {
    %low = index.constant 0
    %high = index.constant 100
    %1 = rtg.random_number_in_range [%low, %high]
    // CHECK: rtg.yield %{{.*}}, %{{.*}} : index, index
    rtg.yield %1, %1 : index, index
  }

  // CHECK: rtg.random_scope {
  // CHECK-NEXT: }
  rtg.random_scope {}
}

// CHECK-LABEL: rtg.effect @log_value
rtg.effect @log_value : (index) -> ()

// CHECK-LABEL: rtg.effect @choose
rtg.effect @choose : (!rtg.set<index>) -> index

// CHECK-LABEL: rtg.effect @yield_coro
rtg.effect @yield_coro : () -> index

// CHECK-LABEL: @handle_simple
rtg.test @handle_simple() {
  // CHECK: rtg.with_handlers {
  // CHECK: handle @choose([[S:%.+]]: !rtg.set<index>, [[K:%.+]]: !rtg.continuation<index>) {
  // CHECK: rtg.set_select_random
  // The continuation type is abbreviated to <index> in the op context.
  // CHECK: rtg.resume [[K]], [[SEL:%.+]] : <index>, index
  // CHECK: do {
  // CHECK: rtg.perform @choose({{.+}}) : (!rtg.set<index>) -> index
  rtg.with_handlers {
    handle @choose(%s: !rtg.set<index>, %k: !rtg.continuation<index>) {
      %sel = rtg.set_select_random %s : !rtg.set<index>
      rtg.resume %k, %sel : !rtg.continuation<index>, index
      rtg.yield
    }
    do {
      %set = rtg.set_create : index
      %result = rtg.perform @choose(%set) : (!rtg.set<index>) -> index
      rtg.yield
    }
  }
}

// CHECK-LABEL: @handle_void
rtg.test @handle_void() {
  // CHECK: rtg.with_handlers {
  // CHECK: handle @log_value([[N:%.+]]: index, [[K2:%.+]]: !rtg.continuation<none>) {
  // CHECK: rtg.resume [[K2]] : <none>
  // CHECK: do {
  // CHECK: rtg.perform @log_value({{.+}}) : (index) -> none
  rtg.with_handlers {
    handle @log_value(%n: index, %k: !rtg.continuation<none>) {
      rtg.resume %k : !rtg.continuation<none>
      rtg.yield
    }
    do {
      %idx = index.constant 42
      rtg.perform @log_value(%idx) : (index) -> none
      rtg.yield
    }
  }
}

// CHECK-LABEL: @continuation_in_set
rtg.test @continuation_in_set() {
  // rtg.set_create prints only the element type after `:`.
  // CHECK: rtg.set_create : !rtg.continuation<index>
  %set = rtg.set_create : !rtg.continuation<index>
}

// Variant declarations, values, and pattern matching.
// CHECK: rtg.variant.decl @Option {
// CHECK-NEXT:   None: !rtg.tuple,
// CHECK-NEXT:   Some: index
// CHECK-NEXT: }
rtg.variant.decl @Option {
  None: !rtg.tuple,
  Some: index
}

// CHECK-LABEL: func.func @variant_operations
func.func @variant_operations(%payload: index,
                              %value: !rtg.variant<@Option>)
    -> index {
  // CHECK: %{{.*}} = rtg.variant_create Some(%arg0) : (index) -> !rtg.variant<@Option>
  %some = rtg.variant_create Some(%payload) : (index) -> !rtg.variant<@Option>
  // CHECK: %{{.*}} = rtg.match %arg1 : !rtg.variant<@Option> -> index {
  %matched = rtg.match %value : !rtg.variant<@Option> -> index {
    case None(%unit: !rtg.tuple) {
      %zero = index.constant 0
      rtg.yield %zero : index
    }
    case Some(%matched_payload: index) {
      rtg.yield %matched_payload : index
    }
  }
  func.return %matched : index
}

// CHECK-LABEL: func.func @variant_constant
// CHECK-NEXT: %[[VALUE:.*]] = rtg.constant #rtg.variant<Some, 9 : index> : !rtg.variant<@Option>
// CHECK-NEXT: return %[[VALUE]] : !rtg.variant<@Option>
func.func @variant_constant() -> !rtg.variant<@Option> {
  %value = rtg.constant #rtg.variant<Some, 9 : index> : !rtg.variant<@Option>
  func.return %value : !rtg.variant<@Option>
}

// Nullary constructors use the empty RTG tuple. Empty declarations are valid.
// CHECK: rtg.variant.decl @Tree {
rtg.variant.decl @Tree {
  Leaf: index,
  Branch: !rtg.tuple<!rtg.variant<@Tree>, !rtg.variant<@Tree>>
}
// CHECK: rtg.variant.decl @Empty {}
rtg.variant.decl @Empty {}

// Forward and mutual references remain nominal and do not create cyclic types.
rtg.variant.decl @VariantLeft { ToRight: !rtg.variant<@VariantRight> }
rtg.variant.decl @VariantRight { ToLeft: !rtg.variant<@VariantLeft> }

func.func @nullary() -> !rtg.variant<@Option> {
  %none = rtg.variant_create None() : () -> !rtg.variant<@Option>
  func.return %none : !rtg.variant<@Option>
}

rtg.struct.decl @Payload { value: index, valid: i1 }
rtg.variant.decl @PayloadVariant { "payload-value": !rtg.struct<@Payload> }

// Constructor labels are declaration-local strings, not symbol references.
func.func @quoted_constructor_label(%payload: !rtg.struct<@Payload>)
    -> !rtg.variant<@PayloadVariant> {
  %value = rtg.variant_create "payload-value"(%payload) : (!rtg.struct<@Payload>) -> !rtg.variant<@PayloadVariant>
  rtg.match %value : !rtg.variant<@PayloadVariant> {
    case "payload-value"(%matched: !rtg.struct<@Payload>) {
      rtg.yield
    }
  }
  func.return %value : !rtg.variant<@PayloadVariant>
}

// Match arms use constructor labels directly, with the declared payload type.
func.func @match_payload(%value: !rtg.variant<@Option>) -> index {
  %result = rtg.match %value : !rtg.variant<@Option> -> index {
    case None(%unit: !rtg.tuple) {
      %zero = index.constant 0
      rtg.yield %zero : index
    }
    case Some(%payload: index) {
      rtg.yield %payload : index
    }
  }
  func.return %result : index
}

// CHECK: rtg.variant.decl @PayloadVariant {
// CHECK-NEXT:   "payload-value": !rtg.struct<@Payload>
