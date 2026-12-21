// RUN: circt-opt %s --lower-arc-to-llvm | FileCheck %s

// CHECK-LABEL: llvm.func @Types(
// CHECK-SAME:    %arg0: !llvm.ptr
// CHECK-SAME:    %arg1: !llvm.ptr
// CHECK-SAME:    %arg2: !llvm.ptr
// CHECK-SAME:    %arg3: i64
// CHECK-SAME:  ) -> !llvm.struct<(
// CHECK-SAME:    ptr
// CHECK-SAME:    ptr
// CHECK-SAME:    ptr
// CHECK-SAME:    i64
// CHECK-SAME:  )> {
func.func @Types(
  %arg0: !arc.storage,
  %arg1: !arc.state<i1>,
  %arg2: !arc.memory<4 x i7, i2>,
  %arg3: !llhd.time
) -> (
  !arc.storage,
  !arc.state<i1>,
  !arc.memory<4 x i7, i2>,
  !llhd.time
) {
  return %arg0, %arg1, %arg2, %arg3 : !arc.storage, !arc.state<i1>, !arc.memory<4 x i7, i2>, !llhd.time
  // CHECK: llvm.return
  // CHECK-SAME: !llvm.struct<(ptr, ptr, ptr, i64)>
}
// CHECK-NEXT: }

// CHECK-LABEL: llvm.func @StorageTypes(
// CHECK-SAME:    %arg0: !llvm.ptr
// CHECK-SAME:  ) -> !llvm.struct<(
// CHECK-SAME:    ptr
// CHECK-SAME:    ptr
// CHECK-SAME:  )> {
func.func @StorageTypes(%arg0: !arc.storage) -> (!arc.state<i1>, !arc.memory<4 x i1, i2>) {
  %0 = arc.storage.get %arg0[42] : !arc.storage -> !arc.state<i1>
  // CHECK-NEXT: [[OFFSET:%.+]] = llvm.mlir.constant(42 :
  // CHECK-NEXT: [[PTR:%.+]] = llvm.getelementptr %arg0[[[OFFSET]]]
  %1 = arc.storage.get %arg0[43] : !arc.storage -> !arc.memory<4 x i1, i2>
  // CHECK-NEXT: [[OFFSET:%.+]] = llvm.mlir.constant(43 :
  // CHECK-NEXT: [[PTR:%.+]] = llvm.getelementptr %arg0[[[OFFSET]]]
  return %0, %1 : !arc.state<i1>, !arc.memory<4 x i1, i2>
  // CHECK: llvm.return
}
// CHECK-NEXT: }

// CHECK-LABEL: llvm.func @StateAllocation(
// CHECK-SAME:    %arg0: !llvm.ptr) {
func.func @StateAllocation(%arg0: !arc.storage) {
  arc.root_input "a", %arg0 {offset = 0} : (!arc.storage) -> !arc.state<i1>
  // CHECK-NEXT: [[PTR:%.+]] = llvm.getelementptr %arg0[0]
  arc.root_output "b", %arg0 {offset = 1} : (!arc.storage) -> !arc.state<i2>
  // CHECK-NEXT: [[PTR:%.+]] = llvm.getelementptr %arg0[1]
  arc.alloc_state %arg0 {offset = 2} : (!arc.storage) -> !arc.state<i3>
  // CHECK-NEXT: [[PTR:%.+]] = llvm.getelementptr %arg0[2]
  arc.alloc_memory %arg0 {offset = 3, stride = 1} : (!arc.storage) -> !arc.memory<4 x i1, i2>
  // CHECK-NEXT: [[PTR:%.+]] = llvm.getelementptr %arg0[3]
  return
  // CHECK-NEXT: llvm.return
}
// CHECK-NEXT: }

// CHECK-LABEL: llvm.func @ContextStateOffset(
// CHECK-SAME:    %arg0: !llvm.ptr
// CHECK-SAME:  ) -> !llvm.struct<(
// CHECK-SAME:    ptr
// CHECK-SAME:    ptr
// CHECK-SAME:  )> {
func.func @ContextStateOffset(%arg0: !arc.context) -> (!arc.state<i1>, !arc.memory<4 x i1, i2>) {
  %0 = arc.context.state_offset %arg0[42] : !arc.state<i1>
  // CHECK-NEXT: [[PTR:%.+]] = llvm.getelementptr %arg0[66]
  %1 = arc.context.state_offset %arg0[43] : !arc.memory<4 x i1, i2>
  // CHECK-NEXT: [[PTR:%.+]] = llvm.getelementptr %arg0[67]
  return %0, %1 : !arc.state<i1>, !arc.memory<4 x i1, i2>
  // CHECK: llvm.return
}
// CHECK-NEXT: }

// CHECK-LABEL: llvm.func @StateUpdates(
// CHECK-SAME:    %arg0: !llvm.ptr) {
func.func @StateUpdates(%arg0: !arc.storage) {
  %0 = arc.alloc_state %arg0 {offset = 0} : (!arc.storage) -> !arc.state<i1>
  // CHECK-NEXT: [[PTR:%.+]] = llvm.getelementptr %arg0[0]
  %1 = arc.state_read %0 : <i1>
  // CHECK-NEXT: [[LOAD:%.+]] = llvm.load [[PTR]] : !llvm.ptr -> i1
  arc.state_write %0 = %1 : <i1>
  // CHECK-NEXT: llvm.store [[LOAD]], [[PTR]] : i1, !llvm.ptr
  return
  // CHECK-NEXT: llvm.return
}
// CHECK-NEXT: }

// CHECK-LABEL: llvm.func @MemoryUpdates(
// CHECK-SAME:    %arg0: !llvm.ptr, %arg1: i1) {
func.func @MemoryUpdates(%arg0: !arc.storage, %enable: i1) {
  %0 = arc.alloc_memory %arg0 {offset = 0, stride = 6} : (!arc.storage) -> !arc.memory<4 x i42, i19>
  // CHECK-NEXT: [[PTR:%.+]] = llvm.getelementptr %arg0[0]

  %clk = hw.constant true
  %c3_i19 = hw.constant 3 : i19
  // CHECK-NEXT: llvm.mlir.constant(true
  // CHECK-NEXT: [[THREE:%.+]] = llvm.mlir.constant(3

  %1 = arc.memory_read %0[%c3_i19] : <4 x i42, i19>
  %2 = arith.addi %1, %1 : i42
  // CHECK-NEXT:   [[ADDR:%.+]] = llvm.zext [[THREE]] : i19 to i20
  // CHECK-NEXT:   [[FOUR:%.+]] = llvm.mlir.constant(4
  // CHECK-NEXT:   [[INBOUNDS:%.+]] = llvm.icmp "ult" [[ADDR]], [[FOUR]]
  // CHECK-NEXT:   [[GEP:%.+]] = llvm.getelementptr [[PTR]][[[ADDR]]] : (!llvm.ptr, i20) -> !llvm.ptr, i64
  // CHECK-NEXT:   llvm.cond_br [[INBOUNDS]], [[BB_LOAD:\^.+]], [[BB_SKIP:\^.+]]
  // CHECK-NEXT: [[BB_LOAD]]:
  // CHECK-NEXT:   [[TMP:%.+]] = llvm.load [[GEP]] : !llvm.ptr -> i42
  // CHECK-NEXT:   llvm.br [[BB_RESUME:\^.+]]([[TMP]] : i42)
  // CHECK-NEXT: [[BB_SKIP]]:
  // CHECK-NEXT:   [[TMP:%.+]] = llvm.mlir.constant
  // CHECK-NEXT:   llvm.br [[BB_RESUME:\^.+]]([[TMP]] : i42)
  // CHECK-NEXT: [[BB_RESUME]]([[LOADED:%.+]]: i42):
  // CHECK:        [[ADDED:%.+]] = llvm.add [[LOADED]], [[LOADED]]

  arc.memory_write %0[%c3_i19], %2 : <4 x i42, i19>
  // CHECK-NEXT:   [[ADDR:%.+]] = llvm.zext [[THREE]] : i19 to i20
  // CHECK-NEXT:   [[FOUR:%.+]] = llvm.mlir.constant(4
  // CHECK-NEXT:   [[INBOUNDS:%.+]] = llvm.icmp "ult" [[ADDR]], [[FOUR]]
  // CHECK-NEXT:   [[GEP:%.+]] = llvm.getelementptr [[PTR]][[[ADDR]]] : (!llvm.ptr, i20) -> !llvm.ptr, i64
  // CHECK-NEXT:   llvm.cond_br [[INBOUNDS]], [[BB_STORE:\^.+]], [[BB_RESUME:\^.+]]
  // CHECK-NEXT: [[BB_STORE]]:
  // CHECK-NEXT:   llvm.store [[ADDED]], [[GEP]] : i42, !llvm.ptr
  // CHECK-NEXT:   llvm.br [[BB_RESUME]]
  // CHECK-NEXT: [[BB_RESUME]]:
  return
  // CHECK-NEXT:   llvm.return
}
// CHECK-NEXT: }

// CHECK-LABEL: llvm.func @zeroCount(
func.func @zeroCount(%arg0 : i32) {
  // CHECK-NEXT: "llvm.intr.ctlz"(%arg0) <{is_zero_poison = true}> : (i32) -> i32
  %0 = arc.zero_count leading %arg0  : i32
  // CHECK-NEXT: "llvm.intr.cttz"(%arg0) <{is_zero_poison = true}> : (i32) -> i32
  %1 = arc.zero_count trailing %arg0  : i32
  return
}

// FIXME: this does not really belong here, but there is no better place either.
// CHECK-LABEL: llvm.func @lowerCombParity(
func.func @lowerCombParity(%arg0: i32) -> i1 {
  // CHECK: %[[CNT:.*]] = llvm.intr.ctpop(%arg0) : (i32) -> i32
  // CHECK: llvm.trunc %[[CNT]] : i32 to i1
  %0 = comb.parity %arg0 : i32

  return %0 : i1
}

// CHECK-LABEL: llvm.func @funcCallOp(
func.func @funcCallOp(%arg0: i32) -> (i32, i32) {
  // CHECK-NEXT: [[V0:%.+]] = llvm.call @dummyFuncCallee(%arg0) : (i32) -> !llvm.struct<(i32, i32)>
  // CHECK-NEXT: [[V1:%.+]] = llvm.extractvalue [[V0]][0] : !llvm.struct<(i32, i32)>
  // CHECK-NEXT: [[V2:%.+]] = llvm.extractvalue [[V0]][1] : !llvm.struct<(i32, i32)>
  %0:2 = func.call @dummyFuncCallee(%arg0) : (i32) -> (i32, i32)
  // CHECK-NEXT: [[V3:%.+]] = llvm.mlir.poison : !llvm.struct<(i32, i32)>
  // CHECK-NEXT: [[V4:%.+]] = llvm.insertvalue [[V1]], [[V3]][0] : !llvm.struct<(i32, i32)>
  // CHECK-NEXT: [[V5:%.+]] = llvm.insertvalue [[V2]], [[V4]][1] : !llvm.struct<(i32, i32)>
  // CHECK-NEXT: llvm.return [[V5]] :
  func.return %0#0, %0#1 : i32, i32
}
func.func @dummyFuncCallee(%arg0: i32) -> (i32, i32) {
  func.return %arg0, %arg0 : i32, i32
}

func.func @seqClocks(%clk1: !seq.clock, %clk2: !seq.clock) -> !seq.clock {
  %0 = seq.from_clock %clk1
  %1 = seq.from_clock %clk2
  %2 = arith.xori %0, %1 : i1
  %3 = seq.to_clock %2
  %4 = seq.clock_inv %3
  %5 = seq.clock_gate %4, %0
  return %5 : !seq.clock
}
// CHECK-LABEL: llvm.func @seqClocks
//  CHECK-SAME: ([[CLK1:%.+]]: i1, [[CLK2:%.+]]: i1)
//       CHECK: [[RES:%.+]] = llvm.xor [[CLK1]], [[CLK2]]
//       CHECK: [[TRUE:%.+]] = llvm.mlir.constant(true) : i1
//       CHECK: [[RES1:%.+]] = llvm.xor [[RES]], [[TRUE]] : i1
//       CHECK: [[RES2:%.+]] = llvm.and [[RES1]], [[CLK1]] : i1
//       CHECK: llvm.return [[RES2]] : i1

// CHECK-LABEL: llvm.func @ReadAggregates(
// CHECK-SAME: %arg0: !llvm.ptr
// CHECK-SAME: %arg1: !llvm.ptr
func.func @ReadAggregates(%arg0: !arc.state<!hw.struct<a: i1, b: i1>>, %arg1: !arc.state<!hw.array<4xi1>>) {
  // CHECK: llvm.load %arg0 : !llvm.ptr -> !llvm.struct<(i1, i1)>
  // CHECK: llvm.load %arg1 : !llvm.ptr -> !llvm.array<4 x i1>
  arc.state_read %arg0 : <!hw.struct<a: i1, b: i1>>
  arc.state_read %arg1 : <!hw.array<4xi1>>
  return
}

// CHECK-LABEL: llvm.func @WriteStruct(
// CHECK-SAME: %arg0: !llvm.ptr
// CHECK-SAME: %arg1: !llvm.struct<(i1, i1)>
func.func @WriteStruct(%arg0: !arc.state<!hw.struct<a: i1, b: i1>>, %arg1: !hw.struct<a: i1, b: i1>) {
  // CHECK: [[CONST:%.+]] = llvm.load {{%.+}} : !llvm.ptr -> !llvm.struct<(i1, i1)>
  %0 = hw.aggregate_constant [false, false] : !hw.struct<a: i1, b: i1>
  // CHECK: llvm.store [[CONST]], %arg0 : !llvm.struct<(i1, i1)>, !llvm.ptr
  // CHECK: llvm.store %arg1, %arg0 : !llvm.struct<(i1, i1)>, !llvm.ptr
  arc.state_write %arg0 = %0 : <!hw.struct<a: i1, b: i1>>
  arc.state_write %arg0 = %arg1 : <!hw.struct<a: i1, b: i1>>
  return
}

// CHECK-LABEL: llvm.func @WriteArray(
// CHECK-SAME: %arg0: !llvm.ptr
// CHECK-SAME: %arg1: !llvm.array<4 x i1>
func.func @WriteArray(%arg0: !arc.state<!hw.array<4xi1>>, %arg1: !hw.array<4xi1>) {
  // CHECK: [[CONST:%.+]] = llvm.load {{%.+}} : !llvm.ptr -> !llvm.array<4 x i1>
  %0 = hw.aggregate_constant [false, false, false, false] : !hw.array<4xi1>
  // CHECK: llvm.store [[CONST]], %arg0 : !llvm.array<4 x i1>, !llvm.ptr
  // CHECK: llvm.store %arg1, %arg0 : !llvm.array<4 x i1>, !llvm.ptr
  arc.state_write %arg0 = %0 : <!hw.array<4xi1>>
  arc.state_write %arg0 = %arg1 : <!hw.array<4xi1>>
  return
}

// CHECK-LABEL: llvm.func @ExecuteEmpty
func.func @ExecuteEmpty() {
  // CHECK-NEXT: llvm.br [[BB:\^.+]]
  // CHECK-NEXT: [[BB]]:
  arc.execute {
    // CHECK-NEXT: llvm.br [[BB:\^.+]]
    arc.output
  }
  // CHECK-NEXT: [[BB]]:
  // CHECK-NEXT: llvm.return
  return
}

// CHECK-LABEL: llvm.func @ExecuteWithOperandsAndResults
func.func @ExecuteWithOperandsAndResults(%arg0: i42, %arg1: !hw.array<4xi19>, %arg2: !arc.storage) {
  // CHECK-NEXT: llvm.br [[BB:\^.+]](%arg0, %arg1, %arg2 : i42, !llvm.array<4 x i19>, !llvm.ptr)
  // CHECK-NEXT: [[BB]]([[ARG0:%.+]]: i42, [[ARG1:%.+]]: !llvm.array<4 x i19>, [[ARG2:%.+]]: !llvm.ptr):
  %4:3 = arc.execute (%arg0, %arg1, %arg2 : i42, !hw.array<4xi19>, !arc.storage) -> (i42, !hw.array<4xi19>, !arc.storage) {
  ^bb0(%0: i42, %1: !hw.array<4xi19>, %2: !arc.storage):
    // CHECK-NEXT: llvm.br [[BB:\^.+]]([[ARG2]] : !llvm.ptr)
    cf.br ^bb1(%2 : !arc.storage)
  ^bb1(%3: !arc.storage):
    // CHECK-NEXT: [[BB]]([[ARG2:%.+]]: !llvm.ptr):
    // CHECK-NEXT: llvm.br [[BB:\^.+]]([[ARG0]], [[ARG1]], [[ARG2]] : i42, !llvm.array<4 x i19>, !llvm.ptr)
    arc.output %0, %1, %3 : i42, !hw.array<4xi19>, !arc.storage
  }
  // CHECK-NEXT: [[BB]]([[ARG0:%.+]]: i42, [[ARG1:%.+]]: !llvm.array<4 x i19>, [[ARG2:%.+]]: !llvm.ptr):
  // CHECK-NEXT: llvm.call @Dummy([[ARG0:%.+]], [[ARG1:%.+]], [[ARG2:%.+]]) : (i42, !llvm.array<4 x i19>, !llvm.ptr) -> ()
  call @Dummy(%4#0, %4#1, %4#2) : (i42, !hw.array<4xi19>, !arc.storage) -> ()
  // CHECK-NEXT: llvm.return
  return
}

// CHECK-LABEL: @issue9171
func.func @issue9171(%arg0: !arc.state<!hw.array<4xi1>>, %idx: i2) -> (i1) {

  // Load the array from memory
  // CHECK-NEXT: [[ARRLD:%.+]]  = llvm.load %arg0 : !llvm.ptr -> !llvm.array<4 x i1>
  // CHECK-NEXT: [[CCLTH:%.+]]  = builtin.unrealized_conversion_cast [[ARRLD]]
  // CHECK-NEXT: [[CCHTL:%.+]]  = builtin.unrealized_conversion_cast [[CCLTH]]

  // Spill the array value on the stack
  // CHECK-NEXT: [[CST1:%.+]]   = llvm.mlir.constant(1 : i32) : i32
  // CHECK-NEXT: [[ALLOCA:%.+]] = llvm.alloca [[CST1]] x !llvm.array<4 x i1>
  // CHECK-NEXT: llvm.store [[CCHTL]], [[ALLOCA]] : !llvm.array<4 x i1>, !llvm.ptr

  // Write the new value to memory
  // CHECK:      [[CPTR:%.+]]   = llvm.mlir.addressof
  // CHECK-NEXT: [[CARR:%.+]]   = llvm.load [[CPTR]] : !llvm.ptr -> !llvm.array<4 x i1>
  // CHECK-NEXT: llvm.store [[CARR]], %arg0 : !llvm.array<4 x i1>, !llvm.ptr

  // Load saved value from the stack
  // CHECK-NEXT: [[IDX:%.+]]    = llvm.zext %arg1 : i2 to i3
  // CHECK-NEXT: [[GPTR:%.+]]   = llvm.getelementptr [[ALLOCA]][0, [[IDX]]]
  // CHECK-NEXT: [[LD:%.+]]     = llvm.load [[GPTR]]
  // CHECK-NEXT: llvm.return [[LD]] : i1

  %pre = arc.state_read %arg0 : <!hw.array<4xi1>>
  %cst = hw.aggregate_constant [false, true, true, false] : !hw.array<4xi1>
  arc.state_write %arg0 = %cst : <!hw.array<4xi1>>
  %get = hw.array_get %pre[%idx] : !hw.array<4xi1>, i2
  return %get : i1
}

// CHECK-LABEL: llvm.mlir.global
// CHECK-SAME:  internal constant @[[NAMESYM:.+]]("fooModelName\00")
// CHECK:  llvm.mlir.global external @arcRuntimeModel_fooModelSym() {addr_space = 0 : i32} : !llvm.struct<(i64, i64, ptr, ptr, ptr, ptr, ptr)> {
// CHECK:    [[VERSION:%.+]] = llvm.mlir.constant({{.+}} : i64) : i64
// CHECK:    [[NUM_BYTES:%.+]] = llvm.mlir.constant(1234567 : i64) : i64
// CHECK:    [[NAME:%.+]] = llvm.mlir.addressof @[[NAMESYM]] : !llvm.ptr
// CHECK:    [[TRACE_INFO:%.+]] = llvm.mlir.zero : !llvm.ptr
// CHECK:    [[INFO0:%.+]] = llvm.mlir.poison : !llvm.struct<(i64, i64, ptr, ptr, ptr, ptr, ptr)>
// CHECK:    [[INFO1:%.+]] = llvm.insertvalue [[VERSION]], [[INFO0]][0]
// CHECK:    [[INFO2:%.+]] = llvm.insertvalue [[NUM_BYTES]], [[INFO1]][1]
// CHECK:    [[INFO3:%.+]] = llvm.insertvalue [[NAME]], [[INFO2]][2]
// CHECK:    [[INFO4:%.+]] = llvm.insertvalue [[TRACE_INFO]], [[INFO3]][3]
// CHECK:    [[INITIAL_FN:%.+]] = llvm.mlir.addressof @fooModelInit : !llvm.ptr
// CHECK:    [[INFO5:%.+]] = llvm.insertvalue [[INITIAL_FN]], [[INFO4]][4]
// CHECK:    [[EVAL_FN:%.+]] = llvm.mlir.addressof @fooModelEval : !llvm.ptr
// CHECK:    [[INFO6:%.+]] = llvm.insertvalue [[EVAL_FN]], [[INFO5]][5]
// CHECK:    [[FINAL_FN:%.+]] = llvm.mlir.zero : !llvm.ptr
// CHECK:    [[INFO7:%.+]] = llvm.insertvalue [[FINAL_FN]], [[INFO6]][6]
// CHECK:    llvm.return [[INFO7]]
// CHECK:  }

arc.runtime.model @arcRuntimeModel_fooModelSym "fooModelName" numStateBytes 1234567 initial @fooModelInit eval @fooModelEval

func.func private @fooModelInit(!arc.storage)
func.func private @fooModelEval(!arc.storage)

func.func private @Dummy(%arg0: i42, %arg1: !hw.array<4xi19>, %arg2: !arc.storage)


// CHECK-LABEL: llvm.func @Time
// CHECK-SAME: (%arg0: !llvm.ptr)
// CHECK-SAME: -> !llvm.struct<(i64, i64, i64)>
func.func @Time(%arg0: !arc.storage) -> (i64, !llhd.time, i64) {
  // The context is the same pointer as the storage, so it folds away.
  // CHECK-NEXT: [[TIME:%.+]] = llvm.load %arg0 : !llvm.ptr -> i64
  // CHECK-NOT: int_to_time
  // CHECK-NOT: time_to_int
  %ctx = arc.as_context %arg0 : !arc.storage
  %0 = arc.current_time %ctx
  %1 = llhd.int_to_time %0
  %2 = llhd.time_to_int %1
  // CHECK-NEXT: [[TMP1:%.+]] = llvm.mlir.poison : !llvm.struct<(i64, i64, i64)>
  // CHECK-NEXT: [[TMP2:%.+]] = llvm.insertvalue [[TIME]], [[TMP1]][0]
  // CHECK-NEXT: [[TMP3:%.+]] = llvm.insertvalue [[TIME]], [[TMP2]][1]
  // CHECK-NEXT: [[TMP4:%.+]] = llvm.insertvalue [[TIME]], [[TMP3]][2]
  // CHECK-NEXT: llvm.return [[TMP4]]
  return %0, %1, %2 : i64, !llhd.time, i64
}


// CHECK-LABEL: llvm.func @ConstantTime
// CHECK-SAME: -> !llvm.struct<(i64, i64, i64)>
func.func @ConstantTime() -> (!llhd.time, !llhd.time, !llhd.time) {
  // CHECK-DAG: llvm.mlir.constant(42 : i64) : i64
  // CHECK-DAG: llvm.mlir.constant(7000 : i64) : i64
  // CHECK-DAG: llvm.mlir.constant(10000000 : i64) : i64
  %0 = llhd.constant_time <42fs, 0d>
  %1 = llhd.constant_time <7ps, 0d>
  %2 = llhd.constant_time <10ns, 0d>
  return %0, %1, %2 : !llhd.time, !llhd.time, !llhd.time
}


// CHECK-LABEL: llvm.func @NextWakeup
// CHECK-SAME: (%[[STATE:.*]]: !llvm.ptr, %[[T:.*]]: i64)
func.func @NextWakeup(%state: !arc.storage, %t: i64) -> i64 {
  %ctx = arc.as_context %state : !arc.storage
  // CHECK-NEXT: %[[WGEP:.*]] = llvm.getelementptr %[[STATE]][16] : (!llvm.ptr) -> !llvm.ptr, i8
  // CHECK-NEXT: llvm.store %[[T]], %[[WGEP]] : i64, !llvm.ptr
  arc.set_next_wakeup %ctx, %t
  // CHECK-NEXT: %[[RGEP:.*]] = llvm.getelementptr %[[STATE]][16] : (!llvm.ptr) -> !llvm.ptr, i8
  // CHECK-NEXT: %[[OUT:.*]] = llvm.load %[[RGEP]] : !llvm.ptr -> i64
  %0 = arc.get_next_wakeup %ctx
  // CHECK-NEXT: llvm.return %[[OUT]]
  return %0 : i64
}


// CHECK-LABEL: llvm.func @test_success_eval
// CHECK-SAME: (%[[STATE:.*]]: !llvm.ptr, %[[COND:.*]]: i1)
func.func @test_success_eval(%state: !arc.storage, %cond: i1) {
  %ctx = arc.as_context %state : !arc.storage
  // CHECK-NEXT: %[[GEP:.*]] = llvm.getelementptr %[[STATE]][8] : (!llvm.ptr) -> !llvm.ptr, i8
  // CHECK-NEXT: %[[VAL:.*]] = llvm.mlir.constant(1 : i8) : i8
  // CHECK-NEXT: llvm.store %[[VAL]], %[[GEP]] : i8, !llvm.ptr
  // CHECK-NEXT: llvm.return
  arc.terminate %ctx, true
  return
}

// CHECK-LABEL: llvm.func @test_failure_eval
// CHECK-SAME: (%[[STATE:.*]]: !llvm.ptr, %[[COND:.*]]: i1)
func.func @test_failure_eval(%state: !arc.storage, %cond: i1) {
  %ctx = arc.as_context %state : !arc.storage
  // CHECK-NEXT: %[[GEP_FAIL:.*]] = llvm.getelementptr %[[STATE]][8] : (!llvm.ptr) -> !llvm.ptr, i8
  // CHECK-NEXT: %[[VAL_FAIL:.*]] = llvm.mlir.constant(2 : i8) : i8
  // CHECK-NEXT: llvm.store %[[VAL_FAIL]], %[[GEP_FAIL]] : i8, !llvm.ptr
  // CHECK-NEXT: llvm.return
  arc.terminate %ctx, false
  return
}

// The model is removed.
// CHECK-NOT: arc.model
arc.model @fooModelName io !hw.modty<> storageBytes 1234567 initial @fooModelInit eval @fooModelEval {
^bb0(%arg0: !arc.storage):
  arc.alloc_state %arg0 {offset = 16 : i32} : (!arc.storage) -> !arc.state<i42>
}

// Instances go through the runtime's lifecycle functions, which report the
// termination status.
// CHECK-LABEL: llvm.func @RuntimeInstance
func.func @RuntimeInstance() -> i64 {
  // CHECK:      [[STATE:%.+]] = llvm.call @arcRuntimeIR_allocInstance
  // CHECK-NEXT: llvm.call @arcRuntimeIR_initialize([[STATE]]) : (!llvm.ptr) -> i64
  // CHECK-NEXT: [[FINAL:%.+]] = llvm.call @arcRuntimeIR_finalize([[STATE]]) : (!llvm.ptr) -> i64
  // CHECK-NEXT: llvm.call @arcRuntimeIR_deleteInstance([[STATE]])
  // CHECK-NEXT: llvm.return [[FINAL]]
  %status = arc.sim.instantiate @fooModelName as %model runtime @arcRuntimeModel_fooModelSym() {
  }
  return %status : i64
}

// CHECK-LABEL: llvm.func @Step
// CHECK-SAME: ([[STATE:%.+]]: !llvm.ptr)
func.func @Step(%model: !arc.sim.instance<@fooModelName>) -> i64 {
  // CHECK-NEXT: [[STATUS:%.+]] = llvm.call @arcRuntimeIR_eval([[STATE]]) : (!llvm.ptr) -> i64
  // CHECK-NEXT: llvm.return [[STATUS]]
  %0 = arc.sim.step %model : !arc.sim.instance<@fooModelName>
  return %0 : i64
}

// CHECK-LABEL: llvm.func @Run
// CHECK-SAME: ([[STATE:%.+]]: !llvm.ptr)
func.func @Run(%model: !arc.sim.instance<@fooModelName>) -> i64 {
  // CHECK-NEXT: [[STATUS:%.+]] = llvm.call @arcRuntimeIR_run([[STATE]]) : (!llvm.ptr) -> i64
  // CHECK-NEXT: llvm.return [[STATUS]]
  %0 = arc.sim.run %model : !arc.sim.instance<@fooModelName>
  return %0 : i64
}

llvm.func @arcRuntimeIR_allocInstance(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
llvm.func @arcRuntimeIR_deleteInstance(!llvm.ptr)
llvm.func @arcRuntimeIR_initialize(!llvm.ptr) -> i64
llvm.func @arcRuntimeIR_eval(!llvm.ptr) -> i64
llvm.func @arcRuntimeIR_run(!llvm.ptr) -> i64
llvm.func @arcRuntimeIR_finalize(!llvm.ptr) -> i64
