// RUN: circt-opt %s --lower-arc-to-llvm | FileCheck %s

// CHECK: llvm.func @arcRuntimeIR_terminate(!llvm.ptr, i64) attributes {no_unwind, noreturn}

// CHECK-LABEL: llvm.func @test_success_eval
// CHECK-SAME: (%[[STATE:.*]]: !llvm.ptr)
func.func @test_success_eval(%state: !arc.storage) {
  %ctx = arc.as_context %state : !arc.storage
  // CHECK-NEXT: %[[VAL:.*]] = llvm.mlir.constant(1 : i64) : i64
  // CHECK-NEXT: llvm.call @arcRuntimeIR_terminate(%[[STATE]], %[[VAL]]) : (!llvm.ptr, i64) -> ()
  // CHECK-NEXT: llvm.return
  arc.terminate %ctx, true
  return
}

// CHECK-LABEL: llvm.func @test_failure_eval
// CHECK-SAME: (%[[STATE:.*]]: !llvm.ptr)
func.func @test_failure_eval(%state: !arc.storage) {
  %ctx = arc.as_context %state : !arc.storage
  // CHECK-NEXT: %[[VAL:.*]] = llvm.mlir.constant(2 : i64) : i64
  // CHECK-NEXT: llvm.call @arcRuntimeIR_terminate(%[[STATE]], %[[VAL]]) : (!llvm.ptr, i64) -> ()
  // CHECK-NEXT: llvm.return
  arc.terminate %ctx, false
  return
}
