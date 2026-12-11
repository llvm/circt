// RUN: circt-opt %s --arc-lower-context-ops | FileCheck %s

// CHECK: [[CTX:%.+]] = arc.inferred_context
// CHECK-NEXT: [[TIME_INT:%.+]] = arc.current_time [[CTX]]
// CHECK-NEXT: llhd.int_to_time [[TIME_INT]]
%0 = llhd.current_time

// CHECK-NEXT: [[CTX:%.+]] = arc.inferred_context
// CHECK-NEXT: arc.terminate [[CTX]], false
sim.terminate failure, verbose

// CHECK-NEXT: [[CTX:%.+]] = arc.inferred_context
// CHECK-NEXT: arc.terminate [[CTX]], true
sim.terminate success, quiet
