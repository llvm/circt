// RUN: circt-opt %s --arc-lower-context-ops | FileCheck %s

// CHECK: [[CTX:%.+]] = arc.inferred_context
// CHECK-NEXT: [[TIME_INT:%.+]] = arc.current_time [[CTX]]
// CHECK-NEXT: llhd.int_to_time [[TIME_INT]]
%0 = llhd.current_time
