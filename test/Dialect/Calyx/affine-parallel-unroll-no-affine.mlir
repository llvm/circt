// RUN: circt-opt --affine-parallel-unroll %s | FileCheck %s

// CHECK-LABEL: func.func @no_affine
// CHECK-NEXT:    return
func.func @no_affine() {
  return
}
