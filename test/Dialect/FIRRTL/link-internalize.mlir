// RUN: circt-opt %s --firrtl-link-circuits="base-circuit=A internalize=true" | FileCheck %s

// Internalizing makes the public modules of other circuits private.
// CHECK-LABEL: firrtl.circuit "A"
// CHECK:         firrtl.module @A()
// CHECK:         firrtl.module private @B()
// CHECK-NOT:     firrtl.extmodule

firrtl.circuit "A" {
  firrtl.extmodule @B()
  firrtl.module @A() {
    firrtl.instance b @B()
  }
}

firrtl.circuit "B" {
  firrtl.module @B() {}
}
