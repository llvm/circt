// RUN: arcilator --run %s --jit-entry=entry --args=0x10,0x1234567890ABCDEF1234567890ABC | FileCheck --match-full-lines %s
// RUN: arcilator --run %s --jit-entry=entry --args=0x10,0x42 | FileCheck --match-full-lines --check-prefix=SMALL %s
// REQUIRES: arcilator-jit

module {
  func.func @entry(%arg0: i32, %arg1: i116) {
    // CHECK: arg0 = 00000010
    // SMALL: arg0 = 00000010
    arc.sim.emit "arg0", %arg0 : i32
    // CHECK: arg1 = 1234567890abcdef1234567890abc
    // SMALL: arg1 = 00000000000000000000000000042
    arc.sim.emit "arg1", %arg1 : i116
    return
  }
}
