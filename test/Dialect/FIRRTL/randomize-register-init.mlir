// RUN: circt-opt --pass-pipeline='builtin.module(firrtl.circuit(firrtl.module(firrtl-randomize-register-init)))' %s | FileCheck %s

firrtl.circuit "TypeAlias" {
  // Registers whose type is a type alias get the width of the aliased type.
  // CHECK-LABEL: firrtl.module @TypeAlias
  firrtl.module @TypeAlias(in %clock: !firrtl.clock, in %reset: !firrtl.uint<1>) {
    // CHECK: %a = firrtl.reg {{.*}}firrtl.random_init_start = 0 : ui64
    %a = firrtl.reg %clock : !firrtl.clock, !firrtl.alias<U, uint<8>>
    // CHECK: %b = firrtl.reg {{.*}}firrtl.random_init_start = 8 : ui64
    %b = firrtl.reg %clock : !firrtl.clock, !firrtl.alias<V, alias<U, uint<8>>>
    // CHECK: %c = firrtl.reg {{.*}}firrtl.random_init_start = 16 : ui64
    %c = firrtl.reg %clock : !firrtl.clock, !firrtl.alias<B, bundle<x: uint<3>, y: alias<U, uint<8>>>>
    // CHECK: %d = firrtl.reg {{.*}}firrtl.random_init_start = 27 : ui64
    %d = firrtl.reg %clock : !firrtl.clock, !firrtl.vector<alias<U, uint<8>>, 2>
    // CHECK: %e = firrtl.regreset {{.*}}firrtl.random_init_start = 43 : ui64
    %c0 = firrtl.aggregateconstant [0, 0] : !firrtl.vector<uint<8>, 2>
    %e = firrtl.regreset %clock, %reset, %c0 : !firrtl.clock, !firrtl.uint<1>, !firrtl.vector<uint<8>, 2>, !firrtl.alias<W, vector<uint<8>, 2>>
    // CHECK: %f = firrtl.reg {{.*}}firrtl.random_init_start = 59 : ui64
    %f = firrtl.reg %clock : !firrtl.clock, !firrtl.uint<1>
  }
}
