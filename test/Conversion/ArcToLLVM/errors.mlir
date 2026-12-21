// RUN: circt-opt %s --lower-arc-to-llvm --split-input-file --verify-diagnostics

arc.model @Foo io !hw.modty<> storageBytes 16 {
^bb0(%arg0: !arc.storage):
}

func.func @InstantiateWithoutRuntime() -> i64 {
  // expected-error @below {{failed to legalize operation 'arc.sim.instantiate'}}
  %0 = arc.sim.instantiate @Foo as %model {
  }
  return %0 : i64
}

// -----

func.func @InstantiateNonArcModel() -> i64 {
  // expected-error @below {{failed to legalize operation 'arc.sim.instantiate'}}
  %0 = arc.sim.instantiate @Foo as %model {
  }
  return %0 : i64
}

hw.module @Foo() {}
