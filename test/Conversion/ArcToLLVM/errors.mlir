// RUN: circt-opt %s --lower-arc-to-llvm --split-input-file --verify-diagnostics

func.func @StepOutsideInstantiate(%model: !arc.sim.instance<@Foo>) {
  // expected-error @below {{failed to legalize operation 'arc.sim.step'}}
  arc.sim.step %model : !arc.sim.instance<@Foo>
  return
}

hw.module @Foo() {}

// -----

arc.model @Foo io !hw.modty<> storageBytes 16 {
^bb0(%arg0: !arc.storage):
}

func.func @StepWithoutEval() {
  arc.sim.instantiate @Foo as %model {
    // expected-error @below {{failed to legalize operation 'arc.sim.step'}}
    arc.sim.step %model : !arc.sim.instance<@Foo>
  }
  return
}

// -----

func.func @InstantiateNonArcModel() {
  // expected-error @below {{failed to legalize operation 'arc.sim.instantiate'}}
  arc.sim.instantiate @Foo as %model {
  }
  return
}

hw.module @Foo() {}
