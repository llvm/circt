// RUN: circt-opt %s --arc-extract-model-functions --split-input-file --verify-diagnostics

arc.model @NonPureExternalValue io !hw.modty<> {
^bb0(%arg0: !arc.storage):
  %0 = arc.as_context %arg0 : !arc.storage
  // expected-note @below {{external value defined here:}}
  %1 = arc.current_time %0
  // expected-error @below {{region uses external value}}
  // expected-note @below {{only pure external values can be used}}
  arc.initial {
    %2 = comb.add %1, %1 : i64
  }
}

// -----

func.func private @Victim(!arc.storage)

// expected-warning @below {{Existing model initializer 'Victim' will be overridden.}}
// expected-warning @below {{Existing model finalizer 'Victim' will be overridden.}}
// expected-warning @below {{Existing model eval function 'Victim' will be overridden.}}
arc.model @ExistingFunctions io !hw.modty<> initializer @Victim eval @Victim finalizer @Victim {
^bb0(%arg0: !arc.storage):
  arc.initial {}
  arc.final {}
}

// -----

// expected-error @below {{op containing multiple InitialOps is currently unsupported.}}
// expected-error @below {{op containing multiple FinalOps is currently unsupported.}}
arc.model @MultiInitAndPassThrough io !hw.modty<> {
^bb0(%arg0: !arc.storage):
  // expected-note @below {{Conflicting InitialOp:}}
  arc.initial {}
  // expected-note @below {{Conflicting FinalOp:}}
  arc.final {}
  // expected-note @below {{Conflicting InitialOp:}}
  arc.initial {}
  // expected-note @below {{Conflicting FinalOp:}}
  arc.final {}
}


// -----

arc.model @UnallocatedStateEval io !hw.modty<> {
^bb0(%arg0: !arc.storage):
  // expected-error @below {{has uses; run state allocation before extracting model functions}}
  %0 = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i1>
  %1 = arc.state_read %0 : <i1>
}

// -----

arc.model @UnallocatedStateInitial io !hw.modty<> {
^bb0(%arg0: !arc.storage):
  // expected-error @below {{has uses; run state allocation before extracting model functions}}
  %0 = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i1>
  arc.initial {
    %1 = arc.state_read %0 : <i1>
  }
}

// -----

arc.model @UnallocatedStateFinal io !hw.modty<> {
^bb0(%arg0: !arc.storage):
  // expected-error @below {{has uses; run state allocation before extracting model functions}}
  %0 = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i1>
  arc.final {
    %1 = arc.state_read %0 : <i1>
  }
}
