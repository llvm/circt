// RUN: circt-opt %s -split-input-file -verify-diagnostics

firrtl.circuit "Top" {
  firrtl.module @Top() {
    // expected-error @below {{has non-local target}}
    %p = firrtl.local_path reference <@Child::@other>
  }
  firrtl.module private @Child(in %in: !firrtl.uint<1> sym @other) {}
}

// -----

firrtl.circuit "Top" {
  firrtl.module @Top() {
    // expected-error @below {{has target that cannot be resolved: #hw.innerNameRef<@Top::@missing>}}
    %p = firrtl.local_path reference <@Top::@missing>
  }
}

// -----

firrtl.circuit "Top" {
  firrtl.module @Top(in %in: !firrtl.path sym @prop) {
    // expected-error @below {{cannot target non-hardware type '!firrtl.path'}}
    %p = firrtl.local_path reference <@Top::@prop>
  }
}

// -----

firrtl.circuit "Top" {
  firrtl.module @Top(in %in: !firrtl.bundle<a: uint<1>> sym @agg) {
    // expected-error @below {{cannot target aggregate type '!firrtl.bundle<a: uint<1>>'}}
    %p = firrtl.local_path reference <@Top::@agg>
  }
}

// -----

firrtl.circuit "Top" {
  firrtl.module @Top(in %in: !firrtl.uint<1> sym @sig) {
    // expected-error @below {{expected string or keyword containing one of the following enum values for attribute 'targetKind'}}
    %p = firrtl.local_path <@Top::@sig>
  }
}

// -----

firrtl.circuit "Top" {
  firrtl.module @Top(in %in: !firrtl.uint<1> sym @sig) {}
  firrtl.class @Class() {
    // expected-error @below {{expects ancestor op 'firrtl.module'}}
    %p = firrtl.local_path reference <@Top::@sig>
  }
}
