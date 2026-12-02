// RUN: circt-translate %s --export-arc-model-info --split-input-file --verify-diagnostics

arc.model @Foo io !hw.modty<> storageBytes 42 {
^bb0(%arg0: !arc.context):
  // ignore unnamed
  arc.alloc_state : !arc.state<i1>
  // expected-error @below {{'arc.alloc_state' op without allocated offset}}
  arc.alloc_state {name = "foo"} : !arc.state<i1>
}

// -----
arc.model @Foo io !hw.modty<input foo : i1> storageBytes 42 {
^bb0(%arg0: !arc.context):
  // ignore unnamed
  arc.root_input "" : !arc.state<i1>
  // expected-error @below {{'arc.root_input' op without allocated offset}}
  arc.root_input "foo" : !arc.state<i1>
}

// -----
arc.model @Foo io !hw.modty<output foo : i1> storageBytes 42 {
^bb0(%arg0: !arc.context):
  // ignore unnamed
  arc.root_output "" : !arc.state<i1>
  // expected-error @below {{'arc.root_output' op without allocated offset}}
  arc.root_output "foo" : !arc.state<i1>
}

// -----
arc.model @Foo io !hw.modty<> storageBytes 42 {
^bb0(%arg0: !arc.context):
  // ignore unnamed
  arc.alloc_memory : !arc.memory<4 x i1, i2>
  // expected-error @below {{'arc.alloc_memory' op without allocated offset}}
  arc.alloc_memory {name = "foo"} : !arc.memory<4 x i1, i2>
}

// -----
arc.model @Foo io !hw.modty<> storageBytes 42 {
^bb0(%arg0: !arc.context):
  // expected-error @below {{'arc.alloc_memory' op without allocated stride}}
  arc.alloc_memory {name = "foo", offset = 8} : !arc.memory<4 x i1, i2>
}

// -----
// expected-error @below {{'arc.model' op missing `storageBytes` attribute}}
arc.model @Foo io !hw.modty<> {
^bb0(%arg0: !arc.context):
}
