// RUN: circt-opt --allow-unregistered-dialect --rtg-elaborate=seed=0 --split-input-file --verify-diagnostics %s | FileCheck %s

rtg.target @target : !rtg.dict<> {
  rtg.yield
}

// An environment attribute converts to an environment value that can be unboxed.
rtg.test @environment_attribute_unbox() {
  %env = rtg.constant #rtg.env<7 : index> : !rtg.env
  %value = rtg.env_unbox %env : index
  %text = rtg.int_format %value
  rtg.comment %text
  rtg.yield
}
// CHECK-LABEL: rtg.test @environment_attribute_unbox_target
// CHECK-NEXT:   %0 = rtg.constant "7" : !rtg.string
// CHECK-NEXT:   rtg.comment %0
// CHECK-NEXT: }

// An environment value can be created and unboxed.
rtg.test @environment_box_unbox() {
  %payload = index.constant 17
  %env = rtg.env_box %payload : index
  %value = rtg.env_unbox %env : index
  %text = rtg.int_format %value
  rtg.comment %text
  rtg.yield
}
// CHECK-LABEL: rtg.test @environment_box_unbox_target
// CHECK-NEXT:   %0 = rtg.constant "17" : !rtg.string
// CHECK-NEXT:   rtg.comment %0
// CHECK-NEXT: }


// Equal payloads produce equal environments.
rtg.test @equal_environments_deduplicate() {
  %one = index.constant 1
  %env0 = rtg.env_box %one : index
  %env1 = rtg.env_box %one : index
  %set = rtg.set_create %env0, %env1 : !rtg.env
  %size = rtg.set_size %set : !rtg.set<!rtg.env>
  %text = rtg.int_format %size
  rtg.comment %text
  rtg.yield
}
// CHECK-LABEL: rtg.test @equal_environments_deduplicate_target
// CHECK-NEXT:   %0 = rtg.constant "1" : !rtg.string
// CHECK-NEXT:   rtg.comment %0
// CHECK-NEXT: }

// Mutable payloads compare by cell identity, not by their current contents.
rtg.test @mutable_environments_keep_identity() {
  %zero = index.constant 0
  %cell0 = rtg.mut_create %zero : index
  %cell1 = rtg.mut_create %zero : index
  %env0 = rtg.env_box %cell0 : !rtg.mut<index>
  %env1 = rtg.env_box %cell1 : !rtg.mut<index>
  %set = rtg.set_create %env0, %env1 : !rtg.env
  %size = rtg.set_size %set : !rtg.set<!rtg.env>
  %text = rtg.int_format %size
  rtg.comment %text
  rtg.yield
}
// CHECK-LABEL: rtg.test @mutable_environments_keep_identity_target
// CHECK-NEXT:   %0 = rtg.constant "2" : !rtg.string
// CHECK-NEXT:   rtg.comment %0
// CHECK-NEXT: }

// The unboxed value retains its mapping to the materialized region result.
rtg.test @symbolic_environment_payload() {
  %payload = scf.execute_region -> index {
    %value = index.constant 17
    scf.yield %value : index
  }
  %env = rtg.env_box %payload : index
  %value = rtg.env_unbox %env : index
  %text = rtg.int_format %value
  rtg.comment %text
  rtg.yield
}
// CHECK-LABEL: rtg.test @symbolic_environment_payload_target
// CHECK-NEXT:   %0 = rtg.constant 17 : index
// CHECK-NEXT:   %1 = scf.execute_region -> index {
// CHECK-NEXT:     scf.yield %0 : index
// CHECK-NEXT:   }
// CHECK-NEXT:   %2 = rtg.int_format %1
// CHECK-NEXT:   rtg.comment %2
// CHECK-NEXT: }

// A boxed, attribute-convertible payload can be materialized as an environment.
rtg.test @boxed_environment_materialization() {
  %payload = index.constant 19
  %env = rtg.env_box %payload : index
  "unregistered.consume_env"(%env) : (!rtg.env) -> ()
  rtg.yield
}
// CHECK-LABEL: rtg.test @boxed_environment_materialization_target
// CHECK-NEXT:   %0 = rtg.constant #rtg.env<19 : index> : !rtg.env
// CHECK-NEXT:   "unregistered.consume_env"(%0) : (!rtg.env) -> ()
// CHECK-NEXT: }

// -----

rtg.target @target : !rtg.dict<> {
  rtg.yield
}

// A non-attribute-convertible environment cannot be materialized for an op.
rtg.test @non_attribute_environment_materialization() {
  %payload = index.constant 23
  %cell = rtg.mut_create %payload : index
  %env = rtg.env_box %cell : !rtg.mut<index>
  // expected-error @+2 {{closure environment cannot escape into materialized IR}}
  // expected-note @+1 {{while materializing value for operand#0}}
  "unregistered.consume_env"(%env) : (!rtg.env) -> ()
  rtg.yield
}

// -----

rtg.target @target : !rtg.dict<> {
  rtg.yield
}

// A symbolic environment can be unboxed symbolically and materialized later.
rtg.test @unbox_symbolic_environment() {
  %env = "unregistered.make_env"() : () -> !rtg.env
  %value = rtg.env_unbox %env : index
  %text = rtg.int_format %value
  rtg.comment %text
  rtg.yield
}
// CHECK-LABEL: rtg.test @unbox_symbolic_environment_target
// CHECK: %[[ENV:.*]] = "unregistered.make_env"() : () -> !rtg.env
// CHECK-NEXT: %[[VALUE:.*]] = rtg.env_unbox %[[ENV]] : index
// CHECK-NEXT: %[[TEXT:.*]] = rtg.int_format %[[VALUE]]
// CHECK-NEXT: rtg.comment %[[TEXT]]
