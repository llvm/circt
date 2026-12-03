// RUN: circt-opt %s --arc-extract-model-functions --verify-diagnostics | FileCheck %s

// CHECK-LABEL: func.func @Trivial_initial(%arg0: !arc.storage) {
// CHECK-NEXT:    [[TMP:%.+]] = hw.constant 9002
// CHECK-NEXT:    call @DummyB([[TMP]]) {b}
// CHECK-NEXT:    return
// CHECK-NEXT:  }

// CHECK-LABEL: func.func @Trivial_final(%arg0: !arc.storage) {
// CHECK-NEXT:    [[TMP:%.+]] = hw.constant 9003
// CHECK-NEXT:    call @DummyB([[TMP]]) {c}
// CHECK-NEXT:    return
// CHECK-NEXT:  }

// CHECK-LABEL: func.func @Trivial_eval(%arg0: !arc.storage) {
// CHECK-NEXT:    [[TMP:%.+]] = hw.constant 9001
// CHECK:         call @DummyB([[TMP]]) {a}
// CHECK-NEXT:    return
// CHECK-NEXT:  }

// CHECK-LABEL: arc.model @Trivial
// CHECK-SAME:    io !hw.modty<>
// CHECK-SAME:    initializer @Trivial_initial
// CHECK-SAME:    eval @Trivial_eval
// CHECK-SAME:    finalizer @Trivial_final
// CHECK-SAME:  {
// CHECK-NEXT:  ^bb0(%arg0: !arc.storage):
// CHECK-NEXT:  }

arc.model @Trivial io !hw.modty<> {
^bb0(%arg0: !arc.storage):
  %0 = hw.constant 9001 : i42
  %1 = hw.constant 9002 : i42
  %2 = hw.constant 9003 : i42
  func.call @DummyB(%0) {a} : (i42) -> ()
  arc.initial {
    func.call @DummyB(%1) {b} : (i42) -> ()
  }
  arc.final {
    func.call @DummyB(%2) {c} : (i42) -> ()
  }
}

func.func private @DummyA() -> i42
func.func private @DummyB(i42) -> ()

// Pure operations are cloned along with their operands; other values must be
// model arguments.
// CHECK-LABEL: func.func @PureChain_initial(%arg0: !arc.storage) {
// CHECK-NEXT:    [[A:%.+]] = hw.constant 1
// CHECK-NEXT:    [[B:%.+]] = comb.add [[A]], [[A]]
// CHECK-NEXT:    [[C:%.+]] = arc.as_context %arg0 : !arc.storage
// CHECK-NEXT:    arc.terminate [[C]], true
// CHECK-NEXT:    call @DummyB([[B]])
// CHECK-NEXT:    return
arc.model @PureChain io !hw.modty<> {
^bb0(%arg0: !arc.storage):
  %0 = hw.constant 1 : i42
  %1 = comb.add %0, %0 : i42
  arc.initial {
    %ctx = arc.as_context %arg0 : !arc.storage
    arc.terminate %ctx, true
    func.call @DummyB(%1) : (i42) -> ()
  }
}

// The storage layout remains in the model, and the eval function accesses the
// storage through its own argument.
// CHECK-LABEL: func.func @Layout_eval(%arg0: !arc.storage) {
// CHECK-NEXT:    [[STATE:%.+]] = arc.storage.get %arg0[16] : !arc.storage -> !arc.state<i42>
// CHECK-NEXT:    [[VALUE:%.+]] = arc.state_read [[STATE]]
// CHECK-NEXT:    call @DummyB([[VALUE]])
// CHECK-NEXT:    return
// CHECK-NEXT:  }
// CHECK-LABEL: arc.model @Layout
// CHECK-SAME:    eval @Layout_eval
// CHECK-NEXT:  ^bb0(%arg0: !arc.storage):
// CHECK-NEXT:    arc.root_input "a", %arg0 {offset = 8 : i32}
// CHECK-NEXT:    arc.root_output "b", %arg0 {offset = 12 : i32}
// CHECK-NEXT:    arc.alloc_state %arg0 {offset = 16 : i32}
// CHECK-NEXT:    arc.alloc_memory %arg0 {offset = 20 : i32, stride = 1 : i32}
// CHECK-NEXT:    arc.alloc_storage %arg0[22], 2
// CHECK-NEXT:  }
arc.model @Layout io !hw.modty<input a : i1, output b : i1> {
^bb0(%arg0: !arc.storage):
  arc.root_input "a", %arg0 {offset = 8 : i32} : (!arc.storage) -> !arc.state<i1>
  arc.root_output "b", %arg0 {offset = 12 : i32} : (!arc.storage) -> !arc.state<i1>
  arc.alloc_state %arg0 {offset = 16 : i32} : (!arc.storage) -> !arc.state<i42>
  arc.alloc_memory %arg0 {offset = 20 : i32, stride = 1 : i32} : (!arc.storage) -> !arc.memory<2 x i1, i1>
  arc.alloc_storage %arg0[22], 2
  %0 = arc.storage.get %arg0[16] : !arc.storage -> !arc.state<i42>
  %1 = arc.state_read %0 : <i42>
  func.call @DummyB(%1) : (i42) -> ()
}

// The eval function name is uniquified if it collides with an existing symbol.
// CHECK-LABEL: arc.model @Collision
// CHECK-SAME:    eval @Collision_eval_0
func.func private @Collision_eval(!arc.storage)
arc.model @Collision io !hw.modty<> {
^bb0(%arg0: !arc.storage):
}
