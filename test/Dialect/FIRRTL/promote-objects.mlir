// RUN: circt-opt %s -pass-pipeline='builtin.module(firrtl.circuit(firrtl.module(firrtl-promote-objects)))' | FileCheck %s

!pair = !firrtl.class<@Pair(in first: !firrtl.string, out result: !firrtl.string, in second: !firrtl.integer)>
!obj = !firrtl.class<@Obj(in value: !firrtl.string, out result: !firrtl.string)>

firrtl.circuit "Objects" {
  firrtl.extclass @Pair(in first: !firrtl.string, out result: !firrtl.string, in second: !firrtl.integer)
  firrtl.extclass @Obj(in value: !firrtl.string, out result: !firrtl.string)
  firrtl.extclass @Empty()

  // CHECK-LABEL: firrtl.module @Objects
  firrtl.module @Objects(in %arg: !firrtl.string, out %out: !firrtl.string, out %ref: !firrtl.anyref) {
    // CHECK-NEXT: %[[I:.*]] = firrtl.integer 42
    // CHECK-NEXT: %pair = firrtl.object.create(%arg, %[[I]])
    // CHECK-NEXT: %[[RESULT:.*]] = firrtl.object.subfield %pair[result]
    // CHECK-NEXT: firrtl.propassign %out, %[[RESULT]]
    // CHECK-NEXT: %[[REF:.*]] = firrtl.object.anyref_cast %pair
    // CHECK-NEXT: firrtl.propassign %ref, %[[REF]]
    // CHECK-NEXT: }
    %pair = firrtl.object @Pair(in first: !firrtl.string, out result: !firrtl.string, in second: !firrtl.integer)
    %first = firrtl.object.subfield %pair[first] : !pair
    %result = firrtl.object.subfield %pair[result] : !pair
    %second = firrtl.object.subfield %pair[second] : !pair
    %int = firrtl.integer 42
    firrtl.propassign %second, %int : !firrtl.integer
    firrtl.propassign %first, %arg : !firrtl.string
    firrtl.propassign %out, %result : !firrtl.string
    %cast = firrtl.object.anyref_cast %pair : !pair
    firrtl.propassign %ref, %cast : !firrtl.anyref
  }

  // Hoist a later object and its output, which are also used by a third object.
  // CHECK-LABEL: firrtl.module @Dependencies
  firrtl.module @Dependencies(in %arg: !firrtl.string) {
    // CHECK-NEXT: %[[SRC:.*]] = firrtl.object.create(%arg)
    // CHECK-NEXT: %[[RESULT:.*]] = firrtl.object.subfield %[[SRC]][result]
    // CHECK-NEXT: firrtl.object.create(%[[RESULT]])
    // CHECK-NEXT: firrtl.object.create(%[[RESULT]])
    // CHECK-NEXT: }
    %first = firrtl.object @Obj(in value: !firrtl.string, out result: !firrtl.string)
    %src = firrtl.object @Obj(in value: !firrtl.string, out result: !firrtl.string)
    %third = firrtl.object @Obj(in value: !firrtl.string, out result: !firrtl.string)
    %input = firrtl.object.subfield %src[value] : !obj
    %result = firrtl.object.subfield %src[result] : !obj
    %firstInput = firrtl.object.subfield %first[value] : !obj
    %thirdInput = firrtl.object.subfield %third[value] : !obj
    firrtl.propassign %input, %arg : !firrtl.string
    firrtl.propassign %firstInput, %result : !firrtl.string
    firrtl.propassign %thirdInput, %result : !firrtl.string
  }

  // CHECK-LABEL: firrtl.module @Unpromoted
  firrtl.module @Unpromoted(in %arg: !firrtl.string) {
    // Input read prevents promotion.
    // CHECK: %read = firrtl.object @Obj
    %read = firrtl.object @Obj(in value: !firrtl.string, out result: !firrtl.string)
    %field = firrtl.object.subfield %read[value] : !obj
    %use = firrtl.string.concat %field, %arg : !firrtl.string
    firrtl.propassign %field, %arg : !firrtl.string

    // Multiple drivers prevent promotion.
    // CHECK: %multi = firrtl.object @Obj
    %multi = firrtl.object @Obj(in value: !firrtl.string, out result: !firrtl.string)
    %first = firrtl.object.subfield %multi[value] : !obj
    %second = firrtl.object.subfield %multi[value] : !obj
    firrtl.propassign %first, %arg : !firrtl.string
    firrtl.propassign %second, %arg : !firrtl.string

    // Missing driver prevents promotion of both objects, but not unrelated ones.
    // CHECK: %sink = firrtl.object @Obj
    // CHECK-NEXT: %src = firrtl.object @Obj
    // CHECK: firrtl.object.create() : () -> !firrtl.class<@Empty()>
    %sink = firrtl.object @Obj(in value: !firrtl.string, out result: !firrtl.string)
    %src = firrtl.object @Obj(in value: !firrtl.string, out result: !firrtl.string)
    %result = firrtl.object.subfield %src[result] : !obj
    %value = firrtl.object.subfield %sink[value] : !obj
    firrtl.propassign %value, %result : !firrtl.string
    %other = firrtl.object @Empty()
  }
}
