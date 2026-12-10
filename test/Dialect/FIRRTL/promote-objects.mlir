// RUN: circt-opt %s -pass-pipeline='builtin.module(firrtl.circuit(firrtl.module(firrtl-promote-objects)))' | FileCheck %s

!pair = !firrtl.class<@Pair(in a: !firrtl.string, out out: !firrtl.string, in b: !firrtl.integer)>
!obj = !firrtl.class<@Obj(in in: !firrtl.string, out out: !firrtl.string)>

firrtl.circuit "Objects" {
  firrtl.extclass @Pair(in a: !firrtl.string, out out: !firrtl.string, in b: !firrtl.integer)
  firrtl.extclass @Obj(in in: !firrtl.string, out out: !firrtl.string)
  firrtl.extmodule @Source(out out: !firrtl.string)

  // CHECK-LABEL: firrtl.module @Objects
  firrtl.module @Objects(in %arg: !firrtl.string, out %out: !firrtl.string, out %ref: !firrtl.anyref) {
    // CHECK-NEXT: %[[I:.*]] = firrtl.integer 42
    // CHECK-NEXT: %pair = firrtl.object.create(%arg, %[[I]])
    // CHECK-NEXT: %[[OUT:.*]] = firrtl.object.subfield %pair[out]
    // CHECK-NEXT: firrtl.propassign %out, %[[OUT]]
    // CHECK-NEXT: %[[REF:.*]] = firrtl.object.anyref_cast %pair
    // CHECK-NEXT: firrtl.propassign %ref, %[[REF]]
    // CHECK-NEXT: }
    %pair = firrtl.object @Pair(in a: !firrtl.string, out out: !firrtl.string, in b: !firrtl.integer)
    %a = firrtl.object.subfield %pair[a] : !pair
    %o = firrtl.object.subfield %pair[out] : !pair
    %b = firrtl.object.subfield %pair[b] : !pair
    %int = firrtl.integer 42
    firrtl.propassign %b, %int : !firrtl.integer
    firrtl.propassign %a, %arg : !firrtl.string
    firrtl.propassign %out, %o : !firrtl.string
    %cast = firrtl.object.anyref_cast %pair : !pair
    firrtl.propassign %ref, %cast : !firrtl.anyref
  }

  // Hoist a later object and its output, which are also used by a third object.
  // CHECK-LABEL: firrtl.module @Dependencies
  firrtl.module @Dependencies(in %arg: !firrtl.string) {
    // CHECK-NEXT: %[[SRC:.*]] = firrtl.object.create(%arg)
    // CHECK-NEXT: %[[OUT:.*]] = firrtl.object.subfield %[[SRC]][out]
    // CHECK-NEXT: firrtl.object.create(%[[OUT]])
    // CHECK-NEXT: firrtl.object.create(%[[OUT]])
    // CHECK-NEXT: }
    %first = firrtl.object @Obj(in in: !firrtl.string, out out: !firrtl.string)
    %src = firrtl.object @Obj(in in: !firrtl.string, out out: !firrtl.string)
    %third = firrtl.object @Obj(in in: !firrtl.string, out out: !firrtl.string)
    %srcIn = firrtl.object.subfield %src[in] : !obj
    %srcOut = firrtl.object.subfield %src[out] : !obj
    %firstIn = firrtl.object.subfield %first[in] : !obj
    %thirdIn = firrtl.object.subfield %third[in] : !obj
    firrtl.propassign %srcIn, %arg : !firrtl.string
    firrtl.propassign %firstIn, %srcOut : !firrtl.string
    firrtl.propassign %thirdIn, %srcOut : !firrtl.string
  }

  // Hoist the wire declaration without moving its connection.
  // CHECK-LABEL: firrtl.module @Wire
  firrtl.module @Wire(in %arg: !firrtl.string) {
    // CHECK-NEXT: %wire = firrtl.wire : !firrtl.string
    // CHECK-NEXT: %fromWire = firrtl.object.create(%wire)
    // CHECK-NEXT: firrtl.propassign %wire, %arg
    // CHECK-NEXT: }
    %fromWire = firrtl.object @Obj(in in: !firrtl.string, out out: !firrtl.string)
    %wire = firrtl.wire : !firrtl.string
    %wireInput = firrtl.object.subfield %fromWire[in] : !obj
    firrtl.propassign %wire, %arg : !firrtl.string
    firrtl.propassign %wireInput, %wire : !firrtl.string
  }

  // CHECK-LABEL: firrtl.module @Unpromoted
  firrtl.module @Unpromoted(in %arg: !firrtl.string) {
    // Input read prevents promotion.
    // CHECK: %read = firrtl.object @Obj
    %read = firrtl.object @Obj(in in: !firrtl.string, out out: !firrtl.string)
    %field = firrtl.object.subfield %read[in] : !obj
    %use = firrtl.string.concat %field, %arg : !firrtl.string
    firrtl.propassign %field, %arg : !firrtl.string

    // Missing driver prevents promotion of both objects, but not unrelated ones.
    // CHECK: %sink = firrtl.object @Obj
    // CHECK-NEXT: %src = firrtl.object @Obj
    // CHECK: %ok = firrtl.object.create(%arg)
    %sink = firrtl.object @Obj(in in: !firrtl.string, out out: !firrtl.string)
    %src = firrtl.object @Obj(in in: !firrtl.string, out out: !firrtl.string)
    %srcOut = firrtl.object.subfield %src[out] : !obj
    %sinkIn = firrtl.object.subfield %sink[in] : !obj
    firrtl.propassign %sinkIn, %srcOut : !firrtl.string
    %ok = firrtl.object @Obj(in in: !firrtl.string, out out: !firrtl.string)
    %okIn = firrtl.object.subfield %ok[in] : !obj
    firrtl.propassign %okIn, %arg : !firrtl.string

    // Instance declarations are not hoisted.
    // CHECK: %fromInstance = firrtl.object @Obj
    // CHECK-NEXT: %source_out = firrtl.instance source @Source
    %fromInstance = firrtl.object @Obj(in in: !firrtl.string, out out: !firrtl.string)
    %source_out = firrtl.instance source @Source(out out: !firrtl.string)
    %instInput = firrtl.object.subfield %fromInstance[in] : !obj
    firrtl.propassign %instInput, %source_out : !firrtl.string
  }
}
