// RUN: circt-opt --hw-flatten-io=flatten-arrays %s | FileCheck %s
// RUN: circt-opt --hw-flatten-io %s | FileCheck %s --check-prefix NOARR

// NOARR-LABEL: hw.module @arrayOfStruct(in %a : !hw.array<2xstruct<req: i12>>, out o : !hw.array<2xstruct<rsp: i1>>)

// CHECK-LABEL: hw.module @arrayOfStruct(in %a.0.req : i12, in %a.1.req : i12, out o.0.rsp : i1, out o.1.rsp : i1)
// CHECK:         %[[C:.+]] = hw.aggregate_constant
// CHECK-DAG:     %[[E0:.+]] = hw.array_get %[[C]][%false]
// CHECK-DAG:     %[[E1:.+]] = hw.array_get %[[C]][%true]
// CHECK-DAG:     %[[R0:.+]] = hw.struct_explode %[[E0]]
// CHECK-DAG:     %[[R1:.+]] = hw.struct_explode %[[E1]]
// CHECK:         hw.output %[[R0]], %[[R1]] : i1, i1
hw.module @arrayOfStruct(in %a : !hw.array<2xstruct<req: i12>>, out o : !hw.array<2xstruct<rsp: i1>>) {
  %c = hw.aggregate_constant [[false], [true]] : !hw.array<2xstruct<rsp: i1>>
  hw.output %c : !hw.array<2xstruct<rsp: i1>>
}

// CHECK-LABEL: hw.module @arrays(in %b.0 : i4, in %b.1 : i4, in %b.2 : i4, out p.0 : i4, out p.1 : i4, out p.2 : i4, out q : i4)
// CHECK:         %[[B:.+]] = hw.array_create %b.2, %b.1, %b.0 : i4
// CHECK:         hw.array_get %[[B]]
// CHECK:         %u.y.0, %u.y.1, %u.y.2 = hw.instance "u" @child(x.0: %b.0: i4, x.1: %b.1: i4, x.2: %b.2: i4) -> (y.0: i4, y.1: i4, y.2: i4)
// CHECK:         %[[Y:.+]] = hw.array_create %u.y.2, %u.y.1, %u.y.0 : i4
// CHECK-DAG:     %[[Y0:.+]] = hw.array_get %[[Y]][%c0_i2]
// CHECK-DAG:     %[[Y1:.+]] = hw.array_get %[[Y]][%c1_i2{{.*}}]
// CHECK-DAG:     %[[Y2:.+]] = hw.array_get %[[Y]][%c-2_i2]
// CHECK:         hw.output %[[Y0]], %[[Y1]], %[[Y2]], {{.+}} : i4, i4, i4, i4
hw.module @arrays(in %b : !hw.array<3xi4>, out p : !hw.array<3xi4>, out q : i4) {
  %i = hw.constant 1 : i2
  %e = hw.array_get %b[%i] : !hw.array<3xi4>, i2
  %r = hw.instance "u" @child(x: %b : !hw.array<3xi4>) -> (y: !hw.array<3xi4>)
  hw.output %r, %e : !hw.array<3xi4>, i4
}

// CHECK-LABEL: hw.module private @child(in %x.0 : i4, in %x.1 : i4, in %x.2 : i4, out y.0 : i4, out y.1 : i4, out y.2 : i4)
// CHECK-NEXT:    hw.output %x.0, %x.1, %x.2 : i4, i4, i4
hw.module private @child(in %x : !hw.array<3xi4>, out y : !hw.array<3xi4>) {
  hw.output %x : !hw.array<3xi4>
}

// CHECK-LABEL: hw.module @single(in %x.0 : i4, out y.0 : i4)
// CHECK-NEXT:    hw.output %x.0 : i4
hw.module @single(in %x : !hw.array<1xi4>, out y : !hw.array<1xi4>) {
  hw.output %x : !hw.array<1xi4>
}

// Aggregates with a single element that is itself an aggregate.

hw.module.extern @externStruct(out o : !hw.struct<d: !hw.array<1xi4>>)
hw.module.extern @externArray(out o : !hw.array<1xstruct<r: i4>>)

// CHECK-LABEL: hw.module @singleNested(out s.d.0 : i4, out a.0.r : i4)
// CHECK-DAG:     %[[S:.+]] = hw.instance "s" @externStruct()
// CHECK-DAG:     %[[A:.+]] = hw.instance "a" @externArray()
// CHECK-DAG:     %[[D:.+]] = hw.struct_explode %[[S]]
// CHECK-DAG:     %[[D0:.+]] = hw.array_get %[[D]][%false{{.*}}]
// CHECK-DAG:     %[[A0:.+]] = hw.array_get %[[A]][%false{{.*}}]
// CHECK-DAG:     %[[R:.+]] = hw.struct_explode %[[A0]]
// CHECK:         hw.output %[[D0]], %[[R]] : i4, i4
hw.module @singleNested(out s : !hw.struct<d: !hw.array<1xi4>>, out a : !hw.array<1xstruct<r: i4>>) {
  %s = hw.instance "s" @externStruct() -> (o: !hw.struct<d: !hw.array<1xi4>>)
  %a = hw.instance "a" @externArray() -> (o: !hw.array<1xstruct<r: i4>>)
  hw.output %s, %a : !hw.struct<d: !hw.array<1xi4>>, !hw.array<1xstruct<r: i4>>
}

// Arrays whose elements are type aliases.

hw.type_scope @types {
  hw.typedecl @elem : i4
  hw.typedecl @pair : !hw.struct<x: i4>
}
!Elem = !hw.typealias<@types::@elem, i4>
!Pair = !hw.typealias<@types::@pair, !hw.struct<x: i4>>

hw.module.extern @externAlias(out o : !hw.array<2x!Elem>, out p : !hw.array<2x!Pair>)

// CHECK-LABEL: hw.module @aliases(out o.0 : !hw.typealias<@types::@elem, i4>, out o.1 : !hw.typealias<@types::@elem, i4>, out p.0.x : i4, out p.1.x : i4)
// CHECK:         hw.array_get %u.o[%false{{.*}}] : !hw.array<2xtypealias<@types::@elem, i4>>, i1
hw.module @aliases(out o : !hw.array<2x!Elem>, out p : !hw.array<2x!Pair>) {
  %o, %p = hw.instance "u" @externAlias() -> (o: !hw.array<2x!Elem>, p: !hw.array<2x!Pair>)
  hw.output %o, %p : !hw.array<2x!Elem>, !hw.array<2x!Pair>
}

// Arrays of parameterized size are left alone.

// CHECK-LABEL: hw.module @parameterized<N: i32>(in %a : !hw.array<#hw.param.decl.ref<"N">xi4>, in %b.0 : i4)
hw.module @parameterized<N: i32>(in %a : !hw.array<#hw.param.decl.ref<"N">xi4>, in %b : !hw.array<1xi4>) {}

// Instances with arrays of structs at their inputs and outputs.

!Pairs = !hw.array<2xstruct<x: i1, y: i2>>

// CHECK-LABEL: hw.module private @nestedChild(in %a.0.x : i1, in %a.0.y : i2, in %a.1.x : i1, in %a.1.y : i2, out o.0.x : i1, out o.0.y : i2, out o.1.x : i1, out o.1.y : i2)
hw.module private @nestedChild(in %a : !Pairs, out o : !Pairs) {
  hw.output %a : !Pairs
}

// CHECK-LABEL: hw.module @nestedInstance(in %a.0.x : i1, in %a.0.y : i2, in %a.1.x : i1, in %a.1.y : i2, out o.0.x : i1, out o.0.y : i2, out o.1.x : i1, out o.1.y : i2)
// CHECK:         %u.o.0.x, %u.o.0.y, %u.o.1.x, %u.o.1.y = hw.instance "u" @nestedChild(a.0.x: %a.0.x: i1, a.0.y: %a.0.y: i2, a.1.x: %a.1.x: i1, a.1.y: %a.1.y: i2) -> (o.0.x: i1, o.0.y: i2, o.1.x: i1, o.1.y: i2)
// CHECK-DAG:     %[[P0:.+]] = hw.struct_create (%u.o.0.x, %u.o.0.y)
// CHECK-DAG:     %[[P1:.+]] = hw.struct_create (%u.o.1.x, %u.o.1.y)
// CHECK:         %[[P:.+]] = hw.array_create %[[P1]], %[[P0]]
// CHECK-DAG:     %[[G0:.+]] = hw.array_get %[[P]][%false{{.*}}]
// CHECK-DAG:     %[[G1:.+]] = hw.array_get %[[P]][%true{{.*}}]
// CHECK-DAG:     %[[X0:.+]], %[[Y0:.+]] = hw.struct_explode %[[G0]]
// CHECK-DAG:     %[[X1:.+]], %[[Y1:.+]] = hw.struct_explode %[[G1]]
// CHECK:         hw.output %[[X0]], %[[Y0]], %[[X1]], %[[Y1]] : i1, i2, i1, i2
hw.module @nestedInstance(in %a : !Pairs, out o : !Pairs) {
  %o = hw.instance "u" @nestedChild(a: %a : !Pairs) -> (o: !Pairs)
  hw.output %o : !Pairs
}
