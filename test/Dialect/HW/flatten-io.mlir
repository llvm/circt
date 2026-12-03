// RUN: circt-opt --hw-flatten-io %s | FileCheck %s -check-prefix BASIC
// RUN: circt-opt --hw-flatten-io="flatten-extern=true join-char=_" %s | FileCheck %s -check-prefix EXTERN

// Ensure that non-struct-using modules pass cleanly through the pass.

// BASIC-LABEL: hw.module @level0(in %arg0 : i32, out out0 : i32) {
// BASIC-NEXT:    hw.output %arg0 : i32
// BASIC-NEXT:  }
hw.module @level0(in %arg0 : i32, out out0 : i32) {
    hw.output %arg0: i32
}

// BASIC-LABEL: hw.module @level1(in %arg0 : i32, in %in.a : i1, in %in.b : i2, in %arg1 : i32, out out0 : i32, out out.a : i1, out out.b : i2, out out1 : i32) {
// BASIC-NEXT:    hw.output %arg0, %in.a, %in.b, %arg1 : i32, i1, i2, i32
// BASIC-NEXT:  }
!Struct1 = !hw.struct<a: i1, b: i2>
hw.module @level1(in %arg0 : i32, in %in : !Struct1, in %arg1: i32, out out0 : i32, out out: !Struct1, out out1: i32) {
    hw.output %arg0, %in, %arg1 : i32, !Struct1, i32
}

// BASIC-LABEL: hw.module @level2(in %in.aa.a : i1, in %in.aa.b : i2, in %in.bb.a : i1, in %in.bb.b : i2, out out.aa.a : i1, out out.aa.b : i2, out out.bb.a : i1, out out.bb.b : i2) {
// BASIC-NEXT:    hw.output %in.aa.a, %in.aa.b, %in.bb.a, %in.bb.b : i1, i2, i1, i2
// BASIC-NEXT:  }
!Struct2 = !hw.struct<aa: !Struct1, bb: !Struct1>
hw.module @level2(in %in : !Struct2, out out: !Struct2) {
    hw.output %in : !Struct2
}

// BASIC-LABEL: hw.module @instance_level2(in %arg.aa.a : i1, in %arg.aa.b : i2, in %arg.bb.a : i1, in %arg.bb.b : i2, out out.aa.a : i1, out out.aa.b : i2, out out.bb.a : i1, out out.bb.b : i2) {
// BASIC-NEXT:    %l2.out.aa.a, %l2.out.aa.b, %l2.out.bb.a, %l2.out.bb.b = hw.instance "l2" @level2(in.aa.a: %arg.aa.a: i1, in.aa.b: %arg.aa.b: i2, in.bb.a: %arg.bb.a: i1, in.bb.b: %arg.bb.b: i2) -> (out.aa.a: i1, out.aa.b: i2, out.bb.a: i1, out.bb.b: i2)
// BASIC-NEXT:    %0 = hw.struct_create (%l2.out.aa.a, %l2.out.aa.b) : !hw.struct<a: i1, b: i2>
// BASIC-NEXT:    %1 = hw.struct_create (%l2.out.bb.a, %l2.out.bb.b) : !hw.struct<a: i1, b: i2>
// BASIC-NEXT:    %2 = hw.struct_create (%0, %1) : !hw.struct<aa: !hw.struct<a: i1, b: i2>, bb: !hw.struct<a: i1, b: i2>>
// BASIC-NEXT:    %aa, %bb = hw.struct_explode %2 : !hw.struct<aa: !hw.struct<a: i1, b: i2>, bb: !hw.struct<a: i1, b: i2>>
// BASIC-NEXT:    %a, %b = hw.struct_explode %bb : !hw.struct<a: i1, b: i2>
// BASIC-NEXT:    %a_0, %b_1 = hw.struct_explode %aa : !hw.struct<a: i1, b: i2>
// BASIC-NEXT:    hw.output %a_0, %b_1, %a, %b : i1, i2, i1, i2
// BASIC-NEXT:  }
hw.module @instance_level2(in %arg : !Struct2, out out : !Struct2) {
  %0 = hw.instance "l2" @level2(in: %arg : !Struct2) -> (out: !Struct2)
  hw.output %0 : !Struct2
}

// 1-field nested struct exercises the 1-to-1 canonical-type check when
// SignatureConversion replaces the outer struct with its single inner struct.
// BASIC-LABEL: hw.module @single_field_nested(in %in.only.a : i1, in %in.only.b : i2, out out.only.a : i1, out out.only.b : i2) {
// BASIC-NEXT:    hw.output %in.only.a, %in.only.b : i1, i2
// BASIC-NEXT:  }
!SingleNested = !hw.struct<only: !Struct1>
hw.module @single_field_nested(in %in : !SingleNested, out out : !SingleNested) {
  hw.output %in : !SingleNested
}

// 3-level nested struct verifies convergence across three flattening iterations.
// BASIC-LABEL: hw.module @level3(in %in.x.aa.a : i1, in %in.x.aa.b : i2, in %in.x.bb.a : i1, in %in.x.bb.b : i2, out out.x.aa.a : i1, out out.x.aa.b : i2, out out.x.bb.a : i1, out out.x.bb.b : i2) {
// BASIC-NEXT:    hw.output %in.x.aa.a, %in.x.aa.b, %in.x.bb.a, %in.x.bb.b : i1, i2, i1, i2
// BASIC-NEXT:  }
!Struct3 = !hw.struct<x: !Struct2>
hw.module @level3(in %in : !Struct3, out out : !Struct3) {
  hw.output %in : !Struct3
}

hw.type_scope @foo {
  hw.typedecl @bar : !Struct1
  hw.typedecl @bar2 : !hw.struct<aa: !hw.typealias<@foo::@bar, !Struct1>, bb: !hw.typealias<@foo::@bar, !Struct1>>
}
!ScopedStruct = !hw.typealias<@foo::@bar, !Struct1>
!ScopedStruct2 = !hw.typealias<@foo::@bar2, !hw.struct<aa: !ScopedStruct, bb: !ScopedStruct>>

// BASIC-LABEL: hw.module @scoped(in %arg0 : i32, in %in.a : i1, in %in.b : i2, in %arg1 : i32, out out0 : i32, out out.a : i1, out out.b : i2, out out1 : i32) {
// BASIC-NEXT:    hw.output %arg0, %in.a, %in.b, %arg1 : i32, i1, i2, i32
// BASIC-NEXT:  }
hw.module @scoped(in %arg0 : i32, in %in : !ScopedStruct, in %arg1: i32, out out0 : i32, out out: !ScopedStruct, out out1: i32) {
  hw.output %arg0, %in, %arg1 : i32, !ScopedStruct, i32
}

// BASIC-LABEL: hw.module @scoped_nested(in %in.aa.a : i1, in %in.aa.b : i2, in %in.bb.a : i1, in %in.bb.b : i2, out out.aa.a : i1, out out.aa.b : i2, out out.bb.a : i1, out out.bb.b : i2) {
// BASIC-NEXT:    hw.output %in.aa.a, %in.aa.b, %in.bb.a, %in.bb.b : i1, i2, i1, i2
// BASIC-NEXT:  }
hw.module @scoped_nested(in %in : !ScopedStruct2, out out : !ScopedStruct2) {
  hw.output %in : !ScopedStruct2
}

// BASIC-LABEL: hw.module @instance(in %arg0 : i32, in %arg1.a : i1, in %arg1.b : i2, out out.a : i1, out out.b : i2) {
// BASIC-NEXT:    %l1.out0, %l1.out.a, %l1.out.b, %l1.out1 = hw.instance "l1" @level1(arg0: %arg0: i32, in.a: %arg1.a: i1, in.b: %arg1.b: i2, arg1: %arg0: i32) -> (out0: i32, out.a: i1, out.b: i2, out1: i32)
// BASIC-NEXT:    %0 = hw.struct_create (%l1.out.a, %l1.out.b) : !hw.struct<a: i1, b: i2>
// BASIC-NEXT:    %a, %b = hw.struct_explode %0 : !hw.struct<a: i1, b: i2>
// BASIC-NEXT:    hw.output %a, %b : i1, i2
// BASIC-NEXT: }
hw.module @instance(in %arg0 : i32, in %arg1 : !Struct1, out out : !Struct1) {
  %0:3 = hw.instance "l1" @level1(arg0: %arg0 : i32, in: %arg1 : !Struct1, arg1: %arg0 : i32) -> (out0: i32, out: !Struct1, out1: i32)
  hw.output %0#1 : !Struct1
}

// EXTERN-LABEL:  hw.module.extern @level1_extern2
// EXTERN-SAME: out out1 : i32, in %arg0 : i32, out out_a : i1, out out_b : i2, in %in_a : i1, in %in_b : i2, in %arg1 : i32, out out0 : i32
hw.module.extern @level1_extern2(out out1: i32, in %arg0 : i32, out out: !Struct1, in %in : !Struct1, in %arg1: i32, out out0 : i32 )

hw.module @instance_extern2(in %arg0 : i32, in %arg1 : !Struct1, out out : !Struct1) {
  %0:3 = hw.instance "l1" @level1_extern(arg0: %arg0 : i32, in: %arg1 : !Struct1, arg1: %arg0 : i32) -> (out0: i32, out: !Struct1, out1: i32)
  hw.output %0#1 : !Struct1
}

// EXTERN-LABEL: hw.module.extern @level1_extern
// EXTERN-SAME: (in %arg0 : i32, in %in_a : i1, in %in_b : i2, in %arg1 : i32, out out0 : i32, out out_a : i1, out out_b : i2, out out1 : i32)
// BASIC-LABEL: hw.module.extern @level1_extern(in %arg0 : i32, in %in : !hw.struct<a: i1, b: i2>, in %arg1 : i32, out out0 : i32, out out : !hw.struct<a: i1, b: i2>, out out1 : i32)
hw.module.extern @level1_extern(in %arg0 : i32, in %in : !Struct1, in %arg1: i32, out out0 : i32, out out: !Struct1, out out1: i32)


// BASIC-LABEL:  hw.module @instance_extern(in %arg0 : i32, in %arg1.a : i1, in %arg1.b : i2, out out.a : i1, out out.b : i2) {
// BASIC-NEXT:    %0 = hw.struct_create (%arg1.a, %arg1.b) : !hw.struct<a: i1, b: i2>
// BASIC-NEXT:    %l1.out0, %l1.out, %l1.out1 = hw.instance "l1" @level1_extern(arg0: %arg0: i32, in: %0: !hw.struct<a: i1, b: i2>, arg1: %arg0: i32) -> (out0: i32, out: !hw.struct<a: i1, b: i2>, out1: i32)
// BASIC-NEXT:    %a, %b = hw.struct_explode %l1.out : !hw.struct<a: i1, b: i2>
// BASIC-NEXT:    hw.output %a, %b : i1, i2
// BASIC-NEXT:  }

// EXTERN-LABEL:  hw.module @instance_extern(in %arg0 : i32, in %arg1_a : i1, in %arg1_b : i2, out out_a : i1, out out_b : i2) {
// EXTERN-NEXT:    %l1.out0, %l1.out_a, %l1.out_b, %l1.out1 = hw.instance "l1" @level1_extern(arg0: %arg0: i32, in_a: %arg1_a: i1, in_b: %arg1_b: i2, arg1: %arg0: i32) -> (out0: i32, out_a: i1, out_b: i2, out1: i32)
// EXTERN-NEXT:    %0 = hw.struct_create (%l1.out_a, %l1.out_b) : !hw.struct<a: i1, b: i2>
// EXTERN-NEXT:    %a, %b = hw.struct_explode %0 : !hw.struct<a: i1, b: i2>
// EXTERN-NEXT:    hw.output %a, %b : i1, i2
// EXTERN-NEXT:  }
hw.module @instance_extern(in %arg0 : i32, in %arg1 : !Struct1, out out : !Struct1) {
  %0:3 = hw.instance "l1" @level1_extern(arg0: %arg0 : i32, in: %arg1 : !Struct1, arg1: %arg0 : i32) -> (out0: i32, out: !Struct1, out1: i32)
  hw.output %0#1 : !Struct1
}
