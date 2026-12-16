// RUN: circt-opt --hw-flatten-io="recursive=false" %s | FileCheck %s

// Only the outermost struct is flattened, and instances must stay consistent
// with the signature of the instantiated module.

!Struct1 = !hw.struct<a: i1, b: i2>
!Struct2 = !hw.struct<x: !Struct1, y: i3>
!Struct3 = !hw.struct<z: !Struct2, w: i4>

// CHECK-LABEL: hw.module @nested2(in %in.x : !hw.struct<a: i1, b: i2>, in %in.y : i3)
hw.module @nested2(in %in : !Struct2) {}

// CHECK-LABEL: hw.module @instance_nested2(in %in.x : !hw.struct<a: i1, b: i2>, in %in.y : i3)
// CHECK-NEXT:    hw.instance "u" @nested2(in.x: %in.x: !hw.struct<a: i1, b: i2>, in.y: %in.y: i3) -> ()
hw.module @instance_nested2(in %in : !Struct2) {
  hw.instance "u" @nested2(in: %in : !Struct2) -> ()
}

// CHECK-LABEL: hw.module @nested3(in %in.z : !hw.struct<x: !hw.struct<a: i1, b: i2>, y: i3>, in %in.w : i4)
hw.module @nested3(in %in : !Struct3) {}

// CHECK-LABEL: hw.module @instance_nested3(in %in.z : !hw.struct<x: !hw.struct<a: i1, b: i2>, y: i3>, in %in.w : i4)
// CHECK-NEXT:    hw.instance "u" @nested3(in.z: %in.z: !hw.struct<x: !hw.struct<a: i1, b: i2>, y: i3>, in.w: %in.w: i4) -> ()
hw.module @instance_nested3(in %in : !Struct3) {
  hw.instance "u" @nested3(in: %in : !Struct3) -> ()
}
