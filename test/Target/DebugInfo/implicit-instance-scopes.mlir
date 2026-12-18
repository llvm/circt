// RUN: circt-translate %s --emit-uhdi --uhdi-indent=0 | FileCheck %s

// Even without module metadata, ordinary instances retain the HW hierarchy.
// CHECK: "original":{"Foo8":{"name":"Foo8","vars":{"bar":
// CHECK-SAME: "Bar8":{"name":"Bar8","vars":{"x":
// CHECK-SAME: "Top8":{"vars":{"foo":
// CHECK-SAME: "original":"Foo8","generated":"Foo8","vars":{"bar":{"$inst":"bar","module":"Bar8"}}
// CHECK-SAME: "original":"Bar8","generated":"Bar8","vars":{"x":"value"}
// CHECK-SAME: "original":"Top8","generated":"Top8","vars":{"foo":{"$inst":"foo","module":"Foo8"}}
hw.module private @Foo8(in %v: i8) {
  hw.instance "bar" @Bar8(value: %v: i8) -> () loc(unknown)
} loc(unknown)
hw.module private @Bar8(in %value: i8) {
  dbg.variable "x", %value : i8 loc(unknown)
} loc(unknown)
hw.module @Top8(in %v: i8) {
  hw.instance "foo" @Foo8(v: %v: i8) -> () loc(unknown)
} loc(unknown)
