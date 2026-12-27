// RUN: circt-opt %s | circt-opt | FileCheck %s

// CHECK-LABEL: module
module {
  // CHECK-LABEL: func @i20x5array(%{{.*}}: !hw.array<5xi20>)
  func.func @i20x5array(%A: !hw.array<5 x i20>) {
    return
  }

  // CHECK-LABEL: func @si20x5array(%{{.*}}: !hw.array<5xsi20>)
  func.func @si20x5array(%A: !hw.array<5 x si20>) {
    return
  }

  // CHECK-LABEL: func @inoutType(%arg0: !hw.inout<i42>) {
  func.func @inoutType(%arg0: !hw.inout<i42>) {
    return
  }

  // CHECK-LABEL: func @structType(%arg0: !hw.struct<>, %arg1: !hw.struct<foo: i32, bar: i4, baz: !hw.struct<foo: i7>, "123": i42>) {
  func.func @structType(%SE: !hw.struct<>, %SF: !hw.struct<foo: i32, bar: i4, baz: !hw.struct<foo: i7>, "123": i42>) {
    return
  }

  // CHECK-LABEL: func @unionType(%arg0: !hw.union<foo: i32, bar: i4 offset 8, baz: !hw.struct<foo: i7>>) {
  func.func @unionType(%SF: !hw.union<foo: i32, bar: i4 offset 8, baz: !hw.struct<foo: i7>>) {
    return
  }

  // CHECK-LABEL: nestedType
  func.func @nestedType(
    // CHECK: %arg0: !hw.inout<array<42xi8>>,
    %arg0: !hw.inout<!hw.array<42xi8>>,
     // CHECK: %arg1: !hw.inout<array<42xi8>>,
    %arg1: !hw.inout<array<42xi8>>,
    // CHECK: %arg2: !hw.inout<array<2xarray<42xi8>>>
    %arg2: !hw.inout<array<2xarray<42xi8>>>,

    // CHECK: %arg3: !hw.inout<uarray<42xi8>>,
    %arg3: !hw.inout<uarray<42xi8>>,
    // CHECK: %arg4: !hw.inout<uarray<2xarray<42xi8>>>
    %arg4: !hw.inout<uarray<2xarray<42xi8>>>) {
    return
  }

  // CHECK-LABEL: aliasedAggregates
  func.func @aliasedAggregates(%i: i1) {
    // CHECK: !hw.typealias<@ns::@bar, !hw.struct<a: i1, b: i1>>
    %0 = hw.struct_create(%i, %i) : !hw.typealias<@ns::@bar, !hw.struct<a: i1, b: i1>>
    // CHECK: !hw.typealias<@ns::@bar, !hw.union<a: i1, b: i1>>
    %1 = hw.union_create "a", %i : !hw.typealias<@ns::@bar, !hw.union<a: i1, b: i1>>
    return
  }

  // CHECK-LABEL: func @nestedUnionArray
  func.func @nestedUnionArray(
    // CHECK: %arg0: !hw.array<4xunion<u8: i8, u16: i16>>
    %arg0: !hw.array<4x!hw.union<u8: i8, u16: i16>>) {
    return
  }

  // CHECK-LABEL: func @zeroLengthArrayHexPrefix
  func.func @zeroLengthArrayHexPrefix(
    // CHECK: %arg0: !hw.inout<array<0xarray<2xi8>>>,
    %arg0: !hw.inout<!hw.array<0x!hw.array<2xi8>>>,
    // CHECK: %arg1: !hw.uarray<0xenum<A, B>>,
    %arg1: !hw.uarray<0x!hw.enum<A, B>>,
    // CHECK: %arg2: !hw.array<0xf32>,
    %arg2: !hw.array<0xf32>,
    // CHECK: %arg3: !hw.array<0xbf16>
    %arg3: !hw.array<0xbf16>) {
    return
  }

  // CHECK-LABEL: hw.module @zeroLengthArrayConst
  // CHECK-SAME: out o : !hw.array<0xarray<2xi8>>
  hw.module @zeroLengthArrayConst(out o : !hw.array<0x!hw.array<2xi8>>) {
    // CHECK: hw.aggregate_constant [] : !hw.array<0xarray<2xi8>>
    %c = hw.aggregate_constant [] : !hw.array<0x!hw.array<2xi8>>
    hw.output %c : !hw.array<0x!hw.array<2xi8>>
  }
}
