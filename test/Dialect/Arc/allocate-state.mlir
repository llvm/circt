// RUN: circt-opt %s --arc-allocate-state=trace-taps=false | FileCheck %s --check-prefixes=CHECK,NOTAPS
// RUN: circt-opt %s --arc-allocate-state=trace-taps=true  | FileCheck %s --check-prefixes=CHECK,TAPS

// CHECK-LABEL: arc.model @test
// CHECK-SAME:  storageBytes 5797
// NOTAPS-NOT:  traceTaps
// TAPS-SAME:   traceTaps [#arc.trace_tap<i16, 5794, ["foo", "bar"]>, #arc.trace_tap<i1, 5796, ["baz"]>]
arc.model @test io !hw.modty<input x : i1, output y : i1> {
^bb0(%arg0: !arc.storage):
  // CHECK-NEXT: ([[PTR:%.+]]: !arc.storage):
  %0 = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i1>
  arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i8>
  arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i16>
  arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i32>
  arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i64>
  arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i1> // make sure the current offset is not already 16-byte aligned
  arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i9001>
  %1 = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i1>
  // CHECK-NEXT: arc.alloc_state [[PTR]] {offset = 24 : i32}
  // CHECK-NEXT: arc.alloc_state [[PTR]] {offset = 25 : i32}
  // CHECK-NEXT: arc.alloc_state [[PTR]] {offset = 26 : i32}
  // CHECK-NEXT: arc.alloc_state [[PTR]] {offset = 28 : i32}
  // CHECK-NEXT: arc.alloc_state [[PTR]] {offset = 32 : i32}
  // CHECK-NEXT: arc.alloc_state [[PTR]] {offset = 40 : i32}
  // CHECK-NEXT: arc.alloc_state [[PTR]] {offset = 48 : i32}
  // CHECK-NEXT: arc.alloc_state [[PTR]] {offset = 1174 : i32}
  arc.alloc_memory %arg0 : (!arc.storage) -> !arc.memory<4 x i1, i1>
  arc.alloc_memory %arg0 : (!arc.storage) -> !arc.memory<4 x i8, i1>
  arc.alloc_memory %arg0 : (!arc.storage) -> !arc.memory<4 x i16, i1>
  arc.alloc_memory %arg0 : (!arc.storage) -> !arc.memory<4 x i32, i1>
  arc.alloc_memory %arg0 : (!arc.storage) -> !arc.memory<4 x i64, i1>
  arc.alloc_memory %arg0 : (!arc.storage) -> !arc.memory<4 x i9001, i1>
  // CHECK-NEXT: arc.alloc_memory [[PTR]] {offset = 1176 : i32, stride = 1 : i32} : (!arc.storage) -> !arc.memory<4 x i1, i1>
  // CHECK-NEXT: arc.alloc_memory [[PTR]] {offset = 1180 : i32, stride = 1 : i32} : (!arc.storage) -> !arc.memory<4 x i8, i1>
  // CHECK-NEXT: arc.alloc_memory [[PTR]] {offset = 1184 : i32, stride = 2 : i32} : (!arc.storage) -> !arc.memory<4 x i16, i1>
  // CHECK-NEXT: arc.alloc_memory [[PTR]] {offset = 1200 : i32, stride = 4 : i32} : (!arc.storage) -> !arc.memory<4 x i32, i1>
  // CHECK-NEXT: arc.alloc_memory [[PTR]] {offset = 1216 : i32, stride = 8 : i32} : (!arc.storage) -> !arc.memory<4 x i64, i1>
  // CHECK-NEXT: arc.alloc_memory [[PTR]] {offset = 1248 : i32, stride = 1136 : i32} : (!arc.storage) -> !arc.memory<4 x i9001, i1>
  arc.root_input "x", %arg0 : (!arc.storage) -> !arc.state<i1>
  arc.root_output "y", %arg0 : (!arc.storage) -> !arc.state<i1>
  // CHECK-NEXT: arc.root_input "x", [[PTR]] {offset = 5792 : i32}
  // CHECK-NEXT: arc.root_output "y", [[PTR]] {offset = 5793 : i32}
  %2 = arc.alloc_state %arg0 {names = ["foo", "bar"]} : (!arc.storage) -> !arc.state<i16>
  %3 = arc.alloc_state %arg0 {name = "baz"} : (!arc.storage) -> !arc.state<i1>
  // CHECK-NEXT: arc.alloc_state [[PTR]] {names = ["foo", "bar"], offset = 5794 : i32}
  // CHECK-NEXT: arc.alloc_state [[PTR]] {name = "baz", offset = 5796 : i32}

  // Each use of a state gets a local accessor.
  // CHECK-NEXT: arc.initial {
  arc.initial {
    // CHECK-NEXT: scf.execute_region {
    scf.execute_region {
      // CHECK-NEXT: [[STATE:%.+]] = arc.storage.get [[PTR]][24] : !arc.storage -> !arc.state<i1>
      // CHECK-NEXT: arc.state_read [[STATE]] : <i1>
      arc.state_read %0 : <i1>
      // CHECK-NEXT: [[STATE:%.+]] = arc.storage.get [[PTR]][1174] : !arc.storage -> !arc.state<i1>
      // CHECK-NEXT: arc.state_read [[STATE]] : <i1>
      arc.state_read %1 : <i1>
      scf.yield
    }
  }

  // CHECK: arc.initial {
  arc.initial {
    %cstCAFE = hw.constant 0xCAFE: i16
    %cstTrue = hw.constant 1 : i1
    // CHECK: [[STATE:%.+]] = arc.storage.get [[PTR]][5794] : !arc.storage -> !arc.state<i16>
    // TAPS-NEXT:   arc.state_write [[STATE]] = %{{.+}} tap @test[0] : <i16>
    // NOTAPS-NEXT: arc.state_write [[STATE]] = %{{.+}} : <i16>
    arc.state_write %2 = %cstCAFE : !arc.state<i16>
    scf.execute_region {
      // CHECK: [[STATE:%.+]] = arc.storage.get [[PTR]][5796] : !arc.storage -> !arc.state<i1>
      // TAPS-NEXT:   arc.state_write [[STATE]] = %{{.+}} tap @test[1] : <i1>
      // NOTAPS-NEXT: arc.state_write [[STATE]] = %{{.+}} : <i1>
      arc.state_write %3 = %cstTrue : !arc.state<i1>
      scf.yield
    }
  }
}

// CHECK-LABEL: arc.model @StructPadding
// CHECK-SAME:  storageBytes 28
arc.model @StructPadding io !hw.modty<> {
^bb0(%arg0: !arc.storage):
  // This !hw.struct is only 19 bits wide, but mapped to an !llvm.struct, each
  // field gets byte-aligned.
  arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!hw.struct<tag: i5, sign_ext: i1, offset: i3, size: i2>>
}

// CHECK-LABEL: arc.model @ArrayPadding
// CHECK-SAME:  storageBytes 28
arc.model @ArrayPadding io !hw.modty<> {
^bb0(%arg0: !arc.storage):
  // This !hw.array is only 18 bits wide, but mapped to an !llvm.array, each
  // element gets aligned to the next power-of-two.
  arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!hw.array<2xi9>>
}

// CHECK-LABEL: arc.model @UnionMaxVariant
// CHECK-SAME:  storageBytes 32
arc.model @UnionMaxVariant io !hw.modty<> {
^bb0(%arg0: !arc.storage):
  // A !hw.union is sized by its largest variant, not the sum of its variants,
  // so this allocates 8 bytes for the i64 rather than 9 for both fields.
  arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!hw.union<small: i8, big: i64>>
}

// CHECK-LABEL: arc.model @UnionVariantPadding
// CHECK-SAME:  storageBytes 26
arc.model @UnionVariantPadding io !hw.modty<> {
^bb0(%arg0: !arc.storage):
  // Like struct fields and array elements, each variant is widened to a byte
  // and aligned to a power of two: the i9 maps to 16 bits, giving 2 bytes.
  arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!hw.union<x: i9, y: i3>>
}

// CHECK-LABEL: arc.model @UnionOffset
// CHECK-SAME:  storageBytes 41
arc.model @UnionOffset io !hw.modty<> {
^bb0(%arg0: !arc.storage):
  // An explicit per-variant bit offset is honored when sizing the union: the
  // i8 sits at bit 64, requiring 9 bytes of storage.
  arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!hw.union<x: i8 offset 64, y: i8>>
}

// CHECK-LABEL: arc.model @UnionNested
// CHECK-SAME:  storageBytes 28
arc.model @UnionNested io !hw.modty<> {
^bb0(%arg0: !arc.storage):
  // Variant widths are computed recursively, so the larger struct variant of
  // two i16 fields determines the 4-byte size.
  arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!hw.union<x: !hw.struct<a: i16, b: i16>, y: i8>>
}

// Check that we always allocate some bytes for the header
// CHECK-LABEL: arc.model @HeaderOnly
// CHECK-SAME:  storageBytes {{[1-9]}}
arc.model @HeaderOnly io !hw.modty<> {
  ^bb0(%arg0: !arc.storage):
}
