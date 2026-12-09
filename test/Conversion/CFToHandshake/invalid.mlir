// RUN: circt-opt -lower-cf-to-handshake %s -split-input-file -verify-diagnostics

func.func @multidim() -> i32 {
  // expected-error @+1 {{memref's must be both statically sized and unidimensional.}}
  %0 = memref.alloc() : memref<2x2xi32>
  %idx = arith.constant 0 : index
  %1 = memref.load %0[%idx, %idx] : memref<2x2xi32>
  return %1 : i32
}

// -----

func.func @dynsize(%dyn : index) -> i32{
  // expected-error @+1 {{memref's must be both statically sized and unidimensional.}}
  %0 = memref.alloc(%dyn) : memref<?xi32>
  %idx = arith.constant 0 : index
  %1 = memref.load %0[%idx] : memref<?xi32>
  return %1 : i32
}

// -----

func.func @singleton() -> (){
  // expected-error @+1 {{memref's must be both statically sized and unidimensional.}}
  %0 = memref.alloc() : memref<i32>
  %1 = memref.load %0[] : memref<i32>
  return
}

// -----

func.func @non_canon_loop(%arg0 : memref<100xi32>, %arg1 : i32) -> i32 {
  // expected-error @below {{expected cmerges to have two operands}}
  %c0_i32 = arith.constant 0 : i32
  %c100 = arith.constant 100 : index
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c = arith.cmpi slt, %arg1, %c0_i32 : i32
  cf.cond_br %c, ^bb1(%c0 : index) , ^bbx
^bbx:
  // Jump directly to the loop body, skipping the header
  cf.br ^bb2(%c0 : index)
^bb1(%0: index):  // Actual loop header. 2 preds: ^bb0, ^bb2
  %1 = arith.cmpi slt, %0, %c100 : index
  cf.cond_br %1, ^bb2(%c0 : index), ^bb3
^bb2(%i : index):  // Also a loop header, due to ^bbx pred: ^bb1, ^bbx
  %2 = arith.index_cast %i : index to i32
  memref.store %2, %arg0[%i] : memref<100xi32>
  %3 = arith.addi %i, %c1 : index
  cf.br ^bb1(%3 : index)
^bb3:  // pred: ^bb1
  return %c0_i32 : i32
}

// -----

// A subview would get a memory of its own, separate from its base.

func.func @subview(%a: memref<4xi32>, %o: memref<4xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %m = memref.alloc() : memref<4xi32>
  %v = memref.load %a[%c0] : memref<4xi32>
  memref.store %v, %m[%c1] : memref<4xi32>
  %s = memref.subview %m[1] [2] [1] : memref<4xi32> to memref<2xi32, strided<[1], offset: 1>>
  // expected-error @+1 {{'memref.load' op accesses a memref that is neither a function argument nor an allocation, which is not supported}}
  %w = memref.load %s[%c0] : memref<2xi32, strided<[1], offset: 1>>
  memref.store %w, %o[%c0] : memref<4xi32>
  return
}

// -----

func.func @subview_store_in_loop(%arg0: memref<4xi32>, %arg1: memref<8xi32>) {
  %subview = memref.subview %arg1[0] [4] [1] : memref<8xi32> to memref<4xi32, strided<[1]>>
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  cf.br ^bb1(%c0 : index)
^bb1(%0: index):
  %1 = arith.cmpi slt, %0, %c4 : index
  cf.cond_br %1, ^bb2, ^bb3
^bb2:
  %2 = memref.load %arg0[%0] : memref<4xi32>
  // expected-error @+1 {{'memref.store' op accesses a memref that is neither a function argument nor an allocation, which is not supported}}
  memref.store %2, %subview[%0] : memref<4xi32, strided<[1]>>
  %3 = arith.addi %0, %c1 : index
  cf.br ^bb1(%3 : index)
^bb3:
  return
}

// -----

func.func @loop_carried_memref(%a: memref<4xi32>, %o: memref<4xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  cf.br ^bb1(%c0, %a : index, memref<4xi32>)
^bb1(%i: index, %m: memref<4xi32>):
  %p = arith.cmpi slt, %i, %c3 : index
  cf.cond_br %p, ^bb2, ^bb3
^bb2:
  %j = arith.addi %i, %c1 : index
  cf.br ^bb1(%j, %m : index, memref<4xi32>)
^bb3:
  // expected-error @+1 {{'memref.load' op accesses a memref that is neither a function argument nor an allocation, which is not supported}}
  %v = memref.load %m[%c0] : memref<4xi32>
  memref.store %v, %o[%c0] : memref<4xi32>
  return
}
