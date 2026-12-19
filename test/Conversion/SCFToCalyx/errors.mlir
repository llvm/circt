// XFAIL: mlir-expensive-checks
// See https://github.com/llvm/circt/issues/7047
// RUN: circt-opt --lower-scf-to-calyx %s -split-input-file -verify-diagnostics

// expected-error @+1 {{Module contains multiple functions, but no top level function was set. Please see --top-level-function}}
module {
  func.func @f1() {
    return
  }
  func.func @f2() {
    return
  }
}

// -----

func.func @main() {
  cf.br ^bb1
^bb1:
  cf.br ^bb2
^bb2:
  // expected-error @+1 {{CFG backedge detected. Loops must be raised to 'scf.while' or 'scf.for' operations.}}
  cf.br ^bb1
}

// -----
func.func @sum() -> (i32) {
  %sum_0 = arith.constant 0 : i32
  %c0 = arith.constant 0 : index  
  %c10 = arith.constant 10 : index  
  %c1 = arith.constant 1 : index 
  %c1_i32 =  arith.constant 1 : i32 
  %sum = scf.for %iv = %c0 to %c10 step %c1
      iter_args(%sum_iter = %sum_0) -> (i32) {
    %sum_next = arith.addi %sum_iter, %c1_i32 : i32
    // expected-error @+1 {{Currently do not support non-empty yield operations inside for loops. Run --scf-for-to-while before running --scf-to-calyx.}}
    scf.yield %sum_next : i32
  }
  return %sum : i32
}

// -----
module {
  func.func @main(%upper_bound: index) {
    %alloca_1 = memref.alloca() : memref<40xi32>
    %c0_11 = arith.constant 0 : index
    %c1_13 = arith.constant 1 : index
    %c2_32 = arith.constant 2 : i32
    // expected-error @+1 {{Loop bound not statically known. Should transform into while loop using `--scf-for-to-while` before running --lower-scf-to-calyx.}}
    scf.for %arg0 = %c0_11 to %upper_bound step %c1_13 {
      %0 = memref.load %alloca_1[%arg0] : memref<40xi32>
      %2 = arith.addi %0, %c2_32 : i32
      memref.store %2, %alloca_1[%arg0] : memref<40xi32>
    }
    return
  }
}

// -----

module {
  func.func @main(%arg0: i32) {
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %alloc = memref.alloc() : memref<6xi32>
    // expected-error @+1{{AffineParallelUnroll must be run in order to lower scf.parallel}}
    scf.parallel (%arg2) = (%c0) to (%c1) step (%c1) {
      scf.execute_region {
        memref.store %arg0, %alloc[%arg2] : memref<6xi32>
        scf.yield
      }
    }
    return
  }
}


// -----

// The wrapper component built for the memref arguments of @main must not hide
// this error.

module {
  func.func @main(%a: memref<4xi32>, %b: memref<4xi32>) {
    %c0 = arith.constant 0 : index
    // expected-error @+1 {{Unhandled operation during BuildOpGroups()}}
    %s = memref.subview %a[0] [2] [1] : memref<4xi32> to memref<2xi32, strided<[1]>>
    %0 = memref.load %s[%c0] : memref<2xi32, strided<[1]>>
    memref.store %0, %b[%c0] : memref<4xi32>
    return
  }
}

// -----

module {
  func.func @main(%a: memref<4xi32>, %b: memref<4xi32>, %o: memref<4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %r = scf.for %i = %c0 to %c3 step %c1 iter_args(%m = %a) -> (memref<4xi32>) {
      // expected-error @+1 {{Currently do not support non-empty yield operations inside for loops}}
      scf.yield %b : memref<4xi32>
    }
    %v = memref.load %r[%c0] : memref<4xi32>
    memref.store %v, %o[%c0] : memref<4xi32>
    return
  }
}

// -----

module {
  func.func @main(%o: memref<4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %z = arith.constant 0 : i32
    // expected-error @+1 {{do-while loops not supported}}
    %r:2 = scf.while (%x = %z, %i = %c0) : (i32, index) -> (i32, index) {
      %p = arith.cmpi slt, %i, %c3 : index
      %y = arith.addi %x, %x : i32
      scf.condition(%p) %y, %i : i32, index
    } do {
    ^bb0(%x: i32, %i: index):
      %j = arith.addi %i, %c1 : index
      scf.yield %x, %j : i32, index
    }
    memref.store %r#0, %o[%c0] : memref<4xi32>
    return
  }
}
