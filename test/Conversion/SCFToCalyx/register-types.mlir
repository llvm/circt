// RUN: circt-opt %s --lower-scf-to-calyx -split-input-file -verify-diagnostics

// expected-error @+1 {{'func.func' op cannot lower result #1 of type 'memref<4xi32>' to a Calyx register}}
func.func @return_memref(%n: i32, %mem: memref<4xi32>) -> (i32, memref<4xi32>) {
  return %n, %mem : i32, memref<4xi32>
}

// -----

func.func @select_memref(%cond: i1, %a: memref<4xi32>, %b: memref<4xi32>) -> i32 {
  // expected-error @+1 {{'scf.if' op cannot lower result #0 of type 'memref<4xi32>' to a Calyx register}}
  %mem = scf.if %cond -> (memref<4xi32>) {
    scf.yield %a : memref<4xi32>
  } else {
    scf.yield %b : memref<4xi32>
  }
  %c0 = arith.constant 0 : index
  %v = memref.load %mem[%c0] : memref<4xi32>
  return %v : i32
}

// -----

func.func @carry_memref(%cond: i1, %mem: memref<4xi32>) {
  // expected-error @+1 {{'scf.while' op cannot lower iteration argument #0 of type 'memref<4xi32>' to a Calyx register}}
  %res = scf.while (%arg = %mem) : (memref<4xi32>) -> memref<4xi32> {
    scf.condition(%cond) %arg : memref<4xi32>
  } do {
  ^bb0(%arg: memref<4xi32>):
    scf.yield %arg : memref<4xi32>
  }
  return
}

// -----

func.func @while_memref_result(%cond: i1, %mem: memref<4xi32>, %n: i32) {
  // expected-error @+1 {{'scf.while' op cannot lower result #0 of type 'memref<4xi32>' to a Calyx register}}
  %res = scf.while (%arg = %n) : (i32) -> memref<4xi32> {
    scf.condition(%cond) %mem : memref<4xi32>
  } do {
  ^bb0(%arg: memref<4xi32>):
    scf.yield %n : i32
  }
  return
}
