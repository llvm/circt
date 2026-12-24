// RUN: circt-opt --verify-roundtrip %s | FileCheck %s

module {
  func.func @Test() {
    %0 = arith.constant 0 : i2

    // CHECK: %{{.+}} = dbg.enum %{{.*}}, "pkg.MyState", {A = 0 : i64, B = 1 : i64} : i2
    %e = dbg.enum %0, "pkg.MyState", {A = 0 : i64, B = 1 : i64} : i2
    dbg.variable "v", %e : !dbg.enum

    // CHECK: %{{.+}} = dbg.enum %{{.*}}, "other.MyState", {A = 0 : i64, B = 1 : i64} : i2
    %f = dbg.enum %0, "other.MyState", {A = 0 : i64, B = 1 : i64} : i2
    dbg.variable "w", %f : !dbg.enum

    return
  }
}
