// RUN: circt-opt %s -export-verilog | FileCheck %s

// CHECK-LABEL: module StringVar
hw.module @StringVar() {
  // CHECK: string str;
  %str = sv.var : !sv.var<!sv.string>

  // CHECK: initial
  sv.initial {
    // CHECK-NEXT: automatic string procStr;
    %procStr = sv.var : !sv.var<!sv.string>
  }
}
