// RUN: circt-translate --emit-uhdi %s --verify-diagnostics | %PYTHON% -m json.tool --sort-keys --compact | FileCheck %s

// DebugInfo infers ports and wires when no variables were declared.
// The output and its driver have distinct Verilog names.
hw.module @Pass(in %a: i8 loc(unknown), out b: i8 loc(unknown)) {
  %w = hw.wire %a {hw.verilogName = "w_0"} : i8 loc(unknown)
  %0 = hw.wire %a : i8
  hw.output %w : i8
} loc(unknown)

// CHECK: "generated":"Pass","original":"Pass","vars":{"a":"a","b":"b","w":"w_0"}
// CHECK-SAME: "generated":"Mixed","original":"Mixed","vars":{"valid":"x"}
// CHECK-SAME: "original":{
// CHECK-SAME: "Pass":{"vars":{"a":{"dir":"in","type":0},"b":{"dir":"out","type":0},"w":{"type":0}}}

// A dbg.array can contain differently named types with the same IR type.
// Avoid reporting the first element's type for the entire array.
hw.module @Mixed(in %x: i8) {
  %a = dbg.value %x typeName "A" : i8
  %b = dbg.value %x typeName "B" : i8
  %mixed = dbg.array [%a, %b] : !dbg.value
  // expected-warning @+1 {{cannot describe UHDI type of 'mixed'}}
  dbg.variable "mixed", %mixed : !dbg.array
  dbg.variable "valid", %a : !dbg.value loc(unknown)
} loc(unknown)
