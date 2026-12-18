// RUN: circt-translate %s --emit-uhdi --uhdi-indent=0 | FileCheck %s

// The two implementation instances share one source scope. External ports
// and variables in an internal module both retain their physical paths.
// CHECK: "original":{"Top":{"vars":{"logical":{"type":
// CHECK-SAME: "Source":{"name":"Source","vars":{"p":{"type":0,"dir":"in"},"x":{"type":0}}}}
// CHECK-SAME: "bindings":[{"original":"Top","generated":"Top","vars":{"logical":{"$inline":["logical"]}}},{"original":"Source","generated":"Top","inline_path":["logical"],"vars":{"p":"ext.p","x":"impl.v"}}]
dbg.module @SourceDebugInfo typeName "Source"
hw.module.extern @External(in %p: i8 loc(unknown)) loc(unknown)
hw.module private @Implementation(in %v: i8) {
  dbg.moduleinfo "Other" loc(unknown)
  dbg.variable "x", %v : i8 loc(unknown)
} loc(unknown)
hw.module @Top(in %a: i8) {
  %scope = dbg.instance "logical" @SourceDebugInfo loc(unknown)
  hw.instance "ext" @External(p: %a: i8) -> () scope %scope loc(unknown)
  hw.instance "impl" @Implementation(v: %a: i8) -> () scope %scope loc(unknown)
} loc(unknown)
