// RUN: circt-opt --split-input-file %s --hw-flatten-modules | FileCheck %s
// RUN: circt-opt --split-input-file %s --hw-flatten-modules="hw-inline-all=false hw-inline-no-outputs=false hw-inline-small=false hw-inline-empty=false" | circt-opt --split-input-file --hw-flatten-modules | FileCheck %s

hw.module @Leaf() {}
hw.module private @Child() {
  hw.instance "leaf" @Leaf() -> ()
}
hw.module private @Mid() {
  hw.instance "c" @Child() -> ()
  hw.instance "d" @Child() -> ()
}
// Both paths through Child need their own source hierarchy.
hw.module private @Other() {
  hw.instance "kid" @Child() -> ()
}
hw.module @Top() {
  %s = dbg.scope "src", "Mid"
  hw.instance "m" @Mid() -> () scope %s
  hw.instance "o" @Other() -> ()
}
// CHECK-LABEL: hw.module @Top
// CHECK: [[SRC:%.+]] = dbg.scope "src", "Mid"
// CHECK: [[C:%.+]] = dbg.scope "c", "Child" scope [[SRC]]
// CHECK: [[CL:%.+]] = dbg.scope "leaf", "Leaf" scope [[C]]
// CHECK: hw.instance "m/c/leaf" {{.*}} scope [[CL]]
// CHECK: [[D:%.+]] = dbg.scope "d", "Child" scope [[SRC]]
// CHECK: [[DL:%.+]] = dbg.scope "leaf", "Leaf" scope [[D]]
// CHECK: hw.instance "m/d/leaf" {{.*}} scope [[DL]]
// CHECK: [[O:%.+]] = dbg.scope "o", "Other"
// CHECK: [[K:%.+]] = dbg.scope "kid", "Child" scope [[O]]
// CHECK: [[KL:%.+]] = dbg.scope "leaf", "Leaf" scope [[K]]
// CHECK: hw.instance "o/kid/leaf" {{.*}} scope [[KL]]

// -----

hw.module @Leaf() {}
hw.module private @Child() {
  hw.instance "leaf" @Leaf() -> ()
}
hw.module private @Mid() {
  %x = hw.constant true
  dbg.variable "x", %x : i1
  hw.instance "c" @Child() -> ()
  hw.instance "d" @Child() -> ()
}
hw.module @Top() {
  hw.instance "m" @Mid() -> ()
}
// CHECK-LABEL: hw.module @Top
// CHECK: [[MID:%.+]] = dbg.scope "m", "Mid"
// CHECK: dbg.variable "x", {{%.+}} scope [[MID]]
// CHECK: [[C:%.+]] = dbg.scope "c", "Child" scope [[MID]]
// CHECK: [[LEAF:%.+]] = dbg.scope "leaf", "Leaf" scope [[C]]
// CHECK: hw.instance "m/c/leaf" @Leaf() -> () scope [[LEAF]]

// -----

// HW allows the parent scope to appear after its child.
hw.module private @Child(in %x: i1) {
  %c = dbg.scope "c", "C" scope %p {dbg.scopeId = distinct[1]<>}
  %p = dbg.scope "p", "P" {dbg.scopeId = distinct[0]<>}
  dbg.variable "x", %x scope %c : i1
}
hw.module @Top(in %x: i1) {
  %p = dbg.scope "p", "P" {dbg.scopeId = distinct[0]<>}
  %c = dbg.scope "c", "C" scope %p {dbg.scopeId = distinct[1]<>}
  dbg.variable "y", %x scope %c : i1
  %s = dbg.current_scope
  hw.instance "i" @Child(x: %x : i1) -> () scope %s
}
// CHECK-LABEL: hw.module @Top
// CHECK: [[P:%.+]] = dbg.scope "p", "P"
// CHECK: [[C:%.+]] = dbg.scope "c", "C" scope [[P]]
// CHECK: dbg.variable "y", %x scope [[C]]
// CHECK-NOT: dbg.scope
// CHECK: dbg.variable "x", %x scope [[C]]

// -----

// The public module stays in the design, but its private child is inlined.
hw.module @Leaf() {}
hw.module private @Child() {
  hw.instance "leaf" @Leaf() -> ()
}
hw.module @Public() {
  hw.instance "c" @Child() -> ()
}
hw.module @Top() {
  %s = dbg.scope "src", "Public"
  hw.instance "m" @Public() -> () scope %s
}
// CHECK-LABEL: hw.module @Public
// CHECK: [[C:%.+]] = dbg.scope "c", "Child"
// CHECK: [[L:%.+]] = dbg.scope "leaf", "Leaf" scope [[C]]
// CHECK: hw.instance "c/leaf" @Leaf() -> () scope [[L]]
