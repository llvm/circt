// RUN: circt-opt %s --hw-flatten-modules | FileCheck %s

dbg.module @AliasInfo typeName "SourceAlias"

hw.module @Leaf() {
  dbg.moduleinfo "SourceLeaf"
}

hw.module private @Inner(in %v: i8) {
  dbg.moduleinfo "SourceInner"
  hw.instance "kid" @Leaf() -> ()
  dbg.variable "value", %v : i8
}

hw.module @Top(in %x: i8) {
  dbg.moduleinfo "SourceTop"
  %alias = dbg.instance "alias" @AliasInfo
  hw.instance "aliased" @Inner(v: %x : i8) -> () scope %alias
  %here = dbg.current_scope
  hw.instance "outlined" @Inner(v: %x : i8) -> () scope %here
  hw.instance "plain" @Inner(v: %x : i8) -> ()
}

// CHECK-LABEL: hw.module @Top
// CHECK: %[[ALIAS:.*]] = dbg.instance "alias" @AliasInfo
// CHECK-NOT: dbg.moduleinfo "SourceInner"
// CHECK: %[[KID:.*]] = dbg.scope "kid", "SourceLeaf" scope %[[ALIAS]]
// CHECK: dbg.moduleinfo "SourceLeaf" scope %[[KID]]
// CHECK: hw.instance "aliased/kid" @Leaf() -> () scope %[[KID]]
// CHECK: dbg.variable "value", {{%.*}} scope %[[ALIAS]]
// CHECK: %[[HERE:.*]] = dbg.current_scope
// CHECK-NOT: dbg.moduleinfo "SourceInner"
// CHECK: %[[OUTKID:.*]] = dbg.scope "kid", "SourceLeaf" scope %[[HERE]]
// CHECK: dbg.moduleinfo "SourceLeaf" scope %[[OUTKID]]
// CHECK: hw.instance "outlined/kid" @Leaf() -> () scope %[[OUTKID]]
// CHECK: dbg.variable "value", {{%.*}} scope %[[HERE]]
// CHECK: %[[PLAIN:.*]] = dbg.scope "plain", "SourceInner"
// CHECK: dbg.moduleinfo "SourceInner" scope %[[PLAIN]]
// CHECK: %[[PLAINKID:.*]] = dbg.scope "kid", "SourceLeaf" scope %[[PLAIN]]
// CHECK: dbg.moduleinfo "SourceLeaf" scope %[[PLAINKID]]
// CHECK: hw.instance "plain/kid" @Leaf() -> () scope %[[PLAINKID]]

hw.module @UnannotatedLeaf() {
}

hw.module private @Wrapper() {
  hw.instance "leaf" @UnannotatedLeaf() -> ()
}

hw.module @ExplicitParent() {
  %outer = dbg.scope "parent", "SourceParent"
  hw.instance "wrapper" @Wrapper() -> () scope %outer
}

// CHECK-LABEL: hw.module @ExplicitParent
// CHECK: %[[OUTER:.*]] = dbg.scope "parent", "SourceParent"
// CHECK: %[[INNER:.*]] = dbg.scope "leaf", "UnannotatedLeaf" scope %[[OUTER]]
// CHECK: hw.instance "wrapper/leaf" @UnannotatedLeaf() -> () scope %[[INNER]]

hw.module @NamedLeaf(in %x: i8) {
  dbg.variable "value", %x : i8
}

hw.module @UnannotatedMid(in %x: i8) {
  hw.instance "leaf" @NamedLeaf(x: %x : i8) -> ()
}

hw.module private @DebugWrapper(in %x: i8) {
  hw.instance "mid" @UnannotatedMid(x: %x : i8) -> ()
}

hw.module @ImplicitParent(in %x: i8) {
  hw.instance "wrapper" @DebugWrapper(x: %x : i8) -> ()
}

// CHECK-LABEL: hw.module @ImplicitParent
// CHECK: %[[PARENT:.*]] = dbg.scope "wrapper", "DebugWrapper"
// CHECK: %[[CHILD:.*]] = dbg.scope "mid", "UnannotatedMid" scope %[[PARENT]]
// CHECK: hw.instance "wrapper/mid" @UnannotatedMid(x: {{%.*}}: i8) -> () scope %[[CHILD]]
