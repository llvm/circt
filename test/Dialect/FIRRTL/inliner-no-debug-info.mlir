// RUN: circt-opt --split-input-file --pass-pipeline='builtin.module(firrtl.circuit(firrtl-inliner{emit-debug-info=false}))' %s | FileCheck %s --check-prefix=OFF

// Inlining leaves scopes absent when debug info is disabled.
// OFF-LABEL: firrtl.circuit "NoScopes"
firrtl.circuit "NoScopes" {
  // OFF: firrtl.module @NoScopes
  // OFF-NOT: dbg.scope
  // OFF: dbg.variable "a", {{%.+}} :
  // OFF-NEXT: firrtl.instance foo_leaf @Leaf(){{$}}
  firrtl.module @NoScopes() {
    firrtl.instance foo @Foo()
  }
  firrtl.module private @Foo() attributes {annotations = [{class = "firrtl.passes.InlineAnnotation"}]} {
    %wire = firrtl.wire : !firrtl.uint<1>
    dbg.variable "a", %wire : !firrtl.uint<1>
    firrtl.instance leaf @Leaf()
  }
  firrtl.module private @Leaf() {}
}

// -----

// An explicit parent scope survives inlining both modules in one pass.
// OFF-LABEL: firrtl.circuit "Scoped"
firrtl.circuit "Scoped" {
  firrtl.module @Scoped() {
    // OFF: [[SRC:%.+]] = dbg.scope "src", "Mid"
    // OFF: [[CHILD:%.+]] = dbg.scope "c", "Child" scope [[SRC]]
    // OFF: dbg.variable "x", {{%.+}} scope [[CHILD]] :
    %s = dbg.scope "src", "Mid"
    firrtl.instance m @Mid() scope %s
  }
  firrtl.module private @Mid() attributes {annotations = [{class = "firrtl.passes.InlineAnnotation"}]} {
    firrtl.instance c @Child()
  }
  firrtl.module private @Child() attributes {annotations = [{class = "firrtl.passes.InlineAnnotation"}]} {
    %x = firrtl.constant 1 : !firrtl.uint<1>
    dbg.variable "x", %x : !firrtl.uint<1>
  }
}

// -----

// Only the child is inlined. The parent still inherits an explicit scope.
firrtl.circuit "Retained" {
  firrtl.module @Retained() {
    // OFF: [[SRC:%.+]] = dbg.scope "src", "Mid"
    %s = dbg.scope "src", "Mid"
    firrtl.instance m @Mid() scope %s
  }
  // OFF-LABEL: firrtl.module private @Mid()
  // OFF: [[CHILD:%.+]] = dbg.scope "c", "Child"{{$}}
  // OFF: dbg.variable "x", {{%.+}} scope [[CHILD]] :
  firrtl.module private @Mid() {
    firrtl.instance c @Child()
  }
  firrtl.module private @Child() attributes {annotations = [{class = "firrtl.passes.InlineAnnotation"}]} {
    %x = firrtl.constant 1 : !firrtl.uint<1>
    dbg.variable "x", %x : !firrtl.uint<1>
  }
}
