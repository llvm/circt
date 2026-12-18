// RUN: circt-opt %s --split-input-file --firrtl-inject-dut-hier=emit-debug-info --lower-firrtl-to-hw --hw-flatten-modules | FileCheck %s
// RUN: circt-opt %s --split-input-file --firrtl-inject-dut-hier --lower-firrtl-to-hw --hw-flatten-modules | FileCheck %s

// The generated wrapper must not introduce a source scope.
firrtl.circuit "Top" attributes {
  annotations = [{class = "sifive.enterprise.firrtl.InjectDUTHierarchyAnnotation", name = "Foo"}]
} {
  firrtl.module private @DUT() attributes {annotations = [{class = "sifive.enterprise.firrtl.MarkDUTAnnotation"}]} {
    %x = firrtl.constant 1 : !firrtl.uint<1>
    dbg.variable "x", %x : !firrtl.uint<1>
  }
  firrtl.module @Top() {
    firrtl.instance dut @DUT()
    %s = dbg.scope "src", "Source"
    firrtl.instance other @DUT() scope %s
  }
}
// CHECK-LABEL: hw.module @Top
// CHECK: [[DUT:%.+]] = dbg.scope "dut", "DUT"{{$}}
// CHECK: dbg.variable "x", {{%.+}} scope [[DUT]] : i1
// CHECK: [[SRC:%.+]] = dbg.scope "src", "Source"{{$}}
// CHECK: dbg.variable "x", {{%.+}} scope [[SRC]] : i1

// -----

// Renaming the outer module must preserve the original DUT type.
firrtl.circuit "Moved" attributes {
  annotations = [{class = "sifive.enterprise.firrtl.InjectDUTHierarchyAnnotation", name = "Foo", moveDut = true}]
} {
  firrtl.module private @DUT() attributes {annotations = [{class = "sifive.enterprise.firrtl.MarkDUTAnnotation"}]} {
    %x = firrtl.constant 1 : !firrtl.uint<1>
    dbg.variable "x", %x : !firrtl.uint<1>
  }
  firrtl.module @Moved() {
    firrtl.instance dut @DUT()
    %s = dbg.scope "src", "Source"
    firrtl.instance other @DUT() scope %s
  }
}
// CHECK-LABEL: hw.module @Moved
// CHECK: [[DUT:%.+]] = dbg.scope "dut", "DUT"{{$}}
// CHECK: dbg.variable "x", {{%.+}} scope [[DUT]] : i1
// CHECK: [[SRC:%.+]] = dbg.scope "src", "Source"{{$}}
// CHECK: dbg.variable "x", {{%.+}} scope [[SRC]] : i1

// -----

firrtl.circuit "Nested" attributes {
  annotations = [{class = "sifive.enterprise.firrtl.InjectDUTHierarchyAnnotation", name = "Foo", moveDut = false}]
} {
  firrtl.module private @DUT() attributes {annotations = [{class = "sifive.enterprise.firrtl.MarkDUTAnnotation"}]} {
    %x = firrtl.constant 1 : !firrtl.uint<1>
    dbg.variable "x", %x : !firrtl.uint<1>
  }
  firrtl.module private @Mid() {
    firrtl.instance dut @DUT()
  }
  firrtl.module @Nested() {
    %s = dbg.scope "src", "Mid"
    firrtl.instance m @Mid() scope %s
  }
}
// CHECK-LABEL: hw.module @Nested
// CHECK: [[SRC:%.+]] = dbg.scope "src", "Mid"{{$}}
// CHECK: [[DUT:%.+]] = dbg.scope "dut", "DUT" scope [[SRC]]
// CHECK: dbg.variable "x", {{%.+}} scope [[DUT]] : i1

// -----

firrtl.circuit "NestedMoved" attributes {
  annotations = [{class = "sifive.enterprise.firrtl.InjectDUTHierarchyAnnotation", name = "Foo", moveDut = true}]
} {
  firrtl.module private @DUT() attributes {annotations = [{class = "sifive.enterprise.firrtl.MarkDUTAnnotation"}]} {
    %x = firrtl.constant 1 : !firrtl.uint<1>
    dbg.variable "x", %x : !firrtl.uint<1>
  }
  firrtl.module private @Mid() {
    firrtl.instance dut @DUT()
  }
  firrtl.module @NestedMoved() {
    %s = dbg.scope "src", "Mid"
    firrtl.instance m @Mid() scope %s
  }
}
// CHECK-LABEL: hw.module @NestedMoved
// CHECK: [[SRC:%.+]] = dbg.scope "src", "Mid"{{$}}
// CHECK: [[DUT:%.+]] = dbg.scope "dut", "DUT" scope [[SRC]]
// CHECK: dbg.variable "x", {{%.+}} scope [[DUT]] : i1
