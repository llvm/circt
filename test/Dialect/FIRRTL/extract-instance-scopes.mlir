// RUN: circt-opt --split-input-file %s --firrtl-extract-instances=emit-debug-info --lower-firrtl-to-hw --hw-flatten-modules | FileCheck %s --implicit-check-not="= dbg.scope " --check-prefixes=CHECK,HW
// RUN: circt-opt --split-input-file %s --firrtl-extract-instances --lower-firrtl-to-hw --hw-flatten-modules | FileCheck %s --implicit-check-not="= dbg.scope " --check-prefixes=CHECK,HW
// RUN: circt-opt --split-input-file %s --firrtl-extract-instances=emit-debug-info --firrtl-inliner=emit-debug-info | FileCheck %s --implicit-check-not="= dbg.scope " --check-prefixes=CHECK,FIR

firrtl.circuit "Top" {
  firrtl.extmodule @BBox() attributes {
    annotations = [{class = "sifive.enterprise.firrtl.ExtractBlackBoxAnnotation", filename = "Boxes.txt", prefix = "", dest = "Extracted"}],
    defname = "blackbox"
  }
  firrtl.module private @Sub() {
    %a = dbg.scope "a", "BBox"
    firrtl.instance a @BBox() scope %a
    firrtl.instance b @BBox()
  }
  firrtl.module private @DUT() attributes {annotations = [{class = "sifive.enterprise.firrtl.MarkDUTAnnotation"}]} {
    %s = dbg.scope "src", "Sub"
    firrtl.instance sub @Sub() scope %s
    %v = firrtl.constant 1 : !firrtl.uint<1>
    dbg.variable "x", %v scope %s : !firrtl.uint<1>
    %other = dbg.scope "src", "Sub"
    dbg.variable "y", %v scope %other : !firrtl.uint<1>
  }
  firrtl.module @Top() attributes {annotations = [{class = "firrtl.transforms.FlattenAnnotation"}]} {
    firrtl.instance dut @DUT()
  }
}
// CHECK: [[DUT:%.+]] = dbg.scope "dut", "DUT"
// CHECK: [[SRC:%.+]] = dbg.scope "src", "Sub" scope [[DUT]]
// CHECK: [[B:%.+]] = dbg.scope "b", "BBox" scope [[SRC]]
// HW: hw.instance "dut/Extracted/b" {{.*}}@BBox() -> () scope [[B]]
// FIR: firrtl.instance dut_Extracted_b {{.*}}@BBox() scope [[B]]
// CHECK: [[A:%.+]] = dbg.scope "a", "BBox" scope [[SRC]]
// HW: hw.instance "dut/Extracted/a" {{.*}}@BBox() -> () scope [[A]]
// FIR: firrtl.instance dut_Extracted_a {{.*}}@BBox() scope [[A]]
// CHECK: dbg.variable "x", {{%.+}} scope [[SRC]]
// CHECK: [[OTHER:%.+]] = dbg.scope "src", "Sub" scope [[DUT]]
// CHECK: dbg.variable "y", {{%.+}} scope [[OTHER]]

// -----

firrtl.circuit "Deep" {
  dbg.module @Info typeName "Bridge"
  firrtl.extmodule @BBox() attributes {
    annotations = [{class = "sifive.enterprise.firrtl.ExtractBlackBoxAnnotation", filename = "DeepBoxes.txt", prefix = "", dest = "Extracted"}],
    defname = "blackbox"
  }
  firrtl.module private @Sub() {
    firrtl.instance a @BBox()
  }
  firrtl.module private @Bridge() {
    firrtl.instance sub @Sub()
  }
  firrtl.module private @DUT() attributes {annotations = [{class = "sifive.enterprise.firrtl.MarkDUTAnnotation"}]} {
    %s = dbg.instance "src" @Info
    firrtl.instance bridge @Bridge() scope %s
    %v = firrtl.constant 1 : !firrtl.uint<1>
    dbg.variable "x", %v scope %s : !firrtl.uint<1>
  }
  firrtl.module @Deep() attributes {annotations = [{class = "firrtl.transforms.FlattenAnnotation"}]} {
    firrtl.instance dut @DUT()
  }
}
// HW-LABEL: hw.module @Deep
// FIR-LABEL: firrtl.module @Deep
// CHECK: [[DUT:%.+]] = dbg.scope "dut", "DUT"
// CHECK: [[SRC:%.+]] = dbg.instance "src" @Info scope [[DUT]]
// CHECK: [[SUB:%.+]] = dbg.scope "sub", "Sub" scope [[SRC]]
// CHECK: [[BOX:%.+]] = dbg.scope "a", "BBox" scope [[SUB]]
// CHECK: {{.*}}@BBox(){{.*}} scope [[BOX]]
// CHECK: dbg.variable "x", {{%.+}} scope [[SRC]]
