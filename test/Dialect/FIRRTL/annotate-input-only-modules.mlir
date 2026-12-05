// RUN: circt-opt --pass-pipeline='builtin.module(firrtl.circuit(firrtl-annotate-input-only-modules))' %s | FileCheck %s

// Test that modules with non-hardware output ports (Probe, Integer) ARE annotated
firrtl.circuit "ModuleWithNonHardwareOutput" {
  // CHECK-LABEL: firrtl.module @ModuleWithNonHardwareOutput
  firrtl.module @ModuleWithNonHardwareOutput(in %a: !firrtl.uint<8>, out %p: !firrtl.probe<uint<8>>, out %i: !firrtl.integer) {
    %child_x, %child_probe, %child_int = firrtl.instance child @ChildWithNonHardwareOutput(in x: !firrtl.uint<8>, out probe: !firrtl.probe<uint<8>>, out int: !firrtl.integer)
    firrtl.matchingconnect %child_x, %a : !firrtl.uint<8>
    firrtl.ref.define %p, %child_probe : !firrtl.probe<uint<8>>
    firrtl.propassign %i, %child_int : !firrtl.integer
  }

  // CHECK-LABEL: firrtl.module private @ChildWithNonHardwareOutput
  // CHECK-SAME: attributes {annotations = [{class = "firrtl.passes.InlineAnnotation"}]}
  firrtl.module private @ChildWithNonHardwareOutput(in %x: !firrtl.uint<8>, out %probe: !firrtl.probe<uint<8>>, out %int: !firrtl.integer) {
    %0 = firrtl.ref.send %x : !firrtl.uint<8>
    firrtl.ref.define %probe, %0 : !firrtl.probe<uint<8>>
    %c42_i = firrtl.integer 42
    firrtl.propassign %int, %c42_i : !firrtl.integer
  }
}

// Test that modules with existing annotations are preserved
firrtl.circuit "ExistingAnnotations" {
  // CHECK-LABEL: firrtl.module @ExistingAnnotations
  firrtl.module @ExistingAnnotations(in %a: !firrtl.uint<8>) {
    %child_x = firrtl.instance child @ChildWithAnnotation(in x: !firrtl.uint<8>)
    firrtl.matchingconnect %child_x, %a : !firrtl.uint<8>
  }

  // CHECK-LABEL: firrtl.module private @ChildWithAnnotation
  // CHECK-SAME: annotations = [{class = "some.other.Annotation"}, {class = "firrtl.passes.InlineAnnotation"}]
  firrtl.module private @ChildWithAnnotation(in %x: !firrtl.uint<8>) attributes {annotations = [{class = "some.other.Annotation"}]} {
  }
}

// Test public modules are NOT annotated (even if input-only)
firrtl.circuit "PublicInputOnly" {
  // CHECK-LABEL: firrtl.module @PublicInputOnly
  // CHECK-NOT: InlineAnnotation
  firrtl.module @PublicInputOnly(in %a: !firrtl.uint<8>) {
  }
}

firrtl.circuit "ModuleWithDontTouch" {
  // CHECK-LABEL: firrtl.module @ModuleWithDontTouch
  firrtl.module @ModuleWithDontTouch(in %a: !firrtl.uint<8>) {
    %child_x = firrtl.instance child @ChildWithNonHardwareOutput(in x: !firrtl.uint<8>)
    firrtl.matchingconnect %child_x, %a : !firrtl.uint<8>
  }

  // CHECK-LABEL: firrtl.module private @ChildWithNonHardwareOutput
  // CHECK-NOT: InlineAnnotation
  firrtl.module private @ChildWithNonHardwareOutput(in %x: !firrtl.uint<8>) attributes {annotations = [{class = "firrtl.transforms.DontTouchAnnotation"}]} {}
}

firrtl.circuit "Bound" {
  // CHECK-LABEL: firrtl.module @Bound
  firrtl.module @Bound(in %a: !firrtl.uint<8>) {
    %child_x = firrtl.instance child {doNotPrint} @ChildWithNonHardwareOutput(in x: !firrtl.uint<8>)
    firrtl.matchingconnect %child_x, %a : !firrtl.uint<8>
  }

  // CHECK-LABEL: firrtl.module private @ChildWithNonHardwareOutput
  // CHECK-NOT: InlineAnnotation
  firrtl.module private @ChildWithNonHardwareOutput(in %x: !firrtl.uint<8>) attributes {annotations = [{class = "firrtl.transforms.DontTouchAnnotation"}]} {}
}

firrtl.circuit "Layers" {
  firrtl.layer @A bind {}
  // CHECK-LABEL: firrtl.module private @EnabledLayers
  // CHECK-NOT: InlineAnnotation
  firrtl.module private @EnabledLayers() attributes {layers = [@A]} {
    %0 = firrtl.constant 0 : !firrtl.uint<32>
    dbg.variable "foo", %0: !firrtl.uint<32>
  }

  // CHECK-LABEL: @Layers()
  firrtl.module @Layers() attributes {layers = [@A]} {
    // CHECK: firrtl.instance enabledLayers {layers = [@A]} @EnabledLayers()
    firrtl.instance enabledLayers {layers = [@A]} @EnabledLayers()
  }
}

// Test that a module is NOT annotated when any of its instances has an inner
// symbol, since a hierpath or OM path may target that instance.
firrtl.circuit "InnerSym" {
  hw.hierpath private @nla [@InnerSym::@sym]
  // CHECK-LABEL: firrtl.module @InnerSym
  firrtl.module @InnerSym(in %a: !firrtl.uint<8>) {
    %child0_x = firrtl.instance child0 @InnerSymChild(in x: !firrtl.uint<8>)
    %child1_x = firrtl.instance child1 sym @sym {annotations = [{circt.nonlocal = @nla, class = "circt.tracker", id = distinct[0]<>}]} @InnerSymChild(in x: !firrtl.uint<8>)
    firrtl.matchingconnect %child0_x, %a : !firrtl.uint<8>
    firrtl.matchingconnect %child1_x, %a : !firrtl.uint<8>
  }

  // CHECK-LABEL: firrtl.module private @InnerSymChild
  // CHECK-NOT: InlineAnnotation
  firrtl.module private @InnerSymChild(in %x: !firrtl.uint<8>) {}
}

// Test that modules instantiated by an instance choice are NOT annotated,
// since the inliner cannot inline instance choices.
firrtl.circuit "InstanceChoice" {
  firrtl.option @Platform {
    firrtl.option_case @FPGA
  }

  // CHECK-LABEL: firrtl.module @InstanceChoice
  firrtl.module @InstanceChoice(in %a: !firrtl.uint<8>) {
    %inst_x = firrtl.instance_choice inst @DefaultTarget alternatives @Platform {
      @FPGA -> @FPGATarget
    } (in x: !firrtl.uint<8>)
    firrtl.matchingconnect %inst_x, %a : !firrtl.uint<8>
  }

  // CHECK-LABEL: firrtl.module private @DefaultTarget
  // CHECK-NOT: InlineAnnotation
  firrtl.module private @DefaultTarget(in %x: !firrtl.uint<8>) {}

  // CHECK-LABEL: firrtl.module private @FPGATarget
  // CHECK-NOT: InlineAnnotation
  firrtl.module private @FPGATarget(in %x: !firrtl.uint<8>) {}
}
