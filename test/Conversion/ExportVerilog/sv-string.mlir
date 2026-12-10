// RUN: circt-opt %s -export-verilog | FileCheck %s
// RUN: circt-opt %s -test-apply-lowering-options='options=disallowLocalVariables' -export-verilog | FileCheck %s --check-prefix=OPTIONS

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

// CHECK-LABEL: module StringInit
hw.module @StringInit() {
  // CHECK: string hello = "hello world";
  %lit = sv.constantStr "hello world"
  %hello = sv.var init %lit : !sv.var<!sv.string>
}

// CHECK-LABEL: module StringAssign
hw.module @StringAssign() {
  // CHECK: string s;
  %s = sv.var : !sv.var<!sv.string>
  %lit = sv.constantStr "hi"
  // CHECK: initial
  sv.initial {
    // CHECK-NEXT: s = "hi";
    sv.bpassign %s, %lit : !sv.var<!sv.string>, !sv.string
  }
}

// CHECK-LABEL: module StringInlineOnce
hw.module @StringInlineOnce(in %a: i8) {
  %s = sv.var : !sv.var<!sv.string>
  %f = sv.sformatf "a=%d" (%a) : i8
  // CHECK: initial
  sv.initial {
    // CHECK-NEXT: s = $sformatf("a=%d", a);
    sv.bpassign %s, %f : !sv.var<!sv.string>, !sv.string
  }
}

// CHECK-LABEL: module StringSpillProcedural
hw.module @StringSpillProcedural(in %a: i8) {
  %s = sv.var : !sv.var<!sv.string>
  // CHECK: initial begin
  sv.initial {
    // CHECK-NEXT: automatic string _GEN = $sformatf("a=%d", a);
    // CHECK-NEXT: s = {_GEN, _GEN};
    %f = sv.sformatf "a=%d" (%a) : i8
    %c = sv.concat_str (%f, %f) : !sv.string
    sv.bpassign %s, %c : !sv.var<!sv.string>, !sv.string
  }
}

// CHECK-LABEL: module StringSpillModuleLevel
// OPTIONS-LABEL: module StringSpillModuleLevel
hw.module @StringSpillModuleLevel(in %a: i8) {
  %s = sv.var : !sv.var<!sv.string>
  %f = sv.sformatf "a=%d" (%a) : i8
  %c = sv.concat_str (%f, %f) : !sv.string
  // CHECK: string _GEN;
  // CHECK-NEXT: assign _GEN = $sformatf("a=%d", a);
  // CHECK-NEXT: initial
  // OPTIONS: string _GEN;
  // OPTIONS-NEXT: assign _GEN = $sformatf("a=%d", a);
  // OPTIONS-NEXT: initial
  sv.initial {
    // CHECK-NEXT: s = {_GEN, _GEN};
    // OPTIONS-NEXT: s = {_GEN, _GEN};
    sv.bpassign %s, %c : !sv.var<!sv.string>, !sv.string
  }
}

// CHECK-LABEL: module StringForwardReference
hw.module @StringForwardReference(in %a: i8) {
  %s = sv.var : !sv.var<!sv.string>
  %c = sv.concat_str (%f, %f) : !sv.string
  %f = sv.sformatf "a=%d" (%a) : i8
  // CHECK: string _GEN;
  // CHECK: assign _GEN = $sformatf("a=%d", a);
  // CHECK-NEXT: initial
  sv.initial {
    // CHECK-NEXT: s = {_GEN, _GEN};
    sv.bpassign %s, %c : !sv.var<!sv.string>, !sv.string
  }
}

// CHECK-LABEL: module StringChainedMultiUse
hw.module @StringChainedMultiUse(in %a: i8) {
  %s = sv.var : !sv.var<!sv.string>
  %f = sv.sformatf "a=%d" (%a) : i8
  %c = sv.concat_str (%f, %f, %f, %f) : !sv.string
  %d = sv.concat_str (%c, %c, %c, %c) : !sv.string
  %e = sv.concat_str (%d, %d, %d, %d) : !sv.string
  // CHECK: string _GEN;
  // CHECK-NEXT: assign _GEN = $sformatf("a=%d", a);
  // CHECK-NEXT: string _GEN_0;
  // CHECK-NEXT: assign _GEN_0 = {_GEN, _GEN, _GEN, _GEN};
  // CHECK-NEXT: string _GEN_1;
  // CHECK-NEXT: assign _GEN_1 = {_GEN_0, _GEN_0, _GEN_0, _GEN_0};
  // CHECK-NEXT: initial
  sv.initial {
    // CHECK-NEXT: s = {_GEN_1, _GEN_1, _GEN_1, _GEN_1};
    sv.bpassign %s, %e : !sv.var<!sv.string>, !sv.string
  }
}

// CHECK-LABEL: module StringMultipleBlocks
hw.module @StringMultipleBlocks(in %a: i8) {
  %s = sv.var : !sv.var<!sv.string>
  %f = sv.sformatf "a=%d" (%a) : i8
  %c = sv.concat_str (%f, %f) : !sv.string
  // CHECK: string _GEN;
  // CHECK-NEXT: assign _GEN = $sformatf("a=%d", a);
  // CHECK-NEXT: string _GEN_0;
  // CHECK-NEXT: assign _GEN_0 = {_GEN, _GEN};
  // CHECK-NEXT: initial
  sv.initial {
    // CHECK-NEXT: s = _GEN_0;
    sv.bpassign %s, %c : !sv.var<!sv.string>, !sv.string
  }
  // CHECK-NEXT: initial
  sv.initial {
    // CHECK-NEXT: s = _GEN_0;
    sv.bpassign %s, %c : !sv.var<!sv.string>, !sv.string
  }
}

// CHECK-LABEL: module StringNestedBlock
hw.module @StringNestedBlock(in %a: i8, in %cond: i1) {
  %s = sv.var : !sv.var<!sv.string>
  %f = sv.sformatf "a=%d" (%a) : i8
  %c = sv.concat_str (%f, %f) : !sv.string
  // CHECK: string _GEN;
  // CHECK-NEXT: assign _GEN = $sformatf("a=%d", a);
  // CHECK-NEXT: initial
  sv.initial {
    // CHECK-NEXT: if (cond)
    sv.if %cond {
      // CHECK-NEXT: s = {_GEN, _GEN};
      sv.bpassign %s, %c : !sv.var<!sv.string>, !sv.string
    }
  }
}

// CHECK-LABEL: module StringChainedModuleLevel
hw.module @StringChainedModuleLevel(in %a: i8) {
  %f = sv.sformatf "a=%d" (%a) : i8
  %c = sv.concat_str (%f, %f) : !sv.string
  // CHECK: string _GEN;
  // CHECK-NEXT: assign _GEN = $sformatf("a=%d", a);
  // CHECK-NEXT: string s = {_GEN, _GEN};
  %s = sv.var init %c : !sv.var<!sv.string>
}
