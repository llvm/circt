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
hw.module @StringSpillModuleLevel(in %a: i8) {
  %s = sv.var : !sv.var<!sv.string>
  %f = sv.sformatf "a=%d" (%a) : i8
  %c = sv.concat_str (%f, %f) : !sv.string
  // CHECK: initial
  sv.initial {
    // CHECK-NEXT: s = {$sformatf("a=%d", a), $sformatf("a=%d", a)};
    sv.bpassign %s, %c : !sv.var<!sv.string>, !sv.string
  }
}

// CHECK-LABEL: module StringUArrayVar
hw.module @StringUArrayVar() {
  // CHECK: string my_var[0:15];
  %my_var = sv.var name "my_var" : !sv.var<!hw.uarray<16x!sv.string>>
}
