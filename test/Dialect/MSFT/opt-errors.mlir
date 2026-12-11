// RUN: circt-opt %s -hw-verify-irn -verify-diagnostics -split-input-file

hw.module.extern @Foo()

hw.module @Top() {
  // expected-error @+1 {{Unknown device type 'WACKY'}}
  hw.instance "foo1" @Foo() -> () {"loc:" = #msft.physloc<WACKY, 0, 0, 0> }
}

// -----

module {
  // expected-error @+1 {{unknown attribute `foo` in dialect `msft`}}
  hw.instance "foo1" @Foo() -> () {"loc:" = #msft.foo<""> }
}

// -----

msft.instance.hierarchy @reg {
  msft.instance.dynamic @reg::@reg {
    // expected-error @+1 {{'msft.pd.location' op cannot both have a global ref symbol and be a child of a dynamic instance op}}
    msft.pd.location @ref FF x: 0 y: 0 n: 0
  }
}

// -----

// expected-error @+1 {{'msft.pd.location' op must have either a global ref symbol of belong to a dynamic instance op}}
msft.pd.location FF x: 0 y: 0 n: 0

// -----

hw.module @DynInstTop() {}

msft.instance.hierarchy @DynInstTop {
  // expected-error @+1 {{inner symbol reference #hw.innerNameRef<@DynInstTop::@missing> could not be found}}
  msft.instance.dynamic @DynInstTop::@missing {
    msft.pd.location FF x: 0 y: 0 n: 0
  }
}

// -----

hw.module @DynInstLeaf() {}

hw.module @DynInstParent() {
  hw.instance "leaf" sym @leaf @DynInstLeaf() -> ()
}

msft.instance.hierarchy @DynInstParent {
  msft.instance.dynamic @DynInstParent::@leaf {
    // expected-error @+1 {{inner symbol reference #hw.innerNameRef<@Missing::@reg> could not be found}}
    msft.instance.dynamic @Missing::@reg {
      msft.pd.location FF x: 0 y: 0 n: 0
    }
  }
}

// -----

hw.module @foo(in %in0 : i32, in %clk : !seq.clock, out out: i32) {
// expected-error @+1 {{'msft.hlc.linear' op expected only hw, comb, and msft dialect ops inside the datapath.}}
  %0 = msft.hlc.linear clock %clk : i32 {
    %0 = seq.compreg %in0, %clk: i32
    msft.output %0 : i32
  }
}
