// RUN: circt-opt %s -test-firrtl-gated-clock-conversion -split-input-file -verify-diagnostics
// RUN: circt-opt %s -test-firrtl-gated-clock-conversion=verify-clock-aliases -split-input-file -verify-diagnostics -o /dev/null

// An input port pair cannot be added to an instance_choice. It is a use of
// `@Child` once per target, and is reported once.
firrtl.circuit "Top" {
  firrtl.option @Opt { firrtl.option_case @X }
  firrtl.module private @Child(in %clk: !firrtl.clock, in %d: !firrtl.uint<8>) {
    %r = firrtl.reg %clk : !firrtl.clock, !firrtl.uint<8>
    firrtl.matchingconnect %r, %d : !firrtl.uint<8>
  }
  firrtl.module @Top(in %clk: !firrtl.clock, in %en: !firrtl.uint<1>, in %d: !firrtl.uint<8>) {
    %g = firrtl.int.clock_gate %clk, %en
    // expected-error @below {{gated clock conversion: can only handle InstanceOp, but firrtl.instance_choice instantiates module 'Child', which needs a port pair for port 'clk'}}
    %c_clk, %c_d = firrtl.instance_choice c @Child alternatives @Opt { @X -> @Child } (in clk: !firrtl.clock, in d: !firrtl.uint<8>)
    firrtl.matchingconnect %c_clk, %g : !firrtl.clock
    firrtl.matchingconnect %c_d, %d : !firrtl.uint<8>
  }
}

// -----

// Without a connect there is nowhere to sink the enable.
firrtl.circuit "Top" {
  firrtl.module @Top(in %clk: !firrtl.clock, in %en: !firrtl.uint<1>) {
    %g = firrtl.int.clock_gate %clk, %en
    // expected-error @below {{gated clock conversion: expected exactly one connect driving this register (run after firrtl-expand-whens); found 0}}
    %r = firrtl.reg %g : !firrtl.clock, !firrtl.uint<8>
  }
}
