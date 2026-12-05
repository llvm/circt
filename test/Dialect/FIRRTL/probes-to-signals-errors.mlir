// RUN: circt-opt --firrtl-probes-to-signals --verify-diagnostics --split-input-file %s

// Probe exports from conditional regions are rejected.
firrtl.circuit "RefProducer" {
  // expected-note @below {{destination here}}
  firrtl.module @RefProducer(in %a: !firrtl.uint<4>, in %en: !firrtl.uint<1>, in %clk: !firrtl.clock, out %thereg: !firrtl.probe<uint>) attributes {convention = #firrtl<convention scalarized>} {
    firrtl.when %en : !firrtl.uint<1> {
      %myreg = firrtl.reg interesting_name %clk : !firrtl.clock, !firrtl.uint
      firrtl.connect %myreg, %a : !firrtl.uint, !firrtl.uint<4>
      // expected-note @below {{source here}}
      %0 = firrtl.ref.send %myreg : !firrtl.uint
      // expected-error @below {{unable to convert to equivalent connect}}
      firrtl.ref.define %thereg, %0 : !firrtl.probe<uint>
    }
  }
}

// -----

// `force_initial` and `release_initial` are not synthesized.
firrtl.circuit "RejectForceInitial" {
  firrtl.module @RejectForceInitial(in %val : !firrtl.uint<2>) {
    %w, %w_ref = firrtl.wire forceable : !firrtl.uint<2>, !firrtl.rwprobe<uint<2>>
    %c1_ui1 = firrtl.constant 1 : !firrtl.const.uint<1>
    // expected-error @below {{force_initial not supported}}
    firrtl.ref.force_initial %c1_ui1, %w_ref, %val : !firrtl.const.uint<1>, !firrtl.rwprobe<uint<2>>, !firrtl.uint<2>
  }
}

// -----

firrtl.circuit "ExtOpenAgg" {
  firrtl.extmodule @ExtOpenAgg(
      // expected-error @below {{open aggregates not supported, cannot convert type}}
      out out: !firrtl.openbundle<a: bundle<data: uint<1>>, b: openvector<openbundle<x: uint<2>, y: probe<vector<uint<2>, 3>>>, 2>>)
}

// -----

firrtl.circuit "LayerProbe" {
  firrtl.layer @Layer bind {}
  // expected-error @below {{layer-colored probes not supported, cannot convert type}}
  firrtl.module @LayerProbe(out %p: !firrtl.probe<uint<1>, @Layer>) {
    firrtl.layerblock @Layer {
      %w = firrtl.wire : !firrtl.uint<1>
      %w_p = firrtl.ref.send %w : !firrtl.uint<1>
      %w_p_l = firrtl.ref.cast %w_p : (!firrtl.probe<uint<1>>) -> !firrtl.probe<uint<1>, @Layer>
      firrtl.ref.define %p, %w_p_l : !firrtl.probe<uint<1>, @Layer>
    }
  }
}

// -----

// Force/release inside conditional regions is rejected.
firrtl.circuit "RejectWhenForce" {
  firrtl.module @RejectWhenForce(in %clock: !firrtl.clock,
                                 in %enable: !firrtl.uint<1>,
                                 in %value: !firrtl.uint<8>) {
    %w, %w_ref = firrtl.wire forceable : !firrtl.uint<8>,
                                           !firrtl.rwprobe<uint<8>>
    firrtl.when %enable : !firrtl.uint<1> {
      // expected-error @below {{force inside 'firrtl.when' is not supported; force must be directly in a module body}}
      firrtl.ref.force %clock, %enable, %w_ref, %value : !firrtl.clock,
          !firrtl.uint<1>, !firrtl.rwprobe<uint<8>>, !firrtl.uint<8>
    }
  }
}

// -----

// A field force cannot use whole-target force control.
firrtl.circuit "ForceFieldOfLocalAggregate" {
  firrtl.module @ForceFieldOfLocalAggregate(in %clock: !firrtl.clock, in %en: !firrtl.uint<1>, in %v: !firrtl.uint<8>) {
    %w, %w_ref = firrtl.wire forceable : !firrtl.bundle<a: uint<8>, b: uint<8>>, !firrtl.rwprobe<bundle<a: uint<8>, b: uint<8>>>
    // expected-note @below {{target is reached through this op}}
    %sub = firrtl.ref.sub %w_ref[0] : !firrtl.rwprobe<bundle<a: uint<8>, b: uint<8>>>
    // expected-error @below {{unsupported force/release: cannot route force control to the target through this probe}}
    firrtl.ref.force %clock, %en, %sub, %v : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<uint<8>>, !firrtl.uint<8>
  }
}

// -----

// One target may not be forced or released from two clock domains, even
// through aliasing probes.
firrtl.circuit "ForceTwoClockDomains" {
  firrtl.module @ForceTwoClockDomains(in %c1: !firrtl.clock, in %c2: !firrtl.clock, in %en: !firrtl.uint<1>, in %v: !firrtl.uint<8>, out %o: !firrtl.uint<8>) {
    %w, %w_ref = firrtl.wire forceable : !firrtl.uint<8>, !firrtl.rwprobe<uint<8>>
    %p = firrtl.wire : !firrtl.rwprobe<uint<8>>
    firrtl.ref.define %p, %w_ref : !firrtl.rwprobe<uint<8>>
    firrtl.matchingconnect %w, %v : !firrtl.uint<8>
    firrtl.matchingconnect %o, %w : !firrtl.uint<8>
    // expected-note @below {{other access here}}
    firrtl.ref.force %c1, %en, %w_ref, %v : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<uint<8>>, !firrtl.uint<8>
    // expected-error @below {{target is forced or released from different clock domains}}
    firrtl.ref.release %c2, %en, %p : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<uint<8>>
  }
}
