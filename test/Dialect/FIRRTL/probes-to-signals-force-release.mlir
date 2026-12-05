// RUN: circt-opt --firrtl-probes-to-signals --cse --split-input-file %s | FileCheck %s

// Covers local and hierarchical force/release lowering, control-port routing,
// priority, aliases, casts, and gated clocks.

// -----
// Force + release of a register in the same module.

// CHECK-LABEL: firrtl.module @SameModuleRegisterForceRelease
firrtl.circuit "SameModuleRegisterForceRelease" {
  firrtl.module @SameModuleRegisterForceRelease(in %clock: !firrtl.clock,in %enable: !firrtl.uint<1>, in %release: !firrtl.uint<1>, in %value: !firrtl.uint<8>, in %reset: !firrtl.uint<1>, out %o: !firrtl.uint<8>) {
    %c0 = firrtl.constant 0 : !firrtl.uint<8>
    %next = firrtl.constant 1 : !firrtl.uint<8>
    // CHECK: %r = firrtl.regreset %clock, %reset, %c0_ui8
    // CHECK: %r_forced = firrtl.wire : !firrtl.uint<8>
    %r, %r_ref = firrtl.regreset %clock, %reset, %c0 forceable : !firrtl.clock, !firrtl.uint<1>, !firrtl.uint<8>, !firrtl.uint<8>, !firrtl.rwprobe<uint<8>>
    firrtl.matchingconnect %r, %next : !firrtl.uint<8>
    firrtl.matchingconnect %o, %r : !firrtl.uint<8>

    // Force, then release.
    firrtl.ref.force %clock, %enable, %r_ref, %value : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<uint<8>>, !firrtl.uint<8>
    firrtl.ref.release %clock, %release, %r_ref : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<uint<8>>

    // The force must not become part of the register's next-state driver.
    // CHECK: firrtl.matchingconnect %r, %c1_ui8
    // CHECK-NOT: firrtl.matchingconnect %r, %
    // Readers observe the override instead.
    // CHECK: firrtl.matchingconnect %o, %r_forced
    // The release is later, so it has priority: the force predicate is gated by
    // !release and releaseActive is the release predicate itself.
    // CHECK-DAG: %[[NR:.+]] = firrtl.not %release
    // CHECK-DAG: firrtl.and %enable, %[[NR]]
    // A single force needs only the `forced` flag; its RHS remains live.
    // CHECK: %{{.+}} = firrtl.reg %clock {initial = 0 : ui1} : !firrtl.clock, !firrtl.uint<1>
    // CHECK-NOT: firrtl.reg {{.*}} !firrtl.uint<8>
    // The override uses the force's live RHS.
    // CHECK: %[[OVR:.+]] = firrtl.mux(%forced, %value, %r)
    // CHECK: firrtl.matchingconnect %r_forced, %[[OVR]]
  }
}

// -----
// Multiple force/release to the same wire (priority order).

// CHECK-LABEL: firrtl.module @MultipleForceReleaseSameWire
firrtl.circuit "MultipleForceReleaseSameWire" {
  firrtl.module @MultipleForceReleaseSameWire(in %clock: !firrtl.clock, in %en1: !firrtl.uint<1>, in %en2: !firrtl.uint<1>, in %val1: !firrtl.uint<8>, in %val2: !firrtl.uint<8>, out %o: !firrtl.uint<8>) {
    // CHECK: %w = firrtl.wire : !firrtl.uint<8>
    // CHECK: %w_forced = firrtl.wire : !firrtl.uint<8>
    %w, %w_ref = firrtl.wire forceable : !firrtl.uint<8>, !firrtl.rwprobe<uint<8>>
    %c0 = firrtl.constant 0 : !firrtl.uint<8>
    firrtl.matchingconnect %w, %c0 : !firrtl.uint<8>
    firrtl.matchingconnect %o, %w : !firrtl.uint<8>

    // Earlier accesses have lower priority.
    firrtl.ref.force %clock, %en1, %w_ref, %val1 : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<uint<8>>, !firrtl.uint<8>
    firrtl.ref.force %clock, %en2, %w_ref, %val2 : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<uint<8>>, !firrtl.uint<8>
    firrtl.ref.release %clock, %en2, %w_ref : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<uint<8>>

    // The wire keeps its own single driver.
    // CHECK: firrtl.matchingconnect %w, %c0_ui8
    // CHECK: firrtl.matchingconnect %o, %w_forced
    // The later release masks both forces; the later force masks the first.
    // CHECK: %[[NR:.+]] = firrtl.not %en2
    // CHECK: %[[F2:.+]] = firrtl.and %en2, %[[NR]]
    // CHECK: %[[F1:.+]] = firrtl.and %en1, %[[NR]]
    // CHECK: %[[FA:.+]] = firrtl.or %[[F1]], %[[F2]]
    // Latch the winning force while keeping both RHS values live.
    // CHECK: %forceWinner = firrtl.reg %clock {initial = 0 : ui1} : !firrtl.clock, !firrtl.uint<1>
    // CHECK: %[[FV:.+]] = firrtl.mux(%forceWinner, %val2, %val1)
    // CHECK: %[[WIN:.+]] = firrtl.mux(%[[FA]], %[[F2]], %forceWinner)
    // CHECK: firrtl.matchingconnect %forceWinner, %[[WIN]]
    // State registers have a power-on value of 0.
    // CHECK: %{{.+}} = firrtl.reg {{.+}} : !firrtl.clock, !firrtl.uint<1>
    // CHECK-NOT: %{{.+}}_{{[0-9]+}} = firrtl.reg
    // Unforced reads fall back to the wire.
    // CHECK: %[[OVR:.+]] = firrtl.mux(%forced, %[[FV]], %w)
    // CHECK: firrtl.matchingconnect %w_forced, %[[OVR]]
  }
}

// -----
// Local and hierarchical forces merge through three levels.

// CHECK-LABEL: firrtl.circuit "Middle"
firrtl.circuit "Middle" {
  // The leaf exports data and force control.
// CHECK: firrtl.module @Leaf(out %reg_probe: !firrtl.uint<8>, in %clock: !firrtl.clock, in %data_in: !firrtl.uint<8>, in %enable: !firrtl.uint<1>, in %reg_probe_force_ctrl: !firrtl.bundle<forceActive: uint<1>, releaseActive: uint<1>, forcedValue: uint<8>, clk: clock>)
  firrtl.module @Leaf(out %reg_probe: !firrtl.rwprobe<uint<8>>, in %clock: !firrtl.clock, in %data_in: !firrtl.uint<8>, in %enable: !firrtl.uint<1>) {
    %reg, %reg_ref = firrtl.reg %clock forceable : !firrtl.clock, !firrtl.uint<8>, !firrtl.rwprobe<uint<8>>
    firrtl.matchingconnect %reg, %data_in : !firrtl.uint<8>
    firrtl.ref.define %reg_probe, %reg_ref : !firrtl.rwprobe<uint<8>>
    firrtl.ref.force %clock, %enable, %reg_ref, %data_in : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<uint<8>>, !firrtl.uint<8>
    // The leaf overrides reads of its local register.
    // CHECK: %reg_forced = firrtl.wire : !firrtl.uint<8>
    // CHECK: firrtl.matchingconnect %reg, %data_in
    // CHECK: firrtl.matchingconnect %reg_probe, %reg_forced
    // Local control has priority over inbound control.
    // CHECK: %[[CTRL_FORCE:.+]] = firrtl.subfield %reg_probe_force_ctrl[forceActive]
    // CHECK: %[[CTRL_RELEASE:.+]] = firrtl.subfield %reg_probe_force_ctrl[releaseActive]
    // CHECK: %[[CTRL_VALUE:.+]] = firrtl.subfield %reg_probe_force_ctrl[forcedValue]
    // CHECK: %[[ANY_FORCE:.+]] = firrtl.or %{{.+}}, %enable
    // CHECK: %forceWinner = firrtl.reg %clock {initial = 0 : ui1} : !firrtl.clock, !firrtl.uint<1>
    // CHECK: %[[MERGED:.+]] = firrtl.mux(%forceWinner, %data_in, %[[CTRL_VALUE]])
    // CHECK: %[[LOCAL_NEXT:.+]] = firrtl.mux(%[[ANY_FORCE]], %enable, %forceWinner)
    // CHECK: firrtl.matchingconnect %forceWinner, %[[LOCAL_NEXT]]
    // CHECK: %{{.+}} = firrtl.reg {{.+}} : !firrtl.clock, !firrtl.uint<1>
    // CHECK: %[[OVR:.+]] = firrtl.mux(%forced, %[[MERGED]], %reg)
    // CHECK: firrtl.matchingconnect %reg_forced, %[[OVR]]
  }

  // Middle instantiates Leaf and can force the register.
  // CHECK-LABEL: firrtl.module @Middle
  // Middle forwards the same data and control port shape.
  // CHECK-SAME: out %reg_probe_out: !firrtl.uint<8>
  // CHECK: firrtl.instance leaf @Leaf(
  // CHECK-SAME: in reg_probe_force_ctrl: !firrtl.bundle
  // Middle's local force has priority over inbound control.
  // CHECK: firrtl.or %{{.+}}, %enable_middle
  firrtl.module @Middle(out %reg_probe_out: !firrtl.rwprobe<uint<8>>, in %clock: !firrtl.clock, in %data_in: !firrtl.uint<8>, in %enable_middle: !firrtl.uint<1>, in %value_middle: !firrtl.uint<8>) {
    %leaf_probe, %leaf_clock, %leaf_data, %leaf_enable = firrtl.instance leaf @Leaf(out reg_probe: !firrtl.rwprobe<uint<8>>, in clock: !firrtl.clock, in data_in: !firrtl.uint<8>, in enable: !firrtl.uint<1>)
    firrtl.matchingconnect %leaf_clock, %clock : !firrtl.clock
    firrtl.matchingconnect %leaf_data, %data_in : !firrtl.uint<8>
    %c1 = firrtl.constant 1 : !firrtl.uint<1>
    firrtl.matchingconnect %leaf_enable, %c1 : !firrtl.uint<1>

    // // Force from middle level
    firrtl.ref.force %clock, %enable_middle, %leaf_probe, %value_middle : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<uint<8>>, !firrtl.uint<8>

    // // Pass probe up to parent
    firrtl.ref.define %reg_probe_out, %leaf_probe : !firrtl.rwprobe<uint<8>>
  }

  // CHECK-LABEL: firrtl.module @ThreeLevelHierarchy
  firrtl.module @ThreeLevelHierarchy(in %clock: !firrtl.clock, in %data_in: !firrtl.uint<8>, in %enable_middle: !firrtl.uint<1>, in %value_middle: !firrtl.uint<8>, in %enable_top: !firrtl.uint<1>, in %value_top: !firrtl.uint<8>) {
    %middle_probe, %middle_clock, %middle_data, %middle_enable, %middle_value = firrtl.instance middle @Middle(out reg_probe_out: !firrtl.rwprobe<uint<8>>, in clock: !firrtl.clock, in data_in: !firrtl.uint<8>, in enable_middle: !firrtl.uint<1>, in value_middle: !firrtl.uint<8>)
    firrtl.matchingconnect %middle_clock, %clock : !firrtl.clock
    firrtl.matchingconnect %middle_data, %data_in : !firrtl.uint<8>
    firrtl.matchingconnect %middle_enable, %enable_middle : !firrtl.uint<1>
    firrtl.matchingconnect %middle_value, %value_middle : !firrtl.uint<8>

    firrtl.ref.force %clock, %enable_top, %middle_probe, %value_top : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<uint<8>>, !firrtl.uint<8>
    // CHECK: firrtl.instance middle @Middle(
    // CHECK-SAME: out reg_probe_out: !firrtl.uint<8>
    // CHECK-SAME: in reg_probe_out_force_ctrl: !firrtl.bundle
    // CHECK: firrtl.matchingconnect %{{.+}}, %enable_top : !firrtl.uint<1>
  }
}

// -----
// Per-result tie-off for two forceable probes on one instance.

// CHECK-LABEL: firrtl.module @MixedProbesOneInstance
firrtl.circuit "MixedProbesOneInstance" {
  firrtl.module @TwoProbes(out %pa: !firrtl.rwprobe<uint<8>>, out %pb: !firrtl.rwprobe<uint<4>>) {
    %a, %a_ref = firrtl.wire forceable : !firrtl.uint<8>, !firrtl.rwprobe<uint<8>>
    %b, %b_ref = firrtl.wire forceable : !firrtl.uint<4>, !firrtl.rwprobe<uint<4>>
    firrtl.ref.define %pa, %a_ref : !firrtl.rwprobe<uint<8>>
    firrtl.ref.define %pb, %b_ref : !firrtl.rwprobe<uint<4>>
  }

  firrtl.module @MixedProbesOneInstance(in %clock: !firrtl.clock, in %en: !firrtl.uint<1>, in %v: !firrtl.uint<8>) {
    // CHECK: %c_pa, %c_pb, %c_pa_force_ctrl, %c_pb_force_ctrl = firrtl.instance c @TwoProbes
    %pa, %pb = firrtl.instance c @TwoProbes(out pa: !firrtl.rwprobe<uint<8>>, out pb: !firrtl.rwprobe<uint<4>>)
    firrtl.ref.force %clock, %en, %pa, %v : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<uint<8>>, !firrtl.uint<8>
    // CHECK: %[[PA_FA:.+]] = firrtl.subfield %c_pa_force_ctrl[forceActive]
    // CHECK: %[[PA_CLK:.+]] = firrtl.subfield %c_pa_force_ctrl[clk]

    // The forced probe receives the real clock.
    // CHECK: firrtl.matchingconnect %[[PA_FA]], %en : !firrtl.uint<1>
    // CHECK: firrtl.matchingconnect %[[PA_CLK]], %clock : !firrtl.clock

    // The unforced probe receives a constant-zero clock.
    // CHECK: %[[ZEROCLK:.+]] = firrtl.specialconstant 0 : !firrtl.clock
    // CHECK: %[[PB_CLK:.+]] = firrtl.subfield %c_pb_force_ctrl[clk]
    // CHECK: firrtl.matchingconnect %[[PB_CLK]], %[[ZEROCLK]]
    // CHECK-NOT: firrtl.specialconstant
  }
}

// -----
// A parent forces a child register whose local clock is gated.

// CHECK-LABEL: firrtl.circuit "ForceChildGatedClockRegister"
firrtl.circuit "ForceChildGatedClockRegister" {
  // The child exports data and force control.
  // CHECK: firrtl.module @GatedChild(out %p: !firrtl.uint<8>, in %clock: !firrtl.clock, in %gateEn: !firrtl.uint<1>, in %d: !firrtl.uint<8>, in %p_force_ctrl: !firrtl.bundle<forceActive: uint<1>, releaseActive: uint<1>, forcedValue: uint<8>, clk: clock>)
  firrtl.module @GatedChild(out %p: !firrtl.rwprobe<uint<8>>, in %clock: !firrtl.clock,
                            in %gateEn: !firrtl.uint<1>, in %d: !firrtl.uint<8>) {
    %gated = firrtl.int.clock_gate %clock, %gateEn
    // The gate is converted to base-clock state and a hold mux.
    // CHECK: %r = firrtl.reg %clock : !firrtl.clock, !firrtl.uint<8>
    // CHECK-NOT: firrtl.int.clock_gate
    // CHECK: %r_forced = firrtl.wire : !firrtl.uint<8>
    %r, %r_ref = firrtl.reg %gated forceable : !firrtl.clock, !firrtl.uint<8>, !firrtl.rwprobe<uint<8>>
    firrtl.matchingconnect %r, %d : !firrtl.uint<8>
    firrtl.ref.define %p, %r_ref : !firrtl.rwprobe<uint<8>>

    // The hold mux and exported data use the observed value.
    // CHECK: %[[HOLD:.+]] = firrtl.mux(%gateEn, %d, %r_forced)
    // CHECK: firrtl.matchingconnect %r, %[[HOLD]]
    // CHECK: firrtl.matchingconnect %p, %r_forced
    // CHECK: %[[CTRL_CLK:.+]] = firrtl.subfield %p_force_ctrl[clk]
    // CHECK: %forced = firrtl.reg %[[CTRL_CLK]] {initial = 0 : ui1} : !firrtl.clock, !firrtl.uint<1>
  }

  // CHECK-LABEL: firrtl.module @ForceChildGatedClockRegister
  firrtl.module @ForceChildGatedClockRegister(in %clock: !firrtl.clock, in %gateEn: !firrtl.uint<1>,
                                              in %en: !firrtl.uint<1>, in %v: !firrtl.uint<8>) {
    // CHECK: %c_p, %c_clock, %c_gateEn, %c_d, %c_p_force_ctrl = firrtl.instance c @GatedChild(out p: !firrtl.uint<8>, in clock: !firrtl.clock, in gateEn: !firrtl.uint<1>, in d: !firrtl.uint<8>, in p_force_ctrl: !firrtl.bundle
    %c_p, %c_clock, %c_gateEn, %c_d = firrtl.instance c @GatedChild(out p: !firrtl.rwprobe<uint<8>>, in clock: !firrtl.clock, in gateEn: !firrtl.uint<1>, in d: !firrtl.uint<8>)
    firrtl.matchingconnect %c_clock, %clock : !firrtl.clock
    firrtl.matchingconnect %c_gateEn, %gateEn : !firrtl.uint<1>

    // The parent's clock drives the child's control clock.
    firrtl.ref.force %clock, %en, %c_p, %v : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<uint<8>>, !firrtl.uint<8>
    // CHECK: %[[CTRL_FA:.+]] = firrtl.subfield %c_p_force_ctrl[forceActive]
    // CHECK-NEXT: %[[CTRL_RA:.+]] = firrtl.subfield %c_p_force_ctrl[releaseActive]
    // CHECK-NEXT: %[[CTRL_FV:.+]] = firrtl.subfield %c_p_force_ctrl[forcedValue]
    // CHECK-NEXT: %[[CTRL_CLK:.+]] = firrtl.subfield %c_p_force_ctrl[clk]
    // CHECK: firrtl.matchingconnect %[[CTRL_FA]], %en
    // CHECK-NEXT: firrtl.matchingconnect %[[CTRL_RA]], %{{.+}}
    // CHECK-NEXT: firrtl.matchingconnect %[[CTRL_FV]], %v
    // CHECK-NEXT: firrtl.matchingconnect %[[CTRL_CLK]], %clock
  }
}

// -----
// Two exported control channels reach one target state.

firrtl.circuit "TwoPortsBothForced" {
  // CHECK-LABEL: firrtl.module @TwoPortChild
  firrtl.module @TwoPortChild(out %p0: !firrtl.rwprobe<uint<8>>,
                              out %p1: !firrtl.rwprobe<uint<8>>) {
    %w, %w_ref = firrtl.wire sym @w forceable : !firrtl.uint<8>, !firrtl.rwprobe<uint<8>>
    %c0 = firrtl.constant 0 : !firrtl.uint<8>
    firrtl.matchingconnect %w, %c0 : !firrtl.uint<8>
    firrtl.ref.define %p0, %w_ref : !firrtl.rwprobe<uint<8>>
    firrtl.ref.define %p1, %w_ref : !firrtl.rwprobe<uint<8>>

    // Both exported connections observe the override.
    // CHECK: %w_forced = firrtl.wire : !firrtl.uint<8>
    // CHECK-NOT: %w_forced_{{[0-9]+}} = firrtl.wire
    // CHECK: %[[P0FA:.+]] = firrtl.subfield %p0_force_ctrl[forceActive]
    // CHECK: %[[P0FV:.+]] = firrtl.subfield %p0_force_ctrl[forcedValue]
    // CHECK: %[[P1FA:.+]] = firrtl.subfield %p1_force_ctrl[forceActive]
    // CHECK: %[[P1FV:.+]] = firrtl.subfield %p1_force_ctrl[forcedValue]
    // The later port has priority over the earlier port.
    // CHECK: %[[FA:.+]] = firrtl.or %{{.+}}, %[[P1FA]]
    // CHECK: %forceWinner = firrtl.reg
    // CHECK: %[[VALUE:.+]] = firrtl.mux(%forceWinner, %[[P1FV]], %[[P0FV]])
    // CHECK: %forced = firrtl.reg
    // CHECK: %[[OVR:.+]] = firrtl.mux(%forced, %[[VALUE]], %w)
    // CHECK: firrtl.matchingconnect %w_forced, %[[OVR]]
  }

  // CHECK-LABEL: firrtl.module @TwoPortsBothForced
  firrtl.module @TwoPortsBothForced(in %clock: !firrtl.clock,
                                    in %en0: !firrtl.uint<1>,
                                    in %en1: !firrtl.uint<1>,
                                    in %v0: !firrtl.uint<8>,
                                    in %v1: !firrtl.uint<8>) {
    %p0, %p1 = firrtl.instance child @TwoPortChild(
        out p0: !firrtl.rwprobe<uint<8>>, out p1: !firrtl.rwprobe<uint<8>>)
    firrtl.ref.force %clock, %en0, %p0, %v0 : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<uint<8>>, !firrtl.uint<8>
    firrtl.ref.force %clock, %en1, %p1, %v1 : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<uint<8>>, !firrtl.uint<8>
    // CHECK: firrtl.matchingconnect %{{.+}}, %en0
    // CHECK: firrtl.matchingconnect %{{.+}}, %en1
  }
}

// -----
// A force before the ref.define chain, through an identity cast.

// CHECK-LABEL: firrtl.module @ForceBeforeDefine
firrtl.circuit "ForceBeforeDefine" {
  firrtl.module @ForceBeforeDefine(in %clock: !firrtl.clock, in %en: !firrtl.uint<1>, in %v: !firrtl.uint<8>, in %d: !firrtl.uint<8>, out %o: !firrtl.uint<8>) {
    // CHECK: %w_forced = firrtl.wire : !firrtl.uint<8>
    %w, %w_ref = firrtl.wire forceable : !firrtl.uint<8>, !firrtl.rwprobe<uint<8>>
    firrtl.matchingconnect %w, %d : !firrtl.uint<8>
    // CHECK: firrtl.matchingconnect %o, %w_forced
    firrtl.matchingconnect %o, %w : !firrtl.uint<8>
    %pw = firrtl.wire : !firrtl.rwprobe<uint<8>>
    %pw2 = firrtl.wire : !firrtl.rwprobe<uint<8>>
    %pw3 = firrtl.wire : !firrtl.rwprobe<uint<8>>
    %cast = firrtl.ref.cast %pw3 : (!firrtl.rwprobe<uint<8>>) -> !firrtl.rwprobe<uint<8>>
    firrtl.ref.force %clock, %en, %cast, %v : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<uint<8>>, !firrtl.uint<8>
    firrtl.ref.define %pw3, %pw2 : !firrtl.rwprobe<uint<8>>
    firrtl.ref.define %pw2, %pw : !firrtl.rwprobe<uint<8>>
    firrtl.ref.define %pw, %w_ref : !firrtl.rwprobe<uint<8>>
    // CHECK: %forced = firrtl.reg %clock
    // CHECK: %[[OVR:.+]] = firrtl.mux(%forced, %v, %w)
    // CHECK: firrtl.matchingconnect %w_forced, %[[OVR]]
  }
}

// -----
// A force with const predicate and value drives the non-const child
// control bundle through const casts.

// CHECK-LABEL: firrtl.circuit "ConstForce"
firrtl.circuit "ConstForce" {
  firrtl.module @ConstChild(out %probe_out: !firrtl.rwprobe<uint<8>>) {
    %target, %target_ref = firrtl.wire forceable : !firrtl.uint<8>, !firrtl.rwprobe<uint<8>>
    %c42 = firrtl.constant 42 : !firrtl.uint<8>
    firrtl.matchingconnect %target, %c42 : !firrtl.uint<8>
    firrtl.ref.define %probe_out, %target_ref : !firrtl.rwprobe<uint<8>>
  }

  // CHECK: firrtl.module @ConstForce
  firrtl.module @ConstForce(in %clock: !firrtl.clock) {
    // CHECK: %c_probe_out, %c_probe_out_force_ctrl = firrtl.instance c @ConstChild
    %c_probe = firrtl.instance c @ConstChild(out probe_out: !firrtl.rwprobe<uint<8>>)
    %true = firrtl.constant 1 : !firrtl.const.uint<1>
    %value = firrtl.constant 238 : !firrtl.const.uint<8>
    firrtl.ref.force %clock, %true, %c_probe, %value : !firrtl.clock, !firrtl.const.uint<1>, !firrtl.rwprobe<uint<8>>, !firrtl.const.uint<8>

    // CHECK: %[[FVCAST:.+]] = firrtl.constCast %{{.+}} : (!firrtl.const.uint<8>) -> !firrtl.uint<8>
    // CHECK: %[[FA:.+]] = firrtl.subfield %c_probe_out_force_ctrl[forceActive]
    // CHECK-NEXT: %[[RA:.+]] = firrtl.subfield %c_probe_out_force_ctrl[releaseActive]
    // CHECK-NEXT: %[[FV:.+]] = firrtl.subfield %c_probe_out_force_ctrl[forcedValue]
    // CHECK-NEXT: %[[CLK:.+]] = firrtl.subfield %c_probe_out_force_ctrl[clk]
    // CHECK-NEXT: %[[FACAST:.+]] = firrtl.constCast %{{.+}} : (!firrtl.const.uint<1>) -> !firrtl.uint<1>
    // CHECK-NEXT: firrtl.matchingconnect %[[FA]], %[[FACAST]]
    // CHECK-NEXT: firrtl.matchingconnect %[[RA]], %{{.+}}
    // CHECK-NEXT: firrtl.matchingconnect %[[FV]], %[[FVCAST]]
    // CHECK-NEXT: firrtl.matchingconnect %[[CLK]], %clock
  }
}

// -----

// The child clocks aliased ports by the lowest one, so forcing only a later
// port must still clock the lowest one.
// CHECK-LABEL: firrtl.circuit "ForceNonFirstAliasedPort"
firrtl.circuit "ForceNonFirstAliasedPort" {
  // CHECK: firrtl.module private @Child
  firrtl.module private @Child(in %v: !firrtl.uint<8>, out %o: !firrtl.uint<8>, out %p1: !firrtl.rwprobe<uint<8>>, out %p2: !firrtl.rwprobe<uint<8>>) {
    %w, %w_ref = firrtl.wire forceable : !firrtl.uint<8>, !firrtl.rwprobe<uint<8>>
    firrtl.matchingconnect %w, %v : !firrtl.uint<8>
    firrtl.matchingconnect %o, %w : !firrtl.uint<8>
    firrtl.ref.define %p1, %w_ref : !firrtl.rwprobe<uint<8>>
    firrtl.ref.define %p2, %w_ref : !firrtl.rwprobe<uint<8>>
    // CHECK: %[[CLK:.+]] = firrtl.subfield %p1_force_ctrl[clk]
    // CHECK: firrtl.reg %[[CLK]]
  }
  // CHECK: firrtl.module @ForceNonFirstAliasedPort
  firrtl.module @ForceNonFirstAliasedPort(in %clock: !firrtl.clock, in %en: !firrtl.uint<1>, in %v: !firrtl.uint<8>, out %o: !firrtl.uint<8>) {
    %c_v, %c_o, %c_p1, %c_p2 = firrtl.instance c @Child(in v: !firrtl.uint<8>, out o: !firrtl.uint<8>, out p1: !firrtl.rwprobe<uint<8>>, out p2: !firrtl.rwprobe<uint<8>>)
    firrtl.matchingconnect %c_v, %v : !firrtl.uint<8>
    firrtl.matchingconnect %o, %c_o : !firrtl.uint<8>
    // CHECK: %[[CLK1:.+]] = firrtl.subfield %c_p1_force_ctrl[clk]
    // CHECK: firrtl.matchingconnect %[[CLK1]], %clock
    // CHECK: %[[CLK2:.+]] = firrtl.subfield %c_p2_force_ctrl[clk]
    // CHECK: firrtl.matchingconnect %[[CLK2]], %clock
    firrtl.ref.force %clock, %en, %c_p2, %v : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<uint<8>>, !firrtl.uint<8>
  }
}

// -----
// Force and release through an extmodule RWProbe drive the
// extmodule's force-control port.

// CHECK-LABEL: firrtl.circuit "ExtForce"
firrtl.circuit "ExtForce" {
  // CHECK: firrtl.extmodule @ExtRW(out rw: !firrtl.uint<2>, in rw_force_ctrl: !firrtl.bundle<forceActive: uint<1>, releaseActive: uint<1>, forcedValue: uint<2>, clk: clock>)
  firrtl.extmodule @ExtRW(out rw: !firrtl.rwprobe<uint<2>>)
  // CHECK-LABEL: firrtl.module @ExtForce
  firrtl.module @ExtForce(in %clock: !firrtl.clock, in %en: !firrtl.uint<1>, in %en2: !firrtl.uint<1>, in %v: !firrtl.uint<2>) {
    // CHECK: %e_rw, %e_rw_force_ctrl = firrtl.instance e @ExtRW
    %e_rw = firrtl.instance e @ExtRW(out rw: !firrtl.rwprobe<uint<2>>)
    firrtl.ref.force %clock, %en, %e_rw, %v : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<uint<2>>, !firrtl.uint<2>
    firrtl.ref.release %clock, %en2, %e_rw : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<uint<2>>
    // CHECK:      %[[NOTREL:.+]] = firrtl.not %en2
    // CHECK-NEXT: %[[FORCE:.+]] = firrtl.and %en, %[[NOTREL]]
    // CHECK-NEXT: %[[FA:.+]] = firrtl.subfield %e_rw_force_ctrl[forceActive]
    // CHECK-NEXT: %[[RA:.+]] = firrtl.subfield %e_rw_force_ctrl[releaseActive]
    // CHECK-NEXT: %[[FV:.+]] = firrtl.subfield %e_rw_force_ctrl[forcedValue]
    // CHECK-NEXT: %[[CLK:.+]] = firrtl.subfield %e_rw_force_ctrl[clk]
    // CHECK-NEXT: firrtl.matchingconnect %[[FA]], %[[FORCE]]
    // CHECK-NEXT: firrtl.matchingconnect %[[RA]], %en2
    // CHECK-NEXT: firrtl.matchingconnect %[[FV]], %v
    // CHECK-NEXT: firrtl.matchingconnect %[[CLK]], %clock
  }
}

// -----
// A parent forces a child's input port through an exported RWProbe.
// The port is never driven; reads in the child observe the override.

// CHECK-LABEL: firrtl.module private @InputChild
// CHECK-SAME: in %i: !firrtl.uint<8> sym @isym
firrtl.circuit "ForceInputPort" {
  firrtl.module private @InputChild(in %i: !firrtl.uint<8> sym @isym, out %o: !firrtl.uint<8>, out %p: !firrtl.rwprobe<uint<8>>) {
    // CHECK-NEXT: %i_forced = firrtl.wire : !firrtl.uint<8>
    // CHECK-NEXT: firrtl.matchingconnect %o, %i_forced
    // CHECK-NEXT: firrtl.matchingconnect %p, %i_forced
    // CHECK-NOT: firrtl.matchingconnect %i,
    %r = firrtl.ref.rwprobe <@InputChild::@isym> : !firrtl.rwprobe<uint<8>>
    firrtl.ref.define %p, %r : !firrtl.rwprobe<uint<8>>
    firrtl.matchingconnect %o, %i : !firrtl.uint<8>
    // CHECK: %[[FV:.+]] = firrtl.subfield %p_force_ctrl[forcedValue]
    // CHECK: %[[CLK:.+]] = firrtl.subfield %p_force_ctrl[clk]
    // CHECK: %forced = firrtl.reg %[[CLK]]
    // CHECK: %[[OVR:.+]] = firrtl.mux(%forced, %[[FV]], %i)
    // CHECK-NEXT: firrtl.matchingconnect %i_forced, %[[OVR]]
  }
  // CHECK-LABEL: firrtl.module @ForceInputPort
  firrtl.module @ForceInputPort(in %clock: !firrtl.clock, in %en: !firrtl.uint<1>, in %a: !firrtl.uint<8>, in %v: !firrtl.uint<8>, out %o: !firrtl.uint<8>) {
    %c_i, %c_o, %c_p = firrtl.instance c @InputChild(in i: !firrtl.uint<8>, out o: !firrtl.uint<8>, out p: !firrtl.rwprobe<uint<8>>)
    firrtl.matchingconnect %c_i, %a : !firrtl.uint<8>
    firrtl.matchingconnect %o, %c_o : !firrtl.uint<8>
    firrtl.ref.force %clock, %en, %c_p, %v : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<uint<8>>, !firrtl.uint<8>
    // CHECK: firrtl.matchingconnect %c_i, %a
    // CHECK: %[[FA:.+]] = firrtl.subfield %c_p_force_ctrl[forceActive]
    // CHECK: firrtl.matchingconnect %[[FA]], %en
  }
}

// -----
// A node read by its own force predicate and RHS. The predicate is
// sampled into `forced`, so it may read the override; the RHS feeds the mux
// combinationally, so it keeps the raw node to avoid a cycle.

// CHECK-LABEL: firrtl.module @ForceNodeSelfRef
firrtl.circuit "ForceNodeSelfRef" {
  firrtl.module @ForceNodeSelfRef(in %clock: !firrtl.clock, in %a: !firrtl.uint<8>, out %o: !firrtl.uint<8>) {
    // CHECK: %n = firrtl.node %a
    // CHECK-NEXT: %n_forced = firrtl.wire
    // CHECK-NEXT: %[[EN:.+]] = firrtl.bits %n_forced 0 to 0
    // CHECK-NEXT: %[[RHS:.+]] = firrtl.not %n :
    // CHECK-NEXT: firrtl.matchingconnect %o, %n_forced
    %n, %n_ref = firrtl.node %a forceable : !firrtl.uint<8>
    %en = firrtl.bits %n 0 to 0 : (!firrtl.uint<8>) -> !firrtl.uint<1>
    %v = firrtl.not %n : (!firrtl.uint<8>) -> !firrtl.uint<8>
    firrtl.matchingconnect %o, %n : !firrtl.uint<8>
    firrtl.ref.force %clock, %en, %n_ref, %v : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<uint<8>>, !firrtl.uint<8>
    // CHECK: firrtl.mux(%[[EN]],
    // CHECK: %[[OVR:.+]] = firrtl.mux(%forced, %[[RHS]], %n)
    // CHECK-NEXT: firrtl.matchingconnect %n_forced, %[[OVR]]
  }
}
