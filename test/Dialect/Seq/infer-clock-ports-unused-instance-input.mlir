// RUN: circt-opt %s --seq-infer-clock-ports | FileCheck %s

// CHECK-LABEL: hw.module private @UnusedClock(in %clk : !seq.clock, in %data : i1, out q : i1)
// CHECK-NEXT: hw.output %data : i1
hw.module private @UnusedClock(in %clk : i1, in %data : i1, out q : i1) {
  hw.output %data : i1
}

// A live input used as data must not be inferred as a clock just because it
// receives a value that is also used as a clock.
// CHECK-LABEL: hw.module private @DataUse(in %clk : i1, out q : i1)
// CHECK-NEXT: hw.output %clk : i1
hw.module private @DataUse(in %clk : i1, out q : i1) {
  hw.output %clk : i1
}

// CHECK-LABEL: hw.module @Top(in %clk : !seq.clock, in %data : i1, out unused : i1, out live : i1)
// CHECK: [[FROM_CLOCK:%.+]] = seq.from_clock %clk
// CHECK: hw.instance "unused" @UnusedClock(clk: %clk: !seq.clock, data: %data: i1) -> (q: i1)
// CHECK: hw.instance "live" @DataUse(clk: [[FROM_CLOCK]]: i1) -> (q: i1)
hw.module @Top(in %clk : i1, in %data : i1, out unused : i1, out live : i1) {
  %clock = seq.to_clock %clk
  %unused = hw.instance "unused" @UnusedClock(clk: %clk: i1, data: %data: i1) -> (q: i1)
  %live = hw.instance "live" @DataUse(clk: %clk: i1) -> (q: i1)
  %reg = seq.firreg %data clock %clock : i1
  hw.output %unused, %live : i1, i1
}
