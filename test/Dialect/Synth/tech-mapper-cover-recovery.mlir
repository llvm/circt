// RUN: circt-opt --split-input-file --synth-tech-mapper='strategy=area test phase-aware-recovery max-fanout-windows=0' %s | FileCheck %s --check-prefix=SINGLE
// RUN: circt-opt --split-input-file --synth-tech-mapper='strategy=area test phase-aware-recovery' %s | FileCheck %s --check-prefix=WINDOW
// RUN: circt-opt --split-input-file --pass-pipeline='builtin.module(synth-structural-hash,synth-tech-mapper{strategy=area test phase-aware-recovery})' %s | FileCheck %s --check-prefix=HASH

hw.module @inv(in %a : i1, out y : i1) attributes {synth.mapping_cost = #synth.mapping_cost<area = 1.5 : f64, arcs = [#synth.linear_timing_arc<1, 0, #synth.polarity<negative>>]>} {
  %y = synth.aig.and_inv not %a : i1
  hw.output %y : i1
}

hw.module @and2(in %a : i1, in %b : i1, out y : i1) attributes {synth.mapping_cost = #synth.mapping_cost<area = 1.0 : f64, arcs = [#synth.linear_timing_arc<2, 0, #synth.polarity<positive>>, #synth.linear_timing_arc<2, 0, #synth.polarity<positive>>]>} {
  %y = synth.aig.and_inv %a, %b : i1
  hw.output %y : i1
}

hw.module @nand2(in %a : i1, in %b : i1, out y : i1) attributes {synth.mapping_cost = #synth.mapping_cost<area = 1.0 : f64, arcs = [#synth.linear_timing_arc<2, 0, #synth.polarity<negative>>, #synth.linear_timing_arc<2, 0, #synth.polarity<negative>>]>} {
  %and = synth.aig.and_inv %a, %b : i1
  %y = synth.aig.and_inv not %and : i1
  hw.output %y : i1
}

hw.module @andnot(in %a : i1, in %b : i1, out y : i1) attributes {synth.mapping_cost = #synth.mapping_cost<area = 1.6 : f64, arcs = [#synth.linear_timing_arc<1, 0, #synth.polarity<negative>>, #synth.linear_timing_arc<1, 0, #synth.polarity<positive>>]>} {
  %y = synth.aig.and_inv not %a, %b : i1
  hw.output %y : i1
}

// Changing only the producer or either consumer requires an inverter. The
// joint choice uses one NAND and two AND cells, saving 1.2 units of area.
// The independent cone provides enough slack for the joint choice.
// SINGLE-LABEL: hw.module @joint(
// SINGLE-NEXT: %[[AND:.*]] = hw.instance {{.*}} @and2(
// SINGLE-NEXT: hw.instance {{.*}} @andnot(a: %[[AND]]
// SINGLE-NEXT: hw.instance {{.*}} @andnot(a: %[[AND]]
// WINDOW-LABEL: hw.module @joint(
// WINDOW-NEXT: %[[NAND:.*]] = hw.instance {{.*}} @nand2({{.*}} {test.arrival_times = [2]}
// WINDOW-NEXT: hw.instance {{.*}} @and2({{.*}}%[[NAND]]{{.*}} {test.arrival_times = [4]}
// WINDOW-NEXT: hw.instance {{.*}} @and2({{.*}}%[[NAND]]{{.*}} {test.arrival_times = [4]}
// WINDOW-NOT: hw.instance {{.*}} @inv(
// WINDOW: hw.output
hw.module @joint(in %a : i1, in %b : i1, in %c : i1, in %d : i1,
                 in %e : i1, in %f : i1, in %g : i1,
                 out x : i1, out y : i1, out slow : i1) {
  %p = synth.aig.and_inv %a, %b : i1
  %x = synth.aig.and_inv not %p, %c : i1
  %y = synth.aig.and_inv not %p, %d : i1
  %s = synth.aig.and_inv %e, %f : i1
  %slow = synth.aig.and_inv %s, %g : i1
  hw.output %x, %y, %slow : i1, i1, i1
}

// With no independent slow cone, the joint choice would increase the seeded
// output arrival from 3 to 4.
// WINDOW-LABEL: hw.module @critical(
// WINDOW-NEXT: %[[AND:.*]] = hw.instance {{.*}} @and2(
// WINDOW-NEXT: hw.instance {{.*}} @andnot(a: %[[AND]]{{.*}} {test.arrival_times = [3]}
// WINDOW-NEXT: hw.instance {{.*}} @andnot(a: %[[AND]]{{.*}} {test.arrival_times = [3]}
// WINDOW-NEXT: hw.output
hw.module @critical(in %a : i1, in %b : i1, in %c : i1, in %d : i1,
                    out x : i1, out y : i1) {
  %p = synth.aig.and_inv %a, %b : i1
  %x = synth.aig.and_inv not %p, %c : i1
  %y = synth.aig.and_inv not %p, %d : i1
  hw.output %x, %y : i1, i1
}

// Structural hashing merges the duplicate producers before a new cover is
// built. The resulting producer and its two consumers can be remapped jointly.
// HASH-LABEL: hw.module @after_hash(
// HASH-NEXT: %[[NAND:.*]] = hw.instance {{.*}} @nand2(
// HASH-NEXT: hw.instance {{.*}} @and2({{.*}}%[[NAND]]
// HASH-NEXT: hw.instance {{.*}} @and2({{.*}}%[[NAND]]
// HASH-NOT: hw.instance {{.*}} @inv(
// HASH: hw.output
hw.module @after_hash(in %a : i1, in %b : i1, in %c : i1, in %d : i1,
                      in %e : i1, in %f : i1, in %g : i1,
                      out x : i1, out y : i1, out slow : i1) {
  %p = synth.aig.and_inv %a, %b : i1
  %q = synth.aig.and_inv %a, %b : i1
  %x = synth.aig.and_inv not %p, %c : i1
  %y = synth.aig.and_inv not %q, %d : i1
  %s = synth.aig.and_inv %e, %f : i1
  %slow = synth.aig.and_inv %s, %g : i1
  hw.output %x, %y, %slow : i1, i1, i1
}

// -----

hw.module @inv(in %a : i1, out y : i1) attributes {synth.mapping_cost = #synth.mapping_cost<area = 1.5 : f64, arcs = [#synth.linear_timing_arc<1, 0, #synth.polarity<negative>>]>} {
  %y = synth.aig.and_inv not %a : i1
  hw.output %y : i1
}

hw.module @and2(in %a : i1, in %b : i1, out y : i1) attributes {synth.mapping_cost = #synth.mapping_cost<area = 1.0 : f64, arcs = [#synth.linear_timing_arc<2, 0, #synth.polarity<positive>>, #synth.linear_timing_arc<2, 0, #synth.polarity<positive>>]>} {
  %y = synth.aig.and_inv %a, %b : i1
  hw.output %y : i1
}

// Both consumers use the same adapter. The output buffer observes the
// positive phase, which must still be available at the module boundary.
// WINDOW-LABEL: hw.module @shared_adapter(
// WINDOW-NEXT: %[[P:.*]] = hw.instance {{.*}} @and2(
// WINDOW-NEXT: %[[N:.*]] = hw.instance {{.*}} @inv(a: %[[P]]{{.*}} {test.arrival_times = [3]}
// WINDOW-NEXT: hw.instance {{.*}} @and2({{.*}}%[[N]]{{.*}} {test.arrival_times = [5]}
// WINDOW-NEXT: hw.instance {{.*}} @and2({{.*}}%[[N]]{{.*}} {test.arrival_times = [5]}
// WINDOW-NEXT: hw.output %[[P]],
hw.module @shared_adapter(in %a : i1, in %b : i1, in %c : i1, in %d : i1,
                          out positive : i1, out x : i1, out y : i1) {
  %p = synth.aig.and_inv %a, %b : i1
  %x = synth.aig.and_inv not %p, %c : i1
  %y = synth.aig.and_inv not %p, %d : i1
  %alias = synth.aig.and_inv %p : i1
  hw.output %alias, %x, %y : i1, i1, i1
}
