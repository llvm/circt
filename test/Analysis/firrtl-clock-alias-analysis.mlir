// RUN: circt-opt %s -test-firrtl-gated-clock-conversion=print-clock-aliases -split-input-file -o /dev/null | FileCheck %s
// RUN: circt-opt %s -test-firrtl-gated-clock-conversion=verify-clock-aliases -split-input-file -o /dev/null

// A gate aliases its input; dead gates stay tracked.
// CHECK-LABEL: clock-aliases @Gates
// CHECK-NEXT:  clock-alias-class: base=Gates.clk members=[Gates.<firrtl.int.clock_gate#0>, Gates.<firrtl.int.clock_gate#0>, Gates.clk]
firrtl.circuit "Gates" {
  firrtl.module @Gates(in %clk: !firrtl.clock, in %en1: !firrtl.uint<1>,
                       in %en2: !firrtl.uint<1>, in %d: !firrtl.uint<8>) {
    %g1 = firrtl.int.clock_gate %clk, %en1
    %g2 = firrtl.int.clock_gate %g1, %en2
    %r1 = firrtl.reg %g2 : !firrtl.clock, !firrtl.uint<8>
    %r2 = firrtl.reg %g2 : !firrtl.clock, !firrtl.uint<8>
    %r3 = firrtl.reg %clk : !firrtl.clock, !firrtl.uint<8>
    firrtl.matchingconnect %r1, %d : !firrtl.uint<8>
    firrtl.matchingconnect %r2, %d : !firrtl.uint<8>
    firrtl.matchingconnect %r3, %d : !firrtl.uint<8>
  }
}

// -----

// Wires and nodes are looked through. A cast of an integer is a base clock.
// CHECK-LABEL: clock-aliases @LookThrough
// CHECK-NEXT:  clock-alias-class: base=LookThrough.<firrtl.asClock#0> members=[LookThrough.<firrtl.asClock#0>]
// CHECK-NEXT:  clock-alias-class: base=LookThrough.<firrtl.asClock#0> members=[LookThrough.<firrtl.asClock#0>]
// CHECK-NEXT:  clock-alias-class: base=LookThrough.clk members=[LookThrough.clk, LookThrough.n, LookThrough.w]
firrtl.circuit "LookThrough" {
  firrtl.module @LookThrough(in %clk: !firrtl.clock, in %u: !firrtl.uint<1>,
                             in %d: !firrtl.uint<8>) {
    %w = firrtl.wire : !firrtl.clock
    firrtl.matchingconnect %w, %clk : !firrtl.clock
    %n = firrtl.node %w : !firrtl.clock
    %r1 = firrtl.reg %n : !firrtl.clock, !firrtl.uint<8>
    firrtl.matchingconnect %r1, %d : !firrtl.uint<8>
    %c1 = firrtl.asClock %u : (!firrtl.uint<1>) -> !firrtl.clock
    %c2 = firrtl.asClock %u : (!firrtl.uint<1>) -> !firrtl.clock
    %r2 = firrtl.reg %c1 : !firrtl.clock, !firrtl.uint<8>
    %r3 = firrtl.reg %c2 : !firrtl.clock, !firrtl.uint<8>
    firrtl.matchingconnect %r2, %d : !firrtl.uint<8>
    firrtl.matchingconnect %r3, %d : !firrtl.uint<8>
  }
}

// -----

// Instances that disagree on `b` keep it out of both classes.
// CHECK-LABEL: clock-aliases @Disagree
// CHECK-NEXT:  clock-alias-class: base=<none> members=[Child.b]
// CHECK-NEXT:  clock-alias-class: base=Disagree.c1 members=[Child.a, Disagree.c1, Disagree.i1.a, Disagree.i1.b, Disagree.i2.a]
// CHECK-NEXT:  clock-alias-class: base=Disagree.c2 members=[Disagree.c2, Disagree.i2.b]
firrtl.circuit "Disagree" {
  firrtl.module private @Child(in %a: !firrtl.clock, in %b: !firrtl.clock,
                       in %d: !firrtl.uint<8>) {
    %ra = firrtl.reg %a : !firrtl.clock, !firrtl.uint<8>
    %ra2 = firrtl.reg %a : !firrtl.clock, !firrtl.uint<8>
    %rb = firrtl.reg %b : !firrtl.clock, !firrtl.uint<8>
    firrtl.matchingconnect %ra, %d : !firrtl.uint<8>
    firrtl.matchingconnect %ra2, %d : !firrtl.uint<8>
    firrtl.matchingconnect %rb, %d : !firrtl.uint<8>
  }
  firrtl.module @Disagree(in %c1: !firrtl.clock, in %c2: !firrtl.clock,
                          in %d: !firrtl.uint<8>) {
    %a1, %b1, %d1 = firrtl.instance i1 @Child(in a: !firrtl.clock, in b: !firrtl.clock, in d: !firrtl.uint<8>)
    firrtl.matchingconnect %a1, %c1 : !firrtl.clock
    firrtl.matchingconnect %b1, %c1 : !firrtl.clock
    firrtl.matchingconnect %d1, %d : !firrtl.uint<8>
    %a2, %b2, %d2 = firrtl.instance i2 @Child(in a: !firrtl.clock, in b: !firrtl.clock, in d: !firrtl.uint<8>)
    firrtl.matchingconnect %a2, %c1 : !firrtl.clock
    firrtl.matchingconnect %b2, %c2 : !firrtl.clock
    firrtl.matchingconnect %d2, %d : !firrtl.uint<8>
  }
}

// -----

// Outputs that alias in a multiply instantiated module alias at each instance,
// but not across instances.
// CHECK-LABEL: clock-aliases @SharedOutput
// CHECK-NEXT:  clock-alias-class: base=<none> members=[SharedOutput.g1.o, SharedOutput.g1.p]
// CHECK-NEXT:  clock-alias-class: base=<none> members=[SharedOutput.g2.o, SharedOutput.g2.p]
// CHECK-NEXT:  clock-alias-class: base=Gen.<firrtl.int.clock_div#0> members=[Gen.<firrtl.int.clock_div#0>, Gen.o, Gen.p]
// CHECK-NEXT:  clock-alias-class: base=SharedOutput.clk members=[Gen.clk, SharedOutput.clk, SharedOutput.g1.clk, SharedOutput.g2.clk]
firrtl.circuit "SharedOutput" {
  firrtl.module private @Gen(in %clk: !firrtl.clock, out %o: !firrtl.clock,
                             out %p: !firrtl.clock) {
    %c = firrtl.int.clock_div %clk by 1
    firrtl.matchingconnect %o, %c : !firrtl.clock
    firrtl.matchingconnect %p, %c : !firrtl.clock
  }
  firrtl.module @SharedOutput(in %clk: !firrtl.clock, in %d: !firrtl.uint<8>) {
    %c1, %o1, %p1 = firrtl.instance g1 @Gen(in clk: !firrtl.clock, out o: !firrtl.clock, out p: !firrtl.clock)
    firrtl.matchingconnect %c1, %clk : !firrtl.clock
    %c2, %o2, %p2 = firrtl.instance g2 @Gen(in clk: !firrtl.clock, out o: !firrtl.clock, out p: !firrtl.clock)
    firrtl.matchingconnect %c2, %clk : !firrtl.clock
    %r1 = firrtl.reg %o1 : !firrtl.clock, !firrtl.uint<8>
    %r2 = firrtl.reg %p1 : !firrtl.clock, !firrtl.uint<8>
    %r3 = firrtl.reg %o2 : !firrtl.clock, !firrtl.uint<8>
    %r4 = firrtl.reg %p2 : !firrtl.clock, !firrtl.uint<8>
    firrtl.matchingconnect %r1, %d : !firrtl.uint<8>
    firrtl.matchingconnect %r2, %d : !firrtl.uint<8>
    firrtl.matchingconnect %r3, %d : !firrtl.uint<8>
    firrtl.matchingconnect %r4, %d : !firrtl.uint<8>
  }
}

// -----

// The inverters of aliased clocks alias each other, but not their input.
// CHECK-LABEL: clock-aliases @Inverters
// CHECK-NEXT:  clock-alias-class: base=Inverters.<firrtl.int.clock_inv#0> members=[Inverters.<firrtl.int.clock_inv#0>, Inverters.<firrtl.int.clock_inv#0>, Inverters.<firrtl.int.clock_inv#0>, Inverters.w]
// CHECK-NEXT:  clock-alias-class: base=Inverters.<firrtl.int.clock_inv#0> members=[Inverters.<firrtl.int.clock_inv#0>]
// CHECK-NEXT:  clock-alias-class: base=Inverters.a members=[Inverters.<firrtl.int.clock_gate#0>, Inverters.a, Inverters.w2]
// CHECK-NEXT:  clock-alias-class: base=Inverters.b members=[Inverters.b]
firrtl.circuit "Inverters" {
  firrtl.module @Inverters(in %a: !firrtl.clock, in %b: !firrtl.clock,
                           in %en: !firrtl.uint<1>, in %d: !firrtl.uint<8>) {
    %w = firrtl.wire : !firrtl.clock
    %w2 = firrtl.wire : !firrtl.clock
    firrtl.matchingconnect %w2, %a : !firrtl.clock
    %g = firrtl.int.clock_gate %a, %en
    %inv1 = firrtl.int.clock_inv %a
    %inv2 = firrtl.int.clock_inv %w2
    %inv3 = firrtl.int.clock_inv %g
    %inv4 = firrtl.int.clock_inv %b
    firrtl.matchingconnect %w, %inv1 : !firrtl.clock
    %r1 = firrtl.reg %inv1 : !firrtl.clock, !firrtl.uint<8>
    %r2 = firrtl.reg %inv2 : !firrtl.clock, !firrtl.uint<8>
    %r3 = firrtl.reg %inv3 : !firrtl.clock, !firrtl.uint<8>
    %r4 = firrtl.reg %inv4 : !firrtl.clock, !firrtl.uint<8>
    firrtl.matchingconnect %r1, %d : !firrtl.uint<8>
    firrtl.matchingconnect %r2, %d : !firrtl.uint<8>
    firrtl.matchingconnect %r3, %d : !firrtl.uint<8>
    firrtl.matchingconnect %r4, %d : !firrtl.uint<8>
  }
}

// -----

// A public module may also be instantiated outside the circuit, so its ports
// do not join its one caller's class, and its input is a base clock. Its
// instance is still related per instance: `b.o` passes `b.i` through, so its
// base is the caller's clock, while `b.g`, generated inside `Buf`, is a base
// clock of its own, as in the conversion.
// CHECK-LABEL: clock-aliases @PublicChild
// CHECK-NEXT:  clock-alias-class: base=Buf.<firrtl.int.clock_div#0> members=[Buf.<firrtl.int.clock_div#0>, Buf.g]
// CHECK-NEXT:  clock-alias-class: base=Buf.i members=[Buf.i, Buf.o]
// CHECK-NEXT:  clock-alias-class: base=PublicChild.b.g members=[PublicChild.b.g]
// CHECK-NEXT:  clock-alias-class: base=PublicChild.clk members=[PublicChild.b.i, PublicChild.b.o, PublicChild.clk]
firrtl.circuit "PublicChild" {
  firrtl.module @Buf(in %i: !firrtl.clock, out %o: !firrtl.clock,
                     out %g: !firrtl.clock, in %d: !firrtl.uint<8>) {
    firrtl.matchingconnect %o, %i : !firrtl.clock
    %c = firrtl.int.clock_div %i by 1
    firrtl.matchingconnect %g, %c : !firrtl.clock
    %r = firrtl.reg %i : !firrtl.clock, !firrtl.uint<8>
    firrtl.matchingconnect %r, %d : !firrtl.uint<8>
  }
  firrtl.module @PublicChild(in %clk: !firrtl.clock, in %d: !firrtl.uint<8>) {
    %i, %o, %g, %bd = firrtl.instance b @Buf(in i: !firrtl.clock, out o: !firrtl.clock, out g: !firrtl.clock, in d: !firrtl.uint<8>)
    firrtl.matchingconnect %i, %clk : !firrtl.clock
    firrtl.matchingconnect %bd, %d : !firrtl.uint<8>
    %r = firrtl.reg %o : !firrtl.clock, !firrtl.uint<8>
    %r2 = firrtl.reg %g : !firrtl.clock, !firrtl.uint<8>
    firrtl.matchingconnect %r, %d : !firrtl.uint<8>
    firrtl.matchingconnect %r2, %d : !firrtl.uint<8>
  }
}
