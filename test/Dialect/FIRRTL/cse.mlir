// RUN: circt-opt -cse %s | FileCheck %s

firrtl.circuit "And" {

// CHECK-LABEL: firrtl.module @And
firrtl.module @And(in %in1: !firrtl.uint<4>, in %in2: !firrtl.uint<4>,
                   out %out1: !firrtl.uint<4>,
                   out %out2: !firrtl.uint<4>) {
  // And operations should get CSE'd.

  // CHECK: %0 = firrtl.and %in1, %in2
  %0 = firrtl.and %in1, %in2 : (!firrtl.uint<4>, !firrtl.uint<4>) -> !firrtl.uint<4>
  // CHECK-NEXT: firrtl.connect %out1, %0
  firrtl.connect %out1, %0 : !firrtl.uint<4>, !firrtl.uint<4>

  // CHECK-NEXT: firrtl.connect %out2, %0
  %1 = firrtl.and %in1, %in2 : (!firrtl.uint<4>, !firrtl.uint<4>) -> !firrtl.uint<4>
  firrtl.connect %out2, %1 : !firrtl.uint<4>, !firrtl.uint<4>
}

// CHECK-LABEL: firrtl.module @Wire
firrtl.module @Wire() {

   // CHECK: %_t = firrtl.wire
   // CHECK-NEXT: %_t_0 = firrtl.wire
   %w1 = firrtl.wire {name = "_t"} : !firrtl.uint<1>
   %w2 = firrtl.wire {name = "_t"} : !firrtl.uint<1>

  // CHECK-NEXT: firrtl.connect %_t, %_t_0
  firrtl.connect %w1, %w2 : !firrtl.uint<1>, !firrtl.uint<1>
}

// Invalids do not CSE
// CHECK-LABEL: firrtl.module @Invalid
firrtl.module @Invalid(in %cond: !firrtl.uint<1>,
                   out %out: !firrtl.uint<4>) {
  // CHECK: invalid_ui4
  %invalid1_ui4 = firrtl.invalidvalue : !firrtl.uint<4>
  // CHECK-NEXT: invalid_ui4_0
  %invalid2_ui4 = firrtl.invalidvalue : !firrtl.uint<4>
  %7 = firrtl.mux (%cond, %invalid1_ui4, %invalid2_ui4) : (!firrtl.uint<1>, !firrtl.uint<4>, !firrtl.uint<4>) -> !firrtl.uint<4>
  firrtl.connect %out, %7 : !firrtl.uint<4>, !firrtl.uint<4>

}

firrtl.domain @ClockDomain
firrtl.extmodule @Domains_Bar(
  in A: !firrtl.domain<@ClockDomain()>,
  in B: !firrtl.domain<@ClockDomain()>
)
// Anonymous domains are DCE'd, but not CSE'd.
// CHECK-LABEL: firrtl.module @Domains_Foo(
firrtl.module @Domains_Foo() {
  // CHECK-NEXT: %0 = firrtl.domain.anon
  %0 = firrtl.domain.anon : !firrtl.domain<@ClockDomain()>
  // CHECK-NEXT: %1 = firrtl.domain.anon
  %1 = firrtl.domain.anon : !firrtl.domain<@ClockDomain()>
  %bar_A, %bar_B = firrtl.instance bar @Domains_Bar(
    in A: !firrtl.domain<@ClockDomain()>,
    in B: !firrtl.domain<@ClockDomain()>
  )
  // CHECK: firrtl.domain.define %bar_A, %0 : !firrtl.domain<@ClockDomain()>
  firrtl.domain.define %bar_A, %0 : !firrtl.domain<@ClockDomain()>
  // CHECK-NEXT: firrtl.domain.define %bar_B, %1 : !firrtl.domain<@ClockDomain()>
  firrtl.domain.define %bar_B, %1 : !firrtl.domain<@ClockDomain()>

  // CHECK-NOT: firrtl.domain.define
  %2 = firrtl.domain.anon : !firrtl.domain<@ClockDomain()>
}

// Registry allocations must remain distinct.
// CHECK-LABEL: firrtl.module @Registries(
firrtl.module @Registries(out %a: !firrtl.registry<integer>, out %b: !firrtl.registry<integer>) {
  // CHECK: %[[A:.*]] = firrtl.registry.create : !firrtl.registry<integer>
  %0 = firrtl.registry.create : !firrtl.registry<integer>
  // CHECK-NEXT: %[[B:.*]] = firrtl.registry.create : !firrtl.registry<integer>
  %1 = firrtl.registry.create : !firrtl.registry<integer>
  // CHECK-NEXT: firrtl.propassign %a, %[[A]]
  firrtl.propassign %a, %0 : !firrtl.registry<integer>
  // CHECK-NEXT: firrtl.propassign %b, %[[B]]
  firrtl.propassign %b, %1 : !firrtl.registry<integer>
}

// UnknownValueOp should CSE
// CHECK-LABEL: firrtl.module @UnknownValue(
firrtl.module @UnknownValue(out %a: !firrtl.integer, out %b: !firrtl.integer) {
  // CHECK: %0 = firrtl.unknown : !firrtl.integer
  %0 = firrtl.unknown : !firrtl.integer
  // CHECK-NEXT: firrtl.propassign %a, %0
  firrtl.propassign %a, %0 : !firrtl.integer
  // CHECK-NEXT: firrtl.propassign %b, %0
  %1 = firrtl.unknown : !firrtl.integer
  firrtl.propassign %b, %1 : !firrtl.integer
}

}
