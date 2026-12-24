// RUN: circt-translate --import-verilog %s | FileCheck %s
// REQUIRES: slang

// Internal issue in Slang v3 about jump depending on uninitialized value.
// UNSUPPORTED: valgrind

// Slang models a labeled statement as a sequential block wrapped around the
// statement itself. A labeled concurrent assertion must still be emitted
// directly into the module body, the same way an unlabeled one is, instead of
// being buried in an `always` procedure that no later pass can dissolve.

// CHECK-LABEL: moore.module @Unlabeled
// CHECK-NOT: moore.procedure
// CHECK: verif.assert
module Unlabeled(input logic clk, input logic a, input logic b);
  assert property (@(posedge clk) a |-> b);
endmodule

// CHECK-LABEL: moore.module @Labeled
// CHECK-NOT: moore.procedure
// CHECK: verif.assert
module Labeled(input logic clk, input logic a, input logic b);
  my_assert: assert property (@(posedge clk) a |-> b);
endmodule

// CHECK-LABEL: moore.module @LabeledAssume
// CHECK-NOT: moore.procedure
// CHECK: verif.assume
module LabeledAssume(input logic clk, input logic a, input logic b);
  my_assume: assume property (@(posedge clk) a |-> b);
endmodule

// CHECK-LABEL: moore.module @LabeledCover
// CHECK-NOT: moore.procedure
// CHECK: verif.cover
module LabeledCover(input logic clk, input logic a, input logic b);
  my_cover: cover property (@(posedge clk) a && b);
endmodule

// Several labeled assertions in one module all land in the module body.
// CHECK-LABEL: moore.module @ManyLabeled
// CHECK-NOT: moore.procedure
// CHECK: verif.assert
// CHECK: verif.assert
// CHECK: verif.assert
module ManyLabeled(input logic clk, input logic a, input logic b);
  first:  assert property (@(posedge clk) a |-> b);
  second: assert property (@(posedge clk) b |-> a);
  third:  assert property (@(posedge clk) a);
endmodule

// A procedure that is not a concurrent assertion keeps its procedure.
// CHECK-LABEL: moore.module @OrdinaryProcedure
// CHECK: moore.procedure always_comb
module OrdinaryProcedure(input logic a, output logic b);
  always_comb begin
    b = a;
  end
endmodule

// Slang wraps a module-level deferred immediate assertion in the same synthetic
// `always` procedure. Check that this isn't stripped.
// CHECK-LABEL: moore.module @DeferredImmediate
// CHECK: moore.procedure always {
// CHECK: moore.assert final
// CHECK: moore.procedure always {
// CHECK: moore.assume final
// CHECK: moore.procedure always {
// CHECK: moore.cover final
module DeferredImmediate(input logic a, input logic b);
  assert final (a);
  assume final (b);
  cover final (a && b);
endmodule

// A sequence used as a property defaults to weak in assert and assume, and
// strong in cover. An implication's antecedent must remain a sequence.
// CHECK-LABEL: moore.module @DefaultSequenceStrength
module DefaultSequenceStrength(input bit clk, a, b);
  // CHECK: [[DELAY:%.+]] = ltl.delay {{%.+}}, 1 : i1
  // CHECK-NEXT: [[WEAK:%.+]] = ltl.weak [[DELAY]] : !ltl.sequence
  // CHECK-NEXT: [[IMPL:%.+]] = ltl.implication {{%.+}}, [[WEAK]] : i1, !ltl.property
  // CHECK: [[CLK:%.+]] = ltl.clock [[IMPL]], posedge {{%.+}} : !ltl.property
  // CHECK-NEXT: verif.assert [[CLK]] : !ltl.property
  assert property (@(posedge clk) a |-> ##[1:$] b);

  // CHECK: [[LHS:%.+]] = ltl.concat
  // CHECK: [[WEAK:%.+]] = ltl.weak
  // CHECK: [[ANTECEDENT:%.+]] = ltl.concat [[LHS]],
  // CHECK-NEXT: ltl.implication [[ANTECEDENT]], [[WEAK]] : !ltl.sequence, !ltl.property
  // CHECK: verif.assume
  assume property (@(posedge clk) a ##1 b |=> ##1 a);

  // CHECK: [[SEQ:%.+]] = ltl.concat
  // CHECK-NEXT: [[STRONG:%.+]] = ltl.strong [[SEQ]] : !ltl.sequence
  // CHECK: [[CLK:%.+]] = ltl.clock [[STRONG]], posedge {{%.+}} : !ltl.property
  // CHECK-NEXT: verif.cover [[CLK]] : !ltl.property
  cover property (@(posedge clk) a ##[1:$] b);

  // The default also applies to the consequent inside a named property.
  property delayed;
    a |-> ##1 b;
  endproperty
  // CHECK: [[STRONG:%.+]] = ltl.strong
  // CHECK-NEXT: ltl.implication {{%.+}}, [[STRONG]] : i1, !ltl.property
  // CHECK: verif.cover
  cover property (@(posedge clk) delayed);
endmodule
