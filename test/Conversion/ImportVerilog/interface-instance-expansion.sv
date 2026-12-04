// RUN: circt-verilog --ir-moore %s | FileCheck %s
// REQUIRES: slang
//
// Internal issue in Slang v3 about jump depending on uninitialised value.
// UNSUPPORTED: valgrind

interface input_if(input logic clk);
  logic seen;
  assign seen = clk;
endinterface

// CHECK-LABEL: moore.module @InterfaceContinuousAssign(
// CHECK-SAME: in %[[CLKA:[^ ,]+]] : !moore.l1, in %[[CLKB:[^ ,]+]] : !moore.l1, out yA : !moore.l1, out yB : !moore.l1
module InterfaceContinuousAssign(input logic clkA, input logic clkB,
                                 output logic yA, output logic yB);
  input_if a(clkA);
  input_if b(clkB);
  assign yA = a.seen;
  assign yB = b.seen;

  // CHECK: %[[A_CLK:.+]] = moore.assigned_variable %[[CLKA]] : l1
  // CHECK: %[[A_SEEN:.+]] = moore.assigned_variable %[[A_CLK]] : l1
  // CHECK: %[[B_CLK:.+]] = moore.assigned_variable %[[CLKB]] : l1
  // CHECK: %[[B_SEEN:.+]] = moore.assigned_variable %[[B_CLK]] : l1
  // CHECK: moore.output %[[A_SEEN]], %[[B_SEEN]] : !moore.l1, !moore.l1
endmodule

interface sample_if(input logic clk);
  logic sampled;
  always_comb sampled = clk;
endinterface

// CHECK-LABEL: moore.module @InterfaceProceduralAssign(
// CHECK-SAME: in %[[CLK:[^ ,]+]] : !moore.l1, out y : !moore.l1
module InterfaceProceduralAssign(input logic clk, output logic y);
  sample_if vif(clk);
  assign y = vif.sampled;

  // CHECK: %[[INNER_CLK:.+]] = moore.net wire : <l1>
  // CHECK: %[[SAMPLED:.+]] = moore.variable : <l1>
  // CHECK: moore.assign %[[INNER_CLK]], %[[CLK]] : net<l1>
  // CHECK: moore.procedure always_comb {
  // CHECK:   %[[CLK_READ:.+]] = moore.read %[[INNER_CLK]] : net<l1>
  // CHECK:   moore.blocking_assign %[[SAMPLED]], %[[CLK_READ]] : l1
  // CHECK:   moore.return
  // CHECK: }
  // CHECK: %[[SAMPLED_READ:.+]] = moore.read %[[SAMPLED]] : ref<l1>
  // CHECK: moore.output %[[SAMPLED_READ]] : !moore.l1
endmodule

interface expr_if(input logic a);
  logic seen;
  assign seen = a;
endinterface

// CHECK-LABEL: moore.module @InterfaceInputExpression(
module InterfaceInputExpression(input logic x, input logic y, output logic z);
  expr_if e(x & y);
  assign z = e.seen;

  // CHECK: %[[A:.+]] = moore.assigned_variable %[[AND:.+]] : l1
  // CHECK: %[[SEEN:.+]] = moore.assigned_variable %[[A]] : l1
  // CHECK: %[[AND]] = moore.and
endmodule

interface out_if(output logic o);
  assign o = 1'b1;
endinterface

// CHECK-LABEL: moore.module @InterfaceOutputPort(
module InterfaceOutputPort(output logic z);
  logic w;
  out_if e(w);
  assign z = w;

  // CHECK: %[[ONE:.+]] = moore.constant 1 : l1
  // CHECK: %w = moore.assigned_variable %[[O:.+]] : l1
  // CHECK: %[[O]] = moore.assigned_variable %[[ONE]] : l1
endmodule

interface wide_out_if(output logic [7:0] o);
  assign o = 8'hff;
endinterface

// CHECK-LABEL: moore.module @InterfaceOutputConversion(
module InterfaceOutputConversion(output logic [15:0] z);
  logic [15:0] w;
  wide_out_if e(w);
  assign z = w;

  // CHECK: %w = moore.assigned_variable %[[EXT:.+]] : l16
  // CHECK: %[[O:.+]] = moore.assigned_variable {{.+}} : l8
  // CHECK: %[[EXT]] = moore.zext %[[O]] : l8 -> l16
endmodule
