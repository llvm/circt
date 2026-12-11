; RUN: firtool -split-input-file %s | FileCheck %s

FIRRTL version 4.0.0
circuit Foo: %[[
  {
    "class": "firrtl.transforms.DontTouchAnnotation",
    "target": "~Foo|Foo>x"
  },
  {
    "class": "firrtl.transforms.DontTouchAnnotation",
    "target": "~Foo|Foo>y"
  },
  {
    "class": "firrtl.transforms.DontTouchAnnotation",
    "target": "~Foo|Foo>z"
  }
]]
  layer A, bind:
    layer B, bind:

  public module Foo:
    input in: UInt<1>

    input clock: Clock
    input cond: UInt<1>
    input enable: UInt<1>

    layerblock A:
      node x = in

      layerblock B:
        node y = x

      when cond:
        layerblock B:
          when x:
            node z = x
            assert(clock, cond, enable, "Test")

; CHECK-LABEL: module Foo_A_B();
; CHECK:         wire y = Foo.a.x;
; CHECK:         wire z = Foo.a.x;
; CHECK:         always @(posedge Foo.clock) begin
; CHECK-NEXT:      if (Foo.cond & Foo.a.x & Foo.enable)
; CHECK-NEXT:        assert(Foo.cond) else $error("Test");
; CHECK-NEXT:    end // always @(posedge)
; CHECK-NEXT:  endmodule

; CHECK-LABEL: module Foo_A();
; CHECK-NEXT:    wire x = Foo.in;
; CHECK-NEXT:  endmodule

; CHECK-LABEL: FILE "layers-Foo-A.sv"
; CHECK:       `ifndef layers_Foo_A
; CHECK-NEXT:    `define layers_Foo_A
; CHECK-NEXT:     bind Foo Foo_A a ();
; CHECK-NEXT:  `endif // not def layers_Foo_A

; CHECK-LABEL: FILE "layers-Foo-A-B.sv"
; CHECK:       `ifndef layers_Foo_A_B
; CHECK-NEXT:    `define layers_Foo_A_B
; CHECK-NEXT:    `include "layers-Foo-A.sv"
; CHECK-NEXT:    bind Foo Foo_A_B a_b ();
; CHECK-NEXT:  `endif // not def layers_Foo_A_B

; // -----

FIRRTL version 5.0.0

circuit Foo:
  layer A, inline:
    layer B, bind:

  ; Check contents of bound-in-module and bindfile.

  ; CHECK: module Foo_A_B();
  ; CHECK:   always @(posedge Foo.clock) begin
  ; CHECK:     if (Foo.enable)
  ; CHECK:       assert(Foo.cond) else $error("message");
  ; CHECK: endmodule

  ; CHECK: FILE "layers-Foo-A-B.sv"
  ; CHECK: `ifndef layers_Foo_A_B
  ; CHECK:   `define layers_Foo_A_B
  ; CHECK:   `ifndef layer$A
  ; CHECK:     `_ERROR_A_not_enabled
  ; CHECK:   `endif // not def layer$A
  ; CHECK:   bind Foo Foo_A_B a_b ();
  ; CHECK: `endif // not def layers_Foo_A_B

  public module Foo:
    input clock : Clock
    input cond : UInt<1>
    input enable : UInt<1>

    layerblock A:
      layerblock B:
        assert(clock, cond, enable, "message")

; // -----

; A layer read of an aggregate output port should read the port, not the bounce
; wire created by LowerSignatures.
;
; https://github.com/llvm/circt/issues/11114

FIRRTL version 4.0.0

circuit Foo:
  layer A, bind:

  ; CHECK-LABEL: module Foo_A();
  ; CHECK:         assert(Foo.b_c) else $error("Test");

  public module Foo:
    input clock : Clock
    input a : UInt<1>
    output b : { c : UInt<1> }

    connect b.c, not(a)

    layerblock A:
      assert(clock, b.c, UInt<1>(1), "Test")

; // -----

; Verification reads the port while the design reads its driver.
FIRRTL version 4.0.0
circuit LayerCapture:
  layer L, bind:

  ; CHECK-LABEL: module LayerCapture_L();
  ; CHECK:         assert(LayerCapture.out) else $error("Test");
  ; CHECK-LABEL: module LayerCapture(
  ; CHECK:         assign out = ~in;
  ; CHECK-NEXT:    assign out2 = other & ~in;

  public module LayerCapture:
    input in : UInt<1>
    input other : UInt<1>
    input clock : Clock
    output out : UInt<1>
    output out2 : UInt<1>
    node pred = not(in)
    connect out, pred
    connect out2, and(other, out)
    layerblock L:
      assert(clock, pred, UInt<1>(1), "Test")
