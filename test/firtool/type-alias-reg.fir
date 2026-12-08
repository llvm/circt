; RUN: firtool --split-input-file %s | FileCheck %s

; A register whose type is a type alias.
; See https://github.com/llvm/circt/issues/11745

FIRRTL version 4.0.0
circuit Top :
  ; CHECK-LABEL: module Top(
  ; CHECK:         var U r;
  ; CHECK:         always @(posedge clock)
  ; CHECK-NEXT:      r <= i;
  ; CHECK:         r = _RANDOM[/*Zero width*/ 1'b0][7:0];
  ; CHECK:         assign o = r;
  type U = UInt<8>
  public module Top :
    input clock : Clock
    input i : U
    output o : U
    reg r : U, clock
    connect r, i
    connect o, r

;// -----

; A register with reset whose type is a type alias.

FIRRTL version 4.0.0
circuit Top :
  ; CHECK-LABEL: module Top(
  ; CHECK:         var U r;
  ; CHECK:         always @(posedge clock) begin
  ; CHECK-NEXT:      if (reset)
  ; CHECK-NEXT:        r <= 8'h0;
  ; CHECK-NEXT:      else
  ; CHECK-NEXT:        r <= i;
  type U = UInt<8>
  public module Top :
    input clock : Clock
    input reset : UInt<1>
    input i : U
    output o : U
    regreset r : U, clock, reset, UInt<4>(0)
    connect r, i
    connect o, r
