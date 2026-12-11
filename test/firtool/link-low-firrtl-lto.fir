; RUN: rm -rf %t && split-file %s %t
; RUN: firtool %t/Top.fir %t/Child.fir | FileCheck %s --check-prefixes=CHECK,SEPARATE
; RUN: firtool %t/Top.fir %t/Child.fir --link-time-optimize | FileCheck %s --check-prefixes=CHECK,LTO

; With link-time optimization, the modules other inputs define become private
; and constants and dead ports propagate across inputs.

; CHECK-LABEL: module Top(
; SEPARATE:      Child c (
; SEPARATE-NEXT:   .en  (1'h1),
; LTO:           Child c (
; LTO-NEXT:        .in  (in),

; CHECK-LABEL: module Child(
; SEPARATE-NEXT: input        en,
; SEPARATE:      output       unused
; SEPARATE:      assign out = en ? in : 8'h0;
; LTO-NOT:       en
; LTO-NOT:       unused
; LTO:           assign out = in;

;--- Top.fir
FIRRTL version 7.0.0
circuit Top :
  extmodule Child :
    input en : UInt<1>
    input in : UInt<8>
    output out : UInt<8>
    output unused : UInt<1>
  public module Top :
    input in : UInt<8>
    output out : UInt<8>
    inst c of Child
    connect c.en, UInt<1>(1)
    connect c.in, in
    connect out, c.out

;--- Child.fir
FIRRTL version 7.0.0
circuit Child :
  public module Child :
    input en : UInt<1>
    input in : UInt<8>
    output out : UInt<8>
    output unused : UInt<1>
    connect out, mux(en, in, UInt<8>(0))
    connect unused, en
