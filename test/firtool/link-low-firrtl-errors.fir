; RUN: rm -rf %t && split-file %s %t
; RUN: firtool %t/Loop.fir %t/Wire.fir --verify-diagnostics
; RUN: firtool %t/Rec.fir %t/RecBack.fir --verify-diagnostics
; RUN: not firtool %t/Mismatch.fir %t/Wire.fir 2>&1 | FileCheck %s --check-prefix=MISMATCH
; RUN: firtool %t/UnderLayer.fir %t/HasLayer.fir --verify-diagnostics
; RUN: not firtool %t/Mismatch.fir %t/Mismatch.fir 2>&1 | FileCheck %s --check-prefix=DUP

; Each input passes the checks alone; linking reveals the errors.

; DUP: error: circuit 'Mismatch' is defined by more than one input

; MISMATCH: error: has colliding symbol Wire which cannot be merged

;--- Loop.fir
FIRRTL version 7.0.0
circuit Loop :
  extmodule Wire :
    input i : UInt<1>
    output o : UInt<1>
  ; expected-error @below {{detected combinational cycle in a FIRRTL module, sample path: Loop.{w.i <- w.o <- w.i}}}
  public module Loop :
    output o : UInt<1>
    inst w of Wire
    connect w.i, w.o
    connect o, w.o

;--- Wire.fir
FIRRTL version 7.0.0
circuit Wire :
  public module Wire :
    input i : UInt<1>
    output o : UInt<1>
    connect o, i

;--- Rec.fir
FIRRTL version 7.0.0
circuit Rec :
  extmodule RecBack :
    input i : UInt<1>
  public module Rec :
    input i : UInt<1>
    ; expected-note @below {{Rec instantiates RecBack here}}
    inst b of RecBack
    connect b.i, i

;--- RecBack.fir
FIRRTL version 7.0.0
circuit RecBack :
  extmodule Rec :
    input i : UInt<1>
  ; expected-error @below {{recursive instantiation}}
  public module RecBack :
    input i : UInt<1>
    ; expected-note @below {{RecBack instantiates Rec here}}
    inst a of Rec
    connect a.i, i

;--- Mismatch.fir
FIRRTL version 7.0.0
circuit Mismatch :
  extmodule Wire :
    input i : UInt<1>
    output o : UInt<2>
  public module Mismatch :
    output o : UInt<2>
    inst w of Wire
    connect w.i, UInt<1>(0)
    connect o, w.o

;--- UnderLayer.fir
FIRRTL version 7.0.0
circuit UnderLayer :
  layer L, bind :
  extmodule HasLayer :
    input clock : Clock
  public module UnderLayer :
    input clock : Clock
    layerblock L :
      ; expected-note @below {{illegal instantiation under a layerblock here}}
      inst h of HasLayer
      connect h.clock, clock

;--- HasLayer.fir
FIRRTL version 7.0.0
circuit HasLayer :
  layer L, bind :
  ; expected-error @below {{either contains layerblocks or has at least one instance that is or contains a Grand Central companion or layerblocks}}
  public module HasLayer :
    input clock : Clock
    ; expected-note @below {{illegal layerblock here}}
    layerblock L :
      printf(clock, UInt<1>(1), "hi\n")
