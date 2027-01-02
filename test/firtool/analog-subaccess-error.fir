; RUN: not firtool %s --format=fir 2>&1 | FileCheck %s
; CHECK: error: 'firrtl.mux' op cannot lower mux with analog type
; CHECK: error: 'firrtl.mux' op LowerToHW couldn't handle this operation

FIRRTL version 5.0.0
circuit Foo :
  extmodule Bar :
    input a : Analog<1>
  public module Foo :
    input i : UInt<1>
    inst b of Bar
    wire v : Analog<1>[2]
    attach(b.a, v[i])
