; RUN: firtool -g %s --split-verilog -o %t.v --emit-uhdi=%t.json
; RUN: FileCheck %s < %t.json
; RUN: firtool %s --ir-hw | FileCheck %s --check-prefix=STRIP --implicit-check-not=dbg.

FIRRTL version 4.0.0
circuit Top:
  public module Top:
    input in: UInt<8>
    output out: UInt<8>
    connect out, in
    intrinsic(circt_debug_moduleinfo<typeName = "Counter">)
    node handle = intrinsic(circt_debug_value<typeName = "Byte"> : UInt<0>, in)
    intrinsic(circt_debug_var<name = "sourceInput">, handle)

; CHECK: "name": "Byte"
; CHECK: "Top": {
; CHECK: "name": "Counter"
; CHECK: "sourceInput": {
; CHECK: "dir": "in"
; CHECK: "sourceInput": "in"
; STRIP: hw.module @Top
