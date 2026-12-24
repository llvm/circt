; RUN: firtool -g %s -o %t.sv --emit-uhdi=%t.json
; RUN: FileCheck %s < %t.json --implicit-check-not='"state_1"' --implicit-check-not='"state_h"'
; RUN: firtool %s -o %t.stripped.sv

; CHECK: "kind": "enum"
; CHECK: "name": "State"
; CHECK: "Busy": 1
; CHECK: "Idle": 0
; CHECK: "storage": "reg"

FIRRTL version 7.0.0
circuit Top :
  public module Top :
    input clock : Clock
    input d : UInt<1>
    output q : UInt<1>
    reg state : UInt<1>, clock
    connect state, d
    connect q, state
    node state_h = intrinsic(circt_debug_enum<typeName = "State", variant_Idle = 0, variant_Busy = 1> : UInt<0>, state)
    intrinsic(circt_debug_variable<name = "state">, state_h)
