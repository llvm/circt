; RUN: firtool %s --format=fir -verilog | FileCheck %s

FIRRTL version 7.0.0

circuit AnalogPortCase :
  extmodule AnalogDevice:
    input a : Analog<8>
    output b : Analog<4>

  public module AnalogPortCase :
    input a : Analog<8>
    output b : Analog<4>

    inst device of AnalogDevice
    attach (a, device.a)
    attach (b, device.b)

  public module AnalogVectorConstantIndex :
    input v : Analog<8>[2]

    inst device of AnalogDevice
    attach (device.a, v[UInt<1>(0)])

  public module AnalogVectorNodeIndex :
    input v : Analog<8>[2]

    inst device of AnalogDevice
    node n = UInt<1>(0)
    attach (device.a, v[n])

  public module AnalogVectorWireIndex :
    input v : Analog<8>[2]

    inst device of AnalogDevice
    wire n : UInt<1>
    connect n, UInt<1>(0)
    attach (device.a, v[n])

; CHECK-LABEL: module AnalogPortCase(
; CHECK:         inout [7:0] a,
; CHECK:         inout [3:0] b
; CHECK:       );
; CHECK: AnalogDevice device (
; CHECK:   .a (a),
; CHECK:   .b (b)

; CHECK-LABEL: module AnalogVectorConstantIndex(
; CHECK-NEXT:     inout [7:0] v_0,
; CHECK-NEXT:                 v_1
; CHECK-NEXT:   );
; CHECK: AnalogDevice device (
; CHECK-NEXT:   .a (v_0),
; CHECK-NEXT:   .b (_b_wire)
; CHECK-NEXT: );

; CHECK-LABEL: module AnalogVectorNodeIndex(
; CHECK-NEXT:     inout [7:0] v_0,
; CHECK-NEXT:                 v_1
; CHECK-NEXT:   );
; CHECK: AnalogDevice device (
; CHECK-NEXT:   .a (v_0),
; CHECK-NEXT:   .b (_b_wire)
; CHECK-NEXT: );

; CHECK-LABEL: module AnalogVectorWireIndex(
; CHECK-NEXT:     inout [7:0] v_0,
; CHECK-NEXT:                 v_1
; CHECK-NEXT:   );
; CHECK: AnalogDevice device (
; CHECK-NEXT:   .a (v_0),
; CHECK-NEXT:   .b (_b_wire)
; CHECK-NEXT: );
