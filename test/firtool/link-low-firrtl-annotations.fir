; RUN: rm -rf %t && split-file %s %t
; RUN: firtool %t/A.fir %t/B.fir --annotation-file=%t/annos.json | FileCheck %s
; RUN: not firtool %t/A.fir %t/B.fir --annotation-file=%t/bad.json 2>&1 | FileCheck %s --check-prefix=BAD

; Each annotation goes to the input whose circuit its target names.

; CHECK-LABEL: module A(
; CHECK:         wire w = i;
; CHECK-LABEL: module B(
; CHECK:         wire v = i;

; BAD: error: annotation target '~C|C>v' names a circuit that is not an input

;--- annos.json
[
  {"class": "firrtl.transforms.DontTouchAnnotation", "target": "~A|A>w"},
  {"class": "firrtl.transforms.DontTouchAnnotation", "target": "~B|B>v"}
]

;--- bad.json
[
  {"class": "firrtl.transforms.DontTouchAnnotation", "target": "~C|C>v"}
]

;--- A.fir
FIRRTL version 7.0.0
circuit A :
  extmodule B :
    input i : UInt<1>
    output o : UInt<1>
  public module A :
    input i : UInt<1>
    output o : UInt<1>
    wire w : UInt<1>
    connect w, i
    inst b of B
    connect b.i, w
    connect o, b.o

;--- B.fir
FIRRTL version 7.0.0
circuit B :
  public module B :
    input i : UInt<1>
    output o : UInt<1>
    wire v : UInt<1>
    connect v, i
    connect o, v
