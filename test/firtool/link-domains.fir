; RUN: split-file %s %t
; RUN: firtool %t/parent.fir -output-final-mlir=%t/parent.mlir -strip-domain=false -o /dev/null
; RUN: firtool %t/child.fir -output-final-mlir=%t/child.mlir -strip-domain=false -o /dev/null
; RUN: not om-linker %t/parent.mlir %t/child.mlir 2>&1 | FileCheck %s --check-prefix=ERROR
; RUN: not om-linker %t/child.mlir %t/parent.mlir 2>&1 | FileCheck %s --check-prefix=ERROR

; ERROR: OM property assertion failed: flag must be set

;--- child.fir
FIRRTL version 7.0.0
circuit Child:
  domain D:
    flag: Bool
  public module Child:
    input d: Domain of D
    propassert d.flag, String("flag must be set")

;--- parent.fir
FIRRTL version 7.0.0
circuit Parent:
  domain D:
    flag: Bool
  extmodule Child:
    input d: Domain of D
  public module Parent:
    domain dDomain of D(Bool(false))
    inst child of Child
    domain_define child.d = dDomain
