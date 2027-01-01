; RUN: firtool -g %s -o %t.single.sv --emit-uhdi=%t.json
; RUN: FileCheck %s --check-prefix=SV < %t.single.sv
; RUN: FileCheck %s --check-prefixes=CHECK,SINGLE < %t.json
; RUN: firtool -g %s --split-verilog -o %t.dir --emit-uhdi=%t.dir/design.json
; RUN: FileCheck %s --check-prefix=SV < %t.dir/Child.sv
; RUN: FileCheck %s --check-prefixes=CHECK,SPLIT < %t.dir/design.json
; RUN: not firtool %s --emit-uhdi=%t.same -o %t.same 2>&1 | FileCheck %s --check-prefix=SAME
; RUN: not firtool %s --emit-uhdi=%t.json --split-input-file 2>&1 | FileCheck %s --check-prefix=INPUT
; RUN: not firtool %s --emit-uhdi=%t.json --parse-only 2>&1 | FileCheck %s --check-prefix=MODE

; The register name is a Verilog keyword. UHDI must use its legalized name.
; SV: logic [7:0] always_0;
; CHECK: "uhdi": "0.1"
; CHECK: "generated": {
; CHECK: "always_0": {
; CHECK-NEXT: "loc": [
; CHECK: "bindings": [
; CHECK: "always": "always_0"
; CHECK: "$inst": "u"
; CHECK: "files": [
; SINGLE: "path": "{{.*}}.single.sv"
; SPLIT: "path": "{{.*}}Child.sv"
; CHECK: "path": "Child.scala"
; SPLIT: "path": "{{.*}}Top.sv"
; CHECK: "path": "Top.scala"

; SAME: --emit-uhdi and -o must use different paths
; INPUT: --emit-uhdi cannot be used with --split-input-file
; MODE: --emit-uhdi requires Verilog emission

FIRRTL version 7.0.0
circuit Top :
  module Child : @[Child.scala 1:1]
    input clock : Clock
    input d : UInt<8>
    output q : UInt<8>
    reg always : UInt<8>, clock @[Child.scala 5:3]
    connect always, d
    connect q, always

  public module Top : @[Top.scala 1:1]
    input clock : Clock
    input data : UInt<8>
    output result : UInt<8>
    inst u of Child
    connect u.clock, clock
    connect u.d, data
    connect result, u.q
