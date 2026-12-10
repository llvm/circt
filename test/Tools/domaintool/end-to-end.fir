; RUN: split-file %s %t
; RUN: firtool %t/design.fir --domain-mode=check --strip-domain=false --output-final-mlir=%t/design.mlir -o /dev/null
; RUN: firtool %t/wrapper.fir --output-final-mlir=%t/wrapper.mlir -o /dev/null
; Let domaintool evaluate the property assertions for the selected wrapper.
; RUN: om-linker --disable-elaboration %t/design.mlir %t/wrapper.mlir -o %t/linked.mlir
; RUN: domaintool %t/linked.mlir --module Wrapper | FileCheck %s
; RUN: not domaintool %t/linked.mlir --module BadWrapper 2>&1 | FileCheck %s --check-prefix=ERROR

;--- design.fir
FIRRTL version 7.0.0
circuit Foo:
  domain ClockDomain:
    name: String
    source: String
    relationship: String

  public module Foo:
    input A: Domain of ClockDomain
    input B: Domain of ClockDomain
    input a: UInt<1> domains [A]
    input b: UInt<1> domains [B]

    wire w: Domain of ClockDomain
    propassert prop_eq(w.source, A.name), "B must refer to A"
    propassert prop_eq(w.relationship, String("synchronous")), "B must be synchronous with A"
    domain_define w = B

; CHECK:      {
; CHECK-NEXT:   "clocks": [
; CHECK-NEXT:     {
; CHECK-NEXT:       "name_pattern": "A",
; CHECK-NEXT:       "define_period": "A_PERIOD",
; CHECK-NEXT:       "clock_relationships": []
; CHECK-NEXT:     },
; CHECK-NEXT:     {
; CHECK-NEXT:       "name_pattern": "B",
; CHECK-NEXT:       "define_period": "B_PERIOD",
; CHECK-NEXT:       "clock_relationships": [
; CHECK-NEXT:         {
; CHECK-NEXT:           "name_pattern": "A",
; CHECK-NEXT:           "relationship": "sync"
; CHECK-NEXT:         }
; CHECK-NEXT:       ]
; CHECK-NEXT:     }
; CHECK-NEXT:   ],
; CHECK-NEXT:   "static_ports": [],
; CHECK-NEXT:   "asynchronous_ports": [],
; CHECK-NEXT:   "synchronous_ports": [
; CHECK-NEXT:     {
; CHECK-NEXT:       "name_pattern": "A",
; CHECK-NEXT:       "port_patterns": [
; CHECK-NEXT:         "a"
; CHECK-NEXT:       ],
; CHECK-NEXT:       "comment": null
; CHECK-NEXT:     },
; CHECK-NEXT:     {
; CHECK-NEXT:       "name_pattern": "B",
; CHECK-NEXT:       "port_patterns": [
; CHECK-NEXT:         "b"
; CHECK-NEXT:       ],
; CHECK-NEXT:       "comment": null
; CHECK-NEXT:     }
; CHECK-NEXT:   ]
; CHECK-NEXT: }
; CHECK-NOT: {{.}}

; ERROR: error: OM property assertion failed: B must be synchronous with A

;--- wrapper.fir
FIRRTL version 7.0.0
circuit Wrapper:
  ; These declarations match the classes generated from design.fir.
  extclass ClockDomain:
    input name_in: String
    input source_in: String
    input relationship_in: String
    output name_out: String
    output source_out: String
    output relationship_out: String

  extclass ClockDomain_out:
    input domainInfo_in: Inst<ClockDomain>
    input associations_in: List<Path>
    output domainInfo_out: Inst<ClockDomain>
    output associations_out: List<Path>

  extclass Foo_Class:
    input A: Inst<ClockDomain>
    input B: Inst<ClockDomain>
    output A_out: Inst<ClockDomain_out>
    output B_out: Inst<ClockDomain_out>

  class ConfigureFoo:
    input relationship: String
    output A_out: Inst<ClockDomain_out>
    output B_out: Inst<ClockDomain_out>

    object a of ClockDomain
    propassign a.name_in, String("A")
    propassign a.source_in, String("A")
    propassign a.relationship_in, String("synchronous")

    object b of ClockDomain
    propassign b.name_in, String("B")
    propassign b.source_in, String("A")
    propassign b.relationship_in, relationship

    object foo of Foo_Class
    propassign foo.A, a
    propassign foo.B, b
    propassign A_out, foo.A_out
    propassign B_out, foo.B_out

  public module Wrapper:
    output A_out: Inst<ClockDomain_out>
    output B_out: Inst<ClockDomain_out>
    object config of ConfigureFoo
    propassign config.relationship, String("synchronous")
    propassign A_out, config.A_out
    propassign B_out, config.B_out

  public module BadWrapper:
    output A_out: Inst<ClockDomain_out>
    output B_out: Inst<ClockDomain_out>
    object config of ConfigureFoo
    propassign config.relationship, String("rational")
    propassign A_out, config.A_out
    propassign B_out, config.B_out
