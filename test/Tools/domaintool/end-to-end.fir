; RUN: firtool %s --domain-mode=check --strip-domain=false --output-final-mlir=%t.mlir -o /dev/null
; RUN: domaintool %t.mlir --module Foo --domain 'ClockDomain,A,Option(),synchronous' --domain 'ClockDomain,B,Option(Ref(0)),synchronous' --assign 0 --assign 1 | FileCheck %s
; The negative run makes B refer to a different A with the same fields.
; RUN: not domaintool %t.mlir --module Foo --domain 'ClockDomain,A,Option(),synchronous' --domain 'ClockDomain,A,Option(),synchronous' --domain 'ClockDomain,B,Option(Ref(1)),synchronous' --assign 0 --assign 2 2>&1 | FileCheck %s --check-prefix=ERROR

FIRRTL version 7.0.0
circuit Foo:
  domain ClockDomain:
    name: String
    source: Option<AnyRef>
    relationship: String

  public module Foo:
    input A: Domain of ClockDomain
    input B: Domain of ClockDomain
    input a: UInt<1> domains [A]
    input b: UInt<1> domains [B]

    wire w: Domain of ClockDomain
    wire ref: AnyRef
    propassign ref, w
    propassert prop_eq(option_get_or_else(B.source, B), ref), "B must refer to A"
    domain_define w = A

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

; ERROR: error: OM property assertion failed: B must refer to A
