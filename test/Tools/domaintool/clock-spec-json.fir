; RUN: split-file %s %t
; RUN: firtool %t/design.fir --domain-mode=check --strip-domain=false --output-final-mlir=%t/design.mlir -o /dev/null
; RUN: firtool %t/wrapper.fir --output-final-mlir=%t/wrapper.mlir -o /dev/null
; Let domaintool evaluate the property assertions for the selected wrapper.
; RUN: om-linker --disable-elaboration %t/design.mlir %t/wrapper.mlir -o %t/linked.mlir
; RUN: domaintool --format=clock-spec-json %t/linked.mlir --module Wrapper | FileCheck %s
; RUN: domaintool --format=clock-spec-json %t/linked.mlir --module StaticWrapper | FileCheck %s --check-prefix=STATIC
; RUN: domaintool --format=clock-spec-json %t/linked.mlir --module AsyncWrapper | FileCheck %s --check-prefix=ASYNC
; RUN: not domaintool --format=clock-spec-json %t/linked.mlir --module BadWrapper 2>&1 | FileCheck %s --check-prefix=ERROR
; RUN: not domaintool --format=clock-spec-json %t/linked.mlir --module BadSourceWrapper 2>&1 | FileCheck %s --check-prefix=BAD-SOURCE
; RUN: not domaintool --format=clock-spec-json %t/linked.mlir --module BadFlagsWrapper 2>&1 | FileCheck %s --check-prefix=BAD-FLAGS

;--- design.fir
FIRRTL version 7.0.0
circuit Foo:
  domain ClockDomain:
    name: String
    source: Option<AnyRef>
    clockGates: Registry<Path>
    relationship: String
    extra: Option<AnyRef>

  module ClockGate:
    input A: Domain of ClockDomain
    registry_insert A.clockGates, path("OMInstanceTarget:~|ClockGate")

  module Child:
    input A: Domain of ClockDomain
    inst gate of ClockGate
    domain_define gate.A = A

  public module Foo:
    input A: Domain of ClockDomain
    input B: Domain of ClockDomain
    input clk_a: Clock domains [A]
    input a: UInt<1> domains [A]
    input clk_b: Clock domains [B]
    input b: UInt<1> domains [B]

    inst gate of ClockGate
    domain_define gate.A = A
    inst child of Child
    domain_define child.A = A

    wire w: Domain of ClockDomain
    wire ref: AnyRef
    propassign ref, w
    propassert prop_eq(option_get_or_else(B.source, B), ref), "B must refer to A"
    propassert prop_eq(B.relationship, String("synchronous")), "B must be synchronous with A"
    domain_define w = A

; CHECK:      {
; CHECK-NEXT:   "clocks": [
; CHECK-NEXT:     {
; CHECK-NEXT:       "name_pattern": "clk_a",
; CHECK-NEXT:       "define_period": "CLK_A_PERIOD",
; CHECK-NEXT:       "clock_relationships": []
; CHECK-NEXT:     },
; CHECK-NEXT:     {
; CHECK-NEXT:       "name_pattern": "clk_b",
; CHECK-NEXT:       "define_period": "CLK_B_PERIOD",
; CHECK-NEXT:       "clock_relationships": [
; CHECK-NEXT:         {
; CHECK-NEXT:           "name_pattern": "clk_a",
; CHECK-NEXT:           "relationship": "sync"
; CHECK-NEXT:         }
; CHECK-NEXT:       ]
; CHECK-NEXT:     }
; CHECK-NEXT:   ],
; CHECK-NEXT:   "clock_gates": [
; CHECK-NEXT:     {
; CHECK-NEXT:       "path_pattern": "\\.gate$",
; CHECK-NEXT:       "clock": "clk_a",
; CHECK-NEXT:       "enforce_numbering": false
; CHECK-NEXT:     },
; CHECK-NEXT:     {
; CHECK-NEXT:       "path_pattern": "\\.child\\.gate$",
; CHECK-NEXT:       "clock": "clk_a",
; CHECK-NEXT:       "enforce_numbering": false
; CHECK-NEXT:     }
; CHECK-NEXT:   ],
; CHECK-NEXT:   "static_ports": [],
; CHECK-NEXT:   "asynchronous_ports": [],
; CHECK-NEXT:   "synchronous_ports": [
; CHECK-NEXT:     {
; CHECK-NEXT:       "name_pattern": "clk_a",
; CHECK-NEXT:       "port_patterns": [
; CHECK-NEXT:         "a"
; CHECK-NEXT:       ],
; CHECK-NEXT:       "comment": null
; CHECK-NEXT:     },
; CHECK-NEXT:     {
; CHECK-NEXT:       "name_pattern": "clk_b",
; CHECK-NEXT:       "port_patterns": [
; CHECK-NEXT:         "b"
; CHECK-NEXT:       ],
; CHECK-NEXT:       "comment": null
; CHECK-NEXT:     }
; CHECK-NEXT:   ]
; CHECK-NEXT: }
; CHECK-NOT: {{.}}

; ERROR: error: OM property assertion failed: B must be synchronous with A
; BAD-SOURCE: error: OM property assertion failed: B must refer to A
; BAD-FLAGS: error: ClockSpecJSONCustom fields 'isStatic' and 'isAsync' cannot both be true

; StaticWrapper classifies B as static and leaves A synchronous.
; STATIC:      {
; STATIC-NEXT:   "clocks": [
; STATIC-NEXT:     {
; STATIC-NEXT:       "name_pattern": "clk_a",
; STATIC-NEXT:       "define_period": "CLK_A_PERIOD",
; STATIC-NEXT:       "clock_relationships": []
; STATIC-NEXT:     }
; STATIC-NEXT:   ],
; STATIC-NEXT:   "clock_gates": [
; STATIC-NEXT:     {
; STATIC-NEXT:       "path_pattern": "\\.gate$",
; STATIC-NEXT:       "clock": "clk_a",
; STATIC-NEXT:       "enforce_numbering": false
; STATIC-NEXT:     },
; STATIC-NEXT:     {
; STATIC-NEXT:       "path_pattern": "\\.child\\.gate$",
; STATIC-NEXT:       "clock": "clk_a",
; STATIC-NEXT:       "enforce_numbering": false
; STATIC-NEXT:     }
; STATIC-NEXT:   ],
; STATIC-NEXT:   "static_ports": [
; STATIC-NEXT:     "clk_b",
; STATIC-NEXT:     "b"
; STATIC-NEXT:   ],
; STATIC-NEXT:   "asynchronous_ports": [],
; STATIC-NEXT:   "synchronous_ports": [
; STATIC-NEXT:     {
; STATIC-NEXT:       "name_pattern": "clk_a",
; STATIC-NEXT:       "port_patterns": [
; STATIC-NEXT:         "a"
; STATIC-NEXT:       ],
; STATIC-NEXT:       "comment": null
; STATIC-NEXT:     }
; STATIC-NEXT:   ]
; STATIC-NEXT: }
; STATIC-NOT: {{.}}

; AsyncWrapper marks both A and B async.
; ASYNC:      {
; ASYNC-NEXT:   "clocks": [],
; ASYNC-NEXT:   "clock_gates": [],
; ASYNC-NEXT:   "static_ports": [],
; ASYNC-NEXT:   "asynchronous_ports": [
; ASYNC-NEXT:     "clk_a",
; ASYNC-NEXT:     "a",
; ASYNC-NEXT:     "clk_b",
; ASYNC-NEXT:     "b"
; ASYNC-NEXT:   ],
; ASYNC-NEXT:   "synchronous_ports": []
; ASYNC-NEXT: }
; ASYNC-NOT: {{.}}

;--- wrapper.fir
FIRRTL version 7.0.0
circuit Wrapper:
  ; These declarations match the classes generated from design.fir.
  extclass ClockDomain:
    input name_in: String
    input source_in: Option<AnyRef>
    input clockGates_in: Registry<Path>
    input relationship_in: String
    input extra_in: Option<AnyRef>
    output name_out: String
    output source_out: Option<AnyRef>
    output clockGates_out: Registry<Path>
    output relationship_out: String
    output extra_out: Option<AnyRef>

  class ClockSpecJSONCustom:
    input isStatic_in: Bool
    input isAsync_in: Bool
    output isStatic: Bool
    output isAsync: Bool
    propassign isStatic, isStatic_in
    propassign isAsync, isAsync_in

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
    input alternate_source: Option<AnyRef>
    input extraA: Option<AnyRef>
    input extraB: Option<AnyRef>
    output A_out: Inst<ClockDomain_out>
    output B_out: Inst<ClockDomain_out>

    registry gatesA: Registry<Path>
    registry gatesB: Registry<Path>

    object a of ClockDomain
    propassign a.name_in, String("clk_a")
    propassign a.source_in, Option<AnyRef>()
    propassign a.clockGates_in, gatesA
    propassign a.relationship_in, String("synchronous")
    propassign a.extra_in, extraA

    object b of ClockDomain
    propassign b.name_in, String("clk_b")
    propassign b.source_in, Option<AnyRef>(option_get_or_else(alternate_source, a))
    propassign b.clockGates_in, gatesB
    propassign b.relationship_in, relationship
    propassign b.extra_in, extraB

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
    propassign config.alternate_source, Option<AnyRef>()
    object custom of ClockSpecJSONCustom
    propassign custom.isStatic_in, Bool(false)
    propassign custom.isAsync_in, Bool(false)
    propassign config.extraA, Option<AnyRef>(custom)
    propassign config.extraB, Option<AnyRef>()
    propassign A_out, config.A_out
    propassign B_out, config.B_out

  public module StaticWrapper:
    output A_out: Inst<ClockDomain_out>
    output B_out: Inst<ClockDomain_out>
    object config of ConfigureFoo
    propassign config.relationship, String("synchronous")
    propassign config.alternate_source, Option<AnyRef>()
    object custom of ClockSpecJSONCustom
    propassign custom.isStatic_in, Bool(true)
    propassign custom.isAsync_in, Bool(false)
    propassign config.extraA, Option<AnyRef>()
    propassign config.extraB, Option<AnyRef>(custom)
    propassign A_out, config.A_out
    propassign B_out, config.B_out

  public module AsyncWrapper:
    output A_out: Inst<ClockDomain_out>
    output B_out: Inst<ClockDomain_out>
    object config of ConfigureFoo
    propassign config.relationship, String("synchronous")
    propassign config.alternate_source, Option<AnyRef>()
    object custom of ClockSpecJSONCustom
    propassign custom.isStatic_in, Bool(false)
    propassign custom.isAsync_in, Bool(true)
    propassign config.extraA, Option<AnyRef>(custom)
    propassign config.extraB, Option<AnyRef>(custom)
    propassign A_out, config.A_out
    propassign B_out, config.B_out

  public module BadFlagsWrapper:
    output A_out: Inst<ClockDomain_out>
    output B_out: Inst<ClockDomain_out>
    object config of ConfigureFoo
    propassign config.relationship, String("synchronous")
    propassign config.alternate_source, Option<AnyRef>()
    object custom of ClockSpecJSONCustom
    propassign custom.isStatic_in, Bool(true)
    propassign custom.isAsync_in, Bool(true)
    propassign config.extraA, Option<AnyRef>(custom)
    propassign config.extraB, Option<AnyRef>()
    propassign A_out, config.A_out
    propassign B_out, config.B_out

  public module BadWrapper:
    output A_out: Inst<ClockDomain_out>
    output B_out: Inst<ClockDomain_out>
    object config of ConfigureFoo
    propassign config.relationship, String("rational")
    propassign config.alternate_source, Option<AnyRef>()
    propassign config.extraA, Option<AnyRef>()
    propassign config.extraB, Option<AnyRef>()
    propassign A_out, config.A_out
    propassign B_out, config.B_out

  ; Give B a source with the same fields as A but a different identity.
  public module BadSourceWrapper:
    output A_out: Inst<ClockDomain_out>
    output B_out: Inst<ClockDomain_out>
    registry gates: Registry<Path>
    object duplicate of ClockDomain
    propassign duplicate.name_in, String("clk_a")
    propassign duplicate.source_in, Option<AnyRef>()
    propassign duplicate.clockGates_in, gates
    propassign duplicate.relationship_in, String("synchronous")
    propassign duplicate.extra_in, Option<AnyRef>()
    object config of ConfigureFoo
    propassign config.relationship, String("synchronous")
    propassign config.alternate_source, Option<AnyRef>(duplicate)
    propassign config.extraA, Option<AnyRef>()
    propassign config.extraB, Option<AnyRef>()
    propassign A_out, config.A_out
    propassign B_out, config.B_out
