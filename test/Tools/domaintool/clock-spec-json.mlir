// RUN: domaintool --format=clock-spec-json --module Foo -o %t %s && FileCheck %s --check-prefixes=CHECK,DEFAULT < %t
// RUN: domaintool --format=clock-spec-json --module Rational %s | FileCheck %s --check-prefixes=CHECK,RATIONAL

om.class @ClockDomain(
  %basepath: !om.frozenbasepath,
  %name_in: !om.string,
  %source_in: !om.option<!om.any>,
  %relationship_in: !om.string,
  %extra_in: !om.option<!om.any>
)  -> (
  name_out: !om.string,
  source_out: !om.option<!om.any>,
  relationship_out: !om.string,
  clockGates_out: !om.registry<!om.frozenpath>,
  extra_out: !om.option<!om.any>
) {
  %gates = om.registry_create : !om.registry<!om.frozenpath>
  om.class.fields %name_in, %source_in, %relationship_in, %gates, %extra_in : !om.string, !om.option<!om.any>, !om.string, !om.registry<!om.frozenpath>, !om.option<!om.any>
}

om.class @ClockDomain_out(
  %basepath: !om.frozenbasepath,
  %domainInfo_in: !om.class.type<@ClockDomain>,
  %associations_in: !om.list<!om.frozenpath>
)  -> (
  domainInfo_out: !om.class.type<@ClockDomain>,
  associations_out: !om.list<!om.frozenpath>
) {
  om.class.fields %domainInfo_in, %associations_in : !om.class.type<@ClockDomain>, !om.list<!om.frozenpath>
}

om.class @Foo_Class(
  %basepath: !om.frozenbasepath
)  -> (
  A_out: !om.class.type<@ClockDomain_out>,
  effective_address: !om.integer,
  B_out: !om.class.type<@ClockDomain_out>
) {
  %nameA = om.constant "A" : !om.string
  %nameB = om.constant "B" : !om.string
  %synchronous = om.constant "synchronous" : !om.string
  %none = om.option_create : !om.option<!om.any>
  %A = om.object @ClockDomain(%basepath, %nameA, %none, %synchronous, %none) : (
    !om.frozenbasepath,
    !om.string,
    !om.option<!om.any>,
    !om.string,
    !om.option<!om.any>
  ) -> !om.class.type<@ClockDomain>
  %B = om.object @ClockDomain(%basepath, %nameB, %none, %synchronous, %none) : (
    !om.frozenbasepath,
    !om.string,
    !om.option<!om.any>,
    !om.string,
    !om.option<!om.any>
  ) -> !om.class.type<@ClockDomain>
  %base_address = om.unknown : !om.integer
  %0 = om.object @ClockDomain_out(%basepath, %A, %3) : (
    !om.frozenbasepath,
    !om.class.type<@ClockDomain>,
    !om.list<!om.frozenpath>
  ) -> !om.class.type<@ClockDomain_out>
  %1 = om.frozenpath_create reference %basepath "Foo>a"
  %2 = om.frozenpath_create reference %basepath "Foo>b"
  %3 = om.list_create %1, %2 : !om.frozenpath
  %4 = om.constant #om.integer<1 : si4> : !om.integer
  %5 = om.integer.add %base_address, %4 : !om.integer
  %6 = om.object @ClockDomain_out(%basepath, %B, %7) : (
    !om.frozenbasepath,
    !om.class.type<@ClockDomain>,
    !om.list<!om.frozenpath>
  ) -> !om.class.type<@ClockDomain_out>
  %7 = om.list_create %1, %2 : !om.frozenpath
  om.class.fields %0, %5, %6 : !om.class.type<@ClockDomain_out>, !om.integer, !om.class.type<@ClockDomain_out>
}

om.class @Rational_Class(
  %basepath: !om.frozenbasepath
)  -> (
  A_out: !om.class.type<@ClockDomain_out>,
  B_out: !om.class.type<@ClockDomain_out>
) {
  %nameA = om.constant "A" : !om.string
  %nameB = om.constant "B" : !om.string
  %synchronous = om.constant "synchronous" : !om.string
  %rational = om.constant "rational" : !om.string
  %none = om.option_create : !om.option<!om.any>
  %A = om.object @ClockDomain(%basepath, %nameA, %none, %synchronous, %none) : (
    !om.frozenbasepath,
    !om.string,
    !om.option<!om.any>,
    !om.string,
    !om.option<!om.any>
  ) -> !om.class.type<@ClockDomain>
  %ref = om.any_cast %A : (!om.class.type<@ClockDomain>) -> !om.any
  %source = om.option_create %ref : !om.option<!om.any>
  %B = om.object @ClockDomain(%basepath, %nameB, %source, %rational, %none) : (
    !om.frozenbasepath,
    !om.string,
    !om.option<!om.any>,
    !om.string,
    !om.option<!om.any>
  ) -> !om.class.type<@ClockDomain>
  %0 = om.object @ClockDomain_out(%basepath, %A, %3) : (
    !om.frozenbasepath,
    !om.class.type<@ClockDomain>,
    !om.list<!om.frozenpath>
  ) -> !om.class.type<@ClockDomain_out>
  %1 = om.frozenpath_create reference %basepath "Rational>a"
  %2 = om.frozenpath_create reference %basepath "Rational>b"
  %3 = om.list_create %1, %2 : !om.frozenpath
  %4 = om.object @ClockDomain_out(%basepath, %B, %3) : (
    !om.frozenbasepath,
    !om.class.type<@ClockDomain>,
    !om.list<!om.frozenpath>
  ) -> !om.class.type<@ClockDomain_out>
  om.class.fields %0, %4 : !om.class.type<@ClockDomain_out>, !om.class.type<@ClockDomain_out>
}

// CHECK:           {
// CHECK-NEXT:        "clocks": [
// CHECK-NEXT:          {
// CHECK-NEXT:            "name_pattern": "A",
// CHECK-NEXT:            "define_period": "A_PERIOD",
// CHECK-NEXT:            "clock_relationships": []
// CHECK-NEXT:          },
// CHECK-NEXT:          {
// CHECK-NEXT:            "name_pattern": "B",
// CHECK-NEXT:            "define_period": "B_PERIOD",
// DEFAULT-NEXT:          "clock_relationships": []
// RATIONAL-NEXT:         "clock_relationships": [
// RATIONAL-NEXT:           {
// RATIONAL-NEXT:             "name_pattern": "A",
// RATIONAL-NEXT:             "relationship": "sync"
// RATIONAL-NEXT:           }
// RATIONAL-NEXT:         ]
// CHECK-NEXT:          }
// CHECK-NEXT:        ],
// CHECK-NEXT:        "clock_gates": [],
// CHECK-NEXT:        "static_ports": [],
// CHECK-NEXT:        "asynchronous_ports": [],
// CHECK-NEXT:        "synchronous_ports": [
// CHECK-NEXT:          {
// CHECK-NEXT:            "name_pattern": "A",
// CHECK-NEXT:            "port_patterns": [
// CHECK-NEXT:              "a",
// CHECK-NEXT:              "b"
// CHECK-NEXT:            ],
// CHECK-NEXT:            "comment": null
// CHECK-NEXT:          },
// CHECK-NEXT:          {
// CHECK-NEXT:            "name_pattern": "B",
// CHECK-NEXT:            "port_patterns": [
// CHECK-NEXT:              "a",
// CHECK-NEXT:              "b"
// CHECK-NEXT:            ],
// CHECK-NEXT:            "comment": null
// CHECK-NEXT:          }
// CHECK-NEXT:        ]
// CHECK-NEXT:      }
