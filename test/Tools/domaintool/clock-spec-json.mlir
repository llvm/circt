// RUN: domaintool --module Foo %s | FileCheck %s --check-prefixes=CHECK,DEFAULT
// RUN: domaintool --module Foo --sifive-clock-domain-async=A %s | FileCheck %s --check-prefixes=CHECK,ASYNC
// RUN: domaintool --module Foo --sifive-clock-domain-static=A %s | FileCheck %s --check-prefixes=CHECK,STATIC
// RUN: domaintool --module Rational %s | FileCheck %s --check-prefixes=CHECK,RATIONAL

om.class @ClockDomain(
  %basepath: !om.frozenbasepath,
  %name_in: !om.string,
  %source_in: !om.option<!om.any>,
  %relationship_in: !om.string
)  -> (
  name_out: !om.string,
  source_out: !om.option<!om.any>,
  relationship_out: !om.string,
  clockGates_out: !om.registry<!om.frozenpath>
) {
  %gates = om.registry_create : !om.registry<!om.frozenpath>
  om.class.fields %name_in, %source_in, %relationship_in, %gates : !om.string, !om.option<!om.any>, !om.string, !om.registry<!om.frozenpath>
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
  %A = om.object @ClockDomain(%basepath, %nameA, %none, %synchronous) : (
    !om.frozenbasepath,
    !om.string,
    !om.option<!om.any>,
    !om.string
  ) -> !om.class.type<@ClockDomain>
  %B = om.object @ClockDomain(%basepath, %nameB, %none, %synchronous) : (
    !om.frozenbasepath,
    !om.string,
    !om.option<!om.any>,
    !om.string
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
  %A = om.object @ClockDomain(%basepath, %nameA, %none, %synchronous) : (
    !om.frozenbasepath,
    !om.string,
    !om.option<!om.any>,
    !om.string
  ) -> !om.class.type<@ClockDomain>
  %ref = om.any_cast %A : (!om.class.type<@ClockDomain>) -> !om.any
  %source = om.option_create %ref : !om.option<!om.any>
  %B = om.object @ClockDomain(%basepath, %nameB, %source, %rational) : (
    !om.frozenbasepath,
    !om.string,
    !om.option<!om.any>,
    !om.string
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

// CHECK:        {
//
// DEFAULT-NEXT:   "clocks": [
// DEFAULT-NEXT:     {
// DEFAULT-NEXT:       "name_pattern": "A",
// DEFAULT-NEXT:       "define_period": "A_PERIOD",
// DEFAULT-NEXT:       "clock_relationships": []
// DEFAULT-NEXT:     },
// DEFAULT-NEXT:     {
// DEFAULT-NEXT:       "name_pattern": "B",
// DEFAULT-NEXT:       "define_period": "B_PERIOD",
// DEFAULT-NEXT:       "clock_relationships": []
// DEFAULT-NEXT:     }
// DEFAULT-NEXT:   ],
// ASYNC-NEXT:     "clocks": [
// ASYNC-NEXT:       {
// ASYNC-NEXT:         "name_pattern": "B",
// ASYNC-NEXT:         "define_period": "B_PERIOD",
// ASYNC-NEXT:         "clock_relationships": []
// ASYNC-NEXT:       }
// ASYNC-NEXT:     ],
// STATIC-NEXT:    "clocks": [
// STATIC-NEXT:      {
// STATIC-NEXT:        "name_pattern": "B",
// STATIC-NEXT:        "define_period": "B_PERIOD",
// STATIC-NEXT:        "clock_relationships": []
// STATIC-NEXT:      }
// STATIC-NEXT:    ],
// RATIONAL-NEXT:  "clocks": [
// RATIONAL-NEXT:    {
// RATIONAL-NEXT:      "name_pattern": "A",
// RATIONAL-NEXT:      "define_period": "A_PERIOD",
// RATIONAL-NEXT:      "clock_relationships": []
// RATIONAL-NEXT:    },
// RATIONAL-NEXT:    {
// RATIONAL-NEXT:      "name_pattern": "B",
// RATIONAL-NEXT:      "define_period": "B_PERIOD",
// RATIONAL-NEXT:      "clock_relationships": [
// RATIONAL-NEXT:        {
// RATIONAL-NEXT:          "name_pattern": "A",
// RATIONAL-NEXT:          "relationship": "sync"
// RATIONAL-NEXT:        }
// RATIONAL-NEXT:      ]
// RATIONAL-NEXT:    }
// RATIONAL-NEXT:  ],
//
// DEFAULT-NEXT:   "clock_gates": [],
// ASYNC-NEXT:     "clock_gates": [],
// STATIC-NEXT:    "clock_gates": [],
// RATIONAL-NEXT:  "clock_gates": [],
//
// DEFAULT-NEXT:   "static_ports": [],
// ASYNC-NEXT:     "static_ports": [],
// STATIC-NEXT:    "static_ports": [
// STATIC-NEXT:      "a",
// STATIC-NEXT:      "b"
// STATIC-NEXT:    ],
// RATIONAL-NEXT:  "static_ports": [],
//
// DEFAULT-NEXT:   "asynchronous_ports": [],
// ASYNC-NEXT:     "asynchronous_ports": [
// ASYNC-NEXT:       "a",
// ASYNC-NEXT:       "b"
// ASYNC-NEXT:     ],
// STATIC-NEXT:    "asynchronous_ports": [],
// RATIONAL-NEXT:  "asynchronous_ports": [],
//
// DEFAULT-NEXT:   "synchronous_ports": [
// DEFAULT-NEXT:     {
// DEFAULT-NEXT:       "name_pattern": "A",
// DEFAULT-NEXT:       "port_patterns": [
// DEFAULT-NEXT:         "a",
// DEFAULT-NEXT:         "b"
// DEFAULT-NEXT:       ],
// DEFAULT-NEXT:       "comment": null
// DEFAULT-NEXT:     },
// DEFAULT-NEXT:     {
// DEFAULT-NEXT:       "name_pattern": "B",
// DEFAULT-NEXT:       "port_patterns": [
// DEFAULT-NEXT:         "a",
// DEFAULT-NEXT:         "b"
// DEFAULT-NEXT:       ],
// DEFAULT-NEXT:       "comment": null
// DEFAULT-NEXT:     }
// DEFAULT-NEXT:   ]
// ASYNC-NEXT:     "synchronous_ports": [
// ASYNC-NEXT:       {
// ASYNC-NEXT:         "name_pattern": "B",
// ASYNC-NEXT:         "port_patterns": [
// ASYNC-NEXT:           "a",
// ASYNC-NEXT:           "b"
// ASYNC-NEXT:         ],
// ASYNC-NEXT:         "comment": null
// ASYNC-NEXT:       }
// ASYNC-NEXT:     ]
// STATIC-NEXT:    "synchronous_ports": [
// STATIC-NEXT:      {
// STATIC-NEXT:        "name_pattern": "B",
// STATIC-NEXT:        "port_patterns": [
// STATIC-NEXT:          "a",
// STATIC-NEXT:          "b"
// STATIC-NEXT:        ],
// STATIC-NEXT:        "comment": null
// STATIC-NEXT:      }
// STATIC-NEXT:    ]
// RATIONAL-NEXT:  "synchronous_ports": [
// RATIONAL-NEXT:    {
// RATIONAL-NEXT:      "name_pattern": "A",
// RATIONAL-NEXT:      "port_patterns": [
// RATIONAL-NEXT:        "a",
// RATIONAL-NEXT:        "b"
// RATIONAL-NEXT:      ],
// RATIONAL-NEXT:      "comment": null
// RATIONAL-NEXT:    },
// RATIONAL-NEXT:    {
// RATIONAL-NEXT:      "name_pattern": "B",
// RATIONAL-NEXT:      "port_patterns": [
// RATIONAL-NEXT:        "a",
// RATIONAL-NEXT:        "b"
// RATIONAL-NEXT:      ],
// RATIONAL-NEXT:      "comment": null
// RATIONAL-NEXT:    }
// RATIONAL-NEXT:  ]
//
// CHECK-NEXT:   }
