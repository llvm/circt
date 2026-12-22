// RUN: domaintool --format=clock-spec-json --split-input-file --verify-diagnostics --module Foo -o %t.output %s > %t.stdout && count 0 < %t.stdout && FileCheck %s < %t.output

// expected-error @below {{domain class 'ClockDomain' does not match the schema expected by the Clock Spec JSON handler: missing field 'source_out'}}
// expected-error @below {{domain class 'ClockDomain' does not match the schema expected by the Clock Spec JSON handler: missing field 'relationship_out'}}
// expected-error @below {{domain class 'ClockDomain' does not match the schema expected by the Clock Spec JSON handler: missing field 'clockGates_out'}}
// expected-error @below {{domain class 'ClockDomain' does not match the schema expected by the Clock Spec JSON handler: missing field 'extra_out'}}
om.class @ClockDomain(
  %basepath: !om.frozenbasepath,
  %name_in: !om.string,
  %period_in: !om.integer
)  -> (
  name_out: !om.string,
  period_out: !om.integer
) {
  om.class.fields %name_in, %period_in : !om.string, !om.integer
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
  A_out: !om.class.type<@ClockDomain_out>
) {
  %name = om.constant "A" : !om.string
  %period = om.constant #om.integer<10 : si64> : !om.integer
  %A = om.object @ClockDomain(%basepath, %name, %period) : (
    !om.frozenbasepath,
    !om.string,
    !om.integer
  ) -> !om.class.type<@ClockDomain>
  %0 = om.object @ClockDomain_out(%basepath, %A, %2) : (
    !om.frozenbasepath,
    !om.class.type<@ClockDomain>,
    !om.list<!om.frozenpath>
  ) -> !om.class.type<@ClockDomain_out>
  %1 = om.frozenpath_create reference %basepath "Foo>a"
  %2 = om.list_create %1 : !om.frozenpath
  om.class.fields %0 : !om.class.type<@ClockDomain_out>
}

// -----

// expected-error @below {{domain class 'ClockDomain' does not match the schema expected by the Clock Spec JSON handler: field 'source_out' has type '!om.integer', expected '!om.option<!om.any>'}}
// expected-error @below {{domain class 'ClockDomain' does not match the schema expected by the Clock Spec JSON handler: field 'clockGates_out' has type '!om.registry<!om.string>', expected '!om.registry<!om.frozenpath>'}}
om.class @ClockDomain(
  %basepath: !om.frozenbasepath,
  %name_in: !om.string,
  %period_in: !om.integer
)  -> (
  name_out: !om.string,
  source_out: !om.integer,
  relationship_out: !om.string,
  clockGates_out: !om.registry<!om.string>,
  extra_out: !om.option<!om.any>
) {
  %gates = om.registry_create : !om.registry<!om.string>
  %extra = om.option_create : !om.option<!om.any>
  om.class.fields %name_in, %period_in, %name_in, %gates, %extra : !om.string, !om.integer, !om.string, !om.registry<!om.string>, !om.option<!om.any>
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
  A_out: !om.class.type<@ClockDomain_out>
) {
  %name = om.constant "A" : !om.string
  %period = om.constant #om.integer<10 : si64> : !om.integer
  %A = om.object @ClockDomain(%basepath, %name, %period) : (
    !om.frozenbasepath,
    !om.string,
    !om.integer
  ) -> !om.class.type<@ClockDomain>
  %0 = om.object @ClockDomain_out(%basepath, %A, %2) : (
    !om.frozenbasepath,
    !om.class.type<@ClockDomain>,
    !om.list<!om.frozenpath>
  ) -> !om.class.type<@ClockDomain_out>
  %1 = om.frozenpath_create reference %basepath "Foo>a"
  %2 = om.list_create %1 : !om.frozenpath
  om.class.fields %0 : !om.class.type<@ClockDomain_out>
}

// -----

om.class @ClockDomain(
  %basepath: !om.frozenbasepath,
  %name_in: !om.string,
  %period_in: !om.integer
)  -> (
  name_out: !om.string,
  source_out: !om.option<!om.any>,
  relationship_out: !om.string,
  clockGates_out: !om.registry<!om.frozenpath>,
  extra_out: !om.option<!om.any>
) {
  %source = om.option_create : !om.option<!om.any>
  %relationship = om.constant "synchronous" : !om.string
  %gates = om.registry_create : !om.registry<!om.frozenpath>
  %extra = om.option_create : !om.option<!om.any>
  om.class.fields %name_in, %source, %relationship, %gates, %extra : !om.string, !om.option<!om.any>, !om.string, !om.registry<!om.frozenpath>, !om.option<!om.any>
}

om.class @ClockDomain_out(
  %basepath: !om.frozenbasepath,
  %domainInfo_in: !om.class.type<@ClockDomain>,
  %associations_in: !om.list<!om.frozenpath>
)  -> (
  domainInfo_out: !om.class.type<@ClockDomain>,
  associations_out: !om.list<!om.frozenpath>
) {
  // expected-error @below {{domain of class 'ClockDomain' is unknown}}
  om.class.fields %domainInfo_in, %associations_in : !om.class.type<@ClockDomain>, !om.list<!om.frozenpath>
}

// The output domain is unknown, such as with an anonymous domain.
om.class @Foo_Class(
  %basepath: !om.frozenbasepath
)  -> (
  B_out: !om.class.type<@ClockDomain_out>
) {
  %0 = om.unknown : !om.class.type<@ClockDomain>
  %1 = om.object @ClockDomain_out(%basepath, %0, %3) : (
    !om.frozenbasepath,
    !om.class.type<@ClockDomain>,
    !om.list<!om.frozenpath>
  ) -> !om.class.type<@ClockDomain_out>
  %2 = om.frozenpath_create reference %basepath "Foo>b"
  %3 = om.list_create %2 : !om.frozenpath
  om.class.fields %1 : !om.class.type<@ClockDomain_out>
}

// -----

om.class @ClockDomain(
  %basepath: !om.frozenbasepath,
  %name_in: !om.string,
  %period_in: !om.integer
)  -> (
  name_out: !om.string,
  source_out: !om.option<!om.any>,
  relationship_out: !om.string,
  clockGates_out: !om.registry<!om.frozenpath>,
  extra_out: !om.option<!om.any>
) {
  %source = om.option_create : !om.option<!om.any>
  %relationship = om.constant "synchronous" : !om.string
  %gates = om.registry_create : !om.registry<!om.frozenpath>
  %extra = om.option_create : !om.option<!om.any>
  om.class.fields %name_in, %source, %relationship, %gates, %extra : !om.string, !om.option<!om.any>, !om.string, !om.registry<!om.frozenpath>, !om.option<!om.any>
}

om.class @ClockDomain_out(
  %basepath: !om.frozenbasepath,
  %domainInfo_in: !om.class.type<@ClockDomain>,
  %associations_in: !om.list<!om.frozenpath>
)  -> (
  domainInfo_out: !om.class.type<@ClockDomain>,
  associations_out: !om.list<!om.frozenpath>
) {
  // expected-error @below {{domain of class 'ClockDomain' has no known string value for field 'name_out'}}
  om.class.fields %domainInfo_in, %associations_in : !om.class.type<@ClockDomain>, !om.list<!om.frozenpath>
}

// The output domain is created from an unknown input.
om.class @Foo_Class(
  %basepath: !om.frozenbasepath
)  -> (
  B_out: !om.class.type<@ClockDomain_out>
) {
  %name = om.unknown : !om.string
  %0 = om.constant #om.integer<10 : si64> : !om.integer
  %1 = om.object @ClockDomain(%basepath, %name, %0) : (
    !om.frozenbasepath,
    !om.string,
    !om.integer
  ) -> !om.class.type<@ClockDomain>
  %2 = om.object @ClockDomain_out(%basepath, %1, %4) : (
    !om.frozenbasepath,
    !om.class.type<@ClockDomain>,
    !om.list<!om.frozenpath>
  ) -> !om.class.type<@ClockDomain_out>
  %3 = om.frozenpath_create reference %basepath "Foo>b"
  %4 = om.list_create %3 : !om.frozenpath
  om.class.fields %2 : !om.class.type<@ClockDomain_out>
}

// -----

om.class @ClockDomain(
  %basepath: !om.frozenbasepath,
  %name_in: !om.string,
  %period_in: !om.integer
)  -> (
  name_out: !om.string,
  source_out: !om.option<!om.any>,
  relationship_out: !om.string,
  clockGates_out: !om.registry<!om.frozenpath>,
  extra_out: !om.option<!om.any>
) {
  %source = om.option_create : !om.option<!om.any>
  %relationship = om.constant "synchronous" : !om.string
  %gates = om.registry_create : !om.registry<!om.frozenpath>
  %extra = om.option_create : !om.option<!om.any>
  om.class.fields %name_in, %source, %relationship, %gates, %extra : !om.string, !om.option<!om.any>, !om.string, !om.registry<!om.frozenpath>, !om.option<!om.any>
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
  A_out: !om.class.type<@ClockDomain_out>
) {
  %name = om.constant "A" : !om.string
  %period = om.constant #om.integer<10 : si64> : !om.integer
  %A = om.object @ClockDomain(%basepath, %name, %period) : (
    !om.frozenbasepath,
    !om.string,
    !om.integer
  ) -> !om.class.type<@ClockDomain>
  %0 = om.object @ClockDomain_out(%basepath, %A, %2) : (
    !om.frozenbasepath,
    !om.class.type<@ClockDomain>,
    !om.list<!om.frozenpath>
  ) -> !om.class.type<@ClockDomain_out>
  // expected-error @below {{association is a path to a deleted or unknown target}}
  %1 = om.frozenpath_empty
  %2 = om.list_create %1 : !om.frozenpath
  om.class.fields %0 : !om.class.type<@ClockDomain_out>
}

// -----

// This is a successful test intermixed with these failing tests.  This is
// testing that any accumulation of state in the handler doesn't leak into later
// `--split-input-file` chunks.
//
// CHECK: "clocks": []
om.class @Foo_Class(%basepath: !om.frozenbasepath) { om.class.fields }

// -----

// A present source must reference a ClockDomain object.
om.class @ClockDomain(%basepath: !om.frozenbasepath) -> (
  name_out: !om.string,
  source_out: !om.option<!om.any>,
  relationship_out: !om.string,
  clockGates_out: !om.registry<!om.frozenpath>,
  extra_out: !om.option<!om.any>
) {
  %name = om.constant "A" : !om.string
  %integer = om.constant #om.integer<10 : si64> : !om.integer
  %ref = om.any_cast %integer : (!om.integer) -> !om.any
  %source = om.option_create %ref : !om.option<!om.any>
  %relationship = om.constant "synchronous" : !om.string
  %gates = om.registry_create : !om.registry<!om.frozenpath>
  %extra = om.option_create : !om.option<!om.any>
  om.class.fields %name, %source, %relationship, %gates, %extra : !om.string, !om.option<!om.any>, !om.string, !om.registry<!om.frozenpath>, !om.option<!om.any>
}

om.class @ClockDomain_out(%basepath: !om.frozenbasepath) -> (
  domainInfo_out: !om.class.type<@ClockDomain>,
  associations_out: !om.list<!om.frozenpath>
) {
  %domain = om.object @ClockDomain(%basepath) : (!om.frozenbasepath) -> !om.class.type<@ClockDomain>
  %empty = om.list_create : !om.frozenpath
  // expected-error @below {{field 'source_out' must reference a known 'ClockDomain' object}}
  om.class.fields %domain, %empty : !om.class.type<@ClockDomain>, !om.list<!om.frozenpath>
}

om.class @Foo_Class(%basepath: !om.frozenbasepath) -> (A_out: !om.class.type<@ClockDomain_out>) {
  %out = om.object @ClockDomain_out(%basepath) : (!om.frozenbasepath) -> !om.class.type<@ClockDomain_out>
  om.class.fields %out : !om.class.type<@ClockDomain_out>
}

// -----

// Unlike empty options, unknown source and extra options are errors.
om.class @ClockDomain(%basepath: !om.frozenbasepath) -> (
  name_out: !om.string,
  source_out: !om.option<!om.any>,
  relationship_out: !om.string,
  clockGates_out: !om.registry<!om.frozenpath>,
  extra_out: !om.option<!om.any>
) {
  %name = om.constant "A" : !om.string
  %unknown = om.unknown : !om.option<!om.any>
  %relationship = om.constant "synchronous" : !om.string
  %gates = om.registry_create : !om.registry<!om.frozenpath>
  om.class.fields %name, %unknown, %relationship, %gates, %unknown : !om.string, !om.option<!om.any>, !om.string, !om.registry<!om.frozenpath>, !om.option<!om.any>
}

om.class @ClockDomain_out(%basepath: !om.frozenbasepath) -> (
  domainInfo_out: !om.class.type<@ClockDomain>,
  associations_out: !om.list<!om.frozenpath>
) {
  %domain = om.object @ClockDomain(%basepath) : (!om.frozenbasepath) -> !om.class.type<@ClockDomain>
  %empty = om.list_create : !om.frozenpath
  // expected-error @below {{domain of class 'ClockDomain' has no known option value for field 'source_out'}}
  // expected-error @below {{domain of class 'ClockDomain' has no known option value for field 'extra_out'}}
  om.class.fields %domain, %empty : !om.class.type<@ClockDomain>, !om.list<!om.frozenpath>
}

om.class @Foo_Class(%basepath: !om.frozenbasepath) -> (A_out: !om.class.type<@ClockDomain_out>) {
  %out = om.object @ClockDomain_out(%basepath) : (!om.frozenbasepath) -> !om.class.type<@ClockDomain_out>
  om.class.fields %out : !om.class.type<@ClockDomain_out>
}

// -----

// A source that is not itself an output must still have a unique name.
om.class @ClockDomain(
  %basepath: !om.frozenbasepath,
  %name: !om.string,
  %source: !om.option<!om.any>
) -> (
  name_out: !om.string,
  source_out: !om.option<!om.any>,
  relationship_out: !om.string,
  clockGates_out: !om.registry<!om.frozenpath>,
  extra_out: !om.option<!om.any>
) {
  %relationship = om.constant "synchronous" : !om.string
  %gates = om.registry_create : !om.registry<!om.frozenpath>
  %extra = om.option_create : !om.option<!om.any>
  om.class.fields %name, %source, %relationship, %gates, %extra : !om.string, !om.option<!om.any>, !om.string, !om.registry<!om.frozenpath>, !om.option<!om.any>
}

om.class @ClockDomain_out(
  %domain: !om.class.type<@ClockDomain>
) -> (
  domainInfo_out: !om.class.type<@ClockDomain>,
  associations_out: !om.list<!om.frozenpath>
) {
  %empty = om.list_create : !om.frozenpath
  om.class.fields %domain, %empty : !om.class.type<@ClockDomain>, !om.list<!om.frozenpath>
}

om.class @Foo_Class(%basepath: !om.frozenbasepath) -> (
  A_out: !om.class.type<@ClockDomain_out>,
  B_out: !om.class.type<@ClockDomain_out>
) {
  %nameA = om.constant "A" : !om.string
  %nameB = om.constant "B" : !om.string
  %none = om.option_create : !om.option<!om.any>
  %A = om.object @ClockDomain(%basepath, %nameA, %none) : (!om.frozenbasepath, !om.string, !om.option<!om.any>) -> !om.class.type<@ClockDomain>
  // expected-error @below {{multiple domains of class 'ClockDomain' are named 'A', but Clock Spec JSON requires unique names}}
  %duplicate = om.object @ClockDomain(%basepath, %nameA, %none) : (!om.frozenbasepath, !om.string, !om.option<!om.any>) -> !om.class.type<@ClockDomain>
  %ref = om.any_cast %duplicate : (!om.class.type<@ClockDomain>) -> !om.any
  %source = om.option_create %ref : !om.option<!om.any>
  %B = om.object @ClockDomain(%basepath, %nameB, %source) : (!om.frozenbasepath, !om.string, !om.option<!om.any>) -> !om.class.type<@ClockDomain>
  %a_out = om.object @ClockDomain_out(%A) : (!om.class.type<@ClockDomain>) -> !om.class.type<@ClockDomain_out>
  %b_out = om.object @ClockDomain_out(%B) : (!om.class.type<@ClockDomain>) -> !om.class.type<@ClockDomain_out>
  om.class.fields %a_out, %b_out : !om.class.type<@ClockDomain_out>, !om.class.type<@ClockDomain_out>
}

// -----

om.class @ClockDomain(%basepath: !om.frozenbasepath) -> (
  name_out: !om.string,
  source_out: !om.option<!om.any>,
  relationship_out: !om.string,
  clockGates_out: !om.registry<!om.frozenpath>,
  extra_out: !om.option<!om.any>
) {
  %name = om.constant "A" : !om.string
  %source = om.option_create : !om.option<!om.any>
  %relationship = om.constant "synchronous" : !om.string
  // expected-error @below {{expected clock gate path to target an instance}}
  %port = om.frozenpath_create reference %basepath "Foo>a"
  %gates = om.registry_create %port : !om.registry<!om.frozenpath>
  %extra = om.option_create : !om.option<!om.any>
  om.class.fields %name, %source, %relationship, %gates, %extra : !om.string, !om.option<!om.any>, !om.string, !om.registry<!om.frozenpath>, !om.option<!om.any>
}

om.class @ClockDomain_out(%basepath: !om.frozenbasepath) -> (
  domainInfo_out: !om.class.type<@ClockDomain>,
  associations_out: !om.list<!om.frozenpath>
) {
  %domain = om.object @ClockDomain(%basepath) : (!om.frozenbasepath) -> !om.class.type<@ClockDomain>
  %empty = om.list_create : !om.frozenpath
  om.class.fields %domain, %empty : !om.class.type<@ClockDomain>, !om.list<!om.frozenpath>
}

om.class @Foo_Class(%basepath: !om.frozenbasepath) -> (A_out: !om.class.type<@ClockDomain_out>) {
  %out = om.object @ClockDomain_out(%basepath) : (!om.frozenbasepath) -> !om.class.type<@ClockDomain_out>
  om.class.fields %out : !om.class.type<@ClockDomain_out>
}

// -----

// Matching field names and types do not substitute for the handler's class.
om.class @WrongCustom() -> (isStatic: i1, isAsync: i1) {
  %false = om.constant false
  om.class.fields %false, %false : i1, i1
}

om.class @ClockDomain() -> (
  name_out: !om.string,
  source_out: !om.option<!om.any>,
  relationship_out: !om.string,
  clockGates_out: !om.registry<!om.frozenpath>,
  extra_out: !om.option<!om.any>
) {
  %name = om.constant "A" : !om.string
  %source = om.option_create : !om.option<!om.any>
  %relationship = om.constant "synchronous" : !om.string
  %gates = om.registry_create : !om.registry<!om.frozenpath>
  %payload = om.object @WrongCustom() : () -> !om.class.type<@WrongCustom>
  %ref = om.any_cast %payload : (!om.class.type<@WrongCustom>) -> !om.any
  %extra = om.option_create %ref : !om.option<!om.any>
  om.class.fields %name, %source, %relationship, %gates, %extra : !om.string, !om.option<!om.any>, !om.string, !om.registry<!om.frozenpath>, !om.option<!om.any>
}

om.class @ClockDomain_out() -> (
  domainInfo_out: !om.class.type<@ClockDomain>,
  associations_out: !om.list<!om.frozenpath>
) {
  %domain = om.object @ClockDomain() : () -> !om.class.type<@ClockDomain>
  %empty = om.list_create : !om.frozenpath
  // expected-error @below {{field 'extra_out' must reference a known 'ClockSpecJSONCustom' object}}
  om.class.fields %domain, %empty : !om.class.type<@ClockDomain>, !om.list<!om.frozenpath>
}

om.class @Foo_Class(%basepath: !om.frozenbasepath) -> (A_out: !om.class.type<@ClockDomain_out>) {
  %out = om.object @ClockDomain_out() : () -> !om.class.type<@ClockDomain_out>
  om.class.fields %out : !om.class.type<@ClockDomain_out>
}

// -----

// A present custom payload must expose known Boolean values.
om.class @ClockSpecJSONCustom() -> (isStatic: i1, isAsync: i1) {
  %unknown = om.unknown : i1
  %false = om.constant 0 : i1
  om.class.fields %unknown, %false : i1, i1
}

om.class @ClockDomain() -> (
  name_out: !om.string,
  source_out: !om.option<!om.any>,
  relationship_out: !om.string,
  clockGates_out: !om.registry<!om.frozenpath>,
  extra_out: !om.option<!om.any>
) {
  %name = om.constant "A" : !om.string
  %source = om.option_create : !om.option<!om.any>
  %relationship = om.constant "synchronous" : !om.string
  %gates = om.registry_create : !om.registry<!om.frozenpath>
  // expected-error @below {{ClockSpecJSONCustom field 'isStatic' has no known Boolean value}}
  %payload = om.object @ClockSpecJSONCustom() : () -> !om.class.type<@ClockSpecJSONCustom>
  %ref = om.any_cast %payload : (!om.class.type<@ClockSpecJSONCustom>) -> !om.any
  %extra = om.option_create %ref : !om.option<!om.any>
  om.class.fields %name, %source, %relationship, %gates, %extra : !om.string, !om.option<!om.any>, !om.string, !om.registry<!om.frozenpath>, !om.option<!om.any>
}

om.class @ClockDomain_out() -> (
  domainInfo_out: !om.class.type<@ClockDomain>,
  associations_out: !om.list<!om.frozenpath>
) {
  %domain = om.object @ClockDomain() : () -> !om.class.type<@ClockDomain>
  %empty = om.list_create : !om.frozenpath
  om.class.fields %domain, %empty : !om.class.type<@ClockDomain>, !om.list<!om.frozenpath>
}

om.class @Foo_Class(%basepath: !om.frozenbasepath) -> (A_out: !om.class.type<@ClockDomain_out>) {
  %out = om.object @ClockDomain_out() : () -> !om.class.type<@ClockDomain_out>
  om.class.fields %out : !om.class.type<@ClockDomain_out>
}

// -----

// The fields must be declared as Boolean even if they evaluate to one.
om.class @ClockSpecJSONCustom() -> (isStatic: !om.any, isAsync: i1) {
  %false = om.constant false
  %erased = om.any_cast %false : (i1) -> !om.any
  om.class.fields %erased, %false : !om.any, i1
}

om.class @ClockDomain() -> (
  name_out: !om.string,
  source_out: !om.option<!om.any>,
  relationship_out: !om.string,
  clockGates_out: !om.registry<!om.frozenpath>,
  extra_out: !om.option<!om.any>
) {
  %name = om.constant "A" : !om.string
  %source = om.option_create : !om.option<!om.any>
  %relationship = om.constant "synchronous" : !om.string
  %gates = om.registry_create : !om.registry<!om.frozenpath>
  // expected-error @below {{ClockSpecJSONCustom field 'isStatic' must have type i1}}
  %payload = om.object @ClockSpecJSONCustom() : () -> !om.class.type<@ClockSpecJSONCustom>
  %ref = om.any_cast %payload : (!om.class.type<@ClockSpecJSONCustom>) -> !om.any
  %extra = om.option_create %ref : !om.option<!om.any>
  om.class.fields %name, %source, %relationship, %gates, %extra : !om.string, !om.option<!om.any>, !om.string, !om.registry<!om.frozenpath>, !om.option<!om.any>
}

om.class @ClockDomain_out() -> (
  domainInfo_out: !om.class.type<@ClockDomain>,
  associations_out: !om.list<!om.frozenpath>
) {
  %domain = om.object @ClockDomain() : () -> !om.class.type<@ClockDomain>
  %empty = om.list_create : !om.frozenpath
  om.class.fields %domain, %empty : !om.class.type<@ClockDomain>, !om.list<!om.frozenpath>
}

om.class @Foo_Class(%basepath: !om.frozenbasepath) -> (A_out: !om.class.type<@ClockDomain_out>) {
  %out = om.object @ClockDomain_out() : () -> !om.class.type<@ClockDomain_out>
  om.class.fields %out : !om.class.type<@ClockDomain_out>
}
