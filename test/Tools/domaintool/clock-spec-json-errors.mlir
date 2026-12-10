// RUN: domaintool --split-input-file --verify-diagnostics --module Foo --domain ClockDomain,A,10 --assign 0 %s

// expected-error @below {{domain class 'ClockDomain' does not match the schema expected by the Clock Spec JSON handler: missing field 'source_out'}}
// expected-error @below {{domain class 'ClockDomain' does not match the schema expected by the Clock Spec JSON handler: missing field 'relationship_out'}}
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
  %basepath: !om.frozenbasepath,
  %A: !om.class.type<@ClockDomain>
)  -> (
  A_out: !om.class.type<@ClockDomain_out>
) {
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
om.class @ClockDomain(
  %basepath: !om.frozenbasepath,
  %name_in: !om.string,
  %period_in: !om.integer
)  -> (
  name_out: !om.string,
  source_out: !om.integer,
  relationship_out: !om.string
) {
  om.class.fields %name_in, %period_in, %name_in : !om.string, !om.integer, !om.string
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
  %basepath: !om.frozenbasepath,
  %A: !om.class.type<@ClockDomain>
)  -> (
  A_out: !om.class.type<@ClockDomain_out>
) {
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
  relationship_out: !om.string
) {
  %source = om.option_create : !om.option<!om.any>
  %relationship = om.constant "synchronous" : !om.string
  om.class.fields %name_in, %source, %relationship : !om.string, !om.option<!om.any>, !om.string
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
  %basepath: !om.frozenbasepath,
  %A: !om.class.type<@ClockDomain>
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
  relationship_out: !om.string
) {
  %source = om.option_create : !om.option<!om.any>
  %relationship = om.constant "synchronous" : !om.string
  om.class.fields %name_in, %source, %relationship : !om.string, !om.option<!om.any>, !om.string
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
  %basepath: !om.frozenbasepath,
  %A: !om.class.type<@ClockDomain>,
  %name: !om.string
)  -> (
  B_out: !om.class.type<@ClockDomain_out>
) {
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
  relationship_out: !om.string
) {
  %source = om.option_create : !om.option<!om.any>
  %relationship = om.constant "synchronous" : !om.string
  om.class.fields %name_in, %source, %relationship : !om.string, !om.option<!om.any>, !om.string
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
  %basepath: !om.frozenbasepath,
  %A: !om.class.type<@ClockDomain>
)  -> (
  A_out: !om.class.type<@ClockDomain_out>
) {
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

// Test that the source is a class and not something else, like an integer below.
om.class @ClockDomain(
  %basepath: !om.frozenbasepath,
  %name: !om.string,
  %period: !om.integer
) -> (
  name_out: !om.string,
  source_out: !om.option<!om.any>,
  relationship_out: !om.string
) {
  %ref = om.any_cast %period : (!om.integer) -> !om.any
  %source = om.option_create %ref : !om.option<!om.any>
  %relationship = om.constant "synchronous" : !om.string
  om.class.fields %name, %source, %relationship : !om.string, !om.option<!om.any>, !om.string
}

om.class @ClockDomain_out(
  %domain: !om.class.type<@ClockDomain>
) -> (
  domainInfo_out: !om.class.type<@ClockDomain>,
  associations_out: !om.list<!om.frozenpath>
) {
  %empty = om.list_create : !om.frozenpath
  // expected-error @below {{field 'source_out' must reference a known 'ClockDomain' object}}
  om.class.fields %domain, %empty : !om.class.type<@ClockDomain>, !om.list<!om.frozenpath>
}

om.class @Foo_Class(
  %basepath: !om.frozenbasepath,
  %A: !om.class.type<@ClockDomain>
) -> (
  A_out: !om.class.type<@ClockDomain_out>
) {
  %out = om.object @ClockDomain_out(%A) : (!om.class.type<@ClockDomain>) -> !om.class.type<@ClockDomain_out>
  om.class.fields %out : !om.class.type<@ClockDomain_out>
}

// -----

// Test that the `source_out` field is not unknown.
om.class @ClockDomain(
  %basepath: !om.frozenbasepath,
  %name: !om.string,
  %period: !om.integer
) -> (
  name_out: !om.string,
  source_out: !om.option<!om.any>,
  relationship_out: !om.string
) {
  %source = om.unknown : !om.option<!om.any>
  %relationship = om.constant "synchronous" : !om.string
  om.class.fields %name, %source, %relationship : !om.string, !om.option<!om.any>, !om.string
}

om.class @ClockDomain_out(
  %domain: !om.class.type<@ClockDomain>
) -> (
  domainInfo_out: !om.class.type<@ClockDomain>, associations_out: !om.list<!om.frozenpath>
) {
  %empty = om.list_create : !om.frozenpath
  // expected-error @below {{domain of class 'ClockDomain' has no known option value for field 'source_out'}}
  om.class.fields %domain, %empty : !om.class.type<@ClockDomain>, !om.list<!om.frozenpath>
}

om.class @Foo_Class(
  %basepath: !om.frozenbasepath,
  %A: !om.class.type<@ClockDomain>
) -> (
  A_out: !om.class.type<@ClockDomain_out>
) {
  %out = om.object @ClockDomain_out(%A) : (!om.class.type<@ClockDomain>) -> !om.class.type<@ClockDomain_out>
  om.class.fields %out : !om.class.type<@ClockDomain_out>
}

// -----

// There exists a deficiency in the Clock Spec JSON format.  This relies on
// string names of domains to check that output clock domains are the same.
// This is unlikely to be a problem for the user-provided input clock domains.
// However, this is possibly a source of bugs due to derived clock domains in
// designs which have derived names.  The Clock Spec JSON Handler checks for
// object identity and can know when a collision occurs.  Test that checking
// below.
om.class @ClockDomain(
  %basepath: !om.frozenbasepath,
  %name: !om.string,
  %period: !om.integer
) -> (
  name_out: !om.string,
  source_out: !om.option<!om.any>,
  relationship_out: !om.string
) {
  %source = om.option_create : !om.option<!om.any>
  %relationship = om.constant "synchronous" : !om.string
  om.class.fields %name, %source, %relationship : !om.string, !om.option<!om.any>, !om.string
}

om.class @ClockDomain_out(
  %domain: !om.class.type<@ClockDomain>
) -> (
  domainInfo_out: !om.class.type<@ClockDomain>, associations_out: !om.list<!om.frozenpath>
) {
  %empty = om.list_create : !om.frozenpath
  // expected-error @below {{multiple domains of class 'ClockDomain' are named 'A', but Clock Spec JSON requires unique names}}
  om.class.fields %domain, %empty : !om.class.type<@ClockDomain>, !om.list<!om.frozenpath>
}

// The assigned domain and a locally created domain have the same name.
om.class @Foo_Class(
  %basepath: !om.frozenbasepath,
  %A: !om.class.type<@ClockDomain>
) -> (
  A_out: !om.class.type<@ClockDomain_out>,
  duplicate_out: !om.class.type<@ClockDomain_out>
) {
  %name = om.constant "A" : !om.string
  %period = om.constant #om.integer<10 : si64> : !om.integer
  %duplicate = om.object @ClockDomain(%basepath, %name, %period) : (
    !om.frozenbasepath,
    !om.string,
    !om.integer
  ) -> !om.class.type<@ClockDomain>
  %a_out = om.object @ClockDomain_out(%A) : (!om.class.type<@ClockDomain>) -> !om.class.type<@ClockDomain_out>
  %duplicate_out = om.object @ClockDomain_out(%duplicate) : (!om.class.type<@ClockDomain>) -> !om.class.type<@ClockDomain_out>
  om.class.fields %a_out, %duplicate_out : !om.class.type<@ClockDomain_out>, !om.class.type<@ClockDomain_out>
}
