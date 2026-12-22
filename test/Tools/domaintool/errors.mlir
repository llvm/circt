// RUN: domaintool --format=clock-spec-json --verify-diagnostics --module Foo %s

// expected-error @below {{expected only a basepath argument; select a module with no property or domain inputs}}
om.class @Foo_Class(%basepath: !om.frozenbasepath, %a: !om.integer) {
  om.class.fields
}
