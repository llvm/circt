// RUN: domaintool --format=clock-spec-json --split-input-file --module Foo %s -o %t > %t.stdout
// RUN: count 0 < %t.stdout
// RUN: FileCheck %s --match-full-lines < %t

// CHECK: }
// CHECK-NEXT: {

om.class @Foo_Class(%basepath: !om.frozenbasepath) { om.class.fields }

// -----

om.class @Foo_Class(%basepath: !om.frozenbasepath) { om.class.fields }
