// RUN: domaintool --help | FileCheck %s --check-prefix=HELP
// RUN: not domaintool --module Foo -o %t.output %t.no-input 2>&1 | FileCheck %s --check-prefix=MISSING
// RUN: not domaintool --format=unknown --module Foo -o %t.output %t.no-input 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// RUN: not domaintool --format=clock-spec-json --format=clock-spec-json --module Foo -o %t.output %t.no-input 2>&1 | FileCheck %s --check-prefix=REPEATED

// HELP: --format=<value>{{ *}}- Output format
// HELP-NEXT: =clock-spec-json{{ *}}-   Generate Clock Spec JSON
// MISSING: for the --format option: must be specified at least once!
// UNKNOWN: for the --format option: Cannot find option named 'unknown'!
// REPEATED: error: --format must be specified exactly once
