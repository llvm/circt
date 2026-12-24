// RUN: circt-opt %s --verify-diagnostics --split-input-file

// expected-error @+1 {{requires a non-empty string 'name' in the metadata}}
dbg.module @MissingName {}

// -----

// expected-error @+1 {{requires a non-empty string 'name' in the metadata}}
dbg.module @EmptyName {name = ""}

// -----

// expected-error @+1 {{requires a non-empty string 'name' in the metadata}}
dbg.module @WrongType {name = 1 : i32}

// -----

hw.module @Top() {
  // expected-error @+1 {{expected @Missing to reference a dbg.module}}
  %s = dbg.instance "u", @Missing
}

// -----

hw.module @Leaf() {}
hw.module @Top() {
  // expected-error @+1 {{expected @Leaf to reference a dbg.module}}
  %s = dbg.instance "u", @Leaf
}
