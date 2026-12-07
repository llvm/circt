// RUN: circt-opt %s --verify-diagnostics --split-input-file

// expected-error @+1 {{has an empty type name}}
dbg.module @EmptyTypeName typeName ""

// -----

// expected-error @+1 {{ext key 'Chisel' is not a lowercase language name}}
dbg.module @ExtBadLanguage typeName "Alu" ext {Chisel = "{}"}

// -----

// expected-error @+1 {{ext value of 'chisel' must be a string}}
dbg.module @ExtNotString typeName "Alu" ext {chisel = 1 : i32}

// -----

func.func @UnknownModule() {
  // expected-error @+1 {{references unknown debug module @Missing}}
  dbg.instance "a" @Missing
  return
}
