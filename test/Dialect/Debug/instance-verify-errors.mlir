// RUN: circt-opt %s --verify-diagnostics --split-input-file

// expected-error @+1 {{has an empty type name}}
dbg.module @EmptyTypeName typeName ""

// -----

func.func @UnknownModule() {
  // expected-error @+1 {{references unknown debug module @Missing}}
  dbg.instance "a" @Missing
  return
}
