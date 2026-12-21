// RUN: circt-opt %s --arc-insert-runtime --verify-diagnostics

// expected-error @below {{has no eval function; run model function extraction first}}
arc.model @Foo io !hw.modty<> storageBytes 0 {
^bb0(%arg0: !arc.storage):
}
