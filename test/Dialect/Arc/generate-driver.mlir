// RUN: circt-opt %s --arc-generate-driver | FileCheck %s

// CHECK-LABEL: func.func @Foo_main() -> i64 {
// CHECK-NEXT:    [[STATUS:%.+]] = arc.sim.instantiate @Foo as [[INST:%.+]] {
// CHECK-NEXT:      arc.sim.run [[INST]] : !arc.sim.instance<@Foo>
// CHECK-NEXT:    }
// CHECK-NEXT:    return [[STATUS]] : i64
// CHECK-NEXT:  }
arc.model @Foo io !hw.modty<> {
^bb0(%arg0: !arc.storage):
}
