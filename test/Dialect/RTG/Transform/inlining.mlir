// RUN: circt-opt --inline %s | FileCheck %s

func.func private @use_rtg_ops(%tuple: !rtg.tuple<index, i1>,
                               %array: !rtg.array<index>,
                               %cell: !rtg.mut<index>,
                               %index: index,
                               %value: index) -> index {
  %field = rtg.tuple_extract %tuple at 0 : !rtg.tuple<index, i1>
  %element = rtg.array_extract %array[%index] : !rtg.array<index>
  rtg.mut_write %cell, %value : !rtg.mut<index>
  %mutable = rtg.mut_read %cell : !rtg.mut<index>
  %sum = arith.addi %field, %element : index
  %result = arith.addi %sum, %mutable : index
  return %result : index
}

// CHECK-LABEL: func.func @caller
// CHECK-NEXT:   [[FIELD:%.+]] = rtg.tuple_extract {{.*}} at 0 : !rtg.tuple<index, i1>
// CHECK-NEXT:   [[ELEMENT:%.+]] = rtg.array_extract {{.*}} : !rtg.array<index>
// CHECK-NEXT:   rtg.mut_write {{.*}} : !rtg.mut<index>
// CHECK-NEXT:   [[MUTABLE:%.+]] = rtg.mut_read {{.*}} : !rtg.mut<index>
// CHECK-NEXT:   [[SUM:%.+]] = arith.addi [[FIELD]], [[ELEMENT]] : index
// CHECK-NEXT:   [[RESULT:%.+]] = arith.addi [[SUM]], [[MUTABLE]] : index
// CHECK-NEXT:   return [[RESULT]] : index
// CHECK-NEXT: }
func.func @caller(%tuple: !rtg.tuple<index, i1>,
                  %array: !rtg.array<index>, %cell: !rtg.mut<index>,
                  %index: index, %value: index) -> index {
  %result = func.call @use_rtg_ops(%tuple, %array, %cell, %index, %value)
      : (!rtg.tuple<index, i1>, !rtg.array<index>, !rtg.mut<index>, index,
         index) -> index
  return %result : index
}
