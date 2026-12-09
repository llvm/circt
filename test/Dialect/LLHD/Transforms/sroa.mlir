// RUN: circt-opt --sroa %s | FileCheck %s

// CHECK-LABEL: @struct
hw.module @struct(in %init : !hw.struct<a: i32, b: i32>, in %v1 : i32, in %v2 : i32, out out1 : !hw.struct<a: i32, b: i32>, out out2 : !hw.struct<a: i32, b: i32>) {

  //      CHECK: [[V0:%.+]] = hw.struct_extract %init["a"] : !hw.struct<a: i32, b: i32>
  // CHECK-NEXT: [[V1:%.+]] = llhd.sig{{ }}
  // CHECK-SAME: [[V0]]
  // CHECK-NEXT: [[V2:%.+]] = hw.struct_extract %init["b"] : !hw.struct<a: i32, b: i32>
  // CHECK-NEXT: [[V3:%.+]] = llhd.sig{{ }}
  // CHECK-SAME: [[V2]]
  %sig = llhd.sig %init : <!hw.struct<a: i32, b: i32>>

  // CHECK-NEXT: [[V4:%.+]] = llhd.prb [[V1]]
  // CHECK-NEXT: [[V5:%.+]] = llhd.prb [[V3]]
  // CHECK-NEXT: [[V6:%.+]] = hw.struct_create ([[V4]], [[V5]]) : !hw.struct<a: i32, b: i32>
  %prb = llhd.prb %sig : !hw.struct<a: i32, b: i32>

  %a = llhd.sig.struct_extract %sig["a"] : !llhd.ref<!hw.struct<a: i32, b: i32>>
  %b = llhd.sig.struct_extract %sig["b"] : !llhd.ref<!hw.struct<a: i32, b: i32>>

  // CHECK-NEXT: llhd.assign [[V1]], %v1
  // CHECK-NEXT: llhd.assign [[V3]], %v2
  llhd.assign %a, %v1 : i32
  llhd.assign %b, %v2 : i32

  // CHECK-NEXT: [[V7:%.+]] = llhd.sig %init : <!hw.struct<a: i32, b: i32>>
  %sig2 = llhd.sig %init : <!hw.struct<a: i32, b: i32>>

  // CHECK-NEXT: [[V11:%.+]] = llhd.prb [[V7]] : !hw.struct<a: i32, b: i32>
  %prb2 = llhd.prb %sig2 : !hw.struct<a: i32, b: i32>

  // CHECK-NEXT: llhd.assign [[V7]], %init
  llhd.assign %sig2, %init : !hw.struct<a: i32, b: i32>

  // CHECK-NEXT: hw.output [[V6]], [[V11]] : !hw.struct<a: i32, b: i32>, !hw.struct<a: i32, b: i32>
  hw.output %prb, %prb2 : !hw.struct<a: i32, b: i32>, !hw.struct<a: i32, b: i32>
}

// CHECK-LABEL: @array
hw.module @array(in %init : !hw.array<2xi32>, in %v1 : i32, in %v2 : i32, out out1 : !hw.array<2xi32>, out out2 : !hw.array<2xi32>) {
  %false = hw.constant false
  %true = hw.constant true

  //      CHECK: [[V0:%.+]] = hw.array_get %init[%false
  // CHECK-NEXT: [[V1:%.+]] = llhd.sig
  // CHECK-SAME: [[V0]]
  //      CHECK: [[V2:%.+]] = hw.array_get %init[%true
  // CHECK-NEXT: [[V3:%.+]] = llhd.sig
  // CHECK-SAME: [[V2]]
  %sig = llhd.sig %init : <!hw.array<2xi32>>

  // CHECK-NEXT: [[V4:%.+]] = llhd.prb [[V1]]
  // CHECK-NEXT: [[V5:%.+]] = llhd.prb [[V3]]
  // CHECK-NEXT: [[V6:%.+]] = hw.array_create [[V5]], [[V4]] : i32
  %prb = llhd.prb %sig : !hw.array<2xi32>

  %a = llhd.sig.array_get %sig[%false] : !llhd.ref<!hw.array<2xi32>>
  %b = llhd.sig.array_get %sig[%true] : !llhd.ref<!hw.array<2xi32>>

  // CHECK-NEXT: llhd.assign [[V1]], %v1
  // CHECK-NEXT: llhd.assign [[V3]], %v2
  llhd.assign %a, %v1 : i32
  llhd.assign %b, %v2 : i32

  // CHECK-NEXT: [[V7:%.+]] = llhd.sig %init : <!hw.array<2xi32>>
  %sig2 = llhd.sig %init : <!hw.array<2xi32>>

  // CHECK-NEXT: [[V11:%.+]] = llhd.prb [[V7]] : !hw.array<2xi32>
  %prb2 = llhd.prb %sig2 : !hw.array<2xi32>

  // CHECK-NEXT: llhd.assign [[V7]], %init
  llhd.assign %sig2, %init : !hw.array<2xi32>

  // CHECK-NEXT: hw.output [[V6]], [[V11]] : !hw.array<2xi32>, !hw.array<2xi32>
  hw.output %prb, %prb2 : !hw.array<2xi32>, !hw.array<2xi32>
}

// CHECK-LABEL: @arrayDynamicAccess
hw.module @arrayDynamicAccess(in %init : !hw.array<2xi32>, in %v1 : i32, in %idx : i1, out out : !hw.array<2xi32>) {
  %false = hw.constant false

  // No SROA performed when array access indices are not statically known
  //      CHECK: [[V0:%.+]] = llhd.sig %init
  // CHECK-NEXT: [[V1:%.+]] = llhd.prb [[V0]]
  // CHECK-NEXT: [[V2:%.+]] = llhd.sig.array_get [[V0]][%false
  // CHECK-NEXT: [[V3:%.+]] = llhd.sig.array_get [[V0]][%idx
  // CHECK-NEXT: llhd.assign [[V2]], %v1
  // CHECK-NEXT: llhd.assign [[V3]], %v1
  // CHECK-NEXT: hw.output [[V1]]
  %sig = llhd.sig %init : <!hw.array<2xi32>>
  %prb = llhd.prb %sig : !hw.array<2xi32>
  %a = llhd.sig.array_get %sig[%false] : !llhd.ref<!hw.array<2xi32>>
  %b = llhd.sig.array_get %sig[%idx] : !llhd.ref<!hw.array<2xi32>>
  llhd.assign %a, %v1 : i32
  llhd.assign %b, %v1 : i32

  hw.output %prb : !hw.array<2xi32>
}

// CHECK-LABEL: @nested
hw.module @nested(in %init : !hw.array<2x!hw.struct<a: i32, b: i32>>, out out : !hw.array<2x!hw.struct<a: i32, b: i32>>) {
  %false = hw.constant false
  %true = hw.constant true

  // CHECK: [[V0:%.+]] = hw.array_get %init[%false
  // CHECK: [[V1:%.+]] = hw.struct_extract [[V0]]["a"]
  // CHECK: [[V2:%.+]] = llhd.sig{{ }}
  // CHECK-SAME: [[V1]]
  // CHECK: [[V3:%.+]] = hw.struct_extract [[V0]]["b"]
  // CHECK: [[V4:%.+]] = llhd.sig{{ }}
  // CHECK-SAME: [[V3]]
  // CHECK: [[V5:%.+]] = hw.array_get %init[%true
  // CHECK: [[V6:%.+]] = hw.struct_extract [[V5]]["a"]
  // CHECK: [[V7:%.+]] = llhd.sig{{ }}
  // CHECK-SAME: [[V6]]
  // CHECK: [[V8:%.+]] = hw.struct_extract [[V5]]["b"]
  // CHECK: [[V9:%.+]] = llhd.sig{{ }}
  // CHECK-SAME: [[V8]]
  %sig = llhd.sig %init : <!hw.array<2x!hw.struct<a: i32, b: i32>>>

  // CHECK: [[V10:%.+]] = llhd.prb [[V2]]
  // CHECK: [[V11:%.+]] = llhd.prb [[V4]]
  // CHECK: [[V12:%.+]] = hw.struct_create ([[V10]], [[V11]]) : !hw.struct<a: i32, b: i32>
  // CHECK: [[V13:%.+]] = llhd.prb [[V7]]
  // CHECK: [[V14:%.+]] = llhd.prb [[V9]]
  // CHECK: [[V15:%.+]] = hw.struct_create ([[V13]], [[V14]]) : !hw.struct<a: i32, b: i32>
  // CHECK: [[V16:%.+]] = hw.array_create [[V15]], [[V12]] :
  %0 = llhd.prb %sig : !hw.array<2x!hw.struct<a: i32, b: i32>>

  // Force destructuring of the array elements.
  %x0 = llhd.sig.array_get %sig[%false] : !llhd.ref<!hw.array<2x!hw.struct<a: i32, b: i32>>>
  llhd.sig.struct_extract %x0["a"] : !llhd.ref<!hw.struct<a: i32, b: i32>>
  %x1 = llhd.sig.array_get %sig[%true] : !llhd.ref<!hw.array<2x!hw.struct<a: i32, b: i32>>>
  llhd.sig.struct_extract %x1["b"] : !llhd.ref<!hw.struct<a: i32, b: i32>>

  // CHECK: [[V17:%.+]] = hw.array_get %init[%false
  // CHECK: [[V18:%.+]] = hw.struct_extract [[V17]]["a"]
  // CHECK: llhd.assign [[V2]], [[V18]]
  // CHECK: [[V19:%.+]] = hw.struct_extract [[V17]]["b"]
  // CHECK: llhd.assign [[V4]], [[V19]]
  // CHECK: [[V20:%.+]] = hw.array_get %init[%true
  // CHECK: [[V21:%.+]] = hw.struct_extract [[V20]]["a"]
  // CHECK: llhd.assign [[V7]], [[V21]]
  // CHECK: [[V22:%.+]] = hw.struct_extract [[V20]]["b"]
  // CHECK: llhd.assign [[V9]], [[V22]]
  llhd.assign %sig, %init : !hw.array<2x!hw.struct<a: i32, b: i32>>

  // CHECK: hw.output [[V16]] : !hw.array<2xstruct<a: i32, b: i32>>
  hw.output %0 : !hw.array<2x!hw.struct<a: i32, b: i32>>
}

// CHECK-LABEL: hw.module @uninitialized
hw.module @uninitialized(out a: i32) {
  // CHECK: [[A:%.+]] = llhd.sig : <i32>
  %sig = llhd.sig : <!hw.struct<a: i32, b: i32>>
  %a = llhd.sig.struct_extract %sig["a"] : !llhd.ref<!hw.struct<a: i32, b: i32>>
  %value = llhd.prb %a : i32
  // CHECK: llhd.prb [[A]] : i32
  hw.output %value : i32
}

// CHECK-LABEL: hw.module @net_struct
hw.module @net_struct(in %v1 : i32, out out : !hw.struct<a: i32, b: i32>) {
  //      CHECK: [[NA:%.+]] = llhd.net {{.*}}wire : <i32>
  // CHECK-NEXT: [[NB:%.+]] = llhd.net {{.*}}wire : <i32>
  %net = llhd.net wire : <!hw.struct<a: i32, b: i32>>

  // CHECK-NEXT: [[PA:%.+]] = llhd.prb_net [[NA]] : i32
  // CHECK-NEXT: [[PB:%.+]] = llhd.prb_net [[NB]] : i32
  // CHECK-NEXT: [[RES:%.+]] = hw.struct_create ([[PA]], [[PB]]) : !hw.struct<a: i32, b: i32>
  %prb = llhd.prb_net %net : !hw.struct<a: i32, b: i32>

  %a = llhd.net.struct_extract %net["a"] : !llhd.net<!hw.struct<a: i32, b: i32>>
  // CHECK-NEXT: llhd.assign_net [[NA]], %v1 : i32
  llhd.assign_net %a, %v1 : i32

  // CHECK-NEXT: hw.output [[RES]] : !hw.struct<a: i32, b: i32>
  hw.output %prb : !hw.struct<a: i32, b: i32>
}

// CHECK-LABEL: hw.module @net_array
hw.module @net_array(in %v1 : i32, in %v2 : i32, out out : !hw.array<2xi32>) {
  %false = hw.constant false
  %true = hw.constant true

  //      CHECK: [[N0:%.+]] = llhd.net {{.*}}wire : <i32>
  // CHECK-NEXT: [[N1:%.+]] = llhd.net {{.*}}wire : <i32>
  %net = llhd.net wire : <!hw.array<2xi32>>

  // CHECK-NEXT: [[P0:%.+]] = llhd.prb_net [[N0]] : i32
  // CHECK-NEXT: [[P1:%.+]] = llhd.prb_net [[N1]] : i32
  // CHECK-NEXT: [[ARR:%.+]] = hw.array_create [[P1]], [[P0]] : i32
  %prb = llhd.prb_net %net : !hw.array<2xi32>

  %a = llhd.net.array_get %net[%false] : !llhd.net<!hw.array<2xi32>>
  %b = llhd.net.array_get %net[%true] : !llhd.net<!hw.array<2xi32>>

  // CHECK-NEXT: llhd.assign_net [[N0]], %v1 : i32
  // CHECK-NEXT: llhd.assign_net [[N1]], %v2 : i32
  llhd.assign_net %a, %v1 : i32
  llhd.assign_net %b, %v2 : i32

  // CHECK-NEXT: hw.output [[ARR]] : !hw.array<2xi32>
  hw.output %prb : !hw.array<2xi32>
}

// CHECK-LABEL: hw.module @net_nested
hw.module @net_nested(in %v : i32, out out : !hw.array<2x!hw.struct<a: i32, b: i32>>) {
  %false = hw.constant false
  %true = hw.constant true

  // CHECK: [[N0A:%.+]] = llhd.net {{.*}}wire : <i32>
  // CHECK: [[N0B:%.+]] = llhd.net {{.*}}wire : <i32>
  // CHECK: [[N1A:%.+]] = llhd.net {{.*}}wire : <i32>
  // CHECK: [[N1B:%.+]] = llhd.net {{.*}}wire : <i32>
  %net = llhd.net wire : <!hw.array<2x!hw.struct<a: i32, b: i32>>>

  // CHECK: [[P0A:%.+]] = llhd.prb_net [[N0A]] : i32
  // CHECK: [[P0B:%.+]] = llhd.prb_net [[N0B]] : i32
  // CHECK: [[S0:%.+]] = hw.struct_create ([[P0A]], [[P0B]]) : !hw.struct<a: i32, b: i32>
  // CHECK: [[P1A:%.+]] = llhd.prb_net [[N1A]] : i32
  // CHECK: [[P1B:%.+]] = llhd.prb_net [[N1B]] : i32
  // CHECK: [[S1:%.+]] = hw.struct_create ([[P1A]], [[P1B]]) : !hw.struct<a: i32, b: i32>
  // CHECK: [[ARR:%.+]] = hw.array_create [[S1]], [[S0]] : !hw.struct<a: i32, b: i32>
  %0 = llhd.prb_net %net : !hw.array<2x!hw.struct<a: i32, b: i32>>

  %x0 = llhd.net.array_get %net[%false] : !llhd.net<!hw.array<2x!hw.struct<a: i32, b: i32>>>
  %x0a = llhd.net.struct_extract %x0["a"] : !llhd.net<!hw.struct<a: i32, b: i32>>
  llhd.assign_net %x0a, %v : i32
  %x1 = llhd.net.array_get %net[%true] : !llhd.net<!hw.array<2x!hw.struct<a: i32, b: i32>>>
  llhd.net.struct_extract %x1["b"] : !llhd.net<!hw.struct<a: i32, b: i32>>

  // CHECK: llhd.assign_net [[N0A]], %v : i32
  // CHECK: hw.output [[ARR]] : !hw.array<2xstruct<a: i32, b: i32>>
  hw.output %0 : !hw.array<2x!hw.struct<a: i32, b: i32>>
}
