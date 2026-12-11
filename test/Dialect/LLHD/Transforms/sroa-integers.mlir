// RUN: circt-opt --sroa %s | FileCheck %s

// CHECK-LABEL: @integers
hw.module @integers(in %in : i4, in %v2 : i2, out out : i4) {

  // CHECK-NOT: llhd.sig{{.*}} : i4
  // CHECK: %[[SIG0:.*]] = llhd.sig {{.*}} : <i1>
  // CHECK: %[[SIG1:.*]] = llhd.sig {{.*}} : <i2>
  // CHECK: %[[SIG3:.*]] = llhd.sig {{.*}} : <i1>
  %sig = llhd.sig name "test_sig" %in : <i4>

  // CHECK-NOT: llhd.prb %{{.*}} : i4
  // CHECK: %[[PRB0:.*]] = llhd.prb %[[SIG0]]
  // CHECK: %[[PRB1:.*]] = llhd.prb %[[SIG1]]
  // CHECK: %[[PRB3:.*]] = llhd.prb %[[SIG3]]
  // CHECK: %[[CONCAT:.*]] = comb.concat %[[PRB3]], %[[PRB1]], %[[PRB0]]
  %prb = llhd.prb %sig : i4

  // CHECK: %[[EXT0:.*]] = comb.extract %in from 0
  // CHECK: llhd.assign %[[SIG0]], %[[EXT0]]
  // CHECK: %[[EXT1:.*]] = comb.extract %in from 1
  // CHECK: llhd.assign %[[SIG1]], %[[EXT1]]
  // CHECK: %[[EXT3:.*]] = comb.extract %in from 3
  // CHECK: llhd.assign %[[SIG3]], %[[EXT3]]
  llhd.assign %sig, %in : i4

  // Slice extract (middle 2 bits: 1 and 2)
  // CHECK-NOT: llhd.sig.extract
  %c1 = hw.constant 1 : i2
  %slice = llhd.sig.extract %sig from %c1 : !llhd.ref<i4> -> !llhd.ref<i2>

  // Writing to slice
  // CHECK: %[[V2_0:.*]] = comb.extract %v2 from 0
  // CHECK: llhd.assign %[[SIG1]], %[[V2_0]]
  llhd.assign %slice, %v2 : i2

  // Reading from slice
  // CHECK: %[[SLICE_PRB0:.*]] = llhd.prb %[[SIG1]]
  %slice_prb = llhd.prb %slice : i2

  hw.output %prb : i4
}

// Checks that SROA does not destructure a simple multi-bit signal.
// CHECK-LABEL: @simple_add
// CHECK-NOT: i1
hw.module @simple_add(in %in : i4, out out : i4) {
  %sig = llhd.sig name "test_sig" %in : <i4>

  %prb = llhd.prb %sig : i4

  %add = comb.add %prb, %prb : i4

  hw.output %add : i4
}

// CHECK-LABEL: @net_integers
hw.module @net_integers(in %in : i4, in %v2 : i2, out out : i4, out slice_out : i2) {

  // CHECK-NOT: llhd.net{{.*}} : <i4>
  // CHECK: %[[NET0:.*]] = llhd.net {{.*}}wire : <i1>
  // CHECK: %[[NET1:.*]] = llhd.net {{.*}}wire : <i2>
  // CHECK: %[[NET3:.*]] = llhd.net {{.*}}wire : <i1>
  %net = llhd.net name "test_net" wire : <i4>

  // CHECK-NOT: llhd.prb_net %{{.*}} : i4
  // CHECK: %[[PRB0:.*]] = llhd.prb_net %[[NET0]] : i1
  // CHECK: %[[PRB1:.*]] = llhd.prb_net %[[NET1]] : i2
  // CHECK: %[[PRB3:.*]] = llhd.prb_net %[[NET3]] : i1
  // CHECK: %[[CONCAT:.*]] = comb.concat %[[PRB3]], %[[PRB1]], %[[PRB0]] : i1, i2, i1
  %prb = llhd.prb_net %net : i4

  // CHECK: %[[EXT0:.*]] = comb.extract %in from 0 : (i4) -> i1
  // CHECK: llhd.assign_net %[[NET0]], %[[EXT0]] : i1
  // CHECK: %[[EXT1:.*]] = comb.extract %in from 1 : (i4) -> i2
  // CHECK: llhd.assign_net %[[NET1]], %[[EXT1]] : i2
  // CHECK: %[[EXT3:.*]] = comb.extract %in from 3 : (i4) -> i1
  // CHECK: llhd.assign_net %[[NET3]], %[[EXT3]] : i1
  llhd.assign_net %net, %in : i4

  // CHECK-NOT: llhd.net.extract
  %c1 = hw.constant 1 : i2
  %slice = llhd.net.extract %net from %c1 : !llhd.net<i4> -> !llhd.net<i2>

  // CHECK: %[[V2_0:.*]] = comb.extract %v2 from 0 : (i2) -> i2
  // CHECK: llhd.assign_net %[[NET1]], %[[V2_0]] : i2
  llhd.assign_net %slice, %v2 : i2

  // CHECK: %[[SLICE_PRB:.*]] = llhd.prb_net %[[NET1]] : i2
  %slice_prb = llhd.prb_net %slice : i2

  hw.output %prb, %slice_prb : i4, i2
}

// CHECK-LABEL: @net_partial_drive
hw.module @net_partial_drive(in %a : i3, out y : i4) {
  %c0_i2 = hw.constant 0 : i2
  // CHECK-NOT: llhd.net{{.*}} : <i4>
  // CHECK: %[[LO:.*]] = llhd.net {{.*}}wire : <i3>
  // CHECK: %[[HI:.*]] = llhd.net {{.*}}wire : <i1>
  %y = llhd.net wire : <i4>
  // CHECK-NOT: llhd.net.extract
  // CHECK: %[[A_EXT:.*]] = comb.extract %a from 0 : (i3) -> i3
  // CHECK: llhd.assign_net %[[LO]], %[[A_EXT]] : i3
  %0 = llhd.net.extract %y from %c0_i2 : <i4> -> <i3>
  llhd.assign_net %0, %a : i3
  // CHECK: %[[PRB_LO:.*]] = llhd.prb_net %[[LO]] : i3
  // CHECK: %[[PRB_HI:.*]] = llhd.prb_net %[[HI]] : i1
  // CHECK: %[[OUT:.*]] = comb.concat %[[PRB_HI]], %[[PRB_LO]] : i1, i3
  %1 = llhd.prb_net %y : i4
  // CHECK: hw.output %[[OUT]] : i4
  hw.output %1 : i4
}

// User-defined nets may have whole-aggregate resolution functions and must not
// be destructured by SROA.
// CHECK-LABEL: @net_userdefined_skip
hw.module @net_userdefined_skip(in %a : i3, out y : i4) {
  %c0_i2 = hw.constant 0 : i2
  // CHECK: %[[NET:.*]] = llhd.net userdefined : <i4>
  // CHECK: %[[EXT:.*]] = llhd.net.extract %[[NET]] from %c0_i2 : <i4> -> <i3>
  // CHECK: llhd.assign_net %[[EXT]], %a : i3
  // CHECK: %[[PRB:.*]] = llhd.prb_net %[[NET]] : i4
  %y = llhd.net userdefined : <i4>
  %0 = llhd.net.extract %y from %c0_i2 : <i4> -> <i3>
  llhd.assign_net %0, %a : i3
  %1 = llhd.prb_net %y : i4
  hw.output %1 : i4
}
