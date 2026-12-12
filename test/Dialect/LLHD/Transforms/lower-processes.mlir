// RUN: circt-opt --llhd-lower-processes %s | FileCheck %s

func.func private @dummy()

// CHECK-LABEL: @Trivial(
hw.module @Trivial() {
  // CHECK:      llhd.combinational {
  // CHECK-NEXT:   cf.br ^bb1
  // CHECK-NEXT: ^bb1:
  // CHECK-NEXT:   llhd.yield
  // CHECK-NEXT: }
  llhd.process {
    cf.br ^bb1
  ^bb1:
    llhd.wait ^bb1
  }
}

// CHECK-LABEL: @BlockArgs(
hw.module @BlockArgs(in %a: i42, in %b: i42) {
  // CHECK:      llhd.combinational {
  // CHECK-NEXT:   cf.br ^bb1
  // CHECK-NEXT: ^bb1:
  // CHECK-NEXT:   cf.br ^bb2
  // CHECK-NEXT: ^bb2:
  // CHECK-NEXT:   llhd.yield
  // CHECK-NEXT: }
  llhd.process {
    cf.br ^bb1
  ^bb1:
    cf.br ^bb4(%a : i42)
  ^bb2:
    cf.br ^bb3
  ^bb3:
    cf.br ^bb4(%a : i42)
  ^bb4(%0: i42):
    llhd.wait (%a : i42), ^bb2
  }
}

// CHECK-LABEL: @SupportYieldOperands(
hw.module @SupportYieldOperands(in %a: i42) {
  // CHECK:      llhd.combinational -> i42 {
  // CHECK-NEXT:   cf.br ^bb1
  // CHECK-NEXT: ^bb1:
  // CHECK-NEXT:   llhd.yield %a : i42
  // CHECK-NEXT: }
  llhd.process -> i42 {
    cf.br ^bb1
  ^bb1:
    llhd.wait yield (%a : i42), (%a : i42), ^bb1
  }
}

// CHECK-LABEL: @SupportSeparateProbesOfSameValue(
hw.module @SupportSeparateProbesOfSameValue() {
  %c0_i42 = hw.constant 0 : i42
  %a = llhd.sig %c0_i42 : <i42>
  %0 = llhd.prb %a : i42
  %1 = llhd.prb %a : i42
  // CHECK: llhd.combinational
  llhd.process -> i42 {
    cf.br ^bb1
  ^bb1:
    llhd.wait yield (%0 : i42), (%1 : i42), ^bb1
  }
}

// CHECK-LABEL: @SupportObservedArrays(
hw.module @SupportObservedArrays(in %a: i42, in %b: i42) {
  // CHECK: llhd.combinational
  %0 = hw.array_create %a, %b : i42
  llhd.process {
    cf.br ^bb1
  ^bb1:
    comb.add %a, %b : i42
    llhd.wait (%0 : !hw.array<2xi42>), ^bb1
  }
}

// CHECK-LABEL: @SupportObservedStructs(
hw.module @SupportObservedStructs(in %a: i42, in %b: i42) {
  // CHECK: llhd.combinational
  %0 = hw.struct_create (%a, %b) : !hw.struct<a: i42, b: i42>
  llhd.process {
    cf.br ^bb1
  ^bb1:
    comb.add %a, %b : i42
    llhd.wait (%0 : !hw.struct<a: i42, b: i42>), ^bb1
  }
}

// CHECK-LABEL: @SupportObservedConcats(
hw.module @SupportObservedConcats(in %a: i42, in %b: i42) {
  // CHECK: llhd.combinational
  %0 = comb.concat %a, %b : i42, i42
  llhd.process {
    cf.br ^bb1
  ^bb1:
    comb.add %a, %b : i42
    llhd.wait (%0 : i84), ^bb1
  }
}

// CHECK-LABEL: @SupportObservedBitcasts(
hw.module @SupportObservedBitcasts(in %a: i42, in %b: i42) {
  // CHECK: llhd.combinational
  %0 = hw.bitcast %a : (i42) -> !hw.array<2xi21>
  %1 = hw.bitcast %b : (i42) -> !hw.array<3xi14>
  llhd.process {
    cf.br ^bb1
  ^bb1:
    comb.add %a, %b : i42
    llhd.wait (%0, %1 : !hw.array<2xi21>, !hw.array<3xi14>), ^bb1
  }
}

// CHECK-LABEL: @CommonPattern1(
hw.module @CommonPattern1(in %a: i42, in %b: i42, in %c: i1) {
  // CHECK:      llhd.combinational -> i42 {
  // CHECK-NEXT:   cf.br ^bb1
  // CHECK-NEXT: ^bb1:
  // CHECK-NEXT:   cf.cond_br %c, ^bb2(%a : i42), ^bb2(%b : i42)
  // CHECK-NEXT: ^bb2([[ARG:%.+]]: i42):
  // CHECK-NEXT:   llhd.yield [[ARG]] : i42
  // CHECK-NEXT: }
  %0 = llhd.process -> i42 {
    cf.br ^bb2(%a, %b : i42, i42)
  ^bb1:
    cf.br ^bb2(%a, %b : i42, i42)
  ^bb2(%1: i42, %2: i42):
    cf.cond_br %c, ^bb3(%1 : i42), ^bb3(%2 : i42)
  ^bb3(%3: i42):
    llhd.wait yield (%3 : i42), (%a, %b, %c, %0 : i42, i42, i1, i42), ^bb1
  }
}

// CHECK-LABEL: @SkipIfMultipleWaits(
hw.module @SkipIfMultipleWaits() {
  // CHECK: llhd.process
  llhd.process {
    cf.br ^bb1
  ^bb1:
    llhd.wait ^bb2
  ^bb2:
    llhd.wait ^bb1
  }
}

// CHECK-LABEL: @SkipIfNoWaits(
hw.module @SkipIfNoWaits() {
  // CHECK: llhd.process
  llhd.process {
    cf.br ^bb1
  ^bb1:
    llhd.halt
  }
}

// CHECK-LABEL: @SkipIfProcessCanHalt(
hw.module @SkipIfProcessCanHalt(in %a: i1) {
  // CHECK: llhd.process
  llhd.process {
    cf.br ^bb1
  ^bb1:
    cf.cond_br %a, ^bb2, ^bb3
  ^bb2:
    llhd.wait (%a : i1), ^bb1
  ^bb3:
    llhd.halt
  }
}

// CHECK-LABEL: @SkipIfWaitHasDestinationOperands(
hw.module @SkipIfWaitHasDestinationOperands(in %a: i42) {
  // CHECK: llhd.process
  llhd.process {
    cf.br ^bb1
  ^bb1:
    llhd.wait ^bb2(%a : i42)
  ^bb2(%0: i42):
    cf.br ^bb1
  }
}

// CHECK-LABEL: @SkipIfEntryAndWaitConvergeInWrongSpot(
hw.module @SkipIfEntryAndWaitConvergeInWrongSpot(in %a: i42) {
  // CHECK: llhd.process
  llhd.process {
    cf.br ^bb2  // skip logic after wait
  ^bb1:
    %0 = comb.add %a, %a : i42
    cf.br ^bb2
  ^bb2:
    llhd.wait ^bb1
  }
}

// CHECK-LABEL: @SkipIfEntryAndWaitConvergeWithDifferentBlockArgs(
hw.module @SkipIfEntryAndWaitConvergeWithDifferentBlockArgs(in %a: i42, in %b: i42) {
  // CHECK: llhd.process
  llhd.process {
    cf.br ^bb2(%a : i42)
  ^bb1:
    cf.br ^bb2(%b : i42)
  ^bb2(%0: i42):
    llhd.wait ^bb1
  }
}

// CHECK-LABEL: @SkipIfValueUnobserved(
hw.module @SkipIfValueUnobserved(in %a: i42) {
  // CHECK: llhd.process
  llhd.process {
    cf.br ^bb1
  ^bb1:
    %0 = comb.add %a, %a : i42
    llhd.wait ^bb1
  }
}

// CHECK-LABEL: @AllowEntryAndWaitToConvergeWithEquivalentBlockArgs(
hw.module @AllowEntryAndWaitToConvergeWithEquivalentBlockArgs(in %a : i42) {
  // CHECK:      llhd.combinational -> i42 {
  // CHECK-NEXT:   [[ADD:%.+]] = comb.add %a, %a : i42
  // CHECK-NEXT:   cf.br ^bb1
  // CHECK-NEXT: ^bb1:
  // CHECK-NEXT:   llhd.yield [[ADD]] : i42
  // CHECK-NEXT: }
  %0 = llhd.process -> i42 {
    %1 = comb.add %a, %a : i42
    cf.br ^bb2(%1 : i42)
  ^bb1:
    %2 = comb.add %a, %a : i42
    cf.br ^bb2(%2 : i42)
  ^bb2(%3: i42):
    llhd.wait yield (%3 : i42), (%a : i42), ^bb1
  }
}

// CHECK-LABEL: @SkipIfEntryAndWaitConvergeWithSideEffectingOps(
hw.module @SkipIfEntryAndWaitConvergeWithSideEffectingOps(in %a : i42) {
  // CHECK: llhd.process
  %0 = llhd.process -> i42 {
    func.call @dummy() : () -> ()
    cf.br ^bb2
  ^bb1:
    func.call @dummy() : () -> ()
    cf.br ^bb2
  ^bb2:
    llhd.wait yield (%a : i42), (%a : i42), ^bb1
  }
}

hw.module @DelayedWaitsAreNotCombinational(in %v0: i1, in %v1: i1, in %v2: i1) {
  %0 = llhd.constant_time <1ns, 0d>
  %false = hw.constant false
  %a = llhd.sig %false : <i1>

  // CHECK: llhd.process
  llhd.process {
    cf.br ^bb1
  ^bb1:
    // CHECK: llhd.drv
    llhd.drv %a, %false after %0 : i1
    // CHECK-NEXT: llhd.wait delay
    llhd.wait delay %0, ^bb1
  }

  // CHECK: llhd.process
  llhd.process {
    cf.br ^bb1
  ^bb1:
    // CHECK: call @dummy
    func.call @dummy() : () -> ()
    // CHECK-NEXT: llhd.wait delay
    llhd.wait delay %0, ^bb1
  }
}

// Processes that still contain unhoisted `llhd.drv`, `llhd.assign`, or
// `llhd.assign_net` ops must not be lowered to `llhd.combinational`.
// CHECK-LABEL: hw.module @SkipProcessWithUnhoistedDrive
hw.module @SkipProcessWithUnhoistedDrive(in %a: i1) {
  %false = hw.constant false
  %eps = llhd.constant_time <0ns, 1d>
  %sig = llhd.sig %false : <i1>
  %net = llhd.net wire : <i1>
  // CHECK: llhd.process
  // CHECK-NOT: llhd.combinational
  llhd.process {
    cf.br ^bb1
  ^bb1:
    llhd.assign %sig, %a : i1
    llhd.wait (%a : i1), ^bb1
  }
  // CHECK: llhd.process
  // CHECK-NOT: llhd.combinational
  llhd.process {
    cf.br ^bb1
  ^bb1:
    llhd.drv %sig, %a after %eps : i1
    llhd.wait (%a : i1), ^bb1
  }
  // CHECK: llhd.process
  // CHECK-NOT: llhd.combinational
  llhd.process {
    cf.br ^bb1
  ^bb1:
    llhd.assign_net %net, %a : i1
    llhd.wait (%a : i1), ^bb1
  }
}

// Unused probes, signal projections, and local signals inside a lowered
// combinational process should be pruned in a single reverse walk.
// CHECK-LABEL: hw.module @PruneDeadSignalProjectionChain
hw.module @PruneDeadSignalProjectionChain(in %in: i4) {
  %c0_i4 = hw.constant 0 : i4
  %init = hw.struct_create (%c0_i4, %c0_i4) : !hw.struct<a: i4, b: i4>
  // CHECK:      llhd.combinational -> i4 {
  // CHECK-NEXT:   cf.br ^bb1
  // CHECK-NEXT: ^bb1:
  // CHECK-NEXT:   llhd.yield %in : i4
  // CHECK-NEXT: }
  %0 = llhd.process -> i4 {
    cf.br ^bb1
  ^bb1:
    %localSig = llhd.sig %init : <!hw.struct<a: i4, b: i4>>
    %fieldRef = llhd.sig.struct_extract %localSig["a"] : <!hw.struct<a: i4, b: i4>>
    %deadPrb = llhd.prb %fieldRef : i4
    llhd.wait yield (%in : i4), (%in, %deadPrb : i4, i4), ^bb1
  }
}

// A live probe yielded from the lowered combinational process must be preserved
// while a sibling dead probe is pruned.
// CHECK-LABEL: hw.module @PreserveLiveProbeAndPruneDeadSibling
hw.module @PreserveLiveProbeAndPruneDeadSibling(in %init: i4, out out: i4) {
  %sig = llhd.sig %init : <i4>
  %obs = llhd.prb %sig : i4
  // CHECK:      [[COMB:%.+]] = llhd.combinational -> i4 {
  // CHECK-NEXT:   cf.br ^bb1
  // CHECK-NEXT: ^bb1:
  // CHECK-NEXT:   [[LIVE:%.+]] = llhd.prb %sig : i4
  // CHECK-NEXT:   llhd.yield [[LIVE]] : i4
  // CHECK-NEXT: }
  %0 = llhd.process -> i4 {
    cf.br ^bb1
  ^bb1:
    %livePrb = llhd.prb %sig : i4
    %deadPrb = llhd.prb %sig : i4
    llhd.wait yield (%livePrb : i4), (%obs, %deadPrb : i4, i4), ^bb1
  }
  hw.output %0 : i4
}
