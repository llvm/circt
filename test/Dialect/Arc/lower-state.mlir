// RUN: circt-opt %s --arc-lower-state | FileCheck %s

func.func private @VoidFunc()
func.func private @RandomI42() -> i42
func.func private @ConsumeI42(i42)
func.func private @ConsumeI64(i64)
func.func private @IdI42(i42) -> i42

arc.define @Not(%arg0: !seq.clock) -> !seq.clock {
  %0 = seq.clock_inv %arg0
  arc.output %0 : !seq.clock
}

arc.define @IdI8(%arg: i8) -> i8 {
  arc.output %arg : i8
}

arc.define @IdI42Arc(%arg0: i42) -> i42 {
  arc.output %arg0 : i42
}

arc.define @IdI64Arc(%arg0: i64) -> i64 {
  arc.output %arg0 : i64
}

arc.define @IdI2AndI42Arc(%arg0: i2, %arg1: i42) -> (i2, i42) {
  arc.output %arg0, %arg1 : i2, i42
}

arc.define @IdI2AndI42AndI1Arc(%arg0: i2, %arg1: i42, %arg2: i1) -> (i2, i42, i1) {
  arc.output %arg0, %arg1, %arg2 : i2, i42, i1
}

arc.define @IdI2AndI42AndI1AndI42Arc(%arg0: i2, %arg1: i42, %arg2: i1, %arg3: i42) -> (i2, i42, i1, i42) {
  arc.output %arg0, %arg1, %arg2, %arg3 : i2, i42, i1, i42
}

arc.define @RandomI42Arc() -> i42 {
  %0 = hw.constant 42 : i42
  arc.output %0 : i42
}

arc.define @RandomI42AndI19Arc() -> (i42, i19) {
  %0 = hw.constant 42 : i42
  %1 = hw.constant 1337 : i19
  arc.output %0, %1 : i42, i19
}

// CHECK-LABEL: arc.model @Empty
// CHECK-NEXT:  ^bb0(%arg0: !arc.storage):
// CHECK-NEXT:    [[CTX:%.+]] = arc.as_context %arg0 : !arc.storage
// CHECK-NEXT:    [[NWK:%.+]] = hw.constant -1 : i64
// CHECK-NEXT:    arc.set_next_wakeup [[CTX]], [[NWK]]
// CHECK-NEXT:  }
hw.module @Empty() {}

// CHECK-LABEL: arc.model @InputToOutput
hw.module @InputToOutput(in %a: i42, out b: i42) {
  // CHECK:      [[TMP1:%.+]] = arc.state_read %in_a
  // CHECK-NEXT: [[TMP2:%.+]] = comb.xor [[TMP1]]
  // CHECK-NEXT: [[TMP3:%.+]] = func.call @IdI42([[TMP2]])
  %2 = comb.xor %1 : i42
  %1 = func.call @IdI42(%0) : (i42) -> i42
  %0 = comb.xor %a : i42
  // CHECK-NEXT: func.call @ConsumeI42([[TMP2]])
  func.call @ConsumeI42(%0) : (i42) -> ()
  // CHECK-NEXT: [[TMP4:%.+]] = comb.xor [[TMP3]]
  // CHECK-NEXT: arc.state_write %out_b = [[TMP4]]
  hw.output %2 : i42
}

// CHECK-LABEL: arc.model @ReadsBeforeUpdate
hw.module @ReadsBeforeUpdate(in %clock: !seq.clock, in %a: i42, out b: i42) {
  // CHECK: [[Q1:%.+]] = arc.alloc_state %arg0 {name = "q1"}
  // CHECK: [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  // CHECK:      scf.if {{%.+}} {
  // CHECK-NEXT:   [[TMP1:%.+]] = arc.state_read [[Q0]]
  // CHECK-NEXT:   [[TMP2:%.+]] = arc.call @IdI42Arc([[TMP1]])
  // CHECK-NEXT:   arc.state_write [[Q1]] = [[TMP2]]
  // CHECK-NEXT:   [[TMP1:%.+]] = arc.state_read %in_a
  // CHECK-NEXT:   [[TMP2:%.+]] = arc.call @IdI42Arc([[TMP1]])
  // CHECK-NEXT:   arc.state_write [[Q0]] = [[TMP2]]
  // CHECK-NEXT: }
  %q1 = arc.state @IdI42Arc(%q0) clock %clock latency 1 {names = ["q1"]} : (i42) -> i42
  %q0 = arc.state @IdI42Arc(%a) clock %clock latency 1 {names = ["q0"]} : (i42) -> i42
  // CHECK-NEXT: [[TMP:%.+]] = arc.state_read [[Q1]]
  // CHECK-NEXT: arc.state_write %out_b = [[TMP]]
  hw.output %q1 : i42
}

// CHECK-LABEL: arc.model @ReadsAfterUpdate
hw.module @ReadsAfterUpdate(in %clock: !seq.clock, in %a: i42, out b: i42) {
  // CHECK: [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  // CHECK: [[Q1:%.+]] = arc.alloc_state %arg0 {name = "q1"}
  // CHECK: [[Q0_OLD:%.+]] = arc.state_read [[Q0]]
  // CHECK:      scf.if {{%.+}} {
  // CHECK-NEXT:   [[TMP1:%.+]] = arc.state_read %in_a
  // CHECK-NEXT:   [[TMP2:%.+]] = arc.call @IdI42Arc([[TMP1]])
  // CHECK-NEXT:   arc.state_write [[Q0]] = [[TMP2]]
  // CHECK-NEXT:   [[TMP:%.+]] = arc.call @IdI42Arc([[Q0_OLD]])
  // CHECK-NEXT:   arc.state_write [[Q1]] = [[TMP]]
  // CHECK-NEXT: }
  %q0 = arc.state @IdI42Arc(%a) clock %clock latency 1 {names = ["q0"]} : (i42) -> i42
  %q1 = arc.state @IdI42Arc(%q0) clock %clock latency 1 {names = ["q1"]} : (i42) -> i42
  // CHECK-NEXT: [[TMP:%.+]] = arc.state_read [[Q1]]
  // CHECK-NEXT: arc.state_write %out_b = [[TMP]]
  hw.output %q1 : i42
}

// CHECK-LABEL: arc.model @ClockDivBy4
hw.module @ClockDivBy4(in %clock: !seq.clock, out z: !seq.clock) {
  // CHECK: [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  // CHECK: [[Q1:%.+]] = arc.alloc_state %arg0 {name = "q1"}
  // CHECK: [[TMP1:%.+]] = arc.state_read %in_clock
  // CHECK: [[TMP2:%.+]] = seq.from_clock [[TMP1]]
  // CHECK: [[CLOCK_EDGE:%.+]] = comb.and {{%.+}}, [[TMP2]]
  // CHECK: scf.if [[CLOCK_EDGE]] {
  // CHECK:   arc.state_write [[Q0]]
  // CHECK: }
  %q0 = arc.state @Not(%q0) clock %clock latency 1 {names = ["q0"]} : (!seq.clock) -> !seq.clock
  // CHECK: [[TMP1:%.+]] = arc.state_read [[Q0]]
  // CHECK: [[TMP2:%.+]] = seq.from_clock [[TMP1]]
  // CHECK: [[Q0_EDGE:%.+]] = comb.and {{%.+}}, [[TMP2]]
  // CHECK: scf.if [[Q0_EDGE]] {
  // CHECK:   arc.state_write [[Q1]]
  // CHECK: }
  %q1 = arc.state @Not(%q1) clock %q0 latency 1 {names = ["q1"]} : (!seq.clock) -> !seq.clock
  // CHECK: [[Q1_NEW:%.+]] = arc.state_read [[Q1]]
  // CHECK: arc.state_write %out_z = [[Q1_NEW]]
  hw.output %q1 : !seq.clock
}

// CHECK-LABEL: arc.model @EnablePort
hw.module @EnablePort(in %clock: !seq.clock, in %a: i42, in %en: i1) {
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[EN:%.+]] = arc.state_read %in_en
  // CHECK:   scf.if [[EN]] {
  // CHECK:     arc.state_write
  // CHECK:     arc.state_write
  // CHECK:   }
  // CHECK: }
  %q0 = arc.state @IdI42Arc(%a) clock %clock enable %en latency 1 : (i42) -> i42
  %q1 = arc.state @IdI42Arc(%q0) clock %clock enable %en latency 1 : (i42) -> i42
}

// CHECK-LABEL: arc.model @EnableLocal
hw.module @EnableLocal(in %clock: !seq.clock, in %a: i42) {
  // CHECK: [[TMP1:%.+]] = hw.constant 9001
  // CHECK: [[TMP2:%.+]] = arc.state_read %in_a
  // CHECK: [[TMP3:%.+]] = comb.icmp ne [[TMP2]], [[TMP1]]
  // CHECK: scf.if {{%.+}} {
  // CHECK:   scf.if [[TMP3]] {
  // CHECK:     arc.state_write
  // CHECK:     arc.state_write
  // CHECK:   }
  // CHECK: }
  %0 = hw.constant 9001 : i42
  %1 = comb.icmp ne %a, %0 : i42
  %q0 = arc.state @IdI42Arc(%a) clock %clock enable %1 latency 1 : (i42) -> i42
  %q1 = arc.state @IdI42Arc(%q0) clock %clock enable %1 latency 1 : (i42) -> i42
}

// CHECK-LABEL: arc.model @Reset
hw.module @Reset(in %clock: !seq.clock, in %a: i42, in %reset: i1) {
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[RESET:%.+]] = arc.state_read %in_reset
  // CHECK:   scf.if [[RESET]] {
  // CHECK:     arc.state_write
  // CHECK:     arc.state_write
  // CHECK:   }
  // CHECK: }
  %q0 = arc.state @IdI42Arc(%a) clock %clock reset %reset latency 1 : (i42) -> i42
  %q1 = arc.state @IdI42Arc(%q0) clock %clock reset %reset latency 1 : (i42) -> i42
}

// CHECK-LABEL: arc.model @ResetLocal
hw.module @ResetLocal(in %clock: !seq.clock, in %a: i42) {
  // CHECK: [[TMP1:%.+]] = hw.constant 9001
  // CHECK: [[TMP2:%.+]] = arc.state_read %in_a
  // CHECK: [[TMP3:%.+]] = comb.icmp ne [[TMP2]], [[TMP1]]
  // CHECK: scf.if {{%.+}} {
  // CHECK:   scf.if [[TMP3]] {
  // CHECK:     arc.state_write
  // CHECK:     arc.state_write
  // CHECK:   }
  // CHECK: }
  %0 = hw.constant 9001 : i42
  %1 = comb.icmp ne %a, %0 : i42
  %q0 = arc.state @IdI42Arc(%a) clock %clock reset %1 latency 1 : (i42) -> i42
  %q1 = arc.state @IdI42Arc(%q0) clock %clock reset %1 latency 1 : (i42) -> i42
}

// CHECK-LABEL: arc.model @ResetAndEnable
hw.module @ResetAndEnable(in %clock: !seq.clock, in %a: i42, in %reset: i1, in %en: i1) {
  // CHECK: [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  // CHECK: [[Q1:%.+]] = arc.alloc_state %arg0 {name = "q1"}
  // CHECK: [[Q2:%.+]] = arc.alloc_state %arg0 {name = "q2"}
  // CHECK: [[Q3:%.+]] = arc.alloc_state %arg0 {name = "q3"}
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[EN:%.+]] = arc.state_read %in_en
  // CHECK:   scf.if [[EN]] {
  // CHECK:     arc.state_write [[Q0]]
  // CHECK:   }
  // CHECK:   [[RESET:%.+]] = arc.state_read %in_reset
  // CHECK:   scf.if [[RESET]] {
  // CHECK:     [[TMP:%.+]] = hw.constant 0
  // CHECK:     arc.state_write [[Q1]] = [[TMP]]
  // CHECK:     [[TMP:%.+]] = hw.constant 0
  // CHECK:     arc.state_write [[Q2]] = [[TMP]]
  // CHECK:     [[TMP:%.+]] = hw.constant 0
  // CHECK:     arc.state_write [[Q3]] = [[TMP]]
  // CHECK:   } else {
  // CHECK:     [[EN:%.+]] = arc.state_read %in_en
  // CHECK:     scf.if [[EN]] {
  // CHECK:       arc.state_write [[Q1]]
  // CHECK:       arc.state_write [[Q2]]
  // CHECK:     }
  // CHECK:     arc.state_write [[Q3]]
  // CHECK:   }
  // CHECK: }
  %q0 = arc.state @IdI42Arc(%a) clock %clock enable %en latency 1 {names = ["q0"]} : (i42) -> i42
  %q1 = arc.state @IdI42Arc(%q0) clock %clock enable %en reset %reset latency 1 {names = ["q1"]} : (i42) -> i42
  %q2 = arc.state @IdI42Arc(%q1) clock %clock enable %en reset %reset latency 1 {names = ["q2"]} : (i42) -> i42
  %q3 = arc.state @IdI42Arc(%q2) clock %clock reset %reset latency 1 {names = ["q3"]} : (i42) -> i42
}

// CHECK-LABEL: arc.model @BlackBox
hw.module @BlackBox(in %clock: !seq.clock, in %a: i42, out b: i42) {
  // CHECK: [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  // CHECK: [[S:%.+]] = arc.alloc_state %arg0 {name = "ext/s"}
  // CHECK: [[P:%.+]] = arc.alloc_state %arg0 {name = "ext/p"}
  // CHECK: [[Q:%.+]] = arc.alloc_state %arg0 {name = "ext/q"}
  // CHECK: [[R:%.+]] = arc.alloc_state %arg0 {name = "ext/r"}
  // CHECK: [[Q1:%.+]] = arc.alloc_state %arg0 {name = "q1"}
  // CHECK: scf.if {{%.+}} {
  // CHECK:   arc.state_write [[Q0]]
  // CHECK: }
  %0 = arc.state @IdI42Arc(%a) clock %clock latency 1 {names = ["q0"]} : (i42) -> i42
  // CHECK: [[Q0_NEW:%.+]] = arc.state_read [[Q0]]
  // CHECK: [[S_NEW:%.+]] = arc.state_read [[S]]
  // CHECK: [[TMP:%.+]] = comb.and [[Q0_NEW]], [[S_NEW]]
  // CHECK: [[Q0_NEW:%.+]] = arc.state_read [[Q0]]
  // CHECK: arc.state_write [[P]] = [[Q0_NEW]]
  // CHECK: arc.state_write [[Q]] = [[TMP]]
  %1 = comb.and %0, %3 : i42
  %2, %3 = hw.instance "ext" @BlackBoxExt(p: %0: i42, q: %1: i42) -> (r: i42, s: i42)
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[S_NEW:%.+]] = arc.state_read [[S]]
  // CHECK:   [[TMP:%.+]] = arc.call @IdI42Arc([[S_NEW]])
  // CHECK:   arc.state_write [[Q1]] = [[TMP]]
  // CHECK: }
  %4 = arc.state @IdI42Arc(%3) clock %clock latency 1 {names = ["q1"]} : (i42) -> i42
  // CHECK: [[R_NEW:%.+]] = arc.state_read [[R]]
  // CHECK: [[Q1_NEW:%.+]] = arc.state_read [[Q1]]
  // CHECK: [[TMP:%.+]] = comb.or [[R_NEW]], [[Q1_NEW]]
  // CHECK: arc.state_write %out_b = [[TMP]]
  %5 = comb.or %2, %4 : i42
  hw.output %5 : i42
}

hw.module.extern private @BlackBoxExt(in %p: i42, in %q: i42, out r: i42, out s: i42)

// CHECK-LABEL: arc.model @MemoryInputToOutput
hw.module @MemoryInputToOutput(in %clock: !seq.clock, in %a: i2, in %b: i42, out c: i42) {
  // CHECK: [[MEM:%.+]] = arc.alloc_memory
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[A:%.+]] = arc.state_read %in_a
  // CHECK:   [[B:%.+]] = arc.state_read %in_b
  // CHECK:   [[TMP:%.+]]:2 = arc.call @IdI2AndI42Arc([[A]], [[B]])
  // CHECK:   arc.memory_write [[MEM]][[[TMP]]#0], [[TMP]]#1
  // CHECK: }
  %mem = arc.memory <4 x i42, i2>
  %0 = arc.memory_read_port %mem[%a] : <4 x i42, i2>
  arc.memory_write_port %mem, @IdI2AndI42Arc(%a, %b) clock %clock latency 1 : <4 x i42, i2>, i2, i42
  // CHECK: [[A:%.+]] = arc.state_read %in_a
  // CHECK: [[TMP:%.+]] = arc.memory_read [[MEM]][[[A]]]
  // CHECK: arc.state_write %out_c = [[TMP]]
  hw.output %0 : i42
}

// CHECK-LABEL: arc.model @MemoryReadBeforeUpdate
hw.module @MemoryReadBeforeUpdate(in %clock: !seq.clock, in %a: i2, in %b: i42, in %en: i1, out c: i42) {
  // CHECK: [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  // CHECK: [[MEM:%.+]] = arc.alloc_memory
  // Port ops are ignored. Writes are lowered with `arc.memory`, reads when they
  // are used by an op.
  %0 = arc.memory_read_port %mem[%a] : <4 x i42, i2>
  arc.memory_write_port %mem, @IdI2AndI42Arc(%a, %b) clock %clock latency 1 : <4 x i42, i2>, i2, i42
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[A:%.+]] = arc.state_read %in_a
  // CHECK:   [[TMP1:%.+]] = arc.memory_read [[MEM]][[[A]]]
  // CHECK:   [[TMP2:%.+]] = arc.call @IdI42Arc([[TMP1]])
  // CHECK:   arc.state_write [[Q0]] = [[TMP2]]
  %q0 = arc.state @IdI42Arc(%0) clock %clock latency 1 {names = ["q0"]} : (i42) -> i42
  // CHECK:   [[A:%.+]] = arc.state_read %in_a
  // CHECK:   [[B:%.+]] = arc.state_read %in_b
  // CHECK:   [[TMP:%.+]]:2 = arc.call @IdI2AndI42Arc([[A]], [[B]])
  // CHECK:   arc.memory_write [[MEM]][[[TMP]]#0], [[TMP]]#1
  %mem = arc.memory <4 x i42, i2>
  // CHECK: }
  // CHECK: [[Q0_NEW:%.+]] = arc.state_read [[Q0]]
  // CHECK: arc.state_write %out_c = [[Q0_NEW]]
  hw.output %q0 : i42
}

// CHECK-LABEL: arc.model @MemoryReadAfterUpdate
hw.module @MemoryReadAfterUpdate(in %clock: !seq.clock, in %a: i2, in %b: i42, in %en: i1, out c: i42) {
  // CHECK: [[MEM:%.+]] = arc.alloc_memory
  // CHECK: [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  // Port ops are ignored. Writes are lowered with `arc.memory`, reads when they
  // are used by an op.
  %0 = arc.memory_read_port %mem[%a] : <4 x i42, i2>
  arc.memory_write_port %mem, @IdI2AndI42Arc(%a, %b) clock %clock latency 1 : <4 x i42, i2>, i2, i42
  // CHECK: [[A:%.+]] = arc.state_read %in_a
  // CHECK: [[READ_OLD:%.+]] = arc.memory_read [[MEM]][[[A]]]
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[A:%.+]] = arc.state_read %in_a
  // CHECK:   [[B:%.+]] = arc.state_read %in_b
  // CHECK:   [[TMP:%.+]]:2 = arc.call @IdI2AndI42Arc([[A]], [[B]])
  // CHECK:   arc.memory_write [[MEM]][[[TMP]]#0], [[TMP]]#1
  %mem = arc.memory <4 x i42, i2>
  // CHECK:   [[TMP:%.+]] = arc.call @IdI42Arc([[READ_OLD]])
  // CHECK:   arc.state_write [[Q0]] = [[TMP]]
  %q0 = arc.state @IdI42Arc(%0) clock %clock latency 1 {names = ["q0"]} : (i42) -> i42
  // CHECK: }
  // CHECK: [[Q0_NEW:%.+]] = arc.state_read [[Q0]]
  // CHECK: arc.state_write %out_c = [[Q0_NEW]]
  hw.output %q0 : i42
}

// CHECK-LABEL: arc.model @MemoryEnable
hw.module @MemoryEnable(in %clock: !seq.clock, in %a: i2, in %b: i42, in %en: i1) {
  // CHECK: [[MEM:%.+]] = arc.alloc_memory
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[A:%.+]] = arc.state_read %in_a
  // CHECK:   [[B:%.+]] = arc.state_read %in_b
  // CHECK:   [[EN:%.+]] = arc.state_read %in_en
  // CHECK:   [[TMP:%.+]]:3 = arc.call @IdI2AndI42AndI1Arc([[A]], [[B]], [[EN]])
  // CHECK:   scf.if [[TMP]]#2 {
  // CHECK:     arc.memory_write [[MEM]][[[TMP]]#0], [[TMP]]#1
  // CHECK:   }
  // CHECK: }
  %mem = arc.memory <4 x i42, i2>
  arc.memory_write_port %mem, @IdI2AndI42AndI1Arc(%a, %b, %en) clock %clock enable latency 1 : <4 x i42, i2>, i2, i42, i1
}

// CHECK-LABEL: arc.model @MemoryEnableAndMask
hw.module @MemoryEnableAndMask(in %clock: !seq.clock, in %a: i2, in %b: i42, in %en: i1, in %mask: i42) {
  // CHECK: [[MEM:%.+]] = arc.alloc_memory
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[A:%.+]] = arc.state_read %in_a
  // CHECK:   [[B:%.+]] = arc.state_read %in_b
  // CHECK:   [[EN:%.+]] = arc.state_read %in_en
  // CHECK:   [[MASK:%.+]] = arc.state_read %in_mask
  // CHECK:   [[TMP:%.+]]:4 = arc.call @IdI2AndI42AndI1AndI42Arc([[A]], [[B]], [[EN]], [[MASK]])
  // CHECK:   scf.if [[TMP]]#2 {
  // CHECK:     [[ALL_ONES:%.+]] = hw.constant -1
  // CHECK:     [[MASK_INV:%.+]] = comb.xor bin [[TMP]]#3, [[ALL_ONES]]
  // CHECK:     [[DATA_OLD:%.+]] = arc.memory_read [[MEM]][[[TMP]]#0]
  // CHECK:     [[MASKED_OLD:%.+]] = comb.and bin [[MASK_INV]], [[DATA_OLD]]
  // CHECK:     [[MASKED_NEW:%.+]] = comb.and bin [[TMP]]#3, [[TMP]]#1
  // CHECK:     [[DATA_NEW:%.+]] = comb.or bin [[MASKED_OLD]], [[MASKED_NEW]]
  // CHECK:     arc.memory_write [[MEM]][[[TMP]]#0], [[DATA_NEW]]
  // CHECK:   }
  // CHECK: }
  %mem = arc.memory <4 x i42, i2>
  arc.memory_write_port %mem, @IdI2AndI42AndI1AndI42Arc(%a, %b, %en, %mask) clock %clock enable mask latency 1 : <4 x i42, i2>, i2, i42, i1, i42
}

// CHECK-LABEL: arc.model @SimpleInitial
hw.module @SimpleInitial() {
  // CHECK: arc.initial {
  // CHECK:   func.call @VoidFunc() {initA}
  // CHECK:   func.call @VoidFunc() {initB}
  // CHECK: }
  // CHECK: func.call @VoidFunc() {body}
  seq.initial() {
    func.call @VoidFunc() {initA} : () -> ()
  } : () -> ()
  func.call @VoidFunc() {body} : () -> ()
  seq.initial() {
    func.call @VoidFunc() {initB} : () -> ()
  } : () -> ()
}

// CHECK-LABEL: arc.model @InitialWithDependencies
hw.module @InitialWithDependencies() {
  // CHECK:      arc.initial {
  // CHECK-NEXT:   func.call @VoidFunc() {before}
  // CHECK-NEXT:   [[A:%.+]] = func.call @RandomI42() {initA}
  // CHECK-NEXT:   [[B:%.+]] = func.call @RandomI42() {initB}
  // CHECK-NEXT:   [[TMP:%.+]] = comb.add [[A]], [[B]]
  // CHECK-NEXT:   func.call @ConsumeI42([[TMP]])
  // CHECK-NEXT:   func.call @VoidFunc() {after}
  // CHECK-NEXT: }

  seq.initial() {
    func.call @VoidFunc() {before} : () -> ()
  } : () -> ()

  // This pulls up %initA, %initB, %initC since it depends on their SSA values.
  seq.initial(%initC) {
  ^bb0(%arg0: i42):
    func.call @ConsumeI42(%arg0) : (i42) -> ()
  } : (!seq.immutable<i42>) -> ()

  seq.initial() {
    func.call @VoidFunc() {after} : () -> ()
  } : () -> ()

  // The following is pulled up.
  %initA = seq.initial() {
    %1 = func.call @RandomI42() {initA} : () -> i42
    seq.yield %1 : i42
  } : () -> (!seq.immutable<i42>)

  %initB = seq.initial() {
    %2 = func.call @RandomI42() {initB} : () -> i42
    seq.yield %2 : i42
  } : () -> (!seq.immutable<i42>)

  %initC = seq.initial(%initA, %initB) {
  ^bb0(%arg0: i42, %arg1: i42):
    %3 = comb.add %arg0, %arg1 : i42
    seq.yield %3 : i42
  } : (!seq.immutable<i42>, !seq.immutable<i42>) -> (!seq.immutable<i42>)
}

// CHECK-LABEL: arc.model @FromImmutableCast
hw.module @FromImmutableCast() {
  // CHECK: [[STORAGE:%.+]] = arc.alloc_state
  // CHECK: arc.initial {
  // CHECK:   [[TMP:%.+]] = func.call @RandomI42()
  // CHECK:   arc.state_write [[STORAGE]] = [[TMP]]
  // CHECK: }
  // CHECK: [[TMP:%.+]] = arc.state_read [[STORAGE]]
  // CHECK: func.call @ConsumeI42([[TMP]])
  func.call @ConsumeI42(%1) : (i42) -> ()
  %1 = seq.from_immutable %0 : (!seq.immutable<i42>) -> i42
  %0 = seq.initial() {
    %2 = func.call @RandomI42() : () -> (i42)
    seq.yield %2 : i42
  } : () -> (!seq.immutable<i42>)
}

// CHECK-LABEL: arc.model @Taps
hw.module @Taps() {
  // CHECK: [[STORAGE:%.+]] = arc.alloc_state
  // CHECK: [[TMP:%.+]] = func.call @RandomI42()
  // CHECK: arc.state_write [[STORAGE]] = [[TMP]]
  %0 = func.call @RandomI42() : () -> i42
  arc.tap %0 {names = ["myTap"]} : i42
}

// CHECK-LABEL: arc.model @StateInitializerUsesOtherState
hw.module @StateInitializerUsesOtherState(in %clock: !seq.clock, in %a: i42, in %b: i19) {
  // CHECK: [[Q2:%.+]] = arc.alloc_state %arg0 {name = "q2"}
  // CHECK: [[Q3:%.+]] = arc.alloc_state %arg0 {name = "q3"}
  // CHECK: [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  // CHECK: [[Q1:%.+]] = arc.alloc_state %arg0 {name = "q1"}
  // CHECK:      arc.initial {
  // CHECK-NEXT:   [[A:%.+]] = arc.state_read %in_a
  // CHECK-NEXT:   arc.state_write [[Q0]] = [[A]]
  // CHECK-NEXT:   [[TMP1:%.+]] = arc.state_read [[Q0]]
  // CHECK-NEXT:   [[TMP2:%.+]] = comb.xor [[TMP1]]
  // CHECK-NEXT:   arc.state_write [[Q1]] = [[TMP2]]
  // CHECK-NEXT:   [[TMP:%.+]] = arc.state_read [[Q1]]
  // CHECK-NEXT:   arc.state_write [[Q2]] = [[TMP]]
  // CHECK-NEXT:   [[TMP:%.+]] = arc.state_read %in_b
  // CHECK-NEXT:   arc.state_write [[Q3]] = [[TMP]]
  // CHECK-NEXT: }
  arc.state @RandomI42AndI19Arc() clock %clock initial (%2, %b : i42, i19) latency 1 {names = ["q2", "q3"]} : () -> (i42, i19)
  %2 = arc.state @RandomI42Arc() clock %clock initial (%1 : i42) latency 1 {names = ["q1"]} : () -> i42
  %1 = comb.xor %0 : i42
  %0 = arc.state @RandomI42Arc() clock %clock initial (%a : i42) latency 1 {names = ["q0"]} : () -> i42
}

// CHECK-LABEL: arc.model @StateInitializerUsesInitial
hw.module @StateInitializerUsesInitial(in %clock: !seq.clock) {
  // CHECK:      [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  // CHECK:      arc.initial {
  // CHECK-NEXT:   [[TMP1:%.+]] = hw.constant 9001
  // CHECK-NEXT:   [[TMP2:%.+]] = comb.xor [[TMP1]]
  // CHECK-NEXT:   arc.state_write [[Q0]] = [[TMP2]]
  // CHECK-NEXT: }
  %0 = seq.initial() {
    %4 = hw.constant 9001 : i42
    seq.yield %4 : i42
  } : () -> !seq.immutable<i42>
  %1 = seq.initial(%0) {
  ^bb0(%5: i42):
    %6 = comb.xor %5 : i42
    seq.yield %6 : i42
  } : (!seq.immutable<i42>) -> !seq.immutable<i42>
  %2 = seq.from_immutable %1 : (!seq.immutable<i42>) -> i42
  %3 = arc.state @RandomI42Arc() clock %clock initial (%2 : i42) latency 1 {names = ["q0"]} : () -> i42
}

// CHECK-LABEL: arc.model @SimpleFinal
hw.module @SimpleFinal() {
  // CHECK:      arc.final {
  // CHECK-NEXT:   func.call @VoidFunc() {finalA}
  // CHECK-NEXT:   func.call @VoidFunc() {finalB}
  // CHECK-NEXT: }
  // CHECK-NEXT: func.call @VoidFunc() {body}
  llhd.final {
    func.call @VoidFunc() {finalA} : () -> ()
    llhd.halt
  }
  func.call @VoidFunc() {body} : () -> ()
  llhd.final {
    func.call @VoidFunc() {finalB} : () -> ()
    llhd.halt
  }
}

// CHECK-LABEL: arc.model @FinalWithDependencies
hw.module @FinalWithDependencies() {
  // CHECK:      arc.final {
  // CHECK-NEXT:   [[TMP:%.+]] = hw.constant 9001
  // CHECK-NEXT:   func.call @ConsumeI42([[TMP]]) {finalA}
  // CHECK-NEXT:   [[TMP:%.+]] = func.call @RandomI42() {sideEffect}
  // CHECK-NEXT:   func.call @ConsumeI42([[TMP]]) {finalB}
  // CHECK-NEXT: }
  // CHECK-NEXT: func.call @VoidFunc() {body}
  // CHECK-NEXT: func.call @RandomI42() {sideEffect}
  llhd.final {
    func.call @ConsumeI42(%0) {finalA} : (i42) -> ()
    llhd.halt
  }
  func.call @VoidFunc() {body} : () -> ()
  llhd.final {
    func.call @ConsumeI42(%1) {finalB} : (i42) -> ()
    llhd.halt
  }
  %0 = hw.constant 9001 : i42
  %1 = func.call @RandomI42() {sideEffect} : () -> i42
}

// CHECK-LABEL: arc.model @FinalWithControlFlow
hw.module @FinalWithControlFlow() {
  // CHECK:      arc.final {
  // CHECK-NEXT:   scf.execute_region {
  // CHECK-NEXT:     [[TMP:%.+]] = func.call @RandomI42()
  // CHECK-NEXT:     cf.br ^[[BB:.+]]([[TMP]] : i42)
  // CHECK-NEXT:   ^[[BB]]([[TMP:%.+]]: i42)
  // CHECK-NEXT:     func.call @ConsumeI42([[TMP]])
  // CHECK-NEXT:     scf.yield
  // CHECK-NEXT:   }
  // CHECK-NEXT: }
  llhd.final {
    %0 = func.call @RandomI42() : () -> i42
    cf.br ^bb0(%0 : i42)
  ^bb0(%1: i42):
    func.call @ConsumeI42(%1) : (i42) -> ()
    llhd.halt
  }
}

// CHECK-LABEL: arc.model @UnclockedDpiCall
hw.module @UnclockedDpiCall(in %a: i42, out b: i42) {
  // CHECK: [[TMP1:%.+]] = arc.state_read %in_a
  // CHECK: [[TMP2:%.+]] = func.call @IdI42([[TMP1]])
  %0 = sim.func.dpi.call @IdI42(%a) : (i42) -> i42
  // CHECK: arc.state_write %out_b = [[TMP2]]
  hw.output %0 : i42
}

// CHECK-LABEL: arc.model @ClockedDpiCall
hw.module @ClockedDpiCall(in %clock: !seq.clock, in %a: i42, out b: i42) {
  // CHECK: [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  // CHECK: [[Q1:%.+]] = arc.alloc_state %arg0 {name = "q1"}
  // CHECK: [[Q0_OLD:%.+]] = arc.state_read [[Q0]]
  // CHECK:      scf.if {{%.+}} {
  // CHECK-NEXT:   [[TMP1:%.+]] = arc.state_read %in_a
  // CHECK-NEXT:   [[TMP2:%.+]] = func.call @IdI42([[TMP1]])
  // CHECK-NEXT:   arc.state_write [[Q0]] = [[TMP2]]
  // CHECK-NEXT:   [[TMP3:%.+]] = func.call @IdI42([[Q0_OLD]])
  // CHECK-NEXT:   arc.state_write [[Q1]] = [[TMP3]]
  // CHECK-NEXT: }
  %0 = sim.func.dpi.call @IdI42(%a) clock %clock {names = ["q0"]} : (i42) -> i42
  %1 = sim.func.dpi.call @IdI42(%0) clock %clock {names = ["q1"]} : (i42) -> i42
  // CHECK-NEXT: [[TMP:%.+]] = arc.state_read [[Q1]]
  // CHECK-NEXT: arc.state_write %out_b = [[TMP]]
  hw.output %1 : i42
}

// CHECK-LABEL: arc.model @OpsWithRegions
hw.module @OpsWithRegions(in %clock: !seq.clock, in %a: i42, in %b: i1, out c: i42) {
  // CHECK: [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  %0 = scf.if %b -> (i42) {
    scf.yield %a : i42
  } else {
    scf.yield %1 : i42
  }
  // CHECK: [[A:%.+]] = arc.state_read %in_a
  // CHECK: [[Q0_OLD:%.+]] = arc.state_read [[Q0]]
  // CHECK: [[B:%.+]] = arc.state_read %in_b
  // CHECK: [[IF_OLD:%.+]] = scf.if [[B]] -> (i42) {
  // CHECK:   scf.yield [[A]]
  // CHECK: } else {
  // CHECK:   scf.yield [[Q0_OLD]]
  // CHECK: }
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[TMP:%.+]] = arc.call @IdI42Arc([[IF_OLD]])
  // CHECK:   arc.state_write [[Q0]] = [[TMP]]
  // CHECK: }
  %1 = arc.state @IdI42Arc(%0) clock %clock latency 1 {names = ["q0"]} : (i42) -> i42
  // CHECK: [[A:%.+]] = arc.state_read %in_a
  // CHECK: [[Q0_NEW:%.+]] = arc.state_read [[Q0]]
  // CHECK: [[B:%.+]] = arc.state_read %in_b
  // CHECK: [[IF_NEW:%.+]] = scf.if [[B]] -> (i42) {
  // CHECK:   scf.yield [[A]]
  // CHECK: } else {
  // CHECK:   scf.yield [[Q0_NEW]]
  // CHECK: }
  // CHECK: arc.state_write %out_c = [[IF_NEW]]
  hw.output %0 : i42
}

// CHECK-LABEL: arc.model @Triggered
hw.module @Triggered(in %clock: i1, in %a: i42) {
  // CHECK: [[IN_CLOCK:%.+]] = arc.root_input "clock"
  // CHECK: [[IN_A:%.+]] = arc.root_input "a"
  // CHECK: [[A:%.+]] = arc.state_read [[IN_A]]
  // CHECK: [[CLOCK:%.+]] = arc.state_read [[IN_CLOCK]]
  // CHECK: [[OLD_CLOCK:%.+]] = arc.state_read
  // CHECK: arc.state_write
  // CHECK: [[EDGE:%.+]] = comb.xor [[OLD_CLOCK]], [[CLOCK]]
  // CHECK: [[POSEDGE:%.+]] = comb.and [[EDGE]], [[CLOCK]]
  // CHECK: scf.if [[POSEDGE]] {
  // CHECK:   func.call @ConsumeI42([[A]])
  // CHECK: }
  hw.triggered posedge %clock(%a) : i42 {
  ^bb0(%arg: i42):
    func.call @ConsumeI42(%arg) : (i42) -> ()
  }
}

// CHECK-LABEL: arc.model @TriggeredCurrentTime
hw.module @TriggeredCurrentTime(in %clock: i1) {
  // CHECK: [[CTX:%.+]] = arc.as_context %arg0 : !arc.storage
  // CHECK: [[IN_CLOCK:%.+]] = arc.root_input "clock"
  // CHECK: [[CLOCK:%.+]] = arc.state_read [[IN_CLOCK]]
  // CHECK: [[OLD_CLOCK:%.+]] = arc.state_read
  // CHECK: arc.state_write
  // CHECK: [[EDGE:%.+]] = comb.xor [[OLD_CLOCK]], [[CLOCK]]
  // CHECK: [[POSEDGE:%.+]] = comb.and [[EDGE]], [[CLOCK]]
  // CHECK: scf.if [[POSEDGE]] {
  // CHECK:   [[TIME_INT:%.+]] = arc.current_time [[CTX]]
  // CHECK:   [[TIME:%.+]] = llhd.int_to_time [[TIME_INT]]
  // CHECK:   [[TIME_AS_INT:%.+]] = llhd.time_to_int [[TIME]]
  // CHECK:   func.call @ConsumeI64([[TIME_AS_INT]])
  // CHECK: }
  // CHECK-NOT: llhd.current_time
  hw.triggered posedge %clock {
    %0 = llhd.current_time
    %1 = llhd.time_to_int %0
    func.call @ConsumeI64(%1) : (i64) -> ()
  }
}

// Regression check on worklist producing false positive comb loop errors.
// CHECK-LABEL: @CombLoopRegression
hw.module @CombLoopRegression(in %clk: !seq.clock) {
  %0 = arc.state @CombLoopRegressionArc1(%3, %3) clock %clk latency 1 : (i1, i1) -> i1
  %1, %2 = arc.call @CombLoopRegressionArc2(%0) : (i1) -> (i1, i1)
  %3 = arc.call @CombLoopRegressionArc1(%1, %2) : (i1, i1) -> i1
}
arc.define @CombLoopRegressionArc1(%arg0: i1, %arg1: i1) -> i1 {
  arc.output %arg0 : i1
}
arc.define @CombLoopRegressionArc2(%arg0: i1) -> (i1, i1) {
  arc.output %arg0, %arg0 : i1, i1
}

// Regression check for invalid memory port lowering errors.
// CHECK-LABEL: arc.model @MemoryPortRegression
hw.module private @MemoryPortRegression(in %clock: !seq.clock, in %reset: i1, in %in: i3, out x: i3) {
  %0 = arc.memory <2 x i3, i1>
  %1 = arc.memory_read_port %0[%3] : <2 x i3, i1>
  arc.memory_write_port %0, @MemoryPortRegressionArc1(%3, %in) clock %clock latency 1 : <2 x i3, i1>, i1, i3
  %3 = arc.state @MemoryPortRegressionArc2(%reset) clock %clock latency 1 : (i1) -> i1
  %4 = arc.call @MemoryPortRegressionArc3(%1) : (i3) -> i3
  hw.output %4 : i3
}
arc.define @MemoryPortRegressionArc1(%arg0: i1, %arg1: i3) -> (i1, i3) {
  arc.output %arg0, %arg1 : i1, i3
}
arc.define @MemoryPortRegressionArc2(%arg0: i1) -> i1 {
  arc.output %arg0 : i1
}
arc.define @MemoryPortRegressionArc3(%arg0: i3) -> i3 {
  arc.output %arg0 : i3
}

// CHECK-LABEL: arc.model @LLHDTimeOps
// CHECK-SAME: io !hw.modty<input clock : !seq.clock, output t : i64>
hw.module @LLHDTimeOps(in %clock: !seq.clock, out t: i64) {
  // An llhd.current_time defined outside llhd.final, used inside it.
  // This tests the case where the time value is an "external operand".
  // Note: seq.initial has IsolatedFromAbove, so external llhd.current_time
  // values cannot be directly used inside. We only test this for llhd.final.
  %external_time = llhd.current_time

  // CHECK: [[CTX:%.+]] = arc.as_context %arg0 : !arc.storage
  // Phase::Initial - llhd.current_time used inside seq.initial.
  // During initialization, time is always 0.
  // CHECK: arc.initial {
  // CHECK:   %c0_i64 = hw.constant 0 : i64
  // CHECK:   [[ZERO_TIME:%.+]] = llhd.int_to_time %c0_i64
  // CHECK:   [[ZERO_TIME_INT:%.+]] = llhd.time_to_int [[ZERO_TIME]]
  // CHECK:   func.call @ConsumeI64([[ZERO_TIME_INT]])
  // CHECK: }
  seq.initial() {
    %4 = llhd.current_time
    %5 = llhd.time_to_int %4
    func.call @ConsumeI64(%5) : (i64) -> ()
  } : () -> ()

  // Phase::Final - llhd.current_time used inside llhd.final.
  // In final phase, we use arc.current_time to get the current time.
  // This tests both:
  // 1. llhd.current_time defined inside llhd.final
  // 2. llhd.current_time defined outside and used inside (llhd.final does NOT
  //    have IsolatedFromAbove, so external values can be used directly)
  // All llhd.current_time ops are pre-lowered before cloning other ops.
  // CHECK: arc.final {
  // CHECK:   [[OUT_INT1:%.+]] = arc.current_time [[CTX]]
  // CHECK:   [[OUT_TIME:%.+]] = llhd.int_to_time [[OUT_INT1]]
  // CHECK:   [[IN_INT1:%.+]] = arc.current_time [[CTX]]
  // CHECK:   [[IN_TIME:%.+]] = llhd.int_to_time [[IN_INT1]]
  // CHECK:   [[OUT_INT2:%.+]] = llhd.time_to_int [[OUT_TIME]]
  // CHECK:   func.call @ConsumeI64([[OUT_INT2]]) {out}
  // CHECK:   [[IN_INT2:%.+]] = llhd.time_to_int [[IN_TIME]]
  // CHECK:   func.call @ConsumeI64([[IN_INT2]]) {in}
  // CHECK: }
  llhd.final {
    // Use llhd.current_time defined outside llhd.final
    %7 = llhd.time_to_int %external_time
    func.call @ConsumeI64(%7) {out} : (i64) -> ()
    // Use llhd.current_time defined inside llhd.final
    %8 = llhd.current_time
    %9 = llhd.time_to_int %8
    func.call @ConsumeI64(%9) {in} : (i64) -> ()
    llhd.halt
  }

  // Phase::New - llhd.current_time used directly in module body.
  // CHECK: [[TIME_INT_NEW:%.+]] = arc.current_time [[CTX]]
  // CHECK: [[TIME_NEW:%.+]] = llhd.int_to_time [[TIME_INT_NEW]]
  %0 = llhd.current_time
  %1 = llhd.time_to_int %0

  // Phase::Old - llhd.current_time used as data input to a state.
  // CHECK: [[TIME_INT_OLD:%.+]] = arc.current_time [[CTX]]
  // CHECK: [[TIME_OLD:%.+]] = llhd.int_to_time [[TIME_INT_OLD]]
  // CHECK: [[TIME_OLD_INT:%.+]] = llhd.time_to_int [[TIME_OLD]]
  // CHECK: arc.call @IdI64Arc([[TIME_OLD_INT]])
  %2 = llhd.current_time
  %3 = llhd.time_to_int %2
  %q0 = arc.state @IdI64Arc(%3) clock %clock latency 1 : (i64) -> i64

  // Write the output from Phase::New.
  // CHECK: [[TIME_OUT:%.+]] = llhd.time_to_int [[TIME_NEW]]
  // CHECK: arc.state_write %out_t = [[TIME_OUT]]

  hw.output %1 : i64
}

// CHECK-LABEL: arc.model @TestSimToArcTerminateSuccess
// CHECK-SAME: io !hw.modty<input clock : !seq.clock, input cond : i1>
hw.module @TestSimToArcTerminateSuccess(in %clock: !seq.clock, in %cond: i1) {
  // CHECK: %[[CTX:.+]] = arc.as_context %arg0 : !arc.storage
  // CHECK: %[[IN_CLK:.*]] = arc.root_input "clock"
  // CHECK: %[[IN_COND:.*]] = arc.root_input "cond"
  // CHECK: %[[LAST_CLK_PTR:.*]] = arc.alloc_state %arg0
  
  // CHECK: %[[CLK_VAL:.*]] = arc.state_read %[[IN_CLK]] : <!seq.clock>
  // CHECK: %[[CURR_CLK:.*]] = seq.from_clock %[[CLK_VAL]]

  // CHECK: %[[LAST_CLK_VAL:.*]] = arc.state_read %[[LAST_CLK_PTR]] : <i1>
  // CHECK: arc.state_write %[[LAST_CLK_PTR]] = %[[CURR_CLK]] : <i1>

  // CHECK: %[[EDGE_XOR:.*]] = comb.xor %[[LAST_CLK_VAL]], %[[CURR_CLK]] : i1
  // CHECK: %[[POSEDGE:.*]] = comb.and %[[EDGE_XOR]], %[[CURR_CLK]] : i1

  // CHECK: scf.if %[[POSEDGE]] {
  // CHECK:   %[[COND_VAL:.*]] = arc.state_read %[[IN_COND]] : <i1>
  // CHECK:   scf.if %[[COND_VAL]] {
  // CHECK:     arc.terminate %[[CTX]], true
  // CHECK:   }
  // CHECK: }
  
  sim.clocked_terminate %clock, %cond, success, verbose
}

// CHECK-LABEL: arc.model @TestSimToArcTerminateFailure
// CHECK-SAME: io !hw.modty<input clock : !seq.clock, input cond : i1>
hw.module @TestSimToArcTerminateFailure(in %clock: !seq.clock, in %cond: i1) {
  // CHECK: [[CTX:%.+]] = arc.as_context %arg0 : !arc.storage
  // CHECK: %[[IN_CLK:.*]] = arc.root_input "clock"
  // CHECK: %[[IN_COND:.*]] = arc.root_input "cond"
  // CHECK: %[[LAST_CLK_PTR:.*]] = arc.alloc_state %arg0
  
  // CHECK: %[[CLK_VAL:.*]] = arc.state_read %[[IN_CLK]] : <!seq.clock>
  // CHECK: %[[CURR_CLK:.*]] = seq.from_clock %[[CLK_VAL]]

  // CHECK: %[[LAST_CLK_VAL:.*]] = arc.state_read %[[LAST_CLK_PTR]] : <i1>
  // CHECK: arc.state_write %[[LAST_CLK_PTR]] = %[[CURR_CLK]] : <i1>

  // CHECK: %[[EDGE_XOR:.*]] = comb.xor %[[LAST_CLK_VAL]], %[[CURR_CLK]] : i1
  // CHECK: %[[POSEDGE:.*]] = comb.and %[[EDGE_XOR]], %[[CURR_CLK]] : i1

  // CHECK: scf.if %[[POSEDGE]] {
  // CHECK:   %[[COND_VAL:.*]] = arc.state_read %[[IN_COND]] : <i1>
  // CHECK:   scf.if %[[COND_VAL]] {
  // CHECK:     arc.terminate [[CTX]], false
  // CHECK:   }
  // CHECK: }
  
  sim.clocked_terminate %clock, %cond, failure, verbose
}

// CHECK-LABEL: arc.model @CoroutineSensitiveInstance
hw.module @CoroutineSensitiveInstance(in %in: i42, out o: i42) {
  // CHECK: [[CTX:%.+]] = arc.as_context %arg0 : !arc.storage
  // CHECK-DAG: [[PC:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!arc.coroutine_pc<@DummyCoroutine>>
  // CHECK-DAG: [[STATE:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!arc.coroutine_state<@DummyCoroutine>>
  // CHECK-DAG: [[WAKEUP:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i64>
  // CHECK-DAG: [[RESULT:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i42>
  // CHECK-DAG: [[MASK:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i1>
  // CHECK-DAG: [[PREV:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i42>

  // CHECK: [[ARG:%.+]] = arc.state_read %in_in : <i42>
  // CHECK: [[MASKVAL:%.+]] = arc.state_read [[MASK]] : <i1>
  // CHECK: [[PREVVAL:%.+]] = arc.state_read [[PREV]] : <i42>
  // CHECK: arc.state_write [[PREV]] = [[ARG]] : <i42>
  // CHECK: [[CHANGED:%.+]] = comb.icmp ne [[ARG]], [[PREVVAL]] : i42
  // CHECK: [[BIT:%.+]] = comb.extract [[MASKVAL]] from 0 : (i1) -> i1
  // CHECK: [[MASKED:%.+]] = comb.and [[CHANGED]], [[BIT]] : i1
  // CHECK: [[ANYCHANGE:%.+]] = comb.or {{%.+}}, [[MASKED]] : i1
  // CHECK: [[NOW:%.+]] = arc.current_time [[CTX]]
  // CHECK: [[WK:%.+]] = arc.state_read [[WAKEUP]] : <i64>
  // CHECK: [[TIMEREADY:%.+]] = comb.icmp uge [[NOW]], [[WK]] : i64
  // CHECK: [[READY:%.+]] = comb.or [[TIMEREADY]], [[ANYCHANGE]] : i1
  // CHECK: scf.if [[READY]] {
  // CHECK:   [[OLDSTATE:%.+]] = arc.state_read [[STATE]] : <!arc.coroutine_state<@DummyCoroutine>>
  // CHECK:   [[OLDPC:%.+]] = arc.state_read [[PC]] : <!arc.coroutine_pc<@DummyCoroutine>>
  // CHECK:   [[RS:%.+]], [[RPC:%.+]], [[RES:%.+]]:3 = arc.coroutine.call @DummyCoroutine([[OLDSTATE]], [[OLDPC]], [[ARG]])
  // CHECK:   [[ISHALT:%.+]] = arc.coroutine.pc_is_halt [[RPC]]
  // CHECK:   [[ISRET:%.+]] = arc.coroutine.pc_is_return [[RPC]]
  // CHECK:   [[DONE:%.+]] = comb.or [[ISHALT]], [[ISRET]] : i1
  // CHECK:   [[NEVER:%.+]] = hw.constant -1 : i64
  // CHECK:   [[WKEFF:%.+]] = comb.mux [[DONE]], [[NEVER]], [[RES]]#2 : i64
  // CHECK:   arc.state_write [[STATE]] = [[RS]] : <!arc.coroutine_state<@DummyCoroutine>>
  // CHECK:   arc.state_write [[PC]] = [[RPC]] : <!arc.coroutine_pc<@DummyCoroutine>>
  // CHECK:   arc.state_write [[WAKEUP]] = [[WKEFF]] : <i64>
  // CHECK:   arc.state_write [[MASK]] = [[RES]]#1 : <i1>
  // CHECK:   arc.state_write [[RESULT]] = [[RES]]#0 : <i42>
  // CHECK: }

  // CHECK: [[CUR:%.+]] = arc.state_read [[WAKEUP]] : <i64>
  // CHECK: [[NEXT:%.+]] = arc.get_next_wakeup [[CTX]]
  // CHECK: [[MIN:%.+]] = arith.minui [[CUR]], [[NEXT]] : i64
  // CHECK: arc.set_next_wakeup [[CTX]], [[MIN]]
  %0 = arc.coroutine.instance @DummyCoroutine(%in) sensitive [true] : (i42) -> i42

  // CHECK: [[OUT:%.+]] = arc.state_read [[RESULT]] : <i42>
  // CHECK: func.call @ConsumeI42([[OUT]])
  func.call @ConsumeI42(%0) : (i42) -> ()

  // CHECK: [[OUT2:%.+]] = arc.state_read [[RESULT]] : <i42>
  // CHECK: arc.state_write %out_o = [[OUT2]] : <i42>
  hw.output %0 : i42
}

// CHECK-LABEL: arc.model @CoroutineInsensitiveInstance
hw.module @CoroutineInsensitiveInstance(in %in: i42, out o: i42) {
  // Allocate i42 result but not previous value
  // CHECK:     arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i42>
  // CHECK-NOT: arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i42>

  // CHECK: [[FALSE:%.+]] = hw.constant false
  // CHECK: [[READY:%.+]] = comb.or %{{.+}}, [[FALSE]] : i1
  // CHECK: scf.if [[READY]] {
  // CHECK:   arc.coroutine.call @DummyCoroutine
  // CHECK: }

  %0 = arc.coroutine.instance @DummyCoroutine(%in) sensitive [false] : (i42) -> i42

  func.call @ConsumeI42(%0) : (i42) -> ()
  hw.output %0 : i42
}

arc.coroutine.define @DummyCoroutine(%arg: i42) -> (i42, i1, i64) {
  %false = hw.constant 0 : i1
  %never = hw.constant -1 : i64
  arc.coroutine.halt %arg, %false, %never : i42, i1, i64
}

// CHECK-LABEL: arc.model @BasicSignals
hw.module @BasicSignals(in %a : i8, in %en : i1, out o : i8, out p : i8) {
  %c0 = hw.constant 0 : i8
  %s = llhd.sig name "s" %c0 : <i8>
  llhd.assign %s, %a : i8
  %x = llhd.prb %s : i8
  %t = llhd.sig : <i8>
  llhd.assign %t, %x if %en : i8
  %y = llhd.prb %t : i8
  hw.output %x, %y : i8, i8
  // CHECK:      [[S:%.+]] = arc.alloc_state %arg0 {name = "s"}
  // CHECK:      [[T:%.+]] = arc.alloc_state %arg0
  // CHECK:      arc.initial {
  // CHECK-NEXT:   [[C0:%.+]] = hw.constant 0 : i8
  // CHECK-NEXT:   arc.state_write [[S]] = [[C0]]
  // CHECK:      [[A:%.+]] = arc.state_read %in_a
  // CHECK-NEXT: arc.state_write [[S]] = [[A]]
  // CHECK:      [[X:%.+]] = arc.state_read [[S]]
  // CHECK:      [[EN:%.+]] = arc.state_read %in_en
  // CHECK-NEXT: scf.if [[EN]] {
  // CHECK-NEXT:   arc.state_write [[T]] = [[X]]
  // CHECK-NEXT: }
  // CHECK:      [[X2:%.+]] = arc.state_read [[S]]
  // CHECK:      [[Y:%.+]] = arc.state_read [[T]]
  // CHECK:      arc.state_write %out_o = [[X2]]
  // CHECK:      arc.state_write %out_p = [[Y]]
}

// A probe ordered before an assign in the source still reads the value after
// the assign has been lowered.
// CHECK-LABEL: arc.model @ProbeBeforeAssign
hw.module @ProbeBeforeAssign(in %a : i8, out o : i8) {
  %c0 = hw.constant 0 : i8
  %s = llhd.sig %c0 : <i8>
  %x = llhd.prb %s : i8
  llhd.assign %s, %a : i8
  hw.output %x : i8
  // CHECK:      [[S:%.+]] = arc.alloc_state %arg0 {name = "s"}
  // CHECK:      [[A:%.+]] = arc.state_read %in_a
  // CHECK-NEXT: arc.state_write [[S]] = [[A]]
  // CHECK-NEXT: [[X:%.+]] = arc.state_read [[S]]
  // CHECK-NEXT: arc.state_write %out_o = [[X]]
}

// Every probe depends on all assigns, including conditional ones, but probes
// don't depend on each other.
// CHECK-LABEL: arc.model @TwoAssignsTwoProbes
hw.module @TwoAssignsTwoProbes(in %a : i8, in %b : i8, in %en : i1, out o : i8, out p : i8) {
  %c0 = hw.constant 0 : i8
  %s = llhd.sig %c0 : <i8>
  %x = llhd.prb %s : i8
  llhd.assign %s, %a : i8
  llhd.assign %s, %b if %en : i8
  %y = llhd.prb %s : i8
  hw.output %x, %y : i8, i8
  // CHECK:      [[S:%.+]] = arc.alloc_state %arg0 {name = "s"}
  // CHECK:      [[A:%.+]] = arc.state_read %in_a
  // CHECK-NEXT: arc.state_write [[S]] = [[A]]
  // CHECK-DAG:  [[B:%.+]] = arc.state_read %in_b
  // CHECK-DAG:  [[EN:%.+]] = arc.state_read %in_en
  // CHECK:      scf.if [[EN]] {
  // CHECK-NEXT:   arc.state_write [[S]] = [[B]]
  // CHECK-NEXT: }
  // CHECK-NEXT: [[X:%.+]] = arc.state_read [[S]]
  // CHECK-NEXT: [[Y:%.+]] = arc.state_read [[S]]
  // CHECK-NEXT: arc.state_write %out_o = [[X]]
  // CHECK-NEXT: arc.state_write %out_p = [[Y]]
}

// A signal that is only probed has no assigns to wait for.
// CHECK-LABEL: arc.model @ProbeOnlyNoAssign
hw.module @ProbeOnlyNoAssign(out o : i8) {
  %c0 = hw.constant 0 : i8
  %s = llhd.sig %c0 : <i8>
  %x = llhd.prb %s : i8
  hw.output %x : i8
  // CHECK:      [[S:%.+]] = arc.alloc_state %arg0 {name = "s"}
  // CHECK:      [[X:%.+]] = arc.state_read [[S]]
  // CHECK-NEXT: arc.state_write %out_o = [[X]]
}

// The value computation feeding an assign is lowered before the assign, which
// in turn is lowered before logic consuming the probe.
// CHECK-LABEL: arc.model @AssignComputedValue
hw.module @AssignComputedValue(in %a : i8, in %b : i8, out o : i8) {
  %c0 = hw.constant 0 : i8
  %s = llhd.sig %c0 : <i8>
  %sum = comb.add %a, %b : i8
  llhd.assign %s, %sum : i8
  %x = llhd.prb %s : i8
  %r = comb.xor %x, %a : i8
  hw.output %r : i8
  // CHECK:      [[S:%.+]] = arc.alloc_state %arg0 {name = "s"}
  // CHECK:      [[A:%.+]] = arc.state_read %in_a
  // CHECK:      [[B:%.+]] = arc.state_read %in_b
  // CHECK:      [[SUM:%.+]] = comb.add [[A]], [[B]]
  // CHECK-NEXT: arc.state_write [[S]] = [[SUM]]
  // CHECK:      [[X:%.+]] = arc.state_read [[S]]
  // CHECK:      [[R:%.+]] = comb.xor [[X]],
  // CHECK-NEXT: arc.state_write %out_o = [[R]]
}

// A signal's initial value that needs computing is lowered inside the initial
// block before being written to the signal's storage.
// CHECK-LABEL: arc.model @SignalComputedInit
hw.module @SignalComputedInit(out o : i8) {
  %c1 = hw.constant 1 : i8
  %c2 = hw.constant 2 : i8
  %init = comb.add %c1, %c2 : i8
  %s = llhd.sig %init : <i8>
  %x = llhd.prb %s : i8
  hw.output %x : i8
  // CHECK:      [[S:%.+]] = arc.alloc_state %arg0 {name = "s"}
  // CHECK:      arc.initial {
  // CHECK-NEXT:   [[C1:%.+]] = hw.constant 1 : i8
  // CHECK-NEXT:   [[C2:%.+]] = hw.constant 2 : i8
  // CHECK-NEXT:   [[INIT:%.+]] = comb.add [[C1]], [[C2]]
  // CHECK-NEXT:   arc.state_write [[S]] = [[INIT]]
  // CHECK-NEXT: }
  // CHECK:      [[X:%.+]] = arc.state_read [[S]]
  // CHECK-NEXT: arc.state_write %out_o = [[X]]
}

// A fixed-point body is lowered once into the condition of an scf.while. Its
// yielded feedback values are compared against the current iteration arguments
// and passed through the loop until both are stable.
// CHECK-LABEL: arc.model @FixedPoint
// CHECK: %[[INPUT:.+]] = arc.state_read %in_input : <i8>
// CHECK: %[[LOOP:.+]]:3 = scf.while (%[[ARG0:.+]] = %{{.+}}, %[[ARG1:.+]] = %{{.+}}) : (i8, i8) -> (i8, i8, i8) {
// CHECK:   %[[NEXT0:.+]] = comb.add %[[ARG1]], %[[INPUT]] : i8
// CHECK:   %[[NEXT1:.+]] = comb.xor %[[ARG0]], %[[INPUT]] : i8
// CHECK:   %[[CHANGED0:.+]] = comb.icmp ne %[[ARG0]], %[[NEXT0]] : i8
// CHECK:   %[[CHANGED1:.+]] = comb.icmp ne %[[ARG1]], %[[NEXT1]] : i8
// CHECK:   scf.condition(%{{.+}}) %[[NEXT0]], %[[NEXT1]], %[[INPUT]] : i8, i8, i8
// CHECK: } do {
// CHECK: ^bb0(%[[AFTER0:.+]]: i8, %[[AFTER1:.+]]: i8, %{{.+}}: i8):
// CHECK:   scf.yield %[[AFTER0]], %[[AFTER1]] : i8, i8
// CHECK: }
// CHECK: arc.state_write %out_first = %[[LOOP]]#0 : <i8>
// CHECK: arc.state_write %out_second = %[[LOOP]]#1 : <i8>
// CHECK: arc.state_write %out_captured = %[[LOOP]]#2 : <i8>
hw.module @FixedPoint(in %input: i8, out first: i8, out second: i8, out captured: i8) {
  %zero = hw.constant 0 : i8
  %first, %second, %captured = arc.fixed_point iter_args(%zero, %zero) inputs(%input) : (i8, i8, i8) -> (i8, i8, i8) {
  ^bb0(%previous_first: i8, %previous_second: i8, %captured_input: i8):
    %next_first = comb.add %previous_second, %captured_input : i8
    %next_second = comb.xor %previous_first, %captured_input : i8
    arc.output %next_first, %next_second, %captured_input : i8, i8, i8
  }
  hw.output %first, %second, %captured : i8, i8, i8
}

// A register samples the signal's old value, even when the fixed-point region
// captures another register's new value. Read the feedback before evaluating
// the region, and use that snapshot as the destination register's input.
// CHECK-LABEL: arc.model @RegisterToFixedPointToRegister
// CHECK: %[[SIGNAL:.+]] = arc.alloc_state %arg0 {name = "signal"}
// CHECK: %[[A:.+]] = arc.alloc_state %arg0 {name = "a"}
// CHECK: %[[B:.+]] = arc.alloc_state %arg0 {name = "b"}
// CHECK: %[[OLD:.+]] = arc.state_read %[[SIGNAL]] : <i8>
// CHECK-NOT: scf.while
// CHECK: %[[SAMPLED:.+]] = arc.call @IdI8(%[[OLD]]) : (i8) -> i8
// CHECK-NEXT: arc.state_write %[[B]] = %[[SAMPLED]] : <i8>
// CHECK: %[[NEW_A:.+]] = arc.state_read %[[A]] : <i8>
// CHECK: %[[LOOP:.+]] = scf.while
// CHECK: scf.condition(%{{.+}}) %[[NEW_A]] : i8
// CHECK: arc.state_write %[[SIGNAL]] = %[[LOOP]] : <i8>
hw.module @RegisterToFixedPointToRegister(in %clock: !seq.clock, in %input: i8, out a: i8, out b: i8, out settled: i8) {
  %zero = hw.constant 0 : i8
  %delay = llhd.constant_time <0ns, 0d>
  %signal = llhd.sig %zero : <i8>
  %a = arc.state @IdI8(%input) clock %clock latency 1 {names = ["a"]} : (i8) -> i8
  %old = llhd.prb %signal : i8
  %settled = arc.fixed_point iter_args(%old) inputs(%a) : (i8, i8) -> i8 {
  ^bb0(%previous: i8, %new_a: i8):
    arc.output %new_a : i8
  }
  %b = arc.state @IdI8(%settled) clock %clock latency 1 {names = ["b"]} : (i8) -> i8
  llhd.drv %signal, %settled after %delay : i8
  hw.output %a, %b, %settled : i8, i8, i8
}

// Old-phase reads must also work after the new result has been computed and
// committed to signal storage.
// CHECK-LABEL: arc.model @FixedPointBeforeRegister
// CHECK: %[[SIGNAL:.+]] = arc.alloc_state %arg0 {name = "signal"}
// CHECK: %[[OLD:.+]] = arc.state_read %[[SIGNAL]] : <i8>
// CHECK: %[[LOOP:.+]] = scf.while
// CHECK: arc.state_write %[[SIGNAL]] = %[[LOOP]] : <i8>
// CHECK: arc.call @IdI8(%[[OLD]]) : (i8) -> i8
hw.module @FixedPointBeforeRegister(in %clock: !seq.clock, in %input: i8, out b: i8) {
  %zero = hw.constant 0 : i8
  %delay = llhd.constant_time <0ns, 0d>
  %signal = llhd.sig %zero : <i8>
  %old = llhd.prb %signal : i8
  %settled = arc.fixed_point iter_args(%old) inputs(%input) : (i8, i8) -> i8 {
  ^bb0(%previous: i8, %input_arg: i8):
    arc.output %input_arg : i8
  }
  llhd.drv %signal, %settled after %delay : i8
  %b = arc.state @IdI8(%settled) clock %clock latency 1 {names = ["b"]} : (i8) -> i8
  hw.output %b : i8
}

// The register breaks the dependency between the old feedback value and the
// region's new capture. This is a sequential loop, not a combinational loop.
// CHECK-LABEL: arc.model @RegisterFixedPointSelfFeedback
// CHECK: %[[SIGNAL:.+]] = arc.alloc_state %arg0 {name = "signal"}
// CHECK: %[[A:.+]] = arc.alloc_state %arg0 {name = "a"}
// CHECK: %[[OLD:.+]] = arc.state_read %[[SIGNAL]] : <i8>
// CHECK-NOT: scf.while
// CHECK: %[[SAMPLED:.+]] = arc.call @IdI8(%[[OLD]]) : (i8) -> i8
// CHECK-NEXT: arc.state_write %[[A]] = %[[SAMPLED]] : <i8>
// CHECK: %[[NEW_A:.+]] = arc.state_read %[[A]] : <i8>
// CHECK: scf.while
// CHECK: comb.add %[[NEW_A]], %{{.+}} : i8
hw.module @RegisterFixedPointSelfFeedback(in %clock: !seq.clock, out a: i8, out settled: i8) {
  %zero = hw.constant 0 : i8
  %delay = llhd.constant_time <0ns, 0d>
  %signal = llhd.sig %zero : <i8>
  %old = llhd.prb %signal : i8
  %settled = arc.fixed_point iter_args(%old) inputs(%a) : (i8, i8) -> i8 {
  ^bb0(%previous: i8, %new_a: i8):
    %one = hw.constant 1 : i8
    %next = comb.add %new_a, %one : i8
    arc.output %next : i8
  }
  llhd.drv %signal, %settled after %delay : i8
  %a = arc.state @IdI8(%settled) clock %clock latency 1 {names = ["a"]} : (i8) -> i8
  hw.output %a, %settled : i8, i8
}

// An old-only use must neither evaluate the body nor request its new captures.
// Sample the second feedback result to check that initials are matched by index.
// CHECK-LABEL: arc.model @FixedPointOldOnly
// CHECK-NOT: scf.while
// CHECK: %[[SEVEN:.+]] = hw.constant 7 : i8
// CHECK-NOT: scf.while
// CHECK: arc.call @IdI8(%[[SEVEN]]) : (i8) -> i8
// CHECK-NOT: scf.while
hw.module @FixedPointOldOnly(in %clock: !seq.clock, out q: i8) {
  %two = hw.constant 2 : i8
  %seven = hw.constant 7 : i8
  %first, %second = arc.fixed_point iter_args(%two, %seven) inputs(%q) : (i8, i8, i8) -> (i8, i8) {
  ^bb0(%previous_first: i8, %previous_second: i8, %new_q: i8):
    arc.output %previous_second, %previous_first : i8, i8
  }
  %q = arc.state @IdI8(%second) clock %clock latency 1 : (i8) -> i8
  hw.output %q : i8
}

// CHECK-LABEL: arc.model @LLHDSignalInitial
hw.module @LLHDSignalInitial() {
  // CHECK: %[[SIGNAL:.*]] = arc.alloc_state %arg0{{.*}} : (!arc.storage) -> !arc.state<i15>
  // CHECK: arc.initial {
  // CHECK: %[[INIT:.*]] = hw.constant 42 : i15
  // CHECK: arc.state_write %[[SIGNAL]] = %[[INIT]] : <i15>
  %init = hw.constant 42 : i15
  %signal = llhd.sig %init : <i15>
}

// CHECK-LABEL: arc.model @LLHDSignalReadWrite
hw.module @LLHDSignalReadWrite(out before: i1, out after: i1) {
  // CHECK: %[[SIGNAL:.*]] = arc.alloc_state %arg0{{.*}} : (!arc.storage) -> !arc.state<i1>
  // CHECK: arc.initial {
  // CHECK: %[[FALSE:.*]] = hw.constant false
  // CHECK: arc.state_write %[[SIGNAL]] = %[[FALSE]] : <i1>
  // CHECK: %[[TRUE:.*]] = hw.constant true
  // CHECK: arc.state_write %[[SIGNAL]] = %[[TRUE]] : <i1>
  // CHECK: %[[BEFORE:.*]] = arc.state_read %[[SIGNAL]] : <i1>
  // CHECK: %[[AFTER:.*]] = arc.state_read %[[SIGNAL]] : <i1>
  // CHECK: arc.state_write %out_before = %[[BEFORE]] : <i1>
  // CHECK: arc.state_write %out_after = %[[AFTER]] : <i1>
  %false = hw.constant false
  %true = hw.constant true
  %signal = llhd.sig %false : <i1>
  %before = llhd.prb %signal : i1
  llhd.assign %signal, %true : i1
  %after = llhd.prb %signal : i1
  hw.output %before, %after : i1, i1
}

// CHECK-LABEL: arc.model @LLHDSignalEnabledDrive
// CHECK: %[[SIGNAL:.*]] = arc.alloc_state %arg0{{.*}} : (!arc.storage) -> !arc.state<i1>
// CHECK: %[[ENABLE:.*]] = arc.state_read %in_en : <i1>
// CHECK: scf.if %[[ENABLE]] {
// CHECK:   arc.state_write %[[SIGNAL]] = %{{.*}} : <i1>
// CHECK: }
hw.module @LLHDSignalEnabledDrive(in %en: i1) {
  %false = hw.constant false
  %true = hw.constant true
  %zero = llhd.constant_time <0fs, 0d>
  %signal = llhd.sig %false : <i1>
  llhd.drv %signal, %true after %zero if %en : i1
}

// CHECK-LABEL: arc.model @LLHDSignalProbeOldValue
// CHECK: %[[SIGNAL:.*]] = arc.alloc_state %arg0{{.*}} : (!arc.storage) -> !arc.state<i42>
// CHECK: %[[Q:.*]] = arc.alloc_state %arg0 {name = "q"} : (!arc.storage) -> !arc.state<i42>
// CHECK: %[[OLD:.*]] = arc.state_read %[[SIGNAL]] : <i42>
// CHECK-NEXT: arc.state_write %[[SIGNAL]] = %{{.*}} : <i42>
// CHECK: scf.if {{.*}} {
// CHECK:   %{{.*}} = arc.call @IdI42Arc(%[[OLD]]) : (i42) -> i42
// CHECK:   arc.state_write %[[Q]] = %{{.*}} : <i42>
hw.module @LLHDSignalProbeOldValue(in %clock: !seq.clock) {
  %old = hw.constant 0 : i42
  %new = hw.constant 42 : i42
  %signal = llhd.sig %old : <i42>
  llhd.assign %signal, %new : i42
  %probe = llhd.prb %signal : i42
  %q = arc.state @IdI42Arc(%probe) clock %clock latency 1 {names = ["q"]} : (i42) -> i42
}

// A reader appearing before both writers must see the entire assignment chain.
// CHECK-LABEL: arc.model @LLHDSignalDependencyChain
// CHECK: %[[A:.*]] = arc.alloc_state %arg0 {name = "a"} : (!arc.storage) -> !arc.state<i8>
// CHECK: %[[B:.*]] = arc.alloc_state %arg0 {name = "b"} : (!arc.storage) -> !arc.state<i8>
// CHECK: arc.state_write %[[A]] = %{{.*}} : <i8>
// CHECK: arc.state_write %[[B]] = %{{.*}} : <i8>
// CHECK: %[[VALUE:.*]] = arc.state_read %in_value : <i8>
// CHECK: arc.state_write %[[A]] = %[[VALUE]] : <i8>
// CHECK: %[[READ_A:.*]] = arc.state_read %[[A]] : <i8>
// CHECK: arc.state_write %[[B]] = %[[READ_A]] : <i8>
// CHECK: %[[READ_B:.*]] = arc.state_read %[[B]] : <i8>
// CHECK: arc.state_write %out_out = %[[READ_B]] : <i8>
hw.module @LLHDSignalDependencyChain(in %value: i8, out out: i8) {
  %init = hw.constant 0 : i8
  %zero = llhd.constant_time <0fs, 0d>
  %a = llhd.sig %init : <i8>
  %b = llhd.sig %init : <i8>
  %read_b = llhd.prb %b : i8
  %read_a = llhd.prb %a : i8
  llhd.drv %b, %read_a after %zero : i8
  llhd.assign %a, %value : i8
  hw.output %read_b : i8
}

// Dependencies also include conditional writers, even if their enable is false
// during a particular evaluation.
// CHECK-LABEL: arc.model @LLHDSignalConditionalDependency
// CHECK: %[[SIGNAL:.*]] = arc.alloc_state %arg0{{.*}} : (!arc.storage) -> !arc.state<i8>
// CHECK: %[[ENABLE:.*]] = arc.state_read %in_en : <i1>
// CHECK: scf.if %[[ENABLE]] {
// CHECK:   arc.state_write %[[SIGNAL]] = %{{.*}} : <i8>
// CHECK: }
// CHECK: %[[READ:.*]] = arc.state_read %[[SIGNAL]] : <i8>
// CHECK: func.call @ConsumeI8(%[[READ]]) : (i8) -> ()
hw.module @LLHDSignalConditionalDependency(in %value: i8, in %en: i1) {
  %init = hw.constant 0 : i8
  %signal = llhd.sig %init : <i8>
  %read = llhd.prb %signal : i8
  func.call @ConsumeI8(%read) : (i8) -> ()
  llhd.assign %signal, %value if %en : i8
}

func.func private @ConsumeI8(i8)

// Scheduling a probe must also schedule the coroutine supplying the drive.
// CHECK-LABEL: arc.model @LLHDSignalCoroutineDependency
// CHECK: %[[SIGNAL:.*]] = arc.alloc_state %arg0{{.*}} : (!arc.storage) -> !arc.state<i42>
// CHECK: arc.coroutine.call @DummyCoroutine
// CHECK: arc.state_write %[[SIGNAL]] = %{{.*}} : <i42>
// CHECK: %[[READ:.*]] = arc.state_read %[[SIGNAL]] : <i42>
// CHECK: arc.coroutine.call @DummyCoroutine(%{{.*}}, %{{.*}}, %[[READ]])
hw.module @LLHDSignalCoroutineDependency(in %value: i42) {
  %init = hw.constant 0 : i42
  %signal = llhd.sig %init : <i42>
  %read = llhd.prb %signal : i42
  %consumer = arc.coroutine.instance @DummyCoroutine(%read) sensitive [true] : (i42) -> i42
  %producer = arc.coroutine.instance @DummyCoroutine(%value) sensitive [true] : (i42) -> i42
  llhd.assign %signal, %producer : i42
}