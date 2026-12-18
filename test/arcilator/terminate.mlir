// RUN: arcilator %s --run --jit-entry=Finish_main | FileCheck %s --check-prefix=FINISH --match-full-lines
// RUN: arcilator %s --run --jit-entry=Finish_main --jit-vcd-file=%t.vcd > /dev/null
// RUN: FileCheck %s --check-prefix=VCD --input-file=%t.vcd
// RUN: not arcilator %s --run --jit-entry=Fatal_main | FileCheck %s --check-prefix=FATAL --match-full-lines
// RUN: arcilator %s --run --jit-entry=FinishInFinal_main | FileCheck %s --check-prefix=FINAL --match-full-lines
// RUN: not arcilator %s --run --jit-entry=FatalThenFinish_main | FileCheck %s --check-prefix=STICKY --match-full-lines
// RUN: arcilator %s --run --jit-entry=Clocked_main | FileCheck %s --check-prefix=CLOCKED --match-full-lines
// REQUIRES: arcilator-jit

// Print a message with a counter value.
func.func private @tick(%i: i32) {
  %0 = sim.fmt.literal "tick "
  %1 = sim.fmt.dec %i specifierWidth 0 : i32
  %2 = sim.fmt.literal "\0A"
  %3 = sim.fmt.concat (%0, %1, %2)
  sim.proc.print %3
  return
}

// Terminate the simulation from within a nested function once the counter
// reaches 3. Code after the termination must not run.
func.func private @finishAt3(%i: i32) {
  %c3 = hw.constant 3 : i32
  %done = comb.icmp eq %i, %c3 : i32
  cf.cond_br %done, ^finish, ^continue
^finish:
  %0 = sim.fmt.literal "finish\0A"
  sim.proc.print %0
  sim.terminate success, quiet
  %1 = sim.fmt.literal "after finish\0A"
  sim.proc.print %1
  ub.unreachable
^continue:
  return
}

func.func private @fatalAt2(%i: i32) {
  %c2 = hw.constant 2 : i32
  %done = comb.icmp eq %i, %c2 : i32
  cf.cond_br %done, ^fatal, ^continue
^fatal:
  %0 = sim.fmt.literal "fatal\0A"
  sim.proc.print %0
  sim.terminate failure, quiet
  %1 = sim.fmt.literal "after fatal\0A"
  sim.proc.print %1
  ub.unreachable
^continue:
  return
}

// FINISH:      tick 0
// FINISH-NEXT: tick 1
// FINISH-NEXT: tick 2
// FINISH-NEXT: tick 3
// FINISH-NEXT: finish
// FINISH-NEXT: final 1
// FINISH-NEXT: final 2
// FINISH-NOT:  {{.+}}

// The trace ends at the time of termination.
// VCD:      #25
// VCD:      #30
// VCD-NOT:  #35
hw.module @Finish(out clk: i1, out count: i32) {
  %false = hw.constant false
  %true = hw.constant true
  %c0 = hw.constant 0 : i32
  %c1 = hw.constant 1 : i32
  %d5 = llhd.constant_time <5fs, 0d>
  %d10 = llhd.constant_time <10fs, 0d>
  %clk = llhd.process -> i1 {
    cf.br ^loop(%false : i1)
  ^loop(%v: i1):
    %n = comb.xor %v, %true : i1
    llhd.wait yield (%n : i1), delay %d5, ^loop(%n : i1)
  }
  %count = llhd.process -> i32 {
    cf.br ^loop(%c0 : i32)
  ^loop(%i: i32):
    func.call @tick(%i) : (i32) -> ()
    func.call @finishAt3(%i) : (i32) -> ()
    %n = comb.add %i, %c1 : i32
    llhd.wait yield (%n : i32), delay %d10, ^loop(%n : i32)
  }
  llhd.final {
    %0 = sim.fmt.literal "final 1\0A"
    sim.proc.print %0
    llhd.halt
  }
  llhd.final {
    %0 = sim.fmt.literal "final 2\0A"
    sim.proc.print %0
    llhd.halt
  }
  hw.output %clk, %count : i1, i32
}

// FATAL:      tick 0
// FATAL-NEXT: tick 1
// FATAL-NEXT: tick 2
// FATAL-NEXT: fatal
// FATAL-NEXT: final
// FATAL-NOT:  {{.+}}
hw.module @Fatal(out count: i32) {
  %c0 = hw.constant 0 : i32
  %c1 = hw.constant 1 : i32
  %d10 = llhd.constant_time <10fs, 0d>
  %count = llhd.process -> i32 {
    cf.br ^loop(%c0 : i32)
  ^loop(%i: i32):
    func.call @tick(%i) : (i32) -> ()
    func.call @fatalAt2(%i) : (i32) -> ()
    %n = comb.add %i, %c1 : i32
    llhd.wait yield (%n : i32), delay %d10, ^loop(%n : i32)
  }
  llhd.final {
    %0 = sim.fmt.literal "final\0A"
    sim.proc.print %0
    llhd.halt
  }
  hw.output %count : i32
}

// A termination in a final procedure skips the remaining final procedures,
// also if it happens in a function called from the final procedure.
//
// FINAL:      start
// FINAL-NEXT: final 1
// FINAL-NOT:  {{.+}}
hw.module @FinishInFinal() {
  llhd.process {
    %0 = sim.fmt.literal "start\0A"
    sim.proc.print %0
    sim.terminate success, quiet
    ub.unreachable
  }
  llhd.final {
    %0 = sim.fmt.literal "final 1\0A"
    sim.proc.print %0
    func.call @finishFromFinal() : () -> ()
    %1 = sim.fmt.literal "after final finish\0A"
    sim.proc.print %1
    llhd.halt
  }
  llhd.final {
    %0 = sim.fmt.literal "final 2\0A"
    sim.proc.print %0
    llhd.halt
  }
}

func.func private @finishFromFinal() {
  sim.terminate success, quiet
  ub.unreachable
}

// A successful termination in a final procedure does not mask an earlier
// failure.
//
// STICKY:      final
// STICKY-NOT:  {{.+}}
hw.module @FatalThenFinish() {
  llhd.process {
    sim.terminate failure, quiet
    ub.unreachable
  }
  llhd.final {
    %0 = sim.fmt.literal "final\0A"
    sim.proc.print %0
    sim.terminate success, quiet
    llhd.halt
  }
}

// A clocked termination stops a simulation with a forever running clock.
//
// CLOCKED:      final {{[0-9]+}}
// CLOCKED-NOT:  {{.+}}
hw.module @Clocked(out count: i8) {
  %false = hw.constant false
  %true = hw.constant true
  %c1 = hw.constant 1 : i8
  %c5 = hw.constant 5 : i8
  %d5 = llhd.constant_time <5fs, 0d>
  %clk = llhd.process -> i1 {
    cf.br ^loop(%false : i1)
  ^loop(%v: i1):
    %n = comb.xor %v, %true : i1
    llhd.wait yield (%n : i1), delay %d5, ^loop(%n : i1)
  }
  %seqClk = seq.to_clock %clk
  %count = seq.compreg %next, %seqClk : i8
  %next = comb.add %count, %c1 : i8
  %done = comb.icmp eq %count, %c5 : i8
  sim.clocked_terminate %seqClk, %done, success, quiet
  llhd.final {
    %0 = sim.fmt.literal "final "
    %1 = sim.fmt.dec %count specifierWidth 0 : i8
    %2 = sim.fmt.literal "\0A"
    %3 = sim.fmt.concat (%0, %1, %2)
    sim.proc.print %3
    llhd.halt
  }
  hw.output %count : i8
}
