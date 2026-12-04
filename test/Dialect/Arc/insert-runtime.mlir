// RUN: circt-opt %s --arc-insert-runtime --split-input-file | FileCheck %s --check-prefixes=CHECK,NOARGS
// RUN: circt-opt %s --arc-insert-runtime="trace-file=C:\tcf.abc extra-args='debug;bar'" --split-input-file | FileCheck %s --check-prefixes=CHECK,RTARGS

// CHECK-DAG: llvm.func @arcRuntimeIR_allocInstance(!llvm.ptr, !llvm.ptr) -> (!llvm.ptr {llvm.align = 16 : i64, llvm.noalias, llvm.nonnull, llvm.noundef})
// CHECK-DAG: llvm.func @arcRuntimeIR_deleteInstance(!llvm.ptr)
// CHECK-DAG: llvm.func @arcRuntimeIR_initialize(!llvm.ptr {llvm.noalias, llvm.nocapture, llvm.nofree}) -> i64
// CHECK-DAG: llvm.func @arcRuntimeIR_eval(!llvm.ptr {llvm.noalias, llvm.nocapture, llvm.nofree}) -> i64
// CHECK-DAG: llvm.func @arcRuntimeIR_run(!llvm.ptr {llvm.noalias, llvm.nocapture, llvm.nofree}) -> i64
// CHECK-DAG: llvm.func @arcRuntimeIR_finalize(!llvm.ptr {llvm.noalias, llvm.nocapture, llvm.nofree}) -> i64
// CHECK-DAG: arc.runtime.model @arcRuntimeModel_counter "counter" numStateBytes 4 initial @counter_initial eval @counter_eval final @counter_final{{$}}

arc.runtime.model @noTouchy "dontTouch" numStateBytes 4 eval @counter_eval

arc.model @counter io !hw.modty<input clk : i1, output o : i8> storageBytes 4 initial @counter_initial eval @counter_eval final @counter_final {
^bb0(%arg0: !arc.storage):
  %in_clk = arc.root_input "clk", %arg0 {offset = 0 : i32} : (!arc.storage) -> !arc.state<i1>
  %out_o = arc.root_output "o", %arg0 {offset = 3 : i32} : (!arc.storage) -> !arc.state<i8>
}
func.func private @counter_initial(!arc.storage)
func.func private @counter_eval(!arc.storage)
func.func private @counter_final(!arc.storage)

func.func @main() {
  %zero = arith.constant 0 : i1
  %one = arith.constant 1 : i1
  %lb = arith.constant 0 : index
  %ub = arith.constant 10 : index
  %step = arith.constant 1 : index

  // NOARGS-LABEL: arc.sim.instantiate @counter as %arg0 runtime @arcRuntimeModel_counter()
  // RTARGS-LABEL: arc.sim.instantiate @counter as %arg0 runtime @arcRuntimeModel_counter("traceFile=\22C:\\\\tcf.abc\22;debug;bar")
  arc.sim.instantiate @counter as %model {
    scf.for %i = %lb to %ub step %step {
      arc.sim.set_input %model, "clk" = %one : i1, !arc.sim.instance<@counter>
      arc.sim.step %model : !arc.sim.instance<@counter>
      arc.sim.set_input %model, "clk" = %zero : i1, !arc.sim.instance<@counter>
      arc.sim.step %model : !arc.sim.instance<@counter>
    }
  }

  // NOARGS-LABEL: arc.sim.instantiate @counter as %arg0 runtime @arcRuntimeModel_counter("workDir=\22./myWorkDir\22;traceFile=overrides.vcd")
  // RTARGS-LABEL: arc.sim.instantiate @counter as %arg0 runtime @arcRuntimeModel_counter("traceFile=\22C:\\\\tcf.abc\22;workDir=\22./myWorkDir\22;traceFile=overrides.vcd;debug;bar")
  arc.sim.instantiate @counter as %model runtime ("workDir=\22./myWorkDir\22;traceFile=overrides.vcd") {
    arc.sim.step %model : !arc.sim.instance<@counter>
  }

  // CHECK-LABEL: arc.sim.instantiate @counter as %arg0 runtime @noTouchy("foo")
  arc.sim.instantiate @counter as %model runtime @noTouchy("foo") {
    arc.sim.step %model : !arc.sim.instance<@counter>
  }
  return
}


// -----

// Model without instance

// CHECK-NOT: llvm.func @arcRuntimeIR_
// CHECK: arc.runtime.model @arcRuntimeModel_counter "counter" numStateBytes 4 eval @counter_eval{{$}}
// CHECK-NOT: llvm.func @arcRuntimeIR_

arc.model @counter io !hw.modty<input clk : i1, output o : i8> storageBytes 4 eval @counter_eval {
^bb0(%arg0: !arc.storage):
  %in_clk = arc.root_input "clk", %arg0 {offset = 0 : i32} : (!arc.storage) -> !arc.state<i1>
  %out_o = arc.root_output "o", %arg0 {offset = 3 : i32} : (!arc.storage) -> !arc.state<i8>
}
func.func private @counter_eval(!arc.storage)
