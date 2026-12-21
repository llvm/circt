// RUN: arcilator %s --emit-mlir | FileCheck %s

module {
  hw.module @id(in %i: i8, in %j: i8, out o: i8) {
    hw.output %i : i8
  }


  // CHECK-DAG: llvm.mlir.global internal constant @[[format_str2:.*]]("result2 = %02llx\0A\00")
  // CHECK-DAG: llvm.mlir.global internal constant @[[format_str:.*]]("result = %02llx\0A\00")
  // CHECK-DAG: llvm.mlir.global internal constant @[[format_str3:.*]]("result3 = %012llx%016llx\0A\00")
  // CHECK-LABEL: llvm.func @full
  func.func @full() {
    %c = arith.constant 24 : i8
    %tstep = arith.constant 321 : i64

    // CHECK: %[[format_str2_ptr:.*]] = llvm.mlir.addressof @[[format_str2]] : !llvm.ptr
    // CHECK: %[[format_str_ptr:.*]] = llvm.mlir.addressof @[[format_str]] : !llvm.ptr
    // CHECK-DAG: %[[c:.*]] = llvm.mlir.constant(24 : i8)
    // CHECK-DAG: %[[tstep:.*]] = llvm.mlir.constant(321 : i64)
    // CHECK-DAG: %[[model:.*]] = llvm.mlir.addressof @arcRuntimeModel_id
    // CHECK: %[[state:.*]] = llvm.call @arcRuntimeIR_allocInstance(%[[model]], {{%.+}})
    // CHECK-NEXT: llvm.call @arcRuntimeIR_initialize(%[[state]])
    arc.sim.instantiate @id as %model {
      // CHECK-NEXT: %[[i_ptr:.*]] = llvm.getelementptr %[[state]][24] : (!llvm.ptr) -> !llvm.ptr, i8
      // CHECK-NEXT: llvm.store %[[c]], %[[i_ptr]] : i8
      arc.sim.set_input %model, "i" = %c : i8, !arc.sim.instance<@id>

      // CHECK-NEXT: %[[j_ptr:.*]] = llvm.getelementptr %[[state]][25] : (!llvm.ptr) -> !llvm.ptr, i8
      // CHECK-NEXT: llvm.store %[[c]], %[[j_ptr]] : i8
      arc.sim.set_input %model, "j" = %c : i8, !arc.sim.instance<@id>

      // CHECK-NEXT: llvm.call @arcRuntimeIR_eval(%[[state]])
      arc.sim.step %model : !arc.sim.instance<@id>

      // CHECK-NEXT: llvm.call @arcRuntimeIR_eval(%[[state]])
      // CHECK-NEXT: %[[told:.*]] = llvm.load %[[state]] : !llvm.ptr -> i64
      // CHECK-NEXT: %[[tnew:.*]] = llvm.add %[[told]], %[[tstep]] : i64
      // CHECK-NEXT: llvm.store %[[tnew]], %[[state]] : i64, !llvm.ptr
      arc.sim.step %model by %tstep : !arc.sim.instance<@id>

      // CHECK-NEXT: %[[o_ptr:.*]] = llvm.getelementptr %[[state]][26] : (!llvm.ptr) -> !llvm.ptr, i8
      // CHECK-NEXT: %[[result:.*]] = llvm.load %[[o_ptr]] : !llvm.ptr -> i8
      %result = arc.sim.get_port %model, "o" : i8, !arc.sim.instance<@id>

      // CHECK-NEXT: %[[wkup_ptr:.*]] = llvm.getelementptr %[[state]][16] : (!llvm.ptr) -> !llvm.ptr, i8
      // CHECK-NEXT: %[[wkup:.*]] = llvm.load %[[wkup_ptr]] : !llvm.ptr -> i64
      %ctxt = arc.as_context %model : !arc.sim.instance<@id>
      %wkup = arc.get_next_wakeup %ctxt
      arc.sim.emit "next_wakeup", %wkup : i64

      // CHECK-DAG: %[[to_print:.*]] = llvm.zext %[[result]] : i8 to i64
      // CHECK: llvm.call @printf(%[[format_str_ptr]], %[[to_print]])
      arc.sim.emit "result", %result : i8

      // CHECK: llvm.call @printf(%[[format_str2_ptr]], %[[to_print]])
      arc.sim.emit "result2", %result : i8

      // CHECK: llvm.call @printf(%[[format_str_ptr]], %[[to_print]])
      arc.sim.emit "result", %result : i8
    }
    // CHECK: llvm.call @arcRuntimeIR_finalize(%[[state]])
    // CHECK-NEXT: llvm.call @arcRuntimeIR_deleteInstance(%[[state]])

    return
  }


  // CHECK-LABEL: llvm.func @print_i112
  // CHECK-SAME:    %[[arg0:.*]]: i112
  func.func @print_i112(%v: i112) {
    // CHECK: %[[format_str3_ptr:.*]] = llvm.mlir.addressof @[[format_str3]] : !llvm.ptr
    // CHECK: %[[shift:.*]] = llvm.mlir.constant(64 : i112)
    // CHECK: %[[lower:.*]] = llvm.trunc %[[arg0]]
    // CHECK: %[[shifted:.*]] = llvm.lshr %[[arg0]], %[[shift]]
    // CHECK: %[[higher:.*]] = llvm.trunc %[[shifted]]
    // CHECK: llvm.call @printf(%[[format_str3_ptr]], %[[higher]], %[[lower]])
    arc.sim.emit "result3", %v : i112
    return
  }
}
