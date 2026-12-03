// RUN: circt-opt %s --seq-reg-of-vec-to-mem | FileCheck %s

// CHECK-LABEL: hw.module private @complex_mem
hw.module private @complex_mem(in %CLK : i1, in %D : i46, in %ADR : i13, in %WE : i1, in %ME : i1, out Q : i46) {
    %true = hw.constant true
    %c0_i46 = hw.constant 0 : i46
    %0 = comb.xor %WE, %true : i1
    %1 = comb.and %ME, %0 : i1
    %2 = hw.array_get %mem_core[%ADR] : !hw.array<8192xi46>, i13
    %3 = comb.xor %1, %true : i1
    %4 = comb.mux %3, %c0_i46, %2 : i46
    %5 = seq.to_clock %CLK
    %6 = comb.mux %1, %4, %Q_int : i46
    %Q_int = seq.firreg %6 clock %5 : i46
    // NOTE: The transformation cannot identify the memory read enable signal.
    %7 = comb.and %ME, %WE : i1
    %8 = hw.array_inject %mem_core[%ADR], %D : !hw.array<8192xi46>, i13
    %9 = comb.mux %7, %8, %mem_core : !hw.array<8192xi46>
    %mem_core = seq.firreg %9 clock %5 : !hw.array<8192xi46>
    hw.output %Q_int : i46
}

// CHECK: %[[clock:.+]] = seq.to_clock %CLK
// CHECK: %[[V6:.+]] = comb.and %ME, %WE : i1
// CHECK: %mem = seq.firmem 0, 1, undefined, undefined : <8192 x 46, mask 1>
// CHECK: %[[READ:.+]] = seq.firmem.read_port %mem[%ADR], clock %[[clock]] enable %true
// CHECK: seq.firmem.write_port %mem[%ADR] = %D, clock %[[clock]] enable %[[V6]]
// CHECK-NOT: seq.firreg %{{.*}} : !hw.array<8192xi46>
// CHECK-NOT: hw.array_get
// CHECK-NOT: hw.array_inject

// Simple test case
// CHECK-LABEL: hw.module @simple_mem
hw.module @simple_mem(in %clk : i1, in %addr : i2, in %data : i8, in %we : i1, out out : i8) {
    %clock = seq.to_clock %clk
    %true = hw.constant true
    %read = hw.array_get %mem[%addr] : !hw.array<4xi8>, i2
    %write = hw.array_inject %mem[%addr], %data : !hw.array<4xi8>, i2
    %next = comb.mux %we, %write, %mem : !hw.array<4xi8>
    %mem = seq.firreg %next clock %clock : !hw.array<4xi8>
    hw.output %read : i8
}

// CHECK: %[[clock:.+]] = seq.to_clock %clk
// CHECK: %mem = seq.firmem 0, 1, undefined, undefined : <4 x 8, mask 1>
// CHECK: %[[READ:.+]] = seq.firmem.read_port %mem[%addr], clock %[[clock]] enable %true
// CHECK: seq.firmem.write_port %mem[%addr] = %data, clock %[[clock]] enable %we
// CHECK: hw.output %[[READ]] : i8
// CHECK-NOT: seq.firreg %{{.*}} : !hw.array<8192xi46>
// CHECK-NOT: hw.array_get
// CHECK-NOT: hw.array_inject


hw.module @single_el_mem(in %clk : i1, in %addr : i0, in %data : i8, in %we : i1) {
    %clock = seq.to_clock %clk
    %read = hw.array_get %msingel[%addr] : !hw.array<1xi8>, i0
    %write = hw.array_inject %msingel[%addr], %data : !hw.array<1xi8>, i0
    %next = comb.mux %we, %write, %msingel : !hw.array<1xi8>
    %msingel = seq.firreg %next clock %clock : !hw.array<1xi8>
}

// CHECK: %[[clock:.+]] = seq.to_clock %clk
// CHECK: %mem = seq.firmem 0, 1, undefined, undefined : <1 x 8, mask 1>
// CHECK: %[[FALSE:.+]] = hw.constant false
// CHECK: %[[TRUE:.+]] = hw.constant true
// CHECK: %[[READ:.+]] = seq.firmem.read_port %mem[%[[FALSE]]], clock %[[clock]] enable %[[TRUE]]
// CHECK: %[[FALSE:.+]] = hw.constant false
// CHECK: seq.firmem.write_port %mem[%[[FALSE]]] = %data, clock %[[clock]] enable %we
// CHECK-NOT: seq.firreg %{{.*}} : !hw.array<8192xi46>
// CHECK-NOT: hw.array_get
// CHECK-NOT: hw.array_inject

// Test that transformation is skipped when mux has multiple uses
// CHECK-LABEL: hw.module @shared_mux_test(
hw.module @shared_mux_test(in %clk: i1, in %addr: i2, in %data: i8, in %we: i1, out other_out: !hw.array<4xi8>) {
  %clock = seq.to_clock %clk
  %write = hw.array_inject %mem[%addr], %data : !hw.array<4xi8>, i2
  %next = comb.mux %we, %write, %mem : !hw.array<4xi8>
  // CHECK: %mem = seq.firreg %{{.*}} clock %{{.*}} : !hw.array<4xi8>
  %mem = seq.firreg %next clock %clock : !hw.array<4xi8>
  
  // Mux result used elsewhere - should prevent transformation
  hw.output %next : !hw.array<4xi8>
}

// Test that transformation is skipped when register has multiple uses
// CHECK-LABEL: hw.module @shared_reg_test(
hw.module @shared_reg_test(in %clk: i1, in %addr: i2, in %data: i8, in %we: i1, out reg_out: !hw.array<4xi8>, out read_out: i8) {
  %clock = seq.to_clock %clk
  %read = hw.array_get %mem[%addr] : !hw.array<4xi8>, i2
  %write = hw.array_inject %mem[%addr], %data : !hw.array<4xi8>, i2
  %next = comb.mux %we, %write, %mem : !hw.array<4xi8>
  // CHECK: %mem = seq.firreg %{{.*}} clock %{{.*}} : !hw.array<4xi8>
  %mem = seq.firreg %next clock %clock : !hw.array<4xi8>
  
  // Register used elsewhere - should prevent transformation
  hw.output %mem, %read : !hw.array<4xi8>, i8
}

// Active-low write enable where canonicalizer folded `mux(~web, write, mem)`
// into `mux(web, mem, write)`.
// CHECK-LABEL: hw.module @active_low_we_mem
hw.module @active_low_we_mem(in %clk : i1, in %addr : i2, in %data : i8, in %web : i1, out out : i8) {
  %clock = seq.to_clock %clk
  %read = hw.array_get %mem[%addr] : !hw.array<4xi8>, i2
  %write = hw.array_inject %mem[%addr], %data : !hw.array<4xi8>, i2
  %next = comb.mux %web, %mem, %write : !hw.array<4xi8>
  %mem = seq.firreg %next clock %clock : !hw.array<4xi8>
  hw.output %read : i8
}

// CHECK: %[[CLOCK:.+]] = seq.to_clock %clk
// CHECK: %mem = seq.firmem 0, 1, undefined, undefined : <4 x 8, mask 1>
// CHECK: %[[TRUE:.+]] = hw.constant true
// CHECK: %[[READ:.+]] = seq.firmem.read_port %mem[%addr], clock %[[CLOCK]] enable %[[TRUE]]
// CHECK: %[[WE:.+]] = comb.xor %web, %[[TRUE]] : i1
// CHECK: seq.firmem.write_port %mem[%addr] = %data, clock %[[CLOCK]] enable %[[WE]]
// CHECK: hw.output %[[READ]] : i8
// CHECK-NOT: seq.firreg
// CHECK-NOT: hw.array_get
// CHECK-NOT: hw.array_inject

// Active-low write enable combined with a registered read output.
// CHECK-LABEL: hw.module @active_low_we_reg_read_mem
hw.module @active_low_we_reg_read_mem(in %clk : i1, in %addr : i2, in %data : i8, in %web : i1, out out : i8) {
  %clock = seq.to_clock %clk
  %read = hw.array_get %mem[%addr] : !hw.array<4xi8>, i2
  %read_reg = seq.firreg %read clock %clock : i8
  %write = hw.array_inject %mem[%addr], %data : !hw.array<4xi8>, i2
  %next = comb.mux %web, %mem, %write : !hw.array<4xi8>
  %mem = seq.firreg %next clock %clock : !hw.array<4xi8>
  hw.output %read_reg : i8
}

// CHECK: %[[CLOCK:.+]] = seq.to_clock %clk
// CHECK: %[[READ_REG:.+]] = seq.firreg %[[READ:.+]] clock %[[CLOCK]] : i8
// CHECK: %mem = seq.firmem 0, 1, undefined, undefined : <4 x 8, mask 1>
// CHECK: %[[TRUE:.+]] = hw.constant true
// CHECK: %[[READ]] = seq.firmem.read_port %mem[%addr], clock %[[CLOCK]] enable %[[TRUE]]
// CHECK: %[[WE:.+]] = comb.xor %web, %[[TRUE]] : i1
// CHECK: seq.firmem.write_port %mem[%addr] = %data, clock %[[CLOCK]] enable %[[WE]]
// CHECK: hw.output %[[READ_REG]] : i8
// CHECK-NOT: hw.array_get
// CHECK-NOT: hw.array_inject

// Soundness guard: skip transformation when array_inject has multiple uses.
// CHECK-LABEL: hw.module @shared_array_inject_test
hw.module @shared_array_inject_test(in %clk : i1, in %addr : i2, in %data : i8, in %we : i1, out out_arr : !hw.array<4xi8>, out out_read : i8) {
  %clock = seq.to_clock %clk
  %read = hw.array_get %mem[%addr] : !hw.array<4xi8>, i2
  %write = hw.array_inject %mem[%addr], %data : !hw.array<4xi8>, i2
  %next = comb.mux %we, %write, %mem : !hw.array<4xi8>
  // CHECK: %mem = seq.firreg
  // CHECK-NOT: seq.firmem
  %mem = seq.firreg %next clock %clock : !hw.array<4xi8>
  hw.output %write, %read : !hw.array<4xi8>, i8
}

// Soundness guard: skip when reg.getNext() is driven by a different mux than
// the mux reading %mem.
// CHECK-LABEL: hw.module @mismatched_mux_test
hw.module @mismatched_mux_test(in %clk : i1, in %addr : i2, in %data : i8, in %we : i1, in %other : !hw.array<4xi8>, out out_arr : !hw.array<4xi8>, out out_read : i8) {
  %clock = seq.to_clock %clk
  %read = hw.array_get %mem[%addr] : !hw.array<4xi8>, i2
  %write = hw.array_inject %mem[%addr], %data : !hw.array<4xi8>, i2
  %other_mux = comb.mux %we, %mem, %other : !hw.array<4xi8>
  %next = comb.mux %we, %write, %other : !hw.array<4xi8>
  // CHECK: %mem = seq.firreg
  // CHECK-NOT: seq.firmem
  %mem = seq.firreg %next clock %clock : !hw.array<4xi8>
  hw.output %other_mux, %read : !hw.array<4xi8>, i8
}

// Soundness guard: a firreg that uses array_get as its reset value (not next)
// must not have its next operand clobbered.
// CHECK-LABEL: hw.module @output_reg_reset_from_read_test
hw.module @output_reg_reset_from_read_test(in %clk : i1, in %rst : i1, in %addr : i2, in %data : i8, in %we : i1, in %d : i8, out out : i8) {
  %clock = seq.to_clock %clk
  %read = hw.array_get %mem[%addr] : !hw.array<4xi8>, i2
  // CHECK: %[[OUT_REG:.+]] = seq.firreg %d clock %{{.+}} reset sync %rst, %[[READ:.+]] : i8
  // CHECK: %mem = seq.firmem
  // CHECK: %[[READ]] = seq.firmem.read_port %mem[%addr]
  %out_reg = seq.firreg %d clock %clock reset sync %rst, %read : i8
  %write = hw.array_inject %mem[%addr], %data : !hw.array<4xi8>, i2
  %next = comb.mux %we, %write, %mem : !hw.array<4xi8>
  %mem = seq.firreg %next clock %clock : !hw.array<4xi8>
  hw.output %out_reg : i8
}