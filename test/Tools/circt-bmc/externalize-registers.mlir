// RUN: circt-opt --externalize-registers %s | FileCheck %s

// CHECK:  hw.module @comb(in [[IN0:%.+]] : i32, in [[IN1:%.+]] : i32, out {{.+}} : i32) attributes {initial_values = [], num_regs = 0 : i32} {
// CHECK:    [[ADD:%.+]] = comb.add [[IN0]], [[IN1]]
// CHECK:    hw.output [[ADD]]
// CHECK:  }
hw.module @comb(in %in0: i32, in %in1: i32, out out: i32) {
  %0 = comb.add %in0, %in1 : i32
  hw.output %0 : i32
}

// CHECK:  hw.module @one_reg(in [[CLK:%.+]] : !seq.clock, in [[IN0:%.+]] : i32, in [[IN1:%.+]] : i32, in [[OLD_REG:%.+]] : i32, out {{.+}} : i32, out {{.+}} : i32) attributes {initial_values = [0 : i32], num_regs = 1 : i32} {
// CHECK:    [[ADD:%.+]] = comb.add [[IN0]], [[IN1]]
// CHECK:    [[INITIAL:%.+]] = seq.initial() {
// CHECK:      [[C0_I32:%.+]] = hw.constant 0 : i32
// CHECK:      seq.yield [[C0_I32]]
// CHECK:    }
// CHECK:    hw.output [[OLD_REG]], [[ADD]]
// CHECK:  }
hw.module @one_reg(in %clk: !seq.clock, in %in0: i32, in %in1: i32, out out: i32) {
  %0 = comb.add %in0, %in1 : i32
  %1 = seq.initial() {
    %c0_i32 = hw.constant 0 : i32
    seq.yield %c0_i32 : i32
  } : () -> !seq.immutable<i32>
  %single_reg = seq.compreg %0, %clk initial %1 : i32
  hw.output %single_reg : i32
}

// CHECK:  hw.module @two_reg(in [[CLK:%.+]] : !seq.clock, in [[IN0:%.+]] : i32, in [[IN1:%.+]] : i32, in [[OLD_REG0:%.+]] : i32, in [[OLD_REG1:%.+]] : i32, out {{.+}} : i32, out {{.+}} : i32, out {{.+}} : i32) attributes {initial_values = [unit, unit], num_regs = 2 : i32} {
// CHECK:    [[ADD:%.+]] = comb.add [[IN0]], [[IN1]]
// CHECK:    hw.output [[OLD_REG1]], [[ADD]], [[OLD_REG0]]
// CHECK:  }
hw.module @two_reg(in %clk: !seq.clock, in %in0: i32, in %in1: i32, out out: i32) {
  %0 = comb.add %in0, %in1 : i32
  %1 = seq.compreg %0, %clk : i32
  %2 = seq.compreg %1, %clk : i32
  hw.output %2 : i32
}

// CHECK:  hw.module @named_regs(in [[CLK:%.+]] : !seq.clock, in [[IN0:%.+]] : i32, in [[IN1:%.+]] : i32, in %firstreg_state : i32, in %secondreg_state : i32, out {{.+}} : i32, out {{.+}} : i32, out {{.+}} : i32) attributes {initial_values = [unit, unit], num_regs = 2 : i32} {
// CHECK:    [[ADD:%.+]] = comb.add [[IN0]], [[IN1]]
// CHECK:    hw.output %secondreg_state, [[ADD]], %firstreg_state
// CHECK:  }
hw.module @named_regs(in %clk: !seq.clock, in %in0: i32, in %in1: i32, out out: i32) {
  %0 = comb.add %in0, %in1 : i32
  %firstreg = seq.compreg %0, %clk : i32
  %secondreg = seq.compreg %firstreg, %clk : i32
  hw.output %secondreg : i32
}

// CHECK:  hw.module @nested_reg(in [[CLK:%.+]] : !seq.clock, in [[IN0:%.+]] : i32, in [[IN1:%.+]] : i32, in [[OLD_REG:%.+]] : i32, out {{.+}} : i32, out {{.+}} : i32) attributes {initial_values = [0 : i32], num_regs = 1 : i32} {
// CHECK:    [[INSTOUT:%.+]], [[INSTREG:%.+]] = hw.instance "one_reg" @one_reg(clk: [[CLK]]: !seq.clock, in0: [[IN0]]: i32, in1: [[IN1]]: i32, {{.+}}: [[OLD_REG]]: i32) -> ({{.+}}: i32, {{.+}}: i32)
// CHECK:    hw.output [[INSTOUT]], [[INSTREG]]
// CHECK:  }
hw.module @nested_reg(in %clk: !seq.clock, in %in0: i32, in %in1: i32, out out: i32) {
  %0 = hw.instance "one_reg" @one_reg(clk: %clk: !seq.clock, in0: %in0: i32, in1: %in1: i32) ->  (out: i32)
  hw.output %0 : i32
}

// CHECK:  hw.module @nested_nested_reg(in [[CLK:%.+]] : !seq.clock, in [[IN0:%.+]] : i32, in [[IN1:%.+]] : i32, in %single_reg_state : i32, in %top_reg_state : i32, out {{.+}} : i32, out single_reg_next : i32, out top_reg_next : i32) attributes {initial_values = [0 : i32, unit], num_regs = 2 : i32} {
// CHECK:    [[INSTOUT:%.+]], [[INSTREG:%.+]] = hw.instance "nested_reg" @nested_reg(clk: [[CLK]]: !seq.clock, in0: [[IN0]]: i32, in1: [[IN1]]: i32, single_reg_state: %single_reg_state: i32) -> ({{.+}}: i32, single_reg_next: i32)
// CHECK:    hw.output %top_reg_state, [[INSTREG]], [[INSTOUT]]
// CHECK:  }
hw.module @nested_nested_reg(in %clk: !seq.clock, in %in0: i32, in %in1: i32, out out: i32) {
  %0 = hw.instance "nested_reg" @nested_reg(clk: %clk: !seq.clock, in0: %in0: i32, in1: %in1: i32) ->  (out: i32)
  %top_reg = seq.compreg %0, %clk : i32
  hw.output %top_reg : i32
}

// CHECK:  hw.module @different_initial_values(in [[CLK:%.+]] : !seq.clock, in [[IN:%.+]] : i32, in %reg0_state : i32, in %reg1_state : i32, in %reg2_state : i32, out reg0_next : i32, out reg1_next : i32, out reg2_next : i32) attributes {initial_values = [0 : i32, 42 : i32, unit], num_regs = 3 : i32} {
// CHECK:    [[INITIAL:%.+]]:2 = seq.initial() {
// CHECK:      [[C0_I32:%.+]] = hw.constant 0 : i32
// CHECK:      [[C42_I32:%.+]] = hw.constant 42 : i32
// CHECK:      seq.yield [[C0_I32]], [[C42_I32]]
// CHECK:    }
// CHECK:    hw.output [[IN]], [[IN]], [[IN]]
// CHECK:  }
hw.module @different_initial_values(in %clk: !seq.clock, in %in : i32) {
  %0:2 = seq.initial () {
    %c0_i32 = hw.constant 0 : i32
    %c42_i32 = hw.constant 42 : i32
    seq.yield %c0_i32, %c42_i32 : i32, i32
  } : () -> (!seq.immutable<i32>, !seq.immutable<i32>)
  %reg0 = seq.compreg %in, %clk initial %0#0 : i32
  %reg1 = seq.compreg %in, %clk initial %0#1  : i32
  %reg2 = seq.compreg %in, %clk : i32
  hw.output
}

// CHECK:  hw.module @reg_with_reset(in [[CLK:%.+]] : !seq.clock, in [[RST:%.+]] : i1, in [[IN:%.+]] : i32, in [[OLD_REG:%.+]] : i32, out {{.+}} : i32, out {{.+}} : i32) attributes {initial_values = [unit], num_regs = 1 : i32} {
// CHECK:    [[C0_I32:%.+]] = hw.constant 0 : i32
// CHECK:    [[MUX:%.+]] = comb.mux [[RST]], [[C0_I32]], [[IN]] : i32
// CHECK:    hw.output [[OLD_REG]], [[MUX]]
// CHECK:  }
hw.module @reg_with_reset(in %clk: !seq.clock, in %rst: i1, in %in: i32, out out: i32) {
  %c0_i32 = hw.constant 0 : i32
  %1 = seq.compreg %in, %clk reset %rst, %c0_i32 : i32
  hw.output %1 : i32
}

// -----

// CHECK:  hw.module @one_firreg(in [[CLK:%.+]] : !seq.clock, in [[IN0:%.+]] : i32, in [[IN1:%.+]] : i32, in [[OLD_REG:%.+]] : i32, out {{.+}} : i32, out {{.+}} : i32) attributes {initial_values = [0 : i32], num_regs = 1 : i32} {
// CHECK:    [[ADD:%.+]] = comb.add [[IN0]], [[IN1]]
// CHECK:    hw.output [[OLD_REG]], [[ADD]]
// CHECK:  }
hw.module @one_firreg(in %clk: !seq.clock, in %in0: i32, in %in1: i32, out out: i32) {
  %0 = comb.add %in0, %in1 : i32
  %single_reg = seq.firreg %0 clock %clk preset 0 : i32
  hw.output %single_reg : i32
}

// CHECK:  hw.module @compreg_and_firreg(in [[CLK:%.+]] : !seq.clock, in [[IN0:%.+]] : i32, in [[IN1:%.+]] : i32, in [[OLD_REG0:%.+]] : i32, in [[OLD_REG1:%.+]] : i32, out {{.+}} : i32, out {{.+}} : i32, out {{.+}} : i32) attributes {initial_values = [unit, unit], num_regs = 2 : i32} {
// CHECK:    [[ADD:%.+]] = comb.add [[IN0]], [[IN1]]
// CHECK:    hw.output [[OLD_REG1]], [[ADD]], [[OLD_REG0]]
// CHECK:  }
hw.module @compreg_and_firreg(in %clk: !seq.clock, in %in0: i32, in %in1: i32, out out: i32) {
  %0 = comb.add %in0, %in1 : i32
  %1 = seq.compreg %0, %clk : i32
  %2 = seq.firreg %1 clock %clk : i32
  hw.output %2 : i32
}

// CHECK:  hw.module @named_firregs(in [[CLK:%.+]] : !seq.clock, in [[IN0:%.+]] : i32, in [[IN1:%.+]] : i32, in %firstreg_state : i32, in %secondreg_state : i32, out {{.+}} : i32, out {{.+}} : i32, out {{.+}} : i32) attributes {initial_values = [unit, unit], num_regs = 2 : i32} {
// CHECK:    [[ADD:%.+]] = comb.add [[IN0]], [[IN1]]
// CHECK:    hw.output %secondreg_state, [[ADD]], %firstreg_state
// CHECK:  }
hw.module @named_firregs(in %clk: !seq.clock, in %in0: i32, in %in1: i32, out out: i32) {
  %0 = comb.add %in0, %in1 : i32
  %firstreg = seq.firreg %0 clock %clk : i32
  %secondreg = seq.firreg %firstreg clock %clk : i32
  hw.output %secondreg : i32
}

// CHECK:  hw.module @firreg_with_sync_reset(in [[CLK:%.+]] : !seq.clock, in [[RST:%.+]] : i1, in [[IN:%.+]] : i32, in [[OLD_REG1:%.+]] : i32, out {{.+}} : i32, out {{.+}} : i32) attributes {initial_values = [unit], num_regs = 1 : i32} {
// CHECK:    [[C0_I32:%.+]] = hw.constant 0 : i32
// CHECK:    [[MUX1:%.+]] = comb.mux [[RST]], [[C0_I32]], [[IN]] : i32
// CHECK:    hw.output [[OLD_REG1]], [[MUX1]]
// CHECK:  }
hw.module @firreg_with_sync_reset(in %clk: !seq.clock, in %rst: i1, in %in: i32, out out: i32) {
  %c0_i32 = hw.constant 0 : i32
  %1 = seq.firreg %in clock %clk reset sync %rst, %c0_i32 : i32
  hw.output %1 : i32
}

// A register that only holds its value exports the new state input as its
// next value.
// CHECK:  hw.module @self_loop_regs(in [[CLK:%.+]] : !seq.clock, in [[RST:%.+]] : i1, in %hold_state : i32, in %hold_fir_state : i32, in %hold_rst_state : i32, out {{.+}} : i32, out hold_next : i32, out hold_fir_next : i32, out hold_rst_next : i32)
// CHECK:    [[C0_I32:%.+]] = hw.constant 0 : i32
// CHECK:    [[MUX:%.+]] = comb.mux [[RST]], [[C0_I32]], %hold_rst_state : i32
// CHECK:    hw.output {{%.+}}, %hold_state, %hold_fir_state, [[MUX]]
// CHECK:  }
hw.module @self_loop_regs(in %clk: !seq.clock, in %rst: i1, out out: i32) {
  %c0_i32 = hw.constant 0 : i32
  %hold = seq.compreg %hold, %clk : i32
  %hold_fir = seq.firreg %hold_fir clock %clk : i32
  %hold_rst = seq.firreg %hold_rst clock %clk reset sync %rst, %c0_i32 : i32
  %sum = comb.add %hold, %hold_fir, %hold_rst : i32
  hw.output %sum : i32
}
