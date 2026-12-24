// RUN: circt-opt --lower-seq-hlmem %s | FileCheck %s

// CHECK-LABEL:   hw.module @d1(
// CHECK-SAME:                  in %[[CLOCK:.*]] : !seq.clock,
// CHECK-SAME:                  in %[[VAL_1:.*]] : i1) {
// CHECK:           %[[VAL_2:.*]] = sv.var  : !sv.var<!hw.uarray<4xi32>>
// CHECK:           %[[CLK:.+]] = seq.from_clock %[[CLOCK]]
// CHECK:           sv.alwaysff(posedge %[[CLK]]) {
// CHECK:             sv.if %[[VAL_3:.*]] {
// CHECK:               %[[VAL_4:.*]] = sv.array_index_inout %[[VAL_2]]{{\[}}%[[VAL_5:.*]]] : !sv.var<!hw.uarray<4xi32>>, i2
// CHECK:               sv.passign %[[VAL_4]], %[[VAL_6:.*]] : !sv.var<i32>, i32
// CHECK:             }
// CHECK:           }(syncreset : posedge %[[VAL_1]]) {
// CHECK:           }
// CHECK:           %[[VAL_7:.*]] = hw.constant 0 : i2
// CHECK:           %[[VAL_8:.*]] = hw.constant true
// CHECK:           %[[VAL_9:.*]] = hw.constant 42 : i32
// CHECK:           %[[VAL_10:.*]] = sv.array_index_inout %[[VAL_2]]{{\[}}%[[VAL_7]]] : !sv.var<!hw.uarray<4xi32>>, i2
// CHECK:           %[[VAL_11:.*]] = sv.read_inout %[[VAL_10]] : !sv.var<i32>
// CHECK:           %[[VAL_12:.*]] = seq.compreg sym @myMemory_rdaddr0_dly0 %[[VAL_7]], %[[CLOCK]] : i2
// CHECK:           %[[VAL_13:.*]] = sv.array_index_inout %[[VAL_2]]{{\[}}%[[VAL_12]]] : !sv.var<!hw.uarray<4xi32>>, i2
// CHECK:           %[[VAL_14:.*]] = sv.read_inout %[[VAL_13]] : !sv.var<i32>
// CHECK:           %[[VAL_15:.*]] = seq.compreg sym @myMemory_rd0_reg %[[VAL_14]], %[[CLOCK]] : i32
// CHECK:           hw.output
// CHECK:         }
hw.module @d1(in %clk : !seq.clock, in %rst : i1) {
  %myMemory = seq.hlmem @myMemory %clk, %rst : <4xi32>
    seq.write %myMemory[%c0_i2] %c42_i32 wren %c1_i1 { latency = 1 } : !seq.hlmem<4xi32>

  %c0_i2 = hw.constant 0 : i2
  %c1_i1 = hw.constant 1 : i1
  %c42_i32 = hw.constant 42 : i32

  %myMemory_rdata = seq.read %myMemory[%c0_i2] rden %c1_i1 { latency = 0} : !seq.hlmem<4xi32>
  %myMemory_rdata2 = seq.read %myMemory[%c0_i2] rden %c1_i1 { latency = 2} : !seq.hlmem<4xi32>
  hw.output
}

// With a read enable, only a read loads the read data register, so the read
// data holds between reads. Beyond a latency of one, the enable is delayed with
// the address.
// CHECK-LABEL: hw.module @rden(
// CHECK:         [[RD1:%.+]] = sv.read_inout %{{.+}} : !sv.var<i32>
// CHECK-NEXT:    %mem_rd1_reg = seq.compreg.ce sym @mem_rd1_reg [[RD1]], %clk, %en : i32
// CHECK-NEXT:    %mem_rdaddr0_dly0 = seq.compreg sym @mem_rdaddr0_dly0 %addr, %clk : i2
// CHECK-NEXT:    %mem_rden0_dly0 = seq.compreg sym @mem_rden0_dly0 %en, %clk : i1
// CHECK-NEXT:    [[IDX2:%.+]] = sv.array_index_inout %mem[%mem_rdaddr0_dly0]
// CHECK-NEXT:    [[RD2:%.+]] = sv.read_inout [[IDX2]] : !sv.var<i32>
// CHECK-NEXT:    %mem_rd0_reg = seq.compreg.ce sym @mem_rd0_reg [[RD2]], %clk, %mem_rden0_dly0 : i32
// CHECK-NEXT:    hw.output %mem_rd1_reg, %mem_rd0_reg : i32, i32
hw.module @rden(in %clk : !seq.clock, in %rst : i1, in %addr : i2, in %en : i1, out rd1 : i32, out rd2 : i32) {
  %mem = seq.hlmem @mem %clk, %rst : <4xi32>
  %rd1 = seq.read %mem[%addr] rden %en { latency = 1 } : !seq.hlmem<4xi32>
  %rd2 = seq.read %mem[%addr] rden %en { latency = 2 } : !seq.hlmem<4xi32>
  hw.output %rd1, %rd2 : i32, i32
}

// The memory's SV attributes go on its declaration, and on nothing else.
// CHECK-LABEL: hw.module @attributes(
// CHECK-NOT:     sv.attributes
// CHECK:         %mem = sv.var {sv.attributes = [#sv.attribute<"ramstyle" = "\22MLAB\22">]} : !sv.var<!hw.uarray<4xi32>>
// CHECK-NOT:     sv.attributes
// CHECK:         hw.output
hw.module @attributes(in %clk : !seq.clock, in %rst : i1, in %addr : i2, in %data : i32, in %en : i1, out rd : i32) {
  %mem = seq.hlmem @mem %clk, %rst {sv.attributes = [#sv.attribute<"ramstyle" = "\22MLAB\22">]} : <4xi32>
  seq.write %mem[%addr] %data wren %en { latency = 1 } : !seq.hlmem<4xi32>
  %rd = seq.read %mem[%addr] rden %en { latency = 1 } : !seq.hlmem<4xi32>
  hw.output %rd : i32
}
