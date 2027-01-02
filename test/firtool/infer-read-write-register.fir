; RUN: firtool %s --format=fir --strip-debug-info | FileCheck %s
; RUN: firtool %s --format=fir --parse-only | circt-opt --pass-pipeline='builtin.module(cse,firrtl.circuit(firrtl.module(firrtl-infer-rw)))' | FileCheck %s --check-prefix=DYNAMIC

FIRRTL version 4.0.0
circuit Registered :

  ; The registered complement of w can be high while w is high.
  ; CHECK-LABEL: module Registered(
  ; CHECK: .R0_en
  ; CHECK: .W0_en
  public module Registered :
    input clock : Clock
    input w : UInt<1>
    input waddr : UInt<4>
    input wdata : UInt<8>
    input raddr : UInt<4>
    output rdata : UInt<8>

    mem m :
      data-type => UInt<8>
      depth => 16
      read-latency => 1
      write-latency => 1
      reader => r
      writer => wr
      read-under-write => undefined

    reg en : UInt<1>, clock
    connect en, not(w)

    connect m.r.clk, clock
    connect m.r.en, en
    connect m.r.addr, raddr
    connect rdata, m.r.data
    connect m.wr.clk, clock
    connect m.wr.en, w
    connect m.wr.addr, waddr
    connect m.wr.data, wdata
    connect m.wr.mask, UInt<1>(1)

  ; CHECK-LABEL: module Combinational(
  ; CHECK: .RW0_en
  public module Combinational :
    input clock : Clock
    input w : UInt<1>
    input waddr : UInt<4>
    input wdata : UInt<8>
    input raddr : UInt<4>
    output rdata : UInt<8>

    mem m :
      data-type => UInt<8>
      depth => 16
      read-latency => 1
      write-latency => 1
      reader => r
      writer => wr
      read-under-write => undefined

    wire en : UInt<1>
    connect en, not(w)

    connect m.r.clk, clock
    connect m.r.en, en
    connect m.r.addr, raddr
    connect rdata, m.r.data
    connect m.wr.clk, clock
    connect m.wr.en, w
    connect m.wr.addr, waddr
    connect m.wr.data, wdata
    connect m.wr.mask, UInt<1>(1)

  ; CSE can make the read and write use the same dynamic subaccess SSA value.
  ; CHECK-LABEL: module DynamicRegister(
  ; CHECK: .R0_en
  ; CHECK: .W0_en
  ; DYNAMIC-LABEL: firrtl.module @DynamicRegister(
  ; DYNAMIC: firrtl.mem
  ; DYNAMIC-SAME: portNames = ["r", "wr"]
  public module DynamicRegister :
    input clock : Clock
    input w : UInt<1>
    input idx : UInt<1>
    input reset : UInt<1>
    input initialEn : {flag : UInt<1>}[2]
    input waddr : UInt<4>
    input wdata : UInt<8>
    input raddr : UInt<4>
    output rdata : UInt<8>

    mem m :
      data-type => UInt<8>
      depth => 16
      read-latency => 1
      write-latency => 1
      reader => r
      writer => wr
      read-under-write => undefined

    regreset en : {flag : UInt<1>}[2], clock, reset, initialEn
    connect en[idx].flag, not(w)

    connect m.r.clk, clock
    connect m.r.en, en[idx].flag
    connect m.r.addr, raddr
    connect rdata, m.r.data
    connect m.wr.clk, clock
    connect m.wr.en, w
    connect m.wr.addr, waddr
    connect m.wr.data, wdata
    connect m.wr.mask, UInt<1>(1)
