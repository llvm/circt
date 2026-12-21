; RUN: rm -rf %t && split-file %s %t
; RUN: firtool %t/Top.fir %t/Lib.fir --repl-seq-mem --repl-seq-mem-file=mems.conf | FileCheck %s

; Passes that describe or restructure the hierarchy below the DUT run once on
; the linked circuit.
; Memory modules generated in different inputs are renamed apart.

; CHECK-LABEL: module Top_ram(
; CHECK:         Top_ram_ext ram_ext (
; CHECK-LABEL: module DUT(
; CHECK:         Lib lib (
; CHECK-LABEL: module Top(
; CHECK:         BB bb (
; CHECK-LABEL: module Lib_ram(
; CHECK:         Lib_ram_ext ram_ext (
; CHECK-LABEL: module Lib(
; CHECK-NOT:     BB bb
; CHECK-LABEL: FILE "metadata{{[/\]}}seq_mems.json"
; CHECK:         "module_name": "Top_ram_ext"
; CHECK:         "DUT.ram.ram_ext"
; CHECK:         "module_name": "Lib_ram_ext"
; CHECK:         "DUT.lib.ram.ram_ext"
; CHECK-LABEL: FILE "mems.conf"
; CHECK:       name Top_ram_ext depth 16 width 8 ports write,read
; CHECK-NEXT:  name Lib_ram_ext depth 16 width 8 ports write,read
; CHECK-LABEL: FILE "bbs.txt"
; CHECK:       bb_0 -> DUT.lib.bb

;--- Top.fir
FIRRTL version 7.0.0
circuit Top : %[[{"class":"sifive.enterprise.firrtl.MarkDUTAnnotation","target":"~Top|DUT"}]]
  extmodule Lib :
    input clock : Clock
    input addr : UInt<4>
    input wen : UInt<1>
    input wdata : UInt<8>
    output data : UInt<8>
    output data2 : UInt<8>
  module DUT :
    input clock : Clock
    input addr : UInt<4>
    input wen : UInt<1>
    input wdata : UInt<8>
    output data : UInt<8>
    output data2 : UInt<8>
    mem ram :
      data-type => UInt<8>
      depth => 16
      read-latency => 1
      write-latency => 1
      reader => r
      writer => w
      read-under-write => undefined
    connect ram.r.addr, addr
    connect ram.r.en, UInt<1>(1)
    connect ram.r.clk, clock
    connect data, ram.r.data
    connect ram.w.addr, addr
    connect ram.w.en, wen
    connect ram.w.clk, clock
    connect ram.w.data, wdata
    connect ram.w.mask, UInt<1>(1)
    inst lib of Lib
    connect lib.clock, clock
    connect lib.addr, addr
    connect lib.wen, wen
    connect lib.wdata, wdata
    connect data2, lib.data2
  public module Top :
    input clock : Clock
    input addr : UInt<4>
    input wen : UInt<1>
    input wdata : UInt<8>
    output data : UInt<8>
    output data2 : UInt<8>
    inst dut of DUT
    connect dut.clock, clock
    connect dut.addr, addr
    connect dut.wen, wen
    connect dut.wdata, wdata
    connect data, dut.data
    connect data2, dut.data2

;--- Lib.fir
FIRRTL version 7.0.0
circuit Lib : %[[{"class":"sifive.enterprise.firrtl.ExtractBlackBoxAnnotation","target":"~Lib|BB","filename":"bbs.txt","prefix":"bb"}]]
  extmodule BB :
    input i : UInt<8>
    output o : UInt<8>
  public module Lib :
    input clock : Clock
    input addr : UInt<4>
    input wen : UInt<1>
    input wdata : UInt<8>
    output data : UInt<8>
    output data2 : UInt<8>
    mem ram :
      data-type => UInt<8>
      depth => 16
      read-latency => 1
      write-latency => 1
      reader => r
      writer => w
      read-under-write => undefined
    connect ram.r.addr, addr
    connect ram.r.en, UInt<1>(1)
    connect ram.r.clk, clock
    connect data, ram.r.data
    connect ram.w.addr, addr
    connect ram.w.en, wen
    connect ram.w.clk, clock
    connect ram.w.data, wdata
    connect ram.w.mask, UInt<1>(1)
    inst bb of BB
    connect bb.i, wdata
    connect data2, bb.o
