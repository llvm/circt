; RUN: firtool --split-input-file %s --repl-seq-mem --repl-seq-mem-file=mems.conf --inline-input-only-modules | FileCheck %s

; A memory wrapper whose read data is dead is input-only, but its instance is
; the target of the memory metadata hierpath, so it must not be inlined.
; See https://github.com/llvm/circt/issues/11564

FIRRTL version 4.0.0
circuit Top :
  ; CHECK-LABEL: module m(
  ; CHECK-LABEL: module Child(
  ; CHECK:         m m (
  ; CHECK-LABEL: module Top(
  ; CHECK:         Child c (
  ; CHECK:       "hierarchy": [
  ; CHECK-NEXT:    "Top.c.m.m_ext"
  module Child :
    input clock : Clock
    input addr : UInt<4>
    input data : UInt<8>
    output out : UInt<8>
    smem m : UInt<8>[16]
    node a = addr
    write mport w = m[a], clock
    connect w, data
    read mport r = m[a], clock
    connect out, r
  public module Top :
    input clock : Clock
    input addr : UInt<4>
    input data : UInt<8>
    inst c of Child
    connect c.clock, clock
    connect c.addr, addr
    connect c.data, data

;// -----

; An input-only module whose instance is the target of an OM path must not be
; inlined.

FIRRTL version 6.0.0
circuit Top :
  ; CHECK-LABEL: module Child(
  ; CHECK-LABEL: module Top(
  ; CHECK:         Child c (
  module Child :
    input clock : Clock
    input a : UInt<1>
    printf(clock, a, "a=%d\n", a)
  public module Top :
    input clock : Clock
    input a : UInt<1>
    output p : Path
    inst c of Child
    connect c.clock, clock
    connect c.a, a
    propassign p, path("OMInstanceTarget:~Top|Top/c:Child")

;// -----

; An input-only module whose instance is on the trace hierpath of
; ExtractInstances must not be inlined.

FIRRTL version 4.0.0
circuit Top : %[[
  {"class":"sifive.enterprise.firrtl.MarkDUTAnnotation","target":"~Top|DUT"},
  {"class":"sifive.enterprise.firrtl.ExtractBlackBoxAnnotation","target":"~Top|BB","filename":"bb.txt","prefix":"bb","dest":"BBWrapper"}
]]
  ; CHECK-LABEL: module Child(
  ; CHECK-LABEL: module DUT(
  ; CHECK:         Child c (
  ; CHECK:       FILE "bb.txt"
  ; CHECK:       bb_0 -> DUT.c.bb
  extmodule BB :
    defname = BB
  module Child :
    input a : UInt<1>
    inst bb of BB
  module DUT :
    input a : UInt<1>
    output o : UInt<1>
    inst c of Child
    connect c.a, a
    connect o, a
  public module Top :
    input a : UInt<1>
    output o : UInt<1>
    inst dut of DUT
    connect dut.a, a
    connect o, dut.o
