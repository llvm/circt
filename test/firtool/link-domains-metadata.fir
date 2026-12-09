; RUN: split-file %s %t
; RUN: firtool %t/parent.fir -output-final-mlir=%t/parent.mlir -strip-domain=false -repl-seq-mem -repl-seq-mem-file=%t/parent.conf -o /dev/null
; RUN: firtool %t/child.fir -output-final-mlir=%t/child.mlir -strip-domain=false -repl-seq-mem -repl-seq-mem-file=%t/child.conf -o /dev/null
; RUN: om-linker -disable-elaboration %t/parent.mlir %t/child.mlir -o %t/linked.mlir
; RUN: om-linker -disable-elaboration %t/child.mlir %t/parent.mlir -o %t/reverse.mlir
; RUN: FileCheck %s --check-prefix=LINK < %t/linked.mlir
; RUN: FileCheck %s --check-prefix=LINK < %t/reverse.mlir
; RUN: FileCheck %s --check-prefix=DOMAIN < %t/linked.mlir
; RUN: FileCheck %s --check-prefix=DOMAIN < %t/reverse.mlir
; RUN: FileCheck %s --check-prefix=PARENT < %t/linked.mlir
; RUN: FileCheck %s --check-prefix=PARENT < %t/reverse.mlir
; RUN: FileCheck %s --check-prefix=CHILD < %t/linked.mlir
; RUN: FileCheck %s --check-prefix=CHILD < %t/reverse.mlir
; RUN: om-linker %t/parent.mlir %t/child.mlir -o /dev/null
; RUN: om-linker %t/child.mlir %t/parent.mlir -o /dev/null
; RUN: firtool %t/host.fir -output-final-mlir=%t/host.mlir -strip-domain=false -o /dev/null
; RUN: not om-linker %t/host.mlir %t/child.mlir 2>&1 | FileCheck %s --check-prefix=EXTERN
; RUN: not om-linker %t/child.mlir %t/host.mlir 2>&1 | FileCheck %s --check-prefix=EXTERN

; Generated memory and SiFive metadata is specific to each compilation unit.
; Its classes must be renamed rather than coalesced, and references must follow
; the renamed classes. The domain definitions, on the other hand, coalesce.
; LINK-DAG: om.class @Parent_Class({{.*}}metadataObj: !om.any)
; LINK-DAG: om.class @Child_Class({{.*}}metadataObj: !om.any)
; LINK-DAG: om.class @SiFive_Metadata_parent({{.*}}memory_field_0: !om.class.type<@MemoryMetadata_parent>) {
; LINK-DAG: om.class @SiFive_Metadata_child({{.*}}memory_field_0: !om.class.type<@MemoryMetadata_child>) {
; LINK-DAG: om.class @MemoryMetadata_parent({{.*}}parentMem_ext_field: !om.class.type<@MemorySchema_parent>) {
; LINK-DAG: om.class @MemoryMetadata_child({{.*}}childMem_ext_field: !om.class.type<@MemorySchema_child>) {
; LINK-DAG: om.class @MemorySchema_parent({{.*}}!om.class.type<@ExtraPortsMemorySchema_parent>{{.*}}) {
; LINK-DAG: om.class @MemorySchema_child({{.*}}!om.class.type<@ExtraPortsMemorySchema_child>{{.*}}) {
; DOMAIN-NOT: om.class @D(
; DOMAIN-NOT: om.class @D_out(
; DOMAIN: om.class @D({{.*}}attributes {linkonce_odr}
; DOMAIN-NOT: om.class @D(
; DOMAIN-NOT: om.class @D_out(
; DOMAIN: om.class @D_out({{.*}}attributes {linkonce_odr}
; DOMAIN-NOT: om.class @D(
; DOMAIN-NOT: om.class @D_out(
; PARENT-LABEL: om.class @MemoryMetadata_parent(
; PARENT: om.constant "parentMem_ext" : !om.string
; PARENT: om.elaborated_object @MemorySchema_parent(
; PARENT: om.class.fields {{.*}} : !om.class.type<@MemorySchema_parent>
; CHILD-LABEL: om.class @MemoryMetadata_child(
; CHILD: om.constant "childMem_ext" : !om.string
; CHILD: om.elaborated_object @MemorySchema_child(
; CHILD: om.class.fields {{.*}} : !om.class.type<@MemorySchema_child>

; An extmodule cannot currently declare the metadataObj field generated in the
; separately compiled child. This is independent of linkonce domain handling.
; EXTERN: failed to link class "Child_Class" since declaration doesn't match the definition: definition has a field "metadataObj" but not found in this declaration

;--- child.fir
FIRRTL version 7.0.0
circuit Child:
  domain D:
    flag: Bool
  public module Child:
    input d: Domain of D
    input clock: Clock
    input addr: UInt<4>
    input writeData: UInt<8>
    input writeEnable: UInt<1>
    output data: UInt<8>
    mem childMem:
      data-type => UInt<8>
      depth => 16
      reader => r
      writer => w
      read-latency => 1
      write-latency => 1
      read-under-write => undefined
    connect childMem.r.clk, clock
    connect childMem.r.en, UInt<1>(1)
    connect childMem.r.addr, addr
    connect data, childMem.r.data
    connect childMem.w.clk, clock
    connect childMem.w.en, writeEnable
    connect childMem.w.addr, addr
    connect childMem.w.mask, UInt<1>(1)
    connect childMem.w.data, writeData

;--- parent.fir
FIRRTL version 7.0.0
circuit Parent:
  domain D:
    flag: Bool
  public module Parent:
    input d: Domain of D
    input clock: Clock
    input addr: UInt<4>
    input writeData: UInt<8>
    input writeEnable: UInt<1>
    output data: UInt<8>
    mem parentMem:
      data-type => UInt<8>
      depth => 16
      reader => r
      writer => w
      read-latency => 1
      write-latency => 1
      read-under-write => undefined
    connect parentMem.r.clk, clock
    connect parentMem.r.en, UInt<1>(1)
    connect parentMem.r.addr, addr
    connect data, parentMem.r.data
    connect parentMem.w.clk, clock
    connect parentMem.w.en, writeEnable
    connect parentMem.w.addr, addr
    connect parentMem.w.mask, UInt<1>(1)
    connect parentMem.w.data, writeData

;--- host.fir
FIRRTL version 7.0.0
circuit Host:
  domain D:
    flag: Bool
  extmodule Child:
    input d: Domain of D
    input clock: Clock
    input addr: UInt<4>
    input writeData: UInt<8>
    input writeEnable: UInt<1>
    output data: UInt<8>
  public module Host:
    input clock: Clock
    input addr: UInt<4>
    input writeData: UInt<8>
    input writeEnable: UInt<1>
    output data: UInt<8>
    domain dDomain of D(Bool(true))
    inst child of Child
    domain_define child.d = dDomain
    connect child.clock, clock
    connect child.addr, addr
    connect child.writeData, writeData
    connect child.writeEnable, writeEnable
    connect data, child.data
