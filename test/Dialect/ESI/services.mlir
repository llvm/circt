// RUN: circt-opt --esi-connect-services --canonicalize %s | circt-opt | FileCheck %s --check-prefix=CONN
// RUN: circt-opt --esi-connect-services --lower-esi-bundles %s

!sendAny = !esi.bundle<[!esi.channel<!esi.any, ValidReady> from "send"]>
!sendI8 = !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>
!recvI8 = !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>
!reqResp = !esi.bundle<[!esi.channel<i16, ValidReady> to "req", !esi.channel<i8, ValidReady> from "resp"]>

esi.service.decl @HostComms {
  esi.service.port @Send : !sendAny
  esi.service.port @Recv : !recvI8
  esi.service.port @ReqResp : !reqResp
}


// CONN-LABEL: hw.module @Top(in %clk : !seq.clock, in %rst : i1) {
// CONN-DAG:     [[R1:%.+]] = esi.cosim.from_host %clk, %rst, "loopback_tohw.recv" : !esi.channel<i8, ValidReady>
// CONN-DAG:     %bundle = esi.bundle.pack [[R1]] : !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>
// CONN-DAG:     %bundle_0, %send = esi.bundle.pack  : !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>
// CONN-DAG:     esi.cosim.to_host %clk, %rst, %send, "loopback_fromhw.send" : !esi.channel<i8, ValidReady>
// CONN:         hw.instance "m1" @Loopback(clk: %clk: !seq.clock, loopback_tohw: %bundle: !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>, loopback_fromhw: %bundle_0: !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>) -> ()
hw.module @Top (in %clk: !seq.clock, in %rst: i1) {
  esi.service.instance #esi.appid<"cosim"> impl as  "cosim" (%clk, %rst) : (!seq.clock, i1) -> ()
  hw.instance "m1" @Loopback (clk: %clk: !seq.clock) -> ()
}


// CONN-LABEL:  hw.module @Loopback(in %clk : !seq.clock, in %loopback_tohw : !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>, in %loopback_fromhw : !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>) {
// CONN-NEXT:     esi.manifest.req #esi.appid<"loopback_tohw">, <@HostComms::@Recv>, !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>
// CONN-NEXT:     esi.manifest.req #esi.appid<"loopback_fromhw">, <@HostComms::@Send>, !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>
// CONN-NEXT:     %recv = esi.bundle.unpack  from %loopback_tohw : !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>
// CONN-NEXT:     esi.bundle.unpack %recv from %loopback_fromhw : !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>
hw.module @Loopback (in %clk: !seq.clock) {
  %dataInBundle = esi.service.req <@HostComms::@Recv> (#esi.appid<"loopback_tohw">) : !recvI8
  %dataOutBundle = esi.service.req <@HostComms::@Send> (#esi.appid<"loopback_fromhw">) : !sendI8
  %dataIn = esi.bundle.unpack from %dataInBundle : !recvI8
  esi.bundle.unpack %dataIn from %dataOutBundle : !sendI8
}

// CONN-LABEL: hw.module @Top2(in %clk : !seq.clock, out chksum : i8) {
// CONN:         [[r0:%.+]]:6 = esi.service.impl_req #esi.appid<"topComms"> svc @HostComms impl as "topComms2"(%clk) : (!seq.clock) -> (i8, !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>, !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>, !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>, !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>, !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>) {
// CONN-DAG:       %1 = esi.service.impl_req.req <@HostComms::@Recv>([#esi.appid<"loopback_tohw">]) : !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>
// CONN-DAG:       %2 = esi.service.impl_req.req <@HostComms::@Send>([#esi.appid<"loopback_fromhw">]) : !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>
// CONN-DAG:       %3 = esi.service.impl_req.req <@HostComms::@Recv>([#esi.appid<"consumingFromChan">]) : !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>
// CONN-DAG:       %4 = esi.service.impl_req.req <@HostComms::@Send>([#esi.appid<"producer"[0]>, #esi.appid<"producedMsgChan">]) : !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>
// CONN-DAG:       %5 = esi.service.impl_req.req <@HostComms::@Send>([#esi.appid<"producer"[1]>, #esi.appid<"producedMsgChan">]) : !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>
// CONN:         hw.instance "r1" @Rec(clk: %clk: !seq.clock, loopback_tohw: %0#1: !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>, loopback_fromhw: %0#2: !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>, consumingFromChan: %0#3: !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>, producer_0.producedMsgChan: %0#4: !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>, producer_1.producedMsgChan: %0#5: !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>) -> ()
// CONN:         hw.output [[r0]]#0 : i8
hw.module @Top2 (in %clk: !seq.clock, out chksum: i8) {
  %c = esi.service.instance #esi.appid<"topComms"> svc @HostComms impl as  "topComms2" (%clk) : (!seq.clock) -> (i8)
  hw.instance "r1" @Rec(clk: %clk: !seq.clock) -> ()
  hw.output %c : i8
}

// CONN-LABEL:  hw.module @Rec(in %clk : !seq.clock, in %loopback_tohw : !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>, in %loopback_fromhw : !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>, in %consumingFromChan : !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>, in %producer_0.producedMsgChan : !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>, in %producer_1.producedMsgChan : !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>) {
// CONN:          hw.instance "m1" @Loopback(clk: %clk: !seq.clock, loopback_tohw: %loopback_tohw: !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>, loopback_fromhw: %loopback_fromhw: !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>) -> ()
// CONN:          %c1.rawData = hw.instance "c1" @Consumer(clk: %clk: !seq.clock, consumingFromChan: %consumingFromChan: !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>) -> (rawData: i8)
// CONN:          hw.instance "p1" @Producer(clk: %clk: !seq.clock, producedMsgChan: %producer_0.producedMsgChan: !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>) -> ()
// CONN:          hw.instance "p2" @Producer(clk: %clk: !seq.clock, producedMsgChan: %producer_1.producedMsgChan: !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>) -> ()
hw.module @Rec(in %clk: !seq.clock) {
  hw.instance "m1" @Loopback (clk: %clk: !seq.clock) -> ()
  hw.instance "c1" @Consumer(clk: %clk: !seq.clock) -> (rawData: i8)
  hw.instance "p1" @Producer(clk: %clk: !seq.clock) -> () {esi.appid=#esi.appid<"producer"[0]>}
  hw.instance "p2" @Producer(clk: %clk: !seq.clock) -> () {esi.appid=#esi.appid<"producer"[1]>}
}
// CONN-LABEL:   hw.module @Consumer(in %clk : !seq.clock, in %consumingFromChan : !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>, out rawData : i8) {
// CONN:           %true = hw.constant true
// CONN:           %recv = esi.bundle.unpack  from %consumingFromChan : !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>
// CONN:           %rawOutput, %valid = esi.unwrap.vr %recv, %true : !esi.channel<i8, ValidReady>
// CONN:           hw.output %rawOutput : i8
hw.module @Consumer(in %clk: !seq.clock, out rawData: i8) {
  %dataInBundle = esi.service.req <@HostComms::@Recv> (#esi.appid<"consumingFromChan">) : !recvI8
  %rdy = hw.constant 1 : i1
  %dataIn = esi.bundle.unpack from %dataInBundle : !recvI8
  %rawData, %valid = esi.unwrap.vr %dataIn, %rdy: !esi.channel<i8, ValidReady>
  hw.output %rawData : i8
}

// CONN-LABEL:   hw.module @Producer(in %clk : !seq.clock, in %producedMsgChan : !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>) {
// CONN:           %c0_i8 = hw.constant 0 : i8
// CONN:           %true = hw.constant true
// CONN:           %chanOutput, %ready = esi.wrap.vr %c0_i8, %true : !esi.channel<i8, ValidReady>
// CONN:           esi.bundle.unpack %chanOutput from %producedMsgChan : !esi.bundle<[!esi.channel<i8, ValidReady> from "send"]>
hw.module @Producer(in %clk: !seq.clock) {
  %data = hw.constant 0 : i8
  %valid = hw.constant 1 : i1
  %dataIn, %rdy = esi.wrap.vr %data, %valid : !esi.channel<i8, ValidReady>
  %dataInBundle = esi.service.req <@HostComms::@Send> (#esi.appid<"producedMsgChan">) : !sendI8
  esi.bundle.unpack %dataIn from %dataInBundle : !sendI8
}

// CONN-LABEL:   hw.module @InOutLoopback(in %clk : !seq.clock, in %loopback_inout : !esi.bundle<[!esi.channel<i16, ValidReady> to "req", !esi.channel<i8, ValidReady> from "resp"]>) {
// CONN:           %req = esi.bundle.unpack %chanOutput from %loopback_inout : !esi.bundle<[!esi.channel<i16, ValidReady> to "req", !esi.channel<i8, ValidReady> from "resp"]>
// CONN:           %rawOutput, %valid = esi.unwrap.vr %req, %ready : !esi.channel<i16, ValidReady>
// CONN:           %0 = comb.extract %rawOutput from 0 : (i16) -> i8
// CONN:           %chanOutput, %ready = esi.wrap.vr %0, %valid : !esi.channel<i8, ValidReady>
hw.module @InOutLoopback (in %clk: !seq.clock) {
  %dataInBundle = esi.service.req <@HostComms::@ReqResp> (#esi.appid<"loopback_inout">) : !reqResp
  %dataIn = esi.bundle.unpack %dataTrunc from %dataInBundle : !reqResp
  %unwrap, %valid = esi.unwrap.vr %dataIn, %rdy: !esi.channel<i16, ValidReady>
  %trunc = comb.extract %unwrap from 0 : (i16) -> (i8)
  %dataTrunc, %rdy = esi.wrap.vr %trunc, %valid : !esi.channel<i8, ValidReady>
}


// CONN-LABEL:  esi.pure_module @LoopbackCosimPure {
// CONN-NEXT:     [[clk:%.+]] = esi.pure_module.input "clk" : !seq.clock
// CONN-NEXT:     [[rst:%.+]] = esi.pure_module.input "rst" : i1
// CONN-NEXT:     esi.manifest.service_impl #esi.appid<"cosim"> svc @HostComms by "cosim" engine with {} {
// CONN-NEXT:       esi.manifest.impl_conn [#esi.appid<"loopback_inout">] req <@HostComms::@ReqResp>(!esi.bundle<[!esi.channel<i16, ValidReady> to "req", !esi.channel<i8, ValidReady> from "resp"]>) channels {req = {name = "loopback_inout.req", type = "cosim"}, resp = {name = "loopback_inout.resp", type = "cosim"}}
// CONN-NEXT:     }
// CONN-NEXT:     [[r2:%.+]] = esi.cosim.from_host [[clk]], [[rst]], "loopback_inout.req" : !esi.channel<i16, ValidReady>
// CONN-NEXT:     %bundle, %resp = esi.bundle.pack [[r2]] : !esi.bundle<[!esi.channel<i16, ValidReady> to "req", !esi.channel<i8, ValidReady> from "resp"]>
// CONN-NEXT:     esi.cosim.to_host [[clk]], [[rst]], %resp, "loopback_inout.resp" : !esi.channel<i8, ValidReady>
// CONN-NEXT:     hw.instance "__cycle_counter" @Cosim_CycleCount<CORE_CLOCK_FREQUENCY_HZ: i64 = 0>(clk: [[clk]]: !seq.clock, rst: [[rst]]: i1) -> ()
// CONN-NEXT:     hw.instance "m1" @InOutLoopback(clk: [[clk]]: !seq.clock, loopback_inout: %bundle: !esi.bundle<[!esi.channel<i16, ValidReady> to "req", !esi.channel<i8, ValidReady> from "resp"]>) -> ()
esi.pure_module @LoopbackCosimPure {
  %clk = esi.pure_module.input "clk" : !seq.clock
  %rst = esi.pure_module.input "rst" : i1
  esi.service.instance #esi.appid<"cosim"> svc @HostComms impl as "cosim" (%clk, %rst) : (!seq.clock, i1) -> ()
  hw.instance "m1" @InOutLoopback(clk: %clk: !seq.clock) -> ()
}

// CONN-LABEL: esi.mem.ram @MemA i64 x 20
// CONN-LABEL: hw.module @MemoryAccess1(in %clk : !seq.clock, in %rst : i1, in %write : !esi.channel<!hw.struct<address: ui5, data: i64>, ValidReady>, in %readAddress : !esi.channel<ui5, ValidReady>, out readData : !esi.channel<i64, ValidReady>, out writeDone : !esi.channel<i0, ValidReady>) {
// CONN:         %MemA = sv.var  : !sv.var<!hw.uarray<20xi64>>
// CONN:         %chanOutput, %ready = esi.wrap.vr %c0_i0, %write_done : !esi.channel<i0, ValidReady>
// CONN:         %rawOutput, %valid = esi.unwrap.vr %write, %ready : !esi.channel<!hw.struct<address: ui5, data: i64>, ValidReady>
// CONN:         %address = hw.struct_extract %rawOutput["address"] : !hw.struct<address: ui5, data: i64>
// CONN:         %data = hw.struct_extract %rawOutput["data"] : !hw.struct<address: ui5, data: i64>
// CONN:         %[[ANDVR:.*]] = comb.and %valid, %ready {sv.namehint = "write_go"} : i1
// CONN:         %write_done = seq.compreg sym @write_done  %[[ANDVR]], %clk reset %rst, %false  : i1
// CONN:         %chanOutput_0, %ready_1 = esi.wrap.vr %[[MEMREAD:.*]], %valid_3 : !esi.channel<i64, ValidReady>
// CONN:         %rawOutput_2, %valid_3 = esi.unwrap.vr %readAddress, %ready_1 : !esi.channel<ui5, ValidReady>
// CONN:         %[[ADDR:.*]] = hw.bitcast %rawOutput_2 : (ui5) -> i5
// CONN:         %[[MEMREADIO:.*]] = sv.array_index_inout %MemA[%[[ADDR]]] : !sv.var<!hw.uarray<20xi64>>, i5
// CONN:         %[[MEMREAD]] = sv.read_inout %[[MEMREADIO]] : !sv.var<i64>
// CONN:         %[[CLOCK:.+]] = seq.from_clock %clk
// CONN:         sv.alwaysff(posedge %[[CLOCK]]) {
// CONN:           sv.if %[[ANDVR]] {
// CONN:             %[[ADDR:.*]] = hw.bitcast %address : (ui5) -> i5
// CONN:             %[[ARRIDX:.*]] = sv.array_index_inout %MemA[%[[ADDR]]] : !sv.var<!hw.uarray<20xi64>>, i5
// CONN:             sv.passign %[[ARRIDX]], %data : !sv.var<i64>, i64
// CONN:           }
// CONN:         }(syncreset : posedge %rst) {
// CONN:         }
// CONN:         hw.output %chanOutput_0, %chanOutput : !esi.channel<i64, ValidReady>, !esi.channel<i0, ValidReady>

esi.mem.ram @MemA i64 x 20
!write = !hw.struct<address: ui5, data: i64>
!writeBundle = !esi.bundle<[!esi.channel<!write, ValidReady> from "req", !esi.channel<i0, ValidReady> to "ack"]>
!readBundle = !esi.bundle<[!esi.channel<ui5, ValidReady> from "address", !esi.channel<i64, ValidReady> to "data"]>

hw.module @MemoryAccess1(in %clk : !seq.clock, in %rst : i1, in %write : !esi.channel<!write, ValidReady>, in %readAddress : !esi.channel<ui5, ValidReady>, out readData : !esi.channel<i64, ValidReady>, out writeDone : !esi.channel<i0, ValidReady>) {
  esi.service.instance #esi.appid<"mem"> svc @MemA impl as "sv_mem" (%clk, %rst) : (!seq.clock, i1) -> ()
  %writeBundle = esi.service.req <@MemA::@write> (#esi.appid<"write">) : !writeBundle
  %done = esi.bundle.unpack %write from %writeBundle : !writeBundle

  %readBundle = esi.service.req <@MemA::@read> (#esi.appid<"read">) : !readBundle
  %readData = esi.bundle.unpack %readAddress from %readBundle : !readBundle
  hw.output %readData, %done : !esi.channel<i64, ValidReady>, !esi.channel<i0, ValidReady>
}

// CONN-LABEL: hw.module @MemoryAccess2Read(in %clk : !seq.clock, in %rst : i1, in %write : !esi.channel<!hw.struct<address: ui5, data: i64>, ValidReady>, in %readAddress : !esi.channel<ui5, ValidReady>, in %readAddress2 : !esi.channel<ui5, ValidReady>, out readData : !esi.channel<i64, ValidReady>, out readData2 : !esi.channel<i64, ValidReady>, out writeDone : !esi.channel<i0, ValidReady>) {
// CONN:         %MemA = sv.var : !sv.var<!hw.uarray<20xi64>>
// CONN:         hw.output %chanOutput_0, %chanOutput_4, %chanOutput : !esi.channel<i64, ValidReady>, !esi.channel<i64, ValidReady>, !esi.channel<i0, ValidReady>

hw.module @MemoryAccess2Read(in %clk: !seq.clock, in %rst: i1, in %write: !esi.channel<!write, ValidReady>, in %readAddress: !esi.channel<ui5, ValidReady>, in %readAddress2: !esi.channel<ui5, ValidReady>, out readData: !esi.channel<i64, ValidReady>, out readData2: !esi.channel<i64, ValidReady>, out writeDone: !esi.channel<i0, ValidReady>) {
  esi.service.instance #esi.appid<"mem"> svc @MemA impl as "sv_mem" (%clk, %rst) : (!seq.clock, i1) -> ()

  %writeBundle = esi.service.req <@MemA::@write> (#esi.appid<"write">) : !writeBundle
  %done = esi.bundle.unpack %write from %writeBundle : !writeBundle

  %readBundle = esi.service.req <@MemA::@read> (#esi.appid<"read"[0]>) : !readBundle
  %readData = esi.bundle.unpack %readAddress from %readBundle : !readBundle

  %readBundle2 = esi.service.req <@MemA::@read> (#esi.appid<"read"[1]>) : !readBundle
  %readData2 = esi.bundle.unpack %readAddress2 from %readBundle2 : !readBundle

  hw.output %readData, %readData2, %done : !esi.channel<i64, ValidReady>, !esi.channel<i64, ValidReady>, !esi.channel<i0, ValidReady>
}

// Check that it doesn't crap out on external modules.
hw.module.extern @extern()

// CONN-LABEL:  esi.service.std.func @funcs
esi.service.std.func @funcs

// CONN-LABEL:   hw.module @CallableFunc1(in %func1 : !esi.bundle<[!esi.channel<i16, ValidReady> to "arg", !esi.channel<i16, ValidReady> from "result"]>) {
// CONN-NEXT:      esi.manifest.req #esi.appid<"func1">, <@funcs::@call> std "esi.service.std.func", !esi.bundle<[!esi.channel<i16, ValidReady> to "arg", !esi.channel<i16, ValidReady> from "result"]>
// CONN-NEXT:      %arg = esi.bundle.unpack %arg from %func1 : !esi.bundle<[!esi.channel<i16, ValidReady> to "arg", !esi.channel<i16, ValidReady> from "result"]>
!func1Signature = !esi.bundle<[!esi.channel<i16, ValidReady> to "arg", !esi.channel<i16, ValidReady> from "result"]>
hw.module @CallableFunc1() {
  %call = esi.service.req <@funcs::@call> (#esi.appid<"func1">) : !func1Signature
  %arg = esi.bundle.unpack %arg from %call : !func1Signature
}

// CONN-LABEL:   hw.module @CallableAccel1(in %clk : !seq.clock, in %rst : i1) {
// CONN-NEXT:      hw.instance "func1" @CallableFunc1(func1: %bundle: !esi.bundle<[!esi.channel<i16, ValidReady> to "arg", !esi.channel<i16, ValidReady> from "result"]>) -> ()
// CONN-NEXT:      esi.manifest.service_impl #esi.appid<"funcComms"> svc @funcs std "esi.service.std.func" by "cosim" engine with {} {
// CONN-NEXT:        esi.manifest.impl_conn [#esi.appid<"func1">] req <@funcs::@call>(!esi.bundle<[!esi.channel<i16, ValidReady> to "arg", !esi.channel<i16, ValidReady> from "result"]>) channels {arg = {name = "func1.arg", type = "cosim"}, result = {name = "func1.result", type = "cosim"}}
// CONN-NEXT:      }
// CONN-NEXT:      %0 = esi.cosim.from_host %clk, %rst, "func1.arg" : !esi.channel<i16, ValidReady>
// CONN-NEXT:      %bundle, %result = esi.bundle.pack %0 : !esi.bundle<[!esi.channel<i16, ValidReady> to "arg", !esi.channel<i16, ValidReady> from "result"]>
// CONN-NEXT:      esi.cosim.to_host %clk, %rst, %result, "func1.result" : !esi.channel<i16, ValidReady>
hw.module @CallableAccel1(in %clk: !seq.clock, in %rst: i1) {
  hw.instance "func1" @CallableFunc1() -> ()
  esi.service.instance #esi.appid<"funcComms"> svc @funcs impl as "cosim" (%clk, %rst) : (!seq.clock, i1) -> ()
}

esi.service.std.mmio @mmio
!mmioReq = !esi.bundle<[!esi.channel<ui32, ValidReady> to "offset", !esi.channel<i64, ValidReady> from "data"]>
!mmioRWReq = !esi.bundle<[!esi.channel<!hw.struct<write: i1, offset: ui32, data: i64>, ValidReady> to "cmd", !esi.channel<i64, ValidReady> from "data"]>

// CONN-LABEL:  hw.module @MMIOManifest(in %clk : !seq.clock, in %rst : i1, in %manifest : !esi.bundle<[!esi.channel<ui32, ValidReady> to "offset", !esi.channel<i64, ValidReady> from "data"]>, in %manifestRW : !esi.bundle<[!esi.channel<!hw.struct<write: i1, offset: ui32, data: i64>, ValidReady> to "cmd", !esi.channel<i64, ValidReady> from "data"]>) {
// CONN-NEXT:     %true = hw.constant true
// CONN-NEXT:     %c0_i64 = hw.constant 0 : i64
// CONN-NEXT:     esi.manifest.req #esi.appid<"manifest">, <@mmio::@read> std "esi.service.std.mmio", !esi.bundle<[!esi.channel<ui32, ValidReady> to "offset", !esi.channel<i64, ValidReady> from "data"]>
// CONN-NEXT:     %chanOutput, %ready = esi.wrap.vr %c0_i64, %true : !esi.channel<i64, ValidReady>
// CONN-NEXT:     %offset = esi.bundle.unpack %chanOutput from %manifest : !esi.bundle<[!esi.channel<ui32, ValidReady> to "offset", !esi.channel<i64, ValidReady> from "data"]>
// CONN-NEXT:     esi.manifest.req #esi.appid<"manifestRW">, <@mmio::@read_write> std "esi.service.std.mmio", !esi.bundle<[!esi.channel<!hw.struct<write: i1, offset: ui32, data: i64>, ValidReady> to "cmd", !esi.channel<i64, ValidReady> from "data"]>
hw.module @MMIOManifest(in %clk: !seq.clock, in %rst: i1) {
  %req = esi.service.req <@mmio::@read> (#esi.appid<"manifest">) : !mmioReq
  %data = hw.constant 0 : i64
  %valid = hw.constant 1 : i1
  %data_ch, %ready = esi.wrap.vr %data, %valid : !esi.channel<i64, ValidReady>
  %addr = esi.bundle.unpack %data_ch from %req : !mmioReq

  %reqRW = esi.service.req <@mmio::@read_write> (#esi.appid<"manifestRW">) : !mmioRWReq
  %dataChannel, %dataChannelReady = esi.wrap.vr %data, %valid: !esi.channel<i64, ValidReady>
  %cmdChannel = esi.bundle.unpack %dataChannel from %reqRW : !mmioRWReq
}

// CONN-LABEL:  esi.service.std.hostmem @hostmem
// CONN-LABEL:  hw.module @HostmemRW(in %clk : !seq.clock, in %rst : i1, in %write : !esi.channel<!hw.struct<address: ui64, tag: ui8, data: i128>, ValidReady>, in %readAddress : !esi.channel<!hw.struct<address: ui64, tag: ui8>, ValidReady>, in %hostmemWrite : !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8, data: i128>, ValidReady> from "req", !esi.channel<ui8, ValidReady> to "ackTag"]>, in %hostmemRead : !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8>, ValidReady> from "req", !esi.channel<!hw.struct<tag: ui8, data: i64>, ValidReady> to "resp"]>, out readData : !esi.channel<!hw.struct<tag: ui8, data: i64>, ValidReady>, out writeDone : !esi.channel<ui8, ValidReady>) {
// CONN-NEXT:     esi.manifest.req #esi.appid<"hostmemWrite">, <@hostmem::@write> std "esi.service.std.hostmem", !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8, data: i128>, ValidReady> from "req", !esi.channel<ui8, ValidReady> to "ackTag"]>
// CONN-NEXT:     %ackTag = esi.bundle.unpack %write from %hostmemWrite : !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8, data: i128>, ValidReady> from "req", !esi.channel<ui8, ValidReady> to "ackTag"]>
// CONN-NEXT:     esi.manifest.req #esi.appid<"hostmemRead">, <@hostmem::@read> std "esi.service.std.hostmem", !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8>, ValidReady> from "req", !esi.channel<!hw.struct<tag: ui8, data: i64>, ValidReady> to "resp"]>
// CONN-NEXT:     %resp = esi.bundle.unpack %readAddress from %hostmemRead : !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8>, ValidReady> from "req", !esi.channel<!hw.struct<tag: ui8, data: i64>, ValidReady> to "resp"]>
// CONN-NEXT:     hw.output %resp, %ackTag : !esi.channel<!hw.struct<tag: ui8, data: i64>, ValidReady>, !esi.channel<ui8, ValidReady>

esi.service.std.hostmem @hostmem
!hostmemReadReq = !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8>, ValidReady> from "req", !esi.channel<!hw.struct<tag: ui8, data: i64>, ValidReady> to "resp"]>
!hostmemWriteReq = !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8, data: i128>, ValidReady> from "req", !esi.channel<ui8, ValidReady> to "ackTag"]>

hw.module @HostmemRW(in %clk : !seq.clock, in %rst : i1, in %write : !esi.channel<!hw.struct<address: ui64, tag: ui8, data: i128>, ValidReady>, in %readAddress : !esi.channel<!hw.struct<address: ui64, tag: ui8>, ValidReady>, out readData : !esi.channel<!hw.struct<tag: ui8, data: i64>, ValidReady>, out writeDone : !esi.channel<ui8, ValidReady>) {
  %writeBundle = esi.service.req <@hostmem::@write> (#esi.appid<"hostmemWrite">) : !hostmemWriteReq
  %ackTag = esi.bundle.unpack %write from %writeBundle : !hostmemWriteReq

  %readBundle = esi.service.req <@hostmem::@read> (#esi.appid<"hostmemRead">) : !hostmemReadReq
  %readData = esi.bundle.unpack %readAddress from %readBundle : !hostmemReadReq

  hw.output %readData, %ackTag: !esi.channel<!hw.struct<tag: ui8, data: i64>, ValidReady>, !esi.channel<ui8, ValidReady>
}

// Burst/list HostMem interface (reuses the '@hostmem' service declared above):
// the unified 'write' port (request type 'AnyType') accepts a windowed,
// list-carrying burst write, and the 'read_list' port (request
// struct{address, tag, length}, where 'length' is an unsigned integer of any
// width -- here 'ui32' -- and response type 'AnyType') returns a windowed,
// list-carrying burst read.

// Burst/list write request: a parallel window over struct{address, tag, data:
// list} carrying 'num_items' items in a single frame. Accepted by the unified
// 'write' port because its request type is 'AnyType'.
!WriteListWindow = !esi.window<
  "HostMemWriteReq", !hw.struct<address: ui64, tag: ui8, data: !esi.list<i64>>, [
    <"", [<"address">, <"tag">, <"data", 4>]>
  ]>
!hostmemWriteListReq = !esi.bundle<[!esi.channel<!WriteListWindow, ValidReady> from "req", !esi.channel<ui8, ValidReady> to "ackTag"]>

// Burst/list read: request struct{address, tag, length}; the response is a
// parallel window over struct{tag, data: list} carrying 'num_items' items in a
// single frame. The 'read_list' port response type is 'AnyType', so the
// concrete windowed response is supplied per-connection. The port's 'length'
// field is 'AnyType' too, so any-width unsigned integer is accepted; this
// request uses 'ui32' (not the engine-native 'ui64') to exercise that.
!ReadListRespWindow = !esi.window<
  "HostMemReadResp", !hw.struct<tag: ui8, data: !esi.list<i64>>, [
    <"", [<"tag">, <"data", 4>]>
  ]>
!hostmemReadListReq = !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8, length: ui32>, ValidReady> from "req", !esi.channel<!ReadListRespWindow, ValidReady> to "resp"]>

// CONN-LABEL:  hw.module @HostmemLists(in %clk : !seq.clock, in %rst : i1, in %writeReq : !esi.channel<!esi.window<"HostMemWriteReq", !hw.struct<address: ui64, tag: ui8, data: !esi.list<i64>>, [<"", [<"address">, <"tag">, <"data", 4>]>]>, ValidReady>, in %readListReq : !esi.channel<!hw.struct<address: ui64, tag: ui8, length: ui32>, ValidReady>, in %hostmemWriteList : !esi.bundle<[!esi.channel<!esi.window<"HostMemWriteReq", !hw.struct<address: ui64, tag: ui8, data: !esi.list<i64>>, [<"", [<"address">, <"tag">, <"data", 4>]>]>, ValidReady> from "req", !esi.channel<ui8, ValidReady> to "ackTag"]>, in %hostmemReadList : !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8, length: ui32>, ValidReady> from "req", !esi.channel<!esi.window<"HostMemReadResp", !hw.struct<tag: ui8, data: !esi.list<i64>>, [<"", [<"tag">, <"data", 4>]>]>, ValidReady> to "resp"]>, out readListData : !esi.channel<!esi.window<"HostMemReadResp", !hw.struct<tag: ui8, data: !esi.list<i64>>, [<"", [<"tag">, <"data", 4>]>]>, ValidReady>, out writeDone : !esi.channel<ui8, ValidReady>) {
// CONN-NEXT:     esi.manifest.req #esi.appid<"hostmemWriteList">, <@hostmem::@write> std "esi.service.std.hostmem", !esi.bundle<[!esi.channel<!esi.window<"HostMemWriteReq", !hw.struct<address: ui64, tag: ui8, data: !esi.list<i64>>, [<"", [<"address">, <"tag">, <"data", 4>]>]>, ValidReady> from "req", !esi.channel<ui8, ValidReady> to "ackTag"]>
// CONN-NEXT:     %ackTag = esi.bundle.unpack %writeReq from %hostmemWriteList : !esi.bundle<[!esi.channel<!esi.window<"HostMemWriteReq", !hw.struct<address: ui64, tag: ui8, data: !esi.list<i64>>, [<"", [<"address">, <"tag">, <"data", 4>]>]>, ValidReady> from "req", !esi.channel<ui8, ValidReady> to "ackTag"]>
// CONN-NEXT:     esi.manifest.req #esi.appid<"hostmemReadList">, <@hostmem::@read_list> std "esi.service.std.hostmem", !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8, length: ui32>, ValidReady> from "req", !esi.channel<!esi.window<"HostMemReadResp", !hw.struct<tag: ui8, data: !esi.list<i64>>, [<"", [<"tag">, <"data", 4>]>]>, ValidReady> to "resp"]>
// CONN-NEXT:     %resp = esi.bundle.unpack %readListReq from %hostmemReadList : !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8, length: ui32>, ValidReady> from "req", !esi.channel<!esi.window<"HostMemReadResp", !hw.struct<tag: ui8, data: !esi.list<i64>>, [<"", [<"tag">, <"data", 4>]>]>, ValidReady> to "resp"]>
// CONN-NEXT:     hw.output %resp, %ackTag : !esi.channel<!esi.window<"HostMemReadResp", !hw.struct<tag: ui8, data: !esi.list<i64>>, [<"", [<"tag">, <"data", 4>]>]>, ValidReady>, !esi.channel<ui8, ValidReady>
hw.module @HostmemLists(in %clk : !seq.clock, in %rst : i1, in %writeReq : !esi.channel<!WriteListWindow, ValidReady>, in %readListReq : !esi.channel<!hw.struct<address: ui64, tag: ui8, length: ui32>, ValidReady>, out readListData : !esi.channel<!ReadListRespWindow, ValidReady>, out writeDone : !esi.channel<ui8, ValidReady>) {
  %writeBundle = esi.service.req <@hostmem::@write> (#esi.appid<"hostmemWriteList">) : !hostmemWriteListReq
  %ackTag = esi.bundle.unpack %writeReq from %writeBundle : !hostmemWriteListReq

  %readListBundle = esi.service.req <@hostmem::@read_list> (#esi.appid<"hostmemReadList">) : !hostmemReadListReq
  %readListData = esi.bundle.unpack %readListReq from %readListBundle : !hostmemReadListReq

  hw.output %readListData, %ackTag : !esi.channel<!ReadListRespWindow, ValidReady>, !esi.channel<ui8, ValidReady>
}

// Device DRAM service: same ports as HostMem, plus an optional per-byte
// 'byteenable' mask on single-message write requests. Each physically distinct
// memory (e.g. DRAM channel) is its own declaration, so the manifest records
// which one each client is bound to.
!dramReadReq = !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8>, ValidReady> from "req", !esi.channel<!hw.struct<tag: ui8, data: i64>, ValidReady> to "resp"]>
!dramWriteReq = !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8, data: i24, byteenable: i3>, ValidReady> from "req", !esi.channel<ui8, ValidReady> to "ackTag"]>

// CONN-LABEL:  esi.service.std.dram @dram0
// CONN-NEXT:   esi.service.std.dram @dram1
// CONN-LABEL:  hw.module @DramRW(
// CONN-NEXT:     esi.manifest.req #esi.appid<"dramWrite">, <@dram1::@write> std "esi.service.std.dram", !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8, data: i24, byteenable: i3>, ValidReady> from "req", !esi.channel<ui8, ValidReady> to "ackTag"]>
// CONN-NEXT:     %ackTag = esi.bundle.unpack %write from %dramWrite
// CONN-NEXT:     esi.manifest.req #esi.appid<"dramRead">, <@dram0::@read> std "esi.service.std.dram", !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8>, ValidReady> from "req", !esi.channel<!hw.struct<tag: ui8, data: i64>, ValidReady> to "resp"]>
// CONN-NEXT:     %resp = esi.bundle.unpack %readAddress from %dramRead
// CONN-NEXT:     esi.manifest.req #esi.appid<"dramReadList">, <@dram0::@read_list> std "esi.service.std.dram"
// CONN-NEXT:     %{{.+}} = esi.bundle.unpack %readListReq from %dramReadList
esi.service.std.dram @dram0
esi.service.std.dram @dram1

hw.module @DramRW(in %clk : !seq.clock, in %rst : i1, in %write : !esi.channel<!hw.struct<address: ui64, tag: ui8, data: i24, byteenable: i3>, ValidReady>, in %readAddress : !esi.channel<!hw.struct<address: ui64, tag: ui8>, ValidReady>, in %readListReq : !esi.channel<!hw.struct<address: ui64, tag: ui8, length: ui32>, ValidReady>, out readData : !esi.channel<!hw.struct<tag: ui8, data: i64>, ValidReady>, out writeDone : !esi.channel<ui8, ValidReady>, out readListData : !esi.channel<!ReadListRespWindow, ValidReady>) {
  %writeBundle = esi.service.req <@dram1::@write> (#esi.appid<"dramWrite">) : !dramWriteReq
  %ackTag = esi.bundle.unpack %write from %writeBundle : !dramWriteReq

  %readBundle = esi.service.req <@dram0::@read> (#esi.appid<"dramRead">) : !dramReadReq
  %readData = esi.bundle.unpack %readAddress from %readBundle : !dramReadReq

  %readListBundle = esi.service.req <@dram0::@read_list> (#esi.appid<"dramReadList">) : !hostmemReadListReq
  %readListData = esi.bundle.unpack %readListReq from %readListBundle : !hostmemReadListReq

  hw.output %readData, %ackTag, %readListData : !esi.channel<!hw.struct<tag: ui8, data: i64>, ValidReady>, !esi.channel<ui8, ValidReady>, !esi.channel<!ReadListRespWindow, ValidReady>
}

esi.service.std.telemetry @telemetry
hw.module @TelemetryTest1(in %clk : !seq.clock, in %rst : i1, in %value: !esi.channel<ui64, ValidReady>) {
  %telemetryBundle = esi.service.req <@telemetry::@report> (#esi.appid<"telemetry">) : !esi.bundle<[!esi.channel<i0, ValidReady> to "get", !esi.channel<ui64, ValidReady> from "data"]>
  esi.bundle.unpack %value from %telemetryBundle : !esi.bundle<[!esi.channel<i0, ValidReady> to "get", !esi.channel<ui64, ValidReady> from "data"]>
}

// Per-request 'opts' dictionary: verify round-trip on `service.req` and
// `service.impl_req.req`, and that the connect-services pass threads the
// dict verbatim from the client-side `service.req` into the emitted
// `service.impl_req.req`. Uses an unregistered impl_type so the
// `service.impl_req` (and its inner `service.impl_req.req` ops) survive
// the pass and can be inspected.

!optsBundle = !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>

esi.service.decl @HostCommsOpts {
  esi.service.port @Recv : !optsBundle
}

// CONN-LABEL: hw.module @OptsTop(in %clk : !seq.clock, in %rst : i1) {
// CONN:         esi.service.impl_req #esi.appid<"optcomms"> svc @HostCommsOpts impl as "myOptImpl"(%clk) : (!seq.clock) -> !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]> {
// CONN-NEXT:      esi.service.impl_req.req <@HostCommsOpts::@Recv>([#esi.appid<"opt_client">]) opts {engine = "myMod.MyEngine", flag = true, priority = 5 : i32} : !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>
// CONN-NEXT:    }
hw.module @OptsTop(in %clk: !seq.clock, in %rst: i1) {
  esi.service.instance #esi.appid<"optcomms"> svc @HostCommsOpts impl as "myOptImpl" (%clk) : (!seq.clock) -> ()
  hw.instance "m1" @OptsClient(clk: %clk: !seq.clock) -> ()
}

// CONN-LABEL: hw.module @OptsClient(in %clk : !seq.clock, in %opt_client : !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>) {
// CONN-NEXT:    esi.manifest.req #esi.appid<"opt_client">, <@HostCommsOpts::@Recv>, !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>
// CONN-NEXT:    esi.bundle.unpack  from %opt_client : !esi.bundle<[!esi.channel<i8, ValidReady> to "recv"]>
hw.module @OptsClient(in %clk: !seq.clock) {
  %b = esi.service.req <@HostCommsOpts::@Recv> (#esi.appid<"opt_client">) opts {engine = "myMod.MyEngine", flag = true, priority = 5 : i32} : !optsBundle
  esi.bundle.unpack from %b : !optsBundle
}
