# RUN: rm -rf %t
# RUN: %PYTHON% %s %t 2>&1 | FileCheck %s

from pycde import (Clock, Input, InputChannel, Output, OutputChannel, Module,
                   Reset, generator)
from pycde import esi
from pycde.common import AppID, Constant, RecvBundle, SendBundle
from pycde.constructs import Wire
from pycde.esi import HostMem, MMIO, ListWindowToParallel, ListWindowToSerial
from pycde.module import Metadata
from pycde.support import _obj_to_attribute, optional_dict_to_dict_attr
from pycde.types import (Bit, Bits, Bundle, BundledChannel, Channel,
                         ChannelDirection, ChannelSignaling, ClockType, List,
                         StructType, UInt, Window)
from pycde.testing import unittestmodule

BIT = Bit
I16 = Bits(16)
I24 = Bits(24)
I32 = Bits(32)

# CHECK: Channel<UInt<4>, ValidReady>
print(Channel(UInt(4)))

# CHECK: Channel<UInt<4>, FIFO>
print(Channel(UInt(4), ChannelSignaling.FIFO))

# CHECK: Channel<UInt<4>, ValidReady(1)>
print(Channel(UInt(4), ChannelSignaling.ValidReady, 1))

# CHECK: Channel<UInt<4>, ValidOnly>
print(Channel(UInt(4), ChannelSignaling.ValidOnly))

TestBundle = Bundle([
    BundledChannel("resp", ChannelDirection.FROM, Bits(16)),
    BundledChannel("req", ChannelDirection.TO, Bits(24))
])

TestFromBundle = Bundle([BundledChannel("ch1", ChannelDirection.TO, Bits(32))])

# CHECK: foo
print(AppID("foo"))

# CHECK: {{^}}#esi.appid<"foo">{{$}}
print(_obj_to_attribute(AppID("foo")))

# CHECK: {bar = 6 : i64, foo = 5 : i64}
print(optional_dict_to_dict_attr({"foo": 5, "bar": 6}))
# CHECK: {}
print(optional_dict_to_dict_attr(None))


@esi.ServiceDecl
class HostComms:
  req_resp = TestBundle
  from_host = TestFromBundle


# CHECK: esi.manifest.sym @LoopbackInOutTop name "LoopbackInOut" {{.*}}version "0.1" {bar = "baz", foo = 1 : i64}
# CHECK: esi.manifest.constants @LoopbackInOutTop {c1 = 54 : ui8}


# CHECK-LABEL: hw.module @LoopbackInOutTop(in %clk : !seq.clock, in %rst : i1)
# CHECK:         esi.service.instance #esi.appid<"cosim"[0]> svc @HostComms impl as "cosim"(%clk, %rst) : (!seq.clock, i1) -> ()
# CHECK:         [[B0:%.+]] = esi.service.req <@HostComms::@req_resp>(#esi.appid<"loopback_inout"[0]>) : !esi.bundle<[!esi.channel<i16, ValidReady> from "resp", !esi.channel<i24, ValidReady> to "req"]>
# CHECK:         %req = esi.bundle.unpack %chanOutput from [[B0]] : !esi.bundle<[!esi.channel<i16, ValidReady> from "resp", !esi.channel<i24, ValidReady> to "req"]>
# CHECK:         %rawOutput, %valid = esi.unwrap.vr %req, %ready : !esi.channel<i24, ValidReady>
# CHECK:         [[R0:%.+]] = comb.extract %rawOutput from 0 : (i24) -> i16
# CHECK:         %chanOutput, %ready = esi.wrap.vr [[R0]], %valid {sv.namehint = "loopback"} : !esi.channel<i16, ValidReady>
@unittestmodule(print=True)
class LoopbackInOutTop(Module):
  clk = Clock()
  rst = Input(BIT)

  metadata = Metadata(
      name="LoopbackInOut",
      version="0.1",
      misc={
          "foo": 1,
          "bar": "baz"
      },
  )

  c1 = Constant(UInt(8), 54)

  @generator
  def construct(self):
    # Use Cosim to implement the 'HostComms' service.
    esi.Cosim(HostComms, self.clk, self.rst)

    loopback = Wire(Channel(I16))
    call_bundle = HostComms.req_resp(AppID("loopback_inout", 0))
    froms = call_bundle.unpack(resp=loopback)
    from_host = froms['req']

    ready = Wire(BIT)
    wide_data, valid = from_host.unwrap(ready)
    data = wide_data[0:16]
    data_chan, data_ready = loopback.type.wrap(data, valid)
    ready.assign(data_ready)
    loopback.assign(data_chan)


CallBundle = Bundle([
    BundledChannel("renamed_result", ChannelDirection.FROM, Bits(16)),
    BundledChannel("args", ChannelDirection.TO, Bits(24))
])


# CHECK-LABEL: hw.module @LoopbackCoercedCall(in %clk : !seq.clock, in %rst : i1, out call : !esi.bundle<[!esi.channel<i16, ValidReady> from "renamed_result", !esi.channel<i24, ValidReady> to "args"]>)
# CHECK:         [[REQ:%.+]] = esi.service.req <@_FuncService::@call>(#esi.appid<"loopback_coerced">) : !esi.bundle<[!esi.channel<i24, ValidReady> to "arg", !esi.channel<i16, ValidReady> from "result"]>
# CHECK:         %arg = esi.bundle.unpack %renamed_result from [[REQ]] : !esi.bundle<[!esi.channel<i24, ValidReady> to "arg", !esi.channel<i16, ValidReady> from "result"]>
# CHECK:         %bundle, %renamed_result = esi.bundle.pack %arg : !esi.bundle<[!esi.channel<i16, ValidReady> from "renamed_result", !esi.channel<i24, ValidReady> to "args"]>
@unittestmodule()
class LoopbackCoercedCall(Module):
  clk = Clock()
  rst = Reset()
  call = Output(CallBundle)

  @generator
  def construct(ports):
    ports.call = esi.FuncService.get(name=AppID("loopback_coerced"),
                                     bundle_type=CallBundle)


# CHECK-LABEL:  hw.module @LoopbackCall(in %clk : !seq.clock, in %rst : i1) attributes {output_file = #hw.output_file<"LoopbackCall.sv", includeReplicatedOps>} {
# CHECK-NEXT:     [[R2:%.+]] = esi.buffer %clk, %rst, %chanOutput {stages = 1 : i64} : !esi.channel<i16, ValidReady> -> !esi.channel<i16, FIFO>
# CHECK-NEXT:     [[R0:%.+]] = esi.service.req <@_FuncService::@call>(#esi.appid<"loopback">) : !esi.bundle<[!esi.channel<i24, ValidReady> to "arg", !esi.channel<i16, FIFO> from "result"]>
# CHECK-NEXT:     %arg = esi.bundle.unpack [[R2]] from [[R0]] : !esi.bundle<[!esi.channel<i24, ValidReady> to "arg", !esi.channel<i16, FIFO> from "result"]>
# CHECK-NEXT:     %rawOutput, %valid = esi.unwrap.vr %arg, %ready : !esi.channel<i24, ValidReady>
# CHECK-NEXT:     [[R1:%.+]] = comb.extract %rawOutput from 0 : (i24) -> i16
# CHECK-NEXT:     %chanOutput, %ready = esi.wrap.vr [[R1]], %valid {sv.namehint = "loopback_src"} : !esi.channel<i16, ValidReady>
# CHECK-NEXT:     hw.output
# CHECK-NEXT:   }
# CHECK-NEXT:   esi.service.std.func @_FuncService
@unittestmodule(print=True)
class LoopbackCall(Module):
  clk = Clock()
  rst = Input(BIT)

  metadata = Metadata(
      name="LoopbackCall",
      version="0.1",
  )

  @generator
  def construct(self):
    loopback_src = Wire(Channel(I16))
    loopback = loopback_src.buffer(self.clk, self.rst, 1, ChannelSignaling.FIFO)
    args = esi.FuncService.get_call_chans(name=AppID("loopback"),
                                          arg_type=Bits(24),
                                          result=loopback)

    ready = Wire(BIT)
    wide_data, valid = args.unwrap(ready)
    data = wide_data[0:16]
    data_chan, data_ready = loopback_src.type.wrap(data, valid)
    ready.assign(data_ready)
    loopback_src.assign(data_chan)


class Producer(Module):
  clk = Clock()
  int_out = OutputChannel(I32)

  @generator
  def construct(ports):
    b, chans = TestFromBundle.pack()
    HostComms.from_host(b, AppID("producer", 0))
    ports.int_out = chans['ch1']


# TODO: fixme
# @unittestmodule(run_passes=True, print_after_passes=True, emit_outputs=True)
class PureTest(esi.PureModule):

  @generator
  def construct(ports):
    clk = esi.PureModule.input_port("clk", ClockType())
    rst = esi.PureModule.input_port("rst", Bits(1))
    esi.Cosim(HostComms, clk, rst)

    p2 = Producer(clk=clk, instance_name="prod2")
    esi.PureModule.output_port("p2_int", p2.int_out)
    esi.PureModule.param("FOO", Bits(5))
    esi.PureModule.param("STR")


ExStruct = StructType({
    'a': Bits(4),
    'b': UInt(32),
})

Bundle1 = Bundle([
    BundledChannel("req", ChannelDirection.TO, Channel(I32)),
    BundledChannel("resp", ChannelDirection.FROM, Channel(BIT)),
])
# CHECK: Bundle<[('req', ChannelDirection.TO, Channel<Bits<32>, ValidReady>), ('resp', ChannelDirection.FROM, Channel<Bits<1>, ValidReady>)]>
print(Bundle1)
# CHECK: Channel<Bits<1>, ValidReady>
print(Bundle1.resp)


# CHECK-LABEL:  hw.module @SendBundleTest(in %clk : !seq.clock, in %rst : i1, in %s1_in : !esi.channel<i32, ValidReady>, out b_send : !esi.bundle<[!esi.channel<i32, ValidReady> to "req", !esi.channel<i1, ValidReady> from "resp"]>, out i1_out : !esi.channel<i1, ValidReady>) attributes {output_file = #hw.output_file<"SendBundleTest.sv", includeReplicatedOps>} {
# CHECK-NEXT:     [[B0:%.+]] = esi.buffer %clk, %rst, %s1_in {stages = 4 : i64} : !esi.channel<i32, ValidReady> -> !esi.channel<i32, ValidReady>
# CHECK-NEXT:     %bundle, %resp = esi.bundle.pack [[B0]] : !esi.bundle<[!esi.channel<i32, ValidReady> to "req", !esi.channel<i1, ValidReady> from "resp"]>
# CHECK-NEXT:     hw.output %bundle, %resp : !esi.bundle<[!esi.channel<i32, ValidReady> to "req", !esi.channel<i1, ValidReady> from "resp"]>, !esi.channel<i1, ValidReady>
@unittestmodule()
class SendBundleTest(Module):
  clk = Clock()
  rst = Reset()
  b_send = SendBundle(Bundle1)
  s1_in = InputChannel(I32)
  i1_out = OutputChannel(BIT)

  @generator
  def build(self):
    s1_buffered = self.s1_in.buffer(self.clk, self.rst, 4)
    self.b_send, from_chans = Bundle1.pack(req=s1_buffered)
    self.i1_out = from_chans.resp


# CHECK-LABEL:  hw.module @BufferDataDelayTest(
# CHECK:          esi.buffer %clk, %rst, %in_ {stages = 1 : i64} : !esi.channel<i8, FIFO(2)> -> !esi.channel<i8, ValidReady>
# CHECK:          esi.buffer %clk, %rst, %in_ {stages = 2 : i64} : !esi.channel<i8, FIFO(2)> -> !esi.channel<i8, FIFO(3)>
# CHECK:          esi.buffer %clk, %rst, %in_ {stages = 1 : i64} : !esi.channel<i8, FIFO(2)> -> !esi.channel<i8, ValidOnly(2)>
@unittestmodule()
class BufferDataDelayTest(Module):
  clk = Clock()
  rst = Reset()
  in_ = Input(Channel(Bits(8), ChannelSignaling.FIFO, data_delay=2))
  vr_out = OutputChannel(Bits(8))
  fifo_out = Output(Channel(Bits(8), ChannelSignaling.FIFO, data_delay=3))
  vo_out = Output(Channel(Bits(8), ChannelSignaling.ValidOnly, data_delay=2))

  @generator
  def build(self):
    self.vr_out = self.in_.buffer(self.clk,
                                  self.rst,
                                  1,
                                  ChannelSignaling.ValidReady,
                                  output_data_delay=0)
    self.fifo_out = self.in_.buffer(self.clk, self.rst, 2, output_data_delay=3)
    self.vo_out = self.in_.buffer(self.clk, self.rst, 1,
                                  ChannelSignaling.ValidOnly)


# CHECK-LABEL:  hw.module @RecvBundleTest(in %b_recv : !esi.bundle<[!esi.channel<i32, ValidReady> to "req", !esi.channel<i1, ValidReady> from "resp"]>, in %i1_in : !esi.channel<i1, ValidReady>, out s1_out : !esi.channel<i32, ValidReady>) attributes {output_file = #hw.output_file<"RecvBundleTest.sv", includeReplicatedOps>} {
# CHECK-NEXT:     %req = esi.bundle.unpack %i1_in from %b_recv : !esi.bundle<[!esi.channel<i32, ValidReady> to "req", !esi.channel<i1, ValidReady> from "resp"]>
# CHECK-NEXT:     hw.output %req : !esi.channel<i32, ValidReady>
@unittestmodule()
class RecvBundleTest(Module):
  b_recv = RecvBundle(Bundle1)
  s1_out = OutputChannel(I32)
  i1_in = InputChannel(BIT)

  @generator
  def build(self):
    to_channels = self.b_recv.unpack(resp=self.i1_in)
    self.s1_out = to_channels['req']


# CHECK-LABEL:  hw.module @ListTest(in %lst_in : !esi.window<"default_window", !hw.struct<data: !esi.list<i8>>, [<"", [<"data">]>]>, out lst_out : !esi.window<"default_window", !hw.struct<data: !esi.list<i8>>, [<"", [<"data">]>]>)
# CHECK-NEXT:     hw.output %lst_in : !esi.window<"default_window", !hw.struct<data: !esi.list<i8>>, [<"", [<"data">]>]>
@unittestmodule()
class ListTest(Module):
  list_window = Window.default_of(List(Bits(8)))
  lst_in = Input(list_window)
  lst_out = Output(list_window)

  @generator
  def build(self):
    self.lst_out = self.lst_in


# CHECK-LABEL:  hw.module @ChannelTransform(in %clk : !seq.clock, in %s1_in : !esi.channel<i32, ValidReady>, out s2_out : !esi.channel<i8, ValidReady>)
# CHECK-NEXT:     %valid, %ready, %data = esi.snoop.vr %s1_in : !esi.channel<i32, ValidReady>
# CHECK-NEXT:     %transaction, [[SNOOP_DATA:%.+]] = esi.snoop.xact %s1_in : !esi.channel<i32, ValidReady>
# CHECK-NEXT:     [[CLK_I1:%.+]] = seq.from_clock %clk
# CHECK-NEXT:     sv.alwaysff(posedge [[CLK_I1]]) {
# CHECK-NEXT:       sv.if %transaction {
# CHECK-NEXT:         sv.info.procedural "Pre-transform: %p"([[SNOOP_DATA]]) : i32
# CHECK-NEXT:       }
# CHECK-NEXT:     }
# CHECK-NEXT:     %rawOutput, [[VALID2:%.+]] = esi.unwrap.vr %s1_in, [[READY2:%.+]] : !esi.channel<i32, ValidReady>
# CHECK-NEXT:     [[R0:%.+]] = comb.extract %rawOutput from 0 : (i32) -> i8
# CHECK-NEXT:     %chanOutput, [[READY2]] = esi.wrap.vr [[R0]], [[VALID2]] : !esi.channel<i8, ValidReady>
# CHECK-NEXT:     hw.output %chanOutput : !esi.channel<i8, ValidReady>
@unittestmodule()
class ChannelTransform(Module):
  clk = Clock()
  s1_in = InputChannel(Bits(32))
  s2_out = OutputChannel(Bits(8))

  @generator
  def build(self):
    from pycde.testing import print_info
    valid, ready, data = self.s1_in.snoop()
    xact, snooped_data = self.s1_in.snoop_xact()
    xact.when_true(lambda: print_info("Pre-transform: %p", snooped_data))
    self.s2_out = self.s1_in.transform(lambda x: x[0:8])


# CHECK-LABEL: hw.module @ValidOnlyTransform(in %s1_in : !esi.channel<i32, ValidOnly>, out s2_out : !esi.channel<i8, ValidOnly>)
# CHECK-NEXT:     %rawOutput, %valid = esi.unwrap.vo %s1_in : !esi.channel<i32, ValidOnly>
# CHECK-NEXT:     [[R0:%.+]] = comb.extract %rawOutput from 0 : (i32) -> i8
# CHECK-NEXT:     [[R1:%.+]] = esi.wrap.vo [[R0]], %valid : !esi.channel<i8, ValidOnly>
# CHECK-NEXT:     %true = hw.constant true
# CHECK-NEXT:     hw.output [[R1]] : !esi.channel<i8, ValidOnly>
@unittestmodule()
class ValidOnlyTransform(Module):
  s1_in = Input(Channel(Bits(32), ChannelSignaling.ValidOnly))
  s2_out = Output(Channel(Bits(8), ChannelSignaling.ValidOnly))

  @generator
  def build(self):
    self.s2_out = self.s1_in.transform(lambda x: x[0:8])


# CHECK-LABEL:  hw.module @CoerceBundle(in %b_in : !esi.bundle<[!esi.channel<i8, ValidReady> from "resp", !esi.channel<i32, ValidReady> to "req"]>, out b_out : !esi.bundle<[!esi.channel<i8, ValidReady> from "result", !esi.channel<i32, ValidReady> to "arg"]>)
# CHECK-NEXT:     %req = esi.bundle.unpack %result from %b_in : !esi.bundle<[!esi.channel<i8, ValidReady> from "resp", !esi.channel<i32, ValidReady> to "req"]>
# CHECK-NEXT:     %bundle, %result = esi.bundle.pack %req : !esi.bundle<[!esi.channel<i8, ValidReady> from "result", !esi.channel<i32, ValidReady> to "arg"]>
# CHECK-NEXT:     hw.output %bundle : !esi.bundle<[!esi.channel<i8, ValidReady> from "result", !esi.channel<i32, ValidReady> to "arg"]>
@unittestmodule()
class CoerceBundle(Module):
  b_in = Input(
      Bundle([
          BundledChannel("resp", ChannelDirection.FROM, Channel(Bits(8))),
          BundledChannel("req", ChannelDirection.TO, Channel(Bits(32))),
      ]))
  b_out = Output(
      Bundle([
          BundledChannel("result", ChannelDirection.FROM, Channel(Bits(8))),
          BundledChannel("arg", ChannelDirection.TO, Channel(Bits(32))),
      ]))

  @generator
  def build(ports):
    ports.b_out = ports.b_in.coerce(CoerceBundle.b_out.type)


# CHECK-LABEL:  hw.module @CoerceBundleTransform(in %b_in : !esi.bundle<[!esi.channel<i32, ValidReady> to "req", !esi.channel<i8, ValidReady> from "resp"]>, out b_out : !esi.bundle<[!esi.channel<i24, ValidReady> to "arg", !esi.channel<i16, ValidReady> from "result"]>)
# CHECK-NEXT:     %rawOutput, %valid = esi.unwrap.vr %result, %ready : !esi.channel<i16, ValidReady>
# CHECK-NEXT:     [[R0:%.+]] = comb.extract %rawOutput from 0 : (i16) -> i8
# CHECK-NEXT:     %chanOutput, %ready = esi.wrap.vr [[R0]], %valid : !esi.channel<i8, ValidReady>
# CHECK-NEXT:     %req = esi.bundle.unpack %chanOutput from %b_in : !esi.bundle<[!esi.channel<i32, ValidReady> to "req", !esi.channel<i8, ValidReady> from "resp"]>
# CHECK-NEXT:     %rawOutput_0, %valid_1 = esi.unwrap.vr %req, %ready_3 : !esi.channel<i32, ValidReady>
# CHECK-NEXT:     [[R1:%.+]] = comb.extract %rawOutput_0 from 0 : (i32) -> i24
# CHECK-NEXT:     %chanOutput_2, %ready_3 = esi.wrap.vr [[R1]], %valid_1 : !esi.channel<i24, ValidReady>
# CHECK-NEXT:     %bundle, %result = esi.bundle.pack %chanOutput_2 : !esi.bundle<[!esi.channel<i24, ValidReady> to "arg", !esi.channel<i16, ValidReady> from "result"]>
# CHECK-NEXT:     hw.output %bundle : !esi.bundle<[!esi.channel<i24, ValidReady> to "arg", !esi.channel<i16, ValidReady> from "result"]>
@unittestmodule()
class CoerceBundleTransform(Module):
  b_in = Input(
      Bundle([
          BundledChannel("req", ChannelDirection.TO, Channel(Bits(32))),
          BundledChannel("resp", ChannelDirection.FROM, Channel(Bits(8))),
      ]))
  b_out = Output(
      Bundle([
          BundledChannel("arg", ChannelDirection.TO, Channel(Bits(24))),
          BundledChannel("result", ChannelDirection.FROM, Channel(Bits(16))),
      ]))

  @generator
  def build(ports):
    ports.b_out = ports.b_in.coerce(CoerceBundleTransform.b_out.type,
                                    lambda x: x[0:24], lambda x: x[0:8])


# CHECK-LABEL:  hw.module @MMIOReq()
# CHECK-NEXT:     %c0_i64 = hw.constant 0 : i64
# CHECK-NEXT:     %false = hw.constant false
# CHECK-NEXT:     [[B:%.+]] = esi.service.req <@MMIO::@read>(#esi.appid<"mmio_req">) : !esi.bundle<[!esi.channel<ui32, ValidReady> to "offset", !esi.channel<i64, ValidReady> from "data"]>
# CHECK-NEXT:     %chanOutput, %ready = esi.wrap.vr %c0_i64, %false : !esi.channel<i64, ValidReady>
# CHECK-NEXT:     %offset = esi.bundle.unpack %chanOutput from [[B]] : !esi.bundle<[!esi.channel<ui32, ValidReady> to "offset", !esi.channel<i64, ValidReady> from "data"]>
@unittestmodule(esi_sys=True)
class MMIOReq(Module):

  @generator
  def build(ports):
    c64 = Bits(64)(0)
    c1 = Bits(1)(0)

    read_bundle = MMIO.read(AppID("mmio_req"))

    data, _ = Channel(Bits(64)).wrap(c64, c1)
    _ = read_bundle.unpack(data=data)


# CHECK-LABEL:  hw.module @HostMemReq()
# CHECK-NEXT:     [[R0:%.+]] = hwarith.constant 0 : ui64
# CHECK-NEXT:     %false = hw.constant false
# CHECK-NEXT:     [[R2:%.+]] = hwarith.constant 0 : ui8
# CHECK-NEXT:     [[R3:%.+]] = hw.struct_create ([[R0]], [[R2]]) : !hw.struct<address: ui64, tag: ui8>
# CHECK-NEXT:     %chanOutput, %ready = esi.wrap.vr [[R3]], %false : !esi.channel<!hw.struct<address: ui64, tag: ui8>, ValidReady>
# CHECK-NEXT:     [[R1:%.+]] = esi.service.req <@_HostMem::@read>(#esi.appid<"host_mem_read_req">) : !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8>, ValidReady> from "req", !esi.channel<!hw.struct<tag: ui8, data: ui256>, ValidReady> to "resp"]>
# CHECK-NEXT:     %resp = esi.bundle.unpack %chanOutput from [[R1]] : !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8>, ValidReady> from "req", !esi.channel<!hw.struct<tag: ui8, data: ui256>, ValidReady> to "resp"]>
# CHECK-NEXT:     [[R4:%.+]] = hwarith.constant 0 : ui8
# CHECK-NEXT:     [[R5:%.+]] = hwarith.constant 0 : ui256
# CHECK-NEXT:     [[R6:%.+]] = hw.struct_create ([[R0]], [[R4]], [[R5]]) : !hw.struct<address: ui64, tag: ui8, data: ui256>
# CHECK-NEXT:     %chanOutput_0, %ready_1 = esi.wrap.vr [[R6]], %false : !esi.channel<!hw.struct<address: ui64, tag: ui8, data: ui256>, ValidReady>
# CHECK-NEXT:     [[R7:%.+]] = esi.service.req <@_HostMem::@write>(#esi.appid<"host_mem_write_req">) : !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8, data: ui256>, ValidReady> from "req", !esi.channel<ui8, ValidReady> to "ackTag"]>
# CHECK:        esi.service.std.hostmem @_HostMem
@unittestmodule(esi_sys=True)
class HostMemReq(Module):

  @generator
  def build(ports):
    u64 = UInt(64)(0)
    c1 = Bits(1)(0)

    read_address, _ = Channel(esi.HostMem.ReadReqType).wrap(
        esi.HostMem.ReadReqType({
            "tag": 0,
            "address": u64
        }), c1)

    _ = HostMem.read(appid=AppID("host_mem_read_req"),
                     req=read_address,
                     data_type=UInt(256))

    write_req, _ = esi.HostMem.wrap_write_req(tag=UInt(8)(0),
                                              data=UInt(256)(0),
                                              address=u64,
                                              valid=c1)
    _ = HostMem.write(appid=AppID("host_mem_write_req"), req=write_req)


# Exercises the HostMem burst/list interface: read_req_burst_type(),
# write_window(), read_list() (-> read_window()/read_list_from_bundle()) and
# write() with a list (-> write_from_bundle()). The list windows are the
# 'parallel' (default) framing: a single frame carrying 'num_items' items.
# CHECK-LABEL:  hw.module @HostMemListReq()
# read_list: {address, tag, length} request, parallel windowed list response.
# CHECK:          esi.service.req <@_HostMem::@read_list>(#esi.appid<"host_mem_read_list">) : !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8, length: ui64>, ValidReady> from "req", !esi.channel<!esi.window<"HostMemReadResp", !hw.struct<tag: ui8, data: !esi.list<ui256>>, [<"", [<"tag">, <"data", 4>]>]>, ValidReady> to "resp"]>
# write with a list: wrap a parallel write window and send it on the 'write' port.
# CHECK:          esi.window.wrap %{{.+}} : !esi.window<"HostMemWriteReq", !hw.struct<address: ui64, tag: ui8, data: !esi.list<ui256>>, [<"", [<"address">, <"tag">, <"data", 4>]>]>
# CHECK:          esi.service.req <@_HostMem::@write>(#esi.appid<"host_mem_write_list">) : !esi.bundle<[!esi.channel<!esi.window<"HostMemWriteReq", !hw.struct<address: ui64, tag: ui8, data: !esi.list<ui256>>, [<"", [<"address">, <"tag">, <"data", 4>]>]>, ValidReady> from "req", !esi.channel<ui8, ValidReady> to "ackTag"]>
# CHECK:        esi.service.std.hostmem @_HostMem
@unittestmodule(esi_sys=True)
class HostMemListReq(Module):

  @generator
  def build(ports):
    u64 = UInt(64)(0)
    c1 = Bits(1)(0)

    # Burst (list) read: exercises read_req_burst_type(), read_window() and
    # read_list() (-> read_list_from_bundle()).
    burst_req, _ = Channel(esi.HostMem.read_req_burst_type()).wrap(
        esi.HostMem.read_req_burst_type()({
            "address": u64,
            "tag": UInt(8)(0),
            "length": UInt(64)(0),
        }), c1)
    _ = HostMem.read_list(appid=AppID("host_mem_read_list"),
                          req=burst_req,
                          element_type=UInt(256),
                          num_items=4)

    # Windowed (list) write: exercises write_window() and write() with a list
    # (-> write_from_bundle()).
    write_win = esi.HostMem.write_window(UInt(256), 4)
    lowered = write_win.lowered_type
    frame_val = lowered({
        "address": u64,
        "tag": UInt(8)(0),
        "data": [UInt(256)(0),
                 UInt(256)(0),
                 UInt(256)(0),
                 UInt(256)(0)],
        "data_size": Bits(2)(0),
        "last": c1,
    })
    write_frame, _ = Channel(write_win).wrap(write_win.wrap(frame_val), c1)
    _ = HostMem.write(appid=AppID("host_mem_write_list"), req=write_frame)


# The DRAM service mirrors HostMem and adds an optional per-byte 'byteenable'
# mask on single-message writes. Each DRAM channel is its own declaration;
# 'esi.Dram[i]' returns the same declaration every time it's called for
# channel 'i'.
# CHECK-LABEL:  hw.module @DramReq()
# CHECK:          esi.service.req <@_Dram1::@read>(#esi.appid<"dram_read">) : !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8>, ValidReady> from "req", !esi.channel<!hw.struct<tag: ui8, data: ui256>, ValidReady> to "resp"]>
# CHECK:          esi.service.req <@_Dram1::@write>(#esi.appid<"dram_write">) : !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8, data: ui24, byteenable: i3>, ValidReady> from "req", !esi.channel<ui8, ValidReady> to "ackTag"]>
# CHECK:          esi.service.req <@_Dram0::@read_list>(#esi.appid<"dram_read_list">) : !esi.bundle<[!esi.channel<!hw.struct<address: ui64, tag: ui8, length: ui16>, ValidReady> from "req", !esi.channel<!esi.window<"HostMemReadResp", !hw.struct<tag: ui8, data: !esi.list<ui32>>, [<"", [<"tag">, <"data", 1>]>]>, ValidReady> to "resp"]>
# CHECK-NOT:    esi.service.std.dram @_Dram1_
# CHECK-DAG:    esi.service.std.dram @_Dram1{{$}}
# CHECK-DAG:    esi.service.std.dram @_Dram0{{$}}
# CHECK-NOT:    esi.service.std.dram @_Dram1_
@unittestmodule(esi_sys=True)
class DramReq(Module):

  @generator
  def build(ports):
    u64 = UInt(64)(0)
    c1 = Bits(1)(0)
    dram1 = esi.Dram[1]

    read_address, _ = Channel(dram1.ReadReqType).wrap(
        dram1.ReadReqType({
            "tag": 0,
            "address": u64
        }), c1)
    _ = dram1.read(appid=AppID("dram_read"),
                   req=read_address,
                   data_type=UInt(256))

    write_req, _ = dram1.wrap_write_req(tag=UInt(8)(0),
                                        data=UInt(24)(0),
                                        address=u64,
                                        valid=c1,
                                        byteenable=Bits(3)(5))
    _ = esi.Dram[1].write(appid=AppID("dram_write"), req=write_req)

    dram0 = esi.Dram[0]
    burst_req, _ = Channel(dram0.read_req_burst_type(16)).wrap(
        dram0.read_req_burst_type(16)({
            "address": u64,
            "tag": UInt(8)(0),
            "length": UInt(16)(0),
        }), c1)
    _ = dram0.read_list(appid=AppID("dram_read_list"),
                        req=burst_req,
                        element_type=UInt(32),
                        num_items=1)


def Writer(type):

  class Writer(Module):
    clk = Clock()
    rst = Reset()
    cmd = Input(type)

  return Writer


# CHECK:  hw.module @Ram1(in %clk : !seq.clock, in %rst : i1)
# CHECK:    esi.service.instance #esi.appid<"ram"> svc @ram impl as "sv"(%clk, %rst) : (!seq.clock, i1) -> ()
# CHECK:    [[WR:%.+]] = esi.service.req <@ram::@write>(#esi.appid<"ram_writer"[0]>) : !esi.bundle<[!esi.channel<!hw.struct<address: ui3, data: i32>, ValidReady> from "req", !esi.channel<i0, ValidReady> to "ack"]>
# CHECK:    %rawOutput, %valid = esi.unwrap.vr %req, %ready : !esi.channel<!hw.struct<address: ui3, data: ui32>, ValidReady>
# CHECK:    [[CASTED:%.+]] = hw.bitcast %rawOutput : (!hw.struct<address: ui3, data: ui32>) -> !hw.struct<address: ui3, data: i32>
# CHECK:    %chanOutput, %ready = esi.wrap.vr [[CASTED]], %valid : !esi.channel<!hw.struct<address: ui3, data: i32>, ValidReady>
# CHECK:    %ack = esi.bundle.unpack %chanOutput from [[WR]] : !esi.bundle<[!esi.channel<!hw.struct<address: ui3, data: i32>, ValidReady> from "req", !esi.channel<i0, ValidReady> to "ack"]>
# CHECK:    %bundle, %req = esi.bundle.pack %ack : !esi.bundle<[!esi.channel<!hw.struct<address: ui3, data: ui32>, ValidReady> from "req", !esi.channel<i0, ValidReady> to "ack"]>
# CHECK:    hw.instance "Writer" sym @Writer @Writer(clk: %clk: !seq.clock, rst: %rst: i1, cmd: %bundle: !esi.bundle<[!esi.channel<!hw.struct<address: ui3, data: ui32>, ValidReady> from "req", !esi.channel<i0, ValidReady> to "ack"]>) -> ()


@unittestmodule()
class Ram1(Module):
  clk = Clock()
  rst = Reset()

  @generator
  def build(ports):
    ramsvc = esi.DeclareRandomAccessMemory(Bits(32), 8, "ram")
    ramsvc.implement_as("sv", ports.clk, ports.rst)

    mem_write = ramsvc.get_write(UInt(32))
    Writer(mem_write.type)(clk=ports.clk, rst=ports.rst, cmd=mem_write)


# CHECK-LABEL: hw.module @UTurn(in %clk : !seq.clock, in %rst : i1, out out1 : !esi.bundle<[!esi.channel<i32, ValidReady> to "req", !esi.channel<i1, ValidReady> from "resp"]>, out out2 : !esi.bundle<[!esi.channel<i32, ValidReady> from "req", !esi.channel<i1, ValidReady> to "resp"]>)
# CHECK-NEXT:      %bundle, %resp = esi.bundle.pack %req : !esi.bundle<[!esi.channel<i32, ValidReady> to "req", !esi.channel<i1, ValidReady> from "resp"]>
# CHECK-NEXT:      %bundle_0, %req = esi.bundle.pack %resp : !esi.bundle<[!esi.channel<i32, ValidReady> from "req", !esi.channel<i1, ValidReady> to "resp"]>
# CHECK-NEXT:      hw.output %bundle, %bundle_0 : !esi.bundle<[!esi.channel<i32, ValidReady> to "req", !esi.channel<i1, ValidReady> from "resp"]>, !esi.bundle<[!esi.channel<i32, ValidReady> from "req", !esi.channel<i1, ValidReady> to "resp"]>
@unittestmodule()
class UTurn(Module):
  clk = Clock()
  rst = Reset()

  out1 = Output(Bundle1)
  out2 = Output(Bundle1.inverted())

  @generator
  def build(ports):
    ports.out1, ports.out2 = Bundle1.create_uturn()


# Define test bundles with both TO and FROM channels
TestBundleInput = Bundle([
    BundledChannel("req", ChannelDirection.TO, Channel(Bits(8))),
    BundledChannel("resp", ChannelDirection.FROM, Channel(Bits(24)))
])
TestBundleOutput = Bundle([
    BundledChannel("req", ChannelDirection.TO, Channel(Bits(16))),
    BundledChannel("resp", ChannelDirection.FROM, Channel(Bits(48)))
])


def transform_double_width(data):
  """Transform function that doubles the width by padding with zeros."""
  from pycde.dialects import hw
  from pycde.signals import BitsSignal
  # Convert to bits to enable operations
  data_bits = data.as_bits()
  zero_pad = Bits(8)(0)
  return BitsSignal.concat([zero_pad, data_bits])


def transform_truncate_half(data):
  """Transform function that truncates to half width."""
  # Convert to bits to enable slicing
  data_bits = data.as_bits()
  half_width = data_bits.type.width // 2
  return data_bits[0:half_width]


# CHECK-LABEL:   hw.module @TestBundleTransformBasic(in %clk : !seq.clock, in %rst : i1, in %bundle_in : !esi.bundle<[!esi.channel<i8, ValidReady> to "req", !esi.channel<i24, ValidReady> from "resp"]>, out bundle_out : !esi.bundle<[!esi.channel<i16, ValidReady> to "req", !esi.channel<i48, ValidReady> from "resp"]>) attributes {output_file = #hw.output_file<"TestBundleTransformBasic.sv", includeReplicatedOps>} {
# CHECK-NEXT:      %req = esi.bundle.unpack %chanOutput_2 from %bundle_in : !esi.bundle<[!esi.channel<i8, ValidReady> to "req", !esi.channel<i24, ValidReady> from "resp"]>
# CHECK-NEXT:      %rawOutput, %valid = esi.unwrap.vr %req, %ready : !esi.channel<i8, ValidReady>
# CHECK-NEXT:      %c0_i8 = hw.constant 0 : i8
# CHECK-NEXT:      [[R0:%.+]] = comb.concat %c0_i8, %rawOutput : i8, i8
# CHECK-NEXT:      %chanOutput, %ready = esi.wrap.vr [[R0]], %valid : !esi.channel<i16, ValidReady>
# CHECK-NEXT:      %bundle, %resp = esi.bundle.pack %chanOutput : !esi.bundle<[!esi.channel<i16, ValidReady> to "req", !esi.channel<i48, ValidReady> from "resp"]>
# CHECK-NEXT:      %rawOutput_0, %valid_1 = esi.unwrap.vr %resp, %ready_3 : !esi.channel<i48, ValidReady>
# CHECK-NEXT:      [[R1:%.+]] = comb.extract %rawOutput_0 from 0 : (i48) -> i24
# CHECK-NEXT:      %chanOutput_2, %ready_3 = esi.wrap.vr [[R1]], %valid_1 : !esi.channel<i24, ValidReady>
# CHECK-NEXT:      hw.output %bundle : !esi.bundle<[!esi.channel<i16, ValidReady> to "req", !esi.channel<i48, ValidReady> from "resp"]>
@unittestmodule()
class TestBundleTransformBasic(Module):
  """Test basic bundle transform functionality with bidirectional bundle."""

  clk = Clock()
  rst = Input(Bits(1))

  # Bundle input/output for testing
  bundle_in = Input(TestBundleInput)
  bundle_out = Output(TestBundleOutput)

  @generator
  def build(self):
    # Transform the bundle by doubling the width of the req channel
    # and truncating the resp channel to half width
    transformed_bundle = self.bundle_in.transform(
        req=transform_double_width, resp=(Bits(48), transform_truncate_half))

    self.bundle_out = transformed_bundle


# CHECK-LABEL: hw.module @ListWindowToParallel_{{.*}}esi_list_i8{{.*}}(in %clk : !seq.clock, in %rst : i1, in %serial_in :
# Non-zero-width data: the per-item buffer register and forward/buffer mux
# are present.
# CHECK:         %buf_item = seq.compreg.ce sym @buf_item %{{.+}}, %clk, %{{.+}} reset %rst, %{{.+}} : i8
# CHECK:         comb.mux bin %{{.+}}, %buf_item, %{{.+}} {{.+}} : i8
# CHECK:         hw.instance "remaining" sym @remaining @DownCounter_decrement_on_loadFalse_width8
# CHECK:         %state = seq.compreg sym @state %{{.+}}, %clk reset %rst, %{{.+}} : i2
@unittestmodule()
class TestListWindowToParallel(Module):
  """Test transforming a list window to parallel channels."""

  clk = Clock()
  rst = Reset()

  into_type = StructType({'header': Bits(4), 'data': List(Bits(8))})
  data_count_width = 8
  items_per_frame = 1

  serial_lst_in = InputChannel(
      Window.serial_of(into_type, data_count_width, items_per_frame))
  parallel_lst_out = OutputChannel(Window.default_of(into_type))

  @generator
  def build(self):
    to_parallel = ListWindowToParallel(
        Window.serial_of(TestListWindowToParallel.into_type,
                         TestListWindowToParallel.data_count_width,
                         TestListWindowToParallel.items_per_frame))(
                             clk=self.clk,
                             rst=self.rst,
                             serial_in=self.serial_lst_in)
    self.parallel_lst_out = to_parallel.parallel_out


# CHECK-LABEL: hw.module @ListWindowToSerial_{{.*}}esi_list_i8{{.*}}(in %clk : !seq.clock, in %rst : i1, in %parallel_in :
# Non-zero-width data: a data FIFO of element type i8 is instantiated in
# addition to the metadata FIFO. It reads with one cycle of latency, ahead of
# the output: its read register is the head slot, and `data_valid` tracks it.
# CHECK:         seq.fifo depth 8 rd_latency 1 {{.+}} : i8
# CHECK:         seq.fifo depth 2 {{.+}} : !hw.struct<hdr:
# CHECK:         hw.instance "in_list" sym @in_list @ControlReg_num_asserts1_num_resets1
# CHECK:         %data_valid__reg1 = seq.compreg sym @data_valid__reg1 %{{.+}}, %clk reset %rst, %{{.+}} : i1
# CHECK:         %state = seq.compreg sym @state %{{.+}}, %clk reset %rst, %{{.+}} : i2
@unittestmodule()
class TestListWindowToSerial(Module):
  """Test transforming parallel channels into a serial list window."""

  clk = Clock()
  rst = Reset()

  into_type = StructType({'header': Bits(4), 'data': List(Bits(8))})
  data_count_width = 8
  items_per_frame = 1
  fifo_depth = 8

  parallel_lst_in = InputChannel(Window.default_of(into_type))
  serial_lst_out = OutputChannel(
      Window.serial_of(into_type, data_count_width, items_per_frame))

  @generator
  def build(self):
    to_serial = ListWindowToSerial(
        Window.default_of(TestListWindowToSerial.into_type),
        TestListWindowToSerial.data_count_width,
        TestListWindowToSerial.items_per_frame,
        TestListWindowToSerial.fifo_depth)(clk=self.clk,
                                           rst=self.rst,
                                           parallel_in=self.parallel_lst_in)
    self.serial_lst_out = to_serial.serial_out


# Verify ListWindowToParallel/Serial accept list element types of zero
# bitwidth. With zero-width data the per-item buffer register and data FIFO
# are skipped (seq.CompReg / SeqFIFO disallow zero-width types), but the
# modules still elaborate with the same external signatures.
# CHECK-LABEL: hw.module @ListWindowToParallel_{{.*}}esi_list_i0{{.*}}(in %clk : !seq.clock, in %rst : i1, in %serial_in :
# Zero-width data: the per-item buffer register is omitted and the data
# item is forwarded directly into the output struct.
# CHECK-NOT:     @buf_item
# CHECK:         hw.struct_create (%{{.+}}, %{{.+}}, %{{.+}}) : !hw.struct<header: i4, data: i0, last: i1>
# CHECK:         hw.instance "remaining" sym @remaining @DownCounter_decrement_on_loadFalse_width8
# CHECK-NOT:     @buf_item
# CHECK:         %state = seq.compreg sym @state %{{.+}}, %clk reset %rst, %{{.+}} : i2
@unittestmodule()
class TestListWindowToParallelZeroWidth(Module):
  """Test transforming a zero-bitwidth list window to parallel channels."""

  clk = Clock()
  rst = Reset()

  into_type = StructType({'header': Bits(4), 'data': List(Bits(0))})
  data_count_width = 8
  items_per_frame = 1

  serial_lst_in = InputChannel(
      Window.serial_of(into_type, data_count_width, items_per_frame))
  parallel_lst_out = OutputChannel(Window.default_of(into_type))

  @generator
  def build(self):
    to_parallel = ListWindowToParallel(
        Window.serial_of(TestListWindowToParallelZeroWidth.into_type,
                         TestListWindowToParallelZeroWidth.data_count_width,
                         TestListWindowToParallelZeroWidth.items_per_frame))(
                             clk=self.clk,
                             rst=self.rst,
                             serial_in=self.serial_lst_in)
    self.parallel_lst_out = to_parallel.parallel_out


# CHECK-LABEL: hw.module @ListWindowToSerial_{{.*}}esi_list_i0{{.*}}(in %clk : !seq.clock, in %rst : i1, in %parallel_in :
# Zero-width data: only the metadata FIFO is instantiated; no data FIFO.
# CHECK-NOT:     seq.fifo {{.+}} : i0
# CHECK:         seq.fifo depth 2 {{.+}} : !hw.struct<hdr:
# CHECK-NOT:     seq.fifo {{.+}} : i0
# CHECK:         hw.instance "in_list" sym @in_list @ControlReg_num_asserts1_num_resets1
# CHECK-NOT:     seq.fifo {{.+}} : i0
# CHECK:         %state = seq.compreg sym @state %{{.+}}, %clk reset %rst, %{{.+}} : i2
@unittestmodule()
class TestListWindowToSerialZeroWidth(Module):
  """Test transforming zero-bitwidth parallel channels into a serial list
  window."""

  clk = Clock()
  rst = Reset()

  into_type = StructType({'header': Bits(4), 'data': List(Bits(0))})
  data_count_width = 8
  items_per_frame = 1
  fifo_depth = 8

  parallel_lst_in = InputChannel(Window.default_of(into_type))
  serial_lst_out = OutputChannel(
      Window.serial_of(into_type, data_count_width, items_per_frame))

  @generator
  def build(self):
    to_serial = ListWindowToSerial(
        Window.default_of(TestListWindowToSerialZeroWidth.into_type),
        TestListWindowToSerialZeroWidth.data_count_width,
        TestListWindowToSerialZeroWidth.items_per_frame,
        TestListWindowToSerialZeroWidth.fifo_depth)(
            clk=self.clk, rst=self.rst, parallel_in=self.parallel_lst_in)
    self.serial_lst_out = to_serial.serial_out


# CHECK-LABEL: hw.module @ChannelMergeOneValidImpl_{{.*}}num_inputs3_register_outputFalse
# Every input is unwrapped with the *same* `%ready`. This broadcast is the
# property the module exists for: no input's `ready` is a function of any
# sibling's `valid`, so there is no combinational coupling between the inputs.
# If arbitration ever creeps back in, these three stop matching.
# CHECK:         esi.unwrap.vr %{{.+}}, %ready : !esi.channel<i8, ValidReady>
# CHECK:         esi.unwrap.vr %{{.+}}, %ready : !esi.channel<i8, ValidReady>
# CHECK:         esi.unwrap.vr %{{.+}}, %ready : !esi.channel<i8, ValidReady>
# `valid` is a single OR-reduce over the inputs' valids, and the payload is a
# list select on a binary encode of that same vector -- never an OR of masked
# payloads, so only one input's data can reach the output even if the caller
# violates the at-most-one-valid contract. The interleaved `CHECK-NOT`s cover
# the whole span from the last unwrap to the wrap.
# CHECK-NOT:     comb.or {{.*}} : i8
# CHECK:         comb.or bin %{{.+}}, %{{.+}}, %{{.+}} : i1
# CHECK-NOT:     comb.or {{.*}} : i8
# CHECK:         comb.concat %{{.+}}, %{{.+}} {{.*}}: i1, i1
# The payload is read straight out of an array indexed by that select, sized to
# the input count -- no rounding up to a power of two, since under the contract
# the select only ever takes on a real input's index.
# CHECK:         hw.array_create
# CHECK:         hw.array_get %{{.+}}[%{{.+}}] {{.*}}: !hw.array<3xi8>, i2
# CHECK-NOT:     comb.or {{.*}} : i8
# CHECK:         esi.wrap.vr
@unittestmodule()
class TestChannelMergeOneValid(Module):
  """Merge channels which are never simultaneously valid, without
  arbitration."""

  clk = Clock()
  rst = Reset()

  in0 = InputChannel(Bits(8))
  in1 = InputChannel(Bits(8))
  in2 = InputChannel(Bits(8))
  merged_out = OutputChannel(Bits(8))

  @generator
  def build(self):
    self.merged_out = esi.ChannelMergeOneValid([self.in0, self.in1, self.in2],
                                               self.clk,
                                               self.rst,
                                               register_output=False)


# CHECK-LABEL: hw.module @ChannelMergeOneValidImpl_{{.*}}num_inputs2_register_outputTrue
# `register_output=True` is the default every caller gets. It must still
# broadcast one `ready`, and must terminate in a one-stage buffer -- that skid
# is what makes every input's `ready` a flop output, which is the whole point
# of the option. With two inputs the select is a single `valid` bit, so the
# array is indexed directly by it with no encode in between.
# CHECK:         esi.unwrap.vr %{{.+}}, %ready : !esi.channel<i8, ValidReady>
# CHECK:         esi.unwrap.vr %{{.+}}, %ready : !esi.channel<i8, ValidReady>
# CHECK:         comb.or bin %{{.+}}, %{{.+}} : i1
# CHECK:         hw.array_get %{{.+}}[%{{.+}}] {{.*}}: !hw.array<2xi8>, i1
# CHECK:         esi.wrap.vr
# CHECK:         esi.buffer %clk, %rst, %{{.+}} {stages = 1 : i64}
@unittestmodule()
class TestChannelMergeOneValidRegistered(Module):
  """The default `register_output=True` path: skid buffer on the output."""

  clk = Clock()
  rst = Reset()

  in0 = InputChannel(Bits(8))
  in1 = InputChannel(Bits(8))
  merged_out = OutputChannel(Bits(8))

  @generator
  def build(self):
    self.merged_out = esi.ChannelMergeOneValid([self.in0, self.in1], self.clk,
                                               self.rst)


# CHECK-LABEL: hw.module @ChannelMergeOneValidImpl_{{.*}}esi_channel_i0{{.*}}register_outputFalse
# Zero-width payload: there is nothing to select, so the merge degenerates to
# the `valid` OR-reduce and no payload select is built at all.
# CHECK:         esi.unwrap.vr %{{.+}}, %ready : !esi.channel<i0, ValidReady>
# CHECK:         esi.unwrap.vr %{{.+}}, %ready : !esi.channel<i0, ValidReady>
# CHECK-NOT:     hw.array_get
# CHECK:         comb.or bin %{{.+}}, %{{.+}} : i1
# CHECK:         esi.wrap.vr %{{.+}}, %{{.+}} {{.*}}: !esi.channel<i0, ValidReady>
@unittestmodule()
class TestChannelMergeOneValidZeroWidth(Module):
  """Zero-width payloads (pure tokens) take the no-mux path."""

  clk = Clock()
  rst = Reset()

  in0 = InputChannel(Bits(0))
  in1 = InputChannel(Bits(0))
  merged_out = OutputChannel(Bits(0))

  @generator
  def build(self):
    self.merged_out = esi.ChannelMergeOneValid([self.in0, self.in1],
                                               self.clk,
                                               self.rst,
                                               register_output=False)
