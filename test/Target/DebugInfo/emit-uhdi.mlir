// RUN: circt-translate --emit-uhdi %s | %PYTHON% -m json.tool --sort-keys --compact | FileCheck %s

// The enum and its containing struct refer to the same renamed signal.
hw.module @Top(in %a: i2) attributes {verilogName = "TopRTL"} {
  %r = sv.reg {hw.verilogName = "state_0"} : !hw.inout<i2> loc("emitted"("Top.sv":8:3))
  %read = sv.read_inout %r : !hw.inout<i2>
  %state = dbg.enum %read, "State", {Idle = 0 : i2, Busy = 1 : i2} : i2
  dbg.variable "state", %state kind reg : !dbg.enum loc("Top.scala":9:5)
  %pair = dbg.array [%a, %a] : i2
  %data = dbg.struct {"state": %state, "pair": %pair} : !dbg.enum, !dbg.array
  %named = dbg.value %data typeName "Payload" : !dbg.struct
  dbg.variable "data", %named kind input : !dbg.value loc(unknown)
  %expr = comb.xor %a, %read : i2
  dbg.variable "tmp", %expr kind node : i2 loc(unknown)
  %outer = dbg.scope "u", "Child" loc(unknown)
  %inner = dbg.scope "v", "Child" scope %outer loc(unknown)
  %c = hw.constant 1 : i2
  dbg.variable "x", %c scope %inner : i2 loc(unknown)
  dbg.variable "x", %a scope %inner : i2 loc(unknown)
  hw.instance "bb" @BB(p: %a: i2) -> () {hw.verilogName = "bb_0"} loc(unknown)
} loc("Top.scala":1:1)

hw.module.extern @BB(in %p: i2 loc(unknown)) attributes {verilogName = "BlackBox"} loc(unknown)

// CHECK:      "bindings":[{"generated":"TopRTL","original":"Top","vars":{
// CHECK-SAME: "bb":{"$inst":"bb_0","module":"BlackBox"}
// CHECK-SAME: "data":{"pair":["a","a"],"state":"state_0"}
// CHECK-SAME: "state":"state_0","tmp":{"$optimized_out":true},"u":{"$inline":["u"]}
// CHECK-SAME: "inline_path":["u"],"original":"Child","vars":{"v":{"$inline":["u","v"]}}
// CHECK-SAME: "inline_path":["u","v"],"original":"Child_1","vars":{"x":{"$const":"0b01"},"x_1":"a"}
// CHECK-SAME: "generated":"BlackBox","original":"BB","vars":{"p":"p"}
// CHECK-SAME: "files":[{"generated":true,"path":"Top.sv"},{"path":"Top.scala"}]
// CHECK-SAME: "generated":{"BlackBox":{"kind":"extern"},"TopRTL":{"signals":{"state_0":{"loc":[0,8,3]}}}}
// CHECK-SAME: "original":{"BB":{"vars":{"p":{"dir":"in","type":0}}}
// CHECK-SAME: "Child_1":{"name":"Child","vars":{"x":{"type":0},"x_1":{"name":"x","type":0}}}
// CHECK-SAME: "Top":{"loc":[1,1,1],"vars":{
// CHECK-SAME: "data":{"dir":"in","type":3}
// CHECK-SAME: "state":{"loc":[1,9,5],"storage":"reg","type":1}
// CHECK-SAME: "tmp":{"node":true,"type":0}
// CHECK-SAME: "profiles":[],"types":[{"kind":"uint","width":2}
// CHECK-SAME: {"base":0,"kind":"enum","name":"State","values":{"Busy":1,"Idle":0}}
// CHECK-SAME: {"elem":0,"kind":"vector","size":2}
// CHECK-SAME: {"fields":[{"name":"state","type":1},{"name":"pair","type":2}],"kind":"struct","name":"Payload"}
// CHECK-SAME: {"kind":"module","module":"Child"}
// CHECK-SAME: {"kind":"module","module":"BB"}
// CHECK-SAME: {"kind":"module","module":"Child_1"}
// CHECK-SAME: "uhdi":"0.1"
