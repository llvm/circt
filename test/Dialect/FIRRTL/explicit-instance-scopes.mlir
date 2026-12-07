// RUN: circt-opt --pass-pipeline='builtin.module(firrtl.circuit(firrtl-inliner{emit-debug-info=true}))' %s | FileCheck %s --check-prefix=INLINE
// RUN: circt-opt %s --lower-firrtl-to-hw | FileCheck %s --check-prefix=HW

firrtl.circuit "Top" {
  dbg.module @Alu.debuginfo typeName "Alu"
  firrtl.module @Top() {
    dbg.moduleinfo "SourceTop"
    %alu = dbg.instance "alu" @Alu.debuginfo
    firrtl.instance u17 @Alu() scope %alu
    %here = dbg.current_scope
    firrtl.instance outlined @Alu() scope %here
    firrtl.instance plain @Alu()
  }
  firrtl.module private @Alu() attributes {annotations = [{class = "firrtl.passes.InlineAnnotation"}]} {
    dbg.moduleinfo "SourceALU"
    firrtl.instance kid @Leaf()
    %x = firrtl.constant 1 : !firrtl.uint<1>
    dbg.variable "x", %x : !firrtl.uint<1>
    %group = dbg.scope "group", "Group"
    dbg.variable "y", %x scope %group : !firrtl.uint<1>
  }
  firrtl.module private @Leaf() {
    dbg.moduleinfo "SourceLeaf"
  }
}

// INLINE: %[[ALU:.*]] = dbg.instance "alu" @Alu.debuginfo
// INLINE-NOT: dbg.moduleinfo "SourceALU"
// INLINE: %[[LEAF:.*]] = dbg.scope "kid", "SourceLeaf" scope %[[ALU]]
// INLINE: firrtl.instance u17_kid @Leaf() scope %[[LEAF]]
// INLINE: dbg.variable "x", {{%.*}} scope %[[ALU]]
// INLINE: dbg.scope "group", "Group" scope %[[ALU]]
// INLINE: %[[HERE:.*]] = dbg.current_scope
// INLINE: dbg.variable "x", {{%.*}} scope %[[HERE]]
// INLINE: %[[PLAIN:.*]] = dbg.scope "plain", "SourceALU"
// INLINE: dbg.moduleinfo "SourceALU" scope %[[PLAIN]]
// INLINE: dbg.variable "x", {{%.*}} scope %[[PLAIN]]

// HW: %[[ALU:.*]] = dbg.instance "alu" @Alu
// HW: hw.instance "u17" @Alu() -> () scope %[[ALU]]
// HW: %[[HERE:.*]] = dbg.current_scope
// HW: hw.instance "outlined" @Alu() -> () scope %[[HERE]]
// HW: hw.instance "plain" @Alu() -> (){{$}}
