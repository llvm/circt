// RUN: circt-translate %s --emit-uhdi --uhdi-indent=0 | FileCheck %s

hw.hierpath private @tap [@Middle::@signal]
hw.module private @Inner() {
  %reference = sv.xmr.ref @tap : !hw.inout<i8>
  %value = sv.read_inout %reference : !hw.inout<i8>
  %nested = dbg.scope "local", "Block"
  dbg.variable "x", %value scope %nested : i8
}
hw.module private @Middle(in %signal : i8 {hw.exportPort = #hw<innerSym@signal>}) {
  %here = dbg.current_scope
  hw.instance "inner" @Inner() -> () scope %here
}
hw.module @Top(in %a: i8) {
  %here = dbg.current_scope
  hw.instance "first" @Middle(signal: %a: i8) -> () scope %here
}
// A named scope inside nested outlined instances owns x. The physical
// reference still resolves through the first outlined instance.
// CHECK: "original":"Top","generated":"Top","vars":{"local":{"$inline":["first","inner","local"]}}
// CHECK-SAME: "original":"Block","generated":"Top","inline_path":["first","inner","local"],"vars":{"x":"first.signal"}
