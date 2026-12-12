// RUN: circt-opt %s --hw-flatten-modules --verify-diagnostics

hw.module @top() {
  // expected-error @+1 {{module self-replacement detected}}
  %q = hw.instance "u" @m(p: %q: i1) -> (q: i1)
  hw.output
}

hw.module private @m(in %p: i1, out q: i1) {
  hw.output %p : i1
}
