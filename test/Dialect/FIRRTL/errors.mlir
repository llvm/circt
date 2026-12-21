// RUN: circt-opt %s -split-input-file -verify-diagnostics -allow-unregistered-dialect

firrtl.circuit "Top" {
  firrtl.module @Top() {}
  // expected-error @+1 {{linkonce_odr requires public visibility}}
  firrtl.class private @Private() attributes {linkonce_odr} {}
}

// -----

firrtl.circuit "Top" {
  firrtl.module @Top() {}
  // expected-error @+1 {{linkonce_odr requires public visibility}}
  firrtl.class nested @Nested() attributes {linkonce_odr} {}
}

// -----

firrtl.circuit "X" {

firrtl.module @X(in %b : !firrtl.unknowntype) {
  // expected-error @-1 {{unknown FIRRTL dialect type: "unknowntype"}}
}

}

// -----

firrtl.circuit "X" {

firrtl.module @X(in %b : !firrtl.uint<32>, in %d : !firrtl.uint<16>, in %out : !firrtl.uint) {
  // expected-error @+1 {{'firrtl.add' op expected 2 operands, but found 3}}
  %3 = "firrtl.add"(%b, %d, %out) : (!firrtl.uint<32>, !firrtl.uint<16>, !firrtl.uint) -> !firrtl.uint<32>
}

}

// -----


// expected-error @+1 {{'firrtl.module' op expects parent op 'firrtl.circuit'}}
firrtl.module @X() {}

// -----

// expected-error @+1 {{'firrtl.circuit' op must have a non-empty name}}
firrtl.circuit "" {
}

// -----

firrtl.circuit "foo" {
// expected-error @+1 {{requires 1 port directions}}
firrtl.module @foo(in %a : !firrtl.uint<1>) attributes {portDirections = array<i1: true, true>} {}
}

// -----

firrtl.circuit "foo" {
// expected-error @+1 {{requires 1 port names}}
firrtl.module @foo(in %a : !firrtl.uint<1>) attributes {portNames=[]} {}
}

// -----

firrtl.circuit "foo" {
// expected-error @+1 {{port names should all be string attributes}}
firrtl.module @foo(in %a : !firrtl.uint<1>) attributes {portNames=[1 : i1]} {}
}

// -----

firrtl.circuit "foo" {
// expected-error @+1 {{op requires 1 port annotations}}
firrtl.module @foo(in %a : !firrtl.uint<1>) attributes {portAnnotations=[[], []]} {}
}

// -----

firrtl.circuit "foo" {
// expected-error @+1 {{annotations must be dictionaries or subannotations}}
firrtl.module @foo(in %a: !firrtl.uint<1> ["hello"]) {}
}

// -----

firrtl.circuit "foo" {
// expected-error @+1 {{requires one region}}
"firrtl.module"() ( { }, { })
   {sym_name = "foo", convention = #firrtl<convention internal>,
    portTypes = [!firrtl.uint], portDirections = array<i1: true>,
    portNames = ["in0"], portAnnotations = [], portSymbols = []} : () -> ()
}

// -----

firrtl.circuit "foo" {
// expected-error @+1 {{'firrtl.module' op requires attribute 'portLocations'}}
"firrtl.module"() ( {
  ^entry:
}) { sym_name = "foo", convention = #firrtl<convention internal>,
    portTypes = [!firrtl.uint], portDirections = array<i1: true>,
    portNames = ["in0"], portAnnotations = [], portSymbols = []} : () -> ()
}

// -----

firrtl.circuit "foo" {
// expected-error @+1 {{requires 1 port locations}}
"firrtl.module"() ( {
  ^entry:
}) {sym_name = "foo", convention = #firrtl<convention internal>,
    portTypes = [!firrtl.uint], portDirections = array<i1: true>,
    portNames = ["in0"], portAnnotations = [], portSymbols = [],
    portLocations = []} : () -> ()
}




// -----

firrtl.circuit "foo" {
// expected-error @+1 {{entry block must have 1 arguments to match module signature}}
"firrtl.module"() ( {
  ^entry:
}) {sym_name = "foo", convention = #firrtl<convention internal>,
    portTypes = [!firrtl.uint], portDirections = array<i1: true>,
    portNames = ["in0"], portAnnotations = [], portSymbols = [],
    portLocations = [loc("loc")]} : () -> ()
}

// -----

firrtl.circuit "foo" {
// expected-error @+1 {{block argument types should match signature types}}
"firrtl.module"() ( {
  ^entry(%a: i1):
}) {sym_name = "foo", convention = #firrtl<convention internal>,
    portTypes = [!firrtl.uint], portDirections = array<i1: true>,
    portNames = ["in0"], portAnnotations = [], portSymbols = [],
    portLocations = [loc("foo")]} : () -> ()
}

// -----

firrtl.circuit "Foo" {
firrtl.module @Foo() {
  // expected-error @+1 {{invalid kind of type specified}}
  firrtl.constant 100 : !firrtl.bundle<>
}
}

// -----

firrtl.circuit "Foo" {
firrtl.module @Foo() {
  // expected-error @+1 {{constant out of range for result type}}
  firrtl.constant 100 : !firrtl.uint<4>
}
}

// -----

firrtl.circuit "Foo" {
firrtl.module @Foo() {
  // expected-error @+1 {{constant out of range for result type}}
  firrtl.constant -100 : !firrtl.sint<4>
}
}

// -----

firrtl.circuit "Foo" {
firrtl.module @Foo() {
  // expected-error @+1 {{constant out of range for result type}}
  firrtl.constant -2 : !firrtl.sint<1>
}
}

// -----

firrtl.circuit "Foo" {
firrtl.module @Foo() {
  // expected-error @+1 {{special constants can only be 0 or 1}}
  firrtl.specialconstant 2 : !firrtl.clock
}
}

// -----

firrtl.circuit "Foo" {
firrtl.module @Foo() {
  // expected-error @+1 {{special constants can only be 0 or 1}}
  firrtl.specialconstant 2 : !firrtl.reset
}
}

// -----

firrtl.circuit "Foo" {
firrtl.module @Foo() {
  // expected-error @+1 {{special constants can only be 0 or 1}}
  firrtl.specialconstant 2 : !firrtl.asyncreset
}
}

// -----

firrtl.circuit "Foo" {
  firrtl.module @Foo(in %clk: !firrtl.clock, in %reset: !firrtl.uint<2>) {
    %zero = firrtl.constant 0 : !firrtl.uint<1>
    // expected-error @+1 {{'firrtl.regreset' op operand #1 must be Reset, but got '!firrtl.uint<2>'}}
    %a = firrtl.regreset %clk, %reset, %zero {name = "a"} : !firrtl.clock, !firrtl.uint<2>, !firrtl.uint<1>, !firrtl.uint<1>
  }
}

// -----

firrtl.circuit "Foo" {
  firrtl.module @Foo() {
  // expected-error @+1 {{'firrtl.mem' op attribute 'writeLatency' failed to satisfy constraint: 32-bit signless integer attribute whose minimum value is 1}}
    %m = firrtl.mem Undefined {depth = 32 : i64, name = "m", portNames = ["rw"], readLatency = 0 : i32, writeLatency = 0 : i32} : !firrtl.bundle<>
  }
}

// -----

firrtl.circuit "Foo" {
  // expected-error @+1 {{'firrtl.extmodule' op attribute 'defname' with value "Bar" conflicts with the name of another module in the circuit}}
  firrtl.extmodule @Foo() attributes { defname = "Bar" }
  // expected-note @+1 {{previous module declared here}}
  firrtl.module @Bar() {}
  // Allow an extmodule to conflict with its own symbol name
  firrtl.extmodule @Baz() attributes { defname = "Baz" }

}

// -----

firrtl.circuit "Foo" {
  // expected-note @+1 {{previous extmodule definition occurred here}}
  firrtl.extmodule @Foo(in a : !firrtl.uint<1>) attributes { defname = "Foo" }
  // expected-error @+1 {{'firrtl.extmodule' op with 'defname' attribute "Foo" has 0 ports which is different from a previously defined extmodule with the same 'defname' which has 1 ports}}
  firrtl.extmodule @Bar() attributes { defname = "Foo" }
}

// -----

firrtl.circuit "Foo" {
  // expected-note @+1 {{previous extmodule definition occurred here}}
  firrtl.extmodule @Foo(in a : !firrtl.uint<1>) attributes { defname = "Foo" }
  // expected-error @+1 {{'firrtl.extmodule' op with 'defname' attribute "Foo" has a port with name "b" which does not match the name of the port in the same position of a previously defined extmodule with the same 'defname', expected port to have name "a"}}
  firrtl.extmodule @Foo_(in b : !firrtl.uint<1>) attributes { defname = "Foo" }
}

// -----

firrtl.circuit "Foo" {
  firrtl.extmodule @Foo<width: i32 = 2>(in a : !firrtl.uint<2>) attributes { defname = "Foo" }
  // expected-note @+1 {{previous extmodule definition occurred here}}
  firrtl.extmodule @Bar(in a : !firrtl.uint<1>) attributes { defname = "Foo" }
  // expected-error @+1 {{'firrtl.extmodule' op with 'defname' attribute "Foo" has a port with name "a" which has a different type '!firrtl.uint<2>' which does not match the type of the port in the same position of a previously defined extmodule with the same 'defname', expected port to have type '!firrtl.uint<1>'}}
  firrtl.extmodule @Baz(in a : !firrtl.uint<2>) attributes { defname = "Foo" }
}

// -----

firrtl.circuit "Foo" {
  // expected-note @+1 {{previous extmodule definition occurred here}}
  firrtl.extmodule @Foo(in a : !firrtl.uint<1>) attributes { defname = "Foo" }
  // expected-error @+1 {{'firrtl.extmodule' op with 'defname' attribute "Foo" has a port with name "a" which has a different type '!firrtl.sint<1>' which does not match the type of the port in the same position of a previously defined extmodule with the same 'defname', expected port to have type '!firrtl.uint<1>'}}
  firrtl.extmodule @Foo_(in a : !firrtl.sint<1>) attributes { defname = "Foo" }
}

// -----

firrtl.circuit "Foo" {

  // expected-note @+1 {{previous extmodule definition occurred here}}
  firrtl.extmodule @Foo<width: i32 = 2>(in a : !firrtl.uint<2>) attributes { defname = "Foo" }
  // expected-error @+1 {{'firrtl.extmodule' op with 'defname' attribute "Foo" has a port with name "a" which has a different type '!firrtl.sint' which does not match the type of the port in the same position of a previously defined extmodule with the same 'defname', expected port to have type '!firrtl.uint'}}
  firrtl.extmodule @Bar(in a : !firrtl.sint<1>) attributes { defname = "Foo" }

}

// -----

firrtl.circuit "Foo" {
  // expected-error @+1 {{has unknown extmodule parameter value 'width' = @Foo}}
  firrtl.extmodule @Foo<width: none = @Foo>(in a : !firrtl.uint<2>) attributes { defname = "Foo" }
}

// -----

firrtl.circuit "Foo" {
  firrtl.extmodule @Foo()
  // expected-error @+1 {{'firrtl.instance' op expects parent op to be one of 'firrtl.contract, firrtl.module, firrtl.layerblock, firrtl.match, firrtl.when, sv.ifdef'}}
  firrtl.instance "" @Foo()
}

// -----

firrtl.circuit "Foo" {
  // expected-note @+1 {{original module declared here}}
  firrtl.module @Callee(in %arg0: !firrtl.uint<1>) { }
  firrtl.module @Foo() {
    // expected-error @+1 {{'firrtl.instance' op result type for "arg0" must be '!firrtl.uint<1>', but got '!firrtl.uint<2>'}}
    %a = firrtl.instance "" @Callee(in arg0: !firrtl.uint<2>)
  }
}

// -----

firrtl.circuit "Foo" {
  // expected-note @+1 {{original module declared here}}
  firrtl.module @Callee(in %arg0: !firrtl.uint<1> ) { }
  firrtl.module @Foo() {
    // expected-error @+1 {{'firrtl.instance' op has a wrong number of results; expected 1 but got 0}}
    firrtl.instance "" @Callee()
  }
}

// -----

firrtl.circuit "Foo" {
  // expected-note @+1 {{original module declared here}}
  firrtl.module @Callee(in %arg0: !firrtl.uint<1>, in %arg1: !firrtl.bundle<valid: uint<1>>) { }
  firrtl.module @Foo() {
    // expected-error @+1 {{'firrtl.instance' op result type for "arg1" must be '!firrtl.bundle<valid: uint<1>>', but got '!firrtl.bundle<valid: uint<2>>'}}
    %a:2 = firrtl.instance "" @Callee(in arg0: !firrtl.uint<1>, in arg1: !firrtl.bundle<valid: uint<2>>)
  }
}

// -----

firrtl.circuit "Foo" {
  // expected-note @+1 {{original module declared here}}
  firrtl.module @Callee(in %arg0: !firrtl.uint<1>, in %arg1: !firrtl.bundle<valid: uint<1>>) { }
  firrtl.module @Foo() {
    // expected-error @+1 {{'firrtl.instance' op name for port 1 must be "arg1", but got "xxx"}}
    %a:2 = firrtl.instance "" @Callee(in arg0: !firrtl.uint<1>, in xxx: !firrtl.bundle<valid: uint<1>>)
  }
}

// -----

firrtl.circuit "Foo" {
  // expected-note @+1 {{original module declared here}}
  firrtl.module @Callee(in %arg0: !firrtl.uint<1>, in %arg1: !firrtl.bundle<valid: uint<1>>) { }
  firrtl.module @Foo() {
    // expected-error @+1 {{'firrtl.instance' op direction for "arg1" must be "in", but got "out"}}
    %a:2 = firrtl.instance "" @Callee(in arg0: !firrtl.uint<1>, out arg1: !firrtl.bundle<valid: uint<1>>)
  }
}

// -----

// https://github.com/llvm/circt/issues/5788
firrtl.circuit "InstanceCannotHavePortSymbols" {
  firrtl.extmodule @Ext(in in : !firrtl.uint<1>)
  firrtl.module @InstanceCannotHavePortSymbols() {
    // Not great diagnostic, but this should never happen so don't bother checking for it.
    // expected-error @below {{expected ')'}}
    %foo_in = firrtl.instance foo @Ext(in in : !firrtl.uint<1> sym @sym)
  }
}

// -----

firrtl.circuit "ExtModuleKnowsOfMissingLayer" {
  // expected-error @below {{op knows undefined layer '@A'}}
  firrtl.extmodule @Ext() attributes {knownLayers=[@A]}
}

// -----

firrtl.circuit "ExtModuleUsesUnknownLayerInProbeColor" {
  firrtl.layer @A bind {}

  // expected-error @below {{op references unknown layers}}
  // expected-note  @below {{unknown layers: @A}}
  firrtl.extmodule @Ext(out p: !firrtl.probe<uint<1>, @A>)

}

// -----

firrtl.circuit "ExtModuleUseUnkownLayerInEnableLayerSpec" {
  firrtl.layer @A bind {}

  // expected-error @below {{op references unknown layers}}
  // expected-note  @below {{unknown layers: @A}}
  firrtl.extmodule @Ext() attributes {layers=[@A]}
}

// -----

firrtl.circuit "InstanceMissingLayers" {
  firrtl.layer @A bind {}
  // expected-note @below {{original module declared here}}
  firrtl.extmodule @Ext(in in : !firrtl.uint<1>) attributes {knownLayers = [@A], layers = [@A]}
  firrtl.module @InstanceMissingLayers() {
    // expected-error @below {{'firrtl.instance' op layers must be [@A], but got []}}
    %foo_in = firrtl.instance foo @Ext(in in : !firrtl.uint<1>)
  }
}

// -----

firrtl.circuit "EmptySym" {
  firrtl.module @EmptySym() {
    // expected-error @below {{inner symbol cannot have empty name}}
    %w = firrtl.wire sym @"" : !firrtl.uint<5>
  }
}

// -----

firrtl.circuit "EmptySymField" {
  firrtl.module @EmptySymField() {
    // expected-error @below {{inner symbol cannot have empty name}}
    %w = firrtl.wire sym [<@"",0,public>] : !firrtl.uint<5>
  }
}

// -----

firrtl.circuit "NoSymsSym" {
  firrtl.module @NoSymsSym() {
    // expected-error @below {{has empty list of inner symbols}}
    %w = firrtl.wire sym [] : !firrtl.uint<5>
  }
}

// -----

firrtl.circuit "X" {

firrtl.module @X(in %a : !firrtl.uint<4>) {
  // expected-error @below {{failed to infer returned types}}
  // expected-error @+1 {{high must be equal or greater than low, but got high = 3, low = 4}}
  %0 = firrtl.bits %a 3 to 4 : (!firrtl.uint<4>) -> !firrtl.uint<2>
}

}

// -----

firrtl.circuit "X" {

firrtl.module @X(in %a : !firrtl.uint<4>) {
  // expected-error @below {{failed to infer returned types}}
  // expected-error @+1 {{high must be smaller than the width of input, but got high = 4, width = 4}}
  %0 = firrtl.bits %a 4 to 3 : (!firrtl.uint<4>) -> !firrtl.uint<2>
}

}

// -----

firrtl.circuit "X" {

firrtl.module @X(in %a : !firrtl.uint<4>) {
  // expected-error @below {{failed to infer returned types}}
  // expected-error @+1 {{'firrtl.bits' op inferred type(s) '!firrtl.uint<3>' are incompatible with return type(s) of operation '!firrtl.uint<2>'}}
  %0 = firrtl.bits %a 3 to 1 : (!firrtl.uint<4>) -> !firrtl.uint<2>
}

}

// -----

firrtl.circuit "BadPort" {
  firrtl.module @BadPort(in %a : !firrtl.uint<1>) {
    // expected-error @+1 {{'firrtl.attach' op operand #0 must be variadic of analog type, but got '!firrtl.uint<1>'}}
    firrtl.attach %a, %a : !firrtl.uint<1>, !firrtl.uint<1>
  }
}

// -----

firrtl.circuit "BadAdd" {
  firrtl.module @BadAdd(in %a : !firrtl.uint<1>) {
    // expected-error @below {{failed to infer returned types}}
    // expected-error @+1 {{'firrtl.add' op inferred type(s) '!firrtl.uint<2>' are incompatible with return type(s) of operation '!firrtl.uint<1>'}}
    firrtl.add %a, %a : (!firrtl.uint<1>, !firrtl.uint<1>) -> !firrtl.uint<1>
  }
}

// -----

firrtl.circuit "StructCast" {
  firrtl.module @StructCast() {
    %a = firrtl.wire : !firrtl.bundle<valid: uint<1>, ready: uint<1>, data: uint<64>>
    // expected-error @+1 {{bundle and struct have different number of fields}}
    %b = firrtl.hwStructCast %a : (!firrtl.bundle<valid: uint<1>, ready: uint<1>, data: uint<64>>) -> (!hw.struct<valid: i1, ready: i1>)
  }
}

// -----

firrtl.circuit "StructCast2" {
  firrtl.module @StructCast2() {
    %a = firrtl.wire : !firrtl.bundle<valid: uint<1>>
    // expected-error @+1 {{field names don't match 'valid', 'yovalid'}}
    %b = firrtl.hwStructCast %a : (!firrtl.bundle<valid: uint<1>>) -> (!hw.struct<yovalid: i1>)
  }
}

// -----

firrtl.circuit "StructCast3" {
  firrtl.module @StructCast3() {
    %a = firrtl.wire : !firrtl.bundle<valid: uint<1>>
    // expected-error @+1 {{size of field 'valid' don't match 1, 2}}
    %b = firrtl.hwStructCast %a : (!firrtl.bundle<valid: uint<1>>) -> (!hw.struct<valid: i2>)
  }
}

// -----

firrtl.circuit "OutOfOrder" {
  firrtl.module @OutOfOrder(in %a: !firrtl.uint<32>) {
    // expected-error @+1 {{operand #0 does not dominate this use}}
    %0 = firrtl.add %1, %1 : (!firrtl.uint<33>, !firrtl.uint<33>) -> !firrtl.uint<34>
    // expected-note @+1 {{operand defined here}}
    %1 = firrtl.add %a, %a : (!firrtl.uint<32>, !firrtl.uint<32>) -> !firrtl.uint<33>
  }
}

// -----

firrtl.circuit "CombMemInvalidReturnType" {
  firrtl.module @CombMemInvalidReturnType() {
    // expected-error @+1 {{'chirrtl.combmem' op result #0 must be a behavioral memory, but got '!firrtl.uint<1>'}}
    %mem = chirrtl.combmem : !firrtl.uint<1>
  }
}

// -----

firrtl.circuit "CombMemNonPassiveReturnType" {
  firrtl.module @CombMemNonPassiveReturnType() {
    // expected-error @+1 {{behavioral memory element type must be passive}}
    %mem = chirrtl.combmem : !chirrtl.cmemory<bundle<a flip : uint<1>>, 1>
  }
}

// -----

firrtl.circuit "CombMemPerFieldSym" {
  firrtl.module @CombMemPerFieldSym() {
    // expected-error @below {{op does not support per-field inner symbols}}
    %mem = chirrtl.combmem sym [<@x,1,public>] : !chirrtl.cmemory<bundle<a: uint<1>>, 1>
  }
}

// -----

firrtl.circuit "InstMultipleSyms" {
  firrtl.module @Empty() {}
  firrtl.module @InstMultipleSyms() {
    // expected-error @below {{op has more than one symbol defined: 'x', 'y'}}
    firrtl.instance empty sym [<@x,0,public>,<@y,0,public>] @Empty()
  }
}

// -----

firrtl.circuit "PortMultSymbol" {
   // expected-error @below {{verification of inner symbols failed on port 0 with name "x": cannot assign multiple symbol names to the field id 0}}
  firrtl.module @PortMultSymbol(in %x : !firrtl.uint<5>) attributes { portSymbols = [#hw<innerSym[<@foo,0,public>,<@bar,0,public>]>] } {
  }
}

// -----

firrtl.circuit "SeqMemInvalidReturnType" {
  firrtl.module @SeqMemInvalidReturnType() {
    // expected-error @+1 {{'chirrtl.seqmem' op result #0 must be a behavioral memory, but got '!firrtl.uint<1>'}}
    %mem = chirrtl.seqmem Undefined : !firrtl.uint<1>
  }
}

// -----

firrtl.circuit "SeqMemNonPassiveReturnType" {
  firrtl.module @SeqMemNonPassiveReturnType() {
    // expected-error @+1 {{behavioral memory element type must be passive}}
    %mem = chirrtl.seqmem Undefined : !chirrtl.cmemory<bundle<a flip : uint<1>>, 1>
  }
}

// -----

firrtl.circuit "SeqMemPerFieldSym" {
  firrtl.module @SeqMemPerFieldSym() {
    // expected-error @below {{does not support per-field inner symbols, but has inner symbol 'x' with non-zero field id 1}}
    %mem = chirrtl.seqmem sym [<@x,1,public>] Undefined : !chirrtl.cmemory<bundle<a: uint<1>>, 1>
  }
}

// -----

firrtl.circuit "SeqCombMemDupSym" {
  firrtl.module @SeqCombMemDupSym() {
    // expected-note @below {{see existing inner symbol definition here}}
    %smem = chirrtl.seqmem sym @x Undefined : !chirrtl.cmemory<bundle<a: uint<1>>, 1>
    // expected-error @below {{redefinition of inner symbol named 'x'}}
    %cmem = chirrtl.combmem sym @x : !chirrtl.cmemory<bundle<a: uint<1>>, 1>
  }
}

// -----

firrtl.circuit "MemoryPortInvalidReturnType" {
  firrtl.module @MemoryPortInvalidReturnType(in %sel : !firrtl.uint<8>, in %clock : !firrtl.clock) {
    %mem = chirrtl.combmem : !chirrtl.cmemory<uint<8>, 8>
    // expected-error @+1 {{'chirrtl.memoryport' op port should be used by a chirrtl.memoryport.access}}
    %memoryport_data, %memoryport_port = chirrtl.memoryport Infer %mem {name = "memoryport"} : (!chirrtl.cmemory<uint<8>, 8>) -> (!firrtl.uint<8>, !chirrtl.cmemoryport)
  }
}

// -----

firrtl.circuit "MemoryPortInvalidReturnType" {
  firrtl.module @MemoryPortInvalidReturnType(in %sel : !firrtl.uint<8>, in %clock : !firrtl.clock) {
    %mem = chirrtl.combmem : !chirrtl.cmemory<uint<8>, 8>
    // expected-error @below {{failed to infer returned types}}
    // expected-error @+1 {{'chirrtl.memoryport' op inferred type(s) '!firrtl.uint<8>', '!chirrtl.cmemoryport' are incompatible with return type(s) of operation '!firrtl.uint<9>', '!chirrtl.cmemoryport'}}
    %memoryport_data, %memoryport_port = chirrtl.memoryport Infer %mem {name = "memoryport"} : (!chirrtl.cmemory<uint<8>, 8>) -> (!firrtl.uint<9>, !chirrtl.cmemoryport)
    chirrtl.memoryport.access %memoryport_port[%sel], %clock : !chirrtl.cmemoryport, !firrtl.uint<8>, !firrtl.clock
  }
}

// -----

firrtl.circuit "MemoryInvalidmask" {
  firrtl.module @MemoryInvalidmask() {
    // expected-error @+1 {{'firrtl.mem' op the mask width cannot be greater than data width}}
    %memory_rw = firrtl.mem Undefined {depth = 16 : i64, name = "memory", portNames = ["rw"], readLatency = 0 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, rdata flip: uint<8>, wmode: uint<1>, wdata: uint<8>, wmask: uint<9>>
  }
}
// -----

firrtl.circuit "MemoryNegativeReadLatency" {
  firrtl.module @MemoryNegativeReadLatency() {
    // expected-error @+1 {{'firrtl.mem' op attribute 'readLatency' failed to satisfy constraint}}
    %memory_r = firrtl.mem Undefined {depth = 16 : i64, name = "memory", portNames = ["r", "rw", "w"], readLatency = -1 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data flip: uint<8>>
  }
}

// -----

firrtl.circuit "MemoryZeroWriteLatency" {
  firrtl.module @MemoryZeroWriteLatency() {
    // expected-error @+1 {{'firrtl.mem' op attribute 'writeLatency' failed to satisfy constraint}}
    %memory_r = firrtl.mem Undefined {depth = 16 : i64, name = "memory", portNames = ["r", "rw", "w"], readLatency = 0 : i32, writeLatency = 0 : i32} : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data flip: uint<8>>
  }
}

// -----

firrtl.circuit "MemoryZeroDepth" {
  firrtl.module @MemoryZeroDepth() {
    // expected-error @+1 {{'firrtl.mem' op attribute 'depth' failed to satisfy constraint}}
    %memory_r = firrtl.mem Undefined {depth = 0 : i64, name = "memory", portNames = ["r", "rw", "w"], readLatency = 0 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data flip: uint<8>>
  }
}

// -----

firrtl.circuit "MemoryBadPortType" {
  firrtl.module @MemoryBadPortType() {
    // expected-error @+1 {{'firrtl.mem' op has an invalid type on port "r"}}
    %memory_r = firrtl.mem Undefined {depth = 16 : i64, name = "memory", portNames = ["r"], readLatency = 0 : i32, writeLatency = 1 : i32} : !firrtl.uint<1>
  }
}

// -----

firrtl.circuit "MemoryPortNamesCollide" {
  firrtl.module @MemoryPortNamesCollide() {
    // expected-error @+1 {{'firrtl.mem' op has non-unique port name "r"}}
    %memory_r, %memory_r_0 = firrtl.mem Undefined {depth = 16 : i64, name = "memory", portNames = ["r", "r"], readLatency = 0 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data flip: uint<8>>, !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data flip: uint<8>>
  }
}

// -----

firrtl.circuit "MemoryUnexpectedNumberOfFields" {
  firrtl.module @MemoryUnexpectedNumberOfFields() {
    // expected-error @+1 {{'firrtl.mem' op has an invalid type on port "r"}}
    %memory_r = firrtl.mem Undefined {depth = 16 : i64, name = "memory", portNames = ["r"], readLatency = 0 : i32, writeLatency = 1 : i32} : !firrtl.bundle<a: uint<1>>
  }
}

// -----

firrtl.circuit "MemoryMissingDataField" {
  firrtl.module @MemoryMissingDataField() {
    // expected-error @+1 {{'firrtl.mem' op has an invalid type on port}}
    %memory_r = firrtl.mem Undefined {depth = 16 : i64, name = "memory", portNames = ["r"], readLatency = 0 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, rdata flip: uint<8>>
  }
}

// -----

firrtl.circuit "MemoryMissingDataField2" {
  firrtl.module @MemoryMissingDataField2() {
    // expected-error @+1 {{'firrtl.mem' op has an invalid type on port}}
    %memory_rw = firrtl.mem Undefined {depth = 16 : i64, name = "memory2", portNames = ["rw"], readLatency = 0 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, rdata flip: uint<8>, wmode: uint<1>, writedata: uint<8>, wmask: uint<1>>
  }
}

// -----

firrtl.circuit "MemoryDataNotPassive" {
  firrtl.module @MemoryDataNotPassive() {
    // expected-error @+1 {{'firrtl.mem' op has non-passive data type on port "r" (memory types must be passive)}}
    %memory_r = firrtl.mem Undefined {depth = 16 : i64, name = "memory", portNames = ["r"], readLatency = 0 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data flip: bundle<a flip: uint<8>, b: uint<8>>>
  }
}

// -----

firrtl.circuit "MemoryDataContainsAnalog" {
  firrtl.module @MemoryDataContainsAnalog() {
    // expected-error @+1 {{'firrtl.mem' op has a data type that contains an analog type on port "r" (memory types cannot contain analog types)}}
    %memory_r = firrtl.mem Undefined {depth = 16 : i64, name = "memory", portNames = ["r"], readLatency = 0 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data flip: bundle<a: uint<8>, b: analog<8>>>
  }
}

// -----

firrtl.circuit "MemoryPortInvalidReadKind" {
  firrtl.module @MemoryPortInvalidReadKind() {
    // expected-error @+1 {{'firrtl.mem' op has an invalid type on port}}
    %memory_r= firrtl.mem Undefined {depth = 16 : i64, name = "memory", portNames = ["r"], readLatency = 0 : i32, writeLatency = 1 : i32} : !firrtl.bundle<BAD: uint<4>, en: uint<1>, clk: clock, data flip: uint<8>>
  }
}

// -----

firrtl.circuit "MemoryPortInvalidWriteKind" {
  firrtl.module @MemoryPortInvalidWriteKind() {
    // expected-error @+1 {{'firrtl.mem' op has an invalid type on port}}
    %memory_r= firrtl.mem Undefined {depth = 16 : i64, name = "memory", portNames = ["w"], readLatency = 0 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data: uint<8>, BAD: uint<1>>
  }
}

// -----

firrtl.circuit "MemoryPortInvalidReadWriteKind" {
  firrtl.module @MemoryPortInvalidReadWriteKind() {
    // expected-error @+1 {{'firrtl.mem' op has an invalid type on port}}
    %memory_r= firrtl.mem Undefined {depth = 16 : i64, name = "memory", portNames = ["rw"], readLatency = 0 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, rdata flip: uint<8>, wmode: uint<1>, wdata: uint<8>, BAD: uint<1>>
  }
}

// -----

firrtl.circuit "MemoryPortsWithDifferentTypes" {
  firrtl.module @MemoryPortsWithDifferentTypes() {
    // expected-error @+1 {{'firrtl.mem' op port "r1" has a different type than port "r0" (expected '!firrtl.uint<8>', but got '!firrtl.sint<8>')}}
    %memory_r0, %memory_r1 = firrtl.mem Undefined {depth = 16 : i64, name = "memory", portNames = ["r0", "r1"], readLatency = 0 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data flip: uint<8>>, !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data flip: sint<8>>
  }
}

// -----

firrtl.circuit "SubfieldOpWithIntegerFieldIndex" {
  firrtl.module @SubfieldOpFieldError() {
    %w = firrtl.wire  : !firrtl.bundle<a: uint<2>, b: uint<2>>
    // expected-error @+1 {{'firrtl.subfield' expected valid keyword or string}}
    %w_a = firrtl.subfield %w[2] : !firrtl.bundle<a : uint<2>, b : uint<2>>
  }
}

// -----

firrtl.circuit "SubfieldOpFieldUnknown" {
  firrtl.module @SubfieldOpFieldError() {
    %w = firrtl.wire  : !firrtl.bundle<a: uint<2>, b: uint<2>>
    // expected-error @+1 {{'firrtl.subfield' unknown field c in bundle type '!firrtl.bundle<a: uint<2>, b: uint<2>>'}}
    %w_a = firrtl.subfield %w[c] : !firrtl.bundle<a : uint<2>, b : uint<2>>
  }
}

// -----

firrtl.circuit "SubfieldOpInputTypeMismatch" {
  firrtl.module @SubfieldOpFieldError() {
    %w = firrtl.wire : !firrtl.bundle<a: uint<2>, b: uint<2>>
    // expected-error @+2 {{use of value '%w' expects different type than prior uses}}
    // expected-note  @-2 {{prior use here}}
    %w_a = firrtl.subfield %w[a] : !firrtl.uint<1>
  }
}

// -----

firrtl.circuit "SubfieldOpNonBundleInputType" {
  firrtl.module @SubfieldOpFieldError() {
    %w = firrtl.wire : !firrtl.uint<1>
    // expected-error @+1 {{'firrtl.subfield' input must be bundle type, got '!firrtl.uint<1>'}}
    %w_a = firrtl.subfield %w[a] : !firrtl.uint<1>
  }
}

// -----

firrtl.circuit "BitCast1" {
  firrtl.module @BitCast1() {
    %a = firrtl.wire : !firrtl.bundle<valid: uint<1>, ready: uint<1>, data: uint>
    // expected-error @+1 {{bitwidth cannot be determined for input operand type}}
    %b = firrtl.bitcast %a : (!firrtl.bundle<valid: uint<1>, ready: uint<1>, data: uint>) -> (!firrtl.uint<6>)
  }
}

// -----

firrtl.circuit "BitCast2" {
  firrtl.module @BitCast2() {
    %a = firrtl.wire : !firrtl.bundle<valid: uint<1>, ready: uint<1>, data: uint<1>>
    // expected-error @+1 {{the bitwidth of input (3) and result (6) don't match}}
    %b = firrtl.bitcast %a : (!firrtl.bundle<valid: uint<1>, ready: uint<1>, data: uint<1>>) -> (!firrtl.uint<6>)
  }
}

// -----

firrtl.circuit "BitCast4" {
  firrtl.module @BitCast4() {
    %a = firrtl.wire : !firrtl.analog
    // expected-error @+1 {{bitwidth cannot be determined for input operand type}}
    %b = firrtl.bitcast %a : (!firrtl.analog) -> (!firrtl.uint<1>)
  }
}

// -----

firrtl.circuit "BitCast5" {
  firrtl.module @BitCast5() {
    %a = firrtl.wire : !firrtl.uint<3>
    // expected-error @below {{'firrtl.bitcast' op result #0 must be a passive base type (contain no flips), but got}}
    %b = firrtl.bitcast %a : (!firrtl.uint<3>) -> (!firrtl.bundle<valid flip: uint<1>, ready: uint<1>, data: uint<1>>)
  }
}

// -----

firrtl.circuit "NLAWithNestedReference" {
firrtl.module @NLAWithNestedReference() { }
// expected-error @below {{only one nested reference is allowed}}
hw.hierpath private @nla [@A::@B::@C]
}

// -----


firrtl.circuit "LowerToBind" {
 // expected-error @+1 {{the instance path cannot be empty}}
hw.hierpath private @NLA1 []
hw.hierpath private @NLA2 [@LowerToBind::@s1]
firrtl.module @InstanceLowerToBind() {}
firrtl.module @LowerToBind() {
  firrtl.instance foo sym @s1 {lowerToBind} @InstanceLowerToBind()
}
}

// -----

firrtl.circuit "NLATop" {

 // expected-error @+1 {{the instance path can only contain inner sym reference, only the leaf can refer to a module symbol}}
  hw.hierpath private @nla [@NLATop::@test, @Aardvark, @Zebra]
  hw.hierpath private @nla_1 [@NLATop::@test,@Aardvark::@test_1, @Zebra]
  firrtl.module @NLATop() {
    firrtl.instance test  sym @test @Aardvark()
    firrtl.instance test2 @Zebra()
  }

  firrtl.module @Aardvark() {
    firrtl.instance test sym @test @Zebra()
    firrtl.instance test1 sym @test_1 @Zebra()
  }

  firrtl.module @Zebra() {
  }
}

// -----

firrtl.circuit "NLATop1" {
  // expected-error @+1 {{instance path is incorrect. Expected "Aardvark". Instead found: "Zebra"}}
  hw.hierpath private @nla [@NLATop1::@test, @Zebra::@test,@Aardvark::@test]
  hw.hierpath private @nla_1 [@NLATop1::@test,@Aardvark::@test_1, @Zebra]
  firrtl.module @NLATop1() {
    firrtl.instance test  sym @test @Aardvark()
    firrtl.instance test2 @Zebra()
  }

  firrtl.module @Aardvark() {
    firrtl.instance test sym @test @Zebra()
    firrtl.instance test1 sym @test_1 @Zebra()
  }

  firrtl.module @Zebra() {
    firrtl.instance test sym @test @Ext()
    firrtl.instance test1 sym @test_1 @Ext()
  }

  firrtl.module @Ext() {
  }
}

// -----

// This should not error out. Note that there is no symbol on the %bundle. This handles a special case, when the nonlocal is applied to a subfield.
firrtl.circuit "fallBackName" {

  hw.hierpath private @nla [@fallBackName::@test, @Aardvark::@test, @Zebra::@bundle]
  hw.hierpath private @nla_1 [@fallBackName::@test,@Aardvark::@test_1, @Zebra]
  firrtl.module @fallBackName() {
    firrtl.instance test  sym @test @Aardvark()
    firrtl.instance test2 @Zebra()
  }

  firrtl.module @Aardvark() {
    firrtl.instance test sym @test @Zebra()
    firrtl.instance test1 sym @test_1 @Zebra()
  }

  firrtl.module @Zebra(){
    %bundle = firrtl.wire  sym @bundle {annotations = [{circt.fieldID = 2 : i32, circt.nonlocal = @nla, class ="test"}]}: !firrtl.bundle<valid: uint<1>, ready: uint<1>, data: uint<64>>
  }
}

// -----

firrtl.circuit "Foo"   {
  // expected-error @+1 {{operation with symbol: #hw.innerNameRef<@Bar::@b> was not found}}
  hw.hierpath private @nla_1 [@Foo::@bar, @Bar::@b]
  firrtl.module @Bar(in %a: !firrtl.uint<1>, out %b: !firrtl.bundle<baz: uint<1>, qux: uint<1>> [{circt.fieldID = 2 : i32, circt.nonlocal = @nla_1, three}], out %c: !firrtl.uint<1>) {
  }
  firrtl.module @Foo() {
    %bar_a, %bar_b, %bar_c = firrtl.instance bar sym @bar  @Bar(in a: !firrtl.uint<1> [{one}], out b: !firrtl.bundle<baz: uint<1>, qux: uint<1>> [{circt.fieldID = 1 : i32, two}], out c: !firrtl.uint<1> [{four}])
  }
}

// -----

firrtl.circuit "Top"   {
 // Legal nla would be:
//hw.hierpath private @nla [@Top::@mid, @Mid::@leaf, @Leaf::@w]
  // expected-error @+1 {{instance path is incorrect. Expected "Middle". Instead found: "Leaf"}}
  hw.hierpath private @nla [@Top::@mid, @Leaf::@w]
  firrtl.module @Leaf() {
    %w = firrtl.wire sym @w  {annotations = [{circt.nonlocal = @nla, class = "fake1"}]} : !firrtl.uint<3>
  }
  firrtl.module @Middle() {
    firrtl.instance leaf sym @leaf  @Leaf()
  }
  firrtl.module @Top() {
    firrtl.instance mid sym @mid  @Middle()
  }
}

// -----

firrtl.circuit "Top" {
  firrtl.module @Top (in %in : !firrtl.uint) {
    %a = firrtl.wire : !firrtl.uint
    // expected-error @+1 {{op operand #0 must be a sized passive base type}}
    firrtl.matchingconnect %a, %in : !firrtl.uint
  }
}

// -----

firrtl.circuit "AnalogRegister" {
  firrtl.module @AnalogRegister(in %clock: !firrtl.clock) {
    // expected-error @+1 {{'firrtl.reg' op result #0 must be a passive non-'const' base type that does not contain analog, but got '!firrtl.analog'}}
    %r = firrtl.reg %clock : !firrtl.clock, !firrtl.analog
  }
}

// -----

firrtl.circuit "AnalogVectorRegister" {
  firrtl.module @AnalogVectorRegister(in %clock: !firrtl.clock) {
    // expected-error @+1 {{'firrtl.reg' op result #0 must be a passive non-'const' base type that does not contain analog, but got '!firrtl.vector<analog, 2>'}}
    %r = firrtl.reg %clock : !firrtl.clock, !firrtl.vector<analog, 2>
  }
}

// -----

firrtl.circuit "MismatchedRegister" {
  firrtl.module @MismatchedRegister(in %clock: !firrtl.clock, in %reset: !firrtl.asyncreset, out %z: !firrtl.vector<uint<1>, 1>) {
    %c0_ui1 = firrtl.constant 0 : !firrtl.uint<1>
    // expected-error @+1 {{type mismatch between register '!firrtl.vector<uint<1>, 1>' and reset value '!firrtl.uint<1>'}}
    %r = firrtl.regreset %clock, %reset, %c0_ui1  : !firrtl.clock, !firrtl.asyncreset, !firrtl.uint<1>, !firrtl.vector<uint<1>, 1>
    firrtl.connect %z, %r : !firrtl.vector<uint<1>, 1>, !firrtl.vector<uint<1>, 1>
  }
}

// -----

firrtl.circuit "EnumOutOfRange" {
  firrtl.module @EnumSameCase(in %enum : !firrtl.enum<a : uint<8>>) {
    // expected-error @+1 {{the tag index 1 is out of the range of valid tags in '!firrtl.enum<a: uint<8>>'}}
    "firrtl.match"(%enum) ({
    ^bb0(%arg0: !firrtl.uint<8>):
    }) {tags = [1 : i32]} : (!firrtl.enum<a: uint<8>>) -> ()
  }
}
// -----

firrtl.circuit "EnumSameCase" {
  firrtl.module @EnumSameCase(in %enum : !firrtl.enum<a : uint<8>>) {
    // expected-error @+1 {{the tag "a" is matched more than once}}
    "firrtl.match"(%enum) ({
    ^bb0(%arg0: !firrtl.uint<8>):
    }, {
    ^bb0(%arg0: !firrtl.uint<8>):
    }) {tags = [0 : i32, 0 : i32]} : (!firrtl.enum<a: uint<8>>) -> ()
  }
}

// -----

firrtl.circuit "EnumNonExaustive" {
  firrtl.module @EnumNonExaustive(in %enum : !firrtl.enum<a : uint<8>>) {
    // expected-error @+1 {{missing case for tag "a"}}
    "firrtl.match"(%enum) {tags = []} : (!firrtl.enum<a: uint<8>>) -> ()
  }
}

// -----

firrtl.circuit "InnerSymAttr" {
  firrtl.module @InnerSymAttr() {
    // expected-error @+1 {{cannot assign multiple symbol names to the field id 2}}
    %w3 = firrtl.wire sym [<@w3,2,public>,<@x2,2,private>,<@syh2,0,public>] : !firrtl.bundle<a: uint<1>, b: uint<1>, c: uint<1>, d: uint<1>>
  }
}

// -----

firrtl.circuit "InnerSymAttr2" {
  firrtl.module @InnerSymAttr2() {
    // expected-error @+1 {{cannot reuse symbol name 'w3'}}
    %w4 = firrtl.wire sym [<@w3,1,public>,<@w3,2,private>,<@syh2,0,public>] : !firrtl.bundle<a: uint<1>, b: uint<1>, c: uint<1>, d: uint<1>>
  }
}

// -----
firrtl.circuit "Parent" {
  firrtl.module @Child() {
    %w = firrtl.wire sym @w : !firrtl.uint<1>
  }
  firrtl.module @Parent() {
    // expected-error @below {{'firrtl.instance' op does not support per-field inner symbols}}
    firrtl.instance child sym [<@w3,1,public>,<@w3,2,private>,<@syh2,0,public>] @Child()
  }
}

// -----

firrtl.circuit "Foo" {
  firrtl.module @Foo() {
  // expected-error @below {{'firrtl.mem' op does not support per-field inner symbols}}
    %m = firrtl.mem sym [<@x,1,public>,<@y,2,public>] Undefined {depth = 16 : i64, name = "ReadMemory", portNames = ["read0"], readLatency = 1 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data flip: sint<8>>
  }
}

// -----

firrtl.circuit "Foo"   {
  firrtl.module @Bar(in %a: !firrtl.uint<1>, out %b: !firrtl.bundle<baz: uint<1>, qux: uint<1>>, out %c: !firrtl.uint<1>) {
  }
  firrtl.module @Foo() {
    // expected-error @+1 {{'firrtl.instance' op does not support per-field inner symbols}}
    %bar_a, %bar_b, %bar_c = firrtl.instance bar sym [<@w3,1,public>,<@w3,2,private>,<@syh2,0,public>] @Bar(in a: !firrtl.uint<1> [{one}], out b: !firrtl.bundle<baz: uint<1>, qux: uint<1>> [{circt.fieldID = 1 : i32, two}], out c: !firrtl.uint<1> [{four}])
  }
}

// -----

firrtl.circuit "DupSyms" {
  firrtl.module @DupSyms() {
    // expected-note @+1 {{see existing inner symbol definition here}}
    %w1 = firrtl.wire sym @x : !firrtl.uint<2>
    // expected-error @+1 {{redefinition of inner symbol named 'x'}}
    %w2 = firrtl.wire sym @x : !firrtl.uint<2>
  }
}

// -----

firrtl.circuit "DupSymPort" {
  // expected-note @+1 {{see existing inner symbol definition here}}
  firrtl.module @DupSymPort(in %a : !firrtl.uint<1> sym @x) {
    // expected-error @+1 {{redefinition of inner symbol named 'x'}}
    %w1 = firrtl.wire sym @x : !firrtl.uint<2>
  }
}

// -----

firrtl.circuit "DupSymField" {
  firrtl.module @DupSymField() {
    // expected-note @+1 {{see existing inner symbol definition here}}
    %w1 = firrtl.wire sym @x : !firrtl.uint<2>
    // expected-error @+1 {{redefinition of inner symbol named 'x'}}
    %w3 = firrtl.wire sym [<@x,1,public>] : !firrtl.vector<uint<1>,1>
  }
}

// -----
// Node ops cannot have reference type

firrtl.circuit "NonRefNode" {
firrtl.module @NonRefNode() {
  %w = firrtl.wire : !firrtl.uint<8>
  %ref = firrtl.ref.send %w : !firrtl.uint<8>
  // expected-error @+1 {{'firrtl.node' op operand #0 must be a passive base type (contain no flips), but got '!firrtl.probe<uint<8>>'}}
  %n1 = firrtl.node %ref: !firrtl.probe<uint<8>>
}
}

// -----
// Registers cannot be reference type.

firrtl.circuit "NonRefRegister" {
  firrtl.module @NonRefRegister(in %clock: !firrtl.clock) {
    // expected-error @+1 {{'firrtl.reg' op result #0 must be a passive non-'const' base type that does not contain analog}}
    %r = firrtl.reg %clock : !firrtl.clock, !firrtl.probe<uint<8>>
  }
}

// -----
// Ref types must be ground

firrtl.circuit "RefBundle" {
  // expected-error @+1 {{reference base type must be passive}}
  firrtl.module @RefBundle(out %out: !firrtl.probe<bundle<valid flip : uint<1>>>) {
  }
}

// -----
// Ref types cannot be ref

firrtl.circuit "RefRef" {
  // expected-error @+1 {{expected base type, found '!firrtl.probe<uint<1>>'}}
  firrtl.module @RefRef(out %out: !firrtl.probe<probe<uint<1>>>) {
  }
}

// -----
// No ref in bundle

firrtl.circuit "RefField" {
  // expected-error @+1 {{expected base type, found '!firrtl.probe<uint<1>>'}}
  firrtl.module @RefField(out %out: !firrtl.bundle<r: probe<uint<1>>>) {
  }
}

// -----
// Invalid

firrtl.circuit "InvalidRef" {
  firrtl.module @InvalidRef() {
    // expected-error @+1 {{'firrtl.invalidvalue' op result #0 must be a base type, but got '!firrtl.probe<uint<1>>'}}
    %0 = firrtl.invalidvalue : !firrtl.probe<uint<1>>
  }
}

// -----
// Mux ref

firrtl.circuit "MuxRef" {
  firrtl.extmodule private @MuxRefPrivate(out a: !firrtl.probe<uint<1>>, out b: !firrtl.probe<uint<1>>,
                                          out cond: !firrtl.uint<1>)
  firrtl.module @MuxRef() {
    %a, %b, %cond = firrtl.instance vals @MuxRefPrivate(out a: !firrtl.probe<uint<1>>,
                                                        out b: !firrtl.probe<uint<1>>,
                                                        out cond: !firrtl.uint<1>)
    // expected-error @+1 {{'firrtl.mux' op operand #1 must be a passive base type (contain no flips), but got '!firrtl.probe<uint<1>>'}}
    %a_or_b = firrtl.mux(%cond, %a, %b) : (!firrtl.uint<1>, !firrtl.probe<uint<1>>, !firrtl.probe<uint<1>>) -> !firrtl.probe<uint<1>>
  }
}

// -----
// Bitcast ref

firrtl.circuit "BitcastRef" {
  firrtl.extmodule @BitcastRef(out a: !firrtl.probe<uint<1>>)
  firrtl.module private @BitcastRefPrivate() {
    %a = firrtl.instance vals @BitcastRef(out a: !firrtl.probe<uint<1>>)
    // expected-error @+1 {{'firrtl.bitcast' op operand #0 must be a base type, but got '!firrtl.probe<uint<1>>}}
    %0 = firrtl.bitcast %a : (!firrtl.probe<uint<1>>) -> (!firrtl.probe<uint<1>>)
  }
}

// -----
// Cannot connect ref types

firrtl.circuit "Top" {
  firrtl.module @Foo (out %out: !firrtl.probe<uint<2>>) {}
  firrtl.module @Top (out %out: !firrtl.probe<uint<2>>) {
    %foo_out = firrtl.instance foo @Foo(out out: !firrtl.probe<uint<2>>)
    // expected-error @below {{must be a sized passive base type}}
    firrtl.matchingconnect %out, %foo_out: !firrtl.probe<uint<2>>
  }
}

// -----
// Check flow semantics for ref.send

firrtl.circuit "Foo" {
  firrtl.extmodule private @Probe(out _a: !firrtl.probe<uint<1>>)
  firrtl.module @Foo() {
    // expected-note @below {{destination was defined here}}
    %_a = firrtl.instance val @Probe(out _a: !firrtl.probe<uint<1>>)
    %a = firrtl.wire : !firrtl.uint<1>
    %1 = firrtl.ref.send %a : !firrtl.uint<1>
    // expected-error @+1 {{connect has invalid flow: the destination expression "val._a" has source flow, expected sink or duplex flow}}
    firrtl.ref.define %_a, %1 : !firrtl.probe<uint<1>>
  }
}

// -----
// Output reference port cannot be reused

firrtl.circuit "Bar" {
  firrtl.extmodule @Bar2(out _a: !firrtl.probe<uint<1>>)
  firrtl.module @Bar(out %_a: !firrtl.probe<uint<1>>) {
    %x = firrtl.instance x @Bar2(out _a: !firrtl.probe<uint<1>>)
    %y = firrtl.instance y @Bar2(out _a: !firrtl.probe<uint<1>>)
    // expected-error @below {{destination cannot be driven by multiple operations}}
    firrtl.ref.define %_a, %x : !firrtl.probe<uint<1>>
    // expected-note @below {{other driver is here}}
    firrtl.ref.define %_a, %y : !firrtl.probe<uint<1>>
  }
}

// -----
// Output reference port cannot be reused

firrtl.circuit "Bar" {
  firrtl.extmodule @Bar2(out _a: !firrtl.probe<uint<1>>)
  firrtl.module @Bar(out %_a: !firrtl.probe<uint<1>>) {
    %x = firrtl.instance x @Bar2(out _a: !firrtl.probe<uint<1>>)
    %y = firrtl.wire : !firrtl.uint<1>
    // expected-error @below {{destination cannot be driven by multiple operations}}
    firrtl.ref.define %_a, %x : !firrtl.probe<uint<1>>
    %1 = firrtl.ref.send %y : !firrtl.uint<1>
    // expected-note @below {{other driver is here}}
    firrtl.ref.define %_a, %1 : !firrtl.probe<uint<1>>
  }
}

// -----
// Output reference port cannot be reused

firrtl.circuit "Bar" {
  firrtl.module @Bar(out %_a: !firrtl.probe<uint<1>>) {
    %x = firrtl.wire : !firrtl.uint<1>
    %y = firrtl.wire : !firrtl.uint<1>
    %1 = firrtl.ref.send %x : !firrtl.uint<1>
    %2 = firrtl.ref.send %y : !firrtl.uint<1>
    // expected-error @below {{destination cannot be driven by multiple operations}}
    firrtl.ref.define %_a, %1 : !firrtl.probe<uint<1>>
    // expected-note @below {{other driver is here}}
    firrtl.ref.define %_a, %2 : !firrtl.probe<uint<1>>
  }
}

// -----
// Can't define into a ref.sub.

firrtl.circuit "NoDefineIntoRefSub" {
  firrtl.module @NoDefineIntoRefSub(out %r: !firrtl.probe<vector<uint<1>,2>>) {
    %sub = firrtl.ref.sub %r[1] : !firrtl.probe<vector<uint<1>,2>>
    %x = firrtl.wire : !firrtl.uint<1>
    %xref = firrtl.ref.send %x : !firrtl.uint<1>
    // expected-error @below {{destination reference cannot be a sub-element of a reference}}
    firrtl.ref.define %sub, %xref : !firrtl.probe<uint<1>>
  }
}

// -----
// Can't define into a ref.cast.

firrtl.circuit "NoDefineIntoRefCast" {
  firrtl.module @NoDefineIntoRefCast(
    // expected-note @below {{the destination was defined here}}
      out %r: !firrtl.probe<uint<1>>
      ) {
    %dest_cast = firrtl.ref.cast %r : (!firrtl.probe<uint<1>>) -> !firrtl.probe<uint>
    %x = firrtl.wire : !firrtl.uint
    %xref = firrtl.ref.send %x : !firrtl.uint
    // expected-error @below {{has invalid flow: the destination expression "r" has source flow, expected sink or duplex flow}}
    firrtl.ref.define %dest_cast, %xref : !firrtl.probe<uint>
  }
}

// -----
// Can't cast to gain width information.

firrtl.circuit "CastAwayRefWidth" {
  firrtl.module @CastAwayRefWidth(out %r: !firrtl.probe<uint<1>>) {
    %zero = firrtl.constant 0 : !firrtl.uint
    %xref = firrtl.ref.send %zero : !firrtl.uint
    // expected-error @below {{reference result must be compatible with reference input: recursively same or uninferred of same}}
    %source = firrtl.ref.cast %xref : (!firrtl.probe<uint>) -> !firrtl.probe<uint<1>>
    firrtl.ref.define %r, %source : !firrtl.probe<uint<1>>
  }
}

// -----
// Can't promote to rwprobe.

firrtl.circuit "CastPromoteToRWProbe" {
  firrtl.module @CastPromoteToRWProbe(out %r: !firrtl.rwprobe<uint>) {
    %zero = firrtl.constant 0 : !firrtl.uint
    %xref = firrtl.ref.send %zero : !firrtl.uint
    // expected-error @below {{reference result must be compatible with reference input: recursively same or uninferred of same}}
    %source = firrtl.ref.cast %xref : (!firrtl.probe<uint>) -> !firrtl.rwprobe<uint>
    firrtl.ref.define %r, %source : !firrtl.rwprobe<uint>
  }
}

// -----
// Can't add const-ness via ref.cast

firrtl.circuit "CastToMoreConst" {
  firrtl.module @CastToMoreConst(out %r: !firrtl.probe<const.uint<3>>) {
    %zero = firrtl.wire : !firrtl.uint<3>
    %zref = firrtl.ref.send %zero : !firrtl.uint<3>
    // expected-error @below {{reference result must be compatible with reference input: recursively same or uninferred of same}}
    %zconst_ref= firrtl.ref.cast %zref : (!firrtl.probe<uint<3>>) -> !firrtl.probe<const.uint<3>>
    firrtl.ref.define %r, %zconst_ref : !firrtl.probe<const.uint<3>>
  }
}

// -----
// Check that you can't drive a source.

firrtl.circuit "PropertyDriveSource" {
  // expected-note @below {{the destination was defined here}}
  firrtl.module @PropertyDriveSource(in %in: !firrtl.string) {
    %0 = firrtl.string "hello"
    // expected-error @below {{connect has invalid flow: the destination expression "in" has source flow, expected sink or duplex flow}}
    firrtl.propassign %in, %0 : !firrtl.string
  }
}

// -----
// Check that you can't drive a sink more than once.

firrtl.circuit "PropertyDoubleDrive" {
  firrtl.module @PropertyDriveSource(out %out: !firrtl.string) {
    %0 = firrtl.string "hello"
    // expected-error @below {{destination cannot be driven by multiple operations}}
    firrtl.propassign %out, %0 : !firrtl.string
    // expected-note @below {{other driver is here}}
    firrtl.propassign %out, %0 : !firrtl.string
  }
}

// -----
// Check that you can't connect property types.

firrtl.circuit "PropertyConnect" {
  firrtl.module @PropertyConnect(out %out: !firrtl.string) {
    %0 = firrtl.string "hello"
    // expected-error @below {{must be a sized passive base type}}
    firrtl.matchingconnect %out, %0 : !firrtl.string
  }
}

// -----
// Property aggregates can only contain properties.
// Check list.

firrtl.circuit "ListOfHW" {
  // expected-error @below {{expected property type, found '!firrtl.uint<2>'}}
  firrtl.module @MapOfHW(in %in: !firrtl.list<uint<2>>) {}
}

// -----

// Options can only contain properties.
// expected-error @below {{expected property type, found '!firrtl.uint<1>'}}
firrtl.module @OptionOfHW(in %in: !firrtl.option<uint<1>>) {}

// -----

// expected-error @below {{options cannot be const}}
firrtl.module @ConstOption(in %in: !firrtl.const.option<integer>) {}

// -----

// Reject list.create with mixed element types.
firrtl.circuit "MixedList" {
  firrtl.module @MixedList(
      in %s: !firrtl.string,
      // expected-note @below {{prior use here}}
      in %int: !firrtl.integer
      ) {
    // expected-error @below {{use of value '%int' expects different type than prior uses: '!firrtl.string' vs '!firrtl.integer'}}
    firrtl.list.create %s, %int : !firrtl.list<string>
  }
}

// -----

// Reject list.create with elements of wrong type compared to result type.
firrtl.circuit "ListCreateWrongType" {
  firrtl.module @ListCreateWrongType(
      // expected-note @below {{prior use here}}
      in %int: !firrtl.integer
      ) {
    // expected-error @below {{use of value '%int' expects different type than prior uses: '!firrtl.string' vs '!firrtl.integer'}}
    firrtl.list.create %int : !firrtl.list<string>
  }
}

// -----

// Reject list.create that doesn't create a list.
firrtl.circuit "ListCreateNotList" {
  firrtl.module @ListCreateNotList() {
    // expected-error @below {{invalid kind of type specified}}
    firrtl.list.create : !firrtl.string
  }
}

// -----
firrtl.circuit "ListContainsUncastAnyRef" {
  firrtl.class @Foo() {}
  firrtl.module @ListContainsUncastAnyRef(
      in %objects: !firrtl.list<class<@Foo()>>, in %ref: !firrtl.anyref) {
    // expected-error @below {{'firrtl.list.contains' op failed to verify that list element type should match search element type}}
    %found = "firrtl.list.contains"(%objects, %ref) : (!firrtl.list<class<@Foo()>>, !firrtl.anyref) -> !firrtl.bool
  }
}

// -----
// Reject custom list.contains syntax when the search value does not match the
// element type inferred from the list.
firrtl.circuit "ListContainsCustomMismatchedTypes" {
  firrtl.module @ListContainsCustomMismatchedTypes(
      in %strings: !firrtl.list<string>,
      // expected-note @below {{prior use here}}
      in %integer: !firrtl.integer) {
    // expected-error @below {{use of value '%integer' expects different type than prior uses: '!firrtl.string' vs '!firrtl.integer'}}
    %found = firrtl.list.contains %strings, %integer : !firrtl.list<string>
  }
}

// -----
// Reference identity comparisons still require exactly matching element types.
// Custom syntax infers the search element type from the list.
firrtl.circuit "ListContainsCustomClassAnyRef" {
  firrtl.class @Foo() {}
  firrtl.module @ListContainsCustomClassAnyRef(
      in %objects: !firrtl.list<class<@Foo()>>,
      // expected-note @below {{prior use here}}
      in %ref: !firrtl.anyref) {
    // expected-error @below {{use of value '%ref' expects different type than prior uses: '!firrtl.class<@Foo()>' vs '!firrtl.anyref'}}
    %found = firrtl.list.contains %objects, %ref : !firrtl.list<class<@Foo()>>
  }
}

// -----
firrtl.circuit "ListContainsCustomAnyRefClass" {
  firrtl.class @Foo() {}
  firrtl.module @ListContainsCustomAnyRefClass(
      in %refs: !firrtl.list<anyref>,
      // expected-note @below {{prior use here}}
      in %obj: !firrtl.class<@Foo()>) {
    // expected-error @below {{use of value '%obj' expects different type than prior uses: '!firrtl.anyref' vs '!firrtl.class<@Foo()>'}}
    %found = firrtl.list.contains %refs, %obj : !firrtl.list<anyref>
  }
}

// -----
firrtl.circuit "ListContainsCustomDifferentClasses" {
  firrtl.class @Foo() {}
  firrtl.class @Bar() {}
  firrtl.module @ListContainsCustomDifferentClasses(
      in %objects: !firrtl.list<class<@Foo()>>,
      // expected-note @below {{prior use here}}
      in %obj: !firrtl.class<@Bar()>) {
    // expected-error @below {{use of value '%obj' expects different type than prior uses: '!firrtl.class<@Foo()>' vs '!firrtl.class<@Bar()>'}}
    %found = firrtl.list.contains %objects, %obj : !firrtl.list<class<@Foo()>>
  }
}

// -----
// Reject list.contains for property types without equality semantics.
firrtl.circuit "ListContainsUnsupportedType" {
  firrtl.module @ListContainsUnsupportedType(
      in %doubles: !firrtl.list<double>, in %double: !firrtl.double) {
    // expected-error @below {{'firrtl.list.contains' op operand #1 must be string type or boolean type or integer type or class type or any reference type, but got '!firrtl.double'}}
    %found = firrtl.list.contains %doubles, %double : !firrtl.list<double>
  }
}

// -----
// Generic syntax exercises the ODS operand type constraints for each side.
firrtl.circuit "PropEqInvalidLhs" {
  firrtl.module @PropEqInvalidLhs(
      in %invalid: !firrtl.double, in %string: !firrtl.string) {
    // expected-error @below {{'firrtl.prop.eq' op operand #0 must be string type or boolean type or integer type or class type or any reference type, but got '!firrtl.double'}}
    %eq = "firrtl.prop.eq"(%invalid, %string) : (!firrtl.double, !firrtl.string) -> !firrtl.bool
  }
}

// -----
firrtl.circuit "PropEqInvalidRhs" {
  firrtl.module @PropEqInvalidRhs(
      in %ref: !firrtl.anyref, in %invalid: !firrtl.path) {
    // expected-error @below {{'firrtl.prop.eq' op operand #1 must be string type or boolean type or integer type or class type or any reference type, but got '!firrtl.path'}}
    %eq = "firrtl.prop.eq"(%ref, %invalid) : (!firrtl.anyref, !firrtl.path) -> !firrtl.bool
  }
}

// -----
// The IR requires matching types. Mixed Class/AnyRef comparisons in FIRRTL
// source require an explicit Class-to-AnyRef cast in the IR.
firrtl.circuit "PropEqMismatchedClassAnyRef" {
  firrtl.class @Foo() {}
  firrtl.module @PropEqMismatchedClassAnyRef(
      in %object: !firrtl.class<@Foo()>, in %ref: !firrtl.anyref) {
    // expected-error @below {{'firrtl.prop.eq' op failed to verify that all of {lhs, rhs} have same type}}
    %eq = "firrtl.prop.eq"(%object, %ref) : (!firrtl.class<@Foo()>, !firrtl.anyref) -> !firrtl.bool
  }
}

// -----
firrtl.circuit "PropEqMismatchedDifferentClasses" {
  firrtl.class @Foo() {}
  firrtl.class @Bar() {}
  firrtl.module @PropEqMismatchedDifferentClasses(
      in %foo: !firrtl.class<@Foo()>, in %bar: !firrtl.class<@Bar()>) {
    // expected-error @below {{'firrtl.prop.eq' op failed to verify that all of {lhs, rhs} have same type}}
    %eq = "firrtl.prop.eq"(%foo, %bar) : (!firrtl.class<@Foo()>, !firrtl.class<@Bar()>) -> !firrtl.bool
  }
}

// -----
firrtl.circuit "PropEqInvalidResult" {
  firrtl.module @PropEqInvalidResult(in %ref: !firrtl.anyref) {
    // expected-error @below {{'firrtl.prop.eq' op result #0 must be boolean type, but got '!firrtl.integer'}}
    %eq = "firrtl.prop.eq"(%ref, %ref) : (!firrtl.anyref, !firrtl.anyref) -> !firrtl.integer
  }
}

// -----
// Issue 4174-- handle duplicate module names.

firrtl.circuit "hi" {
    // expected-note @below {{see existing symbol definition here}}
    firrtl.module @hi() {}
    // expected-error @below {{redefinition of symbol named 'hi'}}
    firrtl.module @hi() {}
}

// -----

firrtl.circuit "AnalogDifferentWidths" {
  firrtl.module @AnalogDifferentWidths() {
    %a = firrtl.wire : !firrtl.analog<1>
    %b = firrtl.wire : !firrtl.analog<2>
    // expected-error @below {{not all known operand widths match}}
    firrtl.attach %a, %b : !firrtl.analog<1>, !firrtl.analog<2>
  }
}

// -----

firrtl.circuit "ForceableWithoutRefResult" {
  firrtl.module @ForceableWithoutRefResult() {
    // expected-error @below {{op must have ref result iff marked forceable}}
    %w = firrtl.wire forceable : !firrtl.uint<2>
  }
}

// -----

firrtl.circuit "RefResultButNotForceable" {
  firrtl.module @RefResultButNotForceable() {
    // expected-error @below {{op must have ref result iff marked forceable}}
    %w, %w_f = firrtl.wire : !firrtl.uint<2>, !firrtl.rwprobe<uint<2>>
  }
}

// -----

firrtl.circuit "ForceableTypeMismatch" {
  firrtl.module @ForceableTypeMismatch() {
    // expected-error @below {{reference result of incorrect type, found}}
    %w, %w_f = firrtl.wire forceable : !firrtl.uint, !firrtl.rwprobe<uint<2>>
  }
}

// -----

// Check rwprobe<const T> is rejected.
firrtl.circuit "ForceableConstWire" {
  firrtl.module @ForceableConstWire() {
    // expected-error @below {{forceable reference base type cannot contain const}}
    %w, %w_f = firrtl.wire forceable : !firrtl.const.uint, !firrtl.rwprobe<const.uint>
  }
}

// -----

// Check forceable declarations of const-type w/o explicit ref type are rejected.
firrtl.circuit "ForceableConstNode" {
  firrtl.module @ForceableConstNode() {
    %w = firrtl.wire : !firrtl.const.uint
    // expected-error @below {{cannot force a node of type}}
    %n, %n_ref = firrtl.node %w forceable : !firrtl.const.uint
  }
}

// -----

// Check forceable declarations of const-type w/o explicit ref type are rejected.
firrtl.circuit "ForceableBundleConstNode" {
  firrtl.module @ForceableBundleConstNode() {
    %w = firrtl.wire : !firrtl.bundle<a: const.uint>
    // expected-error @below {{cannot force a node of type}}
    %n, %n_ref = firrtl.node %w forceable : !firrtl.bundle<a: const.uint>
  }
}

// -----

firrtl.circuit "RefForceProbe" {
  firrtl.module @RefForceProbe() {
    %a = firrtl.wire : !firrtl.uint<1>
    %1 = firrtl.ref.send %a : !firrtl.uint<1>
    // expected-note @above {{prior use here}}
    // expected-error @below {{use of value '%1' expects different type than prior uses: '!firrtl.rwprobe<uint<1>>' vs '!firrtl.probe<uint<1>>'}}
    firrtl.ref.force_initial %a, %1, %a : !firrtl.uint<1>, !firrtl.rwprobe<uint<1>>, !firrtl.uint<1>
  }
}

// -----

firrtl.circuit "RefReleaseProbe" {
  firrtl.module @RefReleaseProbe() {
    %a = firrtl.wire : !firrtl.uint<1>
    %1 = firrtl.ref.send %a : !firrtl.uint<1>
    // expected-error @below {{op operand #1 must be rwprobe type, but got '!firrtl.probe<uint<1>>'}}
    firrtl.ref.release_initial %a, %1 : !firrtl.uint<1>, !firrtl.probe<uint<1>>
  }
}


// -----

firrtl.circuit "EnumCreateNoCase" {
firrtl.module @EnumCreateNoCase(in %in : !firrtl.uint<8>) {
  // expected-error @below {{unknown field SomeOther in enum type}}
  %some = firrtl.enumcreate SomeOther(%in) : (!firrtl.uint<8>) -> !firrtl.enum<None: uint<0>, Some: uint<8>>
}

// -----

firrtl.circuit "EnumCreateWrongType" {
  // expected-note @below {{prior use here}}
firrtl.module @EnumCreateWrongType(in %in : !firrtl.uint<7>) {
  // expected-error @below {{expects different type than prior uses}}
  %some = firrtl.enumcreate Some(%in) : (!firrtl.uint<8>) -> !firrtl.enum<None: uint<0>, Some: uint<8>>
}

// -----

firrtl.circuit "SubtagNoCase" {
firrtl.module @SubtagNoCase(in %in : !firrtl.enum<None: uint<0>, Some: uint<8>>) {
  // expected-error @below {{unknown field SomeOther in enum type}}
  %some = firrtl.subtag %in[SomeOther] : !firrtl.enum<None: uint<0>, Some: uint<8>>
}

// -----
// 'const' firrtl.reg is invalid

firrtl.circuit "ConstReg" {
firrtl.module @ConstReg(in %clock: !firrtl.clock) {
  // expected-error @+1 {{'firrtl.reg' op result #0 must be a passive non-'const' base type that does not contain analog, but got '!firrtl.const.uint<1>'}}
  %r = firrtl.reg %clock : !firrtl.clock, !firrtl.const.uint<1>
}
}

// -----
// 'const' firrtl.reg is invalid

firrtl.circuit "ConstBundleReg" {
firrtl.module @ConstBundleReg(in %clock: !firrtl.clock) {
  // expected-error @+1 {{'firrtl.reg' op result #0 must be a passive non-'const' base type that does not contain analog, but got '!firrtl.const.bundle<a: uint<1>>'}}
  %r = firrtl.reg %clock : !firrtl.clock, !firrtl.const.bundle<a: uint<1>>
}
}

// -----
// 'const' firrtl.reg is invalid

firrtl.circuit "ConstVectorReg" {
firrtl.module @ConstVectorReg(in %clock: !firrtl.clock) {
  // expected-error @+1 {{'firrtl.reg' op result #0 must be a passive non-'const' base type that does not contain analog, but got '!firrtl.const.vector<uint<1>, 3>'}}
  %r = firrtl.reg %clock : !firrtl.clock, !firrtl.const.vector<uint<1>, 3>
}
}

// -----
// 'const' firrtl.reg is invalid

firrtl.circuit "ConstEnumReg" {
firrtl.module @ConstEnumReg(in %clock: !firrtl.clock) {
  // expected-error @+1 {{'firrtl.reg' op result #0 must be a passive non-'const' base type that does not contain analog, but got '!firrtl.const.enum<a: uint<1>>'}}
  %r = firrtl.reg %clock : !firrtl.clock, !firrtl.const.enum<a: uint<1>>
}
}

// -----
// 'const' firrtl.regreset is invalid

firrtl.circuit "ConstRegReset" {
firrtl.module @ConstRegReset(in %clock: !firrtl.clock, in %reset: !firrtl.asyncreset, in %resetVal: !firrtl.const.uint<1>) {
  // expected-error @+1 {{'firrtl.regreset' op result #0 must be a passive non-'const' base type that does not contain analog, but got '!firrtl.const.uint<1>'}}
  %r = firrtl.regreset %clock, %reset, %resetVal : !firrtl.clock, !firrtl.asyncreset, !firrtl.const.uint<1>, !firrtl.const.uint<1>
}
}

// -----
// 'const' firrtl.regreset is invalid

firrtl.circuit "ConstRegReset" {
firrtl.module @ConstRegReset(in %clock: !firrtl.clock, in %reset: !firrtl.asyncreset, in %resetVal: !firrtl.const.uint<1>) {
  // expected-error @+1 {{'firrtl.regreset' op result #0 must be a passive non-'const' base type that does not contain analog, but got '!firrtl.const.uint<1>'}}
  %r = firrtl.regreset %clock, %reset, %resetVal : !firrtl.clock, !firrtl.asyncreset, !firrtl.const.uint<1>, !firrtl.const.uint<1>
}
}

// -----
// 'const' firrtl.regreset is invalid

firrtl.circuit "ConstBundleRegReset" {
firrtl.module @ConstBundleRegReset(in %clock: !firrtl.clock, in %reset: !firrtl.asyncreset, in %resetVal: !firrtl.const.bundle<a: uint<1>>) {
  // expected-error @+1 {{'firrtl.regreset' op result #0 must be a passive non-'const' base type that does not contain analog, but got '!firrtl.const.bundle<a: uint<1>>'}}
  %r = firrtl.regreset %clock, %reset, %resetVal : !firrtl.clock, !firrtl.asyncreset, !firrtl.const.bundle<a: uint<1>>, !firrtl.const.bundle<a: uint<1>>
}
}

// -----
// 'const' firrtl.regreset is invalid

firrtl.circuit "ConstVectorRegReset" {
firrtl.module @ConstVectorRegReset(in %clock: !firrtl.clock, in %reset: !firrtl.asyncreset, in %resetVal: !firrtl.const.vector<uint<1>, 3>) {
  // expected-error @+1 {{'firrtl.regreset' op result #0 must be a passive non-'const' base type that does not contain analog, but got '!firrtl.const.vector<uint<1>, 3>'}}
  %r = firrtl.regreset %clock, %reset, %resetVal : !firrtl.clock, !firrtl.asyncreset, !firrtl.const.vector<uint<1>, 3>, !firrtl.const.vector<uint<1>, 3>
}
}

// -----
// 'const' firrtl.regreset is invalid

firrtl.circuit "ConstEnumRegReset" {
firrtl.module @ConstEnumRegReset(in %clock: !firrtl.clock, in %reset: !firrtl.asyncreset, in %resetVal: !firrtl.const.enum<a: uint<1>>) {
  // expected-error @+1 {{'firrtl.regreset' op result #0 must be a passive non-'const' base type that does not contain analog, but got '!firrtl.const.enum<a: uint<1>>'}}
  %r = firrtl.regreset %clock, %reset, %resetVal : !firrtl.clock, !firrtl.asyncreset, !firrtl.const.enum<a: uint<1>>, !firrtl.const.enum<a: uint<1>>
}
}

// -----
// nested 'const' firrtl.reg is invalid

firrtl.circuit "BundleNestedConstReg" {
firrtl.module @BundleNestedConstReg(in %clock: !firrtl.clock) {
  // expected-error @+1 {{'firrtl.reg' op result #0 must be a passive non-'const' base type that does not contain analog, but got '!firrtl.bundle<a: const.uint<1>>'}}
  %r = firrtl.reg %clock : !firrtl.clock, !firrtl.bundle<a: const.uint<1>>
}
}

// -----
// nested 'const' firrtl.reg is invalid

firrtl.circuit "VectorNestedConstReg" {
firrtl.module @VectorNestedConstReg(in %clock: !firrtl.clock) {
  // expected-error @+1 {{'firrtl.reg' op result #0 must be a passive non-'const' base type that does not contain analog, but got '!firrtl.vector<const.uint<1>, 3>'}}
  %r = firrtl.reg %clock : !firrtl.clock, !firrtl.vector<const.uint<1>, 3>
}
}

// -----
// nested 'const' firrtl.regreset is invalid

firrtl.circuit "BundleNestedConstRegReset" {
firrtl.module @BundleNestedConstRegReset(in %clock: !firrtl.clock, in %reset: !firrtl.asyncreset, in %resetVal: !firrtl.const.bundle<a: uint<1>>) {
  // expected-error @+1 {{'firrtl.regreset' op result #0 must be a passive non-'const' base type that does not contain analog, but got '!firrtl.bundle<a: const.uint<1>>'}}
  %r = firrtl.regreset %clock, %reset, %resetVal : !firrtl.clock, !firrtl.asyncreset, !firrtl.const.bundle<a: uint<1>>, !firrtl.bundle<a: const.uint<1>>
}
}

// -----
// 'const' firrtl.regreset is invalid

firrtl.circuit "VectorNestedConstRegReset" {
firrtl.module @VectorNestedConstRegReset(in %clock: !firrtl.clock, in %reset: !firrtl.asyncreset, in %resetVal: !firrtl.vector<const.uint<1>, 3>) {
  // expected-error @+1 {{'firrtl.regreset' op result #0 must be a passive non-'const' base type that does not contain analog, but got '!firrtl.vector<const.uint<1>, 3>'}}
  %r = firrtl.regreset %clock, %reset, %resetVal : !firrtl.clock, !firrtl.asyncreset, !firrtl.vector<const.uint<1>, 3>, !firrtl.vector<const.uint<1>, 3>
}
}

// -----
// 'const' firrtl.regreset is invalid

firrtl.circuit "EnumNestedConstRegReset" {
firrtl.module @EnumNestedConstRegReset(in %clock: !firrtl.clock, in %reset: !firrtl.asyncreset, in %resetVal: !firrtl.const.enum<a: uint<1>>) {
  // expected-error @+1 {{'firrtl.regreset' op result #0 must be a passive non-'const' base type that does not contain analog, but got '!firrtl.const.enum<a: uint<1>>'}}
  %r = firrtl.regreset %clock, %reset, %resetVal : !firrtl.clock, !firrtl.asyncreset, !firrtl.const.enum<a: uint<1>>, !firrtl.const.enum<a: uint<1>>
}
}

// -----
// const hardware firrtl.string is invalid

firrtl.circuit "ConstHardwareString" {
// expected-error @+1 {{strings cannot be const}}
firrtl.module @ConstHardwareString(in %string: !firrtl.const.string) {}
}

// -----

// Constcast non-const to const
firrtl.circuit "ConstcastNonConstToConst" {
  firrtl.module @ConstcastNonConstToConst(in %a: !firrtl.uint<1>) {
    // expected-error @+1 {{'!firrtl.uint<1>' is not 'const'-castable to '!firrtl.const.uint<1>'}}
    %b = firrtl.constCast %a : (!firrtl.uint<1>) -> !firrtl.const.uint<1>
  }
}

// -----

// Constcast non-const to const-containing
firrtl.circuit "ConstcastNonConstToConst" {
  firrtl.module @ConstcastNonConstToConst(in %a: !firrtl.bundle<a: uint<1>>) {
    // expected-error @+1 {{'!firrtl.bundle<a: uint<1>>' is not 'const'-castable to '!firrtl.bundle<a: const.uint<1>>'}}
    %b = firrtl.constCast %a : (!firrtl.bundle<a: uint<1>>) -> !firrtl.bundle<a: const.uint<1>>
  }
}

// -----

// Constcast different types
firrtl.circuit "ConstcastDifferentTypes" {
  firrtl.module @ConstcastDifferentTypes(in %a: !firrtl.const.uint<1>) {
    // expected-error @+1 {{'!firrtl.const.uint<1>' is not 'const'-castable to '!firrtl.sint<1>'}}
    %b = firrtl.constCast %a : (!firrtl.const.uint<1>) -> !firrtl.sint<1>
  }
}

// -----

// Bitcast non-const to const
firrtl.circuit "BitcastNonConstToConst" {
  firrtl.module @BitcastNonConstToConst(in %a: !firrtl.uint<1>) {
    // expected-error @+1 {{cannot cast non-'const' input type '!firrtl.uint<1>' to 'const' result type '!firrtl.const.sint<1>'}}
    %b = firrtl.bitcast %a : (!firrtl.uint<1>) -> !firrtl.const.sint<1>
  }
}

// -----

// Bitcast non-const to const-containing
firrtl.circuit "BitcastNonConstToConstContaining" {
  firrtl.module @BitcastNonConstToConstContaining(in %a: !firrtl.bundle<a: uint<1>>) {
    // expected-error @+1 {{cannot cast non-'const' input type '!firrtl.bundle<a: uint<1>>' to 'const' result type '!firrtl.bundle<a: const.sint<1>>'}}
    %b = firrtl.bitcast %a : (!firrtl.bundle<a: uint<1>>) -> !firrtl.bundle<a: const.sint<1>>
  }
}

// -----

// Uninferred reset cast non-const to const
firrtl.circuit "UninferredWidthCastNonConstToConst" {
  firrtl.module @UninferredWidthCastNonConstToConst(in %a: !firrtl.reset) {
    // expected-error @+1 {{operand constness must match}}
    %b = firrtl.resetCast %a : (!firrtl.reset) -> !firrtl.const.asyncreset
  }
}

// -----

// Primitive ops with all 'const' operands must have a 'const' result type
firrtl.circuit "PrimOpConstOperandsNonConstResult" {
firrtl.module @PrimOpConstOperandsNonConstResult(in %a: !firrtl.const.uint<4>, in %b: !firrtl.const.uint<4>) {
  // expected-error @below {{failed to infer returned types}}
  // expected-error @+1 {{'firrtl.and' op inferred type(s) '!firrtl.const.uint<4>' are incompatible with return type(s) of operation '!firrtl.uint<4>'}}
  %0 = firrtl.and %a, %b : (!firrtl.const.uint<4>, !firrtl.const.uint<4>) -> !firrtl.uint<4>
}
}

// -----

// Primitive ops with mixed 'const' operands must have a non-'const' result type
firrtl.circuit "PrimOpMixedConstOperandsConstResult" {
firrtl.module @PrimOpMixedConstOperandsConstResult(in %a: !firrtl.const.uint<4>, in %b: !firrtl.uint<4>) {
  // expected-error @below {{failed to infer returned types}}
  // expected-error @+1 {{'firrtl.and' op inferred type(s) '!firrtl.uint<4>' are incompatible with return type(s) of operation '!firrtl.const.uint<4>'}}
  %0 = firrtl.and %a, %b : (!firrtl.const.uint<4>, !firrtl.uint<4>) -> !firrtl.const.uint<4>
}
}

// -----

// A 'const' bundle can only be created with 'const' operands
firrtl.circuit "ConstBundleCreateNonConstOperands" {
firrtl.module @ConstBundleCreateNonConstOperands(in %a: !firrtl.uint<1>) {
  // expected-error @+1 {{type of element doesn't match bundle for field "a"}}
  %0 = firrtl.bundlecreate %a : (!firrtl.uint<1>) -> !firrtl.const.bundle<a: uint<1>>
}
}

// -----

// A 'const' vector can only be created with 'const' operands
firrtl.circuit "ConstVectorCreateNonConstOperands" {
firrtl.module @ConstVectorCreateNonConstOperands(in %a: !firrtl.uint<1>) {
  // expected-error @+1 {{type of element doesn't match vector element}}
  %0 = firrtl.vectorcreate %a : (!firrtl.uint<1>) -> !firrtl.const.vector<uint<1>, 1>
}
}

// -----

// A 'const' enum can only be created with 'const' operands
firrtl.circuit "ConstEnumCreateNonConstOperands" {
firrtl.module @ConstEnumCreateNonConstOperands(in %a: !firrtl.uint<1>) {
  // expected-error @+1 {{type of element doesn't match enum element}}
  %0 = firrtl.enumcreate Some(%a) : (!firrtl.uint<1>) -> !firrtl.const.enum<None: uint<0>, Some: uint<1>>
}
}

// -----

// Enum types must be passive
firrtl.circuit "EnumNonPassive" {
  // expected-error @+1 {{enum field "a" not passive}}
  firrtl.module @EnumNonPassive(in %a : !firrtl.enum<a: bundle<a flip: uint<1>>>) {
  }
}

// -----

// Enum types must not contain analog
firrtl.circuit "EnumAnalog" {
  // expected-error @+1 {{enum field "a" contains analog}}
  firrtl.module @EnumAnalog(in %a : !firrtl.enum<a: analog<1>>) {
  }
}

// -----

firrtl.circuit "EnumUninferredWidth" {
  // expected-error @+1 {{enum field "a" has uninferred width}}
  firrtl.module @EnumUninferredWidth(in %enum : !firrtl.enum<a: uint>) { }
}

// -----

firrtl.circuit "EnumUninferredReset" {
  // expected-error @+1 {{enum field "a" has uninferred reset}}
  firrtl.module @EnumUninferredReset(in %enum : !firrtl.enum<a: reset>) { }
}

// -----

// An enum that contains 'const' elements must be 'const'
firrtl.circuit "NonConstEnumConstElements" {
// expected-error @+1 {{enum with 'const' elements must be 'const'}}
firrtl.module @NonConstEnumConstElements(in %a: !firrtl.enum<None: uint<0>, Some: const.uint<1>>) {}
}

// -----

firrtl.circuit "EnumDupVarName" {
  // expected-error @+1 {{duplicate variant name "a" in enum}}
  firrtl.module @EnumDupVarName(in %enum : !firrtl.enum<a, a>) { }
}

// -----

firrtl.circuit "EnumDupVarValue" {
  // expected-error @+1 {{enum variant "b" has value 0 : ui0 which is not greater than previous variant 0 : ui0}}
  firrtl.module @EnumDupVarValue(in %enum : !firrtl.enum<a, b=0>) { }
}

// -----
// No const with probes within.

firrtl.circuit "ConstOpenVector" {
  // expected-error @below {{vector cannot be const with references}}
  firrtl.extmodule @ConstOpenVector(out out : !firrtl.const.openvector<probe<uint<1>>, 2>)
}

// -----
// No duplicate fields within.

firrtl.circuit "DupFieldsBundle" {
  // expected-error @below {{duplicate field name "a" in bundle}}
  firrtl.extmodule @DupFieldsBundle(out out : !firrtl.bundle<a: uint<1>, a: uint<1>>)
}

// -----
// No duplicate fields within.

firrtl.circuit "DupFieldsOpenBundle" {
  // expected-error @below {{duplicate field name "a" in openbundle}}
  firrtl.extmodule @DupFieldsOpenBundle(out out : !firrtl.openbundle<a: uint<1>, a: uint<1>>)
}

// -----
// No const with probes within.

firrtl.circuit "ConstOpenBundle" {
  // expected-error @below {{'const' bundle cannot have references, but element "x" has type '!firrtl.probe<uint<1>>'}}
  firrtl.extmodule @ConstOpenBundle(out out : !firrtl.const.openbundle<x: probe<uint<1>>>)
}

// -----
// Matching connect between non-equivalent anonymous type operands.

firrtl.circuit "NonEquivalenctMatchingConnect" {
  firrtl.module @NonEquivalenctMatchingConnect(in %in: !firrtl.uint<1>, out %out: !firrtl.alias<foo, uint<2>>) {
    // expected-error @below {{op failed to verify that operands must be structurally equivalent}}
    firrtl.matchingconnect %out, %in: !firrtl.alias<foo, uint<2>>, !firrtl.uint<1>
  }
}

// -----
// Classes cannot have hardware ports.

firrtl.circuit "ClassCannotHaveHardwarePorts" {
  firrtl.module @ClassCannotHaveHardwarePorts() {}
  // expected-error @below {{'firrtl.class' op ports on a class must be properties}}
  firrtl.class @ClassWithHardwarePort(in %in: !firrtl.uint<8>) {}
}

// -----
// Classes cannot hold hardware things.

firrtl.circuit "ClassCannotHaveWires" {
  firrtl.module @ClassCannotHaveWires() {}
  firrtl.class @ClassWithWire() {
    // expected-error @below {{'firrtl.wire' op expects parent op to be one of 'firrtl.contract, firrtl.module, firrtl.layerblock, firrtl.match, firrtl.when, sv.ifdef'}}
    %w = firrtl.wire : !firrtl.uint<8>
  }
}

// -----

// #5788, but for class operations.
firrtl.circuit "ClassCannotHavePortSymbols" {
  firrtl.module @ClassCannotHavePortSymbols() {}
  // Not great diagnostic, but this should never happen so don't bother checking for it.
  // expected-error @below {{expected ')'}}
  firrtl.class @ClassWithPortSymbol(in %in: !firrtl.string sym @foo, in %in2 : !firrtl.string) {}
}

// -----

// A layer block, "@A::@B", is missing an outer nesting of a layer block
// definition with symbol "@A".
firrtl.circuit "LayerBlockMissingNesting" {
  firrtl.layer @A bind {
    firrtl.layer @B bind {}
  }
  // expected-note @below {{illegal parent op defined here}}
  firrtl.module @LayerBlockMissingNesting() {
    // expected-error @below {{'firrtl.layerblock' op has a nested layer symbol, but does not have a 'firrtl.layerblock' op as a parent}}
    firrtl.layerblock @A::@B {}
  }
}

// -----

// A layer block with a legal symbol, "@B", is illegaly nested under another
// layer block with a legal symbol, "@B".
firrtl.circuit "UnnestedLayerBlock" {
  firrtl.layer @A bind {}
  firrtl.layer @B bind {}
  firrtl.module @UnnestedLayerBlock() {
    // expected-note @below {{illegal parent op defined here}}
    firrtl.layerblock @A {
      // expected-error @below {{'firrtl.layerblock' op has an un-nested layer symbol, but does not have a 'firrtl.module' op as a parent}}
      firrtl.layerblock @B {}
    }
  }
}

// -----

// A layer block, "@B::@C", is nested under the wrong layer block, "@A".
firrtl.circuit "WrongLayerBlockNesting" {
  firrtl.layer @A bind {}
  firrtl.layer @B bind {
    firrtl.layer @C bind {}
  }
  firrtl.module @WrongLayerBlockNesting() {
    // expected-note @below {{illegal parent layer block defined here}}
    firrtl.layerblock @A {
      // expected-error @below {{'firrtl.layerblock' op is nested under an illegal layer block}}
      firrtl.layerblock @B::@C {}
    }
  }
}

// -----

// A layer block may not drive sinks outside the layer block.
firrtl.circuit "LayerBlockDrivesSinksOutside" {
  firrtl.layer @A bind {}
  firrtl.module @LayerBlockDrivesSinksOutside(in %cond : !firrtl.uint<1>) {
    %a = firrtl.wire : !firrtl.uint<1>
    // expected-note @below {{destination is defined here}}
    %b = firrtl.wire : !firrtl.bundle<c: uint<1>>
    // expected-note @below {{enclosing layer block is defined here}}
    firrtl.layerblock @A {
      firrtl.when %cond : !firrtl.uint<1> {
        %b_c = firrtl.subfield %b[c] : !firrtl.bundle<c: uint<1>>
        // expected-error @below {{'firrtl.matchingconnect' op connects to a destination which is defined outside its enclosing layer block}}
        firrtl.matchingconnect %b_c, %a : !firrtl.uint<1>
      }
    }
  }
}

// -----

// A layer block may not drive sinks outside the layer block through a
// subaccess that sits inside it.
firrtl.circuit "LayerBlockDrivesSinksOutsideSubaccess" {
  firrtl.layer @A bind {}
  firrtl.module @LayerBlockDrivesSinksOutsideSubaccess(in %a : !firrtl.uint<1>, in %i : !firrtl.uint<1>) {
    // expected-note @below {{destination is defined here}}
    %b = firrtl.wire : !firrtl.vector<uint<1>, 2>
    // expected-note @below {{enclosing layer block is defined here}}
    firrtl.layerblock @A {
      %b_i = firrtl.subaccess %b[%i] : !firrtl.vector<uint<1>, 2>, !firrtl.uint<1>
      // expected-error @below {{'firrtl.matchingconnect' op connects to a destination which is defined outside its enclosing layer block}}
      firrtl.matchingconnect %b_i, %a : !firrtl.uint<1>
    }
  }
}

// -----

// A layer block may not attach to an analog declared outside the layer block.
firrtl.circuit "LayerBlockAttachesOutside" {
  firrtl.layer @A bind {}
  firrtl.extmodule @Bar(in a: !firrtl.analog<1>)
  // expected-note @below {{operand is defined here}}
  firrtl.module @LayerBlockAttachesOutside(in %a: !firrtl.analog<1>) {
    // expected-note @below {{enclosing layer block is defined here}}
    firrtl.layerblock @A {
      %b_a = firrtl.instance b @Bar(in a: !firrtl.analog<1>)
      // expected-error @below {{'firrtl.attach' op attaches to "a" which is defined outside its enclosing layer block for layer @A}}
      firrtl.attach %b_a, %a : !firrtl.analog<1>, !firrtl.analog<1>
    }
  }
}

// -----

// A nested layer block may not attach to an analog declared in its parent.
firrtl.circuit "LayerBlockAttachesOutsideNested" {
  firrtl.layer @A bind {
    firrtl.layer @B bind {}
  }
  firrtl.module @LayerBlockAttachesOutsideNested() {
    firrtl.layerblock @A {
      // expected-note @below {{operand is defined here}}
      %w = firrtl.wire : !firrtl.analog<1>
      // expected-note @below {{enclosing layer block is defined here}}
      firrtl.layerblock @A::@B {
        %x = firrtl.wire : !firrtl.analog<1>
        // expected-error @below {{'firrtl.attach' op attaches to "w" which is defined outside its enclosing layer block for layer @A::@B}}
        firrtl.attach %x, %w : !firrtl.analog<1>, !firrtl.analog<1>
      }
    }
  }
}

// -----

// A layer block may not attach to a field of an instance declared outside it.
firrtl.circuit "LayerBlockAttachesOutsideInstance" {
  firrtl.layer @A inline {}
  firrtl.extmodule @Bar(in a: !firrtl.bundle<x: analog<1>>)
  firrtl.module @LayerBlockAttachesOutsideInstance(in %c: !firrtl.uint<1>) {
    // expected-note @below {{operand is defined here}}
    %b_a = firrtl.instance b @Bar(in a: !firrtl.bundle<x: analog<1>>)
    // expected-note @below {{enclosing layer block is defined here}}
    firrtl.layerblock @A {
      %w = firrtl.wire : !firrtl.analog<1>
      firrtl.when %c : !firrtl.uint<1> {
        %b_a_x = firrtl.subfield %b_a[x] : !firrtl.bundle<x: analog<1>>
        // expected-error @below {{'firrtl.attach' op attaches to "b.a.x" which is defined outside its enclosing layer block for layer @A}}
        firrtl.attach %w, %b_a_x : !firrtl.analog<1>, !firrtl.analog<1>
      }
    }
  }
}

// -----

// A layer block may not attach to an analog declared outside it through a
// subaccess that sits inside it.
firrtl.circuit "LayerBlockAttachesOutsideSubaccess" {
  firrtl.layer @A bind {}
  firrtl.module @LayerBlockAttachesOutsideSubaccess(in %i: !firrtl.uint<1>) {
    // expected-note @below {{operand is defined here}}
    %v = firrtl.wire : !firrtl.vector<analog<1>, 2>
    // expected-note @below {{enclosing layer block is defined here}}
    firrtl.layerblock @A {
      %w = firrtl.wire : !firrtl.analog<1>
      %v_i = firrtl.subaccess %v[%i] : !firrtl.vector<analog<1>, 2>, !firrtl.uint<1>
      // expected-error @below {{'firrtl.attach' op attaches to "v" which is defined outside its enclosing layer block for layer @A}}
      firrtl.attach %w, %v_i : !firrtl.analog<1>, !firrtl.analog<1>
    }
  }
}

// -----

// An enabled layer on the module does not let a layer block of that layer
// attach to an analog declared outside the layer block.
firrtl.circuit "LayerBlockAttachesOutsideEnabledLayer" {
  firrtl.layer @A bind {}
  // expected-note @below {{operand is defined here}}
  firrtl.module @LayerBlockAttachesOutsideEnabledLayer(in %a: !firrtl.analog<1>) attributes {layers = [@A]} {
    // expected-note @below {{enclosing layer block is defined here}}
    firrtl.layerblock @A {
      %w = firrtl.wire : !firrtl.analog<1>
      // expected-error @below {{'firrtl.attach' op attaches to "a" which is defined outside its enclosing layer block for layer @A}}
      firrtl.attach %w, %a : !firrtl.analog<1>, !firrtl.analog<1>
    }
  }
}


// -----

firrtl.circuit "IllegalRefResolve_NotInLayerBlock" {
  firrtl.layer @A bind {
  }
  firrtl.module @IllegalRefResolve_NotInLayerBlock() {
    %0 = firrtl.wire : !firrtl.probe<uint<1>, @A>
    // expected-error @below {{'firrtl.ref.resolve' op ambient layers are insufficient to resolve reference}}
    // expected-note  @below {{missing layer requirements: @A}}
    %1 = firrtl.ref.resolve %0 : !firrtl.probe<uint<1>, @A>
  }
}

// -----

firrtl.circuit "IllegalRefResolve_IllegalLayer" {
  firrtl.layer @A bind {}
  firrtl.layer @B bind {}
  firrtl.module @IllegalRefResolve_IllegalLayer() {
    %0 = firrtl.wire : !firrtl.probe<uint<1>, @A>
    firrtl.layerblock @B {
      // expected-error @below {{'firrtl.ref.resolve' op ambient layers are insufficient to resolve reference}}
      // expected-note  @below {{missing layer requirements: @A}}
      %1 = firrtl.ref.resolve %0 : !firrtl.probe<uint<1>, @A>
    }
  }
}

// -----

firrtl.circuit "InvalidProbeAssociationPort_SymbolDoesNotExist" {
  // expected-error @below {{probe port 'a' is associated with layer '@B', but this layer was not defined}}
  firrtl.module @InvalidProbeAssociationPort_SymbolDoesNotExist(out %a: !firrtl.probe<uint<1>, @B>) {
  }
}

// -----

firrtl.circuit "InvalidProbeAssociationPort_SymbolIsNotALayer" {
  // expected-note @below {{symbol refers to this op}}
  firrtl.module @B() {}
  // expected-error @below {{probe port 'a' is associated with layer '@B', but symbol '@B' does not refer to a 'firrtl.layer' op}}
  firrtl.module @InvalidProbeAssociationPort_SymbolIsNotALayer(out %a: !firrtl.probe<uint<1>, @B>) {
  }
}

// -----

firrtl.circuit "InvalidProbeAssociationWire_SymbolDoesNotExist" {
  firrtl.module @InvalidProbeAssociationWire_SymbolDoesNotExist() {
    // expected-error @below {{'firrtl.wire' op is associated with layer '@B', but this layer was not defined}}
    %a = firrtl.wire : !firrtl.probe<uint<1>, @B>
  }
}

// -----

firrtl.circuit "InvalidProbeAssociationWire_SymbolIsNotALayer" {
  // expected-note @below {{symbol refers to this op}}
  firrtl.module @B() {}
  firrtl.module @InvalidProbeAssociationWire_SymbolIsNotALayer() {
    // expected-error @below {{'firrtl.wire' op is associated with layer '@B', but symbol '@B' does not refer to a 'firrtl.layer' op}}
    %a = firrtl.wire : !firrtl.probe<uint<1>, @B>
  }
}

// -----

firrtl.circuit "UnknownEnabledLayer" {
  // expected-error @below {{'firrtl.module' op enables undefined layer '@A'}}
  firrtl.module @UnknownEnabledLayer() attributes {layers = [@A]} {}
}

// -----

firrtl.circuit "RWProbeRemote" {
  firrtl.module @Other() {
    %w = firrtl.wire sym @x : !firrtl.uint<1>
  }
  firrtl.module @RWProbeRemote() {
    // expected-error @below {{op has non-local target}}
    %rw = firrtl.ref.rwprobe <@Other::@x> : !firrtl.rwprobe<uint<1>>
  }
}

// -----

firrtl.circuit "RWProbeBadTarget" {
  firrtl.module @RWProbeBadTarget() {
    // expected-error @below {{has target that cannot be resolved: #hw.innerNameRef<@RWProbeBadTarget::@x>}}
    %rw = firrtl.ref.rwprobe <@RWProbeBadTarget::@x> : !firrtl.rwprobe<uint<1>>
  }
}


// -----

firrtl.circuit "RWProbeNonBase" {
  firrtl.module @RWProbeNonBase() {
    // expected-error @below {{expected base type, found '!firrtl.string'}}
    %rw = firrtl.ref.rwprobe <@RWProbeTypes::@invalid> : !firrtl.rwprobe<string>
  }
}

// -----

firrtl.circuit "RWProbeTypes" {
  firrtl.module @RWProbeTypes() {
    // expected-note @below {{target resolves here}}
    %w = firrtl.wire sym @x : !firrtl.sint<1>
    // expected-error @below {{op has type mismatch: target resolves to '!firrtl.sint<1>' instead of expected '!firrtl.uint<1>'}}
    %rw = firrtl.ref.rwprobe <@RWProbeTypes::@x> : !firrtl.rwprobe<uint<1>>
  }
}

// -----

firrtl.circuit "RWProbeInstance" {
  firrtl.extmodule @Ext()
  firrtl.module @RWProbeInstance() {
    // expected-note @below {{target resolves here}}
    firrtl.instance inst sym @inst @Ext()
    // expected-error @below {{op has target that cannot be probed}}
    %rw = firrtl.ref.rwprobe <@RWProbeInstance::@inst> : !firrtl.rwprobe<uint<1>>
  }
}

// -----

firrtl.circuit "RWProbeUseDef" {
  firrtl.module @RWProbeUseDef(in %cond : !firrtl.uint<1>) {
    firrtl.when %cond : !firrtl.uint<1> {
      // expected-note @below {{target here}}
      %w = firrtl.wire sym @x : !firrtl.uint<1>
    } else {
      // expected-error @below {{not dominated by target}}
      %rw = firrtl.ref.rwprobe <@RWProbeUseDef::@x> : !firrtl.rwprobe<uint<1>>
    }
  }
}

// -----

firrtl.circuit "MissingClassForObjectPortInModule" {
  // expected-error @below {{'firrtl.module' op references unknown class @Missing}}
  firrtl.module @MissingClassForObjectPortInModule(out %o: !firrtl.class<@Missing()>) {}
}

// -----

firrtl.circuit "MissingClassForObjectPortInClass" {
  firrtl.module @MissingClassForObjectPortInClass() {}
  // expected-error @below {{'firrtl.class' op references unknown class @Missing}}
  firrtl.class @MyClass(out %o: !firrtl.class<@Missing()>) {}
}

// -----

firrtl.circuit "MissingClassForObjectDeclaration" {
  firrtl.module @ObjectClassMissing() {
    // expected-error @below {{'firrtl.object' op references unknown class @Missing}}
    %0 = firrtl.object @Missing()
  }
}

// -----

firrtl.circuit "ClassTypeWrongPortName" {
  firrtl.class @MyClass(out %str: !firrtl.string) {}
  // expected-error @below {{'firrtl.module' op port #0 has wrong name, got "xxx", expected "str"}}
  firrtl.module @ClassTypeWrongPortName(out %port: !firrtl.class<@MyClass(out xxx: !firrtl.string)>) {}
}

// -----

firrtl.circuit "ClassTypeWrongPortDir" {
  firrtl.class @MyClass(out %str: !firrtl.string) {}
    // expected-error @below {{'firrtl.module' op port "str" has wrong direction, got in, expected out}}
  firrtl.module @ClassTypeWrongPortDir(out %port: !firrtl.class<@MyClass(in str: !firrtl.string)>) {}
}

// -----

firrtl.circuit "ClassTypeWrongPortType" {
  firrtl.class @MyClass(out %str: !firrtl.string) {}
  // expected-error @below {{'firrtl.module' op port "str" has wrong type, got '!firrtl.integer', expected '!firrtl.string'}}
  firrtl.module @ClassTypeWrongPortType(out %port: !firrtl.class<@MyClass(out str: !firrtl.integer)>) {}
}

// -----

firrtl.circuit "ConstClassType" {
  firrtl.class @MyClass(out %str: !firrtl.string) {}
  // expected-error @below {{classes cannot be const}}
  firrtl.module @ConstClassType(out %port: !firrtl.const.class<@MyClass(in str: !firrtl.string)>) {}
}

// -----

firrtl.circuit "ObjectFieldDoesntExist" {
  firrtl.class @MyClass(out %str: !firrtl.string) {}
  firrtl.module @ConstClassType(out %port: !firrtl.integer) {
    %0 = firrtl.object @MyClass(out str: !firrtl.string)
    // expected-error @below {{'firrtl.object.subfield' unknown field bad_field in class type '!firrtl.class<@MyClass(out str: !firrtl.string)>'}}
    %1 = firrtl.object.subfield %0[bad_field] : !firrtl.class<@MyClass(out str: !firrtl.string)>
  }
}

// -----
// Try to read from an output object's input ports.

firrtl.circuit "Top" {
  firrtl.class @MyClass(in %input: !firrtl.string) {}

  // expected-note @below {{the source was defined here}}
  firrtl.module @Top(out %object: !firrtl.class<@MyClass(in input : !firrtl.string)>,  out %str: !firrtl.string) {
    %0 = firrtl.object.subfield %object[input] : !firrtl.class<@MyClass(in input: !firrtl.string)>
    // expected-error @below {{connect has invalid flow: the source expression "object.input" has no flow, expected source or duplex flow}}
    firrtl.propassign %str, %0 : !firrtl.string
  }
}

// -----
// Try to assign to an output object's inputs. This fails because we can only
// assign to the input ports of a local object declaration. An output object
// must be wholly assigned.

firrtl.circuit "Top" {
  firrtl.class @MyClass(in %input: !firrtl.string) {}

  // expected-note @below {{the destination was defined here}}
  firrtl.module @Top(out %port: !firrtl.class<@MyClass(in input : !firrtl.string)>) {
    %0 = firrtl.string "foo"
    %1 = firrtl.object.subfield %port[input] : !firrtl.class<@MyClass(in input: !firrtl.string)>
    // expected-error @below {{connect has invalid flow: the destination expression "port.input" has no flow, expected sink or duplex flow}}
    firrtl.propassign %1, %0 : !firrtl.string
  }
}

// -----
// Try to assign to an input object's inputs.

firrtl.circuit "Top" {
  firrtl.class @MyClass(in %input: !firrtl.string) {}

  // expected-note @below {{the destination was defined here}}
  firrtl.module @Top(out %port: !firrtl.class<@MyClass(in input : !firrtl.string)>) {
    %0 = firrtl.string "foo"
    %1 = firrtl.object.subfield %port[input] : !firrtl.class<@MyClass(in input: !firrtl.string)>
    // expected-error @below {{connect has invalid flow: the destination expression "port.input" has no flow, expected sink or duplex flow}}
    firrtl.propassign %1, %0 : !firrtl.string
  }
}

// -----
// Try to read from an output property port with sink flow.
firrtl.circuit "Top" {
  // expected-note @below {{the source was defined here}}
  firrtl.module @Top(out %a : !firrtl.string, out %b : !firrtl.string) {
    // expected-error @below {{connect has invalid flow: the source expression "b" has sink flow, expected source or duplex flow}}
    firrtl.propassign %a, %b : !firrtl.string
  }
}

// -----
// Try to read from an input property instance port with sink flow.

firrtl.circuit "Top" {
  firrtl.module @Child(in %in : !firrtl.string) { }
  firrtl.module @Top(out %out : !firrtl.string) {
    // expected-note @below {{the source was defined here}}
    %child_in = firrtl.instance child @Child(in in : !firrtl.string)
    // expected-error @below {{connect has invalid flow: the source expression "child.in" has sink flow, expected source or duplex flow}}
    firrtl.propassign %out, %child_in : !firrtl.string
  }
}

// -----
// Try to assign to the input port of an output object of a local object.
// This fails because we can only assign directly to the ports of a local object
// declaration.

firrtl.circuit "Top" {
  firrtl.class @B(in %input : !firrtl.string) {}

  firrtl.class @A(out %b: !firrtl.class<@B(in input: !firrtl.string)>) {}

  firrtl.module @Top(out %port: !firrtl.class<@MyClass(in input : !firrtl.string)>) {
    // expected-note @below {{the destination was defined here}}
    %a = firrtl.object @A(out b: !firrtl.class<@B(in input: !firrtl.string)>)
    %b = firrtl.object.subfield %a[b] : !firrtl.class<@A(out b: !firrtl.class<@B(in input: !firrtl.string)>)>
    %input = firrtl.object.subfield %b[input] : !firrtl.class<@B(in input: !firrtl.string)>
    %value = firrtl.string "foo"
    // expected-error @below {{connect has invalid flow: the destination expression "a.b.input" has no flow, expected sink or duplex flow}}
    firrtl.propassign %input, %value : !firrtl.string
  }
}

// -----

firrtl.circuit "InvalidBool" {
  firrtl.module @InvalidBool() {
     // expected-error @below {{invalid kind of attribute specified}}
     %0 = firrtl.bool "invalid"
  }
}

// -----

firrtl.circuit "InvalidDouble" {
  firrtl.module @InvalidDouble() {
     // expected-error @below {{invalid kind of attribute specified}}
     %0 = firrtl.double "invalid"
  }
}

// -----

firrtl.circuit "InvalidInnerSymTooHigh" {
  firrtl.module @InvalidInnerSymTooHigh () {
    // expected-error @below {{field id 1 is greater than the maximum field id 0}}
    %w = firrtl.wire sym [<@"test",1,public>] : !firrtl.uint<5>
  }
}

// -----

firrtl.circuit "InvalidInnerSymDupe" {
  firrtl.module @InvalidInnerSymDupe() {
    // expected-error @below {{op cannot assign multiple symbol names to the field id 0}}
    %w = firrtl.wire sym [<@"foo",0,public>,<@"bar",0,public>] : !firrtl.uint<5>
  }
}

// -----

firrtl.circuit "InstanceOfClass" {
  // expected-note @below {{class declared here}}
  firrtl.class @A() {}
  firrtl.module @InstanceOfClass() {
    // expected-error @below {{op must instantiate a module not a class}}
    firrtl.instance a @A()
  }
}

// -----

firrtl.circuit "InputProbePublic" {
  // expected-error @below {{input probe not allowed}}
  firrtl.module @InputProbePublic(in %in : !firrtl.probe<uint<1>>) { }
}

// -----

firrtl.circuit "InputProbePrivate" {
  firrtl.module @InputProbePrivate() { }
  // expected-error @below {{input probe not allowed}}
  firrtl.module private @Private(in %in : !firrtl.probe<uint<1>>) { }
}

// -----

firrtl.circuit "InputProbeExt" {
  // expected-error @below {{input probe}}
  firrtl.extmodule @InputProbeExt(in in : !firrtl.probe<uint<1>>)
}

// -----

firrtl.circuit "InputProbeExt" {
  // expected-error @below {{input probe not allowed}}
  firrtl.extmodule @InputProbeExt(in in : !firrtl.openbundle<b flip: openbundle<p flip: probe<uint<1>>>>)
}

// -----

firrtl.circuit "InvalidOption" {
  firrtl.module private @Target() {}

  firrtl.module @InvalidOption() {
    // expected-error @below {{op option "Bad" does not exist}}
    firrtl.instance_choice inst @Target alternatives @Bad { @FPGA -> @Target } ()
  }
}

// -----

firrtl.circuit "InvalidCase" {
  firrtl.option @Platform {
    firrtl.option_case @FPGA
    firrtl.option_case @ASIC
  }

  firrtl.module private @Target() {}

  firrtl.module @InvalidCase() {
    // expected-error @below {{op option "Platform" does not contain option case @Platform::@BAD}}
    firrtl.instance_choice inst @Target alternatives @Platform { @BAD -> @Target } ()
  }
}

// -----

firrtl.circuit "InvalidDefaultTarget" {
  firrtl.option @Platform {
    firrtl.option_case @FPGA
    firrtl.option_case @ASIC
  }

  firrtl.module private @Target() {}

  firrtl.module @InvalidTarget() {
    // expected-error @below {{op invalid symbol reference}}
    firrtl.instance_choice inst @BadTarget alternatives @Platform { @FPGA -> @Target } ()
  }
}

// -----

firrtl.circuit "InvalidTarget" {
  firrtl.option @Platform {
    firrtl.option_case @FPGA
    firrtl.option_case @ASIC
  }

  firrtl.module private @Target() {}

  firrtl.module @InvalidTarget() {
    // expected-error @below {{op invalid symbol reference}}
    firrtl.instance_choice inst @Target alternatives @Platform { @FPGA -> @BadTarget } ()
  }
}

// -----

firrtl.circuit "InvalidCaseTarget" {
  firrtl.option @Platform {
    firrtl.option_case @FPGA
    firrtl.option_case @ASIC
  }

  firrtl.module private @Target() {}

  firrtl.module @InvalidCaseTarget() {
    // expected-error @below {{op option "BadPlatform" does not exist}}
    firrtl.instance_choice inst @Target alternatives @BadPlatform { @FPGA -> @Target } ()
  }
}

// -----

firrtl.circuit "NoCases" {
  firrtl.module private @Target() {}

  firrtl.module @NoCases() {
    // expected-error @below {{'firrtl.instance_choice' op must have at least one case}}
    "firrtl.instance_choice"() {
      moduleNames = [@Target],
      caseNames = [],
      name = "inst",
      nameKind = #firrtl<name_kind interesting_name>,
      portDirections = array<i1>,
      portNames = [],
      domainInfo = [],
      annotations = [],
      portAnnotations = [],
      layers = []
    } : () -> ()
  }
}

// -----

firrtl.circuit "MismatchedCases" {
  firrtl.option @Platform {
    firrtl.option_case @FPGA
    firrtl.option_case @ASIC
  }

  firrtl.option @Perf {
    firrtl.option_case @Fast
    firrtl.option_case @Slow
  }

  firrtl.module private @Target() {}

  firrtl.module @MismatchedCases() {
    // expected-error @below {{op case @Perf::@Fast is not in the same option group as @Platform::@ASIC}}
    "firrtl.instance_choice"() {
      moduleNames = [@Target, @Target, @Target],
      caseNames = [@Platform::@ASIC, @Perf::@Fast],
      name = "inst",
      nameKind = #firrtl<name_kind interesting_name>,
      portDirections = array<i1>,
      portNames = [],
      domainInfo = [],
      annotations = [],
      portAnnotations = [],
      layers = []
    } : () -> ()
  }
}

// -----

firrtl.circuit "Top" {
  firrtl.layer @A bind {}
  firrtl.option @O {
    firrtl.option_case @C
  }
  // expected-note @below {{original module declared here}}
  firrtl.module @Foo() attributes {layers = [@A]} {}
  firrtl.module @Bar() attributes {layers = [@A]} {}
  firrtl.module @Top() {
    // expected-error @below {{'firrtl.instance_choice' op layers must be [@A], but got []}}
    firrtl.instance_choice foo @Foo alternatives @O {
      @C -> @Bar
    } ()
  }
}


// -----

firrtl.circuit "Top" {
  firrtl.layer @A bind {}
  firrtl.layer @B bind {}
  firrtl.option @O {
    firrtl.option_case @C
  }
  firrtl.module @Foo() attributes {layers = [@A]} {}
  // expected-note @below {{original module declared here}}
  firrtl.module @Bar() attributes {layers = [@B]} {}
  firrtl.module @Top() attributes {layers = [@A, @B]} {
    // expected-error @below {{'firrtl.instance_choice' op layers must be [@B], but got [@A]}}
    firrtl.instance_choice foo {layers = [@A]} @Foo alternatives @O {
      @C -> @Bar
    } ()
  }
}

// -----

firrtl.circuit "IntmoduleWithInstanceChoice" {
  firrtl.option @Opt {
    firrtl.option_case @A
  }

  firrtl.intmodule @test(in i: !firrtl.clock, out size: !firrtl.uint<32>) attributes {intrinsic = "circt.sizeof"}

  firrtl.module @IntmoduleWithInstanceChoice() {
    // expected-error @below {{intmodule must be instantiated with instance op, not via 'firrtl.instance_choice'}}
    %i1, %size = firrtl.instance_choice inst interesting_name @test alternatives @Opt { @A -> @test }(in i: !firrtl.clock, out size: !firrtl.uint<32>)
  }
}

// -----

firrtl.circuit "DPI" {
  firrtl.module @DPI(in %clock : !firrtl.clock, in %enable : !firrtl.uint<1>, in %in_0: !firrtl.uint<4>, in %in_1: !firrtl.uint) {
    // expected-error @below {{unknown width is not allowed for DPI}}
    %1 = firrtl.int.dpi.call "clocked_result"(%in_1) clock %clock enable %enable : (!firrtl.uint) -> !firrtl.uint<8>
  }
}


// -----

firrtl.circuit "DPI" {
  firrtl.module @DPI(in %clock : !firrtl.clock, in %enable : !firrtl.uint<1>, in %in_0: !firrtl.uint<4>, in %in_1: !firrtl.uint) {
    // expected-error @below {{integer types used by DPI functions must have a specific bit width; it must be equal to 1(bit), 8(byte), 16(shortint), 32(int), 64(longint) or greater than 64, but got '!firrtl.uint<4>'}}
    %0 = firrtl.int.dpi.call "clocked_result"(%in_0) clock %clock enable %enable : (!firrtl.uint<4>) -> !firrtl.uint<8>
  }
}

// -----

firrtl.circuit "DPI" {
  firrtl.module @DPI(in %clock : !firrtl.clock, in %enable : !firrtl.uint<1>, in %in_0: !firrtl.uint<8>, in %in_1: !firrtl.uint) {
    // expected-error @below {{inputNames has 0 elements but there are 1 input arguments}}
    %0 = firrtl.int.dpi.call "clocked_result"(%in_0) clock %clock enable %enable {inputNames=[]} : (!firrtl.uint<8>) -> !firrtl.uint<8>
  }
}

// -----

firrtl.circuit "DPI" {
  firrtl.module @DPI(in %clock : !firrtl.clock, in %enable : !firrtl.uint<1>, in %in_0: !firrtl.uint<8>, in %in_1: !firrtl.uint) {
    // expected-error @below {{output name is given but there is no result}}
    firrtl.int.dpi.call "clocked_result"(%in_0) clock %clock enable %enable {outputName="foo"} : (!firrtl.uint<8>) -> ()
  }
}


// -----

firrtl.circuit "LHSTypes" {
firrtl.module @LHSTypes() {
  // expected-error @below {{expected base type}}
  builtin.unrealized_conversion_cast to !firrtl.bundle<a: lhs<uint<1>>>
}
}

// -----

firrtl.circuit "LHSTypes" {
firrtl.module @LHSTypes() {
  // expected-error @below {{expected base type}}
  builtin.unrealized_conversion_cast to !firrtl.vector<lhs<uint<1>>, 1>
}
}

// -----

firrtl.circuit "LHSTypes" {
firrtl.module @LHSTypes() {
  // expected-error @below {{expected base type}}
  builtin.unrealized_conversion_cast to !firrtl.lhs<lhs<uint<1>>>
}
}

// -----

firrtl.circuit "LHSTypes" {
firrtl.module @LHSTypes() {
  // expected-error @below {{bundle element "a" cannot have a left-hand side type}}
  builtin.unrealized_conversion_cast to !firrtl.openbundle<a: lhs<uint<1>>>
}
}

// -----

firrtl.circuit "LHSTypes" {
firrtl.module @LHSTypes() {
  // expected-error @below {{vector cannot have a left-hand side type}}
  builtin.unrealized_conversion_cast to !firrtl.openvector<lhs<uint<1>>, 1>
}
}

// -----

firrtl.circuit "DomainInOpenBundle" {
  firrtl.domain @D
  firrtl.module @DomainInOpenBundle() {
    // expected-error @below {{bundle element "domain" cannot have a domain type}}
    builtin.unrealized_conversion_cast to !firrtl.openbundle<domain: domain<@D()>>
  }
}

// -----

firrtl.circuit "DomainInOpenVector" {
  firrtl.domain @D
  firrtl.module @DomainInOpenVector() {
    // expected-error @below {{vector cannot have a domain type}}
    builtin.unrealized_conversion_cast to !firrtl.openvector<domain<@D()>, 1>
  }
}

// -----

firrtl.circuit "LHSTypes" {
firrtl.module @LHSTypes() {
  // expected-error @below {{lhs type cannot contain an AnalogType}}
  builtin.unrealized_conversion_cast to !firrtl.lhs<analog<1>>
}
}

// -----

// expected-error @below {{op does not contain module with same name as circuit}}
firrtl.circuit "NoMain" { }

// -----

firrtl.circuit "PrivateMain" {
  // expected-error @below {{main module must be public}}
  firrtl.module private @PrivateMain() {}
}

// -----

firrtl.circuit "MainNotModule" {
  // expected-error @below {{entity with name of circuit must be a module}}
  func.func @MainNotModule() {
    return
  }
}

// -----

firrtl.circuit "MultipleDUTModules" {
  firrtl.module @MultipleDUTModules() {}
  // expected-error @below {{is annotated as the design-under-test}}
  firrtl.module @Foo() attributes {
    annotations = [
      {
        class = "sifive.enterprise.firrtl.MarkDUTAnnotation"
      }
    ]
  } {}
  // expected-note @below {{is also annotated as the DUT}}
  firrtl.module @Bar() attributes {
    annotations = [
      {
        class = "sifive.enterprise.firrtl.MarkDUTAnnotation"
      }
    ]
  } {}
  // expected-note @below {{is also annotated as the DUT}}
  firrtl.module @Baz() attributes {
    annotations = [
      {
        class = "sifive.enterprise.firrtl.MarkDUTAnnotation"
      }
    ]
  } {}
}

// -----

firrtl.circuit "Foo" {
  firrtl.module @Foo(in %a: !firrtl.uint<42>) {
    // expected-error @below {{result types and region argument types must match}}
    firrtl.contract %a : !firrtl.uint<42> {
    ^bb0:
    }
  }
}

// -----

firrtl.circuit "Foo" {
  firrtl.module @Foo(in %a: !firrtl.uint<42>) {
    // expected-error @below {{result types and region argument types must match}}
    firrtl.contract {
    ^bb0(%arg0: !firrtl.uint<1337>):
    }
  }
}

// -----

firrtl.circuit "Foo" {
  firrtl.module @Foo(in %a: !firrtl.uint<42>) {
    // expected-error @below {{result types and region argument types must match}}
    firrtl.contract %a : !firrtl.uint<42> {
    ^bb0(%arg0: !firrtl.uint<1337>):
    }
  }
}

// -----

firrtl.circuit "FormalTargetUnknown" {
  firrtl.extmodule @FormalTargetUnknown()
  // expected-error @below {{op targets unknown module @A}}
  firrtl.formal @foo, @A {}
}

// -----

firrtl.circuit "FormalTargetInvalid" {
  firrtl.extmodule @FormalTargetInvalid()
  // expected-error @below {{op target @A is not a module}}
  firrtl.formal @foo, @A {}
  // expected-note @below {{target defined here}}
  firrtl.layer @A inline {}
}

// -----

firrtl.circuit "SimulationTargetUnknown" {
  firrtl.extmodule @SimulationTargetUnknown()
  // expected-error @below {{op targets unknown module @A}}
  firrtl.simulation @foo, @A {}
}

// -----

firrtl.circuit "SimulationTargetInvalid" {
  firrtl.extmodule @SimulationTargetInvalid()
  // expected-error @below {{op target @A is not a module}}
  firrtl.simulation @foo, @A {}
  // expected-note @below {{target defined here}}
  firrtl.layer @A inline {}
}

// -----

firrtl.circuit "SimulationPortCount" {
  firrtl.extmodule @SimulationPortCount()
  // expected-error @below {{op target @Foo must have at least 4 ports, got 0 instead}}
  firrtl.simulation @foo, @Foo {}
  // expected-note @below {{target defined here}}
  firrtl.extmodule @Foo()
}

// -----

firrtl.circuit "SimulationPortName0" {
  firrtl.extmodule @SimulationPortName0()
  // expected-error @below {{op target @Foo port 0 must be called "clock", got "foo" instead}}
  firrtl.simulation @foo, @Foo {}
  // expected-note @below {{target defined here}}
  firrtl.extmodule @Foo(
    in foo: !firrtl.clock,
    in init: !firrtl.uint<1>,
    out done: !firrtl.uint<1>,
    out success: !firrtl.uint<1>
  )
}

// -----

firrtl.circuit "SimulationPortName1" {
  firrtl.extmodule @SimulationPortName1()
  // expected-error @below {{op target @Foo port 1 must be called "init", got "foo" instead}}
  firrtl.simulation @foo, @Foo {}
  // expected-note @below {{target defined here}}
  firrtl.extmodule @Foo(
    in clock: !firrtl.clock,
    in foo: !firrtl.uint<1>,
    out done: !firrtl.uint<1>,
    out success: !firrtl.uint<1>
  )
}

// -----

firrtl.circuit "SimulationPortName2" {
  firrtl.extmodule @SimulationPortName2()
  // expected-error @below {{op target @Foo port 2 must be called "done", got "foo" instead}}
  firrtl.simulation @foo, @Foo {}
  // expected-note @below {{target defined here}}
  firrtl.extmodule @Foo(
    in clock: !firrtl.clock,
    in init: !firrtl.uint<1>,
    out foo: !firrtl.uint<1>,
    out success: !firrtl.uint<1>
  )
}

// -----

firrtl.circuit "SimulationPortName3" {
  firrtl.extmodule @SimulationPortName3()
  // expected-error @below {{op target @Foo port 3 must be called "success", got "foo" instead}}
  firrtl.simulation @foo, @Foo {}
  // expected-note @below {{target defined here}}
  firrtl.extmodule @Foo(
    in clock: !firrtl.clock,
    in init: !firrtl.uint<1>,
    out done: !firrtl.uint<1>,
    out foo: !firrtl.uint<1>
  )
}

// -----

firrtl.circuit "SimulationPortDirection0" {
  firrtl.extmodule @SimulationPortDirection0()
  // expected-error @below {{op target @Foo port "clock" must be an input, got an output instead}}
  firrtl.simulation @foo, @Foo {}
  // expected-note @below {{target defined here}}
  firrtl.extmodule @Foo(
    out clock: !firrtl.clock,
    in init: !firrtl.uint<1>,
    out done: !firrtl.uint<1>,
    out success: !firrtl.uint<1>
  )
}

// -----

firrtl.circuit "SimulationPortDirection1" {
  firrtl.extmodule @SimulationPortDirection1()
  // expected-error @below {{op target @Foo port "init" must be an input, got an output instead}}
  firrtl.simulation @foo, @Foo {}
  // expected-note @below {{target defined here}}
  firrtl.extmodule @Foo(
    in clock: !firrtl.clock,
    out init: !firrtl.uint<1>,
    out done: !firrtl.uint<1>,
    out success: !firrtl.uint<1>
  )
}

// -----

firrtl.circuit "SimulationPortDirection2" {
  firrtl.extmodule @SimulationPortDirection2()
  // expected-error @below {{op target @Foo port "done" must be an output, got an input instead}}
  firrtl.simulation @foo, @Foo {}
  // expected-note @below {{target defined here}}
  firrtl.extmodule @Foo(
    in clock: !firrtl.clock,
    in init: !firrtl.uint<1>,
    in done: !firrtl.uint<1>,
    out success: !firrtl.uint<1>
  )
}

// -----

firrtl.circuit "SimulationPortDirection3" {
  firrtl.extmodule @SimulationPortDirection3()
  // expected-error @below {{op target @Foo port "success" must be an output, got an input instead}}
  firrtl.simulation @foo, @Foo {}
  // expected-note @below {{target defined here}}
  firrtl.extmodule @Foo(
    in clock: !firrtl.clock,
    in init: !firrtl.uint<1>,
    out done: !firrtl.uint<1>,
    in success: !firrtl.uint<1>
  )
}

// -----

firrtl.circuit "SimulationPortType0" {
  firrtl.extmodule @SimulationPortType0()
  // expected-error @below {{op target @Foo port "clock" must be a '!firrtl.clock', got '!firrtl.reset' instead}}
  firrtl.simulation @foo, @Foo {}
  // expected-note @below {{target defined here}}
  firrtl.extmodule @Foo(
    in clock: !firrtl.reset,
    in init: !firrtl.uint<1>,
    out done: !firrtl.uint<1>,
    out success: !firrtl.uint<1>
  )
}

// -----

firrtl.circuit "SimulationPortType1" {
  firrtl.extmodule @SimulationPortType1()
  // expected-error @below {{op target @Foo port "init" must be a '!firrtl.uint<1>', got '!firrtl.reset' instead}}
  firrtl.simulation @foo, @Foo {}
  // expected-note @below {{target defined here}}
  firrtl.extmodule @Foo(
    in clock: !firrtl.clock,
    in init: !firrtl.reset,
    out done: !firrtl.uint<1>,
    out success: !firrtl.uint<1>
  )
}

// -----

firrtl.circuit "SimulationPortType2" {
  firrtl.extmodule @SimulationPortType2()
  // expected-error @below {{op target @Foo port "done" must be a '!firrtl.uint<1>', got '!firrtl.reset' instead}}
  firrtl.simulation @foo, @Foo {}
  // expected-note @below {{target defined here}}
  firrtl.extmodule @Foo(
    in clock: !firrtl.clock,
    in init: !firrtl.uint<1>,
    out done: !firrtl.reset,
    out success: !firrtl.uint<1>
  )
}

// -----

firrtl.circuit "SimulationPortType3" {
  firrtl.extmodule @SimulationPortType3()
  // expected-error @below {{op target @Foo port "success" must be a '!firrtl.uint<1>', got '!firrtl.reset' instead}}
  firrtl.simulation @foo, @Foo {}
  // expected-note @below {{target defined here}}
  firrtl.extmodule @Foo(
    in clock: !firrtl.clock,
    in init: !firrtl.uint<1>,
    out done: !firrtl.uint<1>,
    out success: !firrtl.reset
  )
}

// -----

firrtl.circuit "SimulationExtraHardwarePort" {
  firrtl.extmodule @SimulationExtraHardwarePort()
  // expected-error @below {{op target @Foo port 4 contains hardware types: '!firrtl.uint<8>'}}
  firrtl.simulation @foo, @Foo {}
  // expected-note @below {{target defined here}}
  firrtl.extmodule @Foo(
    in clock: !firrtl.clock,
    in init: !firrtl.uint<1>,
    out done: !firrtl.uint<1>,
    out success: !firrtl.uint<1>,
    in extra: !firrtl.uint<8>
  )
}

// -----

firrtl.circuit "SimulationExtraHardwareInBundlePort" {
  firrtl.extmodule @SimulationExtraHardwareInBundlePort()
  // expected-error @below {{op target @Foo port 4 contains hardware types: '!firrtl.openbundle<x: uint<8>>'}}
  firrtl.simulation @foo, @Foo {}
  // expected-note @below {{target defined here}}
  firrtl.extmodule @Foo(
    in clock: !firrtl.clock,
    in init: !firrtl.uint<1>,
    out done: !firrtl.uint<1>,
    out success: !firrtl.uint<1>,
    out extra: !firrtl.openbundle<x: uint<8>>
  )
}

// -----

firrtl.circuit "BindTargetMissingModule" {
  firrtl.module @BindTargetMissing() {}
  // expected-error @below {{target #hw.innerNameRef<@XXX::@YYY> cannot be resolved}}
  firrtl.bind <@XXX::@YYY>
}

// -----

firrtl.circuit "BindTargetMissingInstance" {
  firrtl.module @BindTargetMissingInstance() {}
  // expected-error @below {{target #hw.innerNameRef<@BindTargetMissingInstance::@YYY> cannot be resolved}}
  firrtl.bind <@BindTargetMissingInstance::@YYY>
}

// -----

firrtl.circuit "BindTargetNotAnInstance" {
  firrtl.module @Target() {}
  firrtl.module @BindTargetMissingDoNotPrintFlag() {
    %wire = firrtl.wire sym @target : !firrtl.uint<8>
  }

  // expected-error @below {{target #hw.innerNameRef<@BindTargetMissingDoNotPrintFlag::@target> is not an instance}}
  firrtl.bind <@BindTargetMissingDoNotPrintFlag::@target>
}

// -----

firrtl.circuit "BindTargetMissingDoNotPrintFlag" {
  firrtl.module @Target() {}
  firrtl.module @BindTargetMissingDoNotPrintFlag() {
    firrtl.instance target sym @target @Target()
  }

  // expected-error @below {{target #hw.innerNameRef<@BindTargetMissingDoNotPrintFlag::@target> is not marked doNotPrint}}
  firrtl.bind <@BindTargetMissingDoNotPrintFlag::@target>
}

// -----

firrtl.circuit "VerbatimExprInnerRef" {
  firrtl.module @VerbatimExprInnerRef() {
    // expected-error @below {{inner symbol reference #hw.innerNameRef<@VerbatimExprInnerRef::@nonexistent> could not be found}}
    %0 = firrtl.verbatim.expr "MACRO" : () -> !firrtl.uint<1> {symbols = [#hw.innerNameRef<@VerbatimExprInnerRef::@nonexistent>]}
  }
}

// -----

firrtl.circuit "VerbatimWireInnerRef" {
  firrtl.module @VerbatimWireInnerRef() {
    // expected-error @below {{inner symbol reference #hw.innerNameRef<@Nonexistent::@w> could not be found}}
    %0 = firrtl.verbatim.wire "MACRO" : () -> !firrtl.uint<1> {symbols = [#hw.innerNameRef<@Nonexistent::@w>]}
  }
}

// -----

firrtl.circuit "VerbatimExprSymbol" {
  firrtl.module @VerbatimExprSymbol() {
    // expected-error @below {{'firrtl.verbatim.expr' op references nonexistent symbol 'Nonexistent'}}
    %0 = firrtl.verbatim.expr "{{0}}" : () -> !firrtl.uint<1> {symbols = [@Nonexistent]}
  }
}

// -----

firrtl.circuit "VerbatimWireSymbol" {
  firrtl.module @VerbatimWireSymbol() {
    // expected-error @below {{'firrtl.verbatim.wire' op references nonexistent symbol 'Nonexistent'}}
    %0 = firrtl.verbatim.wire "{{0}}" : () -> !firrtl.uint<1> {symbols = [@Nonexistent]}
  }
}

// -----

firrtl.circuit "InvalidCatOperands" {
  firrtl.module @InvalidCatOperands(in %in: !firrtl.vector<uint<4>, 4>) {
    %a = firrtl.wire : !firrtl.uint<4>
    %b = firrtl.wire : !firrtl.sint<4>
    // expected-error @below {{all operands must have same signedness}}
    // expected-error @below {{'firrtl.cat' op failed to infer returned types}}
    %result = firrtl.cat %a, %b : (!firrtl.uint<4>, !firrtl.sint<4>) -> !firrtl.uint<8>
  }
}

// -----

firrtl.circuit "XMRRefOpMissingTarget" {
  firrtl.module @XMRRefOpMissingTarget() {
    // expected-error @below {{op has an invalid symbol reference}}
    %0 = firrtl.xmr.ref @MissingTarget : !firrtl.ref<uint<1>>
  }
}

// -----

firrtl.circuit "XMRRefOpTargetsNonHierPath" {
  firrtl.extmodule @Target()
  firrtl.module @XMRRefOpMissingTarget() {
    // expected-error @below {{op does not target a hierpath op}}
    %0 = firrtl.xmr.ref @Target : !firrtl.ref<uint<1>>
  }
}

// -----

firrtl.circuit "XMRDerefOpMissingTarget" {
  firrtl.module @XMRDerefOpMissingTarget() {
    // expected-error @below {{op has an invalid symbol reference}}
    %0 = firrtl.xmr.deref @MissingTarget : !firrtl.uint<1>
  }
}

// -----

firrtl.circuit "XMRDerefOpTargetsNonHierPath" {
  firrtl.extmodule @Target()
  firrtl.module @XMRDerefOpTargetsNonHierPath() {
    // expected-error @below {{op does not target a hierpath op}}
    %0 = firrtl.xmr.deref @Target : !firrtl.uint<1>
  }
}

// -----

firrtl.circuit "UndefinedDomainKind" {
  // expected-error @below {{domain type references undefined symbol 'ClockDomain'}}
  firrtl.module @UndefinedDomainKind(
    in %A: !firrtl.domain<@ClockDomain()>
  ) {}
}

// -----

firrtl.circuit "WrongDomainKind" {
  firrtl.module @ClockDomain() {}
  // expected-error @below {{domain type references symbol 'ClockDomain' which is not a domain}}
  firrtl.module @UndefinedDomainKind(
    in %A: !firrtl.domain<@ClockDomain()>
  ) {}
}

// -----

firrtl.circuit "DomainInfoNotArray" {
  firrtl.domain @ClockDomain
  // expected-error @below {{requires valid port domain associations}}
  firrtl.module @WrongDomainPortInfo(
    in %A: !firrtl.domain<@ClockDomain()>
  ) attributes {domainInfo = 0 : i32} {}
}

// -----

firrtl.circuit "DomainInfoWrongSize" {
  firrtl.domain @ClockDomain
  // expected-error @below {{requires 2 port domain associations, but has 1}}
  firrtl.module @WrongDomainPortInfo(
    in %A: !firrtl.domain<@ClockDomain()>,
    in %a: !firrtl.uint<1>
  ) attributes {domainInfo = [[]]} {}
}

// -----

firrtl.circuit "WrongDomainPortInfo" {
  firrtl.domain @ClockDomain
  // expected-error @below {{domain associations for port 'A' must be an 'ArrayAttr'}}
  firrtl.module @WrongDomainPortInfo(
    in %A: !firrtl.domain<@ClockDomain()>
  ) attributes {domainInfo = [0 : i32]} {}
}

// -----

firrtl.circuit "DomainPortWithNonEmptyAssociations" {
  firrtl.domain @ClockDomain
  // expected-error @below {{domain type port 'A' must have empty domain associations}}
  firrtl.module @DomainPortWithNonEmptyAssociations(
    in %A: !firrtl.domain<@ClockDomain()>
  ) attributes {domainInfo = [[0 : ui32]]} {}
}

// -----

firrtl.circuit "WrongNonDomainPortInfoType" {
  firrtl.domain @ClockDomain
  // expected-error @below {{domain associations for port 'a' must be an 'ArrayAttr'}}
  firrtl.module @WrongNonDomainPortInfoType(
    in %a: !firrtl.uint<1>
  ) attributes {domainInfo = ["hello"]} {}
}

// -----

firrtl.circuit "WrongNonDomainPortInfoElementType" {
  firrtl.domain @ClockDomain
  // expected-error @below {{domain associations for port 'a' must be an 'ArrayAttr<IntegerAttr>'}}
  firrtl.module @WrongNonDomainPortInfoElementType(
    in %a: !firrtl.uint<1>
  ) attributes {domainInfo = [["hello"]]} {}
}

// -----

firrtl.circuit "DomainAssociationOOB" {
  firrtl.domain @ClockDomain
  // expected-error @below {{has domain association 1 for port 'a', but the module only has 1 ports}}
  firrtl.module @DomainAssociationOOB(
    in %a: !firrtl.uint<1>
  ) attributes {domainInfo = [[1 : i32]]} {}
}

// -----

firrtl.circuit "DomainAssociationOOB" {
  firrtl.domain @ClockDomain
  // expected-error @below {{has port 'a' which has a domain association with non-domain port 'a'}}
  firrtl.module @DomainAssociationOOB(
    in %a: !firrtl.uint<1>
  ) attributes {domainInfo = [[0 : i32]]} {}
}

// -----

// Output domain ports on modules can only be driven once.

firrtl.circuit "Top" {
  firrtl.domain @ClockDomain
  firrtl.module @Top(
    in  %i: !firrtl.domain<@ClockDomain()>,
    out %o: !firrtl.domain<@ClockDomain()>
  ) {
    // expected-error @below {{destination cannot be driven by multiple operations}}
    firrtl.domain.define %o, %i : !firrtl.domain<@ClockDomain()>
    // expected-note @below {{other driver is here}}
    firrtl.domain.define %o, %i : !firrtl.domain<@ClockDomain()>
  }
}

// -----

// Input domain ports on instances can only be driven once.

firrtl.circuit "Top" {
  firrtl.domain @ClockDomain
  firrtl.extmodule @Ext(in i: !firrtl.domain<@ClockDomain()>)
  firrtl.module @Top(in %i: !firrtl.domain<@ClockDomain()>) {
    %ext_i = firrtl.instance ext @Ext(in  i: !firrtl.domain<@ClockDomain()>)
    // expected-error @below {{destination cannot be driven by multiple operations}}
    firrtl.domain.define %ext_i, %i : !firrtl.domain<@ClockDomain()>
    // expected-note @below {{other driver is here}}
    firrtl.domain.define %ext_i, %i : !firrtl.domain<@ClockDomain()>
  }
}

// -----

// No-crossing of domain types.

firrtl.circuit "Top" {
  firrtl.domain @ClockDomain
  firrtl.domain @PowerDomain
  // expected-note @below {{prior use here}}
  firrtl.module @Top(in %i: !firrtl.domain<@ClockDomain()>, out %o : !firrtl.domain<@PowerDomain()>) {
    // expected-error @below {{use of value '%i' expects different type than prior uses}}
    firrtl.domain.define %o, %i : !firrtl.domain<@PowerDomain()>
  }
}

// -----

// Unable to determine domain type of source.

firrtl.circuit "Top" {
  firrtl.domain @ClockDomain
  firrtl.domain @PowerDomain
  firrtl.module @Top(out %o : !firrtl.domain<@PowerDomain()>) {
    // expected-note @below {{prior use here}}
    %i = "test"() : () -> !firrtl.domain<@ClockDomain()>
    // expected-error @below {{use of value}}
    firrtl.domain.define %o, %i : !firrtl.domain<@PowerDomain()>
  }
}

// -----

// The type of a domain field must be a PropertyType.
firrtl.circuit "NonPropertyTypeInDomainField" {
  // expected-error @below {{an array of domain fields}}
  firrtl.domain @Foo ["bar", !firrtl.uint<1>]
  firrtl.module @NonPropertyTypeInDomainField() {}
}

// -----

// The names of a domain's fields must be unique.
firrtl.circuit "DuplicateDomainFieldName" {
  // expected-error @below {{'firrtl.domain' op has duplicate field name "f"}}
  firrtl.domain @D [
    #firrtl.domain.field<"f", !firrtl.integer>,
    #firrtl.domain.field<"f", !firrtl.string>
  ]
  firrtl.module @DuplicateDomainFieldName() {}
}

// -----

firrtl.circuit "WrongInstanceDomainInfo" {
  firrtl.domain @ClockDomain
  // expected-note @below {{original module declared here}}
  firrtl.module @Foo(in %a: !firrtl.uint<1>) {}
  firrtl.module @WrongInstanceDomainInfo() {
    // expected-error @below {{'firrtl.instance' op has a wrong number of port domain info attributes; expected 1, got 0}}
    %a = firrtl.instance foo  {domainInfo = []} @Foo(in a: !firrtl.uint<1>)
  }
}

// -----

firrtl.circuit "WrongInstanceDomainInfo" {
  firrtl.domain @ClockDomain
  // expected-note @below {{original module declared here}}
  firrtl.module @Foo(
    in %A : !firrtl.domain<@ClockDomain()>,
    in %B : !firrtl.domain<@ClockDomain()>,
    in %a : !firrtl.uint<1> domains [%A]
  ) {}
  firrtl.module @WrongInstanceDomainInfo() {
  // expected-error @below {{op domain info for "a" must be '[0 : ui32]', but got '[1 : ui32]'}}
    %foo_A, %foo_B, %foo_a = firrtl.instance foo @Foo(
      in A : !firrtl.domain<@ClockDomain()>,
      in B : !firrtl.domain<@ClockDomain()>,
      in a : !firrtl.uint<1> domains [B]
    )
  }
}

// -----

firrtl.circuit "WrongInstanceChoiceDomainInfo" {
  firrtl.option @Platform {
    firrtl.option_case @FPGA
  }
  firrtl.domain @ClockDomain
  // expected-note @below {{original module declared here}}
  firrtl.module @Foo(
    in %A : !firrtl.domain<@ClockDomain()>,
    in %B : !firrtl.domain<@ClockDomain()>,
    in %a : !firrtl.uint<1> domains [%A]
  ) {}
  firrtl.module @WrongInstanceChoiceDomainInfo() {
    // expected-error @below {{op domain info for "a" must be '[0 : ui32]', but got '[1 : ui32]'}}
    %foo_A, %foo_B, %foo_a = firrtl.instance_choice foo @Foo alternatives @Platform { @FPGA -> @Foo } (
      in A : !firrtl.domain<@ClockDomain()>,
      in B : !firrtl.domain<@ClockDomain()>,
      in a : !firrtl.uint<1> domains [B]
    )
  }
}

// -----

firrtl.circuit "UndefinedDomainInAnonDomain" {
  firrtl.module @UndefinedDomainInAnonDomain() {
    // expected-error @below {{references undefined symbol '@Foo'}}
    %0 = firrtl.domain.anon : !firrtl.domain<@Foo()>
  }
}

// -----

firrtl.circuit "AnonDomainPointingAtNonDomain" {
  firrtl.extmodule @Foo()
  firrtl.module @AnonDomainPointingAtNonDomain() {
    // expected-error @below {{references symbol '@Foo' which is not a domain}}
    %0 = firrtl.domain.anon : !firrtl.domain<@Foo()>
  }
}

// -----

firrtl.circuit "UndefinedDomainInCreateDomain" {
  firrtl.module @UndefinedDomainInCreateDomain() {
    // expected-error @below {{references undefined symbol '@Foo'}}
    %my_domain = firrtl.domain.create : !firrtl.domain<@Foo()>
  }
}

// -----

firrtl.circuit "CreateDomainPointingAtNonDomain" {
  firrtl.extmodule @Foo()
  firrtl.module @CreateDomainPointingAtNonDomain() {
    // expected-error @below {{references symbol '@Foo' which is not a domain}}
    %my_domain = firrtl.domain.create : !firrtl.domain<@Foo()>
  }
}

// -----

firrtl.circuit "UnknownValueReferencesUnknownClass" {
  firrtl.module @UnknownValueReferencesUnknownClass() {
    // expected-error @below {{refers to non-existent class ("Missing")}}
    %0 = firrtl.unknown : !firrtl.class<@Missing()>
  }
}

// -----

firrtl.circuit "UnknownValueReferencesNonClass" {
  firrtl.extmodule @Foo()
  firrtl.module @UnknownValueReferencesNonClass() {
    // expected-error @below {{refers to a non-class type ("Foo")}}
    %0 = firrtl.unknown : !firrtl.class<@Foo()>
  }
}

// -----
firrtl.circuit "NonExistentMacroSymbol" {
  firrtl.option @Platform {
    firrtl.option_case @FPGA
  }

  firrtl.module @Foo() {}
  firrtl.module @Choice() {
    // expected-error @below {{'firrtl.instance_choice' op instance_macro @targets$Platform$Choice$inst does not exist}}
    firrtl.instance_choice inst {instance_macro = @targets$Platform$Choice$inst} @Foo alternatives @Platform {
      @FPGA -> @Foo
    } ()
  }
}

// -----
firrtl.circuit "OptionCaseUndefinedMacro" {
  firrtl.option @Platform {
    // expected-error @below {{'firrtl.option_case' op case_macro references an undefined symbol: @NonExistentMacro}}
    firrtl.option_case @FPGA {case_macro = @NonExistentMacro}
  }

  firrtl.module @OptionCaseUndefinedMacro() {}
}

// -----
firrtl.circuit "OptionCaseWrongSymbolType" {
  firrtl.module private @NotAMacro() {}

  firrtl.option @Platform {
    // expected-error @below {{'firrtl.option_case' op case_macro must reference a macro declaration}}
    firrtl.option_case @FPGA {case_macro = @NotAMacro}
  }

  firrtl.module @OptionCaseWrongSymbolType() {}
}

// -----

firrtl.circuit "DomainTypeMismatch" {
  firrtl.domain @A
  firrtl.domain @B [
    #firrtl.domain.field<"voltage", !firrtl.integer>
  ]

  // expected-error @below {{domain type has 0 fields but domain definition has 1 fields}}
  firrtl.module @DomainTypeMismatch(
    in %b: !firrtl.domain<@B()>
  ) {}
}

// -----

firrtl.circuit "DomainTypeWrongFields" {
  firrtl.domain @A [
    #firrtl.domain.field<"voltage", !firrtl.integer>
  ]

  // expected-error @below {{domain type field 'voltage' has type '!firrtl.string' but domain definition expects '!firrtl.integer'}}
  firrtl.module @DomainTypeWrongFields(
    in %a: !firrtl.domain<@A(voltage: !firrtl.string)>
  ) {}
}

// -----

firrtl.circuit "WireDomainTypeMismatch" {
  firrtl.domain @A [
    #firrtl.domain.field<"name", !firrtl.string>
  ]

  firrtl.module @WireDomainTypeMismatch() {
    // expected-error @below {{domain type has 0 fields but domain definition has 1 fields}}
    %w = firrtl.wire : !firrtl.domain<@A()>
  }
}

// -----

firrtl.circuit "DomainCreateTypeMismatch" {
  firrtl.domain @A [
    #firrtl.domain.field<"voltage", !firrtl.integer>
  ]

  firrtl.module @DomainCreateTypeMismatch() {
    // expected-error @below {{domain type has 0 fields but domain definition has 1 fields}}
    %d = firrtl.domain.create : !firrtl.domain<@A()>
  }
}

// -----

firrtl.circuit "DomainAnonTypeMismatch" {
  firrtl.domain @A [
    #firrtl.domain.field<"id", !firrtl.integer>
  ]

  firrtl.module @DomainAnonTypeMismatch() {
    // expected-error @below {{domain type has 0 fields but domain definition has 1 fields}}
    %d = firrtl.domain.anon : !firrtl.domain<@A()>
  }
}

// -----

// Test verification: wrong number of field values (too few).
firrtl.circuit "DomainCreateWrongFieldCountTooFew" {
  firrtl.domain @ClockDomain [#firrtl.domain.field<"name", !firrtl.string>, #firrtl.domain.field<"period", !firrtl.integer>]
  firrtl.module @DomainCreateWrongFieldCountTooFew() {
    %name = firrtl.string "MyClock"
    %my_domain = firrtl.domain.create(%name) : !firrtl.domain<@ClockDomain(name: !firrtl.string, period: !firrtl.integer)>
  // expected-error @+1 {{number of field values (1) does not match domain field count (2)}}
  }
}

// -----

// Test verification: wrong number of field values (too many).
firrtl.circuit "DomainCreateWrongFieldCountTooMany" {
  firrtl.domain @ClockDomain [#firrtl.domain.field<"name", !firrtl.string>]
  firrtl.module @DomainCreateWrongFieldCountTooMany() {
    %name = firrtl.string "MyClock"
    %period = firrtl.integer 42
    %my_domain = firrtl.domain.create(%name, %period) : !firrtl.domain<@ClockDomain(name: !firrtl.string)>
  // expected-error @+1 {{number of field values (2) does not match domain field count (1)}}
  }
}

// -----

// Test verification: wrong field type.
firrtl.circuit "DomainCreateWrongFieldType" {
  firrtl.domain @ClockDomain [#firrtl.domain.field<"name", !firrtl.string>, #firrtl.domain.field<"period", !firrtl.integer>]
  firrtl.module @DomainCreateWrongFieldType() {
    %name = firrtl.string "MyClock"
    // expected-note @+1 {{prior use here}}
    %period = firrtl.string "not an integer"
    %my_domain = firrtl.domain.create(%name, %period) : !firrtl.domain<@ClockDomain(name: !firrtl.string, period: !firrtl.integer)>
    // expected-error @-1 {{use of value '%period' expects different type than prior uses: '!firrtl.integer' vs '!firrtl.string'}}
  }
}

// -----

// Wire with duplicate domain associations (should fail verifier).
firrtl.circuit "WireDuplicateDomain" {
  firrtl.domain @ClockDomain
  firrtl.domain @PowerDomain
  firrtl.module @WireDuplicateDomain(
    // expected-note @below {{first domain operand here}}
    in %A: !firrtl.domain<@ClockDomain()>,
    // expected-note @below {{additional colliding domain operand here}}
    in %B: !firrtl.domain<@ClockDomain()>,
    // expected-note @below {{first domain operand here}}
    in %C: !firrtl.domain<@PowerDomain()>,
    // expected-note @below {{additional colliding domain operand here}}
    in %D: !firrtl.domain<@PowerDomain()>
  ) {
    // expected-error @below {{associated with multiple operands of 'ClockDomain' kind}}
    // expected-error @below {{associated with multiple operands of 'PowerDomain' kind}}
    %w = firrtl.wire domains[%A, %B, %C, %D] : !firrtl.uint<1> domains[!firrtl.domain<@ClockDomain()>, !firrtl.domain<@ClockDomain()>, !firrtl.domain<@PowerDomain()>, !firrtl.domain<@PowerDomain()>]
  }
}

// -----

firrtl.circuit "WireDomainTypeWithAssociation" {
  firrtl.domain @ClockDomain
  firrtl.module @WireDomainTypeWithAssociation(
    in %A: !firrtl.domain<@ClockDomain()>
  ) {
    // expected-error @below {{of domain type must not have domain associations}}
    %w = firrtl.wire domains[%A] : !firrtl.domain<@ClockDomain()> domains[!firrtl.domain<@ClockDomain()>]
  }
}

// -----

// property_assert with statically-false condition reports error.
firrtl.circuit "PropAssertFalseInClass" {
  firrtl.module @PropAssertFalseInClass() {}
  firrtl.class @C() {
    %false = firrtl.bool false
    %msg = firrtl.string "invariant violated"
    // expected-error @below {{property assertion is statically false}}
    firrtl.property_assert %false, %msg : !firrtl.bool
  }
}

// -----

// property_assert with statically-false condition in a module body reports error.
firrtl.circuit "PropAssertFalseInModule" {
  firrtl.module @PropAssertFalseInModule() {
    %false = firrtl.bool false
    %msg = firrtl.string "module invariant violated"
    // expected-error @below {{property assertion is statically false}}
    firrtl.property_assert %false, %msg : !firrtl.bool
  }
}

// -----

firrtl.circuit "IntegerAndWrongType" {
  firrtl.module @IntegerAndWrongType(
      in %lhs: !firrtl.integer, in %rhs: !firrtl.string) {
    // expected-error @+1 {{'firrtl.integer.and' op operand #1 must be integer type}}
    %0 = "firrtl.integer.and"(%lhs, %rhs) : (!firrtl.integer, !firrtl.string) -> !firrtl.integer
  }
}

// -----

firrtl.circuit "IntegerOrWrongType" {
  firrtl.module @IntegerOrWrongType(
      in %lhs: !firrtl.uint<8>, in %rhs: !firrtl.integer) {
    // expected-error @+1 {{'firrtl.integer.or' op operand #0 must be integer type}}
    %0 = "firrtl.integer.or"(%lhs, %rhs) : (!firrtl.uint<8>, !firrtl.integer) -> !firrtl.integer
  }
}

// -----

firrtl.circuit "IntegerNotWrongType" {
  firrtl.module @IntegerNotWrongType(in %input: !firrtl.string) {
    // expected-error @+1 {{'firrtl.integer.not' op operand #0 must be integer type}}
    %0 = "firrtl.integer.not"(%input) : (!firrtl.string) -> !firrtl.integer
  }
}

// -----

firrtl.circuit "IntegerAndWrongArity" {
  firrtl.module @IntegerAndWrongArity(in %input: !firrtl.integer) {
    // expected-error @+1 {{'firrtl.integer.and' op expected 2 operands, but found 1}}
    %0 = "firrtl.integer.and"(%input) : (!firrtl.integer) -> !firrtl.integer
  }
}

// -----

firrtl.circuit "IntegerNotWrongArity" {
  firrtl.module @IntegerNotWrongArity(
      in %lhs: !firrtl.integer, in %rhs: !firrtl.integer) {
    // expected-error @+1 {{'firrtl.integer.not' op requires a single operand}}
    %0 = "firrtl.integer.not"(%lhs, %rhs) : (!firrtl.integer, !firrtl.integer) -> !firrtl.integer
  }
}

// -----

firrtl.circuit "ObjectCreateMissingOperand" {
  firrtl.extclass @Class(in str: !firrtl.string)
  firrtl.module @ObjectCreateMissingOperand() {
    // expected-error @below {{missing operand for class input "str"}}
    %obj = firrtl.object.create() : () -> !firrtl.class<@Class(in str: !firrtl.string)>
  }
}

// -----

firrtl.circuit "RegistryCustomMismatch" {
  firrtl.module @RegistryCustomMismatch(in %items: !firrtl.registry<integer>,
                                         // expected-note @+1 {{prior use here}}
                                         in %value: !firrtl.string) {
    // expected-error @+1 {{use of value '%value' expects different type than prior uses: '!firrtl.integer' vs '!firrtl.string'}}
    firrtl.registry.insert %items, %value : !firrtl.registry<integer>
  }
}

// -----

firrtl.circuit "RegistryOutputPort" {
  firrtl.module @RegistryOutputPort(out %items: !firrtl.registry<integer>) {
    %one = firrtl.integer 1
    // expected-error @+1 {{registry has sink flow, expected source or duplex flow}}
    firrtl.registry.insert %items, %one : !firrtl.registry<integer>
  }
}

// -----

firrtl.circuit "ObjectCreateWrongType" {
  firrtl.extclass @Class(in str: !firrtl.string)
  firrtl.module @ObjectCreateWrongType(in %int: !firrtl.integer) {
    // expected-error @below {{class input "str" expects '!firrtl.string', but operand 0 has type '!firrtl.integer'}}
    %obj = firrtl.object.create(%int) : (!firrtl.integer) -> !firrtl.class<@Class(in str: !firrtl.string)>
  }
}

// -----

firrtl.circuit "ObjectCreateExtraOperand" {
  firrtl.extclass @Class(out result: !firrtl.string)
  firrtl.module @ObjectCreateExtraOperand(in %str: !firrtl.string) {
    // expected-error @below {{expected 0 input operands, but got 1}}
    %obj = firrtl.object.create(%str) : (!firrtl.string) -> !firrtl.class<@Class(out result: !firrtl.string)>
  }
}

// -----

firrtl.circuit "ObjectCreateUnknownClass" {
  firrtl.module @ObjectCreateUnknownClass() {
    // expected-error @below {{references unknown class @Missing}}
    %obj = firrtl.object.create() : () -> !firrtl.class<@Missing()>
  }
}

// -----

firrtl.circuit "ObjectCreateInputFlow" {
  firrtl.extclass @Class(in str: !firrtl.string)
  firrtl.module @ObjectCreateInputFlow(in %str: !firrtl.string) {
    // expected-note @below {{the destination was defined here}}
    %obj = firrtl.object.create(%str) : (!firrtl.string) -> !firrtl.class<@Class(in str: !firrtl.string)>
    %input = firrtl.object.subfield %obj[str] : !firrtl.class<@Class(in str: !firrtl.string)>
    // expected-error @below {{has no flow}}
    firrtl.propassign %input, %str : !firrtl.string
  }
}

// -----

firrtl.circuit "VerifAssertEmptyLabel" {
  firrtl.module @VerifAssertEmptyLabel(in %a : !firrtl.uint<1>) {
    // expected-error @below {{'firrtl.int.verif.assert' op attribute 'label' failed to satisfy constraint: string attribute whose value is non-empty}}
    firrtl.int.verif.assert %a {label = ""} : !firrtl.uint<1>
  }
}

// -----

firrtl.circuit "VerifAssumeEmptyLabel" {
  firrtl.module @VerifAssumeEmptyLabel(in %a : !firrtl.uint<1>) {
    // expected-error @below {{'firrtl.int.verif.assume' op attribute 'label' failed to satisfy constraint: string attribute whose value is non-empty}}
    firrtl.int.verif.assume %a {label = ""} : !firrtl.uint<1>
  }
}

// -----

firrtl.circuit "VerifCoverEmptyLabel" {
  firrtl.module @VerifCoverEmptyLabel(in %a : !firrtl.uint<1>) {
    // expected-error @below {{'firrtl.int.verif.cover' op attribute 'label' failed to satisfy constraint: string attribute whose value is non-empty}}
    firrtl.int.verif.cover %a {label = ""} : !firrtl.uint<1>
  }
}

// -----

firrtl.circuit "VerifRequireEmptyLabel" {
  firrtl.module @VerifRequireEmptyLabel(in %a : !firrtl.uint<1>) {
    // expected-error @below {{'firrtl.int.verif.require' op attribute 'label' failed to satisfy constraint: string attribute whose value is non-empty}}
    firrtl.int.verif.require %a {label = ""} : !firrtl.uint<1>
  }
}

// -----

firrtl.circuit "VerifEnsureEmptyLabel" {
  firrtl.module @VerifEnsureEmptyLabel(in %a : !firrtl.uint<1>) {
    // expected-error @below {{'firrtl.int.verif.ensure' op attribute 'label' failed to satisfy constraint: string attribute whose value is non-empty}}
    firrtl.int.verif.ensure %a {label = ""} : !firrtl.uint<1>
  }
}
