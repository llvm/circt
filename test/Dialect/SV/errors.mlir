// RUN: circt-opt %s -hw-verify-irn -split-input-file -verify-diagnostics

hw.module @test_instance_exist_error() {
  // expected-error @+1 {{Symbol not found: @noexist.}}
  %b = sv.interface.instance : !sv.interface<@noexist>
}

// -----

hw.module @foo () {  }
// expected-error @+1 {{Symbol @foo is not an InterfaceOp.}}
%b = sv.interface.instance : !sv.interface<@foo>

// -----

sv.interface @foo {
  sv.interface.signal @data : i32
}
%iface = sv.interface.instance : !sv.interface<@foo>
// expected-error @+1 {{Symbol @foo::@data is not an InterfaceModportOp.}}
%b = sv.modport.get %iface @data : !sv.interface<@foo> -> !sv.modport<@foo::@data>

// -----

hw.module @Aliasing(in %a : !sv.net<i42>, in %b : !sv.net<i42>,
                      in %c : !sv.net<i42>) {

  // ok
  sv.alias %a, %b     : !sv.net<i42>, !sv.net<i42>

  // expected-error @+1 {{'sv.alias' op alias must have at least two operands}}
  sv.alias %a : !sv.net<i42>
}

// -----
hw.module @Fwrite() {
  %fd = hw.constant 0x80000002 : i32
  // expected-error @+1 {{'sv.fwrite' op must not be in a non-procedural region}}
  sv.fwrite %fd, "error"
}

// -----
hw.module @Bpassign(in %arg0: i1) {
  %reg = sv.var : !sv.var<i1>
  // expected-error @+1 {{'sv.bpassign' op must not be in a non-procedural region}}
  sv.bpassign %reg, %arg0 : !sv.var<i1>, i1
}

// -----
hw.module @Passign(in %arg0: i1) {
  %reg = sv.var : !sv.var<i1>
  // expected-error @+1 {{'sv.passign' op must not be in a non-procedural region}}
  sv.passign %reg, %arg0 : !sv.var<i1>, i1
}

// -----
hw.module @ForcePassign(in %arg0: i1) {
  %reg = sv.var : !sv.var<i1>
  // expected-error @+1 {{'sv.force' op must not be in a non-procedural region}}
  sv.force %reg, %arg0 : !sv.var<i1>, i1
}

// -----
hw.module @ReleasePassign(in %arg0: i1) {
  %reg = sv.var : !sv.var<i1>
  // expected-error @+1 {{'sv.release' op must not be in a non-procedural region}}
  sv.release %reg : !sv.var<i1>
}

// -----
hw.module @IfOp(in %arg0: i1) {
  %fd = hw.constant 0x80000002 : i32
  // expected-error @+1 {{'sv.if' op must not be in a non-procedural region}}
  sv.if %arg0 {
    sv.fwrite %fd, "Foo"
  }
}

// -----
hw.module @FatalProcedural() {
  // expected-error @+1 {{'sv.fatal.procedural' op must not be in a non-procedural region}}
  sv.fatal.procedural 1
}

// -----
hw.module @Finish() {
  // expected-error @+1 {{'sv.finish' op must not be in a non-procedural region}}
  sv.finish 1
}

// -----
hw.module @ErrorProcedural() {
  // expected-error @+1 {{'sv.error.procedural' op must not be in a non-procedural region}}
  sv.error.procedural
}

// -----
hw.module @WarningProcedural() {
  // expected-error @+1 {{'sv.warning.procedural' op must not be in a non-procedural region}}
  sv.warning.procedural
}

// -----
hw.module @InfoProcedural() {
  // expected-error @+1 {{'sv.info.procedural' op must not be in a non-procedural region}}
  sv.info.procedural
}

// -----
hw.module @ErrorInProcedural() {
  sv.initial {
    // expected-error @+1 {{'sv.error' op must not be in a procedural region}}
    sv.error
  }
}

// -----
hw.module @WarningInProcedural() {
  sv.initial {
    // expected-error @+1 {{'sv.warning' op must not be in a procedural region}}
    sv.warning
  }
}

// -----
hw.module @InfoInProcedural() {
  sv.initial {
    // expected-error @+1 {{'sv.info' op must not be in a procedural region}}
    sv.info
  }
}

// -----
hw.module @CaseZ(in %arg8: i8) {
  %fd = hw.constant 0x80000002 : i32
  // expected-error @+1 {{'sv.case' op must not be in a non-procedural region}}
  sv.case %arg8 : i8
    case b0000001x: {
      sv.fwrite %fd, "x"
    }
    default: {
      sv.fwrite %fd, "z"
    }
}

// -----
hw.module @Initial() {
  sv.initial {
    // expected-error @+1 {{'sv.initial' op must not be in a procedural region}}
    sv.initial {}
  }
}

// -----
hw.module @IfDef() {
  sv.initial {
    // expected-error @+1 {{'sv.ifdef' op must not be in a procedural region}}
    sv.ifdef @SYNTHESIS {}
  }
}

// -----
hw.module @Always(in %arg0: i1) {
  sv.initial {
    // expected-error @+1 {{'sv.always' op must not be in a procedural region}}
    sv.always posedge %arg0 {}
  }
}

// -----
hw.module @AlwaysFF(in %arg0: i1) {
  sv.initial {
    // expected-error @+1 {{'sv.alwaysff' op must not be in a procedural region}}
    sv.alwaysff (posedge %arg0) {}
  }
}

// -----
hw.module @Wire() {
  sv.initial {
    // expected-error @+1 {{'sv.wire' op must not be in a procedural region}}
    %wire = sv.wire : !sv.net<i1>
  }
}

// -----
hw.module @Assert(in %arg0: i1) {
  // expected-error @+1 {{'sv.assert' op must not be in a non-procedural region}}
  sv.assert %arg0, immediate
}

// -----
hw.module @Assume(in %arg0: i1) {
  // expected-error @+1 {{'sv.assume' op must not be in a non-procedural region}}
  sv.assume %arg0, immediate
}

// -----
hw.module @Cover(in %arg0: i1) {
  // expected-error @+1 {{'sv.cover' op must not be in a non-procedural region}}
  sv.cover %arg0, immediate
}

// -----
// expected-error @+1 {{Referenced instance doesn't exist}}
sv.bind #hw.innerNameRef<@assume::@A>
hw.module @assume() {
  hw.output
}

// -----
// expected-error @+1 {{Referenced module doesn't exist}}
sv.bind #hw.innerNameRef<@NotAModule::@A>

// -----
hw.module.extern @ExternDestMod()
hw.module @InternSrcMod() {
  hw.instance "whatever" sym @A @ExternDestMod() -> ()
  hw.output
}
// expected-error @+1 {{Referenced instance isn't marked as doNotPrint}}
sv.bind #hw.innerNameRef<@InternSrcMod::@A>

// -----

hw.module @test() {
  // expected-error @+1 {{op invalid parameter value @test}}
  %param_x = sv.localparam {value = @test} : i42
}

// -----

hw.module @part_select1() {
  %selWire = sv.wire : !sv.net<i10>
  %c2 = hw.constant 2 : i3
  // expected-error @+1 {{slice width should not be greater than input width}}
  %xx1 = sv.indexed_part_select_inout %selWire[%c2:11] :  !sv.net<i10>, i3
}

// -----

hw.module @part_select1() {
  %selWire = sv.wire : !sv.net<i10>
  %c2 = hw.constant 2 : i3
  %r1 = sv.read_inout %selWire : !sv.net<i10>
  // expected-error @+1 {{slice width should not be greater than input width}}
  %c = sv.indexed_part_select %r1[%c2 : 20] : i10,i3
}

// -----

hw.module @ZeroWidthConstantX() {
  // expected-error @+1 {{unsupported type}}
  %0 = sv.constantX : !hw.struct<>
}

// -----

hw.module @ZeroWidthConstantZ() {
  // expected-error @+1 {{unsupported type}}
  %0 = sv.constantZ : !hw.struct<>
}

// -----

hw.module @CaseEnum() {
  %0 = hw.enum.constant A : !hw.enum<A, B, C>
  // expected-error @+1 {{custom op 'sv.case' case value 'D' is not a member of enum type '!hw.enum<A, B, C>'}}
  sv.case %0 : !hw.enum<A, B, C>
    case D: {
      sv.fwrite %fd, "x"
    }
}

// -----

hw.module @NoMessage(in %clock: i1, in %value : i4) {
  sv.always posedge %clock {
    // expected-error @below {{failed to verify that has message if has substitutions}}
   "sv.assert"(%clock, %value) { defer = 0 : i32 } : (i1, i4) -> ()
  }
}

// -----

sv.func private @function() {
  %0 = hw.constant true
  // expected-error @below {{'sv.return' op must have same number of operands as region results}}
  sv.return %0 : i1
}

// -----

sv.func private @function(out out: i2) {
  %0 = hw.constant true
  // expected-error @below {{'sv.return' op output types must match function. In operand 0, expected 'i2', but got 'i1'}}
  sv.return %0 : i1
}

// -----

hw.module private @module(out out: i2) {
  %0 = hw.constant true
  // expected-error @below {{'sv.return' op expects parent op 'sv.func'}}
  sv.return %0 : i1
}

// -----

// expected-note @below {{doesn't satisfy the constraint}}
sv.func private @func(out out: i1)
hw.module private @call(){
  // expected-error @below {{function called in a non-procedural region must return a single result}}
  %0 = sv.func.call @func() : () -> (i1)
}

// -----

sv.func private @func() {
  sv.return
}

// expected-error @below {{imported function must be a declaration but 'func' is defined}}
sv.func.dpi.import @func

// -----

hw.module @RandomModule() {
  hw.output
}

// expected-error @below {{references RandomModule, which is not an emit.file}}
sv.verbatim.source @TestVerbatimModule.v attributes {
  content = "module TestVerbatimModule();\nendmodule",
  output_file = #hw.output_file<"TestVerbatimModule.v">,
  additional_files = [@RandomModule],
  verilogName = "TestVerbatimModule"
}

// -----

hw.module @RandomModule() {
  hw.output
}

// expected-error @below {{references RandomModule, which is not an sv.verbatim.source}}
sv.verbatim.module @TestVerbatimModule() attributes {
  source = @RandomModule
}

// -----

hw.module @InvalidVerbatimSymbol() {
  // expected-error @+1 {{references nonexistent symbol 'Foo'}}
  sv.verbatim "// Comment {{0}}" {symbols=[@Foo]}
  hw.output
}

// -----

hw.module @InvalidVerbatimExprSE(out out: i32) {
  // expected-error @+1 {{references nonexistent symbol 'Foo'}}
  %0 = sv.verbatim.expr.se "MACRO" : () -> i32 {symbols=[@Foo]}
  hw.output %0 : i32
}

// -----

hw.module @InvalidVerbatimExpr(out out: i32) {
  // expected-error @+1 {{references nonexistent symbol 'Foo'}}
  %0 = sv.verbatim.expr "MACRO" : () -> i32 {symbols=[@Foo]}
  hw.output %0 : i32
}

// -----

sv.macro.decl @MACRO
// expected-error @below {{inner symbol reference #hw.innerNameRef<@MacroDefInnerRef::@nonexistent> could not be found}}
sv.macro.def @MACRO "{{0}}" ([#hw.innerNameRef<@MacroDefInnerRef::@nonexistent>])
hw.module @MacroDefInnerRef() {
  hw.output
}

// -----

sv.macro.decl @MACRO
// expected-error @below {{'sv.macro.def' op references nonexistent symbol 'Nonexistent'}}
sv.macro.def @MACRO "{{0}}" ([@Nonexistent])

// -----

hw.module @ConcatStrNoOperands(out o: i1) {
  // expected-error @+1 {{sv.concat_str requires at least one operand}}
  %cat = sv.concat_str () : !sv.string
  %0 = sv.system "test$plusargs"(%cat) : (!sv.string) -> i1
  hw.output %0 : i1
}

// -----

hw.module @AssertEmptyLabel(in %a : i1) {
  sv.initial {
    // expected-error @below {{'sv.assert' op attribute 'label' failed to satisfy constraint: string attribute whose value is non-empty}}
    sv.assert %a, immediate label ""
  }
}

// -----

hw.module @AssumeEmptyLabel(in %a : i1) {
  sv.initial {
    // expected-error @below {{'sv.assume' op attribute 'label' failed to satisfy constraint: string attribute whose value is non-empty}}
    sv.assume %a, immediate label ""
  }
}

// -----

hw.module @CoverEmptyLabel(in %a : i1) {
  sv.initial {
    // expected-error @below {{'sv.cover' op attribute 'label' failed to satisfy constraint: string attribute whose value is non-empty}}
    sv.cover %a, immediate label ""
  }
}

// -----

hw.module @AssertConcurrentEmptyLabel(in %a : i1, in %clk : i1) {
  // expected-error @below {{'sv.assert.concurrent' op attribute 'label' failed to satisfy constraint: string attribute whose value is non-empty}}
  sv.assert.concurrent posedge %clk, %a label ""
}

// -----

hw.module @AssumeConcurrentEmptyLabel(in %a : i1, in %clk : i1) {
  // expected-error @below {{'sv.assume.concurrent' op attribute 'label' failed to satisfy constraint: string attribute whose value is non-empty}}
  sv.assume.concurrent posedge %clk, %a label ""
}

// -----

hw.module @CoverConcurrentEmptyLabel(in %a : i1, in %clk : i1) {
  // expected-error @below {{'sv.cover.concurrent' op attribute 'label' failed to satisfy constraint: string attribute whose value is non-empty}}
  sv.cover.concurrent posedge %clk, %a label ""
}

// -----

hw.module @AssertPropertyEmptyLabel(in %a : i1) {
  // expected-error @below {{'sv.assert_property' op attribute 'label' failed to satisfy constraint: string attribute whose value is non-empty}}
  sv.assert_property %a label "" : i1
}

// -----

hw.module @AssumePropertyEmptyLabel(in %a : i1) {
  // expected-error @below {{'sv.assume_property' op attribute 'label' failed to satisfy constraint: string attribute whose value is non-empty}}
  sv.assume_property %a label "" : i1
}

// -----

hw.module @CoverPropertyEmptyLabel(in %a : i1) {
  // expected-error @below {{'sv.cover_property' op attribute 'label' failed to satisfy constraint: string attribute whose value is non-empty}}
  sv.cover_property %a label "" : i1
}

// -----

// An empty message (as opposed to an empty label) is still allowed.
hw.module @AssertEmptyMessage(in %a : i1) {
  sv.initial {
    sv.assert %a, immediate message ""
  }
}
