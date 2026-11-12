// RUN: circt-opt %s -test-apply-lowering-options='options=explicitBitcast,maximumNumberOfTermsPerExpression=10,emitBindComments' -export-verilog -verify-diagnostics | FileCheck %s

sv.macro.decl @SYNTHESIS
sv.macro.decl @VERILATOR

// CHECK-NOT: module ReservedName1(
// CHECK-NOT:   input reservedName2{{$}}
// CHECK-NOT:   var logic reservedName3;
sv.reserve_names ["ReservedName1", "reservedName2", "reservedName3"]
hw.module @ReservedName1 (in %reservedName2 : i1) {
  %reservedName3 = sv.var : !sv.var<i1>
}

// CHECK-LABEL: module M1
// CHECK-NEXT:    #(parameter [41:0] param1) (
hw.module @M1<param1: i42>(in %clock : i1, in %cond : i1, in %val : i8) {
  %wire42 = sv.var : !sv.var<i42>
  %forceWire = sv.wire sym @wire1 : !sv.net<i1>
  %partSelectReg = sv.var : !sv.var<i42>

  %fd = hw.constant 0x80000002 : i32

  %c11_i42 = hw.constant 11: i42
  // CHECK: localparam [41:0]{{ *}} param_x = 42'd11;
  %param_x = sv.localparam { value = 11 : i42 } : i42

  // CHECK: localparam [41:0]{{ *}} param_y = param1;
  %param_y = sv.localparam { value = #hw.param.decl.ref<"param1"> : i42 } : i42

  // CHECK:        logic{{ *}} [7:0]{{ *}} logic_op;
  // CHECK-NEXT: struct packed {logic b; } logic_op_struct;
  // CHECK-NEXT: assign logic_op = val;
  %logic_op = sv.var : !sv.var<i8>
  %logic_op_struct = sv.var : !sv.var<!hw.struct<b: i1>>
  sv.var_assign %logic_op, %val : i8

  // CHECK:           (* sv attr *)
  // CHECK-NEXT:      always @(posedge clock) begin
  sv.always posedge %clock {
    // CHECK: automatic logic [7:0]                     logic_op_procedural = val;
    // CHECK-NEXT: automatic       struct packed {logic b; } logic_op_struct_procedural

    // CHECK: force forceWire = cond;
    sv.force %forceWire, %cond : !sv.net<i1>, i1
    %logic_op_procedural = sv.var : !sv.var<i8>
    %logic_op_struct_procedural = sv.var : !sv.var<!hw.struct<b: i1>>

    sv.bpassign %logic_op_procedural, %val : !sv.var<i8>, i8
  // CHECK-NEXT:   `ifndef SYNTHESIS
    sv.ifdef.procedural @SYNTHESIS {
    } else {
  // CHECK-NEXT:     if ((`PRINTF_COND_) & 1'bx & 1'bz & 1'bz & cond & forceWire)
      %tmp = sv.macro.ref.expr @PRINTF_COND_() : () -> i1
      %verb_tmp = sv.verbatim.expr "{{0}}" : () -> i1 {symbols = [#hw.innerNameRef<@M1::@wire1>] }
      %tmp1 = sv.constantX : i1
      %tmp2 = sv.constantZ : i1
      %tmp3 = comb.and %tmp, %tmp1, %tmp2, %tmp2, %cond, %verb_tmp : i1
      sv.if %tmp3 {
  // CHECK-NEXT:       $fwrite(32'h80000002, "Hi\n");
        sv.fwrite %fd, "Hi\n"
      }

  // CHECK-NEXT: release forceWire;
    sv.release %forceWire : !sv.net<i1>
  // CHECK-NEXT:   `endif
  // CHECK-NEXT: end // always @(posedge)
    }
  } {sv.attributes = [#sv.attribute<"sv attr">]}

  // CHECK-NEXT: always @(negedge clock) begin
  // CHECK-NEXT: end // always @(negedge)
  sv.always negedge %clock {
  }

  // CHECK-NEXT: always @(edge clock) begin
  // CHECK-NEXT: end // always @(edge)
  sv.always edge %clock {
  }

  // CHECK-NEXT: always @* begin
  // CHECK-NEXT: end // always
  sv.always {
  }

  // CHECK-NEXT: always @(posedge clock or negedge cond) begin
  // CHECK-NEXT: end // always @(posedge, negedge)
  sv.always posedge %clock, negedge %cond {
  }

  // CHECK-NEXT: always_ff @(posedge clock)
  // CHECK-NEXT:   $fwrite(32'h80000002, "Yo\n");
  sv.alwaysff(posedge %clock) {
    sv.fwrite %fd, "Yo\n"
  }

  // CHECK-NEXT: always_ff @(posedge clock) begin
  // CHECK-NEXT:   if (cond)
  // CHECK-NEXT:     $fwrite(32'h80000002, "Sync Reset Block\n")
  // CHECK-NEXT:   else
  // CHECK-NEXT:     $fwrite(32'h80000002, "Sync Main Block\n");
  // CHECK-NEXT: end // always_ff @(posedge)
  sv.alwaysff(posedge %clock) {
    sv.fwrite %fd, "Sync Main Block\n"
  } ( syncreset : posedge %cond) {
    sv.fwrite %fd, "Sync Reset Block\n"
  }

  // CHECK-NEXT: always_ff @(posedge clock or negedge cond) begin
  // CHECK-NEXT:   if (!cond)
  // CHECK-NEXT:     $fwrite(32'h80000002, "Async Reset Block\n");
  // CHECK-NEXT:   else
  // CHECK-NEXT:     $fwrite(32'h80000002, "Async Main Block\n");
  // CHECK-NEXT: end // always_ff @(posedge or negedge)
  sv.alwaysff(posedge %clock) {
    sv.fwrite %fd, "Async Main Block\n"
  } ( asyncreset : negedge %cond) {
    sv.fwrite %fd, "Async Reset Block\n"
  }
  // CHECK-NEXT:  (* sv attr *)
  // CHECK-NEXT:  initial begin
  sv.initial {
    // CHECK-NEXT:   if (cond)
    sv.if %cond {
      %c42 = hw.constant 42 : i42
      // CHECK-NEXT: wire42 = 42'h2A;
      sv.bpassign %wire42, %c42 : !sv.var<i42>, i42
      %c40 = hw.constant 42 : i40

      %c2_i3 = hw.constant 2 : i3
      // CHECK-NEXT: partSelectReg[3'h2 +: 40] = 40'h2A;
      %a = sv.indexed_part_select_inout %partSelectReg[%c2_i3 : 40] : !sv.var<i42>, i3
      sv.bpassign %a, %c40 : !sv.var<i40>, i40
      // CHECK-NEXT: partSelectReg[3'h2 -: 40] = 40'h2A;
      %b = sv.indexed_part_select_inout %partSelectReg[%c2_i3 decrement: 40] : !sv.var<i42>, i3
      sv.bpassign %b, %c40 : !sv.var<i40>, i40
    } else {
      // CHECK: wire42 = param_y;
      sv.bpassign %wire42, %param_y : !sv.var<i42>, i42
    }

    // CHECK-NEXT:   if (cond)
    // CHECK-NOT: begin
    sv.if %cond {
      %c42 = hw.constant 42 : i8
      %add = comb.add %val, %c42 : i8
      %sub_inner = comb.sub %val, %c42 : i8
      %sub = comb.sub %sub_inner, %c42 : i8

      // CHECK-NEXT: $fwrite(32'h80000002, "Inlined! %x %x\n", 8'(val + 8'h2A),
      // CHECK-NEXT:         8'(8'(val - 8'h2A) - 8'h2A));
      sv.fwrite %fd, "Inlined! %x %x\n"(%add, %sub) : i8, i8
    }

    // begin/end required here to avoid else-confusion.

    // CHECK-NEXT:   if (cond) begin
    sv.if %cond {
      // CHECK-NEXT: if (clock)
      sv.if %clock {
        // CHECK-NEXT: $fwrite(32'h80000002, "Inside Block\n");
        sv.fwrite %fd, "Inside Block\n"
      }
      // CHECK-NEXT: end
    } else { // CHECK-NEXT: else
      // CHECK-NOT: begin
      // CHECK-NEXT: $fwrite(32'h80000002, "Else Block\n");
      sv.fwrite %fd, "Else Block\n"
    }

    // CHECK-NEXT:   if (cond) begin
    sv.if %cond {
      // CHECK-NEXT:     $fwrite(32'h80000002, "Hi\n");
      sv.fwrite %fd, "Hi\n"

      // CHECK-NEXT:     $fwrite(32'h80000002, "Bye %x\n", 8'(val + val));
      %tmp = comb.add %val, %val : i8
      sv.fwrite %fd, "Bye %x\n"(%tmp) : i8

      // CHECK-NEXT:     assert(cond);
      sv.assert %cond, immediate
      // CHECK-NEXT:     assert #0 (cond);
      sv.assert %cond, observed
      // CHECK-NEXT:     assert final (cond);
      sv.assert %cond, final
      // CHECK-NEXT:     assert_0: assert(cond);
      sv.assert %cond, immediate label "assert_0"
      // CHECK-NEXT:     assert(cond) else $error("expected %d", val);
      sv.assert %cond, immediate message "expected %d"(%val) : i8

      // CHECK-NEXT:     assume(cond);
      sv.assume %cond, immediate
      // CHECK-NEXT:     assume #0 (cond);
      sv.assume %cond, observed
      // CHECK-NEXT:     assume final (cond);
      sv.assume %cond, final
      // CHECK-NEXT:     assume_0: assume(cond);
      sv.assume %cond, immediate label "assume_0"
      // CHECK-NEXT:     assume(cond) else $error("expected %d", val);
      sv.assume %cond, immediate message "expected %d"(%val) : i8

      // CHECK-NEXT:     cover(cond);
      sv.cover %cond, immediate
      // CHECK-NEXT:     cover #0 (cond);
      sv.cover %cond, observed
      // CHECK-NEXT:     cover final (cond);
      sv.cover %cond, final
      // CHECK-NEXT:     cover_0: cover(cond);
      sv.cover %cond, immediate label "cover_0"

      // Simulator Control Tasks
      // CHECK-NEXT: $stop;
      // CHECK-NEXT: $stop(0);
      sv.stop 1
      sv.stop 0
      // CHECK-NEXT: $finish;
      // CHECK-NEXT: $finish(0);
      sv.finish 1
      sv.finish 0
      // CHECK-NEXT: $exit;
      sv.exit

      // Severity Message Tasks
      // CHECK-NEXT: $fatal;
      // CHECK-NEXT: $fatal(1, "foo");
      // CHECK-NEXT: $fatal(1, "foo", val);
      // CHECK-NEXT: $fatal(0);
      // CHECK-NEXT: $fatal(0, "foo");
      // CHECK-NEXT: $fatal(0, "foo", val);
      sv.fatal.procedural 1
      sv.fatal.procedural 1, "foo"
      sv.fatal.procedural 1, "foo"(%val) : i8
      sv.fatal.procedural 0
      sv.fatal.procedural 0, "foo"
      sv.fatal.procedural 0, "foo"(%val) : i8
      // CHECK-NEXT: $error;
      // CHECK-NEXT: $error("foo");
      // CHECK-NEXT: $error("foo", val);
      sv.error.procedural
      sv.error.procedural "foo"
      sv.error.procedural "foo"(%val) : i8
      // CHECK-NEXT: $warning;
      // CHECK-NEXT: $warning("foo");
      // CHECK-NEXT: $warning("foo", val);
      sv.warning.procedural
      sv.warning.procedural "foo"
      sv.warning.procedural "foo"(%val) : i8
      // CHECK-NEXT: $info;
      // CHECK-NEXT: $info("foo");
      // CHECK-NEXT: $info("foo", val);
      sv.info.procedural
      sv.info.procedural "foo"
      sv.info.procedural "foo"(%val) : i8

      // CHECK-NEXT: Emit some stuff in verilog
      // CHECK-NEXT: Great power and responsibility!
      sv.verbatim "// Emit some stuff in verilog\n// Great power and responsibility!"

      %c42 = hw.constant 42 : i8
      %add = comb.add %val, %c42 : i8
      %c42_2 = hw.constant 42 : i8
      %xor = comb.xor %val, %c42_2 : i8
      sv.verbatim "`define MACRO(a, b) a + b"
      // CHECK-NEXT: `define MACRO
      %text = sv.verbatim.expr "`MACRO({{0}}, {{1}})" (%add, %xor): (i8,i8) -> i8

      // CHECK-NEXT: $fwrite(32'h80000002, "M: %x\n", `MACRO(8'(val + 8'h2A), val ^ 8'h2A));
      sv.fwrite %fd, "M: %x\n"(%text) : i8

      // CHECK-NEXT: `INIT_RANDOM
      sv.macro.ref @INIT_RANDOM
      // CHECK-NEXT: `INIT_RANDOM(val)
      sv.macro.ref @INIT_RANDOM (%val) : i8
      // CHECK-NEXT: `INIT_RANDOM(val, val, val)
      sv.macro.ref @INIT_RANDOM (%val, %val, %val) : i8, i8, i8

      // CHECK-NEXT: $fflush();
      sv.fflush
      // CHECK-NEXT: $fflush(32'h80000002);
      sv.fflush fd %fd
      // CHECK-NEXT: $fclose(32'h80000002);
      sv.fclose %fd
    }// CHECK-NEXT:   {{end$}}
  } {sv.attributes = [#sv.attribute<"sv attr">]}
  // CHECK-NEXT:  end // initial

  // Elaboration-time Severity Message Tasks
  // CHECK-NEXT: $error;
  // CHECK-NEXT: $error("elaboration error");
  // CHECK-NEXT: $error("elaboration error", val);
  sv.error
  sv.error "elaboration error"
  sv.error "elaboration error"(%val) : i8
  // CHECK-NEXT: $warning;
  // CHECK-NEXT: $warning("elaboration warning");
  // CHECK-NEXT: $warning("elaboration warning", val);
  sv.warning
  sv.warning "elaboration warning"
  sv.warning "elaboration warning"(%val) : i8
  // CHECK-NEXT: $info;
  // CHECK-NEXT: $info("elaboration info");
  // CHECK-NEXT: $info("elaboration info", val);
  sv.info
  sv.info "elaboration info"
  sv.info "elaboration info"(%val) : i8

  // CHECK-NEXT: assert property (@(posedge clock) cond);
  sv.assert.concurrent posedge %clock, %cond
  // CHECK-NEXT: assert_1: assert property (@(posedge clock) cond);
  sv.assert.concurrent posedge %clock, %cond label "assert_1"
  // CHECK-NEXT: assert property (@(posedge clock) cond) else $error("expected %d", val);
  sv.assert.concurrent posedge %clock, %cond message "expected %d"(%val) : i8

  // CHECK-NEXT: assume property (@(posedge clock) cond);
  sv.assume.concurrent posedge %clock, %cond
  // CHECK-NEXT: assume_1: assume property (@(posedge clock) cond);
  sv.assume.concurrent posedge %clock, %cond label "assume_1"
  // CHECK-NEXT: assume property (@(posedge clock) cond) else $error("expected %d", $sampled(val));
  %sampledVal = "sv.system.sampled"(%val) : (i8) -> i8
  sv.assume.concurrent posedge %clock, %cond message "expected %d"(%sampledVal) : i8

  // CHECK-NEXT: cover property (@(posedge clock) cond);
  sv.cover.concurrent posedge %clock, %cond
  // CHECK-NEXT: cover_1: cover property (@(posedge clock) cond);
  sv.cover.concurrent posedge %clock, %cond label "cover_1"

  // CHECK-NEXT: initial
  // CHECK-NOT: begin
  sv.initial {
    // CHECK-NEXT: $fatal
    sv.fatal.procedural 1
  }

  // CHECK-NEXT: initial begin
  sv.initial {
    sv.verbatim "`define THING 1"
    // CHECK-NEXT: automatic logic _GEN;
    // CHECK:     `define THING
    %thing = sv.verbatim.expr "`THING" : () -> i42
    // CHECK-NEXT: wire42 = `THING;
    sv.bpassign %wire42, %thing : !sv.var<i42>, i42

    sv.ifdef.procedural @FOO {
      // CHECK-NEXT: `ifdef FOO
      %c1 = sv.verbatim.expr "\"THING\"" : () -> i1
      sv.fwrite %fd, "%d" (%c1) : i1
      // CHECK-NEXT: fwrite(32'h80000002, "%d", "THING");
      sv.fwrite %fd, "%d" (%c1) : i1
      // CHECK-NEXT: fwrite(32'h80000002, "%d", "THING");
      %c2 = sv.verbatim.expr "\"VERY_LONG_LINE_VERY_LONG_LINE_VERY_LONG_LINE_VERY_LONG_LINE_VERY_LONG_LINE_VERY_LONG_LINE_VERY_LONG_LINE_VERY_LONG_LINE_VERY_LONG_LINE_VERY_LONG_LINE\"" : () -> i1
      // CHECK-NEXT: _GEN =
      // CHECK-NEXT:   "VERY_LONG_LINE_VERY_LONG_LINE_VERY_LONG_LINE_VERY_LONG_LINE_VERY_LONG_LINE_VERY_LONG_LINE_VERY_LONG_LINE_VERY_LONG_LINE_VERY_LONG_LINE_VERY_LONG_LINE";
      // CHECK-NEXT: fwrite(32'h80000002, "%d", _GEN);
      sv.fwrite %fd, "%d" (%c2) : i1
      // CHECK-NEXT: `endif
    }

    // CHECK-NEXT: wire42 = `THING;
    sv.bpassign %wire42, %thing : !sv.var<i42>, i42

    // CHECK-NEXT: casez (val)
    sv.case casez %val : i8
    // CHECK-NEXT: 8'b0000001z: begin
    case b0000001z: {
      // CHECK-NEXT: $fwrite(32'h80000002, "a");
      sv.fwrite %fd, "a"
      // CHECK-NEXT: $fwrite(32'h80000002, "b");
      sv.fwrite %fd, "b"
    } // CHECK-NEXT: end
    // CHECK-NEXT: 8'b000000z1:
    // CHECK-NOT: begin
    case b000000z1: {
      // CHECK-NEXT:  $fwrite(32'h80000002, "y");
      sv.fwrite %fd, "y"
    }  // implicit yield is ok.
    // CHECK-NEXT: 8'b00000x11:
    // CHECK-NOT: begin
    case b00000x11: {
      // CHECK-NEXT:  $fwrite(32'h80000002, "z");
      sv.fwrite %fd, "z"
    }  // implicit yield is ok.
    // CHECK-NEXT: default:
    // CHECK-NOT: begin
    default: {
      // CHECK-NEXT:  $fwrite(32'h80000002, "z");
      sv.fwrite %fd, "z"
    } // CHECK-NEXT: endcase

    // CHECK-NEXT: casex (val)
    sv.case casex %val : i8
    // CHECK-NEXT: 8'b0000001z: begin
    case b0000001z: {
      // CHECK-NEXT: $fwrite(32'h80000002, "a");
      sv.fwrite %fd, "a"
      // CHECK-NEXT: $fwrite(32'h80000002, "b");
      sv.fwrite %fd, "b"
    } // CHECK-NEXT: end
    // CHECK-NEXT: 8'b000000z1:
    // CHECK-NOT: begin
    case b000000z1: {
      // CHECK-NEXT:  $fwrite(32'h80000002, "y");
      sv.fwrite %fd, "y"
    }  // implicit yield is ok.
    // CHECK-NEXT: 8'b00000x11:
    // CHECK-NOT: begin
    case b00000x11: {
      // CHECK-NEXT:  $fwrite(32'h80000002, "z");
      sv.fwrite %fd, "z"
    }  // implicit yield is ok.
    // CHECK-NEXT: default:
    // CHECK-NOT: begin
    default: {
      // CHECK-NEXT:  $fwrite(32'h80000002, "z");
      sv.fwrite %fd, "z"
    } // CHECK-NEXT: endcase

    // CHECK-NEXT: case (val)
    sv.case case %val : i8
    // CHECK-NEXT: 8'b0000001z: begin
    case b0000001z: {
      // CHECK-NEXT: $fwrite(32'h80000002, "a");
      sv.fwrite %fd, "a"
      // CHECK-NEXT: $fwrite(32'h80000002, "b");
      sv.fwrite %fd, "b"
    } // CHECK-NEXT: end
    // CHECK-NEXT: 8'b000000z1:
    // CHECK-NOT: begin
    case b000000z1: {
      // CHECK-NEXT:  $fwrite(32'h80000002, "y");
      sv.fwrite %fd, "y"
    }  // implicit yield is ok.
    // CHECK-NEXT: 8'b00000x11:
    // CHECK-NOT: begin
    case b00000x11: {
      // CHECK-NEXT:  $fwrite(32'h80000002, "z");
      sv.fwrite %fd, "z"
    }  // implicit yield is ok.
    // CHECK-NEXT: default:
    // CHECK-NOT: begin
    default: {
      // CHECK-NEXT:  $fwrite(32'h80000002, "z");
      sv.fwrite %fd, "z"
    } // CHECK-NEXT: endcase



   // CHECK-NEXT: casez (cond)
   sv.case casez %cond : i1
   // CHECK-NEXT: 1'b0:
     case b0: {
       // CHECK-NEXT: $fwrite(32'h80000002, "zero");
       sv.fwrite %fd, "zero"
     }
     // CHECK-NEXT: 1'b1:
     case b1: {
       // CHECK-NEXT: $fwrite(32'h80000002, "one");
       sv.fwrite %fd, "one"
     } // CHECK-NEXT: endcase

    // CHECK-NEXT: priority case (cond)
    sv.case priority %cond : i1
    // CHECK-NEXT: default:
    default: {
      // CHECK-NEXT: $fwrite(32'h80000002, "zero");
      sv.fwrite %fd, "zero"
    } // CHECK-NEXT: endcase

    // CHECK-NEXT: unique casez (cond)
    sv.case casez unique %cond : i1
    // CHECK-NEXT: default:
    default: {
      // CHECK-NEXT: $fwrite(32'h80000002, "zero");
      sv.fwrite %fd, "zero"
    } // CHECK-NEXT: endcase
  }// CHECK-NEXT:   {{end // initial$}}

  sv.ifdef @VERILATOR  {           // CHECK-NEXT: `ifdef VERILATOR
    sv.verbatim "`define Thing2"   // CHECK-NEXT:   `define Thing2
  } else  {                        // CHECK-NEXT: `else
    sv.verbatim "`define Thing1"   // CHECK-NEXT:   `define Thing1
  }                                // CHECK-NEXT: `endif

  %add = comb.add %val, %val : i8

  // CHECK-NEXT: `define STUFF "wire42 (8'(val + val))"
  sv.verbatim "`define STUFF \"{{0}} ({{1}})\"" (%wire42, %add) : !sv.var<i42>, i8

  // CHECK-NEXT: `ifdef FOO
  sv.ifdef @FOO {
    %c1 = sv.verbatim.expr "\"THING\"" : () -> i1

    // CHECK-NEXT: initial begin
    sv.initial {
      // CHECK-NEXT: fwrite(32'h80000002, "%d", "THING");
      sv.fwrite %fd, "%d" (%c1) : i1
      // CHECK-NEXT: fwrite(32'h80000002, "%d", "THING");
      sv.fwrite %fd, "%d" (%c1) : i1

    // CHECK-NEXT: end // initial
    }

  // CHECK-NEXT: `endif
  }
}

// CHECK-LABEL: module Aliasing(
// CHECK-NEXT:    inout [41:0] a, //
// CHECK-NEXT:                 b, //
// CHECK-NEXT:                 c //
// CHECK-NEXT:  );
hw.module @Aliasing(in %a : !sv.net<i42>, in %b : !sv.net<i42>, in %c : !sv.net<i42>) {

  // CHECK: alias a = b;
  sv.alias %a, %b     : !sv.net<i42>, !sv.net<i42>
  // CHECK: alias a = b = c;
  sv.alias %a, %b, %c : !sv.net<i42>, !sv.net<i42>, !sv.net<i42>
}

hw.module @reg_0(in %in4: i4, in %in8: i8, in %in8_2: i8, out a: i8, out b: i8) {
  // CHECK-LABEL: module reg_0(
  // CHECK-NEXT:   input  [3:0] in4, //
  // CHECK-NEXT:   input  [7:0] in8, //
  // CHECK-NEXT:                in8_2, //
  // CHECK-NEXT:   output [7:0] a, //
  // CHECK-NEXT:                b //
  // CHECK-NEXT:  );

  // CHECK-EMPTY:
  // CHECK-NEXT: (* dont_merge *)
  // CHECK-NEXT: var logic [7:0]       myReg;
  %myReg = sv.var {sv.attributes = [#sv.attribute<"dont_merge">]} : !sv.var<i8>

  // CHECK-NEXT: (* dont_merge, dont_retime = true *)
  // CHECK-NEXT: /* comment_merge, comment_retime = true */
  // CHECK-NEXT: (* another_attr *)
  // CHECK-NEXT: var logic [41:0][7:0] myRegArray1;
  %myRegArray1 = sv.var {sv.attributes = [
    #sv.attribute<"dont_merge">,
    #sv.attribute<"dont_retime" = "true">,
    #sv.attribute<"comment_merge", emitAsComment>,
    #sv.attribute<"comment_retime" = "true", emitAsComment>,
    #sv.attribute<"another_attr">
  ]} : !sv.var<!hw.array<42 x i8>>

  // CHECK:      /* assign_attr */
  // CHECK-NEXT: assign myReg = in8;
  sv.var_assign %myReg, %in8 {sv.attributes = [#sv.attribute<"assign_attr", emitAsComment>]} : i8

  %subscript1 = sv.array_index_inout %myRegArray1[%in4] : !sv.var<!hw.array<42 x i8>>, i4
  sv.var_assign %subscript1, %in8 : i8   // CHECK-NEXT: assign myRegArray1[in4] = in8;

  %regout = sv.read_inout %myReg : !sv.var<i8>

  %subscript2 = sv.array_index_inout %myRegArray1[%in4] : !sv.var<!hw.array<42 x i8>>, i4
  %memout = sv.read_inout %subscript2 : !sv.var<i8>

  %unpacked_array = sv.unpacked_array_create %in8, %in8_2 : (i8, i8) -> !hw.uarray<2xi8>
  %unpacked_wire = sv.wire : !sv.net<!hw.uarray<2xi8>>
  // CHECK: wire [7:0] unpacked_wire[0:1];
  // CHECK-NEXT: assign unpacked_wire = '{in8_2, in8};
  sv.assign %unpacked_wire, %unpacked_array : !sv.net<!hw.uarray<2xi8>>, !hw.uarray<2xi8>

  // CHECK-NEXT: assign a = myReg;
  // CHECK-NEXT: assign b = myRegArray1[in4];
  hw.output %regout, %memout : i8, i8
}

hw.module @reg_1(in %in4: i4, in %in8: i8, out a : i3, out b : i5) {
  // CHECK-LABEL: module reg_1(

  // CHECK: var logic [17:0] myReg2
  %myReg2 = sv.var : !sv.var<i18>

  // CHECK:      assign myReg2[4'h7 +: 8] = in8;
  // CHECK-NEXT: assign myReg2[4'h7 -: 8] = in8;

  %c2_i3 = hw.constant 7 : i4
  %a1 = sv.indexed_part_select_inout %myReg2[%c2_i3 : 8] : !sv.var<i18>, i4
  sv.var_assign %a1, %in8 : i8
  %b1 = sv.indexed_part_select_inout %myReg2[%c2_i3 decrement: 8] : !sv.var<i18>, i4
  sv.var_assign %b1, %in8 : i8
  %c3_i3 = hw.constant 3 : i4
  %r1 = sv.read_inout %myReg2 : !sv.var<i18>
  %c = sv.indexed_part_select %r1[%c3_i3 : 3] : i18,i4
  %d = sv.indexed_part_select %r1[%in4 decrement:5] :i18, i4
  // CHECK-NEXT: assign a = myReg2[4'h3 +: 3];
  // CHECK-NEXT: assign b = myReg2[in4 -: 5];
  hw.output %c, %d : i3,i5
}

// CHECK-LABEL: module regWithInit(
// CHECK:     var logic        reg1 = 1'h0;
// CHECK:     var logic [31:0] reg2 = 32'(arg + arg);
hw.module @regWithInit(in %arg : i32) {
  %c0_i1 = hw.constant 0 : i1
  %reg1 = sv.var init %c0_i1 : !sv.var<i1>

  %init = comb.add %arg, %arg : i32
  %reg2 = sv.var init %init : !sv.var<i32>
}

// CHECK-LABEL: module struct_field_inout1(
// CHECK-NEXT:   inout struct packed {logic b; } a
// CHECK-NEXT:  );
hw.module @struct_field_inout1(in %a : !sv.net<!hw.struct<b: i1>>) {
  // CHECK: assign a.b = 1'h1;
  %true = hw.constant true
  %0 = sv.struct_field_inout %a["b"] : !sv.net<!hw.struct<b: i1>>
  sv.assign %0, %true : !sv.net<i1>, i1
}

// CHECK-LABEL: module struct_field_inout2(
// CHECK-NEXT:    inout struct packed {struct packed {logic c; } b; } a
// CHECK-NEXT:  );
hw.module @struct_field_inout2(in %a: !sv.net<!hw.struct<b: !hw.struct<c: i1>>>) {
  // CHECK: assign a.b.c = 1'h1;
  %true = hw.constant true
  %0 = sv.struct_field_inout %a["b"] : !sv.net<!hw.struct<b: !hw.struct<c: i1>>>
  %1 = sv.struct_field_inout %0["c"] : !sv.net<!hw.struct<c: i1>>
  sv.assign %1, %true : !sv.net<i1>, i1
}

// CHECK-LABEL: module PartSelectInoutInline(
hw.module @PartSelectInoutInline(in %v:i40) {
  %r = sv.var : !sv.var<i42>
  %c2_i3 = hw.constant 2 : i3
  %a = sv.indexed_part_select_inout %r[%c2_i3 : 40] : !sv.var<i42>, i3
  // CHECK: initial
  // CHECK-NOT: begin
  // CHECK-NEXT:   r[3'h2 +: 40] = v;
  sv.initial {
    sv.bpassign %a, %v : !sv.var<i40>, i40
  }
}

// CHECK-LABEL: module SingleDeclarationInitial(
hw.module @SingleDeclarationInitial() {
  // CHECK:      initial begin
  // CHECK-NEXT:   localparam [41:0] param_x = 42'd11;
  // CHECK-NEXT: end // initial
  sv.initial {
    %param_x = sv.localparam { value = 11 : i42 } : i42
  }

  // CHECK:      initial begin
  // CHECK-NEXT:   automatic logic [7:0] local_var;
  // CHECK-NEXT: end // initial
  sv.initial {
    %local_var = sv.var : !sv.var<i8>
  }
}

// CHECK-LABEL: module SingleDeclarationAlways(
hw.module @SingleDeclarationAlways(in %clock: i1) {
  // CHECK:      always @(posedge clock) begin
  // CHECK-NEXT:   localparam [7:0] local_param = 5;
  // CHECK-NEXT: end // always @(posedge)
  sv.always posedge %clock {
    %local_param = sv.localparam { value = 5 : i8 } : i8
  }

  // CHECK:      always @(posedge clock) begin
  // CHECK-NEXT:   automatic logic [7:0] local_var;
  // CHECK-NEXT: end // always @(posedge)
  sv.always posedge %clock {
    %local_var = sv.var : !sv.var<i8>
  }
}

// CHECK-LABEL: module AggregateConstantXZ(
hw.module @AggregateConstantXZ(out res1: !hw.struct<foo: i2, bar: !hw.array<3xi4>>,
                               out res2 : !hw.struct<foo: i2, bar: !hw.array<3xi4>>) {
  %0 = sv.constantX : !hw.struct<foo: i2, bar: !hw.array<3xi4>>
  %1 = sv.constantZ : !hw.struct<foo: i2, bar: !hw.array<3xi4>>
  // CHECK: assign res1 = 14'bx
  // CHECK: assign res2 = 14'bz
  hw.output %0, %1 : !hw.struct<foo: i2, bar: !hw.array<3xi4>>, !hw.struct<foo: i2, bar: !hw.array<3xi4>>
}

// CHECK-LABEL: module AggregateVerbatim(
hw.module @AggregateVerbatim(out res1: !hw.struct<a: i1>, out res2: !hw.array<1xi1>, out res3: !hw.array<1xi1>) {
  %a = sv.verbatim.expr "STRUCT_A_" : () -> !hw.struct<a: i1>
  %b = sv.verbatim.expr "ARRAY_" : () -> !hw.array<1xi1>
  %c = sv.verbatim.expr "MACRO({{0}}, {{1}})" (%a, %b) : (!hw.struct<a: i1>, !hw.array<1xi1>) -> !hw.array<1xi1>
  hw.output %a, %b, %c: !hw.struct<a: i1>, !hw.array<1xi1>, !hw.array<1xi1>
  // CHECK: assign res1 = STRUCT_A_;
  // CHECK: assign res2 = ARRAY_;
  // CHECK: assign res3 = MACRO(STRUCT_A_, ARRAY_);
}

// CHECK-LABEL: issue508
// https://github.com/llvm/circt/issues/508
hw.module @issue508(in %in1: i1, in %in2: i1) {
  // CHECK: wire _or_in1_in2 = in1 | in2;
  %clock = comb.or %in1, %in2 : i1

  // CHECK-NEXT: always @(posedge _or_in1_in2) begin
  // CHECK-NEXT: end
  sv.always posedge %clock {
  }
}

// CHECK-LABEL: exprInlineTestIssue439
// https://github.com/llvm/circt/issues/439
hw.module @exprInlineTestIssue439(in %clk: i1) {
  %fd = hw.constant 0x80000002 : i32

  // CHECK: always @(posedge clk) begin
  sv.always posedge %clk {
    %c = hw.constant 0 : i32

    // CHECK: automatic logic [31:0] _GEN = 32'h0;
    %e = comb.extract %c from 0 : (i32) -> i16
    %f = comb.add %e, %e : i16
    sv.fwrite %fd, "%d"(%f) : i16
    // CHECK: $fwrite(32'h80000002, "%d", 16'(_GEN[15:0] + _GEN[15:0]));
    // CHECK: end // always @(posedge)
  }
}

// https://github.com/llvm/circt/issues/595
// CHECK-LABEL: module issue595
hw.module @issue595(in %arr: !hw.array<128xi1>) {
  // CHECK: wire [31:0] [[TEMP1:.+]];
  %c0_i32 = hw.constant 0 : i32
  %c0_i7 = hw.constant 0 : i7
  %c0_i6 = hw.constant 0 : i6
  %0 = comb.icmp eq %3, %c0_i32 : i32

  sv.initial {
    // CHECK: assert([[TEMP1]] == 32'h0);
    sv.assert %0, immediate
  }

  // CHECK: wire [63:0] [[TEMP2:.+]] = arr[7'h0 +: 64];
  // CHECK: assign [[TEMP1]] = [[TEMP2:.+]][6'h0 +: 32];
  %1 = hw.array_slice %arr[%c0_i7] : (!hw.array<128xi1>) -> !hw.array<64xi1>
  %2 = hw.array_slice %1[%c0_i6] : (!hw.array<64xi1>) -> !hw.array<32xi1>
  %3 = hw.bitcast %2 : (!hw.array<32xi1>) -> i32
  hw.output
}


// CHECK-LABEL: module issue595_variant1
hw.module @issue595_variant1(in %arr: !hw.array<128xi1>) {
  // CHECK: wire [31:0] [[TEMP1:.+]];
  %c0_i32 = hw.constant 0 : i32
  %c0_i7 = hw.constant 0 : i7
  %c0_i6 = hw.constant 0 : i6
  %0 = comb.icmp ne %3, %c0_i32 : i32

  sv.initial {
    // CHECK: assert(|[[TEMP1]]);
    sv.assert %0, immediate
  }

  // CHECK: wire [63:0] [[TEMP2:.+]] = arr[7'h0 +: 64];
  // CHECK: assign [[TEMP1]] = [[TEMP2]][6'h0 +: 32];
  %1 = hw.array_slice %arr[%c0_i7] : (!hw.array<128xi1>) -> !hw.array<64xi1>
  %2 = hw.array_slice %1[%c0_i6] : (!hw.array<64xi1>) -> !hw.array<32xi1>
  %3 = hw.bitcast %2 : (!hw.array<32xi1>) -> i32
  hw.output
}

// CHECK-LABEL: module issue595_variant2_checkRedunctionAnd
hw.module @issue595_variant2_checkRedunctionAnd(in %arr: !hw.array<128xi1>) {
  // CHECK: wire [31:0] [[TEMP1:.+]];
  %c0_i32 = hw.constant -1 : i32
  %c0_i7 = hw.constant 0 : i7
  %c0_i6 = hw.constant 0 : i6
  %0 = comb.icmp eq %3, %c0_i32 : i32

  sv.initial {
    // CHECK: assert(&[[TEMP1]]);
    sv.assert %0, immediate
  }

  // CHECK: wire [63:0] [[TEMP2:.+]] = arr[7'h0 +: 64];
  // CHECK: assign _GEN = [[TEMP2]][6'h0 +: 32];
  %1 = hw.array_slice %arr[%c0_i7] : (!hw.array<128xi1>) -> !hw.array<64xi1>
  %2 = hw.array_slice %1[%c0_i6] : (!hw.array<64xi1>) -> !hw.array<32xi1>
  %3 = hw.bitcast %2 : (!hw.array<32xi1>) -> i32
  hw.output
}

// CHECK-LABEL: module slice_inline_ports
hw.module @slice_inline_ports(in %arr: !hw.array<128xi1>, in %x: i3, in %y: i7,
 out o1: !hw.array<2xi3>, out o2: !hw.array<64xi1>, out o3: !hw.array<64xi1>) {

  // array_create cannot be inlined into the slice.
  %c1_i2 = hw.constant 1 : i2
  %0 = hw.array_create %x, %x, %x, %x : i3
  // CHECK: wire [3:0][2:0] _GEN =
  %1 = hw.array_slice %0[%c1_i2] : (!hw.array<4xi3>) -> !hw.array<2xi3>
  // CHECK: assign o1 = _GEN[2'h1 +: 2];

  %c1_i7 = hw.constant 1 : i7

  /// This can be inlined.
  // CHECK: assign o2 = arr[7'h1 +: 64];
  %2 = hw.array_slice %arr[%c1_i7] : (!hw.array<128xi1>) -> !hw.array<64xi1>

  // CHECK: assign o3 = arr[7'(y + 7'h1) +: 64];
  %sum = comb.add %y, %c1_i7 : i7
  %3 = hw.array_slice %arr[%sum] : (!hw.array<128xi1>) -> !hw.array<64xi1>

  hw.output %1, %2, %3: !hw.array<2xi3>, !hw.array<64xi1>, !hw.array<64xi1>
}



// CHECK-LABEL: if_multi_line_expr1
hw.module @if_multi_line_expr1(in %clock: i1, in %reset: i1, in %really_long_port: i11) {
  %tmp6 = sv.var  : !sv.var<i25>

  // CHECK: if (reset)
  // CHECK-NEXT:   tmp6 <= 25'h0;
  // CHECK-NEXT: else
  // CHECK-NEXT:   tmp6 <= {{..}}14{really_long_port[10]}}, really_long_port} & 25'h3039;
  // CHECK-NEXT: end
  sv.alwaysff(posedge %clock) {
    %sign = comb.extract %really_long_port from 10 : (i11) -> i1
    %signs = comb.replicate %sign : (i1) -> i14
    %0 = comb.concat %signs, %really_long_port : i14, i11
    %c12345_i25 = hw.constant 12345 : i25
    %1 = comb.and %0, %c12345_i25 : i25
    sv.passign %tmp6, %1 : !sv.var<i25>, i25
  }(syncreset : posedge %reset)  {
    %c0_i25 = hw.constant 0 : i25
    sv.passign %tmp6, %c0_i25 : !sv.var<i25>, i25
  }
  hw.output
}

// CHECK-LABEL: if_multi_line_expr2
hw.module @if_multi_line_expr2(in %clock: i1, in %reset: i1, in %really_long_port: i11) {
  %tmp6 = sv.var  : !sv.var<i25>

  %c12345_i25 = hw.constant 12345 : i25
  %sign = comb.extract %really_long_port from 10 : (i11) -> i1
  %signs = comb.replicate %sign : (i1) -> i14
  %0 = comb.concat %signs, %really_long_port : i14, i11
  %1 = comb.and %0, %c12345_i25 : i25

  // CHECK:      if (reset)
  // CHECK-NEXT:   tmp6 <= 25'h0;
  // CHECK-NEXT: else
  // CHECK-NEXT:   tmp6 <= {{..}}14{really_long_port[10]}}, really_long_port} & 25'h3039;
  sv.alwaysff(posedge %clock)  {
    sv.passign %tmp6, %1 : !sv.var<i25>, i25
  }(syncreset : posedge %reset)  {
    %c0_i25 = hw.constant 0 : i25
    sv.passign %tmp6, %c0_i25 : !sv.var<i25>, i25
  }
  hw.output
}

// https://github.com/llvm/circt/issues/720
// CHECK-LABEL: module issue720(
hw.module @issue720(in %clock: i1, in %arg1: i1, in %arg2: i1, in %arg3: i1) {

  // CHECK: always @(posedge clock) begin
  sv.always posedge %clock  {
    // CHECK:   automatic logic _and_arg1_arg2 = arg1 & arg2;

    // CHECK:   if (arg1)
    // CHECK:     $fatal;
    sv.if %arg1  {
      sv.fatal.procedural 1
    }

    // CHECK:   if (_and_arg1_arg2)
    // CHECK:     $fatal;

    //this forces a common subexpression to be output out-of-line
    %610 = comb.and %arg1, %arg2 : i1
    %611 = comb.and %arg3, %610 : i1
    sv.if %610  {
      sv.fatal.procedural 1
    }

    // CHECK:   if (arg3 & _and_arg1_arg2)
    // CHECK:     $fatal;
    sv.if %611  {
      sv.fatal.procedural 1
    }
  } // CHECK: end // always @(posedge)

  hw.output
}

sv.macro.decl @FUN_AND_GAMES

// CHECK-LABEL: module issue720ifdef(
hw.module @issue720ifdef(in %clock: i1, in %arg1: i1, in %arg2: i1, in %arg3: i1) {
  // CHECK: always @(posedge clock) begin
  sv.always posedge %clock  {
    // The variable for the ifdef block needs to be emitted at the top of the
    // always block since the ifdef is transparent to verilog.

    // CHECK:    automatic logic _and_arg1_arg2;
    // CHECK:    if (arg1)
    // CHECK:      $fatal;
    sv.if %arg1  {
      sv.fatal.procedural 1
    }

    // CHECK:    `ifdef FUN_AND_GAMES
     sv.ifdef.procedural @FUN_AND_GAMES {
      // This forces a common subexpression to be output out-of-line
      // CHECK:      _and_arg1_arg2 = arg1 & arg2;
      // CHECK:      if (_and_arg1_arg2)
      // CHECK:        $fatal;
      %610 = comb.and %arg1, %arg2 : i1
      sv.if %610  {
        sv.fatal.procedural 1
      }
      // CHECK:      if (arg3 & _and_arg1_arg2)
      // CHECK:        $fatal;
      %611 = comb.and %arg3, %610 : i1
     sv.if %611  {
        sv.fatal.procedural 1
      }
      // CHECK:    `endif
      // CHECK:  end // always @(posedge)
    }
  }
  hw.output
}

// https://github.com/llvm/circt/issues/728

// CHECK-LABEL: module issue728(
hw.module @issue728(in %clock: i1, in %asdfasdfasdfasdfafa: i1, in %gasfdasafwjhijjafija: i1) {
  %fd = hw.constant 0x80000002 : i32

  // CHECK:       always @(posedge clock) begin
  // CHECK-NEXT:    $fwrite(32'h80000002, "force output");
  // CHECK-NEXT:    if (asdfasdfasdfasdfafa & gasfdasafwjhijjafija & asdfasdfasdfasdfafa
  // CHECK-NEXT:        & gasfdasafwjhijjafija & asdfasdfasdfasdfafa & gasfdasafwjhijjafija)
  // CHECK-NEXT:      $fwrite(32'h80000002, "this cond is split");
  // CHECK-NEXT:  end // always @(posedge)
  sv.always posedge %clock  {
     sv.fwrite %fd, "force output"
     %cond = comb.and %asdfasdfasdfasdfafa, %gasfdasafwjhijjafija, %asdfasdfasdfasdfafa, %gasfdasafwjhijjafija, %asdfasdfasdfasdfafa, %gasfdasafwjhijjafija : i1
     sv.if %cond  {
       sv.fwrite %fd, "this cond is split"
     }
  }
  hw.output
}

// CHECK-LABEL: module issue728ifdef(
hw.module @issue728ifdef(in %clock: i1, in %asdfasdfasdfasdfafa: i1, in %gasfdasafwjhijjafija: i1) {
  %fd = hw.constant 0x80000002 : i32

  // CHECK:      always @(posedge clock) begin
  // CHECK-NEXT:    $fwrite(32'h80000002, "force output");
  // CHECK-NEXT:    `ifdef FUN_AND_GAMES
  // CHECK-NEXT:    if (asdfasdfasdfasdfafa & gasfdasafwjhijjafija & asdfasdfasdfasdfafa
  // CHECK-NEXT:         & gasfdasafwjhijjafija & asdfasdfasdfasdfafa & gasfdasafwjhijjafija)
  // CHECK-NEXT:        $fwrite(32'h80000002, "this cond is split");
  // CHECK-NEXT:    `endif
  // CHECK-NEXT: end // always @(posedge)
  sv.always posedge %clock  {
     sv.fwrite %fd, "force output"
     sv.ifdef.procedural @FUN_AND_GAMES {
       %cond = comb.and %asdfasdfasdfasdfafa, %gasfdasafwjhijjafija, %asdfasdfasdfasdfafa, %gasfdasafwjhijjafija, %asdfasdfasdfasdfafa, %gasfdasafwjhijjafija : i1
       sv.if %cond  {
         sv.fwrite %fd, "this cond is split"
       }
     }
  }
}

// CHECK-LABEL: module alwayscombTest(
hw.module @alwayscombTest(in %a: i1, out x: i1) {
  // CHECK: var logic combWire;
  %combWire = sv.var : !sv.var<i1>
  // CHECK: always_comb
  sv.alwayscomb {
    // CHECK-NEXT: combWire <= a
    sv.passign %combWire, %a : !sv.var<i1>, i1
  }

  // CHECK: assign x = combWire;
  %out = sv.read_inout %combWire : !sv.var<i1>
  hw.output %out : i1
}


// https://github.com/llvm/circt/issues/838
// CHECK-LABEL: module inlineProceduralWiresWithLongNames(
hw.module @inlineProceduralWiresWithLongNames(in %clock: i1, in %in: i1) {
  %aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa = sv.wire  : !sv.net<i1>
  %0 = sv.read_inout %aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa : !sv.net<i1>
  %bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb = sv.wire  : !sv.net<i1>
  %1 = sv.read_inout %bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb : !sv.net<i1>
  %r = sv.var  : !sv.var<!hw.uarray<1xi1>>
  %s = sv.var  : !sv.var<!hw.uarray<1xi1>>
  %2 = sv.array_index_inout %r[%0] : !sv.var<!hw.uarray<1xi1>>, i1
  %3 = sv.array_index_inout %s[%1] : !sv.var<!hw.uarray<1xi1>>, i1
  // CHECK: always_ff
  sv.alwaysff(posedge %clock)  {
    // CHECK-NEXT: r[aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa] <= in;
    sv.passign %2, %in : !sv.var<i1>, i1
    // CHECK-NEXT: s[bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb] <= in;
    sv.passign %3, %in : !sv.var<i1>, i1
  }
}

// https://github.com/llvm/circt/issues/859
// CHECK-LABEL: module oooReg(
hw.module @oooReg(in %in: i1, out result: i1) {
  // CHECK: wire abc = in;
  %0 = sv.read_inout %abc : !sv.net<i1>

  sv.assign %abc, %in : !sv.net<i1>, i1
  %abc = sv.wire  : !sv.net<i1>

  // CHECK: assign result = abc;
  hw.output %0 : i1
}

// https://github.com/llvm/circt/issues/865
// CHECK-LABEL: module ifdef_beginend(
hw.module @ifdef_beginend(in %clock: i1, in %cond: i1, in %val: i8) {
  // CHECK: always @(posedge clock) begin
  sv.always posedge %clock  {
    // CHECK-NEXT: `ifndef SYNTHESIS
    sv.ifdef.procedural @SYNTHESIS  {
    } // CHECK-NEXT: `endif
  } // CHECK-NEXT: end
} // CHECK-NEXT: endmodule

// https://github.com/llvm/circt/issues/884
// CHECK-LABEL: module ConstResetValueMustBeInlined(
hw.module @ConstResetValueMustBeInlined(in %clock: i1, in %reset: i1, in %d: i42, out q: i42) {
  %c0_i42 = hw.constant 0 : i42
  %tmp = sv.var : !sv.var<i42>
  // CHECK: always_ff @(posedge clock or posedge reset) begin
  // CHECK-NEXT:   if (reset)
  // CHECK-NEXT:     tmp <= 42'h0;
  sv.alwaysff(posedge %clock) {
    sv.passign %tmp, %d : !sv.var<i42>, i42
  } (asyncreset : posedge %reset)  {
    sv.passign %tmp, %c0_i42 : !sv.var<i42>, i42
  }
  %1 = sv.read_inout %tmp : !sv.var<i42>
  hw.output %1 : i42
}

// CHECK-LABEL: module OutOfLineConstantsInAlwaysSensitivity
hw.module @OutOfLineConstantsInAlwaysSensitivity() {
  // CHECK-NEXT: wire _GEN = 1'h0;
  // CHECK-NEXT: always_ff @(posedge _GEN)
  %clock = hw.constant 0 : i1
  sv.alwaysff(posedge %clock) {}
}

// CHECK-LABEL: module TooLongConstExpr
hw.module @TooLongConstExpr() {
  %myreg = sv.var : !sv.var<i4200>
  // CHECK: always @*
  sv.always {
    // CHECK-NEXT: myreg <=
    // CHECK-NEXT:   4200'(4200'h2323CB3A9903AD1D87D91023532E89D313E12BFCFCA2492A8561CADD94652CC4
    // CHECK-NEXT:         + 4200'h2323CB3A9903AD1D87D91023532E89D313E12BFCFCA2492A8561CADD94652CC4);
    %0 = hw.constant 15894191981981165163143546843135416146464164161464654561818646486465164684484 : i4200
    %1 = comb.add %0, %0 : i4200
    sv.passign %myreg, %1 : !sv.var<i4200>, i4200
  }
}

// Constants defined before use should be emitted in-place.
// CHECK-LABEL: module ConstantDefBeforeUse
hw.module @ConstantDefBeforeUse() {
  %myreg = sv.var : !sv.var<i32>
  // CHECK: always @*
  // CHECK-NEXT:   myreg <= 32'h2A;
  %0 = hw.constant 42 : i32
  sv.always {
    sv.passign %myreg, %0 : !sv.var<i32>, i32
  }
}

// Constants defined after use in non-procedural regions should be moved to the
// top of the block.
// CHECK-LABEL: module ConstantDefAfterUse
hw.module @ConstantDefAfterUse() {
  %myreg = sv.var : !sv.var<i32>
  // CHECK: always @*
  // CHECK-NEXT:   myreg <= 32'h2A;
  sv.always {
    sv.passign %myreg, %0 : !sv.var<i32>, i32
  }
  %0 = hw.constant 42 : i32
}

// Constants defined in a procedural block with users in a different block
// should be emitted at the top of their defining block.
// CHECK-LABEL: module ConstantEmissionAtTopOfBlock
hw.module @ConstantEmissionAtTopOfBlock() {
  %myreg = sv.var : !sv.var<i32>
  // CHECK:      always @* begin
  // CHECK-NEXT:   if (1'h1)
  // CHECK-NEXT:     myreg <= 32'h2A;
  sv.always {
    %0 = hw.constant 42 : i32
    %1 = hw.constant 1 : i1
    sv.if %1 {
      sv.passign %myreg, %0 : !sv.var<i32>, i32
    }
  }
}

// See https://github.com/llvm/circt/issues/1356
// CHECK-LABEL: module RegisterOfStructOrArrayOfStruct
hw.module @RegisterOfStructOrArrayOfStruct() {
  // CHECK-NOT: reg
  // CHECK: struct packed {logic a; logic b; }           reg1
  %reg1 = sv.var : !sv.var<!hw.struct<a: i1, b: i1>>

  // CHECK-NOT: reg
  // CHECK: struct packed {logic a; logic b; }[7:0]      reg2
  %reg2 = sv.var : !sv.var<!hw.array<8xstruct<a: i1, b: i1>>>

  // CHECK-NOT: reg
  // CHECK: struct packed {logic a; logic b; }[3:0][7:0] reg3
  %reg3 = sv.var : !sv.var<!hw.array<4xarray<8xstruct<a: i1, b: i1>>>>
}

// See https://github.com/llvm/circt/issues/7733
// CHECK-LABEL: module RegisterOfUnpackedArrayOfStruct
hw.module @RegisterOfUnpackedArrayOfStruct() {
  // CHECK-NOT: reg
  // CHECK: struct packed {logic a; logic b; }{{.*}}reg4[0:7]
  %reg4 = sv.var : !sv.var<!hw.uarray<8xstruct<a: i1, b: i1>>>

  // CHECK-NOT: reg
  // CHECK: struct packed {logic a; logic b; }{{.*}}reg5[0:3][0:7]
  %reg5 = sv.var : !sv.var<!hw.uarray<4xuarray<8xstruct<a: i1, b: i1>>>>

  // CHECK-NOT: reg
  // CHECK: struct packed {logic a; logic b; }[7:0]{{.*}}reg6[0:3]
  %reg6 = sv.var : !sv.var<!hw.uarray<4xarray<8xstruct<a: i1, b: i1>>>>
}

// CHECK-LABEL: module MultiUseReadInOut(
// Issue #1564
hw.module @MultiUseReadInOut(in %auto_in_ar_bits_id : i2, out aa: i3, out bb: i3){
  %a = sv.var  : !sv.var<i3>
  %b = sv.var  : !sv.var<i3>
  %c = sv.var  : !sv.var<i3>
  %d = sv.var  : !sv.var<i3>
  %123 = sv.read_inout %b : !sv.var<i3>
  %124 = sv.read_inout %a : !sv.var<i3>
  %125 = sv.read_inout %c : !sv.var<i3>
  %126 = sv.read_inout %d : !sv.var<i3>

  // We should directly use a/b/c/d here instead of emitting temporary wires.

  // CHECK: wire [3:0][2:0] [[WIRE:.+]] = {{.}}{a}, {b}, {c}, {d}};
  // CHECK-NEXT: assign aa = [[WIRE]][auto_in_ar_bits_id];
  %127 = hw.array_create %124, %123, %125, %126 : i3
  %128 = hw.array_get %127[%auto_in_ar_bits_id] : !hw.array<4xi3>, i2

  // CHECK: assign bb = 3'(b + a);
  %xx = comb.add %123, %124 : i3
  hw.output %128, %xx : i3, i3
}

// CHECK-LABEL: module DontDuplicateSideEffectingVerbatim(
hw.module @DontDuplicateSideEffectingVerbatim() {
  %a = sv.var : !sv.var<i42>
  %b = sv.var sym @regSym : !sv.var<i42>

  sv.initial {
    // CHECK: automatic logic [41:0] _SIDEEFFECT = SIDEEFFECT;
    // CHECK-NEXT: automatic logic [41:0] _GEN = b;
    %tmp = sv.verbatim.expr.se "SIDEEFFECT" : () -> i42
    %verb_tmp = sv.verbatim.expr.se "{{0}}" : () -> i42 {symbols = [#hw.innerNameRef<@DontDuplicateSideEffectingVerbatim::@regSym>]}
    // CHECK: a = _SIDEEFFECT;
    sv.bpassign %a, %tmp : !sv.var<i42>, i42
    // CHECK: a = _SIDEEFFECT;
    sv.bpassign %a, %tmp : !sv.var<i42>, i42

    // CHECK: a = _GEN;
    sv.bpassign %a, %verb_tmp : !sv.var<i42>, i42
    // CHECK: a = _GEN;
    sv.bpassign %a, %verb_tmp : !sv.var<i42>, i42
    %tmp2 = sv.verbatim.expr "NO_EFFECT_" : () -> i42
    // CHECK: a = NO_EFFECT_;
    sv.bpassign %a, %tmp2 : !sv.var<i42>, i42
    // CHECK: a = NO_EFFECT_;
    sv.bpassign %a, %tmp2 : !sv.var<i42>, i42
  }
}

// Issue 6363
// CHECK-LABEL: module DontInlineAssignmentForUnpackedArrays(
hw.module @DontInlineAssignmentForUnpackedArrays(in %a: !hw.uarray<2xi1>) {
// CHECK:      wire w[0:1];
// CHECK-NEXT: assign w = a;
   %w = sv.wire  : !sv.net<!hw.uarray<2xi1>>
   sv.assign %w, %a : !sv.net<!hw.uarray<2xi1>>, !hw.uarray<2xi1>
   // CHECK: logic u[0:1];
   // CHECK-NEXT: u = a;
   sv.initial {
    %u = sv.var  : !sv.var<!hw.uarray<2xi1>>
    sv.bpassign %u, %a : !sv.var<!hw.uarray<2xi1>>, !hw.uarray<2xi1>
   }

   hw.output
}

hw.generator.schema @verbatim_schema, "Simple", ["ports", "write_latency", "read_latency"]
hw.module.extern @verbatim_inout_2 ()
// CHECK-LABEL: module verbatim_M1(
hw.module @verbatim_M1(in %clock : i1, in %cond : i1, in %val : i8) {
  %c42 = hw.constant 42 : i8
  %reg1 = sv.var sym @verbatim_reg1: !sv.var<i8>
  %reg2 = sv.var sym @verbatim_reg2: !sv.var<i8>
  // CHECK:      (* dont_merge *)
  // CHECK-NEXT: wire [22:0] wire25
  %wire25 = sv.wire sym @verbatim_wireSym1 {sv.attributes = [#sv.attribute<"dont_merge">]} : !sv.net<i23>
  %add = comb.add %val, %c42 : i8
  %c42_2 = hw.constant 42 : i8
  %xor = comb.xor %val, %c42_2 : i8
  hw.instance "aa1" sym @verbatim_b1 @verbatim_inout_2() ->()
  // CHECK: MACRO(8'(val + 8'h2A), val ^ 8'h2A reg=reg1, verbatim_M2, verbatim_inout_2, aa1,reg2 = reg2 )
  sv.verbatim  "MACRO({{0}}, {{1}} reg={{2}}, {{3}}, {{4}}, {{5}},reg2 = {{6}} )"
          (%add, %xor)  : i8,i8
          {symbols = [#hw.innerNameRef<@verbatim_M1::@verbatim_reg1>, @verbatim_M2,
          @verbatim_inout_2, #hw.innerNameRef<@verbatim_M1::@verbatim_b1>, #hw.innerNameRef<@verbatim_M1::@verbatim_reg2>]}
  // CHECK: Wire : wire25
  sv.verbatim " Wire : {{0}}" {symbols = [#hw.innerNameRef<@verbatim_M1::@verbatim_wireSym1>]}
}

// CHECK-LABEL: module verbatim_M2(
hw.module @verbatim_M2(in %clock : i1, in %cond : i1, in %val : i8) {
  %c42 = hw.constant 42 : i8
  %add = comb.add %val, %c42 : i8
  %c42_2 = hw.constant 42 : i8
  %xor = comb.xor %val, %c42_2 : i8
  // CHECK: MACRO(8'(val + 8'h2A), val ^ 8'h2A, verbatim_M1 -- verbatim_M2)
  sv.verbatim  "MACRO({{0}}, {{1}}, {{2}} -- {{3}})"
                (%add, %xor)  : i8,i8
                {symbols = [@verbatim_M1, @verbatim_M2, #hw.innerNameRef<@verbatim_M1::@verbatim_b1>]}
}

// CHECK-LABEL: module InlineAutomaticLogicInit(
// Issue #1567: https://github.com/llvm/circt/issues/1567
hw.module @InlineAutomaticLogicInit(in %a : i42, in %b: i42, in %really_really_long_port: i11) {
  %regValue = sv.var : !sv.var<i42>
  // CHECK: initial begin
  sv.initial {
    // CHECK-DAG: automatic logic [63:0] [[_THING:.+]] = `THING;
    // CHECK-DAG: automatic logic [41:0] [[GEN_0:.+]] = 42'(a + a);
    // CHECK-DAG: automatic logic [41:0] [[GEN_1:.+]] = 42'([[GEN_0]] + b);
    // CHECK-DAG: automatic logic [41:0] [[GEN_2:.+]];
    %thing = sv.verbatim.expr "`THING" : () -> i64

    // CHECK: regValue = _THING[44:3];
    %v = comb.extract %thing from 3 : (i64) -> i42
    sv.bpassign %regValue, %v : !sv.var<i42>, i42

    // tmp is multi-use, so it needs an 'automatic logic'.  This can be emitted
    // inline because it just references ports.
    %tmp = comb.add %a, %a : i42
    sv.bpassign %regValue, %tmp : !sv.var<i42>, i42
    // CHECK: regValue = [[GEN_0]];

    // tmp2 is as well.  This can be emitted inline because it just references
    // a port and an already-emitted-inline variable 'a'.
    %tmp2 = comb.add %tmp, %b : i42
    sv.bpassign %regValue, %tmp2 : !sv.var<i42>, i42
    // CHECK: regValue = [[GEN_1]];

    %tmp3 = comb.add %tmp2, %b : i42
    sv.bpassign %regValue, %tmp3 : !sv.var<i42>, i42
    // CHECK: regValue = 42'([[GEN_1]] + b);

    // CHECK: `ifdef FOO
    sv.ifdef.procedural @FOO {
      // CHECK: [[GEN_2]] = 42'(a + a);
      // tmp is multi-use so it needs a temporary, but cannot be emitted inline
      // because it is in an ifdef.
      %tmp4 = comb.add %a, %a : i42
      sv.bpassign %regValue, %tmp4 : !sv.var<i42>, i42
      // CHECK: regValue = [[GEN_2]];

      %tmp5 = comb.add %tmp4, %b : i42
      sv.bpassign %regValue, %tmp5 : !sv.var<i42>, i42
      // CHECK: regValue = 42'([[GEN_2]] + b);
    }
  }

  // Check that inline initializer things can have too-long-line-length
  // temporaries and that they are generated correctly.

  // CHECK: initial begin
  sv.initial {
    // CHECK: automatic logic [41:0] [[THING:.+]];
    // CHECK: automatic logic [41:0] [[THING3:.+]];
    // CHECK: automatic logic [41:0] [[MANYTHING:.+]];
    // CHECK: [[THING]] = `THING;
    // CHECK: [[THING3]] = 42'([[THING]] + {{..}}31{really_really_long_port[10]}}
    // CHECK-SAME: really_really_long_port})
    // CHECK: [[MANYTHING]] =
    // CHECK-NEXT: [[THING]] | [[THING]] |

    // Check the indentation level of temporaries.  Issue #1625
    %thing = sv.verbatim.expr.se "`THING" : () -> i42

    %sign = comb.extract %really_really_long_port from 10 : (i11) -> i1
    %signs = comb.replicate %sign : (i1) -> i31
    %thing2 = comb.concat %signs, %really_really_long_port : i31, i11
    %thing3 = comb.add %thing, %thing2 : i42  // multiuse.

    // multiuse, refers to other 'automatic logic' thing so must be emitted in
    // the proper order.
    %manyThing = comb.or %thing, %thing, %thing, %thing, %thing, %thing,
                         %thing, %thing, %thing, %thing, %thing, %thing,
                         %thing, %thing, %thing, %thing, %thing, %thing,
                         %thing, %thing, %thing, %thing, %thing, %thing : i42

    // CHECK: regValue = [[THING]];
    sv.bpassign %regValue, %thing : !sv.var<i42>, i42
    // CHECK: regValue = [[THING3]];
    sv.bpassign %regValue, %thing3 : !sv.var<i42>, i42
    // CHECK: regValue = [[THING3]];
    sv.bpassign %regValue, %thing3 : !sv.var<i42>, i42
    // CHECK: regValue = [[MANYTHING]];
    sv.bpassign %regValue, %manyThing : !sv.var<i42>, i42
    // CHECK: regValue = [[MANYTHING]];
    sv.bpassign %regValue, %manyThing : !sv.var<i42>, i42

    // CHECK: `ifdef FOO
    sv.ifdef.procedural @FOO {
      sv.ifdef.procedural @BAR {
        // Check that the temporary is inserted at the right level, not at the
        // level of the #ifdef.
        %manyMixed = comb.xor %thing, %thing, %thing, %thing, %thing, %thing,
                              %thing, %thing, %thing, %thing, %thing, %thing,
                              %thing, %thing, %thing, %thing, %thing, %thing,
                              %thing, %thing, %thing, %thing, %thing, %thing : i42
        sv.bpassign %regValue, %manyMixed : !sv.var<i42>, i42
      }
    }
  }
}

// CHECK-LABEL:  module InlineNonProceduralContinuousNetAssignment(
hw.module @InlineNonProceduralContinuousNetAssignment(in %a: i1) {
  // CHECK:     wire  someWire = a;
  // CHECK-NOT: assign
  %someWire = sv.wire {hw.verilogName = "someWire"} : !sv.net<i1>
  sv.assign %someWire, %a : !sv.net<i1>, i1
  // CHECK:      logic  someLogic;
  // CHECK-NEXT: assign someLogic = a;
  %someLogic = sv.var {hw.verilogName = "someLogic"} : !sv.var<i1>
  sv.var_assign %someLogic, %a : i1
  // CHECK:      var logic someReg;
  // CHECK-NEXT: assign someReg = a;
  %someReg = sv.var {hw.verilogName = "someReg"} : !sv.var<i1>
  sv.var_assign %someReg, %a : i1
}

// Issue #2335: https://github.com/llvm/circt/issues/2335
// CHECK-LABEL: module AggregateTemporay(
hw.module @AggregateTemporay(in %clock: i1, in %foo: i1, in %bar: i25) {
  %temp1 = sv.var  : !sv.var<!hw.struct<b: i1>>
  %temp2 = sv.var  : !sv.var<!hw.array<5x!hw.array<5x!hw.struct<b: i1>>>>
  sv.always posedge %clock  {
    // CHECK: automatic struct packed {logic b; } [[T0:.+]];
    // CHECK: automatic struct packed {logic b; }[4:0][4:0] [[T1:.+]];
    %0 = hw.bitcast %foo : (i1) -> !hw.struct<b: i1>
    sv.passign %temp1, %0 : !sv.var<!hw.struct<b: i1>>, !hw.struct<b: i1>
    sv.passign %temp1, %0 : !sv.var<!hw.struct<b: i1>>, !hw.struct<b: i1>
    %1 = hw.bitcast %bar : (i25) -> !hw.array<5x!hw.array<5x!hw.struct<b: i1>>>
    sv.passign %temp2, %1 : !sv.var<!hw.array<5x!hw.array<5x!hw.struct<b: i1>>>>, !hw.array<5x!hw.array<5x!hw.struct<b: i1>>>
    sv.passign %temp2, %1 : !sv.var<!hw.array<5x!hw.array<5x!hw.struct<b: i1>>>>, !hw.array<5x!hw.array<5x!hw.struct<b: i1>>>
  }
}

//CHECK-LABEL: module XMR_src
//CHECK: assign $root.a.b.c = a;
//CHECK-NEXT: assign aa = d.e.f;
hw.module @XMR_src(in %a : i23, out aa: i3) {
  %xmr1 = sv.xmr isRooted a,b,c : !sv.net<i23>
  %xmr2 = sv.xmr "d",e,f : !sv.net<i3>
  %r = sv.read_inout %xmr2 : !sv.net<i3>
  sv.assign %xmr1, %a : !sv.net<i23>, i23
  hw.output %r : i3
}

// Test that XMRRefOps are emitted correctly in instances and in binds.  XMRs
// that include verbatim paths and those that do not are both tested.
// Additionally, test that XMRs use properly legalized Verilog names.  The XMR
// target is "new" and the root of the reference is "wait_order".

hw.hierpath private @ref [@wait_order::@bar, @XMRRef_Bar::@new]
hw.hierpath private @ref2 [@wait_order::@baz]
hw.module @XMRRef_Bar() {
  %new = sv.wire sym @new : !sv.net<i2>
}
hw.module.extern @XMRRef_Baz(in %a: i2, in %b: i1)
hw.module.extern @XMRRef_Qux(in %a: i2, in %b: i1)
// CHECK-LABEL: module wait_order
hw.module @wait_order() {
  hw.instance "bar" sym @bar @XMRRef_Bar() -> ()
  %xmr = sv.xmr.ref @ref : !sv.net<i2>
  %xmrRead = sv.read_inout %xmr : !sv.net<i2>
  %xmr2 = sv.xmr.ref @ref2 ".x.y.z[42]" : !sv.net<i1>
  %xmr2Read = sv.read_inout %xmr2 : !sv.net<i1>
  // CHECK:      /* This instance is elsewhere emitted as a bind statement.
  // CHECK-NEXT: XMRRef_Baz baz (
  // CHECK-NEXT:   .a (wait_order_0.bar.new_0),
  // CHECK-NEXT:   .b (wait_order_0.baz.x.y.z[42])
  // CHECK-NEXT: );
  // CHECK-NEXT: */
  hw.instance "baz" sym @baz @XMRRef_Baz(a: %xmrRead: i2, b: %xmr2Read: i1) -> () {doNotPrint}
  // CHECK-NEXT: XMRRef_Qux qux (
  // CHECK-NEXT:   .a (wait_order_0.bar.new_0),
  // CHECK-NEXT:   .b (wait_order_0.baz.x.y.z[42])
  // CHECK-NEXT: );
  hw.instance "qux" sym @qux @XMRRef_Qux(a: %xmrRead: i2, b: %xmr2Read: i1) -> ()
}

hw.module.extern @MyExtModule(in %in: i8)
hw.module.extern @ExtModule(in %in: i8, out out: i8)

// CHECK-LABEL: module InlineBind
// CHECK:       output [7:0] wire_0
hw.module @InlineBind(in %a_in: i8, out wire: i8){
  // CHECK:      wire [7:0] _ext1_out;
  // CHECK-NEXT: wire [7:0] _GEN;
  // CHECK-NEXT: /* This instance is elsewhere emitted as a bind statement.
  // CHECK-NEXT:   ExtModule ext1 (
  // CHECK-NEXT:     .in  (8'(a_in + _GEN)),
  // CHECK-NEXT:     .out (_ext1_out)
  // CHECK-NEXT:   );
  // CHECK-NEXT: */
  // CHECK-NEXT: /* This instance is elsewhere emitted as a bind statement.
  // CHECK-NEXT:   ExtModule ext2 (
  // CHECK-NEXT:     .in  (_ext1_out),
  // CHECK-NEXT:     .out (wire_0)
  // CHECK-NEXT:   );
  // CHECK-NEXT: */
  %0 = sv.wire : !sv.net<i8>
  %1 = sv.read_inout %0: !sv.net<i8>
  %2 = comb.add %a_in, %1 : i8
  %3 = hw.instance "ext1" sym @foo1 @ExtModule(in: %2: i8) -> (out: i8) {doNotPrint}
  %4 = hw.instance "ext2" sym @foo2 @ExtModule(in: %3: i8) -> (out: i8) {doNotPrint}
  hw.output %4: i8
}

// CHECK-LABEL: module MoveInstances
hw.module @MoveInstances(in %a_in: i8, out outc : i8){
  // CHECK: MyExtModule xyz3 (
  // CHECK:   .in (8'(a_in + a_in))
  // CHECK: );
  // CHECK: assign outc = 8'((8'(8'(a_in + a_in) + a_in)) * a_in)

  %0 = comb.add %a_in, %a_in : i8
  hw.instance "xyz3" @MyExtModule(in: %0: i8) -> ()
  %1 = comb.add %a_in, %a_in : i8
  %2 = comb.add %1, %a_in : i8
  %outc = comb.mul %2, %a_in : i8
  hw.output %outc : i8
}

// CHECK-NOT: module extInst
hw.module.extern @extInst(in %_h: i1, in %_i: i1, in %_j: i1, in %_k: i1, in %_z :i0)

// CHECK-LABEL: module extInst2
// CHECK-NEXT:     input                signed_0,
// CHECK-NEXT:                          _i,
// CHECK-NEXT:                          _j,
// CHECK-NEXT:                          _k
hw.module @extInst2(in %signed: i1, in %_i: i1, in %_j: i1, in %_k: i1, in %_z :i0) {}

// CHECK-LABEL: module zeroWidthArrayIndex
hw.module @zeroWidthArrayIndex(in %clock : i1, in %data : i64) {
  %reg = sv.var  : !sv.var<!hw.uarray<1xi64>>
  sv.alwaysff(posedge %clock) {
    %c0_i0_1 = hw.constant 0 : i0
    // CHECK: reg_0[/*Zero width*/ 1'b0] <= data;
    %0 = sv.array_index_inout %reg[%c0_i0_1] : !sv.var<!hw.uarray<1xi64>>, i0
    sv.passign %0, %data : !sv.var<i64>, i64
  }
}

// CHECK-LABEL: module remoteInstDut
hw.module @remoteInstDut(in %i: i1, in %j: i1, in %z: i0) {
  %mywire = sv.wire : !sv.net<i1>
  %mywire_rd = sv.read_inout %mywire : !sv.net<i1>
  %myreg = sv.var : !sv.var<i1>
  %myreg_rd = sv.read_inout %myreg : !sv.var<i1>
  %signed = sv.wire  : !sv.net<i1>
  %mywire_rd1 = sv.read_inout %signed : !sv.net<i1>
  %output = sv.var : !sv.var<i1>
  %myreg_rd1 = sv.read_inout %output: !sv.var<i1>
  %0 = hw.constant 1 : i1
  hw.instance "a1" sym @bindInst @extInst(_h: %mywire_rd: i1, _i: %myreg_rd: i1, _j: %j: i1, _k: %0: i1, _z: %z: i0) -> () {doNotPrint}
  hw.instance "a2" sym @bindInst2 @extInst(_h: %mywire_rd: i1, _i: %myreg_rd: i1, _j: %j: i1, _k: %0: i1, _z: %z: i0) -> () {doNotPrint}
  hw.instance "signed" sym @bindInst3 @extInst2(signed: %mywire_rd1 : i1, _i: %myreg_rd1 : i1, _j: %j: i1, _k: %0: i1, _z: %z: i0) -> () {doNotPrint}
// CHECK:      wire mywire
// CHECK-NEXT: myreg
// CHECK-NEXT: wire signed_0
// CHECK-NEXT: var logic output_0
// CHECK-NEXT: /* This instance is elsewhere emitted as a bind statement
// CHECK-NEXT:    extInst a1
// CHECK: /* This instance is elsewhere emitted as a bind statement
// CHECK-NEXT:    extInst a2
// CHECK:      /* This instance is elsewhere emitted as a bind statement
// CHECK-NEXT:    extInst2 signed_1
// CHECK-NEXT:    .signed_0 (signed_0)
}

// CHECK-LABEL: SimplyNestedElseIf
// CHECK: if (flag1)
// CHECK: else if (flag2)
// CHECK: else if (flag3) begin
// CHECK-NEXT: (* sv attr *)
// CHECK-NEXT: if (flag4)
// CHECK: end
// CHECK: else
hw.module @SimplyNestedElseIf(in %clock: i1, in %flag1 : i1, in %flag2: i1, in %flag3: i1, in %flag4: i1) {
  %fd = hw.constant 0x80000002 : i32

  sv.always posedge %clock {
    sv.if %flag1 {
      sv.fwrite %fd, "A"
    } else {
      sv.if %flag2 {
        sv.fwrite %fd, "B"
      } else {
        sv.if %flag3 {
          sv.if %flag4 {
            sv.fwrite %fd, "E"
          } {sv.attributes = [#sv.attribute<"sv attr">]}
          sv.fwrite %fd, "C"
        } else {
          sv.fwrite %fd, "D"
        }
      }
    }
  }

  hw.output
}

// CHECK-LABEL: DoNotChainElseIf
// CHECK: if (flag1)
// CHECK: else begin
// CHECK: if (flag2)
// CHECK: else
// CHECK: end
hw.module @DoNotChainElseIf(in %clock: i1, in %flag1 : i1, in %flag2: i1) {
  %wire = sv.var : !sv.var<i32>
  %fd = hw.constant 0x80000002 : i32

  sv.always posedge %clock {
    sv.if %flag1 {
      sv.fwrite %fd, "A"
    } else {
      sv.passign %wire, %fd : !sv.var<i32>, i32
      sv.if %flag2 {
        sv.fwrite %fd, "B"
      } else {
        sv.fwrite %fd, "C"
      }
    }
  }

  hw.output
}

// CHECK-LABEL: NestedElseIfHoist
// CHECK: if (flag1)
// CHECK: else begin
// CHECK: automatic logic _and_flag2_flag4;
// CHECK: _and_flag2_flag4 = flag2 & flag4;
hw.module @NestedElseIfHoist(in %clock: i1, in %flag1 : i1, in %flag2: i1, in %flag3: i1, in %flag4 : i1, in %arg0: i32, in %arg1: i32, in %arg2: i32) {
  %fd = hw.constant 0x80000002 : i32

  sv.always posedge %clock {
    sv.if %flag1 {
      sv.fwrite %fd, "A"
    } else {
      %0 = comb.and %flag2, %flag4 : i1
      %10 = comb.or %arg0, %arg1 : i32
      sv.if %0 {
        sv.fwrite %fd, "B"
      } else {
        %1 = comb.and %flag3, %0 : i1
        %11 = comb.or %10, %arg2 : i32
        sv.if %1 {
          sv.fwrite %fd, "C"
        } else {
          sv.fwrite %fd, "D(%d)" (%11) : i32
        }
      }
    }
  }

  hw.output
}

// CHECK-LABEL: ElseIfLocations
// CHECK: if (~flag1)
// CHECK-SAME: // Flag:1:1, If:1:1
// CHECK: else if (~flag2)
// CHECK-SAME: // Flag:2:2, If:2:2
// CHECK: else if (~flag3)
// CHECK-SAME: // Flag:3:3, If:3:3
// CHECK: else
// CHECK-SAME: // If:3:3
hw.module @ElseIfLocations(in %clock: i1, in %flag1 : i1, in %flag2: i1, in %flag3: i1) {
  %fd = hw.constant 0x80000002 : i32
  %true = hw.constant 1 : i1

  sv.always posedge %clock {
    %0 = comb.xor %flag1, %true : i1 loc("Flag":1:1)
    sv.if %0 {
      sv.fwrite %fd, "A"
    } else {
      %1 = comb.xor %flag2, %true : i1 loc("Flag":2:2)
      sv.if %1 {
        sv.fwrite %fd, "B"
      } else {
        %2 = comb.xor %flag3, %true : i1 loc("Flag":3:3)
        sv.if %2 {
          sv.fwrite %fd, "C"
        } else {
          sv.fwrite %fd, "D"
        } loc("If":3:3)
      } loc("If":2:2)
    } loc("If":1:1)
  }

  hw.output
}

// CHECK-LABEL: ReuseExistingInOut
// CHECK: input {{.+}}, //
// CHECK:        [[INPUT:[:alnum:]+]], //
// CHECK: output [[OUTPUT:.+]] //
// CHECK: );
hw.module @ReuseExistingInOut(in %clock: i1, in %a: i1, out out1: i1) {
  %expr1 = comb.or %a, %a : i1
  %expr2 = comb.and %a, %a : i1

  // CHECK: wire [[WIRE1:.+]];
  // CHECK: wire [[WIRE2:.+]];
  // CHECK: var logic [[REG:.+]];
  %mywire = sv.wire : !sv.net<i1>
  %otherwire = sv.wire : !sv.net<i1>
  %myreg = sv.var : !sv.var<i1>

  // CHECK: assign [[WIRE1]] = [[INPUT]] | [[INPUT]];
  sv.assign %mywire, %expr1 : !sv.net<i1>, i1

  sv.always posedge %clock {
    // CHECK: [[REG]] <= [[WIRE1]];
    sv.passign %myreg, %expr1 : !sv.var<i1>, i1
  }

  %0 = comb.or %a, %expr2 : i1

  // CHECK: assign [[WIRE2]] = [[INPUT]] & [[INPUT]];
  sv.assign %otherwire, %expr2 : !sv.net<i1>, i1

  // CHECK: assign [[OUTPUT]] = [[INPUT]] | [[WIRE2]];
  hw.output %0 : i1
}

// CHECK-LABEL: ProhibitReuseOfExistingInOut
hw.module @ProhibitReuseOfExistingInOut(in %a: i1, out out1: i1) {
  // CHECK-DAG:   wire [[GEN:.+]] = a | a;
  // CHECK-DAG:   wire mywire;
  // CHECK:       `ifdef FOO
  // CHECK-NEXT:    assign mywire = [[GEN]];
  // CHECK-NEXT: `endif
  // CHECK-NEXT: assign out1 = [[GEN]];
  %0 = comb.or %a, %a : i1
  %mywire = sv.wire  : !sv.net<i1>
  sv.ifdef @FOO {
    sv.assign %mywire, %0 : !sv.net<i1>, i1
  }
  hw.output %0 : i1
}

// See https://github.com/verilator/verilator/issues/3405.
// CHECK-LABEL: Verilator3405
// CHECK-DAG: wire [[GEN0:.+]] =
// CHECK-DAG-NEXT: {{.+}} | {{.+}} | {{.+}}
// CHECK-DAG: wire [[GEN1:.+]] =
// CHECK-DAG-NEXT: {{.+}} | {{.+}} | {{.+}}

// CHECK: assign out = {[[GEN0]], [[GEN1]]}
hw.module @Verilator3405(
  in %0: i1, in %1: i1, in %2: i1, in %3: i1, in %4: i1, in %5: i1, in %6: i1, in %7: i1, in %8: i1,
  in %9: i1, in %10: i1, in %11: i1, in %12: i1, in %13: i1, in %14: i1, in %15: i1, in %16: i1,
  in %17: i1, in %18: i1, in %19: i1, in %20: i1, in %21: i1, in %22: i1,
  out out: i2) {

  %lhs = comb.or %0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10 : i1
  %rhs = comb.or %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21 : i1

  %out = comb.concat %lhs, %rhs : i1, i1

  hw.output %out : i2
}

hw.module @prohiditInline(in %a:i4, in %b:i1, in %c:i1, in %d: i4) {
  %0 = sv.var : !sv.var<i4>
  %1 = sv.var : !sv.var<i4>
  %2 = sv.var : !sv.var<i2>
  sv.always posedge %b {
    // CHECK: automatic logic [3:0][[GEN1:.+]];
    // CHECK: [[GEN2:_GEN.*]] = a;
    sv.bpassign %0, %a : !sv.var<i4>, i4
    // CHECK-NEXT: [[GEN1]] = 4'([[GEN2]] + d);
    %3 = sv.read_inout %0: !sv.var<i4>
    %add =comb.add %3, %d: i4
    %extract = comb.extract %add from 1 : (i4) -> i2
    sv.bpassign %2, %extract : !sv.var<i2>, i2
  }
}

// CHECK-LABEL: module CollectNamesOrder
hw.module @CollectNamesOrder(in %in: i1, out out: i1) {
  // CHECK: wire _GEN_0 = in | 1'h1;
  // CHECK: wire _GEN;
  %true = hw.constant true
  %0 = comb.or %in, %true : i1
  %1 = comb.or %0, %0 : i1
  %foo = sv.wire {hw.verilogName = "_GEN" } : !sv.net<i1>
  hw.output %1 : i1
}

// CHECK-LABEL: module InlineReadInout
hw.module private @InlineReadInout() {
  %c0_i32 = hw.constant 0 : i32
  %false = hw.constant false
  %r1 = sv.var  : !sv.var<i2>
  sv.initial {
    %_RANDOM = sv.var  : !sv.var<!hw.uarray<1xi32>>
    %2 = sv.array_index_inout %_RANDOM[%c0_i32] : !sv.var<!hw.uarray<1xi32>>, i32
    %RAMDOM = sv.verbatim.expr.se "`RAMDOM" : () -> i32 {symbols = []}
    sv.bpassign %2, %RAMDOM : !sv.var<i32>, i32
    %3 = sv.array_index_inout %_RANDOM[%c0_i32] : !sv.var<!hw.uarray<1xi32>>, i32
    %4 = sv.read_inout %3 : !sv.var<i32>
    // CHECK: automatic logic [31:0] _RANDOM[0:0];
    // CHECK: _RANDOM[32'h0] = `RAMDOM;
    // CHECK-NEXT: r1 = _RANDOM[32'h0][1:0];
    %5 = comb.extract %4 from 0 : (i32) -> i2
    sv.bpassign %r1, %5 : !sv.var<i2>, i2
  }
}

// CHECK-LABEL: module Dollar
hw.module private @Dollar(in %cond: i1) {
  sv.initial {
    // CHECK:      _$a:
    // CHECK-NEXT: a$:
    sv.cover %cond, immediate label "$a"
    sv.cover %cond, immediate label "a$"
  }
}

// CHECK-LABEL: IndexPartSelectInoutArray
hw.module @IndexPartSelectInoutArray(in %a: !hw.array<2xi1>, in %c: i1, in %d: i1) {
  %c0_i2 = hw.constant 0 : i2
  %r1 = sv.var  : !sv.var<!hw.array<3xi1>>
  sv.always posedge %d {
    // CHECK: r1[2'h0 +: 2] <= a;
    %1 = sv.indexed_part_select_inout %r1[%c0_i2 : 2] : !sv.var<!hw.array<3xi1>>, i2
    sv.passign %1, %a : !sv.var<!hw.array<2xi1>>, !hw.array<2xi1>
  }
  hw.output
}

hw.module @IndexPartSelect(out a : i3) {
  // CHECK-LABEL: module IndexPartSelect(
  // CHECK: wire [17:0] _GEN = 18'h3;
  // CHECK-NEXT: assign a = _GEN[4'h3 +: 3];
  %c3_i3 = hw.constant 3 : i4
  %c3_i18 = hw.constant 3 : i18
  %c = sv.indexed_part_select %c3_i18[%c3_i3 : 3] : i18,i4
  hw.output %c : i3
}

// Functions.
sv.func private @function_declare1(in %in_0 : i2, out out_0: i2, in %in_1 : i2, out out_1 : i1)
sv.func private @function_declare2(in %in_0 : i2, in %in_1 : i2, out out_0 : i1 {sv.func.explicitly_returned})
sv.func private @function_declare3(in %in_0 : i2, out out_0 : i2, out out_1 : i1 {sv.func.explicitly_returned})
sv.func private @function_declare4(in %in: i1, in %in_0 : i8, in %in_1 : i16, in %in_2: i32, in %in_3: i64, in %in_4: i128,
                                   in %in_5: !hw.struct<a: !hw.array<2x!hw.array<2xi32>>, b: i64>,
                                   in %in_6: !hw.uarray<2xi64>)

// CHECK-LABEL: func_call
hw.module @func_call(in %in_0 : i2, in %in_1 : i2, in %in_2: i1, out out: i1) {
  %fd = hw.constant 0x80000002 : i32
  // CHECK:      wire        _function_declare2_0;
  // CHECK-NEXT: logic [1:0] _function_declare3_0;
  // CHECK-NEXT: logic       _function_declare3_1;
  // CHECK-NEXT: logic [1:0] _function_declare1_0;
  // CHECK-NEXT: logic       _function_declare1_1;
  // CHECK-NEXT: assign _function_declare2_0 = function_declare2(in_0, in_1);
  %u1 = sv.func.call @function_declare2 (%in_0, %in_1) : (i2, i2) -> i1
  // CHECK:      initial begin
  // CHECK-NEXT:  function_declare1(in_0, _function_declare1_0, in_1, _function_declare1_1);
  // CHECK-NEXT:  _function_declare3_1 = function_declare3(in_0, _function_declare3_0);
  // CHECK-NEXT:  $fwrite(32'h80000002, "%x %x %x %x\n", _function_declare1_0, _function_declare1_1,
  // CHECK-NEXT:          _function_declare3_0, _function_declare3_1);
  // CHECK-NEXT: end
  sv.initial {
    %v1, %v2 = sv.func.call.procedural @function_declare1 (%in_0, %in_1) : (i2, i2) -> (i2, i1)
    %v3, %v4 = sv.func.call.procedural @function_declare3 (%in_0, %in_1) : (i2, i2) -> (i2, i1)
    sv.fwrite %fd, "%x %x %x %x\n"(%v1, %v2, %v3, %v4) : i2, i1, i2, i1
  }
  hw.output %u1: i1
}

// CHECK-LABEL: function automatic logic func_def(
// CHECK-NEXT:    input  bit [1:0] in_0,
// CHECK-NEXT:    output bit out_0,
// CHECK-NEXT:    input  bit [1:0] in_1
// CHECK-NEXT:  );
// CHECK-EMPTY:
// CHECK-NEXT:    logic [1:0] _add_in_0_in_1 = 2'(in_0 + in_1);
// CHECK-NEXT:    out_0 = _add_in_0_in_1[0];
// CHECK-NEXT:    func_def = _add_in_0_in_1[1];
// CHECK-NEXT:  endfunction
sv.func @func_def(in %in_0 : i2, out out_0: i1, in %in_1: i2, out out_1 : i1 {sv.func.explicitly_returned}) {
  %add = comb.add %in_0, %in_1: i2
  %v0 =  comb.extract %add from 0 : (i2) -> i1
  %v1 =  comb.extract %add from 1 : (i2) -> i1
  sv.return %v0, %v1: i1, i1
}

// CHECK-LABEL: function automatic logic [31:0] recurse_add(
// CHECK-NEXT:   input int n
// CHECK-NEXT: );
// CHECK-EMPTY:
// CHECK-NEXT:   logic           [31:0] _recurse_add_0;
// CHECK-NEXT:   logic           [31:0] result;
// CHECK-NEXT:   if (n <= 32'h1)
// CHECK-NEXT:     result = n;
// CHECK-NEXT:   else begin
// CHECK-NEXT:     _recurse_add_0 = recurse_add(32'(n - 32'h1));
// CHECK-NEXT:     result = 32'(n + _recurse_add_0);
// CHECK-NEXT:   end
// CHECK-NEXT:   recurse_add = result
// CHECK-NEXT: endfunction
sv.func @recurse_add(in %n : i32, out out : i32 {sv.func.explicitly_returned}) {
  %one = hw.constant 1 : i32
  %cond = comb.icmp bin ule %n, %one: i32
  %result = sv.var : !sv.var<i32>
  sv.if %cond {
    sv.bpassign %result, %n : !sv.var<i32>, i32
  } else {
    %n1 = comb.sub %n, %one: i32
    %v = sv.func.call.procedural @recurse_add(%n1) : (i32) -> i32
    %add = comb.add %n, %v: i32
    sv.bpassign %result, %add : !sv.var<i32>, i32
  }
  %read = sv.read_inout %result: !sv.var<i32>
  sv.return %read : i32
}

// Emit DPI import.

// CHECK-LABEL: import "DPI-C" context linkage_name = function void function_declare1(
// CHECK-NEXT:    input bit [1:0] in_0,
// CHECK-NEXT:                    out_0,
// CHECK-NEXT:                    in_1,
// CHECK-NEXT:    output bit      out_1
// CHECK-NEXT: );
sv.func.dpi.import linkage "linkage_name" @function_declare1

// CHECK-LABEL: import "DPI-C" context function bit function_declare2(
// CHECK-NEXT:    input bit [1:0] in_0,
// CHECK-NEXT:                    in_1
// CHECK-NEXT: );
sv.func.dpi.import @function_declare2

// CHECK-LABEL: import "DPI-C" context function void function_declare4(
// CHECK-NEXT:   input bit         in,
// CHECK-NEXT:   input byte        in_0,
// CHECK-NEXT:   input shortint    in_1,
// CHECK-NEXT:   input int         in_2,
// CHECK-NEXT:   input longint     in_3,
// CHECK-NEXT:   input bit [127:0] in_4
// CHECK-NEXT:   input struct packed {bit [1:0][1:0][31:0] a; longint b; } in_5
// CHECK-NEXT:   input longint in_6[0:1]
// CHECK-NEXT: );
sv.func.dpi.import @function_declare4

sv.func private @open_array(in %array : !sv.open_uarray<i8>)
// CHECK-LABEL: import "DPI-C" context function void open_array
// CHECK-NEXT:  input byte array[]
sv.func.dpi.import @open_array

// CHECK-LABEL: test_open_array
// CHECK: wire [7:0] _GEN[0:1];
// CHECK-NEXT: assign _GEN = '{in_0, in_1};
// CHECK-NEXT: always @(posedge clock)
// CHECK-NEXT:   open_array(_GEN);
hw.module @test_open_array(in %clock : i1, in %in_0 : i8, in %in_1 : i8) {
  %0 = sv.unpacked_array_create %in_1, %in_0 : (i8, i8) -> !hw.uarray<2xi8>
  %1 = sv.unpacked_open_array_cast %0 : (!hw.uarray<2xi8>) -> !sv.open_uarray<i8>
  sv.always posedge %clock {
    sv.func.call.procedural @open_array(%1) : (!sv.open_uarray<i8>) -> ()
  }
}

sv.macro.decl @FOO
sv.macro.decl @BAR

// CHECK-LABEL: module ConditionalComments(
hw.module @ConditionalComments() {
  sv.ifdef @FOO  {             // CHECK-NEXT: `ifdef FOO
    sv.verbatim "`define FOO_A" // CHECK-NEXT:   `define FOO_A
  } else  {                     // CHECK-NEXT: `else  // FOO
    sv.verbatim "`define FOO_B" // CHECK-NEXT:   `define FOO_B
  }                             // CHECK-NEXT: `endif // FOO

  sv.ifdef @BAR  {             // CHECK-NEXT: `ifndef BAR
  } else  {
    sv.verbatim "`define X"     // CHECK-NEXT:   `define X
  }                             // CHECK-NEXT: `endif // not def BAR
}

sv.macro.decl @RANDOM
sv.macro.decl @PRINTF_COND_
sv.macro.decl @INIT_RANDOM

// CHECK-LABEL: module ForStatement
hw.module @ForStatement(in %a: i5) {
  %_RANDOM = sv.var : !sv.var<!hw.uarray<3xi32>>
  sv.initial {
    %c-2_i2 = hw.constant -2 : i2
    %c1_i2 = hw.constant 1 : i2
    %c-1_i2 = hw.constant -1 : i2
    %c0_i2 = hw.constant 0 : i2
    // CHECK:      for (logic [1:0] i = 2'h0; i < 2'h3; i += 2'h1) begin
    // CHECK-NEXT:   _RANDOM[i] = `RANDOM;
    // CHECK-NEXT: end
    sv.for %i = %c0_i2 to %c-1_i2 step %c1_i2 : i2 {
      %RANDOM = sv.macro.ref.expr.se @RANDOM() : ()->i32
      %index = sv.array_index_inout %_RANDOM[%i] : !sv.var<!hw.uarray<3xi32>>, i2
      sv.bpassign %index, %RANDOM : !sv.var<i32>, i32
    }
  }
}

// CHECK-LABEL: module intrinsic
hw.module @intrinsic(in %clk: i1, out io1: i1, out io2: i1, out io3: i1, out io4: i5) {
  // CHECK: wire [4:0] [[tmp:.*]];

  %x_i1 = sv.constantX : i1
  %0 = comb.icmp bin ceq %clk, %x_i1 : i1
  // CHECK: assign io1 = clk === 1'bx

  %1 = sv.constantStr "foo"
  %2 = sv.system "test$plusargs"(%1) : (!sv.string) -> i1
  // CHECK: assign io2 = $test$plusargs("foo")

  %_pargs = sv.wire  : !sv.net<i5>
  %3 = sv.read_inout %_pargs : !sv.net<i5>
  %4 = sv.system "value$plusargs"(%1, %_pargs) : (!sv.string, !sv.net<i5>) -> i1
  // CHECK: assign io3 = $value$plusargs("foo", [[tmp]])
  // CHECK: assign io4 = [[tmp]]

  hw.output %0, %2, %4, %3 : i1, i1, i1, i5
}

// CHECK-LABEL: module sformatf
hw.module @sformatf(in %a: i1, out o: i1) {
  // CHECK: assign o = $test$plusargs($sformatf("test%d", a))
  %0 = sv.sformatf "test%d" (%a) : i1
  %1 = sv.system "test$plusargs"(%0) : (!sv.string) -> i1

  hw.output %1 : i1
}

// CHECK-LABEL: module concat_str
hw.module @concat_str(out o: i1) {
  %foo = sv.constantStr "foo"
  %bar = sv.constantStr "bar"
  %baz = sv.constantStr "baz"
  %cat = sv.concat_str (%foo, %bar, %baz) : !sv.string
  // CHECK: assign o = $test$plusargs({"foo", "bar", "baz"})
  %0 = sv.system "test$plusargs"(%cat) : (!sv.string) -> i1
  hw.output %0 : i1
}

hw.module @bindInMod() {
  sv.bind #hw.innerNameRef<@remoteInstDut::@bindInst>
  sv.bind #hw.innerNameRef<@remoteInstDut::@bindInst3>
}

// CHECK-LABEL: module bindInMod();
// CHECK-NEXT:   bind remoteInstDut extInst a1 (
// CHECK-NEXT:   ._h (mywire),
// CHECK-NEXT:   ._i (myreg),
// CHECK-NEXT:   ._j (j),
// CHECK-NEXT:   ._k (1'h1)
// CHECK-NEXT: //._z (z)
// CHECK-NEXT: );
// CHECK-NEXT:  bind remoteInstDut extInst2 signed_1 (
// CHECK-NEXT:    .signed_0 (signed_0),
// CHECK-NEXT:    ._i       (output_0),
// CHECK-NEXT:    ._j       (j),
// CHECK-NEXT:    ._k       (1'h1)
// CHECK: endmodule

sv.macro.error
sv.macro.error "my message xxx yyy"
// CHECK: `_ERROR
// CHECK: `_ERROR_my_message_xxx_yyy

hw.module @MacroExample() {
  sv.macro.error "inside macro example"
}
// CHECK-LABEL: module MacroExample
// CHECK: `_ERROR_inside_macro_example

// CHECK-LABEL: module write_task_test(
// CHECK:      always_ff @(posedge clock) begin
// CHECK-NEXT:   $write("stdout");
// CHECK-NEXT:   $write("%d", 32'h2A);
// CHECK-NEXT:   $write("%d %d", 32'h80000001, 32'h80000002);
// CHECK-NEXT: end
hw.module @write_task_test(in %clock : i1) {
  sv.alwaysff(posedge %clock) {
    %c0 = hw.constant 42 : i32
    %c1 = hw.constant 0x80000001 : i32
    %c2 = hw.constant 0x80000002 : i32
    sv.write "stdout"
    sv.write "%d"(%c0) : i32
    sv.write "%d %d"(%c1, %c2) : i32, i32
  }
}

// CHECK-LABEL: module fwrite_task_test(
// CHECK:      always_ff @(posedge clock) begin
// CHECK-NEXT:   $fwrite(32'h80000001, "stdout");
// CHECK-NEXT:   $fwrite(32'h80000002, "stderr once");
// CHECK-NEXT:   $fwrite(32'h80000002, "stderr twice");
// CHECK-NEXT:   $fwrite(32'h80000002, "direct fd");
// CHECK-NEXT: end
hw.module @fwrite_task_test(in %clock : i1) {
  sv.alwaysff(posedge %clock) {
    %fd_stdout = hw.constant 0x80000001 : i32
    %fd_stderr = hw.constant 0x80000002 : i32
    sv.fwrite %fd_stdout, "stdout"
    sv.fwrite %fd_stderr, "stderr once"
    sv.fwrite %fd_stderr, "stderr twice"
    %fd_direct = hw.constant 0x80000002 : i32
    sv.fwrite %fd_direct, "direct fd"
  }
}

sv.bind <@wait_order::@baz>

// CHECK-LABEL: bind wait_order_0 XMRRef_Baz baz (
// CHECK-NEXT:    .a (wait_order_0.bar.new_0)
// CHECK-NEXT:    .b (wait_order_0.baz.x.y.z[42])
// CHECK-NEXT:  );

sv.bind #hw.innerNameRef<@remoteInstDut::@bindInst2>

// CHECK-LABEL: bind remoteInstDut extInst a2 (
// CHECK-NEXT:   ._h (mywire),
// CHECK-NEXT:   ._i (myreg),
// CHECK-NEXT:   ._j (j),
// CHECK-NEXT:   ._k (1'h1)
// CHECK-NEXT: //._z (z)
// CHECK-NEXT: );

// Regression test for a bug where bind emission would not use sanitized names.
hw.module @NastyPortParent() {
  %false = hw.constant false
  %0 = hw.instance "foo" sym @foo @NastyPort(".lots$of.dots": %false: i1) -> (".more.dots": i1) {doNotPrint}
}
hw.module @NastyPort(in %.lots$of.dots: i1, out ".more.dots": i1) {
  %false = hw.constant false
  hw.output %false : i1
}
sv.bind #hw.innerNameRef<@NastyPortParent::@foo>
// CHECK-LABEL: bind NastyPortParent NastyPort foo (
// CHECK-NEXT:    ._lots$of_dots (1'h0)
// CHECK-NEXT:    ._more_dots     (/* unused */)
// CHECK-NEXT:  );

sv.bind #hw.innerNameRef<@InlineBind::@foo1>
sv.bind #hw.innerNameRef<@InlineBind::@foo2>
// CHECK-LABEL: bind InlineBind ExtModule ext1 (
// CHECK-NEXT:    .in  (8'(a_in + _GEN))
// CHECK-NEXT:    .out (_ext1_out)
// CHECK-NEXT:  );
// CHECK-LABEL: bind InlineBind ExtModule ext2 (
// CHECK-NEXT:    .in  (_ext1_out)
// CHECK-NEXT:    .out (wire_0)
// CHECK-NEXT:  );

// CHECK-LABEL:  hw.module @issue595
// CHECK:     sv.wire  {hw.verilogName = "_GEN"} : !sv.net<i32>

// CHECK-LABEL: hw.module @extInst2
// CHECK-SAME: (in %signed : i1 {hw.verilogName = "signed_0"}

// CHECK-LABEL:  hw.module @remoteInstDut
// CHECK:    %signed = sv.wire  {hw.verilogName = "signed_0"} : !sv.net<i1>
// CHECK:    %output = sv.var  {hw.verilogName = "output_0"} : !sv.var<i1>
