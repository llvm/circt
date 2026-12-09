//===- PIROps.td - Property IR dialect operations ----------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_PIR_PIROPS_TD
#define CIRCT_DIALECT_PIR_PIROPS_TD

include "circt/Dialect/HW/HWTypes.td"
include "circt/Dialect/PIR/PIRDialect.td"
include "circt/Dialect/PIR/PIRTypes.td"
include "circt/Dialect/PIR/PIREnums.td"
include "circt/Dialect/Seq/SeqTypes.td"
include "circt/Dialect/HW/HWEnums.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpAsmInterface.td"
include "mlir/IR/PatternBase.td"
include "mlir/IR/RegionKindInterface.td"
include "mlir/IR/SymbolInterfaces.td"

class PIROp<string mnemonic, list<Trait> traits = []> :
  Op<PIRDialect, mnemonic, traits>;

class PIRInnerOp<string mnemonic, list<Trait> traits = []> : 
  PIROp<mnemonic, traits # [HasParent<"pir::CellOp">]>;

//===----------------------------------------------------------------------===//
// Top-level operations
//===----------------------------------------------------------------------===//

def CellOp : PIROp<"cell", [
  IsolatedFromAbove,
  NoRegionArguments,
  NoTerminator,
  RegionKindInterface,
  SingleBlock,
  SymbolName, 
  SymbolVisibility, 
  Symbol
]> {
  let summary = "PIR Wrapper Cell for Properties and Sequences.";
  let description = [{
    Wrapper cell which encapsulates all of the logic related to a specific 
    property or sequence. This allows PIR properties to be both well contained 
    and exist within any other dialect. When interoperating with Yosys, the 
    contents of a cell will be the only information shared with Yosys infrastructure.
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    DictionaryAttr:$parameters
  );
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "$sym_name $parameters attr-dict-with-keyword $body";
  let extraClassDeclaration = [{
    static RegionKind getRegionKind(unsigned index) {
      return RegionKind::Graph;
    }
  }];
}

def InputOp : PIRInnerOp<"input", [
  DeclareOpInterfaceMethods<OpAsmOpInterface, ["getAsmResultNames"]>,
  SameVariadicResultSize
]> {
  let summary = "Defines the inputs to a PIR Cell.";
  let description = [{
    Defines the inputs to a PIR Cell as a single variadic symbolic value.
    This can of course also be used to model non-determinism or `ANY_SEQ` 
    macros from YOSYS produced SystemVerilog into CIRCT, e.g.
    ```mlir
    pir.cell @prop1 {
      %a, %b, %c = pir.input : i1, i8, i8
    }
    ```
    In the example above, the inputs `a`, `b`, and `c` can then be used to 
    reference signals from the surrounding design in a manner that allows 
    the logic of the property to remain isolated from the logic of the design 
    under verification (DUV).
  }];

  let arguments = (ins StrArrayAttr:$names);
  let results = (outs Variadic<AnyType>:$results);
  let assemblyFormat = "`` custom<ImplicitSSANames>($names) attr-dict `:` type($results)";
}

//===----------------------------------------------------------------------===//
// Assertions
//===----------------------------------------------------------------------===//

class AssertPropertyLikeOp<string mnemonic, list<Trait> traits = []> : 
  PIRInnerOp<mnemonic, traits # [AttrSizedOperandSegments]> {

  let arguments = (ins 
    PIRClockedPropertyType:$property,
    UnitAttr:$isStrong,
    UnitAttr:$isInitial,
    Optional<I1>:$disable,
    Optional<I1>:$enable
  );
  let assemblyFormat = [{
    $property (`strong` $isStrong^)? (`initial` $isInitial^)? (`disable` `iff` $disable^)? (`on` $enable^)? attr-dict `:` type($property)
  }];

  let hasCanonicalizer = true;
}

def AssertPropertyOp : AssertPropertyLikeOp<"assert_property"> {
  let summary = "Assert that a Property IR property holds.";
  let description = [{
    Concurrent assertion that checks if the current property holds.
    This only accepts clocked properties, thus all other types must 
    be explicitly casted to a clocked property, using an appropriate type 
    conversion operation, before they can be asserted. By default these 
    properties are considered weak, unless `strong` is specified, and are 
    checked under an `always` scope, unless `initial` is specified.
  }];
}

def AssumePropertyOp : AssertPropertyLikeOp<"assume_property"> {
  let summary = "Assumes that a Property IR property holds.";
  let description = [{
    Concurrent assumption that checks if the current property holds.
    This only accepts clocked properties, thus all other types must 
    be explicitly casted to a clocked property, using an appropriate type 
    conversion operation, before they can be assumed. By default these 
    properties are considered weak, unless `strong` is specified, and are 
    checked under an `always` scope, unless `initial` is specified.
    Concurrent assumptions are treated alongside assertions without directly 
    impacting their timing. As such if an assumption turns out to not hold, then 
    ongoing assertions that depend on it will be disabled as the assumed property 
    terminates.
  }];
}

class CoverPropertyLikeOp<string mnemonic, list<Trait> traits = []> : 
  PIRInnerOp<mnemonic, traits # [AttrSizedOperandSegments]> {

  let arguments = (ins 
    PIRClockedPropertyType:$property,
    UnitAttr:$isWeak,
    UnitAttr:$isInitial,
    Optional<I1>:$disable,
    Optional<I1>:$enable
  );
  let assemblyFormat = [{
    $property (`weak` $isWeak^)? (`initial` $isInitial^)? (`disable` `iff` $disable^)? (`on` $enable^)? attr-dict `:` type($property)
  }];

  let hasCanonicalizer = true;
}

def RestrictOp : CoverPropertyLikeOp<"restrict"> {
  let summary = "Restricts the input space checked for a given property.";
  let description = [{
    Similarly to Assumptions, restrictions allow for a property's input space to be 
    constrained. They differ mainly in simulation semantics, where an assumption must 
    be checked before it is applied, a restriction is just applied regardless of its 
    validity. By default these properties are considered strong, unless `weak` is specified, 
    and are checked under an `always` scope, unless `initial` is specified.
    Restrict is identical to assume in the context of formal verification.
  }];
}

def CoverPropertyOp : CoverPropertyLikeOp<"cover_property"> {
  let summary = "Cover-point that tracks how often a property holds.";
  let description = [{
    Tracks how often a concurrent property holds. By default these properties are 
    considered strong, unless `weak` is specified, and are checked under an `always` scope, 
    unless `initial` is specified.. Will yield a coverage report in the end. 
    Mostly makes sense in the context of finite traces, e.g. simulation.
  }];
}

//===----------------------------------------------------------------------===//
// Type Conversions
//===----------------------------------------------------------------------===//

class ConversionOp<string mnemonic, list<Trait> traits = []> :
  PIRInnerOp<mnemonic, traits # [Pure]> {
    let assemblyFormat = [{
      $input attr-dict
    }];
}

def BoolToClockedSeqOp : ConversionOp<"bool_to_clocked_seq"> {
  let summary = "Convert a Boolean expression to a clocked sequence of length 1.";
  let description = [{
    Converts a Boolean expression to a clocked sequence of length 1. 
    In SystemVerilog, there exists no equivalent operator because this happens implicitly 
    by using a Boolean expression in a sequence context. This uses the global clock.
  }];

  let arguments = (
    ins I1:$input
  );
  let results = (
    outs PIRClockedSequenceType:$output
  );
}

def SeqToClockedSeqOp : ConversionOp<"seq_to_clocked_seq"> {
  let summary = "Convert a simple sequence into a clocked sequence.";
  let description = [{
    Convert a simple sequence into a clocked sequence that uses the global clock. 
    Then it can be used as a parameter for assertions. Note that it is not possible 
    to change the clock that is used by the resulting clocked sequence.
  }];

  let arguments = (
    ins PIRSequenceType:$input
  );
  let results = (
    outs PIRClockedSequenceType:$output
  );
}

def BoolToClockedPropOp : ConversionOp<"bool_to_clocked_prop"> {
  let summary = "Convert a Boolean expression to a clocked property of length 1.";
  let description = [{
    Converts a Boolean expression directly to a sequence property.
    Note that sequence properties must not admit empty matches.
  }];

  let arguments = (
    ins I1:$input
  );
  let results = (
    outs PIRClockedPropertyType:$output
  );
}

def ClockedSeqToClockedPropOp : ConversionOp<"clocked_seq_to_clocked_prop"> {
  let summary = "Converts a clocked sequence to sequence property.";
  let description = [{
    Converts a clocked sequence to sequence property using the same clock. 
  }];

  let arguments = (
    ins 
    PIRClockedSequenceType:$input,
    UnitAttr:$isStrong
  );
  let results = (
    outs PIRClockedPropertyType:$output
  );

  let hasCanonicalizeMethod = 1;
}


//===----------------------------------------------------------------------===//
// Clocking
//===----------------------------------------------------------------------===//

def ClockedOp : PIRInnerOp<"clocked", [
  Pure, 
  InferTypeOpInterface, 
  DeclareOpInterfaceMethods<InferTypeOpInterface>
]> {
  let summary = "Specify the clock of a clocked operation.";
  let description = [{
    Specifies the clock for a given clocked sequence or clocked property.
    Note that these must be converted into a "clocked" type before being given 
    a specific clock.
  }];

  let arguments = (ins
    AnyClockType: $clock, 
    PIRAnyClockedType:$input
  );

  let results = (outs
    PIRAnyClockedType:$output
  );

  let assemblyFormat = [{
    $clock `,` $input attr-dict `:` qualified(type($clock)) `,` qualified(type($input))
  }];
}

def GlobalClockSampleOp : PIRInnerOp<"gclk_sample", [Pure]> {
  let summary = "Samples the input with respect to the global clock.";
  let description = [{
    Samples a given input signal with respect to the global clock on a given 
    clock edge. This is useful when encoding other clocks through their relation to the 
    global clock.

    Additionally, the two arguments of this operation are used to represent 
    clocks that might have undefined traces, i.e. moments where the clocks 
    evaluate to either `x` or `z`. 
    These arguments are used as follows: 
    
      operand[0] | operand[1] | result
      ----------------------------------
            0    |     1      |    0
            1    |     1      |    1
            0    |     0      |    z
            1    |     0      |    x

    Operand[0] is referred to as "clock_value" as it carries the value of the 
    clock, while operand[1] is referred to as "clock_defined" as it specifies 
    whether the clock is currently in an undefined state.

    Clock_defined can be omitted, in which case it is interpreted as a constant 1.
  }];

  let arguments = (ins
    EventControlAttr:$edge,
    I1:$clockValue,
    Optional<I1>:$clockDefined
  );

  let results = (outs
    I1:$result
  );

  let assemblyFormat = [{
    $edge $clockValue (`,` $clockDefined^)? attr-dict
  }];
}

def GlobalClockFutureOp : PIRInnerOp <"gclk_future", [Pure]> {
  let summary = "Samples the value of the input at the next gobal time step.";
  let description = [{
    Samples the value of the input at the next gobal time step.
    This allows us e.g. to model any clock in terms of the global clock.
    Note that the three other global clock sampling methods can also be modeled using 
    future sampling as follows:
    ```mlir
    %res = pir.glck_sample posedge %clk_v, %clk_d : i1 
    
    // is equivalent to:

    %0 = comb.and bin %clk_v, %clk_d : i1
    %true = hw.constant true
    %1 = comb.xor bin %0, %true : i1
    %2 = pir.gclk_future %0 : i1
    %res = comb.and bin %2, %1 : i1

    // -----

    %res = pir.glck_sample negedge %clk_v, %clk_d : i1 
    
    // is equivalent to:

    %true = hw.constant true
    %n_clk_v = comb.xor bin %clk_v, %true : i1
    %0 = comb.and bin %n_clk_v, %clk_d : i1
    %1 = comb.xor bin %0, %true : i1
    %2 = pir.gclk_future %0 : i1
    %res = comb.and bin %2, %1 : i1

    // -----

    %res = pir.glck_sample edge %clk_v, %clk_d : i1 
    
    // is equivalent to:

    %f0 = gclk_future %clk_v : i1
    %f1 = gclk_future %clk_d : i1
    %0 = comb.xor bin %clk_v, %f0 : i1
    %1 = comb.xow bin %clk_d, %1 : i1
    %res = comb.or bin %0, %1 : i1
    ```  
  }];

  let arguments = (ins
    I1:$input
  );

  let results = (outs
    I1:$result
  );

  let assemblyFormat = [{
    $input attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// Boolean Primitive
//===----------------------------------------------------------------------===//

def InitialOp : PIRInnerOp<"initial", [Pure]> {
  let summary = "A signal that is only high on the first clock cycle.";
  let description = [{
    Primitive op that defines a special signal that is only high on the first 
    time step of either the global clock or any other clock that is associated 
    with it.
  }];

  let results = (outs
    I1:$result
  );

  let assemblyFormat = [{ attr-dict }];
}

class BoolRepeatLikeOp<string mnemonic, list<Trait> traits = []> :
  PIRInnerOp<mnemonic, traits # [Pure]> {
    let arguments = (ins
    I1:$input,
    I64Attr:$base, 
    OptionalAttr<I64Attr>:$more
  );

  let results = (outs
    PIRClockedSequenceType:$result
  );

  let assemblyFormat = [{
    `[` $base  (`:``+` $more^)? `]` $input attr-dict
  }];
}

def GotoRepeatOp: BoolRepeatLikeOp<"goto_repeat"> {
  let summary = "Repeats a given boolean input a number of times, where the last must hold.";
  let description = [{
    A boolean expression is repeated a given number of times defined by a, 
    possibly unbouded, inclusive range [m:n]. For this to hold, the sequence 
    must hold repeatidly between m and n times for m <= n, including the last 
    cycle. This means that the matched sequence needs to end in a time step 
    where the input expression holds, but allows for gaps in between holding timesteps. 
    This is equivalent to SystemVerilog's `goto` repetition denoted by `s [->m:n]` 
    and defined in the SystemVerilog 2023 specification §16.9.2. In order to avoid 
    needing to verify that m <= n, the bounds given here follow the logic of `m = $base` and 
    `n = $base + $more`, e.g.,

    ```
    %s = pir.input : i1

    // Equivalent to s[->42:69] in SV.
    %r0 = pir.goto_repeat[42 :+ 27] %s 
    ```
  }];
}

def NonConsecutiveRepeatOp: BoolRepeatLikeOp<"non_consecutive_repeat"> {
  let summary = "Repeats a given boolean input a number of times, where the last must hold.";
  let description = [{
    A boolean expression is repeated a given number of times defined by a, 
    possibly unbouded, inclusive range [m:n]. For this to hold, the sequence 
    must hold repeatidly between m and n times for m <= n, including the last 
    cycle. This means that the matched sequence allows for gaps in between holding timesteps,
    and may end with a gap. This is equivalent to SystemVerilog's `goto` repetition 
    denoted by `s [->m:n]` and defined in the SystemVerilog 2023 specification §16.9.2. 
    In order to avoid needing to verify that m <= n, the bounds given here follow 
    the logic of `m = $base` and `n = $base + $more`, e.g.,

    ```
    %s = pir.input : i1

    // Equivalent to s[->42:69] in SV.
    %r0 = pir.non_consecutive_repeat[42 :+ 27] %s 
    ```
  }];
}

//===----------------------------------------------------------------------===//
// Simple (and clocked) Sequences
//===----------------------------------------------------------------------===//

/// Operations that accept both clocked and simple properties/sequences
/// as their inputs.
class PIRAnyClockingOp<string mnemonic, list<Trait> traits = []> : 
  PIRInnerOp<mnemonic, traits # [Pure, SameOperandsAndResultType]>;

def RepeatOp : PIRAnyClockingOp<"repeat"> {
  let summary = "A sequence repeating a possibly unbounded number of times.";
  let description = [{
    A sequence, either simple or clocked, is repeated a given number of times 
    defined by a, possibly unbouded, inclusive range [m:n]. For this to hold, 
    the sequence must hold repeatidly between m and n times for m <= n. If n 
    is omitted, then the range is considered unbounded. This follows `s[*m:n]` 
    repitition from the SystemVerilog 2023 specification §16.9.2. In order to 
    avoid needing to verify that m <= n, the bounds given here follow the logic 
    of `m = $base` and `n = $base + $more`, e.g.,

    ```
    %s = pir.input : !pir.clocked_sequence

    // Equivalent to s[*42:69] in SV.
    %r0 = pir.repeat[42 :+ 27] %s : !pir.clocked_sequence
    ```
  }];

  let arguments = (ins
    PIRAnySequenceType:$input,
    I64Attr:$base, 
    OptionalAttr<I64Attr>:$more
  );

  let results = (outs
    PIRAnySequenceType:$result
  );

  let assemblyFormat = [{
    `[` $base  (`:``+` $more^)? `]` $input attr-dict `:` type($input)
  }];
}

class ConcatLikeOp<string mnemonic, list<Trait> traits = []> : 
  PIRInnerOp<mnemonic, traits # [
    Pure,
    SameTypeOperands, 
    SameOperandsAndResultType]> {

  let arguments = (ins
    Variadic<PIRAnySequenceType>:$inputs
  );

  let results = (outs
    PIRAnySequenceType:$result
  );

  let assemblyFormat = [{
    $inputs attr-dict `:` qualified(type($result))
  }];
}

def ConcatOp : ConcatLikeOp<"concat"> {
  let summary = "Non-overlapping concatenation of a series of sequences.";
  let description = [{
    Non-overlapping concatenation of a series of either clocked or simple 
    sequences, e.g.
    ```
    %s1, %s2, %s3 = pir.input : !pir.sequence

    // equivalent to `s1 ##1 s2 ##1 s3` in SV
    %c = pir.concat %s1, %s2, %s3 : !pir.sequence
    ```

    All operands must be of the same type, i.e. all must either be clocked or 
    all must be simple sequences, there can not be a mixture of both.
  }];
}

def FusionOp : ConcatLikeOp<"fusion"> {
  let summary = "Overlapping concatenation of a series of sequences.";
  let description = [{
    Overlapping concatenation of any non-zero number of argument sequences. 
    The last time step of each argument sequence coincides with the first 
    time step of the subsequent argument sequence. E.g.,
    ```
    %s1, %s2, %s3 = pir.input : !pir.sequence

    // equivalent to `s1 ##0 s2 ##0 s3` in SV
    %c = pir.concat %s1, %s2, %s3 : !pir.sequence
    ```
    All operands must be of the same type, i.e. all must either be clocked or 
    all must be simple sequences, there can not be a mixture of both.
  }];
}

def OrOp : PIRInnerOp<"or", [
    Pure,
    SameTypeOperands, 
    SameOperandsAndResultType
]> {
  let summary = "Concurrent disjunction between a series of sequences.";
  let description = [{
    Concurrent disjunction between a series of sequences.
    At least one of the argument sequences needs to match in order to produce 
    a match in a given time step. The set of matches of the sequence is the 
    union of the matches of argument sequences.

    All operands must be of the same type, i.e. all must either be clocked or 
    all must be simple sequences/properties, there can not be a mixture of both.
  }];

  let arguments = (ins
    Variadic<PIRAnyType>:$inputs
  );

  let results = (outs
    PIRAnyType:$result
  );

  let assemblyFormat = [{
    $inputs attr-dict `:` qualified(type($result))
  }];
}

def IntersectOp : ConcatLikeOp<"intersect"> {
  let summary = "Concurrent intersection between a series of sequences.";
  let description = [{
    Concurrent conjunction between a series of sequences.
    All argument sequences need to match and have the same start point and end point.

    All operands must be of the same type, i.e. all must either be clocked or 
    all must be simple sequences, there can not be a mixture of both.
  }];
}

def FirstMatchOp : PIRAnyClockingOp<"first_match"> {
  let summary = "Sequence containing only the first match of a given sequence.";
  let description = [{
    Sequence containing only the first match of a given sequence.
    Only considers the first match of an evaluation attempt of a given clocked, 
    or simple, sequence, all other matches are discarded. The first match is 
    the match with the earliest end point.
  }];

  let arguments = (ins
    PIRAnySequenceType:$input
  );

  let results = (outs
    PIRAnySequenceType:$result
  );

  let assemblyFormat = [{
    $input attr-dict `:` qualified(type($result))
  }];
}

//===----------------------------------------------------------------------===//
// Only Clocked Sequences
//===----------------------------------------------------------------------===//

def DelayOp : PIRInnerOp<"delay", [Pure]> {
  let summary = "A clocked sequence is delayed by a given number of timesteps";
  let description = [{
    A clocked sequence is delayed by a given number of timesteps
    defined by a, possibly unbouded, inclusive range [m:n]. For this to hold, 
    the sequence must have held repeatidly between m and n times before the 
    current time step. If n is omitted, then the range is considered unbounded. 
    This follows `##[*m:n] s` ranged delays from the SystemVerilog 2023 specification 
    §16.7. In order to avoid needing to verify that m <= n, the bounds given here 
    follow the logic of `m = $base` and `n = $base + $more`, e.g.,
    ```
    %s = pir.input : !pir.clocked_sequence

    // Equivalent to ##[42:69]s in SV.
    %d0 = pir.delay[42 :+ 27] %s : !pir.clocked_sequence
    ```
  }];

  let arguments = (ins
    PIRClockedSequenceType:$input,
    I64Attr:$base, 
    OptionalAttr<I64Attr>:$more
  );

  let results = (outs
    PIRClockedSequenceType:$result
  );

  let assemblyFormat = [{
    `[` $base  (`:``+` $more^)? `]` $input attr-dict
  }];
}

def AndOp : PIRInnerOp<"and", [
    Pure,
    SameTypeOperands, 
    SameOperandsAndResultType
]> {
  let summary = "Concurrent conjunction between a series of sequences/properties.";
  let description = [{
    Concurrent disjunction between a series of sequences/properties.
    All argument sequences/properties need to match and have the same start point, 
    but they may have different end points. The end point of the match is 
    the latest end point of an argument sequence.

    All operands must be of the same type.
  }];

  let arguments = (ins
    Variadic<PIRAnyPropOrClockedSeqType>:$inputs
  );

  let results = (outs
    PIRAnyPropOrClockedSeqType:$result
  );

  let assemblyFormat = [{
    $inputs attr-dict `:` qualified(type($result))
  }];
}

def ThroughoutOp: PIRInnerOp<"throughout", [Pure]> {
  let summary = "Checks that a condition holds on each timestep of a clocked sequence.";
  let description = [{
    The given boolean expression must hold on on each timestep of the given
    clocked sequence. This is equalivent to the SystemVerilog `throughout` operation 
    specified in the 2023 specification §16.9.9.
  }];

  let arguments = (ins
    I1:$condition,
    PIRClockedSequenceType:$input
  );

  let results = (outs
    PIRClockedSequenceType:$result
  );

  let assemblyFormat = [{
    $condition `in` $input attr-dict
  }];
}

def WithinOp: PIRInnerOp<"within", [Pure]> {
  let summary = "Checks that a condition sequence is a subset of an input sequence.";
  let description = [{
    The given clocked sequence must have a match in a subinterval of the given input
    clocked sequence. It may span over the complete length of that sequence.
    This is equalivent to the SystemVerilog `within` operation specified 
    in the 2023 specification §16.9.9.
  }];

  let arguments = (ins
    PIRClockedSequenceType:$condition,
    PIRClockedSequenceType:$input
  );

  let results = (outs
    PIRClockedSequenceType:$result
  );

  let assemblyFormat = [{
    $condition `in` $input attr-dict
  }];
}


//===----------------------------------------------------------------------===//
// Simple Properties (and Clocked)
//===----------------------------------------------------------------------===//

def NotOp: PIRInnerOp<"not", [
    Pure, 
    SameTypeOperands, 
    SameOperandsAndResultType
]> {
  let summary = "Negation of a given property.";
  let description = [{
    Negates a given property. In weak semantics, this means that the 
    resulting property fails on any finite sequence ending in a time 
    step in which the input holds. In strong semantics, the resulting 
    property only fails if the offending input is witnessed.
  }];

  let arguments = (ins
    PIRAnyPropertyType:$input
  );

  let results = (outs
    PIRAnyPropertyType:$result
  );

  let assemblyFormat = [{
    $input attr-dict `:` type($result)
  }];
}

def NexttimeOp: PIRInnerOp<"nexttime", [
    Pure,
    SameTypeOperands, 
    SameOperandsAndResultType
]> {
  let summary = "Checks if the input holds in a given number of cycles.";
  let description = [{
    Checks if the argument property holds <int> time steps in the future. 
    In the weak variant, the property evaluates to true if the referenced 
    time step does not exist. In the strong variant, the property evaluates 
    to false if the referenced time step does not exist. If the evaluation 
    attempt begins in between clock ticks, the evaluation is moved to the 
    next clock tick. Therefore, the integer argument 0 can be used for 
    alignment. In other words, the argument property has to hold on time 
    step `delay` + 1, beginning to count at the current time step (which 
    might have already started) for the property to evaluate to true. 
  }];

  let arguments = (ins
    UnitAttr:$isStrong,
    I64Attr:$delay,
    PIRAnyPropertyType:$input
  );

  let results = (outs
    PIRAnyPropertyType:$result
  );

  let assemblyFormat = [{
    (`strong` $isStrong^)? `[` $delay `]` $input attr-dict `:` type($result)
  }];
}

def OverlappedImplicationOp: PIRInnerOp<"overlapped_implication", [
  Pure
]> {
  let summary = "Overlapped implication between a simple sequence and simple property.";
  let description = [{
    Overlapped implication between an antecedant simple sequence and a consequent
    simple property. Witnessing the antecedant sequence triggers the evaluation of 
    the consequent property, which has to hold on the last time step of the sequence.
  }];

  let arguments = (ins
    PIRSequenceType:$antecedant,
    PIRPropertyType:$consequent
  );

  let results = (outs
    PIRPropertyType:$result
  );

  let assemblyFormat = [{
    $antecedant `,` $consequent attr-dict
  }];
}

def OverlappedFollowedByOp : PIRInnerOp<"overlapped_followed_by", [
  Pure
]> {
  let summary = "Checks if a property holds at the end of a given sequence matching.";
  let description = [{
    The followed-by property evaluates to true iff there exists at least one match 
    for the input sequence, and at the end of one of its matches, the input property holds.
    This must occur in the last time step of the sequence.
  }];

  let arguments = (ins
    PIRSequenceType:$lhs,
    PIRPropertyType:$rhs
  );

  let results = (outs
    PIRPropertyType:$result
  );

  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict
  }];
}

def UntilOp: PIRInnerOp<"until", [
    Pure,
    SameTypeOperands, 
    SameOperandsAndResultType
]> {
  let summary = "Checks that one property holds until another holds.";
  let description = [{
    Checks that the `lhs` property holds up until the point where 
    `rhs` property holds for the first time. This variant uses weak 
    semantics, i.e. if `rhs` is not witnessed, but `lhs` holds until 
    the end of the trace, then the result will hold.

    Both `lhs` and `rhs` must be the same type.
  }];

  let arguments = (ins
    PIRAnyPropertyType:$lhs,
    PIRAnyPropertyType:$rhs
  );

  let results = (outs
    PIRAnyPropertyType:$result
  );

  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict `:` qualified(type($result))
  }];
} 

def StrongUntilWithOp : PIRInnerOp<"s_until_with", [
  Pure,
  SameTypeOperands, 
  SameOperandsAndResultType
]> {
  let summary = "Checks, using `strong` overlapping semantics, that `lhs` holds until `rhs` holds.";
  let description = [{
    Checks that the `lhs` property holds up until the point where 
    `rhs` property holds for the first time after which both must hold
    for at least one cycle. More specifically, it is required that `lhs` and `rhs` 
    hold simultaneously for at least one time step before `lhs` is allowed to 
    not hold anymore. In linear temporal logic (LTL), this operator is called 
    `release`. This uses strong semantics, where `rhs` must be witnessed in order 
    for the property as a whole to evaluate to true.
  }];

  let arguments = (ins
    PIRAnyPropertyType:$lhs,
    PIRAnyPropertyType:$rhs
  );

  let results = (outs
    PIRAnyPropertyType:$result
  );

  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict `:` qualified(type($result))
  }];
}

class SimpleAbortOp<string mnemonic, list<Trait> traits = []> : 
  PIRInnerOp<mnemonic, traits # [
    Pure,
    InferTypeOpInterface, 
    DeclareOpInterfaceMethods<InferTypeOpInterface>
]> {
  let arguments = (ins
    I1:$condition,
    PIRAnyPropertyType:$input
  );

  let results = (outs
    PIRAnyPropertyType:$result
  );

  let assemblyFormat = [{
    $input `on` $condition attr-dict `:` qualified(type($input))
  }];
}

def AcceptOnOp: SimpleAbortOp<"accept"> {
  let summary = "Accepts all inputs when a given abort condition holds.";
  let description = [{
    Accepts all inputs when the given abort condition holds.
    I.e., if the abort condition evaluates to true, the abort property evaluates 
    to true as well, else, it evaluates to the evaluation result of the input.

    Unlike `disable iff` statements, abort primitives like `accept ... on` can 
    be nested and are evaluated from left to right. `Accept` operates on the level of properties, 
    affecting the result of the evaluation, whereas `disable iff` operates on the level of 
    assertions and deactivates the evaluation.

    The use of sampled value functions is permitted in abort conditions, 
    but local variables and triggered and matched are not.
  }];
}

def RejectOnOp: SimpleAbortOp<"reject"> {
  let summary = "Rejects all inputs when a given abort condition holds.";
  let description = [{
    Rejects all inputs when the given abort condition holds.
    I.e., if the abort condition evaluates to true, the abort property evaluates 
    to false, else, it evaluates to the evaluation result of the input.

    Unlike `disable iff` statements, abort primitives like `reject ... on` can 
    be nested and are evaluated from left to right. `Reject` operates on the level of properties, 
    affecting the result of the evaluation, whereas `disable iff` operates on the level of 
    assertions and deactivates the evaluation.

    The use of sampled value functions is permitted in abort conditions, 
    but local variables and triggered and matched are not.
  }];
}

//===----------------------------------------------------------------------===//
// Clocked Properties Only
//===----------------------------------------------------------------------===//

class ImplicationLikeOp<string mnemonic, list<Trait> traits = []>
  : PIRInnerOp<mnemonic, traits # [Pure]> {
  let arguments = (ins
    PIRClockedPropertyType:$antecedant,
    PIRClockedPropertyType:$consequent
  );

  let results = (outs
    PIRClockedPropertyType:$result
  );

  let assemblyFormat = [{
    $antecedant `,` $consequent attr-dict
  }];
}

def IffOp: ImplicationLikeOp<"iff"> {
  let summary = "Concurrent if and only if (<=>) logical operator.";
  let description = [{
    Concurrent logical operator that is true if and only if both argument 
    properties have the same truth value at the same time-step.
  }];
}

def ImpliesOp: ImplicationLikeOp<"implies"> {
  let summary = "Concurrent implication (->) logical operator.";
  let description = [{
    Concurrent logical operator that is true ifthe first 
    argument property is false or if the second argument 
    property is true at the same time-step. 

    Differs from the overlapping and non-overlapping implications 
    which evaluate the operands sequentially.
  }];
}

def IfOp: PIRInnerOp<"if", [Pure]> {
  let summary = "If then else operator for clocked properties.";
  let description = [{
    If then else operator for clocked properties. the property is satisfied 
    if <bool> does not hold, or if the condition holds and the first argument 
    property holds (equivalent to overlapped implication). In the case of 
    clk-prop-if-else, if the condition does not holds, additionally, the second 
    argument property must hold in order for the property to be satisfied.
  }];

  let arguments = (ins
    I1:$cond,
    PIRClockedPropertyType:$if_prop,
    Optional<PIRClockedPropertyType>:$else_prop
  );

  let results = (outs
    PIRClockedPropertyType:$result
  );

  let assemblyFormat = [{
    $cond `then` $if_prop (`else` $else_prop^)? attr-dict
  }];
}

def ClockedOverlappedImplicationOp: PIRInnerOp<"clk_overlapped_implication", [Pure]> {
  let summary = "Overlapped implication between a clocked sequence and clocked property.";
  let description = [{
    Overlapped implication between an antecedant clocked sequence and a consequent
    clocked property. Witnessing the antecedant sequence triggers the evaluation of 
    the consequent property, which has to hold on the last time step of the sequence.
  }];

  let arguments = (ins
    PIRClockedSequenceType:$antecedant,
    PIRClockedPropertyType:$consequent
  );

  let results = (outs
    PIRClockedPropertyType:$result
  );

  let assemblyFormat = [{
    $antecedant `,` $consequent attr-dict
  }];
}

def ClockedOverlappedFollowedByOp : PIRInnerOp<"clk_overlapped_followed_by", [
  Pure
]> {
  let summary = "Checks if a clocked property holds at the end of a given clocked sequence matching.";
  let description = [{
    The clocked followed-by property evaluates to true iff there exists at least one match 
    for the input clocked sequence, and at the end of one of its matches, the input clocked 
    property holds. This must occur in the last time step of the clocked sequence.
  }];

  let arguments = (ins
    PIRClockedSequenceType:$lhs,
    PIRClockedPropertyType:$rhs
  );

  let results = (outs
    PIRClockedPropertyType:$result
  );

  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict
  }];
}

def NonOverlappedImplicationOp: PIRInnerOp<"non_overlapped_implication", [Pure]> {
  let summary = "Non-Overlapped implication between a clocked sequence and clocked property.";
  let description = [{
    Non-Overlapped implication between an antecedant clocked sequence and a consequent
    clocked property. Witnessing the antecedant sequence triggers the evaluation of 
    the consequent property, which has to hold on the next time step after the last time step 
    of the sequence.
  }];

  let arguments = (ins
    PIRClockedSequenceType:$antecedant,
    PIRClockedPropertyType:$consequent
  );

  let results = (outs
    PIRClockedPropertyType:$result
  );

  let assemblyFormat = [{
    $antecedant `,` $consequent attr-dict
  }];
}

def NonOverlappedFollowedByOp : PIRInnerOp<"non_overlapped_followed_by", [
  Pure
]> {
  let summary = "Checks if a property holds at the end of a given sequence matching.";
  let description = [{
    The clocked followed-by property evaluates to true iff there exists at least one match 
    for the input clocked sequence, and at the end of one of its matches, the input clocked 
    property holds. This must occur in the time step after the last of the sequence.
  }];

  let arguments = (ins
    PIRClockedSequenceType:$lhs,
    PIRClockedPropertyType:$rhs
  );

  let results = (outs
    PIRClockedPropertyType:$result
  );

  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict
  }];
}

def UntilWithOp: PIRInnerOp<"until_with", [Pure]> {
  let summary = "Checks that `lhs` holds until `rhs` holds, in an overlapping manner.";
  let description = [{
    Checks that the `lhs` property holds up until the point where 
    `rhs` property holds for the first time after which both must hold
    for at least one cycle. More specifically, it is required that `lhs` and `rhs` 
    hold simultaneously for at least one time step before `lhs` is allowed to 
    not hold anymore. In linear temporal logic (LTL), this operator is called 
    `release`. This uses weak semantics, where the property as a whole evaluates 
    to true even if `rhs` is not witnessed, provided that `lhs` holds until the end of 
    the trace.
  }];

  let arguments = (ins
    PIRClockedPropertyType:$lhs,
    PIRClockedPropertyType:$rhs
  );

  let results = (outs
    PIRClockedPropertyType:$result
  );

  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict
  }];
} 

def StrongUntilOp: PIRInnerOp<"s_until", [Pure]> {
  let summary = "Checks, using strong semantics, that `lhs` holds until `rhs` holds.";
  let description = [{
    Checks that the `lhs` property holds up until the point where 
    `rhs` property holds for the first time. This variant uses strong 
    semantics, i.e. `rhs` must be witnessed in order for the resulting 
    property to hold. 
  }];

  let arguments = (ins
    PIRClockedPropertyType:$lhs,
    PIRClockedPropertyType:$rhs
  );

  let results = (outs
    PIRClockedPropertyType:$result
  );

  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict
  }];
} 

def AlwaysOp: PIRInnerOp<"always", [Pure]> {
  let summary = "Weak check that a given property always holds.";
  let description = [{
    The input property is checked to hold at every current or future time step, 
    if it exists. This check uses weak semantics.
  }];

  let arguments = (ins
    PIRClockedPropertyType:$input
  );

  let results = (outs
    PIRClockedPropertyType:$result
  );

  let assemblyFormat = [{
    $input attr-dict
  }];
}

def AlwaysRangedOp: PIRInnerOp<"always_ranged", [Pure]> {
  let summary = "Weak check that a given property always holds within a range.";
  let description = [{
    The input property is checked to hold at every current or future time step, 
    if it exists. This is a weak check that the property must hold at each time step in 
    the (possibly unbounded) range, if the time step exists.

    The range is described using a base and the number of elements in the range (`more`),
    e.g.,
    ```
    %cp = pir.input : !pir.clocked_property
    
    // Checks in the range 42 .. 69
    %a = pir.always_ranged[42 :+ 27] %cp
    ```
  }];

  let arguments = (ins
    PIRClockedPropertyType:$input,
    I64Attr:$base, 
    OptionalAttr<I64Attr>:$more
  );

  let results = (outs
    PIRClockedPropertyType:$result
  );

  let assemblyFormat = [{
    `[` $base  (`:``+` $more^)? `]` $input attr-dict
  }];
}

def StrongAlwaysOp: PIRInnerOp<"s_always", [Pure]> {
  let summary = "Strong check that a given property always holds.";
  let description = [{
    The input property must hold at each time step of the provided bounded range, 
    and each of these time steps has to exist. This uses strong semantics.

    The range is described using a base and the number of elements in the range (`more`),
    e.g.,
    ```
    %cp = pir.input : !pir.clocked_property
    
    // Checks in the range 42 .. 69
    %a = pir.s_always[42 :+ 27] %cp
    ```
  }];

  let arguments = (ins
    PIRClockedPropertyType:$input,
    I64Attr:$base, 
    I64Attr:$more
  );

  let results = (outs
    PIRClockedPropertyType:$result
  );

  let assemblyFormat = [{
    `[` $base `:``+` $more `]` $input attr-dict
  }];
}

def EventuallyOp: PIRInnerOp<"eventually", [Pure]> {
  let summary = "Weak check that a property will eventually hold within a bounded range.";
  let description = [{
    Weak liveness check which expects a bounded range as a parameter and requires 
    that somewhere in that range the input property holds. It evaluates to true if 
    the trace ends before the bounded range has ended, even when the property has 
    not been witnessed yet.

    The range is described using a base and the number of elements in the range (`more`),
    e.g.,
    ```
    %cp = pir.input : !pir.clocked_property
    
    // Checks in the range 42 .. 69
    %a = pir.eventually[42 :+ 27] %cp
    ```
  }];

  let arguments = (ins
    PIRClockedPropertyType:$input,
    I64Attr:$base, 
    I64Attr:$more
  );

  let results = (outs
    PIRClockedPropertyType:$result
  );

  let assemblyFormat = [{
    `[` $base `:``+` $more `]` $input attr-dict
  }];
}

def StrongEventuallyOp: PIRInnerOp<"s_eventually", [Pure]> {
  let summary = "Strong check that a property will eventually hold.";
  let description = [{
    Strong liveness check in which there must exist a current or future time step 
    where the input property holds. This only yields true if the property is 
    observed to hold before the trace ends.
  }];

  let arguments = (ins
    PIRClockedPropertyType:$input
  );

  let results = (outs
    PIRClockedPropertyType:$result
  );

  let assemblyFormat = [{
    $input attr-dict
  }];
}

def StrongEventuallyRangedOp : PIRInnerOp<"s_eventually_ranged", [Pure]> {
  let summary = "Strong check that a property will eventually hold within a range.";
  let description = [{
    Strong liveness check which expects a, possibly unbounded, range as a parameter 
    and requires that there must exist a current or future time step within the 
    (possibly unbounded) range where the input property holds.

    The range is described using a base and the number of elements in the range (`more`),
    e.g.,
    ```
    %cp = pir.input : !pir.clocked_property
    
    // Checks in the range 42 .. 69
    %a = pir.eventually[42 :+ 27] %cp
    ```
  }];

  let arguments = (ins
    PIRClockedPropertyType:$input,
    I64Attr:$base, 
    OptionalAttr<I64Attr>:$more
  );

  let results = (outs
    PIRClockedPropertyType:$result
  );

  let assemblyFormat = [{
    `[` $base (`:``+` $more^)? `]` $input attr-dict
  }];
}

class SyncAbortOp<string mnemonic, list<Trait> traits = []> : 
  PIRInnerOp<mnemonic, traits # [Pure]> {
  let arguments = (ins
    I1:$condition,
    PIRClockedPropertyType:$input
  );

  let results = (outs
    PIRClockedPropertyType:$result
  );

  let assemblyFormat = [{
    $input `on` $condition attr-dict
  }];
}

def SyncAcceptOnOp: SyncAbortOp<"sync_accept"> {
  let summary = "Accepts all inputs when a given abort condition synchronously holds.";
  let description = [{
    Accepts all inputs when the given abort condition synchronously holds.
    I.e., if the abort condition evaluates to true during a clocking event, the 
    abort property evaluates to true as well, else, it evaluates to the evaluation result 
    of the input.

    Unlike `disable iff` statements, abort primitives like `accept ... on` can 
    be nested and are evaluated from left to right. `Accept` operates on the level of properties, 
    affecting the result of the evaluation, whereas `disable iff` operates on the level of 
    assertions and deactivates the evaluation.

    The use of sampled value functions is permitted in abort conditions, 
    but local variables and triggered and matched are not.
  }];
}

def SyncRejectOnOp: SyncAbortOp<"sync_reject"> {
  let summary = "Rejects all inputs when a given abort condition synchronously holds.";
  let description = [{
    Rejects all inputs when the given abort condition synchronously holds.
    I.e., if the abort condition evaluates to true during a clocking event, the 
    abort property evaluates to false, else, it evaluates to the evaluation result 
    of the input.

    Unlike `disable iff` statements, abort primitives like `reject ... on` can 
    be nested and are evaluated from left to right. `Reject` operates on the level of properties, 
    affecting the result of the evaluation, whereas `disable iff` operates on the level of 
    assertions and deactivates the evaluation.

    The use of sampled value functions is permitted in abort conditions, 
    but local variables and triggered and matched are not.
  }];
}

#endif // CIRCT_DIALECT_PIR_PIROPS_TD
