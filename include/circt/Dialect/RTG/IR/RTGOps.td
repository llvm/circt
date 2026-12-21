//===- RTGOps.td - RTG operations --------------------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This describes the RTG MLIR operations.
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_RTG_IR_RTGOPS_TD
#define CIRCT_DIALECT_RTG_IR_RTGOPS_TD

include "mlir/IR/BuiltinTypes.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/CommonTypeConstraints.td"
include "mlir/IR/CommonAttrConstraints.td"
include "mlir/IR/Properties.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/IR/OpAsmInterface.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "circt/Dialect/RTG/IR/RTGAttributes.td"
include "circt/Dialect/RTG/IR/RTGInterfaces.td"
include "circt/Dialect/RTG/IR/RTGISAAssemblyInterfaces.td"
include "circt/Dialect/Emit/EmitOpInterfaces.td"
include "circt/Dialect/RTG/IR/RTGDialect.td"
include "circt/Dialect/RTG/IR/RTGTypes.td"
include "circt/Dialect/RTG/IR/RTGAttributes.td"

// Resource representing the RNG state. Operations that read from or write to
// the RNG state should declare effects on this resource to prevent CSE and DCE.
def RNGStateResource : Resource<"RNGStateResource">;

// Abstract resource for RTG mutable-cell memory effects.
def MutResource : Resource<"MutResource">;

// Base class for the operation in this dialect.
class RTGOp<string mnemonic, list<Trait> traits = []> :
    Op<RTGDialect, mnemonic, traits>;


def ConstantOp : RTGOp<"constant", [
  Pure,
  ConstantLike,
  DeclareOpInterfaceMethods<InferTypeOpInterface>,
  DeclareOpInterfaceMethods<OpAsmOpInterface, ["getAsmResultNames"]>,
]> {
  let summary = "create an SSA value from an attribute";
  let description = [{
    Mutable cells and continuations have identity and cannot be encoded as
    constant attributes, including as aggregate elements. Empty containers
    with these element types are allowed.
  }];

  let arguments = (ins TypedAttrInterface:$value);
  let results = (outs AnyType:$result);

  let assemblyFormat = "$value attr-dict";
  let hasFolder = 1;
  let hasVerifier = 1;
}

def StructDeclOp : RTGOp<"struct.decl", [
  DeclareOpInterfaceMethods<Symbol, ["getVisibility", "setVisibility"]>,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  SymbolName,
  HasParent<"mlir::ModuleOp">
]> {
  let summary = "declare a named struct type";
  let description = [{
    Declares a struct with an ordered list of named fields. Each field has a
    unique name and a type. A `!rtg.struct<@Name>` type refers to this
    declaration.
  }];
  let arguments = (ins SymbolNameAttr:$sym_name, StrArrayAttr:$field_names,
                        TypeArrayAttr:$field_types);
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    std::optional<unsigned> getFieldIndex(::llvm::StringRef name);
  }];
}

def VariantDeclOp : RTGOp<"variant.decl", [
  DeclareOpInterfaceMethods<Symbol, ["getVisibility", "setVisibility"]>,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  SymbolName,
  HasParent<"mlir::ModuleOp">
]> {
  let summary = "declare a nominal variant schema";
  let description = [{
    Declares a variant with an ordered list of named constructors. Each
    constructor has a unique name and a payload type. A `!rtg.variant<@Name>`
    type refers to this declaration.
  }];
  let arguments = (ins SymbolNameAttr:$sym_name,
                        StrArrayAttr:$constructor_names,
                        TypeArrayAttr:$payload_types);
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    std::optional<unsigned> getConstructorIndex(::llvm::StringRef name);
    ::mlir::Type getPayloadType(unsigned index);
  }];
}

//===- Sequence Handling Operations ---------------------------------------===//

def SequenceOp : RTGOp<"sequence", [
  IsolatedFromAbove,
  DeclareOpInterfaceMethods<Symbol, ["getVisibility", "setVisibility"]>,
  SymbolName,
  SingleBlock,
  NoTerminator,
  HasParent<"mlir::ModuleOp">,
]> {
  let summary = "a sequence of instructions";
  let description = [{
    This operation collects a sequence of instructions such that they can be
    placed as one unit. This is effectively the way to impose a constraint on
    the order and presence of some instructions.

    It is allowed to contain randomization constructs and invokations on any
    contexts. It is not allowed to create new context resources inside a
    sequence, however.

    This operation can be invoked by the `invoke` and `on_context` operations.
    It is referred to by symbol and isolated from above to ease multi-threading
    and it allows the `rtg.test` operation to be isolated-from-above to provide
    stronger top-level isolation guarantees.
  }];

  let arguments = (ins SymbolNameAttr:$sym_name,
                       TypeAttrOf<SequenceType>:$sequenceType);

  let regions = (region SizedRegion<1>:$bodyRegion);

  let hasCustomAssemblyFormat = 1;
  let hasRegionVerifier = 1;
}

def GetSequenceOp : RTGOp<"get_sequence", [
  Pure,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "create a sequence value";
  let description = [{
    This operation creates a sequence value referring to the provided sequence
    by symbol. It allows sequences to be passed around as an SSA value. For
    example, it can be inserted into a set and selected at random which is one
    of the main ways to do randomization.
  }];

  let arguments = (ins FlatSymbolRefAttr:$sequence);
  let results = (outs SequenceType:$ref);

  let assemblyFormat = "$sequence `:` qualified(type($ref)) attr-dict";
}

def RandomizeSequenceOp : RTGOp<"randomize_sequence", []> {
  let summary = "randomize the content of a sequence";
  let description = [{
    This operation takes a fully substituted sequence and randomizes its
    content. This means, no operations the returned sequence does not contain
    any randomization constructs anymore (such as random selection from sets and
    bags, or other 'randomize_sequence' operations).

    It is useful to have this operation separate from 'embed_sequence' such that
    the exact same sequence (i.e., with the same random choices taken) can be
    embedded at multiple places.
    It is also useful to have this separate from sequence substitution because
    this operation is sensitive to the context, but the substitution values for
    a sequence family might already be available in a parent sequence that is
    placed on a different context. Thus, not having it separated would mean that
    the substitution values must all be passed down as arguments to the child
    sequence instead of a a single fully substituted sequence value.
  }];

  let arguments = (ins FullySubstitutedSequenceType:$sequence);

  let results = (outs RandomizedSequenceType:$randomizedSequence);

  let assemblyFormat = "$sequence attr-dict";
}

def SubstituteSequenceOp : RTGOp<"substitute_sequence", [
  Pure,
  DeclareOpInterfaceMethods<InferTypeOpInterface>,
]> {
  let summary = "partially substitute arguments of a sequence family";
  let description = [{
    This operation substitutes the first N of the M >= N arguments of the given
    sequence family, where N is the size of provided argument substitution list.
    A new sequence (if N == M) or sequence family with M-N will be returned.
    
    Not having to deal with sequence arguments after randomly selecting a
    sequence simplifies the problem of coming up with values to pass as
    arguments, but also provides a way for the user to constrain the arguments
    at the location where they are added to a set or bag.
  }];

  let arguments = (ins SequenceType:$sequence, Variadic<AnyType>:$replacements);
  let results = (outs SequenceType:$result);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def EmbedSequenceOp : RTGOp<"embed_sequence", []> {
  let summary = "embed a sequence of instructions into another sequence";
  let description = [{
    This operation takes a fully randomized sequence and embeds it into another
    sequence or test at the position of this operation.
    In particular, this is not any kind of function call, it doesn't set up a
    stack frame, etc. It behaves as if the sequence of instructions it refers to
    were directly inlined relacing this operation.
  }];

  let arguments = (ins RandomizedSequenceType:$sequence);

  let assemblyFormat = "$sequence attr-dict";
}

def InterleaveSequencesOp : RTGOp<"interleave_sequences", [Pure]> {
  let summary = "interleave a list of sequences";
  let description = [{
    This operation takes a list of (at least one) fully randomized sequences and
    interleaves them by taking the next `batchSize` number of operations
    implementing the `InstructionOpInterface` of each sequence round-robin.

    Therefore, if only one sequence is in the list, this operation returns that
    sequence unchanged.
  }];

  let arguments = (ins Variadic<RandomizedSequenceType>:$sequences,
                       DefaultValuedAttr<I32Attr, "1">:$batchSize);

  let results = (outs RandomizedSequenceType:$interleavedSequence);

  let assemblyFormat = "$sequences (`batch` $batchSize^)? attr-dict";

  let hasVerifier = 1;
  let hasFolder = 1;
}

//===- String Operations --------------------------------------------------===//

def StringConcatOp : RTGOp<"string_concat", [Pure]> {
  let summary = "concatenate strings";
  let description = [{
    This operation concatenates a variadic number of strings into a single
    string. The operands are concatenated in order, with the first operand
    becoming the most significant bits of the result.
  }];

  let arguments = (ins Variadic<StringType>:$strings);
  let results = (outs StringType:$result);

  let assemblyFormat = "$strings attr-dict";

  let hasFolder = 1;
}

def IntFormatOp : RTGOp<"int_format", [Pure]> {
  let summary = "format an integer as a string";

  let arguments = (ins Index:$value);
  let results = (outs StringType:$result);

  let assemblyFormat = "$value attr-dict";

  let hasFolder = 1;
}

def ImmediateFormatOp : RTGOp<"immediate_format", [Pure]> {
  let summary = "convert an immediate to a string";
  let description = [{
    This operation converts an immediate value to its string representation.
    The immediate is formatted as a decimal number.
  }];

  let arguments = (ins AnySignlessInteger:$value);
  let results = (outs StringType:$result);

  let assemblyFormat = "$value `:` qualified(type($value)) attr-dict";

  let hasFolder = 1;
}

def RegisterFormatOp : RTGOp<"register_format", [Pure]> {
  let summary = "convert a register to its name as a string";
  let description = [{
    This operation converts a register to its assembly name as a string.
    The string representation is obtained from the register's assembly format.
  }];

  let arguments = (ins RegisterTypeInterface:$value);
  let results = (outs StringType:$result);

  let assemblyFormat = "$value `:` qualified(type($value)) attr-dict";

  let hasFolder = 1;
}

//===- Label Operations ---------------------------------------------------===//

def LabelUniqueDeclOp : RTGOp<"label_unique_decl", []> {
  let summary = "declares a unique label for an instruction sequence";
  let description = [{
    Declares a label that can then be placed by an `rtg.label` operation in an
    instruction sequence, passed on to sequences via their arguments, and used
    by instructions (e.g., as jump targets) by allowing ISA dialects to use them
    directly as an operand of an instruction or by casting it to a value
    representing an immediate.

    The provided 'name' value is used as a prefix for the unique label name.
  }];

  let arguments = (ins StringType:$namePrefix);
  let results = (outs Res<LabelType, "", [MemAlloc]>:$label);

  let assemblyFormat = "$namePrefix attr-dict";
}

def StringToLabelOp : RTGOp<"string_to_label", [Pure]> {
  let summary = "converts a string to a label";
  let description = [{
    This operation converts a string to a label. The label name is not uniqued
    and it is the user's responsibility to ensure that the label name is valid
    in the target assembly.
  }];

  let arguments = (ins StringType:$string);
  let results = (outs LabelType:$label);

  let assemblyFormat = "$string attr-dict";

  let hasFolder = 1;
}

def StringToASCIIArrayOp : RTGOp<"string_to_ascii_array", [Pure]> {
  let summary = "converts a string to an array of 8-bit ASCII immediates";
  let description = [{
    This operation decomposes a string into an array of 8-bit immediates, one
    per byte, in the same order as the string. No NULL terminator is appended.
  }];

  let arguments = (ins StringType:$string);
  let results = (outs ArrayTypeOf<I8>:$result);

  let assemblyFormat = "$string `:` qualified(type($result)) attr-dict";

  let hasCanonicalizeMethod = 1;
}

def LabelVisibilityAttr : I32EnumAttr<"LabelVisibility",
                                      "visibility specifiers for labels", [
  I32EnumAttrCase<"local",  0>,
  I32EnumAttrCase<"global", 1>,
  I32EnumAttrCase<"external", 2>,
]> {
  let cppNamespace = "::circt::rtg";
}

def LabelOp : RTGOp<"label", []> {
  let summary = "places a label in an instruction sequence";
  let description = [{
    Any declared label must only be placed at most once in any fully elaborated
    instruction sequence.
  }];

  let arguments = (ins LabelVisibilityAttr:$visibility, LabelType:$label);

  let assemblyFormat = "$visibility $label attr-dict";
}

//===- Context Operations -------------------------------------------------===//

def OnContextOp : RTGOp<"on_context", []> {
  let summary = "places a sequence on a context";
  let description = [{
    This operation takes a context and a fully substituted, but not yet
    randomized sequence and inserts the necessary instructions to switch from
    the current context to the provided context, randomizes and embeds the given
    sequence under the given context, and inserts instructions to switch back to
    the original context.

    These instructions are provided by the 'rtg.context_switch' operation. If no
    'rtg.context_switch' for this transition is provided, the compiler will
    error out. If multiple such context switches apply, the most recently
    registered one takes precedence.
  }];

  let arguments = (ins ContextResourceTypeInterface:$context,
                       FullySubstitutedSequenceType:$sequence);

  let assemblyFormat = [{
    $context `,` $sequence `:` qualified(type($context)) attr-dict
  }];
}

def ContextSwitchOp : RTGOp<"context_switch", [
  HasParent<"rtg::TargetOp">,
]> {
  let summary = "a specification of how to switch contexts";
  let description = [{
    This operation allows the user to specify a sequence of instructions to
    switch from context 'from' to context 'to', randomize and embed a provided
    sequence, and switch back from context 'to' to context 'from'.  This
    sequence of instructions should be provided as the 'sequence' operand which
    is a sequence of the type '!rtg.sequence<context-type-interface,
    context-type-interface, !rtg.sequence>'.  The first parameter is the 'from'
    context, the second one the 'to' context, and the third is the sequence to
    randomize and embed under the 'to' context.
  }];

  let arguments = (ins ContextResourceAttrInterface:$from,
                       ContextResourceAttrInterface:$to,
                       SequenceType:$sequence);

  let assemblyFormat = [{
    $from `->` $to `,` $sequence `:` qualified(type($sequence)) attr-dict
  }];

  let hasVerifier = 1;
}

//===- Set Operations ------------------------------------------------------===//

def SetCreateOp : RTGOp<"set_create", [Pure, SameTypeOperands]> {
  let summary = "constructs a set of the given values";

  let arguments = (ins Variadic<AnyType>:$elements);
  let results = (outs SetType:$set);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let hasFolder = 1;
  let hasCanonicalizeMethod = 1;
}

def SetSelectRandomOp : RTGOp<"set_select_random", [
  MemoryEffects<[MemRead<RNGStateResource>, MemWrite<RNGStateResource>]>,
  TypesMatchWith<"output must be of the element type of input set",
                 "set", "output",
                 "llvm::cast<rtg::SetType>($_self).getElementType()">
]> {
  let summary = "selects an element uniformly at random from a set";
  let description = [{
    This operation returns an element from the given set uniformly at random.
    Applying this operation to an empty set is undefined behavior.
  }];

  let arguments = (ins SetType:$set);
  let results = (outs AnyType:$output);

  let assemblyFormat = "$set `:` qualified(type($set)) attr-dict";
}

def SetDifferenceOp : RTGOp<"set_difference", [
  Pure,
  AllTypesMatch<["original", "diff", "output"]>
]> {
  let summary = "computes the difference of two sets";

  let arguments = (ins SetType:$original,
                       SetType:$diff);
  let results = (outs SetType:$output);

  let assemblyFormat = [{
    $original `,` $diff `:` qualified(type($output)) attr-dict
  }];

  let hasFolder = 1;
}

def SetUnionOp : RTGOp<"set_union", [
  Pure, SameOperandsAndResultType, Commutative
]> {
  let summary = "computes the union of sets";
  let description = [{
    Computes the union of the given sets. The list of sets must contain at
    least one element.
  }];

  let arguments = (ins Variadic<SetType>:$sets);
  let results = (outs SetType:$result);

  let assemblyFormat = [{
    $sets `:` qualified(type($result)) attr-dict
  }];

  let hasFolder = 1;
  let hasCanonicalizeMethod = 1;
}

def SetSizeOp : RTGOp<"set_size", [Pure]> {
  let summary = "returns the number of elements in the set";

  let arguments = (ins SetType:$set);
  let results = (outs Index:$result);

  let assemblyFormat = [{
    $set `:` qualified(type($set)) attr-dict
  }];

  let hasFolder = 1;
}

def SetCartesianProductOp : RTGOp<"set_cartesian_product", [
  Pure,
  DeclareOpInterfaceMethods<InferTypeOpInterface>,
]> {
  let summary = "computes the n-ary cartesian product of sets";
  let description = [{
    This operation computes a set of tuples from a list of input sets such that
    each combination of elements from the input sets is present in the result
    set. More formally, for n input sets it computes
    `X_1 x ... x X_n = {(x_1, ..., x_n) | x_i \in X_i for i  \in {1, ..., n}}`.
    At least one input set has to be provided (i.e., `n > 0`).

    For example, given two sets A and B with elements
    `A = {a0, a1}, B = {b0, b1}` the result set R will be
    `R = {(a0, b0), (a0, b1), (a1, b0), (a1, b1)}`.

    Note that an RTG set does not provide any guarantees about the order of
    elements an can thus not be iterated over or indexed into, however, a
    random element can be selected and subtracted from the set until it is
    empty. This procedure is determinstic and will yield the same sequence of
    elements for a fixed seed and RTG version. If more guarantees about the
    order of elements is necessary, use arrays instead (and compute the
    cartesian product manually using nested loops).
  }];

  let arguments = (ins Variadic<SetType>:$inputs);
  let results = (outs SetType:$result);

  let assemblyFormat = "$inputs `:` qualified(type($inputs)) attr-dict";

  let hasFolder = 1;
}

def SetConvertToBagOp : RTGOp<"set_convert_to_bag", [
  Pure,
  TypesMatchWith<"element type of set must match the bag's element type",
                 "input", "result",
                 "BagType::get(cast<SetType>($_self).getElementType())">,
]> {
  let summary = "convert a set to a bag";
  let description = [{
    This operation converts a set to a bag. Each element in the set occurs
    exactly once in the resulting bag.
  }];

  let arguments = (ins SetType:$input);
  let results = (outs BagType:$result);

  let assemblyFormat = "$input `:` qualified(type($input)) attr-dict";
  let hasCanonicalizeMethod = 1;
}

//===- Bag Operations ------------------------------------------------------===//

def BagCreateOp : RTGOp<"bag_create", [Pure, SameVariadicOperandSize]> {
  let summary = "constructs a bag";
  let description = [{
    This operation constructs a bag with the provided values and associated
    multiples. This means the bag constructed in the following example contains
    two of each `%arg0` and `%arg0` (`{%arg0, %arg0, %arg1, %arg1}`).

    ```mlir
    %0 = arith.constant 2 : index
    %1 = rtg.bag_create (%0 x %arg0, %0 x %arg1) : i32
    ```
  }];

  let arguments = (ins Variadic<AnyType>:$elements,
                       Variadic<Index>:$multiples);
  let results = (outs BagType:$bag);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def BagSelectRandomOp : RTGOp<"bag_select_random", [
  MemoryEffects<[MemRead<RNGStateResource>, MemWrite<RNGStateResource>]>,
  TypesMatchWith<"output must be element type of input bag", "bag", "output",
                 "llvm::cast<rtg::BagType>($_self).getElementType()">
]> {
  let summary = "select a random element from the bag";
  let description = [{
    This operation returns an element from the bag selected uniformely at
    random. Therefore, the number of duplicates of each element can be used to
    bias the distribution.
    If the bag does not contain any elements, the behavior of this operation is
    undefined.
  }];

  let arguments = (ins BagType:$bag);
  let results = (outs AnyType:$output);

  let assemblyFormat = "$bag `:` qualified(type($bag)) attr-dict";
}

def BagDifferenceOp : RTGOp<"bag_difference", [
  Pure,
  AllTypesMatch<["original", "diff", "output"]>
]> {
  let summary = "computes the difference of two bags";
  let description = [{
    For each element the resulting bag will have as many fewer than the
    'original' bag as there are in the 'diff' bag. However, if the 'inf'
    attribute is attached, all elements of that kind will be removed (i.e., it
    is assumed the 'diff' bag has infinitely many copies of each element).
  }];

  let arguments = (ins BagType:$original,
                       BagType:$diff,
                       UnitAttr:$inf);
  let results = (outs BagType:$output);

  let assemblyFormat = [{
    $original `,` $diff (`inf` $inf^)? `:` qualified(type($output)) attr-dict
  }];
}

def BagUnionOp : RTGOp<"bag_union", [
  Pure, SameOperandsAndResultType, Commutative
]> {
  let summary = "computes the union of bags";
  let description = [{
    Computes the union of the given bags. The list of sets must contain at
    least one element.
  }];

  let arguments = (ins Variadic<BagType>:$bags);
  let results = (outs BagType:$result);

  let assemblyFormat = [{
    $bags `:` qualified(type($result)) attr-dict
  }];
}

def BagUniqueSizeOp : RTGOp<"bag_unique_size", [Pure]> {
  let summary = "returns the number of unique elements in the bag";
  let description = [{
    This operation returns the number of unique elements in the bag, i.e., for
    the bag `{a, a, b, c, c}` it returns 3.
  }];

  let arguments = (ins BagType:$bag);
  let results = (outs Index:$result);

  let assemblyFormat = [{
    $bag `:` qualified(type($bag)) attr-dict
  }];
}

def BagConvertToSetOp : RTGOp<"bag_convert_to_set", [
  Pure,
  TypesMatchWith<"element type of set must match the bag's element type",
                 "input", "result",
                 "SetType::get(cast<BagType>($_self).getElementType())">,
]> {
  let summary = "convert a bag to a set";
  let description = [{
    This operation converts a bag to a set by dropping all duplicate elements.
    For example, the bag `{a, a, b}` is converted to `{a, b}`.
  }];

  let arguments = (ins BagType:$input);
  let results = (outs SetType:$result);

  let assemblyFormat = "$input `:` qualified(type($input)) attr-dict";
}

//===- Array Operations -------------------------------------------------===//

def ArrayCreateOp : RTGOp<"array_create", [
  Pure,
  SameTypeOperands,
]> {
  let summary = "create an array with an initial list of elements";
  let description = [{
    This operation creates an array from a list of values. The element on the
    left-most position in the MLIR assembly format ends up at index 0.
  }];

  let arguments = (ins Variadic<AnyType>:$elements);
  let results = (outs ArrayType:$result);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def ArrayExtractOp : RTGOp<"array_extract", [
  Pure,
  TypesMatchWith<"result type must match array element type",
                 "array", "result",
                 "cast<ArrayType>($_self).getElementType()">,
]> {
  let summary = "get an element from an array";
  let description = [{
    This operation returns the element at the given index of the array.
    Accessing out-of-bounds indices is (immediate) UB.
  }];

  let arguments = (ins ArrayType:$array, Index:$index);
  let results = (outs AnyType:$result);

  let assemblyFormat = [{
    $array `[` $index `]` `:` qualified(type($array)) attr-dict
  }];
}

def ArrayInjectOp : RTGOp<"array_inject", [
  Pure,
  AllTypesMatch<["array", "result"]>,
  TypesMatchWith<"value type must match array element type",
                 "array", "value",
                 "cast<ArrayType>($_self).getElementType()">,
]> {
  let summary = "set an element in an array";
  let description = [{
    This operation produces a new array of the same type as the input array and
    sets the element at the given index to the given value. All other values
    remain the same. An OOB access is (immediate) undefined behavior.
  }];

  let arguments = (ins ArrayType:$array, Index:$index, AnyType:$value);
  let results = (outs ArrayType:$result);

  let assemblyFormat = [{
    $array `[` $index `]` `,` $value `:` qualified(type($array)) attr-dict
  }];
}

def ArraySizeOp : RTGOp<"array_size", [Pure]> {
  let summary = "return the size of an array";

  let arguments = (ins ArrayType:$array);
  let results = (outs Index:$result);

  let assemblyFormat = "$array `:` qualified(type($array)) attr-dict";
}

def ArrayAppendOp : RTGOp<"array_append", [
  Pure,
  AllTypesMatch<["array", "result"]>,
  TypesMatchWith<"element type must match array element type",
                 "array", "element",
                 "cast<ArrayType>($_self).getElementType()">,
]> {
  let summary = "append an element to an array";
  let description = [{
    This operation produces a new array of the same type as the input array with
    the given element appended at the end. All other values remain the same.
  }];

  let arguments = (ins ArrayType:$array, AnyType:$element);
  let results = (outs ArrayType:$result);

  let assemblyFormat = [{
    $array `,` $element `:` qualified(type($array)) attr-dict
  }];

  let hasCanonicalizeMethod = 1;
}

//===- Tuple Operations ---------------------------------------------------===//

def TupleCreateOp : RTGOp<"tuple_create", [
  Pure,
  DeclareOpInterfaceMethods<InferTypeOpInterface>,
]> {
  let summary = "create a tuple";

  let arguments = (ins Variadic<AnyType>:$elements);
  let results = (outs TupleType:$result);

  let assemblyFormat = [{
    ($elements^ `:` qualified(type($elements)))? attr-dict
  }];

  let hasFolder = 1;
  let hasCanonicalizeMethod = 1;
}

def TupleExtractOp : RTGOp<"tuple_extract", [
  Pure,
  DeclareOpInterfaceMethods<InferTypeOpInterface>,
]> {
  let summary = "get an element from a tuple";

  let arguments = (ins TupleType:$tuple, IndexAttr:$index);
  let results = (outs AnyType:$result);

  let assemblyFormat = [{
    $tuple `at` $index `:` qualified(type($tuple)) attr-dict
  }];

  let hasFolder = 1;
  let hasCanonicalizeMethod = 1;
}

//===- Opaque Environment Operations --------------------------------------===//

def EnvBoxOp : RTGOp<"env_box", [Pure]> {
  let summary = "erase a value's type into an opaque closure environment";

  let arguments = (ins AnyType:$value);
  let results = (outs EnvType:$env);

  let assemblyFormat = "$value `:` type($value) attr-dict";
  let hasFolder = 1;
  let hasCanonicalizeMethod = 1;
}

def EnvUnboxOp : RTGOp<"env_unbox", [Pure]> {
  let summary = "recover a typed value from an opaque closure environment";
  let description = [{
    The environment's dynamic type must match the result type. A mismatch is
    invalid IR, and the compiler may assume this operation is always safe.
  }];

  let arguments = (ins EnvType:$env);
  let results = (outs AnyType:$value);

  let assemblyFormat = "$env `:` type($value) attr-dict";
  let hasFolder = 1;
  let hasCanonicalizeMethod = 1;
}

def StructCreateOp : RTGOp<"struct_create", [Pure]> {
  let summary = "create a nominal struct value";
  let arguments = (ins Variadic<AnyType>:$fields);
  let results = (outs StructType:$result);
  let assemblyFormat = [{
    ($fields^ `:` `(` qualified(type($fields)) `)`)?
    `->` qualified(type($result)) attr-dict
  }];
  let hasVerifier = 1;
  let hasFolder = 1;
}

def StructExtractOp : RTGOp<"struct_extract", [Pure]> {
  let summary = "extract a field from a nominal struct value";
  let arguments = (ins StructType:$value, StrAttr:$fieldName);
  let results = (outs AnyType:$result);
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let hasFolder = 1;
  let hasCanonicalizeMethod = 1;
}

def VariantCreateOp : RTGOp<"variant_create", [Pure]> {
  let summary = "construct a nominal variant value";
  let arguments = (ins Variadic<AnyType>:$payload, StrAttr:$constructor);
  let results = (outs VariantType:$result);
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let hasFolder = 1;
  let builders = [
    OpBuilder<(ins "VariantType":$resultType, "ValueRange":$payload,
                   "StringRef":$constructor), [{
      build($_builder, $_state, ::mlir::Type(resultType), payload,
            $_builder.getStringAttr(constructor));
    }]>
  ];
}

def VariantMatchOp : RTGOp<"match", [
  RecursiveMemoryEffects,
  SingleBlockImplicitTerminator<"rtg::YieldOp">
]> {
  let summary = "match a variant value by constructor label";
  let description = [{
    Each declared constructor label appears exactly once. Its region receives
    the constructor's payload as a single block argument and yields the match
    results. Constructor labels are local strings, not symbols.
  }];
  let arguments = (ins VariantType:$value, StrArrayAttr:$constructors);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region VariadicRegion<SizedRegion<1>>:$caseRegions);
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let hasCanonicalizeMethod = 1;
  let extraClassDeclaration = [{
    std::optional<unsigned> getCaseIndex(::llvm::StringRef constructor);
  }];
}

//===- Integer Operations -------------------------------------------------===//

def RandomNumberInRangeOp : RTGOp<"random_number_in_range", [
  MemoryEffects<[MemRead<RNGStateResource>, MemWrite<RNGStateResource>]>
]> {
  let summary = "returns a number uniformly at random within the given range";
  let description = [{
    This operation computes a random number based on a uniform distribution
    within the given range. Both the lower and upper bounds are inclusive. If
    the range is empty, compilation will fail. This is (obviously) more
    performant than inserting all legal numbers into a set and using
    'set_select_random', but yields the same behavior.
  }];

  let arguments = (ins Index:$lowerBound, Index:$upperBound);
  let results = (outs Index:$result);

  let assemblyFormat = "` ` `[` $lowerBound `,` $upperBound `]` attr-dict";
}

//===- Misc Operations ----------------------------------------------------===//

def CommentOp : RTGOp<"comment", []> {
  let summary = "emit a comment in instruction stream";

  let arguments = (ins StringType:$comment);

  let assemblyFormat = "$comment attr-dict";
}

def ConstraintOp : RTGOp<"constraint", []> {
  let summary = "enforce a constraint";
  let description = [{
    This operation enforces a constraint. This allows to specify additional
    constraints on values after their construction. It should be avoided when
    possible as these backward constraints are computationally more expensive.
    
    Constraints should be tried to be solved such that all of them evaluate to
    'true'. If the constraint system turns out to be unsolvable, the compiler
    should error out gracefully as early as possible (it might also error out
    when the system is too expensive to solve).
  }];

  let arguments = (ins I1:$condition);

  let assemblyFormat = "$condition attr-dict";

  let hasCanonicalizeMethod = 1;
}

def RandomScopeOp : RTGOp<"random_scope", [
  NoRegionArguments,
  MemoryEffects<[MemRead<RNGStateResource>, MemWrite<RNGStateResource>]>,
  RecursiveMemoryEffects,
  SingleBlockImplicitTerminator<"rtg::YieldOp">,
]> {
  let summary = "introduce a new scope for randomization";
  let description = [{
    This operation introduces a new scope for randomization. This is useful to
    isolate randomization such that the same sequence of operations in the
    parent scope yields the same RNG results despite operations being added in
    this scope.

    The optional seed attribute can be used to fix the RNG seed of this scope
    such that changes in the parent region do not affect the RNG results in this
    scope. This attribute is intended for internal uses (e.g., regression
    tests) and not exposed to the frontend user.
  }];

  let arguments = (ins OptionalAttr<IndexAttr>:$seed);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$bodyRegion);

  let assemblyFormat = [{
    (`seed` $seed^)? attr-dict-with-keyword (`:` type($results)^)? $bodyRegion
  }];
}

//===- Test Specification Operations --------------------------------------===//

def TestOp : RTGOp<"test", [
  IsolatedFromAbove,
  SymbolName, SymbolVisibility, Symbol,
  SingleBlock,
  NoTerminator,
  Emittable,
  DeclareOpInterfaceMethods<OpAsmOpInterface, ["getAsmBlockArgumentNames"]>,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  HasParent<"mlir::ModuleOp">,
]> {
  let summary = "the root of a test";
  let description = [{
    This operation declares the root of a randomized or directed test.
    The target attribute specifies requirements of this test. These can be
    refined by `rtg.require` operations inside this operation's body. A test
    can only be matched with a target if the target fulfills all the test's
    requirements. However, the target may provide more than the test requires.
    For example, if the target allows execution in a user and privileged mode,
    but the test only requires and runs in user mode, it can still be matched
    with that target.

    By default each test can be matched with all targets that fulfill its
    requirements, but the user can also directly provide a target via the
    'target' attribute. In that case, the test will only be randomized against
    that target.

    The 'templateName' attribute specifies the name of the original test
    template (mostly for result reporting purposes). This is because a test
    (template) can be matched against many targets and during this process one
    test per match is created, but all of them preserve the same test template
    name.

    The body of this operation shall be processed the same way as an
    `rtg.sequence`'s body with the exception of the block arguments.
    The arguments must match the fields of the dict type in the target attribute
    exactly. The test must not have any additional arguments and cannot be
    referenced by an `rtg.get_sequence` operation.

    If the end of the test is reached without executing an `rtg.test.success`
    or `rtg.test.failure` it is as if an `rtg.test.success` is executed at the
    very end.
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    StrAttr:$templateName,
    TypeAttrOf<DictType>:$targetType, OptionalAttr<SymbolNameAttr>:$target);
  let regions = (region SizedRegion<1>:$bodyRegion);

  let hasCustomAssemblyFormat = 1;
  let hasRegionVerifier = 1;
  let hasVerifier = 1;
}

def TestSuccessOp : RTGOp<"test.success", []> {
  let summary = "exit the test and report success";

  let assemblyFormat = "attr-dict";
}

def TestFailureOp : RTGOp<"test.failure", []> {
  let summary = "exit the test and report failure";

  let arguments = (ins StringType:$errorMessage);
  let assemblyFormat = "$errorMessage attr-dict";
}

def TargetOp : RTGOp<"target", [
  IsolatedFromAbove,
  SymbolName, SymbolVisibility, Symbol,
  NoRegionArguments,
  SingleBlockImplicitTerminator<"rtg::YieldOp">,
  HasParent<"mlir::ModuleOp">
]> {
  let summary = "defines a test target";
  let description = [{
    This operation specifies capabilities of a specific test target and can
    provide additional information about it. These are added as operands to the
    `yield` terminator and implicitly packed up into an `!rtg.dict` type which
    is passed to tests that are matched with this target.

    These capabilities can, for example, consist of the number of CPUs, supported
    priviledge modes, available memories, etc.
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    TypeAttrOf<DictType>:$target);
  let regions = (region SizedRegion<1>:$bodyRegion);

  let assemblyFormat = [{
    $sym_name `:` $target attr-dict-with-keyword $bodyRegion
  }];

  let hasRegionVerifier = 1;
}

def YieldOp : RTGOp<"yield", [Pure, Terminator]> {
  let summary = "terminates RTG operation regions";

  let arguments = (ins Variadic<AnyType>:$operands);
  let assemblyFormat = "($operands^ `:` type($operands))? attr-dict";

  let builders = [OpBuilder<(ins), [{ /* nothing to do */ }]>];
}

def ValidateOp : RTGOp<"validate", [
  AllTypesMatch<["defaultValue", "value"]>,
  AllTypesMatch<["defaultUsedValues", "elseValues", "values"]>,
  AttrSizedOperandSegments,
  DeclareOpInterfaceMethods<RegisterAllocationOpInterface>,
]> {
  let summary = "validate the value in the given resource";
  let description = [{
    Validates the content of a reference-style value from the payload dialect
    at the position of this operation. This validation may happen in a single
    lowering step, e.g., a compiler pass that interprets the IR and inlines the
    interpreted value directly, or a program that can be run to generate the
    desired values may be generated first and in a second compilation run those
    values (possibly stored in a file by the first run) may be inlined at the
    position of these operations. For the latter, the ID attribute may be used
    to match the values to the right operations and the 'defaultValue' is used
    by the first run instead of the simulated value.

    If the control-flow of the payload program visits this operation multiple
    times, a possibly different value may be logged each time. In such
    situations, the lowering should fail as no single value can be determined
    that can be hardcoded/inlined in its place.

    The value returned by this operation is not known during elaboration and
    is thus treated like a value with identity (even though it might just be
    a simple integer). Therefore, it is strongly recommended to not use the
    result value of this operation in situations that expect structural
    equivalence checks such as adding it to sets or bags.

    The 'defaultUsedValues' are forwarded to the 'values' results without any
    modification whenever the 'defaultValue' is used as replacement for 'value'.
    Otherwise, the 'elseValues' are forwarded. This can be used to conditionally
    execute code based on whether the default value was used or a proper value
    was used as replacement. Note that this is not the most light-weight
    implementation as, in principle, a single 'i1' result could achieve the same
    in combination with an 'scf.if' or 'select' operation. However, these
    operations are fully resolved during elaboration while the 'validate'
    operation remains until later in the pipeline because the repeated
    compilation runs to resolve the validate operations should use the same
    elaboration result which is difficult to achieve with multiple elaboration
    runs even with the same seed as a different elaboration of the validate op
    for the different compilation runs can lead to subtle differences in the
    RNG querrying behavior.

    Another alternative could be a region that is conditionally inlined or
    deleted. However, this is even more heavy-weight and implies a strategy that
    involves some instructions to be present in one run but not the other which
    can lead to different label addresses, etc. and thus more likely to problems
    with AOT co-simulation.
  }];

  let arguments = (ins ValidationTypeInterface:$ref,
                       AnyType:$defaultValue,
                       OptionalAttr<StrAttr>:$id,
                       Variadic<AnyType>:$defaultUsedValues,
                       Variadic<AnyType>:$elseValues);
  let results = (outs AnyType:$value, Variadic<AnyType>:$values);

  let assemblyFormat = [{
    $ref `,` $defaultValue (`,` $id^)?
    (` ``(` $defaultUsedValues^ `else` $elseValues `:`
    qualified(type($defaultUsedValues)) `)`)? `:`
    qualified(type($ref)) `->` qualified(type($defaultValue)) attr-dict
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// ISA Target Operations
//===----------------------------------------------------------------------===//

class RTGISAOp<string mnemonic, list<Trait> traits = []> :
    Op<RTGDialect, "isa." # mnemonic, traits>;

//===- ISA Immediate Handling Operations ----------------------------------===//

def IntToImmediateOp : RTGISAOp<"int_to_immediate", [Pure]> {
  let summary = "construct an immediate from an integer";
  let description = [{
    Create an immediate of static bit-width from the provided integer. If the
    integer does not fit in the specified bit-width, an error shall be emitted
    when executing this operation.
  }];

  let arguments = (ins Index:$input);
  let results = (outs AnySignlessInteger:$result);

  let assemblyFormat = "$input `:` qualified(type($result)) attr-dict";
}

def ConcatImmediateOp : RTGISAOp<"concat_immediate", [
  Pure,
  DeclareOpInterfaceMethods<InferTypeOpInterface>,
]> {
  let summary = "concatenate immediates";
  let description = [{
    This operation concatenates a variadic number of immediates into a single
    immediate. The operands are concatenated in order, with the first operand
    becoming the most significant bits of the result.
  }];

  let arguments = (ins Variadic<AnySignlessInteger>:$operands);
  let results = (outs AnySignlessInteger:$result);

  let assemblyFormat = "$operands `:` qualified(type($operands)) attr-dict";

  let hasFolder = 1;
}

def SliceImmediateOp : RTGISAOp<"slice_immediate", [Pure]> {
  let summary = "extract a slice from an immediate";
  let description = [{
    This operation extracts a contiguous slice of bits from an immediate value.
    The slice is specified by a low bit index (inclusive) and the width of the
    slice is determined by the result type. The slice must fit within the input
    immediate's width.
  }];

  let arguments = (ins AnySignlessInteger:$input, I32Attr:$lowBit);
  let results = (outs AnySignlessInteger:$result);

  let assemblyFormat = [{
    $input `from` $lowBit `:`
    qualified(type($input)) `->` qualified(type($result)) attr-dict
  }];
  
  let hasVerifier = 1;
  let hasFolder = 1;
}

//===- ISA Register Handling Operations -----------------------------------===//

def VirtualRegisterOp : RTGOp<"virtual_reg", [
  DeclareOpInterfaceMethods<InferTypeOpInterface>,
]> {
  let summary = "returns a value representing a virtual register";
  let description = [{
    This operation creates a value representing a virtual register. The
    'allowedRegisters' attribute specifies the concrete registers that may be
    chosen during register allocation.
  }];

  // ArrayAttr of RegisterAttrInterfaces
  let arguments = (ins VirtualRegisterConfigAttr:$allowedRegs);
  let results = (outs Res<RegisterTypeInterface, "", [MemAlloc]>:$result);

  let assemblyFormat = "$allowedRegs attr-dict";
}

def RegisterToIndexOp : RTGISAOp<"register_to_index", [Pure]> {
  let summary = "convert a register to its class index";

  let arguments = (ins RegisterTypeInterface:$reg);
  let results = (outs Index:$index);

  let assemblyFormat = "$reg `:` type($reg) attr-dict";
  let hasFolder = 1;
}

def IndexToRegisterOp : RTGISAOp<"index_to_register", [Pure]> {
  let summary = "convert an index to a register";
  let description = [{
    This operation converts an index to the register with matching class index.
    The index must refer to a valid register index. Invalid indices are
    (immediate) UB.
  }];

  let arguments = (ins Index:$index);
  let results = (outs RegisterTypeInterface:$reg);

  let assemblyFormat = "$index `:` type($reg) attr-dict";

  let hasVerifier = 1;
  let hasFolder = 1;
}

//===- ISA Memory Block Operations ----------------------------------------===//

def MemoryBlockDeclareOp : RTGISAOp<"memory_block_declare", [
  HasParent<"rtg::TargetOp">,
]> {
  let summary = "declare a memory block with the provided properties";
  let description = [{
    This operation declares a memory block to be allocated with the provided
    properties. It is only allowed to declare new memory blocks in the
    `rtg.target` operations and must be passed as argument to the `rtg.test`.
    This is because the available memory blocks are specified by the hardware
    design. This specification is fixed from the start and thus a test should
    not be able to declare new memory blocks on-the-fly. However, tests are
    allowed to allocate memory regions from these memory blocks.

    The 'baseAddress' attribute specifies the first memory address (lowest
    address representing a valid access to the memory) and the 'endAddress'
    represents the last address (highest address that is valid to access the
    memory).
  }];

  let arguments = (ins APIntAttr:$baseAddress, APIntAttr:$endAddress);
  let results = (outs Res<MemoryBlockType, "", [MemAlloc]>:$result);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

//===- ISA Memory Handling Operations -------------------------------------===//

def MemoryAllocOp : RTGISAOp<"memory_alloc", [
  TypesMatchWith<"memory must have the same address width as the memory block",
                 "memoryBlock", "result",
                 "MemoryType::get($_ctxt, " #
                 "cast<MemoryBlockType>($_self).getAddressWidth())">,
]> {
  let summary = "allocate a memory with the provided properties";
  let description = [{
    This operation declares a memory to be allocated with the provided
    properties. It is only allowed to declare new memories in the `rtg.target`
    operations and must be passed as argument to the `rtg.test`.
  }];

  let arguments = (ins MemoryBlockType:$memoryBlock,
                       Index:$size,
                       Index:$alignment);

  let results = (outs Res<MemoryType, "", [MemAlloc]>:$result);

  let assemblyFormat = [{
    $memoryBlock `,` $size `,` $alignment
    `:` qualified(type($memoryBlock)) attr-dict
  }];
}

def MemoryBaseAddressOp : RTGISAOp<"memory_base_address", [
  Pure,
  DeclareOpInterfaceMethods<InferTypeOpInterface>,
]> {
  let summary = "get the memory base address as an immediate";
  let description = [{
    This operation returns the base address of the given memory. The bit-width
    of the returned immediate must match the address width of the given memory.
  }];

  let arguments = (ins MemoryType:$memory);
  let results = (outs AnySignlessInteger:$result);

  let assemblyFormat = "$memory `:` qualified(type($memory)) attr-dict";
}

def MemorySizeOp : RTGISAOp<"memory_size", [Pure]> {
  let summary = "get the size of the memory in bytes";

  let arguments = (ins MemoryType:$memory);
  let results = (outs Index:$result);

  let assemblyFormat = "$memory `:` qualified(type($memory)) attr-dict";
}

def SpaceOp : RTGISAOp<"space", []> {
  let summary = "reserve the given number of bytes";

  let arguments = (ins Index:$size);

  let assemblyFormat = "$size attr-dict";
}

def StringDataOp : RTGISAOp<"string_data", []> {
  let summary = "reserve a string";
  let description = [{
    Always appends a zero character (\00).
  }];

  let arguments = (ins StringType:$data);

  let assemblyFormat = "$data attr-dict";
}

def SegmentKindAttr : I32EnumAttr<"SegmentKind", "kind of segment", [
  I32EnumAttrCase<"Data", 0, "data">,
  I32EnumAttrCase<"Text", 1, "text">
]> {
  let cppNamespace = "::circt::rtg";
}

def SegmentOp : RTGISAOp<"segment", [
  SingleBlock,
  NoTerminator,
  NoRegionArguments,
]> {
  let summary = "defines a new segment";

  let arguments = (ins SegmentKindAttr:$kind);
  let regions = (region SizedRegion<1>:$bodyRegion);

  let assemblyFormat = "$kind attr-dict-with-keyword $bodyRegion";
}

//===- Mutable Cell Operations -----------------------------------------------//

def RTG_MutCreateOp : RTGOp<"mut_create", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
  TypesMatchWith<"ref element type must match initialValue type",
                 "initialValue", "ref",
                 "MutType::get($_self.getContext(), $_self)">,
]> {
  let summary = "create a mutable cell with an initial value";
  let description = [{
    Allocates a fresh mutable cell initialised to the given value.  Because
    each call creates a *distinct* cell, `Allocate<MutResource>` prevents
    CSE from merging two calls with the same operand.

    Example:
    ```mlir
    %ref = rtg.mut_create %init : index
    ```
  }];

  let arguments = (ins AnyType:$initialValue);
  let results   = (outs RTG_MutType:$ref);

  let assemblyFormat = "$initialValue attr-dict `:` type($initialValue)";
  let hasVerifier = 1;
}

def RTG_MutReadOp : RTGOp<"mut_read", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
  TypesMatchWith<"result type must match ref element type",
                 "ref", "value",
                 "cast<MutType>($_self).getElementType()">,
]> {
  let summary = "read the current value of a mutable cell";
  let description = [{
    Returns the current content of the mutable cell.  `Read<MutResource>`
    prevents hoisting above a `rtg.mut_write` to the same cell.

    Example:
    ```mlir
    %v = rtg.mut_read %ref : !rtg.mut<index>
    ```
  }];

  let arguments = (ins RTG_MutType:$ref);
  let results   = (outs AnyType:$value);

  let assemblyFormat = "$ref attr-dict `:` qualified(type($ref))";
  let hasVerifier = 1;
}

def RTG_MutWriteOp : RTGOp<"mut_write", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
  TypesMatchWith<"newValue type must match ref element type",
                 "ref", "newValue",
                 "cast<MutType>($_self).getElementType()">,
]> {
  let summary = "overwrite a mutable cell with a new value";
  let description = [{
    Stores a new value into the mutable cell.  `Write<MutResource>` prevents
    DCE from removing a write whose cell is not otherwise read.

    Example:
    ```mlir
    rtg.mut_write %ref, %new_val : !rtg.mut<index>
    ```
  }];

  let arguments = (ins RTG_MutType:$ref, AnyType:$newValue);

  let assemblyFormat = "$ref `,` $newValue attr-dict `:` qualified(type($ref))";
  let hasVerifier = 1;
}

//===- Algebraic Effect Handler Operations --------------------------------===//

def EffectOp : RTGOp<"effect", [
  SymbolName, SymbolVisibility, Symbol,
  HasParent<"mlir::ModuleOp">,
]> {
  let summary = "algebraic effect signature";
  let description = [{
    Declares a named effect with its input and result types.  At most one
    `rtg.effect` with a given name may exist in a module.

    Example:
    ```mlir
    rtg.effect @choose : (!rtg.set<index>) -> index
    rtg.effect @log_value : (index) -> none
    ```
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    TypeAttrOf<FunctionType>:$function_type);

  let assemblyFormat = "$sym_name `:` $function_type attr-dict";
}

def WithHandlersOp : RTGOp<"with_handlers", [
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  RecursiveMemoryEffects,
]> {
  let summary = "install algebraic effect handlers for a protected body region";
  let description = [{
    Establishes a set of algebraic effect handlers that are active during
    elaboration of the `body` region.  Every `rtg.perform` in the body (or
    transitively in sequences it calls) dispatches to the innermost enclosing
    handler for the matching effect symbol.

    The `effects` array attribute contains one `FlatSymbolRefAttr` per handled
    effect.  There must be exactly one handler region for each entry in
    `effects`.  Each handler region has block arguments equal to the effect's
    input types followed by a trailing `!rtg.continuation<R>` where `R` is the
    effect's result type.

    All regions are terminated by `rtg.yield`.

    Example:
    ```mlir
    rtg.with_handlers {
      handle @choose(%s: !rtg.set<index>, %k: !rtg.continuation<index>) {
        %sel = rtg.set_select_random %s : !rtg.set<index>
        rtg.resume %k, %sel : !rtg.continuation<index>, index
        rtg.yield
      }
      do {
        %result = rtg.perform @choose(%set) : (!rtg.set<index>) -> index
        rtg.yield
      }
    }
    ```
  }];

  let arguments = (ins ArrayAttr:$effects);
  let regions   = (region SizedRegion<1>:$body,
                          VariadicRegion<SizedRegion<1>>:$handlerRegions);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def PerformOp : RTGOp<"perform", [
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
]> {
  let summary = "perform an algebraic effect";
  let description = [{
    Suspends the current elaboration frame and dispatches to the innermost
    handler installed by an enclosing `rtg.with_handlers` for `$effect`.  If no
    handler is in scope, elaboration fails with a diagnostic.

    Handlers may access any resource, so this operation has unknown side effects.

    Example:
    ```mlir
    %winner = rtg.perform @choose(%regs) : (!rtg.set<index>) -> index
    rtg.perform @log_value(%winner) : (index) -> none
    ```
  }];

  let arguments = (ins FlatSymbolRefAttr:$effect,
                       Variadic<AnyType>:$operands);
  let results   = (outs Optional<AnyType>:$result);

  let hasCustomAssemblyFormat = 1;
}

def ResumeOp : RTGOp<"resume", []> {
  let summary = "resume a continuation, optionally providing its return value";
  let description = [{
    Resumes the continuation `%k`, optionally passing a return value.
    The resumed computation may access any resource, so this operation has
    unknown side effects.

    Example:
    ```mlir
    rtg.resume %k, %v   // continuation expects index
    rtg.resume %k       // continuation expects none (void effect)
    ```
  }];

  let arguments = (ins ContinuationType:$continuation,
                       Optional<AnyType>:$value);

  let assemblyFormat = [{
    $continuation (`,` $value^)? attr-dict `:` type($continuation)
    (`,` type($value)^)?
  }];
  let hasVerifier = 1;
}

#endif // CIRCT_DIALECT_RTG_IR_RTGOPS_TD
