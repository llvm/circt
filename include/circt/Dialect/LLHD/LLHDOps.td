//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_LLHD_LLHDOPS_TD
#define CIRCT_DIALECT_LLHD_LLHDOPS_TD

include "circt/Dialect/LLHD/LLHDDialect.td"
include "circt/Dialect/LLHD/LLHDInterfaces.td"
include "circt/Dialect/LLHD/LLHDTypes.td"
include "circt/Support/ProceduralRegionTrait.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpAsmInterface.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/IR/RegionKindInterface.td"
include "mlir/Interfaces/CallInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/MemorySlotInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

/// Base class for all LLHD operations.
class LLHDOp<string mnemonic, list<Trait> traits = []>
    : Op<LLHDDialect, mnemonic, traits>;

//===----------------------------------------------------------------------===//
// Constraints
//===----------------------------------------------------------------------===//

class SigPtrIndexBitWidthConstraint<string index, string input>
  : TypesMatchWith<"Index width should be exactly clog2 (size of array)",
                   input, index,
                   [{
                      IntegerType::get($_self.getContext(),
                        llvm::Log2_64_Ceil(llhd::getLLHDTypeWidth($_self)))
                   }]>;

class SigArrayElementTypeConstraint<string result, string input>
  : TypesMatchWith<"result must be a signal of the array element type",
                   input, result,
                   "RefType::get(llhd::getLLHDElementType($_self))">;

class NetArrayElementTypeConstraint<string result, string input>
  : TypesMatchWith<"result must be a net of the array element type",
                   input, result,
                   "NetType::get(llhd::getLLHDElementType($_self))">;

class SameSigPtrArrayElementTypeConstraint<string result, string input>
  : PredOpTrait<"arrays element type must match",
                CPred<"llhd::getLLHDElementType($" # result # ".getType()) == "
                      # "llhd::getLLHDElementType($" # input # ".getType())">>;

class SmallerOrEqualResultTypeWidthConstraint<string result, string input>
  : PredOpTrait<"width of " # result # " type has to be smaller than or " #
                "equal to the " # input # " type",
                CPred<"llhd::getLLHDTypeWidth($" # result # ".getType()) <= " #
                      "llhd::getLLHDTypeWidth($" # input  # ".getType())">>;

//===----------------------------------------------------------------------===//
// Constants
//===----------------------------------------------------------------------===//

def ConstantTimeOp : LLHDOp<"constant_time", [ConstantLike, Pure]> {
  let summary = "Produce a constant time";
  let assemblyFormat = "$value attr-dict";

  let builders = [
    /// Build a ConstantTimeOp from a real-time value, a string for the
    /// real-time unit, and a delta value.
    OpBuilder<(ins "uint64_t":$time,
                   "const StringRef &":$timeUnit,
                   "unsigned":$delta)>
  ];

  let arguments = (ins LLHDTimeAttr:$value);
  let results = (outs LLHDTimeType:$result);

  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// Time Operations
//===----------------------------------------------------------------------===//

def CurrentTimeOp : LLHDOp<"current_time", [MemoryEffects<[MemRead]>]> {
  let summary = "Get the current simulation time";
  let description = [{
    Materializes the current simulation time (i.e., the time since the start of
    the simulation) as an SSA value. This is equivalent to the `$time`,
    `$stime`, and `$realtime` system tasks in SystemVerilog, and the `now`
    keyword in VHDL.

    This operation has a memory read side effect to avoid motion and CSE across
    `llhd.wait` operations, and other operations that may suspend execution.
  }];
  let results = (outs LLHDTimeType:$result);
  let assemblyFormat = "attr-dict";
}

def TimeToIntOp : LLHDOp<"time_to_int", [Pure]> {
  let summary = "Convert a time to an integer number of femtoseconds";
  let description = [{
    If the time value converted to femtoseconds does not fit into an `i64`, the
    result is undefined.
  }];
  let arguments = (ins LLHDTimeType:$input);
  let results = (outs I64:$result);
  let assemblyFormat = "$input attr-dict";
}

def IntToTimeOp : LLHDOp<"int_to_time", [Pure]> {
  let summary = "Convert an integer number of femtoseconds to a time";
  let arguments = (ins I64:$input);
  let results = (outs LLHDTimeType:$result);
  let assemblyFormat = "$input attr-dict";
}

//===----------------------------------------------------------------------===//
// Signal Operations
//===----------------------------------------------------------------------===//

def SignalOp : LLHDOp<"sig", [
  DeclareOpInterfaceMethods<DestructurableAllocationOpInterface>,
  DeclareOpInterfaceMethods<OpAsmOpInterface, ["getAsmResultNames"]>,
  OptionalTypesMatchWith<"initial value and signal types match",
    "result", "init", "cast<RefType>($_self).getNestedType()">,
]> {
  let summary = "Create a signal.";
  let description = [{
    The `llhd.sig` instruction introduces a new signal in the IR. The optional
    input operand determines the initial value carried by the signal. If no
    operand is present, the signal has no specified initial value. The result
    type is a reference to the signal's value type.
    A signal defines a unique name within the entity it resides in.

    Example:

    ```mlir
    %c123_i64 = hw.constant 123 : i64
    %foo = llhd.sig %c123_i64 : <i64>
    %0 = llhd.sig name "foo" %c123_i64 : <i64>
    %bar = llhd.sig : <i64>
    ```

    This example creates a new signal named "foo", carrying an `i64` type with
    initial value of 123, and another signal without an initial value.
  }];
  let arguments = (ins
    OptionalAttr<StrAttr>:$name,
    Optional<AnyType>:$init
  );
  let results = (outs Res<RefType, "", [MemAlloc]>:$result);
  let assemblyFormat = [{
    `` custom<ImplicitSSAName>($name) ($init^)? attr-dict
    `:` type($result)
  }];
}

def NetKindAttr : I32EnumAttr<"NetKind", "Net type kind", [
    I32EnumAttrCase<"Supply0", 0, "supply0">,
    I32EnumAttrCase<"Supply1", 1, "supply1">,
    I32EnumAttrCase<"Tri", 2, "tri">,
    I32EnumAttrCase<"TriAnd", 3, "triand">,
    I32EnumAttrCase<"TriOr", 4, "trior">,
    I32EnumAttrCase<"TriReg", 5, "trireg">,
    I32EnumAttrCase<"Tri0", 6, "tri0">,
    I32EnumAttrCase<"Tri1", 7, "tri1">,
    I32EnumAttrCase<"UWire", 8, "uwire">,
    I32EnumAttrCase<"Wire", 9, "wire">,
    I32EnumAttrCase<"WAnd", 10, "wand">,
    I32EnumAttrCase<"WOr", 11, "wor">,
    I32EnumAttrCase<"Interconnect", 12, "interconnect">,
    I32EnumAttrCase<"UserDefined", 13, "userdefined">,
    I32EnumAttrCase<"Unknown", 14, "unknown">,
  ]> {
  let cppNamespace = "::circt::llhd";
}

def NetOp : LLHDOp<"net", [
  DeclareOpInterfaceMethods<DestructurableAllocationOpInterface>,
  DeclareOpInterfaceMethods<OpAsmOpInterface, ["getAsmResultNames"]>,
]> {
  let summary = "Create a net.";
  let description = [{
    Creates a new net with a specified net type, which determines how the value
    resolves multiple drivers.

    Example:

    ```mlir
    %foo = llhd.net wire : <i64>
    ```
  }];
  let arguments = (ins
    OptionalAttr<StrAttr>:$name,
    NetKindAttr:$kind
  );
  let results = (outs Res<NetType, "", [MemAlloc]>:$result);
  let assemblyFormat = [{
    `` custom<ImplicitSSAName>($name) $kind attr-dict
    `:` type($result)
  }];
}

def ProbeOp : LLHDOp<"prb", [
  ProbeLikeOp,
  DeclareOpInterfaceMethods<DestructurableAccessorOpInterface>,
  DeclareOpInterfaceMethods<SafeMemorySlotAccessOpInterface>,
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
  TypeMatchesRefNestedType<"result", "signal">,
  RefNestedTypeMatchesType<"signal", "result">,
]> {
  let summary = "Probe a signal.";
  let description = [{
    This operation probes a signal and returns the value it
    currently carries as a new SSA operand. The result type is always
    the type carried by the signal. In SSACFG regions, the operation has a read
    side effect on the signal operand. In graph regions, the operation is
    memory-effect free.

    Example:

    ```mlir
    %true = hw.constant true
    %sig_i1 = llhd.sig %true : <i1>
    %prbd = llhd.prb %sig_i1 : i1
    ```
  }];

  let arguments = (ins RefType:$signal);
  let results = (outs AnyType:$result);

  let assemblyFormat = "$signal attr-dict `:` type($result)";

  let extraClassDeclaration = [{
    ::mlir::Value getProbed() { return getSignal(); }
  }];
}

def ProbeNetOp : LLHDOp<"prb_net", [
  ProbeLikeOp,
  DeclareOpInterfaceMethods<DestructurableAccessorOpInterface>,
  DeclareOpInterfaceMethods<SafeMemorySlotAccessOpInterface>,
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
  TypeMatchesNetNestedType<"result", "net">,
  NetNestedTypeMatchesType<"net", "result">,
]> {
  let summary = "Probe a net.";
  let description = [{
    This operation probes a net and returns the value it currently carries as a
    new SSA operand. The result type is always the type carried by the signal.
    In SSACFG regions, the operation has a read side effect on the signal
    operand. In graph regions, the operation is memory-effect free.

    Example:

    ```mlir
    %net_i1 = llhd.net wire : <i1>
    %prbd = llhd.prb_net %net_i1 : i1
    ```
  }];

  let arguments = (ins NetType:$net);
  let results = (outs AnyType:$result);

  let assemblyFormat = "$net attr-dict `:` type($result)";

  let extraClassDeclaration = [{
    ::mlir::Value getProbed() { return getNet(); }
  }];
}

def DriveOp : LLHDOp<"drv", [
  DriveLikeOp,
  DeclareOpInterfaceMethods<DestructurableAccessorOpInterface>,
  DeclareOpInterfaceMethods<SafeMemorySlotAccessOpInterface>,
  TypeMatchesRefNestedType<"value", "signal">,
]> {
  let summary = "Drive a value into a signal.";
  let description = [{
    The `llhd.drv` operation drives a new value onto a signal after a delay. A
    time operand specifies the delay with which the new value takes effect. An
    optional enable value can be passed as last argument. In this case the
    drive will only be performed if the value is 1. In case no enable signal is
    passed the drive will always be performed.

    Use `llhd.assign` to update a signal without any delay.

    Example:
    ```mlir
    llhd.drv %signal, %value after %delay : i42
    llhd.drv %signal, %value after %delay if %enable : i9001
    ```
  }];

  let arguments = (ins
    Arg<RefType, "the signal to drive to", [MemWrite]>:$signal,
    AnyType:$value,
    LLHDTimeType:$time,
    Optional<I1>:$enable
  );

  let assemblyFormat = [{
    $signal `,` $value `after` $time ( `if` $enable^ )? attr-dict `:`
    type($value)
  }];

  let hasFolder = 1;
  let hasCanonicalizeMethod = 1;

  let extraClassDeclaration = [{
    ::mlir::Value getDriven() { return getSignal(); }
    ::mlir::MutableOperandRange getDrivenMutable() {
      return getSignalMutable();
    }
  }];
}

def AssignOp : LLHDOp<"assign", [
  DriveLikeOp,
  DeclareOpInterfaceMethods<DestructurableAccessorOpInterface>,
  DeclareOpInterfaceMethods<SafeMemorySlotAccessOpInterface>,
  TypeMatchesRefNestedType<"value", "signal">,
]> {
  let summary = "Assign a value to a signal without delay.";
  let description = [{
    The `llhd.assign` operation updates a signal with a new value immediately,
    without any delay. This corresponds to a blocking or continuous assignment
    in SystemVerilog. An optional enable makes the assignment conditional.

    Example:
    ```mlir
    llhd.assign %signal, %value : i42
    llhd.assign %signal, %value if %enable : i9001
    ```
  }];

  let arguments = (ins
    Arg<RefType, "the signal to assign to", [MemWrite]>:$signal,
    AnyType:$value,
    Optional<I1>:$enable
  );

  let assemblyFormat = [{
    $signal `,` $value ( `if` $enable^ )? attr-dict `:` type($value)
  }];

  let hasFolder = 1;
  let hasCanonicalizeMethod = 1;

  let extraClassDeclaration = [{
    ::mlir::Value getDriven() { return getSignal(); }
    ::mlir::MutableOperandRange getDrivenMutable() {
      return getSignalMutable();
    }
  }];
}

def AssignNetOp : LLHDOp<"assign_net", [
  DriveLikeOp,
  DeclareOpInterfaceMethods<DestructurableAccessorOpInterface>,
  DeclareOpInterfaceMethods<SafeMemorySlotAccessOpInterface>,
  TypeMatchesNetNestedType<"value", "net">,
]> {
  let summary = "Assign a value to a net without delay.";
  let description = [{
    The `llhd.assign_net` operation updates a net with a new value immediately,
    without any delay. This corresponds to a blocking or continuous assignment
    in SystemVerilog. An optional enable makes the assignment conditional.

    Example:
    ```mlir
    llhd.assign_net %net, %value : i42
    llhd.assign_net %net, %value if %enable : i9001
    ```
  }];

  let arguments = (ins
    Arg<NetType, "the net to assign to", [MemWrite]>:$net,
    AnyType:$value,
    Optional<I1>:$enable
  );

  let assemblyFormat = [{
    $net `,` $value ( `if` $enable^ )? attr-dict `:` type($value)
  }];

  let hasFolder = 1;
  let hasCanonicalizeMethod = 1;

  let extraClassDeclaration = [{
    ::mlir::Value getDriven() { return getNet(); }
    ::mlir::MutableOperandRange getDrivenMutable() {
      return getNetMutable();
    }
  }];
}

def OutputOp : LLHDOp<"output", [
  TypeMatchesRefNestedType<"value", "result">,
]> {
  let summary = "Introduce a new signal and drive a value onto it.";
  let description = [{
    The `llhd.output` operation introduces a new signal and continuously
    drives a the given value onto it after a given time-delay. The same
    value is used to initialize the signal in the same way as the 'init'
    value in `llhd.sig`. An optional name can be given to the created signal.
    This shows up, e.g., in the simulation trace.

    Example:

    ```mlir
    %value = hw.constant true
    %time = llhd.constant_time <1ns, 0d>
    %sig = llhd.output "sigName" %value after %time : i1

    // is equivalent to

    %value = hw.constant true
    %time = llhd.constant_time <1ns, 0d>
    %sig = llhd.sig name "sigName" %value : <i1>
    llhd.drv %sig, %value after %time : i1
    ```
  }];

  let arguments = (ins OptionalAttr<StrAttr>: $name,
                       AnyType: $value,
                       LLHDTimeType: $time);

  let results = (outs RefType: $result);

  let assemblyFormat = [{
    ( $name^ )? $value `after` $time attr-dict `:` type($value)
  }];
}

def DelayOp : LLHDOp<"delay", [Pure, AllTypesMatch<["input", "result"]>]> {
  let summary = "specifies value propagation delay";
  let description = [{
    This operation propagates all value changes of the input to the output after
    the specified time delay.
    Reference values are not supported (e.g., pointers, inout, etc.)
    since the store-like operation used for those types should encode a delayed
    store.
  }];

  let arguments = (ins HWNonInOutType:$input, LLHDTimeType:$delay);
  let results = (outs HWNonInOutType:$result);

  let assemblyFormat = "$input `by` $delay attr-dict `:` type($result)";
}

def GlobalSignalOp : LLHDOp<"global_signal", [
  IsolatedFromAbove,
  NoRegionArguments,
  SingleBlock,
  SymbolName, SymbolVisibility, Symbol,
]> {
  let summary = "A global signal declaration";
  let description = [{
    Define a global signal identified by a symbol name. The corresponding
    `llhd.get_global_signal` operation can be used to get a `!llhd.ref` to it.
    Global signals behave just like normal signals.
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    TypeAttrOf<AnyType>:$type
  );
  let regions = (region MaxSizedRegion<1>:$initRegion);
  let assemblyFormat = [{
    $sym_name attr-dict `:` $type (`init` $initRegion^)?
  }];
  let hasRegionVerifier = 1;
  let extraClassDeclaration = [{
    Block *getInitBlock();
  }];
}

def GetGlobalSignalOp : LLHDOp<"get_global_signal", [
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  Pure,
]> {
  let summary = "Get a reference to a global signal";
  let arguments = (ins FlatSymbolRefAttr:$global_name);
  let results = (outs RefType:$result);
  let assemblyFormat = [{
    $global_name attr-dict `:` type($result)
  }];
  let builders = [
    OpBuilder<(ins "llhd::GlobalSignalOp":$global), [{
      build($_builder, $_state,
        RefType::get(global.getType()), global.getSymName());
    }]>,
  ];
}

//===----------------------------------------------------------------------===//
// Integer Signal Projections
//===----------------------------------------------------------------------===//

def SigExtractOp : LLHDOp<"sig.extract", [
  Pure,
  SmallerOrEqualResultTypeWidthConstraint<"result", "input">,
  SigPtrIndexBitWidthConstraint<"lowBit", "input">,
  DeclareOpInterfaceMethods<DestructurableAccessorOpInterface>,
  DeclareOpInterfaceMethods<SafeMemorySlotAccessOpInterface>,
]> {
  let summary = "Extract a range of bits from an integer signal";
  let description = [{
    The `llhd.sig.extract` operation allows to access a range of bits
    of the `$input` operand, starting at the index given by the `$lowBit`
    operand. The result length is defined by the result type.
  }];

  let arguments = (ins RefTypeOf<HWIntegerType>:$input,
                       HWIntegerType:$lowBit);
  let results = (outs RefTypeOf<HWIntegerType>: $result);

  let assemblyFormat = [{
    $input `from` $lowBit attr-dict `:` type($input) `->` type($result)
  }];

  let extraClassDeclaration = [{
    unsigned getResultWidth()  { return getLLHDTypeWidth(getResult().getType()); }
    unsigned getInputWidth() { return getLLHDTypeWidth(getInput().getType()); }
  }];
  let hasFolder = true;
}

//===----------------------------------------------------------------------===//
// Array Signal Projections
//===----------------------------------------------------------------------===//

def SigArraySliceOp : LLHDOp<"sig.array_slice", [
  Pure,
  SmallerOrEqualResultTypeWidthConstraint<"result", "input">,
  SameSigPtrArrayElementTypeConstraint<"result", "input">,
  SigPtrIndexBitWidthConstraint<"lowIndex", "input">,
]> {
  let summary = "Get a range of consecutive values from a signal of an array";
  let description = [{
    The `llhd.sig.array_slice` operation allows to access a sub-range of the
    `$input` operand, starting at the index given by the `$lowIndex`
    operand. The resulting slice length is defined by the result type.
    Returns a signal aliasing the elements of the slice.

    Width of 'lowIndex' is defined to be the precise number of bits required to
    index the 'input' array. More precisely: for an input array of size M,
    the width of 'lowIndex' is ceil(log2(M)). Lower and upper bound indexes
    which are larger than the size of the 'input' array results in undefined
    behavior.

    Example:

    ```mlir
    %3 = llhd.sig.array_slice %input at %lowIndex :
      (!llhd.ref<!hw.array<4xi8>>) -> !llhd.ref<!hw.array<2xi8>>
    ```
  }];

  let arguments = (ins RefTypeOf<ArrayType>: $input,
                       HWIntegerType: $lowIndex);
  let results = (outs RefTypeOf<ArrayType>: $result);

  let assemblyFormat = [{
    $input `at` $lowIndex attr-dict `:` type($input) `->` type($result)
  }];

  let extraClassDeclaration = [{
    unsigned getResultWidth() {
      return getLLHDTypeWidth(getResult().getType());
    }
    unsigned getInputWidth() {
      return getLLHDTypeWidth(getInput().getType());
    }
    hw::ArrayType getInputArrayType() {
      return cast<hw::ArrayType>(
        cast<RefType>(getInput().getType()).getNestedType()
      );
    }
    hw::ArrayType getResultArrayType() {
      return cast<hw::ArrayType>(
        cast<RefType>(getResult().getType()).getNestedType()
      );
    }
  }];
  let hasFolder = true;
  let hasCanonicalizeMethod = true;
}

def SigArrayGetOp : LLHDOp<"sig.array_get", [
  Pure,
  DeclareOpInterfaceMethods<DestructurableAccessorOpInterface>,
  DeclareOpInterfaceMethods<SafeMemorySlotAccessOpInterface>,
  SigPtrIndexBitWidthConstraint<"index", "input">,
  SigArrayElementTypeConstraint<"result", "input">,
]> {
  let summary = "Extract an element from a signal of an array.";
  let description = [{
    The `llhd.sig.array_get` operation allows to access the element of the
    `$input` operand at position `$index`. A new subsignal aliasing the element
    will be returned.

    Example:

    ```mlir
    // Returns a !llhd.ref<i8>
    %0 = llhd.sig.array_get %arr[%index] : !llhd.ref<!hw.array<4xi8>>
    ```
  }];

  let arguments = (ins RefTypeOf<ArrayType>:$input, HWIntegerType:$index);
  let results = (outs RefType: $result);

  let assemblyFormat = [{
    $input `[` $index `]` attr-dict `:` type($input)
  }];

  let extraClassDeclaration = [{
    hw::ArrayType getArrayType() {
      return cast<hw::ArrayType>(
        cast<RefType>(getInput().getType()).getNestedType()
      );
    }
  }];
}

//===----------------------------------------------------------------------===//
// Struct Signal Projections
//===----------------------------------------------------------------------===//

def SigStructExtractOp : LLHDOp<"sig.struct_extract", [
  Pure,
  DeclareOpInterfaceMethods<DestructurableAccessorOpInterface>,
  DeclareOpInterfaceMethods<SafeMemorySlotAccessOpInterface>,
  DeclareOpInterfaceMethods<InferTypeOpInterface>,
  InferTypeOpInterface,
]> {
  let summary = "Extract a field from a signal of a struct.";
  let description = [{
    The `llhd.sig.struct_extract` operation allows access to the field of the
    `$input` operand given by its name via the `$field` attribute.
    A new subsignal aliasing the field will be returned.

    Example:

    ```mlir
    // Returns a !llhd.ref<i8>
    %0 = llhd.sig.struct_extract %struct["foo"]
      : !llhd.ref<!hw.struct<foo: i8, bar: i16>>
    ```
  }];

  let arguments = (ins RefTypeOf<AnyTypeOf<[StructType, UnionType]>>:$input, StrAttr:$field);
  let results = (outs RefTypeOf<AnyType>:$result);

  let assemblyFormat = [{
    $input `[` $field `]` attr-dict `:` type($input)
  }];

  let extraClassDeclaration = [{
    hw::StructType getStructType() {
      return hw::type_dyn_cast<hw::StructType>(
        cast<RefType>(getInput().getType()).getNestedType()
      );
    }
  }];
}

//===----------------------------------------------------------------------===//
// Net Projections
//===----------------------------------------------------------------------===//

def NetExtractOp : LLHDOp<"net.extract", [
  Pure,
  SmallerOrEqualResultTypeWidthConstraint<"result", "input">,
  SigPtrIndexBitWidthConstraint<"lowBit", "input">,
  DeclareOpInterfaceMethods<DestructurableAccessorOpInterface>,
  DeclareOpInterfaceMethods<SafeMemorySlotAccessOpInterface>,
]> {
  let summary = "Extract a range of bits from an integer net";
  let description = [{
    The `llhd.net.extract` operation allows to access a range of bits
    of the `$input` operand, starting at the index given by the `$lowBit`
    operand. The result length is defined by the result type.
  }];

  let arguments = (ins NetTypeOf<HWIntegerType>:$input,
                       HWIntegerType:$lowBit);
  let results = (outs NetTypeOf<HWIntegerType>:$result);

  let assemblyFormat = [{
    $input `from` $lowBit attr-dict `:` type($input) `->` type($result)
  }];

  let extraClassDeclaration = [{
    unsigned getResultWidth() { return getLLHDTypeWidth(getResult().getType()); }
    unsigned getInputWidth() { return getLLHDTypeWidth(getInput().getType()); }
  }];
  let hasFolder = true;
}

def NetArraySliceOp : LLHDOp<"net.array_slice", [
  Pure,
  SmallerOrEqualResultTypeWidthConstraint<"result", "input">,
  SameSigPtrArrayElementTypeConstraint<"result", "input">,
  SigPtrIndexBitWidthConstraint<"lowIndex", "input">,
]> {
  let summary = "Get a range of consecutive values from a net of an array";
  let description = [{
    The `llhd.net.array_slice` operation allows to access a sub-range of the
    `$input` operand, starting at the index given by the `$lowIndex`
    operand. The resulting slice length is defined by the result type.
    Returns a net aliasing the elements of the slice.

    Width of 'lowIndex' is defined to be the precise number of bits required to
    index the 'input' array. More precisely: for an input array of size M,
    the width of 'lowIndex' is ceil(log2(M)). Lower and upper bound indexes
    which are larger than the size of the 'input' array results in undefined
    behavior.

    Example:

    ```mlir
    %3 = llhd.net.array_slice %input at %lowIndex :
      (!llhd.net<!hw.array<4xi8>>) -> !llhd.net<!hw.array<2xi8>>
    ```
  }];

  let arguments = (ins NetTypeOf<ArrayType>:$input,
                       HWIntegerType:$lowIndex);
  let results = (outs NetTypeOf<ArrayType>:$result);

  let assemblyFormat = [{
    $input `at` $lowIndex attr-dict `:` type($input) `->` type($result)
  }];

  let extraClassDeclaration = [{
    unsigned getResultWidth() {
      return getLLHDTypeWidth(getResult().getType());
    }
    unsigned getInputWidth() {
      return getLLHDTypeWidth(getInput().getType());
    }
    hw::ArrayType getInputArrayType() {
      return cast<hw::ArrayType>(
        cast<NetType>(getInput().getType()).getNestedType()
      );
    }
    hw::ArrayType getResultArrayType() {
      return cast<hw::ArrayType>(
        cast<NetType>(getResult().getType()).getNestedType()
      );
    }
  }];
  let hasFolder = true;
  let hasCanonicalizeMethod = true;
}

def NetArrayGetOp : LLHDOp<"net.array_get", [
  Pure,
  DeclareOpInterfaceMethods<DestructurableAccessorOpInterface>,
  DeclareOpInterfaceMethods<SafeMemorySlotAccessOpInterface>,
  SigPtrIndexBitWidthConstraint<"index", "input">,
  NetArrayElementTypeConstraint<"result", "input">,
]> {
  let summary = "Extract an element from a net of an array.";
  let description = [{
    The `llhd.net.array_get` operation allows to access the element of the
    `$input` operand at position `$index`. A new net aliasing the element
    will be returned.

    Example:

    ```mlir
    // Returns a !llhd.net<i8>
    %0 = llhd.net.array_get %arr[%index] : !llhd.net<!hw.array<4xi8>>
    ```
  }];

  let arguments = (ins NetTypeOf<ArrayType>:$input, HWIntegerType:$index);
  let results = (outs NetType:$result);

  let assemblyFormat = [{
    $input `[` $index `]` attr-dict `:` type($input)
  }];

  let extraClassDeclaration = [{
    hw::ArrayType getArrayType() {
      return cast<hw::ArrayType>(
        cast<NetType>(getInput().getType()).getNestedType()
      );
    }
  }];
}

def NetStructExtractOp : LLHDOp<"net.struct_extract", [
  Pure,
  DeclareOpInterfaceMethods<DestructurableAccessorOpInterface>,
  DeclareOpInterfaceMethods<SafeMemorySlotAccessOpInterface>,
  DeclareOpInterfaceMethods<InferTypeOpInterface>,
]> {
  let summary = "Extract a field from a net of a struct.";
  let description = [{
    The `llhd.net.struct_extract` operation allows access to the field of the
    `$input` operand given by its name via the `$field` attribute.
    A new net aliasing the field will be returned.

    Example:

    ```mlir
    // Returns a !llhd.net<i8>
    %0 = llhd.net.struct_extract %struct["foo"]
      : !llhd.net<!hw.struct<foo: i8, bar: i16>>
    ```
  }];

  let arguments = (ins NetTypeOf<AnyTypeOf<[StructType, UnionType]>>:$input,
                       StrAttr:$field);
  let results = (outs NetTypeOf<AnyType>:$result);

  let assemblyFormat = [{
    $input `[` $field `]` attr-dict `:` type($input)
  }];

  let extraClassDeclaration = [{
    hw::StructType getStructType() {
      return hw::type_dyn_cast<hw::StructType>(
        cast<NetType>(getInput().getType()).getNestedType()
      );
    }
  }];
}

//===----------------------------------------------------------------------===//
// Processes
//===----------------------------------------------------------------------===//

def ProcessOp : LLHDOp<"process", [
  HasParent<"hw::HWModuleOp">,
  NoRegionArguments,
  ProceduralRegion,
  RecursiveMemoryEffects,
]> {
  let summary = "A process that runs concurrently during simulation";
  let description = [{
    An `llhd.process` op encapsulates a region of IR that executes concurrently
    during simulation. Execution can be suspended using the `llhd.wait`
    terminator, which also includes a list of values that will cause the process
    execution to resume whenever they change. The `llhd.halt` terminator can be
    used to suspend execution forever. The process may have results, in which
    case any `llhd.wait` or `llhd.halt` terminators must provide a list of
    values to yield for the process results whenever execution is suspended. The
    process holds these result values until it is resumed and new result values
    are yielded.

    Example:
    ```mlir
    hw.module @top() {
      %0, %1 = llhd.process -> i42, i9001 {
        llhd.wait yield (%2, %3 : i42, i9001), ^bb1
      ^bb1:
        llhd.halt %4, %5 : i42, i9001
      }
    }
    ```
  }];
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region MinSizedRegion<1>: $body);
  let assemblyFormat = [{
    (`->` type($results)^)?
    attr-dict-with-keyword $body
  }];
  let hasCanonicalizeMethod = 1;
}

def FinalOp : LLHDOp<"final", [
  HasParent<"hw::HWModuleOp">,
  NoRegionArguments,
  ProceduralRegion,
  RecursiveMemoryEffects,
]> {
  let summary = "A process that runs at the end of simulation";
  let description = [{
    An `llhd.final` op encapsulates a region of IR that is to be executed after
    the last time step of a simulation has completed. This can be used to
    implement various forms of state cleanup and tear-down. Some verifications
    ops may also want to check that certain final conditions hold at the end of
    a simulation run.

    The `llhd.wait` terminator is not allowed in `llhd.final` processes since
    there is no later time slot for the execution to resume. Control flow must
    eventually end in an `llhd.halt` terminator.

    Execution order between multiple `llhd.final` ops is undefined.

    Example:
    ```mlir
    hw.module @Foo() {
      llhd.final {
        func.call @printSimulationStatistics() : () -> ()
        llhd.halt
      }
    }
    ```
  }];
  let regions = (region MinSizedRegion<1>: $body);
  let assemblyFormat = "attr-dict-with-keyword $body";
}

def CombinationalOp : LLHDOp<"combinational", [
  HasParent<"hw::HWModuleOp">,
  NoRegionArguments,
  ProceduralRegion,
  RecursiveMemoryEffects,
]> {
  let summary = "A process that runs when any of its operand values change";
  let description = [{
    An `llhd.combinational` op encapsulates a region of IR that executes once at
    the beginning of the simulation, and subsequently whenever any of the values
    used in its body change. Control flow must eventually end in an `llhd.yield`
    terminator. The process may have results, in which case the `llhd.yield`
    terminators must provide a list of values to yield for the process results.
    Whenever any of the values used in the body change, the process reexecutes
    in order to compute updated results.

    This op is commonly used to embed a control-flow description of some
    combinational logic inside the surrounding module's graph region.

    Example:
    ```mlir
    hw.module @Foo() {
      %0, %1 = llhd.combinational -> i42, i9001 {
        cf.cond_br %2, ^bb1(%3, %4 : i42, i9001), ^bb1(%5, %6 : i42, i9001)
      ^bb1(%7: i42, %8: i9001):
        llhd.yield %7, %8 : i42, i9001
      }
    }
    ```
  }];
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region MinSizedRegion<1>:$body);
  let assemblyFormat = [{
    (`->` type($results)^)?
    attr-dict-with-keyword $body
  }];
  let hasCanonicalizeMethod = 1;
}

//===----------------------------------------------------------------------===//
// Terminators
//===----------------------------------------------------------------------===//

def WaitOp : LLHDOp<"wait", [
  AttrSizedOperandSegments,
  ParentOneOf<["ProcessOp", "CoroutineOp"]>,
  Terminator,
]> {
  let summary = "Suspend execution of a process or coroutine";
  let description = [{
    The `llhd.wait` terminator suspends execution of the parent process until
    any of the `observed` values change or a fixed `delay` has passed. Execution
    resumes at the `dest` block with the `destOperands` arguments. The
    `yieldOperands` are yielded as the result values of the parent process.

    Example:
    ```mlir
    llhd.wait ^bb1(%0, %1 : i42, i9001)
    llhd.wait yield (%0, %1 : i42, i9001), ^bb1
    llhd.wait delay %time, ^bb1
    llhd.wait (%0, %1 : i42, i9001), ^bb1
    ```
  }];
  let arguments = (ins
    Variadic<AnyType>:$yieldOperands,
    Optional<LLHDTimeType>:$delay,
    Variadic<HWValueType>:$observed,
    Variadic<AnyType>:$destOperands
  );
  let successors = (successor AnySuccessor:$dest);
  let assemblyFormat = [{
    (`yield` ` ` `(` $yieldOperands^ `:` type($yieldOperands) `)` `,`)?
    (`delay` $delay^ `,`)?
    (`(`$observed^ `:` qualified(type($observed))`)` `,`)?
    $dest (`(` $destOperands^ `:` qualified(type($destOperands)) `)`)?
    attr-dict
  }];
  let hasVerifier = 1;
}

def HaltOp : LLHDOp<"halt", [
  ParentOneOf<["ProcessOp", "FinalOp", "CoroutineOp"]>,
  Terminator,
]> {
  let summary = "Terminate execution of a process or coroutine";
  let description = [{
    The `llhd.halt` terminator suspends execution of the parent process forever,
    effectively terminating it. The `yieldOperands` are yielded as the result
    values of the parent process.

    Example:
    ```mlir
    llhd.halt
    llhd.halt %0, %1 : i42, i9001
    ```
  }];
  let arguments = (ins
    Variadic<AnyType>:$yieldOperands
  );
  let assemblyFormat = [{
    ($yieldOperands^ `:` type($yieldOperands))?
    attr-dict
  }];
  let hasVerifier = 1;
}

def YieldOp : LLHDOp<"yield", [
  ParentOneOf<["CombinationalOp", "GlobalSignalOp"]>,
  Pure,
  ReturnLike,
  Terminator,
]> {
  let summary = "Yield results back from a combinational process";
  let description = [{
    The `llhd.yield` terminator terminates control flow in the parent process
    and yields the `yieldOperands` as the result values of the process.

    Example:
    ```mlir
    llhd.combinational {
      llhd.yield
    }
    %2:2 = llhd.combinational -> i42, i9001 {
      llhd.yield %0, %1 : i42, i9001
    }
    ```
  }];
  let arguments = (ins Variadic<AnyType>:$yieldOperands);
  let assemblyFormat = [{
    ($yieldOperands^ `:` type($yieldOperands))?
    attr-dict
  }];
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Coroutines
//===----------------------------------------------------------------------===//

def CoroutineOp : LLHDOp<"coroutine", [
  IsolatedFromAbove,
  FunctionOpInterface,
  SymbolName, SymbolVisibility, Symbol,
  RegionKindInterface,
  ProceduralRegion,
  RecursiveMemoryEffects,
]> {
  let summary = "Define a coroutine";
  let description = [{
    The `llhd.coroutine` op defines a suspendable subroutine that can be called
    from processes or other coroutines. It represents the lowered form of a
    SystemVerilog task. Unlike regular functions, coroutines can suspend
    execution using `llhd.wait` and terminate using `llhd.halt`, just like
    processes. Calling a coroutine via `llhd.call_coroutine` suspends the caller
    until the coroutine returns.

    Example:
    ```mlir
    llhd.coroutine @waitForClk(%clk: !llhd.ref<i1>) {
      %0 = llhd.prb %clk : !llhd.ref<i1>
      llhd.wait (%clk : !llhd.ref<i1>), ^resume
    ^resume:
      llhd.return
    }
    ```
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    TypeAttrOf<FunctionType>:$function_type,
    OptionalAttr<StrAttr>:$sym_visibility,
    OptionalAttr<DictArrayAttr>:$arg_attrs,
    OptionalAttr<DictArrayAttr>:$res_attrs
  );
  let results = (outs);
  let regions = (region MinSizedRegion<1>:$body);

  let hasCustomAssemblyFormat = 1;

  let builders = [
    OpBuilder<(ins "mlir::StringAttr":$sym_name,
                   "mlir::TypeAttr":$function_type), [{
      build($_builder, $_state, sym_name, function_type,
            /*sym_visibility=*/mlir::StringAttr(),
            /*arg_attrs=*/nullptr, /*res_attrs=*/nullptr);
    }]>,
    OpBuilder<(ins "mlir::StringRef":$sym_name,
                   "mlir::FunctionType":$function_type), [{
      build($_builder, $_state,
            $_builder.getStringAttr(sym_name),
            mlir::TypeAttr::get(function_type),
            /*sym_visibility=*/mlir::StringAttr(),
            /*arg_attrs=*/nullptr, /*res_attrs=*/nullptr);
    }]>,
  ];

  let extraClassDeclaration = [{
    static mlir::RegionKind getRegionKind(unsigned index) {
      return mlir::RegionKind::SSACFG;
    }

    /// Returns the argument types of this coroutine.
    mlir::ArrayRef<mlir::Type> getArgumentTypes() {
      return getFunctionType().getInputs();
    }

    /// Returns the result types of this coroutine.
    mlir::ArrayRef<mlir::Type> getResultTypes() {
      return getFunctionType().getResults();
    }

    //===------------------------------------------------------------------===//
    // CallableOpInterface
    //===------------------------------------------------------------------===//

    mlir::Region *getCallableRegion() { return &getBody(); }
  }];
}

def CallCoroutineOp : LLHDOp<"call_coroutine", [
  CallOpInterface,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
]> {
  let summary = "Call a coroutine";
  let description = [{
    The `llhd.call_coroutine` op calls an `llhd.coroutine`. The calling process
    or coroutine suspends until the callee returns. This is only valid inside a
    process or another coroutine.

    Example:
    ```mlir
    llhd.call_coroutine @waitForClk(%clk) : (!llhd.ref<i1>) -> ()
    ```
  }];

  let arguments = (ins FlatSymbolRefAttr:$callee, Variadic<AnyType>:$operands);
  let results = (outs Variadic<AnyType>);

  let assemblyFormat = [{
    $callee `(` $operands `)` attr-dict `:` functional-type(operands, results)
  }];

  let builders = [
    OpBuilder<(ins "CoroutineOp":$coroutine,
                   CArg<"mlir::ValueRange", "{}">:$operands), [{
      build($_builder, $_state, coroutine.getFunctionType().getResults(),
            mlir::SymbolRefAttr::get(coroutine), operands);
    }]>,
  ];

  let extraClassDeclaration = [{
    operand_range getArgOperands() {
      return getOperands();
    }
    MutableOperandRange getArgOperandsMutable() {
      return getOperandsMutable();
    }

    mlir::CallInterfaceCallable getCallableForCallee() {
      return (*this)->getAttrOfType<mlir::SymbolRefAttr>("callee");
    }

    void setCalleeFromCallable(mlir::CallInterfaceCallable callee) {
      (*this)->setAttr(getCalleeAttrName(),
                       llvm::cast<mlir::SymbolRefAttr>(callee));
    }

    /// CallOpInterface requires ArgAndResultAttrsOpInterface, which needs
    /// methods to get/set per-argument and per-result attributes. Call sites
    /// don't carry these attributes, so we stub them out as no-ops.
    mlir::ArrayAttr getArgAttrsAttr() { return nullptr; }
    mlir::ArrayAttr getResAttrsAttr() { return nullptr; }
    void setArgAttrsAttr(mlir::ArrayAttr args) {}
    void setResAttrsAttr(mlir::ArrayAttr args) {}
    mlir::Attribute removeArgAttrsAttr() { return nullptr; }
    mlir::Attribute removeResAttrsAttr() { return nullptr; }
  }];
}

def ReturnOp : LLHDOp<"return", [
  HasParent<"CoroutineOp">,
  Terminator,
]> {
  let summary = "Return from a coroutine";
  let description = [{
    The `llhd.return` op terminates execution of the enclosing
    `llhd.coroutine` and returns control to the caller. It is the coroutine
    equivalent of `llhd.halt` for processes.

    Example:
    ```mlir
    llhd.coroutine @myTask() {
      llhd.return
    }
    ```
  }];
  let arguments = (ins Variadic<AnyType>:$operands);
  let assemblyFormat = [{
    ($operands^ `:` type($operands))?
    attr-dict
  }];
}

#endif // CIRCT_DIALECT_LLHD_LLHDOPS_TD
