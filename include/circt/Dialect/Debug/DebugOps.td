//===- DebugOps.td - Debug dialect operations --------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_DEBUG_DEBUGOPS_TD
#define CIRCT_DIALECT_DEBUG_DEBUGOPS_TD

include "circt/Dialect/Debug/DebugDialect.td"
include "circt/Dialect/Debug/DebugTypes.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"

class DebugOp<string mnemonic, list<Trait> traits = []> :
  Op<DebugDialect, mnemonic, traits>;

def VariableKind : I32EnumAttr<"VariableKind",
    "source variable kind", [
      I32EnumAttrCase<"Input", 0, "input">,
      I32EnumAttrCase<"Output", 1, "output">,
      I32EnumAttrCase<"InOut", 2, "inout">,
      I32EnumAttrCase<"Wire", 3, "wire">,
      I32EnumAttrCase<"Reg", 4, "reg">,
      I32EnumAttrCase<"Node", 5, "node">
    ]> {
  let cppNamespace = "circt::debug";
}


def ScopeOp : DebugOp<"scope"> {
  let summary = "Define a scope for debug values";
  let description = [{
    Creates an additional level of hierarchy in the DI, a "scope", which can be
    used to group variables and other scopes.

    Operations such as `hw.module` introduce an implicit scope. All debug
    operations within a module are added to that implicit scope, unless they
    have an explicit `scope` operand. Providing an explicit scope can be used to
    represent inlined modules.

    Scopes in DI do not necessarily have to correspond to levels of a module
    hierarchy. They can also be used to model things like control flow scopes,
    call stacks, and other source-language concepts.

    A local `dbg.scope`, `dbg.instance`, or `dbg.current_scope` operation
    supplies the optional parent scope.
  }];
  let arguments = (ins
    StrAttr:$instanceName,
    StrAttr:$moduleName,
    Optional<ScopeType>:$scope
  );
  let results = (outs ScopeType:$result);
  let assemblyFormat = [{
    $instanceName `,` $moduleName (`scope` $scope^)? attr-dict
  }];
}


def CurrentScopeOp : DebugOp<"current_scope", [Pure]> {
  let summary = "Return the implicit scope of the enclosing module";
  let results = (outs ScopeType:$result);
  let assemblyFormat = "attr-dict";
}


def ModuleOp : DebugOp<"module", [SymbolName, SymbolVisibility, Symbol]> {
  let summary = "Describe a source module independently of its hardware module";
  let description = [{
    The symbol identifies the source module even after inlining removes its
    hardware definition. The `name` entry gives the source module name.

    ```mlir
    dbg.module @LeafInfo {name = "SourceLeaf"}
    ```
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    DictionaryAttr:$metadata
  );
  let assemblyFormat = "$sym_name $metadata prop-dict attr-dict";
  let hasVerifier = 1;
}


def InstanceOp : DebugOp<"instance", [SymbolUserOpInterface]> {
  let summary = "Define the debug scope of a source instance";
  let description = [{
    Like `dbg.scope`, this operation creates a child scope. The symbol
    reference points to a `dbg.module` shared by instances of the same
    source module.

    ```mlir
    %left = dbg.instance "left", @LeafInfo
    dbg.variable "x", %x scope %left : i8
    ```
  }];
  let arguments = (ins
    StrAttr:$instanceName,
    FlatSymbolRefAttr:$moduleRef,
    Optional<ScopeType>:$scope
  );
  let results = (outs ScopeType:$result);
  let assemblyFormat = [{
    $instanceName `,` $moduleRef (`scope` $scope^)? attr-dict
  }];
  let extraClassDeclaration = [{
    mlir::LogicalResult verifySymbolUses(mlir::SymbolTableCollection &symbolTable);
  }];
}


def VariableOp : DebugOp<"variable"> {
  let summary = "A named value to be captured in debug info";
  let description = [{
    Marks a value to be tracked in DI under the given name. The `dbg.variable`
    operation is useful to represent named values in a source language. For
    example, ports, constants, parameters, variables, nodes, or name aliases can
    all be represented as a variable. In combination with `dbg.array` and
    `dbg.struct`, complex aggregate source language values can be described and
    reconstituted from individual IR values. The `dbg.variable` operation acts
    as a tracker that follows the evolution of its assigned value throughout the
    compiler's pass pipelines. The debug info analysis uses this op to populate
    a module's scope with named source language values, and to establish how
    these source language values can be reconstituted from the actual IR values
    present at the end of compilation.

    An enum-typed variable embeds a `dbg.enum` value, which carries the named
    variants. Source-language type information is not carried on the variable
    itself; wrap the value in a `dbg.value` to attach it.

    The optional `kind` describes the source declaration even if the compiler
    rewrites the value. It distinguishes ports (`input`, `output`, `inout`),
    wires (`wire`), registers (`reg`), and named expressions (`node`).

    See the rationale for examples and details. See the `dbg.scope` operation
    for additional details on how to use the `scope` operand.
  }];
  let arguments = (ins
    StrAttr:$name,
    AnyType:$value,
    Optional<ScopeType>:$scope,
    OptionalAttr<VariableKind>:$kind
  );
  let assemblyFormat = [{
    $name `,` $value (`scope` $scope^)? (`kind` $kind^)? attr-dict
        `:` type($value)
  }];
  let builders = [
    OpBuilder<(ins "::mlir::StringAttr":$name, "::mlir::Value":$value,
                   "::mlir::Value":$scope), [{
      build($_builder, $_state, name, value, scope, VariableKindAttr{});
    }]>,
    OpBuilder<(ins "::llvm::StringRef":$name, "::mlir::Value":$value,
                   "::mlir::Value":$scope), [{
      build($_builder, $_state, $_builder.getStringAttr(name), value, scope);
    }]>
  ];
}


def ValueOp : DebugOp<"value"> {
  let summary = "Attach source-language metadata to a value";
  let description = [{
    Annotates an SSA value with a source type name and location.
    The result is a metadata wrapper accepted wherever other debug operations
    accept plain values (`dbg.variable`, `dbg.struct`, `dbg.array`); consumers
    unwrap it to reach the underlying value. Keeping the metadata on a
    separate wrapper keeps `dbg.variable` and the aggregate ops orthogonal to
    source-language type information.

    An enum-typed value embeds a `dbg.enum`, so no enum linkage is carried on
    the wrapper itself. Freshly-created ops with no users are tolerated by
    the verifier to accommodate construction patterns; any surviving user
    must be a debug-dialect op.
  }];
  let arguments = (ins
    AnyType:$value,
    OptionalAttr<StrAttr>:$typeName
  );
  let results = (outs ValueType:$result);
  let assemblyFormat = [{
    $value (`typeName` $typeName^)? attr-dict `:` type($value)
  }];
  let hasVerifier = 1;
}

def EnumOp : DebugOp<"enum", [Pure]> {
  let summary = "Interpret an integer value as an enumeration";
  let description = [{
    Wraps an integer value as a tag-only (C-style) enumeration, producing an
    enum-typed debug value. Behaves like a cast: the `value` operand is the raw
    integer tag, and `variantsMap` provides the `name -> tag` mapping consumers
    use to reconstruct the named variant. The result is an ordinary value that
    can be embedded in `dbg.variable`, `dbg.struct`, and `dbg.array` just like
    any other debug value, so enum tracking needs no separate definition op,
    scope, or subfield linkage.

    `enumTypeName` names the source type. Use a qualified name to distinguish
    types with the same local name.

    This models tag-only enums: `variantsMap` is keyed by variant name with
    `IntegerAttr` tags and has no slot for per-variant payload types, so
    data-carrying variants are out of scope.
  }];
  let arguments = (ins
    AnyType:$value,
    StrAttr:$enumTypeName,
    DictionaryAttr:$variantsMap
  );
  let results = (outs EnumType:$result);
  let assemblyFormat = [{
    $value `,` $enumTypeName `,` $variantsMap attr-dict `:` type($value)
  }];
  let hasVerifier = 1;
}

def StructOp : DebugOp<"struct", [
  Pure,
  PredOpTrait<"number of fields and names match",
    CPred<"$fields.size() == $names.size()">>
]> {
  let summary = "Aggregate values into a struct";
  let description = [{
    Creates a struct aggregate from a list of names and values. The `dbg.struct`
    operation allows for struct-like source language values to be captured in
    the debug info. This includes structs, unions, bidirectional bundles,
    interfaces, classes, and other similar structures.

    See the rationale for examples and details.
  }];
  let arguments = (ins Variadic<AnyType>:$fields, StrArrayAttr:$names);
  let results = (outs StructType:$result);
  let hasCustomAssemblyFormat = 1;
}


def ArrayOp : DebugOp<"array", [Pure, SameTypeOperands]> {
  let summary = "Aggregate values into an array";
  let description = [{
    Creates an array aggregate from a list of values. The first operand is
    placed at array index 0. The last operand is placed at the highest array
    index. The `dbg.array` operation allows for array-like source language
    values to be captured in the debug info. This includes arrays, or in the
    case of SystemVerilog, packed and unpacked arrays, lists, sequences, queues,
    FIFOs, channels, and vectors.

    See the rationale for examples and details.
  }];
  let arguments = (ins Variadic<AnyType>:$elements);
  let results = (outs ArrayType:$result);
  let hasCustomAssemblyFormat = 1;
}

#endif // CIRCT_DIALECT_DEBUG_DEBUGOPS_TD
