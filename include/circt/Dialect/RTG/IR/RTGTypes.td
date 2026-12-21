//===- RTGTypes.td - RTG types -----------------------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This describes the RTG types.
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_RTG_IR_RTGTYPES_TD
#define CIRCT_DIALECT_RTG_IR_RTGTYPES_TD

include "circt/Dialect/RTG/IR/RTGDialect.td"
include "mlir/IR/AttrTypeBase.td"

class RTGTypeDef<string name, list<Trait> traits = []>
  : TypeDef<RTGDialect, name, traits>;

class RTGFlatSymbolRefParameter<string desc> :
    AttrOrTypeParameter<"::mlir::FlatSymbolRefAttr", desc> {
  let parser = [{
    [&]() -> ::mlir::FailureOr<::mlir::FlatSymbolRefAttr> {
      ::mlir::SymbolRefAttr reference;
      if ($_parser.parseAttribute(reference))
        return ::mlir::failure();
      auto flatReference =
          ::llvm::dyn_cast<::mlir::FlatSymbolRefAttr>(reference);
      if (!flatReference)
        return ::mlir::failure();
      return flatReference;
    }()
  }];
}

//===----------------------------------------------------------------------===//
// Sequence Types
//===----------------------------------------------------------------------===//

def SequenceType : RTGTypeDef<"Sequence"> {
  let summary = "handle to a sequence or sequence family";
  let description = [{
    An SSA value of this type refers to a sequence if the list of element types
    is empty or a sequence family if there are elements left to be substituted.
  }];

  let parameters = (ins OptionalArrayRefParameter<
                          "mlir::Type", "element types">:$elementTypes);

  let mnemonic = "sequence";
  let assemblyFormat = "(`<` $elementTypes^ `>`)?";
}

def RandomizedSequenceType : RTGTypeDef<"RandomizedSequence"> {
  let summary = "handle to a fully randomized sequence";
  let description = [{
    Sequences can contain operations to randomize their content in various ways.
    A sequence of this type is guaranteed to not have any such operations
    anymore (transitively).
  }];

  let mnemonic = "randomized_sequence";
}

def FullySubstitutedSequenceType : DialectType<RTGDialect,
    CPred<"llvm::isa<rtg::SequenceType>($_self) && "
          "llvm::cast<rtg::SequenceType>($_self).getElementTypes().empty()">,
    "fully substituted sequence type", "::circt::rtg::SequenceType">,
  BuildableType<
    "::circt::rtg::SequenceType::get($_builder.getContext(), " #
                                    "llvm::ArrayRef<::mlir::Type>{})">;

//===----------------------------------------------------------------------===//
// Types for common datastructures
//===----------------------------------------------------------------------===//

def SetType : RTGTypeDef<"Set"> {
  let summary = "a set of values";
  let description = [{
    This type represents a standard set datastructure. It does not make any
    assumptions about the underlying implementation. Thus a hash set, tree set,
    etc. can be used in a backend.
  }];

  let parameters = (ins "::mlir::Type":$elementType);

  let mnemonic = "set";
  let assemblyFormat = "`<` $elementType `>`";

  let builders = [
    TypeBuilderWithInferredContext<(ins "::mlir::Type":$elementType),
      "return $_get(elementType.getContext(), elementType);">,
  ];
}

def BagType : RTGTypeDef<"Bag"> {
  let summary = "a bag of values";
  let description = [{
    This type represents a standard bag/multiset datastructure. It does not make
    any assumptions about the underlying implementation.
  }];

  let parameters = (ins "::mlir::Type":$elementType);

  let mnemonic = "bag";
  let assemblyFormat = "`<` $elementType `>`";

  let builders = [
    TypeBuilderWithInferredContext<(ins "::mlir::Type":$elementType),
      "return $_get(elementType.getContext(), elementType);">,
  ];
}

class SetTypeOf<Type elementType> : ContainerType<
  elementType, SetType.predicate, 
  "llvm::cast<rtg::SetType>($_self).getElementType()", "set">;

class BagTypeOf<Type elementType> : ContainerType<
  elementType, BagType.predicate,
  "llvm::cast<rtg::BagType>($_self).getElementType()", "bag">;

def DictType : RTGTypeDef<"Dict"> {
  let summary = "a dictionary";
  let description = [{
    This type is a dictionary with a static set of entries. This datatype does
    not make any assumptions about how the values are stored (could be a struct,
    a map, etc.). Furthermore, two values of this type should be considered
    equivalent if they have the same set of entry names and types and the values
    match for each entry, independent of the order.
  }];

  let parameters = (ins
    ArrayRefParameter<"::circt::rtg::DictEntry", "dict entries">:$entries);

  let extraClassDeclaration = [{
    /// Checks if the types of the dictionary entries match the ones in the
    /// given type range. The dictionary entries are sorted by ascending names.
    bool entryTypesMatch(mlir::TypeRange types) const;
  }];

  let mnemonic = "dict";

  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}

def StructType : RTGTypeDef<"Struct"> {
  let summary = "a nominal struct type";
  let description = [{
    A struct type refers to a module-level `rtg.struct.decl` symbol, which
    defines its field names and types.
  }];
  let parameters = (ins
    RTGFlatSymbolRefParameter<"struct declaration">:$declaration);
  let mnemonic = "struct";
  let assemblyFormat = "`<` $declaration `>`";
  let extraClassDeclaration = [{
    ::mlir::LogicalResult verifySymbolUses(
        ::mlir::Operation *op,
        ::mlir::SymbolTableCollection &symbolTable) const;
  }];
}

def VariantType : RTGTypeDef<"Variant"> {
  let summary = "a nominal variant type";
  let description = [{
    A variant type refers to a module-level `rtg.variant.decl` symbol, which
    defines its constructor names and types.
  }];
  let parameters = (ins
    RTGFlatSymbolRefParameter<"variant declaration">:$declaration);
  let mnemonic = "variant";
  let assemblyFormat = "`<` $declaration `>`";
  let extraClassDeclaration = [{
    ::mlir::LogicalResult verifySymbolUses(
        ::mlir::Operation *op,
        ::mlir::SymbolTableCollection &symbolTable) const;
  }];
}

def ArrayType : RTGTypeDef<"Array"> {
  let summary = "an array type with dynamic size";
  let description = [{
    Represents an array type with dynamic size. The array contains elements of
    the specified type only.
  }];

  let parameters = (ins "::mlir::Type":$elementType);

  let mnemonic = "array";
  let assemblyFormat = "`<` $elementType `>`";

  let builders = [
    TypeBuilderWithInferredContext<(ins "mlir::Type":$elementType),
      "return $_get(elementType.getContext(), elementType);">,
  ];
}

class ArrayTypeOf<Type elementType> : ContainerType<
  elementType, ArrayType.predicate,
  "llvm::cast<rtg::ArrayType>($_self).getElementType()", "array">,
  SameBuildabilityAs<elementType,
    "::circt::rtg::ArrayType::get($_builder.getContext(), " #
    elementType.builderCall # ")">;

def MapType : RTGTypeDef<"Map"> {
  let summary = "a map from keys to values";
  let description = [{
    This type represents a standard map/dictionary datastructure. It does not
    make any assumptions about the underlying implementation. Thus a hash map,
    tree map, etc. can be used in a backend. It does not guarentee deterministic
    iteration.
  }];

  let parameters = (ins "::mlir::Type":$keyType, "::mlir::Type":$valueType);

  let mnemonic = "map";
  let assemblyFormat = "`<` $keyType `->` $valueType `>`";

  let builders = [
    TypeBuilderWithInferredContext<(ins "::mlir::Type":$keyType,
                                        "::mlir::Type":$valueType),
      "return $_get(keyType.getContext(), keyType, valueType);">,
  ];
}

class MapTypeOf<Type keyType, Type valueType> : Type<
  And<[
    MapType.predicate,
    SubstLeaves<"$_self", "llvm::cast<rtg::MapType>($_self).getKeyType()",
                keyType.predicate>,
    SubstLeaves<"$_self", "llvm::cast<rtg::MapType>($_self).getValueType()",
                valueType.predicate>
  ]>,
  "map of " # keyType.summary # " keys to " # valueType.summary # " values",
  "::circt::rtg::MapType">;

def TupleType : RTGTypeDef<"Tuple"> {
  let summary = "a tuple of zero or more fields";
  let description = [{
    This type represents a tuple of zero or more fields. The fields can be
    of any type. The builtin tuple type is not used because it does not allow
    zero fields.
  }];

  let parameters = (ins
    OptionalArrayRefParameter<"::mlir::Type", "tuple field types">:$fieldTypes);

  let mnemonic = "tuple";
  let assemblyFormat = "(`<` $fieldTypes^ `>`)?";
}

def EnvType : RTGTypeDef<"Env"> {
  let summary = "opaque closure environment";
  let description = [{
    An opaque, type-erased environment value used by closure wrappers.
  }];

  let mnemonic = "env";
}

def StringType : RTGTypeDef<"String"> {
  let summary = "a string type";

  let mnemonic = "string";
  let assemblyFormat = "";
}

//===----------------------------------------------------------------------===//
// Types for ISA targets
//===----------------------------------------------------------------------===//

class RTGISATypeDef<string name, string mnemo, list<Trait> traits = []>
  : RTGTypeDef<name, traits> { let mnemonic = "isa." # mnemo; }


def LabelType : RTGISATypeDef<"Label", "label"> {
  let summary = "a reference to a label";
  let description = [{
    This type represents a label. Payload dialects can add operations to cast
    from this type to an immediate type they can use as an operand to an
    instruction or allow an operand of this type directly.
  }];

  let assemblyFormat = "";
}

def MemoryType : RTGISATypeDef<"Memory", "memory"> {
  let summary = "handle to a memory";
  let description = [{
    This type is used to represent memory resources that are allocated from
    memory blocks and can be accessed and manipulated by payload dialect
    operations.
  }];

  let parameters = (ins "uint32_t":$addressWidth);
  let assemblyFormat = "`<` $addressWidth `>`";
}

class MemoryWithAddressWidth<int width> : Type<
  And<[MemoryType.predicate,
       CPred<"llvm::cast<::circt::rtg::MemoryType>($_self).getAddressWidth() == " #
             width>]>,
  "a " # width # "-bit addressable memory">,
  BuildableType<"::circt::rtg::MemoryType::get($_builder.getContext(), " #
                width # ")"> {
  int addressWidth = width;
}

def MemoryBlockType : RTGISATypeDef<"MemoryBlock", "memory_block"> {
  let summary = "handle to a memory block";
  let description = [{
    A memory block is representing a continuous region in a memory map with a
    fixed size and base address. It can refer to actual memory or a memory
    mapped device.

    It is assumed that there is only a single address space.
  }];

  let parameters = (ins "uint32_t":$addressWidth);
  let assemblyFormat = "`<` $addressWidth `>`";
}

def ISAMemory : AnyTypeOf<[MemoryType, AnySignlessInteger, LabelType]>;

class ISAMemoryWithAddressWidth<int width> : AnyTypeOf<[
  MemoryWithAddressWidth<width>,
  I<width>,
  LabelType]>;

def RTG_MutType : RTGTypeDef<"Mut"> {
  let mnemonic = "mut";
  let summary = "mutable cell holding a value of type T";
  let description = [{
    A mutable cell holding a single elaboration-time value.  Created by
    `rtg.mut_create`; lives only during elaboration and never appears in
    emitted assembly.
  }];

  let parameters = (ins "::mlir::Type":$elementType);
  let assemblyFormat = "`<` $elementType `>`";

  let builders = [
    TypeBuilderWithInferredContext<(ins "::mlir::Type":$elementType),
      "return $_get(elementType.getContext(), elementType);">,
  ];
}

def ContinuationType : RTGTypeDef<"Continuation"> {
  let mnemonic = "continuation";
  let summary = "first-class continuation value";
  let description = [{
    A first-class continuation value.  `T` is the type the performer receives
    back (i.e., what `rtg.resume` provides).  Use `NoneType` for void effects.
  }];

  let parameters = (ins "::mlir::Type":$resumeType);
  let assemblyFormat = "`<` $resumeType `>`";

  let builders = [
    TypeBuilderWithInferredContext<(ins "::mlir::Type":$resumeType),
      "return $_get(resumeType.getContext(), resumeType);">,
  ];
}

#endif // CIRCT_DIALECT_RTG_IR_RTGTYPES_TD
