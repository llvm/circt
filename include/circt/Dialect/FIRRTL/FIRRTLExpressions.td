//===- FIRRTLExpressions.td - FIRRTL expression ops --------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This describes the MLIR ops for FIRRTL expressions.
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_FIRRTL_FIRRTLEXPRESSIONS_TD
#define CIRCT_DIALECT_FIRRTL_FIRRTLEXPRESSIONS_TD

include "circt/Dialect/FIRRTL/FIRRTLDialect.td"
include "circt/Dialect/FIRRTL/FIRRTLTypes.td"
include "circt/Dialect/FIRRTL/FIRRTLEnums.td"
include "circt/Dialect/HW/HWAttributesNaming.td"
include "circt/Dialect/HW/HWOpInterfaces.td"
include "circt/Dialect/HW/HWTypes.td"
include "circt/Types.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def SameOperandsIntTypeKind : NativeOpTrait<"SameOperandsIntTypeKind"> {
  let cppNamespace = "::circt::firrtl";
}

// A common base class for operations that implement type inference and parsed
// argument validation.
class FIRRTLExprOp<string mnemonic, list<Trait> traits = []> :
    FIRRTLOp<mnemonic, traits # [HasCustomSSAName, InferTypeOpInterface, Pure]> {

  // The narrow operation-specific type inference method. Operations can
  // override this with an inline declaration for the class header, or just
  // leave it as is and implement the function in a cpp file.
  code inferTypeDecl = [{
    /// Infer the return type of this operation.
    static FIRRTLType inferReturnType(ValueRange operands,
                                      mlir::DictionaryAttr attrs,
                                      mlir::PropertyRef properties,
                                      mlir::RegionRange regions,
                                      std::optional<Location> loc);
  }];


  // Additional class declarations to emit alongside the type inference.
  code firrtlExtraClassDeclaration = "";

  // Declaration of the InferTypeOpInterface method. This is a default
  // implementation, using the inferType and inferTypeDecl machinery, but
  // subclasses can override this to omit it or provide something else.
  code inferReturnTypesDecl = [{
    /// Infer the return types of this operation. This is called by the
    /// `InferTypeOpInterface`. We simply forward to a narrower
    /// operation-specific implementation which is sufficient for FIRRTL ops.
    static LogicalResult inferReturnTypes(MLIRContext *context,
                                          std::optional<Location> loc,
                                          ValueRange operands,
                                          DictionaryAttr attrs,
                                          mlir::PropertyRef properties,
                                          mlir::RegionRange regions,
                                          SmallVectorImpl<Type> &results) {
      auto type = inferReturnType(operands, attrs, properties, regions, loc);
      if (!type)
        return failure();
      results.push_back(type);
      return success();
    }
  }];

  let extraClassDeclaration = firrtlExtraClassDeclaration # inferTypeDecl #
      inferReturnTypesDecl # [{
    // Returns when two result types are compatible for this op; method used by
    // InferTypeOpInterface.
    static bool isCompatibleReturnTypes(TypeRange l, TypeRange r) {
      if (l.size () != r.size())
        return false;
      for (auto [l, r] : llvm::zip(l, r)) {
        if (!areAnonymousTypesEquivalent(l, r))
          return false;
      }
      return true;
    }
  }];
}

def ConstantOp : FIRRTLOp<"constant",
      [Pure, ConstantLike, FirstAttrDerivedResultType,
       HasCustomSSAName]> {
  let summary = "Produce a constant value";
  let description = [{
    The constant operation produces a constant value of SInt or UInt type, it
    never produces a zero bit wide result.
    ```
      %result = firrtl.constant 42 : t1
    ```
    }];

  let arguments = (ins APSIntAttr:$value);
  let results = (outs IntType:$result);
  let hasCustomAssemblyFormat = 1;

  let builders = [
    OpBuilder<(ins "IntType":$type, "const APInt &":$value)>,
    OpBuilder<(ins "const APSInt &":$value)>
  ];
  let hasFolder = 1;
  let hasVerifier = 1;
}

def SpecialConstantOp : FIRRTLOp<"specialconstant",
      [Pure, ConstantLike, HasCustomSSAName]> {
  let summary = "Produce a constant Reset or Clock value";
  let description = [{
    The constant operation produces a constant value of Reset, AsyncReset, or
    Clock type. The value can only be 0 or 1.
    ```
      %result = firrtl.specialconstant 1 : !firrtl.clock
    ```
    }];

  let arguments = (ins BoolAttr:$value);
  let results = (outs
    AnyTypeOf<[ClockType, ResetType, AsyncResetType]>:$result);

  let hasCustomAssemblyFormat = 1;
  let hasFolder = 1;
}

def AggregateConstantOp : FIRRTLOp<"aggregateconstant", [Pure, ConstantLike]> {
  let summary = "Produce a constant of a passive aggregate value";
  let description = [{
    The constant operation produces a constant value of an aggregate type.  The
    type must be passive.  Clock and reset values are supported.
    For nested aggregates, embedded arrays are used.
    ```
      %result = firrtl.aggregateconstant [1, 2, 3] : !firrtl.bundle<a: uint<8>, b: uint<5>, c: uint<4>>
      %result = firrtl.aggregateconstant [1, 2, 3] : !firrtl.vector<uint<8>, 3>
      %result = firrtl.aggregateconstant [[1, 2], [3, 5]] : !firrtl.vector<!firrtl.bundle<a: uint<8>, b: uint<5>>, 2>
    ```
  }];

  let extraClassDeclaration = [{
    Attribute getAttributeFromFieldID(uint64_t fieldID);
  }];

  let arguments = (ins ArrayAttr:$fields);
  let results = (outs AggregateType:$result);

  let assemblyFormat = "$fields attr-dict `:` type($result)";
  let hasFolder = 1;
  let hasVerifier = 1;
}

def BundleCreateOp : FIRRTLOp<"bundlecreate", [Pure]> {
  let summary = "Produce a bundle value";
  let description = [{
    Create an bundle from component values.  This is equivalent in terms of
    flow to creating a node.
    ```
      %result = firrtl.bundlecreate %1, %2, %3 : !firrtl.bundle<a: uint<8>, b: uint<5>, c: uint<4>>
    ```
  }];

  let arguments = (ins Variadic<FIRRTLBaseType>:$fields);
  let results = (outs BundleType:$result);

  let assemblyFormat = "$fields attr-dict `:` functional-type($fields, $result)";
  let hasVerifier = 1;
  let hasFolder = 1;
}

def VectorCreateOp : FIRRTLOp<"vectorcreate", [Pure]> {
  let summary = "Produce a vector value";
  let description = [{
    Create a vector from component values.  This is equivalent in terms of
    flow to creating a node. The first operand indicates 0-th element of
    the result.
    ```
      %result = firrtl.vectorcreate %1, %2, %3 : !firrtl.vector<uint<8>, 3>

    ```
  }];

  let arguments = (ins Variadic<FIRRTLBaseType>:$fields);
  let results = (outs FVectorType:$result);

  let assemblyFormat = "$fields attr-dict `:` functional-type($fields, $result)";
  let hasVerifier = 1;
  let hasFolder = 1;
}

def FEnumCreateOp : FIRRTLOp<"enumcreate"> {
  let summary = "Produce a enum value";
  let description = [{
    Create an enum from tag and value.
    ```mlir
      %result = firrtl.enumcreate field-name(%input) : !firrtl.enum<None: uint<0>, Some: uint<8>>

    ```
  }];

  let arguments = (ins I32Attr:$fieldIndex, FIRRTLBaseType:$input);
  let results = (outs FEnumType:$result);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;

  let builders = [
    OpBuilder<(ins "FEnumType":$resultType, "StringRef":$fieldName, "Value":$input), [{
      auto fieldIndex = resultType.getElementIndex(fieldName);
      assert(fieldIndex.has_value() && "invalid type constructor");
      return build($_builder, $_state, resultType, (uint32_t)*fieldIndex, input);
    }]>
  ];

  let extraClassDeclaration = [{
    /// Return the name attribute of the accessed field.
    StringAttr getFieldNameAttr() {
      return getResult().getType().base().getElementNameAttr(getFieldIndex());
    }

    /// Return the name of the accessed field.
    StringRef getFieldName() {
      return getFieldNameAttr().getValue();
    }
  }];
}


def InvalidValueOp : FIRRTLOp<"invalidvalue",
      [MemoryEffects<[MemAlloc]>, HasCustomSSAName]> {
  let summary = "InvalidValue primitive";
  let description = [{
    The InvalidValue operation returns an invalid value of a specified type:
    ```
      %result = firrtl.invalid : !firrtl.uint<1>
    ```

    This corresponds to the FIRRTL invalidate operation without the implicit
    connect semantics.  Each invalid op produces a unique invalid value.
    InvalidOp is not constant-like
  }];

  let arguments = (ins);
  let results = (outs FIRRTLBaseType:$result);
  let hasCanonicalizeMethod = 1;
  let hasFolder = 1;

  let assemblyFormat = "attr-dict `:` qualified(type($result))";
}

class BaseSubfieldOp<string name, Type btype, Type rtype> : FIRRTLExprOp<name> {
  let summary = "Extract a subfield of another value";
  let description = [{
    The subfield expression refers to a subelement of an expression with a
    bundle type.
    ```
      %result = firrtl.}] # name # [{ %input[field-name] : !input-type
    ```
    }];

  let arguments = (ins btype:$input, I32Attr:$fieldIndex);
  let results = (outs rtype:$result);
  let hasVerifier = 1;
  let hasCustomAssemblyFormat = 1;

  let builders = [
    OpBuilder<(ins "Value":$input, "StringRef":$fieldName), [{
      auto bundleType = firrtl::type_cast<}] # btype # [{>(input.getType());
      auto fieldIndex = bundleType.getElementIndex(fieldName);
      assert(fieldIndex.has_value() && "subfield operation to unknown field");
      return build($_builder, $_state, input, *fieldIndex);
    }]>
  ];

  let inferTypeDecl = [{
    static FIRRTLType inferReturnType(Type inType , uint32_t fieldIndex,
                                      std::optional<Location> loc);

    static FIRRTLType inferReturnType(ValueRange operands,
                                      mlir::DictionaryAttr attrs,
                                      mlir::PropertyRef properties,
                                      mlir::RegionRange regions,
                                      std::optional<Location> loc) {
      Adaptor adaptor(operands, attrs, properties, regions);
      return inferReturnType(adaptor.getInput().getType(),
                             adaptor.getFieldIndex(),
                             loc);
    }
  }];

  let firrtlExtraClassDeclaration = [{
    using InputType = }] # btype # [{;

    /// Return true if the specified field is flipped.
    bool isFieldFlipped();

    /// Return a `FieldRef` to the accessed field.
    FieldRef getAccessedField() {
      return FieldRef(getInput(), firrtl::type_cast<InputType>(getInput().getType())
                                            .getFieldID(getFieldIndex()));
    }

    /// Return the name of the accessed field.
    StringRef getFieldName() {
      return firrtl::type_cast<InputType>(getInput().getType()).getElementName(getFieldIndex());
    }
  }];
}

def SubfieldOp : BaseSubfieldOp<"subfield", BundleType, FIRRTLBaseType> {
  let hasFolder = 1;
  let hasCanonicalizer = 1;
}
def OpenSubfieldOp : BaseSubfieldOp<"opensubfield", OpenBundleType, FIRRTLType>;

def SubindexOp : FIRRTLExprOp<"subindex"> {
  let summary = "Extract an element of a vector value";
  let description = [{
    The subindex expression statically refers, by index, to a subelement
    of an expression with a vector type. The index must be a non-negative
    integer and cannot be equal to or exceed the length of the vector it
    indexes.
    ```
      %result = firrtl.subindex %input[index] : t1
    ```
    }];

  let arguments = (ins FVectorType:$input, I32Attr:$index);
  let results = (outs FIRRTLBaseType:$result);
  let hasFolder = 1;
  let hasCanonicalizer = 1;

  let assemblyFormat =
     "$input `[` $index `]` attr-dict `:` qualified(type($input))";

  let inferTypeDecl = [{
    static FIRRTLType inferReturnType(Type inType , uint32_t fieldIndex,
                                      std::optional<Location> loc);

    static FIRRTLType inferReturnType(ValueRange operands,
                                      mlir::DictionaryAttr attrs,
                                      mlir::PropertyRef properties,
                                      mlir::RegionRange regions,
                                      std::optional<Location> loc) {
      Adaptor adaptor(operands, attrs, properties, regions);
      return inferReturnType(adaptor.getInput().getType(),
                             adaptor.getIndex(), loc);
    }
  }];

  let firrtlExtraClassDeclaration = [{
    /// Return a `FieldRef` to the accessed field.
    FieldRef getAccessedField() {
      return FieldRef(getInput(), getInput().getType().base().getFieldID(getIndex()));
    }
    using InputType = FVectorType;
  }];
}

def OpenSubindexOp : FIRRTLExprOp<"opensubindex"> {
  let summary = "Extract an element of a vector value";
  let description = [{
    The subindex expression statically refers, by index, to a subelement
    of an expression with a vector type. The index must be a non-negative
    integer and cannot be equal to or exceed the length of the vector it
    indexes.
    ```
      %result = firrtl.opensubindex %input[index] : t1
    ```
    }];

  let arguments = (ins OpenVectorType:$input, I32Attr:$index);
  let results = (outs FIRRTLType:$result);

  let assemblyFormat =
     "$input `[` $index `]` attr-dict `:` qualified(type($input))";

  let inferTypeDecl = [{
    static FIRRTLType inferReturnType(Type inType , uint32_t fieldIndex,
                                      std::optional<Location> loc);

    static FIRRTLType inferReturnType(ValueRange operands,
                                      mlir::DictionaryAttr attrs,
                                      mlir::PropertyRef properties,
                                      mlir::RegionRange regions,
                                      std::optional<Location> loc) {
      Adaptor adaptor(operands, attrs, properties, regions);
      return inferReturnType(adaptor.getInput().getType(),
                             adaptor.getIndex(), loc);
    }
  }];

  let firrtlExtraClassDeclaration = [{
    /// Return a `FieldRef` to the accessed field.
    FieldRef getAccessedField() {
      return FieldRef(getInput(), getInput().getType().getFieldID(getIndex()));
    }

    using InputType = OpenVectorType;
  }];
}

def SubaccessOp : FIRRTLExprOp<"subaccess"> {
  let summary = "Extract a dynamic element of a vector value";
  let description = [{
    The subaccess expression dynamically refers to a subelement of a
    vector-typed expression using a calculated index. The index must be an
    expression with an unsigned integer type.
    ```
      %result = firrtl.subaccess %input[%idx] : t1, t2
    ```
    }];

  let arguments = (ins FVectorType:$input, UIntType:$index);
  let results = (outs FIRRTLBaseType:$result);

  let assemblyFormat =
     "$input `[` $index `]` attr-dict `:` qualified(type($input)) `,` qualified(type($index))";

  let hasCanonicalizer = true;
  let inferTypeDecl = [{
    static FIRRTLType inferReturnType(Type inType, Type indexType,
                                      std::optional<Location> loc);

    static FIRRTLType inferReturnType(ValueRange operands, DictionaryAttr attrs,
                                      PropertyRef properties,
                                      mlir::RegionRange regions,
                                      std::optional<Location> loc) {
      Adaptor adaptor(operands, attrs, properties, regions);
      auto inType = adaptor.getInput().getType();
      auto indexType = adaptor.getIndex().getType();
      return inferReturnType(inType, indexType, loc);
    }
  }];
}

def IsTagOp : FIRRTLExprOp<"istag"> {
  let summary = "Test the active variant of an enumeration";
  let description = [{
    This operation is used to test the active variant of an enumeration. The
    tag tested for must be one of the possible variants of the input type.  If
    the tag is the currently active variant the result will be 1, otherwise the
    result will be 0.

    Example:
    ```mlir
      %0 = firrtl.istag A %v : !firrtl.enum<A: UInt<0>, B: UInt<0>>
    ```
  }];
  let arguments = (ins FEnumType:$input, I32Attr:$fieldIndex);
  let results = (outs UInt1Type:$result);
  let hasVerifier = 1;
  let hasCustomAssemblyFormat = 1;
  let builders = [
    OpBuilder<(ins "Value":$input, "StringRef":$fieldName), [{
      auto enumType = firrtl::type_cast<FEnumType>(input.getType());
      auto fieldIndex = enumType.getElementIndex(fieldName);
      assert(fieldIndex.has_value() && "subtag operation to unknown field");
      return build($_builder, $_state, input, *fieldIndex);
    }]>
  ];

  let firrtlExtraClassDeclaration = [{
    /// Return the name of the accessed field.
    StringAttr getFieldNameAttr() {
      return firrtl::type_cast<FEnumType>(getInput().getType())
        .getElementNameAttr(getFieldIndex());
    }

    /// Return the name of the accessed field.
    StringRef getFieldName() {
      return getFieldNameAttr().getValue();
    }
  }];
}

def SubtagOp : FIRRTLExprOp<"subtag"> {
  let summary = "Extract an element of a enum value";
  let description = [{
    The subtag expression refers to a subelement of a
    enum-typed expression.
    ```
      %result = firrtl.subtag %input[field-name] : !input-type
    ```
    }];

  let arguments = (ins FEnumType:$input, I32Attr:$fieldIndex);
  let results = (outs FIRRTLBaseType:$result);
  let hasVerifier = 1;
  let hasCustomAssemblyFormat = 1;

  let builders = [
    OpBuilder<(ins "Value":$input, "StringRef":$fieldName), [{
      auto enumType = firrtl::type_cast<FEnumType>(input.getType());
      auto fieldIndex = enumType.getElementIndex(fieldName);
      assert(fieldIndex.has_value() && "subtag operation to unknown field");
      return build($_builder, $_state, input, *fieldIndex);
    }]>
  ];

  let firrtlExtraClassDeclaration = [{
    /// Return the name of the accessed field.
    StringAttr getFieldNameAttr() {
      return getInput().getType().base().getElementNameAttr(getFieldIndex());
    }

    /// Return the name of the accessed field.
    StringRef getFieldName() {
      return getFieldNameAttr().getValue();
    }
  }];
}

def TagExtractOp : FIRRTLExprOp<"tagextract", [InferTypeOpInterface]> {
  let summary = "Extract the tag from a value";
  let description = [{
    The tagextract expression returns the binary value of the current tag of an
    enum value.
    ```
      %result = firrtl.tagextract %input : !input-type
    ```
    }];

  let arguments = (ins FEnumType:$input);
  let results = (outs UIntType:$result);
  let assemblyFormat = "$input attr-dict `:` qualified(type($input))";

  let inferTypeDecl = [{
    static FIRRTLType inferReturnType(FIRRTLType input,
                                      std::optional<Location> loc);

    static FIRRTLType inferReturnType(ValueRange operands,
                                      DictionaryAttr attrs,
                                      PropertyRef properties,
                                      mlir::RegionRange regions,
                                      std::optional<Location> loc) {
      Adaptor adaptor(operands, attrs, properties, regions);
      auto input = firrtl::type_cast<FIRRTLType>(adaptor.getInput().getType());
      return inferReturnType(input, loc);
    }
  }];
}

def MultibitMuxOp : FIRRTLExprOp<"multibit_mux"> {
  let summary = "Multibit multiplexer";
  let description = [{
    The multibit mux expression dynamically selects operands. The
    index must be an expression with an unsigned integer type.
    ```
      %result = firrtl.multibit_mux %index,
                %v_{n-1}, ..., %v_2, %v_1, %v_0  : t1, t2
    ```
    The order of operands is defined in the same way as hw dialect.
    For the example above, if `%index` is 0, then the value is `%v_0`.
    }];

  let arguments = (ins UIntType:$index, Variadic<FIRRTLBaseType>:$inputs);
  let results = (outs FIRRTLBaseType:$result);
  let hasCustomAssemblyFormat = 1;
  let hasFolder = true;
  let hasCanonicalizeMethod = true;
}

//===----------------------------------------------------------------------===//
// Primitive Operations
//===----------------------------------------------------------------------===//

/// PrimOp is a FIRRTLOp without side effects.
class PrimOp<string mnemonic, list<Trait> traits = []> :
    FIRRTLExprOp<mnemonic, traits> {
  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// Binary Operations
//===----------------------------------------------------------------------===//

// Base class for binary primitive operators.
class BinaryPrimOp<string mnemonic, Type lhsType, Type rhsType, Type resultType,
                   list<Trait> traits = []> : PrimOp<mnemonic, traits> {
  let arguments = (ins lhsType:$lhs, rhsType:$rhs);
  let results = (outs resultType:$result);

  let assemblyFormat = [{
    $lhs `,` $rhs  attr-dict `:`
       `(` qualified(type($lhs)) `,` qualified(type($rhs)) `)` `->` qualified(type($result))
  }];

  // Give concrete operations a chance to set a type inference callback. If left
  // empty, a declaration for `inferReturnType` will be emitted that the
  // operation is expected to implement.
  code inferType = "";
  let inferTypeDecl = !if(!empty(inferType), [{
    /// Infer the return type of this binary operation.
    static FIRRTLType inferReturnType(FIRRTLType lhs, FIRRTLType rhs,
                                      std::optional<Location> loc);
    }], !subst("$_infer", inferType, [{
    /// Infer the return type of this binary operation.
    static FIRRTLType inferReturnType(FIRRTLType lhs, FIRRTLType rhs,
                                      std::optional<Location> loc) {
      return $_infer(lhs, rhs, loc);
    }
  }])) # [{
    /// Infer the return type of this operation.
    static FIRRTLType inferReturnType(ValueRange operands,
                                      mlir::DictionaryAttr attrs,
                                      PropertyRef properties,
                                      mlir::RegionRange regions,
                                      std::optional<Location> loc
                                      ) {
      Adaptor adaptor(operands, attrs, properties, regions);
      return inferReturnType(firrtl::type_cast<FIRRTLType>(adaptor.getLhs().getType()),
                             firrtl::type_cast<FIRRTLType>(adaptor.getRhs().getType()),
                             loc);
    }
  }];
}

// A binary operation on two integer-typed arguments of the same kind.
class IntBinaryPrimOp<string mnemonic, Type resultType,
                      list<Trait> traits = []> :
   BinaryPrimOp<mnemonic, IntType, IntType, resultType,
                traits # [SameOperandsIntTypeKind]>;

let inferType = "impl::inferAddSubResult" in {
  let hasCanonicalizer = true in {
    def AddPrimOp : IntBinaryPrimOp<"add", IntType, [Commutative]>;
    def SubPrimOp : IntBinaryPrimOp<"sub", IntType>;
  }
}

def MulPrimOp : IntBinaryPrimOp<"mul", IntType, [Commutative]>;
def DivPrimOp : IntBinaryPrimOp<"div", IntType> {
  let description = [{
    Divides the first argument (the numerator) by the second argument
    (the denominator) truncating the result (rounding towards zero).

    **If the denominator is zero, the result is undefined.**

    The compiler may optimize this undefined behavior in any way it
    wants. Notably `div(a, a)` will be optimized to `1`. This may cause
    erroneous formal equivalence mismatches between unoptimized and
    optimized FIRRTL dialects that are separately converted to Verilog.
  }];
}
def RemPrimOp : IntBinaryPrimOp<"rem", IntType>;
let inferType = "impl::inferBitwiseResult" in {
  let hasCanonicalizer = true in {
    def AndPrimOp : IntBinaryPrimOp<"and", UIntType, [Commutative]>;
    def OrPrimOp  : IntBinaryPrimOp<"or",  UIntType, [Commutative]>;
    def XorPrimOp : IntBinaryPrimOp<"xor", UIntType, [Commutative]>;
  }
}

// Element-wise and/or/xor operations whose result and operands are 1d vectors with
// a same type. Apply bitwise operation to each element.
let inferType = "impl::inferElementwiseResult" in
let hasFolder = 0 in {
  def ElementwiseAndPrimOp : BinaryPrimOp<"elementwise_and", 1DVecIntType,
                                1DVecIntType, 1DVecUIntType, [Commutative]>;
  def ElementwiseOrPrimOp  : BinaryPrimOp<"elementwise_or", 1DVecIntType,
                                1DVecIntType, 1DVecUIntType, [Commutative]>;
  def ElementwiseXorPrimOp : BinaryPrimOp<"elementwise_xor", 1DVecUIntType,
                                1DVecIntType, 1DVecUIntType, [Commutative]>;
}

// Comparison Operations
let inferType = "impl::inferComparisonResult" in {
  let hasCanonicalizer = true in {
    def LEQPrimOp : IntBinaryPrimOp<"leq", UInt1Type>;
    def LTPrimOp  : IntBinaryPrimOp<"lt",  UInt1Type>;
    def GEQPrimOp : IntBinaryPrimOp<"geq", UInt1Type>;
    def GTPrimOp  : IntBinaryPrimOp<"gt",  UInt1Type>;
  }
  let hasCanonicalizeMethod = true in {
    def EQPrimOp  : IntBinaryPrimOp<"eq",  UInt1Type, [Commutative]>;
    def NEQPrimOp : IntBinaryPrimOp<"neq", UInt1Type, [Commutative]>;
  }
}

def CatPrimOp : FIRRTLExprOp<"cat"> {
  let arguments = (ins Variadic<IntType>:$inputs);
  let results = (outs UIntType:$result);

  let assemblyFormat = "$inputs attr-dict `:` functional-type($inputs, $result)";

  let hasFolder = 1;
  let hasCanonicalizer = 1;
}

def DShlPrimOp  : BinaryPrimOp<"dshl", IntType, UIntType, IntType>  {
  let description = [{
    A dynamic shift left operation. The width of `$result` is expanded to
    `width($lhs) + 1 << width($rhs) - 1`.
  }];
  let hasCanonicalizer = true;
}
def DShlwPrimOp : BinaryPrimOp<"dshlw", IntType, UIntType, IntType> {
  let description = [{
    A dynamic shift left operation same as 'dshl' but with different width rule.
    The width of `$result` is equal to `$lhs`.
  }];
}
def DShrPrimOp  : BinaryPrimOp<"dshr", IntType, UIntType, IntType> {
  let hasCanonicalizer = true;
}

//===----------------------------------------------------------------------===//
// Unary Operations
//===----------------------------------------------------------------------===//

// Base class for binary primitive operators.
class UnaryPrimOp<string mnemonic, Type srcType, Type resultType,
                  list<Trait> traits = []> : PrimOp<mnemonic, traits> {
  let arguments = (ins srcType:$input);
  let results = (outs resultType:$result);

  let assemblyFormat =
    "$input attr-dict `:` functional-type($input, $result)";

  // Give concrete operations a chance to set a type inference callback. If left
  // empty, a declaration for `inferReturnType` will be emitted that the
  // operation is expected to implement.
  code inferType = "";
  let inferTypeDecl = !if(!empty(inferType), [{
    /// Infer the return type of this binary operation.
    static FIRRTLType inferReturnType(FIRRTLType input,
                                      std::optional<Location> loc);
    }], !subst("$_infer", inferType, [{
    /// Infer the return type of this binary operation.
    static FIRRTLType inferReturnType(FIRRTLType input,
                                      std::optional<Location> loc) {
      return $_infer(input, loc);
    }
  }])) # [{
    /// Infer the return type of this operation.
    static FIRRTLType inferReturnType(ValueRange operands,
                                      mlir::DictionaryAttr attrs,
                                      PropertyRef properties,
                                      mlir::RegionRange regions,
                                      std::optional<Location> loc
                                      ) {
      Adaptor adaptor(operands, attrs, properties, regions);
      return inferReturnType(firrtl::type_cast<FIRRTLType>(adaptor.getInput().getType()),
                             loc);
    }
  }];

}

def SizeOfIntrinsicOp : UnaryPrimOp<"int.sizeof", FIRRTLBaseType, UInt32Type>;

let hasCanonicalizer=1 in {
  def AsSIntPrimOp : UnaryPrimOp<"asSInt", FIRRTLBaseType, SIntType>;
  def AsUIntPrimOp : UnaryPrimOp<"asUInt", FIRRTLBaseType, UIntType>;
  def CvtPrimOp : UnaryPrimOp<"cvt", IntType, SIntType>;
}
def AsAsyncResetPrimOp
  : UnaryPrimOp<"asAsyncReset", OneBitCastableType, AsyncResetType>;
def AsResetPrimOp : UnaryPrimOp<"asReset", UInt1Type, ResetType>;
def AsClockPrimOp : UnaryPrimOp<"asClock", OneBitCastableType, ClockType>;
def NegPrimOp : UnaryPrimOp<"neg", IntType, SIntType>;
let hasCanonicalizer = true in
def NotPrimOp : UnaryPrimOp<"not", IntType, UIntType>;

let inferType = "impl::inferReductionResult" in {
  let hasCanonicalizer = 1 in {
    def AndRPrimOp : UnaryPrimOp<"andr", IntType, UInt1Type> {
      let description = [{
        Horizontally reduce a value to one bit, using the 'and' operation to merge
        bits.  `andr(x)` is equivalent to `concat(x, 1b1) == ~0`.  As such, it
        returns 1 for zero-bit-wide operands.
      }];
    }
    def OrRPrimOp : UnaryPrimOp<"orr", IntType, UInt1Type> {
      let description = [{
        Horizontally reduce a value to one bit, using the 'or' operation to merge
        bits.  `orr(x)` is equivalent to `concat(x, 1b0) != 0`.  As such, it
        returns 0 for zero-bit-wide operands.
      }];
    }
    def XorRPrimOp : UnaryPrimOp<"xorr", IntType, UInt1Type> {
      let description = [{
        Horizontally reduce a value to one bit, using the 'xor' operation to merge
        bits.  `xorr(x)` is equivalent to `popcount(concat(x, 1b0)) & 1`.  As
        such, it returns 0 for zero-bit-wide operands.
      }];
    }
  }
}

//===----------------------------------------------------------------------===//
// Other Operations
//===----------------------------------------------------------------------===//

def BitsPrimOp : PrimOp<"bits"> {
  let arguments = (ins IntType:$input, I32Attr:$hi, I32Attr:$lo);
  let results = (outs UIntType:$result);

  let assemblyFormat =
    "$input $hi `to` $lo attr-dict `:` functional-type($input, $result)";

  let description = [{
    The `bits` operation extracts the bits between `hi` (inclusive) and `lo`
    (inclusive) from `input`.  `hi` must be greater than or equal to `lo`. Both
    `hi` and `lo` must be non-negative and less than the bit width of `input`.
    The result is `hi - lo + 1` bits wide.
  }];

  let inferTypeDecl = [{
    static FIRRTLType inferReturnType(FIRRTLType input, int64_t high,
                                      int64_t low, std::optional<Location> loc);

    static FIRRTLType inferReturnType(ValueRange operands,
                                      DictionaryAttr attrs,
                                      PropertyRef properties,
                                      mlir::RegionRange regions,
                                      std::optional<Location> loc) {
      Adaptor adaptor(operands, attrs, properties, regions);
      auto input = firrtl::type_cast<FIRRTLType>(adaptor.getInput().getType());
      auto high = adaptor.getHiAttr().getValue().getSExtValue();
      auto low = adaptor.getLoAttr().getValue().getSExtValue();
      return inferReturnType(input, high, low, loc);
    }
  }];
  let hasCanonicalizer = true;
}

def HeadPrimOp : PrimOp<"head"> {
  let arguments = (ins IntType:$input, I32Attr:$amount);
  let results = (outs UIntType:$result);

  let assemblyFormat =
    "$input `,` $amount attr-dict `:` functional-type($input, $result)";

  let inferTypeDecl = [{
    static FIRRTLType inferReturnType(FIRRTLType input, int64_t amount,
                                      std::optional<Location> loc);

    static FIRRTLType inferReturnType(ValueRange operands,
                                      DictionaryAttr attrs,
                                      PropertyRef properties,
                                      mlir::RegionRange regions,
                                      std::optional<Location> loc) {
      Adaptor adaptor(operands, attrs, properties, regions);
      auto input = firrtl::type_cast<FIRRTLType>(adaptor.getInput().getType());
      auto amount = adaptor.getAmountAttr().getValue().getSExtValue();
      return inferReturnType(input, amount, loc);
    }
  }];

  let hasCanonicalizeMethod = true;
}

def MuxPrimOp : PrimOp<"mux"> {
  let arguments = (ins UIntLTE1OrUnsizedType:$sel, PassiveType:$high,
                       PassiveType:$low);
  let results = (outs PassiveType:$result);

  let assemblyFormat =
    "`(` operands `)` attr-dict `:` functional-type(operands, $result)";

  let inferTypeDecl = [{
    static FIRRTLType inferReturnType(FIRRTLType sel, FIRRTLType high,
                                      FIRRTLType low, std::optional<Location> loc);

    static FIRRTLType inferReturnType(ValueRange operands,
                                      DictionaryAttr attrs,
                                      PropertyRef properties,
                                      mlir::RegionRange regions,
                                      std::optional<Location> loc) {
      Adaptor adaptor(operands, attrs, properties, regions);
      auto sel = firrtl::type_cast<FIRRTLType>(adaptor.getSel().getType());
      auto high = firrtl::type_cast<FIRRTLType>(adaptor.getHigh().getType());
      auto low = firrtl::type_cast<FIRRTLType>(adaptor.getLow().getType());
      return inferReturnType(sel, high, low, loc);
    }
  }];

  let hasCanonicalizer = true;
}

def PadPrimOp : PrimOp<"pad"> {
  let arguments = (ins IntType:$input, I32Attr:$amount);
  let results = (outs IntType:$result);

  let assemblyFormat =
    "$input `,` $amount attr-dict `:` functional-type($input, $result)";

  let description = [{
    Pad the input out to an `amount` wide integer, sign extending or zero
    extending according to `input`s type.  If `amount` is less than the existing
    width of `input`, then input is unmodified.
  }];

  let inferTypeDecl = [{
    static FIRRTLType inferReturnType(FIRRTLType input, int64_t amount,
                                      std::optional<Location> loc);

    static FIRRTLType inferReturnType(ValueRange operands,
                                      DictionaryAttr attrs,
                                      PropertyRef properties,
                                      mlir::RegionRange regions,
                                      std::optional<Location> loc) {
      Adaptor adaptor(operands, attrs, properties, regions);
      auto input = firrtl::type_cast<FIRRTLType>(adaptor.getInput().getType());
      auto amount = adaptor.getAmountAttr().getValue().getSExtValue();
      return inferReturnType(input, amount, loc);
    }
  }];
}

class ShiftPrimOp<string mnemonic> : PrimOp<mnemonic> {
  let arguments = (ins IntType:$input, I32Attr:$amount);
  let results = (outs IntType:$result);

  let assemblyFormat =
    "$input `,` $amount attr-dict `:` functional-type($input, $result)";

  let inferTypeDecl = [{
    static FIRRTLType inferReturnType(FIRRTLType input, int64_t amount,
                                      std::optional<Location> loc);

    static FIRRTLType inferReturnType(ValueRange operands,
                                      DictionaryAttr attrs,
                                      PropertyRef properties,
                                      mlir::RegionRange regions,
                                      std::optional<Location> loc) {
      Adaptor adaptor(operands, attrs, properties, regions);
      auto input = firrtl::type_cast<FIRRTLType>(adaptor.getInput().getType());
      auto amount = adaptor.getAmountAttr().getValue().getSExtValue();
      return inferReturnType(input, amount, loc);
    }
  }];
}

def ShlPrimOp : ShiftPrimOp<"shl"> {
  let description = [{
    The `shl` operation concatenates `amount` zero bits to the least significant
    end of `input`. `amount` must be non-negative.
  }];
}

def ShrPrimOp : ShiftPrimOp<"shr"> {
  let description = [{
    The `shr` operation truncates least significant `amount` bits from `input`.
    If `amount` is greater than of equal to `width(input)`, the value will be
    zero for unsigned types and the sign bit for signed types. `amount` must be
    non-negative.
  }];

  let hasCanonicalizeMethod = true;
}

def TailPrimOp : PrimOp<"tail"> {
  let arguments = (ins IntType:$input, I32Attr:$amount);
  let results = (outs UIntType:$result);

  let assemblyFormat =
    "$input `,` $amount attr-dict `:` functional-type($input, $result)";

  let description = [{
    The `tail` operation truncates the `amount` most significant bits from
    `input`.  `amount` must be non-negative and less than or equal to the bit
    width of e. The result is `width(input)-amount` bits wide.
  }];

  let inferTypeDecl = [{
    static FIRRTLType inferReturnType(FIRRTLType input, int64_t amount,
                                      std::optional<Location> loc);

    static FIRRTLType inferReturnType(ValueRange operands,
                                      DictionaryAttr attrs,
                                      PropertyRef properties,
                                      mlir::RegionRange regions,
                                      std::optional<Location> loc) {
      Adaptor adaptor(operands, attrs, properties, regions);
      auto input = firrtl::type_cast<FIRRTLType>(adaptor.getInput().getType());
      auto amount = adaptor.getAmountAttr().getValue().getSExtValue();
      return inferReturnType(input, amount, loc);
    }
  }];

  let hasCanonicalizeMethod = true;
}

//===----------------------------------------------------------------------===//
// Target Specific Intrinsics
//===----------------------------------------------------------------------===//

def Mux2CellIntrinsicOp : PrimOp<"int.mux2cell"> {
  let summary = [{
    an intrinsic lowered into 2-to-1 MUX cell in synthesis tools.
  }];

  let description = [{
    This intrinsic exposes a low-level API to use 2-to-1 MUX cell in backend
    synthesis tool. At FIRRTL level, this operation participates
    the inference process in the same way as a normal mux operation.
  }];

  let arguments = (ins UIntLTE1OrUnsizedType:$sel, PassiveType:$high,
                       PassiveType:$low);
  let results = (outs PassiveType:$result);

  let hasCanonicalizer = true;

  let assemblyFormat =
    "`(` operands `)` attr-dict `:` functional-type(operands, $result)";
}

def Mux4CellIntrinsicOp : PrimOp<"int.mux4cell"> {
  let summary = [{
    an intrinsic lowered into 4-to-1 MUX cell in synthesis tools.
  }];

  let description = [{
    This intrinsic exposes a low-level API to use 4-to-1 MUX cell in backend
    synthesis tool. At FIRRTL level, this operation participates
    the inference process as a sugar of mux operation chains.
  }];

  let arguments = (ins UIntLTE2OrUnsizedType:$sel, PassiveType:$v3,
                       PassiveType:$v2, PassiveType:$v1,
                       PassiveType:$v0);
  let results = (outs PassiveType:$result);

  let hasCanonicalizer = true;

  let assemblyFormat =
    "`(` operands `)` attr-dict `:` functional-type(operands, $result)";
}

//===----------------------------------------------------------------------===//
// Verbatim
//===----------------------------------------------------------------------===//

def VerbatimExprOp : FIRRTLOp<"verbatim.expr",
    [Pure, HasCustomSSAName,
     DeclareOpInterfaceMethods<InnerRefUserOpInterface>,
     DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Expression that expands to a value given SystemVerilog text";
  let description = [{
    This operation produces a typed value expressed by a string of
    SystemVerilog.  This can be used to access macros and other values that are
    only sensible as Verilog text.

    The text string is expected to have the highest precedence, so you should
    include parentheses in the string if it isn't a single token.  This is also
    assumed to not have side effects (use `sv.verbatim` if you need them).

    `firrtl.verbatim.expr` allows operand substitutions with `{{0}}` syntax.
  }];

  let arguments = (ins StrAttr:$text, Variadic<AnyType>:$substitutions,
                       DefaultValuedAttr<NameRefArrayAttr,"{}">:$symbols);
  let results = (outs FIRRTLBaseType:$result);
  let assemblyFormat = [{
    $text (`(` $substitutions^ `)`)?
    `:` functional-type($substitutions, $result) attr-dict
  }];

  let builders = [
    OpBuilder<(ins "Type":$resultType, "Twine":$text,
                   CArg<"ValueRange", "{}">:$substitutions,
                   CArg<"ArrayRef<Attribute>", "{}">:$symbols), [{
      build(odsBuilder, odsState, resultType, odsBuilder.getStringAttr(text),
            substitutions, odsBuilder.getArrayAttr(symbols));
    }]>
  ];
}

def VerbatimWireOp : FIRRTLOp<"verbatim.wire",
    [Pure, HasCustomSSAName,
     DeclareOpInterfaceMethods<InnerRefUserOpInterface>,
     DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Expression with wire semantics that expands to a value given "
                "SystemVerilog text";
  let description = [{
    This operation produces a typed value with wire semantics, expressed by a
    string of SystemVerilog. This can be used to access macros and other values
    that are only sensible as Verilog text.

    The text string is expected to have the highest precedence, so you should
    include parentheses in the string if it isn't a single token. This is also
    assumed to not have side effects (use `sv.verbatim` if you need them).

    `firrtl.verbatim.wire` allows operand substitutions with `{{0}}` syntax.
  }];

  let arguments = (ins StrAttr:$text, Variadic<AnyType>:$substitutions,
                       DefaultValuedAttr<NameRefArrayAttr,"{}">:$symbols);
  let results = (outs FIRRTLBaseType:$result);
  let assemblyFormat = [{
    $text (`(` $substitutions^ `)`)?
    `:` functional-type($substitutions, $result) attr-dict
  }];

  let builders = [
    OpBuilder<(ins "Type":$resultType, "Twine":$text,
                   CArg<"ValueRange", "{}">:$substitutions,
                   CArg<"ArrayRef<Attribute>", "{}">:$symbols), [{
      build(odsBuilder, odsState, resultType, odsBuilder.getStringAttr(text),
            substitutions, odsBuilder.getArrayAttr(symbols));
    }]>
  ];
}

//===----------------------------------------------------------------------===//
// Special inference Operations
//===----------------------------------------------------------------------===//

// This assumes operands are ground types without explicitly checking
class SameGroundTypeOperandConstness<string a, string b>
  : PredOpTrait<
      "operand constness must match",
      CPred<"isConst($" # a # ".getType()) == isConst($" # b # ".getType())">>;

def UninferredResetCastOp : FIRRTLOp<"resetCast", [HasCustomSSAName, Pure, SameGroundTypeOperandConstness<"input", "result">]> {
  let description = [{
    Cast between reset types.  This is used to enable matchingconnects early in
    the pipeline by isolating all uninferred reset connections to a single op.
  }];
  let arguments = (ins AnyResetType:$input);
  let results = (outs AnyResetType:$result);
  let hasFolder = 1;
  let assemblyFormat =
    "$input attr-dict `:` functional-type($input, $result)";
}

def ConstCastOp : FIRRTLOp<"constCast", [HasCustomSSAName, Pure]> {
  let description = [{
    Cast from a 'const' to a non-'const' type.
    ```
    %result = firrtl.constCast %in : (!firrtl.const.t1) -> !firrtl.t1
    ```
  }];
  let arguments = (ins PassiveType:$input);
  let results = (outs PassiveType:$result);
  let hasVerifier = 1;
  let assemblyFormat =
    "$input attr-dict `:` functional-type($input, $result)";
}

//===----------------------------------------------------------------------===//
// Conversions to/from fixed-width signless integer types in standard dialect.
//===----------------------------------------------------------------------===//

// This operation converts from a struct to a bundle
// type, or visa-versa.  FIRRTL source/destination types must be passive.
def HWStructCastOp : FIRRTLOp<"hwStructCast", [Pure]> {
  let arguments = (ins AnyType:$input);
  let results = (outs AnyType:$result);

  let assemblyFormat =
    "$input attr-dict `:` functional-type($input, $result)";

  let hasVerifier = 1;
}

def BitCastOp: FIRRTLOp<"bitcast", [Pure]> {
  let summary = [{
    Reinterpret one value to another value of the same size and
    potentially different type. This op is lowered to hw::BitCastOp.
  }];

  let arguments = (ins FIRRTLBaseType:$input);
  let results = (outs PassiveType:$result);
  let hasVerifier = 1;
  let hasFolder = 1;

  let assemblyFormat = "$input attr-dict `:` functional-type($input, $result)";
}

//===----------------------------------------------------------------------===//
// Properties
//===----------------------------------------------------------------------===//

// The object.subfield op is different from other expressions, because its
// result corresponds to a port, which can have foreign (not firrtl) types.
// For this reason, the object.subfield op is incompatible with the
// FIRRTLExprOp base class.
def ObjectSubfieldOp : FIRRTLOp<"object.subfield",
    [Pure, DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let summary = "Extract an element of an object";
  let description = [{
    The object.subfield expression refers to a subelement of an object.
    ```mlir
    %field = firrtl.object.subfield %object[field] : !firrt.class<@Class(field: !firrtl.string)>
    ```
  }];
  let arguments = (ins ClassType:$input, I32Attr:$index);
  let results = (outs PropertyType:$result);
  let hasCustomAssemblyFormat = true;
  let hasVerifier = false;
  let extraClassDeclaration = [{
    /// Infer the return type of this operation.
    /// Note: In contrast to other ops, this function infers a generic Type,
    /// in order to support foreign types in ports.

    static Type inferReturnType(Type inType , uint32_t fieldIndex,
                                      std::optional<Location> loc);

    static Type inferReturnType(ValueRange operands,
                                mlir::DictionaryAttr attrs,
                                mlir::PropertyRef properties,
                                mlir::RegionRange regions,
                                std::optional<Location> loc) {
      Adaptor adaptor(operands, attrs, properties, regions);
      return inferReturnType(adaptor.getInput().getType(),
                             adaptor.getIndex(), loc);
    }

    /// Return a `FieldRef` to the accessed field.
    FieldRef getAccessedField() {
      auto input = getInput();
      auto index = getIndex();
      auto inputType = input.getType();
      auto fieldID = inputType.getFieldID(index);
      return FieldRef(input, fieldID);
    }
  }];
}

def ObjectAnyRefCastOp : FIRRTLOp<"object.anyref_cast", [Pure]> {
  let summary = "Cast object reference to anyref.";
  let description = [{
    Cast any object reference to AnyRef type. This is needed for passing objects
    of a known class to sinks that accept any reference.

    Example
    ```
      %0= firrtl.object.anyref_cast %object : !firrtl.class<@Foo()>
    ```
    }];

  let arguments = (ins ClassType:$input);
  let results = (outs AnyRefType:$result);

  let assemblyFormat =
     "$input attr-dict `:` type($input)";
}

def DomainAnyRefCastOp : FIRRTLOp<"domain.anyref_cast", [Pure]> {
  let summary = "Cast domain reference to anyref.";
  let description = [{
    Cast a domain reference to AnyRef type.  This is primarily used for allowing
    domain fields to refer to other domains.

    Example
    ```
      %0 = firrtl.domain.anyref_cast %domain : !firrtl.domain<@ClockDomain()>
    ```

    Note: this has no FIRRTL textual representation, like `object.anyref_cast`,
    and is created as needed during parsing and elided during emission.
  }];

  let arguments = (ins DomainType:$input);
  let results = (outs AnyRefType:$result);

  let assemblyFormat = "$input attr-dict `:` type($input)";
}

def StringConstantOp : FIRRTLOp<"string", [Pure, ConstantLike]> {
  let summary = "Produce a constant string value";
  let description = [{
    Produces a constant value of string type.

    Example:
    ```mlir
    %0 = firrtl.string "hello world"
    ```
  }];
  let arguments = (ins StrAttr:$value);
  let results = (outs StringType:$result);
  let hasFolder = 1;
  let assemblyFormat = "$value attr-dict";
}

def FIntegerConstantOp : FIRRTLOp<"integer", [Pure, ConstantLike]> {
  let summary = "Produce a constant integer value";
  let description = [{
    Produces a constant value of integer type.

    Example:
    ```mlir
    %0 = firrtl.integer 42
    ```
  }];
  let arguments = (ins APSIntAttr:$value);
  let results = (outs FIntegerType:$result);
  let hasFolder = 1;
  let hasCustomAssemblyFormat = true;
  let hasVerifier = true;
}

def UnresolvedPathOp : FIRRTLOp<"unresolved_path", [Pure]> {
  let summary = "Produce a path value";
  let description = [{
    Produces a value which represents a path to the target in a design.

    Example:
    ```mlir
    0 = firrtl.unresolved_path "~Circuit|Module>w"
    ```
  }];
  let arguments = (ins StrAttr:$target);
  let results = (outs PathType:$result);
  let assemblyFormat = "$target attr-dict";
}

def LocalPathOp : FIRRTLOp<"local_path", [
    HasAncestor<"firrtl::FModuleOp">,
    Pure,
    DeclareOpInterfaceMethods<InnerRefUserOpInterface>]> {
  let summary = "Produce a path to a declaration by its inner symbol";
  let description = [{
    Produces a path property referring to a declaration in the enclosing
    module instance. The target's inner reference must name the enclosing
    module. A port or an aggregate leaf may also be targeted by its inner
    symbol.

    ```mlir
    %wire = firrtl.wire sym @sig : !firrtl.uint<1>
    %path = firrtl.local_path reference <@Module::@sig>
    firrtl.propassign %out, %path : !firrtl.path
    ```
  }];
  let arguments = (ins TargetKind:$targetKind, InnerRefAttr:$target);
  let results = (outs PathType:$result);
  let assemblyFormat = "$targetKind $target attr-dict";
}

def PathOp : FIRRTLOp<"path", [Pure]> {
  let summary = "Produce a path value";
  let description = [{
    Produces a value which represents a path to the target in a design.

    Example:
    ```mlir
    hw.hierpath @Path [@Foo::@bar, @Bar]
    %wire = firrtl.wire {annotations = [ {class = "circt.tracker", id = distinct[0]<>, circt.nonlocal = @Path} ]} : !firrtl.uint<1>
    %0 = firrtl.path reference distinct[0]<>
    ```
  }];
  let arguments = (ins TargetKind:$targetKind,
                       DistinctAttr:$target);
  let results = (outs PathType:$result);
  let assemblyFormat = "$targetKind $target attr-dict";
}

def ListCreateOp : FIRRTLOp<"list.create", [Pure, SameTypeOperands]> {
  let summary = "Produce a list value";
  let description = [{
    Produces a value of list type containing the provided elements.

    Example:
    ```mlir
    %3 = firrtl.list.create %0, %1, %2 : !firrtl.list<string>
    ```
  }];

  let arguments = (ins Variadic<PropertyType>:$elements);
  let results = (outs ListType:$result);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def ListConcatOp : FIRRTLOp<"list.concat", [Pure, SameOperandsAndResultType]> {
  let summary = "Concatenate multiple lists to produce a new list";
  let description = [{
    Produces a value of list type by concatenating the provided lists.

    Example:
    ```mlir
    %3 = firrtl.list.concat %0, %1, %2 : !firrtl.list<string>
    ```
  }];

  let arguments = (ins Variadic<ListType>:$subLists);
  let results = (outs ListType:$result);

  let assemblyFormat = "$subLists attr-dict `:` type($result)";
}

def ListLengthOp : FIRRTLOp<"list.length", [Pure]> {
  let summary = "Return the number of elements in a list";
  let description = [{
    Returns an Integer property value equal to the number of elements in the
    list. The element type may be any legal property type.

    Example:
    ```mlir
    %length = firrtl.list.length %list : !firrtl.list<string>
    ```
  }];

  let arguments = (ins ListType:$list);
  let results = (outs FIntegerType:$result);

  let assemblyFormat = "$list attr-dict `:` type($list)";
}

def ListContainsOp : FIRRTLOp<"list.contains", [Pure,
    TypesMatchWith<"list element type should match search element type",
                   "list", "element",
                   "type_cast<ListType>($_self).getElementType()">]> {
  let summary = "Test whether a list contains a property value";
  let description = [{
    Returns true if the list contains an element equal to the specified value,
    using the equality semantics of `prop.eq`.

    Strings, integers, and booleans are compared by value. Class and AnyRef
    elements are compared by object identity, not by structural equality of
    object fields.

    The search element and list element must have the same type. This differs
    from what is allowed in FIRRTL syntax where domains or classes can be used
    as the element. To bridge this syntactic difference, `object.anyref_cast`
    and `domain.anyref_cast` are used.

    Example:
    ```mlir
    %found = firrtl.list.contains %list, %element : !firrtl.list<string>
    ```
  }];

  let arguments = (ins ListType:$list, PropEqualityType:$element);
  let results = (outs BoolType:$result);

  let assemblyFormat = "$list `,` $element attr-dict `:` type($list)";
}

def OptionCreateOp : FIRRTLOp<"option.create", [Pure,
    OptionalTypesMatchWith<"option element type should match value type",
                           "result", "value",
                           "cast<OptionType>($_self).getElementType()">]> {
  let summary = "Produce an optional property value";
  let description = [{
    Produces an empty option when no value is provided, or an option containing
    the provided value. The value must have the option's element type.

    Example:
    ```mlir
    %none = firrtl.option.create : !firrtl.option<integer>
    %some = firrtl.option.create %value : !firrtl.option<integer>
    ```
  }];
  let arguments = (ins Optional<PropertyType>:$value);
  let results = (outs OptionType:$result);
  let assemblyFormat = "($value^)? attr-dict `:` type($result)";
}

def OptionGetOrElseOp : FIRRTLOp<"option.get_or_else", [Pure,
    TypesMatchWith<"option element type should match default value type",
                   "option", "defaultValue",
                   "cast<OptionType>($_self).getElementType()">,
    TypesMatchWith<"option element type should match result type",
                   "option", "result",
                   "cast<OptionType>($_self).getElementType()">]> {
  let summary = "Return an option's value or a default";
  let description = [{
    Returns the value contained in the option if it is not empty, and the
    default value otherwise. The default and result have the option's element
    type.

    Example:
    ```mlir
    %value = firrtl.option.get_or_else %option, %default : !firrtl.option<integer>
    ```
  }];
  let arguments = (ins OptionType:$option, PropertyType:$defaultValue);
  let results = (outs PropertyType:$result);
  let assemblyFormat = "$option `,` $defaultValue attr-dict `:` type($option)";
}

def BoolConstantOp : FIRRTLOp<"bool", [Pure, ConstantLike]> {
  let summary = "Produce a constant boolean value";
  let description = [{
    Produces a constant value of boolean type.

    Example:
    ```mlir
    %0 = firrtl.bool true
    ```
  }];
  let arguments = (ins BoolAttr:$value);
  let results = (outs BoolType:$result);
  let hasFolder = 1;
  let assemblyFormat = "$value attr-dict";
}

def DoubleConstantOp : FIRRTLOp<"double", [Pure, ConstantLike]> {
  let summary = "Produce a constant double value";
  let description = [{
    Produces a constant value of double type.

    Example:
    ```mlir
    %0 = firrtl.double 3.2
    ```
  }];
  let arguments = (ins DoubleAttr:$value);
  let results = (outs DoubleType:$result);
  let hasFolder = 1;
  let assemblyFormat = "$value attr-dict";
}

class IntegerBinaryPrimOp<string mnemonic, list<Trait> traits = []> :
   BinaryPrimOp<mnemonic, FIntegerType, FIntegerType, FIntegerType,
                [Pure, SameOperandsAndResultType] # traits> {
  // We use the standard inferReturnTypes from SameOperandsAndResultType.
  let inferReturnTypesDecl = "";

  // We use a static inferType that always returns FIntegerType.
  let inferType = "getFIntegerType";

  // Define the getFIntegerType inline in ODS.
  let firrtlExtraClassDeclaration = [{
    static FIntegerType getFIntegerType(FIRRTLType lhs,
                                        FIRRTLType rhs,
                                        std::optional<Location> loc) {
      return FIntegerType::get(lhs.getContext());
    }
  }];
}

def IntegerAddOp : IntegerBinaryPrimOp<"integer.add", [Commutative]> {
  let summary = "Add two FIntegerType values";
  let description = [{
    The add operation result is the arbitrary precision signed integer
    arithmetic sum of the two operands.

    Example:
    ```mlir
    %2 = firrtl.integer.add %0, %1 : (!firrtl.integer, !firrtl.integer) ->
                                         !firrtl.integer
    ```
  }];
}

def IntegerMulOp : IntegerBinaryPrimOp<"integer.mul", [Commutative]> {
  let summary = "Multiply two FIntegerType values";
  let description = [{
    The multiply operation result is the arbitrary precision signed integer
    arithmetic product of the two operands.

    Example:
    ```mlir
    %2 = firrtl.integer.mul %0, %1 : (!firrtl.integer, !firrtl.integer) ->
                                         !firrtl.integer
    ```
  }];
}

def IntegerShrOp : IntegerBinaryPrimOp<"integer.shr"> {
  let summary = "Shift an FIntegerType value right by an FIntegerType value";
  let description = [{
    The shift right operation result is the arbitrary precision signed integer
    arithmetic shift right of the lhs operand by the rhs operand. The rhs
    operand must be non-negative.

    Example:
    ```mlir
    %2 = firrtl.integer.shr %0, %1 : (!firrtl.integer, !firrtl.integer) ->
                                         !firrtl.integer
    ```
  }];
}

def IntegerShlOp : IntegerBinaryPrimOp<"integer.shl"> {
  let summary = "Shift an FIntegerType value left by an FIntegerType value";
  let description = [{
    The shift left operation result is the arbitrary precision signed integer
    shift left of the lhs operand by the rhs operand. The rhs operand must be
    non-negative.

    Example:
    ```mlir
    %2 = firrtl.integer.shl %0, %1 : (!firrtl.integer, !firrtl.integer) ->
                                         !firrtl.integer
    ```
  }];
}

def IntegerAndOp : IntegerBinaryPrimOp<"integer.and", [Commutative]> {
  let summary = "Bitwise AND of two FIntegerType values";
  let description = [{
    Computes the bitwise AND of two arbitrary precision signed integer values.
    If the operands have different widths, the narrower operand is sign-extended
    to the width of the wider operand before the operation. The result is an
    arbitrary precision signed integer with no truncation.

    Example:
    ```mlir
    %2 = firrtl.integer.and %0, %1 : (!firrtl.integer, !firrtl.integer) ->
                                         !firrtl.integer
    ```
  }];
}

def IntegerOrOp : IntegerBinaryPrimOp<"integer.or", [Commutative]> {
  let summary = "Bitwise OR of two FIntegerType values";
  let description = [{
    Computes the bitwise OR of two arbitrary precision signed integer values.
    If the operands have different widths, the narrower operand is sign-extended
    to the width of the wider operand before the operation. The result is an
    arbitrary precision signed integer with no truncation.

    Example:
    ```mlir
    %2 = firrtl.integer.or %0, %1 : (!firrtl.integer, !firrtl.integer) ->
                                        !firrtl.integer
    ```
  }];
}

class IntegerUnaryPrimOp<string mnemonic> :
    UnaryPrimOp<mnemonic, FIntegerType, FIntegerType,
                [Pure, SameOperandsAndResultType]> {
  let inferReturnTypesDecl = "";
  let inferType = "getFIntegerType";

  let firrtlExtraClassDeclaration = [{
    static FIntegerType getFIntegerType(FIRRTLType input,
                                       std::optional<Location> loc) {
      return FIntegerType::get(input.getContext());
    }
  }];
}

def IntegerNotOp : IntegerUnaryPrimOp<"integer.not"> {
  let summary = "Bitwise complement of an FIntegerType value";
  let description = [{
    Computes the bitwise complement of an arbitrary precision signed integer
    value using two's complement semantics.

    Example:
    ```mlir
    %1 = firrtl.integer.not %0 : (!firrtl.integer) -> !firrtl.integer
    ```
  }];
}

def StringConcatOp : FIRRTLOp<"string.concat", [Pure, SameOperandsAndResultType]> {
  let summary = "Concatenate multiple string values";
  let description = [{
    Produces a value of string type by concatenating multiple string operands.

    Example:
    ```mlir
    %3 = firrtl.string.concat %0, %1, %2 : !firrtl.string
    ```
  }];

  let arguments = (ins Variadic<StringType>:$inputs);
  let results = (outs StringType:$result);

  let assemblyFormat = "$inputs attr-dict `:` type($result)";

  let hasFolder = 1;
  let hasCanonicalizer = 1;
}

def PropEqOp : FIRRTLOp<"prop.eq", [Pure, AllTypesMatch<["lhs", "rhs"]>]> {
  let summary = "Compare two property values for equality";
  let description = [{
    Compares two property values (String, Bool, Integer, Class, or AnyRef) of the
    same type for equality, producing a boolean result. Strings, booleans, and
    integers are compared by value. Class and AnyRef values are compared by object
    identity, not by structural equality of object fields. Property assignments
    and conversion to AnyRef preserve object identity.

    Example:
    ```mlir
    %result = firrtl.prop.eq %lhs, %rhs : !firrtl.string
    ```
  }];

  let arguments = (ins PropEqualityType:$lhs, PropEqualityType:$rhs);
  let results = (outs BoolType:$result);

  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($lhs)";

  let hasFolder = 1;
}

class BoolBinaryPrimOp<string mnemonic, list<Trait> traits = []> :
    BinaryPrimOp<mnemonic, BoolType, BoolType, BoolType,
                 [Pure, SameOperandsAndResultType] # traits> {
  // We use the standard inferReturnTypes from SameOperandsAndResultType.
  let inferReturnTypesDecl = "";

  // We use a static inferType that always returns BoolType.
  let inferType = "getBoolType";

  // Define getBoolType inline in ODS.
  let firrtlExtraClassDeclaration = [{
    static BoolType getBoolType(FIRRTLType lhs,
                                FIRRTLType rhs,
                                std::optional<Location> loc) {
      return BoolType::get(lhs.getContext());
    }
  }];

  // Use a simple `lhs, rhs : type` format (matching the FIRRTL property op
  // convention) rather than the BinaryPrimOp `(lhstype, rhstype) -> restype`.
  let assemblyFormat = "$lhs `,` $rhs attr-dict";

  let hasFolder = 1;
}

def BoolAndOp : BoolBinaryPrimOp<"bool.and", [Commutative]> {
  let summary = "Bitwise AND of two boolean property values";
  let description = [{
    Computes the bitwise AND of two boolean property values, returning a boolean
    result.

    Example:
    ```mlir
    %result = firrtl.bool.and %lhs, %rhs
    ```
  }];
}

def BoolOrOp : BoolBinaryPrimOp<"bool.or", [Commutative]> {
  let summary = "Bitwise OR of two boolean property values";
  let description = [{
    Computes the bitwise OR of two boolean property values, returning a boolean
    result.

    Example:
    ```mlir
    %result = firrtl.bool.or %lhs, %rhs
    ```
  }];
}

def BoolXorOp : BoolBinaryPrimOp<"bool.xor", [Commutative]> {
  let summary = "Bitwise XOR of two boolean property values";
  let description = [{
    Computes the bitwise XOR of two boolean property values, returning a boolean
    result.  NOT can be lowered as `xor(a, true)`.

    Example:
    ```mlir
    %result = firrtl.bool.xor %lhs, %rhs
    ```
  }];
}

def UnknownValueOp : FIRRTLOp<"unknown", [
  Pure,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
]> {
  let summary = "A property with an unknown value used to tie-off connections";
  let description = [{
    An operation that is used to tie-off property connections where we do not
    care about the value.

    This lowers to an `om::UnknownOp`.
  }];
  let arguments = (ins);
  let results = (outs PropertyType:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
}

//===----------------------------------------------------------------------===//
// RefOperations: Operations on the RefType.
//
// The RefType is used to capture dataflow paths.
// The operations on RefType support capturing the dataflow to/from SSA values.
// The following ops are supported on the RefType:
//
//  - RefSendOp
//    - Takes as input a `BaseType` and returns a `RefType`
//    - Used to send a read-only Reference handle of a local value.
//    - Represents the source of a dataflow by getting it's reference.
//  - RefResolveOp
//    - Takes as input a `RefType` and returns a `BaseType`
//    - Represents the sink of a dataflow from the reference handle
//    - The `RefType` is constrained to express a "single source to
//    one-or-more sink" dataflow
//    - Hence, multiple `RefResolveOp`s can be remotely connected to a single
//    `RefSendOp`.
//    - If the Reference ops are lowered to cross-module-reference, then it
//    represents the location of the XMR.
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// RefOps
//===----------------------------------------------------------------------===//

def RefCastOp : FIRRTLOp<"ref.cast",
    [HasCustomSSAName,
     Pure,
     CompatibleRefTypes<"result","input">]> {
  let summary = "Cast between compatible reference types";
  let description = [{
    Losslessly cast between compatible reference types.
    Source and destination must be recursively identical or destination
    has uninferred variants of the corresponding element in source.
    ```
      %result = firrtl.ref.cast %ref : (t1) -> t2
    ```
    }];

  let arguments = (ins RefType:$input);
  let results = (outs RefType:$result);

  let hasFolder = 1;
  let hasVerifier = 1;

  let assemblyFormat =
     "$input attr-dict `:` functional-type($input, $result)";
}

def RefResolveOp: FIRRTLExprOp<"ref.resolve",
                              [RefTypeConstraint<"ref","result">]> {
  let summary = "FIRRTL Resolve a Reference";
  let description = [{
    Resolve a remote reference for reading a remote value.
    It takes a RefType input and returns the corresponding BaseType value.
    If an XMR is emitted for this reference, it will be at the location
    of this operation.
  }];
  let arguments = (ins RefType:$ref);
  let results = (outs FIRRTLBaseType:$result);

  let hasCanonicalizer = true;
  let hasVerifier = 1;

  let assemblyFormat = "$ref attr-dict `:` qualified(type($ref))";
}

def RefSendOp: FIRRTLExprOp<"ref.send", [RefResultTypeConstraint<"base", "result">]> {
  let summary = "FIRRTL Send through Reference";
  let description = [{
    Endpoint of a remote reference. Send a value through a reference
    to be read from the firrtl.ref.resolve op.
    It takes a BaseType input and returns the corresponding RefType value.
  }];
  let arguments = (ins FIRRTLBaseType:$base);
  let results = (outs RefType:$result);

  let assemblyFormat = "$base attr-dict `:` qualified(type($base))";
}

def RefSubOp : FIRRTLExprOp<"ref.sub"> {
  let summary = "Extract an element of an aggregate RefType value";
  let description = [{
    The refsub expression statically refers, by index, to a sub-element
    of an expression with a RefType. The index must be a non-negative
    integer and cannot be equal to or exceed the underlying vector size
    or number of elements in bundle.
    ```
      %result = firrtl.ref.sub %input[index] : t1
    ```
    }];

  let arguments = (ins RefType:$input, I32Attr:$index);
  let results = (outs RefType:$result);

  let assemblyFormat =
     "$input `[` $index `]` attr-dict `:` qualified(type($input))";

  let inferTypeDecl = [{
    static FIRRTLType inferReturnType(Type inType , uint32_t fieldIndex,
                                      std::optional<Location> loc);

    static FIRRTLType inferReturnType(ValueRange operands,
                                      mlir::DictionaryAttr attrs,
                                      mlir::PropertyRef properties,
                                      mlir::RegionRange regions,
                                      std::optional<Location> loc) {
      Adaptor adaptor(operands, attrs, properties, regions);
      return inferReturnType(adaptor.getInput().getType(),
                             adaptor.getIndex(), loc);
    }
  }];

  let firrtlExtraClassDeclaration = [{
    /// Return a `FieldRef` to the accessed field.
    FieldRef getAccessedField() {
      auto inputBaseType = getInput().getType().getType();
      size_t fieldID = ::circt::hw::FieldIdImpl::getFieldID(inputBaseType, getIndex());
      return FieldRef(getInput(), fieldID);
    }
  }];
}

def RWProbeOp : FIRRTLOp<"ref.rwprobe",
                  [DeclareOpInterfaceMethods<InnerRefUserOpInterface>,
                   HasCustomSSAName,
                   Pure
                  ]> {
  let summary = "FIRRTL RWProbe";
  let description = [{
    Create a RWProbe for the target.
    Target must be local.
    ```
      %result = firrtl.ref.rwprobe @mod::@sym : firrtl.rwprobe<t>
    ```
  }];

  let arguments = (ins InnerRefAttr:$target);
  let results = (outs RWProbe:$result);
  let assemblyFormat = "$target attr-dict `:` type($result)";
}

def XMRRefOp : FIRRTLOp<"xmr.ref", [
    Pure,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "FIRRTL XMR operation, targetable by ref ops.";
  let description = [{
    Takes a (symbol-ref to a) hierarchical path and returns a reference to
    the target. Through this reference, the target can be read or written
    "at a distance".
  }];
  let arguments = (ins FlatSymbolRefAttr:$ref, DefaultValuedAttr<StrAttr, "{}">:$verbatimSuffix);
  let results = (outs RefType:$dest);
  let assemblyFormat = "$ref (`,` $verbatimSuffix^)? attr-dict `:` qualified(type($dest))";
}

def XMRDerefOp : FIRRTLOp<"xmr.deref", [
    Pure,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "FIRRTL XMR operation, reading an XMR target.";
  let description = [{
    A "read at a distance", taking a (symbol-ref to a) hierarchical path,
    returning the value of the target.
  }];
  let arguments = (ins FlatSymbolRefAttr:$ref, DefaultValuedAttr<StrAttr, "{}">:$verbatimSuffix);
  let results = (outs PassiveType:$dest);
  let assemblyFormat = "$ref (`,` $verbatimSuffix^)? attr-dict `:` qualified(type($dest))";
}

//===----------------------------------------------------------------------===//
// LTL Dialect Sequence and Property Intrinsics
//===----------------------------------------------------------------------===//

class LTLIntrinsicOp<string mnemonic, list<Trait> traits = []> :
    FIRRTLOp<"int.ltl." # mnemonic, traits # [Pure]> {
  let summary = "FIRRTL variant of `ltl." # mnemonic # "`";
  let description = "See `ltl." # mnemonic # "` op in the LTL dialect.";
  let assemblyFormat = [{
    operands attr-dict `:` functional-type(operands, results)
  }];
  let results = (outs NonConstUInt1Type:$result);
}

class UnaryLTLIntrinsicOp<string mnemonic, list<Trait> traits = []> :
    LTLIntrinsicOp<mnemonic, traits> {
  let arguments = (ins NonConstUInt1Type:$input);
}

class BinaryLTLIntrinsicOp<string mnemonic, list<Trait> traits = []> :
    LTLIntrinsicOp<mnemonic, traits> {
  let arguments = (ins NonConstUInt1Type:$lhs, NonConstUInt1Type:$rhs);
}


// Generic
def LTLAndIntrinsicOp : BinaryLTLIntrinsicOp<"and", [Commutative]>;
def LTLOrIntrinsicOp : BinaryLTLIntrinsicOp<"or", [Commutative]>;
def LTLIntersectIntrinsicOp : BinaryLTLIntrinsicOp<"intersect", [Commutative]>;

// Sequences
def LTLDelayIntrinsicOp : LTLIntrinsicOp<"delay"> {
  let arguments = (ins NonConstUInt1Type:$input,
                       I64Attr:$delay,
                       OptionalAttr<I64Attr>:$length);
  let assemblyFormat = [{
    $input `,` $delay (`,` $length^)? attr-dict `:`
    functional-type(operands, results)
  }];
}
def LTLConcatIntrinsicOp : BinaryLTLIntrinsicOp<"concat">;
def LTLRepeatIntrinsicOp : LTLIntrinsicOp<"repeat"> {
  let arguments = (ins NonConstUInt1Type:$input,
                       I64Attr:$base,
                       OptionalAttr<I64Attr>:$more);
  let assemblyFormat = [{
    $input `,` $base (`,` $more^)? attr-dict `:`
    functional-type(operands, results)
  }];
}

def LTLGoToRepeatIntrinsicOp : LTLIntrinsicOp<"goto_repeat"> {
  let arguments = (ins NonConstUInt1Type:$input,
                       I64Attr:$base,
                       I64Attr:$more);
  let assemblyFormat = [{
    $input `,` $base `,` $more attr-dict `:`
    functional-type(operands, results)
  }];
}

def LTLNonConsecutiveRepeatIntrinsicOp : LTLIntrinsicOp<"non_consecutive_repeat"> {
  let arguments = (ins NonConstUInt1Type:$input,
                       I64Attr:$base,
                       I64Attr:$more);
  let assemblyFormat = [{
    $input `,` $base `,` $more attr-dict `:`
    functional-type(operands, results)
  }];
}

// Properties
def LTLNotIntrinsicOp : UnaryLTLIntrinsicOp<"not">;
def LTLImplicationIntrinsicOp : BinaryLTLIntrinsicOp<"implication">;
def LTLUntilIntrinsicOp : BinaryLTLIntrinsicOp<"until">;
def LTLEventuallyIntrinsicOp : UnaryLTLIntrinsicOp<"eventually">;
def LTLAcceptOnIntrinsicOp : LTLIntrinsicOp<"accept_on"> {
  let arguments = (ins
    NonConstUInt1Type:$input,
    NonConstUInt1Type:$condition,
    UnitAttr:$sync
  );
  let assemblyFormat = [{
    $input `,` $condition (`sync` $sync^)? attr-dict `:`
    functional-type(operands, results)
  }];
}

// Past
def LTLPastIntrinsicOp : LTLIntrinsicOp<"past"> {
  let arguments = (ins NonConstUInt1Type:$input,
                       I64Attr:$delay,
                       ClockType:$clock);
  let assemblyFormat = [{
    $input `,` $delay `,` $clock attr-dict `:`
    functional-type(operands, results)
  }];
}

// Clocking
def LTLClockIntrinsicOp : LTLIntrinsicOp<"clock"> {
  let arguments = (ins NonConstUInt1Type:$input, EventControlAttr:$edge,
                       ClockType:$clock);
  let assemblyFormat = [{
    $input `,` $edge $clock attr-dict `:` functional-type(operands, results)
  }];
}

//===----------------------------------------------------------------------===//
// Format String Expression operations
//===----------------------------------------------------------------------===//

def TimeOp : FIRRTLOp<"fstring.time", [HasCustomSSAName, Pure]> {

  let summary = "an operation that represents the current simulation time";
  let description = [{
    This operation represents the current simulation time.  It returns a format
    string type which can only be used as a substitution inside a printf.  This
    operation is not represented in the FIRRTL spec.

    This operation is the FIRRTL Dialect representation of the special
    substitution `{{SimulationTime}}`.
  }];

  let arguments = (ins);
  let results = (outs FStringType:$result);
  let assemblyFormat = [{
    attr-dict `:` type($result)
  }];

}

def HierarchicalModuleNameOp :
  FIRRTLOp<"fstring.hierarchicalmodulename", [HasCustomSSAName, Pure]> {

  let summary = "an operation that represents the module name with its full path";
  let description = [{

    This operation represents the name of the current module with a
    fully-qualified path in front of it.  It returns a format string type which
    can only be used as a substitution inside a printf.  This operation is not
    represented in the FIRRTL spec.

    This operation is the FIRRTL Dialect representation of the special
    substitution `{{HierarchicalModuleName}}`.
  }];

  let arguments = (ins);
  let results = (outs FStringType:$result);
  let assemblyFormat = [{
    attr-dict `:` type($result)
  }];

}

//===----------------------------------------------------------------------===//
// Domain Operations
//===----------------------------------------------------------------------===//

def UnsafeDomainCastOp :
  FIRRTLOp<"unsafe_domain_cast", [
    AllTypesMatch<["input", "result"]>,
    Pure
  ]> {
  let summary = "cast an operand from one domain to another";
  let description = [{
    This operation is used to _unsafely_ convert from the domain of an operand
    to another domain.  This operation is inherently unsafe and unchecked.

    This operation is necessary in order to describe certain constructs like
    synchronizers which, from a domain type system perspective, violate normal
    constraints.
  }];
  let arguments = (ins PassiveType:$input, Variadic<DomainType>:$domains);
  let results = (outs PassiveType:$result);
  let assemblyFormat = [{
    $input (`domains` `[` $domains^ `]`)? attr-dict-with-keyword `:` qualified(type($input)) (`domains` `[` qualified(type($domains))^ `]`)?
  }];
  let hasFolder = 1;
}

def DomainSubfieldOp : FIRRTLOp<"domain.subfield", [
    Pure,
    DeclareOpInterfaceMethods<InferTypeOpInterface>
]> {
  let summary = "Extract a field value from a domain instance";
  let description = [{
    Extracts a property value from a domain instance by field index.

    Example:
    ```mlir
    %name_str = firrtl.string "ClkA"
    %period_int = firrtl.integer 100
    %domain = firrtl.domain.create(%name_str, %period_int) : !firrtl.domain<@ClockDomain(name: !firrtl.string, period: !firrtl.integer)>
    %extracted_name = firrtl.domain.subfield %domain[name] : !firrtl.domain<@ClockDomain(name: !firrtl.string, period: !firrtl.integer)>
    %extracted_period = firrtl.domain.subfield %domain[period] : !firrtl.domain<@ClockDomain(name: !firrtl.string, period: !firrtl.integer)>
    ```
  }];

  let arguments = (ins DomainType:$input, I32Attr:$fieldIndex);
  let results = (outs PropertyType:$result);

  let hasCustomAssemblyFormat = true;
  let hasVerifier = false;

  let extraClassDeclaration = [{
    /// Infer the return type of this operation.
    static Type inferReturnType(Type inType, uint32_t fieldIndex,
                                std::optional<Location> loc);

    static Type inferReturnType(ValueRange operands,
                                mlir::DictionaryAttr attrs,
                                mlir::PropertyRef properties,
                                mlir::RegionRange regions,
                                std::optional<Location> loc);

    /// Create a DomainSubfieldOp with the given parameters.
    static DomainSubfieldOp create(OpBuilder &builder, Type resultType,
                                   Value base, unsigned fieldIndex);

    /// Get the field name for this field index
    StringAttr getFieldName();
  }];
}

#endif // CIRCT_DIALECT_FIRRTL_FIRRTLEXPRESSIONS_TD
