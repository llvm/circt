//===- HWAggregateToComb.cpp - HW aggregate to comb -------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HW/HWPasses.h"
#include "circt/Dialect/HW/HWTypes.h"
#include "circt/Dialect/Seq/SeqOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/APInt.h"

namespace circt {
namespace hw {
#define GEN_PASS_DEF_HWAGGREGATETOCOMB
#include "circt/Dialect/HW/Passes.h.inc"
} // namespace hw
} // namespace circt

using namespace mlir;
using namespace circt;

namespace {

// Lower hw.array_create and hw.array_concat to comb.concat.
template <typename OpTy>
struct HWArrayCreateLikeOpConversion : OpConversionPattern<OpTy> {
  using OpConversionPattern<OpTy>::OpConversionPattern;
  using OpAdaptor = typename OpConversionPattern<OpTy>::OpAdaptor;
  LogicalResult
  matchAndRewrite(OpTy op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<comb::ConcatOp>(op, adaptor.getInputs());
    return success();
  }
};

struct HWUnionCreateOpConversion
    : public OpConversionPattern<hw::UnionCreateOp> {
  using OpConversionPattern<hw::UnionCreateOp>::OpConversionPattern;
  // hw.union_create -> hw.bitcast [ + comb.concat ]
  LogicalResult
  matchAndRewrite(hw::UnionCreateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    hw::UnionType unionTy = op.getType();
    auto outputTy =
        dyn_cast_or_null<IntegerType>(typeConverter->convertType(unionTy));
    if (!outputTy)
      return rewriter.notifyMatchFailure(op.getLoc(),
                                         "Failed to convert union to integer");

    auto inputBitWidth = hw::getBitWidth(adaptor.getInput().getType());
    if (inputBitWidth < 0)
      return rewriter.notifyMatchFailure(op.getLoc(),
                                         "Failed to convert input to integer");

    // Bitcast the input value to its integer representation.
    auto inputIntTy = rewriter.getIntegerType(inputBitWidth);
    Value inputAsInt = rewriter.createOrFold<hw::BitcastOp>(
        op.getLoc(), inputIntTy, adaptor.getInput());

    // The field shares the LSB of the union and is moved towards the MSB by
    // its offset. The bits the field does not cover are undefined and filled
    // with zeros.
    int64_t bitOffset = unionTy.getElements()[op.getFieldIndex()].offset;
    int64_t prePadding = outputTy.getWidth() - inputBitWidth - bitOffset;

    auto createZeroCst = [&](Location loc, int64_t bitWidth) -> Value {
      return hw::ConstantOp::create(rewriter, loc,
                                    rewriter.getIntegerType(bitWidth), 0);
    };

    SmallVector<Value> concatOperands;
    if (prePadding > 0)
      concatOperands.push_back(createZeroCst(op.getLoc(), prePadding));
    concatOperands.push_back(inputAsInt);
    if (bitOffset > 0)
      concatOperands.push_back(createZeroCst(op.getLoc(), bitOffset));

    Value result =
        rewriter.createOrFold<comb::ConcatOp>(op.getLoc(), concatOperands);
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct HWUnionExtractOpConversion
    : public OpConversionPattern<hw::UnionExtractOp> {
  using OpConversionPattern<hw::UnionExtractOp>::OpConversionPattern;
  // hw.union_extract -> [ comb.extract + ] hw.bitcast
  LogicalResult
  matchAndRewrite(hw::UnionExtractOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    hw::UnionType unionTy = op.getInput().getType();

    auto inputTy = dyn_cast_or_null<IntegerType>(adaptor.getInput().getType());
    if (!inputTy)
      return rewriter.notifyMatchFailure(op.getLoc(),
                                         "Failed to convert union to integer");
    auto outputTy = typeConverter->convertType(op.getType());
    if (!outputTy)
      return rewriter.notifyMatchFailure(
          op.getLoc(), "Failed to convert union extract result type");

    auto resultFieldBits = hw::getBitWidth(outputTy);
    assert(resultFieldBits >= 0);
    auto integerValue = adaptor.getInput();

    // If the output is narrower than the union, extract the active bits.
    if (resultFieldBits < integerValue.getType().getIntOrFloatBitWidth()) {
      auto bitOffset = unionTy.getElements()[op.getFieldIndex()].offset;
      integerValue = comb::ExtractOp::create(
          rewriter, op->getLoc(), rewriter.getIntegerType(resultFieldBits),
          integerValue, bitOffset);
    }

    // Bitcast the extracted bits to the result. Fold inplace if outputTy ==
    // inputTy.
    auto bitcastOp = rewriter.createOrFold<hw::BitcastOp>(op.getLoc(), outputTy,
                                                          integerValue);

    rewriter.replaceOp(op, bitcastOp);
    return success();
  }
};

struct HWAggregateConstantOpConversion
    : OpConversionPattern<hw::AggregateConstantOp> {
  using OpConversionPattern<hw::AggregateConstantOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(hw::AggregateConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Lower to concat.
    APInt intVal;
    if (failed(hw::aggregateAttrToAPInt(op.getType(), adaptor.getFieldsAttr(),
                                        intVal)))
      return failure();
    rewriter.replaceOpWithNewOp<hw::ConstantOp>(op, intVal);
    return success();
  }
};

struct HWArrayGetOpConversion : OpConversionPattern<hw::ArrayGetOp> {
  using OpConversionPattern<hw::ArrayGetOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(hw::ArrayGetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Value> results;
    auto arrayType = cast<hw::ArrayType>(op.getInput().getType());
    auto elemType = arrayType.getElementType();
    auto numElements = arrayType.getNumElements();
    auto elemWidth = hw::getBitWidth(elemType);
    if (elemWidth < 0)
      return rewriter.notifyMatchFailure(op.getLoc(), "unknown element width");

    auto lowered = adaptor.getInput();
    auto index = adaptor.getIndex();
    APInt constantIndex;
    if (matchPattern(index, m_ConstantInt(&constantIndex))) {
      int64_t maxIndex = std::numeric_limits<int32_t>::max() / elemWidth;
      if (constantIndex.isSingleWord() &&
          constantIndex.getZExtValue() <= static_cast<uint64_t>(maxIndex)) {
        rewriter.replaceOpWithNewOp<comb::ExtractOp>(
            op, lowered, constantIndex.getZExtValue() * elemWidth, elemWidth);
        return success();
      }
    }

    for (size_t i = 0; i < numElements; ++i)
      results.push_back(rewriter.createOrFold<comb::ExtractOp>(
          op.getLoc(), lowered, i * elemWidth, elemWidth));

    SmallVector<Value> bits;
    comb::extractBits(rewriter, index, bits);
    auto result = comb::constructMuxTree(rewriter, op.getLoc(), bits, results,
                                         results.back());

    rewriter.replaceOp(op, result);
    return success();
  }
};

struct HWArraySliceOpConversion : OpConversionPattern<hw::ArraySliceOp> {
  using OpConversionPattern<hw::ArraySliceOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(hw::ArraySliceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Value> results;
    auto arrayType = cast<hw::ArrayType>(op.getInput().getType());
    auto elemType = arrayType.getElementType();
    auto numElements = arrayType.getNumElements();
    auto elemWidth = hw::getBitWidth(elemType);
    if (elemWidth < 0)
      return rewriter.notifyMatchFailure(op.getLoc(), "unknown element width");
    auto resultArrayType = cast<hw::ArrayType>(op.getResult().getType());
    auto resultNumElements = resultArrayType.getNumElements();

    auto lowered = adaptor.getInput();
    auto index = adaptor.getLowIndex();
    APInt constantIndex;
    if (matchPattern(index, m_ConstantInt(&constantIndex))) {
      int64_t maxIndex = std::numeric_limits<int32_t>::max() / elemWidth;
      if (constantIndex.isSingleWord() &&
          constantIndex.getZExtValue() <= static_cast<uint64_t>(maxIndex)) {
        rewriter.replaceOpWithNewOp<comb::ExtractOp>(
            op, lowered, constantIndex.getZExtValue() * elemWidth,
            resultNumElements * elemWidth);
        return success();
      }
    }

    for (size_t i = 0; i <= numElements - resultNumElements; ++i)
      results.push_back(rewriter.createOrFold<comb::ExtractOp>(
          op.getLoc(), lowered, i * elemWidth, resultNumElements * elemWidth));

    SmallVector<Value> bits;
    comb::extractBits(rewriter, index, bits);
    auto result = comb::constructMuxTree(rewriter, op.getLoc(), bits, results,
                                         results.back());

    rewriter.replaceOp(op, result);
    return success();
  }
};

struct HWArrayInjectOpConversion : OpConversionPattern<hw::ArrayInjectOp> {
  using OpConversionPattern<hw::ArrayInjectOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(hw::ArrayInjectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto arrayType = cast<hw::ArrayType>(op.getInput().getType());
    auto elemType = arrayType.getElementType();
    auto numElements = arrayType.getNumElements();
    auto elemWidth = hw::getBitWidth(elemType);
    if (elemWidth < 0)
      return rewriter.notifyMatchFailure(op.getLoc(), "unknown element width");

    // Handle trivial cases.
    if (elemWidth == 0) {
      rewriter.replaceOp(op, adaptor.getInput());
      return success();
    }
    if (numElements == 1) {
      rewriter.replaceOp(op, adaptor.getElement());
      return success();
    }

    // Special case for when the index is a constant.
    APInt constantIndex;
    if (matchPattern(adaptor.getIndex(), m_ConstantInt(&constantIndex))) {
      uint64_t targetIdx = constantIndex.getZExtValue();
      return emitConstantInject(targetIdx, op, adaptor, rewriter);
    }

    return emitLinearMuxChainInject(op, adaptor, rewriter);
  }

  // Emits a constant index inject with two extracts and one concat.
  LogicalResult emitConstantInject(uint64_t targetIdx, hw::ArrayInjectOp op,
                                   OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter) const {
    auto arrayType = cast<hw::ArrayType>(op.getInput().getType());
    auto elemType = arrayType.getElementType();
    auto numElements = arrayType.getNumElements();
    if (targetIdx >= numElements)
      return rewriter.notifyMatchFailure(op.getLoc(), "out of bounds index");

    auto elemWidth = hw::getBitWidth(elemType);
    if (elemWidth < 0)
      return rewriter.notifyMatchFailure(op.getLoc(), "unknown element width");

    int64_t totalWidth = numElements * elemWidth;
    int64_t bitOffset = targetIdx * elemWidth;
    int64_t upperBits = totalWidth - bitOffset - elemWidth;
    SmallVector<Value, 3> concatOperands;
    if (upperBits > 0)
      concatOperands.push_back(rewriter.createOrFold<comb::ExtractOp>(
          op.getLoc(), adaptor.getInput(), bitOffset + elemWidth, upperBits));
    concatOperands.push_back(adaptor.getElement());
    if (bitOffset > 0)
      concatOperands.push_back(rewriter.createOrFold<comb::ExtractOp>(
          op.getLoc(), adaptor.getInput(), 0, bitOffset));
    Value result =
        rewriter.createOrFold<comb::ConcatOp>(op.getLoc(), concatOperands);
    rewriter.replaceOp(op, result);
    return success();
  }

  // Emits a linear mux chain inject with a series of extracts and concats.
  LogicalResult
  emitLinearMuxChainInject(hw::ArrayInjectOp op, OpAdaptor adaptor,
                           ConversionPatternRewriter &rewriter) const {
    auto arrayType = cast<hw::ArrayType>(op.getInput().getType());
    Value index = adaptor.getIndex();
    Location loc = op.getLoc();
    size_t numElements = arrayType.getNumElements();
    int64_t elemWidth = hw::getBitWidth(arrayType.getElementType());
    if (elemWidth < 0)
      return rewriter.notifyMatchFailure(op.getLoc(), "unknown element width");

    // Extract all elements from the input array
    SmallVector<Value> originalElements;
    for (size_t i = 0; i < numElements; ++i) {
      originalElements.push_back(rewriter.createOrFold<comb::ExtractOp>(
          loc, adaptor.getInput(), i * elemWidth, elemWidth));
    }

    SmallVector<Value> rowElements;
    rowElements.reserve(numElements);
    for (int originalIdx = numElements - 1; originalIdx >= 0; --originalIdx) {
      Value idxCst =
          hw::ConstantOp::create(rewriter, loc, index.getType(), originalIdx);
      Value cond = comb::ICmpOp::create(rewriter, loc, comb::ICmpPredicate::eq,
                                        index, idxCst);
      rowElements.push_back(comb::MuxOp::create(rewriter, loc, cond,
                                                adaptor.getElement(),
                                                originalElements[originalIdx]));
    }
    rewriter.replaceOpWithNewOp<comb::ConcatOp>(op, rowElements);
    return success();
  }
};

struct HWStructCreateOpConversion : OpConversionPattern<hw::StructCreateOp> {
  using OpConversionPattern<hw::StructCreateOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(hw::StructCreateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Lower struct_create to comb.concat (folding single-field and empty
    // structs). The first field occupies the MSBs, so we concatenate fields in
    // order (comb.concat places first operand at MSB).
    rewriter.replaceOp(op, rewriter.createOrFold<comb::ConcatOp>(
                               op.getLoc(), adaptor.getInput()));
    return success();
  }
};

static int64_t getFieldBitOffset(hw::StructType structType, size_t fieldIndex) {
  int64_t totalBitWidth = hw::getBitWidth(structType);
  if (totalBitWidth < 0)
    return -1;

  // Compute the bit offset from the MSB by summing the widths of all preceding
  // fields. The first field occupies the MSBs.
  int64_t consumedBits = 0;
  for (size_t i = 0; i < fieldIndex; ++i) {
    int64_t fieldWidth = hw::getBitWidth(structType.getElements()[i].type);
    assert(fieldWidth >= 0 &&
           "must be failed before if field width is unknown");
    consumedBits += fieldWidth;
  }

  int64_t fieldWidth =
      hw::getBitWidth(structType.getElements()[fieldIndex].type);
  return totalBitWidth - consumedBits - fieldWidth;
}

struct HWStructExtractOpConversion : OpConversionPattern<hw::StructExtractOp> {
  using OpConversionPattern<hw::StructExtractOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(hw::StructExtractOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto structType = cast<hw::StructType>(op.getInput().getType());
    auto fieldIndex = op.getFieldIndex();
    auto elements = structType.getElements();

    int64_t bitOffset = getFieldBitOffset(structType, fieldIndex);
    if (bitOffset < 0)
      return rewriter.notifyMatchFailure(op.getLoc(), "unknown struct width");

    int64_t fieldWidth = hw::getBitWidth(elements[fieldIndex].type);
    assert(fieldWidth >= 0 &&
           "must be failed before if field width is unknown");

    // Extract the field using comb.extract. Offset is from LSB.
    rewriter.replaceOpWithNewOp<comb::ExtractOp>(op, adaptor.getInput(),
                                                 bitOffset, fieldWidth);
    return success();
  }
};

struct HWStructInjectOpConversion : OpConversionPattern<hw::StructInjectOp> {
  using OpConversionPattern<hw::StructInjectOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(hw::StructInjectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto structType = cast<hw::StructType>(op.getInput().getType());
    auto fieldIndex = op.getFieldIndex();
    auto elements = structType.getElements();

    int64_t bitOffset = getFieldBitOffset(structType, fieldIndex);
    if (bitOffset < 0)
      return rewriter.notifyMatchFailure(op.getLoc(), "unknown struct width");

    int64_t fieldWidth = hw::getBitWidth(elements[fieldIndex].type);
    assert(fieldWidth >= 0 &&
           "must be failed before if field width is unknown");

    if (fieldWidth == 0) {
      rewriter.replaceOp(op, adaptor.getInput());
      return success();
    }

    int64_t totalBitWidth = hw::getBitWidth(structType);
    int64_t upperBits = totalBitWidth - bitOffset - fieldWidth;

    SmallVector<Value, 3> concatOperands;
    if (upperBits > 0)
      concatOperands.push_back(rewriter.createOrFold<comb::ExtractOp>(
          op.getLoc(), adaptor.getInput(), bitOffset + fieldWidth, upperBits));
    concatOperands.push_back(adaptor.getNewValue());
    if (bitOffset > 0)
      concatOperands.push_back(rewriter.createOrFold<comb::ExtractOp>(
          op.getLoc(), adaptor.getInput(), 0, bitOffset));

    Value result =
        rewriter.createOrFold<comb::ConcatOp>(op.getLoc(), concatOperands);
    rewriter.replaceOp(op, result);
    return success();
  }
};
} // namespace

/// Compute the bit offset of each field of a struct, counted from the LSB. The
/// first field occupies the MSBs.
static SmallVector<int64_t> getStructFieldOffsets(hw::StructType structType) {
  SmallVector<int64_t> offsets;
  int64_t offset = hw::getBitWidth(structType);
  assert(offset >= 0 && "must be failed before if field width is unknown");

  for (auto field : structType.getElements()) {
    int64_t fieldWidth = hw::getBitWidth(field.type);
    assert(fieldWidth >= 0 &&
           "must be failed before if field width is unknown");
    offset -= fieldWidth;
    offsets.push_back(offset);
  }
  return offsets;
}

namespace {
struct HWStructExplodeOpConversion : OpConversionPattern<hw::StructExplodeOp> {
  using OpConversionPattern<hw::StructExplodeOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(hw::StructExplodeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto structType = cast<hw::StructType>(op.getInput().getType());
    if (hw::getBitWidth(structType) < 0)
      return rewriter.notifyMatchFailure(op.getLoc(), "unknown struct width");

    // Extract every field using comb.extract.
    SmallVector<Value> fields;
    for (auto [field, offset] :
         llvm::zip(structType.getElements(), getStructFieldOffsets(structType)))
      fields.push_back(rewriter.createOrFold<comb::ExtractOp>(
          op.getLoc(), adaptor.getInput(), offset,
          hw::getBitWidth(field.type)));
    rewriter.replaceOp(op, fields);
    return success();
  }
};

struct BitcastOpConversion : OpConversionPattern<hw::BitcastOp> {
  using OpConversionPattern<hw::BitcastOp>::OpConversionPattern;
  // Recreate bitcast with legalized types.
  LogicalResult
  matchAndRewrite(hw::BitcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto inputTy = adaptor.getInput().getType();
    auto outputTy = typeConverter->convertType(op.getType());
    if (!outputTy)
      return rewriter.notifyMatchFailure(op, "Failed to convert result type.");

    auto inBits = hw::getBitWidth(inputTy);
    auto outBits = hw::getBitWidth(outputTy);
    if (inBits != outBits)
      return rewriter.notifyMatchFailure(
          op, "Width of converted types does not match.");
    if (inBits < 0)
      return rewriter.notifyMatchFailure(op, "Unknown bitwidth.");

    auto bitcastOp = rewriter.createOrFold<hw::BitcastOp>(op.getLoc(), outputTy,
                                                          adaptor.getInput());
    rewriter.replaceOp(op, bitcastOp);
    return success();
  }
};

/// Recreate an op with legalized operand and result types.
/// All attributes and properties are preserved.
template <typename OpTy>
struct TypeConversionPattern : OpConversionPattern<OpTy> {
  using OpConversionPattern<OpTy>::OpConversionPattern;
  using OpAdaptor = typename OpConversionPattern<OpTy>::OpAdaptor;

  LogicalResult
  matchAndRewrite(OpTy op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newOp = convertOpResultTypes(op, adaptor.getOperands(),
                                      *this->getTypeConverter(), rewriter);
    if (failed(newOp))
      return failure();
    rewriter.replaceOp(op, (*newOp)->getResults());
    return success();
  }
};

/// A type converter is needed to perform the in-flight materialization of
/// aggregate types to integer types.
class AggregateTypeConverter : public TypeConverter {
public:
  AggregateTypeConverter() {
    addConversion([](Type type) -> Type { return type; });
    addConversion([](hw::ArrayType t) -> Type {
      auto bitWidth = t.getBitWidth();
      if (!bitWidth)
        return {};
      return IntegerType::get(t.getContext(), *bitWidth);
    });
    addConversion([](hw::StructType t) -> Type {
      auto bitWidth = t.getBitWidth();
      if (!bitWidth)
        return {};
      return IntegerType::get(t.getContext(), *bitWidth);
    });
    addConversion([](hw::UnionType t) -> Type {
      auto bitWidth = t.getBitWidth();
      if (!bitWidth)
        return {};
      return IntegerType::get(t.getContext(), *bitWidth);
    });
    addTargetMaterialization([](mlir::OpBuilder &builder, mlir::Type resultType,
                                mlir::ValueRange inputs,
                                mlir::Location loc) -> mlir::Value {
      if (inputs.size() != 1)
        return Value();

      return hw::BitcastOp::create(builder, loc, resultType, inputs[0])
          ->getResult(0);
    });

    addSourceMaterialization([](mlir::OpBuilder &builder, mlir::Type resultType,
                                mlir::ValueRange inputs,
                                mlir::Location loc) -> mlir::Value {
      if (inputs.size() != 1)
        return Value();

      return hw::BitcastOp::create(builder, loc, resultType, inputs[0])
          ->getResult(0);
    });
  }
};
} // namespace

static void populateHWAggregateToCombOpConversionPatterns(
    RewritePatternSet &patterns, AggregateTypeConverter &typeConverter) {
  patterns.add<
      HWArrayGetOpConversion, HWArrayCreateLikeOpConversion<hw::ArrayCreateOp>,
      HWArrayCreateLikeOpConversion<hw::ArrayConcatOp>,
      HWAggregateConstantOpConversion, HWArraySliceOpConversion,
      HWArrayInjectOpConversion, HWStructCreateOpConversion,
      HWStructExtractOpConversion, HWStructInjectOpConversion,
      HWStructExplodeOpConversion, HWUnionCreateOpConversion,
      HWUnionExtractOpConversion, BitcastOpConversion,
      TypeConversionPattern<comb::MuxOp>, TypeConversionPattern<seq::FirRegOp>,
      TypeConversionPattern<seq::CompRegOp>>(typeConverter,
                                             patterns.getContext());
}

namespace {
struct HWAggregateToCombPass
    : public hw::impl::HWAggregateToCombBase<HWAggregateToCombPass> {
  void runOnOperation() override;
  using HWAggregateToCombBase<HWAggregateToCombPass>::HWAggregateToCombBase;
};
} // namespace

void HWAggregateToCombPass::runOnOperation() {
  ConversionTarget target(getContext());

  target.addIllegalOp<hw::ArrayGetOp, hw::ArrayCreateOp, hw::ArrayConcatOp,
                      hw::AggregateConstantOp, hw::ArrayInjectOp,
                      hw::ArraySliceOp, hw::StructCreateOp, hw::StructExtractOp,
                      hw::StructInjectOp, hw::StructExplodeOp,
                      hw::UnionCreateOp, hw::UnionExtractOp>();
  target.addLegalDialect<hw::HWDialect, comb::CombDialect>();

  RewritePatternSet patterns(&getContext());
  AggregateTypeConverter typeConverter;
  populateHWAggregateToCombOpConversionPatterns(patterns, typeConverter);

  target.addDynamicallyLegalOp<comb::MuxOp, hw::BitcastOp, seq::FirRegOp>(
      [&typeConverter](auto op) { return typeConverter.isLegal(op); });
  // NOTE: CompRegs with an seq.initial value are not lowered for now.
  target.addDynamicallyLegalOp<seq::CompRegOp>(
      [&typeConverter](seq::CompRegOp op) {
        return op.getInitialValue() || typeConverter.isLegal(op.getOperation());
      });

  if (failed(mlir::applyPartialConversion(getOperation(), target,
                                          std::move(patterns))))
    return signalPassFailure();
}
