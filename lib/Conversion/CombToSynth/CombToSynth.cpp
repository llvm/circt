//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This is the main Comb to Synth Conversion Pass Implementation.
//
//  High-level Comb Operations
//             |
//             v
//   +-------------------+
//   | and, or, xor, mux |
//   +---------+---------+
//             |
//          +-----+
//          | AIG |
//          +-----+
//
//===----------------------------------------------------------------------===//

#include "circt/Conversion/CombToSynth.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/Datapath/DatapathOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/Synth/SynthDialect.h"
#include "circt/Dialect/Synth/SynthOps.h"
#include "circt/Support/LLVM.h"
#include "circt/Support/Naming.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/PointerUnion.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/DivisionByConstantInfo.h"
#include "llvm/Support/MathExtras.h"
#include <array>
#include <utility>

#define DEBUG_TYPE "comb-to-synth"

namespace circt {
#define GEN_PASS_DEF_CONVERTCOMBTOSYNTH
#include "circt/Conversion/Passes.h.inc"
} // namespace circt

using namespace circt;
using namespace comb;

//===----------------------------------------------------------------------===//
// Utility Functions
//===----------------------------------------------------------------------===//

// A wrapper for comb::extractBits that returns a SmallVector<Value>.
static SmallVector<Value> extractBits(OpBuilder &builder, Value val) {
  SmallVector<Value> bits;
  comb::extractBits(builder, val, bits);
  return bits;
}

// Construct a mux tree for shift operations. `isLeftShift` controls the
// direction of the shift operation and is used to determine order of the
// padding and extracted bits. Callbacks `getPadding` and `getExtract` are used
// to get the padding and extracted bits for each shift amount. `getPadding`
// could return a nullptr as i0 value but except for that, these callbacks must
// return a valid value for each shift amount in the range [0, maxShiftAmount].
// The value for `maxShiftAmount` is used as the out-of-bounds value.
template <bool isLeftShift>
static Value createShiftLogic(ConversionPatternRewriter &rewriter, Location loc,
                              Value shiftAmount, int64_t maxShiftAmount,
                              llvm::function_ref<Value(int64_t)> getPadding,
                              llvm::function_ref<Value(int64_t)> getExtract) {
  if (maxShiftAmount <= 0)
    return getPadding(maxShiftAmount);

  // Extract individual bits from shift amount
  auto bits = extractBits(rewriter, shiftAmount);

  // Create nodes for each possible shift amount
  SmallVector<Value> nodes;
  nodes.reserve(maxShiftAmount);
  for (int64_t i = 0; i < maxShiftAmount; ++i) {
    Value extract = getExtract(i);
    Value padding = getPadding(i);

    if (!padding) {
      nodes.push_back(extract);
      continue;
    }

    // Concatenate extracted bits with padding
    if (isLeftShift)
      nodes.push_back(
          rewriter.createOrFold<comb::ConcatOp>(loc, extract, padding));
    else
      nodes.push_back(
          rewriter.createOrFold<comb::ConcatOp>(loc, padding, extract));
  }

  // Create out-of-bounds value
  auto outOfBoundsValue = getPadding(maxShiftAmount);
  assert(outOfBoundsValue && "outOfBoundsValue must be valid");

  // Construct mux tree for shift operation
  auto result =
      comb::constructMuxTree(rewriter, loc, bits, nodes, outOfBoundsValue);

  // Add bounds checking
  auto inBound = rewriter.createOrFold<comb::ICmpOp>(
      loc, ICmpPredicate::ult, shiftAmount,
      hw::ConstantOp::create(rewriter, loc, shiftAmount.getType(),
                             maxShiftAmount));

  return rewriter.createOrFold<comb::MuxOp>(loc, inBound, result,
                                            outOfBoundsValue);
}

// Extracts a single bit `bitIdx` from `val`, peeling `comb.concat` and
// `comb.replicate` operations so constant-zero upper or lower shift-amount
// chunks fold directly to `hw.constant` without materializing wide extracts.
static Value extractSingleBitPeelingConcat(OpBuilder &builder, Location loc,
                                           Value val, int64_t bitIdx) {
  while (true) {
    if (auto concat = val.getDefiningOp<comb::ConcatOp>()) {
      int64_t curLow = 0;
      Value matchedInput;
      int64_t matchedBit = 0;
      for (Value input : llvm::reverse(concat.getInputs())) {
        int64_t inW = input.getType().getIntOrFloatBitWidth();
        if (bitIdx >= curLow && bitIdx < curLow + inW) {
          matchedInput = input;
          matchedBit = bitIdx - curLow;
          break;
        }
        curLow += inW;
      }
      if (matchedInput) {
        val = matchedInput;
        bitIdx = matchedBit;
        continue;
      }
    }
    if (auto rep = val.getDefiningOp<comb::ReplicateOp>()) {
      Value in = rep.getInput();
      int64_t inW = in.getType().getIntOrFloatBitWidth();
      if (inW > 0) {
        val = in;
        bitIdx %= inW;
        continue;
      }
    }
    break;
  }
  return builder.createOrFold<comb::ExtractOp>(loc, val, bitIdx, 1);
}

// Flattens nested `comb.concat` operations into `chunks` from MSB to LSB.
static void flattenConcatChunks(Value val, SmallVectorImpl<Value> &chunks) {
  SmallVector<Value, 8> worklist = {val};
  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    if (auto concat = cur.getDefiningOp<comb::ConcatOp>()) {
      llvm::append_range(worklist, llvm::reverse(concat.getInputs()));
      continue;
    }
    chunks.push_back(cur);
  }
}

// Emits an unsigned bounds check `shiftAmount <u maxShiftAmount`, peeling
// constant-zero MSB and LSB chunks from `shiftAmount` so zero-extended wide
// shift amounts only compare their active low bits. Returns `Value()` when
// `shiftAmount <u maxShiftAmount` is statically guaranteed to be true, or a
// constant `i1 0` when the shift is statically out of bounds.
static Value emitShiftInBoundsCheck(ConversionPatternRewriter &rewriter,
                                    Location loc, Value shiftAmount,
                                    int64_t maxShiftAmount) {
  if (maxShiftAmount <= 0)
    return hw::ConstantOp::create(rewriter, loc, rewriter.getI1Type(), 0);

  SmallVector<Value, 4> chunks;
  flattenConcatChunks(shiftAmount, chunks);

  // Drop leading (MSB) constant-zero chunks. If a leading chunk is a non-zero
  // constant whose minimum shifted value is >= maxShiftAmount, the shift is
  // statically out of bounds.
  int64_t remainingWidth = shiftAmount.getType().getIntOrFloatBitWidth();
  size_t firstActive = 0;
  while (firstActive < chunks.size()) {
    int64_t chunkWidth = chunks[firstActive].getType().getIntOrFloatBitWidth();
    remainingWidth -= chunkWidth;
    if (auto cst = chunks[firstActive].getDefiningOp<hw::ConstantOp>()) {
      const APInt &val = cst.getValue();
      if (val.isZero()) {
        ++firstActive;
        continue;
      }
      uint64_t uMax = static_cast<uint64_t>(maxShiftAmount);
      // Guard host uint64_t shifts and APInt::getZExtValue(). Because
      // maxShiftAmount <= width < 2^63, any non-zero chunk extending into bit
      // positions >= 64 is guaranteed >= maxShiftAmount (out of bounds).
      if (remainingWidth >= 64 ||
          val.getActiveBits() + static_cast<uint64_t>(remainingWidth) > 64 ||
          (val.getZExtValue() << remainingWidth) >= uMax)
        return hw::ConstantOp::create(rewriter, loc, rewriter.getI1Type(), 0);
    }
    break;
  }
  if (firstActive == chunks.size())
    return Value();

  ArrayRef<Value> activeChunks =
      ArrayRef<Value>(chunks).drop_front(firstActive);
  int64_t scaledMax = maxShiftAmount;

  // Peel trailing (LSB) constant-zero chunks using the exact integer identity:
  // `(upper << k) <u M  <=>  upper <u divideCeil(M, 1 << k)`.
  while (activeChunks.size() > 1) {
    auto lsbCst = activeChunks.back().getDefiningOp<hw::ConstantOp>();
    if (!lsbCst || !lsbCst.getValue().isZero())
      break;
    int64_t k = lsbCst.getType().getIntOrFloatBitWidth();
    // Avoid shifting int64_t by >= 63; wider zero LSB chunks are left in
    // activeChunks and handled by the arbitrary-width comb.icmp ult fallback.
    if (k <= 0 || k >= 63)
      break;
    scaledMax = llvm::divideCeil(scaledMax, int64_t{1} << k);
    activeChunks = activeChunks.drop_back();
  }

  int64_t activeWidth = 0;
  for (Value c : activeChunks)
    activeWidth += c.getType().getIntOrFloatBitWidth();

  if (activeWidth < 62 && (int64_t{1} << activeWidth) <= scaledMax)
    return Value();

  Value activeShift =
      activeChunks.size() == 1
          ? activeChunks.front()
          : rewriter.createOrFold<comb::ConcatOp>(loc, activeChunks);
  Type activeType = rewriter.getIntegerType(activeWidth);
  return rewriter.createOrFold<comb::ICmpOp>(
      loc, ICmpPredicate::ult, activeShift,
      hw::ConstantOp::create(rewriter, loc, activeType, scaledMax));
}

// Constructs an O(W log W) logarithmic barrel shifter for `maxShiftAmount > 2`.
template <bool isLeftShift>
static Value
createBarrelShiftLogic(ConversionPatternRewriter &rewriter, Location loc,
                       Value lhs, Value shiftAmount, int64_t maxShiftAmount,
                       llvm::function_ref<Value(int64_t)> getPadding,
                       llvm::function_ref<Value(int64_t)> getStepPadding) {
  Value inBound =
      emitShiftInBoundsCheck(rewriter, loc, shiftAmount, maxShiftAmount);
  if (inBound) {
    if (auto cst = inBound.getDefiningOp<hw::ConstantOp>()) {
      if (cst.getValue().isZero())
        return getPadding(maxShiftAmount);
      inBound = Value();
    }
  }

  int64_t width = lhs.getType().getIntOrFloatBitWidth();
  int64_t shiftWidth = shiftAmount.getType().getIntOrFloatBitWidth();
  Value cur = lhs;

  // Build log2(maxShiftAmount) barrel-shifter stages: stage `s` conditionally
  // shifts `cur` by 2^s when bit `s` of `shiftAmount` is 1, skipping stages
  // whose selector bit folds to 0 and eliminating the mux when it folds to 1.
  // Any shift amount >= maxShiftAmount is masked by `inBound` below.
  for (int64_t stage = 0; stage < shiftWidth; ++stage) {
    if (stage >= 62 || (int64_t{1} << stage) >= maxShiftAmount)
      break;
    int64_t step = int64_t{1} << stage;
    Value bit =
        extractSingleBitPeelingConcat(rewriter, loc, shiftAmount, stage);
    auto cstBit = bit.getDefiningOp<hw::ConstantOp>();
    if (cstBit && cstBit.getValue().isZero())
      continue;
    Value extract =
        isLeftShift
            ? rewriter.createOrFold<comb::ExtractOp>(loc, cur, 0, width - step)
            : rewriter.createOrFold<comb::ExtractOp>(loc, cur, step,
                                                     width - step);
    Value padding = getStepPadding(step);
    Value shifted =
        isLeftShift
            ? rewriter.createOrFold<comb::ConcatOp>(loc, extract, padding)
            : rewriter.createOrFold<comb::ConcatOp>(loc, padding, extract);
    if (cstBit && cstBit.getValue().isOne())
      cur = shifted;
    else
      cur = rewriter.createOrFold<comb::MuxOp>(loc, bit, shifted, cur);
  }

  if (!inBound)
    return cur;
  return rewriter.createOrFold<comb::MuxOp>(loc, inBound, cur,
                                            getPadding(maxShiftAmount));
}

// Lowers a shift operation by folding constant shift amounts directly to a
// single bit slice and padding, using a mux tree for narrow shift ranges
// (`maxShiftAmount <= 2`), and constructing a logarithmic barrel shifter for
// wider shift ranges. `getPadding(index)` produces the total padding for a
// single-step shift by `index` (and the full out-of-bounds value at
// `maxShiftAmount`), whereas `getStepPadding(step)` produces the exact
// `step`-bit padding inserted at one barrel-shifter stage (which differs from
// `getPadding` for arithmetic right shift).
// `maxShiftAmount` is the architectural shift-amount limit (`width` or
// `width - 1`) used both to bound stages and to size
// `getPadding(maxShiftAmount)` for out-of-bounds shifts; constant-0 bits in
// `shiftAmount` (e.g. `{7'd0, b[0]}`) are still folded per stage and in
// `emitShiftInBoundsCheck`.
template <bool isLeftShift>
static Value lowerShift(ConversionPatternRewriter &rewriter, Location loc,
                        Value lhs, Value shiftAmount, int64_t maxShiftAmount,
                        llvm::function_ref<Value(int64_t)> getPadding,
                        llvm::function_ref<Value(int64_t)> getExtract,
                        llvm::function_ref<Value(int64_t)> getStepPadding) {
  int64_t width = lhs.getType().getIntOrFloatBitWidth();
  if (width == 0)
    return lhs;
  if (auto constRhs = shiftAmount.getDefiningOp<hw::ConstantOp>()) {
    const APInt &amt = constRhs.getValueAttr().getValue();
    if (amt.isZero())
      return lhs;
    if (amt.uge(maxShiftAmount))
      return getPadding(maxShiftAmount);
    int64_t shiftAmt = amt.getZExtValue();
    Value extracted = getExtract(shiftAmt);
    Value padding = getPadding(shiftAmt);
    return isLeftShift
               ? rewriter.createOrFold<comb::ConcatOp>(loc, extracted, padding)
               : rewriter.createOrFold<comb::ConcatOp>(loc, padding, extracted);
  }
  if (maxShiftAmount <= 2)
    return createShiftLogic<isLeftShift>(
        rewriter, loc, shiftAmount, maxShiftAmount, getPadding, getExtract);
  return createBarrelShiftLogic<isLeftShift>(rewriter, loc, lhs, shiftAmount,
                                             maxShiftAmount, getPadding,
                                             getStepPadding);
}

// Return a majority function implemented with Comb operations. `carry` has
// slightly smaller depth than the other inputs.
static Value createMajorityFunction(OpBuilder &rewriter, Location loc, Value a,
                                    Value b, Value carry) {
  // maj(a, b, c) = (c & (a ^ b)) | (a & b)
  auto aXnorB = comb::XorOp::create(rewriter, loc, ValueRange{a, b}, true);
  auto andOp =
      comb::AndOp::create(rewriter, loc, ValueRange{carry, aXnorB}, true);
  auto aAndB = comb::AndOp::create(rewriter, loc, ValueRange{a, b}, true);
  return comb::OrOp::create(rewriter, loc, ValueRange{andOp, aAndB}, true);
}

static Value extractMSB(OpBuilder &builder, Value val) {
  return builder.createOrFold<comb::ExtractOp>(
      val.getLoc(), val, val.getType().getIntOrFloatBitWidth() - 1, 1);
}

static Value extractOtherThanMSB(OpBuilder &builder, Value val) {
  return builder.createOrFold<comb::ExtractOp>(
      val.getLoc(), val, 0, val.getType().getIntOrFloatBitWidth() - 1);
}

namespace {
// A union of Value and IntegerAttr to cleanly handle constant values.
using ConstantOrValue = llvm::PointerUnion<Value, mlir::IntegerAttr>;
} // namespace

// Return the number of unknown bits and populate the concatenated values.
static int64_t getNumUnknownBitsAndPopulateValues(
    Value value, llvm::SmallVectorImpl<ConstantOrValue> &values) {
  // Constant or zero width value are all known.
  if (value.getType().isInteger(0))
    return 0;

  // Recursively count unknown bits for concat.
  if (auto concat = value.getDefiningOp<comb::ConcatOp>()) {
    int64_t totalUnknownBits = 0;
    for (auto concatInput : llvm::reverse(concat.getInputs())) {
      auto unknownBits =
          getNumUnknownBitsAndPopulateValues(concatInput, values);
      if (unknownBits < 0)
        return unknownBits;
      totalUnknownBits += unknownBits;
    }
    return totalUnknownBits;
  }

  // Constant value is known.
  if (auto constant = value.getDefiningOp<hw::ConstantOp>()) {
    values.push_back(constant.getValueAttr());
    return 0;
  }

  // Consider other operations as unknown bits.
  // TODO: We can handle replicate, extract, etc.
  values.push_back(value);
  return hw::getBitWidth(value.getType());
}

// Return a value that substitutes the unknown bits with the mask.
static APInt
substitueMaskToValues(size_t width,
                      llvm::SmallVectorImpl<ConstantOrValue> &constantOrValues,
                      uint32_t mask) {
  uint32_t bitPos = 0, unknownPos = 0;
  APInt result(width, 0);
  for (auto constantOrValue : constantOrValues) {
    int64_t elemWidth;
    if (auto constant = dyn_cast<IntegerAttr>(constantOrValue)) {
      elemWidth = constant.getValue().getBitWidth();
      result.insertBits(constant.getValue(), bitPos);
    } else {
      elemWidth = hw::getBitWidth(cast<Value>(constantOrValue).getType());
      assert(elemWidth >= 0 && "unknown bit width");
      assert(elemWidth + unknownPos < 32 && "unknown bit width too large");
      // Create a mask for the unknown bits.
      uint32_t usedBits = (mask >> unknownPos) & ((1 << elemWidth) - 1);
      result.insertBits(APInt(elemWidth, usedBits), bitPos);
      unknownPos += elemWidth;
    }
    bitPos += elemWidth;
  }

  return result;
}

// Emulate a binary operation with unknown bits using a table lookup.
// This function enumerates all possible combinations of unknown bits and
// emulates the operation for each combination.
static LogicalResult emulateBinaryOpForUnknownBits(
    ConversionPatternRewriter &rewriter, int64_t maxEmulationUnknownBits,
    Operation *op,
    llvm::function_ref<APInt(const APInt &, const APInt &)> emulate) {
  SmallVector<ConstantOrValue> lhsValues, rhsValues;

  assert(op->getNumResults() == 1 && op->getNumOperands() == 2 &&
         "op must be a single result binary operation");

  auto lhs = op->getOperand(0);
  auto rhs = op->getOperand(1);
  auto width = op->getResult(0).getType().getIntOrFloatBitWidth();
  auto loc = op->getLoc();
  auto numLhsUnknownBits = getNumUnknownBitsAndPopulateValues(lhs, lhsValues);
  auto numRhsUnknownBits = getNumUnknownBitsAndPopulateValues(rhs, rhsValues);

  // If unknown bit width is detected, abort the lowering.
  if (numLhsUnknownBits < 0 || numRhsUnknownBits < 0)
    return failure();

  int64_t totalUnknownBits = numLhsUnknownBits + numRhsUnknownBits;
  if (totalUnknownBits > maxEmulationUnknownBits)
    return failure();

  SmallVector<Value> emulatedResults;
  emulatedResults.reserve(1 << totalUnknownBits);

  // Emulate all possible cases.
  DenseMap<IntegerAttr, hw::ConstantOp> constantPool;
  auto getConstant = [&](const APInt &value) -> hw::ConstantOp {
    auto attr = rewriter.getIntegerAttr(rewriter.getIntegerType(width), value);
    auto it = constantPool.find(attr);
    if (it != constantPool.end())
      return it->second;
    auto constant = hw::ConstantOp::create(rewriter, loc, value);
    constantPool[attr] = constant;
    return constant;
  };

  for (uint32_t lhsMask = 0, lhsMaskEnd = 1 << numLhsUnknownBits;
       lhsMask < lhsMaskEnd; ++lhsMask) {
    APInt lhsValue = substitueMaskToValues(width, lhsValues, lhsMask);
    for (uint32_t rhsMask = 0, rhsMaskEnd = 1 << numRhsUnknownBits;
         rhsMask < rhsMaskEnd; ++rhsMask) {
      APInt rhsValue = substitueMaskToValues(width, rhsValues, rhsMask);
      // Emulate.
      emulatedResults.push_back(getConstant(emulate(lhsValue, rhsValue)));
    }
  }

  // Create selectors for mux tree.
  SmallVector<Value> selectors;
  selectors.reserve(totalUnknownBits);
  for (auto &concatedValues : {rhsValues, lhsValues})
    for (auto valueOrConstant : concatedValues) {
      auto value = dyn_cast<Value>(valueOrConstant);
      if (!value)
        continue;
      extractBits(rewriter, value, selectors);
    }

  assert(totalUnknownBits == static_cast<int64_t>(selectors.size()) &&
         "number of selectors must match");
  auto muxed = constructMuxTree(rewriter, loc, selectors, emulatedResults,
                                getConstant(APInt::getZero(width)));

  replaceOpAndCopyNamehint(rewriter, op, muxed);
  return success();
}

static Value createLShrByConstant(OpBuilder &builder, Location loc, Value value,
                                  unsigned amount) {
  if (amount == 0)
    return value;
  return builder.createOrFold<comb::ShrUOp>(
      loc, value,
      hw::ConstantOp::create(
          builder, loc,
          APInt(value.getType().getIntOrFloatBitWidth(), amount)));
}

static Value createAShrByConstant(OpBuilder &builder, Location loc, Value value,
                                  unsigned amount) {
  if (amount == 0)
    return value;
  return builder.createOrFold<comb::ShrSOp>(
      loc, value,
      hw::ConstantOp::create(
          builder, loc,
          APInt(value.getType().getIntOrFloatBitWidth(), amount)));
}

template <bool isSigned>
static Value createMulHigh(OpBuilder &builder, Location loc, Value lhs,
                           const APInt &rhs) {
  unsigned width = lhs.getType().getIntOrFloatBitWidth();
  auto destTy = builder.getIntegerType(width << 1);
  // Compute the high half of a double-width product. For signed division,
  // sign-extend both operands so this acts like a signed multiply-high.
  Value wideLhs = isSigned ? comb::createOrFoldSExt(builder, loc, lhs, destTy)
                           : comb::createZExt(builder, loc, lhs, width << 1);
  Value wideRhs = hw::ConstantOp::create(
      builder, loc, isSigned ? rhs.sext(width << 1) : rhs.zext(width << 1));
  Value product = builder.createOrFold<comb::MulOp>(
      loc, ValueRange{wideLhs, wideRhs}, /*twoState=*/true);
  return builder.createOrFold<comb::ExtractOp>(loc, product, width, width);
}

static Value lowerUnsignedDivByConstant(OpBuilder &builder, Location loc,
                                        Value lhs, const APInt &divisor) {
  auto info = llvm::UnsignedDivisionByConstantInfo::get(divisor);
  Value q = createLShrByConstant(builder, loc, lhs, info.PreShift);
  q = createMulHigh<false>(builder, loc, q, info.Magic);
  if (info.IsAdd) {
    Value diff = builder.createOrFold<comb::SubOp>(loc, lhs, q);
    diff = createLShrByConstant(builder, loc, diff, 1);
    q = builder.createOrFold<comb::AddOp>(loc, q, diff);
  }
  return createLShrByConstant(builder, loc, q, info.PostShift);
}

static Value lowerSignedDivByConstant(OpBuilder &builder, Location loc,
                                      Value lhs, const APInt &divisor) {
  unsigned width = lhs.getType().getIntOrFloatBitWidth();
  auto info = llvm::SignedDivisionByConstantInfo::get(divisor);
  Value q = createMulHigh<true>(builder, loc, lhs, info.Magic);
  // Depending on the magic constant the signed magic may need to
  // add or subtract the dividend before the final shift.
  if (divisor.isStrictlyPositive() && info.Magic.isNegative())
    q = builder.createOrFold<comb::AddOp>(loc, q, lhs);
  else if (divisor.isNegative() && info.Magic.isStrictlyPositive())
    q = builder.createOrFold<comb::SubOp>(loc, q, lhs);
  q = createAShrByConstant(builder, loc, q, info.ShiftAmount);
  // Signed division rounds to zero. Add one back for negative tentative
  // quotients after the arithmetic shift.
  Value signBit = builder.createOrFold<comb::ExtractOp>(loc, q, width - 1, 1);
  Value signPadded = comb::createZExt(builder, loc, signBit, width);
  return builder.createOrFold<comb::AddOp>(loc, q, signPadded);
}

/// Lower an unsigned division with a non-constant divisor to a combinational
/// restoring array divider. Returns the quotient and the remainder.
///
/// The divider processes the dividend from MSB to LSB. In every step the
/// partial remainder is shifted left by one, the next dividend bit is shifted
/// in, and the divisor is trially subtracted. If the subtraction does not
/// borrow, the quotient bit is one and the difference becomes the new partial
/// remainder; otherwise the quotient bit is zero and the partial remainder is
/// restored. The partial remainder is kept `width + 1` bits wide so the borrow
/// can be read off the MSB of the difference.
///
/// Division by zero yields an all-ones quotient and the dividend as remainder.
static std::pair<Value, Value>
lowerUnsignedDivRem(OpBuilder &builder, Location loc, Value lhs, Value rhs) {
  unsigned width = lhs.getType().getIntOrFloatBitWidth();
  unsigned remWidth = width + 1;
  Value wideRhs = comb::createZExt(builder, loc, rhs, remWidth);

  SmallVector<Value> lhsBits = extractBits(builder, lhs);

  // Partial remainder, `width + 1` bits wide.
  Value remainder =
      hw::ConstantOp::create(builder, loc, APInt::getZero(remWidth));
  // Quotient bits, produced MSB first (the order `comb.concat` expects).
  SmallVector<Value> quotientBits;
  quotientBits.reserve(width);
  for (Value lhsBit : llvm::reverse(lhsBits)) {
    // remainder = (remainder << 1) | lhsBit
    Value shifted =
        builder.createOrFold<comb::ExtractOp>(loc, remainder, 0, remWidth - 1);
    remainder = builder.createOrFold<comb::ConcatOp>(loc, shifted, lhsBit);
    // Trial subtraction. The MSB of the difference is set iff it borrowed.
    Value diff = builder.createOrFold<comb::SubOp>(loc, remainder, wideRhs);
    Value borrow =
        builder.createOrFold<comb::ExtractOp>(loc, diff, remWidth - 1, 1);
    quotientBits.push_back(comb::createOrFoldNot(builder, loc, borrow));
    remainder = builder.createOrFold<comb::MuxOp>(loc, borrow, remainder, diff);
  }

  Value quotient = builder.createOrFold<comb::ConcatOp>(loc, quotientBits);
  Value finalRemainder =
      builder.createOrFold<comb::ExtractOp>(loc, remainder, 0, width);
  return {quotient, finalRemainder};
}

/// Lower a signed division with a non-constant divisor to a restoring array
/// divider operating on the magnitudes of the operands. Returns the quotient
/// and the remainder, rounded towards zero like `comb.divs` / `comb.mods`: the
/// quotient is negative iff the signs of the operands differ, and the
/// remainder takes the sign of the dividend.
static std::pair<Value, Value>
lowerSignedDivRem(OpBuilder &builder, Location loc, Value lhs, Value rhs) {
  unsigned width = lhs.getType().getIntOrFloatBitWidth();
  Value zero = hw::ConstantOp::create(builder, loc, APInt::getZero(width));
  auto negateIf = [&](Value value, Value shouldNegate) {
    Value negated = builder.createOrFold<comb::SubOp>(loc, zero, value);
    return builder.createOrFold<comb::MuxOp>(loc, shouldNegate, negated, value);
  };

  Value lhsNegative =
      builder.createOrFold<comb::ExtractOp>(loc, lhs, width - 1, 1);
  Value rhsNegative =
      builder.createOrFold<comb::ExtractOp>(loc, rhs, width - 1, 1);
  // Materialize the magnitudes in a fixed order; the order in which function
  // arguments are evaluated is unspecified.
  Value lhsMagnitude = negateIf(lhs, lhsNegative);
  Value rhsMagnitude = negateIf(rhs, rhsNegative);
  auto [quotient, remainder] =
      lowerUnsignedDivRem(builder, loc, lhsMagnitude, rhsMagnitude);

  Value quotientNegative =
      builder.createOrFold<comb::XorOp>(loc, lhsNegative, rhsNegative, true);
  Value signedQuotient = negateIf(quotient, quotientNegative);
  Value signedRemainder = negateIf(remainder, lhsNegative);
  return {signedQuotient, signedRemainder};
}

//===----------------------------------------------------------------------===//
// Adder Architecture Selection
//===----------------------------------------------------------------------===//

using synth::AdderArchitecture;

static AdderArchitecture determineAdderArch(Operation *op, int64_t width,
                                            AdderArchitecture defaultArch) {
  if (auto strAttr = op->getAttrOfType<StringAttr>("synth.test.arch")) {
    if (std::optional<AdderArchitecture> arch =
            llvm::StringSwitch<std::optional<AdderArchitecture>>(
                strAttr.getValue())
                .Case("SKLANSKEY", AdderArchitecture::Sklanskey)
                .Case("KOGGE-STONE", AdderArchitecture::KoggeStone)
                .Case("BRENT-KUNG", AdderArchitecture::BrentKung)
                .Case("RIPPLE-CARRY", AdderArchitecture::RippleCarry)
                .Default(std::nullopt))
      return *arch;
  }

  if (defaultArch != AdderArchitecture::Default)
    return defaultArch;

  // Determine using width as a heuristic.
  // TODO: Perform a more thorough analysis to motivate the choices or
  // implement an adder synthesis algorithm to construct an optimal adder
  // under the given timing constraints - see the work of Zimmermann

  // For very small adders, overhead of a parallel prefix adder is likely not
  // worth it.
  if (width < 8)
    return AdderArchitecture::RippleCarry;

  // Sklanskey is a good compromise for high-performance, but has high fanout
  // which may lead to wiring congestion for very large adders.
  if (width <= 32)
    return AdderArchitecture::Sklanskey;

  // Kogge-Stone uses greater area than Sklanskey but has lower fanout thus
  // may be preferable for larger adders.
  return AdderArchitecture::KoggeStone;
}

//===----------------------------------------------------------------------===//
// Conversion patterns
//===----------------------------------------------------------------------===//

namespace {

/// Lower a comb::AndOp operation to synth::aig::AndInverterOp
struct CombAndOpConversion : OpConversionPattern<AndOp> {
  using OpConversionPattern<AndOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(AndOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<bool> nonInverts(adaptor.getInputs().size(), false);
    replaceOpWithNewOpAndCopyNamehint<synth::aig::AndInverterOp>(
        rewriter, op, adaptor.getInputs(), nonInverts);
    return success();
  }
};

/// Lower a comb::OrOp operation to synth::aig::AndInverterOp with invert flags
struct CombOrToAIGConversion : OpConversionPattern<OrOp> {
  using OpConversionPattern<OrOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(OrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Implement Or using And and invert flags: a | b = ~(~a & ~b)
    SmallVector<bool> allInverts(adaptor.getInputs().size(), true);
    auto andOp = synth::aig::AndInverterOp::create(
        rewriter, op.getLoc(), adaptor.getInputs(), allInverts);
    replaceOpWithNewOpAndCopyNamehint<synth::aig::AndInverterOp>(
        rewriter, op, andOp,
        /*invert=*/true);
    return success();
  }
};

struct CombXorOpToSynthConversion : OpConversionPattern<XorOp> {
  using OpConversionPattern<XorOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(XorOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<bool> inverted(adaptor.getInputs().size(), false);
    replaceOpWithNewOpAndCopyNamehint<synth::XorInverterOp>(
        rewriter, op, adaptor.getInputs(), inverted);
    return success();
  }
};

/// Lower a synth::XorOp operation to AIG operations
struct SynthXorInverterOpConversion
    : OpConversionPattern<synth::XorInverterOp> {
  using OpConversionPattern<synth::XorInverterOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(synth::XorInverterOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.getNumOperands() != 2)
      return failure();
    // Xor using And with invert flags: a ^ b = (a | b) & (~a | ~b)

    // (a | b) = ~(~a & ~b)
    // (~a | ~b) = ~(a & b)
    auto inputs = adaptor.getInputs();
    auto allNotInverts = op.getInverted();
    std::array<bool, 2> allInverts = {!allNotInverts[0], !allNotInverts[1]};

    auto notAAndNotB = synth::aig::AndInverterOp::create(rewriter, op.getLoc(),
                                                         inputs, allInverts);
    auto aAndB = synth::aig::AndInverterOp::create(rewriter, op.getLoc(),
                                                   inputs, allNotInverts);

    replaceOpWithNewOpAndCopyNamehint<synth::aig::AndInverterOp>(
        rewriter, op, notAAndNotB, aAndB,
        /*lhs_invert=*/true,
        /*rhs_invert=*/true);
    return success();
  }
};

/// Lower a comb::MuxOp operation to synth::MuxInverterOps.
struct CombMuxOpToSynthConversion : OpConversionPattern<MuxOp> {
  using OpConversionPattern<MuxOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(MuxOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value cond = adaptor.getCond();
    Value trueVal = adaptor.getTrueValue();
    Value falseVal = adaptor.getFalseValue();

    if (!op.getType().isInteger()) {
      auto widthType = rewriter.getIntegerType(hw::getBitWidth(op.getType()));
      trueVal =
          hw::BitcastOp::create(rewriter, op.getLoc(), widthType, trueVal);
      falseVal =
          hw::BitcastOp::create(rewriter, op.getLoc(), widthType, falseVal);
    }

    if (!trueVal.getType().isInteger(1))
      cond = comb::ReplicateOp::create(rewriter, op.getLoc(), trueVal.getType(),
                                       cond);

    Value result = synth::MuxInverterOp::create(rewriter, op.getLoc(), cond,
                                                trueVal, falseVal);

    if (result.getType() != op.getType())
      result =
          hw::BitcastOp::create(rewriter, op.getLoc(), op.getType(), result);

    replaceOpAndCopyNamehint(rewriter, op, result);
    return success();
  }
};

/// Lower a synth::MuxInverterOp operation to AIG operations.
struct SynthMuxInverterOpConversion
    : OpConversionPattern<synth::MuxInverterOp> {
  using OpConversionPattern<synth::MuxInverterOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(synth::MuxInverterOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto inputs = adaptor.getInputs();
    auto inverted = op.getInverted();

    auto lhs = synth::aig::AndInverterOp::create(
        rewriter, op.getLoc(), inputs[0], inputs[1], inverted[0], inverted[1]);

    auto rhs = synth::aig::AndInverterOp::create(
        rewriter, op.getLoc(), inputs[0], inputs[2], !inverted[0], inverted[2]);

    auto nand = synth::aig::AndInverterOp::create(rewriter, op.getLoc(), lhs,
                                                  rhs, true, true);
    replaceOpWithNewOpAndCopyNamehint<synth::aig::AndInverterOp>(rewriter, op,
                                                                 nand, true);
    return success();
  }
};

template <typename OpTy>
struct CombLowerVariadicOp : OpConversionPattern<OpTy> {
  using OpConversionPattern<OpTy>::OpConversionPattern;
  using OpAdaptor = typename OpConversionPattern<OpTy>::OpAdaptor;
  LogicalResult
  matchAndRewrite(OpTy op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto result = lowerFullyAssociativeOp(op, op.getOperands(), rewriter);
    replaceOpAndCopyNamehint(rewriter, op, result);
    return success();
  }

  static Value lowerFullyAssociativeOp(OpTy op, OperandRange operands,
                                       ConversionPatternRewriter &rewriter) {
    Value lhs, rhs;
    switch (operands.size()) {
    case 0:
      llvm_unreachable("cannot be called with empty operand range");
      break;
    case 1:
      return operands[0];
    case 2:
      lhs = operands[0];
      rhs = operands[1];
      return OpTy::create(rewriter, op.getLoc(), ValueRange{lhs, rhs}, true);
    default:
      auto firstHalf = operands.size() / 2;
      lhs =
          lowerFullyAssociativeOp(op, operands.take_front(firstHalf), rewriter);
      rhs =
          lowerFullyAssociativeOp(op, operands.drop_front(firstHalf), rewriter);
      return OpTy::create(rewriter, op.getLoc(), ValueRange{lhs, rhs}, true);
    }
  }
};

//===----------------------------------------------------------------------===//
// Parallel Prefix Tree
//===----------------------------------------------------------------------===//
// Implement the Kogge-Stone parallel prefix tree
// Described in https://en.wikipedia.org/wiki/Kogge%E2%80%93Stone_adder
// Slightly better delay than Brent-Kung, but more area.
void lowerKoggeStonePrefixTree(OpBuilder &builder, Location loc,
                               SmallVector<Value> &pPrefix,
                               SmallVector<Value> &gPrefix) {

  auto width = static_cast<int64_t>(pPrefix.size());
  assert(width == static_cast<int64_t>(gPrefix.size()));
  SmallVector<Value> pPrefixNew = pPrefix;
  SmallVector<Value> gPrefixNew = gPrefix;

  // Kogge-Stone parallel prefix computation
  for (int64_t stride = 1; stride < width; stride *= 2) {

    for (int64_t i = stride; i < width; ++i) {
      int64_t j = i - stride;

      // Group generate: g_i OR (p_i AND g_j)
      Value andPG = comb::AndOp::create(builder, loc, pPrefix[i], gPrefix[j]);
      gPrefixNew[i] = comb::OrOp::create(builder, loc, gPrefix[i], andPG);

      // Group propagate: p_i AND p_j
      pPrefixNew[i] = comb::AndOp::create(builder, loc, pPrefix[i], pPrefix[j]);
    }

    pPrefix = pPrefixNew;
    gPrefix = gPrefixNew;
  }

  LLVM_DEBUG({
    int64_t stage = 0;
    for (int64_t stride = 1; stride < width; stride *= 2) {
      llvm::dbgs()
          << "--------------------------------------- Kogge-Stone Stage "
          << stage << "\n";
      for (int64_t i = stride; i < width; ++i) {
        int64_t j = i - stride;
        // Group generate: g_i OR (p_i AND g_j)
        llvm::dbgs() << "G" << i << stage + 1 << " = G" << i << stage
                     << " OR (P" << i << stage << " AND G" << j << stage
                     << ")\n";

        // Group propagate: p_i AND p_j
        llvm::dbgs() << "P" << i << stage + 1 << " = P" << i << stage
                     << " AND P" << j << stage << "\n";
      }
      ++stage;
    }
  });
}

// Implement the Sklansky parallel prefix tree
// High fan-out, low depth, low area
void lowerSklanskeyPrefixTree(OpBuilder &builder, Location loc,
                              SmallVector<Value> &pPrefix,
                              SmallVector<Value> &gPrefix) {
  auto width = static_cast<int64_t>(pPrefix.size());
  assert(width == static_cast<int64_t>(gPrefix.size()));
  SmallVector<Value> pPrefixNew = pPrefix;
  SmallVector<Value> gPrefixNew = gPrefix;
  for (int64_t stride = 1; stride < width; stride *= 2) {
    for (int64_t i = stride; i < width; i += 2 * stride) {
      for (int64_t k = 0; k < stride && i + k < width; ++k) {
        int64_t idx = i + k;
        int64_t j = i - 1;

        // Group generate: g_idx OR (p_idx AND g_j)
        Value andPG =
            comb::AndOp::create(builder, loc, pPrefix[idx], gPrefix[j]);
        gPrefixNew[idx] = comb::OrOp::create(builder, loc, gPrefix[idx], andPG);

        // Group propagate: p_idx AND p_j
        pPrefixNew[idx] =
            comb::AndOp::create(builder, loc, pPrefix[idx], pPrefix[j]);
      }
    }

    pPrefix = pPrefixNew;
    gPrefix = gPrefixNew;
  }

  LLVM_DEBUG({
    int64_t stage = 0;
    for (int64_t stride = 1; stride < width; stride *= 2) {
      llvm::dbgs() << "--------------------------------------- Sklanskey Stage "
                   << stage << "\n";
      for (int64_t i = stride; i < width; i += 2 * stride) {
        for (int64_t k = 0; k < stride && i + k < width; ++k) {
          int64_t idx = i + k;
          int64_t j = i - 1;
          // Group generate: g_i OR (p_i AND g_j)
          llvm::dbgs() << "G" << idx << stage + 1 << " = G" << idx << stage
                       << " OR (P" << idx << stage << " AND G" << j << stage
                       << ")\n";

          // Group propagate: p_i AND p_j
          llvm::dbgs() << "P" << idx << stage + 1 << " = P" << idx << stage
                       << " AND P" << j << stage << "\n";
        }
      }
      ++stage;
    }
  });
}

// Implement the Brent-Kung parallel prefix tree
// Described in https://en.wikipedia.org/wiki/Brent%E2%80%93Kung_adder
// Slightly worse delay than Kogge-Stone, but less area.
void lowerBrentKungPrefixTree(OpBuilder &builder, Location loc,
                              SmallVector<Value> &pPrefix,
                              SmallVector<Value> &gPrefix) {
  auto width = static_cast<int64_t>(pPrefix.size());
  assert(width == static_cast<int64_t>(gPrefix.size()));
  SmallVector<Value> pPrefixNew = pPrefix;
  SmallVector<Value> gPrefixNew = gPrefix;
  // Brent-Kung parallel prefix computation
  // Forward phase
  int64_t stride;
  for (stride = 1; stride < width; stride *= 2) {
    for (int64_t i = stride * 2 - 1; i < width; i += stride * 2) {
      int64_t j = i - stride;

      // Group generate: g_i OR (p_i AND g_j)
      Value andPG = comb::AndOp::create(builder, loc, pPrefix[i], gPrefix[j]);
      gPrefixNew[i] = comb::OrOp::create(builder, loc, gPrefix[i], andPG);

      // Group propagate: p_i AND p_j
      pPrefixNew[i] = comb::AndOp::create(builder, loc, pPrefix[i], pPrefix[j]);
    }
    pPrefix = pPrefixNew;
    gPrefix = gPrefixNew;
  }

  // Backward phase
  for (; stride > 0; stride /= 2) {
    for (int64_t i = stride * 3 - 1; i < width; i += stride * 2) {
      int64_t j = i - stride;

      // Group generate: g_i OR (p_i AND g_j)
      Value andPG = comb::AndOp::create(builder, loc, pPrefix[i], gPrefix[j]);
      gPrefixNew[i] = comb::OrOp::create(builder, loc, gPrefix[i], andPG);

      // Group propagate: p_i AND p_j
      pPrefixNew[i] = comb::AndOp::create(builder, loc, pPrefix[i], pPrefix[j]);
    }
    pPrefix = pPrefixNew;
    gPrefix = gPrefixNew;
  }

  LLVM_DEBUG({
    int64_t stage = 0;
    for (stride = 1; stride < width; stride *= 2) {
      llvm::dbgs() << "--------------------------------------- Brent-Kung FW "
                   << stage << " : Stride " << stride << "\n";
      for (int64_t i = stride * 2 - 1; i < width; i += stride * 2) {
        int64_t j = i - stride;

        // Group generate: g_i OR (p_i AND g_j)
        llvm::dbgs() << "G" << i << stage + 1 << " = G" << i << stage
                     << " OR (P" << i << stage << " AND G" << j << stage
                     << ")\n";

        // Group propagate: p_i AND p_j
        llvm::dbgs() << "P" << i << stage + 1 << " = P" << i << stage
                     << " AND P" << j << stage << "\n";
      }
      ++stage;
    }

    for (; stride > 0; stride /= 2) {
      if (stride * 3 - 1 < width)
        llvm::dbgs() << "--------------------------------------- Brent-Kung BW "
                     << stage << " : Stride " << stride << "\n";

      for (int64_t i = stride * 3 - 1; i < width; i += stride * 2) {
        int64_t j = i - stride;

        // Group generate: g_i OR (p_i AND g_j)
        llvm::dbgs() << "G" << i << stage + 1 << " = G" << i << stage
                     << " OR (P" << i << stage << " AND G" << j << stage
                     << ")\n";

        // Group propagate: p_i AND p_j
        llvm::dbgs() << "P" << i << stage + 1 << " = P" << i << stage
                     << " AND P" << j << stage << "\n";
      }
      --stage;
    }
  });
}

// TODO: Generalize to other parallel prefix trees.
class LazyKoggeStonePrefixTree {
public:
  LazyKoggeStonePrefixTree(OpBuilder &builder, Location loc, int64_t width,
                           ArrayRef<Value> pPrefix, ArrayRef<Value> gPrefix)
      : builder(builder), loc(loc), width(width) {
    assert(width > 0 && "width must be positive");
    for (int64_t i = 0; i < width; ++i)
      prefixCache[{0, i}] = {pPrefix[i], gPrefix[i]};
  }

  // Get the final group and propagate values for bit i.
  std::pair<Value, Value> getFinal(int64_t i) {
    assert(i >= 0 && i < width && "i out of bounds");
    // Final level is ceil(log2(width)) in Kogge-Stone.
    return getGroupAndPropagate(llvm::Log2_64_Ceil(width), i);
  }

private:
  // Recursively get the group and propagate values for bit i at level `level`.
  // Level 0 is the initial level with the input propagate and generate values.
  // Level n computes the group and propagate values for a stride of 2^(n-1).
  // Uses memoization to cache intermediate results.
  std::pair<Value, Value> getGroupAndPropagate(int64_t level, int64_t i);
  OpBuilder &builder;
  Location loc;
  int64_t width;
  DenseMap<std::pair<int64_t, int64_t>, std::pair<Value, Value>> prefixCache;
};

std::pair<Value, Value>
LazyKoggeStonePrefixTree::getGroupAndPropagate(int64_t level, int64_t i) {
  assert(i < width && "i out of bounds");
  auto key = std::make_pair(level, i);
  auto it = prefixCache.find(key);
  if (it != prefixCache.end())
    return it->second;

  assert(level > 0 && "If the level is 0, we should have hit the cache");

  int64_t previousStride = 1ULL << (level - 1);
  if (i < previousStride) {
    // No dependency, just copy from the previous level.
    auto [propagateI, generateI] = getGroupAndPropagate(level - 1, i);
    prefixCache[key] = {propagateI, generateI};
    return prefixCache[key];
  }
  // Get the dependency index.
  int64_t j = i - previousStride;
  auto [propagateI, generateI] = getGroupAndPropagate(level - 1, i);
  auto [propagateJ, generateJ] = getGroupAndPropagate(level - 1, j);
  // Group generate: g_i OR (p_i AND g_j)
  Value andPG = comb::AndOp::create(builder, loc, propagateI, generateJ);
  Value newGenerate = comb::OrOp::create(builder, loc, generateI, andPG);
  // Group propagate: p_i AND p_j
  Value newPropagate =
      comb::AndOp::create(builder, loc, propagateI, propagateJ);
  prefixCache[key] = {newPropagate, newGenerate};
  return prefixCache[key];
}

struct CombAddOpConversion : OpConversionPattern<AddOp> {
  CombAddOpConversion(MLIRContext *context, AdderArchitecture adderArchitecture)
      : OpConversionPattern<AddOp>(context),
        adderArchitecture(adderArchitecture) {}

  const AdderArchitecture adderArchitecture;

  LogicalResult
  matchAndRewrite(AddOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto inputs = adaptor.getInputs();

    // Detect add with a constant carryIn
    if (inputs.size() == 3) {
      auto constOp =
          dyn_cast_or_null<hw::ConstantOp>(op.getOperand(2).getDefiningOp());
      if (!constOp || !constOp.getValue().isOne())
        return failure();

      // Make a single bit constant 1
      auto constOne =
          hw::ConstantOp::create(rewriter, op.getLoc(), APInt(1, 1));

      // Every adder (parallel prefix or ripple-carry) can consume a single-bit
      // carry-in without additional logic.
      return lowerAdder(op, inputs.take_front(2), constOne, rewriter);
    }

    // Lower only when there are two inputs.
    // Variadic operands must be lowered in a different pattern.
    if (inputs.size() != 2)
      return failure();

    auto width = op.getType().getIntOrFloatBitWidth();
    // Skip a zero width value.
    if (width == 0) {
      replaceOpWithNewOpAndCopyNamehint<hw::ConstantOp>(rewriter, op,
                                                        op.getType(), 0);
      return success();
    }

    return lowerAdder(op, inputs, Value(), rewriter);
  }

  // Implement a basic ripple-carry adder for small bitwidths.
  LogicalResult
  lowerRippleCarryAdder(comb::AddOp op, ValueRange inputs, Value carryIn,
                        ConversionPatternRewriter &rewriter) const {
    auto width = op.getType().getIntOrFloatBitWidth();
    // Implement a naive Ripple-carry full adder.
    Value carry = carryIn;

    auto aBits = extractBits(rewriter, inputs[0]);
    auto bBits = extractBits(rewriter, inputs[1]);
    SmallVector<Value> results;
    results.resize(width);
    for (int64_t i = 0; i < width; ++i) {
      SmallVector<Value> xorOperands = {aBits[i], bBits[i]};
      if (carry)
        xorOperands.push_back(carry);

      // sum[i] = xor(carry[i-1], a[i], b[i])
      // NOTE: The result is stored in reverse order.
      results[width - i - 1] =
          comb::XorOp::create(rewriter, op.getLoc(), xorOperands, true);

      // If this is the last bit, we are done.
      if (i == width - 1)
        break;

      // carry[i] = (carry[i-1] & (a[i] ^ b[i])) | (a[i] & b[i])
      if (!carry) {
        // This is the first bit, so the carry is the next carry.
        carry = comb::AndOp::create(rewriter, op.getLoc(),
                                    ValueRange{aBits[i], bBits[i]}, true);
        continue;
      }

      carry = createMajorityFunction(rewriter, op.getLoc(), aBits[i], bBits[i],
                                     carry);
    }
    LLVM_DEBUG(llvm::dbgs() << "Lower comb.add to Ripple-Carry Adder of width "
                            << width << "\n");

    replaceOpWithNewOpAndCopyNamehint<comb::ConcatOp>(rewriter, op, results);
    return success();
  }

  // Implement a parallel prefix adder - with Kogge-Stone or Brent-Kung trees
  // Will introduce unused signals for the carry bits but these will be removed
  // by the AIG pass.
  LogicalResult lowerAdder(comb::AddOp op, ValueRange inputs, Value carryIn,
                           ConversionPatternRewriter &rewriter) const {

    // Check that the carryIn is a 1-bit value if it is provided (not
    // necessarily a constant 1).
    assert(carryIn == nullptr ||
           carryIn.getType().getIntOrFloatBitWidth() == 1 &&
               "carryIn must be a 1-bit value");

    // Check if the architecture is specified by an attribute.
    auto width = op.getType().getIntOrFloatBitWidth();
    auto arch = determineAdderArch(op, width, adderArchitecture);
    if (arch == AdderArchitecture::RippleCarry)
      return lowerRippleCarryAdder(op, inputs, carryIn, rewriter);

    auto aBits = extractBits(rewriter, inputs[0]);
    auto bBits = extractBits(rewriter, inputs[1]);

    // Construct propagate (p) and generate (g) signals
    SmallVector<Value> p, g;
    p.reserve(width);
    g.reserve(width);

    // Propagate signals used by the prefix tree
    SmallVector<Value> pPrefix;
    pPrefix.reserve(width);
    APInt knownOne = comb::computeKnownBits(inputs[0]).One |
                     comb::computeKnownBits(inputs[1]).One;
    Value constOne = hw::ConstantOp::create(rewriter, op.getLoc(), APInt(1, 1));

    for (auto [i, aBit, bBit] : llvm::enumerate(aBits, bBits)) {
      // p_i = a_i XOR b_i
      p.push_back(comb::XorOp::create(rewriter, op.getLoc(), aBit, bBit));
      // g_i = a_i AND b_i
      g.push_back(comb::AndOp::create(rewriter, op.getLoc(), aBit, bBit));

      // If b_i = 1 then g_i = a_i and p_i = ~a_i
      // In prefix tree: group generate = g_i OR (p_i AND c)
      //                                = a_i OR c
      // By passing constant 1 directly we help the canonicaliser simplify this
      // We save this separately as p is used later in sum completion step
      pPrefix.push_back(knownOne[i] ? constOne : p.back());
    }

    // With carry_in, adjust g[0]: g[0] = (a[0] AND b[0]) OR (p[0] AND carry_in)
    // This bakes the carry_in into the prefix tree, avoiding a separate adder.
    if (carryIn) {
      Value pAndC =
          comb::AndOp::create(rewriter, op.getLoc(), pPrefix[0], carryIn);
      g[0] = comb::OrOp::create(rewriter, op.getLoc(), g[0], pAndC);
    }

    LLVM_DEBUG({
      llvm::dbgs() << "Lower comb.add to Parallel-Prefix of width " << width
                   << "\n--------------------------------------- Init\n";

      for (int64_t i = 0; i < width; ++i) {
        // p_i = a_i XOR b_i
        llvm::dbgs() << "P0" << i << " = A" << i << " XOR B" << i << "\n";
        if (i == 0 && carryIn)
          llvm::dbgs() << "G0" << i << " = (A" << i << " AND B" << i
                       << ") OR (P" << i << " AND CARRY_IN)\n";
        else
          // g_i = a_i AND b_i
          llvm::dbgs() << "G0" << i << " = A" << i << " AND B" << i << "\n";
      }
    });

    // Select the Parallel Prefix Architecture. The prefix tree updates g in
    // place to hold the group generates.
    switch (arch) {
    case AdderArchitecture::RippleCarry:
      llvm_unreachable("Ripple-Carry handled above");
      break;
    case AdderArchitecture::Sklanskey:
      lowerSklanskeyPrefixTree(rewriter, op.getLoc(), pPrefix, g);
      break;
    case AdderArchitecture::KoggeStone:
      lowerKoggeStonePrefixTree(rewriter, op.getLoc(), pPrefix, g);
      break;
    case AdderArchitecture::BrentKung:
      lowerBrentKungPrefixTree(rewriter, op.getLoc(), pPrefix, g);
      break;
    case AdderArchitecture::Default:
      llvm_unreachable("Default adder architecture should be resolved");
    }

    // Generate result sum bits
    // NOTE: The result is stored in reverse order.
    SmallVector<Value> results;
    results.resize(width);
    // sum[0] = p[0] XOR carry_in (carry_in = 0 when null -> just p[0])
    results[width - 1] =
        carryIn ? comb::XorOp::create(rewriter, op.getLoc(), p[0], carryIn)
                : p[0];

    // For remaining bits, sum_i = p_i XOR g_(i-1)
    // The carry into position i is the group generate from position i-1
    for (int64_t i = 1; i < width; ++i)
      results[width - 1 - i] =
          comb::XorOp::create(rewriter, op.getLoc(), p[i], g[i - 1]);

    replaceOpWithNewOpAndCopyNamehint<comb::ConcatOp>(rewriter, op, results);

    LLVM_DEBUG({
      llvm::dbgs() << "--------------------------------------- Completion\n";

      if (carryIn)
        llvm::dbgs() << "RES0 = P0 XOR CARRY_IN\n";
      else
        llvm::dbgs() << "RES0 = P0\n";
      for (int64_t i = 1; i < width; ++i)
        llvm::dbgs() << "RES" << i << " = P" << i << " XOR G" << i - 1 << "\n";
    });

    return success();
  }
};

struct CombMulOpConversion : OpConversionPattern<MulOp> {
  using OpConversionPattern<MulOp>::OpConversionPattern;
  using OpAdaptor = typename OpConversionPattern<MulOp>::OpAdaptor;
  LogicalResult
  matchAndRewrite(MulOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getInputs().size() != 2)
      return failure();

    Location loc = op.getLoc();
    Value a = adaptor.getInputs()[0];
    Value b = adaptor.getInputs()[1];
    unsigned width = op.getType().getIntOrFloatBitWidth();

    // Skip a zero width value.
    if (width == 0) {
      rewriter.replaceOpWithNewOp<hw::ConstantOp>(op, op.getType(), 0);
      return success();
    }

    // Extract individual bits from operands
    SmallVector<Value> aBits = extractBits(rewriter, a);
    SmallVector<Value> bBits = extractBits(rewriter, b);

    auto falseValue = hw::ConstantOp::create(rewriter, loc, APInt(1, 0));

    // Generate partial products
    SmallVector<SmallVector<Value>> partialProducts;
    partialProducts.reserve(width);
    for (unsigned i = 0; i < width; ++i) {
      SmallVector<Value> row(i, falseValue);
      row.reserve(width);
      // Generate partial product bits
      for (unsigned j = 0; i + j < width; ++j)
        row.push_back(
            rewriter.createOrFold<comb::AndOp>(loc, aBits[j], bBits[i]));

      partialProducts.push_back(row);
    }

    // If the width is 1, we are done.
    if (width == 1) {
      rewriter.replaceOp(op, partialProducts[0][0]);
      return success();
    }

    // Wallace tree reduction - reduce to two addends.
    datapath::CompressorTree comp(width, partialProducts, loc, rewriter);
    auto addends = comp.compressToHeight(rewriter, 2);

    // Sum the two addends using a carry-propagate adder
    auto newAdd = comb::AddOp::create(rewriter, loc, addends, true);
    replaceOpAndCopyNamehint(rewriter, op, newAdd);
    return success();
  }
};

template <typename OpTy>
struct DivModOpConversionBase : OpConversionPattern<OpTy> {
  DivModOpConversionBase(MLIRContext *context, int64_t maxEmulationUnknownBits)
      : OpConversionPattern<OpTy>(context),
        maxEmulationUnknownBits(maxEmulationUnknownBits) {
    assert(maxEmulationUnknownBits < 32 &&
           "maxEmulationUnknownBits must be less than 32");
  }
  const int64_t maxEmulationUnknownBits;
};

struct CombDivUOpConversion : DivModOpConversionBase<DivUOp> {
  using DivModOpConversionBase<DivUOp>::DivModOpConversionBase;
  LogicalResult
  matchAndRewrite(DivUOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Check if the divisor is a power of two.
    if (llvm::succeeded(comb::convertDivUByPowerOfTwo(op, rewriter)))
      return success();

    // Lower constant divisors with magic-number division; otherwise fall back
    // to emulation for small rhs values.
    if (auto rhsConst = adaptor.getRhs().getDefiningOp<hw::ConstantOp>()) {
      APInt divisor = rhsConst.getValue();
      // Division by zero is undefined, just return zero.
      if (divisor.isZero()) {
        replaceOpWithNewOpAndCopyNamehint<hw::ConstantOp>(rewriter, op,
                                                          op.getType(), 0);
        return success();
      }
      replaceOpAndCopyNamehint(rewriter, op,
                               lowerUnsignedDivByConstant(rewriter, op.getLoc(),
                                                          adaptor.getLhs(),
                                                          divisor));
      return success();
    }

    // When rhs is not power of two and the number of unknown bits are small,
    // create a mux tree that emulates all possible cases.
    if (succeeded(emulateBinaryOpForUnknownBits(
            rewriter, maxEmulationUnknownBits, op,
            [](const APInt &lhs, const APInt &rhs) {
              // Division by zero is undefined, just return zero.
              if (rhs.isZero())
                return APInt::getZero(rhs.getBitWidth());
              return lhs.udiv(rhs);
            })))
      return success();

    // Otherwise, build a restoring array divider.
    replaceOpAndCopyNamehint(rewriter, op,
                             lowerUnsignedDivRem(rewriter, op.getLoc(),
                                                 adaptor.getLhs(),
                                                 adaptor.getRhs())
                                 .first);
    return success();
  }
};

struct CombModUOpConversion : DivModOpConversionBase<ModUOp> {
  using DivModOpConversionBase<ModUOp>::DivModOpConversionBase;
  LogicalResult
  matchAndRewrite(ModUOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Check if the divisor is a power of two.
    if (llvm::succeeded(comb::convertModUByPowerOfTwo(op, rewriter)))
      return success();

    // Lower constant divisors by calculating q = lhs / rhs and returning
    // lhs - q * rhs; otherwise fall back to emulation for small rhs values.
    if (auto rhsConst = adaptor.getRhs().getDefiningOp<hw::ConstantOp>()) {
      APInt divisor = rhsConst.getValue();
      // Remainder by zero is undefined, just return zero.
      if (divisor.isZero()) {
        replaceOpWithNewOpAndCopyNamehint<hw::ConstantOp>(rewriter, op,
                                                          op.getType(), 0);
        return success();
      }
      auto loc = op.getLoc();
      Value q =
          lowerUnsignedDivByConstant(rewriter, loc, adaptor.getLhs(), divisor);
      Value product =
          rewriter.createOrFold<comb::MulOp>(loc, q, adaptor.getRhs());
      Value remainder =
          rewriter.createOrFold<comb::SubOp>(loc, adaptor.getLhs(), product);
      replaceOpAndCopyNamehint(rewriter, op, remainder);

      return success();
    }

    // When rhs is not power of two and the number of unknown bits are small,
    // create a mux tree that emulates all possible cases.
    if (succeeded(emulateBinaryOpForUnknownBits(
            rewriter, maxEmulationUnknownBits, op,
            [](const APInt &lhs, const APInt &rhs) {
              // Division by zero is undefined, just return zero.
              if (rhs.isZero())
                return APInt::getZero(rhs.getBitWidth());
              return lhs.urem(rhs);
            })))
      return success();

    // Otherwise, build a restoring array divider.
    replaceOpAndCopyNamehint(rewriter, op,
                             lowerUnsignedDivRem(rewriter, op.getLoc(),
                                                 adaptor.getLhs(),
                                                 adaptor.getRhs())
                                 .second);
    return success();
  }
};

struct CombDivSOpConversion : DivModOpConversionBase<DivSOp> {
  using DivModOpConversionBase<DivSOp>::DivModOpConversionBase;

  LogicalResult
  matchAndRewrite(DivSOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Lower constant divisors with magic-number division; otherwise fall back
    // to emulation for small rhs values.
    if (auto rhsConst = adaptor.getRhs().getDefiningOp<hw::ConstantOp>()) {
      APInt divisor = rhsConst.getValue();
      unsigned width = op.getType().getIntOrFloatBitWidth();
      // Division by zero is undefined, just return zero.
      if (divisor.isZero()) {
        replaceOpWithNewOpAndCopyNamehint<hw::ConstantOp>(rewriter, op,
                                                          op.getType(), 0);
        return success();
      }
      // divs(lhs, 1) = lhs.
      if (divisor.isOne()) {
        replaceOpAndCopyNamehint(rewriter, op, adaptor.getLhs());
        return success();
      }
      // divs(lhs, -1) = -lhs = sub(0, lhs).
      if (divisor.isAllOnes()) {
        replaceOpAndCopyNamehint(
            rewriter, op,
            rewriter.createOrFold<comb::SubOp>(
                op.getLoc(),
                hw::ConstantOp::create(rewriter, op.getLoc(),
                                       APInt::getZero(width)),
                adaptor.getLhs()));
        return success();
      }
      replaceOpAndCopyNamehint(rewriter, op,
                               lowerSignedDivByConstant(rewriter, op.getLoc(),
                                                        adaptor.getLhs(),
                                                        divisor));
      return success();
    }

    // When the number of unknown bits are small, create a mux tree that
    // emulates all possible cases.
    if (succeeded(emulateBinaryOpForUnknownBits(
            rewriter, maxEmulationUnknownBits, op,
            [](const APInt &lhs, const APInt &rhs) {
              // Division by zero is undefined, just return zero.
              if (rhs.isZero())
                return APInt::getZero(rhs.getBitWidth());
              return lhs.sdiv(rhs);
            })))
      return success();

    // Otherwise, build a restoring array divider.
    replaceOpAndCopyNamehint(rewriter, op,
                             lowerSignedDivRem(rewriter, op.getLoc(),
                                               adaptor.getLhs(),
                                               adaptor.getRhs())
                                 .first);
    return success();
  }
};

struct CombModSOpConversion : DivModOpConversionBase<ModSOp> {
  using DivModOpConversionBase<ModSOp>::DivModOpConversionBase;
  LogicalResult
  matchAndRewrite(ModSOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Lower constant divisors by calculating q = lhs / rhs and returning
    // lhs - q * rhs; otherwise fall back to emulation for small rhs values.
    if (auto rhsConst = adaptor.getRhs().getDefiningOp<hw::ConstantOp>()) {
      APInt divisor = rhsConst.getValue();
      // Remainder by 0 is undefined; remainder by +/-1 is always zero.
      if (divisor.isZero() || divisor.isOne() || divisor.isAllOnes()) {
        replaceOpWithNewOpAndCopyNamehint<hw::ConstantOp>(rewriter, op,
                                                          op.getType(), 0);
        return success();
      }
      auto loc = op.getLoc();
      Value q =
          lowerSignedDivByConstant(rewriter, loc, adaptor.getLhs(), divisor);
      Value product =
          rewriter.createOrFold<comb::MulOp>(loc, q, adaptor.getRhs());
      Value remainder =
          rewriter.createOrFold<comb::SubOp>(loc, adaptor.getLhs(), product);
      replaceOpAndCopyNamehint(rewriter, op, remainder);
      return success();
    }

    // When the number of unknown bits are small, create a mux tree that
    // emulates all possible cases.
    if (succeeded(emulateBinaryOpForUnknownBits(
            rewriter, maxEmulationUnknownBits, op,
            [](const APInt &lhs, const APInt &rhs) {
              // Division by zero is undefined, just return zero.
              if (rhs.isZero())
                return APInt::getZero(rhs.getBitWidth());
              return lhs.srem(rhs);
            })))
      return success();

    // Otherwise, build a restoring array divider.
    replaceOpAndCopyNamehint(rewriter, op,
                             lowerSignedDivRem(rewriter, op.getLoc(),
                                               adaptor.getLhs(),
                                               adaptor.getRhs())
                                 .second);
    return success();
  }
};

struct CombICmpOpConversion : OpConversionPattern<ICmpOp> {
  CombICmpOpConversion(MLIRContext *context,
                       AdderArchitecture adderArchitecture)
      : OpConversionPattern<ICmpOp>(context),
        adderArchitecture(adderArchitecture) {}

  const AdderArchitecture adderArchitecture;

  // Simple comparator for small bit widths
  static Value constructRippleCarry(Location loc, Value a, Value b,
                                    bool includeEq,
                                    ConversionPatternRewriter &rewriter) {
    // Construct following unsigned comparison expressions.
    // a <= b  ==> (~a[n] &  b[n]) | (a[n] == b[n] & a[n-1:0] <= b[n-1:0])
    // a <  b  ==> (~a[n] &  b[n]) | (a[n] == b[n] & a[n-1:0] < b[n-1:0])
    auto aBits = extractBits(rewriter, a);
    auto bBits = extractBits(rewriter, b);
    Value acc = hw::ConstantOp::create(rewriter, loc, APInt(1, includeEq));

    for (auto [aBit, bBit] : llvm::zip(aBits, bBits)) {
      auto aBitXorBBit =
          rewriter.createOrFold<comb::XorOp>(loc, aBit, bBit, true);
      auto aEqualB = rewriter.createOrFold<synth::aig::AndInverterOp>(
          loc, aBitXorBBit, true);
      auto pred = rewriter.createOrFold<synth::aig::AndInverterOp>(
          loc, aBit, bBit, true, false);

      auto aBitAndBBit = rewriter.createOrFold<comb::AndOp>(
          loc, ValueRange{aEqualB, acc}, true);
      acc = rewriter.createOrFold<comb::OrOp>(loc, pred, aBitAndBBit, true);
    }
    return acc;
  }

  // Compute prefix comparison using parallel prefix algorithm
  // Note: This generates all intermediate prefix values even though we only
  // need the final result. Optimizing this to skip intermediate computations
  // is non-trivial because each iteration depends on results from previous
  // iterations. We rely on DCE passes to remove unused operations.
  // TODO: Lazily compute only the required prefix values. Kogge-Stone is
  // already implemented in a lazy manner below, but other architectures can
  // also be optimized.
  static Value computePrefixComparison(ConversionPatternRewriter &rewriter,
                                       Location loc, SmallVector<Value> pPrefix,
                                       SmallVector<Value> gPrefix,
                                       bool includeEq, AdderArchitecture arch) {
    auto width = pPrefix.size();
    Value finalGroup, finalPropagate;
    // Apply the appropriate prefix tree algorithm
    switch (arch) {
    case AdderArchitecture::RippleCarry:
      llvm_unreachable("Ripple-Carry should be handled separately");
      break;
    case AdderArchitecture::Sklanskey: {
      lowerSklanskeyPrefixTree(rewriter, loc, pPrefix, gPrefix);
      finalGroup = gPrefix[width - 1];
      finalPropagate = pPrefix[width - 1];
      break;
    }
    case AdderArchitecture::KoggeStone:
      // Use lazy Kogge-Stone implementation to avoid computing all
      // intermediate prefix values.
      std::tie(finalPropagate, finalGroup) =
          LazyKoggeStonePrefixTree(rewriter, loc, width, pPrefix, gPrefix)
              .getFinal(width - 1);
      break;
    case AdderArchitecture::BrentKung: {
      lowerBrentKungPrefixTree(rewriter, loc, pPrefix, gPrefix);
      finalGroup = gPrefix[width - 1];
      finalPropagate = pPrefix[width - 1];
      break;
    }
    case AdderArchitecture::Default:
      llvm_unreachable("Default adder architecture should be resolved");
    }

    // Final result: `finalGroup` gives us "a < b"
    if (includeEq) {
      // a <= b iff (a < b) OR (a == b)
      // a == b iff `finalPropagate` (all bits are equal)
      return comb::OrOp::create(rewriter, loc, finalGroup, finalPropagate);
    }
    // a < b iff `finalGroup`
    return finalGroup;
  }

  // Construct an unsigned comparator using either ripple-carry or
  // parallel-prefix architecture. Comparison uses parallel prefix tree as an
  // internal component, so use `AdderArchitecture` enum to select architecture.
  Value constructUnsignedCompare(Operation *op, Location loc, Value a, Value b,
                                 bool isLess, bool includeEq,
                                 ConversionPatternRewriter &rewriter) const {
    // Ensure a <= b by swapping for simplicity.
    if (!isLess)
      std::swap(a, b);
    auto width = a.getType().getIntOrFloatBitWidth();

    // Check if the architecture is specified by an attribute.
    auto arch = determineAdderArch(op, width, adderArchitecture);
    if (arch == AdderArchitecture::RippleCarry)
      return constructRippleCarry(loc, a, b, includeEq, rewriter);

    // For larger widths, use parallel prefix tree
    auto aBits = extractBits(rewriter, a);
    auto bBits = extractBits(rewriter, b);

    // For comparison, we compute:
    // - Equal bits: eq_i = ~(a_i ^ b_i)
    // - Greater bits: gt_i = ~a_i & b_i (a_i < b_i)
    // - Propagate: p_i = eq_i (equality propagates)
    // - Generate: g_i = gt_i (greater-than generates)
    SmallVector<Value> eq, gt;
    eq.reserve(width);
    gt.reserve(width);

    auto one =
        hw::ConstantOp::create(rewriter, loc, rewriter.getIntegerType(1), 1);

    for (auto [aBit, bBit] : llvm::zip(aBits, bBits)) {
      // eq_i = ~(a_i ^ b_i) = a_i == b_i
      auto xorBit = comb::XorOp::create(rewriter, loc, aBit, bBit);
      eq.push_back(comb::XorOp::create(rewriter, loc, xorBit, one));

      // gt_i = ~a_i & b_i = a_i < b_i
      auto notA = comb::XorOp::create(rewriter, loc, aBit, one);
      gt.push_back(comb::AndOp::create(rewriter, loc, notA, bBit));
    }

    return computePrefixComparison(rewriter, loc, std::move(eq), std::move(gt),
                                   includeEq, arch);
  }

  LogicalResult
  matchAndRewrite(ICmpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto lhs = adaptor.getLhs();
    auto rhs = adaptor.getRhs();

    switch (op.getPredicate()) {
    default:
      return failure();

    case ICmpPredicate::eq:
    case ICmpPredicate::ceq: {
      // a == b  ==> ~(a[n] ^ b[n]) & ~(a[n-1] ^ b[n-1]) & ...
      auto xorOp = rewriter.createOrFold<comb::XorOp>(op.getLoc(), lhs, rhs);
      auto xorBits = extractBits(rewriter, xorOp);
      SmallVector<bool> allInverts(xorBits.size(), true);
      replaceOpWithNewOpAndCopyNamehint<synth::aig::AndInverterOp>(
          rewriter, op, xorBits, allInverts);
      return success();
    }

    case ICmpPredicate::ne:
    case ICmpPredicate::cne: {
      // a != b  ==> (a[n] ^ b[n]) | (a[n-1] ^ b[n-1]) | ...
      auto xorOp = rewriter.createOrFold<comb::XorOp>(op.getLoc(), lhs, rhs);
      replaceOpWithNewOpAndCopyNamehint<comb::OrOp>(
          rewriter, op, extractBits(rewriter, xorOp), true);
      return success();
    }

    case ICmpPredicate::uge:
    case ICmpPredicate::ugt:
    case ICmpPredicate::ule:
    case ICmpPredicate::ult: {
      bool isLess = op.getPredicate() == ICmpPredicate::ult ||
                    op.getPredicate() == ICmpPredicate::ule;
      bool includeEq = op.getPredicate() == ICmpPredicate::uge ||
                       op.getPredicate() == ICmpPredicate::ule;
      replaceOpAndCopyNamehint(rewriter, op,
                               constructUnsignedCompare(op, op.getLoc(), lhs,
                                                        rhs, isLess, includeEq,
                                                        rewriter));
      return success();
    }
    case ICmpPredicate::slt:
    case ICmpPredicate::sle:
    case ICmpPredicate::sgt:
    case ICmpPredicate::sge: {
      if (lhs.getType().getIntOrFloatBitWidth() == 0)
        return rewriter.notifyMatchFailure(
            op.getLoc(), "i0 signed comparison is unsupported");
      bool isLess = op.getPredicate() == ICmpPredicate::slt ||
                    op.getPredicate() == ICmpPredicate::sle;
      bool includeEq = op.getPredicate() == ICmpPredicate::sge ||
                       op.getPredicate() == ICmpPredicate::sle;

      // Get a sign bit
      auto signA = extractMSB(rewriter, lhs);
      auto signB = extractMSB(rewriter, rhs);
      auto aRest = extractOtherThanMSB(rewriter, lhs);
      auto bRest = extractOtherThanMSB(rewriter, rhs);

      // Compare magnitudes (all bits except sign)
      auto sameSignResult = constructUnsignedCompare(
          op, op.getLoc(), aRest, bRest, isLess, includeEq, rewriter);

      // XOR of signs: true if signs are different
      auto signsDiffer =
          comb::XorOp::create(rewriter, op.getLoc(), signA, signB);

      // Result when signs are different
      Value diffSignResult = isLess ? signA : signB;

      // Final result: choose based on whether signs differ
      replaceOpWithNewOpAndCopyNamehint<comb::MuxOp>(
          rewriter, op, signsDiffer, diffSignResult, sameSignResult);
      return success();
    }
    }
  }
};

struct CombParityOpConversion : OpConversionPattern<ParityOp> {
  using OpConversionPattern<ParityOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ParityOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Parity is the XOR of all bits.
    replaceOpWithNewOpAndCopyNamehint<comb::XorOp>(
        rewriter, op, extractBits(rewriter, adaptor.getInput()), true);
    return success();
  }
};

struct CombShlOpConversion : OpConversionPattern<comb::ShlOp> {
  using OpConversionPattern<comb::ShlOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comb::ShlOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto width = op.getType().getIntOrFloatBitWidth();
    auto lhs = adaptor.getLhs();
    auto getPadding = [&](int64_t index) {
      // Don't create zero width value.
      if (index == 0)
        return Value();
      // Padding is 0 for left shift.
      return rewriter.createOrFold<hw::ConstantOp>(
          op.getLoc(), rewriter.getIntegerType(index), 0);
    };
    auto getExtract = [&](int64_t index) {
      assert(index < width && "index out of bounds");
      // Extract the bits from LSB.
      return rewriter.createOrFold<comb::ExtractOp>(op.getLoc(), lhs, 0,
                                                    width - index);
    };
    Value result = lowerShift</*isLeftShift=*/true>(
        rewriter, op.getLoc(), lhs, adaptor.getRhs(), width, getPadding,
        getExtract, getPadding);

    replaceOpAndCopyNamehint(rewriter, op, result);
    return success();
  }
};

struct CombShrUOpConversion : OpConversionPattern<comb::ShrUOp> {
  using OpConversionPattern<comb::ShrUOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comb::ShrUOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto width = op.getType().getIntOrFloatBitWidth();
    auto lhs = adaptor.getLhs();
    auto getPadding = [&](int64_t index) {
      // Don't create zero width value.
      if (index == 0)
        return Value();
      // Padding is 0 for right shift.
      return rewriter.createOrFold<hw::ConstantOp>(
          op.getLoc(), rewriter.getIntegerType(index), 0);
    };
    auto getExtract = [&](int64_t index) {
      assert(index < width && "index out of bounds");
      // Extract the bits from MSB.
      return rewriter.createOrFold<comb::ExtractOp>(op.getLoc(), lhs, index,
                                                    width - index);
    };
    Value result = lowerShift</*isLeftShift=*/false>(
        rewriter, op.getLoc(), lhs, adaptor.getRhs(), width, getPadding,
        getExtract, getPadding);

    replaceOpAndCopyNamehint(rewriter, op, result);
    return success();
  }
};

struct CombShrSOpConversion : OpConversionPattern<comb::ShrSOp> {
  using OpConversionPattern<comb::ShrSOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comb::ShrSOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto width = op.getType().getIntOrFloatBitWidth();
    if (width == 0)
      return rewriter.notifyMatchFailure(op.getLoc(),
                                         "i0 signed shift is unsupported");
    auto lhs = adaptor.getLhs();
    if (width == 1) {
      replaceOpAndCopyNamehint(rewriter, op, lhs);
      return success();
    }
    // Get the sign bit.
    auto sign =
        rewriter.createOrFold<comb::ExtractOp>(op.getLoc(), lhs, width - 1, 1);

    // NOTE: The max shift amount is width - 1 because the sign bit is
    // already shifted out.
    auto getPadding = [&](int64_t index) {
      return rewriter.createOrFold<comb::ReplicateOp>(op.getLoc(), sign,
                                                      index + 1);
    };
    auto getExtract = [&](int64_t index) {
      return rewriter.createOrFold<comb::ExtractOp>(op.getLoc(), lhs, index,
                                                    width - index - 1);
    };
    auto getStepPadding = [&](int64_t step) {
      return rewriter.createOrFold<comb::ReplicateOp>(op.getLoc(), sign, step);
    };
    Value result = lowerShift</*isLeftShift=*/false>(
        rewriter, op.getLoc(), lhs, adaptor.getRhs(), width - 1, getPadding,
        getExtract, getStepPadding);

    replaceOpAndCopyNamehint(rewriter, op, result);
    return success();
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Convert Comb to AIG pass
//===----------------------------------------------------------------------===//

namespace {
struct ConvertCombToSynthPass
    : public impl::ConvertCombToSynthBase<ConvertCombToSynthPass> {
  void runOnOperation() override;
  using ConvertCombToSynthBase<ConvertCombToSynthPass>::ConvertCombToSynthBase;
};
} // namespace

static void populateCombToAIGConversionPatterns(
    RewritePatternSet &patterns, uint32_t maxEmulationUnknownBits,
    bool forceAIG, AdderArchitecture adderArchitecture) {
  patterns.add<
      // Bitwise Logical Ops
      CombAndOpConversion, CombParityOpConversion, CombXorOpToSynthConversion,
      CombMuxOpToSynthConversion,
      // Arithmetic Ops
      CombMulOpConversion,
      // Shift Ops
      CombShlOpConversion, CombShrUOpConversion, CombShrSOpConversion,
      // Variadic ops that must be lowered to binary operations
      CombLowerVariadicOp<AddOp>, CombLowerVariadicOp<MulOp>>(
      patterns.getContext());
  patterns.add<CombICmpOpConversion>(patterns.getContext(), adderArchitecture);

  if (forceAIG) {
    patterns.add<SynthXorInverterOpConversion, SynthMuxInverterOpConversion>(
        patterns.getContext());
  }
  patterns.add(comb::convertSubToAdd);

  patterns.add<CombOrToAIGConversion>(patterns.getContext());
  patterns.add<CombAddOpConversion>(patterns.getContext(), adderArchitecture);
  synth::populateVariadicAndInverterLoweringPatterns(patterns);

  if (forceAIG)
    synth::populateVariadicXorInverterLoweringPatterns(patterns);

  // Add div/mod patterns with a threshold given by the pass option.
  patterns.add<CombDivUOpConversion, CombModUOpConversion, CombDivSOpConversion,
               CombModSOpConversion>(patterns.getContext(),
                                     maxEmulationUnknownBits);
}

void ConvertCombToSynthPass::runOnOperation() {
  ConversionTarget target(getContext());

  // Comb is source dialect.
  target.addIllegalDialect<comb::CombDialect>();
  // Keep data movement operations like Extract, Concat and Replicate.
  target.addLegalOp<comb::ExtractOp, comb::ConcatOp, comb::ReplicateOp,
                    hw::BitcastOp, hw::ConstantOp>();

  // Treat array operations as illegal. Strictly speaking, other than array
  // get operation with non-const index are legal in AIG but array types
  // prevent a bunch of optimizations so just lower them to integer
  // operations. It's required to run HWAggregateToComb pass before this pass.
  target.addIllegalOp<hw::ArrayGetOp, hw::ArrayCreateOp, hw::ArrayConcatOp,
                      hw::AggregateConstantOp>();

  target.addLegalDialect<synth::SynthDialect>();
  if (forceAIG)
    target.addIllegalOp<synth::XorInverterOp, synth::MuxInverterOp>();

  // If additional legal ops are specified, add them to the target.
  if (!additionalLegalOps.empty())
    for (const auto &opName : additionalLegalOps)
      target.addLegalOp(OperationName(opName, &getContext()));

  RewritePatternSet patterns(&getContext());
  populateCombToAIGConversionPatterns(patterns, maxEmulationUnknownBits,
                                      forceAIG, adderArchitecture);

  if (failed(mlir::applyPartialConversion(getOperation(), target,
                                          std::move(patterns))))
    return signalPassFailure();
}
