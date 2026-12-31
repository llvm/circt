//===- CombAnalysis.cpp - Analysis Helpers for Comb+HW operations ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "llvm/Support/KnownBits.h"
#include "llvm/Support/MathExtras.h"

using namespace circt;
using namespace comb;

/// Compute known bits for `comb.shl` (`isLeftShift == true`) or `comb.shru`
/// (`isLeftShift == false`) in O(W log W) using a barrel-shifter
/// decomposition over the bit positions of `rhs`.
///
/// Unlike `llvm::KnownBits::{shl,lshr}`, CIRCT `comb` shifts produce 0 when the
/// shift amount is >= bitWidth rather than poison. Shifting with 0-fill by a
/// sum of powers of two composes associatively (`T_{a+b}(x) = T_b(T_a(x))`) and
/// distributes over `KnownBits::intersectWith`, so folding bit-by-bit across
/// `rhs` yields the exact bit-level meet over all valid shift amounts.
static KnownBits computeShiftKnownBits(const KnownBits &lhs,
                                       const KnownBits &rhs, bool isLeftShift) {
  unsigned bitWidth = lhs.getBitWidth();
  if (bitWidth == 0)
    return KnownBits(0);
  if (rhs.hasConflict() || rhs.One.uge(bitWidth))
    return KnownBits::makeConstant(APInt::getZero(bitWidth));
  if (lhs.isZero())
    return lhs;

  // Since rhs.One < bitWidth, rhs.One fits in unsigned.
  unsigned minShift = static_cast<unsigned>(rhs.One.getZExtValue());
  if (lhs.isUnknown()) {
    KnownBits res(bitWidth);
    if (isLeftShift)
      res.Zero.setLowBits(minShift);
    else
      res.Zero.setHighBits(minShift);
    return res;
  }

  auto shiftZeroInPlace = [isLeftShift](APInt &zero, unsigned shiftAmt) {
    if (isLeftShift) {
      zero <<= shiftAmt;
      zero.setLowBits(shiftAmt);
    } else {
      zero.lshrInPlace(shiftAmt);
      zero.setHighBits(shiftAmt);
    }
  };
  auto shiftOneInPlace = [isLeftShift](APInt &one, unsigned shiftAmt) {
    if (isLeftShift)
      one <<= shiftAmt;
    else
      one.lshrInPlace(shiftAmt);
  };

  if (rhs.isConstant()) {
    if (minShift == 0)
      return lhs;
    KnownBits res = lhs;
    shiftZeroInPlace(res.Zero, minShift);
    shiftOneInPlace(res.One, minShift);
    return res;
  }

  KnownBits cur = lhs;
  unsigned rhsWidth = rhs.getBitWidth();
  // Smallest k such that (1ULL << k) >= bitWidth; every bit i < numShiftBits
  // satisfies (1ULL << i) < bitWidth.
  unsigned numShiftBits = std::min(rhsWidth, llvm::Log2_32_Ceil(bitWidth));
  unsigned activeRhsBits = rhsWidth - rhs.Zero.countl_one();

  // Since rhs.One < bitWidth, all rhs.One bits at position >= numShiftBits are
  // 0. If any such bit is not known 0 (activeRhsBits > numShiftBits), rhs can
  // overshift (>= bitWidth), yielding 0 and clearing all known-one bits.
  if (activeRhsBits > numShiftBits)
    cur.One.clearAllBits();

  unsigned loopBits = std::min(numShiftBits, activeRhsBits);
  unsigned maxOneBit = rhs.One.getActiveBits();
  bool trackOnes = !cur.One.isZero();

  // Pre-allocate scratch APInts once outside the loop (inline for W <= 64).
  APInt shiftedZero(bitWidth, 0);
  APInt shiftedOne(trackOnes ? bitWidth : 1, 0);

  for (unsigned bit = 0; bit < loopBits; ++bit) {
    if (rhs.Zero[bit])
      continue;
    unsigned shiftAmt = 1u << bit;
    if (rhs.One[bit]) {
      shiftZeroInPlace(cur.Zero, shiftAmt);
      if (trackOnes) {
        shiftOneInPlace(cur.One, shiftAmt);
        if (cur.One.isZero())
          trackOnes = false;
      }
      continue;
    }

    // Bit `bit` is unknown: intersect unshifted `cur` with `cur` shifted by
    // 2^bit.
    shiftedZero = cur.Zero;
    shiftZeroInPlace(shiftedZero, shiftAmt);
    cur.Zero &= shiftedZero;

    if (trackOnes) {
      shiftedOne = cur.One;
      shiftOneInPlace(shiftedOne, shiftAmt);
      cur.One &= shiftedOne;
      if (cur.One.isZero())
        trackOnes = false;
    }

    // If all bits of `cur` are now unknown and no higher bit of `rhs` is known
    // 1, subsequent iterations cannot introduce any known zeros or ones.
    if (!trackOnes && bit + 1 >= maxOneBit && cur.Zero.isZero())
      break;
  }

  return cur;
}

/// Compute "known bits" information for a single operation defining `v`,
/// delegating recursive operand queries to `computeChild`.
KnownBits
comb::computeKnownBits(Value v,
                       llvm::function_ref<KnownBits(Value)> computeChild,
                       llvm::function_ref<bool(Value)> hasCachedKnownBits) {
  int64_t widthSigned = hw::getBitWidth(v.getType());
  assert(widthSigned >= 0 && "expected a type with known bitwidth");
  unsigned bitWidth = static_cast<unsigned>(widthSigned);
  Operation *op = v.getDefiningOp();
  if (!op)
    return KnownBits(bitWidth);

  // A constant has all bits known!
  if (auto constant = dyn_cast<hw::ConstantOp>(op))
    return KnownBits::makeConstant(constant.getValue());

  // `concat(x, y, z)` has whatever is known about the operands concat'd.
  if (auto concatOp = dyn_cast<ConcatOp>(op)) {
    KnownBits result(bitWidth);
    unsigned bitPos = 0;
    for (Value operand : llvm::reverse(concatOp.getOperands())) {
      KnownBits otherBits = computeChild(operand);
      result.insertBits(otherBits, bitPos);
      bitPos += otherBits.getBitWidth();
    }
    return result;
  }

  // `extract(x from y)` has whatever is known about the extracted bits of the
  // operand.
  if (auto extractOp = dyn_cast<ExtractOp>(op)) {
    unsigned lowBit = extractOp.getLowBit();
    unsigned width = bitWidth;
    if (width == 0)
      return KnownBits(0);
    Value input = extractOp.getInput();

    // When extracting from an uncached `comb.concat`, only query the concat
    // operands that overlap the extracted bit range.
    if (!hasCachedKnownBits || !hasCachedKnownBits(input)) {
      if (auto concatOp = input.getDefiningOp<ConcatOp>()) {
        KnownBits result(width);
        unsigned curOffset = 0;
        unsigned dstOffset = 0;
        for (Value operand : llvm::reverse(concatOp.getOperands())) {
          int64_t opWidthSigned = hw::getBitWidth(operand.getType());
          assert(opWidthSigned >= 0 && "expected a type with known bitwidth");
          unsigned opWidth = static_cast<unsigned>(opWidthSigned);
          if (opWidth == 0)
            continue;
          if (curOffset + opWidth > lowBit && curOffset < lowBit + width) {
            unsigned sliceLo = (lowBit > curOffset) ? (lowBit - curOffset) : 0;
            unsigned sliceWidth =
                std::min(opWidth - sliceLo, width - dstOffset);
            KnownBits opKnown = computeChild(operand);
            result.insertBits(opKnown.extractBits(sliceWidth, sliceLo),
                              dstOffset);
            dstOffset += sliceWidth;
            if (dstOffset == width)
              break;
          }
          curOffset += opWidth;
        }
        return result;
      }
    }

    return computeChild(input).extractBits(width, lowBit);
  }

  // `replicate(x)` repeats the known bits of its input across the result width.
  if (auto repOp = dyn_cast<ReplicateOp>(op)) {
    KnownBits inputBits = computeChild(repOp.getInput());
    unsigned elemWidth = inputBits.getBitWidth();
    KnownBits result(bitWidth);
    if (elemWidth == 0)
      return result;
    for (unsigned bitPos = 0; bitPos < bitWidth; bitPos += elemWidth)
      result.insertBits(inputBits, bitPos);
    return result;
  }

  // `and(x, y, z)` has whatever is known about the operands intersected.
  if (auto andOp = dyn_cast<AndOp>(op)) {
    if (andOp.getNumOperands() == 0)
      return KnownBits(bitWidth);
    KnownBits result = computeChild(andOp.getOperand(0));
    for (Value operand : andOp.getOperands().drop_front()) {
      if (result.isZero())
        return result;
      result &= computeChild(operand);
    }
    return result;
  }

  // `or(x, y, z)` has whatever is known about the operands unioned.
  if (auto orOp = dyn_cast<OrOp>(op)) {
    if (orOp.getNumOperands() == 0)
      return KnownBits(bitWidth);
    KnownBits result = computeChild(orOp.getOperand(0));
    for (Value operand : orOp.getOperands().drop_front()) {
      if (result.isAllOnes())
        return result;
      result |= computeChild(operand);
    }
    return result;
  }

  // `xor(x, cst)` inverts known bits and passes through unmodified ones.
  if (auto xorOp = dyn_cast<XorOp>(op)) {
    if (xorOp.getNumOperands() == 0)
      return KnownBits(bitWidth);
    KnownBits result = computeChild(xorOp.getOperand(0));
    for (Value operand : xorOp.getOperands().drop_front()) {
      // If we don't know anything, we don't need to evaluate more subexprs.
      if (result.isUnknown())
        return result;
      result ^= computeChild(operand);
    }
    return result;
  }

  // A known condition selects one input; otherwise intersect both inputs.
  if (auto muxOp = dyn_cast<MuxOp>(op)) {
    KnownBits cond = computeChild(muxOp.getCond());
    if (cond.isAllOnes())
      return computeChild(muxOp.getTrueValue());
    if (cond.isZero())
      return computeChild(muxOp.getFalseValue());
    KnownBits lhs = computeChild(muxOp.getTrueValue());
    if (lhs.isUnknown())
      return lhs;
    KnownBits rhs = computeChild(muxOp.getFalseValue());
    return lhs.intersectWith(rhs);
  }

  // `shl(x, y)` is the known bits of `x` << known bits of `y`.
  if (auto shlOp = dyn_cast<ShlOp>(op)) {
    KnownBits rhs = computeChild(shlOp.getOperand(1));
    if (rhs.One.uge(bitWidth))
      return KnownBits::makeConstant(APInt::getZero(bitWidth));
    KnownBits lhs = computeChild(shlOp.getOperand(0));
    return computeShiftKnownBits(lhs, rhs, /*isLeftShift=*/true);
  }

  // `shr(x, y)` is the known bits of `x` >> known bits of `y`.
  if (auto shrOp = dyn_cast<ShrUOp>(op)) {
    KnownBits rhs = computeChild(shrOp.getOperand(1));
    if (rhs.One.uge(bitWidth))
      return KnownBits::makeConstant(APInt::getZero(bitWidth));
    KnownBits lhs = computeChild(shrOp.getOperand(0));
    return computeShiftKnownBits(lhs, rhs, /*isLeftShift=*/false);
  }

  return KnownBits(bitWidth);
}

/// Given an integer SSA value, check to see if we know anything about the
/// result of the computation.  For example, we know that "and with a constant"
/// always returns zeros for the zero bits in a constant.
///
/// Expression trees can be very large, so we need to make sure to cap our
/// recursion, this is controlled by `maxDepth` (the number of non-constant
/// operations to look through).
KnownBits comb::computeKnownBits(Value v, unsigned maxDepth) {
  Operation *op = v.getDefiningOp();
  if (auto constant = dyn_cast_or_null<hw::ConstantOp>(op))
    return KnownBits::makeConstant(constant.getValue());
  if (!op || maxDepth == 0) {
    int64_t widthSigned = hw::getBitWidth(v.getType());
    assert(widthSigned >= 0 && "expected a type with known bitwidth");
    return KnownBits(static_cast<unsigned>(widthSigned));
  }
  return computeKnownBits(v, [&](Value operand) {
    return computeKnownBits(operand, maxDepth - 1);
  });
}
