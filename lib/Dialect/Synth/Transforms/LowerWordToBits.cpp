//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass implements bit-blasting for logic synthesis operations.
// It converts multi-bit operations (AIG, combinatorial) into equivalent
// single-bit operations, enabling more efficient synthesis and optimization.
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/Synth/SynthOps.h"
#include "circt/Dialect/Synth/Transforms/SynthPasses.h"
#include "circt/Support/LLVM.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/KnownBits.h"
#include "llvm/Support/LogicalResult.h"
#include <array>

#define DEBUG_TYPE "synth-lower-word-to-bits"

namespace circt {
namespace synth {
#define GEN_PASS_DEF_LOWERWORDTOBITS
#include "circt/Dialect/Synth/Transforms/SynthPasses.h.inc"
} // namespace synth
} // namespace circt

using namespace circt;
using namespace synth;

//===----------------------------------------------------------------------===//
// Utilities
//===----------------------------------------------------------------------===//

/// Check if an operation should be lowered to bit-level operations.
static bool shouldLowerOperation(Operation *op) {
  // Lower all Synth boolean ops through the interface instead of maintaining a
  // per-op allowlist here.
  return isa<ChoiceOp, BooleanLogicOpInterface, comb::AndOp, comb::OrOp,
             comb::XorOp, comb::MuxOp>(op);
}

namespace {

//===----------------------------------------------------------------------===//
// BitBlaster - Bit-level lowering implementation
//===----------------------------------------------------------------------===//

/// The BitBlaster class implements the core bit-blasting algorithm.
/// It manages the lowering of multi-bit operations to single-bit operations
/// while maintaining correctness and optimizing for constant propagation.
class BitBlaster {
public:
  explicit BitBlaster(Operation *topOp) : topOp(topOp) {}

  /// Run the bit-blasting algorithm on the module.
  LogicalResult run();

  //===--------------------------------------------------------------------===//
  // Statistics
  //===--------------------------------------------------------------------===//

  /// Number of bits that were lowered from multi-bit to single-bit operations
  size_t numLoweredBits = 0;

  /// Number of constant bits that were identified and optimized
  size_t numLoweredConstants = 0;

  /// Number of operations that were lowered
  size_t numLoweredOps = 0;

private:
  //===--------------------------------------------------------------------===//
  // Core Lowering Methods
  //===--------------------------------------------------------------------===//

  /// Lower a multi-bit value to individual bits.
  /// This is the main entry point for bit-blasting a value.
  ArrayRef<Value> lowerValueToBits(Value value);
  ArrayRef<Value> lowerBooleanLogicOperation(BooleanLogicOpInterface op);
  template <typename OpTy>
  ArrayRef<Value> lowerCombLogicOperations(OpTy op);
  ArrayRef<Value> lowerCombMux(comb::MuxOp op);
  ArrayRef<Value>
  lowerOp(Operation *op,
          llvm::function_ref<Value(OpBuilder &builder, ValueRange)> createOp);

  /// Extract a specific bit from a value.
  /// Handles various IR constructs that can represent bit extraction.
  Value extractBit(Value value, size_t index);

  /// Compute and cache known bits for a value.
  /// Uses operation-specific logic to determine which bits are constants.
  const llvm::KnownBits &computeKnownBits(Value value);

  /// Get or create a boolean constant (0 or 1).
  /// Constants are cached by block to avoid duplication.
  Value getBoolConstant(bool value, Block *block);

  //===--------------------------------------------------------------------===//
  // Helper Methods
  //===--------------------------------------------------------------------===//

  /// Insert lowered bits into the cache.
  ArrayRef<Value> insertBits(Value value, SmallVector<Value> bits) {
    auto it = loweredValues.insert({value, std::move(bits)});
    assert(it.second && "value already inserted");
    return it.first->second;
  }

  /// Insert computed known bits into the cache.
  const llvm::KnownBits &insertKnownBits(Value value, llvm::KnownBits bits) {
    auto it = knownBits.insert({value, std::move(bits)});
    return it.first->second;
  }

  /// Cache for lowered values (multi-bit -> vector of single-bit values)
  llvm::MapVector<Value, SmallVector<Value>> loweredValues;

  /// Lazy per-bit cache and cumulative LSB-first operand prefix widths for wide
  /// `comb.concat` operations.
  struct CachedConcatInfo {
    SmallVector<size_t> prefixWidths;
    SmallVector<Value> bits;
  };
  llvm::DenseMap<Value, CachedConcatInfo> cachedConcats;

  /// Cache for computed known bits information
  llvm::MapVector<Value, llvm::KnownBits> knownBits;

  /// Cached boolean constants by block (false at index 0, true at index 1)
  llvm::DenseMap<Block *, std::array<Value, 2>> constantsByBlock;

  /// Reference to the top-level operation being processed
  Operation *topOp;
};

} // namespace

//===----------------------------------------------------------------------===//
// BitBlaster Implementation
//===----------------------------------------------------------------------===//

const llvm::KnownBits &BitBlaster::computeKnownBits(Value value) {
  // Check cache first
  auto *it = knownBits.find(value);
  if (it != knownBits.end())
    return it->second;

  auto width = hw::getBitWidth(value.getType());
  auto *op = value.getDefiningOp();

  // For block arguments, return unknown bits
  if (!op)
    return insertKnownBits(value, llvm::KnownBits(width));

  llvm::KnownBits result(width);
  if (auto logicOp = dyn_cast<BooleanLogicOpInterface>(op)) {
    result =
        logicOp.computeKnownBits([&](unsigned i) -> const llvm::KnownBits & {
          return computeKnownBits(logicOp.getInput(i));
        });
  } else if (auto choice = dyn_cast<ChoiceOp>(op)) {
    result = computeKnownBits(choice.getInputs().front());
    for (auto input : choice.getInputs().drop_front()) {
      const llvm::KnownBits &known = computeKnownBits(input);
      result.One |= known.One;
      result.Zero |= known.Zero;
    }
  } else {
    // Delegate Comb and HW operations to `comb::computeKnownBits` using our
    // memoized `knownBits` table to avoid depth limits and redundant work.
    result = comb::computeKnownBits(
        value, [&](Value operand) { return computeKnownBits(operand); },
        [&](Value v) { return knownBits.contains(v); });
  }

  return insertKnownBits(value, std::move(result));
}

Value BitBlaster::extractBit(Value value, size_t index) {
  if (hw::getBitWidth(value.getType()) <= 1)
    return value;

  if (auto *it = loweredValues.find(value); it != loweredValues.end())
    return it->second[index];

  auto *op = value.getDefiningOp();

  // If the value is a block argument, extract the bit.
  if (!op)
    return lowerValueToBits(value)[index];

  return TypeSwitch<Operation *, Value>(op)
      .Case<comb::ConcatOp>([&](comb::ConcatOp op) {
        if (op.getNumOperands() > 16) {
          auto it = cachedConcats.find(value);
          if (it == cachedConcats.end()) {
            int64_t totalWidth = hw::getBitWidth(value.getType());
            assert(totalWidth >= 0 && "expected a type with known bitwidth");
            CachedConcatInfo info;
            info.bits.resize(static_cast<size_t>(totalWidth));
            info.prefixWidths.reserve(op.getNumOperands());
            size_t cumWidth = 0;
            for (Value operand : llvm::reverse(op.getOperands())) {
              int64_t opWidth = hw::getBitWidth(operand.getType());
              assert(opWidth >= 0 && "expected a type with known bitwidth");
              cumWidth += static_cast<size_t>(opWidth);
              info.prefixWidths.push_back(cumWidth);
            }
            it = cachedConcats.try_emplace(value, std::move(info)).first;
          }
          if (Value cached = it->second.bits[index])
            return cached;
          const SmallVector<size_t> &prefixWidths = it->second.prefixWidths;
          const size_t *upper = llvm::upper_bound(prefixWidths, index);
          assert(upper != prefixWidths.end() && "index out of bounds");
          size_t revIdx = static_cast<size_t>(upper - prefixWidths.begin());
          size_t offset = revIdx > 0 ? prefixWidths[revIdx - 1] : 0;
          Value operand = op.getOperand(op.getNumOperands() - 1 - revIdx);
          Value bit = extractBit(operand, index - offset);
          // Re-lookup `value` because recursive `extractBit` calls may grow
          // `cachedConcats` and invalidate `it`.
          cachedConcats[value].bits[index] = bit;
          return bit;
        }
        for (auto operand : llvm::reverse(op.getOperands())) {
          auto width = hw::getBitWidth(operand.getType());
          assert(width >= 0 && "operand has zero width");
          if (index < static_cast<size_t>(width))
            return extractBit(operand, index);
          index -= static_cast<size_t>(width);
        }
        llvm_unreachable("index out of bounds");
      })
      .Case<comb::ExtractOp>([&](comb::ExtractOp ext) {
        Value input = ext.getInput();
        size_t bitIdx = static_cast<size_t>(ext.getLowBit()) + index;
        while (auto innerExt = input.getDefiningOp<comb::ExtractOp>()) {
          bitIdx += static_cast<size_t>(innerExt.getLowBit());
          input = innerExt.getInput();
        }
        return extractBit(input, bitIdx);
      })
      .Case<comb::ReplicateOp>([&](comb::ReplicateOp op) {
        return extractBit(op.getInput(),
                          index % static_cast<size_t>(hw::getBitWidth(
                                      op.getOperand().getType())));
      })
      .Case<hw::ConstantOp>([&](hw::ConstantOp op) {
        auto value = op.getValue();
        return getBoolConstant(value[index], op->getBlock());
      })
      .Default([&](auto op) { return lowerValueToBits(value)[index]; });
}

ArrayRef<Value> BitBlaster::lowerValueToBits(Value value) {
  auto *it = loweredValues.find(value);
  if (it != loweredValues.end())
    return it->second;

  auto width = hw::getBitWidth(value.getType());
  if (width <= 1)
    return insertBits(value, {value});

  auto *op = value.getDefiningOp();
  if (!op) {
    SmallVector<Value> results;
    OpBuilder builder(value.getContext());
    builder.setInsertionPointAfterValue(value);
    comb::extractBits(builder, value, results);
    return insertBits(value, std::move(results));
  }

  return TypeSwitch<Operation *, ArrayRef<Value>>(op)
      .Case<ChoiceOp>([&](ChoiceOp op) {
        auto createOp = [&](OpBuilder &builder, ValueRange operands) {
          return builder.createOrFold<ChoiceOp>(
              op.getLoc(), operands[0].getType(), operands);
        };
        return lowerOp(op, createOp);
      })
      .Case<BooleanLogicOpInterface>(
          [&](auto op) { return lowerBooleanLogicOperation(op); })
      .Case<comb::AndOp, comb::OrOp, comb::XorOp>(
          [&](auto op) { return lowerCombLogicOperations(op); })
      .Case<comb::MuxOp>([&](comb::MuxOp op) { return lowerCombMux(op); })
      .Default([&](auto op) {
        OpBuilder builder(value.getContext());
        builder.setInsertionPoint(op);
        SmallVector<Value> results;
        comb::extractBits(builder, value, results);

        return insertBits(value, std::move(results));
      });
}

LogicalResult BitBlaster::run() {
  // Topologically sort operations in graph regions so that walk visits them in
  // the topological order.
  if (failed(topologicallySortGraphRegionBlocks(
          topOp, [](Value value, Operation *op) -> bool {
            // Otherthan target ops, all other ops are always ready.
            return !(shouldLowerOperation(op) ||
                     isa<comb::ExtractOp, comb::ReplicateOp, comb::ConcatOp,
                         comb::ReplicateOp>(op));
          }))) {
    // If we failed to topologically sort operations we cannot proceed.
    return mlir::emitError(topOp->getLoc(), "there is a combinational cycle");
  }

  // Lower target operations
  topOp->walk([&](Operation *op) {
    // If the block is in a graph region, topologically sort it first.
    if (shouldLowerOperation(op))
      (void)lowerValueToBits(op->getResult(0));
  });

  // Replace operations with concatenated results if needed
  for (auto &[value, results] :
       llvm::make_early_inc_range(llvm::reverse(loweredValues))) {
    if (hw::getBitWidth(value.getType()) <= 1)
      continue;

    auto *op = value.getDefiningOp();
    if (!op)
      continue;

    if (value.use_empty()) {
      op->erase();
      continue;
    }

    // If a target operation still has an use (e.g. connected to output or
    // instance), replace the value with the concatenated result.
    if (shouldLowerOperation(op)) {
      OpBuilder builder(op);
      std::reverse(results.begin(), results.end());
      auto concat = comb::ConcatOp::create(builder, value.getLoc(), results);
      value.replaceAllUsesWith(concat);
      op->erase();
    }
  }

  return success();
}

Value BitBlaster::getBoolConstant(bool value, Block *block) {
  auto &blockConstants = constantsByBlock[block];
  if (!blockConstants[value]) {
    auto builder = OpBuilder::atBlockBegin(block);
    blockConstants[value] = hw::ConstantOp::create(
        builder, builder.getUnknownLoc(), builder.getI1Type(), value);
  }
  return blockConstants[value];
}

ArrayRef<Value>
BitBlaster::lowerBooleanLogicOperation(BooleanLogicOpInterface op) {
  auto createOp = [&](OpBuilder &builder, ValueRange operands) {
    return op.cloneWithSameInversion(builder, operands);
  };
  return lowerOp(op.getOperation(), createOp);
}

template <typename OpTy>
ArrayRef<Value> BitBlaster::lowerCombLogicOperations(OpTy op) {
  auto createOp = [&](OpBuilder &builder, ValueRange operands) {
    return builder.createOrFold<OpTy>(op.getLoc(), operands,
                                      op.getTwoStateAttr());
  };
  return lowerOp(op, createOp);
}

ArrayRef<Value> BitBlaster::lowerCombMux(comb::MuxOp op) {
  auto createOp = [&](OpBuilder &builder, ValueRange operands) {
    return builder.createOrFold<comb::MuxOp>(op.getLoc(), operands[0],
                                             operands[1], operands[2],
                                             op.getTwoStateAttr());
  };
  return lowerOp(op, createOp);
}

ArrayRef<Value> BitBlaster::lowerOp(
    Operation *op,
    llvm::function_ref<Value(OpBuilder &builder, ValueRange)> createOp) {
  auto value = op->getResult(0);
  OpBuilder builder(op);
  auto width = hw::getBitWidth(value.getType());
  assert(width > 1 && "expected multi-bit operation");

  auto known = computeKnownBits(value);
  APInt knownMask = known.Zero | known.One;

  // Update statistics
  numLoweredConstants += knownMask.popcount();
  numLoweredBits += width;
  ++numLoweredOps;

  SmallVector<Value> results;
  results.reserve(width);

  for (int64_t i = 0; i < width; ++i) {
    SmallVector<Value> operands;
    operands.reserve(op->getNumOperands());
    if (knownMask[i]) {
      // Use known constant value
      results.push_back(getBoolConstant(known.One[i], op->getBlock()));
      continue;
    }

    // Extract the i-th bit from each operand
    for (auto operand : op->getOperands())
      operands.push_back(extractBit(operand, i));

    // Create the single-bit operation
    auto result = createOp(builder, operands);
    results.push_back(result);

    // Add name hint if present
    if (auto name = op->getAttrOfType<StringAttr>("sv.namehint")) {
      auto newName = StringAttr::get(
          op->getContext(), name.getValue() + "[" + std::to_string(i) + "]");
      if (auto *loweredOp = result.getDefiningOp())
        loweredOp->setAttr("sv.namehint", newName);
    }
  }

  assert(results.size() == static_cast<size_t>(width));
  return insertBits(value, std::move(results));
}

//===----------------------------------------------------------------------===//
// Pass Implementation
//===----------------------------------------------------------------------===//

namespace {
struct LowerWordToBitsPass
    : public impl::LowerWordToBitsBase<LowerWordToBitsPass> {
  void runOnOperation() override;
};
} // namespace

void LowerWordToBitsPass::runOnOperation() {
  BitBlaster driver(getOperation());
  if (failed(driver.run()))
    return signalPassFailure();

  // Update statistics
  numLoweredBits += driver.numLoweredBits;
  numLoweredConstants += driver.numLoweredConstants;
  numLoweredOps += driver.numLoweredOps;
}
