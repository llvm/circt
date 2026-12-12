//===- CombOps.h - Declare Comb dialect operations --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the operation classes for the Comb dialect.
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_COMB_COMBOPS_H
#define CIRCT_DIALECT_COMB_COMBOPS_H

#include "circt/Dialect/Comb/CombDialect.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HW/HWTypes.h"
#include "circt/Support/LLVM.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"
#include <optional>

namespace llvm {
struct KnownBits;
}

namespace mlir {
class PatternRewriter;
}

#define GET_OP_CLASSES
#include "circt/Dialect/Comb/Comb.h.inc"

namespace circt {
namespace comb {

using llvm::KnownBits;

/// Compute "known bits" information about the specified value - the set of bits
/// that are guaranteed to always be zero, and the set of bits that are
/// guaranteed to always be one (these must be exclusive!).  A bit that exists
/// in neither set is unknown.
KnownBits computeKnownBits(Value value, unsigned maxDepth = 2);

/// Compute "known bits" information for a single operation defining `value`,
/// delegating recursive operand queries to `computeChild`. When provided,
/// `hasCachedKnownBits` indicates whether `computeChild` already has a cached
/// result for a value, allowing the analysis to query it directly rather than
/// looking through its defining operation.
KnownBits
computeKnownBits(Value value, llvm::function_ref<KnownBits(Value)> computeChild,
                 llvm::function_ref<bool(Value)> hasCachedKnownBits = {});

/// Return true when both operands are wider than the bitwidth threshold, have
/// matching extension kinds (both zero-extended, both sign-extended, or
/// neither), and should use Booth encoding.
bool shouldUseBoothEncoding(Value lhs, Value rhs, unsigned threshold = 16);

/// Create the ops to zero-extend a value to an integer of equal or larger type.
Value createZExt(OpBuilder &builder, Location loc, Value value,
                 unsigned targetWidth);

/// Create a sign extension operation from a value of integer type to an equal
/// or larger integer type.
Value createOrFoldSExt(OpBuilder &builder, Location loc, Value value,
                       Type destTy);
Value createOrFoldSExt(ImplicitLocOpBuilder &builder, Value value, Type destTy);

/// Create a ``Not'' gate on a value.
Value createOrFoldNot(OpBuilder &builder, Location loc, Value value,
                      bool twoState = false);
Value createOrFoldNot(ImplicitLocOpBuilder &builder, Value value,
                      bool twoState = false);

/// Extract bits from a value.
void extractBits(OpBuilder &builder, Value val, SmallVectorImpl<Value> &bits);

/// Construct a mux tree for given leaf nodes. `selectors` is the selector for
/// each level of the tree. Currently the selector is tested from MSB to LSB.
Value constructMuxTree(OpBuilder &builder, Location loc,
                       ArrayRef<Value> selectors, ArrayRef<Value> leafNodes,
                       Value outOfBoundsValue);

/// Extract a range of bits from an integer at a dynamic offset.
Value createDynamicExtract(OpBuilder &builder, Location loc, Value value,
                           Value offset, unsigned width);

/// Replace a range of bits in an integer at a dynamic offset, and return the
/// updated integer value. Calls `createInject` if the offset is constant.
Value createDynamicInject(OpBuilder &builder, Location loc, Value value,
                          Value offset, Value replacement,
                          bool twoState = false);

/// Replace a range of bits in an integer and return the updated integer value.
Value createInject(OpBuilder &builder, Location loc, Value value,
                   unsigned offset, Value replacement);

/// Replace a subtraction with an addition of the two's complement.
LogicalResult convertSubToAdd(comb::SubOp subOp,
                              mlir::PatternRewriter &rewriter);

/// Convert unsigned division or modulo by a power of two.
/// For division: divu(x, 2^n) -> concat(0...0, extract(x, n, width-n)).
/// For modulo: modu(x, 2^n) -> concat(0...0, extract(x, 0, n))
/// TODO: Support signed division and modulo.
LogicalResult convertDivUByPowerOfTwo(DivUOp divOp,
                                      mlir::PatternRewriter &rewriter);
LogicalResult convertModUByPowerOfTwo(ModUOp modOp,
                                      mlir::PatternRewriter &rewriter);

/// Represents a single constant-comparison case in a linear mux chain.
struct MuxChainCase {
  hw::ConstantOp constant;
  ICmpOp cond;
  Value value;
  Location loc;
  bool twoState;
};

/// Result of collecting a linear chain of muxes guarded by constant equality or
/// inequality comparisons against a single subject value.
struct MuxChainInfo {
  /// The common subject value compared against constants across the chain.
  Value indexValue;
  /// The fallback value when none of the collected cases match.
  Value defaultValue;
  /// Deduplicated cases in root-to-leaf order (outermost match wins).
  SmallVector<MuxChainCase, 4> cases;
  /// Locations of all matched muxes and their condition ops.
  SmallVector<Location> locations;
  /// Number of mux operations collected in the chain.
  size_t numMuxes = 0;
  /// Total number of constant comparisons matched before deduplication.
  size_t numRawEntries = 0;
  /// True when chaining down the false branch (`icmp eq` / `or` of `eq`);
  /// false when chaining down the true branch (`icmp ne` / `and` of `ne`).
  bool isFalseSide = true;
  /// True iff every mux, comparison, and combining op in the chain is
  /// two-state.
  bool allTwoState = true;
};

/// Collect a linear mux chain rooted at `rootMux` whose conditions compare a
/// common subject against compile-time constants (`icmp eq` / `or` when
/// `isFalseSide` is true, or `icmp ne` / `and` when `isFalseSide` is false).
/// Returns std::nullopt if `rootMux` is not the root of a valid acyclic chain.
std::optional<MuxChainInfo> collectMuxChainWithComparison(MuxOp rootMux,
                                                          bool isFalseSide);

/// Enum for mux chain folding styles.
enum MuxChainWithComparisonFoldingStyle { None, BalancedMuxTree, ArrayGet };
/// Fold a previously collected comparison mux chain into an array lookup or a
/// dense bit-extract balanced mux tree.
bool foldMuxChainWithComparison(
    PatternRewriter &rewriter, MuxOp rootMux, const MuxChainInfo &chain,
    MuxChainWithComparisonFoldingStyle foldingStyle);
/// Mux chain folding that converts chains of muxes with index
/// comparisons into array operations or balanced mux trees. `styleFn` is a
/// callback that returns the desired folding style based on the index
/// width and number of entries.
bool foldMuxChainWithComparison(
    PatternRewriter &rewriter, MuxOp rootMux, bool isFalseSide,
    llvm::function_ref<MuxChainWithComparisonFoldingStyle(size_t indexWidth,
                                                          size_t numEntries)>
        styleFn);

// Check if the operand is zext() and return the extension bits:
// zext = comb.concat(0, baseValue)
template <typename SubType>
struct ZextByMatcher {
  SubType lhs;
  ZextByMatcher(SubType lhs) : lhs(std::move(lhs)) {}
  bool match(Operation *op) {
    // Check if operand is a concat operation
    auto concatOp = dyn_cast<ConcatOp>(op);
    if (!concatOp)
      return false;

    auto operands = concatOp.getOperands();
    // ConcatOp must have at least 2 operands: (sign_bits, base_value_1,...)
    if (operands.size() < 2)
      return false;

    auto constOp = operands[0].getDefiningOp<hw::ConstantOp>();
    if (!constOp || !constOp.getValue().isZero())
      return false;

    // Match the most significant argument of the concat
    return mlir::detail::matchOperandOrValueAtIndex(op, 0, lhs);
  }
};

/// Helper function to create a zero extension matcher
template <typename SubType>
static inline ZextByMatcher<SubType> m_ZextBy(const SubType &subExpr) {
  return ZextByMatcher<SubType>(subExpr);
}

// Check if the operand has a replicated extension and return the extension
// bits:
// ext = comb.replicate(bit, width-baseWidth) or hw.constant -1
// replExt = comb.concat(ext, baseValue_1, ...)
template <typename SubType>
struct ReplExtMatcher {
  SubType lhs;
  ReplExtMatcher(SubType lhs) : lhs(std::move(lhs)) {}
  bool match(Operation *op) {
    auto concatOp = dyn_cast<ConcatOp>(op);
    if (!concatOp)
      return false;

    auto operands = concatOp.getOperands();
    if (operands.size() < 2)
      return false;

    auto replicateOp = operands[0].getDefiningOp<ReplicateOp>();
    auto constOp = operands[0].getDefiningOp<hw::ConstantOp>();
    bool isBitReplicate =
        replicateOp &&
        replicateOp.getInput().getType().getIntOrFloatBitWidth() == 1;
    bool isAllOnes = constOp && constOp.getValue().isAllOnes();
    if (!isBitReplicate && !isAllOnes)
      return false;

    // Match the most significant argument of the concat.
    return mlir::detail::matchOperandOrValueAtIndex(op, 0, lhs);
  }
};

/// Helper function to create a replicated extension matcher.
template <typename SubType>
static inline ReplExtMatcher<SubType> m_ReplExt(const SubType &subExpr) {
  return ReplExtMatcher<SubType>(subExpr);
}

// Check if the operand is sext() and return the extension bits:
// signBit = comb.extract(baseValue, width-1, 1)
// ext = comb.replicate(signBit, width-baseWidth)
// sext = comb.concat(ext, baseValue)
// Also matches the single bit case:
// sext = comb.concat(signBit, baseValue)
template <typename SubType>
struct SextByMatcher {
  SubType lhs;
  SextByMatcher(SubType lhs) : lhs(std::move(lhs)) {}
  bool match(Operation *op) {
    // Check if operand is a concat operation
    auto concatOp = dyn_cast<ConcatOp>(op);
    if (!concatOp)
      return false;

    auto operands = concatOp.getOperands();
    // ConcatOp must have at least 2 operands: (sign_bits, base_value_1,...)
    if (operands.size() < 2)
      return false;

    Value signBits = operands[0];
    Value baseValue = operands[1];
    auto baseWidth = baseValue.getType().getIntOrFloatBitWidth();

    // Check if signBits is a replicate operation
    auto replicateOp = dyn_cast_or_null<ReplicateOp>(signBits.getDefiningOp());
    Value signBit = replicateOp ? replicateOp.getInput() : signBits;

    // For the single bit case, check the bitwidth of signBit == 1
    if (signBit.getType().getIntOrFloatBitWidth() != 1)
      return false;

    // Check if signBit is the msb of baseValue
    auto extractOp = dyn_cast_or_null<ExtractOp>(signBit.getDefiningOp());
    if (!extractOp)
      return false;

    if ((extractOp.getInput() != baseValue) ||
        (extractOp.getLowBit() != baseWidth - 1))
      return false;

    // Match the most significant argument of the concat
    return mlir::detail::matchOperandOrValueAtIndex(op, 0, lhs);
  }
};

/// Helper function to create a sign extension matcher
template <typename SubType>
static inline SextByMatcher<SubType> m_SextBy(const SubType &subExpr) {
  return SextByMatcher<SubType>(subExpr);
}

} // namespace comb
} // namespace circt

#endif // CIRCT_DIALECT_COMB_COMBOPS_H
