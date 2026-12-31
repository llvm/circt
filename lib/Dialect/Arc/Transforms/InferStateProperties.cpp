//===- InferStateProperties.cpp -------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Arc/ArcOps.h"
#include "circt/Dialect/Arc/ArcPasses.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Support/LLVM.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"

#define DEBUG_TYPE "arc-infer-state-properties"

namespace circt {
namespace arc {
#define GEN_PASS_DEF_INFERSTATEPROPERTIES
#include "circt/Dialect/Arc/ArcPasses.h.inc"
} // namespace arc
} // namespace circt

using namespace circt;
using namespace arc;

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

// NOLINTNEXTLINE(misc-no-recursion)
static bool isZeroAttribute(Attribute attr) {
  if (auto intAttr = dyn_cast<IntegerAttr>(attr))
    return intAttr.getValue().isZero();
  if (auto arrayAttr = dyn_cast<ArrayAttr>(attr))
    return llvm::all_of(arrayAttr.getValue(), isZeroAttribute);
  return false;
}

// NOLINTNEXTLINE(misc-no-recursion)
static bool isConstZero(Value value) {
  if (auto constOp = value.getDefiningOp<hw::ConstantOp>())
    return constOp.getValue().isZero();

  if (auto aggConstOp = value.getDefiningOp<hw::AggregateConstantOp>())
    return isZeroAttribute(aggConstOp.getFieldsAttr());

  if (auto arrayCreateOp = value.getDefiningOp<hw::ArrayCreateOp>())
    return llvm::all_of(arrayCreateOp.getInputs(), isConstZero);

  return false;
}

static bool isConstTrue(Value value) {
  if (auto constOp = value.getDefiningOp<hw::ConstantOp>()) {
    return constOp.getValue().getBitWidth() == 1 &&
           constOp.getValue().isAllOnes();
  }
  return false;
}

//===----------------------------------------------------------------------===//
// Reset and Enable property storages
//===----------------------------------------------------------------------===//

namespace {
/// Contains all the information needed to pass a detected reset to the rewriter
/// function.
struct ResetInfo {
  ResetInfo() = default;
  ResetInfo(std::function<Value(OpBuilder &)> &&constructInput,
            BlockArgument condition, bool isZeroReset)
      : constructInput(constructInput), condition(condition),
        isZeroReset(isZeroReset) {}

  ResetInfo(Value input, BlockArgument condition, bool isZeroReset)
      : ResetInfo([=](OpBuilder &) { return input; }, condition, isZeroReset) {}

  std::function<Value(OpBuilder &)> constructInput;
  BlockArgument condition;
  bool isZeroReset;

  operator bool() { return constructInput && condition; }
};

/// Contains all the information needed to pass a detected enable to the
/// rewriter function.
struct EnableInfo {
  EnableInfo() = default;
  EnableInfo(std::function<Value(OpBuilder &)> &&constructInput,
             BlockArgument condition, BlockArgument selfArg, bool isDisable)
      : constructInput(constructInput), condition(condition), selfArg(selfArg),
        isDisable(isDisable) {}

  EnableInfo(Value input, BlockArgument condition, BlockArgument selfArg,
             bool isDisable)
      : EnableInfo([=](OpBuilder &) { return input; }, condition, selfArg,
                   isDisable) {}

  std::function<Value(OpBuilder &)> constructInput;
  BlockArgument condition;
  BlockArgument selfArg;
  bool isDisable;

  operator bool() { return constructInput && condition && selfArg; }
};
} // namespace

//===----------------------------------------------------------------------===//
// Rewriter functions
//===----------------------------------------------------------------------===//

/// Take an arc and a detected reset per output value and apply it to the arc if
/// applicable (but does not change the state ops referring to the arc).
static LogicalResult applyResetTransformation(arc::DefineOp arcOp,
                                              ArrayRef<ResetInfo> resetInfos) {
  auto outputOp = cast<arc::OutputOp>(arcOp.getBodyBlock().getTerminator());

  assert(outputOp.getOutputs().size() == resetInfos.size() &&
         "required to pass the same amount of resets as outputs of the arc");

  for (auto info : resetInfos) {
    if (!info)
      return failure();

    // We can only pull out the reset to the whole arc when all the output
    // values have the same reset applied to them.
    // TODO: split the arcs such that there is one for each reset kind, however,
    // that requires a cost-model to not blow up binary-size too much
    if (!resetInfos.empty() &&
        (info.condition != resetInfos.back().condition ||
         info.isZeroReset != resetInfos.back().isZeroReset))
      return failure();

    // TODO: arc.state operation only supports resets to zero at the moment.
    if (!info.isZeroReset)
      return failure();
  }

  if (resetInfos.empty())
    return failure();

  OpBuilder builder(outputOp);

  for (size_t i = 0, e = outputOp.getOutputs().size(); i < e; ++i) {
    auto *defOp = outputOp.getOperands()[i].getDefiningOp();
    outputOp.getOperands()[i].replaceUsesWithIf(
        resetInfos[i].constructInput(builder),
        [](OpOperand &op) { return isa<arc::OutputOp>(op.getOwner()); });

    if (defOp && defOp->getResult(0).use_empty())
      defOp->erase();
  }

  return success();
}

/// Transform the given state operation to match the changes done to the arc in
/// 'applyResetTransformation' without any additional checks.
static void setResetOperandOfStateOp(arc::StateOp stateOp,
                                     unsigned resetConditionIndex) {
  Value resetCond = stateOp.getInputs()[resetConditionIndex];
  ImplicitLocOpBuilder builder(stateOp.getLoc(), stateOp);

  if (stateOp.getEnable())
    resetCond = comb::AndOp::create(builder, stateOp.getEnable(), resetCond);

  if (stateOp.getReset())
    resetCond = comb::OrOp::create(builder, stateOp.getReset(), resetCond);

  stateOp.getResetMutable().assign(resetCond);
}

/// Take an arc and a detected enable per output value and apply it to the given
/// state if applicable (no changes required to the arc::DefineOp operation for
/// enables).
static LogicalResult
applyEnableTransformation(arc::DefineOp arcOp, arc::StateOp stateOp,
                          ArrayRef<EnableInfo> enableInfos) {
  auto outputOp = cast<arc::OutputOp>(arcOp.getBodyBlock().getTerminator());

  assert(outputOp.getOutputs().size() == enableInfos.size() &&
         "required to pass the same amount of enables as outputs of the arc");

  for (auto info : enableInfos) {
    if (!info)
      return failure();

    // Validate feedback zeros before creating operations or changing the state.
    if (info.selfArg.hasOneUse() && hw::getBitWidth(info.selfArg.getType()) < 0)
      return failure();

    // We can only pull out the enable to the whole arc when all the output
    // values have the same enable applied to them.
    // TODO: split the arcs such that there is one for each enable kind,
    // however, this requires a cost-model to not blow up binary-size too much.
    if (!enableInfos.empty() &&
        (info.condition != enableInfos.back().condition ||
         info.isDisable != enableInfos.back().isDisable))
      return failure();
  }

  if (enableInfos.empty())
    return failure();

  if (!enableInfos[0].condition.hasOneUse())
    return failure();

  ImplicitLocOpBuilder builder(stateOp.getLoc(), stateOp);
  SmallVector<Value> inputs(stateOp.getInputs());

  Value enableCond =
      stateOp.getInputs()[enableInfos[0].condition.getArgNumber()];
  Value one = hw::ConstantOp::create(builder, builder.getI1Type(), -1);
  if (enableInfos[0].isDisable) {
    inputs[enableInfos[0].condition.getArgNumber()] =
        hw::ConstantOp::create(builder, builder.getI1Type(), 0);
    enableCond = comb::XorOp::create(builder, enableCond, one);
  } else {
    inputs[enableInfos[0].condition.getArgNumber()] = one;
  }

  if (stateOp.getEnable())
    enableCond = comb::AndOp::create(builder, stateOp.getEnable(), enableCond);

  stateOp.getEnableMutable().assign(enableCond);

  for (size_t i = 0, e = outputOp.getOutputs().size(); i < e; ++i) {
    if (enableInfos[i].selfArg.hasOneUse()) {
      // The feedback value may be an aggregate, but hw.constant only supports
      // integers. Create an integer zero and bitcast it to the feedback type.
      auto type = enableInfos[i].selfArg.getType();
      Value zero = hw::ConstantOp::create(
          builder, stateOp.getLoc(),
          builder.getIntegerType(hw::getBitWidth(type)), 0);
      if (zero.getType() != type)
        zero = hw::BitcastOp::create(builder, type, zero);
      inputs[enableInfos[i].selfArg.getArgNumber()] = zero;
    }
  }

  stateOp.getInputsMutable().assign(inputs);
  return success();
}

//===----------------------------------------------------------------------===//
// Pattern detectors
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// Reset Patterns

/// A reset represented with a single mux operation.
/// out = mux(resetCondition, 0, arcArgument)
/// ==>
/// return arcArgument directly and add resetCondition to the StateOp
static ResetInfo getIfMuxBasedReset(OpOperand &output) {
  assert(isa<arc::OutputOp>(output.getOwner()) &&
         "value has to be returned by the arc");

  if (auto mux = output.get().getDefiningOp<comb::MuxOp>()) {
    if (!isConstZero(mux.getTrueValue()))
      return {};

    if (!mux.getResult().hasOneUse())
      return {};

    if (auto condArg = dyn_cast<BlockArgument>(mux.getCond()))
      return ResetInfo(mux.getFalseValue(), condArg, true);
  }

  return {};
}

/// A reset represented by an AND and XOR operation for i1 values only.
/// out = and(X); X being a list containing all of
///   {xor(resetCond, true), arcArgument}
/// ==>
/// out = and(X\xor(resetCond, true)) + add resetCond to StateOp
static ResetInfo getIfAndBasedReset(OpOperand &output) {
  assert(isa<arc::OutputOp>(output.getOwner()) &&
         "value has to be returned by the arc");

  if (auto andOp = output.get().getDefiningOp<comb::AndOp>()) {
    if (!andOp.getResult().getType().isInteger(1))
      return {};

    if (!andOp.getResult().hasOneUse())
      return {};

    for (auto &operand : andOp->getOpOperands()) {
      if (auto xorOp = operand.get().getDefiningOp<comb::XorOp>();
          xorOp && xorOp->getNumOperands() == 2 &&
          xorOp.getResult().hasOneUse()) {
        if (auto condArg = dyn_cast<BlockArgument>(xorOp.getInputs()[0])) {
          if (xorOp.getInputs().size() != 2 ||
              !isConstTrue(xorOp.getInputs()[1]))
            continue;

          const unsigned condOutputNumber = operand.getOperandNumber();
          auto inputConstructor = [=](OpBuilder &builder) -> Value {
            if (andOp->getNumOperands() > 2) {
              builder.setInsertionPoint(andOp);
              auto copy = cast<comb::AndOp>(builder.clone(*andOp));
              copy.getInputsMutable().erase(condOutputNumber);
              return copy->getResult(0);
            }

            return andOp->getOperand(!condOutputNumber);
          };

          return ResetInfo(inputConstructor, condArg, true);
        }
      }
    }
  }

  return {};
}

//===----------------------------------------------------------------------===//
// Enable Patterns

/// Just a helper function for the following two patterns.
static EnableInfo checkOperandsForEnable(arc::StateOp stateOp, Value selfArg,
                                         Value cond, unsigned outputNr,
                                         bool isDisable) {
  if (auto trueArg = dyn_cast<BlockArgument>(selfArg)) {
    if (stateOp.getInputs()[trueArg.getArgNumber()] !=
        stateOp.getResult(outputNr))
      return {};

    if (auto condArg = dyn_cast<BlockArgument>(cond))
      return EnableInfo(selfArg, condArg, trueArg, isDisable);
  }

  return {};
}

/// An enable represented by a single mux operation.
/// out = mux(enableCond, x, arcArgument) where x is the 'out' of the last cycle
/// ==>
/// out = arcArgument + set enableCond as enable operand to the StateOp
static EnableInfo getIfMuxBasedEnable(OpOperand &output, StateOp stateOp) {
  assert(isa<arc::OutputOp>(output.getOwner()) &&
         "value has to be returned by the arc");

  if (auto mux = output.get().getDefiningOp<comb::MuxOp>()) {
    if (!mux.getResult().hasOneUse())
      return {};

    return checkOperandsForEnable(stateOp, mux.getFalseValue(), mux.getCond(),
                                  output.getOperandNumber(), false);
  }

  return {};
}

/// A negated enable represented by a single mux operation.
/// out = mux(enableCond, arcArgument, x) where x is the 'out' of the last cycle
/// ==>
/// out = arcArgument + set xor(enableCond, true) as enable operand to the
/// StateOp
static EnableInfo getIfMuxBasedDisable(OpOperand &output, StateOp stateOp) {
  assert(isa<arc::OutputOp>(output.getOwner()) &&
         "value has to be returned by the arc");

  if (auto mux = output.get().getDefiningOp<comb::MuxOp>()) {
    if (!mux.getResult().hasOneUse())
      return {};

    return checkOperandsForEnable(stateOp, mux.getTrueValue(), mux.getCond(),
                                  output.getOperandNumber(), true);
  }

  return {};
}

//===----------------------------------------------------------------------===//
// Combine all the patterns
//===----------------------------------------------------------------------===//

/// Combine all the reset patterns to one.
ResetInfo computeResetInfoFromPattern(OpOperand &output) {
  auto resetInfo = getIfMuxBasedReset(output);

  if (!resetInfo)
    resetInfo = getIfAndBasedReset(output);

  return resetInfo;
}

/// Combine all the enable patterns to one.
EnableInfo computeEnableInfoFromPattern(OpOperand &output, StateOp stateOp) {
  auto enableInfo = getIfMuxBasedEnable(output, stateOp);

  if (!enableInfo)
    enableInfo = getIfMuxBasedDisable(output, stateOp);

  return enableInfo;
}

//===----------------------------------------------------------------------===//
// DetectResets pass
//===----------------------------------------------------------------------===//

namespace {
struct InferStatePropertiesPass
    : public impl::InferStatePropertiesBase<InferStatePropertiesPass> {
  using InferStatePropertiesBase::InferStatePropertiesBase;

  void runOnOperation() override;
  void runOnStateOp(arc::StateOp stateOp, arc::DefineOp arc,
                    DenseMap<arc::DefineOp, unsigned> &resetConditionMap,
                    const mlir::SymbolUserMap &symbolUsers);
};
} // namespace

void InferStatePropertiesPass::runOnOperation() {
  SymbolTableCollection symbolTable;
  mlir::SymbolUserMap symbolUsers(symbolTable, getOperation());

  DenseMap<arc::DefineOp, unsigned> resetConditionMap;
  getOperation()->walk([&](arc::StateOp stateOp) {
    auto arc =
        cast<arc::DefineOp>(cast<mlir::CallOpInterface>(stateOp.getOperation())
                                .resolveCallableInTable(&symbolTable));
    runOnStateOp(stateOp, arc, resetConditionMap, symbolUsers);
  });
}

void InferStatePropertiesPass::runOnStateOp(
    arc::StateOp stateOp, arc::DefineOp arc,
    DenseMap<arc::DefineOp, unsigned> &resetConditionMap,
    const mlir::SymbolUserMap &symbolUsers) {

  auto outputOp = cast<arc::OutputOp>(arc.getBodyBlock().getTerminator());
  static constexpr unsigned visitedNoChange = -1;

  if (detectResets) {
    // Check for reset patterns, we only have to do this once per arc::DefineOp
    // and store the result for later arc::StateOps referring to the same arc.
    bool seen = resetConditionMap.count(arc);

    // The reset is pulled out by rewriting the arc::DefineOp in place, and only
    // the arc::StateOps are updated to compensate. Any other user (e.g., an
    // arc::CallOp sharing the arc after deduplication) would silently compute a
    // different function, so leave such arcs untouched.
    if (!seen && !llvm::all_of(symbolUsers.getUsers(arc), [](Operation *user) {
          return isa<arc::StateOp>(user);
        })) {
      resetConditionMap[arc] = visitedNoChange;
      seen = true;
    }

    if (!seen) {
      SmallVector<ResetInfo> resetInfos;
      int numResets = 0;
      for (auto &output : outputOp->getOpOperands()) {
        auto resetInfo = computeResetInfoFromPattern(output);
        resetInfos.push_back(resetInfo);
        if (resetInfo)
          ++numResets;
      }

      // Rewrite the arc::DefineOp if valid
      auto result = applyResetTransformation(arc, resetInfos);
      if ((succeeded(result) && resetInfos[0]))
        resetConditionMap[arc] = resetInfos[0].condition.getArgNumber();
      else
        resetConditionMap[arc] = visitedNoChange;

      if (failed(result))
        missedResets += numResets;
    }

    // Apply resets to the state operation.
    if (resetConditionMap[arc] != visitedNoChange) {
      setResetOperandOfStateOp(stateOp, resetConditionMap[arc]);
      ++addedResets;
    }
  }

  if (detectEnables) {
    // Check for enable patterns.
    SmallVector<EnableInfo> enableInfos;
    int numEnables = 0;
    for (OpOperand &output : outputOp->getOpOperands()) {
      auto enableInfo = computeEnableInfoFromPattern(output, stateOp);
      enableInfos.push_back(enableInfo);
      if (enableInfo)
        ++numEnables;
    }

    // Apply enable patterns.
    if (!failed(applyEnableTransformation(arc, stateOp, enableInfos)))
      ++addedEnables;
    else
      missedEnables += numEnables;
  }
}
