//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a DAG-based boolean matching cut rewriting algorithm for
// applications like technology/LUT mapping and combinational logic
// optimization. The algorithm uses priority cuts and NPN
// (Negation-Permutation-Negation) canonical forms to efficiently match cuts
// against rewriting patterns.
//
// References:
//  "Combinational and Sequential Mapping with Priority Cuts", Alan Mishchenko,
//  Sungmin Cho, Satrajit Chatterjee and Robert Brayton, ICCAD 2007
//  "Improvements to technology mapping for LUT-based FPGAs", Alan Mishchenko,
//  Satrajit Chatterjee and Robert Brayton, FPGA 2006
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Synth/Transforms/CutRewriter.h"

#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/Synth/SynthOpInterfaces.h"
#include "circt/Dialect/Synth/SynthOps.h"
#include "circt/Dialect/Synth/Transforms/SynthPasses.h"
#include "circt/Support/LLVM.h"
#include "circt/Support/TruthTable.h"
#include "circt/Support/UnusedOpPruner.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/Bitset.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/ADT/iterator.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <tuple>

#define DEBUG_TYPE "synth-cut-rewriter"

using namespace circt;
using namespace circt::synth;

//===----------------------------------------------------------------------===//
// LogicNetwork
//===----------------------------------------------------------------------===//

uint32_t LogicNetwork::getOrCreateIndex(Value value) {
  auto [it, inserted] = valueToIndex.try_emplace(value, gates.size());
  if (inserted) {
    indexToValue.push_back(value);
    gates.emplace_back(); // Will be filled in later
  }
  return it->second;
}

uint32_t LogicNetwork::getIndex(Value value) const {
  const auto it = valueToIndex.find(value);
  assert(it != valueToIndex.end() &&
         "Value not found in LogicNetwork - use getOrCreateIndex or check with "
         "hasIndex first");
  return it->second;
}

bool LogicNetwork::hasIndex(Value value) const {
  return valueToIndex.contains(value);
}

Value LogicNetwork::getValue(uint32_t index) const {
  // Index 0 and 1 are reserved for constants, they have no associated Value
  if (index == kConstant0 || index == kConstant1)
    return Value();

  assert(index < indexToValue.size() &&
         "Index out of bounds in LogicNetwork::getValue");
  return indexToValue[index];
}

void LogicNetwork::getValues(ArrayRef<uint32_t> indices,
                             SmallVectorImpl<Value> &values) const {
  values.clear();
  values.reserve(indices.size());
  for (uint32_t idx : indices)
    values.push_back(getValue(idx));
}

uint32_t LogicNetwork::addPrimaryInput(Value value) {
  const uint32_t index = getOrCreateIndex(value);
  gates[index] = LogicNetworkGate(nullptr, LogicNetworkGate::PrimaryInput);
  return index;
}

uint32_t LogicNetwork::addGate(Operation *op, LogicNetworkGate::Kind kind,
                               Value result, ArrayRef<Signal> operands) {
  const uint32_t index = getOrCreateIndex(result);
  gates[index] = LogicNetworkGate(op, kind, operands);
  return index;
}

LogicalResult LogicNetwork::buildFromBlock(Block *block) {
  // Pre-size vectors to reduce reallocations (rough estimate)
  const size_t estimatedSize =
      block->getArguments().size() + block->getOperations().size();
  indexToValue.reserve(estimatedSize);
  gates.reserve(estimatedSize);

  auto handleSingleInputGate = [&](Operation *op, Value result,
                                   const Signal &inputSignal) {
    if (!inputSignal.isInverted()) {
      // Non-inverted buffer: directly alias the result to the input
      valueToIndex[result] = inputSignal.getIndex();
      return;
    }
    // Inverted operation: create a NOT gate
    addGate(op, LogicNetworkGate::Identity, result, {inputSignal});
  };

  // Ensure all block arguments are indexed as primary inputs first
  for (Value arg : block->getArguments()) {
    if (!hasIndex(arg))
      addPrimaryInput(arg);
  }

  auto handleOtherResults = [&](Operation *op) {
    for (Value result : op->getResults()) {
      if (result.getType().isInteger(1) && !hasIndex(result))
        addPrimaryInput(result);
    }
  };

  auto getInvertibleSignal = [&](auto op, unsigned index) {
    return getOrCreateSignal(op.getOperand(index), op.isInverted(index));
  };

  auto handleInvertibleBinaryGate = [&](auto logicOp,
                                        LogicNetworkGate::Kind kind) {
    // The cut rewriter only has dedicated nodes for single-bit unary/binary
    // gates. Wider or variadic forms stay as opaque cut inputs for now.
    const auto inputs = logicOp.getInputs();
    if (inputs.size() == 1) {
      const Signal inputSignal = getInvertibleSignal(logicOp, 0);
      handleSingleInputGate(logicOp, logicOp.getResult(), inputSignal);
      return success();
    }
    if (inputs.size() == 2) {
      const Signal lhsSignal = getInvertibleSignal(logicOp, 0);
      const Signal rhsSignal = getInvertibleSignal(logicOp, 1);
      addGate(logicOp, kind, {lhsSignal, rhsSignal});
      return success();
    }
    // Variadic gates with >2 inputs are treated as primary
    // inputs for now.
    handleOtherResults(logicOp);
    return success();
  };

  auto handleInvertibleTernaryGate = [&](auto logicOp,
                                         LogicNetworkGate::Kind kind) {
    if (!logicOp.getType().isInteger(1)) {
      handleOtherResults(logicOp);
      return success();
    }
    const Signal aSignal = getInvertibleSignal(logicOp, 0);
    const Signal bSignal = getInvertibleSignal(logicOp, 1);
    const Signal cSignal = getInvertibleSignal(logicOp, 2);
    addGate(logicOp, kind, {aSignal, bSignal, cSignal});
    return success();
  };

  // Process operations in topological order
  for (Operation &op : block->getOperations()) {
    LogicalResult result =
        llvm::TypeSwitch<Operation *, LogicalResult>(&op)
            .Case<aig::AndInverterOp>([&](aig::AndInverterOp andOp) {
              return handleInvertibleBinaryGate(andOp, LogicNetworkGate::And2);
            })
            .Case<synth::XorInverterOp>([&](synth::XorInverterOp xorOp) {
              return handleInvertibleBinaryGate(xorOp, LogicNetworkGate::Xor2);
            })
            .Case<synth::MuxInverterOp>([&](synth::MuxInverterOp muxOp) {
              return handleInvertibleTernaryGate(muxOp, LogicNetworkGate::Mux3);
            })
            .Case<synth::DotOp>([&](synth::DotOp dotOp) {
              return handleInvertibleTernaryGate(dotOp, LogicNetworkGate::Dot3);
            })
            .Case<synth::MajorityOp>([&](synth::MajorityOp majOp) {
              return handleInvertibleTernaryGate(majOp, LogicNetworkGate::Maj3);
            })
            .Case<synth::OneHotOp>([&](synth::OneHotOp oneHotOp) {
              return handleInvertibleTernaryGate(oneHotOp,
                                                 LogicNetworkGate::OneHot3);
            })
            .Case<synth::GambleOp>([&](synth::GambleOp gambleOp) {
              return handleInvertibleTernaryGate(gambleOp,
                                                 LogicNetworkGate::Gamble3);
            })
            .Case<comb::XorOp>([&](comb::XorOp xorOp) {
              if (xorOp->getNumOperands() != 2) {
                handleOtherResults(xorOp);
                return success();
              }
              const Signal lhsSignal =
                  getOrCreateSignal(xorOp.getOperand(0), false);
              const Signal rhsSignal =
                  getOrCreateSignal(xorOp.getOperand(1), false);
              addGate(xorOp, LogicNetworkGate::Xor2, {lhsSignal, rhsSignal});
              return success();
            })
            .Case<hw::ConstantOp>([&](hw::ConstantOp constOp) {
              Value result = constOp.getResult();
              if (!result.getType().isInteger(1)) {
                handleOtherResults(constOp);
                return success();
              }
              uint32_t constIdx =
                  constOp.getValue().isZero() ? kConstant0 : kConstant1;
              valueToIndex[result] = constIdx;
              return success();
            })
            .Case<synth::ChoiceOp>([&](synth::ChoiceOp choiceOp) {
              if (!choiceOp.getType().isInteger(1)) {
                handleOtherResults(choiceOp);
                return success();
              }
              addGate(choiceOp, LogicNetworkGate::Choice, choiceOp.getResult(),
                      {});
              return success();
            })
            .Default([&](Operation *defaultOp) {
              handleOtherResults(defaultOp);
              return success();
            });

    if (failed(result))
      return result;
  }

  // Note: Iteration over DenseMap is safe here since the order doesn't affect
  // the results.
  for (auto &[value, index] : valueToIndex) {
    if (index == kConstant0 || index == kConstant1)
      continue;

    // Record structural fanout for initial area-flow estimates and
    // observations that remain visible after cut covering.
    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      if (user->getNumResults() == 1 && hasIndex(user->getResult(0))) {
        uint32_t userIndex = getIndex(user->getResult(0));
        // Buffer results alias their input. Their users are recorded directly.
        if (userIndex == index)
          continue;
        if (getGate(userIndex).isLogicGate()) {
          recordLogicUse(index);
          continue;
        }
      }
      recordExternalUse(index);
    }
  }

  return success();
}

void LogicNetwork::clear() {
  valueToIndex.clear();
  indexToValue.clear();
  gates.clear();
  // Re-add the constant nodes (index 0 = const0, index 1 = const1)
  gates.emplace_back(nullptr, LogicNetworkGate::Constant);
  gates.emplace_back(nullptr, LogicNetworkGate::Constant);
  // Placeholders for constants in indexToValue
  indexToValue.push_back(Value()); // const0
  indexToValue.push_back(Value()); // const1
}

//===----------------------------------------------------------------------===//
// Helper functions
//===----------------------------------------------------------------------===//

// Return true if the gate at the given index must remain a cut leaf.
static bool isCutLeaf(const LogicNetwork &network, uint32_t index) {
  const auto &gate = network.getGate(index);
  return gate.isCutLeaf();
}

// Return true if the new area/delay is better than the old area/delay in the
// context of the given strategy.
static bool compareDelayAndArea(OptimizationStrategy strategy, double newArea,
                                ArrayRef<DelayType> newDelay, double oldArea,
                                ArrayRef<DelayType> oldDelay) {
  if (strategy == OptimizationStrategyArea)
    return newArea < oldArea || (newArea == oldArea && newDelay < oldDelay);
  if (strategy == OptimizationStrategyTiming)
    return newDelay < oldDelay || (newDelay == oldDelay && newArea < oldArea);
  llvm_unreachable("Unknown mapping strategy");
}

static constexpr double kAreaComparisonEpsilon = 1e-9;

static bool areEquivalent(double lhs, double rhs) {
  return std::abs(lhs - rhs) < kAreaComparisonEpsilon;
}

static SmallVector<DelayType, 1> computeOutputArrivalTimes(
    unsigned numOutputs, unsigned numInputs, ArrayRef<DelayType> delays,
    ArrayRef<DelayType> inputArrivalTimes, const MatchBinding &binding) {
  assert(binding.getNumInputs() == numInputs);
  SmallVector<DelayType, 1> outputArrivalTimes;
  outputArrivalTimes.reserve(numOutputs);
  for (unsigned outputIndex = 0; outputIndex < numOutputs; ++outputIndex) {
    DelayType outputArrivalTime = 0;
    for (unsigned patternInput = 0; patternInput < numInputs; ++patternInput) {
      unsigned cutInput = binding.getCutInputForPatternInput(patternInput);
      outputArrivalTime = std::max(
          outputArrivalTime, delays[outputIndex * numInputs + patternInput] +
                                 inputArrivalTimes[cutInput]);
    }
    outputArrivalTimes.push_back(outputArrivalTime);
  }
  return outputArrivalTimes;
}

LogicalResult circt::synth::topologicallySortLogicNetwork(Operation *topOp) {
  const auto isOperationReady = [](Value value, Operation *op) -> bool {
    // Topologically sort AIG ops and dataflow ops. Other operations
    // can be scheduled.
    return !circt::synth::isLogicNetworkOp(op);
  };

  if (failed(topologicallySortGraphRegionBlocks(topOp, isOperationReady)))
    return emitError(topOp->getLoc(),
                     "failed to sort operations topologically");
  return success();
}

/// Get the truth table for operations within a block.
FailureOr<BinaryTruthTable> circt::synth::getTruthTable(ValueRange values,
                                                        Block *block) {
  llvm::SmallSetVector<Value, 4> inputArgs;
  for (Value arg : block->getArguments())
    inputArgs.insert(arg);

  if (inputArgs.empty())
    return BinaryTruthTable();

  const int64_t numInputs = inputArgs.size();
  const int64_t numOutputs = values.size();
  if (LLVM_UNLIKELY(numOutputs != 1 || numInputs >= maxTruthTableInputs)) {
    if (numOutputs == 0)
      return BinaryTruthTable(numInputs, 0);
    if (numInputs >= maxTruthTableInputs)
      return mlir::emitError(values.front().getLoc(),
                             "Truth table is too large");
    return mlir::emitError(values.front().getLoc(),
                           "Multiple outputs are not supported yet");
  }

  // Create a map to evaluate the operation
  DenseMap<Value, APInt> eval;
  for (uint32_t i = 0; i < numInputs; ++i)
    eval[inputArgs[i]] = circt::createVarMask(numInputs, i, true);

  // Simulate the operations in the block
  for (Operation &op : block->without_terminator()) {
    if (op.getNumResults() != 1 ||
        hw::getBitWidth(op.getResult(0).getType()) != 1)
      return op.emitError("Unsupported operation for truth table simulation");

    if (auto choiceOp = dyn_cast<synth::ChoiceOp>(&op)) {
      auto it = eval.find(choiceOp.getInputs().front());
      if (it == eval.end())
        return choiceOp.emitError("Input value not found in evaluation map");
      eval[choiceOp.getResult()] = it->second;
    } else if (auto logicOp = dyn_cast<BooleanLogicOpInterface>(&op)) {
      for (auto value : logicOp.getInputs())
        if (!eval.contains(value))
          return logicOp->emitError("Input value not found in evaluation map");

      eval[logicOp.getResult()] =
          logicOp.evaluateBooleanLogic([&](unsigned i) -> const APInt & {
            return eval.find(logicOp.getInput(i))->second;
          });
    } else if (auto xorOp = dyn_cast<comb::XorOp>(&op)) {
      // TODO: Define Xor as Synth op.
      auto it = eval.find(xorOp.getOperand(0));
      if (it == eval.end())
        return xorOp.emitError("Input value not found in evaluation map");
      llvm::APInt result = it->second;
      for (unsigned i = 1; i < xorOp.getNumOperands(); ++i) {
        it = eval.find(xorOp.getOperand(i));
        if (it == eval.end())
          return xorOp.emitError("Input value not found in evaluation map");
        result ^= it->second;
      }
      eval[xorOp.getResult()] = result;
    } else if (auto constantOp = dyn_cast<hw::ConstantOp>(&op)) {
      auto tableSize = 1ULL << numInputs;
      eval[constantOp.getResult()] = constantOp.getValue().isZero()
                                         ? llvm::APInt::getZero(tableSize)
                                         : llvm::APInt::getAllOnes(tableSize);
    } else {
      return op.emitError("Unsupported operation for truth table simulation");
    }
  }

  return BinaryTruthTable(numInputs, 1, eval[values[0]]);
}

//===----------------------------------------------------------------------===//
// Cut
//===----------------------------------------------------------------------===//

bool Cut::isTrivialCut() const {
  // A cut is a trivial cut if it has no root (rootIndex == 0 sentinel)
  // and only one input
  return rootIndex == 0 && inputs.size() == 1;
}

const NPNClass &Cut::getNPNClass() const { return getNPNClass(nullptr); }

const NPNClass &Cut::getNPNClass(const NPNTable *npnTable) const {
  if (npnClass)
    return *npnClass;

  const auto &truthTable = *getTruthTable();
  NPNClass canonicalForm;
  if (!npnTable || !npnTable->lookup(truthTable, canonicalForm))
    canonicalForm = NPNClass::computeNPNCanonicalForm(truthTable);

  npnClass.emplace(std::move(canonicalForm));
  return *npnClass;
}

void Cut::getPermutatedInputIndices(
    const NPNTable *npnTable, const NPNClass &patternNPN,
    SmallVectorImpl<unsigned> &permutedIndices) const {
  const auto &npnClass = getNPNClass(npnTable);
  npnClass.getInputPermutation(patternNPN, permutedIndices);
}

LogicalResult
Cut::getInputArrivalTimes(CutEnumerator &enumerator,
                          SmallVectorImpl<DelayType> &results) const {
  results.reserve(getInputSize());
  const auto &network = enumerator.getLogicNetwork();

  // Compute arrival times for each input.
  for (auto inputIndex : inputs) {
    if (isCutLeaf(network, inputIndex)) {
      // If the input is a primary input, it has no delay.
      results.push_back(0);
      continue;
    }
    auto *cutSet = enumerator.getCutSet(inputIndex);
    assert(cutSet && "Input must have a valid cut set");

    // If there is no matching pattern, it means it's not possible to use the
    // input in the cut rewriting. Return empty vector to indicate failure.
    auto *bestCut = cutSet->getSeedCut();
    if (!bestCut)
      return failure();

    const auto &matchedPattern = *bestCut->getSeedMatch();

    // Get the value for result number lookup
    mlir::Value inputValue = network.getValue(inputIndex);
    // Otherwise, the cut input is an op result. Get the arrival time
    // from the matched pattern.
    results.push_back(matchedPattern.getArrivalTime(
        cast<mlir::OpResult>(inputValue).getResultNumber()));
  }

  return success();
}

void Cut::dump(llvm::raw_ostream &os, const LogicNetwork &network) const {
  os << "// === Cut Dump ===\n";
  os << "Cut with " << getInputSize() << " inputs";
  if (rootIndex != 0) {
    auto *rootOp = network.getGate(rootIndex).getOperation();
    if (rootOp)
      os << " and root: " << *rootOp;
  }
  os << "\n";

  if (isTrivialCut()) {
    mlir::Value inputVal = network.getValue(inputs[0]);
    os << "Primary input cut: " << inputVal << "\n";
    return;
  }

  os << "Inputs (indices): \n";
  for (auto [idx, inputIndex] : llvm::enumerate(inputs)) {
    mlir::Value inputVal = network.getValue(inputIndex);
    os << "  Input " << idx << " (index " << inputIndex << "): " << inputVal
       << "\n";
  }

  if (rootIndex != 0) {
    os << "\nRoot operation: \n";
    if (auto *rootOp = network.getGate(rootIndex).getOperation())
      rootOp->print(os);
    os << "\n";
  }

  auto &npnClass = getNPNClass();
  npnClass.dump(os);

  os << "// === Cut End ===\n";
}

unsigned Cut::getInputSize() const { return inputs.size(); }

unsigned Cut::getOutputSize(const LogicNetwork &network) const {
  if (rootIndex == 0)
    return 1; // Trivial cut has 1 output
  auto *rootOp = network.getGate(rootIndex).getOperation();
  return rootOp ? rootOp->getNumResults() : 1;
}

/// Simulate a gate and return its truth table.
static inline llvm::APInt applyGateSemantics(LogicNetworkGate::Kind kind,
                                             const llvm::APInt &a) {
  switch (kind) {
  case LogicNetworkGate::Identity:
    return a;
  default:
    llvm_unreachable("Unsupported unary operation for truth table computation");
  }
}

static inline llvm::APInt applyGateSemantics(LogicNetworkGate::Kind kind,
                                             const llvm::APInt &a,
                                             const llvm::APInt &b) {
  switch (kind) {
  case LogicNetworkGate::And2:
    return a & b;
  case LogicNetworkGate::Xor2:
    return a ^ b;
  default:
    llvm_unreachable(
        "Unsupported binary operation for truth table computation");
  }
}

static inline llvm::APInt applyGateSemantics(LogicNetworkGate::Kind kind,
                                             const llvm::APInt &a,
                                             const llvm::APInt &b,
                                             const llvm::APInt &c) {
  switch (kind) {
  case LogicNetworkGate::Mux3:
    return evaluateMuxLogic(a, b, c);
  case LogicNetworkGate::Maj3:
    return evaluateMajorityLogic(a, b, c);
  case LogicNetworkGate::Dot3:
    return evaluateDotLogic(a, b, c);
  case LogicNetworkGate::OneHot3:
    return evaluateOneHotLogic(a, b, c);
  case LogicNetworkGate::Gamble3:
    return evaluateGambleLogic(a, b, c);
  default:
    llvm_unreachable(
        "Unsupported ternary operation for truth table computation");
  }
}

namespace {

// Helper class to build a merged truth table for a cut based on its operand
// cuts
struct MergedTruthTableBuilder {
  MergedTruthTableBuilder(ArrayRef<uint32_t> mergedInputs,
                          ArrayRef<const Cut *> operandCuts)
      : mergedInputs(mergedInputs), numMergedInputs(mergedInputs.size()),
        operandCuts(operandCuts) {
    assert(llvm::is_sorted(mergedInputs) && "merged inputs must be sorted");
    assert(llvm::adjacent_find(mergedInputs) == mergedInputs.end() &&
           "merged inputs must be unique");
  }

  ArrayRef<uint32_t> mergedInputs;
  unsigned numMergedInputs;
  ArrayRef<const Cut *> operandCuts;

  std::optional<unsigned> findMergedInputPosition(uint32_t operandIdx) const {
    auto *it = llvm::find(mergedInputs, operandIdx);
    if (it == mergedInputs.end())
      return std::nullopt;
    return static_cast<unsigned>(std::distance(mergedInputs.begin(), it));
  }

  const Cut *findOperandCut(uint32_t operandIdx) const {
    for (const Cut *cut : operandCuts) {
      if (!cut)
        continue;
      uint32_t cutOutput =
          cut->isTrivialCut() ? cut->inputs[0] : cut->getRootIndex();
      if (cutOutput == operandIdx)
        return cut;
    }
    return nullptr;
  }

  void getInputMapping(const Cut *cut,
                       SmallVectorImpl<unsigned> &mapping) const {
    mapping.clear();
    mapping.reserve(cut->inputs.size());
    for (uint32_t idx : cut->inputs) {
      auto *it = llvm::find(mergedInputs, idx);
      assert(it != mergedInputs.end() &&
             "cut input must exist in merged inputs");
      mapping.push_back(static_cast<unsigned>(it - mergedInputs.begin()));
    }
  }

  llvm::APInt expandCutTruthTable(const Cut *cut) const {
    const auto &cutTT = *cut->getTruthTable();
    SmallVector<unsigned, 8> inputMapping;
    getInputMapping(cut, inputMapping);
    return circt::detail::expandTruthTableToInputSpace(
        cutTT.table, inputMapping, numMergedInputs);
  }

  llvm::APInt expandOperand(uint32_t operandIdx, bool isInverted) const {
    llvm::APInt result(1, 0);
    if (operandIdx == LogicNetwork::kConstant0) {
      result = llvm::APInt::getZero(1U << numMergedInputs);
    } else if (operandIdx == LogicNetwork::kConstant1) {
      result = llvm::APInt::getAllOnes(1U << numMergedInputs);
    } else if (auto pos = findMergedInputPosition(operandIdx)) {
      // Direct cut inputs already live in the merged input space.
      result = circt::createVarMask(numMergedInputs, *pos, true);
    } else if (const Cut *cut = findOperandCut(operandIdx)) {
      // Internal operands reuse the operand cut truth table after expanding it
      // to this root cut's merged input space.
      result = expandCutTruthTable(cut);
    } else {
      llvm_unreachable("Operand not found in cuts or merged inputs");
    }

    if (isInverted)
      result.flipAllBits();
    return result;
  }

  BinaryTruthTable computeForGate(const LogicNetworkGate &rootGate) const {
    auto getEdgeTT = [&](unsigned edgeIdx) {
      const auto &edge = rootGate.edges[edgeIdx];
      return expandOperand(edge.getIndex(), edge.isInverted());
    };

    switch (rootGate.getKind()) {
    case LogicNetworkGate::And2:
    case LogicNetworkGate::Xor2:
      return BinaryTruthTable(
          numMergedInputs, 1,
          applyGateSemantics(rootGate.getKind(), getEdgeTT(0), getEdgeTT(1)));
    case LogicNetworkGate::Mux3:
    case LogicNetworkGate::Maj3:
    case LogicNetworkGate::Dot3:
    case LogicNetworkGate::OneHot3:
    case LogicNetworkGate::Gamble3:
      return BinaryTruthTable(numMergedInputs, 1,
                              applyGateSemantics(rootGate.getKind(),
                                                 getEdgeTT(0), getEdgeTT(1),
                                                 getEdgeTT(2)));
    case LogicNetworkGate::Identity:
      return BinaryTruthTable(
          numMergedInputs, 1,
          applyGateSemantics(rootGate.getKind(), getEdgeTT(0)));
    default:
      llvm_unreachable("Unsupported operation for truth table computation");
    }
  }
};

} // namespace

void Cut::computeTruthTableFromOperands(const LogicNetwork &network) {
  if (isTrivialCut()) {
    assert(truthTable && "trivial cuts should have their truth table pre-set");
    return;
  }

  assert(!operandCuts.empty() &&
         "non-trivial cuts must carry operand cuts for truth table expansion");

  const auto &rootGate = network.getGate(rootIndex);
  truthTable.emplace(
      MergedTruthTableBuilder(inputs, operandCuts).computeForGate(rootGate));
}

bool Cut::dominates(const Cut &other) const {
  return dominates(other.inputs, other.signature);
}

bool Cut::dominates(ArrayRef<uint32_t> otherInputs, uint64_t otherSig) const {

  if (getInputSize() > otherInputs.size())
    return false;

  if ((signature & otherSig) != signature)
    return false;

  return llvm::includes(otherInputs, inputs);
}

Cut Cut::getTrivialCut(uint32_t index) {
  Cut cut;
  cut.inputs.push_back(index);
  // The truth table for a trivial cut is just the identity function on its
  // single input.
  cut.setTruthTable(BinaryTruthTable(1, 1, llvm::APInt(2, 2)));
  cut.setSignature(1ULL << (index % 64)); // Set signature bit for this input
  return cut;
}

//===----------------------------------------------------------------------===//
// MatchBinding
//===----------------------------------------------------------------------===//

MatchBinding::MatchBinding(ArrayRef<unsigned> patternInputToCutInput,
                           unsigned inputNegation, unsigned outputNegation)
    : patternInputToCutInput(patternInputToCutInput.begin(),
                             patternInputToCutInput.end()),
      inputNegation(inputNegation), outputNegation(outputNegation) {
  for (unsigned cutInput : patternInputToCutInput) {
    (void)cutInput;
    assert(cutInput < patternInputToCutInput.size() &&
           "cut input index out of range");
  }
}

MatchBinding MatchBinding::getIdentity(unsigned numInputs) {
  SmallVector<unsigned, 6> identity(numInputs);
  for (auto [idx, mapped] : llvm::enumerate(identity))
    mapped = idx;
  return MatchBinding(identity, /*inputNegation=*/0, /*outputNegation=*/0);
}

static MatchBinding computeMatchBinding(const NPNClass &cutNPN,
                                        const NPNClass &patternNPN) {
  assert(cutNPN.truthTable == patternNPN.truthTable &&
         "NPN classes must share a canonical representative");
  assert(cutNPN.inputPermutation.size() == patternNPN.inputPermutation.size() &&
         "NPN classes must have the same number of inputs");

  unsigned numInputs = cutNPN.inputPermutation.size();
  SmallVector<unsigned, 6> patternInputToCutInput(numInputs);
  unsigned inputNegation = 0;
  for (unsigned canonicalInput = 0; canonicalInput < numInputs;
       ++canonicalInput) {
    unsigned patternInput = patternNPN.inputPermutation[canonicalInput];
    unsigned cutInput = cutNPN.inputPermutation[canonicalInput];
    patternInputToCutInput[patternInput] = cutInput;

    bool negateInput =
        ((cutNPN.inputNegation ^ patternNPN.inputNegation) >> canonicalInput) &
        1u;
    if (negateInput)
      inputNegation |= 1u << patternInput;
  }

  return MatchBinding(patternInputToCutInput, inputNegation,
                      cutNPN.outputNegation ^ patternNPN.outputNegation);
}

//===----------------------------------------------------------------------===//
// MatchedPattern
//===----------------------------------------------------------------------===//

ArrayRef<DelayType> MatchedPattern::getArrivalTimes() const {
  assert(pattern && "Pattern must be set to get arrival time");
  return arrivalTimes;
}

DelayType MatchedPattern::getArrivalTime(unsigned index) const {
  assert(pattern && "Pattern must be set to get arrival time");
  return arrivalTimes[index];
}

const CutRewritePattern *MatchedPattern::getPattern() const {
  assert(pattern && "Pattern must be set to get the pattern");
  return pattern;
}

double MatchedPattern::getArea() const {
  assert(pattern && "Pattern must be set to get area");
  return match.area;
}

ArrayRef<DelayType> MatchedPattern::getDelays() const {
  assert(pattern && "Pattern must be set to get delays");
  return match.getDelays();
}

//===----------------------------------------------------------------------===//
// CutSet
//===----------------------------------------------------------------------===//

unsigned CutSet::size() const { return cuts.size(); }

void CutSet::addCut(Cut *cut) {
  assert(!isFrozen && "Cannot add cuts to a frozen cut set");
  cuts.push_back(cut);
}

ArrayRef<Cut *> CutSet::getCuts() const { return cuts; }

bool circt::synth::compareCutsByAreaFlow(const Cut &lhs, const Cut &rhs) {
  const auto *lhsMatch = lhs.getSeedMatch();
  const auto *rhsMatch = rhs.getSeedMatch();
  if (!lhsMatch || !rhsMatch)
    return lhsMatch != nullptr;

  if (!areEquivalent(lhsMatch->getAreaFlow(), rhsMatch->getAreaFlow()))
    return lhsMatch->getAreaFlow() < rhsMatch->getAreaFlow();
  if (lhsMatch->getArrivalTimes() != rhsMatch->getArrivalTimes())
    return lhsMatch->getArrivalTimes() < rhsMatch->getArrivalTimes();
  if (lhs.getInputSize() != rhs.getInputSize())
    return lhs.getInputSize() < rhs.getInputSize();
  return lhsMatch->getArea() < rhsMatch->getArea();
}

bool circt::synth::compareCutsByArea(const Cut &lhs, const Cut &rhs) {
  const auto *lhsMatch = lhs.getSeedMatch();
  const auto *rhsMatch = rhs.getSeedMatch();
  if (!lhsMatch || !rhsMatch)
    return lhsMatch != nullptr;

  if (!areEquivalent(lhsMatch->getArea(), rhsMatch->getArea()))
    return lhsMatch->getArea() < rhsMatch->getArea();
  if (lhsMatch->getArrivalTimes() != rhsMatch->getArrivalTimes())
    return lhsMatch->getArrivalTimes() < rhsMatch->getArrivalTimes();
  return lhs.getInputSize() < rhs.getInputSize();
}

// Remove duplicate cuts and non-minimal cuts. A cut is non-minimal if there
// exists another cut that is a subset of it.
static void removeDuplicateAndNonMinimalCuts(SmallVectorImpl<Cut *> &cuts) {
  auto dumpInputs = [](llvm::raw_ostream &os,
                       const llvm::SmallVectorImpl<uint32_t> &inputs) {
    os << "{";
    llvm::interleaveComma(inputs, os);
    os << "}";
  };
  // Sort by size, then lexicographically by inputs. This enables cheap exact
  // duplicate elimination and tighter candidate filtering for subset checks.
  llvm::stable_sort(cuts, [](const Cut *a, const Cut *b) {
    if (a->getInputSize() != b->getInputSize())
      return a->getInputSize() < b->getInputSize();
    return std::lexicographical_compare(a->inputs.begin(), a->inputs.end(),
                                        b->inputs.begin(), b->inputs.end());
  });

  // Group kept cuts by input size so subset checks only visit smaller cuts.
  unsigned maxCutSize = cuts.empty() ? 0 : cuts.back()->getInputSize();
  llvm::SmallVector<llvm::SmallVector<Cut *, 4>, 16> keptBySize(maxCutSize + 1);

  // Compact kept cuts in-place.
  unsigned uniqueCount = 0;
  for (Cut *cut : cuts) {
    unsigned cutSize = cut->getInputSize();

    // Fast exact duplicate check: with lexicographic sort, duplicates are
    // adjacent among cuts with equal size.
    if (uniqueCount > 0) {
      Cut *lastKept = cuts[uniqueCount - 1];
      if (lastKept->getInputSize() == cutSize &&
          lastKept->inputs == cut->inputs)
        continue;
    }

    bool isDominated = false;
    for (unsigned existingSize = 1; existingSize < cutSize && !isDominated;
         ++existingSize) {
      for (const Cut *existingCut : keptBySize[existingSize]) {
        if (!existingCut->dominates(*cut))
          continue;

        LLVM_DEBUG({
          llvm::dbgs() << "Dropping non-minimal cut ";
          dumpInputs(llvm::dbgs(), cut->inputs);
          llvm::dbgs() << " due to subset ";
          dumpInputs(llvm::dbgs(), existingCut->inputs);
          llvm::dbgs() << "\n";
        });
        isDominated = true;
        break;
      }
    }

    if (isDominated)
      continue;

    cuts[uniqueCount++] = cut;
    keptBySize[cutSize].push_back(cut);
  }

  LLVM_DEBUG(llvm::dbgs() << "Original cuts: " << cuts.size()
                          << " Unique cuts: " << uniqueCount << "\n");

  // Resize the cuts vector to the number of surviving cuts.
  cuts.resize(uniqueCount);
}

void CutSet::finalize(
    const CutRewriterOptions &options,
    llvm::function_ref<SmallVector<MatchedPattern, 1>(const Cut &)> matchCut,
    const LogicNetwork &logicNetwork) {

  // Remove duplicate/non-minimal cuts first so all follow-up work only runs on
  // survivors.
  removeDuplicateAndNonMinimalCuts(cuts);

  // Compute truth tables lazily, then match cuts to collect timing/area data.
  for (Cut *cut : cuts) {
    if (!cut->getTruthTable().has_value())
      cut->computeTruthTableFromOperands(logicNetwork);

    assert(cut->getInputSize() <= options.maxCutInputSize &&
           "Cut input size exceeds maximum allowed size");

    cut->matches = matchCut(*cut);
  }

  // Sort cuts by priority to select the most promising ones.
  // Priority is determined by the optimization strategy:
  // - Trivial cuts (direct connections) have highest priority
  // - Among matched cuts, compare by area/delay based on the strategy
  // - Matched cuts are preferred over unmatched cuts
  // See "Combinational and Sequential Mapping with Priority Cuts" by Mishchenko
  // et al., ICCAD 2007 for more details.
  // TODO: Use a priority queue instead of sorting for better performance.

  // Partition the cuts into trivial and non-trivial cuts.
  auto *trivialCutsEnd =
      std::stable_partition(cuts.begin(), cuts.end(),
                            [](const Cut *cut) { return cut->isTrivialCut(); });

  auto isBetterSeed = [seedStrategy = options.strategy](const Cut *a,
                                                        const Cut *b) {
    assert(!a->isTrivialCut() && !b->isTrivialCut() &&
           "Trivial cuts should have been excluded");
    const auto *aMatched = a->getSeedMatch();
    const auto *bMatched = b->getSeedMatch();

    if (aMatched && bMatched)
      return compareDelayAndArea(
          seedStrategy, aMatched->getAreaFlow(), aMatched->getArrivalTimes(),
          bMatched->getAreaFlow(), bMatched->getArrivalTimes());

    if (static_cast<bool>(aMatched) != static_cast<bool>(bMatched))
      return static_cast<bool>(aMatched);

    return a->getInputSize() < b->getInputSize();
  };
  std::stable_sort(trivialCutsEnd, cuts.end(), isBetterSeed);

  // Keep the primary ranking while reserving a bounded top-k set for each
  // additional optimization view. The trivial cut is carried separately,
  // matching the usual priority-cut convention that the configured limit
  // counts non-trivial candidates.
  SmallVector<Cut *, 12> rankedCuts(trivialCutsEnd, cuts.end());
  unsigned nonTrivialLimit = options.maxCutSizePerRoot;
  Cut *preferred = rankedCuts.empty() ? nullptr : rankedCuts.front();
  seedCut = nonTrivialLimit && preferred && preferred->getSeedMatch()
                ? preferred
                : nullptr;

  auto isBetterFor = [](const Cut *lhs, const Cut *rhs,
                        const CutComparator &comparator) {
    bool lhsMatched = lhs->getSeedMatch() != nullptr;
    bool rhsMatched = rhs->getSeedMatch() != nullptr;
    if (lhsMatched != rhsMatched)
      return lhsMatched;
    return comparator(*lhs, *rhs);
  };
  if (options.cutRanking)
    llvm::stable_sort(rankedCuts, [&](const Cut *lhs, const Cut *rhs) {
      return isBetterFor(lhs, rhs, options.cutRanking);
    });

  unsigned requestedReserved = 0;
  for (const AdditionalCutRanking &ranking : options.additionalCutRankings) {
    if (requestedReserved == nonTrivialLimit)
      break;
    requestedReserved +=
        std::min(ranking.maxCuts, nonTrivialLimit - requestedReserved);
  }
  unsigned maxReserved = nonTrivialLimit == 0 ? 0 : nonTrivialLimit - 1;
  unsigned numReserved = std::min(requestedReserved, maxReserved);
  unsigned primaryLimit = nonTrivialLimit - numReserved;
  unsigned trivialCount = trivialCutsEnd - cuts.begin();

  SmallVector<Cut *, 12> retainedCuts(cuts.begin(), trivialCutsEnd);
  if (seedCut)
    retainedCuts.push_back(preferred);
  for (Cut *cut : rankedCuts) {
    if (retainedCuts.size() == trivialCount + primaryLimit)
      break;
    if (cut != seedCut)
      retainedCuts.push_back(cut);
  }

  unsigned remainingReserved = numReserved;
  for (const AdditionalCutRanking &ranking : options.additionalCutRankings) {
    SmallVector<Cut *, 12> additionallyRankedCuts(rankedCuts);
    std::stable_sort(additionallyRankedCuts.begin(),
                     additionallyRankedCuts.end(), [&](Cut *lhs, Cut *rhs) {
                       return isBetterFor(lhs, rhs, ranking.comparator);
                     });
    unsigned rankingLimit =
        std::min<unsigned>(ranking.maxCuts, additionallyRankedCuts.size());
    for (Cut *cut :
         ArrayRef<Cut *>(additionallyRankedCuts).take_front(rankingLimit)) {
      if (remainingReserved == 0)
        break;
      if (llvm::is_contained(retainedCuts, cut))
        continue;
      retainedCuts.push_back(cut);
      --remainingReserved;
    }
  }

  // A reserved view may select a cut already kept by the primary ranking.
  // Fill any remaining capacity with the next primary candidates.
  for (Cut *cut : rankedCuts) {
    if (retainedCuts.size() >= trivialCount + nonTrivialLimit)
      break;
    if (!llvm::is_contained(retainedCuts, cut))
      retainedCuts.push_back(cut);
  }
  cuts = std::move(retainedCuts);

  LLVM_DEBUG({
    llvm::dbgs()
        << "Finalized cut set with " << cuts.size() << " cuts and "
        << (seedCut
                ? "matched pattern to " +
                      seedCut->getSeedMatch()->getPattern()->getPatternName()
                : "no matched pattern")
        << "\n";
  });

  isFrozen = true; // Mark the cut set as frozen
}

//===----------------------------------------------------------------------===//
// CutRewritePattern
//===----------------------------------------------------------------------===//

bool CutRewritePattern::useTruthTableMatcher(
    SmallVectorImpl<NPNClass> &matchingNPNClasses) const {
  return false;
}

//===----------------------------------------------------------------------===//
// CutRewritePatternSet
//===----------------------------------------------------------------------===//

CutRewritePatternSet::CutRewritePatternSet(
    llvm::SmallVector<std::unique_ptr<CutRewritePattern>, 4> patterns)
    : patterns(std::move(patterns)) {
  // Initialize the NPN to pattern map
  for (auto &pattern : this->patterns) {
    SmallVector<NPNClass, 2> npnClasses;
    auto result = pattern->useTruthTableMatcher(npnClasses);
    if (result) {
      for (auto npnClass : npnClasses) {
        // Create a NPN class from the truth table
        npnToPatternMap[{npnClass.truthTable.table,
                         npnClass.truthTable.numInputs}]
            .push_back(std::make_pair(std::move(npnClass), pattern.get()));
      }
    } else {
      // If the pattern does not provide NPN classes, we use a special key
      // to indicate that it should be considered for all cuts.
      nonNPNPatterns.push_back(pattern.get());
    }
  }
}

//===----------------------------------------------------------------------===//
// CutEnumerator
//===----------------------------------------------------------------------===//

CutEnumerator::CutEnumerator(const CutRewriterOptions &options)
    : cutAllocator(stats.numCutsCreated),
      cutSetAllocator(stats.numCutSetsCreated), options(options) {}

CutSet *CutEnumerator::createNewCutSet(uint32_t index) {
  CutSet *cutSet = cutSetAllocator.create();
  auto [cutSetPtr, inserted] = cutSets.try_emplace(index, cutSet);
  assert(inserted && "Cut set already exists for this index");
  return cutSetPtr->second;
}

void CutEnumerator::clear() {
  cutSets.clear();
  processingOrder.clear();
  logicNetwork.clear();
  cutAllocator.DestroyAll();
  cutSetAllocator.DestroyAll();
}

LogicalResult CutEnumerator::visitLogicOp(uint32_t nodeIndex) {
  const auto &gate = logicNetwork.getGate(nodeIndex);
  auto *logicOp = gate.getOperation();
  assert(logicOp && logicOp->getNumResults() == 1 &&
         "Logic operation must have a single result");

  if (gate.getKind() == LogicNetworkGate::Choice) {
    auto choiceOp = cast<synth::ChoiceOp>(logicOp);
    auto *resultCutSet = createNewCutSet(nodeIndex);
    Cut *primaryInputCut = cutAllocator.create(Cut::getTrivialCut(nodeIndex));
    processingOrder.push_back(nodeIndex);
    resultCutSet->addCut(primaryInputCut);

    for (Value operand : choiceOp.getInputs()) {
      auto *operandCutSet = getCutSet(logicNetwork.getIndex(operand));
      if (!operandCutSet)
        return logicOp->emitError("Failed to get cut set for choice operand");

      // Choice nodes do not introduce new logic. They forward each non-trivial
      // operand cut as an equivalent alternative for the same root.
      for (const Cut *operandCut : operandCutSet->getCuts()) {
        if (operandCut->isTrivialCut())
          continue;

        resultCutSet->addCut(cutAllocator.create(
            nodeIndex, operandCut->inputs, operandCut->getSignature(),
            ArrayRef<const Cut *>{operandCut}, *operandCut->getTruthTable()));
      }
    }

    // Finalize cut set: remove duplicates, limit size, and match patterns
    resultCutSet->finalize(options, matchCut, logicNetwork);
    return success();
  }

  unsigned numFanins = gate.getNumFanins();

  // Validate operation constraints
  // TODO: Variadic operations and non-single-bit results can be supported
  if (numFanins > 3)
    return logicOp->emitError("Cut enumeration supports at most 3 operands, "
                              "found: ")
           << numFanins;
  if (!logicOp->getOpResult(0).getType().isInteger(1))
    return logicOp->emitError()
           << "Supported logic operations must have a single bit "
              "result type but found: "
           << logicOp->getResult(0).getType();

  // A vector to hold cut sets for each operand along with their max cut input
  // size.
  SmallVector<std::pair<const CutSet *, unsigned>, 2> operandCutSets;
  operandCutSets.reserve(numFanins);

  // Collect cut sets for each fanin (using LogicNetwork edges)
  for (unsigned i = 0; i < numFanins; ++i) {
    uint32_t faninIndex = gate.edges[i].getIndex();
    auto *operandCutSet = getCutSet(faninIndex);
    if (!operandCutSet)
      return logicOp->emitError("Failed to get cut set for fanin index ")
             << faninIndex;

    // Find the largest cut size among the operand's cuts for sorting heuristic
    // later.
    unsigned maxInputCutSize = 0;
    for (auto *cut : operandCutSet->getCuts())
      maxInputCutSize = std::max(maxInputCutSize, cut->getInputSize());
    operandCutSets.push_back(std::make_pair(operandCutSet, maxInputCutSize));
  }

  // Create the trivial cut for this node's output
  Cut *primaryInputCut = cutAllocator.create(Cut::getTrivialCut(nodeIndex));

  auto *resultCutSet = createNewCutSet(nodeIndex);
  processingOrder.push_back(nodeIndex);
  resultCutSet->addCut(primaryInputCut);

  // Sort operand cut sets by their largest cut size in descending order. This
  // heuristic improves efficiency of the k-way merge when generating cuts for
  // the current node by maximizing the chance of early pruning when the merged
  // cut exceeds the input size limit.
  llvm::stable_sort(operandCutSets,
                    [](const std::pair<const CutSet *, unsigned> &a,
                       const std::pair<const CutSet *, unsigned> &b) {
                      return a.second > b.second;
                    });

  // Cache maxCutInputSize to avoid repeated access
  unsigned maxInputSize = options.maxCutInputSize;

  // This lambda generates nested loops at runtime to iterate over all
  // combinations of cuts from N operands
  auto enumerateCutCombinations = [&](auto &&self, unsigned operandIdx,
                                      SmallVector<const Cut *, 3> &cutPtrs,
                                      uint64_t currentSig) -> void {
    // Base case: all operands processed, create merged cut
    if (operandIdx == numFanins) {
      // Efficient k-way merge: inputs are sorted, so dedup and constant
      // filtering can be done while merging. Abort early once we exceed the
      // cut-size limit to avoid building doomed merged cuts.
      SmallVector<uint32_t, 6> mergedInputs;
      auto appendMergedInput = [&](uint32_t value) {
        if (value == LogicNetwork::kConstant0 ||
            value == LogicNetwork::kConstant1)
          return true;
        if (!mergedInputs.empty() && mergedInputs.back() == value)
          return true;
        mergedInputs.push_back(value);
        return mergedInputs.size() <= maxInputSize;
      };

      if (numFanins == 1) {
        // Single input: copy while filtering constants.
        mergedInputs.reserve(
            std::min<size_t>(cutPtrs[0]->inputs.size(), maxInputSize));
        for (uint32_t value : cutPtrs[0]->inputs)
          if (!appendMergedInput(value))
            return;
      } else if (numFanins == 2) {
        // Two-way merge (common case for AND gates)
        const auto &inputs0 = cutPtrs[0]->inputs;
        const auto &inputs1 = cutPtrs[1]->inputs;
        mergedInputs.reserve(
            std::min<size_t>(inputs0.size() + inputs1.size(), maxInputSize));

        unsigned i = 0, j = 0;
        while (i < inputs0.size() || j < inputs1.size()) {
          uint32_t next;
          if (j == inputs1.size() ||
              (i < inputs0.size() && inputs0[i] <= inputs1[j])) {
            next = inputs0[i++];
            if (j < inputs1.size() && inputs1[j] == next)
              ++j;
          } else {
            next = inputs1[j++];
          }
          if (!appendMergedInput(next))
            return;
        }
      } else {
        // Three-way merge (for MAJ/MUX gates)
        const SmallVectorImpl<uint32_t> &inputs0 = cutPtrs[0]->inputs;
        const SmallVectorImpl<uint32_t> &inputs1 = cutPtrs[1]->inputs;
        const SmallVectorImpl<uint32_t> &inputs2 = cutPtrs[2]->inputs;
        mergedInputs.reserve(std::min<size_t>(
            inputs0.size() + inputs1.size() + inputs2.size(), maxInputSize));

        unsigned i = 0, j = 0, k = 0;
        while (i < inputs0.size() || j < inputs1.size() || k < inputs2.size()) {
          // Find minimum among available elements
          uint32_t minVal = UINT32_MAX;
          if (i < inputs0.size())
            minVal = std::min(minVal, inputs0[i]);
          if (j < inputs1.size())
            minVal = std::min(minVal, inputs1[j]);
          if (k < inputs2.size())
            minVal = std::min(minVal, inputs2[k]);

          // Advance all iterators pointing to minVal (handles duplicates)
          if (i < inputs0.size() && inputs0[i] == minVal)
            i++;
          if (j < inputs1.size() && inputs1[j] == minVal)
            j++;
          if (k < inputs2.size() && inputs2[k] == minVal)
            k++;

          if (!appendMergedInput(minVal))
            return;
        }
      }

      // Create the merged cut.
      Cut *mergedCut = cutAllocator.create(nodeIndex, mergedInputs, currentSig,
                                           ArrayRef<const Cut *>(cutPtrs));
      resultCutSet->addCut(mergedCut);

      LLVM_DEBUG({
        if (mergedCut->inputs.size() >= 4) {
          llvm::dbgs() << "Generated cut for node " << nodeIndex;
          if (logicOp)
            llvm::dbgs() << " (" << logicOp->getName() << ")";
          llvm::dbgs() << " inputs=";
          llvm::interleaveComma(mergedCut->inputs, llvm::dbgs());
          llvm::dbgs() << "\n";
        }
      });
      return;
    }

    // Recursive case: iterate over cuts for current operand
    const CutSet *currentCutSet = operandCutSets[operandIdx].first;
    for (const Cut *cut : currentCutSet->getCuts()) {
      uint64_t cutSig = cut->getSignature();
      uint64_t newSig = currentSig | cutSig;
      if (static_cast<unsigned>(llvm::popcount(newSig)) > maxInputSize)
        continue; // Early rejection based on signature

      cutPtrs.push_back(cut);

      // Recurse to next operand
      self(self, operandIdx + 1, cutPtrs, newSig);

      cutPtrs.pop_back();
    }
  };

  // Start the recursion with empty cut pointer list and zero signature
  SmallVector<const Cut *, 3> cutPtrs;
  cutPtrs.reserve(numFanins);
  enumerateCutCombinations(enumerateCutCombinations, 0, cutPtrs, 0ULL);

  // Finalize cut set: remove duplicates, limit size, and match patterns
  resultCutSet->finalize(options, matchCut, logicNetwork);

  return success();
}

LogicalResult CutEnumerator::enumerateCuts(
    Operation *topOp,
    llvm::function_ref<SmallVector<MatchedPattern, 1>(const Cut &)> matchCut) {
  LLVM_DEBUG(llvm::dbgs() << "Enumerating cuts for module: " << topOp->getName()
                          << "\n");
  // Topologically sort the logic network
  if (failed(topologicallySortLogicNetwork(topOp)))
    return failure();

  // Store the pattern matching function for use during cut finalization
  this->matchCut = matchCut;

  // Build the flat logic network representation for efficient simulation
  auto &block = topOp->getRegion(0).getBlocks().front();
  if (failed(logicNetwork.buildFromBlock(&block)))
    return failure();

  for (const auto &[index, gate] : llvm::enumerate(logicNetwork.getGates())) {
    // Skip non-logic gates.
    if (!gate.isLogicGate())
      continue;

    // Ensure cut set exists for each logic gate
    if (failed(visitLogicOp(index)))
      return failure();
  }

  LLVM_DEBUG(llvm::dbgs() << "Cut enumeration completed successfully\n");
  return success();
}

const CutSet *CutEnumerator::getCutSet(uint32_t index) {
  // Check if cut set already exists
  auto it = cutSets.find(index);
  if (it == cutSets.end()) {
    // Create new cut set for an unprocessed value (primary input or other)
    CutSet *cutSet = cutSetAllocator.create();
    Cut *trivialCut = cutAllocator.create(Cut::getTrivialCut(index));
    cutSet->addCut(trivialCut);
    auto [newIt, inserted] = cutSets.insert({index, cutSet});
    assert(inserted && "Cut set already exists for this index");
    it = newIt;
  }

  return it->second;
}

/// Generate a human-readable name for a value used in test output.
/// This function creates meaningful names for values to make debug output
/// and test results more readable and understandable.
static StringRef
getTestVariableName(Value value, DenseMap<OperationName, unsigned> &opCounter) {
  if (auto *op = value.getDefiningOp()) {
    // Handle values defined by operations
    // First, check if the operation already has a name hint attribute
    if (auto name = op->getAttrOfType<StringAttr>("sv.namehint"))
      return name.getValue();

    // For single-result operations, generate a unique name based on operation
    // type
    if (op->getNumResults() == 1) {
      auto opName = op->getName();
      auto count = opCounter[opName]++;

      // Create a unique name by appending a counter to the operation name
      SmallString<16> nameStr;
      nameStr += opName.getStringRef();
      nameStr += "_";
      nameStr += std::to_string(count);

      // Store the generated name as a hint attribute for future reference
      auto nameAttr = StringAttr::get(op->getContext(), nameStr);
      op->setAttr("sv.namehint", nameAttr);
      return nameAttr;
    }

    // Multi-result operations or other cases get a generic name
    return "<unknown>";
  }

  // Handle block arguments
  auto blockArg = cast<BlockArgument>(value);
  auto hwOp =
      dyn_cast<circt::hw::HWModuleOp>(blockArg.getOwner()->getParentOp());
  if (!hwOp)
    return "<unknown>";

  // Return the formal input name from the hardware module
  return hwOp.getInputName(blockArg.getArgNumber());
}

void CutEnumerator::dump() const {
  DenseMap<OperationName, unsigned> opCounter;
  for (auto index : processingOrder) {
    auto it = cutSets.find(index);
    if (it == cutSets.end())
      continue;
    auto &cutSet = *it->second;
    mlir::Value value = logicNetwork.getValue(index);
    llvm::outs() << getTestVariableName(value, opCounter) << " "
                 << cutSet.getCuts().size() << " cuts:";
    for (const Cut *cut : cutSet.getCuts()) {
      llvm::outs() << " {";
      llvm::interleaveComma(cut->inputs, llvm::outs(), [&](uint32_t inputIdx) {
        mlir::Value inputVal = logicNetwork.getValue(inputIdx);
        llvm::outs() << getTestVariableName(inputVal, opCounter);
      });
      auto *pattern = cut->getSeedMatch();
      llvm::outs() << "}" << "@t" << cut->getTruthTable()->table.getZExtValue()
                   << "d";
      if (pattern) {
        llvm::outs() << *std::max_element(pattern->getArrivalTimes().begin(),
                                          pattern->getArrivalTimes().end());
      } else {
        llvm::outs() << "0";
      }
    }
    llvm::outs() << "\n";
  }
  llvm::outs() << "Cut enumeration completed successfully\n";
}

namespace circt::synth {

/// Selections and their derived costs for one cover of the enumerated network.
/// A trial can change the selection of a node without changing its candidates.
class CutCover {
public:
  struct Selection {
    const Cut *cut = nullptr;
    const MatchedPattern *match = nullptr;
  };
  using Selections = SmallVector<Selection, 0>;
  using PhaseTimes = std::array<DelayType, 2>;

  explicit CutCover(const CutEnumerator &enumerator)
      : enumerator(enumerator), network(enumerator.getLogicNetwork()),
        options(enumerator.getOptions()), selections(network.size()),
        nodes(network.size()), outputRequired(network.size(), noDeadline) {
    for (uint32_t index : enumerator.getProcessingOrder())
      if (const Cut *cut = enumerator.getCutSets().lookup(index)->getSeedCut())
        selections[index] = {cut, cut->getSeedMatch()};
    rebuild();

    DelayType deadline = 0;
    for (uint32_t index : enumerator.getProcessingOrder())
      if (network.isPrimaryOutput(index))
        deadline = std::max(deadline, nodes[index].arrival[0]);
    for (uint32_t index : enumerator.getProcessingOrder())
      if (network.isPrimaryOutput(index))
        outputRequired[index] = deadline;
    llvm::SmallDenseSet<uint32_t> explicitOutputs;
    for (auto [value, required] : options.outputRequiredTimes) {
      if (!value || !network.hasIndex(value) ||
          !network.isPrimaryOutput(network.getIndex(value))) {
        valid = false;
        continue;
      }
      uint32_t index = network.getIndex(value);
      if (explicitOutputs.insert(index).second)
        outputRequired[index] = required;
      else
        outputRequired[index] = std::min(outputRequired[index], required);
    }
  }

  Selection getSelection(uint32_t index) const { return selections[index]; }
  const Selections &getSelections() const { return selections; }
  DelayType getArrival(uint32_t index) const { return nodes[index].arrival[0]; }
  DelayType getArrival(Signal signal) const {
    return nodes[signal.getIndex()].arrival[signal.isInverted()];
  }
  unsigned getReferences(Signal signal) const {
    return nodes[signal.getIndex()].refs[signal.isInverted()];
  }
  bool isLive(uint32_t index) const { return nodes[index].isLive(); }

  void restore(const Selections &saved) {
    selections = saved;
    rebuild();
  }

  bool meetsOutputRequiredTimes() const {
    return valid &&
           llvm::all_of(llvm::zip_equal(nodes, outputRequired), [](auto entry) {
             auto &[node, required] = entry;
             return node.arrival[0] <= required;
           });
  }

  double getArea() const {
    double area = 0;
    for (uint32_t index = 0; index != nodes.size(); ++index)
      if (isLive(index))
        area += getRootArea(index, selections[index]);
    return area;
  }

  void runRound(CutRecovery kind);

private:
  static constexpr DelayType noDeadline = std::numeric_limits<DelayType>::max();
  struct Node {
    std::array<unsigned, 2> refs{};
    PhaseTimes arrival{};
    PhaseTimes required{noDeadline, noDeadline};
    double flow = 0;

    bool isLive() const { return refs[0] || refs[1]; }
  };
  struct Move {
    uint32_t index;
    Selection selection;
  };
  struct Trial {
    double area;
    PhaseTimes arrival;
  };

  bool usesNativeCost(Selection selection) const {
    return options.phaseAdapter && selection.match &&
           selection.match->getMatch().nativeCost.has_value();
  }
  bool getNativePhase(Selection selection) const {
    return usesNativeCost(selection) &&
           selection.match->getBinding().isOutputNegated(0);
  }
  double getLocalArea(Selection selection) const {
    if (usesNativeCost(selection))
      return selection.match->getMatch().nativeCost->area;
    return selection.match ? selection.match->getArea() : 0;
  }
  double getRootArea(uint32_t index, Selection selection) const {
    double area = getLocalArea(selection);
    if (options.phaseAdapter && nodes[index].refs[!getNativePhase(selection)])
      area += options.phaseAdapter->area;
    return area;
  }

  // Timing, reference counting and native emission all use the pin binding.
  // In particular, a tied input can demand both phases of the same cut leaf.
  void forEachPin(Selection selection,
                  llvm::function_ref<void(Signal, DelayType)> visit) const {
    const auto &binding = selection.match->getBinding();
    bool native = usesNativeCost(selection);
    auto delays = native ? selection.match->getMatch().nativeCost->pinDelays
                         : selection.match->getDelays();
    for (auto [pin, delay] : llvm::enumerate(delays)) {
      unsigned leaf = binding.getCutInputForPatternInput(pin);
      visit(Signal(selection.cut->inputs[leaf],
                   native && binding.isPatternInputNegated(pin)),
            delay);
    }
  }

  static DelayType addDelay(DelayType time, DelayType delay) {
    DelayType result;
    if (llvm::AddOverflow(time, delay, result))
      return delay > 0 ? noDeadline : std::numeric_limits<DelayType>::min();
    return result;
  }
  static DelayType subtractDelay(DelayType time, DelayType delay) {
    if (time == noDeadline)
      return noDeadline;
    DelayType result;
    if (llvm::SubOverflow(time, delay, result))
      return delay < 0 ? noDeadline : std::numeric_limits<DelayType>::min();
    return result;
  }

  PhaseTimes computeArrival(Selection selection) const {
    DelayType arrival = 0;
    if (selection.match)
      forEachPin(selection, [&](Signal input, DelayType delay) {
        arrival = std::max(
            arrival,
            addDelay(nodes[input.getIndex()].arrival[input.isInverted()],
                     delay));
      });
    PhaseTimes result{arrival, arrival};
    if (options.phaseAdapter)
      result[!getNativePhase(selection)] =
          addDelay(arrival, options.phaseAdapter->delay);
    return result;
  }

  void rebuild() {
    for (auto [index, node] : llvm::enumerate(nodes)) {
      node.refs = {network.getExternalUseCount(index), 0};
      node.arrival = computeArrival({});
    }
    for (uint32_t index : llvm::reverse(enumerator.getProcessingOrder()))
      if (isLive(index) && selections[index].match)
        forEachPin(selections[index], [&](Signal input, DelayType) {
          ++nodes[input.getIndex()].refs[input.isInverted()];
        });
    for (uint32_t index : enumerator.getProcessingOrder())
      nodes[index].arrival = computeArrival(selections[index]);
  }

  void computeRequiredTimes() {
    for (auto [index, node] : llvm::enumerate(nodes))
      node.required = {outputRequired[index], noDeadline};
    for (uint32_t index : llvm::reverse(enumerator.getProcessingOrder())) {
      Selection selection = selections[index];
      if (!selection.match || !isLive(index))
        continue;
      bool phase = getNativePhase(selection);
      DelayType required = nodes[index].required[phase];
      if (options.phaseAdapter)
        required =
            std::min(required, subtractDelay(nodes[index].required[!phase],
                                             options.phaseAdapter->delay));
      forEachPin(selection, [&](Signal input, DelayType delay) {
        auto &time = nodes[input.getIndex()].required[input.isInverted()];
        time = std::min(time, subtractDelay(required, delay));
      });
    }
  }

  // Price a cell once when its first reference is added, and an adapter once
  // when its first opposite-phase use is added. A worklist also handles cones
  // deeper than the host call stack.
  double changeReferences(uint32_t index, Selection selection, bool add) {
    if (!selection.match)
      return 0;
    double area = getRootArea(index, selection);
    SmallVector<Signal> pending;
    auto appendInputs = [&](Selection selected) {
      forEachPin(selected,
                 [&](Signal input, DelayType) { pending.push_back(input); });
    };
    appendInputs(selection);
    while (!pending.empty()) {
      Signal signal = pending.pop_back_val();
      uint32_t input = signal.getIndex();
      Node &node = nodes[input];
      Selection selected = selections[input];
      bool wasLive = node.isLive();
      unsigned &refs = node.refs[signal.isInverted()];
      bool wasUsed = refs != 0;
      if (add)
        ++refs;
      else {
        assert(refs && "cover reference count underflow");
        --refs;
      }
      if (options.phaseAdapter && wasUsed != (refs != 0) &&
          signal.isInverted() != getNativePhase(selected))
        area += options.phaseAdapter->area;
      if (wasLive != node.isLive() && selected.match) {
        area += getLocalArea(selected);
        appendInputs(selected);
      }
    }
    return add ? area : -area;
  }

  void replace(uint32_t index, Selection selection) {
    if (isLive(index))
      changeReferences(index, selections[index], /*add=*/false);
    selections[index] = selection;
    if (isLive(index))
      changeReferences(index, selection, /*add=*/true);
  }

  /// Use the current required times to check a single replacement. During
  /// exact-area recovery the old implementation is detached once per root,
  /// so each trial attaches to the same remaining cover.
  std::optional<Trial> evaluate(Move move, bool exactArea) {
    auto [index, candidate] = move;
    PhaseTimes times = computeArrival(candidate);
    const auto &required = nodes[index].required;
    if (times[0] > required[0] || times[1] > required[1])
      return std::nullopt;
    double area = candidate.match->getArea();
    if (exactArea) {
      area = changeReferences(index, candidate, /*add=*/true);
      changeReferences(index, candidate, /*add=*/false);
    }
    return Trial{area, times};
  }

  /// Evaluate simultaneous replacements, including timing at reconvergent and
  /// external users. Restore the original selections before returning.
  std::optional<double> evaluate(ArrayRef<Move> moves) {
    SmallVector<Selection, 3> saved;
    for (auto [index, selection] : moves) {
      saved.push_back(selections[index]);
      selections[index] = selection;
    }
    rebuild();
    std::optional<double> area;
    if (meetsOutputRequiredTimes())
      area = getArea();
    for (auto [move, selection] : llvm::zip_equal(moves, saved))
      selections[move.index] = selection;
    rebuild();
    return area;
  }

  void reselectCuts(bool exactArea);
  void reselectFanoutWindows();

  const CutEnumerator &enumerator;
  const LogicNetwork &network;
  const CutRewriterOptions &options;
  Selections selections;
  SmallVector<Node, 0> nodes;
  SmallVector<DelayType, 0> outputRequired;
  bool valid = true;
};

void CutCover::runRound(CutRecovery kind) {
  computeRequiredTimes();
  switch (kind) {
  case CutRecovery::AreaFlow:
    reselectCuts(/*exactArea=*/false);
    break;
  case CutRecovery::ExactArea:
    reselectCuts(/*exactArea=*/true);
    break;
  case CutRecovery::FanoutWindow:
    reselectFanoutWindows();
    break;
  }
  rebuild();
}

void CutCover::reselectCuts(bool exactArea) {
  for (uint32_t index : enumerator.getProcessingOrder()) {
    Selection current = selections[index];
    if (!current.match)
      continue;

    bool live = isLive(index);
    if (exactArea && live)
      changeReferences(index, current, /*add=*/false);

    Selection best;
    Trial bestTrial{};
    double bestFlow = 0;
    for (const Cut *cut : enumerator.getCutSets().lookup(index)->getCuts()) {
      for (const MatchedPattern &match : cut->getMatches()) {
        Selection candidate{cut, &match};
        auto trial = evaluate({index, candidate}, exactArea);
        if (!trial)
          continue;
        double flow = match.getArea();
        if (!exactArea) {
          for (uint32_t input : cut->inputs) {
            unsigned refs = nodes[input].refs[0] + nodes[input].refs[1];
            if (!live || !llvm::is_contained(current.cut->inputs, input))
              ++refs;
            flow += nodes[input].flow / std::max(1u, refs);
          }
          trial->area = flow;
        }
        if (!best.match || trial->area < bestTrial.area ||
            (areEquivalent(trial->area, bestTrial.area) &&
             std::make_tuple(trial->arrival[0], match.getArea()) <
                 std::make_tuple(bestTrial.arrival[0],
                                 best.match->getArea()))) {
          best = candidate;
          bestTrial = *trial;
          bestFlow = flow;
        }
      }
    }
    if (exactArea) {
      if (best.match)
        selections[index] = best;
      if (live)
        changeReferences(index, selections[index], /*add=*/true);
    } else if (best.match) {
      replace(index, best);
    }
    if (best.match) {
      nodes[index].arrival = bestTrial.arrival;
      if (!exactArea)
        nodes[index].flow = bestFlow;
    }
  }
}

void CutCover::reselectFanoutWindows() {
  constexpr unsigned maxWindowChoices = 4;
  auto getChoices = [&](uint32_t index) {
    Selection current = selections[index];
    SmallVector<Selection, maxWindowChoices> choices{current};
    auto cuts = enumerator.getCutSets().lookup(index)->getCuts();
    auto isAlternativeCut = [&](const Cut *cut) {
      return cut != current.cut && cut->getSeedMatch();
    };
    // Reserve a slot for a different cut if one is available.
    unsigned implementationLimit =
        maxWindowChoices - unsigned(llvm::any_of(cuts, isAlternativeCut));
    for (const MatchedPattern &match : current.cut->getMatches())
      if (&match != current.match && choices.size() < implementationLimit)
        choices.push_back({current.cut, &match});
    for (const Cut *cut : cuts)
      if (isAlternativeCut(cut) && choices.size() < maxWindowChoices)
        choices.push_back({cut, cut->getSeedMatch()});
    return choices;
  };

  SmallVector<SmallVector<uint32_t, 2>, 0> users(network.size());
  for (uint32_t index : enumerator.getProcessingOrder())
    if (isLive(index) && selections[index].match)
      for (uint32_t input : selections[index].cut->inputs)
        if (users[input].size() < 2)
          users[input].push_back(index);

  unsigned windows = 0;
  for (uint32_t root : enumerator.getProcessingOrder()) {
    if (windows == options.maxFanoutWindows)
      break;
    if (!isLive(root) || !selections[root].match || users[root].empty())
      continue;
    SmallVector<uint32_t, 3> indices{root};
    for (uint32_t user : users[root])
      if (isLive(user) &&
          llvm::is_contained(selections[user].cut->inputs, root))
        indices.push_back(user);
    if (indices.size() < 2)
      continue;
    auto first = getChoices(indices[0]);
    auto second = getChoices(indices[1]);
    SmallVector<Selection, maxWindowChoices> third{{}};
    if (indices.size() == 3)
      third = getChoices(indices[2]);
    if (first.size() * second.size() * third.size() == 1)
      continue;

    ++windows;
    double bestArea = getArea();
    SmallVector<Move, 3> best;
    for (Selection a : first)
      for (Selection b : second)
        for (Selection c : third) {
          SmallVector<Move, 3> moves{{indices[0], a}, {indices[1], b}};
          if (c.match)
            moves.push_back({indices[2], c});
          if (auto area = evaluate(moves);
              area && *area < bestArea && !areEquivalent(*area, bestArea)) {
            bestArea = *area;
            best = moves;
          }
        }
    for (auto [index, selection] : best)
      selections[index] = selection;
    rebuild();
  }
}

} // namespace circt::synth

//===----------------------------------------------------------------------===//
// CutRewriter
//===----------------------------------------------------------------------===//

LogicalResult CutRewriter::run(Operation *topOp) {
  auto cleanup = llvm::scope_exit([&] { cutEnumerator.clear(); });
  LLVM_DEBUG({
    llvm::dbgs() << "Starting Cut Rewriter\n";
    llvm::dbgs() << "Mode: "
                 << (OptimizationStrategyArea == options.strategy ? "area"
                                                                  : "timing")
                 << "\n";
    llvm::dbgs() << "Max input size: " << options.maxCutInputSize << "\n";
    llvm::dbgs() << "Max cut size: " << options.maxCutSizePerRoot << "\n";
  });

  // Currently we don't support patterns with multiple outputs.
  // So check that.
  // TODO: This must be removed when we support multiple outputs.
  for (auto &pattern : patterns.patterns) {
    if (pattern->getNumOutputs() > 1) {
      return mlir::emitError(pattern->getLoc(),
                             "Cut rewriter does not support patterns with "
                             "multiple outputs yet");
    }
  }

  // First sort the operations topologically to ensure we can process them
  // in a valid order.
  if (failed(topologicallySortLogicNetwork(topOp)))
    return failure();

  // Enumerate cuts for all nodes (initial delay-oriented selection)
  if (failed(enumerateCuts(topOp)))
    return failure();

  // Dump cuts if testing priority cuts.
  if (options.testPriorityCuts) {
    cutEnumerator.dump();
    return success();
  }

  CutCover cover(cutEnumerator);
  if (!cover.meetsOutputRequiredTimes())
    return topOp->emitError(
        "the initial cut cover does not meet the output required times");

  auto best = cover.getSelections();
  double bestArea = cover.getArea();
  for (auto [kind, checkpoint] : options.recoveryRounds) {
    cover.runRound(kind);
    if (!checkpoint)
      continue;
    double area = cover.getArea();
    if (area < bestArea && cover.meetsOutputRequiredTimes()) {
      best = cover.getSelections();
      bestArea = area;
    }
  }
  cover.restore(best);

  return options.phaseAdapter ? rewriteNativeCover(topOp, cover)
                              : runBottomUpRewrite(topOp, cover);
}

LogicalResult CutRewriter::enumerateCuts(Operation *topOp) {
  LLVM_DEBUG(llvm::dbgs() << "Enumerating cuts...\n");

  return cutEnumerator.enumerateCuts(
      topOp, [&](const Cut &cut) { return patternMatchCut(cut); });
}

ArrayRef<std::pair<NPNClass, const CutRewritePattern *>>
CutRewriter::getMatchingPatternsFromTruthTable(const Cut &cut) const {
  if (patterns.npnToPatternMap.empty())
    return {};

  auto &npnClass = cut.getNPNClass(options.npnTable);
  auto it = patterns.npnToPatternMap.find(
      {npnClass.truthTable.table, npnClass.truthTable.numInputs});
  if (it == patterns.npnToPatternMap.end())
    return {};
  return it->getSecond();
}

SmallVector<MatchedPattern, 1> CutRewriter::patternMatchCut(const Cut &cut) {
  if (cut.isTrivialCut())
    return {};

  const auto &network = cutEnumerator.getLogicNetwork();
  SmallVector<DelayType, 4> inputArrivalTimes;
  if (failed(cut.getInputArrivalTimes(cutEnumerator, inputArrivalTimes)))
    return {};

  double inputFlow = 0;
  for (uint32_t input : cut.inputs) {
    if (isCutLeaf(network, input))
      continue;
    const CutSet *set = cutEnumerator.getCutSets().lookup(input);
    if (set && set->getSeedCut())
      inputFlow += set->getSeedCut()->getSeedMatch()->getAreaFlow() /
                   network.getTotalRefCount(input);
  }

  auto isBetter = [&](const MatchedPattern &lhs, const MatchedPattern &rhs) {
    return compareDelayAndArea(options.strategy, lhs.getArea(),
                               lhs.getArrivalTimes(), rhs.getArea(),
                               rhs.getArrivalTimes());
  };
  SmallVector<MatchedPattern, 1> candidates;
  auto consider = [&](const CutRewritePattern *pattern, MatchBinding binding) {
    auto match = pattern->match(cutEnumerator, cut, binding);
    if (!match)
      return;
    auto arrivals = computeOutputArrivalTimes(
        cut.getOutputSize(network), binding.getNumInputs(), match->getDelays(),
        inputArrivalTimes, binding);
    match->setBinding(std::move(binding));
    double flow = match->area + inputFlow;
    MatchedPattern candidate(pattern, std::move(arrivals), std::move(*match),
                             flow);
    if (options.maxMatchesPerCut > 1 || candidates.empty())
      candidates.push_back(std::move(candidate));
    else if (isBetter(candidate, candidates.front()))
      candidates.front() = std::move(candidate);
  };

  for (auto &[patternNPN, pattern] : getMatchingPatternsFromTruthTable(cut)) {
    assert(patternNPN.truthTable.numInputs == cut.getInputSize() &&
           "Pattern input size must match cut input size");
    consider(pattern, computeMatchBinding(cut.getNPNClass(options.npnTable),
                                          patternNPN));
  }
  auto identity = MatchBinding::getIdentity(cut.getInputSize());
  for (const CutRewritePattern *pattern : patterns.nonNPNPatterns)
    consider(pattern, identity);

  if (candidates.size() < 2)
    return candidates;
  llvm::stable_sort(candidates, isBetter);
  SmallVector<unsigned> kept{0};
  // Preserve a native implementation for the other output polarity even if
  // the seed's isolated costs rank several implementations ahead of it.
  if (options.phaseAdapter) {
    bool seedPhase = candidates.front().getBinding().isOutputNegated(0);
    for (unsigned i = 1; i < candidates.size(); ++i) {
      const auto &match = candidates[i];
      if (match.getMatch().nativeCost &&
          match.getBinding().isOutputNegated(0) != seedPhase) {
        kept.push_back(i);
        break;
      }
    }
    // The same cut leaf may be used at several pins, in either polarity.
    auto phaseDemand = [](const MatchedPattern &candidate) {
      const auto &binding = candidate.getBinding();
      std::array<unsigned, 2> inputs{};
      for (unsigned pin = 0; pin != binding.getNumInputs(); ++pin)
        inputs[binding.isPatternInputNegated(pin)] |=
            1u << binding.getCutInputForPatternInput(pin);
      return std::make_pair(inputs, binding.isOutputNegated(0));
    };
    for (unsigned i = 1;
         i < candidates.size() && kept.size() < options.maxMatchesPerCut; ++i) {
      auto demand = phaseDemand(candidates[i]);
      if (llvm::none_of(kept, [&](unsigned other) {
            return phaseDemand(candidates[other]) == demand;
          }))
        kept.push_back(i);
    }
  }

  auto dominates = [](const MatchedPattern &a, const MatchedPattern &b) {
    const auto &x = a.getBinding(), &y = b.getBinding();
    if (x.inputNegation != y.inputNegation ||
        x.outputNegation != y.outputNegation ||
        x.patternInputToCutInput != y.patternInputToCutInput)
      return false;
    const auto &aNative = a.getMatch().nativeCost;
    const auto &bNative = b.getMatch().nativeCost;
    if (aNative.has_value() != bNative.has_value())
      return false;
    double aArea = aNative ? aNative->area : a.getArea();
    double bArea = bNative ? bNative->area : b.getArea();
    auto aArcs = aNative ? aNative->pinDelays : a.getDelays();
    auto bArcs = bNative ? bNative->pinDelays : b.getDelays();
    return aArea <= bArea && aArcs.size() == bArcs.size() &&
           llvm::all_of(llvm::zip_equal(aArcs, bArcs), [](auto arcs) {
             auto [lhs, rhs] = arcs;
             return lhs <= rhs;
           });
  };
  for (unsigned i = 1;
       i < candidates.size() && kept.size() < options.maxMatchesPerCut; ++i) {
    if (!llvm::is_contained(kept, i) &&
        llvm::none_of(kept, [&](unsigned other) {
          return dominates(candidates[other], candidates[i]);
        }))
      kept.push_back(i);
  }

  SmallVector<MatchedPattern, 1> retained;
  for (unsigned index : kept)
    retained.push_back(std::move(candidates[index]));
  return retained;
}

LogicalResult CutRewriter::runBottomUpRewrite(Operation *top,
                                              const CutCover &cover) {
  LLVM_DEBUG(llvm::dbgs() << "Performing cut-based rewriting...\n");
  const auto &network = cutEnumerator.getLogicNetwork();
  const auto &cutSets = cutEnumerator.getCutSets();
  auto processingOrder = cutEnumerator.getProcessingOrder();

  // Note: Don't clear cutEnumerator yet - we need it during rewrite
  UnusedOpPruner pruner;
  PatternRewriter rewriter(top->getContext());

  // Process in reverse topological order
  for (auto index : llvm::reverse(processingOrder)) {
    auto it = cutSets.find(index);
    if (it == cutSets.end())
      continue;

    mlir::Value value = network.getValue(index);
    if (value.use_empty()) {
      if (auto *op = value.getDefiningOp())
        pruner.eraseNow(op);
      continue;
    }

    if (isCutLeaf(network, index)) {
      // If the value is a primary input, skip it
      LLVM_DEBUG(llvm::dbgs() << "Skipping inputs: " << value << "\n");
      continue;
    }

    LLVM_DEBUG(llvm::dbgs() << "Cut set for value: " << value << "\n");
    auto [bestCut, matchedPattern] = cover.getSelection(index);
    if (!bestCut) {
      if (options.allowNoMatch)
        continue; // No matching pattern found, skip this value
      return emitError(value.getLoc(), "No matching cut found for value: ")
             << value;
    }

    // Get the root operation from LogicNetwork
    auto *rootOp = network.getGate(bestCut->getRootIndex()).getOperation();
    rewriter.setInsertionPoint(rootOp);
    auto result = matchedPattern->getPattern()->rewrite(
        rewriter, cutEnumerator, *bestCut, *matchedPattern);
    if (failed(result))
      return failure();

    rewriter.replaceOp(rootOp, *result);
    cutEnumerator.noteCutRewritten();

    if (options.attachDebugTiming) {
      auto array = rewriter.getI64ArrayAttr({cover.getArrival(index)});
      (*result)->setAttr("test.arrival_times", array);
    }
  }

  return success();
}

LogicalResult CutRewriter::rewriteNativeCover(Operation *top,
                                              const CutCover &cover) {
  assert(options.phaseAdapter);
  auto inverter = cast<hw::HWModuleOp>(options.phaseAdapter->module);
  const auto &network = cutEnumerator.getLogicNetwork();
  auto order = cutEnumerator.getProcessingOrder();

  // Validate the selected cover before modifying any IR.
  for (uint32_t index : order) {
    if (!cover.isLive(index))
      continue;
    auto selection = cover.getSelection(index);
    if (!selection.match)
      return emitError(network.getValue(index).getLoc(),
                       "No matching cut found for value: ")
             << network.getValue(index);
    if (!selection.match->getMatch().nativeCost)
      return emitError(network.getValue(index).getLoc(),
                       "selected cut has no native implementation");
  }

  // Retain the original topological order, including buffer aliases which
  // do not have their own network index.
  SmallVector<Operation *> originalLogic;
  for (Operation &op : top->getRegion(0).front()) {
    if (op.getNumResults() != 1 || isa<hw::ConstantOp>(op))
      continue;
    Value result = op.getResult(0);
    if (!network.hasIndex(result))
      continue;
    uint32_t index = network.getIndex(result);
    if (network.getGate(index).isLogicGate() ||
        network.getValue(index) != result)
      originalLogic.push_back(&op);
  }

  PatternRewriter rewriter(top->getContext());
  SmallVector<std::array<Value, 2>, 0> values(network.size());
  auto attachTiming = [&](Value value, Signal signal) {
    if (options.attachDebugTiming)
      value.getDefiningOp()->setAttr(
          "test.arrival_times",
          rewriter.getI64ArrayAttr({cover.getArrival(signal)}));
  };
  auto getValue = [&](Signal signal, Location loc) -> Value {
    uint32_t index = signal.getIndex();
    auto &phases = values[index];
    if (!phases[0] && !phases[1]) {
      phases[0] = network.getValue(index);
      if (!phases[0]) {
        assert(index == LogicNetwork::kConstant0 ||
               index == LogicNetwork::kConstant1);
        phases[0] = hw::ConstantOp::create(
            rewriter, loc, APInt(1, index == LogicNetwork::kConstant1));
      }
    }
    bool phase = signal.isInverted();
    if (!phases[phase]) {
      phases[phase] = hw::InstanceOp::create(rewriter, loc, inverter,
                                             "mapped_inv", phases[!phase])
                          .getResult(0);
      attachTiming(phases[phase], signal);
    }
    return phases[phase];
  };

  // Materialize each selected cell at its native phase. Cache adapters by
  // subject value and phase, so timing and area agree with the selected cover.
  for (uint32_t index : order) {
    if (!cover.isLive(index))
      continue;
    auto [cut, match] = cover.getSelection(index);
    const auto &binding = match->getBinding();
    auto *root = network.getGate(index).getOperation();
    rewriter.setInsertionPoint(root);
    SmallVector<Value> inputs;
    for (unsigned pin = 0; pin != binding.getNumInputs(); ++pin) {
      uint32_t input = cut->inputs[binding.getCutInputForPatternInput(pin)];
      inputs.push_back(getValue(
          Signal(input, binding.isPatternInputNegated(pin)), root->getLoc()));
    }

    bool phase = binding.isOutputNegated(0);
    auto cell = cast<hw::HWModuleOp>(match->getMatch().nativeCost->module);
    values[index][phase] =
        hw::InstanceOp::create(rewriter, root->getLoc(), cell, "mapped", inputs)
            .getResult(0);
    attachTiming(values[index][phase], Signal(index, phase));
    if (network.isPrimaryOutput(index))
      (void)getValue(Signal(index, false), root->getLoc());
    cutEnumerator.noteCutRewritten();
  }

  for (Operation *op : llvm::reverse(originalLogic)) {
    if (op->use_empty()) {
      rewriter.eraseOp(op);
      continue;
    }
    uint32_t index = network.getIndex(op->getResult(0));
    rewriter.setInsertionPoint(op);
    rewriter.replaceOp(op, getValue(Signal(index, false), op->getLoc()));
  }
  return success();
}
