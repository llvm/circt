//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This header file defines a general cut-based rewriting framework for
// combinational logic optimization. The framework uses NPN-equivalence matching
// with area and delay metrics to rewrite cuts (subgraphs) in combinational
// circuits with optimal patterns.
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_SYNTH_TRANSFORMS_CUT_REWRITER_H
#define CIRCT_DIALECT_SYNTH_TRANSFORMS_CUT_REWRITER_H

#include "circt/Dialect/Synth/Transforms/SynthPasses.h"
#include "circt/Support/LLVM.h"
#include "circt/Support/TruthTable.h"
#include "mlir/IR/Operation.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/PointerIntPair.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Allocator.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/raw_ostream.h"
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <utility>

namespace circt {
namespace synth {
// Type for representing delays in the circuit. It's user's responsibility to
// use consistent units, i.e., all delays should be in the same unit (usually
// femtoseconds, but not limited to it).
using DelayType = int64_t;

/// Maximum number of inputs supported for truth table generation.
/// This limit prevents excessive memory usage as truth table size grows
/// exponentially with the number of inputs (2^n entries).
static constexpr unsigned maxTruthTableInputs = 16;

// This is a helper function to sort operations topologically in a logic
// network. This is necessary for cut rewriting to ensure that operations are
// processed in the correct order, respecting dependencies.
LogicalResult topologicallySortLogicNetwork(mlir::Operation *op);

// Get the truth table for a specific operation within a block.
// Block must be a SSACFG or topologically sorted.
FailureOr<BinaryTruthTable> getTruthTable(ValueRange values, Block *block);

//===----------------------------------------------------------------------===//
// Cut Data Structures
//===----------------------------------------------------------------------===//

// Forward declarations
class CutRewritePatternSet;
class CutRewriter;
class CutEnumerator;
class CutCover;
struct CutRewritePattern;
struct CutRewriterOptions;
class LogicNetwork;

//===----------------------------------------------------------------------===//
// Logic Network Data Structures (Flat IR for efficient cut enumeration)
//===----------------------------------------------------------------------===//

/// Edge representation in the logic network.
/// Similar to mockturtle's signal, this encodes both a node index and inversion
/// in a single 32-bit value. The LSB indicates whether the signal is inverted.
struct Signal {
  uint32_t data = 0;

  Signal() = default;
  Signal(uint32_t index, bool inverted)
      : data((index << 1) | (inverted ? 1 : 0)) {}
  explicit Signal(uint32_t raw) : data(raw) {}

  /// Get the node index (without the inversion bit).
  uint32_t getIndex() const { return data >> 1; }

  /// Check if this edge is inverted.
  bool isInverted() const { return data & 1; }

  /// Get the raw data (index << 1 | inverted).
  uint32_t getRaw() const { return data; }

  Signal flipInversion() const { return Signal(getIndex(), !isInverted()); }

  /// Create an inverted version of this edge.
  Signal operator!() const { return Signal(data ^ 1); }

  bool operator==(const Signal &other) const { return data == other.data; }
  bool operator!=(const Signal &other) const { return data != other.data; }
  bool operator<(const Signal &other) const { return data < other.data; }
};

/// Represents a single gate/node in the flat logic network.
/// This structure is designed to be cache-friendly and supports up to 3 inputs
/// (sufficient for AND, XOR, MAJ gates). For nodes with fewer inputs, unused
/// edges have index 0 (constant 0 node).
///
/// Special indices:
///   - Index 0: Constant 0
///   - Index 1: Constant 1
///
struct LogicNetworkGate {
  /// Kind of logic gate.
  enum Kind : uint8_t {
    Constant = 0, ///< Constant 0/1 node (index 0 = const0, index 1 = const1)
    PrimaryInput = 1, ///< Primary input to the network
    And2 = 2,         ///< AND gate (2-input, aig::AndInverterOp)
    Xor2 = 3,         ///< XOR gate (2-input)
    Maj3 = 4,         ///< Reserved 3-input gate kind
    Identity = 5,     ///< Identity gate (used for 1-input inverter)
    Choice = 6,       ///< Choice node (synth.choice)
    Dot3 = 7,         ///< Ordered DOT gate (3-input, synth.dot)
    OneHot3 = 8,      ///< OneHot gate (3-input, synth.onehot)
    Mux3 = 9,         ///< Ordered MUX gate (3-input, synth.mux_inv)
    Gamble3 = 10,     ///< Ordered Gamble gate (3-input, synth.gamble)
  };

  /// Operation pointer and gate kind. Constants have a null operation pointer.
  Operation *op = nullptr;
  Kind kind = Constant;

  /// Fanin edges (up to 3 inputs). For AND gates, only edges[0] and edges[1]
  /// are used. For PrimaryInput/Constant and Choice, none are used. The
  /// inversion bit is encoded in each edge.
  Signal edges[3];

  /// Number of uses by logic gates in this network.
  unsigned logicFanoutCount = 0;

  /// Number of uses outside the logic network.
  unsigned externalUseCount = 0;

  LogicNetworkGate() : op(nullptr), kind(Constant), edges{} {}
  LogicNetworkGate(Operation *op, Kind kind,
                   llvm::ArrayRef<Signal> operands = {})
      : op(op), kind(kind), edges{} {
    assert(operands.size() <= 3 && "Too many operands for LogicNetworkGate");
    for (size_t i = 0; i < operands.size(); ++i)
      edges[i] = operands[i];
  }

  /// Get the kind of this gate.
  Kind getKind() const { return kind; }

  /// Get the operation pointer (nullptr for constants).
  Operation *getOperation() const { return op; }

  /// Get the number of fanin edges based on kind.
  unsigned getNumFanins() const {
    switch (getKind()) {
    case Constant:
    case PrimaryInput:
      return 0;
    case And2:
    case Xor2:
      return 2;
    case Maj3:
    case Dot3:
    case OneHot3:
    case Mux3:
    case Gamble3:
      return 3;
    case Identity:
      return 1;
    case Choice:
      return 0;
    }
    llvm_unreachable("Unknown gate kind");
  }

  /// Check if this is a logic gate that can be part of a cut.
  bool isLogicGate() const {
    Kind k = getKind();
    return k == And2 || k == Xor2 || k == Maj3 || k == Identity ||
           k == Choice || k == Dot3 || k == OneHot3 || k == Mux3 ||
           k == Gamble3;
  }

  /// Check if this gate is a cut leaf (PI or constant).
  bool isCutLeaf() const {
    Kind k = getKind();
    return k == PrimaryInput || k == Constant;
  }

  bool isPrimaryOutput() const { return externalUseCount != 0; }

  unsigned getExternalUseCount() const { return externalUseCount; }

  unsigned getTotalRefCount() const {
    unsigned refCount = logicFanoutCount + externalUseCount;
    return refCount == 0 ? 1 : refCount;
  }
};

/// Flat logic network representation for efficient cut enumeration.
///
/// This class provides a mockturtle-style flat representation of the
/// combinational logic network. Each value in the MLIR IR is assigned a unique
/// index, and gates are stored in a contiguous vector for cache efficiency.
///
/// The network supports:
/// - O(1) lookup of gate information by index
/// - Compact representation with inversion encoded in edges
/// - Efficient simulation and truth table computation
///
/// Special reserved indices:
///   - Index 0: Constant 0
///   - Index 1: Constant 1
class LogicNetwork {
public:
  /// Special constant indices.
  static constexpr uint32_t kConstant0 = 0;
  static constexpr uint32_t kConstant1 = 1;

  ArrayRef<LogicNetworkGate> getGates() const { return gates; }

  LogicNetwork() {
    // Reserve index 0 for constant 0 and index 1 for constant 1
    gates.emplace_back(nullptr, LogicNetworkGate::Constant);
    gates.emplace_back(nullptr, LogicNetworkGate::Constant);
    // indexToValue needs placeholders for constants
    indexToValue.push_back(Value()); // const0
    indexToValue.push_back(Value()); // const1
  }

  /// Get a LogicEdge representing constant 0.
  static Signal getConstant0() { return Signal(kConstant0, false); }

  /// Get a LogicEdge representing constant 1 (constant 0 inverted).
  static Signal getConstant1() { return Signal(kConstant0, true); }

  /// Get or create an index for a value.
  /// If the value doesn't have an index yet, assigns one and returns the index.
  uint32_t getOrCreateIndex(Value value);

  /// Get the raw index for a value. Asserts if value is not found.
  /// Note: This returns only the index, not a Signal with inversion info.
  /// Use hasIndex() to check existence first, or use getOrCreateIndex().
  uint32_t getIndex(Value value) const;

  /// Check if a value has been indexed.
  bool hasIndex(Value value) const;

  /// Get the value for a given raw index. Asserts if index is out of bounds.
  /// Returns null Value for constant indices (0 and 1).
  Value getValue(uint32_t index) const;

  /// Fill values for the given raw indices.
  void getValues(ArrayRef<uint32_t> indices,
                 SmallVectorImpl<Value> &values) const;

  /// Get a Signal for a value.
  /// Asserts if value not found - use hasIndex() first if unsure.
  Signal getSignal(Value value, bool inverted) const {
    return Signal(getIndex(value), inverted);
  }

  /// Get or create a Signal for a value.
  Signal getOrCreateSignal(Value value, bool inverted) {
    return Signal(getOrCreateIndex(value), inverted);
  }

  /// Get the value for a given Signal (extracts index from Signal).
  Value getValue(Signal signal) const { return getValue(signal.getIndex()); }

  /// Get the gate at a given index.
  const LogicNetworkGate &getGate(uint32_t index) const { return gates[index]; }

  /// Get mutable reference to gate at index.
  LogicNetworkGate &getGate(uint32_t index) { return gates[index]; }

  /// Get the total number of nodes in the network.
  size_t size() const { return gates.size(); }

  /// Get the structural reference count used for initial area-flow estimates.
  unsigned getTotalRefCount(uint32_t index) const {
    return gates[index].getTotalRefCount();
  }

  /// Check if a node is observed outside the logic network.
  bool isPrimaryOutput(uint32_t index) const {
    return gates[index].isPrimaryOutput();
  }

  /// Get the number of uses outside the logic network.
  unsigned getExternalUseCount(uint32_t index) const {
    return gates[index].getExternalUseCount();
  }

  /// Add a primary input to the network.
  uint32_t addPrimaryInput(Value value);

  /// Add a gate with explicit result value and operand signals.
  uint32_t addGate(Operation *op, LogicNetworkGate::Kind kind, Value result,
                   llvm::ArrayRef<Signal> operands = {});

  /// Add a gate using op->getResult(0) as the result value.
  uint32_t addGate(Operation *op, LogicNetworkGate::Kind kind,
                   llvm::ArrayRef<Signal> operands = {}) {
    return addGate(op, kind, op->getResult(0), operands);
  }

  /// Build the logic network from a region/block in topological order.
  /// Returns failure if the IR is not in a valid form.
  LogicalResult buildFromBlock(Block *block);

  /// Clear the network and reset to initial state.
  void clear();

private:
  void recordLogicUse(uint32_t index) { ++gates[index].logicFanoutCount; }
  void recordExternalUse(uint32_t index) { ++gates[index].externalUseCount; }

  /// Map from MLIR Value to network index.
  llvm::DenseMap<Value, uint32_t> valueToIndex;

  /// Map from network index to MLIR Value.
  llvm::SmallVector<Value> indexToValue;

  /// Vector of all gates in the network.
  llvm::SmallVector<LogicNetworkGate> gates;
};

/// Describes how a matched pattern's pins bind to a cut.
///
/// The binding is derived from composing the cut and pattern NPN witnesses. It
/// records the permutation and phase changes needed to implement the cut with
/// the matched pattern.
/// The framework composes one pair of canonical witnesses for each matched
/// NPN class. It does not enumerate alternative bindings of symmetric
/// functions, so the resulting permutation and phase adjustment are not
/// necessarily optimal for area or delay.
struct MatchBinding {
  /// For each pattern input, the cut input that drives it.
  SmallVector<unsigned, 6> patternInputToCutInput;

  /// Bit i is set if pattern input i must observe the inverted cut input.
  unsigned inputNegation = 0;

  /// Bit i is set if pattern output i must be inverted to match the cut.
  unsigned outputNegation = 0;

  MatchBinding() = default;
  MatchBinding(ArrayRef<unsigned> patternInputToCutInput,
               unsigned inputNegation, unsigned outputNegation);

  static MatchBinding getIdentity(unsigned numInputs);

  unsigned getNumInputs() const { return patternInputToCutInput.size(); }
  unsigned getCutInputForPatternInput(unsigned patternInputIndex) const {
    return patternInputToCutInput[patternInputIndex];
  }

  bool isPatternInputNegated(unsigned patternInputIndex) const {
    return inputNegation & (1u << patternInputIndex);
  }
  bool isOutputNegated(unsigned outputIndex) const {
    return outputNegation & (1u << outputIndex);
  }
  bool hasNegation() const { return inputNegation != 0 || outputNegation != 0; }
};

/// Optional pattern-specific implementation data selected during matching.
/// The framework owns the binding, while patterns can retain the exact rewrite
/// recipe whose area and delays were computed during matching.
struct PatternImplementation {
  virtual ~PatternImplementation() = default;
};

/// Full payload for implementing a cut with a pattern.
///
/// This contains the area and per-input delay information used for selection,
/// the input/output binding used for NPN/permutation-aware timing and rewrite,
/// and optional implementation data for patterns whose rewrite cannot be
/// reconstructed from the cut alone.
/// Delays are indexed by output, then pattern input pin; the binding maps cut
/// input arrival times into this pin order.
///
/// The delays can be stored in two ways:
/// 1. As a reference to static/cached data (e.g., tech library delays)
///    - Use setDelayRef() for zero-cost reference (no allocation)
/// 2. As owned dynamic data (e.g., computed SOP delays)
///    - Use setOwnedDelays() to transfer ownership
///
struct MatchResult {
  /// Area cost of implementing this cut with the pattern.
  double area = 0.0;

  /// Cost of the native implementation before any phase adapters. The binding
  /// specifies the native output phase and the phase required at each pin.
  struct NativeCost {
    Operation *module;
    double area;
    ArrayRef<DelayType> pinDelays;
  };
  std::optional<NativeCost> nativeCost;

  /// Default constructor.
  MatchResult() = default;

  /// Constructor with area and delays (by reference).
  MatchResult(double area, ArrayRef<DelayType> delays)
      : area(area), borrowedDelays(delays) {}

  /// Set delays by reference (zero-cost for static/cached delays).
  /// The caller must ensure the referenced data remains valid through
  /// rewriting.
  void setDelayRef(ArrayRef<DelayType> delays) { borrowedDelays = delays; }

  /// Set delays by transferring ownership (for dynamically computed delays).
  /// This moves the data into internal storage.
  void setOwnedDelays(SmallVector<DelayType, 6> delays) {
    ownedDelays.emplace(std::move(delays));
    borrowedDelays = {};
  }

  /// Get all delays as an ArrayRef.
  ArrayRef<DelayType> getDelays() const {
    return ownedDelays.has_value() ? ArrayRef<DelayType>(*ownedDelays)
                                   : borrowedDelays;
  }

  /// Set the binding between cut inputs and pattern pins.
  void setBinding(MatchBinding binding) { this->binding = std::move(binding); }

  /// Get the binding between cut inputs and pattern pins.
  const MatchBinding &getBinding() const { return binding; }

  /// Attach pattern-specific implementation data to this match.
  void setImplementation(std::shared_ptr<const PatternImplementation> impl) {
    implementation = std::move(impl);
  }

  /// Get the pattern-specific implementation data, if any.
  const PatternImplementation *getImplementation() const {
    return implementation.get();
  }

private:
  /// Borrowed delays (used when ownedDelays is empty).
  /// Points to external data provided via setDelayRef().
  ArrayRef<DelayType> borrowedDelays;

  /// Owned delays (used when present).
  /// Only allocated when setOwnedDelays() is called. When empty (std::nullopt),
  /// moving this MatchResult avoids constructing/moving the SmallVector,
  /// achieving zero-cost abstraction for the common case (borrowed delays).
  std::optional<SmallVector<DelayType, 6>> ownedDelays;

  /// Binding between the matched pattern pins and cut inputs.
  MatchBinding binding;

  /// Optional implementation data for stateful/dynamic matchers.
  std::shared_ptr<const PatternImplementation> implementation;
};

/// Represents a cut that has been successfully matched to a rewriting pattern.
///
/// This class encapsulates the result of matching a cut against a rewriting
/// pattern during optimization. It stores the matched pattern, the
/// cut that was matched, and timing information needed for optimization.
class MatchedPattern {
private:
  const CutRewritePattern *pattern = nullptr; ///< The matched library pattern
  SmallVector<DelayType, 1>
      arrivalTimes; ///< Arrival times of outputs from this pattern
  /// Binding and recipe shared by every cover that uses this match.
  MatchResult match;
  /// Area-flow estimate used by priority-cut ranking.
  double areaFlow = 0.0;

public:
  /// Default constructor creates an invalid matched pattern.
  MatchedPattern() = default;

  /// Constructor for a valid matched pattern.
  MatchedPattern(const CutRewritePattern *pattern,
                 SmallVector<DelayType, 1> arrivalTimes, MatchResult match,
                 double areaFlow = 0.0)
      : pattern(pattern), arrivalTimes(std::move(arrivalTimes)),
        match(std::move(match)), areaFlow(areaFlow) {}

  /// Get the arrival time of signals through this pattern.
  DelayType getArrivalTime(unsigned outputIndex) const;
  ArrayRef<DelayType> getArrivalTimes() const;

  /// Get the library pattern that was matched.
  const CutRewritePattern *getPattern() const;

  /// Get the local area of the selected implementation.
  double getArea() const;

  /// Get the area-flow estimate of this implementation.
  double getAreaFlow() const { return areaFlow; }

  /// Get the per-input delays used when scoring this match.
  ArrayRef<DelayType> getDelays() const;

  /// Get the cached local costs and rewrite recipe.
  const MatchResult &getMatch() const { return match; }

  /// Get the stored pattern-specific implementation data, if any.
  const PatternImplementation *getImplementation() const {
    return match.getImplementation();
  }

  /// Get the binding between cut inputs and pattern pins.
  const MatchBinding &getBinding() const { return match.getBinding(); }
};

/// Represents a cut in the combinational logic network.
///
/// A cut is a subset of nodes in the combinational logic that forms a complete
/// subgraph with a single output. It represents a portion of the circuit that
/// can potentially be replaced with a single library gate or pattern.
///
/// The cut contains:
/// - Input values: The boundary between the cut and the rest of the circuit
/// - Operations: The logic operations within the cut boundary
/// - Root operation: The output-driving operation of the cut
///
/// Cuts are used in combinational logic optimization to identify regions that
/// can be optimized and replaced with more efficient implementations.
class Cut {
  /// Cached truth table for this cut.
  /// Computed lazily when first accessed to avoid unnecessary computation.
  mutable std::optional<BinaryTruthTable> truthTable;

  /// Cached NPN canonical form for this cut.
  /// Computed lazily from the truth table when first accessed.
  mutable std::optional<NPNClass> npnClass;

  SmallVector<MatchedPattern, 1> matches;
  friend class CutSet;

  /// Root index in LogicNetwork (0 indicates no root for a trivial cut).
  /// The root node produces the output of the cut.
  uint32_t rootIndex = 0;

  /// Signature bitset for fast cut size estimation.
  /// Bit i is set if value with index i is in the cut's inputs.
  /// This enables O(1) estimation of merged cut size using popcount.
  uint64_t signature = 0;

  /// Operand cuts used to create this cut (for lazy TT computation).
  /// Stored to enable fast incremental truth table computation after
  /// duplicate removal. Using raw pointers is safe since cuts are allocated
  /// via bump allocator and live for the duration of enumeration.
  llvm::SmallVector<const Cut *, 3> operandCuts;

public:
  Cut() = default;
  Cut(uint32_t rootIndex, ArrayRef<uint32_t> inputs, uint64_t signature,
      ArrayRef<const Cut *> operandCuts = {},
      std::optional<BinaryTruthTable> truthTable = std::nullopt)
      : truthTable(std::move(truthTable)), rootIndex(rootIndex),
        signature(signature),
        operandCuts(operandCuts.begin(), operandCuts.end()),
        inputs(inputs.begin(), inputs.end()) {}

  /// Create a trivial cut for a value.
  static Cut getTrivialCut(uint32_t index);

  /// External inputs to this cut (cut boundary).
  /// Stored as LogicNetwork indices for efficient operations.
  llvm::SmallVector<uint32_t, 6> inputs;

  /// Check if this cut represents a trivial cut.
  /// A trivial cut has no root operation and exactly one input.
  bool isTrivialCut() const;

  /// Get the root index in the LogicNetwork.
  uint32_t getRootIndex() const { return rootIndex; }

  /// Set the root index of this cut.
  void setRootIndex(uint32_t idx) { rootIndex = idx; }

  /// Get the signature of this cut.
  uint64_t getSignature() const { return signature; }

  /// Set the signature of this cut.
  void setSignature(uint64_t sig) { signature = sig; }

  /// Check if this cut dominates another (i.e., this cut's inputs are a subset
  /// of the other's inputs). Uses signature pre-filtering for speed.
  /// Both cuts must have sorted inputs.
  bool dominates(const Cut &other) const;

  /// Check if this cut dominates a set of sorted inputs with the given
  /// signature.
  bool dominates(ArrayRef<uint32_t> otherInputs, uint64_t otherSig) const;

  void dump(llvm::raw_ostream &os, const LogicNetwork &network) const;

  /// Get the number of inputs to this cut.
  unsigned getInputSize() const;

  /// Get the number of outputs from root operation.
  unsigned getOutputSize(const LogicNetwork &network) const;

  /// Get the truth table for this cut.
  /// The truth table represents the boolean function computed by this cut.
  const std::optional<BinaryTruthTable> &getTruthTable() const {
    return truthTable;
  }

  /// Compute truth table using fast incremental method from operand cuts.
  /// Trivial cuts are handled directly; non-trivial cuts require that
  /// operand cuts have already been set via setOperandCuts.
  void computeTruthTableFromOperands(const LogicNetwork &network);

  /// Set the truth table directly (used for incremental computation).
  void setTruthTable(BinaryTruthTable tt) { truthTable.emplace(std::move(tt)); }

  /// Set operand cuts for lazy truth table computation.
  void setOperandCuts(ArrayRef<const Cut *> cuts) {
    operandCuts.assign(cuts.begin(), cuts.end());
  }

  /// Get operand cuts (for fast TT computation).
  ArrayRef<const Cut *> getOperandCuts() const { return operandCuts; }

  /// Get the NPN canonical form for this cut.
  /// This is used for efficient pattern matching against library components.
  const NPNClass &getNPNClass() const;
  const NPNClass &getNPNClass(const NPNTable *npnTable) const;

  /// Get the permutated inputs for this cut based on the given pattern NPN.
  /// Returns indices into the inputs vector.
  void
  getPermutatedInputIndices(const NPNTable *npnTable,
                            const NPNClass &patternNPN,
                            SmallVectorImpl<unsigned> &permutedIndices) const;

  /// Get arrival times for each input of this cut.
  /// Returns failure if any input doesn't have a valid matched pattern.
  LogicalResult getInputArrivalTimes(CutEnumerator &enumerator,
                                     SmallVectorImpl<DelayType> &results) const;

  /// The preferred seed implementation, followed by retained alternatives.
  ArrayRef<MatchedPattern> getMatches() const { return matches; }
  const MatchedPattern *getSeedMatch() const {
    return matches.empty() ? nullptr : &matches.front();
  }
};

/// Manages a collection of cuts for a single logic node using priority cuts
/// algorithm.
///
/// Each node in the combinational logic network can have multiple cuts
/// representing different ways to group it with surrounding logic. The CutSet
/// manages these cuts and selects the best one based on the optimization
/// strategy (area or timing).
///
/// The priority cuts algorithm maintains a bounded set of the most promising
/// cuts to avoid exponential explosion while ensuring good optimization
/// results.
class CutSet {
private:
  llvm::SmallVector<Cut *, 12> cuts; ///< Collection of cuts for this node
  const Cut *seedCut = nullptr;
  bool isFrozen = false; ///< Whether cut set is finalized

public:
  /// Get the seed cut selected during enumeration.
  const Cut *getSeedCut() const { return seedCut; }

  /// Finalize the cut set by removing duplicates and selecting the best
  /// pattern.
  void finalize(
      const CutRewriterOptions &options,
      llvm::function_ref<SmallVector<MatchedPattern, 1>(const Cut &)> matchCut,
      const LogicNetwork &logicNetwork);

  /// Get the number of cuts in this set.
  unsigned size() const;

  /// Add a new cut to this set using bump allocator.
  /// NOTE: The cut set must not be frozen
  void addCut(Cut *cut);

  /// Get read-only access to all cuts in this set.
  ArrayRef<Cut *> getCuts() const;
};

/// Ordering hook for retaining a cut under an additional optimization view.
/// Return true when the first cut should rank before the second cut.
using CutComparator = std::function<bool(const Cut &, const Cut &)>;

/// A secondary cut ranking and the number of distinct candidates it may
/// reserve. The primary ranking always retains at least one candidate.
struct AdditionalCutRanking {
  CutComparator comparator;
  unsigned maxCuts = 1;
};

/// Compare matched cuts by area flow, then timing and cut size.
bool compareCutsByAreaFlow(const Cut &lhs, const Cut &rhs);

/// Compare matched cuts by local area, then timing and cut size.
bool compareCutsByArea(const Cut &lhs, const Cut &rhs);

enum class CutRecovery { AreaFlow, ExactArea, FanoutWindow };

struct CutRecoveryRound {
  CutRecovery kind;
  /// Compare the resulting cover against the best feasible cover so far.
  bool checkpoint = true;
};

/// Shared phase adapter for technology mapping. The module must implement NOT.
struct CutPhaseAdapter {
  Operation *module;
  double area;
  DelayType delay;
};

/// Configuration options for the cut-based rewriting algorithm.
///
/// These options control various aspects of the rewriting process including
/// optimization strategy, resource limits, and algorithmic parameters.
struct CutRewriterOptions {
  /// Optimization strategy (area vs. timing).
  OptimizationStrategy strategy;

  /// Maximum number of inputs allowed for any cut.
  /// Larger cuts provide more optimization opportunities but increase
  /// computational complexity exponentially.
  unsigned maxCutInputSize;

  /// Maximum number of cuts to maintain per logic node.
  /// This bounds non-trivial cuts; the trivial cut is retained separately.
  unsigned maxCutSizePerRoot;

  /// Optional retention order. The strategy still selects and retains the seed.
  CutComparator cutRanking;

  /// Additional ranking views that reserve cuts in the bounded set. This
  /// allows a mapper to preserve candidates that are promising for a later
  /// optimization phase even when the primary seed ranking differs.
  SmallVector<AdditionalCutRanking, 1> additionalCutRankings;

  /// Independent budget for implementations of the same retained cut.
  unsigned maxMatchesPerCut = 1;

  /// Default recovery schedule, including the points where covers compete.
  SmallVector<CutRecoveryRound, 7> recoveryRounds{
      {CutRecovery::AreaFlow, false}, {CutRecovery::ExactArea},
      {CutRecovery::AreaFlow, false}, {CutRecovery::ExactArea},
      {CutRecovery::ExactArea},       {CutRecovery::ExactArea},
      {CutRecovery::ExactArea}};

  /// Explicit limits on observed values. Other outputs use the worst arrival
  /// of the seed cover throughout recovery.
  ArrayRef<std::pair<Value, DelayType>> outputRequiredTimes;

  /// Enable native phase costing and shared inverter emission.
  std::optional<CutPhaseAdapter> phaseAdapter;

  /// Maximum windows evaluated by a fanout-window recovery round.
  unsigned maxFanoutWindows = 16;

  /// Fail if there is a root operation that has no matching pattern.
  bool allowNoMatch = false;

  /// Put arrival times to rewritten operations.
  bool attachDebugTiming = false;

  /// Run priority cuts enumeration and dump the cut sets.
  bool testPriorityCuts = false;

  /// Optional lookup table used to accelerate 4-input NPN canonicalization.
  const NPNTable *npnTable = nullptr;
};

//===----------------------------------------------------------------------===//
// Cut Enumeration Engine
//===----------------------------------------------------------------------===//

struct CutEnumeratorStats {
  uint64_t numCutsCreated = 0;
  uint64_t numCutSetsCreated = 0;
  uint64_t numCutsRewritten = 0;
};

template <typename T>
class TrackedSpecificBumpPtrAllocator {
public:
  explicit TrackedSpecificBumpPtrAllocator(uint64_t &allocationCount)
      : allocationCount(allocationCount) {}

  template <typename... Args>
  T *create(Args &&...args) {
    ++allocationCount;
    return new (allocator.Allocate()) T(std::forward<Args>(args)...);
  }

  void DestroyAll() { allocator.DestroyAll(); }

private:
  llvm::SpecificBumpPtrAllocator<T> allocator;
  uint64_t &allocationCount;
};
/// Cut enumeration engine for combinational logic networks.
///
/// The CutEnumerator is responsible for generating cuts for each node in a
/// combinational logic network. It uses a priority cuts algorithm to maintain a
/// bounded set of promising cuts while avoiding exponential explosion.
///
/// The enumeration process works by:
/// 1. Visiting nodes in topological order
/// 2. For each node, combining cuts from its inputs
/// 3. Matching generated cuts against available patterns
/// 4. Maintaining only the most promising cuts per node
class CutEnumerator {
public:
  /// Constructor for cut enumerator.
  explicit CutEnumerator(const CutRewriterOptions &options);

  /// Enumerate cuts for all nodes in the given module.
  ///
  /// This is the main entry point that orchestrates the cut enumeration
  /// process. It visits all operations in the module and generates cuts
  /// for combinational logic operations.
  LogicalResult enumerateCuts(
      Operation *topOp,
      llvm::function_ref<SmallVector<MatchedPattern, 1>(const Cut &)> matchCut);

  /// Create a new cut set for an index.
  /// The index must not already have a cut set.
  CutSet *createNewCutSet(uint32_t index);

  /// Get the cut set for a specific index.
  /// If not found, it means no cuts have been generated for this value yet.
  /// In that case return a trivial cut set.
  const CutSet *getCutSet(uint32_t index);

  /// Clear all cut sets and reset the enumerator.
  void clear();

  /// Get the cut rewriter options used for this enumeration.
  const CutRewriterOptions &getOptions() const { return options; }

  /// Record that one cut was successfully rewritten.
  void noteCutRewritten() { ++stats.numCutsRewritten; }

  void dump() const;

  /// Get cut sets (indexed by LogicNetwork index).
  const llvm::DenseMap<uint32_t, CutSet *> &getCutSets() const {
    return cutSets;
  }

  /// Get the processing order.
  ArrayRef<uint32_t> getProcessingOrder() const { return processingOrder; }

private:
  /// Visit a combinational logic operation and generate cuts.
  /// This handles the core cut enumeration logic for operations
  /// like AND, OR, XOR, etc.
  LogicalResult visitLogicOp(uint32_t nodeIndex);

  /// Maps indices to their associated cut sets.
  /// CutSets are allocated from the bump allocator.
  llvm::DenseMap<uint32_t, CutSet *> cutSets;

  /// Statistics for cut enumeration and rewriting.
  CutEnumeratorStats stats;

  /// Typed bump allocators for fast allocation with destructors.
  TrackedSpecificBumpPtrAllocator<Cut> cutAllocator;
  TrackedSpecificBumpPtrAllocator<CutSet> cutSetAllocator;

  /// Indices in processing order.
  llvm::SmallVector<uint32_t> processingOrder;

  /// Configuration options for cut enumeration.
  const CutRewriterOptions &options;

  /// Function to match cuts against available patterns.
  /// Set during enumeration and used when finalizing cut sets.
  llvm::function_ref<SmallVector<MatchedPattern, 1>(const Cut &)> matchCut;

  /// Flat logic network representation used during enumeration/rewrite.
  LogicNetwork logicNetwork;

public:
  /// Get the logic network (read-only).
  const LogicNetwork &getLogicNetwork() const { return logicNetwork; }

  /// Get the logic network (mutable).
  LogicNetwork &getLogicNetwork() { return logicNetwork; }

  /// Get enumeration statistics.
  const CutEnumeratorStats &getStats() const { return stats; }
};

/// Base class for cut rewriting patterns used in combinational logic
/// optimization.
///
/// A CutRewritePattern represents a library component or optimization pattern
/// that can replace cuts in the combinational logic network. Each pattern
/// defines:
/// - How to recognize matching cuts and compute area/delay metrics
/// - How to transform/replace the matched cuts
///
/// Patterns can use truth table matching for efficient recognition or
/// implement custom matching logic for more complex cases.
struct CutRewritePattern {
  CutRewritePattern(mlir::MLIRContext *context) : context(context) {}
  /// Virtual destructor for base class.
  virtual ~CutRewritePattern() = default;

  /// Check if a cut matches this pattern and compute area/delay metrics.
  ///
  /// This method is called to determine if a cut can be replaced by this
  /// pattern. If the cut matches, it should return a MatchResult containing
  /// the area, per-input delays, and optional implementation for this cut.
  ///
  /// If useTruthTableMatcher() returns true, this method is only called for
  /// cuts with matching canonical truth tables, and binding describes how the
  /// pattern pins map to the cut. The pattern must account for any phase
  /// changes in its implementation and costs, or reject the match.
  /// Non-truth-table patterns receive identity bindings.
  virtual std::optional<MatchResult>
  match(CutEnumerator &enumerator, const Cut &cut,
        const MatchBinding &binding) const = 0;

  /// Specify truth tables that this pattern can match.
  ///
  /// If this method returns true, the pattern matcher will use truth table
  /// comparison for efficient pre-filtering. Only cuts with matching truth
  /// tables will be passed to the match() method. If it returns false, the
  /// pattern will be checked against all cuts regardless of their truth tables.
  /// This is useful for patterns that match regardless of their truth tables,
  /// such as LUT-based patterns.
  virtual bool
  useTruthTableMatcher(SmallVectorImpl<NPNClass> &matchingNPNClasses) const;

  /// Return a new operation that replaces the matched cut.
  ///
  /// Unlike MLIR's RewritePattern framework which allows arbitrary in-place
  /// modifications, this method creates a new operation to replace the matched
  /// cut rather than modifying existing operations. This constraint exists
  /// because the cut enumerator maintains references to operations throughout
  /// the circuit, making it safe to only replace the root operation of each
  /// cut while preserving all other operations unchanged.
  virtual FailureOr<Operation *>
  rewrite(mlir::OpBuilder &builder, CutEnumerator &enumerator, const Cut &cut,
          const MatchedPattern &matched) const = 0;

  /// Get the number of outputs this pattern produces.
  virtual unsigned getNumOutputs() const = 0;

  /// Get the name of this pattern. Used for debugging.
  virtual StringRef getPatternName() const { return "<unnamed>"; }

  /// Get location for this pattern(optional).
  virtual LocationAttr getLoc() const { return mlir::UnknownLoc::get(context); }

  mlir::MLIRContext *getContext() const { return context; }

private:
  mlir::MLIRContext *context;
};

/// Manages a collection of rewriting patterns for combinational logic
/// optimization.
///
/// This class organizes and provides efficient access to rewriting patterns
/// used during cut-based optimization. It maintains:
/// - A collection of all available patterns
/// - Fast lookup tables for truth table-based matching
/// - Separation of truth table vs. custom matching patterns
///
/// The pattern set is used by the CutRewriter to find suitable replacements
/// for cuts in the combinational logic network.
class CutRewritePatternSet {
public:
  /// Constructor that takes ownership of the provided patterns.
  ///
  /// During construction, patterns are analyzed and organized for efficient
  /// lookup. Truth table matchers are indexed by their NPN canonical forms.
  CutRewritePatternSet(
      llvm::SmallVector<std::unique_ptr<CutRewritePattern>, 4> patterns);

private:
  /// Owned collection of all rewriting patterns.
  llvm::SmallVector<std::unique_ptr<CutRewritePattern>, 4> patterns;

  /// Fast lookup table mapping NPN canonical forms to matching patterns.
  /// Each entry maps a truth table and input size to patterns that can handle
  /// it.
  DenseMap<std::pair<APInt, unsigned>,
           SmallVector<std::pair<NPNClass, const CutRewritePattern *>>>
      npnToPatternMap;

  /// Patterns that use custom matching logic instead of NPN lookup.
  /// These patterns are checked against every cut.
  SmallVector<const CutRewritePattern *, 4> nonNPNPatterns;

  /// CutRewriter needs access to internal data structures for pattern matching.
  friend class CutRewriter;
};

/// Main cut-based rewriting algorithm for combinational logic optimization.
///
/// The CutRewriter implements a cut-based rewriting algorithm that:
/// 1. Enumerates cuts in the combinational logic network using a priority cuts
/// algorithm
/// 2. Matches cuts against available rewriting patterns
/// 3. Selects optimal patterns based on area or timing objectives
/// 4. Rewrites the circuit using the selected patterns
///
/// The algorithm processes the network in topological order, building up cut
/// sets for each node and selecting the best implementation based on the
/// specified optimization strategy.
///
/// Usage example:
/// ```cpp
/// CutRewriterOptions options;
/// options.strategy = OptimizationStrategy::Area;
/// options.maxCutInputSize = 4;
/// options.maxCutSizePerRoot = 8;
///
/// CutRewritePatternSet patterns(std::move(optimizationPatterns));
/// CutRewriter rewriter(module, options, patterns);
///
/// if (failed(rewriter.run())) {
///   // Handle rewriting failure
/// }
/// ```
class CutRewriter {
public:
  /// Constructor for the cut rewriter.
  CutRewriter(const CutRewriterOptions &options, CutRewritePatternSet &patterns)
      : options(options), patterns(patterns), cutEnumerator(options) {}

  /// Execute the complete cut-based rewriting algorithm.
  ///
  /// This method orchestrates the entire rewriting process:
  /// 1. Enumerate cuts for all nodes in the combinational logic
  /// 2. Match cuts against available patterns
  /// 3. Select optimal patterns based on strategy
  /// 4. Rewrite the circuit with selected patterns
  LogicalResult run(Operation *topOp);

  const CutEnumeratorStats &getStats() const {
    return cutEnumerator.getStats();
  }

private:
  /// Enumerate cuts for all nodes in the given module.
  /// Note: This preserves module boundaries and does not perform
  /// rewriting across the hierarchy.
  LogicalResult enumerateCuts(Operation *topOp);

  /// Find patterns that match a cut's truth table.
  ArrayRef<std::pair<NPNClass, const CutRewritePattern *>>
  getMatchingPatternsFromTruthTable(const Cut &cut) const;

  /// Match a cut against available patterns and compute arrival time.
  SmallVector<MatchedPattern, 1> patternMatchCut(const Cut &cut);

  /// Perform the actual circuit rewriting using selected patterns.
  LogicalResult runBottomUpRewrite(Operation *topOp, const CutCover &cover);
  LogicalResult rewriteNativeCover(Operation *topOp, const CutCover &cover);

  /// Configuration options
  const CutRewriterOptions &options;

  /// Available rewriting patterns
  const CutRewritePatternSet &patterns;

  CutEnumerator cutEnumerator;
};

} // namespace synth
} // namespace circt

#endif // CIRCT_DIALECT_SYNTH_TRANSFORMS_CUT_REWRITER_H
