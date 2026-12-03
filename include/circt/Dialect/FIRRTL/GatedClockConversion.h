//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_FIRRTL_GATEDCLOCKCONVERSION_H
#define CIRCT_DIALECT_FIRRTL_GATEDCLOCKCONVERSION_H

#include "circt/Dialect/FIRRTL/FIRRTLInstanceGraph.h"
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "mlir/IR/Dominance.h"
#include "llvm/ADT/MapVector.h"

namespace circt {
namespace firrtl {

//===----------------------------------------------------------------------===//
// GatedClockConversion
//===----------------------------------------------------------------------===//

/// How the destination of a `ClockEdge` is derived from its source.
enum class EdgeKind {
  /// The destination is the output of a clock gate whose input is the source.
  Gate,
  /// The destination is an input port of a module, and the source drives it
  /// at an instance.
  InstanceIn,
  /// The destination is an output of an instance, and the source is the
  /// matching output port inside the instantiated module.
  InstanceOut
};

/// A clock flow graph edge. Both ends are driver-normal: wires, nodes and
/// clock casts are already looked through. `op` is the gate, or the instance;
/// an `InstanceIn` edge may come from an `instance_choice`, which
/// `checkSelection()` rejects if the port needs a pair.
struct ClockEdge {
  Value dst;
  Operation *op;
  EdgeKind kind;

  /// The gate of a `Gate` edge.
  ClockGateIntrinsicOp gate() const { return cast<ClockGateIntrinsicOp>(op); }
};

/// Sink gated-clock enables into ops across module boundaries.
///
/// Every clock gets a (base clock, enable) pair; a module port carrying a
/// gated clock gets a (base, enable) port pair. Each root is then clocked by
/// its base clock, with the enable sunk into it. A port pair for port `p` is
/// named `_gatedClock_baseClock_p` and `_gatedClock_enable_p`, with a suffix
/// if a port of that name exists, and takes the location of `p`.
///
/// Only analysis can fail, and it runs before any mutation. Ports are inserted
/// before any pair is computed, so no stored value is invalidated later.
///
/// Preconditions: run after `firrtl-expand-whens`, so every clock net and
/// register has a single driver, after `firrtl-lower-types`, so registers are
/// ground-typed, and after `firrtl-infer-resets`, so every reset is known to be
/// sync or async. The circuit must also have no clock loops, which
/// `firrtl-check-comb-loops` rejects; this utility does not check for them.
///
/// Public modules keep their interface: their ports are base clocks, so a gate
/// driving one is left in place.
///
/// NOT thread-safe: port insertion mutates module signatures globally.
class GatedClockConversion {
public:
  explicit GatedClockConversion(InstanceGraph &ig) : ig(ig) {}

  /// Fails if `op` is not a supported root, or is a register that is not
  /// ground-typed, has an uninferred reset, or does not have exactly one
  /// connect to sink an enable into.
  LogicalResult addRoot(Operation *op);

  /// Converts the added roots. All state, including the roots, is cleared on
  /// return, whether or not it succeeds.
  LogicalResult run();

  /// Prints the clock flow graph and the base clocks to `llvm::dbgs()`.
  void dump() const;

  /// Must-alias analysis over every clock of the circuit, valid right after a
  /// successful `run()`.
  ///
  /// Two values alias iff they are provably driven by the same base clock. A
  /// gate aliases its input, and an appended base port aliases the port it
  /// shadows. Muxes, `clock_div` and `clock_inv` start new base clocks, but the
  /// `clock_inv`s of aliased clocks alias each other. Values of a module that
  /// alias do so in every instance of it. A public module may also be
  /// instantiated outside the circuit, so its ports never alias values of its
  /// callers, and its input ports are base clocks. `false` means "not proven
  /// equal", never "proven different".
  class ClockAliasAnalysis {
  public:
    /// Whether `a` and `b` are provably driven by the same base clock.
    bool alias(Value a, Value b) const {
      if (a == b)
        return true;
      unsigned na = lookup(a), nb = lookup(b);
      return na != kNoNode && nb != kNoNode && find(na) == find(nb);
    }
    /// Whether `v` is a clock in the analysis. An untracked value aliases only
    /// itself.
    bool isTracked(Value v) const { return nodeOf.contains(v); }
    /// Null if untracked.
    Value getRepresentative(Value v) const;
    /// Null if the class has no base clock, e.g. a port that different
    /// instances drive with different clocks.
    Value getBaseClock(Value v) const;
    /// Empty if untracked.
    SmallVector<Value> aliasSet(Value v) const;
    /// `v`, a clock of the module `inst` instantiates, as seen at `inst`: the
    /// result for a port that `v` aliases, or `v` if it aliases no port.
    Value atInstance(Value v, InstanceOp inst) const;
    /// Prints one `clock-alias-class: base=... members=[...]` line per class,
    /// sorted, so the output is deterministic.
    void print(llvm::raw_ostream &os) const;

  private:
    friend class GatedClockConversion;

    /// The node index of an untracked value.
    static constexpr unsigned kNoNode = ~0u;

    /// A union-find node for one tracked clock.
    struct Node {
      Value value;
      /// The parent node. A class root is its own parent.
      unsigned parent;
    };

    /// `shadowPairs` relate the appended base ports to the ports they shadow,
    /// which the IR alone does not when callers disagree.
    void build(InstanceGraph &ig,
               ArrayRef<std::pair<Value, Value>> shadowPairs);

    unsigned lookup(Value v) const { return nodeOf.lookup_or(v, kNoNode); }
    /// Returns the root of `node`'s class without modifying the analysis, so
    /// that the const queries are safe to call concurrently.
    unsigned find(unsigned node) const;
    /// Like `find`, but compresses the path. Only for use while building.
    unsigned findAndCompress(unsigned node);
    /// Points every node directly at its class root.
    void compress();
    /// Returns the node of `v`, adding it in a class of its own if it is
    /// untracked.
    unsigned track(Value v);
    /// Tracks `a` and `b` and merges their classes. Returns whether two classes
    /// were merged. A null value merges nothing.
    bool unionClocks(Value a, Value b);
    /// Merges the classes of nodes `a` and `b`, the smaller into the larger.
    /// Returns whether they were in different classes.
    bool unionNodes(unsigned a, unsigned b);
    /// Merges classes across instance boundaries until a fixed point is
    /// reached. A port of a private module with one instance joins the
    /// matching instance result. An input port of a private module joins its
    /// callers' class if every instance drives it with aliased clocks. Two
    /// child ports that alias, unless both are inputs, make the matching
    /// results alias at every instance.
    void closeOverInstances(InstanceGraph &ig);
    /// Aliases the results of inverters of aliased clocks. Returns whether any
    /// classes were merged.
    bool mergeInverters(ArrayRef<ClockInverterIntrinsicOp> inverters);
    /// Makes each clock in `baseClks` the base clock of its class, unless the
    /// class already has one. The first clock of a class in `baseClks` wins.
    void setBaseClocks(ArrayRef<Value> baseClks);
    /// Removes all classes.
    void clear();

    /// The union-find forest, indexed by node.
    SmallVector<Node> nodes;
    /// The node of each tracked clock.
    DenseMap<Value, unsigned> nodeOf;
    /// The member nodes of each class, keyed by class root.
    DenseMap<unsigned, SmallVector<unsigned>> members;
    /// The base clock of each class that has one, keyed by class root.
    DenseMap<unsigned, Value> classBaseClock;
  };

  /// Whether the clock aliases of the last `run()` are available. They are not
  /// after a failed or empty `run()`, or once a new root has been added.
  bool hasClockAliases() const { return aliasesBuilt; }
  /// The clock aliases built by the last successful `run()`. Requires
  /// `hasClockAliases()`.
  const ClockAliasAnalysis &getClockAliases() const {
    assert(aliasesBuilt && "clock aliases are built by a successful run()");
    return aliases;
  }

private:
  /// An op to clock by its base clock, with the enable of its clock sunk into
  /// it.
  struct Root {
    Operation *op;
    /// The clock operand of `op`.
    Value clock;
    /// `clockDriver(clock)`, set by `analyze()`.
    Value key = {};
    /// The single write of a register, which the enable is sunk into.
    FConnectLike dataWrite = {};
  };

  /// (base clock, enable); a null enable means ungated.
  using ClockPair = std::pair<Value, Value>;

  /// A (base clock, enable) port pair appended to a module to carry a gated
  /// clock across its boundary in place of the port it shadows.
  struct PortPair {
    /// The direction of the shadowed port, and of the pair.
    Direction dir;
    /// The indices of the appended ports, set by `insertPorts()`.
    unsigned baseIdx = 0, enIdx = 0;
    /// Output pairs are driven once for all instances.
    bool driven = false;
  };

  /// A module and the index of the clock port a `PortPair` shadows.
  using PortKey = std::pair<FModuleOp, unsigned>;

  /// Builds the clock flow graph by tracing back from the roots, filling
  /// `srcToDstClocks` and `baseClks` and setting each root's `key`. Fails if a
  /// clock on the way is undriven. Does not mutate the IR.
  LogicalResult analyze();
  /// Fills `gated` and `portPairs` in one walk. Returns the clocks to
  /// materialize, in first-discovery order.
  SmallVector<Value> markGatedAndSelectPortPairs();
  /// Rejects port pairs on modules with non-`InstanceOp` uses. This is the only
  /// check for them, so each such use is reported once.
  LogicalResult checkSelection();
  /// Appends the selected port pairs to their modules, and re-creates every
  /// instance of those modules with the new ports, recording the clones in
  /// `instClones`.
  void insertPorts();
  /// Computes `pairs` for every clock in `order` and drives the port pairs on
  /// the way. Each clock in `order` must come after the clock it is derived
  /// from.
  void materialize(ArrayRef<Value> order);
  /// Rewrites every root on a gated clock with `rewriteRoot()`.
  void rewriteRoots();
  /// Builds `aliases` over the converted circuit.
  void buildClockAliases();
  /// Clears all per-run state. The clock aliases are kept.
  void clear();

  // The helpers below build with `builder`. Each sets its own insertion point
  // and restores the caller's before returning.

  /// Clocks `root` by `baseClk` and sinks `enable` into it. The enable is
  /// anded into a force or release predicate, or into a gate's enables. For a
  /// register, it is muxed into the write and anded into a sync reset.
  void rewriteRoot(OpBuilder &builder, const Root &root, Value baseClk,
                   Value enable);
  /// The enable of `gate`, ored with its test enable if it has one.
  Value gateEnableOf(OpBuilder &builder, ClockGateIntrinsicOp gate);
  /// `upstream & gateEn`, built right before `gate`. `gateEn` must dominate
  /// `gate`.
  Value andEnables(OpBuilder &builder, Value upstream, Value gateEn,
                   ClockGateIntrinsicOp gate);
  /// A `uint<1>` constant 1 at the top of `mod`'s body, created once per
  /// module.
  Value getOrCreateConstU1One(OpBuilder &builder, FModuleOp mod);
  /// A null `en` drives a constant 1.
  void drivePair(OpBuilder &builder, Location loc, Value dstClk, Value dstEn,
                 Value clk, Value en);
  /// `v`, or a bounce wire carrying it if `v` does not dominate `user`.
  Value bounceValue(OpBuilder &builder, Operation *user, Value v);
  /// `v`, or a bounce wire carrying it if `v` is not visible at the end of
  /// `block`.
  Value bounceValueToBlockEnd(OpBuilder &builder, Block *block, Value v);
  /// Maps a value from before `insertPorts()` to the value it stands for now.
  Value live(Value v) const;
  /// Maps an instance from before `insertPorts()` to its clone, if it has one.
  Operation *liveInstance(Operation *inst) const {
    auto *clone = instClones.lookup(inst);
    return clone ? clone : inst;
  }

  /// The circuit's instance graph, kept up to date as instances are
  /// re-created.
  InstanceGraph &ig;

  /// The roots added since the last `run()`.
  SmallVector<Root> roots;

  /// The clock flow graph built by `analyze()`: each driver-normal clock,
  /// mapped to the edges to the clocks derived from it.
  DenseMap<Value, SmallVector<ClockEdge>> srcToDstClocks;

  /// The clocks found by `analyze()` that are not derived from another clock,
  /// the sources of the clock flow graph.
  SmallVector<Value> baseClks;

  /// Every clock reachable from a base clock, mapped to whether it is gated.
  DenseMap<Value, bool> gated;

  /// The port pairs to add, chosen by `markGatedAndSelectPortPairs()`. A
  /// `MapVector`, so ports are inserted in a deterministic order.
  llvm::MapVector<PortKey, PortPair> portPairs;

  /// Keyed by pre-`insertPorts()` values; the pairs themselves are live.
  DenseMap<Value, ClockPair> pairs;

  /// The constant from `getOrCreateConstU1One()`, per module.
  DenseMap<FModuleOp, Value> constU1Cache;

  /// Each instance re-created by `insertPorts()`, mapped to its clone.
  DenseMap<Operation *, Operation *> instClones;

  /// Erased last: they are the keys of `pairs`.
  SmallVector<InstanceOp> deadInstances;

  /// A value mapped to the bounce wire that carries it to earlier users.
  DenseMap<Value, Value> bounceWires;

  /// The dominance queries of `bounceValue()`. Invalidated by `clear()`.
  mlir::DominanceInfo domInfo;

  /// The context of the roots, set by `run()`.
  MLIRContext *context;

  /// `!firrtl.clock` and `!firrtl.uint<1>`, set by `run()`.
  Type clockType, u1Type;

  /// The clock aliases of the last successful `run()`.
  ClockAliasAnalysis aliases;
  /// Whether `aliases` is valid. Cleared by `addRoot()` and `run()`.
  bool aliasesBuilt = false;
};

} // namespace firrtl
} // namespace circt

#endif // CIRCT_DIALECT_FIRRTL_GATEDCLOCKCONVERSION_H
