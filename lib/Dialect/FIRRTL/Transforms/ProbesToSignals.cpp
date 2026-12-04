//===- ProbesToSignals.cpp - Probes to Signals ----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the ProbesToSignals pass.  This pass replaces probes with
// signals of the same type.  This is not considered a lowering but a
// behavior-changing transformation that may break ABI compatibility anywhere
// probes are used relevant to ABI.
//
// Force/release on RWProbes is synthesized per target. Forceable probe ports
// gain an appended input carrying the force control:
//
//   probe<T>              -> T
//   rwprobe<T>, port `p`  -> out `p`: T, plus
//                            in `p_force_ctrl`:
//                              { forceActive, releaseActive, forcedValue, clk }
//
// Control ports are appended, preserving original port indices.
//
// Only the event is sampled; the winning force's RHS stays live, matching
// Verilog `force a = v`. Overrides are injected on redirectable reads so the
// target remains single-driven. Multiple probe ports share one target state
// machine; later ports have priority, and local control has priority over port
// control.
//
// Priority differs from native force/release, where the last force executed
// wins:
// * Local accesses to one target, including through different probe wires or
//   aliases, are prioritized by source order (later wins), matching native.
// * Aliased ports: when several RWProbe ports of one module resolve to the same
//   target, forces made through them are prioritized by port order (later port
//   wins), not by source order in the parent, because a parent cannot know
//   which ports alias (see `collectExportedTargets`).
// * Local control in the target's module wins over any port control,
//   regardless of source order.
//
// Timing differs from native force/release: the event is sampled at the clock
// edge and the override is visible from the next cycle. Native blocking
// force/release are visible immediately to later statements in the same always
// block, so such reads can differ.
//
// Because the target is never driven, source-flow targets (nodes, input ports)
// are forceable. Output ports are rejected: the instantiating module also reads
// them, and the override cannot reach those reads.
//
// Forcing a clock is rejected, as is a public forceable probe port of a clock.
//
// Gated clocks are converted first so synthesized state uses a free-running
// clock. All accesses to one target, including through aliased ports, must be
// in one clock domain. A parent drives that clock on every aliased port, even
// ports it does not force.
//
// Pre-requisites for complete conversion:
// * LowerOpenAggs
//   - Simplifies this pass, Probes are always separate.
// * ExpandWhens
//   - ref.define is "static single connect", and FIRRTL does not have
//     an equivalent for hardware connections.  As a result, probes sent out
//     from under a "when" cannot be represented currently.
//
// Suggested:
// * Inference passes, especially width inference.  Probes infer slightly
//   differently than non-probes do (must have same width along the chain).
//
// Colored probes are not supported.
// Specialize layers on or off to remove colored probes first.
//
// Debug ports on FIRRTL memories are not currently supported,
// but CHIRRTL debug ports are handled.
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/FIRRTL/CHIRRTLDialect.h"
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "circt/Dialect/FIRRTL/FIRRTLTypes.h"
#include "circt/Dialect/FIRRTL/FIRRTLUtils.h"
#include "circt/Dialect/FIRRTL/FIRRTLVisitors.h"
#include "circt/Dialect/FIRRTL/GatedClockConversion.h"
#include "circt/Dialect/FIRRTL/Passes.h"
#include "circt/Dialect/HW/InnerSymbolTable.h"
#include "circt/Support/Debug.h"
#include "circt/Support/Namespace.h"
#include "mlir/IR/Threading.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

#define DEBUG_TYPE "firrtl-probes-to-signals"

namespace circt {
namespace firrtl {
#define GEN_PASS_DEF_PROBESTOSIGNALS
#include "circt/Dialect/FIRRTL/Passes.h.inc"
} // namespace firrtl
} // namespace circt

using namespace circt;
using namespace firrtl;

//===----------------------------------------------------------------------===//
// Probes to Signals
//===----------------------------------------------------------------------===//

namespace {

/// One `ref.force` or `ref.release`, recorded during the body walk and
/// synthesized into control logic once the module has been visited.
struct ForceReleaseAccess {
  /// The original force or release op, used for locations and diagnostics.
  Operation *op;
  /// The condition under which the access takes effect.
  Value predicate;
  /// The value to force; null for a release.
  Value forceValue;
  /// The clock on which the access is sampled.
  Value clock;

  /// Return true if this is a force, false if it is a release.
  bool isForce() const { return forceValue != nullptr; }
};

/// The control signals of one force source. A null field means that local
/// control is absent.
struct CtrlGroup {
  /// `UInt<1>` that is high when a force takes effect.
  Value forceActive;
  /// `UInt<1>` that is high when a release takes effect.
  Value releaseActive;
  /// The value of the winning force; may be null for release-only control.
  Value forcedValue;
};

/// Reduced control and its clock.
struct ForceCtrl {
  /// The reduced control signals.
  CtrlGroup group;
  /// The clock that samples `group`.
  Value clk;
};

/// For modules exporting one target through several forceable probe ports,
/// the lowest port exporting the same target, indexed by port number.
using PortAliasLeaders = DenseMap<StringAttr, SmallVector<unsigned>>;

class ProbeVisitor : public FIRRTLVisitor<ProbeVisitor, LogicalResult> {
public:
  /// Field names of the force-control bundle. They are part of the ABI between
  /// a module and its instances; see `createForceCtrlBundleType`.
  static constexpr StringRef forceActiveName = "forceActive";
  /// See `forceActiveName`.
  static constexpr StringRef releaseActiveName = "releaseActive";
  /// See `forceActiveName`.
  static constexpr StringRef forcedValueName = "forcedValue";
  /// See `forceActiveName`.
  static constexpr StringRef clockName = "clk";

  ProbeVisitor(hw::InnerRefNamespace &irn,
               const PortAliasLeaders &portAliasLeaders)
      : irn(irn), portAliasLeaders(portAliasLeaders) {}

  /// Entrypoint.
  LogicalResult visit(FModuleLike mod);

  using FIRRTLVisitor<ProbeVisitor, LogicalResult>::visitDecl;
  using FIRRTLVisitor<ProbeVisitor, LogicalResult>::visitExpr;
  using FIRRTLVisitor<ProbeVisitor, LogicalResult>::visitStmt;

  //===--------------------------------------------------------------------===//
  // Type conversion
  //===--------------------------------------------------------------------===//

  /// Return the converted type, null if same, failure on error.
  static FailureOr<Type> convertType(Type type, Location loc) {
    auto err = [type, loc](const Twine &message) {
      return mlir::emitError(loc, message) << ", cannot convert type " << type;
    };
    if (isa<OpenBundleType, OpenVectorType>(type))
      return err("open aggregates not supported");

    auto refType = dyn_cast<RefType>(type);
    if (!refType)
      return Type();

    if (refType.getLayer())
      return err("layer-colored probes not supported");

    // Otherwise, this maps to the probed type.
    return refType.getType();
  }

  /// Return "target" type, or failure on error.
  static FailureOr<Type> mapType(Type type, Location loc) {
    auto newType = convertType(type, loc);
    if (failed(newType))
      return failure();
    return *newType ? *newType : type;
  }

  /// Map a range of types, return if changes needed.
  template <typename R>
  static FailureOr<bool> mapRange(R &&range, Location loc,
                                  SmallVectorImpl<Type> &newTypes) {
    newTypes.reserve(llvm::size(range));

    bool anyConverted = false;
    for (auto type : range) {
      auto conv = mapType(type, loc);
      if (failed(conv))
        return failure();
      newTypes.emplace_back(*conv);
      anyConverted |= *conv != type;
    }
    return anyConverted;
  }

  // CHIRRTL
  LogicalResult visitMemoryDebugPortOp(chirrtl::MemoryDebugPortOp op);

  // Visitors

  LogicalResult visitInvalidOp(Operation *op) {
    if (auto dbgPortOp = dyn_cast<chirrtl::MemoryDebugPortOp>(op))
      return visitMemoryDebugPortOp(dbgPortOp);

    return visitUnhandledOp(op);
  }
  LogicalResult visitUnhandledOp(Operation *op);

  /// Check declarations specifically before forwarding to unhandled.
  LogicalResult visitUnhandledDecl(Operation *op) {
    // Check for and handle active forceable declarations.
    if (auto fop = dyn_cast<Forceable>(op); fop && fop.isForceable())
      return visitActiveForceableDecl(fop);
    return visitUnhandledOp(op);
  }

  // Declarations

  LogicalResult visitDecl(MemOp op);
  LogicalResult visitDecl(WireOp op);
  LogicalResult visitActiveForceableDecl(Forceable fop);

  LogicalResult visitInstanceLike(FInstanceLike oldInst);
  LogicalResult visitDecl(InstanceOp op) { return visitInstanceLike(op); }
  LogicalResult visitDecl(InstanceChoiceOp op) { return visitInstanceLike(op); }

  // Probe operations.

  LogicalResult visitExpr(RWProbeOp op);
  LogicalResult visitExpr(RefCastOp op);
  LogicalResult visitExpr(RefResolveOp op);
  LogicalResult visitExpr(RefSendOp op);
  LogicalResult visitExpr(RefSubOp op);

  LogicalResult visitStmt(RefDefineOp op);

  /// Collect force and release operations for later synthesis.
  LogicalResult visitStmt(RefForceOp op);
  LogicalResult visitStmt(RefReleaseOp op);

  /// The `_initial` forms are unsupported.
  LogicalResult visitStmt(RefForceInitialOp op) {
    return op.emitError("force_initial not supported");
  }
  LogicalResult visitStmt(RefReleaseInitialOp op) {
    return op.emitError("release_initial not supported");
  }

private:
  /// Map from probe-typed Value's to their non-probe equivalent.
  DenseMap<Value, Value> probeToHWMap;

  /// Exported probe port, recorded before its argument type is rewritten.
  struct ExportedTarget {
    /// The probe that the port is defined from.
    Value probeSrc;
    /// The `ref.define` that exports the probe through the port.
    RefDefineOp define;
  };
  /// Exported target of each probe port argument, keyed by the original
  /// (probe-typed) block argument.
  DenseMap<Value, ExportedTarget> exportedTargets;

  /// Probe paths through which force control cannot be routed.
  DenseMap<Value, Operation *> unsupportedForceDests;

  /// Probes joined by `ref.define` and identity `ref.cast`.
  llvm::EquivalenceClasses<Value> probeAliases;

  /// Force/release accesses by probe, resolved after the body walk.
  SmallVector<std::pair<Value, ForceReleaseAccess>> pendingAccesses;

  /// Forceable operations to demote.
  SmallVector<Forceable> forceables;

  /// Operations to delete.
  SmallVector<Operation *> toDelete;

  /// Inner-ref namespace for resolving inner refs.
  hw::InnerRefNamespace &irn;

  /// Aliased forceable probe ports of each module, read-only.
  const PortAliasLeaders &portAliasLeaders;

  /// Per-target force state, keyed by hardware value.
  struct TargetState {
    /// Local force/release accesses to the target, in source order.
    SmallVector<ForceReleaseAccess> accesses;
    /// For an instance result, the force-control input of the instance that
    /// this module drives; null for a local target.
    Value instanceCtrl;
    /// For an instance result whose port aliases other ports, the result of
    /// the lowest aliased port.
    Value aliasLeader;
    /// Force-control input ports of this module whose probe port exports the
    /// target, in ascending port order.
    SmallVector<Value, 1> inboundCtrls;
  };

  /// First-touch order makes emission deterministic.
  MapVector<Value, TargetState> targets;

  /// Reuse the first materialized value for each `ref.rwprobe` target.
  DenseMap<hw::InnerRefAttr, Value> rwProbeTargetCache;

  /// Record `data` as the hardware value of `target`, unless one is already
  /// recorded.
  void recordRWProbeTarget(hw::InnerRefAttr target, Value data) {
    rwProbeTargetCache.try_emplace(target, data);
  }

  Value resolveForceTarget(Value probe, Operation *&blocker);

  /// Return the hardware target of the force or release `access` through the
  /// probe `dest`. Emit an error at `access` and fail if it cannot be found.
  FailureOr<Value> resolveForceDest(Operation *access, Value dest);

  /// Add the force-control input of each forceable probe port to the
  /// `inboundCtrls` of the local target that the port exports.
  /// `rwProbePorts` pairs each port index with its control argument, in
  /// ascending port order. Fail if a target cannot be resolved.
  LogicalResult
  collectExportedTargets(FModuleLike mod, Block *block,
                         ArrayRef<std::pair<unsigned, Value>> rwProbePorts);

  /// Build the force control logic of every target in `mod`: drive the
  /// control inputs of instances, and build state machines for local targets.
  LogicalResult materializeForceControl(FModuleLike mod);

  /// Build the `forced` state register of the local target `data`, clocked by
  /// `in.clk`, and override the reads of `data` with the forced value while it
  /// is set. Fail if `data` is an output port. `body` is the body of the
  /// module enclosing `data`. The logic is created at the end of `body` at the
  /// location of `builder`; the insertion point of `builder` is preserved.
  LogicalResult buildStateMachineRegisters(ImplicitLocOpBuilder &builder,
                                           Block *body, Value data,
                                           const ForceCtrl &in);

  /// Override reads while leaving the target single-driven. Only ground types
  /// are supported. `body` is the body of the module enclosing `data`. The
  /// override is created at the location of `builder`: the observed wire next
  /// to `data`, and the mux at the end of `body`. The insertion point of
  /// `builder` is preserved.
  LogicalResult injectReadSideOverride(ImplicitLocOpBuilder &builder,
                                       Block *body, Value data, Value effForced,
                                       Value effValue);
};

} // end namespace

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

/// Return the module enclosing `value`, or null if there is none. Handles
/// block arguments of nested regions as well as module ports.
static FModuleOp getParentModule(Value value) {
  return value.getParentRegion()->getParentOfType<FModuleOp>();
}

/// Return true if the probed type of `refType` contains a clock.
static bool containsClock(RefType refType) {
  bool found = false;
  walkGroundTypes(refType.getType(), [&](uint64_t, FIRRTLBaseType leaf, bool) {
    found |= type_isa<ClockType>(leaf);
  });
  return found;
}

/// Return a subfield of `bundle` for the field named `fieldName`, which must
/// exist.
static Value getBundleField(ImplicitLocOpBuilder &builder, Value bundle,
                            StringRef fieldName) {
  auto bundleType = type_cast<BundleType>(bundle.getType());
  auto idx = bundleType.getElementIndex(fieldName);
  assert(idx && "field not found in bundle");
  return SubfieldOp::create(builder, bundle, *idx);
}

/// Build a `UInt<1>` constant at the builder's insertion point. Keep constants
/// local because control may be materialized in a nested region.
static Value getU1Const(ImplicitLocOpBuilder &builder, bool value) {
  return ConstantOp::create(builder, APSInt(APInt(1, value ? 1 : 0,
                                                  /*isSigned=*/false),
                                            /*isUnsigned=*/true));
}

/// Return the force-control bundle type for a target of type `probedType`:
/// `{forceActive: UInt<1>, releaseActive: UInt<1>, forcedValue: probedType,
/// clk: Clock}`.
static BundleType createForceCtrlBundleType(FIRRTLBaseType probedType) {
  auto *ctx = probedType.getContext();
  auto u1Type = UIntType::get(ctx, 1);
  auto clkType = ClockType::get(ctx);
  SmallVector<BundleType::BundleElement> elements = {
      {StringAttr::get(ctx, ProbeVisitor::forceActiveName), /*isFlip=*/false,
       u1Type},
      {StringAttr::get(ctx, ProbeVisitor::releaseActiveName), /*isFlip=*/false,
       u1Type},
      {StringAttr::get(ctx, ProbeVisitor::forcedValueName), /*isFlip=*/false,
       probedType},
      {StringAttr::get(ctx, ProbeVisitor::clockName), /*isFlip=*/false,
       clkType},
  };
  return BundleType::get(ctx, elements);
}

/// Control input ports appended for forceable probe ports. Modules and their
/// instances derive these independently from their own port lists, so this
/// naming defines the ABI: `<port>_force_ctrl`, uniqued with `_<n>`.
template <typename PortOwnerT>
static SmallVector<std::pair<unsigned, PortInfo>> getForceCtrlPorts(
    PortOwnerT op,
    ArrayRef<std::pair<unsigned, FIRRTLBaseType>> forceablePorts) {
  auto *ctx = op->getContext();
  unsigned appendAt = op.getNumPorts();

  Namespace portNamespace;
  for (unsigned idx = 0; idx != appendAt; ++idx)
    portNamespace.add(op.getPortName(idx));

  SmallVector<std::pair<unsigned, PortInfo>> ctrlPorts;
  ctrlPorts.reserve(forceablePorts.size());
  for (auto [idx, probedType] : forceablePorts) {
    auto name =
        portNamespace.newName(Twine(op.getPortName(idx)) + "_force_ctrl");
    ctrlPorts.emplace_back(
        appendAt, PortInfo(StringAttr::get(ctx, name),
                           createForceCtrlBundleType(probedType), Direction::In,
                           /*symName=*/StringAttr{}, op.getPortLocation(idx)));
  }
  return ctrlPorts;
}

//===----------------------------------------------------------------------===//
// Visitor: FModuleLike
//===----------------------------------------------------------------------===//

static Block *getBodyBlock(FModuleLike mod) {
  assert(mod->getNumRegions() == 1);
  auto &blocks = mod->getRegion(0).getBlocks();
  return !blocks.empty() ? &blocks.front() : nullptr;
}

/// Attach a note at the op through which force control cannot be routed. The
/// blocker is always a `ref.rwprobe`, `ref.cast` or `ref.sub` recorded in
/// `unsupportedForceDests`.
static void attachForceDestBlockerNote(InFlightDiagnostic &diag,
                                       Operation *blocker) {
  diag.attachNote(blocker->getLoc()) << "target is reached through this op";
}

/// Visit a module, converting its ports and internals to use hardware signals
/// instead of probes.
LogicalResult ProbeVisitor::visit(FModuleLike mod) {
  // Create stand-ins for probe ports while rewriting the body.
  SmallVector<std::pair<size_t, WireOp>> wires;

  auto portTypes = mod.getPortTypes();
  auto portLocs = mod.getPortLocationsAttr().getAsRange<Location>();
  SmallVector<Attribute> newPortTypes;

  wires.reserve(portTypes.size());
  newPortTypes.reserve(portTypes.size());
  auto *block = getBodyBlock(mod);
  bool portsToChange = false;
  SmallVector<std::pair<unsigned, FIRRTLBaseType>> forceablePorts;
  for (auto [idx, typeAttr, loc] : llvm::enumerate(portTypes, portLocs)) {
    auto type = cast<TypeAttr>(typeAttr);
    auto conv = convertType(type.getValue(), loc);
    if (failed(conv))
      return failure();
    auto newType = *conv;

    if (!newType) {
      newPortTypes.push_back(type);
      continue;
    }

    portsToChange = true;
    newPortTypes.push_back(TypeAttr::get(newType));

    if (cast<RefType>(type.getValue()).getForceable())
      forceablePorts.emplace_back(idx, type_cast<FIRRTLBaseType>(newType));

    if (!block)
      continue;

    // Stand-in until the signature is updated; RAUW'd to the argument after.
    auto builder = ImplicitLocOpBuilder::atBlockBegin(loc, block);
    auto wire = WireOp::create(builder, newType);
    wires.emplace_back(idx, wire);

    probeToHWMap[block->getArgument(idx)] = wire.getData();
  }

  // Update body, if present.
  if (block &&
      block
          ->walk<mlir::WalkOrder::PreOrder>(
              [&](Operation *op) -> WalkResult { return dispatchVisitor(op); })
          .wasInterrupted())
    return failure();

  // Resolve accesses in source order now that all aliases are known.
  for (auto &[dest, access] : pendingAccesses) {
    auto target = resolveForceDest(access.op, dest);
    if (failed(target))
      return failure();
    targets[*target].accesses.push_back(access);
  }

  // Update signature and argument types.
  if (portsToChange) {
    mod.setPortTypesAttr(ArrayAttr::get(mod->getContext(), newPortTypes));

    if (block) {
      // We may also need to update the types on the block arguments.
      for (auto [arg, typeAttr] :
           llvm::zip_equal(block->getArguments(), newPortTypes))
        arg.setType(cast<TypeAttr>(typeAttr).getValue());

      // Drop the port stand-ins and RAUW to the block arguments.
      for (auto [idx, wire] : wires) {
        auto arg = block->getArgument(idx);
        wire.getData().replaceAllUsesWith(arg);
        wire.erase();
      }
    }
  }

  // Append control inputs without changing existing port indices.
  SmallVector<std::pair<unsigned, Value>> rwProbePorts;
  if (!forceablePorts.empty()) {
    unsigned appendAt = mod.getNumPorts();
    mod.insertPorts(getForceCtrlPorts(mod, forceablePorts));

    if (block)
      for (auto [k, portInfo] : llvm::enumerate(forceablePorts))
        rwProbePorts.emplace_back(portInfo.first,
                                  block->getArgument(appendAt + k));
  }

  if (block && !rwProbePorts.empty())
    if (failed(collectExportedTargets(mod, block, rwProbePorts)))
      return failure();

  if (failed(materializeForceControl(mod)))
    return failure();

  // Delete operations that were converted.
  for (auto *op : llvm::reverse(toDelete))
    op->erase();

  // The synthesized state machine replaces forceability.
  for (auto fop : forceables)
    firrtl::detail::replaceWithNewForceability(fop, false);

  return success();
}

//===----------------------------------------------------------------------===//
// Visitor: Unhandled
//===----------------------------------------------------------------------===//

LogicalResult ProbeVisitor::visitUnhandledOp(Operation *op) {
  auto checkType = [&](auto type) -> bool {
    // Return if conversion needed (or if error).
    auto newType = convertType(type, op->getLoc());
    if (failed(newType))
      return true;
    if (!*newType)
      return false;

    // Type found that needs to be converted, diagnose.
    op->emitError("unhandled operation needs conversion of type ")
        << type << " to " << *newType;
    return true;
  };

  return success(llvm::none_of(op->getOperandTypes(), checkType) &&
                 llvm::none_of(op->getResultTypes(), checkType));
}

//===----------------------------------------------------------------------===//
// Visitor: CHIRRTL
//===----------------------------------------------------------------------===//
LogicalResult
ProbeVisitor::visitMemoryDebugPortOp(chirrtl::MemoryDebugPortOp op) {
  auto conv = convertType(op.getResult().getType(), op.getLoc());
  if (failed(conv))
    return failure();
  auto type = *conv;
  assert(type);

  auto vectype = type_cast<FVectorType>(type);

  // The tapped memory must be a local combinational memory.
  auto mem = op.getMemory().getDefiningOp<chirrtl::CombMemOp>();
  assert(mem);

  Value clock;
  for (auto *portOp : mem.getResult().getUsers()) {
    for (auto result : portOp->getResults()) {
      for (auto *user : result.getUsers()) {
        auto accessOp = dyn_cast<chirrtl::MemoryPortAccessOp>(user);
        if (!accessOp)
          continue;
        auto newClock = accessOp.getClock();
        if (clock && clock != newClock)
          return mem.emitOpError(
              "has different clocks on different ports (this is ambiguous "
              "when compiling without reference types)");
        clock = newClock;
      }
    }
  }
  if (!clock)
    return mem->emitOpError(
        "does not have an access port to determine a clock connection (this "
        "is necessary when compiling without reference types)");

  // Add one read port per address.
  SmallVector<Value> data;
  ImplicitLocOpBuilder builder(op.getLoc(), op);

  // Insert new ports as late as possible (end of block containing the memory).
  // This is necessary to preserve ordering of existing ports.
  builder.setInsertionPointToEnd(mem->getBlock());
  Type uintType = builder.getType<UIntType>();
  for (uint64_t i = 0, e = mem.getType().getNumElements(); i != e; ++i) {
    auto port = chirrtl::MemoryPortOp::create(
        builder, mem.getType().getElementType(),
        chirrtl::CMemoryPortType::get(builder.getContext()), mem.getResult(),
        MemDirAttr::Read, builder.getStringAttr("memTap_" + Twine(i)),
        builder.getArrayAttr({}));
    chirrtl::MemoryPortAccessOp::create(
        builder, port.getPort(),
        ConstantOp::create(builder, uintType, APSInt::getUnsigned(i)), clock);
    data.push_back(port.getData());
  }

  assert(vectype == FVectorType::get(mem.getType().getElementType(),
                                     mem.getType().getNumElements()));
  auto vecData = VectorCreateOp::create(builder, vectype, data);

  // Keep existing users dominated by both the replacement and the new reads.
  builder.setInsertionPoint(mem);
  auto wire = WireOp::create(builder, vectype);
  builder.setInsertionPointToEnd(mem->getBlock());
  emitConnect(builder, wire.getData(), vecData);
  probeToHWMap[op.getResult()] = wire.getData();
  toDelete.push_back(op);
  return success();
}

//===----------------------------------------------------------------------===//
// Visitor: Declarations
//===----------------------------------------------------------------------===//

LogicalResult ProbeVisitor::visitDecl(MemOp op) {
  // FIRRTL memory debug ports are not supported here.
  SmallVector<Type> newTypes;
  auto needsConv = mapRange(op->getResultTypes(), op->getLoc(), newTypes);
  if (failed(needsConv))
    return failure();
  if (!*needsConv)
    return success();

  return op.emitError("memory has unsupported debug port (memtap)");
}

LogicalResult ProbeVisitor::visitDecl(WireOp op) {
  if (op.isForceable())
    return visitActiveForceableDecl(op);

  auto conv = convertType(op.getDataRaw().getType(), op.getLoc());
  if (failed(conv))
    return failure();
  auto type = *conv;
  if (!type) // No conversion needed.
    return success();

  // Clone the wire with its converted type.
  ImplicitLocOpBuilder builder(op.getLoc(), op);
  auto cloned = cast<WireOp>(builder.clone(*op));
  cloned->getOpResults().front().setType(type);
  probeToHWMap[op.getDataRaw()] = cloned.getData();
  toDelete.push_back(op);
  return success();
}

/// Return subfields of the force-control `bundle` for the control signals,
/// excluding the clock.
static CtrlGroup readCtrlGroup(ImplicitLocOpBuilder &builder, Value bundle) {
  CtrlGroup group;
  group.forceActive =
      getBundleField(builder, bundle, ProbeVisitor::forceActiveName);
  group.releaseActive =
      getBundleField(builder, bundle, ProbeVisitor::releaseActiveName);
  group.forcedValue =
      getBundleField(builder, bundle, ProbeVisitor::forcedValueName);
  return group;
}

/// Return a subfield of the force-control `bundle` for the clock.
static Value readForceCtrlClock(ImplicitLocOpBuilder &builder, Value bundle) {
  return getBundleField(builder, bundle, ProbeVisitor::clockName);
}

/// Fill absent control fields; materialize `forcedValue` when the sink needs a
/// driven value.
static CtrlGroup materializeCtrlGroup(ImplicitLocOpBuilder &builder,
                                      FIRRTLBaseType probedType,
                                      CtrlGroup group, bool tieOffValue) {
  if (!group.forceActive)
    group.forceActive = getU1Const(builder, false);
  if (!group.releaseActive)
    group.releaseActive = getU1Const(builder, false);
  if (!group.forcedValue && tieOffValue)
    group.forcedValue = builder.createOrFold<InvalidValueOp>(probedType);
  return group;
}

LogicalResult ProbeVisitor::visitActiveForceableDecl(Forceable fop) {
  assert(fop.isForceable() && "must be called on active forceables");
  // Map rw ref result to normal result.
  auto data = fop.getData();
  auto conv = mapType(fop.getDataRef().getType(), fop.getLoc());
  if (failed(conv))
    return failure();
  auto newType = *conv;
  forceables.push_back(fop);

  assert(newType == data.getType().getPassiveType());
  if (newType != data.getType()) {
    ImplicitLocOpBuilder builder(fop.getLoc(), fop);
    builder.setInsertionPointAfterValue(data);
    auto wire = WireOp::create(builder, newType);
    emitConnect(builder, wire.getData(), data);
    data = wire.getData();
  }

  // Reuse the declaration's symbol so aliased RWProbes share the target.
  if (auto sym = hw::InnerSymbolTable::getInnerSymbol(fop)) {
    auto module = fop->getParentOfType<FModuleOp>();
    assert(module && "forceable declaration must be inside an FModuleOp");
    recordRWProbeTarget(
        hw::InnerRefAttr::get(SymbolTable::getSymbolName(module), sym), data);
  }

  probeToHWMap[fop.getDataRef()] = data;
  return success();
}

//===----------------------------------------------------------------------===//
// Read-side override injection
//===----------------------------------------------------------------------===//

/// Return true if `use` is the destination of a connect.
static bool isWriteUse(OpOperand &use) {
  if (auto conn = dyn_cast<FConnectLike>(use.getOwner())) {
    // Operand index, not value: `connect a, a` writes dest and reads src.
    assert(conn.getDest() == conn->getOperand(0) && "unexpected connect shape");
    return use.getOperandNumber() == 0;
  }
  return false;
}

/// Replace every read of `raw` with `observed`, except reads by ops in `skip`.
/// Connect destinations are left alone. Return true if any read was replaced.
static bool redirectReads(Value raw, Value observed,
                          SmallPtrSetImpl<Operation *> &skip) {
  bool redirected = false;
  for (OpOperand &use : llvm::make_early_inc_range(raw.getUses())) {
    Operation *owner = use.getOwner();
    if (skip.contains(owner) || isWriteUse(use))
      continue;
    use.set(observed);
    redirected = true;
  }
  return redirected;
}

/// Collect into `cone` every op that defines a value feeding `roots`. The walk
/// follows operands only, so it stops at declarations and ports, whose drivers
/// are separate connect ops. Reads of a forced target inside its own control
/// cone must keep the raw value, or the override would form a combinational
/// loop. The cone is computed per target and not shared across targets: if
/// target A's control reads target B, a shared cone would leave that read on
/// raw B, but it must see B's forced value. The cost is O(N * T) in the worst
/// case, where N is the cone size and T the number of forced targets in a
/// module.
static void collectFanInCone(ArrayRef<Value> roots,
                             SmallPtrSetImpl<Operation *> &cone) {
  SmallVector<Value> worklist(roots);
  while (!worklist.empty()) {
    auto *op = worklist.pop_back_val().getDefiningOp();
    if (!op || !cone.insert(op).second)
      continue;
    llvm::append_range(worklist, op->getOperands());
  }
}

LogicalResult
ProbeVisitor::injectReadSideOverride(ImplicitLocOpBuilder &builder, Block *body,
                                     Value data, Value effForced,
                                     Value effValue) {
  auto type = type_dyn_cast<FIRRTLBaseType>(data.getType());
  if (!type || !type.isGround())
    return mlir::emitError(data.getLoc())
           << "force/release of aggregate types is not supported; compile with "
              "preserve-aggregate=none";

  // Keep the control cone unchanged to avoid a mux cycle.
  SmallPtrSet<Operation *, 16> skip;
  collectFanInCone({effForced, effValue}, skip);

  OpBuilder::InsertionGuard guard(builder);

  // Place the observed wire next to the target; control is emitted at block
  // end.
  if (auto *dataDef = data.getDefiningOp())
    builder.setInsertionPointAfter(dataDef);
  else
    builder.setInsertionPointToStart(body);
  SmallString<32> wireName;
  if (auto [name, valid] = getFieldName(FieldRef(data, 0), /*nameSafe=*/true);
      valid)
    wireName = name;
  wireName += "_forced";
  auto observedWire = WireOp::create(builder, data.getType(), wireName);
  skip.insert(observedWire);
  Value observed = observedWire.getData();

  if (!redirectReads(data, observed, skip)) {
    observedWire.erase();
    return success();
  }

  builder.setInsertionPointToEnd(body);
  auto mux = MuxPrimOp::create(builder, effForced, effValue, data);
  skip.insert(mux);
  Value selected = mux.getResult();
  auto connect = MatchingConnectOp::create(builder, observed, selected);
  skip.insert(connect);

  return success();
}

LogicalResult
ProbeVisitor::buildStateMachineRegisters(ImplicitLocOpBuilder &builder,
                                         Block *body, Value data,
                                         const ForceCtrl &in) {
  Location loc = data.getLoc();

  auto fModule = getParentModule(data);
  assert(fModule && "Expected to find parent FModuleOp");
  assert(body == fModule.getBodyBlock() &&
         "expected the body of the module enclosing the target");

  // The override never drives the target; it redirects the target's reads in
  // this module. That is a complete force only if every reader is local. This
  // holds for declarations, including source-flow nodes, and for input ports,
  // which the instantiating module cannot read. Output ports are also read by
  // the instantiating module, which the override cannot reach.
  if (auto port = dyn_cast<BlockArgument>(data))
    if (fModule.getPortDirection(port.getArgNumber()) == Direction::Out)
      return mlir::emitError(
          loc, "cannot synthesize force/release: target is a module output "
               "port");

  // Nothing observes the target, so there is nothing to override; do not emit
  // dead state or control logic. This check must precede all synthesized ops.
  if (llvm::none_of(data.getUses(),
                    [](OpOperand &use) { return !isWriteUse(use); }))
    return success();

  auto u1Type = UIntType::get(data.getContext(), 1);

  // Sample the event but keep the winning force's RHS live.
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(body);

  CtrlGroup group =
      materializeCtrlGroup(builder, type_cast<FIRRTLBaseType>(data.getType()),
                           in.group, /*tieOffValue=*/true);
  assert(group.forceActive && group.releaseActive && group.forcedValue &&
         "state machine control must be fully materialized");

  auto forcedRegOp = RegOp::create(builder, u1Type, in.clk, "forced");
  forcedRegOp.setInitialAttr(getIntZerosAttr(u1Type));
  Value forcedReg = forcedRegOp.getResult();

  Value cZero = getU1Const(builder, false);
  Value cOne = getU1Const(builder, true);

  MatchingConnectOp::create(builder, forcedReg,
                            builder.createOrFold<MuxPrimOp>(
                                group.forceActive, cOne,
                                builder.createOrFold<MuxPrimOp>(
                                    group.releaseActive, cZero, forcedReg)));

  return injectReadSideOverride(builder, body, data, forcedReg,
                                group.forcedValue);
}

LogicalResult ProbeVisitor::visitInstanceLike(FInstanceLike oldInst) {
  SmallVector<Type> newTypes;
  auto needsConv =
      mapRange(oldInst->getResultTypes(), oldInst->getLoc(), newTypes);
  if (failed(needsConv))
    return failure();
  if (!*needsConv)
    return success();

  // Derive the callee's control ports from the ABI, without inspecting the
  // callee, which may be converted concurrently.
  SmallVector<std::pair<unsigned, FIRRTLBaseType>> forceablePorts;
  for (auto [idx, type] : llvm::enumerate(oldInst->getResultTypes()))
    if (auto refType = dyn_cast<RefType>(type);
        refType && refType.getForceable())
      forceablePorts.emplace_back(idx, refType.getType());
  auto newInst = oldInst.cloneWithInsertedPorts(
      getForceCtrlPorts(oldInst, forceablePorts));
  // `cloneWithInsertedPorts` keeps only the `output_file` discardable
  // attribute. Copy the others so that no instance metadata is lost.
  for (NamedAttribute attr : oldInst->getDiscardableAttrs())
    newInst->setDiscardableAttr(attr.getName(), attr.getValue());

  // Aliased ports were recorded before conversion, so this does not inspect
  // the callee either. Instance choices with forceable ports are rejected
  // before conversion, so only an `InstanceOp` can have aliased ports.
  ArrayRef<unsigned> aliasLeaders;
  if (auto inst = dyn_cast<InstanceOp>(oldInst.getOperation()))
    if (auto it = portAliasLeaders.find(inst.getReferencedModuleNameAttr());
        it != portAliasLeaders.end())
      aliasLeaders = it->second;

  unsigned ctrlIdx = oldInst->getNumResults();
  for (auto [idx, newType] : llvm::enumerate(newTypes)) {
    auto oldResult = oldInst->getOpResult(idx);
    auto newResult = newInst->getOpResult(idx);
    if (newType == oldResult.getType()) {
      oldResult.replaceAllUsesWith(newResult);
      continue;
    }

    newResult.setType(newType);

    auto refType = cast<RefType>(oldResult.getType());
    probeToHWMap[oldResult] = newResult;
    if (!refType.getForceable())
      continue;

    // Keep each forceable result as an independent control channel.
    auto &state = targets[newResult];
    state.instanceCtrl = newInst->getOpResult(ctrlIdx++);
    if (!aliasLeaders.empty())
      state.aliasLeader = newInst->getOpResult(aliasLeaders[idx]);
  }
  assert(ctrlIdx == newInst->getNumResults() && "unconsumed control ports");

  toDelete.push_back(oldInst);
  return success();
}

//===----------------------------------------------------------------------===//
// Visitor: Probe operations
//===----------------------------------------------------------------------===//

LogicalResult ProbeVisitor::visitStmt(RefDefineOp op) {
  // ref.define x, y -> connect map(x), map(y)
  // Be mindful of connect semantics when considering
  // placement.

  auto newDest = probeToHWMap.at(op.getDest());
  auto newSrc = probeToHWMap.at(op.getSrc());

  // Record exports before rewriting the port argument type.
  if (isa<BlockArgument>(op.getDest()))
    exportedTargets[op.getDest()] = {op.getSrc(), op};
  probeAliases.unionSets(op.getSrc(), op.getDest());

  // The source must dominate the destination for an equivalent connect.
  assert(!isa<BlockArgument>(newDest));
  auto *destDefiningOp = newDest.getDefiningOp();
  assert(destDefiningOp);
  if (!newSrc.getParentBlock()->findAncestorOpInBlock(*destDefiningOp)) {
    auto diag = op.emitError("unable to convert to equivalent connect");
    diag.attachNote(op.getDest().getLoc()) << "destination here";
    diag.attachNote(op.getSrc().getLoc()) << "source here";
    return diag;
  }

  auto *destBlock = newDest.getParentBlock();
  auto builder = ImplicitLocOpBuilder::atBlockEnd(op.getLoc(), destBlock);
  emitConnect(builder, newDest, newSrc);
  toDelete.push_back(op);
  return success();
}

LogicalResult ProbeVisitor::visitExpr(RWProbeOp op) {
  // Resolve the target and materialize the selected field.
  auto conv = mapType(op.getType(), op.getLoc());
  if (failed(conv))
    return failure();
  auto newType = *conv;
  toDelete.push_back(op);

  auto ist = irn.lookup(op.getTarget());
  assert(ist);
  auto ref = getFieldRefForTarget(ist);

  // Reuse one hardware value when multiple RWProbes name the same target.
  if (Value cached = rwProbeTargetCache.lookup(op.getTarget())) {
    probeToHWMap[op.getResult()] = cached;
  } else {
    ImplicitLocOpBuilder builder(op.getLoc(), op);
    builder.setInsertionPointAfterValue(ref.getValue());
    auto data = getValueByFieldID(builder, ref.getValue(), ref.getFieldID());
    assert(cast<FIRRTLBaseType>(data.getType()).getPassiveType() ==
           op.getType().getType());
    if (newType != data.getType()) {
      auto wire = WireOp::create(builder, newType);
      emitConnect(builder, wire.getData(), data);
      data = wire.getData();
    }
    recordRWProbeTarget(op.getTarget(), data);
    probeToHWMap[op.getResult()] = data;
  }

  // Force control covers the whole declaration, not a field-level target.
  if (ref.getFieldID() != 0)
    unsupportedForceDests[op.getResult()] = op;

  return success();
}

LogicalResult ProbeVisitor::visitExpr(RefCastOp op) {
  auto input = probeToHWMap.at(op.getInput());

  auto conv = mapType(op.getResult().getType(), op.getLoc());
  if (failed(conv))
    return failure();
  auto newType = *conv;
  toDelete.push_back(op);

  // Preserve identity mappings so force control remains keyed by the target.
  if (newType == input.getType()) {
    probeToHWMap[op.getResult()] = input;
    probeAliases.unionSets(op.getInput(), op.getResult());
    return success();
  }

  // A type-changing cast requires a converted copy.
  ImplicitLocOpBuilder builder(op.getLoc(), op);
  builder.setInsertionPointAfterValue(input);
  auto wire = WireOp::create(builder, newType);
  emitConnect(builder, wire.getData(), input);
  probeToHWMap[op.getResult()] = wire.getData();

  // A copy wire cannot carry force control.
  if (cast<RefType>(op.getResult().getType()).getForceable())
    unsupportedForceDests[op.getResult()] = op;
  return success();
}

LogicalResult ProbeVisitor::visitExpr(RefSendOp op) {
  auto conv = mapType(op.getResult().getType(), op.getLoc());
  if (failed(conv))
    return failure();
  auto newType = *conv;
  toDelete.push_back(op);

  // Reuse the input when no type conversion is needed.
  if (newType == op.getBase().getType()) {
    probeToHWMap[op.getResult()] = op.getBase();
    return success();
  }

  // Otherwise, create a passive copy.
  assert(newType == op.getBase().getType().getPassiveType());
  ImplicitLocOpBuilder builder(op.getLoc(), op);
  builder.setInsertionPointAfterValue(op.getBase());
  auto wire = WireOp::create(builder, newType);
  emitConnect(builder, wire.getData(), op.getBase());
  probeToHWMap[op.getResult()] = wire.getData();
  return success();
}

LogicalResult ProbeVisitor::visitExpr(RefResolveOp op) {
  // Replace `ref.resolve` with the mapped value.
  auto val = probeToHWMap.at(op.getRef());
  op.replaceAllUsesWith(val);
  toDelete.push_back(op);
  return success();
}

LogicalResult ProbeVisitor::visitExpr(RefSubOp op) {
  // Replace `ref.sub` with field selection on the mapped value.
  auto val = probeToHWMap.at(op.getInput());
  assert(val);
  ImplicitLocOpBuilder builder(op.getLoc(), op);
  builder.setInsertionPointAfterValue(op.getInput());
  auto newVal =
      getValueByFieldID(builder, val, op.getAccessedField().getFieldID());
  probeToHWMap[op.getResult()] = newVal;
  toDelete.push_back(op);

  // Force control covers the whole target, so field forces are diagnosed.
  if (cast<RefType>(op.getResult().getType()).getForceable()) {
    if (auto *blocker = unsupportedForceDests.lookup(op.getInput()))
      unsupportedForceDests[op.getResult()] = blocker;
    else
      unsupportedForceDests[op.getResult()] = op;
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Visitor: Force/Release Synthesis
//===----------------------------------------------------------------------===//

/// Latch which force is active while keeping its RHS live.
static Value stickyLiveForceValue(ImplicitLocOpBuilder &builder,
                                  ArrayRef<std::pair<Value, Value>> forces,
                                  Value forceActive, Value clk,
                                  StringRef regName) {
  assert(!forces.empty() && "sticky value of a group that never forces");
  if (forces.size() == 1)
    return forces.front().second;

  // Priority has already made the force predicates mutually exclusive.
  auto later = forces.drop_front();

  auto u1Type = UIntType::get(builder.getContext(), 1);
  Value value = forces.front().second;
  SmallVector<Value> wins;
  wins.reserve(later.size());
  for (const auto &force : later) {
    auto winRegOp = RegOp::create(builder, u1Type, clk, regName);
    winRegOp.setInitialAttr(getIntZerosAttr(u1Type));
    wins.push_back(winRegOp.getResult());
    value = builder.createOrFold<MuxPrimOp>(winRegOp.getResult(), force.second,
                                            value);
  }

  for (auto [win, force] : llvm::zip_equal(wins, later))
    MatchingConnectOp::create(
        builder, win,
        builder.createOrFold<MuxPrimOp>(forceActive, force.first, win));

  return value;
}

/// OR-reduce a non-empty list.
static Value orReduce(ImplicitLocOpBuilder &builder, ArrayRef<Value> values) {
  Value result = values.front();
  for (Value value : values.drop_front())
    result = builder.createOrFold<OrPrimOp>(result, value);
  return result;
}

/// Merge control sources so the highest-priority event wins as a whole.
static CtrlGroup reduceCtrlSources(ImplicitLocOpBuilder &builder,
                                   MutableArrayRef<CtrlGroup> sources,
                                   Value clk) {
  // Mask each source when a higher-priority source is active.
  Value higherActive;
  for (auto [idx, source] : llvm::reverse(llvm::enumerate(sources))) {
    // The lowest-priority source is still masked below, but no source has a
    // lower priority, so it does not contribute to `higherActive`.
    Value active = idx == 0 ? Value()
                            : builder.createOrFold<OrPrimOp>(
                                  source.forceActive, source.releaseActive);
    if (higherActive) {
      Value selected = builder.createOrFold<NotPrimOp>(higherActive);
      source.forceActive =
          builder.createOrFold<AndPrimOp>(source.forceActive, selected);
      source.releaseActive =
          builder.createOrFold<AndPrimOp>(source.releaseActive, selected);
    }
    if (active)
      higherActive = higherActive
                         ? builder.createOrFold<OrPrimOp>(higherActive, active)
                         : active;
  }

  SmallVector<Value> forceActives, releaseActives;
  SmallVector<std::pair<Value, Value>> forces;
  for (const CtrlGroup &source : sources) {
    forceActives.push_back(source.forceActive);
    releaseActives.push_back(source.releaseActive);
    if (source.forcedValue)
      forces.emplace_back(source.forceActive, source.forcedValue);
  }

  Value forceActive = orReduce(builder, forceActives);
  Value releaseActive = orReduce(builder, releaseActives);
  Value forcedValue = forces.empty()
                          ? Value()
                          : stickyLiveForceValue(builder, forces, forceActive,
                                                 clk, "forceWinner");

  return {forceActive, releaseActive, forcedValue};
}

/// Merge inbound controls in port order, then apply local control at highest
/// priority.
static CtrlGroup combineCtrlSources(ImplicitLocOpBuilder &builder,
                                    FIRRTLBaseType probedType,
                                    ArrayRef<CtrlGroup> inbound,
                                    CtrlGroup local, Value clk) {
  SmallVector<CtrlGroup> sources(inbound.begin(), inbound.end());
  sources.push_back(
      materializeCtrlGroup(builder, probedType, local, /*tieOffValue=*/false));
  return reduceCtrlSources(builder, sources, clk);
}

/// Drive an instance control bundle, tying absent control off.
static void connectControlFields(ImplicitLocOpBuilder &builder, Value control,
                                 FIRRTLBaseType probedType, CtrlGroup group,
                                 Value clk) {
  // An unforced target still needs a valid clock input.
  if (!clk)
    clk =
        SpecialConstantOp::create(builder, ClockType::get(builder.getContext()),
                                  builder.getBoolAttr(false));
  group = materializeCtrlGroup(builder, probedType, group,
                               /*tieOffValue=*/true);
  auto dst = readCtrlGroup(builder, control);
  Value clkField = readForceCtrlClock(builder, control);
  emitConnect(builder, dst.forceActive, group.forceActive);
  emitConnect(builder, dst.releaseActive, group.releaseActive);
  emitConnect(builder, dst.forcedValue, group.forcedValue);
  emitConnect(builder, clkField, clk);
}

/// Reduce accesses at module-body end so all operands dominate.
static ForceCtrl reduceAccesses(ImplicitLocOpBuilder &builder,
                                ArrayRef<ForceReleaseAccess> accesses) {
  Value clk = accesses.front().clock;

  // Later accesses have higher priority.
  Value cZero = getU1Const(builder, false);
  SmallVector<CtrlGroup> sources;
  sources.reserve(accesses.size());
  for (auto &access : accesses) {
    if (access.isForce())
      sources.push_back({access.predicate, cZero, access.forceValue});
    else
      sources.push_back({cZero, access.predicate, Value()});
  }

  return {reduceCtrlSources(builder, sources, clk), clk};
}

LogicalResult ProbeVisitor::collectExportedTargets(
    FModuleLike mod, Block *block,
    ArrayRef<std::pair<unsigned, Value>> rwProbePorts) {
  for (auto [portIdx, inbound] : rwProbePorts) {
    auto exportIt = exportedTargets.find(block->getArgument(portIdx));

    if (exportIt == exportedTargets.end())
      return mod->emitError(
                 "forceable probe port cannot be lowered: no ref.define "
                 "exporting a local target for port ")
             << mod.getPortNameAttr(portIdx).getValue();

    const auto &exported = exportIt->second;
    auto refDef = exported.define;

    Operation *blocker = {};
    Value target = resolveForceTarget(exported.probeSrc, blocker);
    if (blocker) {
      auto diag = refDef.emitError(
          "forceable probe port cannot be lowered: force control cannot be "
          "routed to the target through this probe");
      attachForceDestBlockerNote(diag, blocker);
      return failure();
    }
    if (!target)
      return refDef.emitError(
          "forceable probe port cannot be lowered: unable to determine the "
          "target");

    // `rwProbePorts` is built in ascending port order, so appending preserves
    // port priority: a later port overrides an earlier port.
    targets[target].inboundCtrls.push_back(inbound);
  }
  return success();
}

LogicalResult ProbeVisitor::materializeForceControl(FModuleLike mod) {
  auto *block = getBodyBlock(mod);

  // The callee clocks the state of aliased ports by the lowest of them, so
  // every aliased port carries the clock of the alias class, even if it is not
  // accessed here. Prefer a local access: an inbound clock is constant when
  // the parent does not force. The inbound clocks of one class are equal, as
  // the parent clocks the ports they come from as one class.
  struct AliasClock {
    Value local;
    Value inboundCtrl;
  };
  DenseMap<Value, AliasClock> aliasClocks;
  for (auto &[hwVal, state] : targets) {
    if (!state.aliasLeader)
      continue;
    auto &clock = aliasClocks[state.aliasLeader];
    if (!clock.local && !state.accesses.empty())
      clock.local = state.accesses.front().clock;
    if (!clock.inboundCtrl && !state.inboundCtrls.empty())
      clock.inboundCtrl = state.inboundCtrls.front();
  }
  auto getClock = [&](ImplicitLocOpBuilder &builder, const TargetState &state,
                      Value localClk) -> Value {
    if (localClk)
      return localClk;
    AliasClock alias;
    if (state.aliasLeader)
      alias = aliasClocks.lookup(state.aliasLeader);
    if (alias.local)
      return alias.local;
    if (!state.inboundCtrls.empty())
      return readForceCtrlClock(builder, state.inboundCtrls.front());
    if (alias.inboundCtrl)
      return readForceCtrlClock(builder, alias.inboundCtrl);
    return {};
  };

  // The control logic is built at the end of the module body. Each step sets
  // the location of the ops it creates.
  ImplicitLocOpBuilder builder(mod.getLoc(), mod.getContext());
  for (auto &[hwVal, state] : targets) {
    auto probedType = type_cast<FIRRTLBaseType>(hwVal.getType());
    builder.setInsertionPointToEnd(block);

    ForceCtrl local;
    if (!state.accesses.empty()) {
      // The synthesized logic assumes one normalized clock per target.
      const ForceReleaseAccess &first = state.accesses.front();

      builder.setLoc(first.op->getLoc());
      local = reduceAccesses(builder, state.accesses);
    }

    if (!state.inboundCtrls.empty()) {
      builder.setLoc(state.inboundCtrls.front().getLoc());
      // Preserve port order when merging control bundles.
      SmallVector<CtrlGroup> inboundGroups;
      inboundGroups.reserve(state.inboundCtrls.size());
      for (Value ctrl : state.inboundCtrls)
        inboundGroups.push_back(readCtrlGroup(builder, ctrl));

      Value clk = getClock(builder, state, local.clk);
      CtrlGroup group = combineCtrlSources(builder, probedType, inboundGroups,
                                           local.group, clk);

      if (state.instanceCtrl) {
        connectControlFields(builder, state.instanceCtrl, probedType, group,
                             clk);
        continue;
      }

      builder.setLoc(hwVal.getLoc());
      if (failed(buildStateMachineRegisters(builder, block, hwVal,
                                            ForceCtrl{group, clk})))
        return failure();
      continue;
    }

    if (state.instanceCtrl) {
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToEnd(state.instanceCtrl.getParentBlock());
      builder.setLoc(state.instanceCtrl.getLoc());
      connectControlFields(builder, state.instanceCtrl, probedType, local.group,
                           getClock(builder, state, local.clk));
      continue;
    }

    assert(!state.accesses.empty());
    builder.setLoc(hwVal.getLoc());
    if (failed(buildStateMachineRegisters(builder, block, hwVal, local)))
      return failure();
  }

  return success();
}

//===----------------------------------------------------------------------===//
// Visitor: Force/Release operations
//===----------------------------------------------------------------------===//

/// Reject accesses that are not directly in a module body. The force control
/// logic is built at the end of the module body, where the predicate and value
/// of a nested access may not dominate.
static LogicalResult checkForceReleaseNesting(Operation *op, StringRef what) {
  Operation *parent = op->getParentOp();
  if (isa<FModuleOp>(parent))
    return success();
  return op->emitError() << what << " inside '" << parent->getName()
                         << "' is not supported; " << what
                         << " must be directly in a module body";
}

/// Return the hardware target of a probe's alias class. Returns null if there
/// is none; `blocker` is set if the class root cannot route force control.
Value ProbeVisitor::resolveForceTarget(Value probe, Operation *&blocker) {
  Value root = probeAliases.getOrInsertLeaderValue(probe);
  if ((blocker = unsupportedForceDests.lookup(root)))
    return {};
  // Port stand-ins and probe wires are aliases, not targets. A class rooted at
  // one is undriven or a cycle.
  auto wire = root.getDefiningOp<WireOp>();
  if (isa<BlockArgument>(root) || (wire && wire.getDataRaw() == root))
    return {};
  return probeToHWMap.lookup(root);
}

FailureOr<Value> ProbeVisitor::resolveForceDest(Operation *access, Value dest) {
  Operation *blocker;
  Value hwDest = resolveForceTarget(dest, blocker);
  if (blocker) {
    auto diag = access->emitError(
        "unsupported force/release: cannot route force control to the target "
        "through this probe");
    attachForceDestBlockerNote(diag, blocker);
    return failure();
  }
  if (!hwDest)
    return access->emitError(
        "unsupported force/release: unable to determine the target");
  return hwDest;
}

LogicalResult ProbeVisitor::visitStmt(RefForceOp op) {
  if (failed(checkForceReleaseNesting(op, "force")))
    return failure();

  // The force value is muxed with non-const values, and mux type inference
  // rejects a const/non-const mix for non-integer types. Drop const here.
  Value src = op.getSrc();
  if (op.getSrc().getType().containsConst()) {
    ImplicitLocOpBuilder builder(op.getLoc(), op);
    src = ConstCastOp::create(
        builder, op.getSrc().getType().getAllConstDroppedType(), src);
  }

  pendingAccesses.push_back(
      {op.getDest(), {op, op.getPredicate(), src, op.getClock()}});
  toDelete.push_back(op);
  return success();
}

LogicalResult ProbeVisitor::visitStmt(RefReleaseOp op) {
  if (failed(checkForceReleaseNesting(op, "release")))
    return failure();

  pendingAccesses.push_back(
      {op.getDest(), {op, op.getPredicate(), {}, op.getClock()}});
  toDelete.push_back(op);
  return success();
}

//===----------------------------------------------------------------------===//
// Clock domain check
//===----------------------------------------------------------------------===//

namespace {
/// A force or release, with its clock as seen in the module being checked.
struct ClockedAccess {
  Value clock;
  Operation *op = nullptr;
};

/// What a forceable probe port shows its instances.
struct ExportedPort {
  /// The lowest port exporting the same target.
  unsigned leader;
  /// An access to the target from within the module, if any.
  ClockedAccess access;
};
} // namespace

/// A target's state has one clock, so reject targets accessed from different
/// clock domains. Ports exporting one target are joined at each instance, so
/// accesses through aliased ports are checked in the parent. Record such ports
/// in `portAliasLeaders` so that parents can clock them together.
static LogicalResult
checkForceClockDomains(InstanceGraph &ig, hw::InnerRefNamespace &irn,
                       const GatedClockConversion::ClockAliasAnalysis &aliases,
                       PortAliasLeaders &portAliasLeaders) {
  DenseMap<Value, ExportedPort> exports;
  return ig.walkPostOrder([&](igraph::InstanceGraphNode &node) {
    auto mod = dyn_cast_or_null<FModuleOp>(node.getModule().getOperation());
    if (!mod)
      return success();

    // Join the probes of each target, as `ProbeVisitor` does.
    llvm::EquivalenceClasses<Value> targets;
    DenseMap<FieldRef, Value> probeOfTarget;
    auto joinTarget = [&](FieldRef target, Value probe) {
      targets.unionSets(probeOfTarget.try_emplace(target, probe).first->second,
                        probe);
    };
    SmallVector<std::pair<Value, ClockedAccess>> accesses;
    mod.walk([&](Operation *op) {
      TypeSwitch<Operation *>(op)
          .Case<RefDefineOp>([&](auto define) {
            targets.unionSets(define.getSrc(), define.getDest());
          })
          .Case<RefCastOp>([&](auto cast) {
            if (cast.getInput().getType().getType() == cast.getType().getType())
              targets.unionSets(cast.getInput(), cast.getResult());
          })
          .Case<RWProbeOp>([&](auto probe) {
            joinTarget(getFieldRefForTarget(irn.lookup(probe.getTarget())),
                       probe.getResult());
          })
          .Case<Forceable>([&](auto decl) {
            if (decl.isForceable())
              joinTarget(FieldRef(decl.getData(), 0), decl.getDataRef());
          })
          .Case<RefForceOp, RefReleaseOp>([&](auto access) {
            accesses.push_back({access.getDest(), {access.getClock(), access}});
          })
          .Case<InstanceOp>([&](InstanceOp inst) {
            auto child = inst.getReferencedModule<FModuleOp>(ig);
            if (!child)
              return;
            for (OpResult result : inst->getResults()) {
              auto it =
                  exports.find(child.getArgument(result.getResultNumber()));
              if (it == exports.end())
                continue;
              auto [leader, access] = it->second;
              targets.unionSets(inst.getResult(leader), result);
              if (access.op)
                accesses.push_back(
                    {result,
                     {aliases.atInstance(access.clock, inst), access.op}});
            }
          });
    });

    // Every access to a target must share the first access's clock.
    DenseMap<Value, ClockedAccess> firstAccess;
    for (auto [probe, access] : accesses) {
      auto [it, inserted] = firstAccess.try_emplace(
          targets.getOrInsertLeaderValue(probe), access);
      if (inserted || aliases.alias(it->second.clock, access.clock))
        continue;
      auto diag = access.op->emitError(
          "unsupported force/release: target is forced or released from "
          "different clock domains");
      diag.attachNote(it->second.op->getLoc()) << "other access here";
      return failure();
    }

    DenseMap<Value, unsigned> leaders;
    SmallVector<unsigned> portLeaders;
    for (BlockArgument arg : mod.getArguments()) {
      auto refType = type_dyn_cast<RefType>(arg.getType());
      if (!refType || !refType.getForceable())
        continue;
      Value target = targets.getOrInsertLeaderValue(arg);
      unsigned idx = arg.getArgNumber();
      unsigned leader = leaders.try_emplace(target, idx).first->second;
      exports[arg] = {leader, firstAccess.lookup(target)};
      if (leader == idx)
        continue;
      if (portLeaders.empty())
        llvm::append_range(portLeaders, llvm::seq(mod.getNumPorts()));
      portLeaders[idx] = leader;
    }
    if (!portLeaders.empty())
      portAliasLeaders[mod.getModuleNameAttr()] = std::move(portLeaders);
    return success();
  });
}

//===----------------------------------------------------------------------===//
// Pass Infrastructure
//===----------------------------------------------------------------------===//

namespace {
struct ProbesToSignalsPass
    : public circt::firrtl::impl::ProbesToSignalsBase<ProbesToSignalsPass> {
  ProbesToSignalsPass() = default;
  void runOnOperation() override;
};
} // end anonymous namespace

void ProbesToSignalsPass::runOnOperation() {
  CIRCT_DEBUG_SCOPED_PASS_LOGGER(this);

  // The gated-clock conversion below keeps this valid for RWProbe lookups: it
  // only appends ports, rewrites declarations in place, and adds no inner
  // symbols. Re-created instances are stale, but RWProbes cannot target them.
  hw::InnerRefNamespace irn{getAnalysis<SymbolTable>(),
                            getAnalysis<hw::InnerSymbolTableCollection>()};

  // Collect clocked roots before changing module signatures: force/release ops,
  // forceable registers, and registers targeted by an RWProbe.
  //
  // Also reject unsupported IR before anything is converted. Reject every force
  // or release of a clock, and every public forceable probe port of a clock,
  // which could be forced from outside the circuit. Reject every instance
  // choice with a forceable probe port, as force control is not routed through
  // instance choices. Each is reported.
  bool unsupported = false;
  SetVector<Operation *> gatedClockRoots;
  getOperation()->walk([&](Operation *op) {
    TypeSwitch<Operation *>(op)
        .Case<RefForceOp, RefReleaseOp>([&](auto access) {
          gatedClockRoots.insert(access);
          if (!containsClock(type_cast<RefType>(access.getDest().getType())))
            return;
          access.emitError("unsupported force/release of a clock: the "
                           "synthesized override would mux the clock");
          unsupported = true;
        })
        .Case<RegOp, RegResetOp>([&](auto reg) {
          if (reg.isForceable())
            gatedClockRoots.insert(reg);
        })
        .Case<RWProbeOp>([&](auto probe) {
          auto ref = getFieldRefForTarget(irn.lookup(probe.getTarget()));
          auto *defOp = ref.getValue().getDefiningOp();
          if (isa_and_nonnull<RegOp, RegResetOp>(defOp))
            gatedClockRoots.insert(defOp);
        })
        .Case<FModuleOp>([&](auto mod) {
          if (!mod.isPublic())
            return;
          for (auto [idx, type] : llvm::enumerate(mod.getPortTypes())) {
            auto refType = dyn_cast<RefType>(cast<TypeAttr>(type).getValue());
            if (!refType || !refType.getForceable() || !containsClock(refType))
              continue;
            mlir::emitError(mod.getPortLocation(idx))
                << "unsupported forceable probe of a clock on public module "
                   "port "
                << mod.getPortNameAttr(idx)
                << ": it could be forced from outside the circuit, which "
                   "would mux the clock";
            unsupported = true;
          }
        })
        .Case<InstanceChoiceOp>([&](auto inst) {
          for (auto [idx, type] : llvm::enumerate(inst->getResultTypes())) {
            auto refType = dyn_cast<RefType>(type);
            if (!refType || !refType.getForceable())
              continue;
            inst.emitError("unsupported instance_choice with forceable probe "
                           "port ")
                << inst.getPortNameAttr(idx)
                << ": force control cannot be routed through an instance "
                   "choice";
            unsupported = true;
            return;
          }
        });
  });
  if (unsupported)
    return signalPassFailure();

  // The conversion mutates signatures, so run it sequentially. Without any
  // force or release there is no clock to share, so no aliases are needed.
  PortAliasLeaders portAliasLeaders;
  if (!gatedClockRoots.empty()) {
    auto &instanceGraph = getAnalysis<InstanceGraph>();
    GatedClockConversion tracer(instanceGraph);
    for (auto *op : gatedClockRoots)
      if (failed(tracer.addRoot(op)))
        return signalPassFailure();
    if (failed(tracer.run()) ||
        failed(checkForceClockDomains(
            instanceGraph, irn, tracer.getClockAliases(), portAliasLeaders)))
      return signalPassFailure();
  }

  // Instances derive control ports from the ABI, so modules are independent.
  SmallVector<FModuleLike> mods(getOperation().getOps<FModuleLike>());
  auto result = failableParallelForEach(&getContext(), mods, [&](auto mod) {
    ProbeVisitor visitor(irn, portAliasLeaders);
    return visitor.visit(mod);
  });

  if (failed(result))
    signalPassFailure();
}
