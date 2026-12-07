//===- FlattenModules.cpp -------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Debug/DebugOps.h"
#include "circt/Dialect/HW/HWInstanceGraph.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HW/HWPasses.h"
#include "circt/Dialect/HW/InnerSymbolNamespace.h"
#include "circt/Dialect/Seq/SeqOps.h"
#include "circt/Support/BackedgeBuilder.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/Inliner.h"
#include "mlir/Transforms/InliningUtils.h"
#include "llvm/ADT/PostOrderIterator.h"

#define DEBUG_TYPE "hw-flatten-modules"

namespace circt {
namespace hw {
#define GEN_PASS_DEF_FLATTENMODULES
#include "circt/Dialect/HW/Passes.h.inc"
} // namespace hw
} // namespace circt

using namespace circt;
using namespace hw;
using namespace igraph;
using mlir::InlinerConfig;
using mlir::InlinerInterface;

using HierPathTable = DenseMap<hw::InnerRefAttr, SmallVector<hw::HierPathOp>>;

static debug::ModuleInfoOp getModuleInfo(HWModuleOp module) {
  for (auto info : module.getBodyBlock()->getOps<debug::ModuleInfoOp>())
    if (!info.getScope())
      return info;
  return {};
}

namespace {

// Cache the inner symbol attribute name to avoid repeated lookups
static const StringRef innerSymAttrName =
    InnerSymbolTable::getInnerSymbolAttrName();
struct FlattenModulesPass
    : public circt::hw::impl::FlattenModulesBase<FlattenModulesPass> {
  using Base::Base;

  void runOnOperation() override;

private:
  /// Determine if a module should be inlined based on various heuristics.
  bool shouldInline(HWModuleOp module, igraph::InstanceGraphNode *instanceNode,
                    size_t bodySize);
};

/// A simple implementation of the `InlinerInterface` that marks all inlining as
/// legal since we know that we only ever attempt to inline `HWModuleOp` bodies
/// at `InstanceOp` sites.
struct PrefixingInliner : public InlinerInterface {
  StringRef prefix;
  InnerSymbolNamespace *ns;
  HWModuleOp parentModule;
  HWModuleOp sourceModule;
  DenseMap<StringAttr, StringAttr> *symMapping;
  mlir::AttrTypeReplacer *replacer;
  HierPathTable *pathsTable;
  hw::InstanceGraph &instanceGraph;
  hw::InnerRefAttr instanceRef;
  /// Debug scope of the inlined instance, or null if none was created.
  Value debugScope;
  bool ownsDebugScope;

  PrefixingInliner(MLIRContext *context, StringRef prefix,
                   InnerSymbolNamespace *ns, HWModuleOp parentModule,
                   HWModuleOp sourceModule,
                   DenseMap<StringAttr, StringAttr> *symMapping,
                   mlir::AttrTypeReplacer *replacer, HierPathTable *pathsTable,
                   hw::InstanceGraph &instanceGraph,
                   hw::InnerRefAttr instanceRef, Value debugScope,
                   bool ownsDebugScope)
      : InlinerInterface(context), prefix(prefix), ns(ns),
        parentModule(parentModule), sourceModule(sourceModule),
        symMapping(symMapping), replacer(replacer), pathsTable(pathsTable),
        instanceGraph(instanceGraph), instanceRef(instanceRef),
        debugScope(debugScope), ownsDebugScope(ownsDebugScope) {}

  bool isLegalToInline(Region *dest, Region *src, bool wouldBeCloned,
                       IRMapping &valueMapping) const override {
    return true;
  }
  bool isLegalToInline(Operation *op, Region *dest, bool wouldBeCloned,
                       IRMapping &valueMapping) const override {
    return true;
  }
  void handleTerminator(Operation *op,
                        mlir::ValueRange valuesToRepl) const override {
    assert(isa<hw::OutputOp>(op));
    for (auto [from, to] : llvm::zip(valuesToRepl, op->getOperands()))
      from.replaceAllUsesWith(to);
  }

  void processInlinedBlocks(
      iterator_range<Region::iterator> inlinedBlocks) override {
    for (Block &block : inlinedBlocks)
      block.walk([&](Operation *op) {
        if (auto info = dyn_cast<debug::ModuleInfoOp>(op)) {
          if (debugScope && !ownsDebugScope && !info.getScope()) {
            info.erase();
            return;
          }
        }
        if (auto current = dyn_cast<debug::CurrentScopeOp>(op)) {
          if (debugScope) {
            current.replaceAllUsesWith(debugScope);
            current.erase();
            return;
          }
        }
        // Debug operations are placed in the instance's scope instead of
        // being renamed.
        if (updateDebugScope(op))
          return;
        updateNames(op);
        updateInnerSymbols(op);
      });

    // Update hierarchical paths that reference the inlined instance
    updateHierPaths();
  }

  /// Give debug operations and instances that used the inlined module's
  /// implicit scope the scope of the inlined instance. Returns true for debug
  /// operations, whose names are not prefixed.
  bool updateDebugScope(Operation *op) {
    auto update = [&](auto op) {
      if (debugScope && !op.getScope())
        op.getScopeMutable().assign(debugScope);
    };
    if (auto varOp = dyn_cast<debug::VariableOp>(op)) {
      update(varOp);
      return true;
    }
    if (auto scopeOp = dyn_cast<debug::ScopeOp>(op)) {
      update(scopeOp);
      return true;
    }
    if (auto infoOp = dyn_cast<debug::ModuleInfoOp>(op)) {
      update(infoOp);
      return true;
    }
    if (auto instOp = dyn_cast<debug::InstanceOp>(op)) {
      update(instOp);
      return true;
    }
    if (auto inst = dyn_cast<InstanceOp>(op);
        debugScope && inst && !inst.getScope()) {
      OpBuilder builder(inst);
      auto moduleName = inst.getModuleNameAttr().getAttr();
      auto *target =
          instanceGraph.lookup(moduleName)->getModule().getOperation();
      debug::ModuleInfoOp info;
      if (auto module = dyn_cast_or_null<HWModuleOp>(target))
        info = getModuleInfo(module);
      if (info)
        moduleName = info.getTypeNameAttr();
      else if (auto ext = dyn_cast_or_null<HWModuleExternOp>(target))
        if (auto sourceName = ext.getSourceNameAttr())
          moduleName = sourceName;
      auto scope = debug::ScopeOp::create(builder, inst.getLoc(),
                                          inst.getInstanceNameAttr(),
                                          moduleName, debugScope);
      inst.getScopeMutable().assign(scope);
      if (info)
        debug::ModuleInfoOp::create(builder, info.getLoc(), moduleName,
                                    info.getParamsAttr(), scope);
    }
    return isa_and_nonnull<debug::DebugDialect>(op->getDialect());
  }

  void finalizeDebugScope() {
    if (ownsDebugScope && debugScope.use_empty())
      debugScope.getDefiningOp()->erase();
  }

  void updateHierPaths() const {
    // If the instance has an inner symbol, update any hierarchical paths
    // that reference it
    if (!instanceRef)
      return;

    auto it = pathsTable->find(instanceRef);
    if (it == pathsTable->end())
      return;

    // For each hierarchical path that references this instance
    for (hw::HierPathOp path : it->second) {
      SmallVector<Attribute, 4> newPath;
      for (auto elem : path.getNamepath()) {
        // Skip the instance reference being inlined
        if (elem != instanceRef)
          newPath.push_back(replacer->replace(elem));
      }
      path.setNamepathAttr(ArrayAttr::get(path.getContext(), newPath));
    }
  }

  StringAttr updateName(StringAttr attr) const {
    if (attr.getValue().empty())
      return attr;
    return StringAttr::get(attr.getContext(), prefix + "/" + attr.getValue());
  }

  void updateNames(Operation *op) const {
    if (auto name = op->getAttrOfType<StringAttr>("name"))
      op->setAttr("name", updateName(name));
    if (auto name = op->getAttrOfType<StringAttr>("instanceName"))
      op->setAttr("instanceName", updateName(name));
    if (auto namesAttr = op->getAttrOfType<ArrayAttr>("names")) {
      SmallVector<Attribute> names(namesAttr.getValue().begin(),
                                   namesAttr.getValue().end());
      for (auto &name : names)
        if (auto nameStr = dyn_cast<StringAttr>(name))
          name = updateName(nameStr);
      op->setAttr("names", ArrayAttr::get(namesAttr.getContext(), names));
    }
  }

  void updateInnerSymbols(Operation *op) const {
    // Rename inner symbols to avoid conflicts
    if (auto innerSymAttr =
            op->getAttrOfType<hw::InnerSymAttr>(innerSymAttrName)) {
      StringAttr symName = innerSymAttr.getSymName();
      auto it = symMapping->find(symName);
      if (it != symMapping->end())
        op->setAttr(innerSymAttrName, hw::InnerSymAttr::get(it->second));
    }

    // Apply attribute replacements for InnerRefAttr
    replacer->replaceElementsIn(op);
  }

  bool allowSingleBlockOptimization(Block *inlinedBlock) const final {
    return true;
  }
};
} // namespace

bool FlattenModulesPass::shouldInline(HWModuleOp module,
                                      igraph::InstanceGraphNode *instanceNode,
                                      size_t bodySize) {
  // If inlineAll is enabled, inline everything (default behavior)
  if (this->inlineAll)
    return true;

  // Check whether the module should be inlined based on heuristics.
  bool isEmpty = bodySize == 1;
  bool hasNoOutputs = module.getNumOutputPorts() == 0;
  bool hasOneUse = instanceNode->getNumUses() == 1;
  bool hasState = false;
  module.walk([&](Operation *op) {
    // Check for stateful operations (registers and memories)
    if (isa<seq::FirRegOp, seq::CompRegOp, seq::CompRegClockEnabledOp,
            seq::ShiftRegOp, seq::FirMemOp, seq::HLMemOp>(op)) {
      hasState = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });

  // Don't inline modules with state unless explicitly allowed
  if (hasState && !this->inlineWithState)
    return false;

  // Inline if any of the enabled conditions are met:
  return (this->inlineEmpty && isEmpty) ||
         (this->inlineNoOutputs && hasNoOutputs) ||
         (this->inlineSingleUse && hasOneUse) ||
         (this->inlineSmall && bodySize < this->smallThreshold);
}

void FlattenModulesPass::runOnOperation() {
  auto &instanceGraph = getAnalysis<hw::InstanceGraph>();
  // Preserve scopes above debug declarations even when the intervening
  // modules have no declarations themselves.
  DenseSet<InstanceGraphNode *> hasDebugInfo;
  SmallVector<InstanceGraphNode *> debugAncestors;
  for (auto *node : instanceGraph)
    if (auto module =
            dyn_cast_or_null<HWModuleOp>(node->getModule().getOperation()))
      if (module
              .walk([](Operation *op) {
                return isa_and_nonnull<debug::DebugDialect>(op->getDialect())
                           ? WalkResult::interrupt()
                           : WalkResult::advance();
              })
              .wasInterrupted() &&
          hasDebugInfo.insert(node).second)
        debugAncestors.push_back(node);
  while (!debugAncestors.empty()) {
    auto *node = debugAncestors.pop_back_val();
    for (auto *use : node->uses())
      if (hasDebugInfo.insert(use->getParent()).second)
        debugAncestors.push_back(use->getParent());
  }

  DenseSet<Operation *> handled;

  InlinerConfig config;

  // Build a mapping of hierarchical path ops.
  DenseSet<StringAttr> leafModules;
  HierPathTable pathsTable;
  for (auto path : getOperation().getOps<hw::HierPathOp>()) {
    // Record leaf modules to be banned from inlining.
    if (path.isModule())
      leafModules.insert(path.leafMod());

    // For each instance in the path, record the path
    for (auto name : path.getNamepath()) {
      if (auto ref = dyn_cast<hw::InnerRefAttr>(name))
        pathsTable[ref].push_back(path);
    }
  }

  // Cache InnerSymbolNamespace objects per parent module to avoid
  // recreating them for each instance in the same parent.
  DenseMap<HWModuleOp, std::unique_ptr<InnerSymbolNamespace>> nsCache;

  // Iterate over all instances in the instance graph. This ensures we visit
  // every module, even private top modules (private and never instantiated).
  for (auto *startNode : instanceGraph) {
    if (handled.count(startNode->getModule().getOperation()))
      continue;

    // Visit the instance subhierarchy starting at the current module, in a
    // depth-first manner. This allows us to inline child modules into parents
    // before we attempt to inline parents into their parents.
    for (InstanceGraphNode *node : llvm::post_order(startNode)) {
      if (!handled.insert(node->getModule().getOperation()).second)
        continue;

      unsigned numUsesLeft = node->getNumUses();
      if (numUsesLeft == 0)
        continue;

      // Only inline private `HWModuleOp`s (no extern or generated modules).
      auto module =
          dyn_cast_or_null<HWModuleOp>(node->getModule().getOperation());
      if (!module || (!module.isPrivate() && !this->inlinePublic))
        continue;

      // Do not inline a module if it is targeted by a module NLA.
      if (leafModules.count(module.getNameAttr()))
        continue;

      // Check if module should be inlined based on heuristics
      auto *body = module.getBodyBlock();
      size_t bodySize = std::distance(body->begin(), body->end());
      if (!shouldInline(module, node, bodySize))
        continue;

      // Build symbol mapping for the module before inlining any instances
      DenseMap<StringAttr, StringAttr> inlineModuleInnerSyms;
      mlir::AttrTypeReplacer innerRefReplacer;

      // Scan the module body to collect all inner symbols that need renaming
      module.walk([&](Operation *op) {
        if (auto innerSymAttr =
                op->getAttrOfType<hw::InnerSymAttr>(innerSymAttrName))
          inlineModuleInnerSyms.insert(
              {innerSymAttr.getSymName(), StringAttr()});
      });

      for (auto *instRecord : node->uses()) {
        // Only inline at plain old HW `InstanceOp`s.
        auto inst = dyn_cast_or_null<InstanceOp>(
            instRecord->getInstance().getOperation());
        if (!inst)
          continue;

        bool isLastModuleUse = --numUsesLeft == 0;

        // Get the parent module
        HWModuleOp parentModule = inst->getParentOfType<HWModuleOp>();

        // Get or create the InnerSymbolNamespace for the parent module
        auto &nsPtr = nsCache[parentModule];
        if (!nsPtr)
          nsPtr = std::make_unique<InnerSymbolNamespace>(parentModule);

        // Create fresh symbol names for this instance
        DenseMap<StringAttr, StringAttr> oldToNewInnerSyms;
        for (auto [oldSym, _] : inlineModuleInnerSyms)
          oldToNewInnerSyms.insert(
              {oldSym, StringAttr::get(&getContext(),
                                       nsPtr->newName(oldSym.getValue()))});

        // Setup the replacer for InnerRefAttr
        mlir::AttrTypeReplacer instanceReplacer;
        instanceReplacer.addReplacement(
            [&](InnerRefAttr attr) -> std::pair<Attribute, WalkResult> {
              if (attr.getModule() != module.getModuleNameAttr())
                return {attr, WalkResult::skip()};

              auto it = oldToNewInnerSyms.find(attr.getName());
              if (it == oldToNewInnerSyms.end())
                return {attr, WalkResult::skip()};

              auto newAttr = InnerRefAttr::get(parentModule.getModuleNameAttr(),
                                               it->second);
              return {newAttr, WalkResult::skip()};
            });

        // Get the instance's inner reference if it has one
        hw::InnerRefAttr instanceRef;
        if (auto sym = inst.getInnerSymAttr())
          instanceRef = inst.getInnerRef();

        // Scope for the debug info of the inlined body. It is erased below
        // if nothing ended up in it. An explicit scope on the instance is
        // used as-is instead of creating a new one.
        OpBuilder builder(inst);
        Value debugScope = inst.getScope();
        bool ownsDebugScope = false;
        if (!debugScope && hasDebugInfo.contains(node)) {
          auto info = getModuleInfo(module);
          debugScope = debug::ScopeOp::create(
              builder, inst.getLoc(), inst.getInstanceNameAttr(),
              info ? info.getTypeNameAttr() : module.getModuleNameAttr(),
              Value());
          ownsDebugScope = true;
        }

        PrefixingInliner inliner(
            &getContext(), inst.getInstanceName(), nsPtr.get(), parentModule,
            module, &oldToNewInnerSyms, &instanceReplacer, &pathsTable,
            instanceGraph, instanceRef, debugScope, ownsDebugScope);

        if (failed(mlir::inlineRegion(inliner, config.getCloneCallback(),
                                      &module.getBody(), inst, inst.getInputs(),
                                      inst.getResults(), std::nullopt,
                                      !isLastModuleUse))) {
          inst.emitError("failed to inline '")
              << module.getModuleName() << "' into instance '"
              << inst.getInstanceName() << "'";
          return signalPassFailure();
        }

        inst.erase();
        inliner.finalizeDebugScope();
        if (isLastModuleUse)
          module->erase();
      }
    }
  }
}
