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
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"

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
  bool shouldInline(HWModuleOp module, igraph::InstanceGraphNode *instanceNode);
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
  hw::InnerRefAttr instanceRef;
  /// Scope of the inlined instance.
  Value debugScope;
  bool hasScopeCopies = false;

  PrefixingInliner(MLIRContext *context, StringRef prefix,
                   InnerSymbolNamespace *ns, HWModuleOp parentModule,
                   HWModuleOp sourceModule,
                   DenseMap<StringAttr, StringAttr> *symMapping,
                   mlir::AttrTypeReplacer *replacer, HierPathTable *pathsTable,
                   hw::InnerRefAttr instanceRef, Value debugScope)
      : InlinerInterface(context), prefix(prefix), ns(ns),
        parentModule(parentModule), sourceModule(sourceModule),
        symMapping(symMapping), replacer(replacer), pathsTable(pathsTable),
        instanceRef(instanceRef), debugScope(debugScope) {}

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
        if (auto current = dyn_cast<debug::CurrentScopeOp>(op)) {
          if (debugScope) {
            current.replaceAllUsesWith(debugScope);
            current.erase();
            return;
          }
        }
        if (updateDebugScope(op))
          return;
        updateNames(op);
        updateInnerSymbols(op);
      });

    // Update hierarchical paths that reference the inlined instance
    updateHierPaths();
  }

  /// Reparent implicit scopes. Return true to keep the operation's name.
  bool updateDebugScope(Operation *op) {
    if (debug::setImplicitScope(op, debugScope)) {
      hasScopeCopies |= op->hasAttr(debug::scopeIdAttrName);
      return true;
    }
    if (auto inst = dyn_cast<InstanceOp>(op);
        debugScope && inst && !inst.getScope()) {
      OpBuilder builder(inst);
      auto scope = debug::ScopeOp::create(
          builder, inst.getLoc(), inst.getInstanceNameAttr(),
          inst.getModuleNameAttr().getAttr(), debugScope);
      inst.getScopeMutable().assign(scope);
    }
    return isa_and_nonnull<debug::DebugDialect>(op->getDialect());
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
                                      igraph::InstanceGraphNode *instanceNode) {
  // If inlineAll is enabled, inline everything (default behavior)
  if (this->inlineAll)
    return true;

  // Check whether the module should be inlined based on heuristics.
  size_t bodySize = llvm::count_if(*module.getBodyBlock(), [](Operation &op) {
    return !isa_and_nonnull<debug::DebugDialect>(op.getDialect());
  });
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
  // Preserve ancestry through modules that have no debug declarations.
  DenseSet<InstanceGraphNode *> hasDebugInfo;
  SmallVector<InstanceGraphNode *> debugWorklist;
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
        debugWorklist.push_back(node);
  // Propagate in both directions. A child inlined before its parent
  // needs the parent's scope. A shared child can in turn introduce debug
  // declarations into each of its parents, even on an unscoped path.
  while (!debugWorklist.empty()) {
    auto *node = debugWorklist.pop_back_val();
    bool instantiated = false;
    for (auto *use : node->uses()) {
      // Ignore the virtual instance of a public module.
      if (!use->getInstance())
        continue;
      instantiated = true;
      if (hasDebugInfo.insert(use->getParent()).second)
        debugWorklist.push_back(use->getParent());
    }

    for (auto *edge : *node) {
      auto inst = edge->getInstance<InstanceOp>();
      if (!inst || (!instantiated && !inst.getScope()))
        continue;
      auto *child = edge->getTarget();
      // A leaf without debug declarations has no child scopes to preserve.
      if (child->begin() != child->end() && hasDebugInfo.insert(child).second)
        debugWorklist.push_back(child);
    }
  }

  DenseSet<Operation *> handled;
  llvm::SmallPtrSet<Operation *, 4> modulesWithScopeCopies;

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

      auto module =
          dyn_cast_or_null<HWModuleOp>(node->getModule().getOperation());
      if (module && modulesWithScopeCopies.contains(module))
        debug::mergeScopeCopies(*module.getBodyBlock());

      unsigned numUsesLeft = node->getNumUses();
      if (numUsesLeft == 0)
        continue;

      // Only inline private `HWModuleOp`s (no extern or generated modules).
      if (!module || (!module.isPrivate() && !this->inlinePublic))
        continue;

      // Do not inline a module if it is targeted by a module NLA.
      if (leafModules.count(module.getNameAttr()))
        continue;

      // Check if module should be inlined based on heuristics
      if (!shouldInline(module, node))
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

        // Reuse an explicit scope. Drop any unused scope we create.
        Value debugScope = inst.getScope();
        debug::ScopeOp createdScope;
        if (!debugScope && hasDebugInfo.contains(node)) {
          OpBuilder builder(inst);
          createdScope = debug::ScopeOp::create(
              builder, inst.getLoc(), inst.getInstanceNameAttr(),
              module.getModuleNameAttr(), Value());
          debugScope = createdScope;
        }

        PrefixingInliner inliner(&getContext(), inst.getInstanceName(),
                                 nsPtr.get(), parentModule, module,
                                 &oldToNewInnerSyms, &instanceReplacer,
                                 &pathsTable, instanceRef, debugScope);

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
        if (createdScope && createdScope->use_empty())
          createdScope.erase();
        if (inliner.hasScopeCopies)
          modulesWithScopeCopies.insert(parentModule);
        if (isLastModuleUse)
          module->erase();
      }
    }
  }
}
