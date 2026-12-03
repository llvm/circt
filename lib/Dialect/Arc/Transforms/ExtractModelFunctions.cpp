//===- ExtractModelFunctions.cpp ------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Arc/ArcOps.h"
#include "circt/Dialect/Arc/ArcPasses.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "arc-extract-model-functions"

namespace circt {
namespace arc {
#define GEN_PASS_DEF_EXTRACTMODELFUNCTIONS
#include "circt/Dialect/Arc/ArcPasses.h.inc"
} // namespace arc
} // namespace circt

using namespace mlir;
using namespace circt;
using namespace arc;
using namespace hw;

//===----------------------------------------------------------------------===//
// Pass Implementation
//===----------------------------------------------------------------------===//

namespace {
struct ExtractModelFunctionsPass
    : public arc::impl::ExtractModelFunctionsBase<ExtractModelFunctionsPass> {
  ExtractModelFunctionsPass() = default;
  ExtractModelFunctionsPass(const ExtractModelFunctionsPass &pass)
      : ExtractModelFunctionsPass() {}

protected:
  void runOnOperation() override;

private:
  LogicalResult extractFromModel(ModelOp modelOp);
  LogicalResult extractFunction(Operation *regionOp, ValueRange modelArgs,
                                OpBuilder &funcBuilder);
  LogicalResult extractEvalFunction(ModelOp modelOp, OpBuilder &funcBuilder);

  SymbolTable *symbolTable;
};
} // namespace

/// Check whether an operation describes the model's storage layout. These
/// remain in the model when the eval function is extracted.
static bool isLayoutOp(Operation *op) {
  return isa<AllocStateOp, AllocMemoryOp, AllocStorageOp, RootInputOp,
             RootOutputOp>(op);
}

void ExtractModelFunctionsPass::runOnOperation() {
  symbolTable = &getAnalysis<SymbolTable>();
  for (auto op : getOperation().getOps<ModelOp>())
    if (failed(extractFromModel(op)))
      return signalPassFailure();
}

LogicalResult ExtractModelFunctionsPass::extractFromModel(ModelOp modelOp) {
  LLVM_DEBUG(llvm::dbgs() << "Extracting functions of `" << modelOp.getName()
                          << "`\n");

  SmallVector<InitialOp, 1> initialOps;
  SmallVector<FinalOp, 1> finalOps;
  for (auto &op : modelOp.getBody().getOps())
    TypeSwitch<Operation *, void>(&op)
        .Case([&](InitialOp initOp) { initialOps.push_back(initOp); })
        .Case([&](FinalOp op) { finalOps.push_back(op); });

  // Sanity check
  if (initialOps.size() > 1) {
    auto diag = modelOp.emitOpError()
                << "containing multiple InitialOps is currently unsupported.";
    for (auto initOp : initialOps)
      diag.attachNote(initOp.getLoc()) << "Conflicting InitialOp:";
  }
  if (finalOps.size() > 1) {
    auto diag = modelOp.emitOpError()
                << "containing multiple FinalOps is currently unsupported.";
    for (auto op : finalOps)
      diag.attachNote(op.getLoc()) << "Conflicting FinalOp:";
  }
  if (initialOps.size() > 1 || finalOps.size() > 1)
    return failure();

  // State allocation replaces all uses of the layout operations with
  // `arc.storage.get` ops that access the storage argument directly. The
  // extracted functions rely on this, since the layout operations remain in the
  // model.
  for (auto &op : modelOp.getBodyBlock())
    if (isLayoutOp(&op) && !op.use_empty())
      return op.emitOpError("has uses; run state allocation before extracting "
                            "model functions");

  // Perform the actual extraction. The initial and final regions go first,
  // such that the remaining operations in the model form the eval function.
  OpBuilder funcBuilder(modelOp);
  for (auto *op : llvm::concat<Operation *>(initialOps, finalOps))
    if (failed(
            extractFunction(op, modelOp.getBody().getArguments(), funcBuilder)))
      return failure();
  return extractEvalFunction(modelOp, funcBuilder);
}

LogicalResult ExtractModelFunctionsPass::extractFunction(
    Operation *regionOp, ValueRange modelArgs, OpBuilder &funcBuilder) {
  LLVM_DEBUG(llvm::dbgs() << "- Extracting " << regionOp->getName() << "\n");
  assert((isa<InitialOp, FinalOp>(regionOp)));
  auto modelOp = regionOp->getParentOfType<ModelOp>();
  Region &region = regionOp->getRegion(0);

  // Make the region isolated from above. Pure operations defined outside the
  // region are cloned into it. The initializer and finalizer only run once,
  // so duplicating these computations is cheap. All other values defined
  // outside the region become arguments of the region's body, and must be
  // arguments of the model.
  IRRewriter rewriter(regionOp->getContext());
  auto capturedValues =
      makeRegionIsolatedFromAbove(rewriter, region, [](Operation *op) {
        return op->getNumRegions() == 0 && isPure(op);
      });
  SmallVector<unsigned> argIndices;
  for (auto value : capturedValues) {
    auto it = llvm::find(modelArgs, value);
    if (it == modelArgs.end()) {
      auto d = regionOp->emitError("region uses external value");
      d.attachNote() << "only pure external values can be used";
      d.attachNote(value.getLoc()) << "external value defined here:";
      return d;
    }
    argIndices.push_back(it - modelArgs.begin());
  }

  // Pick a name for the function.
  SmallString<32> funcName;
  funcName.append(modelOp.getName());
  if (isa<InitialOp>(regionOp))
    funcName.append("_initial");
  else if (isa<FinalOp>(regionOp))
    funcName.append("_final");

  // Create the function, which takes the same arguments as the model.
  auto funcOp = func::FuncOp::create(
      funcBuilder, regionOp->getLoc(), funcName,
      funcBuilder.getFunctionType(modelArgs.getTypes(), {}));
  symbolTable->insert(funcOp); // uniquifies the name
  LLVM_DEBUG(llvm::dbgs() << "  - Created function `" << funcOp.getSymName()
                          << "`\n");

  // Move the region's body into the function, mapping the captured values to
  // the corresponding function arguments.
  Block *entryBlock = funcOp.addEntryBlock();
  SmallVector<Value> argReplacements;
  for (auto index : argIndices)
    argReplacements.push_back(entryBlock->getArgument(index));
  rewriter.mergeBlocks(&region.front(), entryBlock, argReplacements);
  rewriter.setInsertionPointToEnd(entryBlock);
  func::ReturnOp::create(rewriter, regionOp->getLoc());

  // Register the function with the model.
  TypeSwitch<Operation *, void>(regionOp)
      .Case([&](InitialOp) {
        if (modelOp.getInitialFn().has_value())
          modelOp.emitWarning() << "Existing model initializer '"
                                << modelOp.getInitialFnAttr().getValue()
                                << "' will be overridden.";
        modelOp.setInitialFnAttr(
            FlatSymbolRefAttr::get(funcOp.getSymNameAttr()));
      })
      .Case([&](FinalOp) {
        if (modelOp.getFinalFn().has_value())
          modelOp.emitWarning()
              << "Existing model finalizer '"
              << modelOp.getFinalFnAttr().getValue() << "' will be overridden.";
        modelOp.setFinalFnAttr(FlatSymbolRefAttr::get(funcOp.getSymNameAttr()));
      });

  regionOp->erase();
  return success();
}

/// Move all operations in the model body except for the storage layout into a
/// separate function, and register that function as the model's eval function.
/// The layout operations have no uses and stay behind in the model.
LogicalResult
ExtractModelFunctionsPass::extractEvalFunction(ModelOp modelOp,
                                               OpBuilder &funcBuilder) {
  Block &modelBlock = modelOp.getBodyBlock();
  SmallVector<Operation *> evalOps;
  for (auto &op : modelBlock)
    if (!isLayoutOp(&op))
      evalOps.push_back(&op);

  // Create the function, which takes the same arguments as the model.
  auto funcOp = func::FuncOp::create(
      funcBuilder, modelOp.getLoc(), modelOp.getName().str() + "_eval",
      funcBuilder.getFunctionType(modelBlock.getArgumentTypes(), {}));
  symbolTable->insert(funcOp); // uniquifies the name
  LLVM_DEBUG(llvm::dbgs() << "- Created eval function `" << funcOp.getSymName()
                          << "`\n");

  // Move the operations into the function and use the function's arguments in
  // place of the model's.
  Block *entryBlock = funcOp.addEntryBlock();
  for (auto *op : evalOps)
    op->moveBefore(entryBlock, entryBlock->end());
  for (auto [modelArg, funcArg] :
       llvm::zip(modelBlock.getArguments(), entryBlock->getArguments()))
    modelArg.replaceUsesWithIf(funcArg, [&](OpOperand &use) {
      return funcOp->isProperAncestor(use.getOwner());
    });
  auto builder = OpBuilder::atBlockEnd(entryBlock);
  func::ReturnOp::create(builder, modelOp.getLoc());

  // Register the function with the model.
  if (modelOp.getEvalFn().has_value())
    modelOp.emitWarning() << "Existing model eval function '"
                          << modelOp.getEvalFnAttr().getValue()
                          << "' will be overridden.";
  modelOp.setEvalFnAttr(FlatSymbolRefAttr::get(funcOp.getSymNameAttr()));
  return success();
}
