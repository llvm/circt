//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass generates a self-contained simulation driver for every `arc.model`
// in the module, so that the model can be run directly through the arcilator
// JIT without a hand-written driver loop.
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Arc/ArcOps.h"
#include "circt/Dialect/Arc/ArcPasses.h"
#include "circt/Dialect/Arc/ArcTypes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"

namespace circt {
namespace arc {
#define GEN_PASS_DEF_GENERATEDRIVER
#include "circt/Dialect/Arc/ArcPasses.h.inc"
} // namespace arc
} // namespace circt

using namespace mlir;
using namespace circt;
using namespace arc;

//===----------------------------------------------------------------------===//
// Generate Simulation Drivers
//===----------------------------------------------------------------------===//

namespace {
struct GenerateDriverPass
    : public arc::impl::GenerateDriverBase<GenerateDriverPass> {
  void runOnOperation() override;
  void generateDriver(ModelOp modelOp, SymbolTable &symbolTable);
};
} // namespace

void GenerateDriverPass::runOnOperation() {
  auto &symbolTable = getAnalysis<SymbolTable>();
  for (auto modelOp : getOperation().getOps<ModelOp>())
    generateDriver(modelOp, symbolTable);
}

/// Generate a `func.func @<model>_main` that runs the given model to
/// completion and returns its termination status.
void GenerateDriverPass::generateDriver(ModelOp modelOp,
                                        SymbolTable &symbolTable) {
  auto *context = &getContext();
  auto loc = modelOp.getLoc();
  auto i64Type = IntegerType::get(context, 64);
  auto instanceType = SimModelInstanceType::get(
      context, FlatSymbolRefAttr::get(modelOp.getSymNameAttr()));

  // Create the driver function as a sibling placed before the model. The symbol
  // table uniquifies the name if it happens to collide.
  OpBuilder builder(modelOp);
  auto funcName = builder.getStringAttr(modelOp.getSymName() + "_main");
  auto funcType = builder.getFunctionType({}, {i64Type});
  auto funcOp = func::FuncOp::create(builder, loc, funcName, funcType);
  symbolTable.insert(funcOp);
  builder.setInsertionPointToStart(funcOp.addEntryBlock());

  // Instantiate the model and run it until it goes quiescent or terminates.
  // The instance reports the final termination status, which the driver
  // returns.
  auto instanceOp = SimInstantiateOp::create(builder, loc);
  func::ReturnOp::create(builder, loc, instanceOp.getStatus());
  auto *instanceBlock = builder.createBlock(&instanceOp.getBody());
  auto instance = instanceBlock->addArgument(instanceType, loc);
  SimRunOp::create(builder, loc, instance);
}
