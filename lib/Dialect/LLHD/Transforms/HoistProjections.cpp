//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/LLHD/LLHDOps.h"
#include "circt/Dialect/LLHD/LLHDPasses.h"
#include "circt/Support/ProceduralRegionTrait.h"
#include "mlir/IR/Matchers.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/LogicalResult.h"

#define DEBUG_TYPE "llhd-hoist-projections"

namespace circt {
namespace llhd {
#define GEN_PASS_DEF_HOISTPROJECTIONSPASS
#include "circt/Dialect/LLHD/LLHDPasses.h.inc"
} // namespace llhd
} // namespace circt

using namespace mlir;
using namespace circt;
using namespace llhd;

/// Hoist a signal projection one level out of the procedural region it is
/// nested in. Returns success if the projection was hoisted, failure otherwise.
static LogicalResult hoistProjection(Operation *op) {
  auto *parentOp = op->getParentOp();
  if (!parentOp || !parentOp->hasTrait<ProceduralRegion>())
    return failure();

  // Collect the operands defined inside the region. These have to be cloned
  // alongside the projection, which we only support for constants.
  auto *parentRegion = op->getParentRegion();
  SmallVector<OpOperand *> operandsToClone;
  for (auto &operand : op->getOpOperands()) {
    if (!parentRegion->isAncestor(operand.get().getParentRegion()))
      continue;
    if (!matchPattern(operand.get(), m_Constant()))
      return failure();
    operandsToClone.push_back(&operand);
  }

  // Move the projection in front of the region, along with clones of its
  // constant operands.
  LLVM_DEBUG(llvm::dbgs() << "Hoisting " << *op << "\n");
  op->moveBefore(parentOp);
  OpBuilder builder(op);
  for (auto *operand : operandsToClone) {
    auto *constOp = builder.clone(*operand->get().getDefiningOp());
    operand->set(constOp->getResult(0));
  }
  return success();
}

namespace {
struct HoistProjectionsPass
    : public llhd::impl::HoistProjectionsPassBase<HoistProjectionsPass> {
protected:
  void runOnOperation() override;
};
} // namespace

void HoistProjectionsPass::runOnOperation() {
  // Collect the projections in pre-order, such that projections are visited
  // before projections derived from them. This allows chains of projections to
  // be hoisted in a single sweep.
  SmallVector<Operation *> projections;
  getOperation()->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (isa<SigExtractOp, SigArraySliceOp, SigArrayGetOp, SigStructExtractOp>(
            op) &&
        isInProceduralRegion(op))
      projections.push_back(op);
  });

  // Hoist each projection out of as many procedural regions as possible.
  for (auto *op : projections) {
    bool hoisted = false;
    while (succeeded(hoistProjection(op)))
      hoisted = true;
    if (hoisted)
      ++numProjectionsHoisted;
  }
}
