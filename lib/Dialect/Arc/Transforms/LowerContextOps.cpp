//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Lower ops that need the model context, such as reading the current time or
// terminating the simulation, to their Arc counterparts. These Arc ops operate
// on the model's context explicitly, which is only available once the model
// has been formed. This pass runs much earlier, so it uses an
// `arc.inferred_context` as a placeholder. The ops can therefore be lowered
// uniformly wherever they appear: in module bodies, processes, initial and
// final procedures, and functions. Later passes move the ops to their final
// location, and the `arc-infer-context` pass resolves the placeholder to the
// context available there.
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Arc/ArcOps.h"
#include "circt/Dialect/Arc/ArcPasses.h"
#include "circt/Dialect/LLHD/LLHDOps.h"
#include "circt/Dialect/Sim/SimOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/TypeSwitch.h"

namespace circt {
namespace arc {
#define GEN_PASS_DEF_LOWERCONTEXTOPSPASS
#include "circt/Dialect/Arc/ArcPasses.h.inc"
} // namespace arc
} // namespace circt

using namespace circt;
using namespace arc;
using namespace mlir;

namespace {
struct LowerContextOpsPass
    : public arc::impl::LowerContextOpsPassBase<LowerContextOpsPass> {
protected:
  void runOnOperation() override;
};
} // namespace

/// Replace `llhd.current_time` with an `arc.current_time` read of the model's
/// time, converted back to an `!llhd.time` value.
static void lower(llhd::CurrentTimeOp op, IRRewriter &rewriter) {
  auto context = InferredContextOp::create(rewriter, op.getLoc());
  auto time = CurrentTimeOp::create(rewriter, op.getLoc(), context);
  rewriter.replaceOpWithNewOp<llhd::IntToTimeOp>(op, time);
}

/// Replace `sim.terminate` with an `arc.terminate`. The `verbose` flag is not
/// preserved.
static void lower(sim::TerminateOp op, IRRewriter &rewriter) {
  auto context = InferredContextOp::create(rewriter, op.getLoc());
  TerminateOp::create(rewriter, op.getLoc(), context, op.getSuccessAttr());
  rewriter.eraseOp(op);
}

void LowerContextOpsPass::runOnOperation() {
  IRRewriter rewriter(&getContext());
  getOperation()->walk([&](Operation *op) {
    TypeSwitch<Operation *>(op).Case<llhd::CurrentTimeOp, sim::TerminateOp>(
        [&](auto op) {
          rewriter.setInsertionPoint(op);
          lower(op, rewriter);
        });
  });
}
