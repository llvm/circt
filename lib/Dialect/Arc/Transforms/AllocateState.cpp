//===- AllocateState.cpp --------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Arc/ArcConstants.h"
#include "circt/Dialect/Arc/ArcOps.h"
#include "circt/Dialect/Arc/ArcPasses.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "arc-allocate-state"

namespace circt {
namespace arc {
#define GEN_PASS_DEF_ALLOCATESTATE
#include "circt/Dialect/Arc/ArcPasses.h.inc"
} // namespace arc
} // namespace circt

using namespace mlir;
using namespace circt;
using namespace arc;

//===----------------------------------------------------------------------===//
// Pass Implementation
//===----------------------------------------------------------------------===//

namespace {

struct AllocateStatePass
    : public arc::impl::AllocateStateBase<AllocateStatePass> {

  using AllocateStateBase::AllocateStateBase;

  void runOnOperation() override;
  void tapNamedState(AllocStateOp allocOp, IntegerAttr offset);

  SmallVector<Attribute> traceTaps;
};
} // namespace

void AllocateStatePass::runOnOperation() {
  traceTaps.clear();

  ModelOp modelOp = getOperation();
  LLVM_DEBUG(llvm::dbgs() << "Allocating state in `" << modelOp.getName()
                          << "`\n");

  // Helper function to allocate storage aligned to its own size, or 16 bytes
  // at most. The model header occupies the beginning of the storage.
  unsigned currentByte = kStateOffset;
  auto allocBytes = [&](unsigned numBytes) {
    currentByte = llvm::alignToPowerOf2(
        currentByte, llvm::bit_ceil(std::min(numBytes, 16U)));
    unsigned offset = currentByte;
    currentByte += numBytes;
    return offset;
  };

  OpBuilder builder(modelOp);
  Block *block = &modelOp.getBodyBlock();
  Value arcContext = block->getArgument(0);

  // Helper function to replace all uses of an allocated state with a single
  // accessor placed right behind the allocation. The accessor's offset is
  // relative to the model state behind the context header.
  auto replaceUses = [&](Operation *op, IntegerAttr offset) {
    assert(op->getNumResults() == 1);
    auto result = op->getResult(0);
    if (result.use_empty())
      return;
    builder.setInsertionPointAfter(op);
    result.replaceAllUsesWith(ContextStateOffsetOp::create(
        builder, result.getLoc(), result.getType(), arcContext,
        offset.getInt() - kStateOffset));
  };

  // Allocate storage for the allocations. They can only be located in the
  // model's body block, and are placed into the model's storage.
  for (auto &op : llvm::make_early_inc_range(*block)) {
    if (isa<AllocStateOp, RootInputOp, RootOutputOp>(&op)) {
      auto result = op.getResult(0);
      unsigned numBytes = cast<StateType>(result.getType()).getByteWidth();
      auto offset = builder.getI32IntegerAttr(allocBytes(numBytes));
      op.setAttr("offset", offset);
      // Tap before replacing the uses, since tapping annotates the users.
      if (insertTraceTaps)
        if (auto allocStateOp = dyn_cast<AllocStateOp>(&op))
          tapNamedState(allocStateOp, offset);
      replaceUses(&op, offset);
      continue;
    }

    if (auto memOp = dyn_cast<AllocMemoryOp>(&op)) {
      auto memType = memOp.getType();
      unsigned stride = memType.getStride();
      unsigned numBytes = memType.getNumWords() * stride;
      auto offset = builder.getI32IntegerAttr(allocBytes(numBytes));
      memOp->setAttr("offset", offset);
      memOp->setAttr("stride", builder.getI32IntegerAttr(stride));
      replaceUses(&op, offset);
    }
  }

  modelOp.setStorageBytes(currentByte);
  if (!traceTaps.empty())
    modelOp.setTraceTapsAttr(ArrayAttr::get(modelOp.getContext(), traceTaps));
}

/// Create a TraceTap attribute for the given `allocOp` if it carries one or
/// more names. Annotates all StateWriteOp users of the allocated state to
/// preserve the association between the write operations and the signal.
void AllocateStatePass::tapNamedState(AllocStateOp allocOp,
                                      IntegerAttr offset) {
  TraceTapAttr tapAttr;
  auto valueType = cast<StateType>(allocOp.getType()).getType();
  auto typeAttr = TypeAttr::get(valueType);
  // Check for "name" or "names" attribute
  if (auto namesAttr = allocOp->getAttrOfType<ArrayAttr>("names")) {
    if (!namesAttr.empty()) {
      tapAttr = TraceTapAttr::get(allocOp.getContext(), typeAttr,
                                  offset.getValue().getZExtValue(), namesAttr);
    }
  } else if (auto nameAttr = allocOp->getAttrOfType<StringAttr>("name")) {
    auto arrayAttr = ArrayAttr::get(nameAttr.getContext(), {nameAttr});
    tapAttr = TraceTapAttr::get(allocOp.getContext(), typeAttr,
                                offset.getValue().getZExtValue(), arrayAttr);
  }
  if (!tapAttr)
    return;
  traceTaps.push_back(tapAttr);
  // Annotate the StateWrite users with the current ModelOp and the newly
  // created tap's index in the array.
  auto indexAttr = IntegerAttr::get(
      IntegerType::get(allocOp.getContext(), 64,
                       IntegerType::SignednessSemantics::Unsigned),
      traceTaps.size() - 1);
  auto modelSymAttr = FlatSymbolRefAttr::get(getOperation().getSymNameAttr());

  for (auto *user : allocOp.getResult().getUsers()) {
    if (auto writeUser = dyn_cast<StateWriteOp>(user)) {
      // TODO: Can a StateWriteOp be shared across models?
      assert(!(writeUser.getTraceTapIndex() || writeUser.getTraceTapModel()));
      writeUser.setTraceTapIndexAttr(indexAttr);
      writeUser.setTraceTapModelAttr(modelSymAttr);
    }
  }
}
