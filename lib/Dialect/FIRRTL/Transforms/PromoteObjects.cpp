//===- PromoteObjects.cpp - Promote objects to SSA values -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "circt/Dialect/FIRRTL/Passes.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseMap.h"

namespace circt {
namespace firrtl {
#define GEN_PASS_DEF_PROMOTEOBJECTS
#include "circt/Dialect/FIRRTL/Passes.h.inc"
} // namespace firrtl
} // namespace circt

using namespace mlir;
using namespace circt;
using namespace circt::firrtl;

static FailureOr<SmallVector<PropAssignOp>> collectInputs(ObjectOp object) {
  auto type = object.getType();
  auto *block = object->getBlock();
  SmallVector<PropAssignOp> assignments(type.getNumElements());
  for (auto *user : object->getUsers()) {
    auto field = dyn_cast<ObjectSubfieldOp>(user);
    if (!field || type.getElement(field.getIndex()).direction == Direction::Out)
      continue;
    if (field->getBlock() != block)
      return failure();
    for (auto &use : field->getUses()) {
      auto assign = dyn_cast<PropAssignOp>(use.getOwner());
      auto &slot = assignments[field.getIndex()];
      if (!assign || assign->getBlock() != block ||
          use.getOperandNumber() != 0 || slot)
        return failure();
      slot = assign;
    }
  }

  SmallVector<PropAssignOp> result;
  for (auto [assign, element] : llvm::zip(assignments, type.getElements())) {
    if (element.direction != Direction::In)
      continue;
    if (!assign)
      return failure();
    result.push_back(assign);
  }
  return result;
}

namespace {
struct PromoteObjectsPass
    : public circt::firrtl::impl::PromoteObjectsBase<PromoteObjectsPass> {
protected:
  void runOnOperation() override {
    auto *block = getOperation().getBodyBlock();
    DenseMap<Operation *, size_t> positions;
    bool changed = false;
    for (auto it = block->begin(); it != block->end(); ++it) {
      auto object = dyn_cast<ObjectOp>(&*it);
      if (!object)
        continue;
      if (positions.empty())
        for (auto [index, op] : llvm::enumerate(*block))
          positions[&op] = index;
      if (auto create = promoteObject(object, positions)) {
        it = create->getIterator();
        changed = true;
      }
    }
    if (!changed)
      markAllAnalysesPreserved();
  }

private:
  ObjectCreateOp promoteObject(ObjectOp object,
                               DenseMap<Operation *, size_t> &positions) {
    auto position = positions.lookup(object);
    DenseMap<Operation *, SmallVector<PropAssignOp>> objectInputs;
    // Visit state: false = in progress, true = done.
    DenseMap<Operation *, bool> visited;
    // Pending visits: false = start, true = finish.
    SmallVector<std::pair<Operation *, bool>> worklist{{object, false}};
    SmallVector<Operation *> order;
    while (!worklist.empty()) {
      auto [op, exiting] = worklist.pop_back_val();
      if (exiting) {
        visited[op] = true;
        order.push_back(op);
        continue;
      }
      auto [it, inserted] = visited.try_emplace(op, false);
      if (!inserted) {
        // Revisiting an active DFS node indicates a cycle.
        if (!it->second)
          return {};
        continue;
      }

      auto pushOperand = [&](Value operand) -> LogicalResult {
        auto *def = operand.getDefiningOp();
        if (!def)
          return success();
        auto posIt = positions.find(def);
        if (posIt == positions.end())
          return failure();
        if (posIt->second >= position)
          worklist.emplace_back(def, false);
        return success();
      };

      worklist.emplace_back(op, true);
      if (auto dependency = dyn_cast<ObjectOp>(op)) {
        auto inputs = collectInputs(dependency);
        if (failed(inputs))
          return {};
        for (auto assign : llvm::reverse(*inputs))
          if (failed(pushOperand(assign.getSrc())))
            return {};
        objectInputs.try_emplace(op, std::move(*inputs));
      } else {
        if (op->getNumRegions() ||
            (!isa<WireOp, ObjectCreateOp>(op) && !mlir::isPure(op)))
          return {};
        for (auto operand : llvm::reverse(op->getOperands()))
          if (failed(pushOperand(operand)))
            return {};
      }
    }

    OpBuilder builder(object);
    ObjectCreateOp create;
    for (auto *op : order) {
      auto declaration = dyn_cast<ObjectOp>(op);
      if (!declaration) {
        op->moveBefore(object);
        positions[op] = position;
        continue;
      }
      auto &assignments = objectInputs[op];
      SmallVector<Value> inputs;
      for (auto assign : assignments)
        inputs.push_back(assign.getSrc());
      create = ObjectCreateOp::create(builder, declaration.getLoc(),
                                      declaration.getType(),
                                      declaration.getNameAttr(), inputs);
      positions[create] = position;
      for (auto assign : assignments) {
        positions.erase(assign);
        assign.erase();
        ++numRemoved;
      }
      for (auto *user : llvm::make_early_inc_range(declaration->getUsers()))
        if (auto field = dyn_cast<ObjectSubfieldOp>(user))
          if (declaration.getType().getElement(field.getIndex()).direction ==
              Direction::In) {
            positions.erase(field);
            field.erase();
            ++numRemoved;
          }
      declaration.replaceAllUsesWith(create.getResult());
      positions.erase(declaration);
      declaration.erase();
      ++numObjectsConverted;
      ++numRemoved;
    }
    return create;
  }
};
} // namespace
