//===- AssertionExpr.cpp - Slang assertion expression conversion ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "slang/ast/expressions/AssertionExpr.h"

#include "ImportVerilogInternals.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/LTL/LTLOps.h"
#include "circt/Dialect/Moore/MooreOps.h"
#include "circt/Support/LLVM.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Support/LLVM.h"
#include "slang/analysis/AnalysisManager.h"
#include "slang/analysis/AnalyzedAssertion.h"
#include "slang/ast/ASTVisitor.h"
#include "slang/ast/SystemSubroutine.h"
#include "slang/parsing/KnownSystemName.h"

#include <optional>
#include <utility>

using namespace circt;
using namespace ImportVerilog;

// NOLINTBEGIN(misc-no-recursion)
namespace {
struct AssertionExprVisitor {
  Context &context;
  Location loc;
  OpBuilder &builder;

  AssertionExprVisitor(Context &context, Location loc)
      : context(context), loc(loc), builder(context.builder) {}

  /// Helper to convert a range (min, optional max) to MLIR integer attributes
  std::pair<mlir::IntegerAttr, mlir::IntegerAttr>
  convertRangeToAttrs(uint32_t min,
                      std::optional<uint32_t> max = std::nullopt) {
    auto minAttr = builder.getI64IntegerAttr(min);
    mlir::IntegerAttr rangeAttr;
    if (max.has_value()) {
      rangeAttr = builder.getI64IntegerAttr(max.value() - min);
    }
    return {minAttr, rangeAttr};
  }

  /// Add repetition operation to a sequence
  Value createRepetition(Location loc,
                         const slang::ast::SequenceRepetition &repetition,
                         Value &inputSequence) {
    // Extract cycle range
    auto [minRepetitions, repetitionRange] =
        convertRangeToAttrs(repetition.range.min, repetition.range.max);

    using slang::ast::SequenceRepetition;

    // Check if repetition range is required
    if ((repetition.kind == SequenceRepetition::Nonconsecutive ||
         repetition.kind == SequenceRepetition::GoTo) &&
        !repetitionRange) {
      mlir::emitError(loc,
                      repetition.kind == SequenceRepetition::Nonconsecutive
                          ? "Nonconsecutive repetition requires a maximum value"
                          : "GoTo repetition requires a maximum value");
      return {};
    }

    switch (repetition.kind) {
    case SequenceRepetition::Consecutive:
      return ltl::RepeatOp::create(builder, loc, inputSequence, minRepetitions,
                                   repetitionRange);
    case SequenceRepetition::Nonconsecutive:
      return ltl::NonConsecutiveRepeatOp::create(
          builder, loc, inputSequence, minRepetitions, repetitionRange);
    case SequenceRepetition::GoTo:
      return ltl::GoToRepeatOp::create(builder, loc, inputSequence,
                                       minRepetitions, repetitionRange);
    }
    llvm_unreachable("All enum values handled in switch");
  }

  Value visit(const slang::ast::SimpleAssertionExpr &expr) {
    // Handle expression
    auto value = context.convertRvalueExpression(expr.expr);
    if (!value)
      return {};
    auto loc = context.convertLocation(expr.expr.sourceRange);
    auto valueType = value.getType();
    // For assertion instances the value is already the expected type, convert
    // boolean value
    if (!mlir::isa<ltl::SequenceType, ltl::PropertyType, mlir::IntegerType>(
            valueType)) {
      value = context.convertToBool(value);
      value = context.convertToI1(value);
    }
    if (!value)
      return {};

    // Handle repetition
    // The optional repetition is empty, return the converted expression
    if (!expr.repetition.has_value()) {
      return value;
    }

    // There is a repetition, embed the expression into the kind of given
    // repetition
    return createRepetition(loc, expr.repetition.value(), value);
  }

  Value visit(const slang::ast::SequenceConcatExpr &expr) {
    // Create a sequence of delayed operations, combined with a concat operation
    assert(!expr.elements.empty());

    SmallVector<Value> sequenceElements;

    for (const auto &concatElement : expr.elements) {
      Value sequenceValue =
          context.convertAssertionExpression(*concatElement.sequence, loc);
      if (!sequenceValue)
        return {};

      [[maybe_unused]] Type valueType = sequenceValue.getType();
      assert(valueType.isInteger(1) || mlir::isa<ltl::SequenceType>(valueType));

      auto [delayMin, delayRange] =
          convertRangeToAttrs(concatElement.delay.min, concatElement.delay.max);
      auto delayedSequence = ltl::DelayOp::create(builder, loc, sequenceValue,
                                                  delayMin, delayRange);
      sequenceElements.push_back(delayedSequence);
    }

    return builder.createOrFold<ltl::ConcatOp>(loc, sequenceElements);
  }

  Value visit(const slang::ast::UnaryAssertionExpr &expr) {
    auto value = context.convertAssertionExpression(expr.expr, loc);
    if (!value)
      return {};
    using slang::ast::UnaryAssertionOperator;
    switch (expr.op) {
    case UnaryAssertionOperator::Not:
      return ltl::NotOp::create(builder, loc, value);
    case UnaryAssertionOperator::SEventually:
      if (expr.range.has_value()) {
        mlir::emitError(loc, "Strong eventually with range not supported");
        return {};
      } else {
        return ltl::EventuallyOp::create(builder, loc, value);
      }
    case UnaryAssertionOperator::Always: {
      std::pair<mlir::IntegerAttr, mlir::IntegerAttr> attr = {
          builder.getI64IntegerAttr(0), mlir::IntegerAttr{}};
      if (expr.range.has_value()) {
        attr =
            convertRangeToAttrs(expr.range.value().min, expr.range.value().max);
      }
      return ltl::RepeatOp::create(builder, loc, value, attr.first,
                                   attr.second);
    }
    case UnaryAssertionOperator::NextTime: {
      auto minRepetitions = builder.getI64IntegerAttr(1);
      if (expr.range.has_value()) {
        minRepetitions = builder.getI64IntegerAttr(expr.range.value().min);
      }
      return ltl::DelayOp::create(builder, loc, value, minRepetitions,
                                  builder.getI64IntegerAttr(0));
    }
    case UnaryAssertionOperator::Eventually:
    case UnaryAssertionOperator::SNextTime:
    case UnaryAssertionOperator::SAlways:
      mlir::emitError(loc, "unsupported unary operator: ")
          << slang::ast::toString(expr.op);
      return {};
    }
    llvm_unreachable("All enum values handled in switch");
  }

  Value visit(const slang::ast::BinaryAssertionExpr &expr) {
    auto lhs = context.convertAssertionExpression(expr.left, loc);
    auto rhs = context.convertAssertionExpression(expr.right, loc);
    if (!lhs || !rhs)
      return {};
    SmallVector<Value, 2> operands = {lhs, rhs};
    using slang::ast::BinaryAssertionOperator;
    switch (expr.op) {
    case BinaryAssertionOperator::And:
      return ltl::AndOp::create(builder, loc, operands);
    case BinaryAssertionOperator::Or:
      return ltl::OrOp::create(builder, loc, operands);
    case BinaryAssertionOperator::Intersect:
      return ltl::IntersectOp::create(builder, loc, operands);
    case BinaryAssertionOperator::Throughout: {
      auto lhsRepeat = ltl::RepeatOp::create(
          builder, loc, lhs, builder.getI64IntegerAttr(0), mlir::IntegerAttr{});
      return ltl::IntersectOp::create(builder, loc,
                                      SmallVector<Value, 2>{lhsRepeat, rhs});
    }
    case BinaryAssertionOperator::Within: {
      auto constOne =
          hw::ConstantOp::create(builder, loc, builder.getI1Type(), 1);
      auto oneRepeat = ltl::RepeatOp::create(builder, loc, constOne,
                                             builder.getI64IntegerAttr(0),
                                             mlir::IntegerAttr{});
      auto repeatDelay = ltl::DelayOp::create(builder, loc, oneRepeat,
                                              builder.getI64IntegerAttr(1),
                                              builder.getI64IntegerAttr(0));
      auto lhsDelay =
          ltl::DelayOp::create(builder, loc, lhs, builder.getI64IntegerAttr(1),
                               builder.getI64IntegerAttr(0));
      auto combined = ltl::ConcatOp::create(
          builder, loc, SmallVector<Value, 3>{repeatDelay, lhsDelay, constOne});
      return ltl::IntersectOp::create(builder, loc,
                                      SmallVector<Value, 2>{combined, rhs});
    }
    case BinaryAssertionOperator::Iff: {
      auto ored = ltl::OrOp::create(builder, loc, operands);
      auto notOred = ltl::NotOp::create(builder, loc, ored);
      auto anded = ltl::AndOp::create(builder, loc, operands);
      return ltl::OrOp::create(builder, loc,
                               SmallVector<Value, 2>{notOred, anded});
    }
    case BinaryAssertionOperator::Until:
      return ltl::UntilOp::create(builder, loc, operands);
    case BinaryAssertionOperator::UntilWith: {
      auto untilOp = ltl::UntilOp::create(builder, loc, operands);
      auto andOp = ltl::AndOp::create(builder, loc, operands);
      auto notUntil = ltl::NotOp::create(builder, loc, untilOp);
      return ltl::OrOp::create(builder, loc,
                               SmallVector<Value, 2>{notUntil, andOp});
    }
    case BinaryAssertionOperator::Implies: {
      auto notLhs = ltl::NotOp::create(builder, loc, lhs);
      return ltl::OrOp::create(builder, loc,
                               SmallVector<Value, 2>{notLhs, rhs});
    }
    case BinaryAssertionOperator::OverlappedImplication:
      return ltl::ImplicationOp::create(builder, loc, operands);
    case BinaryAssertionOperator::NonOverlappedImplication: {
      auto constOne =
          hw::ConstantOp::create(builder, loc, builder.getI1Type(), 1);
      auto oneDelay = ltl::DelayOp::create(builder, loc, constOne,
                                           builder.getI64IntegerAttr(1),
                                           builder.getI64IntegerAttr(0));
      auto antecedent = ltl::ConcatOp::create(
          builder, loc, SmallVector<Value, 2>{lhs, oneDelay});
      return ltl::ImplicationOp::create(builder, loc,
                                        SmallVector<Value, 2>{antecedent, rhs});
    }
    case BinaryAssertionOperator::OverlappedFollowedBy: {
      auto notRhs = ltl::NotOp::create(builder, loc, rhs);
      auto implication = ltl::ImplicationOp::create(
          builder, loc, SmallVector<Value, 2>{lhs, notRhs});
      return ltl::NotOp::create(builder, loc, implication);
    }
    case BinaryAssertionOperator::NonOverlappedFollowedBy: {
      auto constOne =
          hw::ConstantOp::create(builder, loc, builder.getI1Type(), 1);
      auto notRhs = ltl::NotOp::create(builder, loc, rhs);
      auto oneDelay = ltl::DelayOp::create(builder, loc, constOne,
                                           builder.getI64IntegerAttr(1),
                                           builder.getI64IntegerAttr(0));
      auto antecedent = ltl::ConcatOp::create(
          builder, loc, SmallVector<Value, 2>{lhs, oneDelay});
      auto implication = ltl::ImplicationOp::create(
          builder, loc, SmallVector<Value, 2>{antecedent, notRhs});
      return ltl::NotOp::create(builder, loc, implication);
    }
    case BinaryAssertionOperator::SUntil:
    case BinaryAssertionOperator::SUntilWith:
      mlir::emitError(loc, "unsupported binary operator: ")
          << slang::ast::toString(expr.op);
      return {};
    }
    llvm_unreachable("All enum values handled in switch");
  }

  Value visit(const slang::ast::ClockingAssertionExpr &expr) {
    auto assertionExpr = context.convertAssertionExpression(expr.expr, loc);
    if (!assertionExpr)
      return {};
    return context.convertLTLTimingControl(expr.clocking, assertionExpr);
  }

  /// Emit an error for all other expressions.
  template <typename T>
  Value visit(T &&node) {
    mlir::emitError(loc, "unsupported expression: ")
        << slang::ast::toString(node.kind);
    return {};
  }

  Value visitInvalid(const slang::ast::AssertionExpr &expr) {
    mlir::emitError(loc, "invalid expression");
    return {};
  }
};
} // namespace

/// Helper to cast a builtin integer result back to Moore integer types.
static inline Value castToMoore(OpBuilder &builder, Location loc,
                                Type originalType, Value v) {
  if (auto ty = dyn_cast<moore::IntType>(originalType)) {
    v = moore::FromBuiltinIntOp::create(builder, loc, v);
    if (ty.getDomain() == Domain::FourValued)
      v = moore::IntToLogicOp::create(builder, loc, v);
  }
  return v;
}

/// Returns true if `type` is a fixed-size unpacked array whose elements are
/// packed types or, recursively, such arrays.
static bool isFlattenableUnpackedArray(Type type) {
  auto arrayType = dyn_cast<moore::UnpackedArrayType>(type);
  if (!arrayType || !arrayType.getBitSize())
    return false;
  Type elementType = arrayType.getElementType();
  return isa<moore::PackedType>(elementType) ||
         isFlattenableUnpackedArray(elementType);
}

/// Concatenates the elements of an unpacked array, as accepted by
/// `isFlattenableUnpackedArray`, into a single simple bit vector.
static Value flattenUnpackedArray(Context &context, Value array, Location loc) {
  auto arrayType = cast<moore::UnpackedArrayType>(array.getType());
  SmallVector<Value> elements;
  for (unsigned i = 0, e = arrayType.getSize(); i < e; ++i) {
    Value element = moore::ExtractOp::create(
        context.builder, loc, arrayType.getElementType(), array, i);
    if (isa<moore::UnpackedArrayType>(element.getType()))
      element = flattenUnpackedArray(context, element, loc);
    else
      element = context.materializePackedToSBVConversion(element, loc,
                                                         /*fallible=*/false);
    if (!element)
      return {};
    elements.push_back(element);
  }
  return moore::ConcatOp::create(context.builder, loc, elements);
}

FailureOr<Value> Context::convertSampledValueCallArity1(
    const slang::ast::SystemSubroutine &subroutine, Location loc, Value value,
    Type originalType, Value clockVal) {
  using ksn = slang::parsing::KnownSystemName;
  auto nameId = subroutine.knownNameId;

  // Helper to cast a builtin integer result to a two-valued Moore integer type.
  auto castToTwoValued = [&](Value v) -> Value {
    return moore::FromBuiltinIntOp::create(builder, loc, v);
  };

  switch (nameId) {
  case ksn::Sampled:
    return castToMoore(builder, loc, originalType,
                       ltl::SampledOp::create(builder, loc, value));

  // Translate $fell to ¬x[0] ∧ x[-1]
  case ksn::Fell: {
    auto past =
        ltl::PastOp::create(builder, loc, value, 1, clockVal).getResult();
    return castToTwoValued(comb::ICmpOp::create(
        builder, loc, comb::ICmpPredicate::ugt, past, value, false));
  }

  // Translate $rose to x[0] ∧ ¬x[-1]
  case ksn::Rose: {
    auto past =
        ltl::PastOp::create(builder, loc, value, 1, clockVal).getResult();
    return castToTwoValued(comb::ICmpOp::create(
        builder, loc, comb::ICmpPredicate::ult, past, value, false));
  }

  // Translate $changed to x[0] ≠ x[-1]
  case ksn::Changed: {
    auto past =
        ltl::PastOp::create(builder, loc, value, 1, clockVal).getResult();
    return castToTwoValued(comb::ICmpOp::create(
        builder, loc, comb::ICmpPredicate::ne, past, value, false));
  }

  // Translate $stable to x[0] = x[-1]
  case ksn::Stable: {
    auto past =
        ltl::PastOp::create(builder, loc, value, 1, clockVal).getResult();
    return castToTwoValued(comb::ICmpOp::create(
        builder, loc, comb::ICmpPredicate::eq, past, value, false));
  }

  case ksn::Past:
  case ksn::PastGclk:
    return castToMoore(builder, loc, originalType,
                       ltl::PastOp::create(builder, loc, value, 1, clockVal));

  default:
    return Value{};
  }
}

FailureOr<Value> Context::convertSampledValueCallArity2(
    const slang::ast::SystemSubroutine &subroutine, Location loc,
    Value firstArgVal, Type originalType, Value clockVal,
    const slang::ast::Expression &secondArgExpr) {
  using ksn = slang::parsing::KnownSystemName;
  auto nameId = subroutine.knownNameId;

  switch (nameId) {
  case ksn::Past: {
    // Slang already checks that `number_of_ticks` is a constant integral > 0
    auto ticks = evaluateConstant(secondArgExpr).integer().as<int64_t>();
    assert(ticks && *ticks >= 1 && "slang should reject invalid tick counts");

    return castToMoore(
        builder, loc, originalType,
        ltl::PastOp::create(builder, loc, firstArgVal, *ticks, clockVal));
  }

  default:
    return mlir::emitError(loc) << "second argument for `" << subroutine.name
                                << "` is not yet supported";
  }
}

Value Context::convertSampledValueCallExpression(
    const slang::ast::CallExpression &expr,
    const slang::ast::CallExpression::SystemCallInfo &info, Location loc) {
  using ksn = slang::parsing::KnownSystemName;
  const auto &subroutine = *info.subroutine;
  const slang::ast::TimingControl *clock = nullptr;
  if (subroutine.knownNameId == ksn::PastGclk) {
    const auto *globalClk =
        info.scope->getCompilation().getGlobalClockingAndNoteUse(*info.scope);
    clock = &globalClk->as<slang::ast::ClockingBlockSymbol>().getEvent();
  } else {
    auto clockIt = sampledValueCallClocks.find(&expr);
    if (clockIt != sampledValueCallClocks.end())
      clock = clockIt->second;

    // Non-procedural expressions don't have a clock registered in
    // sampledValueCallClocks but we can get it from their scope's default clock
    if (!clock && !info.scope->isProceduralContext())
      if (const auto *defClk =
              info.scope->getCompilation().getDefaultClocking(*info.scope))
        clock = &defClk->as<slang::ast::ClockingBlockSymbol>().getEvent();
  }

  if (!clock) {
    mlir::emitError(loc) << "could not determine clocking event for `"
                         << expr.getSubroutineName() << "`";
    return {};
  }

  Value clockVal;
  const slang::ast::SignalEventControl *signal = nullptr;
  if (clock->kind == slang::ast::TimingControlKind::SignalEvent) {
    signal = &clock->as<slang::ast::SignalEventControl>();
  } else if (clock->kind == slang::ast::TimingControlKind::EventList) {
    mlir::emitError(loc, "sampled value functions with multiple event "
                         "triggers are not supported");
    return {};
  } else {
    llvm_unreachable("unexpected clock kind for assertion");
  }

  if (signal->edge != slang::ast::EdgeKind::PosEdge) {
    mlir::emitError(
        loc, "sampled value functions are only supported with posedge clocks");
    return {};
  }
  clockVal = convertRvalueExpression(signal->expr);
  if (clockVal)
    clockVal = convertToI1(clockVal);
  if (!clockVal)
    return {};

  auto args = expr.arguments();

  FailureOr<Value> result;
  Value firstArgVal;
  Value firstArgIntVal;
  Type originalType;
  moore::IntType firstArgTy;

  // Slang rejects sampled value calls with no arguments during elaboration.
  assert(!args.empty() && "sampled value call must have at least 1 argument");

  // Convert the first argument to int type.
  firstArgVal = this->convertRvalueExpression(*args[0]);
  if (!firstArgVal)
    return {};
  // `$stable` and `$changed` only compare the sampled value with its past
  // value, which for an unpacked array can be done on the concatenation of
  // its elements.
  using ksn = slang::parsing::KnownSystemName;
  if ((subroutine.knownNameId == ksn::Stable ||
       subroutine.knownNameId == ksn::Changed) &&
      isFlattenableUnpackedArray(firstArgVal.getType())) {
    firstArgVal = flattenUnpackedArray(*this, firstArgVal, loc);
    if (!firstArgVal)
      return {};
  }
  if (isa<moore::PackedType>(firstArgVal.getType())) {
    firstArgVal = materializePackedToSBVConversion(firstArgVal, loc,
                                                   /*fallible=*/false);
    if (!firstArgVal)
      return {};
  }
  firstArgTy = dyn_cast<moore::IntType>(firstArgVal.getType());
  if (!firstArgTy) {
    mlir::emitError(loc) << "expected integer argument for `" << subroutine.name
                         << "`";
    return {};
  }
  // Use the simple bit vector type for converting the result back from a
  // builtin integer. Packed aggregates are converted back to their original
  // type at the end, together with all other results.
  originalType = firstArgTy;
  // If the value is four-valued, we need to map it to two-valued before we
  // cast it to a builtin int
  if (firstArgTy.getDomain() == Domain::FourValued) {
    firstArgVal = builder.createOrFold<moore::LogicToIntOp>(loc, firstArgVal);
  }
  firstArgIntVal =
      builder.createOrFold<moore::ToBuiltinIntOp>(loc, firstArgVal);
  if (!firstArgIntVal)
    return {};

  // Handle sampled value call depending on number of arguments.
  if (args.size() == 1) {
    result = this->convertSampledValueCallArity1(
        subroutine, loc, firstArgIntVal, originalType, clockVal);
  } else if (args.size() == 2) {
    result = this->convertSampledValueCallArity2(
        subroutine, loc, firstArgIntVal, originalType, clockVal, *args[1]);
  } else {
    mlir::emitError(loc) << "`" << subroutine.name << "` with " << args.size()
                         << " arguments is not yet supported";
    return {};
  }

  if (failed(result))
    return {};
  if (*result) {
    auto expectedTy = convertType(*expr.type);
    return materializeConversion(expectedTy, *result, expr.type->isSigned(),
                                 loc);
  }

  mlir::emitError(loc) << "unsupported system call `" << subroutine.name << "`";
  return {};
}

Value Context::convertAssertionExpression(const slang::ast::AssertionExpr &expr,
                                          Location loc) {
  AssertionExprVisitor visitor{*this, loc};
  return expr.visit(visitor);
}
// NOLINTEND(misc-no-recursion)

/// Helper function to convert a value to an i1 value.
Value Context::convertToI1(Value value) {
  if (!value)
    return {};
  auto loc = value.getLoc();
  auto type = dyn_cast<moore::IntType>(value.getType());
  if (!type || type.getBitSize() != 1) {
    mlir::emitError(loc, "expected a 1-bit integer");
    return {};
  }
  if (type.getDomain() == Domain::FourValued) {
    value = moore::LogicToIntOp::create(builder, loc, value);
  }
  return moore::ToBuiltinIntOp::create(builder, loc, value);
}

namespace {
struct AssertionClockVisitor
    : slang::ast::ASTVisitor<AssertionClockVisitor,
                             slang::ast::VisitFlags::AllGood> {
  Context &context;
  const slang::analysis::AnalyzedAssertion &assertion;
  const slang::ast::TimingControl *currentClock = nullptr;

  AssertionClockVisitor(Context &context,
                        const slang::analysis::AnalyzedAssertion &assertion)
      : context(context), assertion(assertion) {}

  void handle(const slang::ast::CallExpression &node) {
    if (currentClock)
      context.sampledValueCallClocks[&node] = currentClock;
    visitDefault(node);
  }

  template <typename T>
  std::enable_if_t<std::is_base_of_v<slang::ast::AssertionExpr, T>>
  handle(const T &node) {
    auto *prevClock = currentClock;
    if (auto *clk = assertion.getClock(node))
      currentClock = clk;
    visitDefault(node);
    currentClock = prevClock;
  }
};
} // namespace

void Context::populateSampledValueClocks() {
  compilation.freeze();
  slang::analysis::AnalysisManager am;
  am.addListener([this](const slang::analysis::AnalyzedAssertion &assertion) {
    AssertionClockVisitor visitor{*this, assertion};
    assertion.getRoot().visit(visitor);
  });
  // AnalyzedProcedure captures both procedures and continuous assignments
  am.addListener([this](const slang::analysis::AnalyzedProcedure &procedure) {
    if (const auto clock = procedure.getInferredClock())
      for (const auto *call : procedure.getCallExpressions())
        sampledValueCallClocks[call] = clock;
  });
  am.analyze(compilation);
  compilation.unfreeze();
}
