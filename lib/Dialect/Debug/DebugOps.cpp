//===- DebugOps.cpp - Debug dialect operations ----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Debug/DebugOps.h"
#include "mlir/IR/OpImplementation.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace circt;
using namespace debug;
using namespace mlir;

ParseResult debug::parseOptionalScope(OpAsmParser &parser,
                                      SmallVectorImpl<Value> &operands) {
  if (failed(parser.parseOptionalKeyword("scope")))
    return success();

  OpAsmParser::UnresolvedOperand scope;
  if (parser.parseOperand(scope))
    return failure();

  // A forward reference can precede the first Debug op in the file.
  auto *context = parser.getContext();
  context->getOrLoadDialect<DebugDialect>();
  return parser.resolveOperand(scope, ScopeType::get(context), operands);
}

bool debug::setImplicitScope(Operation *op, Value scope) {
  return llvm::TypeSwitch<Operation *, bool>(op)
      .Case<VariableOp, ScopeOp, InstanceOp>([&](auto decl) {
        if (scope && !decl.getScope())
          decl.getScopeMutable().assign(scope);
        return true;
      })
      .Default(false);
}

void debug::mergeScopeCopies(Block &block) {
  // HW permits forward references. Merge parents first so a child's key
  // always uses the surviving parent, regardless of textual order.
  auto getParent = [](Operation *op) {
    return op->getNumOperands() ? op->getOperand(0) : Value{};
  };
  DenseSet<Operation *> seen;
  SmallVector<Operation *> ordered;
  for (auto &op : block) {
    size_t start = ordered.size();
    auto *scope = &op;
    while (scope && scope->getBlock() == &block &&
           isa<ScopeOp, InstanceOp>(scope) &&
           scope->getAttrOfType<DistinctAttr>(scopeIdAttrName) &&
           seen.insert(scope).second) {
      ordered.push_back(scope);
      auto parent = getParent(scope);
      scope = parent ? parent.getDefiningOp() : nullptr;
    }
    std::reverse(ordered.begin() + start, ordered.end());
  }

  DenseMap<std::pair<Attribute, Value>, Value> scopes;
  for (auto *op : ordered) {
    auto id = op->getAttr(scopeIdAttrName);
    Value parent = getParent(op);
    if (parent && parent.getDefiningOp<CurrentScopeOp>())
      parent = {};
    auto [it, inserted] =
        scopes.try_emplace(std::make_pair(id, parent), op->getResult(0));
    if (!inserted) {
      op->getResult(0).replaceAllUsesWith(it->second);
      op->erase();
    }
  }
}

//===----------------------------------------------------------------------===//
// StructOp
//===----------------------------------------------------------------------===//

ParseResult StructOp::parse(OpAsmParser &parser, OperationState &result) {
  // Parse the struct fields.
  SmallVector<Attribute> names;
  SmallVector<OpAsmParser::UnresolvedOperand, 16> operands;
  std::string nameBuffer;
  auto parseField = [&]() {
    nameBuffer.clear();
    if (parser.parseString(&nameBuffer) || parser.parseColon() ||
        parser.parseOperand(operands.emplace_back()))
      return failure();
    names.push_back(StringAttr::get(parser.getContext(), nameBuffer));
    return success();
  };
  if (parser.parseCommaSeparatedList(AsmParser::Delimiter::Braces, parseField))
    return failure();

  // Parse the attribute dictionary.
  if (parser.parseOptionalAttrDict(result.attributes))
    return failure();

  // Parse the field types, if there are any fields.
  SmallVector<Type> types;
  if (!operands.empty()) {
    if (parser.parseColon())
      return failure();
    auto typesLoc = parser.getCurrentLocation();
    if (parser.parseTypeList(types))
      return failure();
    if (types.size() != operands.size())
      return parser.emitError(typesLoc,
                              "number of fields and types must match");
  }

  // Resolve the operands.
  for (auto [operand, type] : llvm::zip(operands, types))
    if (parser.resolveOperand(operand, type, result.operands))
      return failure();

  // Finalize the op.
  result.addAttribute("names", ArrayAttr::get(parser.getContext(), names));
  result.addTypes(StructType::get(parser.getContext()));
  return success();
}

void StructOp::print(OpAsmPrinter &printer) {
  printer << " {";
  llvm::interleaveComma(llvm::zip(getFields(), getNames()), printer.getStream(),
                        [&](auto pair) {
                          auto [field, name] = pair;
                          printer.printAttribute(name);
                          printer << ": ";
                          printer.printOperand(field);
                        });
  printer << '}';
  printer.printOptionalAttrDict(getOperation()->getAttrs(), {"names"});
  if (!getFields().empty()) {
    printer << " : ";
    printer << getFields().getTypes();
  }
}

//===----------------------------------------------------------------------===//
// ArrayOp
//===----------------------------------------------------------------------===//

ParseResult ArrayOp::parse(OpAsmParser &parser, OperationState &result) {
  // Parse the elements, attributes and types.
  SmallVector<OpAsmParser::UnresolvedOperand, 16> operands;
  if (parser.parseOperandList(operands, AsmParser::Delimiter::Square) ||
      parser.parseOptionalAttrDict(result.attributes))
    return failure();

  // Resolve the operands.
  if (!operands.empty()) {
    Type type;
    if (parser.parseColon() || parser.parseType(type))
      return failure();
    for (auto operand : operands)
      if (parser.resolveOperand(operand, type, result.operands))
        return failure();
  }

  // Finalize the op.
  result.addTypes(ArrayType::get(parser.getContext()));
  return success();
}

void ArrayOp::print(OpAsmPrinter &printer) {
  printer << " [";
  printer << getElements();
  printer << ']';
  printer.printOptionalAttrDict(getOperation()->getAttrs());
  if (!getElements().empty()) {
    printer << " : ";
    printer << getElements()[0].getType();
  }
}

//===----------------------------------------------------------------------===//
// Generated operation code
//===----------------------------------------------------------------------===//
#define GET_OP_CLASSES
#include "circt/Dialect/Debug/Debug.cpp.inc"

//===----------------------------------------------------------------------===//
// ModuleOp
//===----------------------------------------------------------------------===//

StringAttr ModuleOp::getNameAttr() { return getSymNameAttr(); }

SymbolTable::Visibility ModuleOp::getVisibility() {
  return SymbolTable::Visibility::Public;
}

void ModuleOp::setVisibility(SymbolTable::Visibility) {}

LogicalResult ModuleOp::verify() {
  if (getTypeName().empty())
    return emitOpError("has an empty type name");
  return success();
}

//===----------------------------------------------------------------------===//
// InstanceOp
//===----------------------------------------------------------------------===//

LogicalResult InstanceOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  auto moduleRef = getModuleRefAttr();
  if (!symbolTable.lookupNearestSymbolFrom<ModuleOp>(*this, moduleRef))
    return emitOpError() << "references unknown debug module " << moduleRef;
  return success();
}

//===----------------------------------------------------------------------===//
// ValueOp
//===----------------------------------------------------------------------===//

LogicalResult ValueOp::verify() {
  // Final IR is expected to have >=1 user (dbg.variable/dbg.struct/dbg.array).
  if (!llvm::all_of(getResult().getUsers(), [](Operation *user) {
        return isa<VariableOp, StructOp, ArrayOp>(user);
      }))
    return emitOpError(
        "must only be used as an operand of dbg.variable, dbg.struct, or "
        "dbg.array");

  return success();
}

//===----------------------------------------------------------------------===//
// EnumOp
//===----------------------------------------------------------------------===//

LogicalResult EnumOp::verify() {
  if (getVariantsMap().empty())
    return emitOpError("variantsMap must not be empty");

  llvm::SmallDenseSet<int64_t> seenValues{};
  for (auto namedAttr : getVariantsMap()) {
    auto intAttr = dyn_cast<IntegerAttr>(namedAttr.getValue());
    if (!intAttr)
      return emitOpError("variantsMap entry '")
             << namedAttr.getName().getValue()
             << "' must be an IntegerAttr, got " << namedAttr.getValue();
    if (!intAttr.getType().isSignlessInteger())
      return emitOpError() << "variant '" << namedAttr.getName().getValue()
                           << "' must have a signless integer value";
    auto value = intAttr.getInt();
    if (!seenValues.insert(value).second)
      return emitOpError("duplicate enum value ") << value;
  }
  return success();
}
