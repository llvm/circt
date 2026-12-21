//===- EmitUHDI.cpp - UHDI debug info emission ----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Each hardware module and dbg.scope contributes a source declaration and
// a binding. The binding maps each variable to its value in the netlist.
//
//===----------------------------------------------------------------------===//

#include "DebugInfoUtils.h"
#include "circt/Analysis/DebugInfo.h"
#include "circt/Dialect/Debug/DebugOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/SV/SVOps.h"
#include "circt/Dialect/Seq/SeqOps.h"
#include "circt/Support/Version.h"
#include "circt/Target/DebugInfo.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/JSON.h"

using namespace circt;
namespace json = llvm::json;

static std::optional<StringRef> getInputPortName(Value value) {
  auto arg = dyn_cast<mlir::BlockArgument>(value);
  if (!arg)
    return std::nullopt;

  auto module = dyn_cast<hw::HWModuleOp>(arg.getOwner()->getParentOp());
  if (!module)
    return std::nullopt;

  return module.getPort(module.getPortIdForInputId(arg.getArgNumber()))
      .getVerilogName();
}

static std::optional<StringRef> getOutputPortName(Value value) {
  for (auto &use : value.getUses()) {
    if (!isa<hw::OutputOp>(use.getOwner()))
      continue;
    auto module = cast<hw::HWModuleOp>(use.getOwner()->getParentOp());
    return module.getPort(module.getPortIdForOutputId(use.getOperandNumber()))
        .getVerilogName();
  }
  return std::nullopt;
}

static std::optional<StringRef> getDeclaredName(Operation *op) {
  if (!isa_and_nonnull<hw::WireOp, sv::WireOp, sv::RegOp, sv::LogicOp,
                       sv::VarOp, seq::FirRegOp>(op))
    return std::nullopt;

  if (auto name = op->getAttrOfType<mlir::StringAttr>("hw.verilogName");
      name && !name.empty())
    return name.getValue();
  if (auto name = op->getAttrOfType<mlir::StringAttr>("name");
      name && !name.empty())
    return name.getValue();
  return std::nullopt;
}

/// Resolve a direct reference or a value carried by an output port.
static std::optional<StringRef> getSignalName(Value value) {
  if (auto name = getInputPortName(value))
    return name;
  if (auto read = value.getDefiningOp<sv::ReadInOutOp>()) {
    if (auto name = getInputPortName(read.getInput()))
      return name;
    if (auto name = getDeclaredName(read.getInput().getDefiningOp()))
      return name;
  }
  if (auto name = getDeclaredName(value.getDefiningOp()))
    return name;
  return getOutputPortName(value);
}

static json::Value getLeafValue(Value value) {
  if (auto c = value.getDefiningOp<hw::ConstantOp>()) {
    auto bits = c.getValue();
    if (bits.getBitWidth() == 0)
      return json::Object{{"$zero_width", true}};
    std::string text = "0b";
    for (unsigned i = bits.getBitWidth(); i-- > 0;)
      text += bits[i] ? '1' : '0';
    return json::Object{{"$const", std::move(text)}};
  }
  if (auto name = getSignalName(value))
    return *name;
  return json::Object{{"$optimized_out", true}};
}

namespace {
struct Emitter {
  StringRef netlistFile;
  json::Array types, files, bindings;
  json::Object original, generated;
  llvm::StringMap<unsigned> typeIDs;
  llvm::StringMap<unsigned> sourceFiles, generatedFiles;
  llvm::StringSet<> moduleKeys;
  llvm::SmallPtrSet<Value, 8> activeValues;

  unsigned intern(json::Object type);
  std::optional<json::Object> describe(mlir::Type type);
  std::optional<json::Object> describe(Value value, json::Value &binding);
  void addLocation(json::Object &object, Location loc, bool emitted = false);
  void emitModule(DIModule &module);
};
} // namespace

/// Intern complete type descriptions. Two types can share a name but have
/// different shapes, and a field refers to its type by index.
unsigned Emitter::intern(json::Object type) {
  json::Value value(std::move(type));
  std::string key;
  llvm::raw_string_ostream(key) << value;
  auto [it, inserted] = typeIDs.try_emplace(key, types.size());
  if (inserted)
    types.push_back(std::move(value));
  return it->second;
}

// NOLINTBEGIN(misc-no-recursion)
std::optional<json::Object> Emitter::describe(mlir::Type type) {
  type = hw::getCanonicalType(type);
  if (auto inout = dyn_cast<hw::InOutType>(type))
    return describe(inout.getElementType());
  if (isa<seq::ClockType>(type))
    return json::Object{{"kind", "clock"}};
  if (auto str = dyn_cast<hw::StructType>(type)) {
    json::Array fields;
    for (auto field : str.getElements()) {
      auto child = describe(field.type);
      if (!child)
        return std::nullopt;
      fields.push_back(json::Object{{"name", field.name.getValue()},
                                    {"type", intern(std::move(*child))}});
    }
    return json::Object{{"kind", "struct"}, {"fields", std::move(fields)}};
  }
  if (auto array = dyn_cast<hw::ArrayType>(type)) {
    auto elem = describe(array.getElementType());
    if (!elem)
      return std::nullopt;
    return json::Object{{"kind", "vector"},
                        {"elem", intern(std::move(*elem))},
                        {"size", array.getNumElements()}};
  }
  if (auto width = hw::getBitWidth(type); width >= 0)
    return json::Object{{"kind", "uint"}, {"width", width}};
  return std::nullopt;
}

/// Build the type and the binding together so their fields stay aligned.
std::optional<json::Object> Emitter::describe(Value value,
                                              json::Value &binding) {
  // Hardware modules are graph regions. Reject cyclic debug aggregates.
  if (!activeValues.insert(value).second)
    return std::nullopt;
  llvm::scope_exit cleanup([&] { activeValues.erase(value); });
  if (auto wrapper = value.getDefiningOp<debug::ValueOp>()) {
    auto type = describe(wrapper.getValue(), binding);
    if (type && wrapper.getTypeName())
      (*type)["name"] = *wrapper.getTypeName();
    return type;
  }
  if (auto str = value.getDefiningOp<debug::StructOp>()) {
    json::Object values;
    json::Array fields;
    for (auto [name, field] :
         llvm::zip(str.getNames().getAsValueRange<mlir::StringAttr>(),
                   str.getFields())) {
      auto [it, inserted] = values.try_emplace(name, nullptr);
      if (!inserted)
        return std::nullopt;
      auto type = describe(field, it->second);
      if (!type)
        return std::nullopt;
      fields.push_back(
          json::Object{{"name", name}, {"type", intern(std::move(*type))}});
    }
    binding = std::move(values);
    return json::Object{{"kind", "struct"}, {"fields", std::move(fields)}};
  }
  if (auto array = value.getDefiningOp<debug::ArrayOp>()) {
    json::Array values;
    std::optional<unsigned> elem;
    for (auto field : array.getElements()) {
      json::Value item = nullptr;
      auto type = describe(field, item);
      if (!type)
        return std::nullopt;
      auto id = intern(std::move(*type));
      if (elem && *elem != id)
        return std::nullopt;
      elem = id;
      values.push_back(std::move(item));
    }
    if (!elem)
      return std::nullopt;
    binding = std::move(values);
    return json::Object{{"kind", "vector"},
                        {"elem", *elem},
                        {"size", array.getElements().size()}};
  }
  if (auto op = value.getDefiningOp<debug::EnumOp>()) {
    auto base = describe(op.getValue(), binding);
    if (!base)
      return std::nullopt;
    json::Object values;
    for (auto variant : op.getVariantsMap()) {
      auto tag = cast<mlir::IntegerAttr>(variant.getValue()).getValue();
      values[variant.getName().getValue()] =
          tag.getActiveBits() <= 64
              ? json::Value(tag.getZExtValue())
              : json::Value(llvm::toString(tag, 10, false));
    }
    return json::Object{{"kind", "enum"},
                        {"base", intern(std::move(*base))},
                        {"values", std::move(values)},
                        {"name", op.getEnumTypeName()}};
  }
  binding = getLeafValue(value);
  return describe(value.getType());
}
// NOLINTEND(misc-no-recursion)

void Emitter::addLocation(json::Object &object, Location loc, bool emitted) {
  auto file = findBestLocation(loc, emitted, /*fileMustExist=*/false);
  if (!file)
    return;
  auto path = file.getFilename().getValue();
  if (emitted && path.empty())
    path = netlistFile;
  if (path.empty())
    return;
  auto &ids = emitted ? generatedFiles : sourceFiles;
  auto [it, inserted] = ids.try_emplace(path, files.size());
  if (inserted) {
    json::Object entry{{"path", path}};
    if (emitted)
      entry["generated"] = true;
    files.push_back(std::move(entry));
  }
  json::Array pos{it->second, file.getLine()};
  if (auto column = file.getColumn())
    pos.push_back(column);
  object["loc"] = std::move(pos);
}

static void addKind(json::Object &var, debug::VariableKind kind) {
  switch (kind) {
  case debug::VariableKind::Input:
    var["dir"] = "in";
    break;
  case debug::VariableKind::Output:
    var["dir"] = "out";
    break;
  case debug::VariableKind::InOut:
    var["dir"] = "inout";
    break;
  case debug::VariableKind::Reg:
    var["storage"] = "reg";
    break;
  case debug::VariableKind::Node:
    var["node"] = true;
    break;
  case debug::VariableKind::Wire:
    break;
  }
}

/// Reserve a path component and keep the original spelling in the declaration.
static std::string uniqueKey(StringRef name, llvm::StringSet<> &used) {
  std::string base = name.empty() ? "_" : name.str();
  for (auto &c : base)
    if (c == '.' || c == '[' || c == ']')
      c = '_';
  std::string key = base;
  for (unsigned n = 1; !used.insert(key).second; ++n)
    key = base + "_" + std::to_string(n);
  return key;
}

void Emitter::emitModule(DIModule &module) {
  auto target = getVerilogModuleName(module).getValue();
  json::Object netlist;
  addLocation(netlist, module.op->getLoc(), true);
  if (module.isExtern)
    netlist["kind"] = "extern";
  json::Object signals;
  module.op->walk([&](Operation *op) {
    if (auto name = getDeclaredName(op)) {
      json::Object signal;
      addLocation(signal, op->getLoc(), true);
      if (!signal.empty())
        signals.try_emplace(*name, std::move(signal));
    }
  });
  if (!signals.empty())
    netlist["signals"] = std::move(signals);
  generated.try_emplace(target, std::move(netlist));

  // Inline scopes share the enclosing module's Verilog signals.
  struct Scope {
    DIModule *node;
    std::string key;
    json::Array path;
  };
  SmallVector<Scope, 1> pending{{&module, module.name.str(), {}}};
  while (!pending.empty()) {
    auto scope = pending.pop_back_val();
    json::Object vars, values;
    llvm::StringSet<> used;
    auto addVar = [&](StringRef name, Location loc, json::Object type,
                      json::Value value, json::Object attrs) {
      auto key = uniqueKey(name, used);
      if (key != name)
        attrs["name"] = name;
      attrs["type"] = intern(std::move(type));
      addLocation(attrs, loc);
      vars[key] = std::move(attrs);
      values[key] = std::move(value);
    };

    for (auto [index, var] : llvm::enumerate(scope.node->variables)) {
      if (!var->name || var->name.empty())
        continue;
      json::Object attrs;
      json::Value value = nullptr;
      std::optional<json::Object> type;
      if (var->op) {
        type = describe(var->value, value);
        if (auto decl = dyn_cast<debug::VariableOp>(var->op))
          if (auto kind = decl.getKind())
            addKind(attrs, *kind);
      } else {
        // DebugInfo lists inferred ports first, in module order.
        auto port = cast<hw::HWModuleLike>(scope.node->op).getPort(index);
        type = describe(port.type);
        value = port.getVerilogName();
        attrs["dir"] = port.isInput()    ? "in"
                       : port.isOutput() ? "out"
                                         : "inout";
      }
      if (!type) {
        mlir::emitWarning(var->loc)
            << "cannot describe UHDI type of '" << var->name.getValue() << "'";
        continue;
      }
      addVar(var->name.getValue(), var->loc, std::move(*type), std::move(value),
             std::move(attrs));
    }

    llvm::StringSet<> inlineNames;
    for (auto *inst : scope.node->instances) {
      auto &child = *inst->module;
      if (!child.op) {
        inst->op->emitWarning("cannot resolve UHDI instance target");
        continue;
      }
      auto key = child.isInline ? uniqueKey(child.name.getValue(), moduleKeys)
                                : child.name.str();
      json::Object type{{"kind", "module"}, {"module", key}};
      json::Object value;
      if (child.isInline) {
        auto path = scope.path;
        path.push_back(uniqueKey(inst->name.getValue(), inlineNames));
        value["$inline"] = json::Array(path);
        pending.push_back({&child, key, std::move(path)});
      } else {
        value["$inst"] = getVerilogInstanceName(*inst).getValue();
        value["module"] = getVerilogModuleName(child).getValue();
      }
      addVar(inst->name.getValue(), inst->op->getLoc(), std::move(type),
             std::move(value), {});
    }

    json::Object source{{"vars", std::move(vars)}};
    addLocation(source, scope.node->op->getLoc());
    if (scope.key != scope.node->name.getValue())
      source["name"] = scope.node->name.getValue();
    original[scope.key] = std::move(source);
    json::Object binding{{"original", scope.key},
                         {"generated", target},
                         {"vars", std::move(values)}};
    if (!scope.path.empty())
      binding["inline_path"] = std::move(scope.path);
    bindings.push_back(std::move(binding));
  }
}

LogicalResult circt::debug::emitUHDI(Operation *module, llvm::raw_ostream &os,
                                     StringRef netlistFile) {
  DebugInfo info(module);
  Emitter emitter;
  emitter.netlistFile = netlistFile;
  for (auto &entry : info.moduleNodes)
    emitter.moduleKeys.insert(entry.first.getValue());
  for (auto &entry : info.moduleNodes)
    if (entry.second->op)
      emitter.emitModule(*entry.second);

  json::OStream out(os, 2);
  out.object([&] {
    out.attribute("uhdi", "0.1");
    out.attribute("producer", getCirctVersion());
    out.attribute("profiles", json::Array{});
    out.attribute("types", std::move(emitter.types));
    out.attribute("original", std::move(emitter.original));
    out.attribute("generated", std::move(emitter.generated));
    out.attribute("bindings", std::move(emitter.bindings));
    out.attribute("files", std::move(emitter.files));
  });
  os << '\n';
  return success();
}
