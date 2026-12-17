//===- RTGAttributes.cpp --------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/RTG/IR/RTGAttributes.h"
#include "circt/Dialect/RTG/IR/RTGDialect.h"
#include "circt/Dialect/RTG/IR/RTGTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace circt;
using namespace rtg;

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

namespace llvm {
template <typename T>
// NOLINTNEXTLINE(readability-identifier-naming)
llvm::hash_code hash_value(const DenseSet<T> &set) {
  // TODO: improve collision resistance
  unsigned hash = 0;
  for (auto element : set)
    hash ^= element;
  return hash;
}

template <typename K, typename V>
// NOLINTNEXTLINE(readability-identifier-naming)
llvm::hash_code hash_value(const DenseMap<K, V> &map) {
  // TODO: improve collision resistance
  unsigned hash = 0;
  for (auto [key, value] : map)
    hash ^= (key ^ value);
  return hash;
}
} // namespace llvm

//===----------------------------------------------------------------------===//
// SetAttr
//===----------------------------------------------------------------------===//

LogicalResult
SetAttr::verify(llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
                rtg::SetType type, const DenseSet<TypedAttr> *elements) {

  // check that all elements have the right type
  // iterating over the set is fine here because the iteration order is not
  // visible to the outside (it would not be fine to print the earliest invalid
  // element)
  if (!llvm::all_of(*elements, [&](auto element) {
        return element.getType() == type.getElementType();
      })) {
    return emitError() << "all elements must be of the set element type "
                       << type.getElementType();
  }

  return success();
}

Attribute SetAttr::parse(AsmParser &odsParser, Type odsType) {
  DenseSet<TypedAttr> elements;
  Type elementType;
  if (odsParser.parseCommaSeparatedList(mlir::AsmParser::Delimiter::LessGreater,
                                        [&]() {
                                          TypedAttr element;
                                          if (odsParser.parseAttribute(element))
                                            return failure();
                                          elements.insert(element);
                                          elementType = element.getType();
                                          return success();
                                        }))
    return {};

  auto setType = llvm::dyn_cast_or_null<SetType>(odsType);
  if (odsType && !setType) {
    odsParser.emitError(odsParser.getNameLoc())
        << "type must be a an '!rtg.set' type";
    return {};
  }

  if (!setType && elements.empty()) {
    odsParser.emitError(odsParser.getNameLoc())
        << "type must be explicitly provided: cannot infer set element type "
           "from empty set";
    return {};
  }

  if (!setType && !elements.empty())
    setType = SetType::get(elementType);

  return SetAttr::getChecked(
      odsParser.getEncodedSourceLoc(odsParser.getNameLoc()),
      odsParser.getContext(), setType, &elements);
}

void SetAttr::print(AsmPrinter &odsPrinter) const {
  odsPrinter << "<";
  // Sort elements lexicographically by their printed string representation
  SmallVector<std::string> sortedElements;
  for (auto element : *getElements()) {
    std::string &elementStr = sortedElements.emplace_back();
    llvm::raw_string_ostream elementOS(elementStr);
    element.print(elementOS);
  }
  llvm::sort(sortedElements);
  llvm::interleaveComma(sortedElements, odsPrinter);
  odsPrinter << ">";
}

//===----------------------------------------------------------------------===//
// MapAttr
//===----------------------------------------------------------------------===//

LogicalResult
MapAttr::verify(llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
                rtg::MapType type,
                const DenseMap<TypedAttr, TypedAttr> *entries) {

  // check that all keys and values have the right type
  if (!llvm::all_of(*entries, [&](auto entry) {
        return entry.first.getType() == type.getKeyType() &&
               entry.second.getType() == type.getValueType();
      })) {
    return emitError() << "all keys must be of type " << type.getKeyType()
                       << " and all values must be of type "
                       << type.getValueType();
  }

  return success();
}

Attribute MapAttr::parse(AsmParser &odsParser, Type odsType) {
  DenseMap<TypedAttr, TypedAttr> entries;
  Type keyType, valueType;
  if (odsParser.parseCommaSeparatedList(
          mlir::AsmParser::Delimiter::LessGreater, [&]() {
            TypedAttr key, value;
            if (odsParser.parseAttribute(key) || odsParser.parseArrow() ||
                odsParser.parseAttribute(value))
              return failure();
            entries.insert({key, value});
            keyType = key.getType();
            valueType = value.getType();
            return success();
          }))
    return {};

  auto mapType = llvm::dyn_cast_or_null<MapType>(odsType);
  if (odsType && !mapType) {
    odsParser.emitError(odsParser.getNameLoc())
        << "type must be an '!rtg.map' type";
    return {};
  }

  if (!mapType && entries.empty()) {
    odsParser.emitError(odsParser.getNameLoc())
        << "type must be explicitly provided: cannot infer map key and value "
           "types from empty map";
    return {};
  }

  if (!mapType && !entries.empty())
    mapType = MapType::get(keyType, valueType);

  return MapAttr::getChecked(
      odsParser.getEncodedSourceLoc(odsParser.getNameLoc()),
      odsParser.getContext(), mapType, &entries);
}

void MapAttr::print(AsmPrinter &odsPrinter) const {
  odsPrinter << "<";
  // Sort entries lexicographically by their printed string representation
  SmallVector<std::pair<std::string, std::string>> sortedEntries;
  for (auto [key, value] : *getEntries()) {
    std::string keyStr, valueStr;
    llvm::raw_string_ostream keyOS(keyStr);
    llvm::raw_string_ostream valueOS(valueStr);
    key.print(keyOS);
    value.print(valueOS);
    sortedEntries.emplace_back(std::move(keyStr), std::move(valueStr));
  }
  llvm::sort(sortedEntries);
  llvm::interleaveComma(sortedEntries, odsPrinter, [&](auto &entry) {
    odsPrinter << entry.first << " -> " << entry.second;
  });
  odsPrinter << ">";
}

//===----------------------------------------------------------------------===//
// TupleAttr
//===----------------------------------------------------------------------===//

Type TupleAttr::getType() const {
  SmallVector<Type> elementTypes(llvm::map_range(
      getElements(), [](auto element) { return element.getType(); }));
  return TupleType::get(getContext(), elementTypes);
}

//===----------------------------------------------------------------------===//
// EnvAttr
//===----------------------------------------------------------------------===//

Type EnvAttr::getType() const { return EnvType::get(getContext()); }

//===----------------------------------------------------------------------===//
// StructAttr
//===----------------------------------------------------------------------===//

LogicalResult
StructAttr::verify(llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
                   StructType type, ArrayRef<TypedAttr> fields) {
  if (!type)
    return emitError() << "struct attribute requires a struct type";
  if (llvm::any_of(fields, [](TypedAttr field) { return !field; }))
    return emitError() << "struct attribute fields must be typed attributes";
  return success();
}

Attribute StructAttr::parse(AsmParser &parser, Type type) {
  llvm::SMLoc loc = parser.getCurrentLocation();
  SmallVector<TypedAttr> fields;
  if (parser.parseCommaSeparatedList(AsmParser::Delimiter::LessGreater, [&]() {
        TypedAttr field;
        if (parser.parseAttribute(field))
          return failure();
        fields.push_back(field);
        return success();
      }))
    return {};

  auto structType = dyn_cast_or_null<StructType>(type);
  if (!structType) {
    parser.emitError(loc,
                     "struct attribute requires a trailing !rtg.struct type");
    return {};
  }
  return parser.getChecked<StructAttr>(loc, parser.getContext(), structType,
                                       fields);
}

void StructAttr::print(AsmPrinter &printer) const {
  printer << "<";
  llvm::interleaveComma(getFields(), printer);
  printer << ">";
}

//===----------------------------------------------------------------------===//
// VariantAttr
//===----------------------------------------------------------------------===//

LogicalResult
VariantAttr::verify(llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
                    VariantType type, StringAttr constructor,
                    TypedAttr payload) {
  if (!type)
    return emitError() << "variant attribute requires a variant type";
  if (!payload)
    return emitError() << "variant attribute requires a typed payload";
  if (!constructor || constructor.empty())
    return emitError() << "variant attribute requires a constructor label";
  return success();
}

Attribute VariantAttr::parse(AsmParser &parser, Type type) {
  llvm::SMLoc loc = parser.getCurrentLocation();
  std::string constructor;
  TypedAttr payload;
  if (parser.parseLess() || parser.parseKeywordOrString(&constructor) ||
      parser.parseComma() || parser.parseAttribute(payload) ||
      parser.parseGreater())
    return {};

  auto variantType = dyn_cast_or_null<VariantType>(type);
  if (!variantType) {
    parser.emitError(loc,
                     "variant attribute requires a trailing !rtg.variant type");
    return {};
  }
  return parser.getChecked<VariantAttr>(
      loc, parser.getContext(), variantType,
      StringAttr::get(parser.getContext(), constructor), payload);
}

void VariantAttr::print(AsmPrinter &printer) const {
  printer << '<';
  printer.printKeywordOrString(getConstructor().getValue());
  printer << ", " << getPayload() << ">";
}

//===----------------------------------------------------------------------===//
// VirtualRegisterConfigAttr
//===----------------------------------------------------------------------===//

Type VirtualRegisterConfigAttr::getType() const {
  return getAllowedRegs()[0].getType();
}

LogicalResult VirtualRegisterConfigAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
    ArrayRef<rtg::RegisterAttrInterface> allowedRegs) {
  if (allowedRegs.empty())
    return emitError() << "must have at least one allowed register";

  if (!llvm::all_of(allowedRegs, [&](auto reg) {
        return reg.getType() == allowedRegs[0].getType();
      })) {
    return emitError() << "all allowed registers must be of the same type";
  }

  return success();
}

//===----------------------------------------------------------------------===//
// LabelAttr
//===----------------------------------------------------------------------===//

Type LabelAttr::getType() const { return LabelType::get(getContext()); }

//===----------------------------------------------------------------------===//
// TableGen generated logic.
//===----------------------------------------------------------------------===//

void RTGDialect::registerAttributes() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "circt/Dialect/RTG/IR/RTGAttributes.cpp.inc"
      >();
}

#define GET_ATTRDEF_CLASSES
#include "circt/Dialect/RTG/IR/RTGAttributes.cpp.inc"
