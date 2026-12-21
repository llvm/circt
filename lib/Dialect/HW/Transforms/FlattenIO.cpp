//===- FlattenIO.cpp - HW I/O flattening pass -------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HW/HWPasses.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/TypeSwitch.h"

namespace circt {
namespace hw {
#define GEN_PASS_DEF_FLATTENIO
#include "circt/Dialect/HW/Passes.h.inc"
} // namespace hw
} // namespace circt

using namespace mlir;
using namespace circt;

/// Return true if `type` should be flattened. Structs are always flattened;
/// non-empty arrays of known size only if `flattenArrays` is set.
static bool isAggregateType(Type type, bool flattenArrays) {
  auto canonical = hw::getCanonicalType(type);
  if (auto arrayType = dyn_cast<hw::ArrayType>(canonical))
    return flattenArrays && isa<IntegerAttr>(arrayType.getSizeAttr()) &&
           arrayType.getNumElements() > 0;
  return isa<hw::StructType>(canonical);
}

/// Legal if no in- or output type is an aggregate to be flattened.
static bool isLegalModLikeOp(hw::HWModuleLike moduleLikeOp,
                             bool flattenArrays) {
  return llvm::none_of(
      moduleLikeOp.getHWModuleType().getPortTypes(),
      [&](Type type) { return isAggregateType(type, flattenArrays); });
}

/// Return the element types of the struct or array `type`, in index order for
/// arrays.
/// Type aliases of the elements are preserved.
static SmallVector<Type> getFieldTypes(Type type) {
  if (auto structType = hw::type_dyn_cast<hw::StructType>(type)) {
    SmallVector<Type> types;
    structType.getInnerTypes(types);
    return types;
  }
  if (auto arrayType = hw::type_dyn_cast<hw::ArrayType>(type))
    return SmallVector<Type>(arrayType.getNumElements(),
                             arrayType.getElementType());
  llvm_unreachable("Only structs and arrays should be flattened here");
}

/// Return the name suffixes of the elements of the struct or array `type`.
/// Array elements are named by their index.
static SmallVector<std::string> getFieldNames(Type type) {
  SmallVector<std::string> names;
  if (auto structType = hw::type_dyn_cast<hw::StructType>(type)) {
    for (auto field : structType.getElements())
      names.push_back(field.name.str());
    return names;
  }
  if (auto arrayType = hw::type_dyn_cast<hw::ArrayType>(type)) {
    for (size_t i = 0, e = arrayType.getNumElements(); i < e; ++i)
      names.push_back(std::to_string(i));
    return names;
  }
  llvm_unreachable("Only structs and arrays should be flattened here");
}

/// Split a struct or array value into its elements.
static SmallVector<Value> explodeAggregate(OpBuilder &builder, Location loc,
                                           Value value) {
  auto type = value.getType();
  auto fieldTypes = getFieldTypes(type);

  if (hw::type_isa<hw::StructType>(type)) {
    auto explodeOp =
        hw::StructExplodeOp::create(builder, loc, fieldTypes, value);
    return SmallVector<Value>(explodeOp.getResults());
  }
  if (hw::type_isa<hw::ArrayType>(type)) {
    // The index type must be big enough to index the whole array.
    auto indexType = builder.getIntegerType(
        std::max(1u, llvm::Log2_64_Ceil(fieldTypes.size())));
    SmallVector<Value> elements;
    for (auto [i, fieldType] : llvm::enumerate(fieldTypes)) {
      auto index = hw::ConstantOp::create(builder, loc, indexType, i);
      elements.push_back(
          hw::ArrayGetOp::create(builder, loc, fieldType, value, index));
    }
    return elements;
  }
  llvm_unreachable("Only structs and arrays should be flattened here");
}

/// Rebuild a value of struct or array `type` from its elements.
static Value implodeAggregate(OpBuilder &builder, Location loc, Type type,
                              ValueRange elements) {
  if (hw::type_isa<hw::StructType>(type))
    return hw::StructCreateOp::create(builder, loc, type, elements);
  if (hw::type_isa<hw::ArrayType>(type)) {
    // `hw.array_create` lists the highest index first.
    SmallVector<Value> reversed(llvm::reverse(elements));
    return hw::ArrayCreateOp::create(builder, loc, type, reversed);
  }
  llvm_unreachable("Only structs and arrays should be flattened here");
}

namespace {

/// Flatten the given value ranges into a single vector of values.
static SmallVector<Value> flattenValues(ArrayRef<ValueRange> values) {
  SmallVector<Value> result;
  for (const auto &vals : values)
    llvm::append_range(result, vals);
  return result;
}

// Replaces an output op with a new output with flattened (exploded) structs.
struct OutputOpConversion : public OpConversionPattern<hw::OutputOp> {
  OutputOpConversion(TypeConverter &typeConverter, MLIRContext *context,
                     DenseSet<Operation *> *opVisited)
      : OpConversionPattern(typeConverter, context), opVisited(opVisited) {}

  LogicalResult
  matchAndRewrite(hw::OutputOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    llvm::SmallVector<Value> convOperands;

    // Flatten the operands.
    for (auto operand : adaptor.getOperands()) {
      if (!typeConverter->isLegal(operand.getType()))
        llvm::append_range(convOperands,
                           explodeAggregate(rewriter, op.getLoc(), operand));
      else {
        convOperands.push_back(operand);
      }
    }

    // And replace.
    opVisited->insert(op->getParentOp());
    rewriter.replaceOpWithNewOp<hw::OutputOp>(op, convOperands);
    return success();
  }

  LogicalResult
  matchAndRewrite(hw::OutputOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    llvm::SmallVector<Value> convOperands;

    // Flatten the operands.
    for (auto operand : flattenValues(adaptor.getOperands())) {
      if (!typeConverter->isLegal(operand.getType()))
        llvm::append_range(convOperands,
                           explodeAggregate(rewriter, op.getLoc(), operand));
      else {
        convOperands.push_back(operand);
      }
    }

    // And replace.
    opVisited->insert(op->getParentOp());
    rewriter.replaceOpWithNewOp<hw::OutputOp>(op, convOperands);
    return success();
  }
  DenseSet<Operation *> *opVisited;
};

struct InstanceOpConversion : public OpConversionPattern<hw::InstanceOp> {
  InstanceOpConversion(TypeConverter &typeConverter, MLIRContext *context,
                       DenseSet<hw::InstanceOp> *convertedOps,
                       const StringSet<> *externModules)
      : OpConversionPattern(typeConverter, context), convertedOps(convertedOps),
        externModules(externModules) {}

  LogicalResult
  matchAndRewrite(hw::InstanceOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto referencedMod = op.getReferencedModuleNameAttr();
    // If externModules is populated and this is an extern module instance,
    // donot flatten it.
    if (externModules->contains(referencedMod.getValue()))
      return success();

    auto loc = op.getLoc();
    // Flatten the operands.
    llvm::SmallVector<Value> convOperands = flattenValues(adaptor.getInputs());

    // Get the new module return type.
    llvm::SmallVector<Type> newResultTypes;
    for (auto oldResultType : op.getResultTypes()) {
      if (!typeConverter->isLegal(oldResultType))
        llvm::append_range(newResultTypes, getFieldTypes(oldResultType));
      else
        newResultTypes.push_back(oldResultType);
    }

    // Create the new instance with the flattened module, attributes will be
    // adjusted later.
    auto newInstance = hw::InstanceOp::create(
        rewriter, loc, newResultTypes, op.getInstanceNameAttr(),
        FlatSymbolRefAttr::get(referencedMod), convOperands,
        op.getArgNamesAttr(), op.getResultNamesAttr(), op.getParametersAttr(),
        op.getInnerSymAttr(), op.getDoNotPrintAttr());

    // re-create any structs in the result.
    llvm::SmallVector<Value> convResults;
    size_t oldResultCntr = 0;
    for (size_t resIndex = 0; resIndex < newInstance.getNumResults();
         ++resIndex) {
      Type oldResultType = op.getResultTypes()[oldResultCntr];
      if (!typeConverter->isLegal(oldResultType)) {
        size_t nElements = getFieldTypes(oldResultType).size();
        convResults.push_back(implodeAggregate(
            rewriter, loc, oldResultType,
            newInstance.getResults().slice(resIndex, nElements)));
        resIndex += nElements - 1;
      } else
        convResults.push_back(newInstance.getResult(resIndex));

      ++oldResultCntr;
    }
    rewriter.replaceOp(op, convResults);
    convertedOps->insert(newInstance);
    return success();
  }

  DenseSet<hw::InstanceOp> *convertedOps;
  const StringSet<> *externModules;
};

using IOTypes = std::pair<TypeRange, TypeRange>;

struct IOInfo {
  // Maps the index of each arg/res that will be flattened to its aggregate
  // type.
  DenseMap<unsigned, Type> argAggregates, resAggregates;

  // Records of the original arg/res types.
  SmallVector<Type> argTypes, resTypes;
};

class FlattenIOTypeConverter : public TypeConverter {
public:
  explicit FlattenIOTypeConverter(bool flattenArrays) {
    addConversion([flattenArrays](Type type, SmallVectorImpl<Type> &results) {
      if (!isAggregateType(type, flattenArrays))
        results.push_back(type);
      else
        llvm::append_range(results, getFieldTypes(type));
      return success();
    });

    // Materialize !hw.struct<a,b,...> to a, b, ... via. hw.explode. This
    // situation may occur in case of hw.extern_module's with struct outputs.
    addTargetMaterialization(
        [flattenArrays](OpBuilder &builder, TypeRange resultTypes,
                        ValueRange inputs, Location loc) -> SmallVector<Value> {
          if (inputs.size() != 1 ||
              !isAggregateType(inputs[0].getType(), flattenArrays))
            return {};
          return explodeAggregate(builder, loc, inputs[0]);
        });
    addTargetMaterialization([flattenArrays](OpBuilder &builder, Type type,
                                             ValueRange inputs,
                                             Location loc) -> Value {
      // An aggregate with a single element converts to exactly one type, so it
      // ends up here rather than in the 1:N materialization above.
      if (inputs.size() == 1 &&
          isAggregateType(inputs[0].getType(), flattenArrays)) {
        auto fieldTypes = getFieldTypes(inputs[0].getType());
        if (fieldTypes.size() == 1 && fieldTypes[0] == type)
          return explodeAggregate(builder, loc, inputs[0]).front();
      }
      if (!isAggregateType(type, flattenArrays))
        return {};
      return implodeAggregate(builder, loc, type, inputs);
    });

    // In the presence of hw.extern_module which takes struct arguments, we may
    // have materialized struct explodes for said arguments (say, e.g., if the
    // parent module of the hw.instance had structs in its input, and feeds
    // these structs to the hw.instance).
    // These struct explodes needs to be converted back to the original struct,
    // which persist beyond the conversion.
    addSourceMaterialization([flattenArrays](OpBuilder &builder, Type type,
                                             ValueRange inputs,
                                             Location loc) -> Value {
      if (!isAggregateType(type, flattenArrays))
        return {};
      return implodeAggregate(builder, loc, type, inputs);
    });
  }
};

} // namespace

template <typename... TOp>
static void addSignatureConversion(DenseMap<Operation *, IOInfo> &ioMap,
                                   ConversionTarget &target,
                                   RewritePatternSet &patterns,
                                   FlattenIOTypeConverter &typeConverter) {
  (hw::populateHWModuleLikeTypeConversionPattern(TOp::getOperationName(),
                                                 patterns, typeConverter),
   ...);

  // Legality is defined by a module having been processed once. This is due to
  // that a pattern cannot be applied multiple times (a 'pattern was already
  // applied' error - a case that would occur for nested structs). Additionally,
  // if a pattern could be applied multiple times, this would complicate
  // updating arg/res names.

  // Instead, we define legality as when a module has had a modification to its
  // top-level i/o. This ensures that only a single level of structs are
  // processed during signature conversion, which then allows us to use the
  // signature conversion in a recursive manner.
  target.addDynamicallyLegalOp<TOp...>([&](hw::HWModuleLike moduleLikeOp) {
    if (typeConverter.isLegal(moduleLikeOp.getHWModuleType().getPortTypes()))
      return true;

    // This op is involved in conversion. Check if the signature has changed.
    auto ioInfoIt = ioMap.find(moduleLikeOp);
    if (ioInfoIt == ioMap.end()) {
      // Op wasn't primed in the map. Do the safe thing, assume
      // that it's not considered in this pass, and mark it as legal
      return true;
    }
    auto ioInfo = ioInfoIt->second;

    auto compareTypes = [&](TypeRange oldTypes, TypeRange newTypes) {
      return llvm::any_of(llvm::zip(oldTypes, newTypes), [&](auto typePair) {
        auto oldType = std::get<0>(typePair);
        auto newType = std::get<1>(typePair);
        return oldType != newType;
      });
    };
    auto mtype = moduleLikeOp.getHWModuleType();
    if (compareTypes(mtype.getOutputTypes(), ioInfo.resTypes) ||
        compareTypes(mtype.getInputTypes(), ioInfo.argTypes))
      return true;

    // We're pre-conversion for an op that was primed in the map - it will
    // always be illegal since it has to-be-converted struct types at its I/O.
    return false;
  });
}

template <typename T>
static bool hasUnconvertedOps(mlir::ModuleOp module, bool flattenArrays) {
  return llvm::any_of(module.getBody()->getOps<T>(), [&](T op) {
    return !isLegalModLikeOp(op, flattenArrays);
  });
}

template <typename T>
static DenseMap<Operation *, IOTypes> populateIOMap(mlir::ModuleOp module) {
  DenseMap<Operation *, IOTypes> ioMap;
  for (auto op : module.getOps<T>())
    ioMap[op] = {op.getArgumentTypes(), op.getResultTypes()};
  return ioMap;
}

template <typename ModTy, typename T>
static llvm::SmallVector<Attribute>
updateNameAttribute(ModTy op, StringRef attrName,
                    DenseMap<unsigned, Type> &aggregateMap, T oldNames,
                    char joinChar) {
  llvm::SmallVector<Attribute> newNames;
  for (auto [i, oldName] : llvm::enumerate(oldNames)) {
    // Was this arg/res index an aggregate?
    auto it = aggregateMap.find(i);
    if (it == aggregateMap.end()) {
      // No, keep old name.
      newNames.push_back(StringAttr::get(op->getContext(), oldName));
      continue;
    }

    // Yes - create new names from the aggregate fields and the old name at the
    // index.
    for (auto &field : getFieldNames(it->second))
      newNames.push_back(
          StringAttr::get(op->getContext(), oldName + Twine(joinChar) + field));
  }
  return newNames;
}

template <typename ModTy>
static void updateModulePortNames(ModTy op, hw::ModuleType oldModType,
                                  char joinChar, bool flattenArrays) {
  // Module arg and result port names may not be ordered. So we cannot reuse
  // updateNameAttribute. The arg and result order must be preserved.
  SmallVector<Attribute> newNames;
  SmallVector<hw::ModulePort> oldPorts(oldModType.getPorts().begin(),
                                       oldModType.getPorts().end());
  for (auto oldPort : oldPorts) {
    auto oldName = oldPort.name;
    if (isAggregateType(oldPort.type, flattenArrays)) {
      for (auto &field : getFieldNames(oldPort.type))
        newNames.push_back(StringAttr::get(
            op->getContext(), oldName.getValue() + Twine(joinChar) + field));
    } else
      newNames.push_back(oldName);
  }
  op.setAllPortNames(newNames);
}

static llvm::SmallVector<Location>
updateLocAttribute(DenseMap<unsigned, Type> &aggregateMap,
                   SmallVectorImpl<Location> &oldLocs) {
  llvm::SmallVector<Location> newLocs;
  for (auto [i, oldLoc] : llvm::enumerate(oldLocs)) {
    // Was this arg/res index a struct?
    auto it = aggregateMap.find(i);
    if (it == aggregateMap.end()) {
      // No, keep old name.
      newLocs.push_back(oldLoc);
      continue;
    }

    newLocs.append(getFieldTypes(it->second).size(), oldLoc);
  }
  return newLocs;
}

/// The conversion framework seems to throw away block argument locations.  We
/// use this function to copy the location from the original argument to the
/// set of flattened arguments.
static void updateBlockLocations(hw::HWModuleLike op,
                                 DenseMap<unsigned, Type> &aggregateMap) {
  auto locs = op.getInputLocs();
  if (locs.empty() || op.getModuleBody().empty())
    return;
  for (auto [arg, loc] : llvm::zip(op.getBodyBlock()->getArguments(), locs))
    arg.setLoc(loc);
}

static void setIOInfo(hw::HWModuleLike op, IOInfo &ioInfo, bool flattenArrays) {
  ioInfo.argTypes = op.getInputTypes();
  ioInfo.resTypes = op.getOutputTypes();
  for (auto [i, arg] : llvm::enumerate(ioInfo.argTypes)) {
    if (isAggregateType(arg, flattenArrays))
      ioInfo.argAggregates[i] = hw::getCanonicalType(arg);
  }
  for (auto [i, res] : llvm::enumerate(ioInfo.resTypes)) {
    if (isAggregateType(res, flattenArrays))
      ioInfo.resAggregates[i] = hw::getCanonicalType(res);
  }
}

template <typename T>
static DenseMap<Operation *, IOInfo> populateIOInfoMap(mlir::ModuleOp module,
                                                       bool flattenArrays) {
  DenseMap<Operation *, IOInfo> ioInfoMap;
  for (auto op : module.getOps<T>()) {
    IOInfo ioInfo;
    setIOInfo(op, ioInfo, flattenArrays);
    ioInfoMap[op] = ioInfo;
  }
  return ioInfoMap;
}

template <typename T>
static LogicalResult flattenOpsOfType(ModuleOp module, bool recursive,
                                      StringSet<> &externModules, char joinChar,
                                      bool flattenArrays) {
  auto *ctx = module.getContext();
  FlattenIOTypeConverter typeConverter(flattenArrays);

  // Recursively (in case of nested structs) lower the module. We do this one
  // conversion at a time to allow for updating the arg/res names of the
  // module in between flattening each level of structs.
  while (hasUnconvertedOps<T>(module, flattenArrays)) {
    ConversionTarget target(*ctx);
    RewritePatternSet patterns(ctx);
    target.addLegalDialect<hw::HWDialect>();

    // Record any struct types at the module signature. This will be used
    // post-conversion to update the argument and result names.
    auto ioInfoMap = populateIOInfoMap<T>(module, flattenArrays);

    // Record the instances that were converted. We keep these around since we
    // need to update their arg/res attribute names after the modules themselves
    // have been updated.
    llvm::DenseSet<hw::InstanceOp> convertedInstances;

    // Argument conversion for output ops. Similarly to the signature
    // conversion, legality is based on the op having been visited once, due to
    // the possibility of nested structs.
    DenseSet<Operation *> opVisited;
    patterns.add<OutputOpConversion>(typeConverter, ctx, &opVisited);

    patterns.add<InstanceOpConversion>(typeConverter, ctx, &convertedInstances,
                                       &externModules);
    target.addDynamicallyLegalOp<hw::OutputOp>(
        [&](auto op) { return opVisited.contains(op->getParentOp()); });
    target.addDynamicallyLegalOp<hw::InstanceOp>([&](hw::InstanceOp op) {
      auto refName = op.getReferencedModuleName();
      // Converted instances may still have nested aggregates, which are handled
      // in the next iteration.
      return externModules.contains(refName) ||
             convertedInstances.contains(op) ||
             (typeConverter.isLegal(op.getInputs()) &&
              typeConverter.isLegal(op.getResults()));
    });

    DenseMap<Operation *, ArrayAttr> oldArgNames, oldResNames;
    DenseMap<Operation *, SmallVector<Location>> oldArgLocs, oldResLocs;
    DenseMap<Operation *, hw::ModuleType> oldModTypes;

    for (auto op : module.getOps<T>()) {
      oldModTypes[op] = op.getHWModuleType();
      oldArgNames[op] = ArrayAttr::get(module.getContext(), op.getInputNames());
      oldResNames[op] =
          ArrayAttr::get(module.getContext(), op.getOutputNames());
      oldArgLocs[op] = op.getInputLocs();
      oldResLocs[op] = op.getOutputLocs();
    }

    // Signature conversion and legalization patterns.
    addSignatureConversion<T>(ioInfoMap, target, patterns, typeConverter);

    if (failed(applyPartialConversion(module, target, std::move(patterns))))
      return failure();

    // Update the arg/res names of the module.
    for (auto op : module.getOps<T>()) {
      auto ioInfo = ioInfoMap[op];
      updateModulePortNames(op, oldModTypes[op], joinChar, flattenArrays);
      auto newArgLocs =
          updateLocAttribute(ioInfo.argAggregates, oldArgLocs[op]);
      auto newResLocs =
          updateLocAttribute(ioInfo.resAggregates, oldResLocs[op]);
      newArgLocs.append(newResLocs.begin(), newResLocs.end());
      op.setAllPortLocs(newArgLocs);
      updateBlockLocations(op, ioInfo.argAggregates);
    }

    // And likewise with the converted instance ops.
    for (auto instanceOp : convertedInstances) {
      auto targetModule =
          cast<hw::HWModuleLike>(SymbolTable::lookupNearestSymbolFrom(
              instanceOp, instanceOp.getReferencedModuleNameAttr()));

      IOInfo ioInfo;
      if (!ioInfoMap.contains(targetModule)) {
        // If an extern module, then not yet processed, populate the maps.
        setIOInfo(targetModule, ioInfo, flattenArrays);
        ioInfoMap[targetModule] = ioInfo;
        oldArgNames[targetModule] =
            ArrayAttr::get(module.getContext(), targetModule.getInputNames());
        oldResNames[targetModule] =
            ArrayAttr::get(module.getContext(), targetModule.getOutputNames());
        oldArgLocs[targetModule] = targetModule.getInputLocs();
        oldResLocs[targetModule] = targetModule.getOutputLocs();
      } else
        ioInfo = ioInfoMap[targetModule];

      instanceOp.setInputNames(ArrayAttr::get(
          instanceOp.getContext(),
          updateNameAttribute(
              instanceOp, "argNames", ioInfo.argAggregates,
              oldArgNames[targetModule].template getAsValueRange<StringAttr>(),
              joinChar)));
      instanceOp.setOutputNames(ArrayAttr::get(
          instanceOp.getContext(),
          updateNameAttribute(
              instanceOp, "resultNames", ioInfo.resAggregates,
              oldResNames[targetModule].template getAsValueRange<StringAttr>(),
              joinChar)));
    }

    // Break if we're only lowering a single level of aggregates.
    if (!recursive)
      break;
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Pass driver
//===----------------------------------------------------------------------===//

template <typename... TOps>
static bool flattenIO(ModuleOp module, bool recursive,
                      StringSet<> &externModules, char joinChar,
                      bool flattenArrays) {
  return (failed(flattenOpsOfType<TOps>(module, recursive, externModules,
                                        joinChar, flattenArrays)) ||
          ...);
}

namespace {

class FlattenIOPass : public circt::hw::impl::FlattenIOBase<FlattenIOPass> {
  using Base::Base;

public:
  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (!flattenExtern) {
      // Record the extern modules, do not flatten them.
      for (auto m : module.getOps<hw::HWModuleExternOp>())
        externModules.insert(m.getModuleName());
      if (flattenIO<hw::HWModuleOp, hw::HWModuleGeneratedOp>(
              module, recursive, externModules, joinChar, flattenArrays))
        signalPassFailure();
      return;
    }

    if (flattenIO<hw::HWModuleOp, hw::HWModuleExternOp,
                  hw::HWModuleGeneratedOp>(module, recursive, externModules,
                                           joinChar, flattenArrays))
      signalPassFailure();
  };

private:
  StringSet<> externModules;
};
} // namespace
