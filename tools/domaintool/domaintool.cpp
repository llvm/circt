//===- domaintool.cpp - Utility for processing domain information ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements 'domaintool', which is used for generating domain
// information from "final" MLIR compiled with `firtool` (and possibly other
// tools).
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/OM/Evaluator/Evaluator.h"
#include "circt/InitAllDialects.h"
#include "circt/Support/LLVM.h"
#include "circt/Support/Version.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Support/ToolUtilities.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/PrettyStackTrace.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/WithColor.h"
#include "llvm/Support/raw_ostream.h"

#include "Handler.h"

using namespace circt;
using namespace llvm;
using namespace mlir;

namespace {
namespace options {
cl::opt<std::string> outputFilename{
    "o",
    cl::desc("Output filename, or directory for split output"),
    cl::value_desc("filename"),
    cl::init("-"),
};

cl::OptionCategory cat{"domaintool options"};
cl::opt<std::string> inputFilename{cl::Positional, cl::desc("<input file>"),
                                   cl::init("-")};
cl::list<std::string> domains{
    "domain",
    cl::desc("a domain class name and its comma-separated arguments, e.g., "
             "--domain 'ClockDomain,A,Option(),synchronous' --domain "
             "'ClockDomain,B,Option(Ref(0)),synchronous'. Use 'Option()' or "
             "'Option(<value>)' for options, and 'Ref(<index>)' for AnyRef "
             "(!om.any) references to a prior --domain."),
    cl::Prefix, cl::cat(cat)};
cl::list<std::string> assign{
    "assign",
    cl::desc(
        "connect one of the previously declared domains to a port by its "
        "numeric id, e.g., to attach the second domain to the first domain and "
        "the first domain to the second domain use '--assign 1 --assign 0'.  "
        "Any unassigned parameters will automatically be set to unknown."),
    cl::Prefix, cl::cat(cat)};
cl::opt<std::string> moduleName{
    "module", cl::Required,
    cl::desc("the module to process (not the class name)"), cl::cat(cat)};
cl::opt<bool> verifyDiagnostics{
    "verify-diagnostics",
    cl::desc("Check that emitted diagnostics match expected-* lines on the "
             "corresponding line"),
    cl::init(false), cl::Hidden, cl::cat(cat)};
cl::opt<bool> splitInputFile("split-input-file",
                             cl::desc("Split the input file into pieces and "
                                      "process each chunk independently"),
                             cl::init(false), cl::Hidden, cl::cat(cat));
} // namespace options

/// Builds IR that evaluates the command-line domains and the target class
/// together.  Evaluating them separately would copy the domains, so references
/// would no longer point to the same object.
///
/// A domain is a class name followed by its arguments:
///
///     domain := name { `,` argument }
///     argument := integer | string | reference | option
///     reference := `Ref(` index `)`
///     option := `Option(` [ argument ] `)`
///
/// A reference is used for an `!om.any` (FIRRTL `AnyRef`) parameter and names
/// the zero-based index of an earlier domain.  An option is used for any
/// `!om.option<T>` parameter.  For example, here `B` refers to `A`:
///
///     ClockDomain,A,Option(),synchronous
///     ClockDomain,B,Option(Ref(0)),synchronous
///
/// TODO: Improve this format to be something less brittle.
class DomainBuilder {

public:
  /// Create the class that holds the domains.  `loc` is used for IR that does
  /// not come from a domain class.
  DomainBuilder(ModuleOp module, SymbolTable &symbolTable, Location loc);

  /// Add a domain from its command-line spec.  Errors are printed to stderr.
  LogicalResult addDomain(StringRef spec);

  /// Return the domains in command-line order.
  ArrayRef<Value> getDomains() const { return domains; }

  /// Create an unknown value of type `type`.
  Value createUnknown(Type type);

  /// Instantiate `target` and evaluate it along with every domain.  `actuals`
  /// omits the base path.  Call this once, after adding all domains.
  FailureOr<om::evaluator::EvaluatorValuePtr> evaluate(om::ClassLike target,
                                                       ArrayRef<Value> actuals);

private:
  /// Build the value of domain argument `arg` for a parameter of type
  /// `formalType`.  `domainLoc` is the location of the domain class.
  FailureOr<Value> buildArgument(StringRef arg, Type formalType,
                                 Location domainLoc);

  /// The module being processed.
  ModuleOp module;

  /// The module's symbol table, used to find domain classes.
  SymbolTable &symbolTable;

  /// Inserts into `wrapper`, before its fields.
  OpBuilder builder;

  /// The location of IR that does not come from a domain class.
  Location loc;

  /// The class that holds all IR built here.
  om::ClassOp wrapper;

  /// The base path given to every object.
  Value basePath;

  /// The domain objects, in command-line order.
  SmallVector<Value> domains;
};

} // namespace

DomainBuilder::DomainBuilder(ModuleOp module, SymbolTable &symbolTable,
                             Location loc)
    : module(module), symbolTable(symbolTable), builder(module.getContext()),
      loc(loc) {
  builder.setInsertionPointToEnd(module.getBody());
  wrapper = om::ClassOp::create(builder, loc, "__domaintool");
  symbolTable.insert(wrapper);
  wrapper.setFormalParamNamesAttr(builder.getStrArrayAttr({"basepath"}));
  auto &body = wrapper.getBody().emplaceBlock();
  basePath =
      body.addArgument(om::FrozenBasePathType::get(module.getContext()), loc);
  builder.setInsertionPointToEnd(&body);
  builder.setInsertionPoint(
      om::ClassFieldsOp::create(builder, loc, ValueRange(), ArrayAttr{}));
}

LogicalResult DomainBuilder::addDomain(StringRef spec) {
  SmallVector<StringRef> parts;
  spec.split(parts, ',');
  auto name = builder.getStringAttr(parts.front());
  auto cls = symbolTable.lookup<om::ClassLike>(name);
  if (!cls) {
    llvm::errs() << "error: unknown domain class '" << name.getValue() << "'\n";
    return failure();
  }

  // The base path is not specified on the command line.
  auto args = ArrayRef(parts).drop_front();
  ArrayRef<BlockArgument> formals = cls.getBodyBlock()->getArguments();
  if (formals.size() != args.size() + 1) {
    llvm::errs() << "error: domain '" << spec << "' has " << args.size()
                 << " argument(s), but class '" << name.getValue() << "' has "
                 << formals.size() << " parameter(s) including the base path\n";
    return failure();
  }

  SmallVector<Value> actuals{basePath};
  for (auto [arg, formal] : llvm::zip_equal(args, formals.drop_front())) {
    auto actual = buildArgument(arg, formal.getType(), cls.getLoc());
    if (failed(actual))
      return failure();
    actuals.push_back(*actual);
  }

  domains.push_back(om::ObjectOp::create(
      builder, cls.getLoc(),
      om::ClassType::get(builder.getContext(), FlatSymbolRefAttr::get(name)),
      name, actuals));
  return success();
}

// NOLINTNEXTLINE(misc-no-recursion)
FailureOr<Value> DomainBuilder::buildArgument(StringRef arg, Type formalType,
                                              Location domainLoc) {
  auto *context = builder.getContext();
  if (auto optionType = dyn_cast<om::OptionType>(formalType)) {
    StringRef inner = arg;
    if (!inner.consume_front("Option(") || !inner.consume_back(")")) {
      llvm::errs() << "error: invalid option argument '" << arg
                   << "': expected 'Option()' or 'Option(<value>)'\n";
      return failure();
    }
    Value payload;
    if (!inner.empty()) {
      auto value = buildArgument(inner, optionType.getElementType(), domainLoc);
      if (failed(value))
        return failure();
      payload = *value;
    }
    return om::OptionCreateOp::create(builder, domainLoc, optionType, payload)
        .getResult();
  }

  if (auto anyType = dyn_cast<om::AnyType>(formalType)) {
    StringRef inner = arg;
    size_t index;
    if (!inner.consume_front("Ref(") || !inner.consume_back(")") ||
        inner.getAsInteger(10, index) || index >= domains.size()) {
      llvm::errs() << "error: invalid domain reference '" << arg
                   << "': expected 'Ref(<index>)' for a prior --domain\n";
      return failure();
    }
    return om::AnyCastOp::create(builder, domainLoc, anyType, domains[index])
        .getResult();
  }

  if (isa<om::StringType>(formalType)) {
    auto attr = StringAttr::get(arg, formalType);
    return om::ConstantOp::create(builder, domainLoc, attr).getResult();
  }

  if (isa<om::OMIntegerType>(formalType)) {
    int64_t intArg;
    if (arg.getAsInteger(10, intArg)) {
      llvm::errs() << "error: invalid integer argument '" << arg << "'\n";
      return failure();
    }
    return om::ConstantOp::create(
               builder, domainLoc,
               om::IntegerAttr::get(context, builder.getI64IntegerAttr(intArg)))
        .getResult();
  }

  llvm::errs() << "error: unsupported domain parameter type '" << formalType
               << "'\n";
  return failure();
}

Value DomainBuilder::createUnknown(Type type) {
  return om::UnknownValueOp::create(builder, loc, type);
}

FailureOr<om::evaluator::EvaluatorValuePtr>
DomainBuilder::evaluate(om::ClassLike target, ArrayRef<Value> actuals) {
  auto *context = builder.getContext();
  SmallVector<Value> targetActuals{basePath};
  targetActuals.append(actuals.begin(), actuals.end());
  auto name = target.getSymNameAttr();
  auto type = om::ClassType::get(context, FlatSymbolRefAttr::get(name));
  auto object = om::ObjectOp::create(builder, loc, type, name, targetActuals);
  wrapper.updateFields({loc}, {object}, {builder.getStringAttr("target")});

  om::Evaluator evaluator(module);
  auto result = evaluator.instantiate(
      wrapper.getSymNameAttr(),
      {std::make_shared<om::evaluator::BasePathValue>(context)});
  if (failed(result))
    return failure();
  return cast<om::evaluator::ObjectValue>(result->get())->getField("target");
}

namespace {

class DomainTool {

public:
  DomainTool(MLIRContext &context) : context(context) {}

  /// Programmatic (not command line) entry point for running domaintool.
  LogicalResult execute();

private:
  /// This is the main work function.  The buffer in the input `SourceMgr` will
  /// have domain information extracted and processed.
  LogicalResult processSourceMgr(llvm::SourceMgr &sourceMgr);

  /// Process a single buffer containg one input file.  This buffer has already
  /// been split if it is going to be.
  LogicalResult processBufferSplit(std::unique_ptr<llvm::MemoryBuffer> buffer);

  /// Process a single buffer containg a complete input file.  This will
  /// internally create `SourceMgr`s and farm out calls to `processSourceMgr`.
  LogicalResult processBuffer(std::unique_ptr<llvm::MemoryBuffer> buffer);

  /// An MLIR context used when creating operations.
  MLIRContext &context;

  /// An output file (or directory) where outputs will be written.
  std::optional<std::unique_ptr<ToolOutputFile>> outputFile;
};

} // namespace

LogicalResult DomainTool::processSourceMgr(llvm::SourceMgr &sourceMgr) {
  auto moduleOp = parseSourceFile<ModuleOp>(sourceMgr, &context);
  if (!moduleOp)
    return failure();

  SymbolTable symbolTable(*moduleOp);

  // The class is the command-line module name with `_Class` appeneded.
  //
  // TODO: This is brittle and relies on the lowering of FIRRTL classes to
  // objects.  Is there a better "ABI" here?
  auto className =
      StringAttr::get(&context, Twine(options::moduleName) + "_Class");

  // Look up the class to get formal parameter types for creating unknown values
  auto classOp = symbolTable.lookup<om::ClassLike>(className);
  if (!classOp) {
    llvm::errs() << "unable to find class '" << className.getValue() << "'\n";
    return failure();
  }

  // Instantiate all the command-line provided domains.
  DomainBuilder domainBuilder(*moduleOp, symbolTable, classOp.getLoc());
  for (const auto &domain : options::domains)
    if (failed(domainBuilder.addDomain(domain)))
      return failure();
  auto domainObjects = domainBuilder.getDomains();

  // Parse the -assign options to build a list of domain indices for each
  // domain type.
  llvm::MapVector<om::ClassType, SmallVector<size_t>> assignmentsByType;
  for (auto &value : options::assign) {
    size_t domainIndex;
    if (!to_integer(value, domainIndex)) {
      llvm::errs() << "illegal assignment value '" << value
                   << "', must be a number\n";
      return failure();
    }

    if (domainIndex >= domainObjects.size()) {
      llvm::errs()
          << "unable to assign domain '" << domainIndex
          << "' because it is larger than the number of domains provided, '"
          << domainObjects.size() << "'\n";
      return failure();
    }

    auto domainType = cast<om::ClassType>(domainObjects[domainIndex].getType());
    assignmentsByType[domainType].push_back(domainIndex);
  }

  // Build a map from domain type to the number of parameters of that type
  // that we need to assign. This is used to validate that the user has
  // provided enough domain assignments.
  llvm::MapVector<om::ClassType, size_t> paramCountByType;
  ArrayRef<BlockArgument> formalParams = classOp.getBodyBlock()->getArguments();
  for (size_t i = 1; i < formalParams.size(); ++i)
    if (auto classType = dyn_cast<om::ClassType>(formalParams[i].getType()))
      ++paramCountByType[classType];

  // Validate that for each domain type, the number of assignments matches
  // the number of parameters of that type.
  for (auto &[domainType, numParams] : paramCountByType) {
    size_t numAssignments = 0;
    auto *it = assignmentsByType.find(domainType);
    if (it != assignmentsByType.end())
      numAssignments = it->second.size();

    if (numAssignments != numParams) {
      llvm::errs() << "error: class has " << numParams
                   << " parameter(s) of type '"
                   << domainType.getClassName().getValue() << "' but assigned "
                   << numAssignments << "\n";
      return failure();
    }
  }

  // Build the parameter list by iterating through formal parameters and
  // assigning domains by type or unknown values.
  SmallVector<Value> parameters;

  // Track the next assignment index for each domain type
  llvm::DenseMap<om::ClassType, size_t> nextAssignmentIndex;
  for (size_t i = 1; i < formalParams.size(); ++i) {
    Type paramType = formalParams[i].getType();

    // Check if this parameter is a domain type (ClassType)
    if (auto classType = dyn_cast<om::ClassType>(paramType)) {
      // Check if we have assignments for this domain type
      auto *it = assignmentsByType.find(classType);
      if (it != assignmentsByType.end()) {
        // Get the next assignment for this domain type.
        size_t &nextIdx = nextAssignmentIndex[classType];
        size_t domainIndex = it->second[nextIdx++];
        parameters.push_back(domainObjects[domainIndex]);
        continue;
      }
    }

    // For non-domain types or unassigned domain types, create an unknown value
    parameters.push_back(domainBuilder.createUnknown(paramType));
  }

  // Instantiate the class with the provided parameters.
  auto evaluatorValue = domainBuilder.evaluate(classOp, parameters);
  if (failed(evaluatorValue))
    return failure();

  // Read the ouptut domain ports off the object.  This has a very specific
  // format where we are expecting to find output objects that have the
  // following fields:
  //
  //   - "domainInfo_out": a domain object
  //   - "associations_out": all the ports associated with the domain object
  //
  // The domain object we get back may be a parameter that we passed in or it
  // may have been created internal to the circuit.
  //
  // The end result of this loop is that the `byType` map is created.  This
  // organizes the resulting objects into a map of:
  //
  //     Domain Kind -> Domain -> Associations
  //
  // The domain kind is "clock", "reset", or "power".  The domain is the actual
  // domain object with all its fields populated.  The associations are the
  // ports associated with that domain.
  //
  // Note: Care needs to be taken here to ensure the stability of the output.
  // This means that the iteration over the fields must be stable.  (Using
  // `getFields` is unstable, while `getFieldNames` is stable.)  Additionally,
  // everything needs to to be inserted into `byType` and its underlying
  // `ObjectMap`s stably.
  llvm::MapVector<Type, ObjectMap> byType;
  auto *object = cast<om::evaluator::ObjectValue>(evaluatorValue->get());
  for (auto fieldNameAttr : object->getFieldNames().getAsRange<StringAttr>()) {
    // Skip anything which is unknown.
    if (object->getField(fieldNameAttr)->get()->isUnknown())
      continue;

    // Skip anything which is not an object.
    auto *domain = dyn_cast<om::evaluator::ObjectValue>(
        object->getField(fieldNameAttr)->get());
    if (!domain)
      continue;

    // TODO: Improve the structural typing here in favor of something stricter,
    // like an actual ABI that relies on dedicated class names to figure out
    // what an output domain is.

    bool hasDomainInfo = false, hasAssociations = false;
    for (auto attr : domain->getFieldNames()) {
      auto name = cast<StringAttr>(attr);
      hasDomainInfo |= name == "domainInfo_out";
      hasAssociations |= name == "associations_out";
    }
    if (!hasDomainInfo || !hasAssociations)
      continue;

    // Get "domainInfo_out".
    auto domainInfoValue = domain->getField("domainInfo_out");
    auto *domainInfoObject =
        dyn_cast<om::evaluator::ObjectValue>(domainInfoValue->get());
    if (!domainInfoObject)
      continue;

    // Get "associations_out".
    auto associationsValue = domain->getField("associations_out");
    auto *associationsList =
        dyn_cast<om::evaluator::ListValue>(associationsValue->get());
    if (!associationsList)
      continue;

    // Update the `byType` map.
    byType[domainInfoObject->getType()][domainInfoObject].append(
        associationsList->getElements());
  }

  // Accumulate domain information into registered handlers.  Pass each object
  // map to each handler that claims they can support that domain kind.
  for (auto &[type, objectMap] : byType)
    for (auto &handler : HandlerRegistry::get().getHandlers())
      if (handler->shouldHandle(type))
        if (failed(handler->handle(objectMap)))
          return failure();

  // Now that the domain handlers have seen all the domains they care about,
  // tell them to take some action (likely generating files or writing to
  // stdout).  Reset the handler after emission.
  for (auto &handler : HandlerRegistry::get().getHandlers()) {

    if (failed(handler->emit((*outputFile)->os())))
      return failure();
    handler->clear();
  }

  return success();
}

LogicalResult
DomainTool::processBufferSplit(std::unique_ptr<llvm::MemoryBuffer> buffer) {
  // Ensure null termination.
  if (!buffer->getBuffer().ends_with('\0')) {
    buffer = llvm::MemoryBuffer::getMemBufferCopy(
        buffer->getBuffer(), buffer->getBufferIdentifier());
  }

  SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(std::move(buffer), SMLoc());

  // Call `executeWithSources` with either the regular diagnostic handler, or,
  // if `--verify-diagnostics` is set, with the verifying handler.
  if (options::verifyDiagnostics) {
    SourceMgrDiagnosticVerifierHandler handler(sourceMgr, &context);
    context.printOpOnDiagnostic(false);
    (void)processSourceMgr(sourceMgr);
    return handler.verify();
  }
  SourceMgrDiagnosticHandler handler(sourceMgr, &context);
  return processSourceMgr(sourceMgr);
}

LogicalResult
DomainTool::processBuffer(std::unique_ptr<llvm::MemoryBuffer> buffer) {
  // If _not_ `-split-input-file`, then just pass the single buffer to
  if (!options::splitInputFile)
    return processBufferSplit(std::move(buffer));

  return splitAndProcessBuffer(
      std::move(buffer),
      [&](std::unique_ptr<MemoryBuffer> buffer, raw_ostream &) {
        return processBufferSplit(std::move(buffer));
      },
      llvm::outs());
}

LogicalResult DomainTool::execute() {
  std::string errorMessage;
  auto buffer = openInputFile(options::inputFilename, &errorMessage);
  if (!buffer) {
    WithColor::error() << errorMessage << "\n";
    return failure();
  }

  // TODO: Implement multi-file output.
  outputFile.emplace(openOutputFile(options::outputFilename, &errorMessage));
  if (!(*outputFile)) {
    WithColor::error() << errorMessage << "\n";
    return failure();
  }

  if (failed(processBuffer(std::move(buffer))))
    return failure();

  if (outputFile.has_value())
    (*outputFile)->keep();

  return success();
}

int main(int argc, char **argv) {
  // Set the bug report message to indicate users should file issues on
  // llvm/circt and not llvm/llvm-project.
  setBugReportMsg(circtBugReportMsg);

  // Add CIRCT version information.
  cl::AddExtraVersionPrinter(
      [](raw_ostream &os) { os << getCirctVersion() << '\n'; });

  cl::ParseCommandLineOptions(argc, argv,
                              "Utility for generating constraint files/formats "
                              "from MLIR containing domain information\n");

  DialectRegistry registry;
  registerAllDialects(registry);
  MLIRContext context(registry);

  exit(failed(DomainTool(context).execute()));
}
