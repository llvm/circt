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
// tools). The selected module exposes the output domains to process.
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/OM/Evaluator/Evaluator.h"
#include "circt/InitAllDialects.h"
#include "circt/Support/LLVM.h"
#include "circt/Support/Version.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Support/ToolUtilities.h"
#include "llvm/ADT/MapVector.h"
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

LLVM_DEFINE_REGISTRY(circt::HandlerRegistry)

namespace {
namespace options {
cl::opt<std::string> outputFilename{
    "o",
    cl::desc("Output filename"),
    cl::value_desc("filename"),
    cl::init("-"),
};

cl::OptionCategory cat{"domaintool options"};
cl::opt<const HandlerRegistry::entry *> format{
    "format", cl::Required, cl::desc("Output format"), cl::cat(cat)};
cl::opt<std::string> inputFilename{cl::Positional, cl::desc("<input file>"),
                                   cl::init("-")};
cl::opt<std::string> moduleName{
    "module", cl::Required,
    cl::desc("the module whose output domains to process; it must have no "
             "property or domain inputs"),
    cl::cat(cat)};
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

class DomainTool {

public:
  DomainTool(MLIRContext &context, const HandlerRegistry::entry &format)
      : context(context), format(format) {}

  /// Programmatic (not command line) entry point for running domaintool.
  LogicalResult execute();

private:
  /// This is the main work function.  The buffer in the input `SourceMgr` will
  /// have domain information extracted and processed.
  LogicalResult processSourceMgr(llvm::SourceMgr &sourceMgr,
                                 raw_ostream &output);

  /// Process a single buffer containg one input file.  This buffer has already
  /// been split if it is going to be.
  LogicalResult processBufferSplit(std::unique_ptr<llvm::MemoryBuffer> buffer,
                                   raw_ostream &output);

  /// Process a single buffer containg a complete input file.  This will
  /// internally create `SourceMgr`s and farm out calls to `processSourceMgr`.
  LogicalResult processBuffer(std::unique_ptr<llvm::MemoryBuffer> buffer,
                              raw_ostream &output);

  /// An MLIR context used when creating operations.
  MLIRContext &context;
  const HandlerRegistry::entry &format;
};

} // namespace

LogicalResult DomainTool::processSourceMgr(llvm::SourceMgr &sourceMgr,
                                           raw_ostream &output) {
  auto moduleOp = parseSourceFile<ModuleOp>(sourceMgr, &context);
  if (!moduleOp)
    return failure();

  auto evaluator = om::Evaluator(moduleOp.get());

  // The class is the command-line module name with `_Class` appended.
  //
  // TODO: This is brittle and relies on the lowering of FIRRTL classes to
  // objects.  Is there a better "ABI" here?
  auto className =
      StringAttr::get(&context, Twine(options::moduleName) + "_Class");

  auto classOp = evaluator.getSymbolTable().lookup<om::ClassLike>(className);
  if (!classOp) {
    llvm::errs() << "unable to find class '" << className.getValue() << "'\n";
    return failure();
  }

  auto paramTypes = classOp.getBodyBlock()->getArgumentTypes();
  if (paramTypes.size() != 1 ||
      !isa<om::FrozenBasePathType>(paramTypes.front()))
    return classOp.emitError("expected only a basepath argument; select a "
                             "module with no property or domain inputs");

  auto evaluatorValue = evaluator.instantiate(
      className, {std::make_shared<om::evaluator::BasePathValue>(&context)});
  if (failed(evaluatorValue))
    return failure();

  // Read the output domain ports off the object.  This has a very specific
  // format where we are expecting to find output objects that have the
  // following fields:
  //
  //   - "domainInfo_out": a domain object
  //   - "associations_out": all the ports associated with the domain object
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

  auto handler = format.instantiate();

  // Accumulate domain information into the handler, passing each object map
  // that it claims it can support.
  for (auto &[type, objectMap] : byType)
    if (handler->shouldHandle(type) && failed(handler->handle(objectMap)))
      return failure();

  // Now that the handler has seen all the domains it cares about, emit output.
  return handler->emit(output);
}

LogicalResult
DomainTool::processBufferSplit(std::unique_ptr<llvm::MemoryBuffer> buffer,
                               raw_ostream &output) {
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
    (void)processSourceMgr(sourceMgr, output);
    return handler.verify();
  }
  SourceMgrDiagnosticHandler handler(sourceMgr, &context);
  return processSourceMgr(sourceMgr, output);
}

LogicalResult
DomainTool::processBuffer(std::unique_ptr<llvm::MemoryBuffer> buffer,
                          raw_ostream &output) {
  // If _not_ `-split-input-file`, then just pass the single buffer to
  if (!options::splitInputFile)
    return processBufferSplit(std::move(buffer), output);

  return splitAndProcessBuffer(
      std::move(buffer),
      [&](std::unique_ptr<MemoryBuffer> buffer, raw_ostream &output) {
        return processBufferSplit(std::move(buffer), output);
      },
      output);
}

LogicalResult DomainTool::execute() {
  std::string errorMessage;
  auto buffer = openInputFile(options::inputFilename, &errorMessage);
  if (!buffer) {
    WithColor::error() << errorMessage << "\n";
    return failure();
  }

  auto outputFile = openOutputFile(options::outputFilename, &errorMessage);
  if (!outputFile) {
    WithColor::error() << errorMessage << "\n";
    return failure();
  }

  if (failed(processBuffer(std::move(buffer), outputFile->os())))
    return failure();

  outputFile->keep();

  return success();
}

int main(int argc, char **argv) {
  // Set the bug report message to indicate users should file issues on
  // llvm/circt and not llvm/llvm-project.
  setBugReportMsg(circtBugReportMsg);

  // Add CIRCT version information.
  cl::AddExtraVersionPrinter(
      [](raw_ostream &os) { os << getCirctVersion() << '\n'; });

  for (const auto &format : HandlerRegistry::entries())
    options::format.getParser().addLiteralOption(format.getName(), &format,
                                                 format.getDesc());

  cl::ParseCommandLineOptions(argc, argv,
                              "Utility for generating constraint files/formats "
                              "from MLIR containing domain information\n");
  if (options::format.getNumOccurrences() != 1) {
    WithColor::error() << "--format must be specified exactly once\n";
    return 1;
  }

  DialectRegistry registry;
  registerAllDialects(registry);
  MLIRContext context(registry);

  exit(failed(DomainTool(context, *options::format).execute()));
}
