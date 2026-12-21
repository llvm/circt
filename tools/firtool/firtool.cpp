//===- firtool.cpp - The firtool utility for working with .fir files ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements 'firtool', which composes together a variety of
// libraries in a way that is convenient to work with as a user.
//
//===----------------------------------------------------------------------===//

#include "circt/Firtool/Firtool.h"
#include "circt/Conversion/ExportVerilog.h"
#include "circt/Conversion/Passes.h"
#include "circt/Dialect/Comb/CombDialect.h"
#include "circt/Dialect/Debug/DebugDialect.h"
#include "circt/Dialect/Emit/EmitDialect.h"
#include "circt/Dialect/FIRRTL/AnnotationDetails.h"
#include "circt/Dialect/FIRRTL/CHIRRTLDialect.h"
#include "circt/Dialect/FIRRTL/FIRParser.h"
#include "circt/Dialect/FIRRTL/FIRRTLAnnotationHelper.h"
#include "circt/Dialect/FIRRTL/FIRRTLDialect.h"
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "circt/Dialect/FIRRTL/Import/FIRAnnotations.h"
#include "circt/Dialect/FIRRTL/Passes.h"
#include "circt/Dialect/HW/HWDialect.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HW/HWPasses.h"
#include "circt/Dialect/LTL/LTLDialect.h"
#include "circt/Dialect/OM/OMDialect.h"
#include "circt/Dialect/OM/OMOps.h"
#include "circt/Dialect/OM/OMPasses.h"
#include "circt/Dialect/SV/SVDialect.h"
#include "circt/Dialect/SV/SVPasses.h"
#include "circt/Dialect/Seq/SeqDialect.h"
#include "circt/Dialect/Sim/SimDialect.h"
#include "circt/Dialect/Verif/VerifDialect.h"
#include "circt/Dialect/Verif/VerifPasses.h"
#include "circt/Support/LoweringOptions.h"
#include "circt/Support/LoweringOptionsParser.h"
#include "circt/Support/Passes.h"
#include "circt/Support/Version.h"
#include "circt/Target/DebugInfo.h"
#include "circt/Transforms/Passes.h"
#include "mlir/Bytecode/BytecodeReader.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassInstrumentation.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Support/Timing.h"
#include "mlir/Support/ToolUtilities.h"
#include "mlir/Tools/Plugins/PassPlugin.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/Chrono.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Parallel.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/PrettyStackTrace.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/Threading.h"
#include "llvm/Support/ToolOutputFile.h"

using namespace llvm;
using namespace mlir;
using namespace circt;

/// Allow the user to specify the input file format.  This can be used to
/// override the input, and can be used to specify ambiguous cases like standard
/// input.
enum InputFormatKind { InputUnspecified, InputFIRFile, InputMLIRFile };

static cl::OptionCategory mainCategory("firtool Options");

static cl::opt<InputFormatKind> inputFormat(
    "format", cl::desc("Specify input file format:"),
    cl::values(
        clEnumValN(InputUnspecified, "autodetect", "Autodetect input format"),
        clEnumValN(InputFIRFile, "fir", "Parse as .fir file"),
        clEnumValN(InputMLIRFile, "mlir", "Parse as .mlir or .mlirbc file")),
    cl::init(InputUnspecified), cl::cat(mainCategory));

static cl::list<std::string>
    inputFilenames(cl::Positional,
                   cl::desc("<input files>; several inputs are compiled to "
                            "low FIRRTL separately and linked into the first"),
                   cl::cat(mainCategory));

namespace {
/// One input file given on the command line.
struct InputFile {
  /// The name as given, or "-" for standard input.
  std::string filename;
  /// The format to parse the input as, never `InputUnspecified`.
  InputFormatKind format;
  /// The contents of the input.
  std::unique_ptr<llvm::MemoryBuffer> buffer;
};
} // namespace

static cl::opt<bool>
    splitInputFile("split-input-file",
                   cl::desc("Split the input file into pieces and process each "
                            "chunk independently"),
                   cl::init(false), cl::Hidden, cl::cat(mainCategory));

static cl::list<std::string> includeDirs(
    "include-dir",
    cl::desc("Directory to search in when resolving source references"),
    cl::value_desc("directory"), cl::cat(mainCategory));

static cl::alias includeDirsShort(
    "I", cl::desc("Alias for --include-dir.  Example: -I<directory>"),
    cl::aliasopt(includeDirs), cl::Prefix, cl::NotHidden,
    cl::cat(mainCategory));

static cl::opt<bool>
    verifyDiagnostics("verify-diagnostics",
                      cl::desc("Check that emitted diagnostics match "
                               "expected-* lines on the corresponding line"),
                      cl::init(false), cl::Hidden, cl::cat(mainCategory));

using InfoLocHandling = firrtl::FIRParserOptions::InfoLocHandling;
static cl::opt<InfoLocHandling> infoLocHandling(
    cl::desc("Location tracking:"),
    cl::values(
        clEnumValN(InfoLocHandling::IgnoreInfo, "ignore-info-locators",
                   "Ignore the @info locations in the .fir file"),
        clEnumValN(InfoLocHandling::FusedInfo, "fuse-info-locators",
                   "@info locations are fused with .fir locations"),
        clEnumValN(
            InfoLocHandling::PreferInfo, "prefer-info-locators",
            "Use @info locations when present, fallback to .fir locations")),
    cl::init(InfoLocHandling::PreferInfo), cl::cat(mainCategory));

static cl::opt<bool>
    scalarizePublicModules("scalarize-public-modules",
                           cl::desc("Scalarize all public modules"),
                           cl::init(true), cl::cat(mainCategory));

static cl::opt<bool>
    scalarizeIntModules("scalarize-internal-modules",
                        cl::desc("Scalarize the ports of any internal modules"),
                        cl::init(false), cl::cat(mainCategory));

static cl::opt<bool>
    scalarizeExtModules("scalarize-ext-modules",
                        cl::desc("Scalarize the ports of any external modules"),
                        cl::init(true), cl::cat(mainCategory));

static cl::list<std::string>
    passPlugins("load-pass-plugin", cl::desc("Load passes from plugin library"),
                cl::CommaSeparated, cl::cat(mainCategory));

static cl::opt<std::string>
    highFIRRTLPassPlugin("high-firrtl-pass-plugin",
                         cl::desc("Insert passes after parsing FIRRTL. Specify "
                                  "passes with MLIR textual format."),
                         cl::init(""), cl::cat(mainCategory));

static cl::opt<std::string>
    lowFIRRTLPassPlugin("low-firrtl-pass-plugin",
                        cl::desc("Insert passes before lowering to HW. Specify "
                                 "passes with MLIR textual format."),
                        cl::init(""), cl::cat(mainCategory));

static cl::opt<std::string>
    hwPassPlugin("hw-pass-plugin",
                 cl::desc("Insert passes after lowering to HW. Specify "
                          "passes with MLIR textual format."),
                 cl::init(""), cl::cat(mainCategory));

static cl::opt<std::string>
    svPassPlugin("sv-pass-plugin",
                 cl::desc("Insert passes after lowering to SV. Specify "
                          "passes with MLIR textual format."),
                 cl::init(""), cl::cat(mainCategory));

enum OutputFormatKind {
  OutputParseOnly,
  OutputIRFir,
  OutputIRHW,
  OutputIRSV,
  OutputIRVerilog,
  OutputVerilog,
  OutputBTOR2,
  OutputSplitVerilog,
  OutputDisabled
};

static cl::opt<OutputFormatKind> outputFormat(
    cl::desc("Specify output format:"),
    cl::values(
        clEnumValN(OutputParseOnly, "parse-only",
                   "Emit FIR dialect after parsing, verification, and "
                   "annotation lowering"),
        clEnumValN(OutputIRFir, "ir-fir", "Emit FIR dialect after pipeline"),
        clEnumValN(OutputIRHW, "ir-hw", "Emit HW dialect"),
        clEnumValN(OutputIRSV, "ir-sv", "Emit SV dialect"),
        clEnumValN(OutputIRVerilog, "ir-verilog",
                   "Emit IR after Verilog lowering"),
        clEnumValN(OutputVerilog, "verilog", "Emit Verilog"),
        clEnumValN(OutputBTOR2, "btor2", "Emit BTOR2"),
        clEnumValN(OutputSplitVerilog, "split-verilog",
                   "Emit Verilog (one file per module; specify "
                   "directory with -o=<dir>)"),
        clEnumValN(OutputDisabled, "disable-output", "Do not output anything")),
    cl::init(OutputVerilog), cl::cat(mainCategory));

static cl::opt<bool>
    verifyPasses("verify-each",
                 cl::desc("Run the verifier after each transformation pass"),
                 cl::init(true), cl::cat(mainCategory));

static cl::list<std::string> inputAnnotationFilenames(
    "annotation-file", cl::desc("Optional input annotation file"),
    cl::CommaSeparated, cl::value_desc("filename"), cl::cat(mainCategory));

static cl::opt<std::string>
    hwOutFile("output-hw-mlir",
              cl::desc("Optional file name to output the HW IR into, in "
                       "addition to the output requested by -o"),
              cl::init(""), cl::value_desc("filename"), cl::cat(mainCategory));

static cl::opt<std::string>
    errorDiagnosticsFile("output-error-diagnostics",
                         cl::desc("Output error diagnostics to a JSON file"),
                         cl::init(""), cl::value_desc("filename"),
                         cl::cat(mainCategory));

static cl::opt<std::string>
    mlirOutFile("output-final-mlir",
                cl::desc("Optional file name to output the final MLIR into, in "
                         "addition to the output requested by -o"),
                cl::init(""), cl::value_desc("filename"),
                cl::cat(mainCategory));

static cl::opt<bool> emitHGLDD("emit-hgldd", cl::desc("Emit HGLDD debug info"),
                               cl::init(false), cl::cat(mainCategory));

static cl::opt<std::string>
    hglddSourcePrefix("hgldd-source-prefix",
                      cl::desc("Prefix for source file paths in HGLDD output"),
                      cl::init(""), cl::value_desc("path"),
                      cl::cat(mainCategory));

static cl::opt<std::string>
    hglddOutputPrefix("hgldd-output-prefix",
                      cl::desc("Prefix for output file paths in HGLDD output"),
                      cl::init(""), cl::value_desc("path"),
                      cl::cat(mainCategory));

static cl::opt<std::string> hglddOutputDirectory(
    "hgldd-output-dir", cl::desc("Directory into which to emit HGLDD files"),
    cl::init(""), cl::value_desc("path"), cl::cat(mainCategory));

static cl::opt<bool> hglddOnlyExistingFileLocs(
    "hgldd-only-existing-file-locs",
    cl::desc("Only consider locations in files that exist on disk"),
    cl::init(false), cl::cat(mainCategory));

static cl::opt<std::string> uhdiOutputFile(
    "emit-uhdi", cl::desc("Write Unified Hardware Debug Info (UHDI) to a file"),
    cl::init(""), cl::value_desc("filename"), cl::cat(mainCategory));

static cl::opt<bool>
    emitBytecode("emit-bytecode",
                 cl::desc("Emit bytecode when generating MLIR output"),
                 cl::init(false), cl::cat(mainCategory));

static cl::opt<bool> force("f", cl::desc("Enable binary output on terminals"),
                           cl::init(false), cl::cat(mainCategory));

static cl::opt<bool>
    verbosePassExecutions("verbose-pass-executions",
                          cl::desc("Log executions of toplevel module passes"),
                          cl::init(false), cl::cat(mainCategory));

static LoweringOptionsOption loweringOptions(mainCategory);

static cl::list<std::string>
    enableLayers("enable-layers", cl::desc("enable these layers permanently"),
                 cl::value_desc("layer-list"), cl::MiscFlags::CommaSeparated,
                 cl::cat(mainCategory));

static cl::list<std::string>
    disableLayers("disable-layers",
                  cl::desc("disable these layers permanently"),
                  cl::value_desc("layer-list"), cl::MiscFlags::CommaSeparated,
                  cl::cat(mainCategory));

enum class LayerSpecializationOpt { None, Enable, Disable };
static llvm::cl::opt<LayerSpecializationOpt> defaultLayerSpecialization{
    "default-layer-specialization",
    llvm::cl::desc("The default specialization for layers"),
    llvm::cl::values(clEnumValN(LayerSpecializationOpt::None, "none",
                                "Layers are unchanged"),
                     clEnumValN(LayerSpecializationOpt::Disable, "disable",
                                "Layers are disabled"),
                     clEnumValN(LayerSpecializationOpt::Enable, "enable",
                                "Layers are enabled")),
    cl::init(LayerSpecializationOpt::None), cl::cat(mainCategory)};

/// Specify the select option for specializing instance choice. Currently
/// firtool does not support partially specified instance choice.
static cl::list<std::string> selectInstanceChoice(
    "select-instance-choice",
    cl::desc("Options to specialize instance choice, in option=case format. "
             "Use option?=case to allow non-existent options, or "
             "option=<default> to select the default case"),
    cl::MiscFlags::CommaSeparated, cl::cat(mainCategory));

static cl::opt<unsigned>
    numThreads("num-threads",
               cl::desc("Number of threads to use for parallel compilation. "
                        "0 uses all available hardware threads (default)"),
               cl::value_desc("N"), cl::init(0), cl::cat(mainCategory));

static cl::alias numThreadsShort("j", cl::desc("Alias for --num-threads"),
                                 cl::aliasopt(numThreads), cl::NotHidden,
                                 cl::cat(mainCategory));

/// Check output stream before writing bytecode to it.
/// Warn and return true if output is known to be displayed.
static bool checkBytecodeOutputToConsole(raw_ostream &os) {
  if (os.is_displayed()) {
    errs() << "WARNING: You're attempting to print out a bytecode file.\n"
              "This is inadvisable as it may cause display problems. If\n"
              "you REALLY want to taste MLIR bytecode first-hand, you\n"
              "can force output with the `-f' option.\n\n";
    return true;
  }
  return false;
}

/// Print the operation to the specified stream, emitting bytecode when
/// requested and politely avoiding dumping to terminal unless forced.
static LogicalResult printOp(Operation *op, raw_ostream &os) {
  if (emitBytecode && (force || !checkBytecodeOutputToConsole(os)))
    return writeBytecodeToFile(op, os,
                               mlir::BytecodeWriterConfig(getCirctVersion()));
  op->print(os);
  return success();
}

static debug::EmitHGLDDOptions getHGLDDOptions() {
  debug::EmitHGLDDOptions opts;
  opts.sourceFilePrefix = hglddSourcePrefix;
  opts.outputFilePrefix = hglddOutputPrefix;
  opts.outputDirectory = hglddOutputDirectory;
  opts.onlyExistingFileLocs = hglddOnlyExistingFileLocs;
  return opts;
}

/// Wrapper pass to call the `emitHGLDD` translation.
struct EmitHGLDDPass
    : public PassWrapper<EmitHGLDDPass, OperationPass<mlir::ModuleOp>> {
  llvm::raw_ostream &os;
  EmitHGLDDPass(llvm::raw_ostream &os) : os(os) {}
  void runOnOperation() override {
    markAllAnalysesPreserved();
    if (failed(debug::emitHGLDD(getOperation(), os, getHGLDDOptions())))
      return signalPassFailure();
  }
};

/// Wrapper pass to call the `emitSplitHGLDD` translation.
struct EmitSplitHGLDDPass
    : public PassWrapper<EmitSplitHGLDDPass, OperationPass<mlir::ModuleOp>> {
  void runOnOperation() override {
    markAllAnalysesPreserved();
    if (failed(debug::emitSplitHGLDD(getOperation(), getHGLDDOptions())))
      return signalPassFailure();
  }
};

namespace {
/// Emit UHDI after ExportVerilog assigns signal names.
struct EmitUHDIPass
    : public PassWrapper<EmitUHDIPass, OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(EmitUHDIPass)

  std::string outputFile;
  std::string netlistFile;
  EmitUHDIPass(StringRef outputFile, StringRef netlistFile)
      : outputFile(outputFile), netlistFile(netlistFile) {}

protected:
  void runOnOperation() override {
    markAllAnalysesPreserved();
    std::string error;
    auto file = openOutputFile(outputFile, &error);
    if (!file) {
      errs() << error << "\n";
      return signalPassFailure();
    }
    if (failed(debug::emitUHDI(getOperation(), file->os(), netlistFile)))
      return signalPassFailure();
    file->keep();
  }
};
} // namespace

/// Wrapper pass to dump IR.
struct DumpIRPass
    : public PassWrapper<DumpIRPass, OperationPass<mlir::ModuleOp>> {
  DumpIRPass(const std::string &outputFile)
      : PassWrapper<DumpIRPass, OperationPass<mlir::ModuleOp>>() {
    this->outputFile.setValue(outputFile);
  }

  DumpIRPass(const DumpIRPass &other) : PassWrapper(other) {
    outputFile.setValue(other.outputFile.getValue());
  }

  void runOnOperation() override {
    assert(!outputFile.empty());

    std::string error;
    auto mlirFile = openOutputFile(outputFile.getValue(), &error);
    if (!mlirFile) {
      errs() << error;
      return signalPassFailure();
    }

    if (failed(printOp(getOperation(), mlirFile->os())))
      return signalPassFailure();
    mlirFile->keep();
    markAllAnalysesPreserved();
  }

  Pass::Option<std::string> outputFile{*this, "output-file",
                                       cl::desc("filename"), cl::init("-")};
};

namespace {
/// The state shared by every step of processing the input.
struct FirtoolDriver {
  MLIRContext &context;
  firtool::FirtoolOptions &firtoolOptions;
  TimingScope &ts;
  /// The output file, or none when emitting split Verilog to a directory.
  std::optional<std::unique_ptr<llvm::ToolOutputFile>> &outputFile;

  LogicalResult processInput(InputFile &input);
  LogicalResult processInputSplit(const InputFile &input,
                                  std::unique_ptr<llvm::MemoryBuffer> buffer);
  LogicalResult processBuffer(llvm::SourceMgr &sourceMgr,
                              const InputFile &input);
  LogicalResult processLinkedInputs(ArrayRef<InputFile> inputs);
  LogicalResult parseAndLinkInputs(llvm::SourceMgr &sourceMgr,
                                   ArrayRef<InputFile> inputs);
  LogicalResult routeAnnotationFiles(mlir::ModuleOp module,
                                     firrtl::CircuitOp baseCircuit,
                                     llvm::SourceMgr &sourceMgr);
  mlir::OwningOpRef<mlir::ModuleOp> parseBuffer(llvm::SourceMgr &sourceMgr,
                                                InputFormatKind format,
                                                unsigned numAnnotationFiles);
  LogicalResult runPipeline(mlir::OwningOpRef<mlir::ModuleOp> &module,
                            StringRef inputFilename, StringRef baseCircuitName);
  LogicalResult withDiagnosticHandlers(llvm::SourceMgr &sourceMgr,
                                       llvm::function_ref<LogicalResult()> fn);
};
} // namespace

/// Parse the main buffer of `sourceMgr` in the given format.
/// The `numAnnotationFiles` buffers after the main buffer are annotation files.
mlir::OwningOpRef<mlir::ModuleOp>
FirtoolDriver::parseBuffer(llvm::SourceMgr &sourceMgr, InputFormatKind format,
                           unsigned numAnnotationFiles) {
  mlir::OwningOpRef<mlir::ModuleOp> module;

  llvm::sys::TimePoint<> parseStartTime;
  if (verbosePassExecutions) {
    llvm::errs() << "[firtool] Running "
                 << (format == InputFIRFile ? "fir" : "mlir") << " parser\n";
    parseStartTime = llvm::sys::TimePoint<>::clock::now();
  }

  if (format == InputFIRFile) {
    auto parserTimer = ts.nest("FIR Parser");
    firrtl::FIRParserOptions options;
    options.infoLocatorHandling = infoLocHandling;
    options.numAnnotationFiles = numAnnotationFiles;
    options.scalarizePublicModules = scalarizePublicModules;
    options.scalarizeInternalModules = scalarizeIntModules;
    options.scalarizeExtModules = scalarizeExtModules;
    options.warnOnTruncation = firtoolOptions.shouldWarnOnTruncation();
    options.enableLayers = enableLayers;
    options.disableLayers = disableLayers;
    options.selectInstanceChoice = selectInstanceChoice;

    switch (defaultLayerSpecialization) {
    case LayerSpecializationOpt::None:
      options.defaultLayerSpecialization = std::nullopt;
      break;
    case LayerSpecializationOpt::Enable:
      options.defaultLayerSpecialization = firrtl::LayerSpecialization::Enable;
      break;
    case LayerSpecializationOpt::Disable:
      options.defaultLayerSpecialization = firrtl::LayerSpecialization::Disable;
      break;
    }

    module = importFIRFile(sourceMgr, &context, parserTimer, options);
  } else {
    auto parserTimer = ts.nest("MLIR Parser");
    assert(format == InputMLIRFile);
    module = parseSourceFile<ModuleOp>(sourceMgr, &context);
  }
  if (!module)
    return {};

  if (verbosePassExecutions) {
    auto elapsed = std::chrono::duration<double>(
                       llvm::sys::TimePoint<>::clock::now() - parseStartTime) /
                   std::chrono::seconds(1);
    llvm::errs() << "[firtool] -- Done in " << llvm::format("%.3f", elapsed)
                 << " sec\n";
  }

  return module;
}

/// Run the pipeline on a parsed module and write the requested output.
/// The `inputFilename` is the first input file, which locates black box
/// resources.
/// When linking low FIRRTL, the module holds several circuits which are linked
/// into the one named `baseCircuitName` after each is lowered to low FIRRTL.
LogicalResult
FirtoolDriver::runPipeline(mlir::OwningOpRef<mlir::ModuleOp> &module,
                           StringRef inputFilename, StringRef baseCircuitName) {
  // Apply any pass manager command line options.
  PassManager pm(&context);
  pm.enableVerifier(verifyPasses);
  pm.enableTiming(ts);
  if (verbosePassExecutions)
    pm.addInstrumentation(
        std::make_unique<
            VerbosePassInstrumentation<firrtl::CircuitOp, mlir::ModuleOp>>(
            "firtool"));
  if (failed(applyPassManagerCLOptions(pm)))
    return failure();

  if (failed(firtool::populatePreprocessTransforms(pm, firtoolOptions)))
    return failure();

  // If the user asked for --parse-only, stop after running LowerAnnotations.
  if (outputFormat == OutputParseOnly) {
    if (failed(pm.run(module.get())))
      return failure();
    auto outputTimer = ts.nest("Print .mlir output");
    return printOp(*module, (*outputFile)->os());
  }

  if (!highFIRRTLPassPlugin.empty())
    if (failed(parsePassPipeline(StringRef(highFIRRTLPassPlugin), pm)))
      return failure();

  if (failed(firtool::populateCHIRRTLToLowFIRRTL(pm, firtoolOptions)))
    return failure();

  if (firtoolOptions.shouldLinkLowFIRRTL()) {
    assert(!baseCircuitName.empty() && "linking needs a base circuit");
    if (failed(firtool::populateLinkLowFIRRTL(pm, firtoolOptions,
                                              baseCircuitName)))
      return failure();
  }

  if (!lowFIRRTLPassPlugin.empty())
    if (failed(parsePassPipeline(StringRef(lowFIRRTLPassPlugin), pm)))
      return failure();

  // Lower if we are going to verilog or if lowering was specifically
  // requested.
  if (outputFormat != OutputIRFir) {
    if (failed(
            firtool::populateLowFIRRTLToHW(pm, firtoolOptions, inputFilename)))
      return failure();
    if (!hwPassPlugin.empty())
      if (failed(parsePassPipeline(StringRef(hwPassPlugin), pm)))
        return failure();
    // Add passes specific to btor2 emission
    if (outputFormat == OutputBTOR2)
      if (failed(firtool::populateHWToBTOR2(pm, firtoolOptions,
                                            (*outputFile)->os())))
        return failure();

    // If requested, emit the HW IR to hwOutFile.
    if (!hwOutFile.empty())
      pm.addPass(std::make_unique<DumpIRPass>(hwOutFile.getValue()));

    if (outputFormat != OutputIRHW)
      if (failed(firtool::populateHWToSV(pm, firtoolOptions)))
        return failure();
    if (!svPassPlugin.empty())
      if (failed(parsePassPipeline(StringRef(svPassPlugin), pm)))
        return failure();
  }

  // Both debug formats use the locations recorded by ExportVerilog.
  if (emitHGLDD || !uhdiOutputFile.empty())
    loweringOptions.emitVerilogLocations = true;

  // Load the emitter options from the command line. Command line options if
  // specified will override any module options.
  if (loweringOptions.toString() != LoweringOptions().toString())
    loweringOptions.setAsAttribute(module.get());

  // Add passes specific to Verilog emission if we're going there.
  if (outputFormat == OutputVerilog || outputFormat == OutputSplitVerilog ||
      outputFormat == OutputIRVerilog) {

    // Emit a single file or multiple files depending on the output format.
    switch (outputFormat) {
    default:
      llvm_unreachable("can't reach this");
    case OutputVerilog:
      if (failed(firtool::populateExportVerilog(pm, firtoolOptions,
                                                (*outputFile)->os())))
        return failure();
      if (emitHGLDD)
        pm.addPass(std::make_unique<EmitHGLDDPass>((*outputFile)->os()));
      break;
    case OutputSplitVerilog:
      if (failed(firtool::populateExportSplitVerilog(
              pm, firtoolOptions, firtoolOptions.getOutputFilename())))
        return failure();
      if (emitHGLDD)
        pm.addPass(std::make_unique<EmitSplitHGLDDPass>());
      break;
    case OutputIRVerilog:
      // Run the ExportVerilog pass to get its lowering, but discard the output.
      if (failed(firtool::populateExportVerilog(pm, firtoolOptions,
                                                llvm::nulls())))
        return failure();
      break;
    }

    if (!uhdiOutputFile.empty()) {
      StringRef netlistFile;
      if (outputFormat == OutputVerilog &&
          !firtoolOptions.isDefaultOutputFilename())
        netlistFile = firtoolOptions.getOutputFilename();
      pm.addPass(std::make_unique<EmitUHDIPass>(uhdiOutputFile, netlistFile));
    }

    // If requested, print the final MLIR into mlirOutFile.
    if (!mlirOutFile.empty()) {
      // Run final IR mutations to clean it up after ExportVerilog and before
      // emitting the final MLIR.
      if (failed(firtool::populateFinalizeIR(pm, firtoolOptions)))
        return failure();

      pm.addPass(std::make_unique<DumpIRPass>(mlirOutFile.getValue()));
    }
  }

  if (failed(pm.run(module.get())))
    return failure();

  if (outputFormat == OutputIRFir || outputFormat == OutputIRHW ||
      outputFormat == OutputIRSV || outputFormat == OutputIRVerilog) {
    auto outputTimer = ts.nest("Print .mlir output");
    if (failed(printOp(*module, (*outputFile)->os())))
      return failure();
  }

  // We intentionally "leak" the Module into the MLIRContext instead of
  // deallocating it.  There is no need to deallocate it right before process
  // exit.
  (void)module.release();
  return success();
}

/// Process a single buffer of `input`, held by `sourceMgr`.
LogicalResult FirtoolDriver::processBuffer(llvm::SourceMgr &sourceMgr,
                                           const InputFile &input) {
  // Add the annotation file if one was explicitly specified.
  unsigned numAnnotationFiles = 0;
  for (const auto &inputAnnotationFilename : inputAnnotationFilenames) {
    std::string annotationFilenameDetermined;
    if (!sourceMgr.AddIncludeFile(inputAnnotationFilename, llvm::SMLoc(),
                                  annotationFilenameDetermined)) {
      llvm::errs() << "cannot open input annotation file '"
                   << inputAnnotationFilename
                   << "': No such file or directory\n";
      return failure();
    }
    ++numAnnotationFiles;
  }

  auto module = parseBuffer(sourceMgr, input.format, numAnnotationFiles);
  if (!module)
    return failure();

  return runPipeline(module, input.filename, /*baseCircuitName=*/{});
}

class FileLineColLocsAsNotesDiagnosticHandler : public ScopedDiagnosticHandler {
public:
  FileLineColLocsAsNotesDiagnosticHandler(MLIRContext *ctxt)
      : ScopedDiagnosticHandler(ctxt) {
    setHandler([](Diagnostic &d) {
      SmallPtrSet<Location, 8> locs;
      // Recursively scan for FileLineColLoc locations.
      d.getLocation()->walk([&](Location loc) {
        if (isa<FileLineColLoc>(loc))
          locs.insert(loc);
        return WalkResult::advance();
      });

      // Drop top-level location the diagnostic is reported on.
      locs.erase(d.getLocation());
      // As well as the location the SourceMgrDiagnosticHandler will use.
      if (auto reportLoc = d.getLocation()->findInstanceOf<FileLineColLoc>())
        locs.erase(reportLoc);

      // Attach additional locations as notes on the diagnostic.
      for (auto l : locs)
        d.attachNote(l) << "additional location here";
      return failure();
    });
  }
};

class ErrorDiagnosticDumper : public ScopedDiagnosticHandler {
  // Mutex to protect concurrent access to the errors vector, though typically
  // not needed as ErrorDiagnosticDumper usually runs outside of parallel
  // contexts.
  llvm::sys::SmartMutex<true> mutex;
  std::unique_ptr<llvm::ToolOutputFile> outputFile;
  std::unique_ptr<json::OStream> jsonStream;
  bool errorEmitted = false;

  void convertLocToJson(Location loc, SmallVector<json::Value> &locs) {
    if (auto fileLineColLoc = dyn_cast<FileLineColLoc>(loc)) {
      json::Object obj;
      obj["file"] = fileLineColLoc.getFilename().getValue();
      obj["line"] = fileLineColLoc.getLine();
      obj["column"] = fileLineColLoc.getColumn();
      locs.push_back(std::move(obj));
      return;
    }
    if (auto fusedLoc = dyn_cast<FusedLoc>(loc)) {
      for (auto l : fusedLoc.getLocations())
        convertLocToJson(l, locs);
      return;
    }
    // TODO: Serialize others.
  }

  json::Value convertToJSON(Diagnostic &d) {
    json::Object obj;
    obj["message"] = d.str();
    SmallVector<json::Value> locs;
    convertLocToJson(d.getLocation(), locs);
    obj["location"] = json::Array(locs);
    assert(d.getSeverity() == mlir::DiagnosticSeverity::Error &&
           "only errors are expected");
    return std::move(obj);
  }

public:
  ErrorDiagnosticDumper(MLIRContext *ctxt) : ScopedDiagnosticHandler(ctxt) {
    if (errorDiagnosticsFile.empty())
      return;
    std::string error;
    outputFile = openOutputFile(errorDiagnosticsFile.getValue(), &error);
    if (!outputFile) {
      errs() << error;
      return;
    }

    jsonStream = std::make_unique<json::OStream>(outputFile->os());
    jsonStream->arrayBegin();

    // Set a handler that captures errors.
    setHandler([&](Diagnostic &d) {
      if (d.getSeverity() == mlir::DiagnosticSeverity::Error) {
        llvm::sys::SmartScopedLock<true> lock(mutex);
        auto json = convertToJSON(d);
        jsonStream->value(json);
        errorEmitted = true;
      }
      return failure();
    });
  }

  ~ErrorDiagnosticDumper() {
    if (errorDiagnosticsFile.empty() || !outputFile)
      return;

    assert(jsonStream && "jsonStream should have been initialized");

    jsonStream->arrayEnd();
    jsonStream->flush();
    if (errorEmitted)
      outputFile->keep();
  }
};

/// Run `fn` with diagnostics reported against `sourceMgr`.
/// With --verify-diagnostics, the result is whether the diagnostics matched the
/// ones expected by `sourceMgr`, not the result of `fn`.
LogicalResult
FirtoolDriver::withDiagnosticHandlers(llvm::SourceMgr &sourceMgr,
                                      llvm::function_ref<LogicalResult()> fn) {
  if (!verifyDiagnostics) {
    SourceMgrDiagnosticHandler sourceMgrHandler(sourceMgr,
                                                &context /*, shouldShow */);
    FileLineColLocsAsNotesDiagnosticHandler addLocs(&context);
    ErrorDiagnosticDumper errorDumper(&context);
    return fn();
  }

  SourceMgrDiagnosticVerifierHandler sourceMgrHandler(sourceMgr, &context);
  ErrorDiagnosticDumper errorDumper(&context);
  context.printOpOnDiagnostic(false);
  (void)fn();
  return sourceMgrHandler.verify();
}

/// Process a single split of the input. This allocates a source manager and
/// creates a regular or verifying diagnostic handler, depending on whether the
/// user set the verifyDiagnostics option.
/// The `buffer` is the buffer of `input`, or one split of it.
LogicalResult
FirtoolDriver::processInputSplit(const InputFile &input,
                                 std::unique_ptr<llvm::MemoryBuffer> buffer) {
  // In LLVM commit b6a98b9, we started creating splits that don't have null
  // terminated buffers, which are assumed by our tool and the SourceMgr. Make
  // a copy to ensure null-termination.
  if (!buffer->getBuffer().ends_with('\0')) {
    buffer = llvm::MemoryBuffer::getMemBufferCopy(
        buffer->getBuffer(), buffer->getBufferIdentifier());
  }

  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(std::move(buffer), llvm::SMLoc());
  sourceMgr.setIncludeDirs(includeDirs);
  return withDiagnosticHandlers(
      sourceMgr, [&] { return processBuffer(sourceMgr, input); });
}

/// Process the entire input provided by the user, splitting it up if the
/// corresponding option was specified.
LogicalResult FirtoolDriver::processInput(InputFile &input) {
  if (!splitInputFile)
    return processInputSplit(input, std::move(input.buffer));

  // Emit an error if the user provides a separate annotation file alongside
  // split input. This is technically not a problem, but the user likely
  // expects the annotation file to be split as well, which is not the case.
  // To prevent any frustration, we detect this constellation and emit an
  // error here. The user can provide annotations for each split using the
  // inline JSON syntax in FIRRTL.
  if (!inputAnnotationFilenames.empty()) {
    llvm::errs() << "annotation file cannot be used with split input: "
                    "use inline JSON syntax on FIRRTL `circuit` to specify "
                    "per-split annotations\n";
    return failure();
  }

  return splitAndProcessBuffer(
      std::move(input.buffer),
      [&](std::unique_ptr<MemoryBuffer> buffer, raw_ostream &) {
        return processInputSplit(input, std::move(buffer));
      },
      llvm::outs());
}

/// Route each annotation in the annotation files to the circuit named by its
/// target.
/// Annotations whose target names no circuit go to the base circuit.
LogicalResult FirtoolDriver::routeAnnotationFiles(mlir::ModuleOp module,
                                                  firrtl::CircuitOp baseCircuit,
                                                  llvm::SourceMgr &sourceMgr) {
  llvm::StringMap<firrtl::CircuitOp> circuits;
  for (auto circuit : module.getOps<firrtl::CircuitOp>())
    circuits[circuit.getName()] = circuit;

  llvm::MapVector<firrtl::CircuitOp, SmallVector<Attribute>> routed;
  for (const auto &filename : inputAnnotationFilenames) {
    std::string fullPath;
    auto bufferID = sourceMgr.AddIncludeFile(filename, SMLoc(), fullPath);
    if (!bufferID) {
      llvm::errs() << "cannot open input annotation file '" << filename
                   << "': No such file or directory\n";
      return failure();
    }
    auto loc = FileLineColLoc::get(&context, fullPath, 0, 0);
    auto json = json::parse(sourceMgr.getMemoryBuffer(bufferID)->getBuffer());
    if (auto err = json.takeError()) {
      handleAllErrors(std::move(err), [&](const json::ParseError &a) {
        emitError(loc, "Failed to parse JSON Annotations").attachNote()
            << a.message();
      });
      return failure();
    }
    SmallVector<Attribute> annos;
    json::Path::Root root;
    if (!firrtl::importAnnotationsFromJSONRaw(json.get(), annos, root,
                                              &context)) {
      std::string message;
      llvm::raw_string_ostream os(message);
      root.printErrorContext(json.get(), os);
      emitError(loc, "Invalid/unsupported annotation format").attachNote()
          << message;
      return failure();
    }

    for (auto anno : annos) {
      auto circuit = baseCircuit;
      if (auto target =
              cast<DictionaryAttr>(anno).getAs<StringAttr>("target")) {
        auto canonical = firrtl::canonicalizeTarget(target.getValue());
        auto tokens = firrtl::tokenizePath(canonical);
        if (tokens && !tokens->circuit.empty()) {
          circuit = circuits.lookup(tokens->circuit);
          if (!circuit)
            return emitError(loc, "annotation target '")
                   << target.getValue()
                   << "' names a circuit that is not an input";
        }
      }
      routed[circuit].push_back(anno);
    }
  }

  // Annotation files append to the inline annotations of each circuit.
  for (auto &[circuit, annos] : routed) {
    SmallVector<Attribute> all;
    if (auto inlineAnnos =
            circuit->getAttrOfType<ArrayAttr>(firrtl::rawAnnotations))
      llvm::append_range(all, inlineAnnos);
    llvm::append_range(all, annos);
    circuit->setAttr(firrtl::rawAnnotations, ArrayAttr::get(&context, all));
  }
  return success();
}

/// Parse every input into its own circuit, then compile them together, linking
/// them into the circuit of the first input after lowering each to low FIRRTL.
/// The `sourceMgr` reports diagnostics in any of the inputs and reads the
/// annotation files.
LogicalResult FirtoolDriver::parseAndLinkInputs(llvm::SourceMgr &sourceMgr,
                                                ArrayRef<InputFile> inputs) {
  auto &firstInput = inputs.front();
  mlir::OwningOpRef<mlir::ModuleOp> module(
      mlir::ModuleOp::create(FileLineColLoc::get(
          &context, firstInput.buffer->getBufferIdentifier(), 0, 0)));

  for (auto &input : inputs) {
    llvm::SourceMgr inputSourceMgr;
    inputSourceMgr.AddNewSourceBuffer(
        llvm::MemoryBuffer::getMemBuffer(input.buffer->getMemBufferRef()),
        llvm::SMLoc());
    inputSourceMgr.setIncludeDirs(includeDirs);
    auto parsed = parseBuffer(inputSourceMgr, input.format,
                              /*numAnnotationFiles=*/0);
    if (!parsed)
      return failure();
    for (auto &op : llvm::make_early_inc_range(*parsed->getBody())) {
      if (!isa<firrtl::CircuitOp>(op))
        return op.emitError("only FIRRTL circuits can be linked");
      op.moveBefore(module->getBody(), module->getBody()->end());
    }
  }

  // Circuit names identify the inputs for annotation targets and mangling.
  firrtl::CircuitOp baseCircuit;
  llvm::StringMap<firrtl::CircuitOp> circuits;
  for (auto circuit : module->getOps<firrtl::CircuitOp>()) {
    if (!baseCircuit)
      baseCircuit = circuit;
    auto [it, inserted] = circuits.try_emplace(circuit.getName(), circuit);
    if (!inserted)
      return circuit.emitError("circuit '")
             << circuit.getName() << "' is defined by more than one input";
  }
  if (!baseCircuit)
    return module->emitError("no FIRRTL circuit to link");

  if (failed(routeAnnotationFiles(*module, baseCircuit, sourceMgr)))
    return failure();

  firtoolOptions.setLinkLowFIRRTL(true);
  return runPipeline(module, firstInput.filename, baseCircuit.getName());
}

/// Process several inputs that are compiled separately and then linked.
LogicalResult FirtoolDriver::processLinkedInputs(ArrayRef<InputFile> inputs) {
  if (splitInputFile) {
    llvm::errs() << "split input cannot be used with multiple input files\n";
    return failure();
  }

  // One source manager sees every input so diagnostics can show any of them.
  // The inputs keep ownership of their buffers.
  llvm::SourceMgr sourceMgr;
  for (auto &input : inputs)
    sourceMgr.AddNewSourceBuffer(
        llvm::MemoryBuffer::getMemBuffer(input.buffer->getMemBufferRef()),
        llvm::SMLoc());
  sourceMgr.setIncludeDirs(includeDirs);

  return withDiagnosticHandlers(
      sourceMgr, [&] { return parseAndLinkInputs(sourceMgr, inputs); });
}

/// Figure out the format of an input from its name or contents.
static InputFormatKind detectInputFormat(StringRef filename,
                                         llvm::MemoryBuffer &input) {
  if (filename.ends_with(".fir"))
    return InputFIRFile;
  if (filename.ends_with(".mlir") || filename.ends_with(".mlirbc") ||
      mlir::isBytecode(input))
    return InputMLIRFile;
  return InputUnspecified;
}

/// This implements the top-level logic for the firtool command, invoked once
/// command line options are parsed and LLVM/MLIR are all set up and ready to
/// go.
static LogicalResult executeFirtool(MLIRContext &context,
                                    firtool::FirtoolOptions &firtoolOptions) {
  // Create the timing manager we use to sample execution times.
  DefaultTimingManager tm;
  applyDefaultTimingManagerCLOptions(tm);
  auto ts = tm.getRootScope();

  // Set up the input files.
  SmallVector<std::string> filenames(inputFilenames.begin(),
                                     inputFilenames.end());
  if (filenames.empty())
    filenames.push_back("-");
  std::string errorMessage;
  SmallVector<InputFile> inputs;
  for (auto &filename : filenames) {
    auto buffer = openInputFile(filename, &errorMessage);
    if (!buffer) {
      llvm::errs() << errorMessage << "\n";
      return failure();
    }

    // Figure out the input format if unspecified.
    auto format = inputFormat.getValue();
    if (format == InputUnspecified)
      format = detectInputFormat(filename, *buffer);
    if (format == InputUnspecified) {
      llvm::errs() << "unknown input format: "
                      "specify with -format=fir or -format=mlir\n";
      return failure();
    }
    inputs.push_back({filename, format, std::move(buffer)});
  }

  if (!uhdiOutputFile.empty()) {
    if (splitInputFile) {
      llvm::errs() << "--emit-uhdi cannot be used with --split-input-file\n";
      return failure();
    }
    if (outputFormat != OutputVerilog && outputFormat != OutputSplitVerilog &&
        outputFormat != OutputIRVerilog) {
      llvm::errs() << "--emit-uhdi requires Verilog emission\n";
      return failure();
    }
    if (uhdiOutputFile == firtoolOptions.getOutputFilename()) {
      llvm::errs() << "--emit-uhdi and -o must use different paths\n";
      return failure();
    }
  }

  // Create the output directory or output file depending on our mode.
  std::optional<std::unique_ptr<llvm::ToolOutputFile>> outputFile;
  if (outputFormat != OutputSplitVerilog) {
    // Create an output file.
    outputFile.emplace(
        openOutputFile(firtoolOptions.getOutputFilename(), &errorMessage));
    if (!(*outputFile)) {
      llvm::errs() << errorMessage << "\n";
      return failure();
    }
  } else {
    // Create an output directory.
    if (firtoolOptions.isDefaultOutputFilename()) {
      llvm::errs() << "missing output directory: specify with -o=<dir>\n";
      return failure();
    }
    auto error =
        llvm::sys::fs::create_directories(firtoolOptions.getOutputFilename());
    if (error) {
      llvm::errs() << "cannot create output directory '"
                   << firtoolOptions.getOutputFilename()
                   << "': " << error.message() << "\n";
      return failure();
    }
  }

  // Register our dialects.
  context.loadDialect<chirrtl::CHIRRTLDialect, emit::EmitDialect,
                      firrtl::FIRRTLDialect, hw::HWDialect, comb::CombDialect,
                      seq::SeqDialect, om::OMDialect, sv::SVDialect,
                      verif::VerifDialect, ltl::LTLDialect, debug::DebugDialect,
                      sim::SimDialect>();

  // Process the input.
  FirtoolDriver driver{context, firtoolOptions, ts, outputFile};
  if (inputs.size() == 1) {
    if (failed(driver.processInput(inputs.front())))
      return failure();
  } else if (failed(driver.processLinkedInputs(inputs))) {
    return failure();
  }

  // If the result succeeded and we're emitting a file, close it.
  if (outputFile.has_value())
    (*outputFile)->keep();

  return success();
}

/// Main driver for firtool command.  This sets up LLVM and MLIR, and parses
/// command line options before passing off to 'executeFirtool'.  This is set up
/// so we can `exit(0)` at the end of the program to avoid teardown of the
/// MLIRContext and modules inside of it (reducing compile time).
int main(int argc, char **argv) {
  InitLLVM y(argc, argv);

  // Set the bug report message to indicate users should file issues on
  // llvm/circt and not llvm/llvm-project.
  setBugReportMsg(circtBugReportMsg);

  // Hide default LLVM options, other than for this tool.
  // MLIR options are added below.
  cl::HideUnrelatedOptions(mainCategory);

  /// Set the callback to load a pass plugin.
  passPlugins.setCallback([&](const std::string &pluginPath) {
    llvm::errs() << "[firtool] load plugin " << pluginPath << '\n';
    auto plugin = PassPlugin::load(pluginPath);
    if (!plugin) {
      errs() << plugin.takeError() << '\n';
      errs() << "Failed to load passes from '" << pluginPath
             << "'. Request ignored.\n";
      return;
    }
    plugin.get().registerPassRegistryCallbacks();
  });

  // Register passes before parsing command-line options, so that they are
  // available for use with options like `--mlir-print-ir-before`.
  {
    // MLIR transforms:
    // Don't use registerTransformsPasses, pulls in too much.
    registerCSEPass();
    registerCanonicalizerPass();
    registerStripDebugInfoPass();
    registerSymbolDCEPass();

    // Dialect passes:
    firrtl::registerPasses();
    om::registerPasses();
    sv::registerPasses();
    hw::registerFlattenModulesPass();
    verif::registerPasses();

    // Export passes:
    registerExportSplitVerilogPass();
    registerExportVerilogPass();

    // Conversion passes:
    registerPrepareForEmissionPass();
    registerLowerFIRRTLToHWPass();
    registerLegalizeAnonEnumsPass();
    registerLowerSeqToSVPass();
    registerLowerSimToSVPass();
    registerLowerVerifToSVPass();
    registerLowerLTLToCorePass();
    registerConvertHWToBTOR2Pass();
  }

  // Register any pass manager command line options.
  registerMLIRContextCLOptions();
  registerPassManagerCLOptions();
  registerDefaultTimingManagerCLOptions();
  registerAsmPrinterCLOptions();
  firtool::registerFirtoolCLOptions();
  cl::AddExtraVersionPrinter(
      [](raw_ostream &os) { os << getCirctVersion() << '\n'; });
  // Parse pass names in main to ensure static initialization completed.
  cl::ParseCommandLineOptions(argc, argv, "MLIR-based FIRRTL compiler\n");

  // Set up custom thread pool if multi-threading is requested, and limit the
  // number of threads used by llvm internally.
  llvm::ThreadPoolStrategy strategy = llvm::hardware_concurrency(numThreads);
  llvm::parallel::strategy = strategy;
  llvm::DefaultThreadPool threadPool(strategy);

  // Create MLIRContext with threading initially disabled so we can set a custom
  // thread pool.
  MLIRContext context(MLIRContext::Threading::DISABLED);

  // Set the thread pool on the context.
  if (threadPool.getMaxConcurrency() > 1) {
    context.setThreadPool(threadPool);
  }

  // Get firtool options from cmdline
  firtool::FirtoolOptions firtoolOptions;

  // Do the guts of the firtool process.
  auto result = executeFirtool(context, firtoolOptions);

  // Use "exit" instead of return'ing to signal completion.  This avoids
  // invoking the MLIRContext destructor, which spends a bunch of time
  // deallocating memory etc which process exit will do for us.
  exit(failed(result));
}
