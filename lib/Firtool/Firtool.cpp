//===- Firtool.cpp - Definitions for the firtool pipeline setup -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Firtool/Firtool.h"
#include "circt/Conversion/Passes.h"
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "circt/Dialect/FIRRTL/Passes.h"
#include "circt/Dialect/HW/HWPasses.h"
#include "circt/Dialect/OM/OMPasses.h"
#include "circt/Dialect/SV/SVPasses.h"
#include "circt/Dialect/Seq/SeqPasses.h"
#include "circt/Dialect/Verif/VerifPasses.h"
#include "circt/Support/Passes.h"
#include "circt/Transforms/Passes.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

using namespace circt;

//===----------------------------------------------------------------------===//
// Preprocess Transforms
//===----------------------------------------------------------------------===//

static LogicalResult
addPreprocessCircuitPasses(mlir::OpPassManager &cpm,
                           const firtool::FirtoolOptions &opt) {
  cpm.addPass(firrtl::createCheckRecursiveInstantiation());
  cpm.addPass(firrtl::createCheckLayers());
  // Legalize away "open" aggregates to hw-only versions.
  cpm.addPass(firrtl::createLowerOpenAggs());

  cpm.addPass(firrtl::createResolvePaths());

  cpm.addPass(firrtl::createLowerFIRRTLAnnotations(
      {/*ignoreAnnotationClassless=*/opt.shouldDisableClasslessAnnotations(),
       /*ignoreAnnotationUnknown=*/opt.shouldDisableUnknownAnnotations(),
       /*noRefTypePorts=*/opt.shouldLowerNoRefTypePortAnnotations()}));

  cpm.addPass(firrtl::createLowerIntmodules(
      {/*fixupEICGWrapper=*/opt.shouldFixupEICGWrapper()}));
  cpm.nest<firrtl::FModuleOp>().addPass(firrtl::createLowerIntrinsics(
      {/*emitDebugInfo=*/opt.shouldEnableDebugInfo()}));
  // `firrtl.class` is not an FModuleOp, so it needs its own nest. Debug
  // intrinsics in class bodies are only erased, with a warning under -g.
  cpm.nest<firrtl::ClassOp>().addPass(firrtl::createLowerIntrinsics(
      {/*emitDebugInfo=*/opt.shouldEnableDebugInfo()}));
  // Without -g, the source class names of extmodules are dropped before Dedup.
  if (!opt.shouldEnableDebugInfo())
    cpm.nest<firrtl::FExtModuleOp>().addPass(
        firrtl::createLowerIntrinsics({/*emitDebugInfo=*/false}));

  if (opt.shouldEnableDebugInfo())
    cpm.addNestedPass<firrtl::FModuleOp>(firrtl::createMaterializeDebugInfo());

  return success();
}

LogicalResult firtool::populatePreprocessTransforms(mlir::PassManager &pm,
                                                    const FirtoolOptions &opt) {
  return addPreprocessCircuitPasses(pm.nest<firrtl::CircuitOp>(), opt);
}

//===----------------------------------------------------------------------===//
// CHIRRTL to Low FIRRTL
//===----------------------------------------------------------------------===//

/// Add the passes that collect metadata about, or restructure, the hierarchy
/// below the DUT.
static void addDesignMetadataPasses(mlir::OpPassManager &cpm,
                                    const firtool::FirtoolOptions &opt) {
  cpm.addPass(firrtl::createAddSeqMemPorts());

  cpm.addPass(firrtl::createCreateSiFiveMetadata(
      {/*replSeqMem=*/opt.shouldReplaceSequentialMemories(),
       /*replSeqMemFile=*/opt.getReplaceSequentialMemoriesFile().str()}));

  // This pass must be run after InjectDUTHierarchy.
  //
  // TODO: This pass should be deleted along with InjectDUTHierarchy.
  cpm.addPass(firrtl::createExtractInstances(
      {/*emitDebugInfo=*/opt.shouldEnableDebugInfo()}));
}

static LogicalResult
addCHIRRTLToLowFIRRTLCircuitPasses(mlir::OpPassManager &cpm,
                                   const firtool::FirtoolOptions &opt) {
  cpm.addPass(firrtl::createLowerSignatures());

  // This pass is _not_ idempotent.  It preserves its controlling annotation for
  // use by ExtractInstances.  This pass should be run before ExtractInstances.
  //
  // TODO: This pass should be deleted.
  cpm.addPass(firrtl::createInjectDUTHierarchy(
      {/*emitDebugInfo=*/opt.shouldEnableDebugInfo()}));

  if (!opt.shouldDisableOptimization()) {
    if (opt.shouldDisableCSEinClasses())
      cpm.nest<firrtl::FModuleOp>().addPass(mlir::createCSEPass());
    else
      cpm.nestAny().addPass(mlir::createCSEPass());
  }

  cpm.nest<firrtl::FModuleOp>().addPass(firrtl::createPassiveWires());

  cpm.nest<firrtl::FModuleOp>().addPass(
      firrtl::createDropName({/*preserveMode=*/opt.getPreserveMode()}));

  cpm.nest<firrtl::FModuleOp>().addPass(firrtl::createLowerCHIRRTLPass());

  // Run LowerMatches before InferWidths, as the latter does not support the
  // match statement, but it does support what they lower to.
  cpm.nest<firrtl::FModuleOp>().addPass(firrtl::createLowerMatches());

  // Width inference creates canonicalization opportunities.
  firrtl::InferWidthsOptions inferWidthsOptions;
  inferWidthsOptions.warnOnTruncation = opt.shouldWarnOnTruncation();
  cpm.addPass(firrtl::createInferWidths(inferWidthsOptions));
  cpm.nest<firrtl::FModuleOp>().addPass(firrtl::createLowerSizeOf());

  cpm.addPass(firrtl::createInferResets());
  cpm.addPass(firrtl::createFullReset());

  // TODO: Move this to the same location as SpecializeLayers.
  cpm.addPass(firrtl::createSpecializeOption(
      {/*selectDefaultInstanceChoice*/ opt
           .shouldSelectDefaultInstanceChoice()}));

  cpm.addPass(firrtl::createDropConst());

  if (opt.shouldDedup())
    cpm.addPass(firrtl::createDedup());

  if (opt.shouldConvertVecOfBundle()) {
    cpm.addPass(firrtl::createLowerFIRRTLTypes(
        {/*preserveAggregate=*/firrtl::PreserveAggregate::All,
         /*preserveMemories*/ firrtl::PreserveAggregate::All}));
    cpm.addPass(firrtl::createVBToBV());
  }

  if (!opt.shouldLowerMemories())
    cpm.nest<firrtl::FModuleOp>().addPass(firrtl::createFlattenMemory());

  // The input mlir file could be firrtl dialect so we might need to clean
  // things up.
  //  pm.addNestedPass<firrtl::CircuitOp>(firrtl::createLowerSignaturesPass());
  cpm.addPass(firrtl::createLowerFIRRTLTypes(
      {/*preserveAggregate=*/opt.getPreserveAggregate(),
       /*preserveMemory=*/firrtl::PreserveAggregate::None}));

  {
    auto &modulePM = cpm.nest<firrtl::FModuleOp>();
    modulePM.addPass(firrtl::createExpandWhens());
    modulePM.addPass(firrtl::createSFCCompat());
  }

  // InferDomains runs after ExpandWhens because FIRRTL allows for last-connect
  // semantics and users have historically relied on this behavior to set
  // default connections that are then overridden later.  If this pass is run
  // before ExpandWhens, then users can get errors if they rely on last-connect
  // semantics.
  if (auto mode = firtool::FirtoolOptions::toInferDomainsPassMode(
          opt.getDomainMode())) {
    firrtl::InferDomainsOptions passOptions;
    passOptions.mode = *mode;
    passOptions.skippedDomains.assign(opt.getSkippedDomains().begin(),
                                      opt.getSkippedDomains().end());
    cpm.addPass(firrtl::createInferDomains(passOptions));
  }

  if (opt.shouldStripDomain())
    cpm.addPass(firrtl::createStripDomains());

  cpm.addPass(firrtl::createCheckCombLoops());

  // Must run this pass after all diagnostic passes have run, otherwise it can
  // hide errors.
  cpm.addPass(firrtl::createSpecializeLayers());

  // Run after inference, layer specialization.
  if (opt.shouldConvertProbesToSignals())
    cpm.addPass(firrtl::createProbesToSignals());

  cpm.addPass(
      firrtl::createInliner({/*emitDebugInfo=*/opt.shouldEnableDebugInfo()}));

  cpm.nest<firrtl::FModuleOp>().addPass(firrtl::createLayerMerge());

  // Preset the random initialization parameters for each module. The current
  // implementation assumes it can run at a time where every register is
  // currently in the final module it will be emitted in, all registers have
  // been created, and no registers have yet been removed.
  if (opt.isRandomEnabled(firtool::FirtoolOptions::RandomKind::Reg))
    cpm.nest<firrtl::FModuleOp>().addPass(
        firrtl::createRandomizeRegisterInit());

  // If we parsed a FIRRTL file and have optimizations enabled, clean it up.
  if (!opt.shouldDisableOptimization())
    cpm.nest<firrtl::FModuleOp>().addPass(createSimpleCanonicalizerPass());

  // Run the infer-rw pass, which merges read and write ports of a memory with
  // mutually exclusive enables.
  if (!opt.shouldDisableOptimization())
    cpm.nest<firrtl::FModuleOp>().addPass(firrtl::createInferReadWrite());

  if (opt.shouldReplaceSequentialMemories())
    cpm.addPass(firrtl::createLowerMemory(
        {/*emitDebugInfo=*/opt.shouldEnableDebugInfo()}));

  if (!opt.shouldDisableOptimization())
    cpm.addPass(firrtl::createIMConstProp());

  // These passes need the whole design below the DUT.
  // When linking, they run once on the linked circuit instead.
  if (!opt.shouldLinkLowFIRRTL())
    addDesignMetadataPasses(cpm, opt);

  // Run SymbolDCE as late as possible, but before InnerSymbolDCE. This is for
  // hierpathop's and just for general cleanup.
  cpm.addPass(mlir::createSymbolDCEPass());

  // Run InnerSymbolDCE as late as possible, but before IMDCE.
  cpm.addPass(firrtl::createInnerSymbolDCE());

  // The above passes, IMConstProp in particular, introduce additional
  // canonicalization opportunities that we should pick up here before we
  // proceed to output-specific pipelines.
  if (!opt.shouldDisableOptimization()) {
    if (!opt.shouldDisableWireElimination())
      cpm.nest<firrtl::FModuleOp>().addPass(
          circt::firrtl::createEliminateWires());
    cpm.nest<firrtl::FModuleOp>().addPass(createSimpleCanonicalizerPass());
    cpm.nest<firrtl::FModuleOp>().addPass(
        circt::firrtl::createRegisterOptimizer());
    // Re-run IMConstProp to propagate constants produced by register
    // optimizations.
    cpm.addPass(firrtl::createIMConstProp());
    cpm.nest<firrtl::FModuleOp>().addPass(createSimpleCanonicalizerPass());
    cpm.addPass(firrtl::createIMDeadCodeElim());
    if (opt.shouldInlineInputOnlyModules()) {
      cpm.addPass(firrtl::createAnnotateInputOnlyModules());
      cpm.addPass(firrtl::createInliner(
          {/*emitDebugInfo=*/opt.shouldEnableDebugInfo()}));
      cpm.nest<firrtl::FModuleOp>().addPass(createSimpleCanonicalizerPass());
    }
  }

  // Always run this, required for legalization.
  cpm.nest<firrtl::FModuleOp>().addPass(firrtl::createMergeConnections(
      {/*enableAggressiveMergin=*/!opt
           .shouldDisableAggressiveMergeConnections()}));

  return success();
}

LogicalResult firtool::populateCHIRRTLToLowFIRRTL(mlir::PassManager &pm,
                                                  const FirtoolOptions &opt) {
  return addCHIRRTLToLowFIRRTLCircuitPasses(pm.nest<firrtl::CircuitOp>(), opt);
}

//===----------------------------------------------------------------------===//
// Link Low FIRRTL
//===----------------------------------------------------------------------===//

LogicalResult firtool::populateLinkLowFIRRTL(mlir::PassManager &pm,
                                             const FirtoolOptions &opt,
                                             StringRef baseCircuitName) {
  assert(opt.shouldLinkLowFIRRTL() &&
         "the pipeline before the link must have been built for linking");
  bool optimize =
      opt.shouldLinkTimeOptimize() && !opt.shouldDisableOptimization();
  pm.addPass(firrtl::createLinkCircuits(
      {/*baseCircuitName=*/baseCircuitName.str(), /*noMangle=*/false,
       /*internalize=*/optimize}));

  auto &cpm = pm.nest<firrtl::CircuitOp>();

  // Each circuit was checked in isolation, with extmodules standing in for
  // definitions in other circuits.
  // Re-run the checks whose verdict can change once the definitions are
  // linked in.
  cpm.addPass(firrtl::createCheckRecursiveInstantiation());
  cpm.addPass(firrtl::createCheckLayers());
  cpm.addPass(firrtl::createCheckCombLoops());

  addDesignMetadataPasses(cpm, opt);

  cpm.addPass(mlir::createSymbolDCEPass());
  cpm.addPass(firrtl::createInnerSymbolDCE());

  // The modules other inputs define are now private, so constants and dead
  // ports propagate across the former input boundaries.
  // Dedup and the Inliner do not run again: dedup groups and inline
  // annotations were consumed per input, and register randomization was
  // already laid out per module.
  if (optimize) {
    cpm.addPass(firrtl::createIMConstProp());
    cpm.nest<firrtl::FModuleOp>().addPass(createSimpleCanonicalizerPass());
    cpm.addPass(firrtl::createIMDeadCodeElim());
  }

  return success();
}

//===----------------------------------------------------------------------===//
// Low FIRRTL to HW
//===----------------------------------------------------------------------===//

static LogicalResult
addLowFIRRTLToHWCircuitPasses(mlir::OpPassManager &cpm,
                              const firtool::FirtoolOptions &opt,
                              StringRef inputFilename) {
  // Populate instance macros for instance choice operations before lowering to
  // HW.
  cpm.addPass(firrtl::createPopulateInstanceChoiceSymbols());

  // Run layersink immediately before LowerXMR. LowerXMR will "freeze" the
  // location of probed objects by placing symbols on them. Run layersink first
  // so that probed objects can be sunk if possible.
  if (!opt.shouldDisableLayerSink() && !opt.shouldDisableOptimization())
    cpm.addPass(firrtl::createLayerSink());

  // Lower the ref.resolve and ref.send ops and remove the RefType ports.
  // LowerToHW cannot handle RefType so, this pass must be run to remove all
  // RefType ports and ops.
  cpm.addPass(firrtl::createLowerXMR());

  // Layer lowering passes.  Move operations into layers when possible and
  // remove layers by converting them to other constructs.  This lowering
  // process can create a few optimization opportunities.
  //
  // TODO: Improve LowerLayers to avoid the need for canonicalization. See:
  //   https://github.com/llvm/circt/issues/7896

  cpm.addPass(firrtl::createLowerLayers(
      {/*emitAllBindFiles=*/opt.getEmitAllBindFiles(),
       /*emitDebugInfo=*/opt.shouldEnableDebugInfo()}));
  if (!opt.shouldDisableOptimization())
    cpm.nest<firrtl::FModuleOp>().addPass(createSimpleCanonicalizerPass());

  auto outputFilename = opt.getOutputFilename();
  if (outputFilename == "-")
    outputFilename = "";

  cpm.addPass(firrtl::createAssignOutputDirs(
      {/*outputDirOption=*/outputFilename.str()}));

  // Run passes to resolve Grand Central features.  This should run before
  // BlackBoxReader because Grand Central needs to inform BlackBoxReader where
  // certain black boxes should be placed.  Note: all Grand Central Taps related
  // collateral is resolved entirely by LowerAnnotations.
  // Run this after output directories are (otherwise) assigned,
  // so generated interfaces can be appropriately marked.
  cpm.addPass(
      firrtl::createGrandCentral({/*companionMode=*/opt.getCompanionMode(),
                                  /*noViews*/ opt.getNoViews()}));

  // Read black box source files into the IR.
  StringRef blackBoxRoot = opt.getBlackBoxRootPath().empty()
                               ? llvm::sys::path::parent_path(inputFilename)
                               : opt.getBlackBoxRootPath();
  cpm.addPass(
      firrtl::createBlackBoxReader({/*inputPrefix=*/blackBoxRoot.str()}));

  // Remove TraceAnnotations and write their updated paths to an output
  // annotation file.
  cpm.addPass(
      firrtl::createResolveTraces({opt.getOutputAnnotationFilename().str()}));

  cpm.addPass(firrtl::createLowerDPI());
  cpm.addPass(firrtl::createLowerDomains());
  cpm.addPass(firrtl::createLowerClasses());

  // Check for static asserts.
  cpm.addPass(circt::firrtl::createLint(
      {/*lintStaticAsserts=*/opt.getLintStaticAsserts(),
       /*lintXmrsInDesign=*/opt.getLintXmrsInDesign()}));

  return success();
}

LogicalResult firtool::populateLowFIRRTLToHW(mlir::PassManager &pm,
                                             const FirtoolOptions &opt,
                                             StringRef inputFilename) {
  if (failed(addLowFIRRTLToHWCircuitPasses(pm.nest<firrtl::CircuitOp>(), opt,
                                           inputFilename)))
    return failure();

  pm.addPass(createLowerFIRRTLToHWPass(opt.shouldEnableAnnotationWarning(),
                                       opt.getVerificationFlavor(),
                                       opt.shouldLowerToCore()));

  if (!opt.shouldDisableOptimization()) {
    auto &modulePM = pm.nest<hw::HWModuleOp>();
    modulePM.addPass(mlir::createCSEPass());
    modulePM.addPass(createSimpleCanonicalizerPass());
  }

  // Check inner symbols and inner refs.
  pm.addPass(hw::createVerifyInnerRefNamespace());

  // Run the verif op verification pass
  pm.nest<hw::HWModuleOp>().addPass(verif::createVerifyClockedAssertLikePass());

  return success();
}

//===----------------------------------------------------------------------===//
// HW to SV
//===----------------------------------------------------------------------===//

LogicalResult firtool::populateHWToSV(mlir::PassManager &pm,
                                      const FirtoolOptions &opt) {
  pm.nestAny().addPass(verif::createStripContractsPass());
  pm.addPass(verif::createLowerTestsPass());
  pm.addPass(
      verif::createLowerSymbolicValuesPass({opt.getSymbolicValueLowering()}));

  pm.addPass(seq::createExternalizeClockGate(opt.getClockGateOptions()));
  pm.addPass(circt::createLowerSimToSVPass());
  pm.addPass(circt::createLowerSeqToSVPass(
      {/*disableRegRandomization=*/!opt.isRandomEnabled(
           FirtoolOptions::RandomKind::Reg),
       /*disableMemRandomization=*/
       !opt.isRandomEnabled(FirtoolOptions::RandomKind::Mem),
       /*emitSeparateAlwaysBlocks=*/
       opt.shouldEmitSeparateAlwaysBlocks()}));
  pm.nest<hw::HWModuleOp>().addPass(createLowerVerifToSVPass());
  pm.addPass(seq::createHWMemSimImpl(
      {/*disableMemRandomization=*/!opt.isRandomEnabled(
           FirtoolOptions::RandomKind::Mem),
       /*disableRegRandomization=*/
       !opt.isRandomEnabled(FirtoolOptions::RandomKind::Reg),
       /*replSeqMem=*/opt.shouldReplaceSequentialMemories(),
       /*readEnableMode=*/opt.shouldIgnoreReadEnableMemories()
           ? seq::ReadEnableMode::Ignore
           : seq::ReadEnableMode::Undefined,
       /*addMuxPragmas=*/opt.shouldAddMuxPragmas(),
       /*addVivadoRAMAddressConflictSynthesisBugWorkaround=*/
       opt.shouldAddVivadoRAMAddressConflictSynthesisBugWorkaround()}));

  // If enabled, run the optimizer.
  if (!opt.shouldDisableOptimization()) {
    auto &modulePM = pm.nest<hw::HWModuleOp>();
    modulePM.addPass(mlir::createCSEPass());
    modulePM.addPass(createSimpleCanonicalizerPass());
    modulePM.addPass(mlir::createCSEPass());
    modulePM.addPass(sv::createHWCleanup(
        {/*mergeAlwaysBlocks=*/!opt.shouldEmitSeparateAlwaysBlocks()}));
  }

  // Check inner symbols and inner refs.
  pm.addPass(hw::createVerifyInnerRefNamespace());

  return success();
}

//===----------------------------------------------------------------------===//
// Export Verilog
//===----------------------------------------------------------------------===//

namespace detail {
LogicalResult
populatePrepareForExportVerilog(mlir::PassManager &pm,
                                const firtool::FirtoolOptions &opt) {

  // Run the verif op verification pass
  pm.nest<hw::HWModuleOp>().addPass(verif::createVerifyClockedAssertLikePass());

  // Legalize unsupported operations within the modules.
  pm.nest<hw::HWModuleOp>().addPass(sv::createHWLegalizeModules());

  // Tidy up the IR to improve verilog emission quality.
  if (!opt.shouldDisableOptimization())
    pm.nest<hw::HWModuleOp>().addPass(sv::createPrettifyVerilog());

  if (opt.shouldStripFirDebugInfo())
    pm.addPass(circt::createStripDebugInfoWithPredPass([](mlir::Location loc) {
      if (auto fileLoc = dyn_cast<FileLineColLoc>(loc))
        return fileLoc.getFilename().getValue().ends_with(".fir");
      return false;
    }));

  if (opt.shouldStripDebugInfo())
    pm.addPass(circt::createStripDebugInfoWithPredPass(
        [](mlir::Location loc) { return true; }));

  // Emit module and testbench hierarchy JSON files.
  if (opt.shouldExportModuleHierarchy())
    pm.addPass(sv::createHWExportModuleHierarchy());

  // Check inner symbols and inner refs.
  pm.addPass(hw::createVerifyInnerRefNamespace());

  return success();
}
} // namespace detail

LogicalResult
firtool::populateExportVerilog(mlir::PassManager &pm, const FirtoolOptions &opt,
                               std::unique_ptr<llvm::raw_ostream> os) {
  if (failed(::detail::populatePrepareForExportVerilog(pm, opt)))
    return failure();

  pm.addPass(createExportVerilogPass(std::move(os)));
  return success();
}

LogicalResult firtool::populateExportVerilog(mlir::PassManager &pm,
                                             const FirtoolOptions &opt,
                                             llvm::raw_ostream &os) {
  if (failed(::detail::populatePrepareForExportVerilog(pm, opt)))
    return failure();

  pm.addPass(createExportVerilogPass(os));
  return success();
}

LogicalResult firtool::populateExportSplitVerilog(mlir::PassManager &pm,
                                                  const FirtoolOptions &opt,
                                                  llvm::StringRef directory) {
  if (failed(::detail::populatePrepareForExportVerilog(pm, opt)))
    return failure();

  pm.addPass(createExportSplitVerilogPass(directory));
  return success();
}

//===----------------------------------------------------------------------===//
// Finalize IR
//===----------------------------------------------------------------------===//

LogicalResult firtool::populateFinalizeIR(mlir::PassManager &pm,
                                          const FirtoolOptions &opt) {
  pm.addPass(firrtl::createFinalizeIR());
  pm.addPass(om::createFreezePathsPass());
  om::ElaborateObjectOptions options;
  options.allPublicClasses = true;
  options.allowUnevaluated = true;
  pm.addPass(om::createElaborateObject(options));
  // TODO: Add SymbolDCE to elimiate unused private classes once after we
  // stopped using private classes.

  return success();
}

//===----------------------------------------------------------------------===//
// HW to BTOR2
//===----------------------------------------------------------------------===//

/// BTOR2 emission pipeline, triggered with `--btor2` flag.
LogicalResult firtool::populateHWToBTOR2(mlir::PassManager &pm,
                                         const FirtoolOptions &opt,
                                         llvm::raw_ostream &os) {
  auto &mpm = pm.nest<hw::HWModuleOp>();
  // Lower all supported `ltl` ops
  mpm.addPass(circt::createLowerLTLToCorePass());
  // LTLToCore can generate shiftreg which should be lowered before emission
  mpm.addPass(circt::seq::createLowerSeqShiftReg());
  // ShiftReg Lowering generates compreg.ce, which we don't support, so lower
  mpm.addPass(circt::seq::createLowerSeqCompRegCE());
  // Do final formal specific lowerings, e.g. inline wires eagerly
  mpm.addPass(circt::verif::createPrepareForFormalPass());
  pm.addPass(circt::hw::createFlattenModules());
  pm.addPass(circt::createConvertHWToBTOR2Pass(os));
  return success();
}

//===----------------------------------------------------------------------===//
// FIRTOOL CommandLine Options
//===----------------------------------------------------------------------===//

namespace {
/// This class contains command line options that can be used to initialize
/// various bits of a Firtool pipeline. This uses a class wrapper to avoid the
/// need for global command line options.
class FirtoolCmdOptions {
public:
  llvm::cl::opt<std::string> outputFilename{
      "o",
      llvm::cl::desc("Output filename, or directory for split output"),
      llvm::cl::value_desc("filename"),
      llvm::cl::init("-"),
  };

  llvm::cl::opt<bool> disableAnnotationsUnknown{
      "disable-annotation-unknown",
      llvm::cl::desc("Ignore unknown annotations when parsing"),
      llvm::cl::init(false)};

  llvm::cl::opt<bool> disableAnnotationsClassless{
      "disable-annotation-classless",
      llvm::cl::desc("Ignore annotations without a class when parsing"),
      llvm::cl::init(false)};

  llvm::cl::opt<bool> lowerAnnotationsNoRefTypePorts{
      "lower-annotations-no-ref-type-ports",
      llvm::cl::desc(
          "Create real ports instead of ref type ports when resolving "
          "wiring problems inside the LowerAnnotations pass"),
      llvm::cl::init(false), llvm::cl::Hidden};

  llvm::cl::opt<bool> probesToSignals{
      "probes-to-signals",
      llvm::cl::desc("Convert probes to non-probe signals"),
      llvm::cl::init(false), llvm::cl::Hidden};

  llvm::cl::opt<circt::firrtl::PreserveAggregate::PreserveMode>
      preserveAggregate{
          "preserve-aggregate",
          llvm::cl::desc("Specify input file format:"),
          llvm::cl::values(
              clEnumValN(circt::firrtl::PreserveAggregate::None, "none",
                         "Preserve no aggregate"),
              clEnumValN(circt::firrtl::PreserveAggregate::OneDimVec, "1d-vec",
                         "Preserve only 1d vectors of ground type"),
              clEnumValN(circt::firrtl::PreserveAggregate::Vec, "vec",
                         "Preserve only vectors"),
              clEnumValN(circt::firrtl::PreserveAggregate::All, "all",
                         "Preserve vectors and bundles")),
          llvm::cl::init(circt::firrtl::PreserveAggregate::None),
      };

  llvm::cl::opt<firrtl::PreserveValues::PreserveMode> preserveMode{
      "preserve-values",
      llvm::cl::desc("Specify the values which can be optimized away"),
      llvm::cl::values(
          clEnumValN(firrtl::PreserveValues::Strip, "strip",
                     "Strip all names. No name is preserved"),
          clEnumValN(firrtl::PreserveValues::None, "none",
                     "Names could be preserved by best-effort unlike `strip`"),
          clEnumValN(firrtl::PreserveValues::Named, "named",
                     "Preserve values with meaningful names"),
          clEnumValN(firrtl::PreserveValues::All, "all",
                     "Preserve all values")),
      llvm::cl::init(firrtl::PreserveValues::None)};

  llvm::cl::opt<bool> enableDebugInfo{
      "g", llvm::cl::desc("Enable the generation of debug information"),
      llvm::cl::init(false)};

  // Build mode options.
  llvm::cl::opt<firtool::FirtoolOptions::BuildMode> buildMode{
      "O", llvm::cl::desc("Controls how much optimization should be performed"),
      llvm::cl::values(clEnumValN(firtool::FirtoolOptions::BuildModeDebug,
                                  "debug",
                                  "Compile with only necessary optimizations"),
                       clEnumValN(firtool::FirtoolOptions::BuildModeRelease,
                                  "release", "Compile with optimizations")),
      llvm::cl::init(firtool::FirtoolOptions::BuildModeDefault)};

  llvm::cl::opt<bool> disableLayerSink{"disable-layer-sink",
                                       llvm::cl::desc("Disable layer sink"),
                                       llvm::cl::init(false)};

  llvm::cl::opt<bool> disableOptimization{
      "disable-opt",
      llvm::cl::desc("Disable optimizations"),
  };

  llvm::cl::opt<bool> vbToBV{
      "vb-to-bv",
      llvm::cl::desc("Transform vectors of bundles to bundles of vectors"),
      llvm::cl::init(false)};

  llvm::cl::opt<bool> noDedup{
      "no-dedup",
      llvm::cl::desc("Disable deduplication of structurally identical modules"),
      llvm::cl::init(false)};

  llvm::cl::opt<bool> dedupClasses{
      "dedup-classes",
      llvm::cl::desc("Deprecated; classes are never deduplicated"),
      llvm::cl::init(false), llvm::cl::callback([](const bool &value) {
        if (value)
          llvm::errs() << "warning: --dedup-classes is deprecated and ignored; "
                          "classes are never deduplicated\n";
      })};

  llvm::cl::opt<firrtl::CompanionMode> companionMode{
      "grand-central-companion-mode",
      llvm::cl::desc("Specifies the handling of Grand Central companions"),
      ::llvm::cl::values(
          clEnumValN(firrtl::CompanionMode::Bind, "bind",
                     "Lower companion instances to SystemVerilog binds"),
          clEnumValN(firrtl::CompanionMode::Instantiate, "instantiate",
                     "Instantiate companions in the design"),
          clEnumValN(firrtl::CompanionMode::Drop, "drop",
                     "Remove companions from the design")),
      llvm::cl::init(firrtl::CompanionMode::Bind),
      llvm::cl::Hidden,
  };

  llvm::cl::opt<bool> noViews{
      "no-views",
      llvm::cl::desc(
          "Disable lowering of FIRRTL view intrinsics (delete them instead)"),
      llvm::cl::init(false),
  };

  llvm::cl::opt<bool> disableAggressiveMergeConnections{
      "disable-aggressive-merge-connections",
      llvm::cl::desc(
          "Disable aggressive merge connections (i.e. merge all field-level "
          "connections into bulk connections)"),
      llvm::cl::init(false)};

  llvm::cl::opt<bool> lowerMemories{
      "lower-memories",
      llvm::cl::desc("Lower memories to have memories with masks as an "
                     "array with one memory per ground type"),
      llvm::cl::init(false)};

  llvm::cl::opt<std::string> blackBoxRootPath{
      "blackbox-path",
      llvm::cl::desc(
          "Optional path to use as the root of black box annotations"),
      llvm::cl::value_desc("path"),
      llvm::cl::init(""),
  };

  llvm::cl::opt<bool> replSeqMem{
      "repl-seq-mem",
      llvm::cl::desc("Replace the seq mem for macro replacement and emit "
                     "relevant metadata"),
      llvm::cl::init(false)};

  llvm::cl::opt<std::string> replSeqMemFile{
      "repl-seq-mem-file", llvm::cl::desc("File name for seq mem metadata"),
      llvm::cl::init("")};

  llvm::cl::opt<bool> ignoreReadEnableMem{
      "ignore-read-enable-mem",
      llvm::cl::desc("Ignore the read enable signal, instead of "
                     "assigning X on read disable"),
      llvm::cl::init(false)};

  firtool::FirtoolOptions::RandomKind disableRandomValue =
      firtool::FirtoolOptions::RandomKind::None;

  // Make these options (and their grouping category) inaccessible as their
  // values are not intended to be used directly.  These change a lattice of
  // randomization disable settings and directly accessing the command line
  // option the user provided is not useful.
private:
  llvm::cl::OptionCategory randomizationCategory{
      "Disable random initialization code (may break semantics!)"};

  llvm::cl::opt<bool> disableMemRandom{
      "disable-mem-randomization",
      llvm::cl::desc("Disable emission of memory randomization code"),
      llvm::cl::cat(randomizationCategory), llvm::cl::ValueDisallowed,
      llvm::cl::callback([&](const bool &) {
        disableRandomValue = firtool::FirtoolOptions::mergeRandomKind(
            disableRandomValue, firtool::FirtoolOptions::RandomKind::Mem);
      })};

  llvm::cl::opt<bool> disableRegRandom{
      "disable-reg-randomization",
      llvm::cl::desc("Disable emission of register randomization code"),
      llvm::cl::cat(randomizationCategory), llvm::cl::ValueDisallowed,
      llvm::cl::callback([&](const bool &) {
        disableRandomValue = firtool::FirtoolOptions::mergeRandomKind(
            disableRandomValue, firtool::FirtoolOptions::RandomKind::Reg);
      })};

  llvm::cl::opt<bool> disableAllRandom{
      "disable-all-randomization",
      llvm::cl::desc("Disable emission of all randomization code"),
      llvm::cl::cat(randomizationCategory), llvm::cl::ValueDisallowed,
      llvm::cl::callback([&](const bool &) {
        disableRandomValue = firtool::FirtoolOptions::RandomKind::All;
      })};

public:
  llvm::cl::opt<std::string> outputAnnotationFilename{
      "output-annotation-file",
      llvm::cl::desc("Optional output annotation file"),
      llvm::cl::CommaSeparated, llvm::cl::value_desc("filename")};

  llvm::cl::opt<bool> enableAnnotationWarning{
      "warn-on-unprocessed-annotations",
      llvm::cl::desc(
          "Warn about annotations that were not removed by lower-to-hw"),
      llvm::cl::init(false)};

  llvm::cl::opt<bool> warnOnTruncation{
      "warn-on-implicit-truncation",
      llvm::cl::desc("Warn when connects require implicit truncation"),
      llvm::cl::init(false)};

  llvm::cl::opt<bool> lowerToCore{
      "lower-to-core",
      llvm::cl::desc("Prefer core dialects over direct SV lowering for FIRRTL "
                     "verification and printf operations"),
      llvm::cl::init(false)};

  llvm::cl::opt<bool> addMuxPragmas{
      "add-mux-pragmas",
      llvm::cl::desc("Annotate mux pragmas for memory array access"),
      llvm::cl::init(false)};

  llvm::cl::opt<firrtl::VerificationFlavor> verificationFlavor{
      "verification-flavor",
      llvm::cl::desc("Specify a verification flavor used in LowerFIRRTLToHW"),
      llvm::cl::values(
          clEnumValN(firrtl::VerificationFlavor::None, "none",
                     "Use the flavor specified by the op"),
          clEnumValN(firrtl::VerificationFlavor::IfElseFatal, "if-else-fatal",
                     "Use Use `if(cond) else $fatal(..)` format"),
          clEnumValN(firrtl::VerificationFlavor::Immediate, "immediate",
                     "Use immediate verif statements"),
          clEnumValN(firrtl::VerificationFlavor::SVA, "sva", "Use SVA")),
      llvm::cl::init(firrtl::VerificationFlavor::None)};

  llvm::cl::opt<bool> emitSeparateAlwaysBlocks{
      "emit-separate-always-blocks",
      llvm::cl::desc(
          "Prevent always blocks from being merged and emit constructs into "
          "separate always blocks whenever possible"),
      llvm::cl::init(false)};

  llvm::cl::opt<bool> addVivadoRAMAddressConflictSynthesisBugWorkaround{
      "add-vivado-ram-address-conflict-synthesis-bug-workaround",
      llvm::cl::desc(
          "Add a vivado specific SV attribute (* ram_style = "
          "\"distributed\" *) to unpacked array registers as a workaronud "
          "for a vivado synthesis bug that incorrectly modifies "
          "address conflict behavivor of combinational memories"),
      llvm::cl::init(false)};

  //===----------------------------------------------------------------------===
  // External Clock Gate Options
  //===----------------------------------------------------------------------===

  llvm::cl::opt<std::string> ckgModuleName{
      "ckg-name", llvm::cl::desc("Clock gate module name"),
      llvm::cl::init("EICG_wrapper")};

  llvm::cl::opt<std::string> ckgInputName{
      "ckg-input", llvm::cl::desc("Clock gate input port name"),
      llvm::cl::init("in")};

  llvm::cl::opt<std::string> ckgOutputName{
      "ckg-output", llvm::cl::desc("Clock gate output port name"),
      llvm::cl::init("out")};

  llvm::cl::opt<std::string> ckgEnableName{
      "ckg-enable", llvm::cl::desc("Clock gate enable port name"),
      llvm::cl::init("en")};

  llvm::cl::opt<std::string> ckgTestEnableName{
      "ckg-test-enable",
      llvm::cl::desc("Clock gate test enable port name (optional)"),
      llvm::cl::init("test_en")};

  llvm::cl::opt<bool> exportModuleHierarchy{
      "export-module-hierarchy",
      llvm::cl::desc("Export module and instance hierarchy as JSON"),
      llvm::cl::init(false)};

  llvm::cl::opt<bool> stripFirDebugInfo{
      "strip-fir-debug-info",
      llvm::cl::desc(
          "Disable source fir locator information in output Verilog"),
      llvm::cl::init(true)};

  llvm::cl::opt<bool> stripDebugInfo{
      "strip-debug-info",
      llvm::cl::desc("Disable source locator information in output Verilog"),
      llvm::cl::init(false)};

  llvm::cl::opt<bool> fixupEICGWrapper{
      "fixup-eicg-wrapper",
      llvm::cl::desc("Lower `EICG_wrapper` modules into clock gate intrinsics"),
      llvm::cl::init(false)};

  llvm::cl::opt<bool> selectDefaultInstanceChoice{
      "select-default-for-unspecified-instance-choice",
      llvm::cl::desc(
          "Specialize instance choice to default, if no option selected"),
      llvm::cl::init(false)};

  llvm::cl::opt<verif::SymbolicValueLowering> symbolicValueLowering{
      "symbolic-values",
      llvm::cl::desc("Control how symbolic values are lowered"),
      llvm::cl::init(verif::SymbolicValueLowering::ExtModule),
      verif::symbolicValueLoweringCLValues()};

  llvm::cl::opt<bool> disableWireElimination{
      "disable-wire-elimination", llvm::cl::desc("Disable wire elimination"),
      llvm::cl::init(false)};

  llvm::cl::opt<bool> emitAllBindFiles{
      "emit-all-bind-files",
      llvm::cl::desc("Emit bindfiles for private modules"),
      llvm::cl::init(false)};

  llvm::cl::opt<bool> inlineInputOnlyModules{
      "inline-input-only-modules", llvm::cl::desc("Inline input-only modules"),
      llvm::cl::init(false)};

  llvm::cl::opt<bool> linkTimeOptimize{
      "link-time-optimize",
      llvm::cl::desc("When linking several inputs, make the public modules of "
                     "all but the first private and optimize across inputs"),
      llvm::cl::init(false)};

  llvm::cl::opt<firtool::FirtoolOptions::DomainMode> domainMode{
      "domain-mode", llvm::cl::desc("Enable domain inference and checking"),
      llvm::cl::init(firtool::FirtoolOptions::DomainMode::Disable),
      llvm::cl::values(
          clEnumValN(firtool::FirtoolOptions::DomainMode::Check, "check",
                     "Check domains without inference"),
          clEnumValN(firtool::FirtoolOptions::DomainMode::Disable, "disable",
                     "Disable domain checking"),
          clEnumValN(firtool::FirtoolOptions::DomainMode::Infer, "infer",
                     "Check domains with inference for private modules"),
          clEnumValN(firtool::FirtoolOptions::DomainMode::InferAll, "infer-all",
                     "Check domains with inference for both public and private "
                     "modules"))};

  llvm::cl::opt<bool> stripDomain{
      "strip-domain",
      llvm::cl::desc(
          "Erase all domain information after inference and checking"),
      llvm::cl::init(true)};

  llvm::cl::list<std::string> skippedDomains{
      "skip-domain",
      llvm::cl::desc("Names of domains (e.g. \"ClockDomain\") to exclude from "
                     "domain checking. Skipped domains will be erased from the "
                     "circuit after inference")};

  //===----------------------------------------------------------------------===
  // Lint options
  //===----------------------------------------------------------------------===

  llvm::cl::opt<bool> lintStaticAsserts{
      "lint-static-asserts", llvm::cl::desc("Lint static assertions"),
      llvm::cl::init(true)};
  // TODO: Change this default to 'true' once this has been better tested and
  // `-sv-extract-test-code` has been removed.
  llvm::cl::opt<bool> lintXmrsInDesign{
      "lint-xmrs-in-design", llvm::cl::desc("Lint XMRs in the design"),
      llvm::cl::init(false)};
};
} // namespace

static llvm::ManagedStatic<FirtoolCmdOptions> clOptions;

/// Register a set of useful command-line options that can be used to configure
/// various flags within the MLIRContext. These flags are used when constructing
/// an MLIR context for initialization.
void circt::firtool::registerFirtoolCLOptions() {
  // Make sure that the options struct has been initialized.
  *clOptions;
}

// Initialize the firtool options with defaults supplied by the cl::opts above.
circt::firtool::FirtoolOptions::FirtoolOptions()
    : outputFilename("-"), disableAnnotationsUnknown(false),
      disableAnnotationsClassless(false), lowerAnnotationsNoRefTypePorts(false),
      probesToSignals(false),
      preserveAggregate(firrtl::PreserveAggregate::None),
      preserveMode(firrtl::PreserveValues::None), enableDebugInfo(false),
      buildMode(BuildModeRelease), disableLayerSink(false),
      disableOptimization(false), vbToBV(false), noDedup(false),
      companionMode(firrtl::CompanionMode::Bind), noViews(false),
      disableAggressiveMergeConnections(false), lowerMemories(false),
      blackBoxRootPath(""), replSeqMem(false), replSeqMemFile(""),
      ignoreReadEnableMem(false), disableRandom(RandomKind::None),
      outputAnnotationFilename(""), enableAnnotationWarning(false),
      warnOnTruncation(false), lowerToCore(false), addMuxPragmas(false),
      verificationFlavor(firrtl::VerificationFlavor::None),
      emitSeparateAlwaysBlocks(false),
      addVivadoRAMAddressConflictSynthesisBugWorkaround(false),
      ckgModuleName("EICG_wrapper"), ckgInputName("in"), ckgOutputName("out"),
      ckgEnableName("en"), ckgTestEnableName("test_en"), ckgInstName("ckg"),
      exportModuleHierarchy(false), stripFirDebugInfo(true),
      stripDebugInfo(false), fixupEICGWrapper(false),
      disableCSEinClasses(false), selectDefaultInstanceChoice(false),
      symbolicValueLowering(verif::SymbolicValueLowering::ExtModule),
      disableWireElimination(false), lintStaticAsserts(true),
      lintXmrsInDesign(true), emitAllBindFiles(false),
      inlineInputOnlyModules(false), domainMode(DomainMode::Disable),
      stripDomain(true), linkLowFIRRTL(false), linkTimeOptimize(false) {
  if (!clOptions.isConstructed())
    return;
  outputFilename = clOptions->outputFilename;
  disableAnnotationsUnknown = clOptions->disableAnnotationsUnknown;
  disableAnnotationsClassless = clOptions->disableAnnotationsClassless;
  lowerAnnotationsNoRefTypePorts = clOptions->lowerAnnotationsNoRefTypePorts;
  probesToSignals = clOptions->probesToSignals;
  preserveAggregate = clOptions->preserveAggregate;
  preserveMode = clOptions->preserveMode;
  enableDebugInfo = clOptions->enableDebugInfo;
  buildMode = clOptions->buildMode;
  disableLayerSink = clOptions->disableLayerSink;
  disableOptimization = clOptions->disableOptimization;
  vbToBV = clOptions->vbToBV;
  noDedup = clOptions->noDedup;
  companionMode = clOptions->companionMode;
  noViews = clOptions->noViews;
  disableAggressiveMergeConnections =
      clOptions->disableAggressiveMergeConnections;
  lowerMemories = clOptions->lowerMemories;
  blackBoxRootPath = clOptions->blackBoxRootPath;
  replSeqMem = clOptions->replSeqMem;
  replSeqMemFile = clOptions->replSeqMemFile;
  ignoreReadEnableMem = clOptions->ignoreReadEnableMem;
  disableRandom = clOptions->disableRandomValue;
  outputAnnotationFilename = clOptions->outputAnnotationFilename;
  enableAnnotationWarning = clOptions->enableAnnotationWarning;
  warnOnTruncation = clOptions->warnOnTruncation;
  lowerToCore = clOptions->lowerToCore;
  addMuxPragmas = clOptions->addMuxPragmas;
  verificationFlavor = clOptions->verificationFlavor;
  emitSeparateAlwaysBlocks = clOptions->emitSeparateAlwaysBlocks;
  addVivadoRAMAddressConflictSynthesisBugWorkaround =
      clOptions->addVivadoRAMAddressConflictSynthesisBugWorkaround;
  ckgModuleName = clOptions->ckgModuleName;
  ckgInputName = clOptions->ckgInputName;
  ckgOutputName = clOptions->ckgOutputName;
  ckgEnableName = clOptions->ckgEnableName;
  ckgTestEnableName = clOptions->ckgTestEnableName;
  exportModuleHierarchy = clOptions->exportModuleHierarchy;
  stripFirDebugInfo = clOptions->stripFirDebugInfo;
  stripDebugInfo = clOptions->stripDebugInfo;
  fixupEICGWrapper = clOptions->fixupEICGWrapper;
  selectDefaultInstanceChoice = clOptions->selectDefaultInstanceChoice;
  symbolicValueLowering = clOptions->symbolicValueLowering;
  disableWireElimination = clOptions->disableWireElimination;
  lintStaticAsserts = clOptions->lintStaticAsserts;
  lintXmrsInDesign = clOptions->lintXmrsInDesign;
  emitAllBindFiles = clOptions->emitAllBindFiles;
  inlineInputOnlyModules = clOptions->inlineInputOnlyModules;
  linkTimeOptimize = clOptions->linkTimeOptimize;
  domainMode = clOptions->domainMode;
  stripDomain = clOptions->stripDomain;
  skippedDomains.assign(clOptions->skippedDomains.begin(),
                        clOptions->skippedDomains.end());
}
