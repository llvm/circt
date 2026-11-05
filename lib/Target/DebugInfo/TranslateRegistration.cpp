//===- TranslateRegistration.cpp - Register translation -------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Comb/CombDialect.h"
#include "circt/Dialect/Debug/DebugDialect.h"
#include "circt/Dialect/Emit/EmitDialect.h"
#include "circt/Dialect/HW/HWDialect.h"
#include "circt/Dialect/OM/OMDialect.h"
#include "circt/Dialect/SV/SVDialect.h"
#include "circt/Dialect/Seq/SeqDialect.h"
#include "circt/Target/DebugInfo.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Tools/mlir-translate/Translation.h"

using namespace mlir;

namespace circt {
namespace debug {

static void registerDialects(DialectRegistry &registry) {
  registry.insert<comb::CombDialect>();
  registry.insert<debug::DebugDialect>();
  registry.insert<emit::EmitDialect>();
  registry.insert<hw::HWDialect>();
  registry.insert<seq::SeqDialect>();
  registry.insert<sv::SVDialect>();
  registry.insert<om::OMDialect>();
}

void registerDumpTranslation() {
  TranslateFromMLIRRegistration reg(
      "dump-di", "dump debug information in human-readable form",
      [](ModuleOp op, raw_ostream &output) {
        return dumpDebugInfo(op, output);
      },
      registerDialects);
}

void registerHGLDDTranslation() {
  static llvm::cl::opt<std::string> directory(
      "hgldd-output-dir", llvm::cl::desc("Output directory for HGLDD files"),
      llvm::cl::init(""));
  static llvm::cl::opt<std::string> sourcePrefix(
      "hgldd-source-prefix", llvm::cl::desc("Prefix for source file locations"),
      llvm::cl::init(""));
  static llvm::cl::opt<std::string> outputPrefix(
      "hgldd-output-prefix", llvm::cl::desc("Prefix for output file locations"),
      llvm::cl::init(""));
  static llvm::cl::opt<bool> onlyExistingFileLocs(
      "hgldd-only-existing-file-locs",
      llvm::cl::desc("Only consider locations in files that exist on disk"),
      llvm::cl::init(false));

  auto getOptions = [] {
    EmitHGLDDOptions opts;
    opts.sourceFilePrefix = sourcePrefix;
    opts.outputFilePrefix = outputPrefix;
    opts.outputDirectory = directory;
    opts.onlyExistingFileLocs = onlyExistingFileLocs;
    return opts;
  };

  static TranslateFromMLIRRegistration reg1(
      "emit-hgldd", "emit HGLDD debug information",
      [=](ModuleOp op, raw_ostream &output) {
        return emitHGLDD(op, output, getOptions());
      },
      registerDialects);

  static TranslateFromMLIRRegistration reg2(
      "emit-split-hgldd", "emit HGLDD debug information as separate files",
      [=](ModuleOp op, raw_ostream &output) {
        return emitSplitHGLDD(op, getOptions());
      },
      registerDialects);
}

static void registerUHDITranslation() {
  static llvm::cl::opt<unsigned> indent(
      "uhdi-indent", llvm::cl::desc("JSON indent of UHDI; 0 writes one line"),
      llvm::cl::init(2));

  static TranslateFromMLIRRegistration reg(
      "emit-uhdi", "emit UHDI debug information",
      [](ModuleOp op, raw_ostream &output) {
        return emitUHDI(op, output, indent);
      },
      registerDialects);
}

void registerTranslations() {
  registerDumpTranslation();
  registerHGLDDTranslation();
  registerUHDITranslation();
}

} // namespace debug
} // namespace circt
