//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_ARC_ARCPASSES_TD
#define CIRCT_DIALECT_ARC_ARCPASSES_TD

include "mlir/IR/EnumAttr.td"
include "mlir/Pass/PassBase.td"

def AddTaps : Pass<"arc-add-taps", "mlir::ModuleOp"> {
  let summary = "Add taps to ports and wires such that they remain observable";
  let dependentDialects = ["arc::ArcDialect", "seq::SeqDialect"];
  let options = [
    Option<"tapPorts", "ports", "bool", "true", "Make module ports observable">,
    Option<"tapWires", "wires", "bool", "true", "Make wires observable">,
    Option<"tapNamedValues", "named-values", "bool", "false",
           "Make values with `sv.namehint` observable">
  ];
}

def AllocateState : Pass<"arc-allocate-state", "arc::ModelOp"> {
  let summary = "Allocate and layout the global simulation state";
  let dependentDialects = ["arc::ArcDialect"];
  let options = [Option<"insertTraceTaps", "trace-taps", "bool", "false",
                        "Insert TraceTap attributes for signal tracing">,
  ];
}

def ArcCanonicalizer : Pass<"arc-canonicalizer", "mlir::ModuleOp"> {
  let summary = "Simulation centric canonicalizations";
  let dependentDialects = ["hw::HWDialect",
                           "comb::CombDialect",
                           "arc::ArcDialect"];
  let statistics = [
    Statistic<"numArcArgsRemoved", "num-arc-args-removed",
      "Number of arguments removed from DefineOps">,
  ];
}

def Dedup : Pass<"arc-dedup", "mlir::ModuleOp"> {
  let summary = "Deduplicate identical arc definitions";
  let description = [{
    This pass deduplicates identical arc definitions. If two arcs differ only by
    constants, the constants are outlined such that the arc can be deduplicated.
  }];
  let dependentDialects = ["arc::ArcDialect"];
  let statistics = [
    Statistic<"dedupPassNumArcsDeduped", "dedupPassNumArcsDeduped",
      "Number of arcs deduped">,
    Statistic<"dedupPassTotalOps", "dedupPassTotalOps",
      "Total number of ops deduped">,
  ];
}

def PrintCostModel : Pass<"arc-print-cost-model", "mlir::ModuleOp"> {
  let summary = "A dummy pass to test analysis passes";
  let dependentDialects = ["arc::ArcDialect"];
  let statistics = [
    Statistic<"moduleCost", "Operation(s)",
      "Number of operations in the module">,
    Statistic<"packingCost", "Pack operations(s)",
      "Number of scalar to vector packking in the module">,
    Statistic<"shufflingCost", "Shuffle operation(s)",
      "Number of shuffles done to set up the VectorizeOps">,
    Statistic<"vectoroizeOpsBodyCost", "VectorizeOps Body Cost",
      "Number of operations inside the body of the VectorizeOps">,
    Statistic<"allVectorizeOpsCost", "All VectorizeOps Cost",
      "Total Cost of all VectorizeOps in the module">
  ];
}

def FindInitialVectors : Pass<"arc-find-initial-vectors", "mlir::ModuleOp"> {
  let summary = "Find initial groups of vectorizable ops";
  let dependentDialects = ["arc::ArcDialect"];
  let statistics = [
    Statistic<"numOfVectorizedOps", "vectorizedOps",
      "Total number of ops that were vectorized">,
    Statistic<"numOfSavedOps", "numOfSavedOps",
      "Total number of ops saved after FindInitialVectors pass">,
    Statistic<"biggestSeedVector", "biggestSeedVector",
      "Size of the biggest seed vector">,
    Statistic<"numOfVectorsCreated", "numOfVectorsCreated",
      "Total number of VectorizeOps the pass inserted">,
  ];
}

def InferContext : Pass<"arc-infer-context", "mlir::ModuleOp"> {
  let summary = "Resolve `arc.inferred_context` operations";
  let description = [{
    Replaces every `arc.inferred_context` with the concrete context of the
    model instance it belongs to, taken from the closest enclosing provider:
    The body of an `arc.model`, the body of an `arc.sim.instantiate` or a
    function that already carries an `!arc.context` argument. A private function
    that needs a context but does not provide one gains a `!arc.context`
    argument that is threaded in at each call site.
  }];
  let dependentDialects = ["arc::ArcDialect"];
}


def InferMemories : Pass<"arc-infer-memories", "mlir::ModuleOp"> {
  let summary = "Convert `FIRRTL_Memory` instances to dedicated memory ops";
  let dependentDialects = [
    "arc::ArcDialect", "comb::CombDialect", "seq::SeqDialect"
  ];
  let options = [
    Option<"tapPorts", "tap-ports", "bool", "true",
      "Make memory ports observable">,
    Option<"tapMemories", "tap-memories", "bool", "true",
      "Make memory contents observable">,
  ];
}

def InlineArcs : Pass<"arc-inline" , "mlir::ModuleOp"> {
  let summary = "Inline very small arcs";
  let statistics = [
    Statistic<"numInlinedArcs", "inlined-arcs", "Arcs inlined at a use site">,
    Statistic<"numRemovedArcs", "removed-arcs",
      "Arcs removed after full inlining">,
    Statistic<"numTrivialArcs", "trivial-arcs", "Arcs with very few ops">,
    Statistic<"numSingleUseArcs", "single-use-arcs", "Arcs with a single use">,
  ];
  let options = [
    Option<"intoArcsOnly", "into-arcs-only", "bool", "false",
           "Call operations to inline">,
    Option<"maxNonTrivialOpsInBody", "max-body-ops", "unsigned", "3",
           "Max number of non-trivial ops in the region to be inlined">,
  ];
}

def InferStateProperties : Pass<"arc-infer-state-properties",
                                "mlir::ModuleOp"> {
  let summary = "Add resets and enables explicitly to the state operations";
  let dependentDialects = ["circt::hw::HWDialect", "circt::comb::CombDialect"];
  let options = [
    Option<"detectEnables", "enables", "bool", "true", "Infer enable signals">,
    Option<"detectResets", "resets", "bool", "true", "Infer reset signals">,
  ];
  let statistics = [
    Statistic<"addedEnables", "added-enables",
      "Enables added explicitly to a StateOp">,
    Statistic<"addedResets", "added-resets",
      "Resets added explicitly to a StateOp">,
    Statistic<"missedEnables", "missed-enables",
      "Detected enables that could not be added explicitly to a StateOp">,
    Statistic<"missedResets", "missed-resets",
      "Detected resets that could not be added explicitly to a StateOp">,
  ];
}

def InsertRuntime : Pass<"arc-insert-runtime", "mlir::ModuleOp"> {
  let summary = "Insert structs and function calls for the ArcRuntime library";
  let dependentDialects = ["mlir::LLVM::LLVMDialect",  "mlir::scf::SCFDialect"];
  let options = [
    Option<"extraArgs", "extra-args", "std::string", "",
     "Extra arguments passed to the runtime when creating simulation instances">,
    Option<"traceFileName", "trace-file", "std::string", "",
     "Output file name for signal trace">
  ];
}

def LatencyRetiming : Pass<"arc-latency-retiming", "mlir::ModuleOp"> {
  let summary = "Push latencies through the design";
  let dependentDialects = ["arc::ArcDialect"];

  let statistics = [
    Statistic<"numOpsRemoved", "num-ops-removed",
      "Number of zero-latency passthrough states removed">,
    Statistic<"latencyUnitsSaved", "latency-units-saved",
      "Number of latency units saved by merging them in a successor state">
  ];
}

def LowerArcsToFuncs : Pass<"arc-lower-arcs-to-funcs", "mlir::ModuleOp"> {
  let summary = "Lower arc definitions into functions";
  let dependentDialects = ["mlir::func::FuncDialect", "mlir::LLVM::LLVMDialect"];
}

def ExtractModelFunctions
    : Pass<"arc-extract-model-functions", "mlir::ModuleOp"> {
  let summary = "Extract the initial, eval, and final functions of models";
  let description = [{
    Move the bodies of the `arc.initial` and `arc.final` ops of each model into
    separate functions and register them as the model's initializer and
    finalizer. Pure operations outside of the regions are cloned into the
    functions; all other values used by the regions must be arguments of the
    model.

    Afterwards, move all remaining operations of the model body into a separate
    function and register it as the model's eval function. Only the operations
    describing the model's storage layout, such as `arc.alloc_state` and
    `arc.root_input`, remain in the model. These must not have any uses, which
    is the case after state allocation.

    All functions take the same arguments as the model.
  }];
  let dependentDialects = ["mlir::func::FuncDialect", "mlir::scf::SCFDialect"];
}

def LowerContextOpsPass : Pass<"arc-lower-context-ops"> {
  let summary = "Lower core dialect ops that operate on the model context";
  let description = [{
    Convert the ops of other dialects that require the model context, such as
    `llhd.current_time`, into their Arc counterparts. This pass produces
    `arc.inferred_context` ops that are expected to be resolved later by
    `arc-infer-context`.
  }];
  let dependentDialects = ["arc::ArcDialect", "llhd::LLHDDialect"];
}

def LowerProcessesPass : Pass<"arc-lower-processes", "mlir::ModuleOp"> {
  let summary = "Outline and instantiate LLHD processes as coroutines";
  let description = [{
    Convert each `llhd.process` op into an `arc.coroutine.define` outside of the
    module, plus an `arc.coroutine.instance` inside the module where the process
    used to be.
  }];
  let dependentDialects = [
    "arc::ArcDialect",
    "comb::CombDialect",
    "hw::HWDialect",
    "llhd::LLHDDialect",
  ];
}

def LowerCoroutinesPass : Pass<"arc-lower-coroutines", "mlir::ModuleOp"> {
  let summary = "Lower coroutines to state machine functions";
  let description = [{
    Convert each `arc.coroutine.define` into a regular function that takes an
    explicit state and program counter as its leading arguments, and that
    dispatches to its entry block or one of its resume blocks accordingly.
    Values that are live across suspension points are persisted in the
    explicit state, which is a union with one struct variant per resume block.
    Calls to coroutines become regular function calls, and all uses of the
    opaque `!arc.coroutine_state` and `!arc.coroutine_pc` types anywhere in
    the IR are replaced with the concrete union and integer types computed for
    each coroutine.
  }];
  let dependentDialects = [
    "comb::CombDialect",
    "hw::HWDialect",
    "mlir::cf::ControlFlowDialect",
    "mlir::func::FuncDialect",
    "mlir::ub::UBDialect",
  ];
}

def LowerArrays : Pass<"arc-lower-arrays", "mlir::ModuleOp"> {
  let summary = "Lower arrays to use bufferized arrayrefs";
  let dependentDialects = ["arc::ArcDialect"];
}

def GenerateDriver : Pass<"arc-generate-driver", "mlir::ModuleOp"> {
  let summary = "Generate a simulation driver function for each model";
  let description = [{
    Emit a `func.func @<model>_main` for every `arc.model` that instantiates the
    model and drives it forward in time until no more events are scheduled: it
    repeatedly advances simulation time to the next scheduled wakeup and
    evaluates the model until no further wakeup is pending. This lets a model be
    run directly through the arcilator JIT without a hand-written driver loop.
  }];
  let dependentDialects = [
    "arc::ArcDialect",
    "mlir::arith::ArithDialect",
    "mlir::func::FuncDialect",
    "mlir::scf::SCFDialect",
  ];
}

def LowerLUT : Pass<"arc-lower-lut", "arc::DefineOp"> {
  let summary = "Lowers arc.lut into a comb and hw only representation.";
  let dependentDialects = ["hw::HWDialect", "comb::CombDialect"];
}

def LowerStatePass : Pass<"arc-lower-state", "mlir::ModuleOp"> {
  let summary = "Split state into read and write ops grouped by clock tree";
  let dependentDialects = [
    "arc::ArcDialect",
    "comb::CombDialect",
    "mlir::arith::ArithDialect",
    "mlir::LLVM::LLVMDialect",
    "mlir::func::FuncDialect",
    "mlir::scf::SCFDialect",
    "seq::SeqDialect",
  ];
}

def LowerVectorizationsMode : I32EnumAttr<
  "LowerVectorizationsModeEnum", "Lowering Mode", [
    I32EnumAttrCase<"Boundary", 0, "boundary">,
    I32EnumAttrCase<"Body", 1, "body">,
    I32EnumAttrCase<"InlineBody", 2, "inline-body">,
    I32EnumAttrCase<"Full", 3>,
  ]> {
  let cppNamespace = "circt::arc";
}

def LowerVectorizations : Pass<"arc-lower-vectorizations", "mlir::ModuleOp"> {
  let summary = "lower `arc.vectorize` operations";
  let description = [{
    This pass lowers `arc.vectorize` operations. By default, the operation will
    be fully lowered (i.e., the op disappears in the IR). Alternatively, it can
    be partially lowered.

    The "mode" pass option allows to only lower the boundary, only the body, or
    only inline the body given that both the boundary and the body are already
    lowered.

    The pass supports vectorization within scalar registers and SIMD
    vectorization and prioritizes vectorization by packing the vector elements
    into a scalar value if it can fit into 64 bits.

    Example:
    ```mlir
    hw.module @example(%in0: i8, %in1: i8, %in2: i8) -> (out0: i8, out1: i8) {
      %0:2 = arc.vectorize (%in0, %in1), (%in2, %in2) :
        (i8, i8, i8, i8) -> (i8, i8) {
      ^bb0(%arg0: i8, %arg1: i8):
        %1 = comb.and %arg0, %arg1 : i8
        arc.vectorize.return %1 : i8
      }
      hw.output %0#0, %0#1 : i8, i8
    }
    ```
    This piece of IR is lowered to the following fully vectorized IR:
    ```mlir
    hw.module @example(%in0: i8, %in1: i8, %in2: i8) -> (out0: i8, out1: i8) {
      %0 = comb.concat %in0, %in1 : i8, i8
      %1 = comb.concat %in2, %in2 : i8, i8
      %2 = comb.and %0, %1 : i16
      %3 = comb.extract %2 from 0 : (i16) -> i8
      %4 = comb.extract %2 from 8 : (i16) -> i8
      hw.output %3, %4 : i8, i8
    }
    ```
  }];

  let options = [
    Option<"mode", "mode", "circt::arc::LowerVectorizationsModeEnum",
           /*default=*/"circt::arc::LowerVectorizationsModeEnum::Full",
           "Select what should be lowered.",
           [{::llvm::cl::values(
             clEnumValN(circt::arc::LowerVectorizationsModeEnum::Boundary,
             "boundary", "Lower boundary only."),
             clEnumValN(circt::arc::LowerVectorizationsModeEnum::Body,
             "body", "Lower body only."),
             clEnumValN(circt::arc::LowerVectorizationsModeEnum::InlineBody,
             "inline-body", "Inline already vectorized ops only."),
             clEnumValN(circt::arc::LowerVectorizationsModeEnum::Full,
             "full", "Perform the complete lowering.")
           )}]>,
  ];

  let dependentDialects = [
    "arc::ArcDialect", "circt::comb::CombDialect", "mlir::arith::ArithDialect",
    "mlir::vector::VectorDialect",
  ];
}

def LowerVerifSimulationsPass : Pass<"arc-lower-verif-simulations",
                                     "mlir::ModuleOp"> {
  let summary = "Lower verif.simulation ops to main functions";
  let dependentDialects = [
    "arc::ArcDialect",
    "hw::HWDialect",
    "mlir::arith::ArithDialect",
    "mlir::cf::ControlFlowDialect",
    "mlir::func::FuncDialect",
    "mlir::scf::SCFDialect",
    "seq::SeqDialect",
  ];
}

def MakeTables : Pass<"arc-make-tables", "mlir::ModuleOp"> {
  let summary = "Transform appropriate arc logic into lookup tables";
  let dependentDialects = ["arc::ArcDialect"];
}

def MergeIfsPass : Pass<"arc-merge-ifs"> {
  let summary = "Merge control flow structures";
  let description = [{
    This pass optimizes control flow in a few ways. It moves operations closer
    to their earliest user, if possible sinking them into blocks if all uses are
    nested in the same block. It merges adjacent `scf.if` operations with the
    same condition. And it moves operations in between two `scf.if` operations
    ahead of the first if op to allow them to be merged. The pass runs on any
    SSACFG regions nested under the operation it is applied to.

    Note that this pass assumes that `!arc.state` and `!arc.memory` values can
    never alias. That is, different values are assumed to never point to the
    same storage location in simulation memory.
  }];
  let statistics = [
    Statistic<"numOpsSunk", "sunk", "Ops sunk into blocks">,
    Statistic<"numOpsMovedToUser", "moved-to-user", "Ops moved to first user">,
    Statistic<"numIfsMerged", "ifs-merged", "Adjacent scf.if ops merged">,
    Statistic<"numOpsMovedFromBetweenIfs", "moved-from-between-ifs",
      "Ops moved from between ifs to enable merging">,
    Statistic<"numIterations", "iterations",
      "Number of iterations until no more ops were sunk/merged">,
  ];
}

def MergeTaps : Pass<"arc-merge-taps", "hw::HWModuleOp"> {
  let summary = "Merge TapOps observing the same value in the same Block.";
  let dependentDialects = ["arc::ArcDialect"];
}

def MuxToControlFlow : Pass<"arc-mux-to-control-flow", "mlir::ModuleOp"> {
  let summary = "Convert muxes with large independent fan-ins to if-statements";
  let dependentDialects = ["mlir::scf::SCFDialect"];
}

def SimplifyVariadicOps : Pass<"arc-simplify-variadic-ops", "mlir::ModuleOp"> {
  let summary = "Convert variadic ops into distributed binary ops";
  let statistics = [
    Statistic<"numOpsSkippedMultipleBlocks", "skipped-multiple-blocks",
      "Ops skipped due to operands in different blocks">,
    Statistic<"numOpsSimplified", "simplified",
      "Ops simplified into binary ops">,
    Statistic<"numOpsCreated", "created",
      "Ops created as part of simplification">,
    Statistic<"numOpsReordered", "reordered",
      "Ops where simplification reordered operands">,
  ];
}

def SplitFuncs : Pass<"arc-split-funcs", "mlir::ModuleOp"> {
  let summary = "Split large funcs into multiple smaller funcs";
  let dependentDialects = ["mlir::func::FuncDialect"];
  let options = [
    Option<"splitBound", "split-bound", "unsigned", "20000",
      "Size threshold (in ops) above which to split funcs">
  ];
  let statistics = [
    Statistic<"numFuncsCreated", "funcs-created",
      "Number of new functions created">,
  ];
}

def SplitLoops : Pass<"arc-split-loops", "mlir::ModuleOp"> {
  let summary = "Split arcs to break zero latency loops";
  let dependentDialects = ["arc::ArcDialect"];
  let statistics = [
    Statistic<"numArcsCreated", "created", "Arcs created during the splitting">,
    Statistic<"numArcsRemoved", "removed", "Arcs removed during the splitting">,
  ];
}

def StripSV : Pass<"arc-strip-sv", "mlir::ModuleOp"> {
  let summary = "Remove SV wire, reg, and assigns";
  let dependentDialects = ["arc::ArcDialect", "comb::CombDialect",
                           "hw::HWDialect", "seq::SeqDialect"];
  let options = [
    Option<"asyncResetsAsSync", "async-resets-as-sync", "bool", "false",
      "Treat asynchronous resets as synchronous.">
  ];
}

def RemoveI0Types : Pass<"arc-remove-i0-types", "mlir::ModuleOp"> {
  let summary = "Remove i0 types completely";
  let description = [{
    i0 types are tautologous and usually exist due to array<1xT> types. i0 is
    not valid in LLVM-IR, so we transform array<1xT> -> T and ban i0 types.
  }];
  let dependentDialects = ["arc::ArcDialect", "hw::HWDialect"];
}

def ResolveXMRRef : Pass<"arc-resolve-xmr", "mlir::ModuleOp"> {
  let summary = "Resolve sv.xmr.ref into direct signal references";
  let description = [{
    This pass traverses hw.hierpath metadata to replace sv.xmr.ref operations
    with direct SSA value references, preserving observability before flattening.
  }];

  let options = [
    Option<"lowerBlackBoxInternalToZero", "lower-blackbox-internal-to-zero",
           "bool", "false",
           "Lower unresolved references to internal blackbox symbols to constant zero.">
  ];

  let dependentDialects = [
    "circt::sv::SVDialect",
    "circt::hw::HWDialect"
  ];
}

def OutlineArcsPass : Pass<"arc-outline", "mlir::ModuleOp"> {
  let summary = "Outline side-effect-free ops into arcs";
  let description = [{
    Outline all side-effect-free operations in `hw.module`s into separate
    `arc.define`s and replace the original operations with `arc.call`s to the
    outlined arcs.

    The pass colors operations according to which operands on side-effecting
    operations they contribute to, and uses this color to group the operations
    into the largest arcs possible while not introducing additional cycles.
  }];
  let dependentDialects = ["circt::arc::ArcDialect", "circt::hw::HWDialect"];
  let statistics = [
    Statistic<"numUpdates", "color-updates", "Total op color updates">,
    Statistic<"numFixups", "color-fixups", "Lattice-based op color fixups">,
    Statistic<
      "numVacuousUpdates", "vacuous-updates",
      "Updates that did not change an op's color"
    >,
    Statistic<"numArcs", "arcs-created", "Number of arcs created">,
    Statistic<
      "numForwardRefs", "forward-refs",
      "Cyclical forward references within arcs"
    >,
    Statistic<
      "numClonedConstants", "consts-cloned",
      "Constants cloned into arcs"
    >,
  ];
}

#endif // CIRCT_DIALECT_ARC_ARCPASSES_TD
