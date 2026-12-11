//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains definitions for passes related to Synthesis.
//
//===----------------------------------------------------------------------===//


#ifndef CIRCT_DIALECT_SYNTH_TRANSFORMS_PASSES_TD
#define CIRCT_DIALECT_SYNTH_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

def TestPriorityCuts : Pass<"synth-test-priority-cuts", "hw::HWModuleOp"> {
  let summary = "Test priority cuts for synthesis";
  let options = [
    Option<"maxCutsPerRoot", "max-cuts-per-root", "int", "6",
           "Maximum number of non-trivial cuts to maintain per node">,
    Option<"maxCutInputSize", "max-cut-input-size", "int", "6",
           "Maximum number of cut inputs to consider">,
  ];
}

class CutRewriterPassBase<string name, string op> : Pass<name, op> {
  list<Option> baseOptions = [
    Option<"maxCutsPerRoot", "max-cuts-per-root", "int", "6",
           "Maximum number of non-trivial cuts to maintain per node">,
    Option<"strategy", "strategy", "synth::OptimizationStrategy",
           /*default=*/"synth::OptimizationStrategyTiming",
           "Optimization strategy (area vs. timing)",
           [{::llvm::cl::values(
             clEnumValN(synth::OptimizationStrategyArea, "area",
                        "Optimize for area"),
             clEnumValN(synth::OptimizationStrategyTiming, "timing",
                        "Optimize for timing")
           )}]>,
    Option<"test", "test", "bool", "false", "Attach timing to IR for testing">
  ];
  let statistics = [
    Statistic<"numCutsCreated", "cuts-created",
              "Number of cuts created during cut enumeration">,
    Statistic<"numCutSetsCreated", "cut-sets-created",
              "Number of cut sets created during cut enumeration">,
    Statistic<"numCutsRewritten", "cuts-rewritten",
              "Number of cuts rewritten">,
  ];
}

def TechMapper : CutRewriterPassBase<"synth-tech-mapper", "mlir::ModuleOp"> {
  let summary = "Technology mapping using cut rewriting";
  let description = [{
    This pass performs technology mapping by converting logic network
    (AIG etc) representations into technology-specific gate implementations.
    It uses cut-based rewriting with priority cuts and NPN canonical forms for
    efficient pattern matching.

    The pass serves dual purposes: providing practical technology mapping
    capabilities and acting as a test vehicle for the cut rewriting framework,
    since testing cut enumeration and pattern matching algorithms directly
    would otherwise be difficult without a concrete application.

    Supports both area and timing optimization strategies. When a library
    inverter is available, phase-aware recovery can share phase adapters
    across cells and try joint replacements in bounded fanout windows.
  }];
  let options = baseOptions # [
    Option<"phaseAwareRecovery", "phase-aware-recovery", "bool", "false",
           "Share phase adapters and try bounded joint cut replacements">,
    Option<"maxFanoutWindows", "max-fanout-windows", "unsigned", "16",
           "Maximum joint replacements to search per module in phase-aware recovery">
  ];
  let dependentDialects = ["hw::HWDialect"];
}

def GenericLutMapper : CutRewriterPassBase<"synth-generic-lut-mapper",
                                           "hw::HWModuleOp"> {
  let summary = "LUT mapping using generic K-input LUTs";
  let description = [{
    This pass performs technology mapping using generic K-input lookup tables
    (LUTs). It converts combinational logic networks into implementations
    using K-input LUTs (comb.truth_table) with unit area cost and delay.
  }];
  let options = baseOptions # [
    Option<"maxLutSize", "max-lut-size", "unsigned", /*default=*/"6",
           "Maximum number of inputs per LUT">
  ];
  let dependentDialects = ["comb::CombDialect"];
}

def LowerVariadic : Pass<"synth-lower-variadic"> {
  let summary = "Lower variadic operations to binary operations";
  let description = [{
    This pass lowers variadic operations to binary operations using a
    delay-aware algorithm. For commutative operations, it builds a balanced
    tree by combining values with the earliest arrival times first to minimize
    the critical path.
  }];
  let options = [
    ListOption<"opNames", "op-names", "std::string",
               "Specify operation names to lower (empty means all)">,
    Option<"timingAware", "timing-aware", "bool", "true",
           "Lower operators with timing information">,
    Option<"reuseSubsets", "reuse-subsets", "bool", /*default=*/"false",
           "Reuse existing logic subsets to minimize area">
  ];
  let dependentDialects = [
    "circt::comb::CombDialect", "circt::hw::HWDialect",
    "circt::synth::SynthDialect"
  ];
}

def LowerWordToBits : Pass<"synth-lower-word-to-bits"> {
  let summary = "Lower multi-bit AndInverter to single-bit ones";
  let dependentDialects = ["comb::CombDialect"];
  let statistics = [
    Statistic<"numLoweredBits", "num-lowered-bits",
              "Number of total bits lowered including constant">,
    Statistic<"numLoweredConstants", "num-lowered-constants",
              "Number of total constant bits lowered">,
    Statistic<"numLoweredOps", "num-lowered-ops",
              "Number of total operations lowered">,
  ];
}

def PrintLongestPathAnalysis
    : Pass<"synth-print-longest-path-analysis", "mlir::ModuleOp"> {
  let summary =
      "Print longest path analysis results with detailed timing statistics";
  let description = [{
    This pass performs longest path analysis on AIG circuits and outputs detailed
    timing information including:
    - Delay distribution statistics showing timing levels and path counts
    - Critical path details for the top N end points
    - Path history with intermediate debug points for detailed analysis

    The analysis considers each AIG and-inverter operation to have unit delay and
    computes maximum delays through combinational paths across module hierarchies.
  }];
  let options = [Option<
                     "outputFile", "output-file", "std::string", "\"-\"",
                     "Output file for analysis results (use '-' for stdout)">,
                 Option<"test", "test", "bool", "false",
                        "Emit longest paths as diagnostic remarks for testing">,
                 Option<"showTopKPercent", "show-top-k-percent", "int", "5",
                        "The size of the longest paths to show.">,
                 Option<"emitJSON", "emit-json", "bool", "false",
                        "Output analysis results in JSON format">,
                 Option<"topModuleName", "top-module-name", "std::string", "",
                        "Name of the top module to analyze (empty for automatic "
                        "inference from instance graph)">];
  let dependentDialects = ["circt::comb::CombDialect", "circt::hw::HWDialect",
                           "circt::synth::SynthDialect"];
}

def PrintResourceUsageAnalysis
    : Pass<"synth-print-resource-usage-analysis", "mlir::ModuleOp"> {
  let summary = "Print resource usage analysis results";
  let description = [{
    This pass performs resource usage analysis on circuits containing Synth,
    Comb, Seq, and HW dialect operations, and outputs resource utilization
    information.

    The analysis computes both local and total resource usage across module
    hierarchies. Local usage counts resources directly in a module, while total
    usage includes all resources from child module instances.

    JSON format (--emit-json):
      [
        {
          "moduleName": "<module_name>",
          "local": {
            "<operation_name>": <count>,
            ...
          },
          "total": {
            "<operation_name>": <count>,
            ...
          },
          "instances": [
            {
              "instanceName": "<instance_name>",
              "moduleName": "<child_module_name>",
              "usage": {
                "moduleName": "<child_module_name>",
                "local": { ... },
                "total": { ... },
                "instances": [ ... ]
              }
            },
            ...
          ]
        },
        ...
      ]

    The JSON schema is recursive: each module's "instances" array contains
    objects with a "usage" field that has the same structure as the top-level
    module object (moduleName, local, total, instances). This allows the full
    module hierarchy to be represented.

    - "local": Resources used directly in this module (not including children)
    - "total": Resources including all child instances (sum of local + children)
    - "instances": Array of child module instances with their full usage data

    When --top-module-name is empty, the pass analyzes all inferred top-level
    modules and outputs results for each in the top-level JSON array.
  }];
  let options = [Option<"outputFile", "output-file", "std::string", "\"-\"",
                        "Output file for analysis results (use '-' for stdout)">,
                 Option<"emitJSON", "emit-json", "bool", "false",
                        "Output analysis results in JSON format">,
                 Option<"topModuleName", "top-module-name", "std::string", "",
                        "Name of the top module to analyze">];
}

class ExternalSolverPass<string name> : Pass<name, "hw::HWModuleOp"> {
  list<Option> baseOptions = [Option<"continueOnFailure", "continue-on-failure",
                                     "bool", "false",
                                     "Don't fail even if the AIGER exporter, "
                                     "external solver, or AIGER importer fail">,
  ];

  let dependentDialects = ["circt::comb::CombDialect", "circt::hw::HWDialect",
                           "circt::seq::SeqDialect", "circt::verif::VerifDialect"];
}

def AIGERRunner : ExternalSolverPass<"synth-aiger-runner"> {
  let summary = "Run external solver on AIGER files";
  let description = [{
    This pass runs an external solver on AIGER files. It exports the current
    module to AIGER format, runs the external solver, and imports the result
    back into the module.
  }];
  let options =
      baseOptions#[Option<"aigerPath", "aiger-path", "std::string", "",
                          "Path to the AIGER file">,
                   Option<"solverPath", "solver-path", "std::string", "",
                          "Path to the external solver">,
                   ListOption<"solverArgs", "solver-args", "std::string", "">,
  ];
}

def ABCRunner : ExternalSolverPass<"synth-abc-runner"> {
  let summary = "Run ABC on AIGER files";
  let description = [{
    This pass runs ABC on AIGER files. It is a wrapper around AIGERRunner that
    uses ABC as the external solver. It runs the following ABC commands:
    - `read <inputFile>`: Read the AIGER file
    - for each command in `abcCommands`, run `-q <command>`
    - `write <outputFile>`: Write the AIGER file
  }];
  let options =
      baseOptions#[Option<"abcPath", "abc-path", "std::string", "",
                          "Path to the ABC executable">,
                   ListOption<"abcCommands", "abc-commands", "std::string", "">,
  ];
}

def StructuralHash : Pass<"synth-structural-hash"> {
  let summary = "Structural hashing (CSE) for Synth operations";
  let description = [{
    This pass performs aggressive structural hashing-based CSE for Synth dialect
    operations, domain-specific to AIG operations to enable operand
    reordering based on structural properties and inversion flag consideration
    for canonicalization.
  }];
}

def MaximumAndCover : Pass<"synth-maximum-and-cover"> {
  let summary = "Maximum And Cover for And-Inverter";
  let description = [{
    This pass performs maximum AND-cover optimization by collapsing single-fanout
    and-inverter ops into their users
  }];
}

def SOPBalancing : CutRewriterPassBase<"synth-sop-balancing", "hw::HWModuleOp"> {
  let summary = "SOP (Sum-of-Products) balancing for delay optimization";
  let description = [{
    This pass optimizes delay by restructuring the logic network using balanced
    sum-of-products expressions. It enumerates cuts, derives their SOP
    representation, and selects the best cut based on delay and area.

    The algorithm is based on "Delay Optimization Using SOP Balancing" by
    Mishchenko et al. (ICCAD 2011).
  }];
  let options =
      baseOptions#[Option<"maxCutInputSize", "max-cut-input-size", "unsigned",
                          /*default=*/"6", "Maximum number of inputs per cut">];
  let dependentDialects = ["synth::SynthDialect", "comb::CombDialect",
                           "hw::HWDialect"];
}

def FunctionalReduction : Pass<"synth-functional-reduction", "hw::HWModuleOp"> {
  let summary = "Functional reduction by simulation-guided candidate merging";
  let description = [{
    This pass performs functional reduction for single-bit `synth` logic. It
    runs random-pattern simulation to build candidate equivalence classes for
    `i1` values with matching signatures, then uses a SAT solver to verify
    each candidate pair before materializing the proven equivalences with
    `synth.choice` operations.

    See "FRAIGs: A Unifying Representation for Logic Synthesis and Verification,
    Tech. Rep., 2005" by Mishchenko et al. for details on the underlying
    algorithm.
  }];

  let options = [
    Option<"testTransformation", "test-transformation", "bool", "false",
           "Enable test transformation mode. In this mode, candidates are "
           "verified only when both values in a pair carry matching "
           "`synth.test.functional_reduction_equivalence_class` attributes.">,
    Option<"numRandomPatterns", "num-random-patterns", "unsigned", "1024",
           "Number of random simulation patterns (must be a positive multiple of 64; "
           "each pattern is one bit in a 64-bit word)">,
    Option<"seed", "seed", "unsigned", "0",
           "Seed for random pattern generation">,
    Option<"satSolver", "sat-solver", "std::string", "\"auto\"",
           "SAT solver backend to use: auto, z3, or cadical">,
    Option<"conflictLimit", "conflict-limit", "int64_t", "100",
           "Per-SAT-call conflict budget. -1 disables the limit.">
  ];
  let statistics = [
    Statistic<"numEquivClasses", "num-equiv-classes",
              "Number of non-trivial equivalence classes after simulation">,
    Statistic<"numProvedEquiv", "num-proved-equiv",
              "Number of equivalences proven by SAT">,
    Statistic<"numDisprovedEquiv", "num-disproved-equiv",
              "Number of equivalences disproved by SAT (CEX found)">,
    Statistic<"numUnknown", "num-unknown",
              "Number of SAT calls hitting resource limit (UNKNOWN)">,
    Statistic<"numMergedNodes", "num-merged-nodes",
              "Number of nodes merged due to functional equivalence">
  ];
  let dependentDialects = ["synth::SynthDialect"];
}

def ExactSynthesis : Pass<"synth-exact-synthesis"> {
  let summary = "Rewrite small comb.truth_table ops with exact synthesis";
  let description = [{
    This pass exact-synthesizes small single-bit `comb.truth_table` operations
    into Synth IR using a SAT-based minimum-area search. Unsupported or
    unsolved truth tables are left unchanged. The allowed primitive list
    controls the internal nodes selected by the SAT search. Direct constants,
    projections, and polarity inversions are handled as helper cases; an
    output inversion is materialized as `synth.aig.and_inv` and does not count
    against the area limit.
  }];
  let options = [
    ListOption<"allowedOps", "allowed-ops", "std::string",
               "Allowed BooleanLogicOpInterface primitives, written as "
               "'operation-name:arity' entries such as "
               "'synth.aig.and_inv:2'. May be specified multiple times.">,
    Option<"maxInputs", "max-inputs", "unsigned", "6",
           "Maximum number of truth-table inputs to synthesize">,
    Option<"maxArea", "max-area", "unsigned", "32",
           "Maximum number of internal nodes to search">,
    Option<"satSolver", "sat-solver", "std::string", "\"auto\"",
           "SAT solver backend to use: auto, z3, or cadical">
  ];
  let statistics = [
    Statistic<"numSolved", "solved", "Number of truth tables synthesized">,
    Statistic<"numUnsolved", "unsolved",
              "Number of truth tables left unchanged">
  ];
  let dependentDialects = ["hw::HWDialect", "synth::SynthDialect"];
}

#endif // CIRCT_DIALECT_SYNTH_TRANSFORMS_PASSES_TD
