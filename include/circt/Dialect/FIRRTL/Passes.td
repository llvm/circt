//===-- Passes.td - FIRRTL pass definition file ------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the passes that work on the FIRRTL dialect.
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_FIRRTL_PASSES_TD
#define CIRCT_DIALECT_FIRRTL_PASSES_TD

include "mlir/Pass/PassBase.td"

def ResolvePaths : Pass<"firrtl-resolve-paths", "firrtl::CircuitOp"> {
  let summary = "Lowers UnresolvedPathOps to PathOps";
  let description = [{
    FIRRTL path operations are initially create as unresolved path operations,
    which encode their target as a string. This pass parses and resolves those
    target strings to actual path operations.  Path operations refer to their
    targets using annotations with a unique identifier.
  }];
}

def LowerFIRRTLAnnotations : Pass<"firrtl-lower-annotations", "firrtl::CircuitOp"> {
  let summary = "Lower FIRRTL annotations to usable entities";
  let description = [{
    Lower FIRRTL annotations to usable forms.  FIRRTL annotations are a big bag
    of semi-structured, irregular JSON.  This pass normalizes all supported
    annotations and annotation paths.
  }];
  let options = [
    Option<"ignoreAnnotationClassless", "disable-annotation-classless", "bool", "false",
      "Ignore classless annotations.">,
    Option<"ignoreAnnotationUnknown", "disable-annotation-unknown", "bool", "false",
      "Ignore unknown annotations.">,
    Option<"noRefTypePorts", "no-ref-type-ports", "bool", "false",
      "Create normal ports, not ref type ports.">,
  ];
  let dependentDialects = ["hw::HWDialect"];
  let statistics = [
    Statistic<"numRawAnnotations", "num-raw-annos",
      "Number of raw annotations on circuit">,
    Statistic<"numAddedAnnos", "num-added-annos",
       "Number of additional annotations">,
    Statistic<"numAnnos", "num-annos",
       "Total number of annotations processed">,
    Statistic<"numUnhandled", "num-unhandled-annos",
      "Number of unhandled annotations">,
    Statistic<"numReusedHierPathOps", "num-reused-hierpath",
      "Number of reused HierPathOp's">,
  ];
}

def LowerFIRRTLTypes : Pass<"firrtl-lower-types", "firrtl::CircuitOp"> {
  let summary = "Lower FIRRTL types to ground types";
  let description = [{
    Lower aggregate FIRRTL types to ground types.  Memories, ports, wires, etc
    are split apart by elements of aggregate types.  The only aggregate types
    which exist after this pass are memory ports, though memory data types are
    split.

    Connect and expansion and canonicalization happen in this pass.
  }];
  let options = [
    Option<"preserveAggregate", "preserve-aggregate", "PreserveAggregate::PreserveMode",
          "PreserveAggregate::None",
          "Specify aggregate preservation mode",
          [{::llvm::cl::values(
            clEnumValN(PreserveAggregate::None, "none", "Preserve no aggregate"),
            clEnumValN(PreserveAggregate::OneDimVec, "1d-vec", "Preserve 1d vectors"),
            clEnumValN(PreserveAggregate::Vec, "vec", "Preserve vectors"),
            clEnumValN(PreserveAggregate::All, "all", "Preserve vectors and bundles")
          )}]>,
    Option<"preserveMemories", "preserve-memories", "PreserveAggregate::PreserveMode",
          "PreserveAggregate::None",
          "Specify memory preservation mode",
          [{::llvm::cl::values(
            clEnumValN(PreserveAggregate::None, "none", "Preserve no aggregate"),
            clEnumValN(PreserveAggregate::OneDimVec, "1d-vec", "Preserve 1d vectors"),
            clEnumValN(PreserveAggregate::Vec, "vec", "Preserve vectors"),
            clEnumValN(PreserveAggregate::All, "all", "Preserve vectors and bundles")
          )}]>
  ];
  let dependentDialects = ["hw::HWDialect"];
}

def LowerSignatures : Pass<"firrtl-lower-signatures", "firrtl::CircuitOp"> {
  let summary = "Lower FIRRTL module signatures";
  let description = [{
    Lower aggregate FIRRTL types in Modules as indicated by the calling
    convention.
  }];
}

def PassiveWires : Pass<"firrtl-passive-wires", "firrtl::FModuleOp"> {
  let summary = "Make FIRRTL wires have passive type";
  let description = [{
    Eliminate flips from aggregate types on wires.
  }];
}


def IMConstProp : Pass<"firrtl-imconstprop", "firrtl::CircuitOp"> {
  let summary = "Intermodule constant propagation and dead code elimination";
  let description = [{
    Use optimistic constant propagation to delete ports and unreachable IR.
  }];
  let statistics = [
    Statistic<"numFoldedOp", "num-folded-op", "Number of operations folded">,
    Statistic<"numErasedOp", "num-erased-op", "Number of operations erased">
  ];
}

def RegisterOptimizer : Pass<"firrtl-register-optimizer", "firrtl::FModuleOp"> {
  let summary = "Optimizer Registers";
  let description = [{
    This pass applies classic FIRRTL register optimizations.  These
    optimizations are isolated to this pass as they can change the visible
    behavior of the register, especially before reset.
  }];
}

def IMDeadCodeElim : Pass<"firrtl-imdeadcodeelim", "firrtl::CircuitOp"> {
  let summary = "Intermodule dead code elimination";
  let description = [{
    This pass performs inter-module liveness analysis and deletes dead code
    aggressively. A value is considered as alive if it is connected to a port
    of public modules or a value with a symbol. We first populate alive values
    into a set, and then propagate the liveness by looking at their dataflow.
  }];
  let options = [
    Option<"removePortsOnly", "remove-ports-only", "bool", "false",
           "only remove dead module ports and preserve other operations">
  ];
  let statistics = [
    Statistic<"numErasedOps", "num-erased-ops", "Number of operations erased">,
    Statistic<"numErasedModules", "num-erased-modules", "Number of modules erased">,
    Statistic<"numRemovedPorts", "num-removed-ports", "Number of ports erased">,
  ];
}

def Inliner : Pass<"firrtl-inliner", "firrtl::CircuitOp"> {
  let summary = "Performs inlining, flattening, and dead module elimination";
  let description = [{
    Inline the body of every instance whose target module is annotated inline,
    and recursively inline every plain instance under a module annotated
    flatten.  Inlined entities keep their names, prefixed with the instance
    name.

    Modules with no remaining use, whether arriving unused or inlined away, are
    erased.  Modules referenced by symbol, or instantiated by an operation the
    pass cannot inline through (e.g., `firrtl.instance_choice`), are retained.

    Hierarchical paths remain valid across inlining.  A surviving path keeps
    its symbol, retargeted to one surviving context.  Its other contexts get
    fresh private symbols.  A path with no surviving context is removed.

    Inlining reshapes a path according to where the inlined instance sits
    on it:

    - A path rooted at the inlined module moves its root up, into the
      instantiating parent.
    - If the inlined root is multiply instantiated, the path forks: one copy
      per inlined-into instantiating context.
    - An inlined interior hop collapses; the path shortens.
    - An inlined leaf hop moves up: the leaf's operations land in the parent,
      and the path follows them there.

    Operations whose symbol uses cannot be analyzed are diagnosed rather than
    silently kept, as are paths terminating at an instance directed to be
    inlined away.

    The inline and flatten annotation attributes are attached to module
    definitions, and they are:
    ```mlir
      {class = "firrtl.passes.InlineAnnotation"}
      {class = "firrtl.transforms.FlattenAnnotation"}
    ```
  }];
  let dependentDialects = ["debug::DebugDialect"];
  let options = [
    Option<"emitDebugInfo", "emit-debug-info", "bool", "false",
           "Create debug scopes for inlined instances">
  ];
  let statistics = [
    Statistic<"numInstancesInlined", "num-instances-inlined",
      "Number of instances inlined into their parent">,
    Statistic<"numInstancesFlattened", "num-instances-flattened",
      "Number of instances inlined by flattening">,
    Statistic<"numDeadModules", "num-dead-modules",
      "Number of unreachable modules erased">,
    Statistic<"numHierPathsUpdated", "num-hierpaths-updated",
      "Number of hierarchical paths retargeted in place">,
    Statistic<"numHierPathsForked", "num-hierpaths-forked",
      "Number of fork contexts emitted as new hierpaths under fresh symbols">,
    Statistic<"numHierPathsMerged", "num-hierpaths-merged",
      "Number of non-primary path contexts merged onto a canonical path (primaries never merge)">,
    Statistic<"numHierPathsErased", "num-hierpaths-erased",
      "Number of source hierarchical paths erased for lack of a surviving target">,
    Statistic<"numHierPathsEndInnerSym", "num-hierpaths-end-inner-sym",
      "Number of source hierarchical paths ending at an inner symbol">,
    Statistic<"numHierPathsEndModule", "num-hierpaths-end-module",
      "Number of source hierarchical paths ending at a module">
  ];
}

def AddSeqMemPorts : Pass<"firrtl-add-seqmem-ports", "firrtl::CircuitOp"> {
  let summary = "Add extra ports to memory modules";
  let description = [{
    This pass looks for `AddSeqMemPortAnnotation` annotations and adds extra
    ports to memories.  It will emit metadata based if the
    `AddSeqMemPortsFileAnnotation` annotation is specified.

    This pass requires that FIRRTL MemOps have been lowered to modules to add
    the extra ports.
  }];
  let dependentDialects = [
    "emit::EmitDialect",
    "sv::SVDialect",
    "hw::HWDialect"
  ];
  let statistics = [
    Statistic<"numAddedPorts", "num-added-ports", "Number of extra ports added">,
  ];
}

def CreateSiFiveMetadata : Pass<"firrtl-emit-metadata", "firrtl::CircuitOp"> {
  let summary = "Emit metadata of the FIRRTL modules";
  let description = [{
    This pass handles the emission of several different kinds of metadata.
  }];
  let options = [Option<"replSeqMem", "repl-seq-mem", "bool", "false",
      "Lower the seq mem for macro replacement and emit relevant metadata">,
    Option<"replSeqMemFile", "repl-seq-mem-file", "std::string", "",
      "File to which emit seq meme metadata">
  ];
  let dependentDialects = [
      "emit::EmitDialect",
      "hw::HWDialect",
      "om::OMDialect",
      "sv::SVDialect",
  ];
}

def FlattenMemory : Pass<"firrtl-flatten-memory", "firrtl::FModuleOp"> {
  let summary = "Flatten aggregate memory data to a UInt";
  let description = [{
    This pass converts the data type of memories into a flat UInt, and inserts
    appropriate bitcasts to access the data.
  }];
  let statistics = [
    Statistic<"numFlattenedMems", "num-flatten-mems",
      "Number of memories flattened">,
  ];
}

def LowerMemory : Pass<"firrtl-lower-memory", "firrtl::CircuitOp"> {
  let summary = "Lower memories to generated modules";
  let description = [{
    This pass lowers FIRRTL memory operations to generated modules.
  }];
  let statistics = [
    Statistic<"numCreatedMemModules", "num-created-mem-modules",
      "Number of modules created">,
    Statistic<"numLoweredMems", "num-lowered-mems",
      "Number of memories lowered">,
  ];
  let dependentDialects = ["debug::DebugDialect"];
  let options = [
    Option<"emitDebugInfo", "emit-debug-info", "bool", "false",
      "Preserve source debug scopes.">
  ];
}

def Dedup : Pass<"firrtl-dedup", "firrtl::CircuitOp"> {
  let summary = "Deduplicate modules which are structurally equivalent";
  let description = [{
    This pass detects modules which are structurally equivalent and removes the
    duplicate module by replacing all instances of one with the other.
    Structural equivalence ignores the naming of operations and fields in
    bundles, and any annotations. Deduplicating a module may cause the result
    type of instances to change if the field names of a bundle type change.  To
    handle this, the pass will update any bulk-connections so that the correct
    fields are legally connected. Deduplicated modules will have their
    annotations merged, which tends to create many non-local annotations.
    Classes are nominally typed and are never deduplicated.
  }];
  let statistics = [
    Statistic<"erasedModules", "num-erased-modules",
      "Number of modules which were erased by deduplication">
  ];
}

def EliminateWires : Pass<"firrtl-eliminate-wires", "firrtl::FModuleOp"> {
  let summary = "Eliminate Unneeded Wires";
  let description = [{
    This pass eliminates wires for which the write dominates the reads and
    for which there are no other preservation reasons.
  }];
  let statistics = [
    Statistic<"erasedWires", "num-erased-wires",
      "Number of wires erased">,
    Statistic<"complexWriteWires", "num-complex-wires",
      "Number of wires not erased due to complex writes">,
    Statistic<"notDomWires", "num-not-dominating-wires",
      "Number of wires not erased due to dominance issues">,
    Statistic<"complexTypeWires", "num-not-passive-wires",
      "Number of wires not erased due to type issues">
  ];
}

def LowerMatches : Pass<"firrtl-lower-matches", "firrtl::FModuleOp"> {
  let summary = "Remove all matchs conditional blocks";
  let description = [{
    Lowers FIRRTL match statements in to when statements, which can later be
    lowered with ExpandWhens.
  }];
}

def ExpandWhens : InterfacePass<"firrtl-expand-whens", "firrtl::FModuleLike"> {
  let summary = "Remove all when conditional blocks.";
  let description = [{
    This pass will:
    1. Resolve last connect semantics.
    2. Remove all when operations.

    When a wire has multiple connections, only the final connection is used,
    all previous connections are overwritten. When there is a conditional
    connect, the previous connect is only overwritten when the condition
    holds:

    ```firrtl
    w <= a
    when c :
      w <= b

    ; Equivalent to:
    w <= mux(c, b, a)
    ```

    This pass requires that all connects are expanded.
  }];
}

def LowerCHIRRTLPass : Pass<"firrtl-lower-chirrtl", "firrtl::FModuleOp"> {
  let summary = "Infer the memory ports of SeqMem and CombMem";
  let description = [{
      This pass finds the CHIRRTL behavioral memories and their ports, and
      transforms them into standard FIRRTL memory operations.  For each
      `seqmem` or `combmem`, a new memory is created.  For every `memoryport`
      operation using a CHIRRTL memory, a memory port is defined on the
      new standard memory.

      The direction or kind of the port is inferred from how each of the memory
      ports is used in the IR. If a memory port is only written to, it becomes
      a `Write` port.  If a memory port is only read from, it become a `Read`
      port.  If it is used both ways, it becomes a `ReadWrite` port.

      `Write`, `ReadWrite` and combinational `Read` ports are disabled by
      default, but then enabled when the CHIRRTL memory port is declared.
      Sequential `Read` ports have more complicated enable inference:

      1. If a wire or register is used as the index of the memory port, then
         the memory is enabled whenever a non-invalid value is driven to the
         address.
      2. If a node is used as the index of the memory port, then the memory is
         enabled at the declaration of the node.
      3. In all other cases, the memory is never enabled.

      In the first two cases, they can easily produce a situation where we try
      to enable the memory before it is even declared. This produces a
      compilation error.

  }];
  let statistics =[
    Statistic<"numCreatedMems", "num-created-mems",
      "Number of memories created">,
    Statistic<"numLoweredMems", "num-lowered-mems",
      "Number of memories lowered">,
    Statistic<"numPortlessMems", "num-portless-mems",
      "Number of memories dropped as having no valid ports">,
  ];
}

def InferWidths : Pass<"firrtl-infer-widths", "firrtl::CircuitOp"> {
  let summary = "Infer the width of types";
  let description = [{
    This pass infers the widths of all types throughout a FIRRTL module, and
    emits diagnostics for types that could not be inferred.
  }];
  let options = [Option<"warnOnTruncation", "warn-on-implicit-truncation", "bool",
                              "false",
                              "Warn when connects require implicit truncation">];
}

def LowerSizeOf : Pass<"firrtl-lower-sizeof", "firrtl::FModuleOp"> {
  let summary = "Lower sizeof intrinsic operations";
  let description = [{
    This pass elaborates sizeof intrinsics into constants.
  }];
}

def InferResets : Pass<"firrtl-infer-resets", "firrtl::CircuitOp"> {
  let summary = "Infer reset synchronicity and add implicit resets";
  let description = [{
    This pass infers whether resets are synchronous or asynchronous, and extends
    reset-less registers with a reset based on the following
    annotations:

    - `circt.FullResetAnnotation`
    - `circt.ExcludeFromFullResetAnnotation`
    - `sifive.enterprise.firrtl.FullAsyncResetAnnotation` (deprecated)
    - `sifive.enterprise.firrtl.IgnoreFullAsyncResetAnnotation` (deprecated)
  }];
}

def FullReset : Pass<"firrtl-full-reset", "firrtl::CircuitOp"> {
  let summary = "Run full reset transform";
  let description = [{
    Consumes `circt.FullResetAnnotation` / `circt.ExcludeFromFullResetAnnotation`
    Builds reset domains and implements full reset on registers.
  }];
  let options = [
    Option<"convertAsyncDomainMems", "convert-async-domain-mems", "bool",
      "true", "Convert combinational memories in asynchronous full-reset domains.">
  ];
}

def BlackBoxReader : Pass<"firrtl-blackbox-reader", "CircuitOp"> {
  let summary = "Load source files for black boxes into the IR";
  let description = [{
    This pass reads the Verilog source files for black boxes and adds them as
    `sv.verbatim.file` operations into the IR. Later passes can then write
    these files back to disk to ensure that they can be accessed by other tools
    down the line in a well-known location. Supports inline and path
    annotations for black box source files.

    The supported `firrtl.circuit` annotations are:

    - `{class = "firrtl.transforms.BlackBoxTargetDirAnno", targetDir = "..."}`
      Overrides the target directory into which black box source files are
      emitted.

    The supported `firrtl.extmodule` annotations are:

    - ```
      {
        class = "firrtl.transforms.BlackBoxInlineAnno",
        name = "myfile.v",
        text = "..."
      }
      ```
      Specifies the black box source code (`text`) inline. Generates a file with
      the given `name` in the target directory.
    - ```
      {
        class = "firrtl.transforms.BlackBoxPathAnno",
        path = "myfile.v"
      }
      ```
      Specifies the file `path` as source code for the module. Copies the file
      to the target directory.
  }];

  let options = [
    Option<"inputPrefix", "input-prefix", "std::string", "",
      "Prefix for input paths in black box annotations. This should be the "
      "directory where the input file was located, to allow for annotations "
      "relative to the input file.">
  ];
  let dependentDialects = [
      "emit::EmitDialect",
      "hw::HWDialect",
      "sv::SVDialect"
  ];
}

def PrintFIRRTLFieldSourcePass
    : Pass<"firrtl-print-field-source", "firrtl::FModuleOp"> {
  let summary = "Print field source information.";
}

def PrintInstanceGraph
    : Pass<"firrtl-print-instance-graph", "firrtl::CircuitOp"> {
  let summary = "Print a DOT graph of the module hierarchy.";
}

def PrintNLATable
    : Pass<"firrtl-print-nla-table", "firrtl::CircuitOp"> {
  let summary = "Print the NLA Table.";
}

def GrandCentral : Pass<"firrtl-grand-central", "CircuitOp"> {
  let summary = "Remove Grand Central Annotations";
  let description = [{
    Processes annotations associated with SiFive's Grand Central utility.
  }];

  let dependentDialects = ["circt::sv::SVDialect", "circt::hw::HWDialect"];
  let options = [
    Option<"companionMode", "companion-mode", "CompanionMode",
           "CompanionMode::Bind",
           "specify the handling of companion modules", [{
            ::llvm::cl::values(
              clEnumValN(CompanionMode::Bind, "bind",
                "Lower companion instances to SystemVerilog binds"),
              clEnumValN(CompanionMode::Instantiate, "instantiate",
                "Instantiate companions in the design"),
              clEnumValN(CompanionMode::Drop, "drop",
                "Remove companions from the design"))
           }]>,
    Option<"noViews", "no-views", "bool", "false", "Delete FIRRTL view intrinsics">,
  ];
  let statistics = [
    Statistic<"numViews", "num-views-created",
      "Number of top-level SystemVerilog interfaces that were created">,
    Statistic<"numInterfaces", "num-interfaces-created",
      "Number of SystemVerilog interfaces that were created">,
    Statistic<"numXMRs", "num-xmrs-created",
      "Number of SystemVerilog XMRs added">,
    Statistic<"numAnnosRemoved", "num-annotations-removed",
      "Number of annotations removed">
  ];
}

def CheckCombLoops : Pass<"firrtl-check-comb-loops", "firrtl::CircuitOp"> {
  let summary = "Check combinational cycles and emit errors";
  let description = [{
    This pass checks combinational cycles in the IR and emit errors.
  }];
}

def SFCCompat : Pass<"firrtl-sfc-compat", "firrtl::FModuleOp"> {
  let summary = "Perform SFC Compatibility fixes";
}

def MergeConnections : Pass<"firrtl-merge-connections", "firrtl::FModuleOp"> {
  let summary = "Merge field-level connections into full bundle connections";
  let options = [
    Option<"enableAggressiveMerging", "aggressive-merging", "bool", "false",
      "Merge connections even when source values won't be simplified.">
  ];
}

def InferReadWrite : Pass<"firrtl-infer-rw", "firrtl::FModuleOp"> {
  let summary = "Infer the read-write memory port";
  let description = [{
    This pass merges the read and write ports of a memory, using a simple
    module-scoped heuristic. The heuristic checks if the read and write enable
    conditions are mutually exclusive.
    The heuristic tries to break up the read enable and write enable logic into an
    `AND` expression tree. It then compares the read and write `AND` terms,
    looking for a situation where the read/write is the complement of the write/read.
  }];
  let statistics = [
    Statistic<"numRWPortMemoriesInferred", "num-rw-port-mems-inferred",
      "Number of memories inferred to use RW port">,
  ];
}

def InjectDUTHierarchy : Pass<"firrtl-inject-dut-hier", "firrtl::CircuitOp"> {
  let summary = "Add a level of hierarchy outside the DUT";
  let description = [{
    This pass takes the DUT (as indicated by the presence of a
    MarkDUTAnnotation) and moves all the contents of it into a new module
    insided the DUT named by an InjectDUTHierarchyAnnotation.  This pass is
    intended to be used in conjunction with passes that pull things out of the
    DUT, e.g., SRAM extraction, to give the extracted modules a new home that is
    still inside the original DUT.
  }];
  let dependentDialects = ["debug::DebugDialect"];
  let options = [
    Option<"emitDebugInfo", "emit-debug-info", "bool", "false",
      "Preserve source debug scopes.">
  ];
}

def ExtractInstances : Pass<"firrtl-extract-instances", "firrtl::CircuitOp"> {
  let summary = "Move annotated instances upwards in the module hierarchy";
  let description = [{
    This pass takes instances in the design annotated with one out of a
    particular set of annotations and pulls them upwards to a location further
    up in the module hierarchy.

    The annotations that control the behaviour of this pass are:
    - `MarkDUTAnnotation`
    - `ExtractBlackBoxAnnotation`
    - `ExtractClockGatesFileAnnotation`
  }];
  let dependentDialects = [
    "debug::DebugDialect",
    "emit::EmitDialect",
    "circt::hw::HWDialect",
    "sv::SVDialect",
  ];
  let options = [
    Option<"emitDebugInfo", "emit-debug-info", "bool", "false",
      "Preserve source debug scopes.">
  ];
}

def DropName : Pass<"firrtl-drop-names", "firrtl::FModuleOp"> {
  let summary = "Drop interesting names";
  let description = [{
    This pass changes names of namable ops to droppable so that we can disable
    full name preservation. For example,
    before:
    ```mlir
    %a = firrtl.node interesting_name %input
    ```
    after:
    ```mlir
    %a = firrtl.node droppable_name %input
    ```
  }];
  let options = [
    Option<"preserveMode", "preserve-values", "PreserveValues::PreserveMode",
           "PreserveValues::None",
           "specify the values which can be optimized away", [{
            ::llvm::cl::values(
              clEnumValN(PreserveValues::Strip, "strip",
                "Strip all names. No name is preserved"),
              clEnumValN(PreserveValues::None, "none",
                "Preserve no named values. Names could be preserved by best-effort unlike `strip`"),
              clEnumValN(PreserveValues::Named, "named",
                "Preserve values with meaningful names"),
              clEnumValN(PreserveValues::All, "all",
                "Preserve all values"))
           }]>
  ];
  let statistics = [
    Statistic<"numNamesDropped", "num-names-dropped",
      "Number of names dropped">,
    Statistic<"numNamesConverted", "num-names-converted",
      "Number of interesting names made droppable">,
  ];
}

def RandomizeRegisterInit :
    Pass<"firrtl-randomize-register-init", "firrtl::FModuleOp"> {
  let summary = "Randomize register initialization.";
  let description = [{
    This pass eagerly creates large vectors of randomized bits for initializing
    registers, and marks each register with attributes indicating which bits to
    read. If the registers survive until LowerToHW, their initialization logic
    will pick up the correct bits.

    This ensures a stable initialization, so registers should always see the
    same initial value for the same seed, regardless of optimization levels.
  }];
}

def LowerXMR : Pass<"firrtl-lower-xmr", "firrtl::CircuitOp"> {
  let summary = "Lower ref ports to XMR";
  let description = [{
    This pass lowers RefType ops and ports to verbatim encoded XMRs.
  }];
  let dependentDialects = [
    "emit::EmitDialect",
    "sv::SVDialect"
  ];
}

def LowerIntmodules : Pass<"firrtl-lower-intmodules", "firrtl::CircuitOp"> {
  let summary = "Lower instances instances of intrinsic modules to ops.";
  let description = [{
    This pass replaces instances of intrinsic modules (intmodule) with
    `firrtl.int.generic` operations, and removes the intmodule's from
    the circuit.

    Use this before running LowerIntrinsics.
  }];
  let options = [
    Option<"fixupEICGWrapper", "fixup-eicg-wrapper", "bool", "false",
      "Lower `EICG_wrapper` modules into clock gate intrinsics">,
  ];
  let statistics = [
    Statistic<"numInstances", "num-instances", "Number of intmodules instances lowered">,
    Statistic<"numIntmodules", "num-intmodules", "Number of intmodules lowered">,
  ];
}

def LowerIntrinsics : InterfacePass<"firrtl-lower-intrinsics",
                                     "firrtl::FModuleLike"> {
  let summary = "Lower intrinsics";
  let description = [{
    This pass lowers generic intrinsic ops to their implementation or op.

    The `circt_debug_*` intrinsics are converted to Debug dialect ops when
    `emit-debug-info` is set, and erased otherwise. In a `firrtl.class` body
    they are always erased. Without `emit-debug-info`, the `sourceName` of a
    `firrtl.extmodule` is dropped.
  }];
  let options = [
    Option<"emitDebugInfo", "emit-debug-info", "bool", "false",
           "Convert debug intrinsics to Debug ops instead of erasing them">
  ];
  let dependentDialects = ["debug::DebugDialect"];
  let statistics = [
    Statistic<"numConverted", "num-converted", "Number of intrinsic operations lowered">,
  ];
}

def LowerOpenAggs : Pass<"firrtl-lower-open-aggs", "firrtl::CircuitOp"> {
  let summary = "Lower 'Open' aggregates by splitting out non-hardware elements";
  let description = [{
     This pass lowers aggregates of the more open varieties into their equivalents
     using only hardware types, by pulling out non-hardware to other locations.
  }];
}

def ResolveTraces : Pass<"firrtl-resolve-traces", "firrtl::CircuitOp"> {
  let summary = "Write out TraceAnnotations to an output annotation file";
  let description = [{
    This pass implements Chisel's Trace API.  It collects all TraceAnnotations
    that exist in the circuit, updates them with information about the final
    target in a design, and writes these to an output annotation file.  This
    exists for Chisel users to build tooling around them that needs to query the
    final output name/path of some component in a Chisel circuit.

    Note: this pass and API are expected to be eventually replaced via APIs and
    language bindings that enable users to directly query the MLIR.
  }];
  let options = [Option<"outputAnnotationFilename", "file", "std::string", "",
      "Output file for the JSON-serialized Trace Annotations">];
  let dependentDialects = ["emit::EmitDialect", "sv::SVDialect"];
}

def InnerSymbolDCE : Pass<"firrtl-inner-symbol-dce", "firrtl::CircuitOp"> {
  let summary = "Eliminate dead inner symbols";
  let description = [{
    This pass deletes all inner symbols which have no uses. This is necessary to
    unblock optimizations and removal of the operations which have these unused
    inner symbols.
  }];
  let statistics = [
    Statistic<"numInnerRefsFound", "num-inner-refs-found", "Number of inner-refs found">,
    Statistic<"numInnerSymbolsFound", "num-inner-sym-found", "Number of inner symbols found">,
    Statistic<"numInnerSymbolsRemoved", "num-inner-sym-removed", "Number of inner symbols removed">
  ];
}

def VBToBV : Pass<"firrtl-vb-to-bv", "firrtl::CircuitOp"> {
  let summary = "Transform vector-of-bundles to bundle-of-vectors";
  let description = [{
    This pass converts vectors containing bundles, into bundles containing
    vectors.
  }];
}

def DropConst : Pass<"firrtl-drop-const", "firrtl::CircuitOp"> {
  let summary = "Drop 'const' modifier from types";
  let description = [{
    This pass drops the 'const' modifier from all types and removes all
    const-cast ops.

    This simplifies downstream passes and folds so that they do not need to
    take 'const' into account.
  }];
}

def FinalizeIR : Pass<"firrtl-finalize-ir", "mlir::ModuleOp"> {
  let summary = "Perform final IR mutations after ExportVerilog";
  let description = [{
    This pass finalizes the IR after it has been exported with ExportVerilog,
    and before firtool emits the final IR. This includes mutations like dropping
    verbatim ops that represent sideband files and are not required in the IR.
  }];
  let dependentDialects = ["hw::HWDialect", "sv::SVDialect"];
}

def LowerClasses : Pass<"firrtl-lower-classes", "firrtl::CircuitOp"> {
  let summary = "Lower FIRRTL classes and objects to OM classes and objects";
  let description = [{
    This pass walks all FIRRTL classes and creates OM classes. It also lowers
    FIRRTL objects to OM objects. OM classes are created with parameters
    corresponding to FIRRTL input properties, and OM class fields corresponding
    to FIRRTL output properties. FIRRTL operations are converted to OM
    operations.
  }];
  let dependentDialects = ["om::OMDialect"];
}

def LowerLayers : Pass<"firrtl-lower-layers", "firrtl::CircuitOp"> {
  let summary = "Lower layers and layer blocks to instances";
  let description = [{
    This pass lowers FIRRTL layers as defined by their convention.  After this
    pass, all layer blocks and layers are removed.
  }];
  let dependentDialects = [
    "debug::DebugDialect",
    "emit::EmitDialect",
    "sv::SVDialect"
  ];
  let options = [
    Option<"emitAllBindFiles", "emit-all-bind-files", "bool", "false",
      "Emit bind files for private modules.">,
    Option<"emitDebugInfo", "emit-debug-info", "bool", "false",
      "Preserve source debug scopes.">
  ];
}

def LayerMerge : Pass<"firrtl-layer-merge", "firrtl::FModuleOp"> {
  let summary = "Merge layer blocks";
  let description = [{
    Combine all layer blocks in a module which reference the same layer
    definition.
  }];
  let statistics = [
    Statistic<"numMerged", "num-merged", "Number of layers merged">,
  ];
}

def LayerSink : Pass<"firrtl-layer-sink", "firrtl::CircuitOp"> {
  let summary = "Sink operations into layer blocks";
  let description = [{
    This pass sinks ops into layers, whenever possible, to minimize unused
    hardware in the design.
  }];
}

def MaterializeDebugInfo :
    Pass<"firrtl-materialize-debug-info", "firrtl::FModuleOp"> {
  let summary = "Generate debug ops to track FIRRTL values";
  let description = [{
    This pass creates debug ops to track FIRRTL-level ports, nodes, wires,
    registers, and instances throughout the pipeline. The `DebugInfo` analysis
    can then be used at a later point in the pipeline to obtain a source
    language view into the lowered IR.

    A port or declaration that existing Debug ops already describe, for example
    those converted from a frontend's intrinsics, gets no variable. The pass
    assumes that a frontend which describes a declaration describes all of it.
    A declaration that is described only in part gets no variable for the rest.
  }];
  let dependentDialects = ["debug::DebugDialect"];
}

def LinkCircuits : Pass<"firrtl-link-circuits", "mlir::ModuleOp"> {
  let summary = "Links multiple circuits into a single one";
  let description = [{
    This pass concatenates all circuits into one, iterates through all extmodules
    to find matching public module implementations, replacing them when possible
    and any remaining extmodules are treated as blackboxes.
  }];
  let options = [
    Option<"baseCircuitName", "base-circuit", "std::string", "",
      "The base circuit name.">,
    Option<"noMangle", "no-mangle", "bool", "false",
      "Do not perform private symbol mangling.">,
    Option<"internalize", "internalize", "bool", "false",
      "Make the public modules of circuits other than the base private.">
  ];
}

def Lint :
    Pass<"firrtl-lint", "firrtl::CircuitOp"> {
  let summary = "An analysis pass to detect static simulation failures.";
  let description = [{
    This pass detects operations that will trivially fail any simulation.
    Currently it detects assertions whose predicate condition can be statically
    inferred to be false. The pass emits error on such failing ops.
  }];
  let options = [
    Option<"lintStaticAsserts", "lint-static-asserts", "bool", "true",
      "enable linting of static assertions">,
    Option<"lintXmrsInDesign", "lint-xmrs-in-design", "bool", "true",
      "enable linting of XMRs that exist in the design">
  ];
}

def SpecializeLayers : Pass<"firrtl-specialize-layers", "firrtl::CircuitOp"> {
  let summary = "Specialize a configurable design for a given layer";
  let description = [{
    This pass performs specialization of layers, layerblocks, and probe
    operations by permanantly enabling or disabling layers.  The layers are
    specified by attributes on the `firrtl.circuit` operation in the
    `enable_layers` and `disable_layers` attributes which are both lists of
    SymbolRefAttrs.  When a layer is specialized, it will be removed from the
    circuit and all references to it should be cleaned up.  If a layer is
    disabled, all layerblock are referencing that layer will be deleted, and all
    probe colored by that layer will be removed.  When a layer is enabled, all
    contents of the layer will be inlined in to the outer context, and probes
    colored by that layer will no longer be colored.
  }];
}

def SpecializeOption : Pass<"firrtl-specialize-option", "firrtl::CircuitOp"> {
  let summary = "Specialize a configurable design for a given option.";
  let description = [{
    If the design has option groups, instead of preserving the information
    up to the emitted SystemVerilog, this pass specializes it early on for a
    given choice.
  }];
  let options = [
    Option<"selectDefaultInstanceChoice", "select-default-for-unspecified-instance-choice", "bool", "false",
      "Specialize instance choice to default, if no option selected.">,
  ];
  let statistics = [
    Statistic<"numInstances", "num-instances",
      "Number of instances specialized">
  ];
}

def ModuleSummary : Pass<"firrtl-module-summary", "firrtl::CircuitOp"> {
  let summary = "Print a summary of modules.";
  let description = [{
    The pass produces a summary of modules.
  }];
}

def LowerDPI : Pass<"firrtl-lower-dpi", "firrtl::CircuitOp"> {
    let summary = "Lower DPI intrinsic into Sim DPI operations";
    let dependentDialects = ["hw::HWDialect", "seq::SeqDialect", "sim::SimDialect"];
  }

def AssignOutputDirs : Pass<"firrtl-assign-output-dirs", "firrtl::CircuitOp"> {
  let summary = "Assign output directories to modules.";
  let description = [{
    While some modules are assigned output directories by the user, many modules
    "don't care" what output directory they are placed into. This pass uses the
    instance graph to assign these modules to the "deepest" output directory
    possible.
  }];
  let options = [
    Option<"outputDirOption", "output-dir", "std::string", "",
      "The default output directory.">
  ];
}

def ProbesToSignals : Pass<"firrtl-probes-to-signals", "firrtl::CircuitOp"> {
  let summary = "Convert probes to signals.";
  let description = [{
    This pass transforms the design to replace probes with non-probe signals
    that are explicitly routed through the design instead of remote access.
    The result will not be ABI-compatible but provide similar behavior without the
    use of potentially unsynthesizable cross-module references.

    The pass will do a complete conversion or produce an error.

    Not all FIRRTL designs with probes can be equivalently represented
    with non-probes.

    Run after LowerOpenAggs, ExpandWhens (so ref.define can always be replaced),
    and any colored probes are removed through specialization.

    Due to differences in width and reset inference, it is suggested to run
    those first as well but not required.

    RWProbes and related operations are not supported.
  }];
}

def CheckRecursiveInstantiation : Pass<"firrtl-check-recursive-instantiation",
    "firrtl::CircuitOp"> {
  let summary = "Check for illegal recursive instantiation";
  let description = [{
    This pass checks for illegal recursive module instantion.  Recursive
    instantiation is when a module instantiates itself, either directly or
    indirectly through other modules it instantiates.  Recursive module
    instantiation is illegal because it would require infinite hardware to
    synthesize. Recursive class instantiation is illegal as it would create an
    infinite loop.
  }];
}

def CheckLayers : Pass<"firrtl-check-layers", "firrtl::CircuitOp"> {
  let summary = "Check for illegal layers instantiated under layers";
  let description = [{
    This pass checks for illegal instantiation of a module with a layer
    underneath another layer.
  }];
}

def PopulateInstanceChoiceSymbols : Pass<"firrtl-populate-instance-choice-symbols",
                                         "firrtl::CircuitOp"> {
  let summary = "Populate instance macros for instance choices";
  let description = [{
    This pass populates globally unique instance macros for all instance choice
    operations. These macros will be used as macro names when lowering to
    SystemVerilog.

    The instance macro can be used as a "real" instance verilog name for the
    given choice.
  }];
  let dependentDialects = ["sv::SVDialect"];
}

def InferDomains : Pass<"firrtl-infer-domains", "firrtl::CircuitOp"> {
  let summary = "Infer and type check all firrtl domains";
  let description = [{
    This pass does domain inference on a FIRRTL circuit.  The end result of this
    is either a corrrctly domain-checked FIRRTL circuit or failure with verbose
    error messages indicating why the FIRRTL circuit has illegal domain
    constructs.

    E.g., this pass can be used to check for illegal clock-domain-crossings if
    clock domains are specified for signals in the design.
  }];
  let options = [Option<"mode", "mode", "InferDomainsMode",
                        "InferDomainsMode::Infer", "infer, check, infer-all.",
                        [{
                 llvm::cl::values(
                   clEnumValN(InferDomainsMode::Infer, "infer",
                     "Check domains with inference for private modules"),
                   clEnumValN(InferDomainsMode::Check, "check",
                     "Check domains without inference"),
                   clEnumValN(InferDomainsMode::InferAll, "infer-all",
                     "Check domains with inference for both public and private "
                     "modules"))
      }]>,
                 ListOption<"skippedDomains", "skip-domain", "std::string",
                            "List of domain names to skip checking for">];
}

def StripDomains : Pass<"firrtl-strip-domains", "firrtl::CircuitOp"> {
  let summary = "Strip all FIRRTL domain information";
  let description = [{
    Erase domain declarations, ports, operations, and associations from a FIRRTL
    circuit without checking them. Run this pass after domain inference and
    checking to discard domain information before further lowering.
  }];
}

def LowerDomains : Pass<"firrtl-lower-domains", "firrtl::CircuitOp"> {
  let summary = "lower domain information to properties";
  let description = [{
    Lower all domain information into FIRRTL properties.  This has the effect of
    erasing all domain information.
  }];
  let statistics = [
    Statistic<"numDomains", "num-domains",
      "Number of domains lowered">
  ];
}

def AnnotateInputOnlyModules : Pass<"firrtl-annotate-input-only-modules",
                                    "firrtl::CircuitOp"> {
  let summary = "Annotate input-only modules with InlineAnnotation";
  let description = [{
    This pass identifies modules that have only input ports (no output or inout
    ports) and annotates them with `firrtl.passes.InlineAnnotation`. These
    modules don't produce any hardware outputs.

    Inlining these modules is necessary because some synthesis tools treat
    modules without outputs as blackboxes, which can cause synthesis errors.
  }];
  let statistics = [
    Statistic<"numAnnotated", "num-annotated", "Number of modules annotated">
  ];
}


#endif // CIRCT_DIALECT_FIRRTL_PASSES_TD
