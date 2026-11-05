//===- FIRRTLStructure.td - Circuit and Module Ops ---------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This describes the FIRRTL Circuit and Module MLIR ops.
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_FIRRTL_FIRRTLSTRUCTURE_TD
#define CIRCT_DIALECT_FIRRTL_FIRRTLSTRUCTURE_TD

include "circt/Dialect/FIRRTL/FIRRTLAttributes.td"
include "circt/Dialect/FIRRTL/FIRRTLDialect.td"
include "circt/Dialect/FIRRTL/FIRRTLEnums.td"
include "circt/Dialect/FIRRTL/FIRRTLOpInterfaces.td"
include "circt/Dialect/HW/HWOpInterfaces.td"
include "circt/Dialect/HW/HWTypes.td"
include "circt/Types.td"
include "mlir/IR/OpAsmInterface.td"
include "mlir/IR/SymbolInterfaces.td"

def CircuitOp : FIRRTLOp<"circuit",
      [IsolatedFromAbove, SymbolTable, SingleBlock, NoTerminator,
       NoRegionArguments, InnerRefNamespace]> {
  let summary = "FIRRTL Circuit";
  let description = [{
    The "firrtl.circuit" operation represents an overall Verilog circuit,
    containing a list of modules.
  }];
  let arguments = (ins
    StrAttr:$name,
    DefaultValuedAttr<AnnotationArrayAttr, "{}">:$annotations,
    OptionalAttr<SymbolRefArrayAttr>:$enable_layers,
    OptionalAttr<SymbolRefArrayAttr>:$disable_layers,
    OptionalAttr<LayerSpecializationAttr>:$default_layer_specialization,
    OptionalAttr<ArrayAttr>:$select_inst_choice
  );
  let results = (outs);
  let regions = (region SizedRegion<1>:$body);

  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins "StringAttr":$name,
               CArg<"ArrayAttr","ArrayAttr()">:$annotations)>
  ];

  let extraClassDeclaration = [{
    OpBuilder getBodyBuilder() {
      assert(!getBody().empty() && "Unexpected empty 'body' region.");
      Block &bodyBlock = getBody().front();
      return OpBuilder::atBlockEnd(&bodyBlock);
    }

    /// Return body of this circuit.
    Block *getBodyBlock();
  }];

  let assemblyFormat = "$name `` custom<CircuitOpAttrs>(attr-dict) $body";
  let hasRegionVerifier = 1;
}

class FIRRTLModuleLike<string mnemonic, list<Trait> traits = []> :
  FIRRTLOp<mnemonic, traits # [
    IsolatedFromAbove, SymbolName, SymbolVisibility, Symbol,
    HasParent<"CircuitOp">,
    DeclareOpInterfaceMethods<FModuleLike>,
    DeclareOpInterfaceMethods<PortList>,
    DeclareOpInterfaceMethods<InstanceGraphModuleOpInterface>,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>,
    OpAsmOpInterface, InnerSymbolTable]> {

  /// Additional class definitions inside the module op.
  code extraModuleClassDefinition = [{}];
  code extraModuleClassDeclaration = [{}];

  let extraClassDeclaration = extraModuleClassDeclaration # [{
  }];

  let extraClassDefinition = extraModuleClassDefinition # [{

    size_t $cppClass::getNumPorts() {
      return getPortTypesAttr().size();
    }

    size_t $cppClass::getNumInputPorts() {
      size_t count = 0;
      for (size_t i = 0, e = getNumPorts(); i < e; ++i)
        if (getPortDirection(i) == Direction::In)
          ++count;
      return count;
    }

    size_t $cppClass::getNumOutputPorts() {
      size_t count = 0;
      for (size_t i = 0, e = getNumPorts(); i < e; ++i)
        if (getPortDirection(i) == Direction::Out)
          ++count;
      return count;
    }

    size_t $cppClass::getPortIdForInputId(size_t idx) {
      for (size_t i = 0, e = getNumPorts(); i < e; ++i)
        if (getPortDirection(i) == Direction::In) {
          if (!idx)
            return i;
          --idx;
        }
      assert(0 && "Out of bounds input port id");
      return ~0ULL;
    }

    size_t $cppClass::getPortIdForOutputId(size_t idx) {
      for (size_t i = 0, e = getNumPorts(); i < e; ++i)
        if (getPortDirection(i) == Direction::Out) {
          if (!idx)
            return i;
          --idx;
        }
      assert(0 && "Out of bounds input port id");
      return ~0ULL;
    }
  }];

}


def FModuleOp : FIRRTLModuleLike<"module", [SingleBlock, NoTerminator]> {
  let summary = "FIRRTL Module";
  let description = [{
    The "firrtl.module" operation represents a Verilog module, including a given
    name, a list of ports, and a body that represents the connections within
    the module.
  }];
  let arguments =
      (ins SymbolNameAttr:$sym_name, OptionalAttr<StrAttr>:$sym_visibility,
           ConventionAttr:$convention,
           DenseBoolArrayAttr:$portDirections,
           ArrayRefAttr:$portLocations,
           ArrayRefAttr:$portAnnotations,
           ArrayRefAttr:$portSymbols,
           ArrayRefAttr:$portNames,
           ArrayRefAttr:$portTypes,
           DefaultValuedAttr<AnnotationArrayAttr, "{}">:$annotations,
           DefaultValuedAttr<LayerArrayAttr, "{}">:$layers,
           DefaultValuedAttr<ArrayRefAttr, "{}">:$domainInfo
      );

  let results = (outs);
  let regions = (region SizedRegion<1>:$body);

  let skipDefaultBuilders = 1;
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let builders = [
    OpBuilder<(ins "StringAttr":$name, "ConventionAttr":$convention,
               "ArrayRef<PortInfo>":$ports,
               CArg<"ArrayAttr", "ArrayAttr()">:$annotations,
               CArg<"ArrayAttr", "ArrayAttr()">:$layers)>
  ];

  let extraModuleClassDeclaration = [{
    Block *getBodyBlock() { return &getBody().front(); }

    using iterator = Block::iterator;
    iterator begin() { return getBodyBlock()->begin(); }
    iterator end() { return getBodyBlock()->end(); }

    Block::BlockArgListType getArguments() {
      return getBodyBlock()->getArguments();
    }

    // Return the block argument for the port with the specified index.
    BlockArgument getArgument(size_t portNumber);

    OpBuilder getBodyBuilder() {
      assert(!getBody().empty() && "Unexpected empty 'body' region.");
      Block &bodyBlock = getBody().front();
      return OpBuilder::atBlockEnd(&bodyBlock);
    }

    void getAsmBlockArgumentNames(mlir::Region &region,
                                  mlir::OpAsmSetValueNameFn setNameFn);
  }];

}

def FExtModuleOp : FIRRTLModuleLike<"extmodule"> {
  let summary = "FIRRTL external module";
  let description = [{
    The "firrtl.extmodule" operation represents an external reference to a
    Verilog module, including a given name and a list of ports.

    The optional `sourceName` is the source-language class of the module, for
    debug info. It is set by `circt.DebugSourceNameAnnotation` and dropped by
    `firrtl-lower-intrinsics` when debug info is off.
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    OptionalAttr<StrAttr>:$defname,
    ParamDeclArrayAttr:$parameters, ConventionAttr:$convention,
    DenseBoolArrayAttr:$portDirections, ArrayRefAttr:$portLocations,
    ArrayRefAttr:$portAnnotations, ArrayRefAttr:$portSymbols,
    ArrayRefAttr:$portNames, ArrayRefAttr:$portTypes,
    LayerArrayAttr:$knownLayers,
    DefaultValuedAttr<AnnotationArrayAttr, "{}">:$annotations,
    DefaultValuedAttr<LayerArrayAttr, "{}">:$layers,
    DefaultValuedAttr<ArrayRefAttr, "{}">:$domainInfo,
    DefaultValuedAttr<ArrayAttr, "{}">:$externalRequirements,
    OptionalAttr<StrAttr>:$sourceName);
  let results = (outs);
  let regions = (region AnyRegion:$body);

  let skipDefaultBuilders = 1;
  let builders = [OpBuilder<(ins "StringAttr":$name,
      "ConventionAttr":$convention, "ArrayRef<PortInfo>":$ports,
      "ArrayAttr":$knownLayers, CArg<"StringRef", "StringRef()">:$defnamAttr,
      CArg<"ArrayAttr", "ArrayAttr()">:$annotations,
      CArg<"ArrayAttr", "ArrayAttr()">:$parameters,
      CArg<"ArrayAttr", "ArrayAttr()">:$layers,
      CArg<"ArrayAttr", "ArrayAttr()">:$externalRequirements)>];

  let extraModuleClassDeclaration = [{
    void getAsmBlockArgumentNames(mlir::Region &region,
                                  mlir::OpAsmSetValueNameFn setNameFn);
    StringAttr getExtModuleNameAttr();
    StringRef getExtModuleName();
  }];

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def FIntModuleOp : FIRRTLModuleLike<"intmodule"> {
  let summary = "FIRRTL intrinsic module";
  let description = [{
    The "firrtl.intmodule" operation represents a compiler intrinsic.
  }];
  let arguments =
      (ins SymbolNameAttr:$sym_name, OptionalAttr<StrAttr>:$sym_visibility,
           StrAttr:$intrinsic,
           ParamDeclArrayAttr:$parameters,
           DenseBoolArrayAttr:$portDirections,
           ArrayRefAttr:$portLocations,
           ArrayRefAttr:$portAnnotations,
           ArrayRefAttr:$portSymbols,
           ArrayRefAttr:$portNames,
           ArrayRefAttr:$portTypes,
           DefaultValuedAttr<AnnotationArrayAttr, "ArrayAttr()">:$annotations,
           DefaultValuedAttr<LayerArrayAttr, "{}">:$layers,
           DefaultValuedAttr<ArrayRefAttr, "{}">:$domainInfo
      );
  let results = (outs);
  let regions = (region AnyRegion:$body);

  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins "StringAttr":$name,
                      "ArrayRef<PortInfo>":$ports,
                      "StringRef":$intrinsicNameStr,
                      CArg<"ArrayAttr", "ArrayAttr()">:$annotations,
                      CArg<"ArrayAttr", "ArrayAttr()">:$parameters,
                      CArg<"ArrayAttr", "ArrayAttr()">:$layers)>
  ];

  let extraModuleClassDeclaration = [{
    void getAsmBlockArgumentNames(mlir::Region &region,
                                  mlir::OpAsmSetValueNameFn setNameFn);
  }];

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def FMemModuleOp : FIRRTLModuleLike<"memmodule"> {
  let summary = "FIRRTL Generated Memory Module";
  let description = [{
    The "firrtl.memmodule" operation represents an external reference to a
    memory module. See the "firrtl.mem" op for a deeper explantation of the
    parameters.

    A "firrtl.mem" operation is typically lowered to this operation when they
    are not directly lowered to registers by the compiler.
  }];
  let arguments =
      (ins SymbolNameAttr:$sym_name, OptionalAttr<StrAttr>:$sym_visibility,
           UI32Attr:$numReadPorts, UI32Attr:$numWritePorts,
           UI32Attr:$numReadWritePorts, UI32Attr:$dataWidth, UI32Attr:$maskBits,
           UI32Attr:$readLatency, UI32Attr:$writeLatency, UI64Attr:$depth,
           ArrayAttr:$extraPorts,
           DenseBoolArrayAttr:$portDirections,
           ArrayRefAttr:$portLocations,
           ArrayRefAttr:$portAnnotations,
           ArrayRefAttr:$portSymbols,
           ArrayRefAttr:$portNames,
           ArrayRefAttr:$portTypes,
           DefaultValuedAttr<RUWBehaviorAttr,
             "firrtl::RUWBehavior::Undefined">:$ruw,
           AnnotationArrayAttr:$annotations,
           DefaultValuedAttr<LayerArrayAttr, "{}">:$layers,
           DefaultValuedAttr<ArrayRefAttr, "{}">:$domainInfo
      );

  let results = (outs);
  let regions = (region AnyRegion:$body);

  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins "StringAttr":$name, "ArrayRef<PortInfo>":$ports,
                   "uint32_t":$numReadPorts,  "uint32_t":$numWritePorts,
                   "uint32_t":$numReadWritePorts, "uint32_t":$dataWidth,
                   "uint32_t":$maskBits, "uint32_t":$readLatency,
                   "uint32_t":$writeLatency, "uint64_t":$depth,
                   CArg<"firrtl::RUWBehavior",
                    "firrtl::RUWBehavior::Undefined">:$ruw,
                   CArg<"ArrayAttr", "ArrayAttr()">:$annotations,
                   CArg<"ArrayAttr", "ArrayAttr()">:$layers)>
  ];

  let extraModuleClassDeclaration = [{
    /// Return true if this memory has a mask.
    bool isMasked() { return getMaskBits() > 1; }
    void getAsmBlockArgumentNames(mlir::Region &region,
                                  mlir::OpAsmSetValueNameFn setNameFn);
  }];

  let hasCustomAssemblyFormat = 1;
}

def ClassOp : FIRRTLModuleLike<"class", [
  SingleBlock, NoTerminator,
  DeclareOpInterfaceMethods<FModuleLike, [
    // Class Ops do not support port annotations or enabled layers.
    // Override these methods to return an empty array attr.
    "getPortAnnotationsAttr",
    "getLayersAttr"]>,
  DeclareOpInterfaceMethods<ClassLike>,
  DeclareOpInterfaceMethods<Symbol, ["canDiscardOnUseEmpty"]>]> {
  let summary = "FIRRTL Class";
  let description = [{
    The "firrtl.class" operation defines a class of property-only objects,
    including a given name, a list of ports, and a body that represents the
    connections within the class.

    A class may only have property ports, and its body may only be ops that act
    on properties, such as propassign ops.

    The `linkonce_odr` attribute marks public classes whose same-named
    definitions must all be marked and equivalent, including referenced symbols.
    This linking contract allows the OM linker to choose any definition without
    checking equivalence. Violations may cause errors.
  }];
  let arguments = (ins SymbolNameAttr:$sym_name,
                       OptionalAttr<StrAttr>:$sym_visibility,
                       DenseBoolArrayAttr:$portDirections,
                       ArrayRefAttr:$portNames, ArrayRefAttr:$portTypes,
                       ArrayRefAttr:$portSymbols, ArrayRefAttr:$portLocations,
                       DefaultValuedAttr<ArrayRefAttr, "{}">:$domainInfo,
                       UnitAttr:$linkonce_odr);
  let results = (outs);
  let regions = (region SizedRegion<1>:$body);

  let skipDefaultBuilders = 1;
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let builders = [
    OpBuilder<(ins
      "StringAttr":$name,
      "ArrayRef<PortInfo>":$ports)>,
    // This builds a ClassOp, with the specified fieldNames and fieldTypes as
    // ports. The output property is set from the input property port.
    OpBuilder<(ins
      "Twine":$name,
      "mlir::ArrayRef<mlir::StringRef>":$fieldNames,
      "mlir::ArrayRef<mlir::Type>":$fieldTypes)>
    ];

  let extraModuleClassDeclaration = [{
    Block *getBodyBlock() { return &getBody().front(); }

    ClassOp static buildSimpleClassOp(
      mlir::OpBuilder &odsBuilder, mlir::Location loc, mlir::Twine name,
      mlir::ArrayRef<mlir::StringRef> fieldNames,
      mlir::ArrayRef<mlir::Type> fieldTypes);

    using iterator = Block::iterator;
    iterator begin() { return getBodyBlock()->begin(); }
    iterator end() { return getBodyBlock()->end(); }

    Block::BlockArgListType getArguments() {
      return getBodyBlock()->getArguments();
    }

    // Return the block argument for the port with the specified index.
    BlockArgument getArgument(size_t portNumber);

    OpBuilder getBodyBuilder() {
      assert(!getBody().empty() && "Unexpected empty 'body' region.");
      Block &bodyBlock = getBody().front();
      return OpBuilder::atBlockEnd(&bodyBlock);
    }

    void getAsmBlockArgumentNames(mlir::Region &region,
                                  mlir::OpAsmSetValueNameFn setNameFn);
  }];
  let extraModuleClassDefinition = [{
    StringAttr $cppClass::getNameAttr() { return getSymNameAttr(); }

    SymbolTable::Visibility $cppClass::getVisibility() {
      return OpTrait::SymbolVisibility<$cppClass>::getVisibility();
    }

    void $cppClass::setVisibility(SymbolTable::Visibility visibility) {
      OpTrait::SymbolVisibility<$cppClass>::setVisibility(visibility);
    }
  }];
}

def ExtClassOp : FIRRTLModuleLike<"extclass", [
  DeclareOpInterfaceMethods<FModuleLike, [
    // ExtClassOps do not support port annotations or enabled layers.
    // Override these methods to return an empty array attr.
    "getPortAnnotationsAttr",
    "getLayersAttr"]>,
  DeclareOpInterfaceMethods<ClassLike>,
  DeclareOpInterfaceMethods<Symbol, ["canDiscardOnUseEmpty"]>]> {
  let summary = "FIRRTL external class";
  let description = [{
    The "firrtl.extclass" operation represents a reference to an external
    firrtl class, and includes a given name, as well as a list of ports.
    Just as usual firrtl.class definitions, An ext.class may only have property
    ports.

    example:
    ```mlir
    firrtl.extclass @MyImportedClass(in in_str: !firrtl.string, out out_str: !firrtl.string)
    ```
  }];
  let arguments = (ins SymbolNameAttr:$sym_name,
                       OptionalAttr<StrAttr>:$sym_visibility,
                       DenseBoolArrayAttr:$portDirections,
                       ArrayRefAttr:$portNames, ArrayRefAttr:$portTypes,
                       ArrayRefAttr:$portSymbols, ArrayRefAttr:$portLocations,
                       DefaultValuedAttr<ArrayRefAttr, "{}">:$domainInfo);
  let results = (outs);
  let regions = (region AnyRegion:$body);
  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins
      "StringAttr":$name,
      "ArrayRef<PortInfo>":$ports
    )>
  ];
  let extraModuleClassDeclaration = [{
    void getAsmBlockArgumentNames(mlir::Region &region,
                                  mlir::OpAsmSetValueNameFn setNameFn);

  }];

  let extraModuleClassDefinition = [{
    StringAttr $cppClass::getNameAttr() { return getSymNameAttr(); }

    SymbolTable::Visibility $cppClass::getVisibility() {
      return OpTrait::SymbolVisibility<$cppClass>::getVisibility();
    }

    void $cppClass::setVisibility(SymbolTable::Visibility visibility) {
      OpTrait::SymbolVisibility<$cppClass>::setVisibility(visibility);
    }
  }];
  let hasCustomAssemblyFormat = 1;
}

def LayerOp : FIRRTLOp<
  "layer",
  [IsolatedFromAbove, SymbolName, SymbolVisibility, Symbol, SymbolTable,
   SingleBlock, NoTerminator,
   ParentOneOf<["firrtl::CircuitOp", "firrtl::LayerOp"]>]
> {
  let summary = "A layer definition";
  let description = [{
    The `firrtl.layer` operation defines a layer and a lowering convention for
    that layer.  Layers are a feature of FIRRTL that add verification or
    debugging code to an existing module at runtime.

    A `firrtl.layer` operation only defines the layer and any layers nested
    under it.  Functionality is added to modules using the `firrtl.group`
    operation.
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    LayerConventionAttr:$convention);
  let results = (outs);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = [{
    $sym_name $convention attr-dict-with-keyword $body
  }];
}

def OptionOp : FIRRTLOp<"option", [
    IsolatedFromAbove,
    SymbolName, SymbolVisibility, Symbol,
    SymbolTable,
    NoTerminator,
    HasParent<"firrtl::CircuitOp">
]> {
  let summary = "An option group definition";
  let description = [{
    The `firrtl.option` operation defines a specializable parameter with a
    known set of values, represented by the `firrtl.option_case` operations
    nested underneath.

    Operations which support specialization reference the option and its
    cases to define the specializations they support.

    Example:
    ```mlir

    firrtl.circuit {
      firrtl.option @Target {
        firrtl.option_case @FPGA
        firrtl.option_case @ASIC
      }
    }
    ```
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility);
  let results = (outs);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = [{
    $sym_name attr-dict-with-keyword $body
  }];
}

def OptionCaseOp : FIRRTLOp<
  "option_case", [SymbolName, SymbolVisibility, Symbol,
                  HasParent<"firrtl::OptionOp">,
                  DeclareOpInterfaceMethods<SymbolUserOpInterface>]
> {
  let summary = "A configuration option value definition";
  let description = [{
    `firrtl.option_case` defines an acceptable value to be provided for an
    option. Ops reference it to define their behavior when this case is active.

    The `case_macro` attribute stores the macro symbol used in generated Verilog
    to guard code for this option case (e.g., `__option__Platform_FPGA`).
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    OptionalAttr<FlatSymbolRefAttr>:$case_macro);
  let results = (outs);
  let assemblyFormat = [{
    $sym_name attr-dict
  }];

  let builders = [
    OpBuilder<(ins "StringRef":$sym_name), [{
      build($_builder, $_state, $_builder.getStringAttr(sym_name),
            /*sym_visibility=*/{}, nullptr);
    }]>
  ];
}

def FormalOp : FIRRTLOp<"formal", [
  HasParent<"firrtl::CircuitOp">,
  SymbolName, SymbolVisibility, Symbol,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Define a formal unit test";
  let description = [{
    The `firrtl.formal` operation defines a formal verification unit test. The
    op defines a unique symbol name that can be used to refer to it. The design
    to be tested and any necessary test harness is defined by the separate
    `firrtl.module` op referenced by `moduleName`. Additional parameters may be
    specified for the unit test. Input ports of the target module are considered
    to be symbolic values during the test; output ports are ignored.

    This operation may be used to mark unit tests in a FIRRTL design, which
    other tools may later pick up and run automatically. It is intended to lower
    to the `verif.formal` operation. See `verif.formal` for more details.

    Example:
    ```mlir
    firrtl.module @MyTest(in %a: !firrtl.uint<42>) {}
    firrtl.formal @myTestA, @MyTest {bound = 42}
    firrtl.formal @myTestB, @MyTest {mode = "induction", userAttr = 9001}
    ```
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    FlatSymbolRefAttr:$moduleName,
    DictionaryAttr:$parameters
  );
  let assemblyFormat = [{
    $sym_name `,` $moduleName $parameters attr-dict-with-keyword
  }];
}

def SimulationOp : FIRRTLOp<"simulation", [
  HasParent<"firrtl::CircuitOp">,
  SymbolName, SymbolVisibility, Symbol,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Define a simulation unit test";
  let description = [{
    The `firrtl.simulation` operation defines a simulation unit test. The op
    defines a unique symbol name that can be used to refer to it. The design to
    be tested and any necessary test harness is defined by the separate
    `firrtl.module` op referenced by `moduleName`. Additional parameters may be
    specified for the unit test. The target module's first four ports must be:

    ```mlir
    (
      in %clock: !firrtl.clock,
      in %init: !firrtl.uint<1>,
      out %done: !firrtl.uint<1>,
      out %success: !firrtl.uint<1>
    )
    ```

    Any additional ports (index 4 and beyond) may only be property types and
    are ignored.

    This operation may be used to mark unit tests in a FIRRTL design, which
    other tools may later pick up and run automatically. It is intended to lower
    to the `verif.simulation` operation. See `verif.simulation` for more
    details.

    Example:
    ```mlir
    firrtl.extmodule @MyTest(
      in clock: !firrtl.clock,
      in init: !firrtl.uint<1>,
      out done: !firrtl.uint<1>,
      out success: !firrtl.uint<1>
    )
    firrtl.simulation @myTestA, @MyTest {bound = 1000}
    firrtl.simulation @myTestB, @MyTest {asserts = "error", userAttr = 9001}
    ```
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    FlatSymbolRefAttr:$moduleName,
    DictionaryAttr:$parameters
  );
  let assemblyFormat = [{
    $sym_name `,` $moduleName $parameters attr-dict-with-keyword
  }];
}

def DomainOp : FIRRTLOp<"domain", [
  SymbolName, SymbolVisibility, Symbol,
  HasParent<"firrtl::CircuitOp">
]> {
  let summary = "Define a domain type";
  let description = [{
    A `firrtl.domain` operation defines a type of domain that exists in this
    circuit.  E.g., this can be used to declare a `ClockDomain` type when
    modeling clocks in FIRRTL Dialect.
  }];
  let arguments = (
    ins SymbolNameAttr:$sym_name, OptionalAttr<StrAttr>:$sym_visibility,
        DefaultValuedAttr<DomainFieldArrayAttr, "{}">:$fields
  );
  let results = (outs);
  let assemblyFormat = [{
    $sym_name ( $fields^ )? attr-dict-with-keyword
  }];
  let hasVerifier = 1;
}

#endif // CIRCT_DIALECT_FIRRTL_FIRRTLSTRUCTURE_TD
