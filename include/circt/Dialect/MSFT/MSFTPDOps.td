//===- MSFTPDOps.td - MSFT physical design operations ------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_MSFT_MSFTPDOPS_TD
#define CIRCT_DIALECT_MSFT_MSFTPDOPS_TD

include "circt/Dialect/MSFT/MSFTDialect.td"
include "circt/Dialect/MSFT/MSFTAttributes.td"
include "circt/Dialect/MSFT/MSFTOpInterfaces.td"
include "mlir/IR/SymbolInterfaces.td"
include "circt/Dialect/HW/HWAttributesNaming.td"
include "circt/Dialect/HW/HWOpInterfaces.td"
include "circt/Dialect/HW/HWTypes.td"

def DeclPhysicalRegionOp : MSFTOp<"physical_region",
    [SymbolName, SymbolVisibility, Symbol, HasParent<"mlir::ModuleOp">]> {
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    PhysicalBoundsArray:$bounds
  );

  let assemblyFormat = [{
    $sym_name `,` $bounds attr-dict
  }];
}

def PDPhysLocationOp : MSFTOp<"pd.location",
      [DeclareOpInterfaceMethods<UnaryDynInstDataOpInterface>]> {
  let summary = "Specify a location for an instance";
  let description = [{
    Used to specify a specific location on an FPGA to place a dynamic instance.
    Supports specifying the location of a subpath for extern modules and device
    primitives. Intended to live as a child of `instance.dynamic` initially
    without the `ref` field. The dynamic instance lowering will fill in `ref`
    with the symol of the `hw.hierpath` op corresponding to the lowered dynamic
    instance.
  }];
  let arguments = (ins PhysLocation:$loc,
                       OptionalAttr<StrAttr>:$subPath,
                       OptionalAttr<FlatSymbolRefAttr>:$ref);
  let assemblyFormat = [{
    ($ref^)? custom<PhysLoc>($loc) (`path` `:` $subPath^)? attr-dict
  }];

  let extraClassDeclaration = [{
    Operation* getTopModule(circt::hw::HWSymbolCache &symCache) {
      return getHierPathTopModule(getOperation()->getLoc(), symCache, getPathSym());
    }
  }];
}

def PDRegPhysLocationOp : MSFTOp<"pd.reg_location",
      [DeclareOpInterfaceMethods<UnaryDynInstDataOpInterface>]> {
  let summary = "Specify register locations";
  let description = [{
    A version of "PDPhysLocationOp" specialized for registers, which have one
    location per bit.
  }];
  let arguments = (ins LocationVector:$locs,
                       OptionalAttr<FlatSymbolRefAttr>:$ref);
  let assemblyFormat = [{
    (`ref` $ref^)? custom<ListOptionalRegLocList>($locs) attr-dict
  }];

  let extraClassDeclaration = [{
    Operation* getTopModule(circt::hw::HWSymbolCache &symCache) {
      return getHierPathTopModule(getOperation()->getLoc(), symCache, getPathSym());
    }
  }];
}

def PDMulticycleOp : MSFTOp<"pd.multicycle",
    [DeclareOpInterfaceMethods<DynInstDataOpInterface>]> {
  let summary = "Specify a multicycle constraint";
  let description = [{
    Specifies a multicycle constraint in between two registers.
    `source` and `dest` symbols reference `HierPathOp` symbols denoting the
    exact registers in the instance hierarchy to which the constraint applies.
  }];
  let arguments = (ins
    FlatSymbolRefAttr:$source,
    FlatSymbolRefAttr:$dest,
    ConfinedAttr<I32Attr, [IntMinValue<1>]>:$cycles
  );
  let assemblyFormat = [{
    $cycles $source `->` $dest attr-dict
  }];
}

def PDPhysRegionOp : MSFTOp<"pd.physregion",
      [DeclareOpInterfaceMethods<UnaryDynInstDataOpInterface>]> {
  let summary = "Specify a physical region for an instance";
  let description = [{
    Annotate a particular entity within an op with the region of the devices
    on an FPGA to which it should mapped. The physRegionRef must refer to a
    DeclPhysicalRegion operation.
  }];
  let arguments = (ins FlatSymbolRefAttr:$physRegionRef,
                       OptionalAttr<StrAttr>:$subPath,
                       OptionalAttr<FlatSymbolRefAttr>:$ref);
  let assemblyFormat = [{
    ($ref^)? $physRegionRef (`path` `:` $subPath^)? attr-dict
  }];

  let extraClassDeclaration = [{
    Operation* getTopModule(circt::hw::HWSymbolCache &symCache) {
      return getHierPathTopModule(getOperation()->getLoc(), symCache, getPathSym());
    }
  }];
}

def InstanceHierarchyOp : MSFTOp<"instance.hierarchy",
                                 [HasParent<"mlir::ModuleOp">, NoTerminator]> {
  let summary = "The root of an instance hierarchy";
  let description = [{
    Models the "root" / "top" of an instance hierarchy. `DynamicInstanceOp`s
    must be contained by this op. Specifies the top module and (optionally) an
    "instance" name in the case where there are multiple instances of a
    particular module in a design. (As is often the case where one isn't
    producing the design's "top" module but a subdesign.)
  }];

  let arguments = (ins FlatSymbolRefAttr:$topModuleRef,
                       OptionalAttr<StrAttr>:$instName);
  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = [{
    $topModuleRef ($instName^)? $body attr-dict
  }];
}

def DynamicInstanceOp : MSFTOp<"instance.dynamic",
                               [ParentOneOf<["circt::msft::InstanceHierarchyOp",
                                             "circt::msft::DynamicInstanceOp"]>,
                                NoTerminator,
                                DeclareOpInterfaceMethods<
                                    InnerRefUserOpInterface>]> {

  let summary = "A module instance in the instance hierarchy";
  let description = [{
    Represents an instance (as in instance in the instance hierarchy) referred
    to henceforth as a dynamic instance. Specified with a path through the
    instance hierarchy (which in the future will be replaced with an AppID).
    Lowers to a `hw.hierpath` but unlike a global ref, does not require all of
    the ops participating in the hierpath to contain a back pointer attribute.
    Allows users to efficiently add placements to a large number of dynamic
    instances which happen to map to a small number of static instances by
    bulk-adding the necessary `hw.hierpath` attributes.

    During the lowering, moves the operations in the body to the top level and
    gives them the symbol of the hierpath which was created to replace the
    dynamic instance.
  }];
  let arguments = (ins InnerRefAttr:$instanceRef);
  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = [{
    custom<ImplicitInnerRef>($instanceRef) $body attr-dict
  }];

  let extraClassDeclaration = [{
    ::mlir::ArrayAttr getPath();
  }];
}

def DynamicInstanceVerbatimAttrOp : MSFTOp<
    "instance.verb_attr", [
      DeclareOpInterfaceMethods<UnaryDynInstDataOpInterface>]> {
  let summary = "Specify an arbitrary attribute attached to a dynamic instance";
  let description = [{
    Allows a user to specify a custom attribute name and value which is attached
    to a dynamic instance.

    For Quartus tcl, translates to:
      set_instance_assignment -name $name $value -to $parent|<instance_path>
  }];

  let arguments = (ins StrAttr:$name, StrAttr:$value,
                       OptionalAttr<StrAttr>:$subPath,
                       OptionalAttr<FlatSymbolRefAttr>:$ref);
  let assemblyFormat = [{
    ($ref^)? `name` `:` $name `value` `:` $value (`path` `:` $subPath^)? attr-dict
  }];

  let extraClassDeclaration = [{
    Operation* getTopModule(circt::hw::HWSymbolCache &symCache) {
      return getHierPathTopModule(getOperation()->getLoc(), symCache, getPathSym());
    }
  }];
}

#endif // CIRCT_DIALECT_MSFT_MSFTPDOPS_TD
