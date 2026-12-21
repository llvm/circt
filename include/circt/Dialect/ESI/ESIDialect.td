//===- ESIDialect.td - ESI dialect definition --------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_ESI_DIALECT_TD
#define CIRCT_DIALECT_ESI_DIALECT_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/OpBase.td"

include "mlir/Interfaces/SideEffectInterfaces.td"

def ESI_Dialect : Dialect {
  let useDefaultOperationRegistration = 1;
  let hasInitializer = 1;
  // TODO: Migrate custom assembly formats to prop-dict.
  let useStrictPropertiesInAssemblyFormat = 0;
  let name = "esi";
  let cppNamespace = "::circt::esi";

  let hasConstantMaterializer = 1;
  let useDefaultTypePrinterParser = 1;
  let useDefaultAttributePrinterParser = 1;

  let extraClassDeclaration = [{
    /// Register all ESI attributes.
    void registerAttributes();
    /// Register all ESI types.
    void registerTypes();
  }];

  let dependentDialects = [
    "circt::seq::SeqDialect", "circt::hw::HWDialect", "circt::sv::SVDialect",
    "circt::comb::CombDialect"
  ];
}

class ESI_Op<string mnemonic, list<Trait> traits = []> :
    Op<ESI_Dialect, mnemonic, traits>;

/// Marks an ESI op that legitimately operates on ESI types (e.g. data windows),
/// which indicates that it must be lowered after the channels.
def OperatesOnESITypes : NativeOpTrait<"OperatesOnESITypes"> {
  let cppNamespace = "::circt::esi";
}

// Divide ESI ops into abstract and physical. Abstract ops are ones which
// need to be lowered to physical ops before they get lowered further (into
// HW). The abstract to physical lowering may not be fully constrained -- this
// is where decisions will have to be made concerning implementations. Physical
// ops are generally trivial to lower to HW -- they represent concrete
// constructs with no decisions left to be made.
class ESI_Abstract_Op<string mnemonic, list<Trait> traits = []> :
    ESI_Op<mnemonic, traits>;
class ESI_Physical_Op<string mnemonic, list<Trait> traits = []> :
    ESI_Op<mnemonic, traits>;

class ESI_Type<string name, list<Trait> traits = []> :
    TypeDef<ESI_Dialect, name, traits> { }

class ESI_Attr<string name, list<Trait> traits = [],
                string baseCppClass = "::mlir::Attribute">
    : AttrDef<ESI_Dialect, name, traits, baseCppClass> {
  let mnemonic = ?;
}

#endif // CIRCT_DIALECT_ESI_DIALECT_TD
