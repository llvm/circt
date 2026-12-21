//===- SimDialect.td - Sim dialect definition --------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This contains the Sim dialect definition to be included in other files.
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_SIM_SIMDIALECT
#define CIRCT_DIALECT_SIM_SIMDIALECT

include "mlir/IR/DialectBase.td"

def SimDialect : Dialect {
  let useDefaultOperationRegistration = 1;
  let hasInitializer = 1;
  // TODO: Migrate custom assembly formats to prop-dict.
  let useStrictPropertiesInAssemblyFormat = 0;
  let name = "sim";
  let cppNamespace = "::circt::sim";

  let summary = "Types and operations for the `sim` dialect";
  let description = [{
    The `sim` dialect is intented to model simulator-specific operations.
  }];

  let dependentDialects = [
    "circt::hw::HWDialect",
    "circt::seq::SeqDialect"
  ];

  let useDefaultAttributePrinterParser = 0;
  let useDefaultTypePrinterParser = 1;
  let hasConstantMaterializer = 1;

  let extraClassDeclaration = [{
    /// Register all Sim types.
    void registerTypes();
  }];

}

#endif // CIRCT_DIALECT_SIM_SIMDIALECT
