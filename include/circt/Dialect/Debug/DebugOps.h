//===- DebugOps.h - Debug dialect operations ====----------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_DEBUG_DEBUGOPS_H
#define CIRCT_DIALECT_DEBUG_DEBUGOPS_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "circt/Dialect/Debug/DebugDialect.h"
#include "circt/Dialect/Debug/DebugTypes.h"

// Operation definitions generated from `Debug.td`
#define GET_OP_CLASSES
#include "circt/Dialect/Debug/Debug.h.inc"

namespace circt::debug {

/// Parse an optional `scope` clause and append its operand if present.
mlir::ParseResult
parseOptionalScope(mlir::OpAsmParser &parser,
                   llvm::SmallVectorImpl<mlir::Value> &operands);

/// Set an implicit scope and return whether the op has a scope operand.
bool setImplicitScope(mlir::Operation *op, mlir::Value scope);

/// Shared by the copies of a scope split across modules during extraction.
inline constexpr llvm::StringLiteral scopeIdAttrName = "dbg.scopeId";

/// Reunite copies of a scope brought into the same block by inlining.
void mergeScopeCopies(mlir::Block &block);

} // namespace circt::debug

#endif // CIRCT_DIALECT_DEBUG_DEBUGOPS_H
