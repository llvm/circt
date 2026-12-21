//===- IRInterface.h - ArcRuntime internal API ----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Declares the runtime functions called from the MLIR model.
//
// This file defines the runtime's internal API. Changes to the internal API
// must be reflected in the lowering passes of the MLIR model.
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_ARC_RUNTIME_IRINTERFACE_H
#define CIRCT_DIALECT_ARC_RUNTIME_IRINTERFACE_H

// NOLINTBEGIN(readability-identifier-naming)

#ifndef ARC_IR_EXPORT
#ifndef ARC_RUNTIME_JIT_BIND

// Marco definition for the shipped version of the library:
// Symbols have to be visible to allow linking of the precompiled hardware
// model against the static or dynamic runtime library.

#ifdef _WIN32
#define ARC_IR_EXPORT extern "C" __declspec(dllexport)
#else
#define ARC_IR_EXPORT extern "C" __attribute__((visibility("default")))
#endif

#else // #ifndef ARC_RUNTIME_JIT_BIND

// Marco definition for the JIT runner version of the library:
// Symbols are deliberately hidden in the executable's symbol table and
// instead explicitly bound at runtime. This avoids issues due to linker GC
// and internalization.

#ifdef _WIN32
#define ARC_IR_EXPORT extern "C"
#else
#define ARC_IR_EXPORT extern "C" __attribute__((visibility("hidden")))
#endif

#endif // #ifndef ARC_RUNTIME_JIT_BIND
#endif // #ifndef ARC_IR_EXPORT

#include "circt/Dialect/Arc/Runtime/Common.h"

#include <stdint.h>

// Forward-declare.
namespace circt {
namespace arc {
namespace runtime {
struct FmtDescriptor;
} // namespace runtime
} // namespace arc
} // namespace circt

/// Allocate and initialize the state for a new instance of the given hardware
/// model.
///
/// This function must allocate an `ArcState` struct with at least
/// `model->numStateBytes` bytes provided for the `modelState` array.
/// It must return the pointer to the zero initialized model state which is
/// required to be 16-byte-aligned.
///
/// `args` is a zero terminated string containing implementation specific
/// options for the new instance or `null`.
ARC_IR_EXPORT uint8_t *
arcRuntimeIR_allocInstance(const ArcRuntimeModelInfo *model, const char *args);

/// Destroy and deallocate the state of a model instance.
///
/// This function is responsible for releasing all resources that previously
/// have been allocated by `arcRuntimeIR_allocInstance`.
ARC_IR_EXPORT void arcRuntimeIR_deleteInstance(uint8_t *modelState);

/// Run the model's initial procedures. See `arcRuntimeInitialize`.
ARC_IR_EXPORT uint64_t arcRuntimeIR_initialize(uint8_t *modelState);

/// Evaluate one step of the model. See `arcRuntimeEval`.
ARC_IR_EXPORT uint64_t arcRuntimeIR_eval(uint8_t *modelState);

/// Run the model until it terminates or goes quiescent. See `arcRuntimeRun`.
ARC_IR_EXPORT uint64_t arcRuntimeIR_run(uint8_t *modelState);

/// Run the model's final procedures. See `arcRuntimeFinalize`.
ARC_IR_EXPORT uint64_t arcRuntimeIR_finalize(uint8_t *modelState);

/// Terminate the simulation immediately with the given non-zero status.
///
/// If the simulation has already been terminated, the earlier status is kept.
/// Does not return. Control resumes in the runtime's lifecycle function that
/// is currently executing the model, which reports the termination status to
/// its caller. The model must not call this function outside of one of the
/// lifecycle functions, and no frame between the lifecycle function and the
/// call may hold state that needs destruction, since termination skips it.
ARC_IR_EXPORT [[noreturn]] void arcRuntimeIR_terminate(uint8_t *modelState,
                                                       uint64_t status);

/// Prints a formatted string to stdout.
///
/// `fmt` is an array of `FmtDescriptor` objects, ending in a descriptor with
/// action `Action_End`.
///
/// The values to format are passed as variadic arguments.
ARC_IR_EXPORT void
arcRuntimeIR_format(const circt::arc::runtime::FmtDescriptor *fmt, ...);

/// Prints a formatted string to the given stream.
///
/// `fmt` is an array of `FmtDescriptor` objects, ending in a descriptor with
/// action `Action_End`.
///
/// The values to format are passed as variadic arguments.
ARC_IR_EXPORT void
arcRuntimeIR_formatToStream(uint8_t *stream,
                            const circt::arc::runtime::FmtDescriptor *fmt, ...);

/// Return the standard output stream.
ARC_IR_EXPORT uint8_t *arcRuntimeIR_getStdoutStream();

/// Return the standard error stream.
ARC_IR_EXPORT uint8_t *arcRuntimeIR_getStderrStream();

/// Release the active trace buffer and request an empty new buffer.
///
/// Invoked by the model to signal that the currently active trace buffer,
/// referenced by `modelState->traceBuffer` is ready for processing and
/// contains `modelState->traceBufferSize` valid uint64_t words.
///
/// The runtime must return a pointer to a valid storage of at least
/// `traceBufferCapacity` x uint64_t size, which will become the new active
/// trace buffer.
ARC_IR_EXPORT uint64_t *arcRuntimeIR_swapTraceBuffer(const uint8_t *modelState);

// NOLINTEND(readability-identifier-naming)
#endif // CIRCT_DIALECT_ARC_RUNTIME_IRINTERFACE_H
