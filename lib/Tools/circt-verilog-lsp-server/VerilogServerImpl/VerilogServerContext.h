//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the VerilogServer class, which is responsible for
// managing the state of the Verilog server. VerilogServer keeps track of the
// contents of all open text documents, and each document has a slang
// compilation result.
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CIRCT_TOOLS_CIRCT_VERILOG_LSP_SERVER_VERILOGSERVERCONTEXT_H_
#define LIB_CIRCT_TOOLS_CIRCT_VERILOG_LSP_SERVER_VERILOGSERVERCONTEXT_H_

#include "slang/driver/Driver.h"
#include "slang/util/ThreadPool.h"

#include <memory>

namespace circt {
namespace lsp {

struct VerilogServerOptions;

// A global context carried around by the server.
struct VerilogServerContext {
  VerilogServerContext(const circt::lsp::VerilogServerOptions &options)
      : options(options) {}
  const circt::lsp::VerilogServerOptions &options;

  /// Let `driver` parse with the server's Slang threads. Slang parses on
  /// several threads only for projects of four or more files.
  void configureThreads(slang::driver::Driver &driver) {
#if defined(SLANG_USE_THREADS)
    driver.threadPool = threadPool;
#else
    // Without thread support, Slang's thread pool is a stub that throws when
    // used.
    driver.options.numThreads = 1;
#endif
  }

private:
#if defined(SLANG_USE_THREADS)
  /// One pool for the whole server. A driver is made for every parse, and a
  /// pool of its own would start and join its threads each time.
  std::shared_ptr<slang::ThreadPool> threadPool =
      std::make_shared<slang::ThreadPool>();
#endif
};
} // namespace lsp
} // namespace circt

#endif
