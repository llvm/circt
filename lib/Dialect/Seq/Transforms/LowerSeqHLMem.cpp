//===- LowerSeqHLMem.cpp - seq.hlmem lowering -----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass pattern matches lowering patterns on seq.hlmem ops and referencing
// ports.
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/SV/SVAttributes.h"
#include "circt/Dialect/SV/SVOps.h"
#include "circt/Dialect/Seq/SeqOps.h"
#include "circt/Dialect/Seq/SeqPasses.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/TypeSwitch.h"

namespace circt {
namespace seq {
#define GEN_PASS_DEF_LOWERSEQHLMEM
#include "circt/Dialect/Seq/SeqPasses.h.inc"
} // namespace seq
} // namespace circt

using namespace circt;
using namespace seq;

namespace {

struct SimpleBehavioralMemoryLowering
    : public OpConversionPattern<seq::HLMemOp> {
  // A simple behavioral SV implementation of a HLMemOp. This is intended as a
  // fall-back pattern if any other higher benefit/target-specific patterns
  // failed to match.
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(seq::HLMemOp mem, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {

    // Only support unidimensional memories.
    auto memType = mem.getMemType();
    if (memType.getShape().size() != 1)
      return rewriter.notifyMatchFailure(
          mem, "only unidimensional memories are supported");
    auto size = memType.getShape()[0];

    // Gather up the referencing ops.
    llvm::SmallVector<seq::ReadPortOp> readOps;
    llvm::SmallVector<seq::WritePortOp> writeOps;
    for (auto *user : mem.getHandle().getUsers()) {
      auto res = llvm::TypeSwitch<Operation *, LogicalResult>(user)
                     .Case([&](seq::ReadPortOp op) {
                       readOps.push_back(op);
                       return success();
                     })
                     .Case([&](seq::WritePortOp op) {
                       writeOps.push_back(op);
                       return success();
                     })
                     .Default([&](Operation *op) { return failure(); });
      if (failed(res))
        return rewriter.notifyMatchFailure(user, "unsupported port type");
    }

    auto clk = mem.getClk();
    auto rst = mem.getRst();
    auto memName = mem.getName();

    // Create the SV memory. Its declaration takes the memory's SV attributes,
    // e.g. a synthesis tool's directive for how to implement it.
    hw::UnpackedArrayType memArrType =
        hw::UnpackedArrayType::get(memType.getElementType(), size);
    auto svMemOp = sv::VarOp::create(rewriter, mem.getLoc(), memArrType,
                                     mem.getNameAttr());
    sv::setSVAttributes(svMemOp, sv::getSVAttributes(mem));
    Value svMem = svMemOp.getResult();

    // Create write ports by gathering up the write port inputs and
    // materializing the writes inside a single always ff block.
    struct WriteTuple {
      Location loc;
      Value addr;
      Value data;
      Value en;
    };
    llvm::SmallVector<WriteTuple> writeTuples;
    for (auto writeOp : writeOps) {
      if (writeOp.getLatency() != 1)
        return rewriter.notifyMatchFailure(
            writeOp, "only supports write ports with latency == 1");
      auto addr = writeOp.getAddresses()[0];
      auto data = writeOp.getInData();
      auto en = writeOp.getWrEn();
      writeTuples.push_back({writeOp.getLoc(), addr, data, en});
      rewriter.eraseOp(writeOp);
    }

    auto hwClk = seq::FromClockOp::create(rewriter, clk.getLoc(), clk);
    sv::AlwaysFFOp::create(
        rewriter, mem.getLoc(), sv::EventControl::AtPosEdge, hwClk,
        sv::ResetType::SyncReset, sv::EventControl::AtPosEdge, rst, [&] {
          for (auto [loc, address, data, en] : writeTuples) {
            Value a = address, d = data; // So the lambda can capture.
            Location l = loc;
            // Perform write upon write enable being high.
            sv::IfOp::create(rewriter, loc, en, [&] {
              Value memLoc =
                  sv::ArrayIndexInOutOp::create(rewriter, l, svMem, a);
              sv::PAssignOp::create(rewriter, l, memLoc, d);
            });
          }
        });

    // Create read ports. When latency > 1, we perform the read 1 cycle before
    // the latency deadline, and register the read output. By doing so, we avoid
    // start a critical path right after the combinational read. The read enable
    // is delayed with the address and enables the read data register, so the
    // read data holds between reads.
    // TODO: When latency > 2, and assuming that the exact read time is flexible
    // within the latency window, we could decide on whether to buffer the read
    // data or the read address more, based on which is narrower (saving area).
    for (auto [ri, readOp] : llvm::enumerate(readOps)) {
      rewriter.setInsertionPointAfter(readOp);
      auto loc = readOp.getLoc();

      auto readAddress = readOp.getAddresses()[0];
      Value readEn = readOp.getRdEn();
      if (readEn && matchPattern(readEn, mlir::m_One()))
        readEn = {};
      unsigned latency = readOp.getLatency();
      unsigned addressDelayCycles = latency - 1;
      if (latency > 0) {
        // Materialize any delays on the read address and enable.
        for (unsigned i = 0; i < addressDelayCycles; ++i) {
          readAddress = seq::CompRegOp::create(
              rewriter, loc, readAddress, clk,
              rewriter.getStringAttr(memName + "_rdaddr" + std::to_string(ri) +
                                     "_dly" + std::to_string(i)));
          if (readEn)
            readEn = seq::CompRegOp::create(
                rewriter, loc, readEn, clk,
                rewriter.getStringAttr(memName + "_rden" + std::to_string(ri) +
                                       "_dly" + std::to_string(i)));
        }
      }

      // Create a combinational read.
      Value memLoc =
          sv::ArrayIndexInOutOp::create(rewriter, loc, svMem, readAddress);
      Value readData = sv::ReadInOutOp::create(rewriter, loc, memLoc);
      if (latency > 0) {
        // Register the read data.
        std::string regName = (memName + "_rd" + Twine(ri) + "_reg").str();
        if (readEn)
          readData = seq::CompRegClockEnabledOp::create(rewriter, loc, readData,
                                                        clk, readEn, regName);
        else
          readData = seq::CompRegOp::create(rewriter, loc, readData, clk,
                                            rewriter.getStringAttr(regName));
      }
      rewriter.replaceOp(readOp, {readData});
    }

    rewriter.eraseOp(mem);
    return success();
  }
};
struct LowerSeqHLMemPass
    : public circt::seq::impl::LowerSeqHLMemBase<LowerSeqHLMemPass> {
  void runOnOperation() override;
};

} // namespace

void LowerSeqHLMemPass::runOnOperation() {
  hw::HWModuleOp top = getOperation();

  MLIRContext &ctxt = getContext();
  ConversionTarget target(ctxt);

  // Lowering patterns must lower away all HLMem-related operations.
  target.addIllegalOp<seq::HLMemOp, seq::ReadPortOp, seq::WritePortOp>();
  target.addLegalDialect<sv::SVDialect, seq::SeqDialect>();
  RewritePatternSet patterns(&ctxt);
  patterns.add<SimpleBehavioralMemoryLowering>(&ctxt);

  if (failed(applyPartialConversion(top, target, std::move(patterns))))
    signalPassFailure();
}
