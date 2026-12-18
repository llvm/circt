//===- HWToBTOR2.cpp - HW to BTOR2 translation ------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===----------------------------------------------------------------------===//
//
// Converts a hw module to a btor2 format and prints it out
//
//===----------------------------------------------------------------------===//

#include "circt/Conversion/HWToBTOR2.h"
#include "circt/Dialect/Comb/CombDialect.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/Comb/CombVisitors.h"
#include "circt/Dialect/HW/HWAttributes.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HW/HWPasses.h"
#include "circt/Dialect/HW/HWTypes.h"
#include "circt/Dialect/HW/HWVisitors.h"
#include "circt/Dialect/SV/SVAttributes.h"
#include "circt/Dialect/SV/SVDialect.h"
#include "circt/Dialect/SV/SVOps.h"
#include "circt/Dialect/SV/SVTypes.h"
#include "circt/Dialect/SV/SVVisitors.h"
#include "circt/Dialect/Seq/SeqDialect.h"
#include "circt/Dialect/Seq/SeqOps.h"
#include "circt/Dialect/Verif/VerifDialect.h"
#include "circt/Dialect/Verif/VerifOps.h"
#include "circt/Dialect/Verif/VerifVisitors.h"
#include "circt/Support/Namespace.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/raw_ostream.h"

namespace circt {
#define GEN_PASS_DEF_CONVERTHWTOBTOR2
#include "circt/Conversion/Passes.h.inc"
} // namespace circt

using namespace circt;
using namespace hw;

namespace {
// The goal here is to traverse the operations in order and convert them one by
// one into btor2
struct ConvertHWToBTOR2Pass
    : public circt::impl::ConvertHWToBTOR2Base<ConvertHWToBTOR2Pass>,
      public comb::CombinationalVisitor<ConvertHWToBTOR2Pass>,
      public sv::Visitor<ConvertHWToBTOR2Pass>,
      public hw::TypeOpVisitor<ConvertHWToBTOR2Pass>,
      public verif::Visitor<ConvertHWToBTOR2Pass> {
public:
  using verif::Visitor<ConvertHWToBTOR2Pass>::visitVerif;

  ConvertHWToBTOR2Pass(raw_ostream &os) : os(os) {}
  // Executes the pass
  void runOnOperation() override;

private:
  // Output stream in which the btor2 will be emitted
  raw_ostream &os;

  // Create a counter that attributes a unique id to each generated btor2 line
  size_t lid = 1; // btor2 line identifiers usually start at 1
  Value foundClock;

  // Create maps to keep track of lid associations
  // We need these in order to reference results as operands in btor2

  // Keeps track of the ids associated to each declared sort
  // This is used in order to guarantee that sorts are unique and to allow for
  // instructions to reference the given sorts (key: width, value: LID)
  DenseMap<size_t, size_t> sortToLIDMap;
  // Keeps track of {constant, width} -> LID mappings
  // This is used in order to avoid duplicating constant declarations
  // in the output btor2. It is also useful when tracking
  // constants declarations that aren't tied to MLIR ops.
  DenseMap<APInt, size_t> constToLIDMap;
  // Keeps track of the most recent update line for each operation
  // This allows for operations to be used throughout the btor file
  // with their most recent expression. Btor uses unique identifiers for each
  // instruction, so we need to have an association between those and MLIR Ops.
  DenseMap<Operation *, size_t> opLIDMap;
  // Map from register operations to the LIDs representing their direct inputs,
  // including reset behaviour that we've made explicit
  DenseMap<Operation *, size_t> regToInputLIDMap;
  // Stores the LID of the associated input.
  // This holds a similar function as the opLIDMap but keeps
  // track of block argument index -> LID mappings
  DenseMap<size_t, size_t> inputLIDs;
  // Stores all of the register declaration ops.
  // This allows for the emission of transition arcs for the regs
  // to be deferred to the end of the pass.
  // This is necessary, as we need to wait for the `next` operation to
  // have been converted to btor2 before we can emit the transition.
  SmallVector<Operation *> regOps;

  // Used to perform a DFS search through the module to declare all operands
  // before they are used
  llvm::SmallMapVector<Operation *, OperandRange::iterator, 16> worklist;

  // Keeps track of operations that have been declared
  DenseSet<Operation *> handledOps;

  // Constants used during the conversion
  static constexpr size_t noLID = -1UL;
  [[maybe_unused]] static constexpr int64_t noWidth = -1L;

  // Tracks symbols in use to avoid naming conflicts
  Namespace symbolNamespace;

  /// Field helper functions
public:
  // Checks if an operation was declared
  // If so, its lid will be returned
  // Otherwise a new lid will be assigned to the op
  size_t getOpLID(Operation *op) {
    // Look for the original operation declaration
    // Make sure that wires are considered when looking for an lid
    Operation *defOp = op;
    auto &f = opLIDMap[defOp];

    // If the op isn't associated to an lid, assign it a new one
    if (!f)
      f = lid++;
    return f;
  }

  // Associates the current lid to an operation
  // The LID is then incremented to maintain uniqueness
  size_t setOpLID(Operation *op) {
    size_t oplid = lid++;
    opLIDMap[op] = oplid;
    return oplid;
  }

  // Checks if an operation was declared
  // If so, its lid will be returned
  // Otherwise -1 will be returned
  size_t getOpLID(Value value) {
    Operation *defOp = value.getDefiningOp();

    if (auto it = opLIDMap.find(defOp); it != opLIDMap.end())
      return it->second;

    // Check for special case where op is actually a port
    // To do so, we start by checking if our operation is a block argument
    if (BlockArgument barg = dyn_cast<BlockArgument>(value)) {
      // Extract the block argument index and use that to get the line number
      size_t argIdx = barg.getArgNumber();

      // Check that the extracted argument is in range before using it
      if (auto it = inputLIDs.find(argIdx); it != inputLIDs.end())
        return it->second;
    }

    // Return -1 if no LID was found
    return noLID;
  }

  // Fetches the LID corresponding to a register input (including reset logic)
  size_t getRegInputLID(Operation *regOp) {
    auto &f = regToInputLIDMap[regOp];

    // If the op isn't associated to an lid, assign it a new one
    if (!f)
      f = lid++;
    return f;
  }

private:
  // Checks if a sort was declared with the given width
  // If so, its lid will be returned
  // Otherwise -1 will be returned
  size_t getSortLID(size_t w) {
    if (auto it = sortToLIDMap.find(w); it != sortToLIDMap.end())
      return it->second;

    // If no lid was found return -1
    return noLID;
  }

  // Associate the sort with a new lid
  size_t setSortLID(size_t w) {
    size_t sortlid = lid;
    // Add the width to the declared sorts along with the associated line id
    sortToLIDMap[w] = lid++;
    return sortlid;
  }

  // Checks if a constant of a given size has been declared.
  // If so, its lid will be returned.
  // Otherwise -1 will be returned.
  size_t getConstLID(const APInt &val) {
    if (auto it = constToLIDMap.find(val); it != constToLIDMap.end())
      return it->second;

    // if no lid was found return -1
    return noLID;
  }

  // Associates a constant declaration to a new lid
  size_t setConstLID(const APInt &val) {
    size_t constlid = lid;
    // Keep track of this value in a constant declaration tracker
    constToLIDMap[val] = lid++;
    return constlid;
  }

  /// String generation helper functions

  // Generates a sort declaration instruction given a type ("bitvec" or array)
  // and a width.
  void genSort(StringRef type, size_t width) {
    // Check that the sort wasn't already declared
    if (getSortLID(width) != noLID) {
      return; // If it has already been declared then return an empty string
    }

    size_t sortlid = setSortLID(width);

    // Build and return a sort declaration
    os << sortlid << " "
       << "sort"
       << " " << type << " " << width << "\n";
  }

  // Generates an input declaration given a sort lid and a name.
  void genInput(size_t inlid, size_t width, StringRef name) {
    // Retrieve the lid associated with the sort (sid)
    size_t sid = sortToLIDMap.at(width);

    // Generate input declaration
    os << inlid << " "
       << "input"
       << " " << sid << " " << name << "\n";
  }

  // Generates a constant declaration given a value, a width and a name.
  void genConst(APInt value, size_t width, Operation *op) {
    // For now we're going to assume that the name isn't taken, given that hw
    // is already in SSA form
    size_t opLID = getOpLID(op);

    // Retrieve the lid associated with the sort (sid)
    size_t sid = sortToLIDMap.at(width);

    os << opLID << " "
       << "constd"
       << " " << sid << " " << value << "\n";
  }

  // Generates a constant declaration for a value that isn't tied to an MLIR op
  // (e.g. a register preset) and returns the LID associated to it
  size_t genConst(const APInt &value) {
    // Check if the constant has been created yet
    size_t constlid = getConstLID(value);
    if (constlid != noLID)
      return constlid;

    // Retrieve the lid associated with the sort (sid)
    size_t sid = sortToLIDMap.at(value.getBitWidth());

    // Associate an lid to the new constant
    constlid = setConstLID(value);

    os << constlid << " "
       << "constd"
       << " " << sid << " " << value << "\n";
    return constlid;
  }

  // Generates a zero constant expression
  size_t genZero(size_t width) {
    // Check if the constant has been created yet
    size_t zlid = getConstLID(APInt::getZero(width));
    if (zlid != noLID)
      return zlid;

    // Retrieve the lid associated with the sort (sid)
    size_t sid = sortToLIDMap.at(width);

    // Associate an lid to the new constant
    size_t constlid = setConstLID(APInt::getZero(width));

    // Build and return the zero btor instruction
    os << constlid << " "
       << "zero"
       << " " << sid << "\n";
    return constlid;
  }

  // Generates an init statement, which allows for the use of initial values
  // operands in compreg registers
  void genInit(Operation *reg, Value initVal, int64_t width) {
    genInit(reg, getOpLID(initVal), width);
  }

  // Generates an init statement given the lid of the initial value
  void genInit(Operation *reg, size_t initValLID, int64_t width) {
    // Retrieve the various identifiers we require for this
    size_t regLID = getOpLID(reg);
    size_t sid = sortToLIDMap.at(width);

    // Build and emit the string (the lid here doesn't need to be associated
    // to an op as it won't be used)
    os << lid++ << " "
       << "init"
       << " " << sid << " " << regLID << " " << initValLID << "\n";
  }

  // Generates a binary operation instruction given an op name, two operands
  // and a result width.
  void genBinOp(StringRef inst, Operation *binop, Value op1, Value op2,
                size_t width) {
    // Set the LID for this operation
    size_t opLID = getOpLID(binop);

    // Find the sort's lid
    size_t sid = sortToLIDMap.at(width);

    // Assuming that the operands were already emitted
    // Find the LIDs associated to the operands
    size_t op1LID = getOpLID(op1);
    size_t op2LID = getOpLID(op2);

    // Build and return the string
    os << opLID << " " << inst << " " << sid << " " << op1LID << " " << op2LID
       << "\n";
  }

  // Expands a variadic operation into multiple binary operation instructions
  void genVariadicOp(StringRef inst, Operation *op, size_t width) {
    auto operands = op->getOperands();
    size_t sid = sortToLIDMap.at(width);

    if (operands.size() == 0) {
      op->emitError("variadic operations with no operands are not supported");
      return;
    }

    // If there's only one operand, then we don't generate a BTOR2 instruction,
    // we just reuse the operand's existing LID
    if (operands.size() == 1) {
      auto existingLID = getOpLID(operands[0]);
      // Check that we haven't somehow got a value that doesn't have a
      // corresponding LID
      assert(existingLID != noLID);
      opLIDMap[op] = existingLID;
      return;
    }

    // Special case for concat since intermediate results need different sorts
    auto isConcat = isa<comb::ConcatOp>(op);

    // Unroll variadic op into series of binary ops
    // This will represent the previous operand in the chain:
    auto prevOperandLID = getOpLID(operands[0]);

    // Track the current width so we can work out new types if this is a concat
    auto currentWidth = operands[0].getType().getIntOrFloatBitWidth();

    for (auto operand : operands.drop_front()) {
      // Manually increment lid since we need multiple per op

      if (isConcat) {
        // For concat, the sort width increases with each operand
        currentWidth += operand.getType().getIntOrFloatBitWidth();
        // Ensure that the sort exists
        genSort("bitvec", currentWidth);
      }

      auto thisLid = lid++;
      auto thisOperandLID = getOpLID(operand);
      os << thisLid << " " << inst << " "
         << (isConcat ? sortToLIDMap.at(currentWidth) : sid) << " "
         << prevOperandLID << " " << thisOperandLID << "\n";
      prevOperandLID = thisLid;
    }

    // Send lookups of the op's LID to the final binary op in the chain
    opLIDMap[op] = prevOperandLID;
  }

  // Generates a slice instruction given an operand, the lowbit, and the width
  void genSlice(Operation *srcop, Value op0, size_t lowbit, int64_t width) {
    // Assign a LID to this operation
    size_t opLID = getOpLID(srcop);

    // Find the sort's associated lid in order to use it in the instruction
    size_t sid = sortToLIDMap.at(width);

    // Assuming that the operand has already been emitted
    // Find the LID associated to the operand
    size_t op0LID = getOpLID(op0);

    // Build and return the slice instruction
    os << opLID << " "
       << "slice"
       << " " << sid << " " << op0LID << " " << (lowbit + width - 1) << " "
       << lowbit << "\n";
  }

  /// Generates a chain of concats to represent a replicate op
  void genReplicateAsConcats(Operation *srcop, Value op0, size_t count,
                             unsigned int inputWidth) {
    auto currentWidth = inputWidth;

    auto prevOperandLID = getOpLID(op0);
    for (size_t i = 1; i < count; ++i) {
      currentWidth += inputWidth;
      // Ensure that the sort exists
      genSort("bitvec", currentWidth);

      auto thisLid = lid++;
      os << thisLid << " "
         << "concat"
         << " " << sortToLIDMap.at(currentWidth) << " " << prevOperandLID << " "
         << getOpLID(op0) << "\n";
      prevOperandLID = thisLid;
    }

    // Link LID of final instruction to original operation
    opLIDMap[srcop] = prevOperandLID;
  }

  // Generates a constant declaration given a value, a width and a name
  void genUnaryOp(Operation *srcop, Operation *op0, StringRef inst,
                  size_t width) {
    // Register the source operation with the current line id
    size_t opLID = getOpLID(srcop);

    // Retrieve the lid associated with the sort (sid)
    size_t sid = sortToLIDMap.at(width);

    // Assuming that the operand has already been emitted
    // Find the LID associated to the operand
    size_t op0LID = getOpLID(op0);

    os << opLID << " " << inst << " " << sid << " " << op0LID << "\n";
  }

  // Generates a constant declaration given a value, a width and a name and
  // returns the LID associated to it
  void genUnaryOp(Operation *srcop, Value op0, StringRef inst, size_t width) {
    genUnaryOp(srcop, op0.getDefiningOp(), inst, width);
  }

  // Generates a constant declaration given a operand lid, a width and a name
  size_t genUnaryOp(size_t op0LID, StringRef inst, size_t width) {
    // Register the source operation with the current line id
    size_t curLid = lid++;

    // Retrieve the lid associated with the sort (sid)
    size_t sid = sortToLIDMap.at(width);

    os << curLid << " " << inst << " " << sid << " " << op0LID << "\n";
    return curLid;
  }

  // Generates a constant declaration given a value, a width and a name
  size_t genUnaryOp(Operation *op0, StringRef inst, size_t width) {
    return genUnaryOp(getOpLID(op0), inst, width);
  }

  // Generates a constant declaration given a value, a width and a name and
  // returns the LID associated to it
  size_t genUnaryOp(Value op0, StringRef inst, size_t width) {
    return genUnaryOp(getOpLID(op0), inst, width);
  }

  // Generate a btor2 assertion given an assertion operation
  // Note that a predicate inversion must have already been generated at this
  // point
  void genBad(Operation *assertop, std::optional<StringRef> label = {}) {
    // Start by finding the expression lid
    size_t assertLID = getOpLID(assertop);
    genBad(assertLID, label);
  }

  // Generate a btor2 assertion given an assertion operation's LID
  // Note that a predicate inversion must have already been generated at this
  // point
  void genBad(size_t assertLID, std::optional<StringRef> label = {}) {
    // Build and return the btor2 string
    // Also update the lid as this instruction is not associated to an mlir op
    os << lid++ << " "
       << "bad"
       << " " << assertLID;
    genSymbol(label);
    os << "\n";
  }

  // Generate a btor2 constraint given an expression from an assumption
  // operation
  void genConstraint(Value expr, std::optional<StringRef> label = {}) {
    // Start by finding the expression lid
    size_t exprLID = getOpLID(expr);

    genConstraint(exprLID, label);
  }

  // Generate a btor2 constraint given an expression from an assumption
  // operation
  void genConstraint(size_t exprLID, std::optional<StringRef> label = {}) {
    // Build and return the btor2 string
    // Also update the lid as this instruction is not associated to an mlir op
    os << lid++ << " "
       << "constraint"
       << " " << exprLID;
    genSymbol(label);
    os << "\n";
  }

  // Append the label of an assertion/assumption as the trailing btor2 symbol
  // of a bad/constraint line, so that properties can be identified in the
  // output. Btor2 symbols cannot contain whitespace, so it is replaced by '_'.
  void genSymbol(std::optional<StringRef> label) {
    if (!label || label->empty())
      return;
    os << " ";
    for (char c : *label)
      os << (llvm::isSpace(c) ? '_' : c);
  }

  // Generate an ite instruction (if then else) given a predicate, two values
  // and a res width
  void genIte(Operation *srcop, Value cond, Value t, Value f, int64_t width,
              bool forReset = false) {
    // Retrieve the operand lids, assuming they were emitted
    size_t condLID = getOpLID(cond);
    size_t tLID = getOpLID(t);
    size_t fLID = getOpLID(f);

    genIte(srcop, condLID, tLID, fLID, width, forReset);
  }

  // Generate an ite instruction (if then else) given a predicate, two values
  // and a res width
  void genIte(Operation *srcop, size_t condLID, size_t tLID, size_t fLID,
              int64_t width, bool forReset = false) {
    // Register the source operation with the current line id
    size_t iteLID;
    // If this is being generated as reset logic, we update the register input
    // mapping instead of the op LID mapping
    iteLID = forReset ? getRegInputLID(srcop) : getOpLID(srcop);

    // Retrieve the lid associated with the sort (sid)
    size_t sid = sortToLIDMap.at(width);

    // Build and return the ite instruction
    os << iteLID << " "
       << "ite"
       << " " << sid << " " << condLID << " " << tLID << " " << fLID << "\n";
  }

  // Generate a logical implication given a lhs and a rhs
  size_t genImplies(Operation *srcop, Value lhs, Value rhs) {
    // Retrieve LIDs for the lhs and rhs
    size_t lhsLID = getOpLID(lhs);
    size_t rhsLID = getOpLID(rhs);

    return genImplies(srcop, lhsLID, rhsLID);
  }

  // Generate a logical implication given a lhs and a rhs
  size_t genImplies(Operation *srcop, size_t lhsLID, size_t rhsLID) {
    // Register the source operation with the current line id
    size_t opLID = getOpLID(srcop);
    return genImplies(opLID, lhsLID, rhsLID);
  }

  size_t genImplies(size_t opLID, size_t lhsLID, size_t rhsLID) {
    // Retrieve the lid associated with the sort (sid)
    size_t sid = sortToLIDMap.at(1);
    // Build and emit the implies operation
    os << opLID << " "
       << "implies"
       << " " << sid << " " << lhsLID << " " << rhsLID << "\n";
    return opLID;
  }

  // Generates a state instruction given a width and a name
  void genState(Operation *srcop, int64_t width, StringRef name) {
    // Register the source operation with the current line id
    size_t opLID = getOpLID(srcop);

    // Retrieve the lid associated with the sort (sid)
    size_t sid = sortToLIDMap.at(width);

    // Build and return the state instruction
    os << opLID << " "
       << "state"
       << " " << sid << " " << symbolNamespace.newName(name) << "\n";
  }

  // Generates a next instruction, given a width and a register op
  void genNext(Operation *reg, int64_t width) {
    // Retrieve the lid associated with the sort (sid)
    size_t sid = sortToLIDMap.at(width);

    // Retrieve the LIDs associated to reg and next
    size_t regLID = getOpLID(reg);
    size_t nextLID = getRegInputLID(reg);

    // Build and return the next instruction
    // Also update the lid as this instruction is not associated to an mlir op
    os << lid++ << " "
       << "next"
       << " " << sid << " " << regLID << " " << nextLID << "\n";
  }

  // Generates a delimiter comment to mark the start or end of a module given a
  // module symbol
  void genModuleComment(StringRef name, bool end = false) {
    os << "; **************************************"
       << "\n"
       << "; " << (end ? "END" : "START") << " OF MODULE: " << name << "\n"
       << "; **************************************"
       << "\n";
  }

  // Verifies that the sort required for the given operation's btor2 emission
  // has been generated
  int64_t requireSort(mlir::Type type) {
    // Start by figuring out what sort needs to be generated
    int64_t width = hw::getBitWidth(type);

    // Sanity check: getBitWidth can technically return -1 it is a type with
    // no width (like a clock). This shouldn't be allowed as width is required
    // to generate a sort
    assert(width != noWidth);

    // Generate the sort regardles of resulting width (nothing will be added
    // if the sort already exists)
    genSort("bitvec", width);
    return width;
  }

  // Calls the right function to fetch `next` operand
  Value extractRegNext(seq::CompRegOp reg) const { return reg.getInput(); }
  Value extractRegNext(seq::FirRegOp reg) const { return reg.getNext(); }

  // Extracts the arguments from a given register op
  template <typename RegT>
  void extractRegArgs(RegT reg, int64_t &width, Value &next, Value &reset,
                      Value &resetVal, Value &clk) const {
    width = hw::getBitWidth(reg.getType());
    reset = reg.getReset();
    resetVal = reg.getResetValue();
    clk = reg.getClk();

    // Next is weird: same input, different function
    next = extractRegNext(reg);
  }

  // Generates the transitions required to finalize the register to state
  // transition system conversion
  void finalizeRegVisit(Operation *op) {
    int64_t width;
    Value next, reset, resetVal, clk;

    // Extract the operands depending on the register type
    auto extract = TypeSwitch<Operation *, LogicalResult>(op)
                       .Case<seq::CompRegOp, seq::FirRegOp>([&](auto reg) {
                         extractRegArgs(reg, width, next, reset, resetVal, clk);
                         return success();
                       })
                       .Default([&](auto) {
                         op->emitError("Invalid register operation !");
                         return failure();
                       });

    // Exit if an invalid register op was detected
    if (failed(extract))
      return;

    // Check for multiple clocks
    if (foundClock) {
      if (clk != foundClock) {
        op->emitError("Multi-clock designs are not currently supported.");
        return;
      }
    } else {
      foundClock = clk;
    }

    genSort("bitvec", width);

    // Next should already be associated to an LID at this point
    // As we are going to override it, we need to keep track of the original
    // instruction
    size_t nextLID = noLID;

    // We need to check if the next value is a port to avoid nullptrs
    // To do so, we start by checking if our operation is a block argument
    if (BlockArgument barg = dyn_cast<BlockArgument>(next)) {
      // Extract the block argument index and use that to get the line number
      size_t argIdx = barg.getArgNumber();

      // Check that the extracted argument is in range before using it
      nextLID = inputLIDs[argIdx];

    } else {
      nextLID = getOpLID(next);
    }

    // Check if the register has a reset
    if (reset) {
      size_t resetValLID = noLID;

      // Check if the reset signal is a port to avoid nullptrs (as done above
      // with next)
      size_t resetLID = noLID;
      if (BlockArgument barg = dyn_cast<BlockArgument>(reset)) {
        // Extract the block argument index and use that to get the line
        // number
        size_t argIdx = barg.getArgNumber();

        // Check that the extracted argument is in range before using it
        resetLID = inputLIDs[argIdx];

      } else {
        resetLID = getOpLID(reset);
      }

      // Check for a reset value, if none exists assume it's zero
      if (resetVal) {
        if (auto resetValArg = dyn_cast<BlockArgument>(resetVal))
          resetValLID = inputLIDs[resetValArg.getArgNumber()];
        else
          resetValLID = getOpLID(resetVal.getDefiningOp());
      } else
        resetValLID = genZero(width);

      // Sanity check: at this point the next operation should have had it's
      // btor2 counterpart emitted if not then something terrible must have
      // happened.
      assert(nextLID != noLID);

      // Generate the ite for the register update reset condition
      // i.e. reg <= reset ? 0 : next
      genIte(op, resetLID, resetValLID, nextLID, width, /*forReset=*/true);
    } else {
      // Sanity check: next should have been assigned
      if (nextLID == noLID) {
        next.getDefiningOp()->emitError(
            "Register input does not point to a valid op!");
        return;
      }
      // Associate the register with an input LID
      regToInputLIDMap[op] = nextLID;
    }

    // Finally generate the next statement
    genNext(op, width);
  }

public:
  // Ignore all other explicitly mentioned operations
  // ** Purposefully left empty **
  void ignore(Operation *op) {}

  /// Visitor Methods used later on for pattern matching

  // Visitor for the inputs of the module.
  // This will generate additional sorts and input declaration explicitly for
  // btor2 Note that outputs are ignored in btor2 as they do not contribute to
  // the final assertions
  void visit(hw::PortInfo &port) {
    // Separate the inputs from outputs and generate the first btor2 lines for
    // input declaration. We only consider ports with an explicit bit-width (so
    // ignore clocks and immutables)
    if (port.isInput() && !isa<seq::ClockType, seq::ImmutableType>(port.type)) {
      // Generate the associated btor declaration for the inputs
      StringRef iName = port.getName();

      // Guarantees that a sort will exist for the generation of this port's
      // translation into btor2
      int64_t w = requireSort(port.type);

      // Save lid for later
      size_t inlid = lid;

      // Record the defining operation's line ID (the module itself in the
      // case of ports)
      inputLIDs[port.argNum] = lid;

      // Increment the lid to keep it unique
      lid++;

      genInput(inlid, w, iName);
    }
  }

  // Emits the associated btor2 operation for a constant. Note that for
  // simplicity, we will only emit `constd` in order to avoid bit-string
  // conversions
  void visitTypeOp(hw::ConstantOp op) {
    // Make sure the constant hasn't already been created
    if (handledOps.contains(op))
      return;

    // Make sure that a sort has been created for our operation
    int64_t w = requireSort(op.getType());

    // Prepare for for const generation by extracting the const value and
    // generting the btor2 string
    genConst(op.getValue(), w, op);
  }

  // Wires should have been removed in PrepareForFormal
  void visit(hw::WireOp op) {
    op->emitError("Wires are not supported in btor!");
    return signalPassFailure();
  }

  void visitTypeOp(Operation *op) { visitInvalidTypeOp(op); }

  // Handles non-hw operations
  void visitInvalidTypeOp(Operation *op) {
    // Try comb ops
    dispatchCombinationalVisitor(op);
  }

  // Binary operations are all emitted the same way, so we can group them into
  // a single method.
  template <typename Op>
  void visitBinOp(Op op, StringRef inst) {
    // Generate the sort
    int64_t w = requireSort(op.getType());

    // Start by extracting the operands
    Value op1 = op.getOperand(0);
    Value op2 = op.getOperand(1);

    // Generate the line
    genBinOp(inst, op, op1, op2, w);
  }

  template <typename Op>
  void visitVariadicOp(Op op, StringRef inst) {
    // Generate the sort
    int64_t w = requireSort(op.getType());

    // Generate the line
    genVariadicOp(inst, op, w);
  }

  // Visitors for the binary ops
  void visitComb(comb::AddOp op) { visitVariadicOp(op, "add"); }
  void visitComb(comb::SubOp op) { visitBinOp(op, "sub"); }
  void visitComb(comb::MulOp op) { visitVariadicOp(op, "mul"); }
  void visitComb(comb::DivSOp op) { visitBinOp(op, "sdiv"); }
  void visitComb(comb::DivUOp op) { visitBinOp(op, "udiv"); }
  void visitComb(comb::ModSOp op) { visitBinOp(op, "srem"); }
  void visitComb(comb::ModUOp op) { visitBinOp(op, "urem"); }
  void visitComb(comb::ShlOp op) { visitBinOp(op, "sll"); }
  void visitComb(comb::ShrUOp op) { visitBinOp(op, "srl"); }
  void visitComb(comb::ShrSOp op) { visitBinOp(op, "sra"); }
  void visitComb(comb::AndOp op) { visitVariadicOp(op, "and"); }
  void visitComb(comb::OrOp op) { visitVariadicOp(op, "or"); }
  void visitComb(comb::XorOp op) { visitVariadicOp(op, "xor"); }
  void visitComb(comb::ConcatOp op) { visitVariadicOp(op, "concat"); }

  // Extract ops translate to a slice operation in btor2 in a one-to-one
  // manner
  void visitComb(comb::ExtractOp op) {
    int64_t w = requireSort(op.getType());

    // Start by extracting the necessary information for the emission (i.e.
    // operand, low bit, ...)
    Value op0 = op.getOperand();
    size_t lb = op.getLowBit();

    // Generate the slice instruction
    genSlice(op, op0, lb, w);
  }

  // Btor2 uses similar syntax as hw for its comparisons
  // So we simply need to emit the cmpop name and check for corner cases
  // where the namings differ.
  void visitComb(comb::ICmpOp op) {
    Value lhs = op.getOperand(0);
    Value rhs = op.getOperand(1);

    // Extract the predicate name (assuming that its a valid btor2
    // predicate)
    StringRef pred = stringifyICmpPredicate(op.getPredicate());

    // Check for special cases where hw doesn't align with btor syntax.
    if (pred == "ceq" || pred == "weq")
      pred = "eq";
    else if (pred == "ne" || pred == "cne" || pred == "wne")
      pred = "neq";
    else if (pred == "ule")
      pred = "ulte";
    else if (pred == "sle")
      pred = "slte";
    else if (pred == "uge")
      pred = "ugte";
    else if (pred == "sge")
      pred = "sgte";

    // Width of result is always 1 for comparison
    genSort("bitvec", 1);

    // With the special cases out of the way, the emission is the same as that
    // of a binary op
    genBinOp(pred, op, lhs, rhs, 1);
  }

  // Muxes generally convert to an ite statement
  void visitComb(comb::MuxOp op) {
    // Extract predicate, true and false values
    Value pred = op.getCond();
    Value tval = op.getTrueValue();
    Value fval = op.getFalseValue();

    // We assume that both tval and fval have the same width
    // This width should be the same as the output width
    int64_t w = requireSort(op.getType());

    // Generate the ite instruction
    genIte(op, pred, tval, fval, w);
  }

  // Replicate ops are expanded as a series of concats
  void visitComb(comb::ReplicateOp op) {
    Value op0 = op.getOperand();
    auto count = op.getMultiple();
    auto inputWidth = op0.getType().getIntOrFloatBitWidth();

    // Generate the concat chain
    genReplicateAsConcats(op, op0, count, inputWidth);
  }

  void visitComb(Operation *op) { visitInvalidComb(op); }

  // Try sv ops when comb is done
  void visitInvalidComb(Operation *op) { dispatchSVVisitor(op); }

  // Assertions are negated then converted to a btor2 bad instruction
  void visitSV(sv::AssertOp op) {
    // Expression is what we will try to invert for our assertion
    Value expr = op.getExpression();

    // This sort is for assertion inversion and potential implies
    genSort("bitvec", 1);

    // Check for an overaching enable
    // In our case the sv.if operation will probably only be used when
    // conditioning an sv.assert on an enable signal. This means that
    // its condition is probably used to imply our assertion
    if (auto ifop = dyn_cast<sv::IfOp>(((Operation *)op)->getParentOp())) {
      Value en = ifop.getOperand();

      // Generate the implication
      genImplies(ifop, en, expr);

      // Generate the implies inversion
      genUnaryOp(op, ifop, "not", 1);
    } else {
      // Generate the expression inversion
      genUnaryOp(op, expr, "not", 1);
    }

    // Generate the bad btor2 instruction
    genBad(op, op.getLabel());
  }
  // Assumptions are converted to a btor2 constraint instruction
  void visitSV(sv::AssumeOp op) {
    // Extract the expression that we want our constraint to be about
    Value expr = op.getExpression();
    genConstraint(expr, op.getLabel());
  }

  // Our only concern with an AlwaysOp is that it follows clocking constraints
  void visitSV(sv::AlwaysOp op) {
    if (op.getEvents().size() > 1) {
      op->emitError("Multiple events in sv.always are not supported.");
      return signalPassFailure();
    }

    auto cond = op.getCondition(0);

    if (cond.event != sv::EventControl::AtPosEdge) {
      op->emitError("Only posedge clocking is supported in sv.always.");
      return signalPassFailure();
    }

    if (isa<BlockArgument>(cond.value) ||
        !isa<seq::FromClockOp>(cond.value.getDefiningOp())) {
      op->emitError("This pass only currently supports sv.always ops that use "
                    "a top-level seq.clock input (converted using "
                    "seq.from_clock) as their clock.");
      return signalPassFailure();
    }

    // By now we know that the condition is a clock signal coming from a
    // seq.from_clock op
    auto clk = cond.value.getDefiningOp()->getOperand(0);
    if (foundClock) {
      if (clk != foundClock) {
        op->emitError("Multi-clock designs are not currently supported.");
        return signalPassFailure();
      }
    } else {
      foundClock = clk;
    }
  }

  void visitSV(Operation *op) { visitInvalidSV(op); }

  // Once SV Ops are visited, we need to check for seq ops
  void visitInvalidSV(Operation *op) { dispatchVerifVisitor(op); }

  template <typename Op>
  void visitAssertLike(Op op) {
    // Expression is what we will try to invert for our assertion
    Value prop = op.getProperty();
    Value en = op.getEnable();

    // This sort is for assertion inversion and potential implies
    genSort("bitvec", 1);

    size_t assertLID = noLID;
    // Check for a related enable signal
    if (en) {
      // Generate the implication
      genImplies(op, en, prop);

      // Generate the implies inversion
      assertLID = genUnaryOp(op, "not", 1);
    } else {
      // Generate the expression inversion
      assertLID = genUnaryOp(prop.getDefiningOp(), "not", 1);
    }

    // Generate the bad btor2 instruction
    genBad(assertLID, op.getLabel());
  }

  template <typename Op>
  void visitAssumeLike(Op op) {
    // Expression is what we will try to invert for our assertion
    Value prop = op.getProperty();
    Value en = op.getEnable();

    size_t assumeLID = getOpLID(prop);
    // Check for a related enable signal
    if (en) {
      // This sort is for assertion inversion and potential implies
      genSort("bitvec", 1);
      // Generate the implication
      assumeLID = genImplies(op, en, prop);
    }

    // Generate the btor2 constraint instruction
    genConstraint(assumeLID, op.getLabel());
  }

  // Folds the enable signal into the property and converts the result into a
  // bad instruction.
  void visitVerif(verif::AssertOp op) { visitAssertLike(op); }
  void visitVerif(verif::ClockedAssertOp op) { visitAssertLike(op); }

  // Fold the enable into the property and convert the assumption into a
  // constraint instruction.
  void visitVerif(verif::AssumeOp op) { visitAssumeLike(op); }
  void visitVerif(verif::ClockedAssumeOp op) { visitAssumeLike(op); }

  // Symbolic values get handled the same way as block arguments.
  // The one difference if that we treat them as regular opertions rather than
  // block arguments, i.e. we don't need to special case store these inputLIDs
  // and can simply store them in opLIDs like the other operations.
  void visitVerif(verif::SymbolicValueOp op) {
    // Retrieve name, make sure it's unique
    auto name = symbolNamespace.newName(op.getName().value_or(""));

    // Guarantees that a sort will exist for the generation of this symbolic
    // value's translation into btor2
    int64_t w = requireSort(op.getType());

    // Store and generate a new lid
    size_t inlid = setOpLID(op.getOperation());

    // Generate the input in btor2
    genInput(inlid, w, name);
  }

  // Error out on most unhandled verif ops
  void visitUnhandledVerif(Operation *op) {
    op->emitError("not supported in btor2!");
    return signalPassFailure();
  }

  // Dispatch next visitors
  void visitInvalidVerif(Operation *op) { visit(op); }

  // Seq operation visitor, that dispatches to other seq ops
  // Also handles all remaining operations that should be explicitly ignored
  void visit(Operation *op) {
    // Typeswitch is used here because other seq types will be supported
    // like all operations relating to memories and CompRegs
    TypeSwitch<Operation *, void>(op)
        .Case<seq::FirRegOp, seq::CompRegOp, seq::FromClockOp, seq::ToClockOp>(
            [&](auto expr) { visit(expr); })
        .Default([&](auto expr) { visitUnsupportedOp(op); });
  }

  // Firrtl registers generate a state instruction
  // The final update is also used to generate a set of next btor
  // instructions
  void visit(seq::FirRegOp reg) {
    // Start by retrieving the register's name and width
    StringRef regName = reg.getName();
    auto type = reg.getType();
    if (!isa<mlir::IntegerType>(type)) {
      reg.emitError("Only integer typed seq.firregs are supported in BTOR2.");
      return signalPassFailure();
    }
    int64_t w = requireSort(type);

    // Check for initial values which must be emitted before the state in
    // btor2
    auto preset = reg.getPresetAttr();
    auto resetVal = reg.getResetValue();

    // If there's an initial value, we need to generate a constant for the
    // initial value, then declare the state, then generate the init statement
    // (BTOR2 parsers are picky about it being in this order)
    auto shouldInitReset = assumeInitReset && resetVal;
    // We should create an init statement either if we have a preset or if we
    // assume an initial reset
    if (preset || shouldInitReset) {
      size_t initLID;
      // Assuming an initial reset takes priority over the preset if both are
      // present
      if (shouldInitReset) {
        auto initialConstant = resetVal.getDefiningOp<hw::ConstantOp>();
        if (!initialConstant) {
          reg->emitError(
              "Reset value must be emitted directly by a hw.constant "
              "op when --assume-init-reset is in use.");
          return;
        }

        // Visit the initial Value to generate the constant
        dispatchTypeOpVisitor(initialConstant);

        // Add it to the list of visited operations
        handledOps.insert(initialConstant);
        initLID = getOpLID(initialConstant.getOperation());
      } else {
        // The preset isn't backed by an op, so emit a standalone constant
        initLID = genConst(preset.getValue());
      }

      // Now we can declare the state
      genState(reg, w, regName);

      // Finally generate the init statement
      genInit(reg, initLID, w);
    } else {
      // Just generate state instruction (represents the register declaration)
      genState(reg, w, regName);
    }

    // Record the operation for future `next` instruction generation
    // This is required to model transitions between states (i.e. how a
    // register's value evolves over time)
    regOps.push_back(reg);
  }

  // Compregs behave in a similar way as firregs for btor2 emission
  void visit(seq::CompRegOp reg) {
    // Start by retrieving the register's name and width
    // For unnamed compregs, fall back to a generic name that will be uniqued
    // by the `SymbolNamespace`.
    StringRef regName = reg.getName().value_or("compreg");
    auto type = reg.getType();
    if (!isa<mlir::IntegerType>(type)) {
      reg.emitError("Only integer typed seq.compregs are supported in BTOR2.");
      return signalPassFailure();
    }
    int64_t w = requireSort(type);

    // Check for initial values which must be emitted before the state in
    // btor2
    auto init = reg.getInitialValue();
    auto resetVal = reg.getResetValue();

    // If there's an initial value, we need to generate a constant for the
    // initial value, then declare the state, then generate the init statement
    // (BTOR2 parsers are picky about it being in this order)
    auto shouldInitReset = assumeInitReset && resetVal;
    // We should create an init statement either if we have an initial value or
    // if we assume an initial reset
    if (init || shouldInitReset) {
      hw::ConstantOp initialConstant;
      // Assuming an initial reset takes priority over an initial value if
      // both are present
      if (shouldInitReset) {
        initialConstant = resetVal.getDefiningOp<hw::ConstantOp>();
        if (!initialConstant) {
          reg->emitError(
              "Reset value must be emitted directly by a hw.constant "
              "op when --assume-init-reset is in use.");
          return;
        }
      } else {
        if (!init.getDefiningOp<seq::InitialOp>()) {
          reg->emitError(
              "Initial value must be emitted directly by a seq.initial op");
          return;
        }
        // Check that the initial value is a non-null constant
        initialConstant = circt::seq::unwrapImmutableValue(init)
                              .getDefiningOp<hw::ConstantOp>();
        if (!initialConstant)
          reg->emitError("initial value must be constant");
      }

      // Visit the initial Value to generate the constant
      dispatchTypeOpVisitor(initialConstant);

      // Add it to the list of visited operations
      handledOps.insert(initialConstant);

      // Now we can declare the state
      genState(reg, w, regName);

      // Finally generate the init statement
      genInit(reg, initialConstant, w);
    } else {
      // Just generate state instruction (represents the register declaration)
      genState(reg, w, regName);
    }

    // Record the operation for future `next` instruction generation
    // This is required to model transitions between states (i.e. how a
    // register's value evolves over time)
    regOps.push_back(reg);
  }

  void visit(seq::FromClockOp op) {
    for (auto *user : op->getResult(0).getUsers()) {
      if (!isa<sv::AlwaysOp, verif::ClockedAssertOp, verif::ClockedAssumeOp>(
              user)) {
        op->emitError("This pass only supports seq.from_clock results being "
                      "used by sv.always, verif.clocked_assert and "
                      "verif.clocked_assume operations.");
        signalPassFailure();
      }
    }
  }

  void visit(seq::ToClockOp op) {
    // Make sure this value is top-level
    if (!isa<BlockArgument>(op.getInput())) {
      op->emitError("This pass only supports seq.to_clock operations that take "
                    "a top-level input as their argument.");
    }
    // Make sure this clock is never used by anything other than a register so
    // we can safely make it implicit
    for (auto *user : op->getResult(0).getUsers())
      if (!isa<seq::FirRegOp, seq::CompRegOp>(user)) {
        op->emitError("This pass only supports seq.to_clock results being "
                      "used by seq.firreg and seq.compreg operations.");
        signalPassFailure();
      }
  }

  // Tail method that handles all operations that weren't handled by previous
  // visitors. Here we simply make the pass fail or ignore the op
  void visitUnsupportedOp(Operation *op) {
    // Check for explicitly ignored ops vs unsupported ops (which cause a
    // failure)
    TypeSwitch<Operation *, void>(op)
        // All explicitly ignored operations are defined here
        .Case<sv::MacroDefOp, sv::MacroDeclOp, sv::VerbatimOp,
              sv::VerbatimExprOp, sv::VerbatimExprSEOp, sv::IfOp, sv::IfDefOp,
              sv::IfDefProceduralOp, sv::AlwaysCombOp, seq::InitialOp,
              sv::AlwaysFFOp, seq::InitialOp, seq::YieldOp, hw::OutputOp,
              hw::HWModuleOp, verif::FormalOp>([&](auto expr) { ignore(op); })

        // Anything else is considered unsupported and might cause a wrong
        // behavior if ignored, so an error is thrown
        .Default([&](auto expr) {
          op->emitOpError("is an unsupported operation");
          return signalPassFailure();
        });
  }

  /// Prepares and visits all of the ports in a module
  LogicalResult visitPorts(hw::HWModuleOp module) {
    // Start by extracting the inputs and generating appropriate instructions
    for (auto &port : module.getPortList()) {
      // Check whether the port is used as a clock
      if (port.isInput()) {
        auto portVal = module.getArgumentForInput(port.argNum);
        auto usedAsClock =
            llvm::any_of(portVal.getUsers(), [](Operation *user) {
              return isa<seq::ToClockOp>(user);
            });
        if (usedAsClock) {
          // If it's used as a clock, it can't be used anywhere else (as clocks
          // are implicit in BTOR2)
          if (portVal.getNumUses() > 1) {
            module.emitError(
                "Inputs converted to clocks may only have one user.");
            return failure();
          }
          // Ports used as clocks should be implicit so don't visit them
          continue;
        }
      }
      // Once ready, run actual port visitor
      visit(port);
    }
    return success();
  }

  /// Checks if a given operation is a supported modulelike
  bool isSuportedModule(Operation *module) {
    bool supported = isa<hw::HWModuleOp, verif::FormalOp>(module);
    if (!supported)
      module->emitError("Unsupported module type!");
    return supported;
  }

  /// Previsits all registers in a given module (avoids dependency cycles)
  LogicalResult preVisitRegs(Operation *module) {
    // Sanity check
    if (!isSuportedModule(module))
      return failure();

    // Find all supported registers and visit them
    module->walk([&](Operation *op) {
      TypeSwitch<Operation *, void>(op)
          .Case<seq::FirRegOp, seq::CompRegOp>([&](auto reg) {
            visit(reg);
            handledOps.insert(op);
          })
          .Default([&](auto expr) {});
    });

    return success();
  }

  /// Visits all of the regular operations in our module
  LogicalResult visitBodyOps(Operation *module) {
    // Sanity check
    if (!isSuportedModule(module))
      return failure();

    // Visit all of the operations in our module
    module->walk([&](Operation *op) {
      // Check: instances are not (yet) supported
      if (isa<hw::InstanceOp>(op)) {
        op->emitOpError("not supported in BTOR2 conversion");
        return signalPassFailure();
      }

      // Don't process ops that have already been emitted
      if (handledOps.contains(op))
        return;

      // Fill in our worklist
      worklist.insert({op, op->operand_begin()});

      // Process the elements in our worklist
      while (!worklist.empty()) {
        auto &[op, operandIt] = worklist.back();
        if (operandIt == op->operand_end()) {
          // All of the operands have been emitted, it is safe to emit our
          // op
          dispatchTypeOpVisitor(op);

          // Record that our op has been emitted
          handledOps.insert(op);
          worklist.pop_back();
          continue;
        }

        // Send the operands of our op to the worklist in case they are
        // still un-emitted
        Value operand = *(operandIt++);
        auto *defOp = operand.getDefiningOp();

        // Make sure that we don't emit the same operand twice
        if (!defOp || handledOps.contains(defOp))
          continue;

        // This is triggered if our operand is already in the worklist and
        // wasn't handled
        if (!worklist.insert({defOp, defOp->operand_begin()}).second) {
          defOp->emitError("dependency cycle");
          return signalPassFailure();
        }
      }
    });

    return success();
  }

  /// Clear all data structures to allow for pass reuse
  void clearData() {
    sortToLIDMap.clear();
    constToLIDMap.clear();
    opLIDMap.clear();
    inputLIDs.clear();
    regOps.clear();
    handledOps.clear();
    worklist.clear();
  }

  /// Handles the core logic of the pass, in a generic manner
  LogicalResult handleTopLevel(Operation *module) {
    // Previsit all registers in the module in order to avoid dependency
    // cycles
    if (failed(preVisitRegs(module)))
      return failure();

    // Visit all of the operations in our module
    if (failed(visitBodyOps(module)))
      return failure();

    // Iterate through the registers and generate the `next` instructions
    for (size_t i = 0; i < regOps.size(); ++i)
      finalizeRegVisit(regOps[i]);

    // Clear data structures to allow for pass reuse
    clearData();

    return success();
  }
};
} // end anonymous namespace

void ConvertHWToBTOR2Pass::runOnOperation() {
  // Btor2 does not have the concept of modules or module
  // hierarchies, so we assume that no nested modules exist at this point.
  // This greatly simplifies translation.
  // We also consider hw::HWModuleOp and verif::FormalOp as the same
  auto top = getOperation();
  top.walk([&](Operation *op) {
    // Skip all non-module or formal ops
    if (!isa<hw::HWModuleOp, verif::FormalOp>(op))
      return;

    // Generate the start comment for the module
    auto moduleName = SymbolTable::getSymbolName(op);
    genModuleComment(moduleName);

    // Start by extracting the inputs and generating appropriate
    // instructions when block arguments exist
    if (auto module = dyn_cast<hw::HWModuleOp>(op))
      if (failed(visitPorts(module)))
        return signalPassFailure();

    // Handle the rest
    if (failed(handleTopLevel(op)))
      return signalPassFailure();

    // Generate ending comment
    genModuleComment(moduleName, true);
  });

  // Clear data structures to allow for pass reuse
  clearData();
}

// Constructor with a custom ostream
std::unique_ptr<mlir::Pass>
circt::createConvertHWToBTOR2Pass(llvm::raw_ostream &os) {
  return std::make_unique<ConvertHWToBTOR2Pass>(os);
}

// Basic default constructor
std::unique_ptr<mlir::Pass> circt::createConvertHWToBTOR2Pass() {
  return std::make_unique<ConvertHWToBTOR2Pass>(llvm::outs());
}
