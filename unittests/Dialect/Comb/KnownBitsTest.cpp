//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Support/KnownBits.h"
#include "circt/Dialect/Comb/CombDialect.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWDialect.h"
#include "circt/Dialect/HW/HWOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Parser/Parser.h"
#include "gtest/gtest.h"
#include <functional>
#include <random>

using namespace mlir;
using namespace circt;
using namespace comb;

namespace {

const char *ir = R"MLIR(
    hw.module @basic(in %arg0: i8, in %arg1: i8, in %arg2: i4, in %arg3: i4){
      // === CONSTANT TESTS ===
      %c0_i4 = hw.constant 0 : i4        // 0000
      %c255_i8 = hw.constant 255 : i8    // 11111111
      %c170_i8 = hw.constant 170 : i8    // 10101010
      %c85_i8 = hw.constant 85 : i8      // 01010101
      %c1_i8 = hw.constant 1 : i8        // 00000001
      %c128_i8 = hw.constant 128 : i8    // 10000000

      // Utility constants for tests
      %c0_i8 = hw.constant 0 : i8        // 0000000
      %c2_i8 = hw.constant 2 : i8        // 010
      %c3_i8 = hw.constant 3 : i8        // 011
      %c15_i8 = hw.constant 15 : i8      // 00001111
      %c240_i8 = hw.constant 240 : i8    // 11110000
      

      // === EXTRACT TESTS ===
      // Extract from constant - should know all bits
      %extract1 = comb.extract %c170_i8 from 2 : (i8) -> i4  // Should be 1010

      // Extract single bit from constant
      %extract2 = comb.extract %c128_i8 from 7 : (i8) -> i1  // Should be 1

      // Extract from unknown input
      %extract3 = comb.extract %arg0 from 0 : (i8) -> i3     // Lower 3 bits unknown

      // === CONCAT TESTS ===
      // Concat constants - should know all bits
      %concat1 = comb.concat %c15_i8, %c0_i4 : i8, i4  // {00001111, 0000}

      // Concat known and unknown
      %concat2 = comb.concat %c255_i8, %arg0 : i8, i8        // {11111111, ????????}

      // === LEFT SHIFT TESTS ===
      // Shift constant by constant - should know all bits
      %shl1 = comb.shl %c85_i8, %c2_i8 : i8                 // 01010101 << 2 = 01010100

      // Shift unknown by constant - should know low-bits
      %shl2 = comb.shl %arg0, %c3_i8 : i8                   // ???????? << 3 = ?????000

      // Shift constant by unknown amount
      %shl3 = comb.shl %c1_i8, %arg1 : i8                   // 00000001 << ?

      // Shift all-ones by unknown amount (may overshift to 0)
      %shl4 = comb.shl %c255_i8, %arg1 : i8                 // 11111111 << ? = ????????

      // Shift by constant >= bitwidth - result is always zero
      %shl5 = comb.shl %arg0, %c15_i8 : i8                  // ???????? << 15 = 00000000

      // === RIGHT SHIFT TESTS ===
      // Logical right shift constant by constant
      %shr1 = comb.shru %c170_i8, %c2_i8 : i8               // 10101010 >> 2 = 00101010

      // Shift unknown by constant - should know leading zeros
      %shr2 = comb.shru %arg0, %c3_i8 : i8                  // ???????? >> 3 = 000?????

      // Shift all-ones by unknown amount (may overshift to 0)
      %shr3 = comb.shru %c255_i8, %arg1 : i8                // 11111111 >> ? = ????????

      // Shift by constant >= bitwidth - result is always zero
      %shr4 = comb.shru %arg0, %c15_i8 : i8                 // ???????? >> 15 = 00000000

      // === AND TESTS ===
      // AND with all-zeros - result is always zero
      %and1 = comb.and %arg0, %c0_i8 : i8                   // ???????? & 00000000 = 00000000

      // AND with alternating pattern
      %and2 = comb.and %arg0, %c170_i8 : i8                 // ???????? & 10101010 = ?0?0?0?0

      // AND two constants
      %and3 = comb.and %c85_i8, %c170_i8 : i8               // 01010101 & 10101010 = 00000000

      // === OR TESTS ===
      // OR with all-ones - result is always all-ones
      %or1 = comb.or %arg0, %c255_i8 : i8                   // ???????? | 11111111 = 11111111

      // OR with alternating pattern
      %or2 = comb.or %arg0, %c85_i8 : i8                    // ???????? | 01010101 = ?1?1?1?1

      // OR two constants
      %or3 = comb.or %c15_i8, %c240_i8 : i8                 // 00001111 | 11110000 = 11111111

      // === XOR TESTS ===
      // XOR with all-zeros - result is unchanged
      %xor1 = comb.xor %arg0, %c0_i8 : i8                   // ???????? ^ 00000000 = ????????

      // XOR with alternating pattern
      %xor2 = comb.xor %arg0, %c170_i8 : i8                 // ???????? ^ 10101010 = ????????

      // XOR two constants
      %xor3 = comb.xor %c85_i8, %c170_i8 : i8               // 01010101 ^ 10101010 = 11111111

    }

    )MLIR";

TEST(KnownBitsTest, BasicTest) {
  MLIRContext context;
  context.loadDialect<hw::HWDialect>();
  context.loadDialect<comb::CombDialect>();

  // Parse the IR string into a module
  OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(ir, &context);
  ASSERT_TRUE(module);

  // Find the 'basic' module
  SymbolTable symbolTable(module.get());
  auto basicModule = symbolTable.lookup<hw::HWModuleOp>("basic");
  ASSERT_TRUE(basicModule);
  auto it = basicModule.getBodyBlock()->begin();

  // === CONSTANT TESTS ===
  auto c04 = cast<hw::ConstantOp>(*it++);  // 0000
  auto c255 = cast<hw::ConstantOp>(*it++); // 11111111
  auto c170 = cast<hw::ConstantOp>(*it++); // 10101010
  auto c85 = cast<hw::ConstantOp>(*it++);  // 01010101
  auto c1 = cast<hw::ConstantOp>(*it++);   // 00000001
  auto c128 = cast<hw::ConstantOp>(*it++); // 10000000

  ASSERT_TRUE(comb::computeKnownBits(c04).isZero());
  ASSERT_TRUE(comb::computeKnownBits(c255).isAllOnes());
  EXPECT_EQ(comb::computeKnownBits(c170).Zero, APInt(8, 85));
  EXPECT_EQ(comb::computeKnownBits(c170).One, APInt(8, 170));
  EXPECT_EQ(comb::computeKnownBits(c85).Zero, APInt(8, 170));
  EXPECT_EQ(comb::computeKnownBits(c85).One, APInt(8, 85));
  EXPECT_EQ(comb::computeKnownBits(c1).Zero, APInt(8, 254));
  EXPECT_EQ(comb::computeKnownBits(c1).One, APInt(8, 1));
  EXPECT_EQ(comb::computeKnownBits(c128).Zero, APInt(8, 127));
  EXPECT_EQ(comb::computeKnownBits(c128).One, APInt(8, 128));

  // Skip remaining utility constants
  while (isa<hw::ConstantOp>(*it))
    ++it;

  // === EXTRACT TESTS ===
  auto extract1 = cast<comb::ExtractOp>(*it++); // 1010
  auto extract2 = cast<comb::ExtractOp>(*it++); // 1
  auto extract3 = cast<comb::ExtractOp>(*it++); // ???

  EXPECT_EQ(comb::computeKnownBits(extract1).Zero, APInt(4, 5)); // 0101
  EXPECT_EQ(comb::computeKnownBits(extract1).One, APInt(4, 10)); // 1010
  ASSERT_TRUE(comb::computeKnownBits(extract2).isAllOnes());     // 1
  ASSERT_TRUE(comb::computeKnownBits(extract3).isUnknown());

  // === CONCATENATION TESTS ===
  auto concat1 = cast<comb::ConcatOp>(*it++); // {00001111, 0000}
  auto concat2 = cast<comb::ConcatOp>(*it++); // {11111111, ????????}
  EXPECT_EQ(comb::computeKnownBits(concat1).One, APInt(12, 240));
  EXPECT_EQ(comb::computeKnownBits(concat2).Zero, APInt(16, 0));
  EXPECT_EQ(comb::computeKnownBits(concat2).One, APInt(16, 65280));

  // === LOGICAL LEFT SHIFT TESTS ===
  auto shl1 = cast<comb::ShlOp>(*it++); // 01010101 << 2 = 01010100
  auto shl2 = cast<comb::ShlOp>(*it++); // ???????? << 3 = ?????000
  auto shl3 = cast<comb::ShlOp>(*it++); // 00000001 << ?
  auto shl4 = cast<comb::ShlOp>(*it++); // 11111111 << ? = ????????
  auto shl5 = cast<comb::ShlOp>(*it++); // ???????? << 15 = 00000000
  EXPECT_EQ(comb::computeKnownBits(shl1).Zero, APInt(8, 171));
  EXPECT_EQ(comb::computeKnownBits(shl1).One, APInt(8, 84));
  EXPECT_EQ(comb::computeKnownBits(shl2).Zero, APInt(8, 7));
  ASSERT_TRUE(comb::computeKnownBits(shl2).One.isZero());
  ASSERT_TRUE(comb::computeKnownBits(shl3).isUnknown());
  ASSERT_TRUE(comb::computeKnownBits(shl4).isUnknown());
  ASSERT_TRUE(comb::computeKnownBits(shl5).isZero());

  // === LOGICAL RIGHT SHIFT TESTS ===
  auto shr1 = cast<comb::ShrUOp>(*it++); // 10101010 >> 2 = 00101010
  auto shr2 = cast<comb::ShrUOp>(*it++); // ???????? >> 3 = 000?????
  auto shr3 = cast<comb::ShrUOp>(*it++); // 11111111 >> ? = ????????
  auto shr4 = cast<comb::ShrUOp>(*it++); // ???????? >> 15 = 00000000
  EXPECT_EQ(comb::computeKnownBits(shr1).Zero, APInt(8, 213));
  EXPECT_EQ(comb::computeKnownBits(shr1).One, APInt(8, 42));
  EXPECT_EQ(comb::computeKnownBits(shr2).Zero, APInt(8, 224));
  ASSERT_TRUE(comb::computeKnownBits(shr2).One.isZero());
  ASSERT_TRUE(comb::computeKnownBits(shr3).isUnknown());
  ASSERT_TRUE(comb::computeKnownBits(shr4).isZero());

  // === AND TESTS ===
  auto and1 = cast<comb::AndOp>(*it++); // ???????? & 00000000 = 00000000
  auto and2 = cast<comb::AndOp>(*it++); // ???????? & 10101010 = ?0?0?0?0
  auto and3 = cast<comb::AndOp>(*it++); // 01010101 & 10101010 = 00000000
  ASSERT_TRUE(comb::computeKnownBits(and1).isZero());
  EXPECT_EQ(comb::computeKnownBits(and2).Zero, APInt(8, 85));
  ASSERT_TRUE(comb::computeKnownBits(and2).One.isZero());
  ASSERT_TRUE(comb::computeKnownBits(and3).isZero());

  // === OR TESTS ===
  auto or1 = cast<comb::OrOp>(*it++); // ???????? | 11111111 = 11111111
  auto or2 = cast<comb::OrOp>(*it++); // ???????? | 01010101 = ?1?1?1?1
  auto or3 = cast<comb::OrOp>(*it++); // 00001111 | 11110000 = 11111111
  ASSERT_TRUE(comb::computeKnownBits(or1).isAllOnes());
  EXPECT_EQ(comb::computeKnownBits(or2).One, APInt(8, 85));
  ASSERT_TRUE(comb::computeKnownBits(or2).Zero.isZero());
  ASSERT_TRUE(comb::computeKnownBits(or3).isAllOnes());

  // === XOR TESTS ===
  auto xor1 = cast<comb::XorOp>(*it++); // ???????? ^ 00000000 = ????????
  auto xor2 = cast<comb::XorOp>(*it++); // ???????? ^ 10101010 = ????????
  auto xor3 = cast<comb::XorOp>(*it++); // 01010101 ^ 10101010 = 11111111
  ASSERT_TRUE(comb::computeKnownBits(xor1).isUnknown());
  ASSERT_TRUE(comb::computeKnownBits(xor2).isUnknown());
  ASSERT_TRUE(comb::computeKnownBits(xor3).isAllOnes());
}

TEST(KnownBitsTest, ReplicateAndCallback) {
  const char *callbackIR = R"MLIR(
    hw.module @callback(in %a: i4, in %b: i4, in %z: i0) {
      %c10 = hw.constant 10 : i4     // 1010
      %c3 = hw.constant 3 : i4       // 0011
      %masked = comb.and %a, %c3 : i4 // 00??
      %rep = comb.replicate %masked : (i4) -> i8 // 00??00??
      %cat = comb.concat %c10, %masked, %b : i4, i4, i4
      %ext = comb.extract %cat from 4 : (i12) -> i6 // bits [9:4] = 10_00??
      %catZero = comb.concat %c10, %z, %masked : i4, i0, i4
      %extZero = comb.extract %catZero from 2 : (i8) -> i4 // bits [5:2] = 10_00
      // Deep chain (> default maxDepth = 2) of XOR with all-ones.
      %c15 = hw.constant 15 : i4
      %x1 = comb.xor %c10, %c15 : i4
      %x2 = comb.xor %x1, %c15 : i4
      %x3 = comb.xor %x2, %c15 : i4
      %x4 = comb.xor %x3, %c15 : i4
      %x5 = comb.xor %x4, %c15 : i4
      %x6 = comb.xor %x5, %c15 : i4
      %x7 = comb.xor %x6, %c15 : i4
    }
  )MLIR";

  MLIRContext context;
  context.loadDialect<hw::HWDialect>();
  context.loadDialect<comb::CombDialect>();

  OwningOpRef<ModuleOp> module =
      parseSourceString<ModuleOp>(callbackIR, &context);
  ASSERT_TRUE(module);

  SymbolTable symbolTable(module.get());
  auto mod = symbolTable.lookup<hw::HWModuleOp>("callback");
  ASSERT_TRUE(mod);
  auto it = mod.getBodyBlock()->begin();

  auto c10 = cast<hw::ConstantOp>(*it++);
  ++it; // c3
  auto masked = cast<comb::AndOp>(*it++);
  auto rep = cast<comb::ReplicateOp>(*it++);
  auto cat = cast<comb::ConcatOp>(*it++);
  auto ext = cast<comb::ExtractOp>(*it++);
  ++it; // catZero
  auto extZero = cast<comb::ExtractOp>(*it++);

  // Replicate repeats known bits of %masked (00??) -> 00??00??.
  KnownBits repKB = comb::computeKnownBits(rep);
  EXPECT_EQ(repKB.Zero, APInt(8, 0b11001100));
  EXPECT_EQ(repKB.One, APInt(8, 0));

  // Uncached extract from concat only queries overlapping operands (%c10 and
  // %masked), never querying non-overlapping operand %b.
  SmallPtrSet<Value, 4> queried;
  KnownBits uncachedExt = comb::computeKnownBits(
      ext,
      [&](Value v) {
        queried.insert(v);
        return comb::computeKnownBits(v);
      },
      [&](Value) { return false; });
  EXPECT_EQ(uncachedExt.Zero, APInt(6, 0b011100));
  EXPECT_EQ(uncachedExt.One, APInt(6, 0b100000));
  EXPECT_TRUE(queried.contains(c10));
  EXPECT_TRUE(queried.contains(masked));
  EXPECT_FALSE(queried.contains(mod.getBodyBlock()->getArgument(1)));
  EXPECT_FALSE(queried.contains(cat));

  // When hasCachedKnownBits returns true for %cat, extract queries %cat
  // directly instead of slicing through its operands.
  queried.clear();
  KnownBits cachedExt = comb::computeKnownBits(
      ext,
      [&](Value v) {
        queried.insert(v);
        return comb::computeKnownBits(v);
      },
      [&](Value v) { return v == cat.getResult(); });
  EXPECT_EQ(cachedExt.Zero, APInt(6, 0b011100));
  EXPECT_EQ(cachedExt.One, APInt(6, 0b100000));
  EXPECT_TRUE(queried.contains(cat));
  EXPECT_FALSE(queried.contains(c10));

  // Extracting across a zero-width operand in comb.concat skips the i0 operand.
  KnownBits zeroExtKB = comb::computeKnownBits(extZero);
  EXPECT_EQ(zeroExtKB.Zero, APInt(4, 0b0111));
  EXPECT_EQ(zeroExtKB.One, APInt(4, 0b1000));

  // Memoized callback evaluates deep chains beyond the default maxDepth = 2.
  Value lastVal;
  for (; it != mod.getBodyBlock()->end(); ++it) {
    if (auto xorOp = dyn_cast<comb::XorOp>(*it))
      lastVal = xorOp.getResult();
  }
  ASSERT_TRUE(lastVal);
  // Default maxDepth = 2 stops early and returns unknown.
  EXPECT_TRUE(comb::computeKnownBits(lastVal).isUnknown());
  // Memoized callback computes exact constant (7 inversions of 1010 = 0101).
  DenseMap<Value, KnownBits> cache;
  std::function<KnownBits(Value)> memoized = [&](Value v) -> KnownBits {
    if (auto found = cache.find(v); found != cache.end())
      return found->second;
    KnownBits kb = comb::computeKnownBits(
        v, memoized, [&](Value q) { return cache.contains(q); });
    cache.try_emplace(v, kb);
    return kb;
  };
  KnownBits deepKB = memoized(lastVal);
  EXPECT_EQ(deepKB.One, APInt(4, 0b0101));
  EXPECT_EQ(deepKB.Zero, APInt(4, 0b1010));
}

TEST(KnownBitsTest, DepthAndShortCircuit) {
  const char *depthIR = R"MLIR(
    hw.module @depth(in %sel: i1, in %a: i4, in %b: i4) {
      %c0 = hw.constant 0 : i4
      %c3 = hw.constant 3 : i4
      %c15 = hw.constant 15 : i4
      %c4 = hw.constant 4 : i4
      %and1 = comb.and %a, %c3 : i4          // depth 1: 00??
      %mux2 = comb.mux %sel, %and1, %c0 : i4 // depth 2: 00??
      %xor3 = comb.xor %mux2, %c15 : i4      // depth 3: 11??
      %andZero = comb.and %c0, %b : i4
      %orOnes = comb.or %c15, %b : i4
      %muxUnknown = comb.mux %sel, %a, %c0 : i4
      %shlOver = comb.shl %b, %c4 : i4
      %shrOver = comb.shru %b, %c4 : i4
      %zero = hw.constant 0 : i1
      %one = hw.constant 1 : i1
      %knownZero = comb.and %sel, %zero : i1
      %knownOne = comb.or %sel, %one : i1
      %selectTrue = comb.mux %knownOne, %c3, %b : i4
      %selectFalse = comb.mux %knownZero, %b, %c3 : i4
      %selectUnknown = comb.mux %sel, %c3, %c15 : i4
    }
  )MLIR";

  MLIRContext context;
  context.loadDialect<hw::HWDialect>();
  context.loadDialect<comb::CombDialect>();

  OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(depthIR, &context);
  ASSERT_TRUE(module);

  SymbolTable symbolTable(module.get());
  auto mod = symbolTable.lookup<hw::HWModuleOp>("depth");
  ASSERT_TRUE(mod);
  auto it = mod.getBodyBlock()->begin();

  auto c0 = cast<hw::ConstantOp>(*it++);
  auto c3 = cast<hw::ConstantOp>(*it++);
  ++it; // c15
  ++it; // c4
  auto and1 = cast<comb::AndOp>(*it++);
  auto mux2 = cast<comb::MuxOp>(*it++);
  auto xor3 = cast<comb::XorOp>(*it++);
  auto andZero = cast<comb::AndOp>(*it++);
  auto orOnes = cast<comb::OrOp>(*it++);
  auto muxUnknown = cast<comb::MuxOp>(*it++);
  auto shlOver = cast<comb::ShlOp>(*it++);
  auto shrOver = cast<comb::ShrUOp>(*it++);
  std::advance(it, 4); // zero, one, knownZero, knownOne
  auto selectTrue = cast<comb::MuxOp>(*it++);
  auto selectFalse = cast<comb::MuxOp>(*it++);
  auto selectUnknown = cast<comb::MuxOp>(*it++);

  // Constants are always resolved at maxDepth = 0, while non-constant ops stop.
  EXPECT_EQ(comb::computeKnownBits(c3, /*maxDepth=*/0).One, APInt(4, 0b0011));
  EXPECT_EQ(comb::computeKnownBits(c3, /*maxDepth=*/0).Zero, APInt(4, 0b1100));
  EXPECT_TRUE(comb::computeKnownBits(and1, /*maxDepth=*/0).isUnknown());

  // maxDepth = 1 handles 1 non-constant op with constant operands.
  EXPECT_EQ(comb::computeKnownBits(and1, /*maxDepth=*/1).Zero,
            APInt(4, 0b1100));
  EXPECT_TRUE(comb::computeKnownBits(mux2, /*maxDepth=*/1).isUnknown());

  // maxDepth = 2 handles 2 non-constant ops, stops before depth 3.
  EXPECT_EQ(comb::computeKnownBits(mux2, /*maxDepth=*/2).Zero,
            APInt(4, 0b1100));
  EXPECT_TRUE(comb::computeKnownBits(xor3, /*maxDepth=*/2).isUnknown());
  EXPECT_EQ(comb::computeKnownBits(xor3, /*maxDepth=*/3).One, APInt(4, 0b1100));

  // Verify that short-circuiting never queries the unnecessary operand.
  auto computeWithout = [&](Value value, Value skipped) {
    return comb::computeKnownBits(value, [&](Value v) {
      EXPECT_NE(v, skipped);
      return comb::computeKnownBits(v);
    });
  };
  Value argB = mod.getBodyBlock()->getArgument(2);
  EXPECT_TRUE(computeWithout(andZero, argB).isZero());
  EXPECT_TRUE(computeWithout(orOnes, argB).isAllOnes());
  EXPECT_TRUE(computeWithout(muxUnknown, c0).isUnknown());
  EXPECT_TRUE(computeWithout(shlOver, argB).isZero());
  EXPECT_TRUE(computeWithout(shrOver, argB).isZero());

  // A known condition selects one branch without querying the other.
  for (auto mux : {selectTrue, selectFalse}) {
    KnownBits bits = computeWithout(mux, argB);
    EXPECT_EQ(bits.One, APInt(4, 3));
    EXPECT_EQ(bits.Zero, APInt(4, 12));
    EXPECT_TRUE(comb::computeKnownBits(mux, 1).isUnknown());
  }
  KnownBits unknownBits = comb::computeKnownBits(selectUnknown);
  EXPECT_EQ(unknownBits.One, APInt(4, 3));
  EXPECT_EQ(unknownBits.Zero, APInt(4, 0));
}

// Reference oracle for comb.shl / comb.shru on W <= 64 with CIRCT
// overshift-to-zero semantics, enumerating all valid shift amounts matching
// `rhs`.
static KnownBits referenceShiftKnownBits(const KnownBits &lhs,
                                         const KnownBits &rhs,
                                         bool isLeftShift) {
  unsigned width = lhs.getBitWidth();
  if (width == 0)
    return KnownBits(0);
  if (rhs.hasConflict() || rhs.One.uge(width))
    return KnownBits::makeConstant(APInt::getZero(width));

  KnownBits acc(width);
  acc.setAllConflict();

  uint64_t rhsZeroMask = rhs.Zero.getZExtValue();
  uint64_t rhsOneMask = rhs.One.getZExtValue();
  for (unsigned shiftAmt = 0; shiftAmt < width; ++shiftAmt) {
    if ((rhsZeroMask & shiftAmt) != 0 || (rhsOneMask | shiftAmt) != shiftAmt)
      continue;
    KnownBits shifted = lhs;
    if (isLeftShift) {
      shifted.Zero <<= shiftAmt;
      shifted.Zero.setLowBits(shiftAmt);
      shifted.One <<= shiftAmt;
    } else {
      shifted.Zero.lshrInPlace(shiftAmt);
      shifted.Zero.setHighBits(shiftAmt);
      shifted.One.lshrInPlace(shiftAmt);
    }
    acc = acc.intersectWith(shifted);
  }

  if (rhs.getMaxValue().uge(width))
    acc = acc.intersectWith(KnownBits::makeConstant(APInt::getZero(width)));
  if (acc.hasConflict())
    acc.setAllZero();
  return acc;
}

TEST(KnownBitsTest, ShiftParityNarrowExhaustiveAndRandomized) {
  MLIRContext context;
  context.loadDialect<hw::HWDialect>();
  context.loadDialect<comb::CombDialect>();

  auto checkWidth = [&](unsigned width, bool exhaustive, std::mt19937_64 &rng) {
    OpBuilder builder(&context);
    Location loc = builder.getUnknownLoc();
    auto module = ModuleOp::create(loc);
    builder.setInsertionPointToEnd(module.getBody());

    Type intTy = builder.getIntegerType(width);
    SmallVector<hw::PortInfo> ports = {
        {builder.getStringAttr("a"), intTy, hw::ModulePort::Direction::Input},
        {builder.getStringAttr("b"), intTy, hw::ModulePort::Direction::Input},
    };
    auto hwMod = hw::HWModuleOp::create(
        builder, loc, builder.getStringAttr("shift_parity"), ports);
    Block *body = hwMod.getBodyBlock();
    builder.setInsertionPointToStart(body);
    Value argA = body->getArgument(0);
    Value argB = body->getArgument(1);
    auto shlOp = comb::ShlOp::create(builder, loc, argA, argB);
    auto shruOp = comb::ShrUOp::create(builder, loc, argA, argB);

    auto runPair = [&](const KnownBits &lhs, const KnownBits &rhs) {
      auto lookup = [&](Value v) { return v == argA ? lhs : rhs; };
      KnownBits gotShl = comb::computeKnownBits(shlOp, lookup);
      KnownBits refShl =
          referenceShiftKnownBits(lhs, rhs, /*isLeftShift=*/true);
      ASSERT_EQ(gotShl.Zero, refShl.Zero)
          << "shl Zero mismatch at width " << width;
      ASSERT_EQ(gotShl.One, refShl.One)
          << "shl One mismatch at width " << width;

      KnownBits gotShru = comb::computeKnownBits(shruOp, lookup);
      KnownBits refShru =
          referenceShiftKnownBits(lhs, rhs, /*isLeftShift=*/false);
      ASSERT_EQ(gotShru.Zero, refShru.Zero)
          << "shru Zero mismatch at width " << width;
      ASSERT_EQ(gotShru.One, refShru.One)
          << "shru One mismatch at width " << width;
    };

    if (exhaustive) {
      // Enumerate all 3^width valid KnownBits states for both lhs and rhs.
      uint64_t numStates = 1;
      for (unsigned i = 0; i < width; ++i)
        numStates *= 3;
      auto decode = [width](uint64_t idx) {
        KnownBits kb(width);
        for (unsigned i = 0; i < width; ++i) {
          uint64_t trit = idx % 3;
          idx /= 3;
          if (trit == 0)
            kb.Zero.setBit(i);
          else if (trit == 1)
            kb.One.setBit(i);
        }
        return kb;
      };
      for (uint64_t li = 0; li < numStates; ++li) {
        KnownBits lhs = decode(li);
        for (uint64_t ri = 0; ri < numStates; ++ri)
          runPair(lhs, decode(ri));
      }
    } else {
      auto randKB = [&]() {
        KnownBits kb(width);
        for (unsigned i = 0; i < width; ++i) {
          uint64_t r = rng() % 4;
          // Bias rhs high bits toward 0 half the time so sub-width shifts
          // and overshift boundaries are both heavily exercised.
          if (r == 0)
            kb.Zero.setBit(i);
          else if (r == 1)
            kb.One.setBit(i);
        }
        return kb;
      };
      for (unsigned iter = 0; iter < 400; ++iter) {
        KnownBits lhs = randKB();
        KnownBits rhs = randKB();
        // Also test sub-width rhs by zeroing high bits above log2(width) + 1.
        if (iter % 2 == 0 && width > 4) {
          unsigned keepBits = (rng() % 8) + 1;
          if (keepBits < width)
            rhs.Zero.setBitsFrom(keepBits);
          rhs.One &= ~rhs.Zero;
        }
        runPair(lhs, rhs);
      }
    }
    module->erase();
  };

  std::mt19937_64 rng(0xC11C711910ULL);
  for (unsigned w = 1; w <= 4; ++w)
    checkWidth(w, /*exhaustive=*/true, rng);

  for (unsigned w :
       {5u, 6u, 7u, 8u, 9u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u})
    checkWidth(w, /*exhaustive=*/false, rng);
}

TEST(KnownBitsTest, ShiftZeroAndWideBitwidths) {
  MLIRContext context;
  context.loadDialect<hw::HWDialect>();
  context.loadDialect<comb::CombDialect>();

  OpBuilder builder(&context);
  Location loc = builder.getUnknownLoc();
  auto module = ModuleOp::create(loc);
  builder.setInsertionPointToEnd(module.getBody());

  // Zero-width shift edge case: must return KnownBits(0) without UB.
  Type i0Ty = builder.getIntegerType(0);
  auto i0Mod = hw::HWModuleOp::create(
      builder, loc, builder.getStringAttr("zero_width"),
      {{builder.getStringAttr("a"), i0Ty, hw::ModulePort::Direction::Input},
       {builder.getStringAttr("b"), i0Ty, hw::ModulePort::Direction::Input}});
  builder.setInsertionPointToStart(i0Mod.getBodyBlock());
  auto shl0 =
      comb::ShlOp::create(builder, loc, i0Mod.getBodyBlock()->getArgument(0),
                          i0Mod.getBodyBlock()->getArgument(1));
  auto shru0 =
      comb::ShrUOp::create(builder, loc, i0Mod.getBodyBlock()->getArgument(0),
                           i0Mod.getBodyBlock()->getArgument(1));
  EXPECT_EQ(comb::computeKnownBits(shl0).getBitWidth(), 0u);
  EXPECT_EQ(comb::computeKnownBits(shru0).getBitWidth(), 0u);

  // Wide shift cases: W = 65537 (non-power-of-2) and W = 1048577.
  auto checkWide = [&](unsigned width, unsigned amtWidth, bool allowOvershift) {
    builder.setInsertionPointToEnd(module.getBody());
    Type aTy = builder.getIntegerType(amtWidth);
    auto mod =
        hw::HWModuleOp::create(builder, loc, builder.getStringAttr("wide"),
                               {{builder.getStringAttr("amt"), aTy,
                                 hw::ModulePort::Direction::Input}});
    builder.setInsertionPointToStart(mod.getBodyBlock());
    Value amt = mod.getBodyBlock()->getArgument(0);
    Value pad =
        hw::ConstantOp::create(builder, loc, APInt::getZero(width - amtWidth));
    Value shiftAmt = comb::ConcatOp::create(builder, loc, ValueRange{pad, amt});
    Value allOnes =
        hw::ConstantOp::create(builder, loc, APInt::getAllOnes(width));
    auto shl = comb::ShlOp::create(builder, loc, allOnes, shiftAmt);
    auto shru = comb::ShrUOp::create(builder, loc, allOnes, shiftAmt);

    KnownBits shlKB = comb::computeKnownBits(shl);
    KnownBits shruKB = comb::computeKnownBits(shru);
    if (allowOvershift) {
      EXPECT_TRUE(shlKB.One.isZero());
      EXPECT_TRUE(shruKB.One.isZero());
    } else {
      unsigned maxShift = (1u << amtWidth) - 1;
      unsigned expectedOnes = width - maxShift;
      EXPECT_EQ(shlKB.One.countl_one(), expectedOnes);
      EXPECT_EQ(shlKB.One.popcount(), expectedOnes);
      EXPECT_EQ(shruKB.One.countr_one(), expectedOnes);
      EXPECT_EQ(shruKB.One.popcount(), expectedOnes);
    }
    EXPECT_TRUE(shlKB.Zero.isZero());
    EXPECT_TRUE(shruKB.Zero.isZero());
  };

  checkWide(65536, 15, /*allowOvershift=*/false);
  checkWide(65536, 16, /*allowOvershift=*/false);
  checkWide(65537, 16, /*allowOvershift=*/false);
  checkWide(65537, 17, /*allowOvershift=*/true);
  checkWide(1048577, 20, /*allowOvershift=*/false);

  // Partial known shift amount with fixed low bits and known-1 bit:
  // W = 257, lhs = all-ones, rhs = 0b...0001????00 (min=64, max=64+60=124).
  builder.setInsertionPointToEnd(module.getBody());
  auto partialMod = hw::HWModuleOp::create(
      builder, loc, builder.getStringAttr("wide_partial"),
      {{builder.getStringAttr("mid"), builder.getIntegerType(4),
        hw::ModulePort::Direction::Input}});
  builder.setInsertionPointToStart(partialMod.getBodyBlock());
  Value hi0 = hw::ConstantOp::create(builder, loc, APInt::getZero(250));
  Value one1 = hw::ConstantOp::create(builder, loc, APInt(1, 1));
  Value lo0 = hw::ConstantOp::create(builder, loc, APInt::getZero(2));
  Value mid = partialMod.getBodyBlock()->getArgument(0);
  Value rhs =
      comb::ConcatOp::create(builder, loc, ValueRange{hi0, one1, mid, lo0});
  Value ones257 = hw::ConstantOp::create(builder, loc, APInt::getAllOnes(257));
  auto shlPart = comb::ShlOp::create(builder, loc, ones257, rhs);
  auto shruPart = comb::ShrUOp::create(builder, loc, ones257, rhs);

  // Possible shifts are {64, 68, ..., 124}: low 64 bits of shl are 0, top 64
  // bits of shru are 0, and bits [124..256] of shl (and [0..132] of shru)
  // are 1.
  KnownBits shlPartKB = comb::computeKnownBits(shlPart, /*maxDepth=*/3);
  EXPECT_EQ(shlPartKB.Zero.countr_one(), 64u);
  EXPECT_EQ(shlPartKB.One.countl_one(), 257u - 124u);

  KnownBits shruPartKB = comb::computeKnownBits(shruPart, /*maxDepth=*/3);
  EXPECT_EQ(shruPartKB.Zero.countl_one(), 64u);
  EXPECT_EQ(shruPartKB.One.countr_one(), 257u - 124u);
}

} // namespace
