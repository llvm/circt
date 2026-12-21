//===- ESIRuntimeBitAccessTest.cpp - BitAccess.h helper tests -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Checks the runtime-offset (`*Dyn`) helpers against a bit-at-a-time
// reference, at byte-aligned offsets (whole bytes at a time) and at unaligned
// ones (bit loop), for every width up to 64 bits.
//
//===----------------------------------------------------------------------===//

#include "esi/BitAccess.h"
#include "gtest/gtest.h"

#include <array>
#include <cstdint>
#include <random>

using namespace esi::detail;

namespace {

constexpr std::size_t kBufBytes = 16;
using Buf = std::array<uint8_t, kBufBytes>;

bool getBit(const uint8_t *bytes, std::size_t bit) {
  return (bytes[bit >> 3] >> (bit & 7)) & 1u;
}

void setBit(uint8_t *bytes, std::size_t bit, bool value) {
  uint8_t mask = static_cast<uint8_t>(1u << (bit & 7));
  bytes[bit >> 3] = static_cast<uint8_t>(
      value ? bytes[bit >> 3] | mask
            : bytes[bit >> 3] & static_cast<uint8_t>(~mask));
}

uint64_t refRead(const uint8_t *bytes, std::size_t offset, std::size_t width) {
  uint64_t v = 0;
  for (std::size_t i = 0; i < width; ++i)
    v |= static_cast<uint64_t>(getBit(bytes, offset + i)) << i;
  return v;
}

Buf randomBuf(std::mt19937_64 &rng) {
  Buf b;
  for (uint8_t &x : b)
    x = static_cast<uint8_t>(rng());
  return b;
}

uint64_t mask(std::size_t width) {
  return width == 64 ? ~uint64_t{0} : (uint64_t{1} << width) - 1;
}

// Offsets 0..17 cover byte-aligned (0, 8, 16) and unaligned starts; with
// widths up to 64 the field stays inside kBufBytes.
constexpr std::size_t kMaxOffset = 17;

TEST(BitAccessTest, ReadUnsignedBitsDynMatchesReference) {
  std::mt19937_64 rng(1);
  for (std::size_t offset = 0; offset <= kMaxOffset; ++offset)
    for (std::size_t width = 1; width <= 64; ++width) {
      Buf b = randomBuf(rng);
      EXPECT_EQ(readUnsignedBitsDyn<uint64_t>(b.data(), offset, width),
                refRead(b.data(), offset, width))
          << "offset " << offset << " width " << width;
    }
}

TEST(BitAccessTest, ReadUnsignedBitsDynNarrowStorage) {
  Buf b{};
  for (std::size_t i = 0; i < kBufBytes; ++i)
    b[i] = static_cast<uint8_t>(0xA0 + i);
  for (std::size_t i = 0; i < kBufBytes; ++i)
    EXPECT_EQ(readUnsignedBitsDyn<uint8_t>(b.data(), i * 8, 8), b[i]);
  EXPECT_EQ(readUnsignedBitsDyn<uint16_t>(b.data(), 16, 16), 0xA3A2);
  // Byte-aligned with a trailing partial byte.
  EXPECT_EQ(readUnsignedBitsDyn<uint16_t>(b.data(), 8, 12), 0x2A1);
}

TEST(BitAccessTest, ReadSignedBitsDynSignExtends) {
  std::mt19937_64 rng(2);
  for (std::size_t offset = 0; offset <= kMaxOffset; ++offset)
    for (std::size_t width = 1; width <= 64; ++width) {
      Buf b = randomBuf(rng);
      uint64_t raw = refRead(b.data(), offset, width);
      if (width < 64 && (raw >> (width - 1)) & 1u)
        raw |= ~mask(width);
      EXPECT_EQ(readSignedBitsDyn<int64_t>(b.data(), offset, width),
                static_cast<int64_t>(raw))
          << "offset " << offset << " width " << width;
    }
}

TEST(BitAccessTest, WriteUnsignedBitsDynPreservesNeighbours) {
  std::mt19937_64 rng(3);
  for (std::size_t offset = 0; offset <= kMaxOffset; ++offset)
    for (std::size_t width = 1; width <= 64; ++width) {
      Buf b = randomBuf(rng);
      Buf expected = b;
      uint64_t value = rng();
      for (std::size_t i = 0; i < width; ++i)
        setBit(expected.data(), offset + i, (value >> i) & 1u);
      writeUnsignedBitsDyn<uint64_t>(b.data(), value, offset, width);
      EXPECT_EQ(b, expected) << "offset " << offset << " width " << width;
    }
}

TEST(BitAccessTest, WriteSignedBitsDynRoundTrips) {
  std::mt19937_64 rng(4);
  for (std::size_t offset = 0; offset <= kMaxOffset; ++offset)
    for (std::size_t width = 1; width <= 64; ++width) {
      Buf b = randomBuf(rng);
      // A value representable in `width` bits, negative half the time.
      int64_t value = static_cast<int64_t>(rng() & mask(width));
      if (width < 64 && (value >> (width - 1)) & 1)
        value |= static_cast<int64_t>(~mask(width));
      writeSignedBitsDyn<int64_t>(b.data(), value, offset, width);
      EXPECT_EQ(readSignedBitsDyn<int64_t>(b.data(), offset, width), value)
          << "offset " << offset << " width " << width;
    }
}

TEST(BitAccessTest, CopyBitsInDynMatchesReference) {
  std::mt19937_64 rng(5);
  for (std::size_t offset = 0; offset <= kMaxOffset; ++offset)
    for (std::size_t width = 1; width <= 64; ++width) {
      Buf src = randomBuf(rng);
      Buf dst{};
      Buf expected{};
      for (std::size_t i = 0; i < width; ++i)
        setBit(expected.data(), i, getBit(src.data(), offset + i));
      copyBitsInDyn(src.data(), offset, dst.data(), width);
      EXPECT_EQ(dst, expected) << "offset " << offset << " width " << width;
    }
}

TEST(BitAccessTest, CopyBitsOutDynPreservesNeighbours) {
  std::mt19937_64 rng(6);
  for (std::size_t offset = 0; offset <= kMaxOffset; ++offset)
    for (std::size_t width = 1; width <= 64; ++width) {
      Buf src = randomBuf(rng);
      Buf dst = randomBuf(rng);
      Buf expected = dst;
      for (std::size_t i = 0; i < width; ++i)
        setBit(expected.data(), offset + i, getBit(src.data(), i));
      copyBitsOutDyn(dst.data(), offset, src.data(), width);
      EXPECT_EQ(dst, expected) << "offset " << offset << " width " << width;
    }
}

} // namespace
