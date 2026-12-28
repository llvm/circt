// RUN: circt-opt --rtg-memory-allocation --split-input-file --verify-diagnostics %s

// Computing the allocation end must not wrap in the address width.
rtg.target @target : !rtg.dict<mem_blk: !rtg.isa.memory_block<8>> {
  %0 = rtg.isa.memory_block_declare [250 - 255] : !rtg.isa.memory_block<8>
  rtg.yield %0 : !rtg.isa.memory_block<8>
}

rtg.test @test_size_overflow(mem_blk = %mem_blk: !rtg.isa.memory_block<8>) target @target {
  %idx10 = index.constant 10
  %idx1 = index.constant 1
  // expected-error @below {{memory block not large enough to fit all allocations}}
  %0 = rtg.isa.memory_alloc %mem_blk, %idx10, %idx1 : !rtg.isa.memory_block<8>
}

// -----

// Rounding the allocation start up to an aligned address must not wrap either.
rtg.target @target : !rtg.dict<mem_blk: !rtg.isa.memory_block<8>> {
  %0 = rtg.isa.memory_block_declare [250 - 255] : !rtg.isa.memory_block<8>
  rtg.yield %0 : !rtg.isa.memory_block<8>
}

rtg.test @test_alignment_overflow(mem_blk = %mem_blk: !rtg.isa.memory_block<8>) target @target {
  %idx1 = index.constant 1
  %idx8 = index.constant 8
  // expected-error @below {{memory block not large enough to fit all allocations}}
  %0 = rtg.isa.memory_alloc %mem_blk, %idx1, %idx8 : !rtg.isa.memory_block<8>
}
