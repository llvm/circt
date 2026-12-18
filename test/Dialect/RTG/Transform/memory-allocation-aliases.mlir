// RUN: circt-opt --rtg-memory-allocation %s | FileCheck %s --implicit-check-not=rtg.isa.memory_alloc

rtg.target @target : !rtg.dict<a: !rtg.isa.memory_block<32>, b: !rtg.isa.memory_block<32>> {
  %block = rtg.isa.memory_block_declare [0 - 31] : !rtg.isa.memory_block<32>
  rtg.yield %block, %block : !rtg.isa.memory_block<32>, !rtg.isa.memory_block<32>
}

// Both arguments name the same block, so allocations must not overlap.
// CHECK-LABEL: rtg.test @test_aliases
rtg.test @test_aliases(a = %a: !rtg.isa.memory_block<32>, b = %b: !rtg.isa.memory_block<32>) target @target {
  %size = index.constant 7
  %align = index.constant 4
  // CHECK: rtg.constant 0 : i32
  // CHECK-NEXT: {{.*}}rtg.constant 8 : i32
  // CHECK-NEXT: {{.*}}rtg.constant 16 : i32
  %first = rtg.isa.memory_alloc %a, %size, %align : !rtg.isa.memory_block<32>
  %second = rtg.isa.memory_alloc %b, %size, %align : !rtg.isa.memory_block<32>
  %third = rtg.isa.memory_alloc %a, %size, %align : !rtg.isa.memory_block<32>
}

// A new test still starts at the base address.
// CHECK-LABEL: rtg.test @test_reset
rtg.test @test_reset(b = %b: !rtg.isa.memory_block<32>) target @target {
  %size = index.constant 7
  %align = index.constant 4
  // CHECK: rtg.constant 0 : i32
  %mem = rtg.isa.memory_alloc %b, %size, %align : !rtg.isa.memory_block<32>
}
