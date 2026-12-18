// RUN: circt-verilog %s | FileCheck %s
// REQUIRES: slang
// Internal issue in Slang about jump depending on uninitialised value.
// UNSUPPORTED: valgrind

// Example that can create a false combinational loop when removing control flow.
// `flush` is 0 on two separate paths through the DECODE state: one where
// `stall` is set, and one where it is not. Checking for each path separately
// produces the following, where `decode` stands for `state_q == DECODE`:
//
//   flush = ~(decode & stall) & ~(decode & ~stall)
//   stall = valid & ~flush & ~ready
//
// This is logically equivalent to `flush = ~decode`, but structurally `flush`
// and `stall` depend on each other. Instead, `flush` should only depend on the
// state:
//
//   flush = ~decode
//   stall = valid & decode & ~ready

// CHECK-LABEL: hw.module @Controller(
module Controller(
  input  logic clk, rst_n,
  input  logic valid, ready, irq,
  output logic flush
);
  // CHECK-DAG: [[DECODE:%.+]] = comb.icmp ceq %state_q, %false : i1
  // CHECK-DAG: [[FLUSH:%.+]] = comb.xor [[DECODE]], %true : i1
  // CHECK-DAG: [[NOT_READY:%.+]] = comb.xor %ready, %true : i1
  // CHECK-DAG: comb.and %valid, [[DECODE]], [[NOT_READY]] : i1
  // CHECK: hw.output [[FLUSH]] : i1
  typedef enum logic { DECODE, FLUSH } state_t;
  state_t state_q, state_d;

  // Wait for a valid instruction to be accepted, unless it is being flushed.
  wire stall = valid & ~flush & ~ready;

  always_comb begin
    state_d = state_q;
    flush = 1'b0;
    case (state_q)
      DECODE: begin
        if (!stall) begin
          if (irq)
            state_d = FLUSH;
        end
      end
      FLUSH: begin
        flush = 1'b1;
        state_d = DECODE;
      end
    endcase
  end

  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n)
      state_q <= DECODE;
    else
      state_q <= state_d;
endmodule
