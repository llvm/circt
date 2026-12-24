// RUN: circt-translate --import-verilog --verify-diagnostics --split-input-file %s
// REQUIRES: slang

// Internal issue in Slang v3 about jump depending on uninitialised value.
// UNSUPPORTED: valgrind

// expected-error @below {{expected ';'}}
module Foo 4;
endmodule

// -----
// expected-note @below {{expanded from macro 'FOO'}}
`define FOO input
// expected-note @below {{expanded from macro 'BAR'}}
`define BAR `FOO
// expected-error @below {{expected identifier}}
module Bar(`BAR);
endmodule

// -----
module Foo;
  mailbox a;
  string b;
  // expected-error @below {{value of type 'string' cannot be assigned to type 'mailbox#(untyped)'}}
  initial a = b;
endmodule

// -----
module Foo;
  // expected-error @below {{unsupported module member}}
  nettype real x;
endmodule

// -----
module Foo;
  // expected-error @+2 {{unsupported type}}
  // expected-note @+1 {{untyped}}
  interconnect x;
endmodule

// -----
module Foo;
  int x;
  bit y;
  // expected-error @below {{unsupported non-blocking assignment timing control: SignalEvent}}
  initial x <= @y x;
endmodule

// -----
module Foo;
  int x;
  // expected-error @below {{implicit events cannot be used here}}
  initial x = @* x;
endmodule

// -----
module Foo;
  int a;
  // expected-error @below {{unsupported statement}}
  initial release a;
endmodule

// -----
module Foo;
  bit x, y;
  // expected-error @below {{match patterns in if conditions not supported}}
  initial if (x matches 42) x = y;
endmodule

// -----
module Foo;
  int a, b[3];
  // expected-error @below {{unpacked arrays in 'inside' expressions not supported}}
  int c = a inside { b };
endmodule

// -----
module Foo;
  int a, b, c;
  int j;
  initial begin
    // expected-error @below {{streaming operator target size 32 does not fit source size 96}}
    j = {>>{ a, b, c }}; // error: j is 32 bits < 96 bits
  end
endmodule


// -----
module Foo;
  int a, b, c;
  int j;
  initial begin
    // expected-error @below {{streaming operator target size 96 does not fit source size 23}}
    {>>{ a, b, c }} = 23'b1;
  end
endmodule

// -----
module Foo;
  initial begin
    logic [15:0] vec_0;
    logic [47:0] vec_1;
    logic arr [63:0];
    int c;
    // expected-error @below {{Moore only support streaming concatenation with fixed size 'with expression'}}
    vec_1 = {<<byte{vec_0, arr with [c:0]}};
  end
endmodule

// -----
module Foo;
  initial begin
    int my_queue[];
    logic [31:0] vec_0;
    // expected-error @below {{expression of type '!moore.open_uarray<i32>' cannot be cast to a simple bit vector}}
    vec_0 = {<<byte{my_queue}};
  end
endmodule

// -----
module Foo;
  // expected-remark @below {{hello}}
  $info("hello");
  // expected-warning @below {{hello}}
  $warning("hello");
endmodule

// -----
module Foo;
  // expected-error @below {{hello}}
  $error("hello");
endmodule

// -----
module Foo;
  // expected-error @below {{hello}}
  $fatal(0, "hello");
endmodule

// -----
function time Foo;
  // expected-error @below {{time value is larger than 18446744073709549568 fs}}
  return 100000s;
endfunction

// -----
module Foo;
  // expected-error @below {{unsupported type: associative arrays with wildcard index}}
  int x[*];
endmodule

// -----
function void foo;
  struct packed { time t; } a;
  int b;
  // expected-error @below {{contains a time type}}
  a = b;
endfunction

// -----
function void foo;
  int a;
  struct packed { time t; } b;
  // expected-error @below {{contains a time type}}
  a = b;
endfunction

// -----
module Foo;
  logic a;
  string b;
  // expected-error @below {{expected integer argument for `$past`}}
  assert property (@(posedge a) $past(b));
endmodule

// -----
module Foo;
  logic a, clk;
  // expected-error @below {{second argument for `$rose` is not yet supported}}
  assert property (@(posedge clk) $rose(a, @(posedge clk)));
endmodule

// -----
module Foo;
  logic a, clk;
  // expected-remark @below {{declared here}}
  int n;
  // NOTE: We expect Slang to error out on this condition
  // expected-error @below {{reference to non-constant variable 'n' is not allowed in a constant expression}}
  assert property (@(posedge clk) $past(a, n));
endmodule

// -----
module Foo;
  logic a, clk;
  // NOTE: We expect Slang to error out on this condition
  // expected-error @below {{'number_of_ticks' argument must be greater than or equal to 1}}
  assert property (@(posedge clk) $past(a, 0));
endmodule

// -----
module Foo;
  logic a, en, clk;
  // expected-error @below {{`$past` with 3 arguments is not yet supported}}
  assert property (@(posedge clk) $past(a, 1, en));
endmodule

// -----
module Foo;
  logic a, clk;
  // expected-error @below {{sampled value functions are only supported with posedge clocks}}
  assert property (@(negedge clk) $rose(a));
endmodule

// -----
module Foo;
  logic a, clk1, clk2;
  // expected-error @below {{sampled value functions with multiple event triggers are not supported}}
  assert property (@(posedge clk1 or posedge clk2) $rose(a));
endmodule

// -----
module Foo;
  int a;
  // expected-error @below {{sequence has no explicit clocking event and one cannot be inferred from context}}
  assert property (a);
endmodule

// -----
module Foo;
  int inp[];
  int tmp[];
  initial begin
    // expected-error @below {{unsupported system call `$size`}}
    tmp = new[$size(inp)];
  end
endmodule

// -----
module Foo;
  reg i;
  wire o;
  // expected-error @below {{unsupported delay with rise/fall/turn-off}}
  assign #(1, 2) o = i;
endmodule

// -----
module Foo;
  string s;
  byte b;
  initial begin
    // expected-error @below {{string index assignment not supported}}
    s[0] = b;
  end
endmodule

// -----
interface Inner;
  logic x;
endinterface

interface Outer;
  Inner nested();
  logic y;
endinterface

module UsesOuter;
  // expected-error @below {{nested interface instances are not supported: `nested` inside `o`}}
  Outer o();
endmodule

// -----
module Foo;
	int v = 1;

  // expected-error @+2 {{cannot mix continuous and procedural assignments to variable 'v'}}
  // expected-remark @-3 {{also assigned here}}
	assign v = 12;
endmodule

// -----
module Foo;
	int v;

  // expected-error @+3 {{cannot have multiple continuous assignments to variable 'v'}}
  // expected-remark @below {{also assigned here}}
	assign v = 12;
	assign v = 13;
endmodule

// -----
module Foo;
	wire clk = 0;
	int v;

  // expected-error @+3 {{cannot mix continuous and procedural assignments to variable 'v'}}
  // expected-remark @below {{also assigned here}}
	assign v = 12;
	always @(posedge clk) v <= ~v;
endmodule

// -----
module Foo;
	wire clk = 0;
	int v;

  // expected-error @+3 {{cannot mix continuous and procedural assignments to variable 'v'}}
  // expected-remark @below {{also assigned here}}
	always @(posedge clk) v <= ~v;
	assign v = 12;
endmodule

// -----
module Foo;
  logic a;

  // expected-error @below {{'always' procedure does not advance time and so will create a simulation deadlock}}
  always a = ~a;
endmodule

// -----

module drive_strength_prim;
    logic A, B, Q;
    // expected-error @below {{primitive instances with explicit drive strengths are not supported.}}
    and (pull0, strong1) a (Q, A, B);
endmodule

// -----

module multi_delay_input_prim;
    logic A, B, Q;
    // expected-error @below {{only primitives that specify a single delay are currently supported.}}
    and #(5, 5) a (Q, A, B);
endmodule


// -----

module multi_delay_noutput_prim;
    wire A, Q;
    // expected-error @below {{only primitives that specify a single delay are currently supported.}}
    not #(5, 5) n (Q, A);
endmodule

// -----

module multi_delay_threestate_prim;
    wire A, E, Q;
    // expected-error @below {{only primitives that specify a single delay are currently supported.}}
    bufif0 #(5, 5, 5) b (Q, A, E);
endmodule

// -----

module multi_delay_mos_prim;
    wire A, E, Q;
    // expected-error @below {{only primitives that specify a single delay are currently supported.}}
    pmos #(5, 5, 5) p (Q, A, E);
endmodule

// -----

module multi_delay_cmos_prim;
    wire A, N, P, Q;
    // expected-error @below {{only primitives that specify a single delay are currently supported.}}
    cmos #(5, 5, 5) c (Q, A, N, P);
endmodule

// -----

module wide_output_threestate_prim;
    wire [1:0] Q;
    wire A, E;
    // expected-error @below {{output of a three-state gate primitive must be 1 bit}}
    bufif1 b (Q, A, E);
endmodule

// -----

module non_integral_output_threestate_prim;
    real Q;
    wire A, E;
    // expected-error @below {{output of a three-state gate primitive must be 1 bit}}
    notif0 n (Q, A, E);
endmodule

// -----

module wide_output_mos_prim;
    wire [1:0] Q;
    wire A, E;
    // expected-error @below {{MOS switch output must be 1 bit}}
    nmos n (Q, A, E);
endmodule

// -----

module non_integral_output_mos_prim;
    real Q;
    wire A, E;
    // expected-error @below {{MOS switch output must be 1 bit}}
    pmos p (Q, A, E);
endmodule

// -----

module wide_output_cmos_prim;
    wire [1:0] Q;
    wire A, N, P;
    // expected-error @below {{CMOS switch output must be 1 bit}}
    cmos c (Q, A, N, P);
endmodule

// -----

module non_integral_output_cmos_prim;
    real Q;
    wire A, N, P;
    // expected-error @below {{CMOS switch output must be 1 bit}}
    rcmos c (Q, A, N, P);
endmodule

// -----

module unsupported_prim(inout A, inout B);
    // expected-error @below {{unsupported instance of primitive `tran`}}
    tran u1 (A, B);
endmodule

// -----

module ReadMemAssoc;
  logic [7:0] amem[int];
  initial begin
    // expected-error @below {{unsupported: $readmem into associative array}}
    $readmemh("mem.data", amem);
  end
endmodule

// -----

module ReadMemDynamic;
  logic [7:0] dmem [];
  initial begin
    // expected-error @below {{unsupported: $readmem into dynamic array}}
    $readmemh("mem.data", dmem);
  end
endmodule

// -----

module ReadMemIndexedSelect;
  logic [7:0] mem [0:255];
  int i;
  initial begin
    // expected-error @below {{unsupported: indexed part-select on $readmem memory}}
    $readmemh("mem.data", mem[i+:8]);
  end
endmodule

// -----

module Foo(inout [9000:0] x);
endmodule

module Bar;
  wire [41:0] y;
  // expected-error @below {{inout port `x` expects '!moore.net<l9001>' but is connected to '!moore.net<l42>'}}
  Foo foo(y);
endmodule

// -----

typedef struct packed { logic x; logic y; } Pair;

module Foo(inout Pair p);
endmodule

module Bar;
  wire [1:0] y;
  // expected-error @below {{inout port `p` expects '!moore.net<struct<{x: l1, y: l1}>>' but is connected to '!moore.net<l2>'}}
  Foo foo(y);
endmodule

// -----

module InvalidOpenArrayAssign;
  logic [7 : 0] bytes[3] = '{1, 2, 3};
  // expected-error @below {{no implicit conversion from 'logic[7:0]$[3]' to 'string$[]'}}
  string strDynArr[] = bytes;
endmodule

// -----

module UnsupportedOutputArgument;
  task f(output int x[$]); endtask
  int q[$];
  // expected-error @below {{queue lvalue range selections are not supported}}
  initial f(q[0:1]);
endmodule

// -----

typedef struct packed { bit x; bit y; } Pair;

function automatic void useRef(ref Pair p);
endfunction

module Foo;
  bit [1:0] z;
  // expected-error @below {{ref argument `p` expects '!moore.ref<struct<{x: i1, y: i1}>>' but call provides '!moore.ref<i2>'}}
  initial useRef(z);
endmodule

// -----

// expected-error @below {{sequential UDP `udp_mixed_latch` specifies input `clk` with both edge and level sensitivity; mixed latch/flip-flop models are not supported}}
primitive udp_mixed_latch(q, clk, d);
  output reg q;
  input clk, d;
  table
    1 0 : ? : 0 ;
    (01) 0 : ? : 0 ;
    (01) 1 : ? : 1 ;
  endtable
endprimitive

module TestMixedLatch(input logic clk, input logic d, output logic q);
  udp_mixed_latch u_latch (q, clk, d);
endmodule

// -----

// expected-error @below {{unsupported sequential UDP `udp_multi_clock` with multiple distinct edge-sensitive signals}}
primitive udp_multi_clock(q, clk1, clk2, d);
  output reg q;
  input clk1, clk2, d;
  table
    (01) ? 0 : ? : 0 ;
    ? (01) 1 : ? : 1 ;
  endtable
endprimitive

module TestMultiClock(input logic clk1, input logic clk2, input logic d, output logic q);
  udp_multi_clock u_mc (q, clk1, clk2, d);
endmodule

// -----

// expected-error @below {{sequential UDP `udp_async_state_dep` specifies asynchronous row depending on internal state; feedback loops in asynchronous control are not supported}}
primitive udp_async_state_dep(q, clk, rst, d);
  output reg q;
  input clk, rst, d;
  table
    ? 1 ? : 1 : 0 ;
    (01) 0 0 : ? : 0 ;
    (01) 0 1 : ? : 1 ;
  endtable
endprimitive

module TestAsyncStateDep(input logic clk, input logic rst, input logic d, output logic q);
  udp_async_state_dep u_asd (q, clk, rst, d);
endmodule

// -----

// expected-error @below {{sequential UDP `udp_async_on_data` specifies asynchronous control on data input port; only dedicated clear/preset lines are supported}}
primitive udp_async_on_data(q, clk, d);
  output reg q;
  input clk, d;
  table
    ?    1 : ? : 0 ;
    (01) 0 : ? : 0 ;
    (01) 1 : ? : 1 ;
  endtable
endprimitive

module TestAsyncOnData(input logic clk, input logic d, output logic q);
  udp_async_on_data u_aod (q, clk, d);
endmodule

// -----

// expected-error @below {{sequential UDP `udp_sync_on_active_async` defines synchronous transitions conditioned on active asynchronous clear/preset}}
primitive udp_sync_on_active_async(q, clk, rst, d);
  output reg q;
  input clk, rst, d;
  table
    ?    1 ? : ? : 0 ;
    (01) 1 0 : ? : 0 ;
    (01) 1 1 : ? : 1 ;
  endtable
endprimitive

module TestSyncOnActiveAsync(input logic clk, input logic rst, input logic d, output logic q);
  udp_sync_on_active_async u_soaa (q, clk, rst, d);
endmodule

// -----

// expected-error @below {{unsupported sequential UDP `udp_no_active_transitions` without active transitions}}
primitive udp_no_active_transitions(q, d);
  output reg q;
  input d;
  table
    ? : ? : - ;
  endtable
endprimitive

module TestNoActiveTransitions(input logic d, output logic q);
  udp_no_active_transitions u_nat (q, d);
endmodule

// -----

// expected-error @below {{dual-edge sequential UDP `udp_dual_edge` is not supported yet}}
primitive udp_dual_edge(q, clk, d);
  output reg q;
  input clk, d;
  table
    (01) 0 : ? : 0 ;
    (01) 1 : ? : 1 ;
    (10) 0 : ? : 0 ;
    (10) 1 : ? : 1 ;
  endtable
endprimitive

module TestDualEdge(input logic clk, input logic d, output logic q);
  udp_dual_edge u_de (q, clk, d);
endmodule

// -----

// expected-error @below {{dual-edge sequential UDP `udp_wildcard_edge` is not supported yet}}
primitive udp_wildcard_edge(q, clk, d);
  output reg q;
  input clk, d;
  table
    * 0 : ? : 0 ;
  endtable
endprimitive

module TestWildcardEdge(input logic clk, input logic d, output logic q);
  udp_wildcard_edge u_we (q, clk, d);
endmodule

// -----

// Verify unpacked array concatenations reject non-fixed-size array operands.
module TestUnpackedConcatDynamicOperand;
  int dyn[];
  int arr[2];
  initial begin
    // expected-error @below {{unsupported non-fixed-size array operand of type '!moore.open_uarray<i32>' in unpacked array concatenation}}
    arr = {dyn, 1};
  end
endmodule
