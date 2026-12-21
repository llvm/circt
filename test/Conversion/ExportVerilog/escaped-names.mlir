// RUN: circt-opt %s -export-verilog -verify-diagnostics -o /dev/null | FileCheck %s --strict-whitespace

!S = !hw.struct<"\\f[0]": i1, "\\f[1]": i4>

module attributes {circt.loweringOptions = "locationInfoStyle=none"} {

  // Issue #8566: Escaped port names and expressions.
  // CHECK-LABEL: module aiger_top(
  // CHECK-NEXT:    input  \a::b ,
  // CHECK-NEXT:           \b[0] ,
  // CHECK-NEXT:    output \c[0]
  // CHECK-NEXT:  );
  // CHECK:         assign \c[0] = ~\b[0] & ~\a::b ;
  hw.module @aiger_top(in %a "a::b" : i1, in %b "b[0]" : i1,
                       out "c[0]" : i1) {
    %true = hw.constant true
    %0 = comb.xor bin %b, %true : i1
    %1 = comb.xor bin %a, %true : i1
    %2 = comb.and bin %0, %1 : i1
    hw.output %2 : i1
  }

  // Escape printable names, uniquify equivalent spellings, and mangle the rest.
  // CHECK-LABEL: module \auto-escape (
  // CHECK:       input \123 ,
  // CHECK-NEXT:        \a[0] ,
  // CHECK-NEXT:        \a[0]_0 ,
  // CHECK-NEXT:        a_b,
  // CHECK-NEXT:        a1,
  // CHECK-NEXT:        a80
  hw.module @"auto-escape"(in %n "123" : i1, in %a "a[0]" : i1,
      in %b "\\a[0]" : i1, in %s "a b" : i1, in %c "a\01" : i1,
      in %u "a\80" : i1) {}

  // Raw-stream emission must terminate typedefs and enum members too.
  // CHECK-LABEL: package \pkg[0] ;
  // CHECK-NEXT:      typedef logic [3:0] \t[0] ;
  // CHECK-NEXT:      typedef enum bit [0:0] {\E[0]_e0 , \E[0]_e1 } \E[0] ;
  sv.package @"\\pkg[0]" {
    hw.typedecl @t, "\\t[0]" : i4
    hw.typedecl @E, "\\E[0]" : !hw.enum<e0, e1>
  }

  // CHECK-LABEL: interface \if[0] ;
  // CHECK-NEXT:    logic [3:0] \sig[0] ;
  // CHECK-NEXT:    modport \mp[0] (input \sig[0] );
  sv.interface @"\\if[0]" {
    sv.interface.signal @"\\sig[0]" : i4
    sv.interface.modport @"\\mp[0]" (input @"\\sig[0]")
  }

  // An empty module has no intervening port-list whitespace.
  // CHECK-LABEL: module \empty[0] ();
  hw.module @"\\empty[0]"() {}

  // Parameter references before operators, closing parentheses, and colons.
  // CHECK-LABEL: module \sub[0]
  // CHECK-NEXT:    #(parameter [3:0] \P[0] = 4,
  // CHECK-NEXT:      parameter       \N[0] = 8) (
  // CHECK:         \in[1] [0:1],
  // CHECK-NEXT:    input  [\N[0] - 1:0] \x[0] ,
  // CHECK-NEXT:    input  [\N[0] :0]    \y[0] ,
  // CHECK:         assign \out[1] = $clog2($unsigned(\N[0] )) + \N[0] + 1;
  hw.module @"\\sub[0]"<"\\P[0]": i4 = 4, "\\N[0]": i32 = 8>(
      in %in0 "\\in[0]" : i4,
      in %in1 "\\in[1]" : !hw.uarray<2xi4>,
      in %x "\\x[0]" : !hw.int<#hw.param.decl.ref<"\\N[0]">>,
      in %y "\\y[0]" : !hw.int<#hw.param.expr.add<1, #hw.param.decl.ref<"\\N[0]">>>,
      out "\\out[1]" : i32) {
    %cl = hw.param.value i32 = #hw.param.expr.clog2<#hw.param.decl.ref<"\\N[0]">>
    %p1 = hw.param.value i32 = #hw.param.expr.add<1, #hw.param.decl.ref<"\\N[0]">>
    %1 = comb.add %cl, %p1 : i32
    hw.output %1 : i32
  }

  // Named parameter connections must terminate both the name and its value.
  // CHECK-LABEL: module instances
  // CHECK:       localparam [3:0] \lp[0] = \W[0] ;
  // CHECK:       \sub[0] #(
  // CHECK-NEXT:    .\P[0] (\W[0] )
  // CHECK-NEXT:  ) \inst[0] (
  // CHECK-NEXT:    .\in[0]  (a),
  hw.module @instances<"\\W[0]": i4 = 4>(
      in %a : i4, in %u : !hw.uarray<2xi4>, in %x : i8, in %y : i9) {
    %lp = sv.localparam {name = "\\lp[0]", value = #hw.param.decl.ref<"\\W[0]"> : i4} : i4
    %out = hw.instance "\\inst[0]" @"\\sub[0]"<"\\P[0]": i4 = #hw.param.decl.ref<"\\W[0]">, "\\N[0]": i32 = 8>(
        "\\in[0]": %a: i4, "\\in[1]": %u: !hw.uarray<2xi4>,
        "\\x[0]": %x: i8, "\\y[0]": %y: i9) -> ("\\out[1]": i32)
  }

  // Struct fields and qualified types are emitted through raw streams, while
  // field accesses, enum references, and interface accesses use token streams.
  // CHECK-LABEL: module fields(
  // CHECK:       input  struct packed {logic \f[0] ; logic [3:0] \f[1] ; }
  // CHECK:       input  \pkg[0] ::\t[0] [1:0]
  // CHECK:       output \pkg[0] ::\E[0]
  // CHECK:       \if[0] \ifi[0] ();
  // CHECK:       assign \ifi[0] .\sig[0] = s.\f[1] ;
  // CHECK:       assign q = \ifi[0] .\sig[0] ;
  // CHECK:       assign e = \pkg[0] ::\E[0]_e0 ;
  // CHECK:       assign s_out = '{\f[0] : s.\f[0] , \f[1] : s.\f[1] };
  hw.module @fields(
      in %s : !S, in %p : !hw.array<2x!hw.typealias<@"\\pkg[0]"::@t, i4>>,
      out q : i4, out e : !hw.typealias<@"\\pkg[0]"::@E, !hw.enum<e0, e1>>,
      out s_out : !S) {
    %f0 = hw.struct_extract %s["\\f[0]"] : !S
    %f1 = hw.struct_extract %s["\\f[1]"] : !S
    %ifi = sv.interface.instance name "\\ifi[0]" : !sv.interface<@"\\if[0]">
    sv.interface.signal.assign %ifi(@"\\if[0]"::@"\\sig[0]") = %f1 : i4
    %sig = sv.interface.signal.read %ifi(@"\\if[0]"::@"\\sig[0]") : i4
    %e = hw.enum.constant e0 : !hw.typealias<@"\\pkg[0]"::@E, !hw.enum<e0, e1>>
    %s_out = hw.struct_inject %s["\\f[0]"], %f0 : !S
    hw.output %sig, %e, %s_out : i4, !hw.typealias<@"\\pkg[0]"::@E, !hw.enum<e0, e1>>, !S
  }

  // Padding names must use legalized field names too.
  // CHECK-LABEL: module union_fields(
  // CHECK:       input union packed {logic [15:0] raw;
  // CHECK-SAME:   struct packed {logic [3:0] \__pre_padding_bad.name ; logic [9:0] \bad.name ; logic [1:0] \__post_padding_bad.name ;} \bad.name ;} u
  hw.module @union_fields(in %u : !hw.union<raw: i16, bad.name: i10 offset 2>) {}

  // Hierarchical names and bind references need termination at each component.
  hw.hierpath @hp [@"\\xmr_top"::@inst, @"\\xmr_sub"::@sig]

  // CHECK-LABEL: module \xmr_sub (
  // CHECK:         wire \sig[0] = \in[0] ;
  hw.module @"\\xmr_sub"(in %in "\\in[0]" : i1) {
    %w = sv.wire sym @sig name "\\sig[0]" : !sv.net<i1>
    sv.assign %w, %in : !sv.net<i1>, i1
  }

  // CHECK-LABEL: module \xmr_top (
  // CHECK:         \xmr_sub \inst[0] (
  // CHECK-NEXT:      .\in[0] (\a[0] )
  // CHECK-NEXT:    );
  // CHECK-NEXT:    // verb \a[0] , \xmr_sub ;
  // CHECK-NEXT:    assign \b[0] = \xmr_top .\inst[0] .\sig[0] ;
  // CHECK-NEXT:    assign \c[0] = \p[0] .\q[0] .\r[0] ;
  hw.module @"\\xmr_top"(in %a "\\a[0]" : i1, out "\\b[0]" : i1, out "\\c[0]" : i1) {
    hw.instance "\\inst[0]" sym @inst @"\\xmr_sub"("\\in[0]": %a: i1) -> ()
    hw.instance "\\bound[0]" sym @bound @"\\xmr_sub"("\\in[0]": %a: i1) -> () {doNotPrint}
    %ref = sv.xmr.ref @hp : !sv.net<i1>
    %v1 = sv.read_inout %ref : !sv.net<i1>
    %xmr = sv.xmr "\\p[0]", "\\q[0]", "\\r[0]" : !sv.net<i1>
    %v2 = sv.read_inout %xmr : !sv.net<i1>
    sv.verbatim "// verb {{0}}, {{1}};" (%a) : i1 {symbols = [@"\\xmr_sub"]}
    hw.output %v1, %v2 : i1, i1
  }

  // CHECK: bind \xmr_top \xmr_sub \bound[0] (
  // CHECK-NEXT:   .\in[0] (\a[0] )
  // CHECK-NEXT: );
  sv.bind #hw.innerNameRef<@"\\xmr_top"::@bound>
}
