// RUN: circt-opt --verify-roundtrip %s
// Basic MLIR operation parser round-tripping

firrtl.circuit "Basic" attributes {
  firrtl.specialization_disable = #firrtl<layerspecialization disable>,
  firrtl.specialization_enable = #firrtl<layerspecialization enable>
  } {
firrtl.extmodule @Basic()

firrtl.module @Top(in %arg0: !firrtl.uint<1>) attributes {portNames = [""]} {}

firrtl.module @Intrinsics(in %ui : !firrtl.uint, in %clock: !firrtl.clock, in %ui1: !firrtl.uint<1>) {
  %size = firrtl.int.sizeof %ui : (!firrtl.uint) -> !firrtl.uint<32>

  %isx = firrtl.int.isX %ui : !firrtl.uint

  %reset = firrtl.asReset %ui1 : (!firrtl.uint<1>) -> !firrtl.reset

  %foo_found = firrtl.int.plusargs.test "foo"
  %bar_found, %bar_value = firrtl.int.plusargs.value "bar" : !firrtl.uint<5>

  %cg0 = firrtl.int.clock_gate %clock, %ui1
  %cg1 = firrtl.int.clock_gate %clock, %ui1, %ui1

  %cg2 = firrtl.int.generic "clock_gate" %clock, %ui1 : (!firrtl.clock, !firrtl.uint<1>) -> !firrtl.clock
  %noargs = firrtl.int.generic "noargs" : () -> !firrtl.uint<32>
  %p = firrtl.int.generic "params" <FORMAT: none = "foobar"> : () -> !firrtl.bundle<x: uint<1>>
  %po = firrtl.int.generic "params_and_operand" <X: i64 = 123> %ui1 : (!firrtl.uint<1>) -> !firrtl.clock
  firrtl.int.generic "inputs" %clock, %ui1, %clock : (!firrtl.clock, !firrtl.uint<1>, !firrtl.clock) -> ()

  %val = firrtl.wire : !firrtl.uint<1>
  firrtl.view "View", <{
    class = "sifive.enterprise.grandcentral.AugmentedBundleType",
    defName = "Bar",
    elements = [
      {
        class = "sifive.enterprise.grandcentral.AugmentedGroundType",
        name = "baz"
      },
      {
        class = "sifive.enterprise.grandcentral.AugmentedGroundType",
        name = "qux"
      }
    ]
  }>, %val, %val : !firrtl.uint<1>, !firrtl.uint<1>
}

firrtl.module @FPGAProbe(
  in %clock: !firrtl.clock,
  in %reset: !firrtl.uint<1>,
  in %in: !firrtl.uint<8>
) {
  firrtl.int.fpga_probe %clock, %in : !firrtl.uint<8>
}

firrtl.option @Platform {
  firrtl.option_case @FPGA
  firrtl.option_case @ASIC
}

firrtl.module private @DefaultTarget(in %clock: !firrtl.clock) {}
firrtl.module private @FPGATarget(in %clock: !firrtl.clock) {}
firrtl.module private @ASICTarget(in %clock: !firrtl.clock) {}

firrtl.module @Foo(in %clock: !firrtl.clock) {
  %inst_clock = firrtl.instance_choice inst interesting_name @DefaultTarget alternatives @Platform
    { @FPGA -> @FPGATarget, @ASIC -> @ASICTarget } (in clock: !firrtl.clock)
  firrtl.matchingconnect %inst_clock, %clock : !firrtl.clock
}

firrtl.layer @LayerA bind {
  firrtl.layer @LayerB inline {}
}

firrtl.module @Layers(
  out %a: !firrtl.probe<uint<1>, @LayerA>,
  out %b: !firrtl.rwprobe<uint<1>, @LayerA::@LayerB>
) {}

firrtl.module @LayersEnabled() attributes {layers = [@LayerA]} {
}

firrtl.module @PropertyArithmetic() {
  %0 = firrtl.integer 1
  %1 = firrtl.integer 2

  %2 = firrtl.integer.add %0, %1 : (!firrtl.integer, !firrtl.integer) -> !firrtl.integer

  %3 = firrtl.integer.mul %0, %1 : (!firrtl.integer, !firrtl.integer) -> !firrtl.integer

  %4 = firrtl.integer.shr %0, %1 : (!firrtl.integer, !firrtl.integer) -> !firrtl.integer

  %5 = firrtl.integer.shl %0, %1 : (!firrtl.integer, !firrtl.integer) -> !firrtl.integer

  %6 = firrtl.integer.and %0, %1 : (!firrtl.integer, !firrtl.integer) -> !firrtl.integer

  %7 = firrtl.integer.or %0, %1 : (!firrtl.integer, !firrtl.integer) -> !firrtl.integer

  %negative = firrtl.integer -2
  %8 = firrtl.integer.not %negative : (!firrtl.integer) -> !firrtl.integer
}

firrtl.module @PropertyStringOps() {
  %0 = firrtl.string "Hello, "
  %1 = firrtl.string "World"
  %2 = firrtl.string "!"

  %3 = firrtl.string.concat %0, %1, %2 : !firrtl.string
}

firrtl.class @ObjectEqFoo() {}

firrtl.module @PropertyPropEq(in %obj: !firrtl.class<@ObjectEqFoo()>,
                             in %ref: !firrtl.anyref) {
  %0 = firrtl.string "hello"
  %1 = firrtl.string "world"

  %2 = firrtl.prop.eq %0, %1 : !firrtl.string

  %3 = firrtl.bool true
  %4 = firrtl.bool false

  %5 = firrtl.prop.eq %3, %4 : !firrtl.bool

  %6 = firrtl.integer 42
  %7 = firrtl.integer 0

  %8 = firrtl.prop.eq %6, %7 : !firrtl.integer

  %9 = firrtl.bool.and %3, %4

  %10 = firrtl.bool.or %3, %4

  %11 = firrtl.bool.xor %3, %4

  %class_eq = firrtl.prop.eq %obj, %obj : !firrtl.class<@ObjectEqFoo()>

  %anyref_eq = firrtl.prop.eq %ref, %ref : !firrtl.anyref
}

firrtl.module @PropertyListOps() {
  %0 = firrtl.integer 0
  %1 = firrtl.integer 1
  %2 = firrtl.integer 2

  %l0 = firrtl.list.create %0, %1 : !firrtl.list<integer>

  %l1 = firrtl.list.create %2 : !firrtl.list<integer>

  %concat = firrtl.list.concat %l0, %l1 : !firrtl.list<integer>
}

firrtl.module @PropertyOptionOps(in %value: !firrtl.integer) {
  %none = firrtl.option.create : !firrtl.option<integer>

  %some = firrtl.option.create %value : !firrtl.option<integer>

  %result = firrtl.option.get_or_else %some, %value : !firrtl.option<integer>
}

firrtl.module @PropertyListLength(in %list: !firrtl.list<list<double>>,
                                 out %length: !firrtl.integer) {
  %0 = firrtl.list.length %list : !firrtl.list<list<double>>
  firrtl.propassign %length, %0 : !firrtl.integer
}

firrtl.module @PropertyListContains(in %obj: !firrtl.class<@ObjectEqFoo()>,
                                   in %ref: !firrtl.anyref) {
  %string = firrtl.string "foo"
  %strings = firrtl.list.create %string : !firrtl.list<string>
  %string_found = firrtl.list.contains %strings, %string : !firrtl.list<string>

  %integer = firrtl.integer 42
  %integers = firrtl.list.create %integer : !firrtl.list<integer>
  %integer_found = firrtl.list.contains %integers, %integer : !firrtl.list<integer>

  %boolean = firrtl.bool true
  %booleans = firrtl.list.create %boolean : !firrtl.list<bool>
  %boolean_found = firrtl.list.contains %booleans, %boolean : !firrtl.list<bool>

  %objects = firrtl.list.create %obj : !firrtl.list<class<@ObjectEqFoo()>>
  %object_found = firrtl.list.contains %objects, %obj : !firrtl.list<class<@ObjectEqFoo()>>

  %refs = firrtl.list.create %ref : !firrtl.list<anyref>
  %ref_found = firrtl.list.contains %refs, %ref : !firrtl.list<anyref>

  %obj_ref = firrtl.object.anyref_cast %obj : !firrtl.class<@ObjectEqFoo()>
  %obj_ref_found = firrtl.list.contains %refs, %obj_ref : !firrtl.list<anyref>
}

firrtl.class @UnknownValueChild() {}
firrtl.module @UnknownValueOp() {
  %0 = firrtl.unknown : !firrtl.integer
  %1 = firrtl.unknown : !firrtl.string
  %2 = firrtl.unknown : !firrtl.class<@UnknownValueChild()>
}

firrtl.extclass @ObjectCreateTarget(
  in first: !firrtl.string,
  in second: !firrtl.integer,
  out result: !firrtl.string
)

firrtl.module @ObjectCreate(
  in %first: !firrtl.string,
  in %second: !firrtl.integer,
  out %output: !firrtl.string
) {
  %obj = firrtl.object.create(%first, %second) : (!firrtl.string, !firrtl.integer) -> !firrtl.class<@ObjectCreateTarget(in first: !firrtl.string, in second: !firrtl.integer, out result: !firrtl.string)>
  %result = firrtl.object.subfield %obj[result] : !firrtl.class<@ObjectCreateTarget(in first: !firrtl.string, in second: !firrtl.integer, out result: !firrtl.string)>
  firrtl.propassign %output, %result : !firrtl.string
}

firrtl.formal @myFormalTestA, @Top {}
firrtl.formal @myFormalTestB, @Top {bound = 42 : i19}
firrtl.formal @myFormalTestC, @Top {} attributes {foo}

firrtl.simulation @mySimulationTestA, @SimulationTop {}
firrtl.simulation @mySimulationTestB, @SimulationTop {bound = 42 : i19}
firrtl.simulation @mySimulationTestC, @SimulationTop {} attributes {foo}

firrtl.extmodule @SimulationTop(
  in clock: !firrtl.clock,
  in init: !firrtl.uint<1>,
  out done: !firrtl.uint<1>,
  out success: !firrtl.uint<1>
)

// Simulation targets may have additional property ports
firrtl.simulation @mySimulationTestWithProps, @SimulationTopWithProps {}

firrtl.extmodule @SimulationTopWithProps(
  in clock: !firrtl.clock,
  in init: !firrtl.uint<1>,
  out done: !firrtl.uint<1>,
  out success: !firrtl.uint<1>,
  in someProp: !firrtl.string,
  out anotherProp: !firrtl.integer
)

// Simulation targets may have additional ports that are composed only
// of non-hardware types
firrtl.simulation @mySimulationTestWithPropAgg, @SimulationTopWithPropAgg {}

firrtl.extmodule @SimulationTopWithPropAgg(
  in clock: !firrtl.clock,
  in init: !firrtl.uint<1>,
  out done: !firrtl.uint<1>,
  out success: !firrtl.uint<1>,
  out status: !firrtl.openbundle<flag: bool, label: string>,
  out listOfProps: !firrtl.openvector<string, 2>
)

firrtl.module @Contracts(in %a: !firrtl.uint<42>, in %b: !firrtl.bundle<x: uint<1337>>) {
  firrtl.contract {}
  firrtl.contract %a, %b : !firrtl.uint<42>, !firrtl.bundle<x: uint<1337>> {
  ^bb0(%arg0: !firrtl.uint<42>, %arg1: !firrtl.bundle<x: uint<1337>>):
  }
}

// Format string support
firrtl.module @FormatString() {

  %time = firrtl.fstring.time : !firrtl.fstring

}

firrtl.module @Fprintf(
  in %clock : !firrtl.clock,
  in %reset : !firrtl.reset,
  in %a : !firrtl.uint<1>
) {
  firrtl.fprintf %clock, %a, "test%d.txt"(%a), "%x, %b"(%a, %reset) {name = "foo"} : !firrtl.clock, !firrtl.uint<1>, !firrtl.uint<1>, !firrtl.uint<1>, !firrtl.reset
}

firrtl.domain @ClockDomain

firrtl.domain @PowerDomain [
  #firrtl.domain.field<"name", !firrtl.string>,
  #firrtl.domain.field<"voltage", !firrtl.integer>,
  #firrtl.domain.field<"alwaysOn", !firrtl.bool>
]

firrtl.domain @RegistryDomain [
  #firrtl.domain.field<"clockGates", !firrtl.registry<path>>
]

firrtl.module @DomainsSubmodule(
  in %A: !firrtl.domain<@ClockDomain()>,
  in %a: !firrtl.uint<1> domains [%A]
) {}

firrtl.module @Domains(
  in %A: !firrtl.domain<@ClockDomain()>,
  in %B: !firrtl.domain<@ClockDomain()>,
  in %a: !firrtl.uint<1> domains [%A],
  out %b: !firrtl.uint<1> domains [%B],
  in %c: !firrtl.uint<1> domains [%C],
  in %C: !firrtl.domain<@ClockDomain()>
) {
  %0 = firrtl.unsafe_domain_cast %a domains[%B] : !firrtl.uint<1> domains[!firrtl.domain<@ClockDomain()>]
  firrtl.matchingconnect %b, %0 : !firrtl.uint<1>

  %foo_A, %foo_a = firrtl.instance foo @DomainsSubmodule(
    in A: !firrtl.domain<@ClockDomain()>,
    in a: !firrtl.uint<1> domains [A]
  )
}

firrtl.module @AnonymousDomains(
  in %arg0: !firrtl.domain<@ClockDomain()>,
  in %a: !firrtl.uint<1> domains [%arg0]
) attributes {
  portNames = ["", "a"]
} {
  %0 = firrtl.unsafe_domain_cast %a domains[%arg0] : !firrtl.uint<1> domains[!firrtl.domain<@ClockDomain()>]
}

// Test domain types with fields
firrtl.module @DomainTypesWithFields(
  in %simple: !firrtl.domain<@ClockDomain()>,
  in %fielded: !firrtl.domain<@PowerDomain(name: !firrtl.string, voltage: !firrtl.integer, alwaysOn: !firrtl.bool)>,
  out %fielded_out: !firrtl.domain<@PowerDomain(name: !firrtl.string, voltage: !firrtl.integer, alwaysOn: !firrtl.bool)>
) {
  %name = firrtl.string "VDD"
  %voltage = firrtl.integer 1800
  %alwaysOn = firrtl.bool true
  %my_domain = firrtl.domain.create(%name, %voltage, %alwaysOn) : !firrtl.domain<@PowerDomain(name: !firrtl.string, voltage: !firrtl.integer, alwaysOn: !firrtl.bool)>

  firrtl.domain.define %fielded_out, %fielded : !firrtl.domain<@PowerDomain(name: !firrtl.string, voltage: !firrtl.integer, alwaysOn: !firrtl.bool)>
}

firrtl.module @DomainAnyRefCast(in %domain: !firrtl.domain<@ClockDomain()>) {
  %0 = firrtl.domain.anyref_cast %domain : !firrtl.domain<@ClockDomain()>
}

firrtl.module @DomainDefine(
  in  %x : !firrtl.domain<@ClockDomain()>,
  out %y : !firrtl.domain<@ClockDomain()>
) {
  firrtl.domain.define %y, %x : !firrtl.domain<@ClockDomain()>
}

firrtl.module private @DefaultTargetWithDomain(in %A: !firrtl.domain<@ClockDomain()>, in %clock: !firrtl.clock domains [%A]) {}
firrtl.module private @FPGATargetWithDomain(in %A: !firrtl.domain<@ClockDomain()>, in %clock: !firrtl.clock domains [%A]) {}
firrtl.module private @ASICTargetWithDomain(in %A: !firrtl.domain<@ClockDomain()>, in %clock: !firrtl.clock domains [%A]) {}

firrtl.module @InstanceChoiceWithDomain(in %A: !firrtl.domain<@ClockDomain()>, in %clock: !firrtl.clock domains [%A]) {
  %inst_A, %inst_clock = firrtl.instance_choice inst interesting_name @DefaultTargetWithDomain alternatives @Platform
    { @FPGA -> @FPGATargetWithDomain, @ASIC -> @ASICTargetWithDomain } (in A: !firrtl.domain<@ClockDomain()>, in clock: !firrtl.clock domains [A])
  firrtl.matchingconnect %inst_clock, %clock : !firrtl.clock
  firrtl.domain.define %inst_A, %A : !firrtl.domain<@ClockDomain()>
}

firrtl.extmodule @CreateAnonDomainChild(in A: !firrtl.domain<@ClockDomain()>)
firrtl.module @CreateAnonDomain() {
  %0 = firrtl.domain.anon : !firrtl.domain<@ClockDomain()>
  %child_A = firrtl.instance child @CreateAnonDomainChild(
    in A: !firrtl.domain<@ClockDomain()>
  )
  firrtl.domain.define %child_A, %0 : !firrtl.domain<@ClockDomain()>
}

firrtl.extmodule @CreateDomainChild(in A: !firrtl.domain<@ClockDomain()>)
firrtl.module @CreateDomain() {
  %my_domain = firrtl.domain.create : !firrtl.domain<@ClockDomain()>
  %child_A = firrtl.instance child @CreateDomainChild(
    in A: !firrtl.domain<@ClockDomain()>
  )
  firrtl.domain.define %child_A, %my_domain : !firrtl.domain<@ClockDomain()>
}

firrtl.module @DomainSubfield() {
  %name = firrtl.string "FastClock"
  %voltage = firrtl.integer 1800
  %alwaysOn = firrtl.bool true

  %domain = firrtl.domain.create (%name, %voltage, %alwaysOn) : !firrtl.domain<@PowerDomain(name: !firrtl.string, voltage: !firrtl.integer, alwaysOn: !firrtl.bool)>

  %extracted_name = firrtl.domain.subfield %domain[name] : !firrtl.domain<@PowerDomain(name: !firrtl.string, voltage: !firrtl.integer, alwaysOn: !firrtl.bool)>

  %extracted_voltage = firrtl.domain.subfield %domain[voltage] : !firrtl.domain<@PowerDomain(name: !firrtl.string, voltage: !firrtl.integer, alwaysOn: !firrtl.bool)>
}

firrtl.module @WireDomainOperands(
  in %A: !firrtl.domain<@ClockDomain()>,
  in %B: !firrtl.domain<@PowerDomain(name: !firrtl.string, voltage: !firrtl.integer, alwaysOn: !firrtl.bool)>
) {
  %w_no_domain = firrtl.wire : !firrtl.uint<1>

  %w_single = firrtl.wire domains[%A] : !firrtl.uint<8> domains[!firrtl.domain<@ClockDomain()>]

  %w_multi = firrtl.wire domains[%A, %B] : !firrtl.uint<16> domains[!firrtl.domain<@ClockDomain()>, !firrtl.domain<@PowerDomain(name: !firrtl.string, voltage: !firrtl.integer, alwaysOn: !firrtl.bool)>]
}

// In a class body.
firrtl.class @AssertInClass(in %cond : !firrtl.bool) {
  %0 = firrtl.string "must be true"
  firrtl.property_assert %cond, %0 : !firrtl.bool
}

// In a module body.
firrtl.module @AssertInModule(in %cond : !firrtl.bool) {
  %0 = firrtl.string "module invariant"
  firrtl.property_assert %cond, %0 : !firrtl.bool
}

// Round-trip test for the `initial` time-zero simulation value attribute on
// `firrtl.reg` and `firrtl.regreset`.
firrtl.module @RegInitial(in %clock: !firrtl.clock, in %reset: !firrtl.uint<1>,
                          in %d: !firrtl.uint<8>, out %q: !firrtl.uint<8>) {
  %r = firrtl.reg %clock {initial = 5 : ui8} : !firrtl.clock, !firrtl.uint<8>
  firrtl.matchingconnect %r, %d : !firrtl.uint<8>

  %c7 = firrtl.constant 7 : !firrtl.uint<8>
  %s = firrtl.regreset %clock, %reset, %c7 {initial = 0 : ui8} : !firrtl.clock, !firrtl.uint<1>, !firrtl.uint<8>, !firrtl.uint<8>

  // Signed register with signed initial value.
  %t = firrtl.reg %clock {initial = -1 : si8} : !firrtl.clock, !firrtl.sint<8>

  firrtl.matchingconnect %q, %r : !firrtl.uint<8>
}

firrtl.module @Registries() {
  %0 = firrtl.registry.create : !firrtl.registry<integer>
  %one = firrtl.integer 1
  firrtl.registry.insert %0, %one : !firrtl.registry<integer>
}

}
