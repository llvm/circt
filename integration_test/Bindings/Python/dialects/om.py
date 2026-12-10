# REQUIRES: bindings_python
# RUN: %PYTHON% -u %s 2>&1 | FileCheck %s

import circt
from circt.dialects import om
from circt.ir import Context, InsertionPoint, Location, Module, IntegerAttr, IntegerType, Type
from circt.support import var_to_attribute

from dataclasses import dataclass
from typing import Dict

with Context() as ctx, Location.unknown():
  circt.register_dialects(ctx)

  module = Module.parse("""
  module {
    om.class @node() -> (field2: !om.string) {
      %0 = om.constant #om.list<!om.string,["MyThing" : !om.string]> : !om.list<!om.string>
      %1 = om.constant "Component.inst1.foo" : !om.string
      om.class.fields %1 : !om.string
    }

    om.class @comp(
        %inst1_propOut_bore: !om.class.type<@node>,
        %inst2_propOut_bore: !om.class.type<@node>) -> (field2: !om.class.type<@node>, field3: !om.class.type<@node>) {
      om.class.fields %inst1_propOut_bore, %inst2_propOut_bore : !om.class.type<@node>, !om.class.type<@node>
    }

    om.class  @Client() -> (client_omnode_0_OMIROut: !om.class.type<@comp>, node0_OMIROut : !om.class.type<@node>, node1_OMIROut : !om.class.type<@node>) {
      %0 = om.object @node() : () -> !om.class.type<@node>
      %2 = om.object @comp(%0, %0) : (!om.class.type<@node>, !om.class.type<@node>) -> !om.class.type<@comp>

      om.class.fields %2, %0, %0 : !om.class.type<@comp>, !om.class.type<@node>, !om.class.type<@node>
    }

    om.class @Test(%param: !om.integer) -> (field: !om.integer, child: !om.class.type<@Child>, reference: !om.ref, list: !om.list<!om.string>, nest: !om.class.type<@Nest>, true: i1, false: i1) {
      %sym = om.constant #om.ref<<@Root::@x>> : !om.ref

      %c_14 = om.constant #om.integer<14 : si32> : !om.integer
      %0 = om.object @Child(%c_14) : (!om.integer) -> !om.class.type<@Child>


      %list = om.constant #om.list<!om.string, ["X" : !om.string, "Y" : !om.string]> : !om.list<!om.string>

      %c_15 = om.constant #om.integer<15 : si32> : !om.integer
      %1 = om.object @Child(%c_15) : (!om.integer) -> !om.class.type<@Child>
      %list_child = om.list_create %0, %1: !om.class.type<@Child>
      %2 = om.object @Nest(%list_child) : (!om.list<!om.class.type<@Child>>) -> !om.class.type<@Nest>




      %true = om.constant true
      %false = om.constant false

      om.class.fields %param, %0, %sym, %list, %2, %true, %false : !om.integer, !om.class.type<@Child>, !om.ref, !om.list<!om.string>, !om.class.type<@Nest>, i1, i1
    }

    om.class @Child(%0: !om.integer) -> (foo: !om.integer) {
      om.class.fields %0 : !om.integer
    }

    om.class @Nest(%0: !om.list<!om.class.type<@Child>>) -> (list_child: !om.list<!om.class.type<@Child>>) {
      om.class.fields %0 : !om.list<!om.class.type<@Child>>
    }

    hw.module @Root(in %clock: i1) {
      %0 = sv.wire sym @x : !sv.net<i1>
    }

    om.class @Paths(%basepath: !om.frozenbasepath) -> (path: !om.frozenpath, deleted: !om.frozenpath) {
      %0 = om.frozenbasepath_create %basepath "Foo/bar"
      %1 = om.frozenpath_create reference %0 "Bar/baz:Baz>w"

      %3 = om.frozenpath_empty
      om.class.fields %1, %3 : !om.frozenpath, !om.frozenpath
    }

    om.class @Class1(%input: !om.integer) -> (value: !om.integer, input: !om.integer) {
      %0 = om.constant #om.integer<1 : si3> : !om.integer
      om.class.fields %0, %input : !om.integer, !om.integer
    }

    om.class @Class2() -> (value: !om.integer) {
      %0 = om.constant #om.integer<2 : si3> : !om.integer
      om.class.fields %0 : !om.integer
    }

    om.class @IntegerBinaryArithmeticObjectsDelayed() -> (result: !om.integer) {
      %0 = om.object @Class1(%5) : (!om.integer) -> !om.class.type<@Class1>
      %1 = om.object.field %0["value"] : (!om.class.type<@Class1>) -> !om.integer

      %2 = om.object @Class2() : () -> !om.class.type<@Class2>
      %3 = om.object.field %2["value"] : (!om.class.type<@Class2>) -> !om.integer

      %5 = om.integer.add %1, %3 : !om.integer
      om.class.fields %5 : !om.integer
    }
    om.class @AppendList(%head: !om.string, %tail: !om.list<!om.string>) -> (result: !om.list<!om.string>) {
      %0 = om.list_create %head : !om.string
      %1 = om.list_concat %0, %tail : !om.list<!om.string>
      om.class.fields %1 : !om.list<!om.string>
    }
  }
  """)

  evaluator = om.Evaluator(module)

# Test instantiate failure.

try:
  obj = evaluator.instantiate("Test")
except ValueError as e:
  # CHECK: actual parameter list length (0) does not match
  # CHECK: actual parameters:
  # CHECK: formal parameters:
  # CHECK: unable to instantiate object, see previous error(s)
  print(e)

# Test get field failure.

try:
  obj = evaluator.instantiate("Test", 42)
  obj.foo
except ValueError as e:
  # CHECK: field "foo" does not exist
  # CHECK: see current operation:
  # CHECK: unable to get field, see previous error(s)
  print(e)

# Test instantiate success.

obj = evaluator.instantiate("Test", 42)

assert isinstance(obj.type, om.ClassType)

# CHECK: Test
print(obj.type.name)

# CHECK: 42
print(obj.field)

# location of the om.class.field @field
# CHECK: field: loc("-":{{.*}}:{{.*}})
print("field:", obj.get_field_loc("field"))

# CHECK: child.foo: 14
print("child.foo: ", obj.child.foo)
# CHECK: child.foo.loc loc(fused
print("child.foo.loc", obj.child.get_field_loc("foo"))
# CHECK: ('Root', 'x')
print(obj.reference)

for (name, field) in obj:
  # location from om.class.field "child"
  # CHECK: name: child, field: <circt.dialects.om.Object object
  # CHECK-SAME: loc: loc(fused
  # location from om.class.field "field"
  # CHECK: name: field, field: 42
  # CHECK-SAME: loc: loc("-":{{.*}}:{{.*}})
  # location from om.class.field "reference"
  # CHECK: name: reference, field: ('Root', 'x')
  # CHECK-SAME: loc: loc(fused
  loc = obj.get_field_loc(name)
  print(f"name: {name}, field: {field}, loc: {loc}")

print("Check list")
# CHECK: Check list
# CHECK: ['X', 'Y']
print(list(obj.list))
for child in obj.nest.list_child:
  # CHECK: 14
  # CHECK-NEXT: 15
  print(child.foo)

obj = evaluator.instantiate("Client")
object_dict: Dict[om.Object, str] = {}
for field_name, data in obj:
  if isinstance(data, om.Object):
    object_dict[data] = field_name
assert len(object_dict) == 2

obj = evaluator.instantiate("Test", 41)
# CHECK: 41
print(obj.field)

path = om.BasePath.get_empty(evaluator.module.context)
obj = evaluator.instantiate("Paths", path)
print(obj.path)
# CHECK: OMReferenceTarget:~Foo|Foo/bar:Bar/baz:Baz>w
assert obj.path.module == "Baz"
assert obj.path.ref == "w"
assert obj.path.field == ""
assert obj.path.loc is not None

print(obj.deleted)
# CHECK: OMDeleted
assert obj.deleted.module is None
assert obj.deleted.ref is None
assert obj.deleted.field is None
assert obj.deleted.loc is not None

paths_class = [
    cls for cls in module.body
    if hasattr(cls, "sym_name") and cls.sym_name.value == "Paths"
][0]
base_path_type = paths_class.regions[0].blocks[0].arguments[0].type
assert isinstance(base_path_type, om.BasePathType)

paths_ops = paths_class.regions[0].blocks[0].operations
# NOTE: would be nice if this supported [-1] indexing syntax
class_fields_op = paths_ops[len(paths_ops) - 1]
assert len(class_fields_op.operands)
for arg in class_fields_op.operands:
  assert isinstance(arg.type, om.PathType)

delayed = evaluator.instantiate("IntegerBinaryArithmeticObjectsDelayed")

# CHECK: 3
print(delayed.result)

# Test string and list arguments
obj = evaluator.instantiate("AppendList", "a", ["b", "c"])
# CHECK: ['a', 'b', 'c']
print(list(obj.result))

# Test string and list arguments
try:
  obj = evaluator.instantiate("AppendList", "a", [1, "b"])
except TypeError as e:
  # CHECK: List elements must be of the same type
  print(e)

try:
  obj = evaluator.instantiate("AppendList", "a", [])
except TypeError as e:
  # CHECK: Empty list is prohibited now
  print(e)

with Context() as ctx:
  circt.register_dialects(ctx)

  # Signed
  int_attr3 = om.OMIntegerAttr.get(
      IntegerAttr.get(IntegerType.get_signed(64), 42))
  # CHECK: 42
  print(str(int_attr3))

  int_attr4 = om.OMIntegerAttr.get(
      IntegerAttr.get(IntegerType.get_signed(64), -42))
  # CHECK: -42
  print(str(int_attr4))

  # Test AnyType
  any_type = Type.parse("!om.any")
  assert isinstance(any_type, om.AnyType)

  # Test ListType
  list_type = Type.parse("!om.list<!om.any>")
  assert isinstance(list_type, om.ListType)
  assert isinstance(list_type.element_type, om.AnyType)

  # Test OptionType construction and parsing.
  option_type = Type.parse("!om.option<!om.any>")
  assert isinstance(option_type, om.OptionType)
  assert isinstance(option_type.element_type, om.AnyType)
  assert option_type == om.OptionType.get(any_type)

  # Test partial evaluation with multiple inputs and outputs
  module = Module.parse("""
  module {
    om.class @PartialEval(
      %in0: !om.integer,
      %in1: !om.integer,
      %in2: !om.integer,
      %in3: i1
    ) -> (
      out0: !om.integer,
      out1: !om.integer,
      out2: !om.integer,
      out3: !om.integer,
      out4: i1,
      out5: i1
    ) {
      // out0: known constant
      %c42 = om.constant #om.integer<42 : i32> : !om.integer

      // out1: known input (in0)

      // out2: unknown input (in1) propagated through arithmetic
      %sum = om.integer.add %in1, %c42 : !om.integer

      // out3: depends on unknown input (in2) and known input (in0)
      %prod = om.integer.mul %in0, %in2 : !om.integer

      // out4: known boolean constant
      %true = om.constant true

      // out5: unknown boolean input (in3)

      om.class.fields %c42, %in0, %sum, %prod, %true, %in3 :
        !om.integer, !om.integer, !om.integer, !om.integer, i1, i1
    }
    om.class @UnknownList() -> (unknown: !om.list<!om.integer>, empty: !om.list<!om.integer>) {
      %unknown = om.unknown : !om.list<!om.integer>
      %empty = om.list_create : !om.integer
      om.class.fields %unknown, %empty : !om.list<!om.integer>, !om.list<!om.integer>
    }
  }
  """)

  evaluator = om.Evaluator(module)
  om_integer_type = Type.parse("!om.integer")
  i1_type = Type.parse("i1")

  # Instantiate with mix of known and unknown inputs
  obj = evaluator.instantiate("PartialEval", 100, om.Unknown(om_integer_type),
                              om.Unknown(om_integer_type), om.Unknown(i1_type))

  # CHECK: out0 (constant): 42
  print(f"out0 (constant): {obj.out0}")
  # CHECK: out1 (known input): 100
  print(f"out1 (known input): {obj.out1}")
  # CHECK: out2 (unknown input): Unknown(!om.integer)
  print(f"out2 (unknown input): {obj.out2}")
  # CHECK: out3 (depends on unknown): Unknown(!om.integer)
  print(f"out3 (depends on unknown): {obj.out3}")
  # CHECK: out4 (constant bool): True
  print(f"out4 (constant bool): {obj.out4}")
  # CHECK: out5 (unknown bool): Unknown(i1)
  print(f"out5 (unknown bool): {obj.out5}")

  obj = evaluator.instantiate("UnknownList")
  assert isinstance(obj.unknown, om.Unknown)
  assert obj.unknown.type == Type.parse("!om.list<!om.integer>")
  assert isinstance(obj.empty, om.List)
  assert len(obj.empty) == 0

# Test om.property_assert evaluation.

with Context() as ctx, Location.unknown():
  circt.register_dialects(ctx)

  module = Module.parse("""
  module {
    om.class @AssertTrue() -> () {
      %true = om.constant true
      %message = om.constant "should not fail" : !om.string
      om.property_assert %true, %message : i1
      om.class.fields
    }
    om.class @AssertFalse() -> () {
      %false = om.constant false
      %message = om.constant "condition is false" : !om.string
      om.property_assert %false, %message : i1
      om.class.fields
    }
    om.class @AssertUnknown(%cond: i1) -> () {
      %message = om.constant "unknown condition" : !om.string
      om.property_assert %cond, %message : i1
      om.class.fields
    }
  }
  """)

  evaluator = om.Evaluator(module)
  i1_type = Type.parse("i1")

  # Passing assertion should succeed silently.
  obj = evaluator.instantiate("AssertTrue")
  # CHECK: AssertTrue: passed
  print("AssertTrue: passed")

  # Failing assertion should raise ValueError.
  try:
    obj = evaluator.instantiate("AssertFalse")
  except ValueError as e:
    # CHECK: OM property assertion failed: condition is false
    # CHECK: unable to instantiate object, see previous error(s)
    print(e)

  # Unknown condition should not raise an error (best-effort).
  obj = evaluator.instantiate("AssertUnknown", om.Unknown(i1_type))
  # CHECK: AssertUnknown(unknown): passed
  print("AssertUnknown(unknown): passed")

# Test registry values in the evaluator.

with Context() as ctx, Location.unknown():
  circt.register_dialects(ctx)
  module = Module.parse("""
  !items = !om.registry<!om.integer>
  module {
    om.class @Registry() -> (items: !items) {
      %one = om.constant #om.integer<1 : si32> : !om.integer
      %items = om.registry_create %one : !items
      om.class.fields %items : !items
    }
    om.class @Append(%items: !items) -> (items: !items) {
      %two = om.constant #om.integer<2 : si32> : !om.integer
      om.registry_insert %items, %two : !items
      om.class.fields %items : !items
    }
    om.class @UnknownRegistry() -> (items: !items) {
      %unknown = om.unknown : !om.integer
      %items = om.registry_create %unknown : !items
      om.class.fields %items : !items
    }
  }
  """)
  evaluator = om.Evaluator(module)
  items = evaluator.instantiate("Registry").items
  assert isinstance(items, om.List)
  assert list(items) == [1]
  assert sorted(evaluator.instantiate("Append", items).items) == [1, 2]
  assert isinstance(evaluator.instantiate("UnknownRegistry").items, om.Unknown)

# Test option values in the evaluator.

with Context() as ctx:
  circt.register_dialects(ctx)
  module = Module.parse("""
  !option = !om.option<!om.integer>
  module {
    om.class @Options() -> (
        empty: !option, present: !option, unknown: !option,
        cycle: !om.option<!om.any>) {
      %empty = om.option_create : !option
      %integer = om.constant #om.integer<42 : si64> : !om.integer
      %present = om.option_create %integer : !option
      %unknown = om.unknown : !option
      %cycle = om.option_create %payload : !om.option<!om.any>
      %payload = om.any_cast %cycle : (!om.option<!om.any>) -> !om.any
      om.class.fields %empty, %present, %unknown, %cycle :
        !option, !option, !option, !om.option<!om.any>
    }
    om.class @EchoOption(%option: !option) -> (option: !option) {
      om.class.fields %option : !option
    }
  }
  """)
  evaluator = om.Evaluator(module)
  option_type = om.OptionType.get(Type.parse("!om.integer"))
  obj = evaluator.instantiate("Options")
  assert isinstance(obj.empty, om.Option)
  assert obj.empty.type == option_type
  assert not obj.empty.has_value
  assert isinstance(obj.present, om.Option)
  assert obj.present.type == option_type
  assert obj.present.has_value
  assert obj.present.value == 42
  assert isinstance(obj.unknown, om.Unknown)
  assert obj.unknown.type == option_type

  # Payload conversion is lazy, even for a self-referential option.
  assert isinstance(obj.cycle.value, om.Option)

  # Test option construction and evaluator arguments, including returned values.
  empty = om.Option.empty(option_type)
  present = om.Option.some(42)
  assert isinstance(empty, om.Option)
  assert isinstance(present, om.Option)
  assert not evaluator.instantiate("EchoOption", empty).option.has_value
  assert evaluator.instantiate("EchoOption", present).option.value == 42
  assert evaluator.instantiate("EchoOption", obj.present).option.value == 42

  try:
    obj.empty.value
    assert False, "empty option payload was accessible"
  except ValueError as e:
    # CHECK: Cannot get the value of an empty OM option
    print(e)

  try:
    evaluator.instantiate("EchoOption", None)
    assert False, "None was accepted as an option"
  except TypeError as e:
    # CHECK: None is not an OM value; use om.Option.empty(option_type)
    print(e)

# Test Option.some with explicit OptionType<!om.any>, object identity across
# separate instantiate() calls, and custom Evaluator diagnostic_handler.

with Context() as ctx:
  circt.register_dialects(ctx)
  module = Module.parse("""
  module {
    om.class @Domain(%name: !om.string, %source: !om.option<!om.any>) -> (
        name_out: !om.string, source_out: !om.option<!om.any>) {
      om.class.fields %name, %source : !om.string, !om.option<!om.any>
    }
    om.class @Check(%a: !om.class.type<@Domain>, %b: !om.class.type<@Domain>) -> (
        a_out: !om.class.type<@Domain>, same: i1) {
      %a_any = om.any_cast %a : (!om.class.type<@Domain>) -> !om.any
      %b_any = om.any_cast %b : (!om.class.type<@Domain>) -> !om.any
      %src_opt = om.object.field %b["source_out"] : (!om.class.type<@Domain>) -> !om.option<!om.any>
      %src = om.option_get_or_else %src_opt, %b_any : !om.option<!om.any>
      %same = om.prop.eq %src, %a_any : !om.any
      om.class.fields %a, %same : !om.class.type<@Domain>, i1
    }
  }
  """)

  captured = []
  evaluator = om.Evaluator(
      module, diagnostic_handler=lambda d: captured.append(d.message) or True)
  opt_any = om.OptionType.get(Type.parse("!om.any"))
  opt_str = om.OptionType.get(Type.parse("!om.string"))

  a1 = evaluator.instantiate("Domain", "A", om.Option.empty(opt_any))
  a2 = evaluator.instantiate("Domain", "A", om.Option.empty(opt_any))
  b = evaluator.instantiate("Domain", "B", om.Option.some(a1, opt_any))

  assert b.source_out.type == opt_any
  assert b.source_out.has_value
  assert b.source_out.value == a1
  assert b.source_out.value != a2

  same_res = evaluator.instantiate("Check", a1, b)
  assert same_res.same is True
  assert same_res.a_out == a1

  diff_res = evaluator.instantiate("Check", a2, b)
  assert diff_res.same is False

  try:
    om.Option.some(a1, opt_str)
    assert False, "mismatched option element type was accepted"
  except TypeError as e:
    # CHECK: Option payload type does not match OptionType element type
    print(e)

  try:
    evaluator.instantiate("NoSuchClass")
    assert False, "unknown class should fail"
  except ValueError:
    assert any("unknown class name" in msg for msg in captured)
