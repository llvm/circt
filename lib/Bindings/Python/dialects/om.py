#  Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
#  See https://llvm.org/LICENSE.txt for license information.
#  SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

from ._om_ops_gen import *
from .._mlir_libs._circt._om import AnyType, Evaluator as BaseEvaluator, Object as BaseObject, List as BaseList, BasePath as BaseBasePath, BasePathType, Path, PathType, ClassType, ReferenceAttr, ListAttr, ListType, OptionType, OMIntegerAttr, Unknown, Option as BaseOption

from ..ir import Attribute, Diagnostic, DiagnosticSeverity, Module, StringAttr, IntegerAttr, IntegerType
from ..support import attribute_to_var, var_to_attribute

import sys
from dataclasses import fields
from typing import TYPE_CHECKING, Any, Callable, Sequence, TypeVar

if TYPE_CHECKING:
  from _typeshed.stdlib.dataclass import DataclassInstance


# Wrap a base mlir object with high-level object.
def wrap_mlir_object(value):
  # For primitives, return the Python value directly.
  if isinstance(value, (int, float, str, bool, tuple, list, dict)):
    return value

  if isinstance(value, Unknown):
    return value

  if isinstance(value, BaseList):
    return List(value)

  if isinstance(value, BaseBasePath):
    return BasePath(value)

  if isinstance(value, Path):
    return value

  if isinstance(value, BaseOption):
    return Option(value)

  # For objects, return an Object, wrapping the base implementation.
  assert isinstance(value, BaseObject)
  return Object(value)


def om_var_to_attribute(obj, none_on_fail: bool = False) -> ir.Attrbute:
  if isinstance(obj, int):
    return OMIntegerAttr.get(IntegerAttr.get(IntegerType.get_signed(64), obj))
  return var_to_attribute(obj, none_on_fail)


def unwrap_python_object(value):
  if isinstance(value, Option):
    return BaseOption(value)

  # Check if the value is any of our container or custom types.
  if isinstance(value, List):
    return BaseList(value)

  if isinstance(value, BasePath):
    return BaseBasePath(value)

  if isinstance(value, Path):
    return value

  if isinstance(value, Object):
    return BaseObject(value)

  # Otherwise, it must be a primitive, so just return it.
  return value


class Option(BaseOption):
  """An OM value that may be empty.

  Use ``Option.empty(option_type)`` to create an empty option or
  ``Option.some(value[, type])`` to create one with a value.

  ``Option.some`` infers the option type from the value when ``type`` is
  omitted, or validates and uses the explicit ``OptionType`` (for example,
  ``OptionType.get(Type.parse("!om.any"))``). Pass ``context`` to select a
  context explicitly. If omitted or ``None``, it uses ``type.context`` when
  ``type`` is provided, or the context active in a ``with Context():`` block.

  Check ``has_value`` before reading ``value``. Reading an empty option's
  value raises ``ValueError``. Use ``Unknown(option_type)`` for an unknown option.
  """

  @staticmethod
  def empty(option_type: OptionType) -> "Option":
    return Option(BaseOption.empty(option_type))

  @staticmethod
  def some(value: Any,
           type: OptionType | None = None,
           context=None) -> "Option":
    if type is not None and context is None:
      context = type.context
    return Option(BaseOption.some(unwrap_python_object(value), type, context))

  @property
  def value(self):
    return wrap_mlir_object(super().value)


class List(BaseList):

  def __init__(self, obj: BaseList) -> None:
    super().__init__(obj)

  def __getitem__(self, i):
    val = super().__getitem__(i)
    return wrap_mlir_object(val)

  # Support iterating over a List by yielding its elements.
  def __iter__(self):
    for i in range(0, self.__len__()):
      yield self.__getitem__(i)


class BasePath(BaseBasePath):

  @staticmethod
  def get_empty(context=None) -> "BasePath":
    return BasePath(BaseBasePath.get_empty(context))


# Define the Object class by inheriting from the base implementation in C++.
class Object(BaseObject):

  def __init__(self, obj: BaseObject) -> None:
    super().__init__(obj)

  def __getattr__(self, name: str):
    # Call the base method to get a field.
    field = super().__getattr__(name)
    return wrap_mlir_object(field)

  def get_field_loc(self, name: str):
    # Call the base method to get the loc.
    loc = super().get_field_loc(name)
    return loc

  # Support iterating over an Object by yielding its fields.
  def __iter__(self):
    for name in self.field_names:
      yield (name, getattr(self, name))


def _stderr_diagnostic_handler(diagnostic: Diagnostic) -> bool:
  """Write MLIR diagnostics and their notes to stderr."""
  severity = diagnostic.severity.name.lower()
  print(f"{diagnostic.location}: {severity}: {diagnostic.message}",
        file=sys.stderr)
  for note in diagnostic.notes:
    print(f"{note.location}: note: {note.message}", file=sys.stderr)
  sys.stderr.flush()
  return True


# Define the Evaluator class by inheriting from the base implementation in C++.
class Evaluator(BaseEvaluator):

  def __init__(
      self,
      mod: Module,
      diagnostic_handler: Callable[[Diagnostic], bool] |
      None = _stderr_diagnostic_handler,
  ) -> None:
    """Instantiate an Evaluator with a Module.

    By default, diagnostics (including notes) are written to ``sys.stderr``.
    Pass a callable ``diagnostic_handler`` to customize handling, or pass
    ``None`` to leave ``mod.context``'s existing diagnostic handlers untouched.
    """

    # Call the base constructor.
    super().__init__(mod)

    if diagnostic_handler is not None:
      mod.context.attach_diagnostic_handler(diagnostic_handler)

  def instantiate(self, cls: str, *args: Any) -> Object:
    """Instantiate an Object with a class name and actual parameters."""

    # Convert the class name and actual parameters to Attributes within the
    # Evaluator's context.
    with self.module.context:
      # Get the class name from the class name.
      class_name = StringAttr.get(cls)

      # Get the actual parameter Values from the supplied variadic
      # arguments.
      actual_params = [unwrap_python_object(arg) for arg in args]

    # Call the base instantiate method.
    obj = super().instantiate(class_name, actual_params)

    # Return the Object, wrapping the base implementation.
    return Object(obj)
