#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = [
#   "circt",
# ]
# ///
# ===----------------------------------------------------------------------===//
#
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# ===----------------------------------------------------------------------===//
"""Python prototype of domaintool using CIRCT's OM Evaluator bindings."""

from __future__ import annotations

import dataclasses
import json
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

import circt
from circt.dialects import om
from circt.ir import Context, Module, SymbolTable, Type


@dataclasses.dataclass(eq=False)
class ClockDomain:
  """ClockDomain specification using object identity (`eq=False`)."""

  name: str
  source: ClockDomain | None = None
  relationship: str = "synchronous"

  def instantiate(
      self,
      evaluator: om.Evaluator,
      basepath: om.BasePath,
      cache: dict[ClockDomain, om.Object],
  ) -> om.Object:
    if self in cache:
      return cache[self]
    opt_any = om.OptionType.get(Type.parse("!om.any"))
    src = (om.Option.some(self.source.instantiate(evaluator, basepath, cache),
                          opt_any)
           if self.source is not None else om.Option.empty(opt_any))
    obj = evaluator.instantiate("ClockDomain", basepath, self.name, src,
                                self.relationship)
    cache[self] = obj
    return obj


def instantiate_module(
    evaluator: om.Evaluator,
    module_name: str,
    basepath: om.BasePath,
    domains: Sequence[om.Object],
) -> om.Object:
  """Instantiate `<module_name>_Class`, assigning domains by ClassType and
  filling unassigned parameters with `om.Unknown`."""
  by_type: dict[Type, list[om.Object]] = defaultdict(list)
  for domain in domains:
    by_type[domain.type].append(domain)

  class_name = f"{module_name}_Class"
  target_cls = SymbolTable(evaluator.module.operation)[class_name]
  formals = [arg.type for arg in target_cls.regions[0].blocks[0].arguments[1:]]

  needed: dict[Type, int] = defaultdict(int)
  for ty in formals:
    if isinstance(ty, om.ClassType):
      needed[ty] += 1
  for ty, count in needed.items():
    got = len(by_type[ty])
    if got != count:
      raise RuntimeError(
          f"class '{class_name}' expects {count} '{ty.name}' parameter(s), "
          f"got {got}")

  iters = {ty: iter(objs) for ty, objs in by_type.items()}
  actuals = [
      next(iters[ty]) if ty in iters else om.Unknown(ty) for ty in formals
  ]
  return evaluator.instantiate(class_name, basepath, *actuals)


def build_clock_spec(
    target: om.Object,
    *,
    async_domains: Iterable[str] = (),
    static_domains: Iterable[str] = (),
) -> dict[str, Any]:
  """Extract ClockDomain outputs from `target` into Clock Spec JSON."""
  async_set = set(async_domains)
  static_set = set(static_domains)

  # Group port associations by ClockDomain object identity (preserving order).
  clock_assocs: dict[om.Object, list[om.Path]] = {}
  for _, val in target:
    if not isinstance(val, om.Object):
      continue
    if not {"domainInfo_out", "associations_out"}.issubset(val.field_names):
      continue
    info, assocs = val.domainInfo_out, val.associations_out
    if (isinstance(info, om.Unknown) and isinstance(info.type, om.ClassType) and
        info.type.name == "ClockDomain"):
      raise RuntimeError("domain of class 'ClockDomain' is unknown")
    if (isinstance(info, om.Object) and info.type.name == "ClockDomain" and
        isinstance(assocs, om.List)):
      clock_assocs.setdefault(info, []).extend(assocs)

  # Enforce unique names by object identity + union-find for sync relationships.
  by_name: dict[str, om.Object] = {}
  parent: dict[str, str] = {}

  def record_name(obj: om.Object, name: str) -> None:
    if name in by_name and by_name[name] != obj:
      raise RuntimeError(
          f"multiple ClockDomains are named '{name}', but Clock Spec JSON "
          "requires unique names")
    by_name[name] = obj

  def find(x: str) -> str:
    parent.setdefault(x, x)
    while parent[x] != x:
      parent[x] = parent[parent[x]]
      x = parent[x]
    return x

  clocks: list[str] = []
  async_ports: list[str] = []
  static_ports: list[str] = []
  sync_ports: dict[str, list[str]] = {}

  for obj, assocs in clock_assocs.items():
    name, source_opt, rel = obj.name_out, obj.source_out, obj.relationship_out
    if not isinstance(name, str) or not isinstance(rel, str):
      raise RuntimeError("ClockDomain has unknown name_out or relationship_out")
    if isinstance(source_opt, om.Unknown):
      raise RuntimeError("ClockDomain has unknown source_out")

    record_name(obj, name)
    find(name)
    if isinstance(source_opt, om.Option) and source_opt.has_value:
      src = source_opt.value
      if not isinstance(src, om.Object) or src.type.name != "ClockDomain":
        raise RuntimeError("source_out must reference a known ClockDomain")
      if not isinstance(src.name_out, str):
        raise RuntimeError("source ClockDomain has unknown name_out")
      record_name(src, src.name_out)
      rl, rm = find(src.name_out), find(name)
      if rl != rm:
        parent[rm] = rl

    ports = []
    for path in assocs:
      if not isinstance(path, om.Path) or path.ref is None:
        raise RuntimeError(f"invalid or deleted association path: {path!r}")
      ports.append(path.ref)

    if name in async_set:
      async_ports.extend(ports)
    elif name in static_set:
      static_ports.extend(ports)
    else:
      clocks.append(name)
      if ports:
        sync_ports.setdefault(name, []).extend(ports)

  clock_entries = []
  for name in clocks:
    leader = find(name)
    rels = ([] if leader == name else [{
        "name_pattern": leader,
        "relationship": "sync",
    }])
    clock_entries.append({
        "name_pattern": name,
        "define_period": f"{name.upper()}_PERIOD",
        "clock_relationships": rels,
    })

  sync_port_entries = [{
      "name_pattern": name,
      "port_patterns": ports,
      "comment": None,
  } for name, ports in sync_ports.items()]

  return {
      "clocks": clock_entries,
      "static_ports": static_ports,
      "asynchronous_ports": async_ports,
      "synchronous_ports": sync_port_entries,
  }


def run_domaintool(
    mlir_source: str,
    *,
    module_name: str,
    domains: Sequence[ClockDomain],
    async_domains: Iterable[str] = (),
    static_domains: Iterable[str] = (),
) -> dict[str, Any]:
  with Context() as ctx:
    circt.register_dialects(ctx)
    mod = Module.parse(mlir_source, ctx)
    ev = om.Evaluator(mod)
    bp = om.BasePath.get_empty(ctx)
    cache: dict[ClockDomain, om.Object] = {}
    domain_objs = [d.instantiate(ev, bp, cache) for d in domains]
    target = instantiate_module(ev, module_name, bp, domain_objs)
    return build_clock_spec(
        target,
        async_domains=async_domains,
        static_domains=static_domains,
    )


def main() -> None:
  if len(sys.argv) > 1:
    with open(sys.argv[1], encoding="utf-8") as f:
      mlir_text = f.read()
  else:
    mlir_text = sys.stdin.read()

  clk_a = ClockDomain(name="A", source=None, relationship="synchronous")
  clk_b = ClockDomain(name="B", source=clk_a, relationship="synchronous")
  spec = run_domaintool(mlir_text, module_name="Foo", domains=[clk_a, clk_b])
  print(json.dumps(spec, indent=2))


if __name__ == "__main__":
  main()
