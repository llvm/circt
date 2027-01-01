# Intrinsics

Intrinsics provide an implementation-specific way to extend the FIRRTL language
with new operations.

[TOC]

## Motivation

Intrinsics provide a way to add functionality to FIRRTL without having to extend
the FIRRTL language. This allows a fast path for prototyping new operations to 
rapidly respond to output requirements.  Intrinsics maintain strict definitions
and type checking.

## Supported Intrinsics

[include "Dialects/FIRRTLIntrinsics.md.inc"]

## Debug intrinsics

With `-g`, firtool converts a tree of debug intrinsics into Debug dialect
operations. Each child returns a `UInt<0>` handle. Its parent takes that
handle as an operand, either directly or through `node` aliases.

```firrtl
node a = intrinsic(circt_debug_value<name = "a", typeName = "Bool"> : UInt<0>, io.a)
node b = intrinsic(circt_debug_enum<name = "b", typeName = "State", variant_Idle = 0, variant_Busy = 1> : UInt<0>, io.b)
node fields = intrinsic(circt_debug_struct : UInt<0>, a, b)
node port = intrinsic(circt_debug_value<typeName = "Port"> : UInt<0>, fields)
intrinsic(circt_debug_variable<name = "io">, port)
```

| Intrinsic | Operands | Parameters | Debug op |
|---|---|---|---|
| `circt_debug_value` | Ground value or handle | Optional `typeName` | `dbg.value` when typed, otherwise the operand |
| `circt_debug_enum` | Hardware `UInt` | `typeName`, one or more nonnegative `variant_<name>` tags that fit in signed 64 bits | `dbg.enum` |
| `circt_debug_struct` | Named handles in field order | | `dbg.struct` |
| `circt_debug_array` | Unnamed handles of the same lowered type in index order | | `dbg.array` |
| `circt_debug_variable` | Ground value or handle | `name` | `dbg.variable` |

Only struct fields carry a field `name`. Each handle has one debug consumer.
The producer distinguishes a handle from a zero-width hardware signal.
All leaves of a variable must refer to the same declaration, which determines
the variable kind. FIRRTL enum operands are unsupported.

A memory uses `circt_debug_variable` with `name`, `typeName` and no operand.
The pass warns and drops memory variables and debug intrinsics in class bodies.
Without `-g`, firtool erases all `circt_debug_*` intrinsics and their handle aliases.
