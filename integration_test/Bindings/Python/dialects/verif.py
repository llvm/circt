# REQUIRES: bindings_python
# RUN: %PYTHON% %s 2>&1 | FileCheck %s

import circt

from circt.dialects import hw, verif
from circt.ir import (Context, InsertionPoint, IntegerAttr, IntegerType,
                      Location, MLIRError, Module)

with Context() as ctx, Location.unknown():
  circt.register_dialects(ctx)
  m = Module.create()
  with InsertionPoint(m.body):
    i1 = IntegerType.get_signless(1)
    true = hw.ConstantOp(IntegerAttr.get(i1, 1))
    assertOp = verif.AssertOp(true)
    # CHECK: verif.assert %true
    print(assertOp)

    # Labels can be given as plain Python strings.
    labeledOp = verif.AssertOp(true, label="ok")
    assert labeledOp.operation.verify()
    # CHECK: verif.assert %true label "ok" : i1
    print(labeledOp)

    # Passing `None` omits the label.
    unlabeledOp = verif.AssertOp(true, label=None)
    assert unlabeledOp.label is None
    assert unlabeledOp.operation.verify()
    # CHECK: verif.assert %true : i1
    print(unlabeledOp)

    # Empty labels are rejected by the verifier.
    emptyLabelOp = verif.AssertOp(true, label="")
    try:
      emptyLabelOp.operation.verify()
      assert False, "expected empty label to fail verification"
    except MLIRError as e:
      # CHECK: 'verif.assert' op attribute 'label' failed to satisfy constraint: string attribute whose value is non-empty
      print(e)

    # Removing the label makes the op valid again.
    del emptyLabelOp.label
    assert emptyLabelOp.label is None
    assert emptyLabelOp.operation.verify()
    # CHECK: verif.assert %true : i1
    print(emptyLabelOp)
