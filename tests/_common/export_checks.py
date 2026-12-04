"""Eager, checker, and execution comparisons for native operator regressions."""

import onnx
import torch

import torch_onnx


class _Function(torch.nn.Module):
    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, *args):
        return self.function(*args)


def _compare(function, args, *, opset=18, optimize=False, reference=False, **kwargs):
    model = _Function(function).eval()
    expected = torch.utils._pytree.tree_leaves(model(*args))
    program = torch_onnx.export(
        model, args, opset_version=opset, optimize=optimize, verbose=False, **kwargs
    )
    try:
        onnx.checker.check_model(program.model_proto, full_check=True)
        actual = program.call_reference(*args) if reference else program(*args)
        assert len(actual) == len(expected)
        for result, target in zip(actual, expected, strict=True):
            torch.testing.assert_close(
                result, target, rtol=2e-5, atol=1e-6, equal_nan=True
            )
    finally:
        program.release()
