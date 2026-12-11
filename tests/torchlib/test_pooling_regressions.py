"""Pooling divisor, padding, and dynamic-shape regressions."""

import onnx
import pytest
import torch
import torch.nn.functional as F
from _common.export_checks import _compare, _Function

import torch_onnx


@pytest.mark.parametrize("kind", ["max", "avg"])
@pytest.mark.parametrize("optimize", [False, True])
def test_padded_ceil_pool_preserves_final_window_shape(kind, optimize):
    # pytorch/pytorch#208444.
    function = F.max_pool2d if kind == "max" else F.avg_pool2d
    from onnx.reference import ReferenceEvaluator

    model = _Function(lambda x: function(x, 2, padding=1, ceil_mode=True)).eval()
    x = torch.arange(98.0).reshape(1, 2, 7, 7)
    program = torch_onnx.export(
        model, (x,), opset_version=18, optimize=optimize, verbose=False
    )
    try:
        # ONNX 1.23.2 AveragePool shape inference counts an excluded final window.
        # Its reference execution and ORT agree with eager's 4x4 output.
        onnx.checker.check_model(program.model_proto, full_check=kind == "max")
        expected = model(x)
        assert tuple(program.model.graph.outputs[0].shape) == tuple(expected.shape)
        reference = ReferenceEvaluator(program.model_proto).run(
            None, {program.model.graph.inputs[0].name: x.numpy()}
        )[0]
        torch.testing.assert_close(torch.from_numpy(reference), expected)
        torch.testing.assert_close(program(x)[0], expected)
    finally:
        program.release()


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("ceil_mode", [False, True])
@pytest.mark.parametrize("count_include_pad", [False, True])
def test_average_pool_divisor_override(ndim, ceil_mode, count_include_pad, optimize):
    # pytorch/pytorch#207666: partial ceil windows must use the override too.
    pool = F.avg_pool2d if ndim == 2 else F.avg_pool3d
    x = torch.arange(1, 1 + 5**ndim, dtype=torch.float32).reshape(1, 1, *([5] * ndim))
    _compare(
        lambda value: pool(
            value,
            3,
            3,
            padding=1,
            ceil_mode=ceil_mode,
            count_include_pad=count_include_pad,
            divisor_override=5,
        ),
        (x,),
        optimize=optimize,
    )


def test_pool_override_dynamic_partial_windows():
    def function(x):
        return F.avg_pool2d(x, 3, 2, padding=1, ceil_mode=True, divisor_override=-3)

    program = torch_onnx.export(
        _Function(function).eval(),
        (torch.ones(1, 2, 4, 4),),
        dynamic_shapes=(({2: torch.export.Dim.AUTO, 3: torch.export.Dim.AUTO},),),
        verbose=False,
        optimize=False,
        opset_version=18,
    )
    try:
        onnx.checker.check_model(program.model_proto, full_check=True)
        for width in (4, 5, 7):
            x = torch.arange(2 * width**2, dtype=torch.float32).reshape(
                1, 2, width, width
            )
            torch.testing.assert_close(program(x)[0], function(x))
    finally:
        program.release()
