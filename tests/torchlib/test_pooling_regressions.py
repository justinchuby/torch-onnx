"""Pooling divisor, padding, and dynamic-shape regressions."""

import onnx
import pytest
import torch
import torch.nn.functional as F
from _common.export_checks import _compare, _Function

import torch_onnx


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
