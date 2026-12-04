# Owner(s): ["module: onnx"]
"""Regressions for pytorch/pytorch#206539, #206626, and #206916.

Reference execution preserves IEEE zero signs (ORT Where currently loses them)
and supports double Erf (not implemented by ORT's CPU provider).
"""

import math

import numpy as np
import onnx
import onnx_ir as ir
import onnxruntime as ort
import pytest
import torch
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRun

import torch_onnx


class Erf(OpRun):
    op_domain = ""

    def _run(self, x):
        # ONNX's reference Erf currently narrows double inputs to float32.
        return (np.vectorize(math.erf, otypes=[x.dtype.char])(x),)


class _Model(torch.nn.Module):
    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, *args):
        return self.function(*args)


def _compare(function, args, optimize, *, reference=True, opset=18):
    expected = function(*args).numpy()
    program = torch_onnx.export(
        _Model(function).eval(),
        args,
        opset_version=opset,
        optimize=optimize,
        verbose=False,
    )
    proto = ir.to_proto(program.model)
    onnx.checker.check_model(proto, full_check=True)
    feeds = {
        value.name: arg.numpy()
        for value, arg in zip(program.model.graph.inputs, args, strict=True)
    }
    if reference:
        actual = ReferenceEvaluator(proto, new_ops=[Erf]).run(None, feeds)[0]
    else:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        actual = ort.InferenceSession(
            proto.SerializeToString(), options, providers=["CPUExecutionProvider"]
        ).run(None, feeds)[0]
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    tolerance = {
        np.dtype("float16"): 1e-3,
        np.dtype("float32"): 2e-6,
        np.dtype("float64"): 2e-14,
    }[expected.dtype]
    np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=0, equal_nan=True)
    zeros = expected == 0
    np.testing.assert_array_equal(
        np.signbit(actual[zeros]), np.signbit(expected[zeros])
    )
    return program


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("optimize", [False, True])
def test_atan2_ieee_quadrants(dtype, optimize):
    values = torch.tensor(
        [
            -float("inf"),
            -1e30,
            -1,
            -1e-30,
            -0.0,
            0.0,
            1e-30,
            1,
            1e30,
            float("inf"),
            float("nan"),
        ],
        dtype=dtype,
    )
    _compare(torch.atan2, (values[:, None], values[None, :]), optimize)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("name", ["erfc", "erfcx"])
def test_complementary_error_function_tails(name, dtype, optimize):
    if name == "erfcx" and dtype == torch.float16:
        pytest.skip("PyTorch CPU does not implement erfcx for float16")
    x = torch.tensor(
        [
            -float("inf"),
            -10,
            -5,
            -1,
            -0.5,
            -0.0,
            0,
            0.5,
            1,
            1.5,
            2,
            3,
            4,
            5,
            6,
            8,
            10,
            20,
            26,
            1e30,
            float("inf"),
            float("nan"),
        ],
        dtype=dtype,
    )
    _compare(getattr(torch.special, name), (x,), optimize)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("name", ["log1p", "expm1"])
def test_precision_near_zero_and_boundaries(name, dtype, optimize):
    x = torch.tensor(
        [
            -float("inf"),
            -100,
            -2,
            -1,
            -0.999,
            -0.5,
            -0.1,
            -1e-5,
            -1e-8,
            -1e-16,
            -0.0,
            0,
            1e-16,
            1e-8,
            1e-5,
            0.1,
            0.5,
            1,
            10,
            80,
            float("inf"),
            float("nan"),
        ],
        dtype=dtype,
    )
    _compare(getattr(torch, name), (x,), optimize)


@pytest.mark.parametrize("name", ["erfc", "erfcx", "log1p", "expm1"])
def test_empty_numerical_inputs(name):
    _compare(getattr(torch.special, name), (torch.empty(0, 2),), True)


@pytest.mark.parametrize("name", ["log1p", "expm1"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_small_values_in_onnxruntime(name, dtype):
    x = torch.tensor([-0.5, -1e-8, -1e-16, 1e-16, 1e-8, 0.5, 10], dtype=dtype)
    _compare(getattr(torch, name), (x,), True, reference=False)


@pytest.mark.opset29
@pytest.mark.parametrize("name,operator", [("log1p", "Log1p"), ("expm1", "Expm1")])
def test_native_precision_operators(name, operator):
    x = torch.tensor([-0.5, -1e-8, -0.0, 0.0, 1e-8, 0.5])
    program = _compare(getattr(torch, name), (x,), True, opset=29)
    assert any(node.op_type == operator for node in program.model.graph)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("name", ["erfc", "erfcx", "log1p", "expm1"])
def test_numerical_sweeps(name, dtype):
    ranges = {
        "erfc": (-6, 26),
        "erfcx": (-10, 100),
        "log1p": (-0.999, 10),
        "expm1": (-20, 20),
    }
    x = torch.linspace(*ranges[name], 513, dtype=dtype)
    _compare(getattr(torch.special, name), (x,), True)


def test_atan2_finite_in_onnxruntime():
    x = torch.tensor([-100, -1, -0.01, 0.01, 1, 100], dtype=torch.float32)
    _compare(torch.atan2, (x[:, None], x[None, :]), True, reference=False)


@pytest.mark.parametrize("name", ["erfc", "erfcx"])
def test_complementary_error_function_in_onnxruntime(name):
    x = torch.tensor([-5, -0.5, 0, 0.5, 1, 3, 5, 6, 8])
    _compare(getattr(torch.special, name), (x,), True, reference=False)
