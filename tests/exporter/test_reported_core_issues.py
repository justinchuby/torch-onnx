# Owner(s): ["module: onnx"]
"""Numerical regressions reported by cuiliaomei-beep in PyTorch ONNX issues."""

from __future__ import annotations

import ml_dtypes
import numpy as np
import onnx
import onnx_ir as ir
import onnxruntime as ort
import pytest
import torch
from onnx.reference import ReferenceEvaluator

import torch_onnx


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize(
    "base_dtype,exponent_dtype",
    [
        (torch.int32, torch.float32),
        (torch.float32, torch.float64),
    ],
)
def test_pow_mixed_dtype_preserves_fractional_result(
    base_dtype, exponent_dtype, optimize
):
    # pytorch/pytorch#208951.
    _export_and_compare(
        torch.pow,
        (
            torch.tensor([2, 3, 4], dtype=base_dtype),
            torch.tensor([1.5, 2, 0.5], dtype=exponent_dtype),
        ),
        optimize=optimize,
        exact=False,
    )


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("bound", ["min", "max"])
@pytest.mark.parametrize("spelling", ["clamp", "scalar", "tensor"])
def test_one_sided_clamp_preserves_unbounded_infinity(bound, spelling, optimize):
    # pytorch/pytorch#208608.
    if spelling == "clamp":

        def function(x):
            return torch.clamp(x, **{bound: 0.0})
    else:
        value = torch.tensor(0.0) if spelling == "tensor" else 0.0

        def function(x):
            return getattr(torch, "clamp_" + bound)(x, value)

    _export_and_compare(
        function,
        (torch.tensor([-float("inf"), -1.0, 1.0, float("inf"), float("nan")]),),
        optimize=optimize,
    )


@pytest.mark.parametrize("optimize", [False, True])
def test_negative_integer_scalar_power_is_rejected(optimize):
    # pytorch/pytorch#208519.
    with pytest.raises(torch.onnx.OnnxExporterError, match="negative integer"):
        torch_onnx.export(
            _Model(lambda x: torch.pow(x, -1)).eval(),
            (torch.tensor([2, 3]),),
            opset_version=18,
            optimize=optimize,
            verbose=False,
        )


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("offset", [None, 0, 2])
def test_as_strided_uses_transposed_storage_order(optimize, offset):
    # pytorch/pytorch#208949.
    x = torch.arange(20.0).reshape(4, 5).t()
    _export_and_compare(
        lambda value: torch.as_strided(value, (2, 3), (1, 4), offset),
        (x,),
        optimize=optimize,
    )


def test_as_strided_rejects_unavailable_input_storage_holes():
    with pytest.raises(torch.onnx.OnnxExporterError, match="storage holes"):
        torch_onnx.export(
            _Model(lambda x: torch.as_strided(x, (2, 2), (1, 2))).eval(),
            (torch.arange(12.0).reshape(3, 4)[:, 1:3],),
            opset_version=18,
            verbose=False,
        )


@pytest.mark.parametrize("offset", [0, 4])
def test_as_strided_rejects_reads_outside_visible_dense_input(offset):
    with pytest.raises(torch.onnx.OnnxExporterError, match="outside the visible"):
        torch_onnx.export(
            _Model(lambda x: torch.as_strided(x, (4,), (1,), offset)).eval(),
            (torch.arange(10.0)[2:6],),
            opset_version=18,
            verbose=False,
        )


@pytest.mark.parametrize("optimize", [False, True])
def test_as_strided_dynamic_offset_has_no_runtime_index_guards(optimize):
    class Model(torch.nn.Module):
        def forward(self, x, offset: int):
            return torch.as_strided(x, (2,), (1,), offset)

    x = torch.arange(8.0)
    program = torch_onnx.export(
        Model().eval(),
        (x, 1),
        opset_version=18,
        optimize=optimize,
        verbose=False,
        dynamic_shapes=(
            {0: torch.export.Dim("width", min=4, max=12)},
            torch.export.Dim.DYNAMIC,
        ),
    )
    try:
        onnx.checker.check_model(program.model_proto, full_check=True)
        assert not {"Less", "Where", "GreaterOrEqual"} & {
            node.op_type for node in program.model.graph
        }
        for offset in (0, 2):
            torch.testing.assert_close(program(x, offset)[0], Model()(x, offset))
    finally:
        program.release()


@pytest.mark.parametrize("kind", ["loop", "branch"])
def test_named_dynamic_shape_does_not_silently_specialize_python_control_flow(kind):
    # pytorch/pytorch#208445.
    def function(x):
        if kind == "branch":
            return x.sin() if x.shape[0] > 2 else x.cos()
        result = x[0]
        for index in range(1, x.shape[0]):
            result = result + x[index]
        return result

    with pytest.raises(torch_onnx.errors.TorchExportError, match="batch"):
        torch_onnx.export(
            _Model(function).eval(),
            (torch.ones(2, 3),),
            verbose=False,
            dynamic_shapes=(({0: torch.export.Dim("batch", min=1, max=8)},),),
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("optimize", [False, True])
def test_softmax_dtype_controls_computation(dtype, optimize):
    # pytorch/pytorch#208565.
    input_dtype = torch.float64 if dtype == torch.float32 else torch.float32
    _export_and_compare(
        lambda x: torch.softmax(x, dim=0, dtype=dtype),
        (torch.tensor([1.5, -2.25, 3.125, 0.5], dtype=input_dtype),),
        optimize=optimize,
        exact=False,
    )


class _Model(torch.nn.Module):
    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, *args):
        return self.function(*args)


def _numpy(tensor):
    if tensor.dtype == torch.bfloat16:
        return tensor.float().numpy().astype(ml_dtypes.bfloat16)
    return tensor.numpy()


def _export_and_compare(
    function, args, *, optimize, opset=18, exact=True, reference=False
):
    model = _Model(function).eval()
    expected_tensor = model(*args)
    program = torch_onnx.export(
        model, args, optimize=optimize, opset_version=opset, verbose=False
    )
    proto = ir.to_proto(program.model)
    onnx.checker.check_model(proto, full_check=True)
    feeds = {
        value.name: _numpy(arg)
        for value, arg in zip(program.model.graph.inputs, args, strict=True)
    }
    if reference or any(arg.dtype == torch.bfloat16 for arg in args):
        actual = ReferenceEvaluator(proto).run(None, feeds)[0]
        expected = _numpy(expected_tensor)
        if expected_tensor.dtype == torch.bfloat16:
            actual = actual.astype(np.float32)
            expected = expected.astype(np.float32)
    else:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        actual = ort.InferenceSession(
            proto.SerializeToString(), options, providers=["CPUExecutionProvider"]
        ).run(None, feeds)[0]
        expected = expected_tensor.numpy()
    if exact:
        np.testing.assert_array_equal(actual, expected)
    else:
        double = expected.dtype == np.float64
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=2e-14 if double else 2e-6,
            atol=1e-15 if double else 1e-7,
            equal_nan=True,
        )
    if expected.dtype.kind == "f":
        zero = expected == 0
        np.testing.assert_array_equal(
            np.signbit(actual[zero]), np.signbit(expected[zero])
        )
    return program


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("name", ["ceil", "floor", "round", "trunc"])
def test_integer_unary_preserves_all_int64_bits(name, optimize):
    # pytorch/pytorch#206815: a floating-point round trip cannot preserve these.
    x = torch.tensor([-(2**63), -(2**60 + 1), -1, 0, 1, 2**60 + 1, 2**63 - 1])
    program = _export_and_compare(getattr(torch, name), (x,), optimize=optimize)
    assert all(node.op_type != "Cast" for node in program.model.graph)


@pytest.mark.parametrize("optimize", [False, True])
def test_unsigned_negation_wraps_like_pytorch(optimize):
    _export_and_compare(
        torch.neg,
        (torch.tensor([0, 1, 127, 128, 255], dtype=torch.uint8),),
        optimize=optimize,
    )


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("name", ["acos", "asin", "atan", "sin", "cos", "tan", "round"])
def test_bfloat16_unary_uses_legal_opset18_types(name, optimize):
    _export_and_compare(
        getattr(torch, name),
        (torch.tensor([-0.5, 0, 0.5], dtype=torch.bfloat16),),
        optimize=optimize,
    )


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("rounding_mode", ["floor", "trunc"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_integer_division_does_not_round_operands_to_float(
    rounding_mode, dtype, optimize
):
    # pytorch/pytorch#206285: cover all quotient signs and values beyond float64.
    magnitude = 2**60 + 1 if dtype == torch.int64 else 2**30 + 1
    x = torch.tensor(
        [magnitude, -magnitude, magnitude, -magnitude, magnitude], dtype=dtype
    )
    y = torch.tensor([3, 3, -3, -3, 1], dtype=dtype)
    program = _export_and_compare(
        lambda a, b: torch.div(a, b, rounding_mode=rounding_mode),
        (x, y),
        optimize=optimize,
    )
    for node in program.model.graph:
        if node.op_type == "Cast":
            assert node.attributes["to"].as_int() not in (
                int(ir.DataType.FLOAT),
                int(ir.DataType.DOUBLE),
            )


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize(
    "kind", ["scalar_add", "scalar_mul", "full", "full_like", "fill", "linspace"]
)
def test_float64_python_constants_are_materialized_without_narrowing(kind, optimize):
    # pytorch/pytorch#206455: only full/fill still needed a fix in this exporter.
    functions = {
        "scalar_add": lambda x: x + 0.001,
        "scalar_mul": lambda x: x * 1.0000000001,
        "full": lambda x: x + torch.full((3,), 0.001, dtype=torch.float64),
        "full_like": lambda x: torch.full_like(x, 0.001),
        "fill": lambda x: x.clone().fill_(0.001),
        "linspace": lambda x: x + torch.linspace(0.001, 0.003, 3, dtype=torch.float64),
    }
    _export_and_compare(
        functions[kind],
        (torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64),),
        optimize=optimize,
    )


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_atan2_signed_zeros_infinities_and_nan(dtype, optimize):
    # pytorch/pytorch#206626: test every pairing, including both signed zeros.
    values = torch.tensor(
        [-float("inf"), -1.0, -0.0, 0.0, 1.0, float("inf"), float("nan")], dtype=dtype
    )
    y, x = torch.meshgrid(values, values, indexing="ij")
    _export_and_compare(
        torch.atan2,
        (y.contiguous(), x.contiguous()),
        optimize=optimize,
        exact=False,
        # ORT Where loses zero signs; CPU also has no Atan(double) kernel.
        reference=True,
    )


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("dim", [0, 1, 2, 3, -4, -1])
def test_squeeze_only_removes_requested_unit_dimension(dim, optimize):
    # pytorch/pytorch#206790.
    x = torch.arange(6, dtype=torch.float32).reshape(2, 1, 3, 1)
    _export_and_compare(lambda value: value.squeeze(dim), (x,), optimize=optimize)


def test_squeeze_symbolic_dimension_preserves_nonunit_inputs():
    graph = ir.Graph([], [], nodes=[], name="dynamic_squeeze")
    op = torch_onnx.TranslationContext(torch_onnx.GraphBuilder(graph))
    value = ir.Value(
        name="x", type=ir.TensorType(ir.DataType.FLOAT), shape=ir.Shape(["batch", 3])
    )
    graph.inputs.append(value)
    from torch_onnx._torchlib.ops import core

    result = core.aten_squeeze_dim(op, value, 0)
    graph.outputs.append(result)
    evaluator = ReferenceEvaluator(ir.to_proto(ir.Model(graph, ir_version=10)))
    for batch in (1, 2):
        x = np.arange(batch * 3, dtype=np.float32).reshape(batch, 3)
        (actual,) = evaluator.run(None, {"x": x})
        np.testing.assert_array_equal(actual, torch.from_numpy(x).squeeze(0).numpy())


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize(
    "left,right",
    [
        (torch.int8, torch.int64),
        (torch.float16, torch.float32),
        (torch.int32, torch.float32),
        (torch.bool, torch.bool),
    ],
)
def test_stack_mixed_dtypes_remains_supported(left, right, optimize):
    # pytorch/pytorch#206462 is already fixed by native sequence promotion.
    _export_and_compare(
        lambda a, b: torch.stack([a, b]),
        (torch.ones(2, 3, dtype=left), torch.ones(2, 3, dtype=right)),
        optimize=optimize,
    )


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize(
    "equation,shapes",
    [
        ("...ij,...jk->...ik", ((2, 3, 4), (4, 5))),
        ("...ij,...jk->...ik", ((2, 2, 3, 4), (4, 5))),
        ("...ij,...jk->...ik", ((2, 3, 4), (2, 4, 5))),
        ("i...j,i...j->i...", ((2, 3, 4), (2, 4))),
    ],
)
def test_einsum_right_aligns_ellipsis_dimensions(equation, shapes, optimize):
    # pytorch/pytorch#206813: ONNX requires equal-width operand ellipses.
    generator = torch.Generator().manual_seed(5)
    args = tuple(torch.randn(shape, generator=generator) for shape in shapes)
    _export_and_compare(
        lambda a, b: torch.einsum(equation, a, b), args, optimize=optimize, exact=False
    )


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_signbit_preserves_negative_zero_and_nan_at_opset26(dtype, optimize):
    # pytorch/pytorch#206457: comparisons cannot distinguish signed NaNs.
    x = torch.tensor(
        [0.0, -0.0, float("nan"), -float("nan"), float("inf"), -float("inf")],
        dtype=dtype,
    )
    _export_and_compare(torch.signbit, (x,), optimize=optimize, opset=26)


def test_signbit_refuses_lossy_floating_lowering_before_bitcast():
    with pytest.raises(torch_onnx.errors.ConversionError, match="Failed to convert"):
        torch_onnx.export(
            _Model(torch.signbit).eval(),
            (torch.tensor([-0.0]),),
            opset_version=18,
            verbose=False,
        )


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("name", ["trunc", "fix", "frac"])
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64]
)
def test_trunc_preserves_negative_zero(optimize, name, dtype):
    x = torch.tensor(
        [
            -1.2,
            -1.0,
            -0.2,
            -0.0,
            0.0,
            0.2,
            1.0,
            1.2,
            -float("inf"),
            float("inf"),
            float("nan"),
        ],
        dtype=dtype,
    )
    # ORT's Where kernel can lose zero signs; verify the spec-valid selection.
    _export_and_compare(getattr(torch, name), (x,), optimize=optimize, reference=True)


@pytest.mark.parametrize("name", ["trunc", "fix", "frac"])
@pytest.mark.parametrize("shape", [(), (0, 2)])
def test_fractional_rounding_scalar_and_empty(name, shape):
    x = torch.full(shape, -0.0)
    _export_and_compare(getattr(torch, name), (x,), optimize=True, reference=True)


@pytest.mark.parametrize("name", ["trunc", "fix"])
def test_trunc_reciprocal_retains_negative_infinity(name):
    _export_and_compare(
        lambda x: torch.reciprocal(getattr(torch, name)(x)),
        (torch.tensor([-0.0, -0.4, 0.0, 0.4]),),
        optimize=True,
        reference=True,
    )


@pytest.mark.parametrize("optimize", [False, True])
def test_full_without_explicit_dtype_follows_double_default(optimize):
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        _export_and_compare(
            lambda x: x + torch.full((3,), 0.001),
            (torch.zeros(3, dtype=torch.float64),),
            optimize=optimize,
        )
    finally:
        torch.set_default_dtype(original)


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_signbit_after_trunc_observes_nan_and_zero_sign(dtype, optimize):
    x = torch.tensor([-float("nan"), float("nan"), -0.0, 0.0, -0.2, 0.2], dtype=dtype)
    _export_and_compare(
        lambda value: torch.signbit(torch.trunc(value)),
        (x,),
        optimize=optimize,
        opset=26,
        reference=True,
    )


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize(
    "equation,shape",
    [
        ("ij->i", (2, 3)),
        ("ij->i", (2, 1)),
        ("ij->i", (2, 0)),
        ("ij->", (2, 3)),
        ("ij->ji", (2, 3)),
        ("ij", (2, 3)),
        ("ii->i", (3, 3)),
        ("ii->", (3, 3)),
        ("ii", (3, 3)),
        ("...i->i", (2, 3)),
        ("...i->...", (2, 3)),
        ("...i->i", (3,)),
        ("...i", (2, 3)),
        ("i...j->ij", (2, 3, 4)),
    ],
)
def test_single_operand_bool_einsum_reduction_dtype(equation, shape, optimize):
    x = torch.arange(torch.tensor(shape).prod().item()).reshape(shape) % 3 != 0
    _export_and_compare(lambda a: torch.einsum(equation, a), (x,), optimize=optimize)


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize(
    "dim,start,length",
    [(0, -2, 2), (0, -1, 1), (-1, -2, 2), (-1, -1, 0)],
)
def test_narrow_negative_start_reaches_axis_end(dim, start, length, optimize):
    class Narrow(torch.nn.Module):
        def forward(self, x):
            return torch.narrow(x, dim, start, length)

    model = Narrow().eval()
    example = torch.arange(15.0).reshape(5, 3)
    axis = dim if dim >= 0 else dim + example.ndim
    program = torch_onnx.export(
        model,
        (example,),
        dynamic_shapes={"x": {axis: torch.export.Dim("n", min=3, max=10)}},
        opset_version=18,
        optimize=optimize,
        verbose=False,
    )
    try:
        onnx.checker.check_model(program.model_proto, full_check=True)
        for size in (3, 5, 7):
            shape = [5, 3]
            shape[axis] = size
            sample = torch.arange(float(shape[0] * shape[1])).reshape(shape)
            torch.testing.assert_close(program(sample)[0], model(sample))
    finally:
        program.release()


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("op_name", ["div_floor", "floor_divide"])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_float_floor_divide_matches_pytorch_boundaries_and_specials(
    op_name, dtype, optimize
):
    a = torch.tensor(
        [
            1.0,
            -1.0,
            3.0,
            -3.0,
            0.3,
            -0.3,
            1.0,
            -1.0,
            1.0,
            -1.0,
            0.0,
            -0.0,
            float("inf"),
            float("-inf"),
            1.0,
            -1.0,
            0.0,
        ],
        dtype=dtype,
    )
    b = torch.tensor(
        [
            0.1,
            0.1,
            0.3,
            0.3,
            0.1,
            0.1,
            float("inf"),
            float("inf"),
            float("-inf"),
            float("-inf"),
            1.0,
            1.0,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
        ],
        dtype=dtype,
    )
    fn = (
        (lambda x, y: torch.div(x, y, rounding_mode="floor"))
        if op_name == "div_floor"
        else torch.floor_divide
    )
    _export_and_compare(fn, (a, b), optimize=optimize)


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("op_name", ["div_floor", "floor_divide"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_float_floor_divide_scalar_divisor_preserves_opmath_precision(
    op_name, dtype, optimize
):
    x = torch.tensor([1.0, 5.0], dtype=dtype)
    y = torch.tensor([0.5, 1.0], dtype=dtype)
    if op_name == "div_floor":
        _export_and_compare(
            lambda a: torch.div(a, -0.1, rounding_mode="floor"),
            (x,),
            optimize=optimize,
        )
        _export_and_compare(
            lambda a, b: torch.div(a, b, rounding_mode="floor"),
            (x, torch.tensor(-0.1, dtype=dtype)),
            optimize=optimize,
        )
        _export_and_compare(
            lambda b: torch.div(0.9999, b, rounding_mode="floor"),
            (y,),
            optimize=optimize,
        )
    else:
        _export_and_compare(
            lambda a: torch.floor_divide(a, -0.1),
            (x,),
            optimize=optimize,
        )
        _export_and_compare(
            torch.floor_divide,
            (x, torch.tensor(-0.1, dtype=dtype)),
            optimize=optimize,
        )
        _export_and_compare(
            lambda b: torch.floor_divide(0.9999, b),
            (y,),
            optimize=optimize,
        )


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("op_name", ["div_floor", "floor_divide"])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_float_floor_divide_reciprocal_preserves_negative_zero(
    op_name, dtype, optimize
):
    a = torch.tensor([-0.0, 0.0], dtype=dtype)
    b = torch.tensor([1.0, -1.0], dtype=dtype)
    fn = (
        (lambda x, y: 1.0 / torch.div(x, y, rounding_mode="floor"))
        if op_name == "div_floor"
        else (lambda x, y: 1.0 / torch.floor_divide(x, y))
    )
    _export_and_compare(fn, (a, b), optimize=optimize)


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_float_remainder_matches_pytorch_precision_and_infinities(dtype, optimize):
    large = 1e4 if dtype == torch.float16 else 1e20
    a = torch.tensor(
        [
            large,
            -large,
            1.0,
            -1.0,
            3.0,
            -3.0,
            1.0,
            -1.0,
            0.0,
            -0.0,
            1.0,
            -1.0,
        ],
        dtype=dtype,
    )
    b = torch.tensor(
        [
            3.0,
            3.0,
            0.1,
            0.1,
            0.3,
            0.3,
            float("inf"),
            float("inf"),
            float("inf"),
            float("inf"),
            float("-inf"),
            float("-inf"),
        ],
        dtype=dtype,
    )
    _export_and_compare(torch.remainder, (a, b), optimize=optimize)
