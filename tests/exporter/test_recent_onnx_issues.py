"""Regressions reported upstream after the native exporter migration."""

import numpy as np
import onnx
import pytest
import torch
import torch.nn.functional as F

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


@pytest.mark.parametrize("operation", [torch.amax, torch.amin, torch.max, torch.min])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bool])
def test_full_reduction_default_dim(operation, dtype):
    # pytorch/pytorch#207667 and #206829.
    x = torch.tensor([[0, 1, 0], [1, 0, 0]], dtype=dtype)
    _compare(operation, (x,))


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


@pytest.mark.parametrize("scale", [0.0, -0.5])
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("opset,rank", [(18, 4), (23, 4), (23, 3)])
def test_attention_nonpositive_scale(scale, optimize, opset, rank):
    # pytorch/pytorch#207039.
    q = torch.tensor([[[[1.0, 0.0]]]])
    k = torch.tensor([[[[2.0, 0.0], [0.0, 1.0]]]])
    v = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    if rank == 3:
        q, k, v = (value.squeeze(0) for value in (q, k, v))
    _compare(
        lambda a, b, c: F.scaled_dot_product_attention(a, b, c, scale=scale),
        (q, k, v),
        opset=opset,
        optimize=optimize,
    )


def test_attention_gqa_equal_heads():
    # pytorch/pytorch#207036.
    generator = torch.Generator().manual_seed(207036)
    args = tuple(
        torch.randn(shape, generator=generator)
        for shape in [(1, 2, 3, 4), (1, 2, 5, 4), (1, 2, 5, 3)]
    )
    _compare(
        lambda q, k, v: F.scaled_dot_product_attention(q, k, v, enable_gqa=True),
        args,
        opset=23,
    )


@pytest.mark.parametrize("optimize", [False, True])
def test_input_name_does_not_shadow_parameter(optimize):
    # pytorch/pytorch#207668: same-shaped parameters make this silently numerical.
    model = torch.nn.Sequential(torch.nn.Linear(3, 2, bias=False)).eval()
    x = torch.arange(6.0).reshape(2, 3)
    program = torch_onnx.export(
        model, (x,), input_names=["0.weight"], optimize=optimize, verbose=False
    )
    try:
        onnx.checker.check_model(program.model_proto, full_check=True)
        assert not set(v.name for v in program.model.graph.inputs).intersection(
            program.model.graph.initializers
        )
        torch.testing.assert_close(program(x)[0], model(x))
    finally:
        program.release()


@pytest.mark.parametrize(
    "function",
    [
        lambda x: x,
        lambda x: x.contiguous(),
        torch.conj,
        torch.positive,
        lambda x: F.dropout(x, training=False),
    ],
)
def test_identity_output_does_not_redefine_named_input(function):
    # pytorch/pytorch#207085.
    _compare(function, (torch.ones(2, 3),), input_names=["x"])


@pytest.mark.parametrize("rank", [1, 2])
def test_multinomial_without_replacement_has_unique_indices(rank):
    # pytorch/pytorch#207084: no probabilistic oracle; each complete draw is a permutation.
    p = torch.ones((4,) if rank == 1 else (3, 4))
    program = torch_onnx.export(
        _Function(lambda x: torch.multinomial(x, 4, replacement=False)).eval(),
        (p,),
        verbose=False,
        optimize=False,
        opset_version=18,
    )
    try:
        onnx.checker.check_model(program.model_proto, full_check=True)
        for _ in range(10):
            actual = program(p)[0].numpy()
            np.testing.assert_array_equal(
                np.sort(actual, axis=-1), np.broadcast_to(np.arange(4), actual.shape)
            )
    finally:
        program.release()


@pytest.mark.parametrize("operation", [torch.amax, torch.amin, torch.max, torch.min])
def test_bool_reduction_dimension_and_indices(operation):
    x = torch.tensor([[True, False, True], [False, False, True]])
    _compare(lambda value: operation(value, dim=0), (x,))


@pytest.mark.parametrize("shape", [(6,), (2, 3), (1, 2, 3)])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.float32])
def test_unique_consecutive_preserves_flattened_dtype(shape, dtype):
    # pytorch/pytorch#206883.
    x = torch.tensor([1, 1, 2, 2, 3, 3], dtype=dtype).reshape(shape)
    _compare(torch.unique_consecutive, (x,))


@pytest.mark.parametrize(
    "operation",
    [
        lambda x: x.cumsum(0),
        torch.sum,
        torch.prod,
        lambda x: x.amax(0),
        lambda x: x.amin(0),
        torch.nansum,
        torch.cumulative_trapezoid,
        torch.abs,
    ],
)
def test_half_outputs_preserve_eager_dtype(operation):
    # pytorch/pytorch#206830.
    _compare(operation, (torch.tensor([1.0, 2.0, 3.0], dtype=torch.float16),))


@pytest.mark.parametrize("mode", ["bilinear", "bicubic"])
@pytest.mark.parametrize("optimize", [False, True])
def test_antialias_preserves_requested_scale_factor(mode, optimize):
    # pytorch/pytorch#206987.
    _compare(
        lambda value: F.interpolate(
            value, scale_factor=1.7, mode=mode, align_corners=False, antialias=True
        ),
        (torch.arange(16.0).reshape(1, 1, 4, 4),),
        optimize=optimize,
    )


def test_conditional_inside_loop_keeps_function_opsets_consistent():
    # pytorch/pytorch#207669.
    def function(x):
        def condition(i, acc):
            return i.sum() < 2

        def body(i, acc):
            step = torch.cond(i.sum() < 1, lambda u: u * 2.0, lambda u: u + 1.0, (acc,))
            return i + 1, step

        return torch.while_loop(condition, body, (torch.zeros(1), x))

    _compare(function, (torch.arange(6.0).reshape(2, 3),))


@pytest.mark.parametrize("operation", [torch.sum, torch.mean, torch.prod])
def test_empty_full_reduction_rank_is_scalar(operation):
    # pytorch/pytorch#207487 targets the retired frontend; verify the native path.
    # ORT 1.32 incorrectly returns zero for empty ReduceMean; the reference
    # evaluator preserves the ONNX NaN semantics and the scalar output rank.
    _compare(operation, (torch.empty(0, 4),), reference=operation is torch.mean)


def test_softplus_threshold_is_not_discarded():
    # pytorch/pytorch#207038.
    _compare(
        lambda x: F.softplus(x, beta=2.0, threshold=1.0),
        (torch.tensor([-1.0, 0.25, 0.5, 1.0, 3.0]),),
    )


def test_circular_padding_crops_before_wrapping():
    # pytorch/pytorch#207037.
    _compare(
        lambda x: F.pad(x, (-1, 1), mode="circular"),
        (torch.tensor([[[1.0, 2.0, 3.0, 4.0]]]),),
    )


@pytest.mark.parametrize("stable", [False, True])
def test_sort_explicit_stable_overload(stable):
    # pytorch/pytorch#206989.
    _compare(
        lambda x: torch.sort(x, stable=stable),
        (torch.tensor([2.0, 1.0, 2.0, -1.0, 1.0]),),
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
