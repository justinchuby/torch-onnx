"""Numerical and schema regressions from PyTorch ONNX issue reports."""

from __future__ import annotations

import copy

import onnx
import onnx_ir as ir
import pytest
import torch
import torch.nn.functional as F
from onnx.reference import ReferenceEvaluator

import torch_onnx


class _Function(torch.nn.Module):
    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, *args):
        return self.function(*args)


def _check(
    model,
    args,
    *,
    optimize,
    opset=18,
    rtol=1e-5,
    atol=1e-7,
    reference=False,
    execute=True,
):
    with torch.no_grad():
        expected = copy.deepcopy(model)(*args)
    program = torch_onnx.export(
        model, args, opset_version=opset, optimize=optimize, verbose=False
    )
    try:
        onnx.checker.check_model(ir.to_proto(program.model), full_check=True)
        if not execute:
            return program.model
        actual = (program.call_reference(*args) if reference else program(*args))[0]
        torch.testing.assert_close(
            actual, expected, rtol=rtol, atol=atol, equal_nan=True
        )
        return program.model
    finally:
        program.release()


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_probability_bce_preserves_small_probability_loss(dtype, reduction, optimize):
    p = torch.tensor(
        [0, 1e-30, 1e-20, 1e-12, 1e-8, 1e-7, 1e-5, 0.1, 0.5, 0.999, 1],
        dtype=dtype,
    )
    probabilities = p.expand(3, -1)
    target = torch.tensor([0, 0.25, 1], dtype=dtype)[:, None].expand_as(probabilities)
    weight = torch.linspace(0.5, 1.5, p.numel(), dtype=dtype)
    model = _Function(
        lambda x, y: F.binary_cross_entropy(x, y, weight=weight, reduction=reduction)
    ).eval()
    _check(
        model,
        (probabilities, target),
        optimize=optimize,
        rtol=1e-3
        if dtype == torch.float16
        else 2e-6
        if dtype == torch.float32
        else 2e-14,
        atol=0,
    )


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_soft_margin_loss_preserves_positive_margin_tail(dtype, reduction, optimize):
    x = torch.tensor(
        [-80, -40, -10, -1, -0.0, 0.0, 1, 10, 40, 80],
        dtype=dtype,
    )
    target = torch.tensor([-1, 0, 1], dtype=dtype)[:, None].expand(3, x.numel())
    model = _Function(lambda a, y: F.soft_margin_loss(a, y, reduction=reduction)).eval()
    _check(
        model,
        (x.expand_as(target), target),
        optimize=optimize,
        rtol=1e-3
        if dtype == torch.float16
        else 2e-6
        if dtype == torch.float32
        else 2e-14,
        atol=0,
        reference=True,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_soft_margin_nonfinite_semantics(dtype):
    x = torch.tensor([-float("inf"), float("inf"), float("nan")], dtype=dtype)
    target = torch.tensor([-1, 0, 1], dtype=dtype)[:, None].expand(3, 3)
    _check(
        _Function(lambda a, y: F.soft_margin_loss(a, y, reduction="none")).eval(),
        (x.expand_as(target), target),
        optimize=True,
        reference=True,
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("shape", [(), (0, 2)])
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_soft_margin_scalar_and_empty(shape, reduction):
    x = torch.full(shape, 40.0)
    _check(
        _Function(lambda a, y: F.soft_margin_loss(a, y, reduction=reduction)).eval(),
        (x, torch.ones_like(x)),
        optimize=True,
        rtol=2e-6,
        atol=0,
    )


def test_soft_margin_dynamic_mean_accepts_empty_input():
    model = _Function(F.soft_margin_loss).eval()
    length = torch.export.Dim("length")
    program = torch_onnx.export(
        model,
        (torch.ones(3), torch.ones(3)),
        dynamic_shapes=(({0: length}, {0: length}),),
        verbose=False,
    )
    try:
        onnx.checker.check_model(ir.to_proto(program.model), full_check=True)
        for size in (0, 5):
            x = torch.full((size,), 40.0)
            target = torch.ones_like(x)
            torch.testing.assert_close(
                program(x, target)[0],
                model(x, target),
                rtol=2e-6,
                atol=0,
                equal_nan=True,
            )
    finally:
        program.release()


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_soft_margin_mixed_target_dtype(dtype, reduction):
    x = torch.tensor([-2, -0.5, 0, 0.5, 2], dtype=dtype)
    target = torch.tensor([-1.01, 0.25, 0, 1.01, 1], dtype=torch.float64)
    _check(
        _Function(lambda a, y: F.soft_margin_loss(a, y, reduction=reduction)).eval(),
        (x, target),
        optimize=True,
        reference=True,
        rtol=1e-3
        if dtype == torch.float16
        else 2e-6
        if dtype == torch.float32
        else 2e-14,
        atol=0,
    )


def test_soft_margin_bfloat16_arithmetic():
    x = torch.tensor([-80, -40, -2, -0.5, 0, 0.5, 2, 40, 80], dtype=torch.bfloat16)
    _check(
        _Function(lambda a, y: F.soft_margin_loss(a, y, reduction="none")).eval(),
        (x, torch.ones_like(x)),
        optimize=True,
        reference=True,
        rtol=0,
        atol=0,
    )


@pytest.mark.opset29
@pytest.mark.parametrize("kind", ["bce", "soft_margin"])
def test_probability_losses_retain_native_log1p(kind):
    function = F.binary_cross_entropy if kind == "bce" else F.soft_margin_loss
    x = (
        torch.tensor([1e-20, 1e-8, 0.1])
        if kind == "bce"
        else torch.tensor([10.0, 40.0, 80.0])
    )
    target = torch.zeros_like(x) if kind == "bce" else torch.ones_like(x)
    graph = _check(
        _Function(lambda a, y: function(a, y, reduction="none")).eval(),
        (x, target),
        optimize=True,
        opset=29,
        rtol=2e-6,
        atol=0,
        reference=True,
    )
    assert any(node.op_type == "Log1p" for node in graph.graph)


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("kind", ["module", "functional", "no_running_stats"])
def test_issue_206627_batch_norm_uses_batch_statistics(optimize, kind):
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(2, 3, 4, 4, dtype=torch.float64, generator=generator)
    if kind == "functional":
        model = _Function(
            lambda t: F.batch_norm(
                t,
                torch.full((3,), 100.0, dtype=t.dtype),
                torch.full((3,), 4.0, dtype=t.dtype),
                training=True,
            )
        ).eval()
    else:
        model = torch.nn.BatchNorm2d(
            3, track_running_stats=kind != "no_running_stats"
        ).double()
        if kind == "module":
            model.running_mean.fill_(100.0)
            model.running_var.fill_(4.0)
            model.train()
        else:
            model.eval()
    _check(model, (x,), optimize=optimize, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("mask_kind", ["bool", "float"])
@pytest.mark.parametrize("mask_shape", [(1, 4), (4, 1), (2, 1, 4), (1, 1, 1, 4)])
def test_issue_206402_attention_broadcasts_sequence_mask(
    optimize, mask_kind, mask_shape
):
    generator = torch.Generator().manual_seed(11)
    q, k, v = (torch.randn(1, 2, 4, 8, generator=generator) for _ in range(3))
    mask = torch.ones(mask_shape, dtype=torch.bool)
    if mask_shape[-1] == 4:
        mask[..., -2:] = False
    if mask_kind == "float":
        mask = torch.where(mask, 0.0, float("-inf"))
    model = _Function(
        lambda a, b, c, m: F.scaled_dot_product_attention(a, b, c, attn_mask=m)
    ).eval()
    # ONNX reference Attention also mishandles a singleton key axis. Preserve
    # that legal mask unchanged and check its graph; other broadcasts execute.
    graph = _check(
        model,
        (q, k, v, mask),
        opset=23,
        optimize=optimize,
        reference=True,
        execute=mask_shape[-1] != 1,
    )
    attention = next(node for node in graph.graph if node.op_type == "Attention")
    assert attention.inputs[3] is graph.graph.inputs[3]


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
@pytest.mark.parametrize("probabilities", [False, True])
def test_issue_206286_cross_entropy_label_smoothing(
    optimize, weighted, reduction, probabilities
):
    generator = torch.Generator().manual_seed(5)
    x = torch.randn(4, 3, generator=generator)
    target = (
        torch.randn(4, 3, generator=generator).softmax(1)
        if probabilities
        else torch.tensor([0, 2, -100, 1])
    )
    weight = torch.tensor([0.5, 2.0, 3.0]) if weighted else None
    model = _Function(
        lambda a, t: F.cross_entropy(
            a,
            t,
            weight=weight,
            label_smoothing=0.5,
            reduction=reduction,
        )
    ).eval()
    _check(model, (x, target), optimize=optimize)


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("shape", [(3,), (2, 3, 2)])
@pytest.mark.parametrize("probabilities", [False, True])
def test_cross_entropy_smoothing_preserves_unbatched_and_spatial_shapes(
    optimize, shape, probabilities
):
    generator = torch.Generator().manual_seed(8)
    x = torch.randn(shape, generator=generator)
    target = (
        torch.randn(shape, generator=generator).softmax(0 if len(shape) == 1 else 1)
        if probabilities
        else torch.tensor(1)
        if len(shape) == 1
        else torch.tensor([[0, 1], [2, -100]])
    )
    model = _Function(
        lambda a, t: F.cross_entropy(a, t, label_smoothing=0.2, reduction="none")
    ).eval()
    _check(model, (x, target), optimize=optimize)


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("eps", [0.0, 0.1, 1.0])
def test_cross_entropy_smoothing_endpoints(optimize, eps):
    x = torch.tensor([[2.0, -1.0, 0.5], [0.1, 0.2, 0.3]])
    model = _Function(lambda a, t: F.cross_entropy(a, t, label_smoothing=eps)).eval()
    _check(model, (x, torch.tensor([0, 2])), optimize=optimize)


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_issue_206460_bce_logits_extremes_stay_finite_with_dtype_precision(
    optimize, reduction
):
    x = torch.tensor([-100.0, -20.0, 0.0, 20.0, 40.0, 80.0], dtype=torch.float64)
    target = torch.ones_like(x)
    model = _Function(
        lambda a, t: F.binary_cross_entropy_with_logits(a, t, reduction=reduction)
    ).eval()
    # The compact log1p expression may round sub-epsilon positive tails to zero.
    # Large finite losses must remain finite and within normal dtype precision.
    _check(
        model, (x, target), optimize=optimize, rtol=1e-12, atol=torch.finfo(x.dtype).eps
    )


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize(
    "input_dtype,target_dtype",
    [
        (torch.float32, torch.float32),
        (torch.float64, torch.float32),
        (torch.float32, torch.float64),
    ],
)
def test_bce_logits_weights_and_target_dtype(optimize, input_dtype, target_dtype):
    x = torch.tensor([[-100.0, -20.0, 0.0], [20.0, 40.0, 5.0]], dtype=input_dtype)
    target = torch.tensor([[1.0, 0.0, 0.3], [1.0, 0.0, 0.8]], dtype=target_dtype)
    model = _Function(
        lambda a, t: F.binary_cross_entropy_with_logits(
            a,
            t,
            weight=torch.tensor([0.5, 2.0, 3.0]),
            pos_weight=torch.tensor([1.0, 2.0, 0.5]),
            reduction="none",
        )
    ).eval()
    _check(model, (x, target), optimize=optimize, rtol=2e-6, atol=1e-6)


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("opset", [18, 19])
@pytest.mark.parametrize(
    "padding", [(1, 1, 1, 1), (-1, 2, 1, -1), (0, 0, 0, 0), (-5, 0, 0, 0)]
)
def test_issue_206814_circular_padding_uses_legal_target_ops(optimize, opset, padding):
    model = _Function(lambda t: F.pad(t, padding, mode="circular")).eval()
    graph = _check(
        model,
        (torch.arange(25.0).reshape(1, 1, 5, 5),),
        optimize=optimize,
        opset=opset,
        execute=not (opset >= 19 and any(p < 0 for p in padding)),
    )
    for node in graph.graph:
        if node.op_type == "Pad" and node.attributes.get("mode") is not None:
            assert node.attributes["mode"].as_string() != "wrap" or opset >= 19


@pytest.mark.parametrize("operation", ["conv", "matmul", "bf16_pool"])
def test_reported_unsupported_tensor_types_are_rejected_before_serialization(operation):
    if operation == "conv":
        model = _Function(lambda a, b: F.conv2d(a, b)).eval()
        args = (
            torch.ones(1, 1, 4, 4, dtype=torch.int8),
            torch.ones(1, 1, 2, 2, dtype=torch.int8),
        )
    elif operation == "matmul":
        model = _Function(torch.matmul).eval()
        args = (torch.ones(3, 4, dtype=torch.int8), torch.ones(4, 5, dtype=torch.int8))
    else:
        model = _Function(lambda t: F.max_pool2d(t, 2)).eval()
        args = (torch.ones(1, 1, 4, 4, dtype=torch.bfloat16),)
    with pytest.raises(torch_onnx.errors.ConversionError):
        torch_onnx.export(model, args, opset_version=18, verbose=False)


@pytest.mark.parametrize("optimize", [False, True])
def test_rms_norm_default_epsilon_uses_input_dtype(optimize):
    x = torch.tensor([1e-4, -1e-4] * 4, dtype=torch.float64).reshape(1, 1, 8)
    model = _Function(lambda t: F.rms_norm(t, (8,))).eval()
    _check(model, (x,), opset=23, optimize=optimize, rtol=1e-12, atol=0)


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rms_norm_default_epsilon_uses_opmath_dtype(dtype, optimize):
    x = torch.full((1, 1, 8), 1e-2, dtype=dtype)
    model = _Function(lambda t: F.rms_norm(t, (8,))).eval()
    program = torch_onnx.export(
        model, (x,), opset_version=23, optimize=optimize, verbose=False
    )
    try:
        rms_nodes = [
            node for node in program.model.graph if node.op_type == "RMSNormalization"
        ]
        assert len(rms_nodes) == 1
        assert rms_nodes[0].attributes["epsilon"].value == pytest.approx(
            torch.finfo(torch.float32).eps
        )
        expected = model(x)
        torch.testing.assert_close(
            program.call_reference(x)[0],
            expected,
            rtol=1e-2 if dtype == torch.bfloat16 else 1e-3,
            atol=1e-3,
        )
        if dtype == torch.float16:
            torch.testing.assert_close(program(x)[0], expected, rtol=1e-3, atol=1e-4)
    finally:
        program.release()


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("opset", [18, 23])
def test_sdpa_float_mask_zeros_only_all_neginf_rows(opset, optimize):
    q = torch.tensor([[[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]]]])
    k = torch.tensor([[[[2.0, 0.0], [0.0, 1.0]]]])
    v = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
    mask = torch.tensor(
        [
            [
                [
                    [float("-inf"), float("-inf")],
                    [float("nan"), 0.0],
                    [float("nan"), float("-inf")],
                    [0.0, float("-inf")],
                ]
            ]
        ]
    )
    model = _Function(
        lambda query, key, value, attn_mask: F.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask
        )
    ).eval()
    expected = model(q, k, v, mask)
    program = torch_onnx.export(
        model,
        (q, k, v, mask),
        opset_version=opset,
        optimize=optimize,
        verbose=False,
    )
    try:
        torch.testing.assert_close(program(q, k, v, mask)[0], expected, equal_nan=True)
        torch.testing.assert_close(
            program.call_reference(q, k, v, mask)[0], expected, equal_nan=True
        )
    finally:
        program.release()


@pytest.mark.parametrize("optimize", [False, True])
def test_sdpa_bool_mask_all_false_preserves_nan_query(optimize):
    q = torch.tensor([[[[1.0, 0.0], [float("nan"), 1.0], [1.0, 1.0]]]])
    k = torch.tensor([[[[2.0, 0.0], [0.0, 1.0]]]])
    v = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
    mask = torch.tensor([[[[False, False], [False, False], [True, False]]]])
    model = _Function(
        lambda query, key, value, attn_mask: F.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask
        )
    ).eval()
    expected = model(q, k, v, mask)
    program = torch_onnx.export(
        model,
        (q, k, v, mask),
        opset_version=18,
        optimize=optimize,
        verbose=False,
    )
    try:
        torch.testing.assert_close(program(q, k, v, mask)[0], expected, equal_nan=True)
        torch.testing.assert_close(
            program.call_reference(q, k, v, mask)[0], expected, equal_nan=True
        )
    finally:
        program.release()


@pytest.mark.parametrize("optimize", [False, True])
def test_attention_preserves_spec_supported_dynamic_mask_broadcast(optimize):
    generator = torch.Generator().manual_seed(17)

    class Attention(torch.nn.Module):
        def forward(self, q, k, v, mask):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    model = Attention().eval()
    args = (
        torch.randn(1, 2, 4, 8, generator=generator),
        torch.randn(1, 2, 5, 8, generator=generator),
        torch.randn(1, 2, 5, 8, generator=generator),
        torch.tensor([[True, False, True, False, True]]),
    )
    query_length = torch.export.Dim("query_length", min=2)
    key_length = torch.export.Dim("key_length", min=2)
    program = torch_onnx.export(
        model,
        args,
        opset_version=23,
        optimize=optimize,
        verbose=False,
        dynamic_shapes=(
            {2: query_length},
            {2: key_length},
            {2: key_length},
            {1: key_length},
        ),
    )
    try:
        alternative = (
            torch.randn(1, 2, 3, 8, generator=generator),
            torch.randn(1, 2, 6, 8, generator=generator),
            torch.randn(1, 2, 6, 8, generator=generator),
            torch.tensor([[True, False, True, False, True, False]]),
        )
        torch.testing.assert_close(
            program.call_reference(*alternative)[0],
            model(*alternative),
            rtol=1e-5,
            atol=1e-7,
        )
    finally:
        program.release()


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize(
    "input_dtype,target_dtype",
    [(torch.float32, torch.float64), (torch.float64, torch.float32)],
)
def test_cross_entropy_probability_targets_preserve_promoted_dtype(
    optimize, input_dtype, target_dtype
):
    x = torch.tensor([[2.0, -1.0, 0.5], [0.1, 0.2, 0.3]], dtype=input_dtype)
    target = torch.tensor([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]], dtype=target_dtype)
    model = _Function(lambda a, t: F.cross_entropy(a, t, label_smoothing=0.2)).eval()
    _check(model, (x, target), optimize=optimize)


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_smoothed_cross_entropy_all_ignored(optimize, reduction):
    x = torch.tensor([[2.0, -1.0, 0.5], [0.1, 0.2, 0.3]])
    target = torch.tensor([-100, -100])
    model = _Function(
        lambda a, t: F.cross_entropy(a, t, label_smoothing=0.5, reduction=reduction)
    ).eval()
    _check(model, (x, target), optimize=optimize)


@pytest.mark.parametrize("optimize", [False, True])
def test_issue_206815_unsigned_relu_is_identity(optimize):
    x = torch.tensor([0, 1, 127, 128, 255], dtype=torch.uint8)
    graph = _check(_Function(F.relu).eval(), (x,), optimize=optimize, rtol=0, atol=0)
    assert not any(node.op_type == "Relu" for node in graph.graph)


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize(
    "input_dtype,target_dtype",
    [(torch.float64, torch.float32), (torch.float32, torch.float64)],
)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_bce_logits_mixed_dtype_inplace_rounding_stages(
    optimize, input_dtype, target_dtype, weighted, reduction
):
    # ATen rounds the linear term to target dtype before cancellation, and
    # rounds a pos_weight-scaled log_sigmoid to input dtype before subtraction.
    x = torch.tensor([-1e6, -2e6, -314159.2], dtype=input_dtype)
    target = torch.tensor([1e-5, 1e-6, 0.0001], dtype=target_dtype)
    pos_weight = (
        torch.tensor([3.0, 0.5, 2.0], dtype=torch.float64) if weighted else None
    )
    weight = torch.tensor([0.5, 3.0, 1.5], dtype=torch.float64) if weighted else None
    model = _Function(
        lambda a, t: F.binary_cross_entropy_with_logits(
            a,
            t,
            pos_weight=pos_weight,
            weight=weight,
            reduction=reduction,
        )
    ).eval()
    _check(model, (x, target), optimize=optimize, rtol=1e-12, atol=0)


@pytest.mark.parametrize("optimize", [False, True])
def test_cross_entropy_large_class_count_does_not_round_through_logits_dtype(optimize):
    x = torch.zeros((1, 2049), dtype=torch.float16)
    target = torch.full((1, 2049), 1.0 / 2049, dtype=torch.float64)
    model = _Function(
        lambda a, t: F.cross_entropy(a, t, label_smoothing=1.0, reduction="none")
    ).eval()
    # ORT promotes the half LogSoftmax computation to float32 without retaining
    # its intermediate half rounding (also with ORT_DISABLE_ALL). Check the
    # graph's typed semantics exactly with ONNX reference inference as well.
    graph = _check(model, (x, target), optimize=optimize, rtol=2e-5, atol=0)
    feeds = {
        value.name: argument.numpy()
        for value, argument in zip(graph.graph.inputs, (x, target), strict=True)
    }
    (actual,) = ReferenceEvaluator(ir.to_proto(graph)).run(None, feeds)
    torch.testing.assert_close(
        torch.from_numpy(actual), model(x, target), rtol=1e-12, atol=0
    )


@pytest.mark.xfail(
    strict=True,
    reason="Compact opset-18 BCE log1p cannot retain sub-epsilon loss tails without extra passes",
)
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_bce_logits_sub_epsilon_positive_tail_known_limitation(optimize, dtype):
    x = torch.tensor([40.0, 80.0], dtype=dtype)
    target = torch.ones_like(x)
    model = _Function(
        lambda a, t: F.binary_cross_entropy_with_logits(a, t, reduction="none")
    ).eval()
    _check(model, (x, target), optimize=optimize, rtol=1e-6, atol=0)


@pytest.mark.parametrize("optimize", [False, True])
def test_im2col_and_col2im_support_unbatched_inputs(optimize):
    x_3d = torch.arange(1, 2 * 4 * 5 + 1, dtype=torch.float32).reshape(2, 4, 5)
    unfold = _Function(
        lambda t: F.unfold(
            t, kernel_size=(2, 3), dilation=(1, 1), padding=(1, 0), stride=(1, 2)
        )
    ).eval()
    unfolded = unfold(x_3d)
    _check(unfold, (x_3d,), optimize=optimize, rtol=0, atol=0)

    fold = _Function(
        lambda t: F.fold(
            t,
            output_size=(4, 5),
            kernel_size=(2, 3),
            dilation=(1, 1),
            padding=(1, 0),
            stride=(1, 2),
        )
    ).eval()
    _check(fold, (unfolded,), optimize=optimize, rtol=0, atol=0)

    # Batched inputs should not emit extra Unsqueeze/Squeeze wrappers.
    x_4d = x_3d.unsqueeze(0)
    batched_unfold = _check(unfold, (x_4d,), optimize=False, rtol=0, atol=0)
    assert not any(node.op_type == "Squeeze" for node in batched_unfold.graph)
    batched_fold = _check(fold, (unfold(x_4d),), optimize=False, rtol=0, atol=0)
    assert not any(
        node.op_type in {"Unsqueeze", "Squeeze"} for node in batched_fold.graph
    )


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("batched", [False, True])
def test_unfold_fold_roundtrip_with_dynamic_spatial_dims(batched, optimize):
    class UnfoldFold(torch.nn.Module):
        def forward(self, x):
            cols = F.unfold(x, kernel_size=(2, 3), padding=(1, 0), stride=(1, 1))
            return F.fold(
                cols,
                output_size=x.shape[-2:],
                kernel_size=(2, 3),
                padding=(1, 0),
                stride=(1, 1),
            )

    model = UnfoldFold().eval()
    example = torch.arange(1, 2 * 4 * 5 + 1, dtype=torch.float32).reshape(
        (1, 2, 4, 5) if batched else (2, 4, 5)
    )
    h_dim = torch.export.Dim("h", min=2, max=12)
    w_dim = torch.export.Dim("w", min=4, max=12)
    spatial_axes = {2: h_dim, 3: w_dim} if batched else {1: h_dim, 2: w_dim}
    program = torch_onnx.export(
        model,
        (example,),
        dynamic_shapes={"x": spatial_axes},
        opset_version=18,
        optimize=optimize,
        verbose=False,
    )
    try:
        for h, w in ((3, 4), (4, 5), (6, 7)):
            shape = (1, 2, h, w) if batched else (2, h, w)
            sample = torch.arange(1, 2 * h * w + 1, dtype=torch.float32).reshape(shape)
            expected = model(sample)
            torch.testing.assert_close(program(sample)[0], expected, rtol=0, atol=0)
            torch.testing.assert_close(
                program.call_reference(sample)[0], expected, rtol=0, atol=0
            )
    finally:
        program.release()
