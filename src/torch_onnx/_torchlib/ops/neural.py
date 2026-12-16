# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""PyTorch-owned native ONNX IR neural translations."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import onnx_ir as ir
import torch

from torch_onnx._torchlib._torchlib_registry import onnx_impl
from torch_onnx._torchlib.ops import (
    _promotion,
    _special_math,
    normalization,
)
from torch_onnx._torchlib.ops import (
    common as common_ops,
)
from torch_onnx._torchlib.ops.nn import (
    _attention_repeat_kv_for_group_query,
    _attention_scale,
)

if TYPE_CHECKING:
    from torch_onnx._ir_builder import TranslationContext


aten = torch.ops.aten
_INT64_MAX = 9223372036854775807
_INT64_MIN = -9223372036854775808


def _adjust_attributes_of_avg_pool(
    op: TranslationContext,
    expand_size: int,
    kernel_size: int | Sequence[int],
    stride: int | Sequence[int],
    padding: int | Sequence[int],
) -> tuple[Sequence[int], Sequence[int], Sequence[int]]:
    """Adjust attributes of avg_pool to match ONNX specification."""

    if isinstance(kernel_size, int):
        kernel_shape = [kernel_size] * expand_size
    else:
        kernel_shape = kernel_size

    if isinstance(padding, int):
        pads = [padding] * expand_size * 2
    elif len(padding) == 1:
        pads = list(padding) * expand_size * 2
    elif len(padding) == 2:
        pads = list(padding) * expand_size
    else:
        pads = list(padding) * 2

    if isinstance(stride, int):
        strides = [stride] * expand_size
    elif not stride:
        strides = kernel_shape
    else:
        strides = stride

    return (kernel_shape, strides, pads)


def _aten_avg_pool_onnx(
    op: TranslationContext,
    self: ir.Value,
    kernel_shape: Sequence[int],
    strides: Sequence[int],
    pads: Sequence[int],
    ceil_mode: bool,
    count_include_pad: bool,
    divisor_override: int | None = None,
) -> ir.Value:
    self_rank_is_unbatched_rank = (
        len(common_ops.require_shape(op, self)) == len(kernel_shape) + 1
    )
    if self_rank_is_unbatched_rank:  # C,H,W -> N,C,H,W and N=1
        self = op.Unsqueeze(self, [0])

    if divisor_override is not None:
        # Materialize complete zero-padded windows so AveragePool divides every
        # sum by the kernel volume, including partial ceil-mode end windows.
        spatial = op.Shape(self, start=2)
        pad_start = list(pads[: len(kernel_shape)])
        padded = op.Add(
            spatial, op.constant([2 * p for p in pad_start], dtype=ir.DataType.INT64)
        )
        numerator = op.Sub(padded, list(kernel_shape))
        if ceil_mode:
            numerator = op.Add(numerator, [s - 1 for s in strides])
        output_size = op.Add(op.Div(numerator, list(strides)), 1)
        if ceil_mode:
            last_start = op.Mul(op.Sub(output_size, 1), list(strides))
            output_size = op.Sub(
                output_size,
                op.Cast(
                    op.GreaterOrEqual(last_start, op.Add(spatial, pad_start)),
                    to=ir.DataType.INT64,
                ),
            )
        required = op.Add(
            op.Mul(op.Sub(output_size, 1), list(strides)), list(kernel_shape)
        )
        extra = op.Max(op.Sub(required, padded), 0)
        padding = op.Concat(
            op.constant([0, 0, *pad_start, 0, 0], dtype=ir.DataType.INT64),
            op.Add(extra, pad_start),
            axis=0,
        )
        self = op.Pad(self, padding)
        result = op.AveragePool(
            self,
            kernel_shape=kernel_shape,
            strides=strides,
            output_types=[self.type],
        )
        result = op.Div(
            op.Mul(result, op.cast_like(math.prod(kernel_shape), self)),
            op.cast_like(divisor_override, self),
        )
        if self_rank_is_unbatched_rank:
            result = op.Squeeze(result, [0])
        return result

    result = op.AveragePool(
        self,
        ceil_mode=ceil_mode,
        count_include_pad=count_include_pad,
        kernel_shape=kernel_shape,
        pads=pads,
        strides=strides,
    )

    if self_rank_is_unbatched_rank:
        result = op.Squeeze(result, [0])

    return result


@onnx_impl(aten.avg_pool1d.default)
def aten_avg_pool1d(
    op: TranslationContext,
    self: ir.Value,
    kernel_size: Sequence[int],
    stride: Sequence[int] = (),
    padding: Sequence[int] = (0,),
    ceil_mode: bool = False,
    count_include_pad: bool = True,
) -> ir.Value:
    """avg_pool1d(Tensor self, int[1] kernel_size, int[1] stride=[], int[1] padding=0, bool ceil_mode=False, bool count_include_pad=True) -> Tensor"""

    # Torch prefer to use single number x for kerne,stride,pad,dilation on both side implicitly
    # But ONNX needs pair number [x,y] to specify on each side explicitly
    # For pool3d, this number should be 3
    expand_size = 1

    kernel_shape, strides, pads = _adjust_attributes_of_avg_pool(
        op, expand_size, kernel_size, stride, padding
    )

    return _aten_avg_pool_onnx(
        op, self, kernel_shape, strides, pads, ceil_mode, count_include_pad
    )


@onnx_impl(aten.avg_pool2d.default)
def aten_avg_pool2d(
    op: TranslationContext,
    self: ir.Value,
    kernel_size: Sequence[int],
    stride: Sequence[int] = (),
    padding: Sequence[int] = (0, 0),
    ceil_mode: bool = False,
    count_include_pad: bool = True,
    divisor_override: int | None = None,
) -> ir.Value:
    """avg_pool2d(Tensor self, int[2] kernel_size, int[2] stride=[], int[2] padding=0, bool ceil_mode=False, bool count_include_pad=True, int? divisor_override=None) -> Tensor"""

    # Torch prefer to use single number x for kerne,stride,pad,dilation on both side implicitly
    # But ONNX needs pair number [x,y] to specify on each side explicitly
    # For pool3d, this number should be 3
    expand_size = 2

    kernel_shape, strides, pads = _adjust_attributes_of_avg_pool(
        op, expand_size, kernel_size, stride, padding
    )

    return _aten_avg_pool_onnx(
        op,
        self,
        kernel_shape,
        strides,
        pads,
        ceil_mode,
        count_include_pad,
        divisor_override,
    )


@onnx_impl(aten.avg_pool3d.default)
def aten_avg_pool3d(
    op: TranslationContext,
    self: ir.Value,
    kernel_size: Sequence[int],
    stride: Sequence[int] = (),
    padding: Sequence[int] = (0, 0, 0),
    ceil_mode: bool = False,
    count_include_pad: bool = True,
    divisor_override: int | None = None,
) -> ir.Value:
    """avg_pool3d(Tensor self, int[3] kernel_size, int[3] stride=[], int[3] padding=0, bool ceil_mode=False, bool count_include_pad=True, int? divisor_override=None) -> Tensor"""

    # Torch prefer to use single number x for kerne,stride,pad,dilation on both side implicitly
    # But ONNX needs pair number [x,y] to specify on each side explicitly
    # For pool3d, this number should be 3
    expand_size = 3

    kernel_shape, strides, pads = _adjust_attributes_of_avg_pool(
        op, expand_size, kernel_size, stride, padding
    )

    return _aten_avg_pool_onnx(
        op,
        self,
        kernel_shape,
        strides,
        pads,
        ceil_mode,
        count_include_pad,
        divisor_override,
    )


@onnx_impl(aten.celu.default)
def aten_celu(op: TranslationContext, self: ir.Value, alpha: float = 1.0) -> ir.Value:
    """celu(Tensor self, Scalar alpha=1.0) -> Tensor"""

    if self.dtype != ir.DataType.FLOAT:
        self_upcasted = op.Cast(self, to=ir.DataType.FLOAT)

        # op.Celu only support float32
        return op.Cast(op.Celu(self_upcasted, alpha=alpha), to=self.dtype)

    return op.Celu(self, alpha=alpha)


@onnx_impl(aten.col2im.default)
def aten_col2im(
    op: TranslationContext,
    self: ir.Value,
    output_size: ir.Value | Sequence[int | ir.Value],
    kernel_size: ir.Value,
    dilation: Sequence[int] = (1, 1),
    padding: Sequence[int] = (0, 0),
    stride: Sequence[int] = (1, 1),
) -> ir.Value:
    """col2im(Tensor self, SymInt[2] output_size, int[2] kernel_size, int[2] dilation, int[2] padding, int[2] stride) -> Tensor"""

    # assert(len(output_size)==2) for ONNX
    # assert(len(kernel_size)==2) for ONNX
    # assert(len(dilation)==2) for ONNX
    # assert(len(stride)==2) for ONNX

    # The pads should be [w, x, y, z] for ONNX
    if len(padding) == 1:  # [w] -> [w, w, w, w]
        pads = list(padding) * 4
    elif len(padding) == 2:  # [w, x] -> [w, x, w, x]
        pads = list(padding) * 2
    else:  # assert len(padding) == 4, already [w, x, y, z]
        pads = padding

    if isinstance(output_size, Sequence) and any(
        isinstance(dim, ir.Value) for dim in output_size
    ):
        output_size = common_ops.merge_dims(op, output_size)

    unbatched = self.shape is not None and len(self.shape) == 2
    if unbatched:
        self = op.Unsqueeze(self, [0])

    result = op.Col2Im(
        self,
        output_size,
        kernel_size,
        dilations=dilation,
        pads=pads,
        strides=stride,
    )
    if unbatched:
        result = op.Squeeze(result, [0])
    return result


@onnx_impl(aten.cross_entropy_loss.default)
def aten_cross_entropy_loss(
    op: TranslationContext,
    self: ir.Value,
    target: ir.Value,
    weight: ir.Value | None = None,
    reduction: int = 1,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
) -> ir.Value:
    """Cross entropy with class-index or probability targets and label smoothing."""
    unbatched = len(common_ops.require_shape(op, self)) == 1
    if unbatched:
        self = op.Unsqueeze(self, [0])
        target = op.Unsqueeze(target, [0])
    rank = len(common_ops.require_shape(op, self))
    reduction_name = {0: "none", 1: "mean", 2: "sum"}[reduction]
    if not 0.0 <= label_smoothing <= 1.0:
        raise ValueError("label_smoothing must be between 0 and 1")
    # Keep the integer class count exact until the consuming loss computation
    # chooses its dtype (probability targets can be wider than the logits).
    classes = op.Gather(op.Shape(self), 1)
    if weight is not None:
        broadcast_weight = op.Reshape(weight, [1, -1, *([1] * (rank - 2))])
    else:
        broadcast_weight = None

    if common_ops.require_dtype(op, target).is_floating_point():
        log_probs = op.LogSoftmax(self, axis=1)
        probabilities = target
        if label_smoothing:
            probabilities = op.Add(
                op.Mul(target, 1.0 - label_smoothing),
                op.Div(
                    op.cast_like(label_smoothing, target), op.cast_like(classes, target)
                ),
            )
        probabilities, log_probs = _promotion.promote(op, probabilities, log_probs)
        loss = op.Mul(probabilities, log_probs)
        if broadcast_weight is not None:
            loss, broadcast_weight = _promotion.promote(op, loss, broadcast_weight)
            loss = op.Mul(loss, broadcast_weight)
        loss = op.Neg(op.ReduceSum(loss, [1], keepdims=False))
        if reduction == 1:
            loss = op.ReduceMean(loss, keepdims=False)
        elif reduction == 2:
            loss = op.ReduceSum(loss, keepdims=False)
    else:
        loss, log_probs = op.SoftmaxCrossEntropyLoss(
            self,
            target,
            weight,
            reduction=reduction_name,
            ignore_index=ignore_index,
            outputs=2,
        )
        if label_smoothing:
            smooth = log_probs
            if broadcast_weight is not None:
                smooth = op.Mul(smooth, broadcast_weight)
            smooth = op.Neg(op.ReduceSum(smooth, [1], keepdims=False))
            valid = op.Not(op.Equal(target, ignore_index))
            smooth = op.Where(valid, smooth, 0.0)
            if reduction != 0:
                smooth = op.ReduceSum(smooth, keepdims=False)
                if reduction == 1:
                    if weight is None:
                        normalizer = op.cast_like(valid, self)
                    else:
                        safe_target = op.Where(valid, target, 0)
                        normalizer = op.Where(
                            valid, op.Gather(weight, safe_target), 0.0
                        )
                    smooth = op.Div(smooth, op.ReduceSum(normalizer, keepdims=False))
            loss = op.Add(
                op.Mul(loss, 1.0 - label_smoothing),
                op.Mul(
                    smooth,
                    op.Div(
                        op.cast_like(label_smoothing, self), op.cast_like(classes, self)
                    ),
                ),
            )
    if unbatched and reduction == 0:
        loss = op.Squeeze(loss, [0])
    return loss


@onnx_impl(aten.soft_margin_loss.default)
def aten_soft_margin_loss(
    op: TranslationContext,
    self: ir.Value,
    target: ir.Value,
    reduction: int = 1,
) -> ir.Value:
    """Keep log1p tails and ATen's input-dtype exponential overflow."""
    dtype = common_ops.require_dtype(op, self)
    if target.dtype != dtype:
        target = op.Cast(target, to=dtype)
    margin = op.Mul(op.Neg(self), target)
    if dtype == ir.DataType.BFLOAT16:
        exponential = op.Cast(op.Exp(op.Cast(margin, to=ir.DataType.FLOAT)), to=dtype)
    else:
        exponential = op.Exp(margin)
    if op.builder.opset >= 29:
        loss = op.Log1p(exponential)
    else:
        loss = _special_math.log1p(op, exponential)
    if reduction:
        computation, _ = _promotion.reduction_dtypes(op, loss)
        loss = op.Cast(loss, to=computation) if loss.dtype != computation else loss
        if reduction == 1:
            shape = loss.shape
            if shape is not None and all(isinstance(dim, int) for dim in shape):
                loss = (
                    op.constant(math.nan, dtype=computation)
                    if any(dim == 0 for dim in shape)
                    else op.ReduceMean(loss, keepdims=False)
                )
            else:
                # ReduceMean is undefined for empty inputs in the ONNX spec.
                loss = op.Div(
                    op.ReduceSum(loss, keepdims=False),
                    op.Cast(op.Size(loss), to=computation),
                )
        else:
            loss = op.ReduceSum(loss, keepdims=False)
    return op.cast_like(loss, self) if loss.dtype != dtype else loss


@onnx_impl(aten.binary_cross_entropy_with_logits.default)
def aten_binary_cross_entropy_with_logits(
    op: TranslationContext,
    self: ir.Value,
    target: ir.Value,
    weight: ir.Value | None = None,
    pos_weight: ir.Value | None = None,
    reduction: int = 1,
) -> ir.Value:
    """Use stable softplus instead of taking Log of a saturated Sigmoid."""
    # Stable log-sum-exp avoids overflow for large negative logits. Keep this
    # compact: compensating tiny log1p tails adds several full-tensor passes.
    log_term = op.Add(
        op.Max(op.Neg(self), 0.0),
        op.Log(op.Add(op.Exp(op.Neg(op.Abs(self))), 1.0)),
    )
    if pos_weight is not None:
        pos_delta, promoted_target = _promotion.promote(
            op, op.Sub(pos_weight, 1.0), target
        )
        log_weight = op.Add(op.Mul(pos_delta, promoted_target), 1.0)
        log_weight, log_term = _promotion.promote(op, log_weight, log_term)
        # ATen multiplies log_sigmoid_input in place, retaining input dtype.
        log_term = op.cast_like(op.Mul(log_weight, log_term), self)
    negative_weight, promoted_self = _promotion.promote(op, op.Sub(1.0, target), self)
    # Match ATen's (1-target).mul_(input).sub_(log_sigmoid_input) stages.
    # Delaying these casts changes cancellation for mixed input/target dtypes.
    linear_term = op.cast_like(op.Mul(negative_weight, promoted_self), target)
    linear_term, log_term = _promotion.promote(op, linear_term, log_term)
    loss = op.cast_like(op.Add(linear_term, log_term), target)
    if weight is not None:
        loss, weight = _promotion.promote(op, loss, weight)
        loss = op.cast_like(op.Mul(loss, weight), target)
    if reduction == 1:
        loss = op.ReduceMean(loss, keepdims=False)
    elif reduction == 2:
        loss = op.ReduceSum(loss, keepdims=False)
    return loss


@onnx_impl(aten.elu.default)
def aten_elu(
    op: TranslationContext,
    self: ir.Value,
    alpha: float = 1.0,
    scale: float = 1.0,
    input_scale: float = 1.0,
) -> ir.Value:
    """elu(Tensor self, Scalar alpha=1, Scalar scale=1, Scalar input_scale=1) -> Tensor"""

    input_scale_value = op.cast_like(input_scale, self)
    scale_value = op.cast_like(scale, self)
    self = op.Mul(self, input_scale_value)
    return op.Mul(op.Elu(self, alpha=alpha), scale_value)


@onnx_impl(aten.gelu.default, opset_introduced=18)
def aten_gelu(
    op: TranslationContext, self: ir.Value, approximate: str = "none"
) -> ir.Value:
    """gelu(Tensor self, *, str approximate='none') -> Tensor"""

    if approximate == "tanh":
        result = _aten_gelu_approximate_tanh(op, self)
    else:
        result = _aten_gelu_approximate_none(op, self)
    return result


def _aten_gelu_approximate_none(op: TranslationContext, self: ir.Value) -> ir.Value:
    """gelu(Tensor self, *, str approximate='none') -> Tensor"""

    # GELU(x) = 0.5 * x * [1 + ERF(x/sqrt(2)]
    inner = op.Div(
        self,
        op.constant(1.4142135623730951, dtype=common_ops.require_dtype(op, self)),
    )
    erf = op.Erf(inner)
    inner = op.Add(erf, op.constant(1, dtype=common_ops.require_dtype(op, self)))
    inner = op.Mul(op.constant(0.5, dtype=common_ops.require_dtype(op, self)), inner)
    result = op.Mul(self, inner)
    return result


def _aten_gelu_approximate_tanh(op: TranslationContext, self: ir.Value) -> ir.Value:
    """gelu(Tensor self, *, str approximate='none') -> Tensor"""

    # GELU(x) = 0.5 * x * {1 + Tanh[\sqrt(2/pi) * (x + 0.044715 * x^3)]}
    cubed = op.Pow(self, op.constant(3, dtype=common_ops.require_dtype(op, self)))
    inner = op.Mul(
        op.constant(0.044715, dtype=common_ops.require_dtype(op, self)), cubed
    )
    inner = op.Add(self, inner)
    # math.sqrt(2.0/math.pi) = 0.7978845608028654
    sqrt_two_over_pi = op.constant(
        0.7978845608028654, dtype=common_ops.require_dtype(op, self)
    )
    inner = op.Mul(sqrt_two_over_pi, inner)
    inner = op.Tanh(inner)
    inner = op.Add(inner, op.constant(1, dtype=common_ops.require_dtype(op, self)))
    inner = op.Mul(op.constant(0.5, dtype=common_ops.require_dtype(op, self)), inner)
    result = op.Mul(self, inner)
    return result


@onnx_impl(aten.glu.default)
def aten_glu(op: TranslationContext, self: ir.Value, dim: int = -1) -> ir.Value:
    """glu(Tensor self, int dim=-1) -> Tensor"""

    first, second = op.Split(self, axis=dim, num_outputs=2, outputs=2)
    result = op.Mul(first, op.Sigmoid(second))
    return result


@onnx_impl(aten.group_norm.default, opset_introduced=18)
def aten_group_norm(
    op: TranslationContext,
    input: ir.Value,
    num_groups: int,
    weight: ir.Value | None = None,
    bias: ir.Value | None = None,
    eps: float = 1e-05,
    cudnn_enabled: bool = True,
) -> ir.Value:
    """group_norm(Tensor input, int num_groups, Tensor? weight=None, Tensor? bias=None, float eps=1e-05, bool cudnn_enabled=True) -> Tensor"""

    return normalization.aten_native_group_norm(
        op, input, weight, bias, group=num_groups, eps=eps
    )[0]


@onnx_impl(aten.hardsigmoid.default)
def aten_hardsigmoid(op: TranslationContext, self: ir.Value) -> ir.Value:
    """hardsigmoid(Tensor self) -> Tensor"""

    return op.HardSigmoid(self, alpha=1 / 6, beta=1 / 2)


@onnx_impl(aten.hardswish.default)
def aten_hardswish(op: TranslationContext, self: ir.Value) -> ir.Value:
    """hardswish(Tensor self) -> Tensor"""

    return op.HardSwish(self)


@onnx_impl(aten.hardtanh.default)
def aten_hardtanh(
    op: TranslationContext, self: ir.Value, min_val: float = -1.0, max_val: float = 1.0
) -> ir.Value:
    """hardtanh(Tensor self, Scalar min_val=-1, Scalar max_val=1) -> Tensor"""

    return op.Clip(self, min_val, max_val)


@onnx_impl(aten.hardtanh_backward.default)
def aten_hardtanh_backward(
    op: TranslationContext,
    grad_output: ir.Value,
    self: ir.Value,
    min_val: float,
    max_val: float,
) -> ir.Value:
    """hardtanh_backward(Tensor grad_output, Tensor self, Scalar min_val, Scalar max_val) -> Tensor"""

    max_mask = op.Where(op.Greater(self, max_val), 0.0, 1.0)
    min_mask = op.Where(op.Less(self, min_val), 0.0, 1.0)
    return op.Mul(op.Mul(grad_output, max_mask), min_mask)


def _get_im2col_indices_along_dim(
    op: TranslationContext,
    input_d: ir.Value,
    kernel_size_d: int,
    dilation_d: int,
    padding_d: int,
    stride_d: int,
):
    # Input is always 4-D (N, C, H, W)
    # Calculate indices of sliding blocks along spatial dimension
    # Slide kernel over input each dim d:
    # each dimension d ranges from 0 to input[d]+2xpadding[d]-dilation[d]x(kernel_size[d]-1)
    # with steps = stride

    blocks_d = op.Add(input_d, (padding_d * 2) - (dilation_d * (kernel_size_d - 1)))

    # Stride kernel over input and find starting indices along dim d
    blocks_d_indices = op.Range(0, blocks_d, stride_d)
    blocks_d_indices = op.Unsqueeze(blocks_d_indices, [0])

    # Apply dilation on kernel and find its indices along dim d
    kernel_grid = op.Range(0, kernel_size_d * dilation_d, dilation_d)
    kernel_mask = op.Unsqueeze(kernel_grid, [1])

    # Broadcast and add kernel staring positions (indices) with
    # kernel_grid along dim d, to get block indices along dim d
    block_mask = op.Add(blocks_d_indices, kernel_mask)

    return block_mask


def _get_im2col_padded_input(op: TranslationContext, input, padding_h, padding_w):
    # Input is always 4-D tensor (N, C, H, W)
    # Padding tensor has the following format: (padding_h, padding_w)
    # Reshape the padding to follow ONNX format: (dim1_begin, dim2_begin,...,dim1_end, dim2_end,...)
    pad = op.Concat(
        op.constant([0, 0], dtype=ir.DataType.INT64),
        op.Unsqueeze(padding_h, [0]),
        op.Unsqueeze(padding_w, [0]),
        op.constant([0, 0], dtype=ir.DataType.INT64),
        op.Unsqueeze(padding_h, [0]),
        op.Unsqueeze(padding_w, [0]),
        axis=0,
    )
    return op.Pad(input, pad)


def _get_im2col_output_shape(op: TranslationContext, input, kernel_h, kernel_w):
    input_shape = op.Shape(input)
    batch_dim = op.Gather(input_shape, 0, axis=0)
    channel_dim = op.Gather(input_shape, 1, axis=0)
    channel_unfolded = op.Mul(channel_dim, kernel_h * kernel_w)

    return op.Concat(
        op.Unsqueeze(batch_dim, [0]),
        op.Unsqueeze(channel_unfolded, [0]),
        op.constant([-1], dtype=ir.DataType.INT64),
        axis=0,
    )


@onnx_impl(aten.im2col.default)
def aten_im2col(
    op: TranslationContext,
    self: ir.Value,
    kernel_size: Sequence[int],
    dilation: Sequence[int] = (1, 1),
    padding: Sequence[int] = (0, 0),
    stride: Sequence[int] = (1, 1),
) -> ir.Value:
    """im2col(Tensor self, int[2] kernel_size, int[2] dilation=1, int[2] padding=0, int[2] stride=1) -> Tensor"""

    unbatched = self.shape is not None and len(self.shape) == 3
    if unbatched:
        self = op.Unsqueeze(self, [0])

    input_shape = op.Shape(self)
    input_h = op.Gather(input_shape, 2, axis=0)
    input_w = op.Gather(input_shape, 3, axis=0)

    if not isinstance(kernel_size, Sequence):
        kernel_size = (kernel_size, kernel_size)
    kernel_sizes = list(kernel_size)

    if not isinstance(dilation, Sequence):
        dilation = (dilation, dilation)
    dilations = list(dilation)

    if not isinstance(padding, Sequence):
        padding = (padding, padding)
    pads = list(padding)

    if isinstance(stride, int):
        stride = (stride, stride)
    strides = list(stride)

    stride_h, stride_w = strides[0], strides[1]
    padding_h, padding_w = pads[0], pads[1]
    dilation_h, dilation_w = dilations[0], dilations[1]
    kernel_h, kernel_w = kernel_sizes[0], kernel_sizes[1]

    blocks_row_indices = _get_im2col_indices_along_dim(
        op, input_h, kernel_h, dilation_h, padding_h, stride_h
    )
    blocks_col_indices = _get_im2col_indices_along_dim(
        op, input_w, kernel_w, dilation_w, padding_w, stride_w
    )

    output_shape = _get_im2col_output_shape(op, self, kernel_h, kernel_w)
    padded_input = _get_im2col_padded_input(op, self, padding_h, padding_w)

    # For a 4D matrix of size (1, 1, 3, 3) as below with kernel_size=2, stride=1, and dilation=1
    # [[[[1., 2., 3.,],
    #    [4., 5., 6.,],
    #    [7., 8., 9.,]]]]
    # First gather indices along rows (dim=2) with blocks_row_indices = [[0,1], [1,2]] to get:
    # [[[[[1., 2., 3.],
    #     [4., 5., 6.]],
    #    [[4., 5., 6.],
    #     [7., 8., 9.]]]]]
    # And then gather along cols (dim=4) with blocks_row_indices = [[0,1], [1,2]] to get:
    # [[[[[[1., 2.],
    #      [4., 5.]],
    #     [[2., 3.],
    #      [5., 6]]],
    #    [[[4., 5.],
    #      [7., 8.]],
    #     [[5., 6.],
    #      [8., 9.]]]]]]
    # Transpose dims 3 (depth) and 4 (rows), and then reshape to output shape (1, 1, 4, 4) to get:
    #  [[[1., 2., 4., 5.],
    #    [2., 3., 5., 6.],
    #    [4., 5., 7., 8.],
    #    [5., 6., 8., 9.]]]
    output = op.Gather(padded_input, blocks_row_indices, axis=2)
    output = op.Gather(output, blocks_col_indices, axis=4)
    output = op.Transpose(output, perm=[0, 1, 2, 4, 3, 5])
    result = op.Reshape(output, output_shape)
    if unbatched:
        result = op.Squeeze(result, [0])
    return result


@onnx_impl(aten.leaky_relu.default)
def aten_leaky_relu(
    op: TranslationContext, self: ir.Value, negative_slope: float = 0.01
) -> ir.Value:
    """leaky_relu(Tensor self, Scalar negative_slope=0.01) -> Tensor"""

    return op.LeakyRelu(self, alpha=negative_slope)


@onnx_impl(aten.linear.default)
def aten_linear(
    op: TranslationContext,
    input: ir.Value,
    weight: ir.Value,
    bias: ir.Value | None = None,
) -> ir.Value:
    """linear(Tensor input, Tensor weight, Tensor? bias=None) -> Tensor"""

    if (
        len(common_ops.require_shape(op, input)) == 2
        and len(common_ops.require_shape(op, weight)) == 2
    ):
        # Use Gemm for the rank 2 input
        return op.Gemm(input, weight, bias, transB=True)
    if len(common_ops.require_shape(op, weight)) == 1:
        # In rare cases the weight can be 1d. aten::linear does not support a
        # bias with a 1d weight (mat2 must be a matrix). eager linear contracts
        # the last dim away in this case, so squeeze the dim added for MatMul
        # back off.
        if bias is not None:
            raise NotImplementedError(
                "aten::linear with 1D weight and bias is not supported. "
                "Omit bias or supply a 2D weight."
            )

        weight_transposed = op.Unsqueeze(weight, [1])
        return op.Squeeze(op.MatMul(input, weight_transposed), [-1])
    if len(common_ops.require_shape(op, weight)) != 2:
        raise ValueError(
            f"aten::linear expects a 1D or 2D weight, got shape {weight.shape}. "
            "Supply a weight with at most two dimensions."
        )
    weight_transposed = op.Transpose(weight, perm=[1, 0])
    mul = op.MatMul(input, weight_transposed)
    if bias is None:
        return mul
    return op.Add(mul, bias)


@onnx_impl(aten.log_sigmoid.default)
def aten_log_sigmoid(op: TranslationContext, self: ir.Value) -> ir.Value:
    """log_sigmoid(Tensor self) -> Tensor"""

    return op.Log(op.Sigmoid(self))


@onnx_impl(aten.max_pool1d.default)
def aten_max_pool1d(
    op: TranslationContext,
    self: ir.Value,
    kernel_size: Sequence[int],
    stride: Sequence[int] = (),
    padding: Sequence[int] = (0,),
    dilation: Sequence[int] = (1,),
    ceil_mode: bool = False,
) -> ir.Value:
    """max_pool1d(Tensor self, int[1] kernel_size, int[1] stride=[], int[1] padding=0, int[1] dilation=1, bool ceil_mode=False) -> Tensor"""

    # Torch prefers to use single number x for kernel, stride, pad and dilation on both sides implicitly.
    # But ONNX needs to specify a tuple of three ints for all sides explicitly.
    expand_size = 1

    kernel_shape, strides, pads, dilations = _adjust_attributes_of_max_pool(
        op, expand_size, kernel_size, stride, padding, dilation
    )

    return _aten_max_pool_onnx(
        op, self, kernel_shape, strides, pads, dilations, ceil_mode, 2
    )


@onnx_impl(("aten::max_pool1d_with_indices",))
def aten_max_pool1d_with_indices(
    op: TranslationContext,
    self: ir.Value,
    kernel_size: Sequence[int],
    stride: Sequence[int] = (),
    padding: Sequence[int] = (0,),
    dilation: Sequence[int] = (1,),
    ceil_mode: bool = False,
) -> tuple[ir.Value, ir.Value]:
    """max_pool1d_with_indices(Tensor self, int[1] kernel_size, int[1] stride=[], int[1] padding=0, int[1] dilation=1, bool ceil_mode=False) -> (Tensor, Tensor)"""

    # Torch prefers to use single number x for kernel, stride, pad and dilation on both sides implicitly.
    # But ONNX needs to specify a tuple of three ints for all sides explicitly.
    expand_size = 1

    kernel_shape, strides, pads, dilations = _adjust_attributes_of_max_pool(
        op, expand_size, kernel_size, stride, padding, dilation
    )

    return _aten_max_pool_with_indices_onnx(
        op,
        self,
        kernel_shape,
        strides,
        pads,
        dilations,
        ceil_mode,
        2,
        ([1] * expand_size),
        ([0] * expand_size),
        ([2 + i for i in range(expand_size)]),
    )


def _adjust_attributes_of_max_pool(
    op: TranslationContext,
    expand_size: int,
    kernel_size: int | Sequence[int],
    stride: int | Sequence[int],
    padding: int | Sequence[int],
    dilation: int | Sequence[int],
) -> tuple[Sequence[int], Sequence[int], Sequence[int], Sequence[int]]:
    dilations = [dilation] * expand_size if isinstance(dilation, int) else dilation

    if isinstance(kernel_size, int):
        kernel_shape = [kernel_size] * expand_size
    else:
        kernel_shape = kernel_size

    # NOTE: expand_size is the dimension of pooling kernel,
    # ONNX needs begin and end padding so we need to double the padding

    # NOTE: expand size prevents padding from being a single int in
    # multiple dimension cases
    if isinstance(padding, int):
        pads = [padding] * expand_size * 2
    elif len(padding) == 1:
        pads = list(padding) * expand_size * 2
    elif len(padding) == 2:
        # 2D padding
        pads = list(padding) * 2
    elif len(padding) == 3:
        # 3D padding
        pads = list(padding) * 2
    else:
        # When padding is already done for all dimensions,
        # we don't need to double it
        # eg: (1, 1, 1, 1, 1, 1)
        pads = padding

    if isinstance(stride, int):
        strides = [stride] * expand_size
    elif not stride:
        strides = kernel_shape
    else:
        strides = stride

    return (kernel_shape, strides, pads, dilations)


@onnx_impl(aten.max_pool2d.default)
def aten_max_pool2d(
    op: TranslationContext,
    self: ir.Value,
    kernel_size: Sequence[int],
    stride: Sequence[int] = (),
    padding: Sequence[int] = (0, 0),
    dilation: Sequence[int] = (1, 1),
    ceil_mode: bool = False,
) -> ir.Value:
    """max_pool2d(Tensor self, int[2] kernel_size, int[2] stride=[], int[2] padding=0, int[2] dilation=1, bool ceil_mode=False) -> Tensor"""

    # Torch prefers to use single number x for kernel, stride, pad and dilation on both sides implicitly.
    # But ONNX needs to specify a pair of number [x,y] on each side explicitly.
    expand_size = 2

    kernel_shape, strides, pads, dilations = _adjust_attributes_of_max_pool(
        op, expand_size, kernel_size, stride, padding, dilation
    )

    return _aten_max_pool_onnx(
        op, self, kernel_shape, strides, pads, dilations, ceil_mode, 3
    )


def _static_ceil_pool_padding(
    op: TranslationContext,
    value: ir.Value,
    kernel: Sequence[int],
    stride: Sequence[int],
    pads: Sequence[int],
    dilation: Sequence[int],
    ceil_mode: bool,
) -> tuple[Sequence[int], bool]:
    if not ceil_mode:
        return pads, ceil_mode
    sizes = common_ops.require_shape(op, value)[-len(kernel) :]
    if not all(isinstance(size, int) for size in sizes):
        return pads, ceil_mode
    adjusted = list(pads)
    for axis, size in enumerate(sizes):
        if not isinstance(size, int):
            raise AssertionError("Expected static pooling dimension")
        step, left = stride[axis], pads[axis]
        effective = dilation[axis] * (kernel[axis] - 1) + 1
        count = (
            size + left + pads[axis + len(kernel)] - effective + step - 1
        ) // step + 1
        if (count - 1) * step >= size + left:
            count -= 1
        right = max(0, (count - 1) * step + effective - size - left)
        if right >= kernel[axis]:
            return pads, ceil_mode
        adjusted[axis + len(kernel)] = right
    # Explicit floor-mode padding avoids ONNX ceil shape inference counting a
    # final window that starts entirely in the right padding.
    return adjusted, False


def _aten_max_pool_onnx(
    op: TranslationContext,
    self: ir.Value,
    kernel_shape: Sequence[int],
    strides: Sequence[int],
    pads: Sequence[int],
    dilations: Sequence[int],
    ceil_mode: bool,
    unbatched_rank: int,
) -> ir.Value:
    pads, ceil_mode = _static_ceil_pool_padding(
        op, self, kernel_shape, strides, pads, dilations, ceil_mode
    )
    self_rank_is_unbatched_rank = (
        len(common_ops.require_shape(op, self)) == unbatched_rank
    )
    if self_rank_is_unbatched_rank:  # C,H,W -> N,C,H,W and N=1
        self = op.Unsqueeze(self, [0])

    pool_result, _ = op.MaxPool(
        self,
        ceil_mode=ceil_mode,
        dilations=dilations,
        kernel_shape=kernel_shape,
        pads=pads,
        strides=strides,
        outputs=2,
    )

    if self_rank_is_unbatched_rank:
        pool_result = op.Squeeze(pool_result, [0])

    return pool_result


@onnx_impl(aten.max_pool3d.default)
def aten_max_pool3d(
    op: TranslationContext,
    self: ir.Value,
    kernel_size: Sequence[int],
    stride: Sequence[int] = (),
    padding: Sequence[int] = (0, 0, 0),
    dilation: Sequence[int] = (1, 1, 1),
    ceil_mode: bool = False,
) -> ir.Value:
    """max_pool3d(Tensor self, int[3] kernel_size, int[3] stride=[], int[3] padding=0, int[3] dilation=1, bool ceil_mode=False) -> Tensor"""

    # Torch prefers to use single number x for kernel, stride, pad and dilation on both sides implicitly.
    # But ONNX needs to specify a tuple of three ints for all sides explicitly.
    expand_size = 3

    kernel_shape, strides, pads, dilations = _adjust_attributes_of_max_pool(
        op, expand_size, kernel_size, stride, padding, dilation
    )

    return _aten_max_pool_onnx(
        op, self, kernel_shape, strides, pads, dilations, ceil_mode, 4
    )


@onnx_impl(aten.max_pool2d_with_indices.default)
def aten_max_pool2d_with_indices(
    op: TranslationContext,
    self: ir.Value,
    kernel_size: Sequence[int],
    stride: Sequence[int] = (),
    padding: Sequence[int] = (0, 0),
    dilation: Sequence[int] = (1, 1),
    ceil_mode: bool = False,
) -> tuple[ir.Value, ir.Value]:
    """max_pool2d_with_indices(Tensor self, int[2] kernel_size, int[2] stride=[], int[2] padding=0, int[2] dilation=1, bool ceil_mode=False) -> (Tensor, Tensor)"""

    # Torch prefers to use single number x for kernel, stride, pad and dilation on both sides implicitly.
    # But ONNX needs to specify a pair of number [x,y] on each side explicitly.
    expand_size = 2

    kernel_shape, strides, pads, dilations = _adjust_attributes_of_max_pool(
        op, expand_size, kernel_size, stride, padding, dilation
    )

    return _aten_max_pool_with_indices_onnx(
        op,
        self,
        kernel_shape,
        strides,
        pads,
        dilations,
        ceil_mode,
        3,
        ([1] * expand_size),
        ([0] * expand_size),
        ([2 + i for i in range(expand_size)]),
    )


@onnx_impl(aten.max_pool3d_with_indices.default)
def aten_max_pool3d_with_indices(
    op: TranslationContext,
    self: ir.Value,
    kernel_size: Sequence[int],
    stride: Sequence[int] = (),
    padding: Sequence[int] = (0, 0, 0),
    dilation: Sequence[int] = (1, 1, 1),
    ceil_mode: bool = False,
) -> tuple[ir.Value, ir.Value]:
    """max_pool3d_with_indices(Tensor self, int[3] kernel_size, int[3] stride=[], int[3] padding=0, int[3] dilation=1, bool ceil_mode=False) -> (Tensor, Tensor)"""

    # Torch prefers to use single number x for kernel, stride, pad and dilation on both sides implicitly.
    # But ONNX needs to specify a tuple of three ints for all sides explicitly.
    expand_size = 3

    kernel_shape, strides, pads, dilations = _adjust_attributes_of_max_pool(
        op, expand_size, kernel_size, stride, padding, dilation
    )

    return _aten_max_pool_with_indices_onnx(
        op,
        self,
        kernel_shape,
        strides,
        pads,
        dilations,
        ceil_mode,
        4,
        ([1] * expand_size),
        ([0] * expand_size),
        ([2 + i for i in range(expand_size)]),
    )


def _aten_max_pool_with_indices_onnx(
    op: TranslationContext,
    self: ir.Value,
    kernel_size: Sequence[int],
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int],
    ceil_mode: bool,
    unbatched_rank: int,
    n_dims_one: Sequence[int],
    n_dims_zero: Sequence[int],
    n_dims_axes: Sequence[int],
) -> tuple[ir.Value, ir.Value]:
    padding, ceil_mode = _static_ceil_pool_padding(
        op, self, kernel_size, stride, padding, dilation, ceil_mode
    )
    self_rank_is_unbatched_rank = (
        len(common_ops.require_shape(op, self)) == unbatched_rank
    )
    if self_rank_is_unbatched_rank:
        self = op.Unsqueeze(self, [0])

    pool_result, indices = op.MaxPool(
        self,
        ceil_mode=ceil_mode,
        dilations=dilation,
        kernel_shape=kernel_size,
        pads=padding,
        strides=stride,
        outputs=2,
    )

    # Simple but hacky way to get flattened indices values
    # to be used to convert the indices values to non-flattened.
    # In ONNX the indices are computed as a flatten 1-D tensor,
    # so the values in indices are in [0, N x C x D1 x ... x Dn).
    # To convert the indices to the same format used by PyTorch,
    # we first execute a maxpool with a kernel and stride of 1 on the same input.
    # This will result in a tensor of indices in which each index will have it's own value.
    # Using this tensor as a reference, we extract the first index of each axis and subtract
    # it from each index of this axis in the indices to convert.
    # This step will result in a tensor where each dimension has values of indices within
    # the dimension it is in.
    # For Maxpool1d(kernel=1,stride=1,return_indices=True), with the input torch.ones(1,2,2).
    # The computed indices are the following:
    # output indices pytorch :
    #     [[0,1],
    #      [0,1]]
    # output indices onnx:
    #     [[0,1],
    #      [2,3]]
    # The purpose was to convert the indices from one format to the other to be able to match the results.
    # So flattened_indices will have the value of each index and will be equal to :
    #     [[0,1],
    #     [2,3]]
    # Then call Slice to get the first value of each line (so 0 and 2).
    # And the subtraction executes :
    #     [[0-0,1-0],
    #     [2-2,3-2]]
    # So indices results to the expected output which is :
    #     [[0,1],
    #     [0,1]]
    # For more information :
    # https://github.com/pytorch/pytorch/pull/16455#issuecomment-460776407
    _, flatten_indices = op.MaxPool(
        self,
        dilations=dilation,
        kernel_shape=n_dims_one,
        strides=n_dims_one,
        outputs=2,
    )

    ends = op.constant(n_dims_one, dtype=ir.DataType.INT64)
    starts = op.constant(n_dims_zero, dtype=ir.DataType.INT64)
    axes = op.constant(n_dims_axes, dtype=ir.DataType.INT64)

    delta = op.Slice(flatten_indices, starts, ends, axes)
    indices = op.Sub(indices, delta)

    if self_rank_is_unbatched_rank:
        pool_result = op.Squeeze(pool_result, [0])
        indices = op.Squeeze(indices, [0])

    return (pool_result, indices)


@onnx_impl(aten.mish.default)
def aten_mish(op: TranslationContext, self: ir.Value) -> ir.Value:
    """mish(Tensor self) -> Tensor"""

    return op.Mish(self)


@onnx_impl(aten.mse_loss.default)
def aten_mse_loss(
    op: TranslationContext, self: ir.Value, target: ir.Value, reduction: int = 1
) -> ir.Value:
    """mse_loss(Tensor self, Tensor target, int reduction=Mean) -> Tensor"""
    _, result_dtype = _promotion.reduction_dtypes(
        op,
        _promotion.cast(
            op,
            self,
            _promotion.dtypes(op, self, target, kind="COMPLEX_TO_FLOAT")[1],
        ),
        integral_to_long=False,
    )
    self, target = _promotion.promote(
        op, self, target, kind="COMPLEX_TO_FLOAT", opmath=True
    )
    # FIXME: When reduction=0, the shape(result) will be different than other case
    result = op.Mul(
        op.Sub(self, target),
        op.Sub(self, target),
    )
    if reduction == 1:  # mean
        result = op.ReduceMean(result, keepdims=False)
    if reduction == 2:  # sum
        result = op.ReduceSum(result, keepdims=False)

    return _promotion.reduction_result(op, result, result_dtype)


@onnx_impl(aten.nll_loss.default)
def aten_nll_loss(
    op: TranslationContext,
    self: ir.Value,
    target: ir.Value,
    weight: ir.Value | None = None,
    reduction: int = 1,
    ignore_index: int = -100,
) -> ir.Value:
    """nll_loss(Tensor self, Tensor target, Tensor? weight=None, int reduction=Mean, SymInt ignore_index=-100) -> Tensor"""

    self_rank_is_1 = len(common_ops.require_shape(op, self)) == 1
    if self_rank_is_1:  # self rank should be at least 2
        self = op.Unsqueeze(self, [0])

    rank_target = len(common_ops.require_shape(op, target))
    if rank_target == 0:  # target rank should be at least 1
        target = op.Unsqueeze(target, [0])

    if reduction == 0:
        reduction_str = "none"
    elif reduction == 1:
        reduction_str = "mean"
    else:  # assert reduction == 2
        reduction_str = "sum"

    result = op.NegativeLogLikelihoodLoss(
        self,
        target,
        weight,
        ignore_index=ignore_index,
        reduction=reduction_str,
    )

    if self_rank_is_1:
        result = op.Squeeze(result)

    return result


@onnx_impl(aten.nll_loss_forward.default)
def aten_nll_loss_forward(
    op: TranslationContext,
    self: ir.Value,
    target: ir.Value,
    weight: ir.Value | None,
    reduction: int,
    ignore_index: int,
) -> tuple[ir.Value, ir.Value]:
    """nll_loss_forward(Tensor self, Tensor target, Tensor? weight, int reduction, SymInt ignore_index) -> (Tensor output, Tensor total_weight)"""

    output = aten_nll_loss(op, self, target, weight, reduction, ignore_index)
    # FIXME: Fake a total_weight tensor for now. It should be different based on weight, reduction and ignore_index
    if weight is None:
        total_weight = op.cast_like(op.Size(output), self)
    else:
        total_weight = op.cast_like(op.Size(output), weight)
    return output, total_weight


def _process_padding(
    op: TranslationContext, padding: Sequence[ir.Value | int], rank: int
) -> ir.Value:
    """Convert PyTorch padding for ONNX Pad."""
    if not isinstance(padding, list | tuple):
        raise ValueError(
            f"ONNX padding expects a list or tuple, got {type(padding).__name__}. "
            "Supply the before/after padding for each padded dimension."
        )
    if all(isinstance(pad, int) for pad in padding):
        paddings = [pad for pad in padding if isinstance(pad, int)]
        zeros = [0] * (rank * 2 - len(paddings))
        paddings = [*paddings, *zeros]
        paddings = paddings[-2::-2] + paddings[-1::-2]
        return op.Constant(value=ir.tensor(paddings, dtype=ir.DataType.INT64))
    else:
        paddings = []
        for pad in padding:
            if isinstance(pad, int):
                paddings.append(op.constant([pad], dtype=ir.DataType.INT64))
            else:
                # Dynamic value
                paddings.append(op.Reshape(pad, [-1]))
        # Create a series of 1d zero tensors
        zero = op.constant([0], dtype=ir.DataType.INT64)
        zeros = [zero] * (rank * 2 - len(paddings))
        paddings = [*paddings, *zeros]
        # Interleave the padding values
        paddings = paddings[-2::-2] + paddings[-1::-2]
        return op.Concat(*paddings, axis=0)


@onnx_impl(aten.pad.default)
def aten_pad(
    op: TranslationContext,
    self: ir.Value,
    pad: Sequence[ir.Value],
    mode: str = "constant",
    value: float | None = None,
) -> ir.Value:
    """pad(Tensor self, SymInt[] pad, str mode="constant", float? value=None) -> Tensor"""

    rank = len(common_ops.require_shape(op, self))
    if mode == "circular" and op.builder.opset < 19:
        # Pad's wrap mode was introduced in opset 19. Older schemas need
        # modular gather indices to express circular padding.
        result = self
        for index in range(0, len(pad), 2):
            before, after = pad[index : index + 2]
            axis = rank - index // 2 - 1
            before = op.cast_like(before, op.constant(0, dtype=ir.DataType.INT64))
            after = op.cast_like(after, before)
            size = op.Gather(op.Shape(result), axis)
            start = op.Max(op.Neg(before), 0)
            end = op.Sub(size, op.Max(op.Neg(after), 0))
            cropped = op.Slice(
                result, op.Reshape(start, [1]), op.Reshape(end, [1]), [axis]
            )
            cropped_size = op.Gather(op.Shape(cropped), axis)
            positions = op.Range(
                op.Neg(op.Max(before, 0)), op.Add(cropped_size, op.Max(after, 0)), 1
            )
            # Keep the divisor defined even when both the axis and range are empty.
            indices = op.Mod(positions, op.Max(cropped_size, 1))
            result = op.Gather(cropped, indices, axis=axis)
        return result
    paddings = _process_padding(op, pad, rank)
    const_value = (
        op.Constant(value=ir.tensor(value, dtype=ir.DataType(self.dtype)))
        if value is not None
        else None
    )
    onnx_mode = {
        "constant": "constant",
        "reflect": "reflect",
        "replicate": "edge",
        "circular": "wrap",
    }[mode]

    return op.Pad(self, paddings, const_value, mode=onnx_mode)


@onnx_impl(aten.reflection_pad1d.default)
def aten_reflection_pad1d(
    op: TranslationContext, self: ir.Value, padding: Sequence[ir.Value]
) -> ir.Value:
    """reflection_pad1d(Tensor self, SymInt[2] padding) -> Tensor"""

    # assert len(padding) == 2
    # Input of padding argument should be [x,y], need change to onnx format [0, x, 0, y]
    rank = len(common_ops.require_shape(op, self))
    paddings = _process_padding(op, padding, rank)
    return op.Pad(self, paddings, mode="reflect")


@onnx_impl(aten.reflection_pad2d.default)
def aten_reflection_pad2d(
    op: TranslationContext, self: ir.Value, padding: Sequence[ir.Value]
) -> ir.Value:
    """reflection_pad2d(Tensor self, SymInt[4] padding) -> Tensor"""
    rank = len(common_ops.require_shape(op, self))
    paddings = _process_padding(op, padding, rank)
    return op.Pad(self, paddings, mode="reflect")


@onnx_impl(aten.reflection_pad3d.default)
def aten_reflection_pad3d(
    op: TranslationContext, self: ir.Value, padding: Sequence[ir.Value]
) -> ir.Value:
    """reflection_pad3d(Tensor self, SymInt[6] padding) -> Tensor"""
    rank = len(common_ops.require_shape(op, self))
    paddings = _process_padding(op, padding, rank)
    return op.Pad(self, paddings, mode="reflect")


@onnx_impl(aten.relu.default)
def aten_relu(op: TranslationContext, self: ir.Value) -> ir.Value:
    """relu(Tensor self) -> Tensor"""

    if common_ops.require_dtype(op, self) in (
        ir.DataType.UINT8,
        ir.DataType.UINT16,
        ir.DataType.UINT32,
        ir.DataType.UINT64,
    ):
        return op.Identity(self)
    return op.Relu(self)


@onnx_impl(aten.relu6.default)
def aten_relu6(op: TranslationContext, self: ir.Value) -> ir.Value:
    """relu6(Tensor self) -> Tensor"""

    zero = op.cast_like(0, self)
    six = op.cast_like(6, self)
    return op.Clip(self, zero, six)


@onnx_impl(aten.replication_pad1d.default)
def aten_replication_pad1d(
    op: TranslationContext, self: ir.Value, padding: Sequence[ir.Value]
) -> ir.Value:
    """replication_pad1d(Tensor self, SymInt[2] padding) -> Tensor"""

    rank = len(common_ops.require_shape(op, self))
    paddings = _process_padding(op, padding, rank)
    return op.Pad(self, paddings, mode="edge")


@onnx_impl(aten.replication_pad2d.default)
def aten_replication_pad2d(
    op: TranslationContext, self: ir.Value, padding: Sequence[ir.Value]
) -> ir.Value:
    """replication_pad2d(Tensor self, SymInt[4] padding) -> Tensor"""

    rank = len(common_ops.require_shape(op, self))
    paddings = _process_padding(op, padding, rank)
    return op.Pad(self, paddings, mode="edge")


@onnx_impl(aten.replication_pad3d.default)
def aten_replication_pad3d(
    op: TranslationContext, self: ir.Value, padding: Sequence[ir.Value]
) -> ir.Value:
    """replication_pad3d(Tensor self, SymInt[6] padding) -> Tensor"""

    rank = len(common_ops.require_shape(op, self))
    paddings = _process_padding(op, padding, rank)
    return op.Pad(self, paddings, mode="edge")


def _causal_attention_mask(
    op: TranslationContext, query: ir.Value, key: ir.Value
) -> ir.Value:
    """Create a causal mask for the given query and key tensors.

    Equivalent to::
        mask = torch.ones(L, S, dtype=torch.bool).tril(diagonal=0)
        attn_mask = torch.zeros(L, S, dtype=torch.float)
        attn_mask = attn_mask.masked_fill(not mask, -float("inf"))

    Args:
        query: Tensor of shape [..., L, E]
        key: Tensor of shape [..., S, E]

    Returns:
        Tensor of shape [L, S]
    """
    q_shape = op.Shape(query)
    k_shape = op.Shape(key)

    target_length = op.Slice(
        q_shape,
        op.constant([-2], dtype=ir.DataType.INT64),
        op.constant([-1], dtype=ir.DataType.INT64),
    )
    source_length = op.Slice(
        k_shape,
        op.constant([-2], dtype=ir.DataType.INT64),
        op.constant([-1], dtype=ir.DataType.INT64),
    )
    # attn_mask = torch.ones(L, S) := {
    size = op.Concat(target_length, source_length, axis=0)
    attn_mask = op.Expand(op.constant(1.0, dtype=ir.DataType.FLOAT), size)
    # }
    attn_mask = op.Trilu(attn_mask, upper=0)
    # The causal mask has 0s in the lower triangle and the lowest representable value
    # of the query dtype in the upper triangle. The lowest finite value is used instead
    # of -inf to stay consistent with the boolean mask path and to avoid producing NaN
    # in the subsequent Softmax when a row is fully masked.
    # The constants are built in the query dtype directly rather than in float32 and
    # cast down, because casting float32's lowest value to float16 overflows to -inf.
    attn_mask = op.Where(
        op.Equal(attn_mask, op.constant(0.0, dtype=ir.DataType.FLOAT)),
        op.Constant(
            value=ir.tensor(
                common_ops.require_dtype(op, query).min,
                dtype=common_ops.require_dtype(op, query),
            )
        ),
        op.Constant(value=ir.tensor(0.0, dtype=query.dtype)),
    )
    return attn_mask


@onnx_impl(aten.scaled_dot_product_attention.default, opset_introduced=18)
def aten_scaled_dot_product_attention(
    op: TranslationContext,
    query: ir.Value,
    key: ir.Value,
    value: ir.Value,
    attn_mask: ir.Value | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> ir.Value:
    """scaled_dot_product_attention(Tensor query, Tensor key, Tensor value, Tensor? attn_mask=None, float dropout_p=0.0, bool is_causal=False, *, float? scale=None, bool enable_gqa=False) -> Tensor

    Reference: https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html

    Equivalent to the PyTorch code::
        scale_factor = 1 / math.sqrt(Q.size(-1)) if scale is None else scale
        attn_mask = (
            torch.ones(L, S, dtype=torch.bool).tril(diagonal=0)
            if is_causal
            else attn_mask
        )
        attn_mask = (
            attn_mask.masked_fill(not attn_mask, -float("inf"))
            if attn_mask.dtype == torch.bool
            else attn_mask
        )
        attn_weight = torch.softmax(
            (Q @ K.transpose(-2, -1) * scale_factor) + attn_mask, dim=-1
        )
        attn_weight = torch.dropout(attn_weight, dropout_p)
        return attn_weight @ V

    where Q, K, V are the query, key, and value tensors, respectively.
    L is the target sequence length, S is the source sequence length, and E is the embedding size.
    """
    # Optional inputs are handled during native construction.
    if is_causal and attn_mask is not None:
        raise ValueError(
            "is_causal and attn_mask cannot be set at the same time. "
            "Set is_causal=False or omit attn_mask."
        )

    ranks = [
        len(common_ops.require_shape(op, tensor)) for tensor in (query, key, value)
    ]
    if any(rank < 2 for rank in ranks):
        raise ValueError(
            "SDPA requires query, key and value with at least 2 dimensions "
            f"[..., sequence, channels]; got {query.shape}, {key.shape}, {value.shape}."
        )

    # Reference: https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
    scale_tensor = _attention_scale(op, query) if scale is None else scale
    scale_tensor = op.cast_like(scale_tensor, query)

    if is_causal:
        attn_mask = _causal_attention_mask(op, query, key)

    if enable_gqa:
        if any(rank < 3 for rank in ranks):
            raise ValueError(
                "Grouped-query attention requires a head dimension at axis -3."
            )
        query_heads = common_ops.require_shape(op, query)[-3]
        key_heads = common_ops.require_shape(op, key)[-3]
        if not isinstance(query_heads, int) or not isinstance(key_heads, int):
            raise ValueError(
                "Grouped-query attention needs known query and key head counts. "
                "Keep dimension -3 static when exporting with enable_gqa=True."
            )
        if query_heads != key_heads:
            key, value = _attention_repeat_kv_for_group_query(op, query, key, value)

    return _attention(op, query, key, value, attn_mask, scale_tensor, dropout_p)


@onnx_impl(aten._scaled_dot_product_flash_attention_for_cpu.default)
def aten__scaled_dot_product_flash_attention_for_cpu(
    op: TranslationContext,
    query: ir.Value,
    key: ir.Value,
    value: ir.Value,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    attn_mask: ir.Value | None = None,
    scale: float | None = None,
) -> tuple[ir.Value, ir.Value]:
    """_scaled_dot_product_flash_attention_for_cpu(Tensor query, Tensor key, Tensor value, float dropout_p=0.0, bool is_causal=False, *, Tensor? attn_mask=None, float? scale=None) -> (Tensor output, Tensor logsumexp)"""
    result = aten_scaled_dot_product_attention(
        op,
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
    )
    query_shape = op.Shape(query)
    query_first_dims = op.Slice(query_shape, [0], [1])
    query_second_dims = op.Slice(query_shape, [1], [2])
    num_heads = op.Slice(query_shape, [-2], [-1])
    logsumexp_dim = op.Cast(
        op.Mul(
            op.Ceil(
                op.Div(
                    op.Cast(query_second_dims, to=ir.DataType.FLOAT),
                    32.0,
                ),
            ),
            32.0,
        ),
        to=ir.DataType.INT64,
    )
    logsum_exp = op.Expand(
        0.0,
        op.Concat(query_first_dims, num_heads, logsumexp_dim, axis=0),
    )
    return result, logsum_exp


def _attention(op: TranslationContext, query, key, value, attn_mask, scale, dropout_p):
    # Rank is known at export time even when dimension sizes are symbolic.
    # Transpose directly to preserve empty axes (flattening through -1 does not).
    rank = len(common_ops.require_shape(op, key))
    key_transposed = op.Transpose(key, perm=[*range(rank - 2), rank - 1, rank - 2])
    # https://github.com/pytorch/pytorch/blob/12da0c70378b5be9135c6fda62a9863bce4a4818/aten/src/ATen/native/transformers/attention.cpp#L653
    # Scale q, k before matmul for stability see https://tinyurl.com/sudb9s96 for math.
    scale_sqrt = op.Sqrt(op.Abs(scale))
    query_scaled = op.Mul(query, op.Mul(scale_sqrt, op.Sign(scale)))
    key_scaled = op.Mul(
        key_transposed,
        op.cast_like(scale_sqrt, key_transposed),
    )
    logits = op.MatMul(query_scaled, key_scaled)
    boolean_mask = attn_mask is not None and attn_mask.dtype == ir.DataType.BOOL
    query_dtype = common_ops.require_dtype(op, query)
    zero = op.constant(0.0, dtype=query_dtype)
    neg_inf = op.constant(-math.inf, dtype=query_dtype)
    if attn_mask is not None:
        mask = attn_mask
        if boolean_mask:
            # Turn the Boolean mask to float: attn_mask.masked_fill(not attn_mask, -float('inf')).
            mask = op.Where(mask, zero, neg_inf)
        logits = op.Add(logits, mask)
    attn_weight = op.Softmax(logits, axis=-1)
    # Zero only rows whose post-mask logits are all -inf (where Softmax produces
    # 0/0 = NaN), leaving genuine NaNs from inputs or masks intact.
    all_neg_inf = op.Equal(
        op.ReduceSum(
            op.Cast(op.Not(op.Equal(logits, neg_inf)), to=ir.DataType.INT64),
            op.constant([-1], dtype=ir.DataType.INT64),
            keepdims=1,
        ),
        op.constant(0, dtype=ir.DataType.INT64),
    )
    attn_weight = op.Where(all_neg_inf, zero, attn_weight)
    if dropout_p == 1.0:
        attn_weight = op.Expand(zero, op.Shape(attn_weight))
    elif dropout_p != 0:
        attn_weight, _ = op.Dropout(attn_weight, dropout_p, True, outputs=2)
    return op.MatMul(attn_weight, value)


@onnx_impl(aten.silu.default)
def aten_silu(op: TranslationContext, self: ir.Value) -> ir.Value:
    """silu(Tensor self) -> Tensor"""

    return op.Mul(self, op.Sigmoid(self))


@onnx_impl(aten.silu.default, opset_introduced=24)
def aten_silu_opset24(op: TranslationContext, self: ir.Value) -> ir.Value:
    """silu(Tensor self) -> Tensor"""
    return op.Swish(self)


@onnx_impl(aten.softplus.default)
def aten_softplus(
    op: TranslationContext, self: ir.Value, beta: float = 1.0, threshold: float = 20.0
) -> ir.Value:
    """softplus(Tensor self, Scalar beta=1, Scalar threshold=20) -> Tensor"""
    dtype = common_ops.require_dtype(op, self)
    beta_val = op.constant(beta, dtype=dtype)
    threshold_val = op.constant(threshold, dtype=dtype)
    self_scaled = op.Mul(self, beta_val)
    softplus = op.Div(op.Softplus(self_scaled), beta_val)
    return op.Where(op.Greater(self_scaled, threshold_val), self, softplus)


def _get_upsample_align_corners_mode(
    op: TranslationContext, align_corners: bool
) -> str:
    return "align_corners" if align_corners else "half_pixel"


def _aten_upsample_output_size(
    op: TranslationContext,
    self: ir.Value,
    output_size: ir.Value,
    mode: str,
    coordinate_transformation_mode: str,
    antialias: int = 0,
    cubic_coeff_a: float = -0.75,
    exclude_outside: int = 0,
) -> ir.Value:
    batch_and_channel = op.Shape(self, end=2, start=0)
    # When output_size is passed in as a list of integers, the torch.onnx
    # graph builder when handling op.Concat may fail
    # to determine the output type. We cast it to INT64 to ensure the output
    output_size = common_ops.merge_dims(op, output_size)
    # Append the batch and channel dimensions to the requested output size
    output_size = op.Concat(batch_and_channel, output_size, axis=0)
    return op.Resize(
        self,
        None,
        None,
        output_size,
        mode=mode,
        coordinate_transformation_mode=coordinate_transformation_mode,
        cubic_coeff_a=cubic_coeff_a,
        nearest_mode="floor",
        antialias=antialias,
        exclude_outside=exclude_outside,
    )


def _aten_upsample_scales(
    op: TranslationContext,
    self: ir.Value,
    scale_factors: Sequence[float],
    mode: str,
    coordinate_transformation_mode: str,
    antialias: int = 0,
    cubic_coeff_a: float = -0.75,
    exclude_outside: int = 0,
) -> ir.Value:
    # For 2D the format is [1.0, 1.0, scale_h, scale_w]; include every spatial axis.
    return op.Resize(
        self,
        None,
        op.constant(
            [1.0] * (len(common_ops.require_shape(op, self)) - len(scale_factors))
            + list(scale_factors),
            dtype=ir.DataType.FLOAT,
        ),
        None,
        mode=mode,
        coordinate_transformation_mode=coordinate_transformation_mode,
        cubic_coeff_a=cubic_coeff_a,
        nearest_mode="floor",
        antialias=antialias,
        exclude_outside=exclude_outside,
    )


@onnx_impl(aten.upsample_bicubic2d.default)
def aten_upsample_bicubic2d(
    op: TranslationContext,
    self: ir.Value,
    output_size: ir.Value,
    align_corners: bool,
    scales_h: float | None = None,
    scales_w: float | None = None,
) -> ir.Value:
    """upsample_bicubic2d(Tensor self, SymInt[2] output_size, bool align_corners, float? scales_h=None, float? scales_w=None) -> Tensor"""

    # NOTE: Based on experimentation, scales_h and scales_w are always ignored in PyTorch,
    # unless when align_corners is True, in which case we do not know what is going on.
    coordinate_transformation_mode = _get_upsample_align_corners_mode(op, align_corners)
    return _aten_upsample_output_size(
        op,
        self,
        output_size,
        mode="cubic",
        coordinate_transformation_mode=coordinate_transformation_mode,
    )


@onnx_impl(aten._upsample_bicubic2d_aa.default)
def aten__upsample_bicubic2d_aa(
    op: TranslationContext,
    self: ir.Value,
    output_size: ir.Value,
    align_corners: bool,
    scales_h: float | None = None,
    scales_w: float | None = None,
) -> ir.Value:
    """_upsample_bicubic2d_aa(Tensor self, SymInt[2] output_size, bool align_corners, float? scales_h=None, float? scales_w=None) -> Tensor"""

    coordinate_transformation_mode = _get_upsample_align_corners_mode(op, align_corners)
    if scales_h is not None and scales_w is not None:
        return _aten_upsample_scales(
            op,
            self,
            [scales_h, scales_w],
            mode="cubic",
            coordinate_transformation_mode=coordinate_transformation_mode,
            antialias=1,
            cubic_coeff_a=-0.5,
            exclude_outside=1,
        )
    # PyTorch uses cubic_coeff_a=-0.5 (Keys interpolation, PIL-compatible) when
    # antialias=True, as opposed to -0.75 (OpenCV-compatible) for the non-antialias case.
    # exclude_outside=1 matches PyTorch's antialias kernel, which drops out-of-bounds
    # samples from the filter window and renormalizes the remaining weights so they
    # sum to 1. Without it the ONNX Resize keeps phantom out-of-bounds weight in the
    # denominator and produces values that differ from eager near the boundary.
    return _aten_upsample_output_size(
        op,
        self,
        output_size,
        mode="cubic",
        coordinate_transformation_mode=coordinate_transformation_mode,
        antialias=1,
        cubic_coeff_a=-0.5,
        exclude_outside=1,
    )


@onnx_impl(aten.upsample_bicubic2d.vec)
def aten_upsample_bicubic2d_vec(
    op: TranslationContext,
    self: ir.Value,
    output_size: ir.Value,
    align_corners: bool,
    scale_factors: Sequence[float] | None,
) -> ir.Value:
    """upsample_bicubic2d.vec(Tensor input, SymInt[]? output_size, bool align_corners, float[]? scale_factors) -> Tensor"""

    coordinate_transformation_mode = _get_upsample_align_corners_mode(op, align_corners)
    if scale_factors is not None:
        result = _aten_upsample_scales(
            op,
            self,
            scale_factors,
            mode="cubic",
            coordinate_transformation_mode=coordinate_transformation_mode,
        )
    else:
        result = _aten_upsample_output_size(
            op,
            self,
            output_size,
            mode="cubic",
            coordinate_transformation_mode=coordinate_transformation_mode,
        )

    return result


@onnx_impl(aten.upsample_bilinear2d.default)
def aten_upsample_bilinear2d(
    op: TranslationContext,
    self: ir.Value,
    output_size: ir.Value,
    align_corners: bool,
    scales_h: float | None = None,
    scales_w: float | None = None,
) -> ir.Value:
    """upsample_bilinear2d(Tensor self, SymInt[2] output_size, bool align_corners, float? scales_h=None, float? scales_w=None) -> Tensor"""

    # NOTE: Based on experimentation, scales_h and scales_w are always ignored in PyTorch,
    # unless when align_corners is True, in which case we do not know what is going on.
    coordinate_transformation_mode = _get_upsample_align_corners_mode(op, align_corners)
    return _aten_upsample_output_size(
        op,
        self,
        output_size,
        coordinate_transformation_mode=coordinate_transformation_mode,
        mode="linear",
    )


@onnx_impl(aten._upsample_bilinear2d_aa.default)
def aten__upsample_bilinear2d_aa(
    op: TranslationContext,
    self: ir.Value,
    output_size: ir.Value,
    align_corners: bool,
    scales_h: float | None = None,
    scales_w: float | None = None,
) -> ir.Value:
    """_upsample_bilinear2d_aa(Tensor self, SymInt[2] output_size, bool align_corners, float? scales_h=None, float? scales_w=None) -> Tensor"""

    coordinate_transformation_mode = _get_upsample_align_corners_mode(op, align_corners)
    if scales_h is not None and scales_w is not None:
        return _aten_upsample_scales(
            op,
            self,
            [scales_h, scales_w],
            mode="linear",
            coordinate_transformation_mode=coordinate_transformation_mode,
            antialias=1,
            exclude_outside=1,
        )
    # exclude_outside=1 matches PyTorch's antialias kernel, which drops out-of-bounds
    # samples from the filter window and renormalizes the remaining weights so they
    # sum to 1. Without it the ONNX Resize keeps phantom out-of-bounds weight in the
    # denominator and produces values that differ from eager near the boundary.
    return _aten_upsample_output_size(
        op,
        self,
        output_size,
        coordinate_transformation_mode=coordinate_transformation_mode,
        mode="linear",
        antialias=1,
        exclude_outside=1,
    )


@onnx_impl(aten.upsample_bilinear2d.vec)
def aten_upsample_bilinear2d_vec(
    op: TranslationContext,
    self: ir.Value,
    output_size: ir.Value | None,
    align_corners: bool,
    scale_factors: Sequence[float] | None,
) -> ir.Value:
    """upsample_bilinear2d.vec(Tensor input, SymInt[]? output_size, bool align_corners, float[]? scale_factors) -> Tensor"""

    coordinate_transformation_mode = _get_upsample_align_corners_mode(op, align_corners)
    if scale_factors is not None:
        result = _aten_upsample_scales(
            op,
            self,
            scale_factors,
            mode="linear",
            coordinate_transformation_mode=coordinate_transformation_mode,
        )
    else:
        if output_size is None:
            raise ValueError(
                "aten::upsample_bilinear2d.vec received neither output_size nor "
                "scale_factors. Supply one of them to determine the output shape."
            )
        result = _aten_upsample_output_size(
            op,
            self,
            output_size,
            mode="linear",
            coordinate_transformation_mode=coordinate_transformation_mode,
        )

    return result


@onnx_impl(aten.upsample_linear1d.default)
def aten_upsample_linear1d(
    op: TranslationContext,
    self: ir.Value,
    output_size: ir.Value,
    align_corners: bool,
    scales: float | None = None,
) -> ir.Value:
    """upsample_linear1d(Tensor self, SymInt[1] output_size, bool align_corners, float? scales=None) -> Tensor"""
    coordinate_transformation_mode = _get_upsample_align_corners_mode(op, align_corners)
    # scales is ignored in PyTorch
    return _aten_upsample_output_size(
        op,
        self,
        output_size,
        mode="linear",
        coordinate_transformation_mode=coordinate_transformation_mode,
    )


@onnx_impl(aten.upsample_linear1d.vec)
def aten_upsample_linear1d_vec(
    op: TranslationContext,
    self: ir.Value,
    output_size: ir.Value | None,
    align_corners: bool,
    scale_factors: Sequence[float] | None,
) -> ir.Value:
    """upsample_linear1d.vec(Tensor input, SymInt[]? output_size, bool align_corners, float[]? scale_factors) -> Tensor"""

    coordinate_transformation_mode = _get_upsample_align_corners_mode(op, align_corners)
    if scale_factors is not None:
        return _aten_upsample_scales(
            op,
            self,
            scale_factors,
            mode="linear",
            coordinate_transformation_mode=coordinate_transformation_mode,
        )
    if output_size is None:
        raise ValueError(
            "aten::upsample_linear1d.vec received neither output_size nor "
            "scale_factors. Supply one of them to determine the output shape."
        )
    return _aten_upsample_output_size(
        op,
        self,
        output_size,
        mode="linear",
        coordinate_transformation_mode=coordinate_transformation_mode,
    )


@onnx_impl(aten.upsample_nearest1d.default)
def aten_upsample_nearest1d(
    op: TranslationContext,
    self: ir.Value,
    output_size: ir.Value,
    scales: float | None = None,
) -> ir.Value:
    """upsample_nearest1d(Tensor self, SymInt[1] output_size, float? scales=None) -> Tensor"""
    if scales is not None:
        return _aten_upsample_scales(op, self, [scales], "nearest", "asymmetric")
    else:
        return _aten_upsample_output_size(
            op, self, output_size, "nearest", "asymmetric"
        )


@onnx_impl(
    (
        aten.upsample_nearest1d.vec,
        aten.upsample_nearest2d.vec,
        aten.upsample_nearest3d.vec,
    )
)
def aten_upsample_nearestnd_vec(
    op: TranslationContext,
    input: ir.Value,
    output_size: ir.Value | None = None,
    scale_factors: Sequence[float] | None = None,
) -> ir.Value:
    """upsample_nearest3d.vec(Tensor input, SymInt[]? output_size, float[]? scale_factors) -> Tensor"""

    if scale_factors is not None:
        return _aten_upsample_scales(op, input, scale_factors, "nearest", "asymmetric")
    else:
        if output_size is None:
            raise ValueError(
                "aten::upsample_nearestnd.vec received neither output_size nor "
                "scale_factors. Supply one of them to determine the output shape."
            )
        return _aten_upsample_output_size(
            op, input, output_size, "nearest", "asymmetric"
        )


@onnx_impl(aten.upsample_nearest2d.default)
def aten_upsample_nearest2d(
    op: TranslationContext,
    self: ir.Value,
    output_size: ir.Value,
    scales_h: float | None = None,
    scales_w: float | None = None,
) -> ir.Value:
    """upsample_nearest2d(Tensor self, SymInt[2] output_size, float? scales_h=None, float? scales_w=None) -> Tensor"""

    if scales_h is not None and scales_w is not None:
        return _aten_upsample_scales(
            op,
            self,
            [scales_h, scales_w],
            "nearest",
            "asymmetric",
        )
    else:
        return _aten_upsample_output_size(
            op, self, output_size, "nearest", "asymmetric"
        )


@onnx_impl(aten.upsample_nearest3d.default)
def aten_upsample_nearest3d(
    op: TranslationContext,
    self: ir.Value,
    output_size: ir.Value,
    scales_d: float | None = None,
    scales_h: float | None = None,
    scales_w: float | None = None,
) -> ir.Value:
    """upsample_nearest3d(Tensor self, SymInt[3] output_size, float? scales_d=None, float? scales_h=None, float? scales_w=None) -> Tensor"""

    if scales_d is not None and scales_h is not None and scales_w is not None:
        return _aten_upsample_scales(
            op,
            self,
            [scales_d, scales_h, scales_w],
            "nearest",
            "asymmetric",
        )
    else:
        return _aten_upsample_output_size(
            op, self, output_size, "nearest", "asymmetric"
        )


@onnx_impl(aten.upsample_trilinear3d.default)
def aten_upsample_trilinear3d(
    op: TranslationContext,
    self: ir.Value,
    output_size: ir.Value,
    align_corners: bool,
    scales_d: float | None = None,
    scales_h: float | None = None,
    scales_w: float | None = None,
) -> ir.Value:
    """upsample_trilinear3d(Tensor self, SymInt[3] output_size, bool align_corners, float? scales_d=None, float? scales_h=None, float? scales_w=None) -> Tensor"""

    del scales_d
    del scales_h
    del scales_w

    coordinate_transformation_mode = _get_upsample_align_corners_mode(op, align_corners)
    return _aten_upsample_output_size(
        op,
        self,
        output_size,
        mode="linear",
        coordinate_transformation_mode=coordinate_transformation_mode,
    )


@onnx_impl(aten.upsample_trilinear3d.vec)
def aten_upsample_trilinear3d_vec(
    op: TranslationContext,
    self: ir.Value,
    output_size: ir.Value,
    align_corners: bool,
    scale_factors: Sequence[float] | None,
) -> ir.Value:
    """upsample_trilinear3d.vec(Tensor input, SymInt[]? output_size, bool align_corners, float[]? scale_factors) -> Tensor"""

    coordinate_transformation_mode = _get_upsample_align_corners_mode(op, align_corners)
    if scale_factors is not None:
        result = _aten_upsample_scales(
            op,
            self,
            scale_factors,
            mode="linear",
            coordinate_transformation_mode=coordinate_transformation_mode,
        )
    else:
        result = _aten_upsample_output_size(
            op,
            self,
            output_size,
            mode="linear",
            coordinate_transformation_mode=coordinate_transformation_mode,
        )
    return result


def _aten__scaled_dot_product_flash_attention_fillin_empty_outputs(
    op: TranslationContext,
    query: ir.Value,
) -> tuple[ir.Value, ir.Value, ir.Value, ir.Value]:
    query_first_three_dims = op.Slice(
        op.Shape(query),
        op.constant([0], dtype=ir.DataType.INT64),
        op.constant([3], dtype=ir.DataType.INT64),
    )
    logsumexp = op.Expand(0.0, query_first_three_dims)
    empty_tensor_int = op.ConstantOfShape(
        op.Constant(value=ir.tensor([], dtype=ir.DataType.INT64)),
    )
    # ConstantOfShape requires an INT64 shape even for a FLOAT dummy output.
    empty_tensor_float = op.ConstantOfShape(
        op.Constant(value=ir.tensor([], dtype=ir.DataType.INT64)),
    )
    empty_int = op.constant(0, dtype=ir.DataType.INT64)

    return logsumexp, empty_tensor_int, empty_int, empty_tensor_float


@onnx_impl(aten._scaled_dot_product_flash_attention.default, opset_introduced=18)
def aten__scaled_dot_product_flash_attention(
    op: TranslationContext,
    query: ir.Value,
    key: ir.Value,
    value: ir.Value,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    return_debug_mask: bool = False,
    scale: float | None = None,
) -> tuple[
    ir.Value,
    ir.Value,
    ir.Value,
    ir.Value,
    ir.Value,
    ir.Value,
    ir.Value,
    ir.Value,
    ir.Value,
]:
    """_scaled_dot_product_flash_attention(Tensor query, Tensor key, Tensor value, float dropout_p=0.0, bool is_causal=False, bool return_debug_mask=False, *, float? scale=None) -> (Tensor output, Tensor logsumexp, Tensor cum_seq_q, Tensor cum_seq_k, int max_q, int max_k, Tensor philox_seed, Tensor philox_offset, Tensor debug_attn_mask)

    One of the implementations of scaled_dot_product_attention.
    Reference: https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html

    NOTE: Currently, there are three implementations of nn.scaled_dot_product_attention in PyTorch due to optimization.
    However, it's the same implementation from ONNX perspective.

    """
    result = aten_scaled_dot_product_attention(
        op, query, key, value, dropout_p=dropout_p, is_causal=is_causal, scale=scale
    )

    # The followings are not consumed by the graph.
    (
        logsumexp,
        empty_tensor_int,
        empty_int,
        empty_tensor_float,
    ) = _aten__scaled_dot_product_flash_attention_fillin_empty_outputs(op, query)

    return (
        result,
        logsumexp,
        empty_tensor_int,
        empty_tensor_int,
        empty_int,
        empty_int,
        empty_tensor_int,
        empty_tensor_int,
        empty_tensor_float,
    )


def _aten_scaled_dot_product_efficient_attention_fillin_empty_outputs(
    op: TranslationContext,
    query: ir.Value,
    compute_log_sumexp: bool,
) -> tuple[ir.Value, ir.Value]:
    """_scaled_dot_product_efficient_attention(Tensor query, Tensor key, Tensor value, Tensor? attn_bias, bool compute_log_sumexp, float dropout_p=0.0, bool is_causal=False, *, float? scale=None) -> (Tensor output, Tensor log_sumexp, Tensor philox_seed, Tensor philox_offset)"""

    query = op.Transpose(query, perm=[0, 2, 1, 3])
    query_shape = op.Shape(query)
    query_first_dims = op.Slice(
        query_shape,
        op.constant([_INT64_MIN], dtype=ir.DataType.INT64),
        [1],
    )
    query_second_dims = op.Slice(query_shape, [1], [2])
    num_heads = op.Slice(query_shape, [-2], [-1])

    if compute_log_sumexp:
        logsumexp_dim = op.Cast(
            op.Mul(
                op.Ceil(
                    op.Div(
                        op.Cast(query_second_dims, to=ir.DataType.FLOAT),
                        32.0,
                    ),
                ),
                32.0,
            ),
            to=ir.DataType.INT64,
        )
        logsum_exp = op.Expand(
            0.0,
            op.Concat(query_first_dims, num_heads, logsumexp_dim, axis=0),
        )
    else:
        logsum_exp = op.Expand(
            0.0,
            op.Concat(query_first_dims, num_heads, [0], axis=0),
        )

    # See Note [Seed and Offset]:
    empty_tensor_int = op.ConstantOfShape(
        op.Constant(value=ir.tensor([], dtype=ir.DataType.INT64)),
    )

    return logsum_exp, empty_tensor_int


@onnx_impl(aten._scaled_dot_product_efficient_attention.default, opset_introduced=18)
def aten__scaled_dot_product_efficient_attention(
    op: TranslationContext,
    query: ir.Value,
    key: ir.Value,
    value: ir.Value,
    attn_bias: ir.Value | None,
    compute_log_sumexp: bool,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
) -> tuple[ir.Value, ir.Value, ir.Value, ir.Value]:
    """_scaled_dot_product_efficient_attention(Tensor query, Tensor key, Tensor value, Tensor? attn_bias, bool compute_log_sumexp, float dropout_p=0.0, bool is_causal=False, *, float? scale=None) -> (Tensor output, Tensor log_sumexp, Tensor philox_seed, Tensor philox_offset)"""

    result = aten_scaled_dot_product_attention(
        op,
        query,
        key,
        value,
        attn_bias,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
    )

    # The followings are not consumed by the graph.
    (
        logsumexp,
        empty_tensor_int,
    ) = _aten_scaled_dot_product_efficient_attention_fillin_empty_outputs(
        op, query, compute_log_sumexp
    )

    return (
        result,
        logsumexp,
        empty_tensor_int,
        empty_tensor_int,
    )
