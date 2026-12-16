# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""PyTorch-owned core ONNX IR translations."""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence

import numpy as np
import onnx_ir as ir
import torch

from torch_onnx._ir_builder import TranslationContext
from torch_onnx._torchlib._torchlib_registry import onnx_impl
from torch_onnx._torchlib.ops import _promotion, _special_math
from torch_onnx._torchlib.ops import common as common_ops

aten = torch.ops.aten
prims = torch.ops.prims


def _floating_unary(op: TranslationContext, name: str, self: ir.Value) -> ir.Value:
    """Widen BF16 losslessly when the requested operator schema excludes it."""
    dtype = common_ops.require_dtype(op, self)
    if dtype == ir.DataType.BFLOAT16:
        schema = op.builder._get_schema(name, "", op.builder.opset)
        if self.type not in schema.inputs[0].type_constraint.allowed_types:
            result = getattr(op, name)(op.Cast(self, to=ir.DataType.FLOAT))
            return op.Cast(result, to=dtype)
    return getattr(op, name)(self)


@onnx_impl((aten.abs.default, operator.abs))
def aten_abs(op: TranslationContext, self: ir.Value) -> ir.Value:
    """abs(Tensor self) -> Tensor"""

    return op.Abs(self)


@onnx_impl(aten.abs.default, complex=True)
def aten_abs_complex(op: TranslationContext, self: ir.Value) -> ir.Value:
    """abs(Tensor self) -> Tensor"""

    return op.ReduceL2(self, [-1], keepdims=False)


@onnx_impl(aten._local_scalar_dense.default)
def aten__local_scalar_dense(op: TranslationContext, self: ir.Value) -> ir.Value:
    """_local_scalar_dense(Tensor self) -> Scalar"""

    # Return the first element in tensor as a scalar.
    if common_ops.require_dtype(op, self).is_floating_point():
        dtype = ir.DataType.FLOAT
    elif self.dtype == ir.DataType.BOOL:
        dtype = ir.DataType.BOOL
    else:
        dtype = ir.DataType.INT64
    return op.Cast(
        op.Gather(op.Reshape(self, [-1]), 0),
        to=dtype,
    )


@onnx_impl(aten.acos.default)
def aten_acos(op: TranslationContext, self: ir.Value) -> ir.Value:
    """acos(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    return _floating_unary(op, "Acos", self)


@onnx_impl(aten.acosh.default)
def aten_acosh(op: TranslationContext, self: ir.Value) -> ir.Value:
    """acosh(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    return op.Acosh(self)


@onnx_impl(aten.add.Tensor)
def aten_add(
    op: TranslationContext, self: ir.Value, other: ir.Value, alpha: float = 1.0
) -> ir.Value:
    """add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor"""
    self, other = _promotion.promote(op, self, other)

    if self.dtype == ir.DataType.BOOL:
        # alpha can also be bool
        if alpha == 0:
            return op.Identity(self)
        return op.Or(self, other)

    if alpha != 1.0:
        other = op.Mul(other, op.cast_like(alpha, other))
    return op.Add(self, other)


@onnx_impl(aten.add.Scalar)
def aten_add_scalar(
    op: TranslationContext, self: ir.Value, other: float, alpha: float = 1.0
) -> ir.Value:
    """add.Scalar(Tensor self, Scalar other, Scalar alpha=1) -> Tensor"""
    self, other_tensor = _promotion.promote(op, self, other)

    return aten_add(op, self, other_tensor, alpha=alpha)


@onnx_impl(operator.add)
def operator_add(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    return op.Add(self, other)


@onnx_impl((aten.add.Tensor, aten.add.Scalar), complex=True)
def aten_add_complex(
    op: TranslationContext,
    self: ir.Value,
    other: ir.Value | complex | float | int | bool,
    alpha: float = 1.0,
) -> ir.Value:
    """add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor"""
    self, other = _promotion.promote(op, self, other, packed_complex=True)
    other = common_ops.complex_scalar(op, other, dtype=self.dtype)
    return aten_add(op, self, other, alpha=alpha)


@onnx_impl(aten.addcdiv.default)
def aten_addcdiv(
    op: TranslationContext,
    self: ir.Value,
    tensor1: ir.Value,
    tensor2: ir.Value,
    value: float = 1.0,
) -> ir.Value:
    """addcdiv(Tensor self, Tensor tensor1, Tensor tensor2, *, Scalar value=1) -> Tensor

    Performs the element-wise division of tensor1 by tensor2, multiplies the result
    by the scalar value and adds it to self.
    """
    self, tensor1, tensor2 = _promotion.promote(
        op, self, tensor1, tensor2, kind="INT_TO_FLOAT"
    )

    return op.Add(
        self,
        op.Mul(op.Div(tensor1, tensor2), value),
    )


@onnx_impl(aten.addcmul.default)
def aten_addcmul(
    op: TranslationContext,
    self: ir.Value,
    tensor1: ir.Value,
    tensor2: ir.Value,
    value: float = 1.0,
) -> ir.Value:
    """addcmul(Tensor self, Tensor tensor1, Tensor tensor2, *, Scalar value=1) -> Tensor

    Performs the element-wise multiplication of tensor1 by tensor2, multiplies the
    result by the scalar value and adds it to self.
    """
    self, tensor1, tensor2 = _promotion.promote(op, self, tensor1, tensor2)

    # Follow the order in https://github.com/pytorch/pytorch/blob/29e3fddb082b5a14262a7246bc62381a55199d45/aten/src/ATen/native/cpu/PointwiseOpsKernel.cpp#L47
    # TODO(#811): Understand fp16 accuracy issue
    return op.Add(
        self,
        op.Mul(op.Mul(value, tensor1), tensor2),
    )


@onnx_impl(aten.alias.default)
def aten_alias(op: TranslationContext, self: ir.Value) -> ir.Value:
    """alias(Tensor(a) self) -> Tensor(a)"""

    return op.Identity(self)


@onnx_impl(aten.angle.default)
def aten_angle(op: TranslationContext, self: ir.Value) -> ir.Value:
    """angle(Tensor self) -> Tensor"""

    zero = common_ops.constant(op, 0.0, dtype=common_ops.require_dtype(op, self))
    pi = common_ops.constant(op, math.pi, dtype=common_ops.require_dtype(op, self))

    result = op.Where(op.Less(self, zero), pi, zero)
    return result


@onnx_impl(aten.angle.default, complex=True)
def aten_angle_complex(op: TranslationContext, self: ir.Value) -> ir.Value:
    """angle(Tensor self) -> Tensor"""

    self_real = op.Squeeze(op.Slice(self, [0], [1], [-1]), [-1])
    self_imag = op.Squeeze(op.Slice(self, [1], [2], [-1]), [-1])

    result = _atan2(op, self_imag, self_real, dtype=common_ops.require_dtype(op, self))
    return result


@onnx_impl(aten.asin.default)
def aten_asin(op: TranslationContext, self: ir.Value) -> ir.Value:
    """asin(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    return _floating_unary(op, "Asin", self)


@onnx_impl(aten.asinh.default)
def aten_asinh(op: TranslationContext, self: ir.Value) -> ir.Value:
    """asinh(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    return op.Asinh(self)


@onnx_impl(aten.atan.default)
def aten_atan(op: TranslationContext, self: ir.Value) -> ir.Value:
    """atan(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    return _floating_unary(op, "Atan", self)


@onnx_impl(aten.atan2.default)
def aten_atan2(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    """atan2(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other, kind="INT_TO_FLOAT")
    return _atan2(op, self, other, dtype=common_ops.require_dtype(op, self))


def _atan2(
    op: TranslationContext, y: ir.Value, x: ir.Value, dtype: ir.DataType
) -> ir.Value:
    (y, x), result_dtype = _special_math.prepare(op, y, x)
    absolute_y, absolute_x = op.Abs(y), op.Abs(x)
    largest, smallest = op.Max(absolute_y, absolute_x), op.Min(absolute_y, absolute_x)
    ratio = op.Div(smallest, largest)
    ratio = op.Where(op.Equal(largest, 0), op.cast_like(0, y), ratio)
    ratio = op.Where(
        op.And(op.IsInf(absolute_y), op.IsInf(absolute_x)),
        op.cast_like(1, y),
        ratio,
    )
    angle = op.Atan(ratio)
    angle = op.Where(
        op.Greater(absolute_y, absolute_x),
        op.Sub(op.cast_like(math.pi / 2, y), angle),
        angle,
    )
    # Reciprocal distinguishes -0 without requiring a newer-opset bit cast.
    negative_x = op.Less(op.Reciprocal(x), 0)
    negative_y = op.Less(op.Reciprocal(y), 0)
    negative_x = op.Or(op.Less(x, 0), negative_x)
    negative_y = op.Or(op.Less(y, 0), negative_y)
    angle = op.Where(negative_x, op.Sub(op.cast_like(math.pi, y), angle), angle)
    angle = op.Where(negative_y, op.Neg(angle), angle)
    angle = op.Where(op.Or(op.IsNaN(x), op.IsNaN(y)), op.Add(x, y), angle)
    return _special_math.finish(op, angle, result_dtype)


@onnx_impl(aten.atanh.default)
def aten_atanh(op: TranslationContext, self: ir.Value) -> ir.Value:
    """atanh(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    return op.Atanh(self)


@onnx_impl((aten.bitwise_and.Tensor, operator.and_))
def aten_bitwise_and(
    op: TranslationContext, self: ir.Value, other: ir.Value
) -> ir.Value:
    """bitwise_and.Tensor(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other)

    if not (self.dtype == other.dtype or self.dtype is None or other.dtype is None):
        raise ValueError(
            f"aten_bitwise_and requires matching tensor dtypes, got {self.dtype} and {other.dtype}. Cast operands to the same dtype before translation."
        )
    dtype = self.dtype if self.dtype is not None else other.dtype
    if dtype is None:
        raise ValueError(
            "aten_bitwise_and requires a known tensor dtype. Set ir.Value.type before translation."
        )

    if dtype.is_integer():
        return op.BitwiseAnd(self, other)
    if dtype == ir.DataType.BOOL:
        return op.And(self, other)
    raise NotImplementedError(
        f"aten_bitwise_and does not support dtype {self.dtype}. Use integer or boolean tensors."
    )


@onnx_impl(aten.bitwise_and.Scalar)
def aten_bitwise_and_scalar(
    op: TranslationContext, self: ir.Value, other: int
) -> ir.Value:
    """bitwise_and.Scalar(Tensor self, Scalar other) -> Tensor"""
    self, other_tensor = _promotion.promote(op, self, other)

    return aten_bitwise_and(op, self, other_tensor)


@onnx_impl(aten.bitwise_and.Scalar_Tensor)
def aten_bitwise_and_scalar_tensor(
    op: TranslationContext, self: float, other: ir.Value
) -> ir.Value:
    """bitwise_and.Scalar_Tensor(Scalar self, Tensor other) -> Tensor"""
    self_tensor, other = _promotion.promote(op, self, other)

    return aten_bitwise_and(op, self_tensor, other)


@onnx_impl((aten.bitwise_left_shift.Tensor, aten.__lshift__.Tensor, operator.lshift))
def aten_bitwise_left_shift(
    op: TranslationContext, self: ir.Value, other: ir.Value
) -> ir.Value:
    """bitwise_left_shift.Tensor(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other)
    if not (self.dtype == other.dtype or self.dtype is None or other.dtype is None):
        raise ValueError(
            f"aten_bitwise_left_shift requires matching tensor dtypes, got {self.dtype} and {other.dtype}. Cast operands to the same dtype before translation."
        )
    dtype = self.dtype if self.dtype is not None else other.dtype
    if dtype is None:
        raise ValueError(
            "aten_bitwise_left_shift requires a known tensor dtype. Set ir.Value.type before translation."
        )

    if not dtype.is_signed():
        return op.BitShift(self, other, direction="LEFT")

    # assert other >= 0
    if dtype.bitwidth == 8:
        unsigned_dtype = ir.DataType.UINT8
        signed_dtype = ir.DataType.INT8
    elif dtype.bitwidth == 16:
        unsigned_dtype = ir.DataType.UINT16
        signed_dtype = ir.DataType.INT16
    elif dtype.bitwidth == 32:
        unsigned_dtype = ir.DataType.UINT32
        signed_dtype = ir.DataType.INT32
    elif dtype.bitwidth == 64:
        unsigned_dtype = ir.DataType.UINT64
        signed_dtype = ir.DataType.INT64
    else:
        raise NotImplementedError(
            f"aten_bitwise_left_shift does not support dtype {dtype}. Use 8-, 16-, 32-, or 64-bit integer tensors."
        )

    self = op.Cast(self, to=unsigned_dtype)
    other = op.Cast(other, to=unsigned_dtype)

    result = op.BitShift(self, other, direction="LEFT")

    return op.Cast(result, to=signed_dtype)


@onnx_impl((aten.bitwise_left_shift.Tensor_Scalar, aten.__lshift__.Scalar))
def aten_bitwise_left_shift_tensor_scalar(
    op: TranslationContext, self: ir.Value, other: int
) -> ir.Value:
    """bitwise_left_shift.Tensor_Scalar(Tensor self, Scalar other) -> Tensor"""
    self, other_tensor = _promotion.promote(op, self, other)
    return aten_bitwise_left_shift(op, self, other_tensor)


@onnx_impl(aten.bitwise_left_shift.Scalar_Tensor)
def aten_bitwise_left_shift_scalar_tensor(
    op: TranslationContext, self: int, other: ir.Value
) -> ir.Value:
    """bitwise_left_shift.Scalar_Tensor(Scalar self, Tensor other) -> Tensor"""
    self_tensor, other = _promotion.promote(op, self, other)
    return aten_bitwise_left_shift(op, self_tensor, other)


@onnx_impl(aten.bitwise_not.default)
def aten_bitwise_not(op: TranslationContext, self: ir.Value) -> ir.Value:
    """bitwise_not(Tensor self) -> Tensor"""

    if self.dtype == ir.DataType.BOOL:
        return op.Not(self)
    if common_ops.require_dtype(op, self).is_integer():
        return op.BitwiseNot(self)
    raise NotImplementedError(
        f"aten_bitwise_not does not support dtype {self.dtype}. Use integer or boolean tensors."
    )


@onnx_impl((aten.bitwise_or.Tensor, operator.or_))
def aten_bitwise_or(
    op: TranslationContext, self: ir.Value, other: ir.Value
) -> ir.Value:
    """bitwise_or.Tensor(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other)

    if not (self.dtype == other.dtype or self.dtype is None or other.dtype is None):
        raise ValueError(
            f"aten_bitwise_or requires matching tensor dtypes, got {self.dtype} and {other.dtype}. Cast operands to the same dtype before translation."
        )
    dtype = self.dtype if self.dtype is not None else other.dtype
    if dtype is None:
        raise ValueError(
            "aten_bitwise_or requires a known tensor dtype. Set ir.Value.type before translation."
        )

    if dtype.is_integer():
        return op.BitwiseOr(self, other)
    if dtype == ir.DataType.BOOL:
        return op.Or(self, other)
    raise NotImplementedError(
        f"aten_bitwise_or does not support dtype {self.dtype}. Use integer or boolean tensors."
    )


@onnx_impl(aten.bitwise_or.Scalar)
def aten_bitwise_or_scalar(
    op: TranslationContext, self: ir.Value, other: int
) -> ir.Value:
    """bitwise_or.Scalar(Tensor self, Scalar other) -> Tensor"""
    self, other_tensor = _promotion.promote(op, self, other)
    return aten_bitwise_or(op, self, other_tensor)


@onnx_impl(aten.bitwise_or.Scalar_Tensor)
def aten_bitwise_or_scalar_tensor(
    op: TranslationContext, self: int, other: ir.Value
) -> ir.Value:
    """bitwise_or.Scalar_Tensor(Scalar self, Tensor other) -> Tensor"""
    self_tensor, other = _promotion.promote(op, self, other)
    return aten_bitwise_or(op, self_tensor, other)


@onnx_impl((aten.bitwise_right_shift.Tensor, aten.__rshift__.Tensor, operator.rshift))
def aten_bitwise_right_shift(
    op: TranslationContext, self: ir.Value, other: ir.Value
) -> ir.Value:
    """bitwise_right_shift.Tensor(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other)
    if not (self.dtype == other.dtype or self.dtype is None or other.dtype is None):
        raise ValueError(
            f"aten_bitwise_right_shift requires matching tensor dtypes, got {self.dtype} and {other.dtype}. Cast operands to the same dtype before translation."
        )
    dtype = self.dtype if self.dtype is not None else other.dtype
    if dtype is None:
        raise ValueError(
            "aten_bitwise_right_shift requires a known tensor dtype. Set ir.Value.type before translation."
        )

    if not dtype.is_signed():
        return op.BitShift(self, other, direction="RIGHT")

    if dtype.bitwidth == 8:
        unsigned_dtype = ir.DataType.UINT8
        signed_dtype = ir.DataType.INT8
        mask = op.constant(0xFF, dtype=unsigned_dtype)
    elif dtype.bitwidth == 16:
        unsigned_dtype = ir.DataType.UINT16
        signed_dtype = ir.DataType.INT16
        mask = op.constant(0xFFFF, dtype=unsigned_dtype)
    elif dtype.bitwidth == 32:
        unsigned_dtype = ir.DataType.UINT32
        signed_dtype = ir.DataType.INT32
        mask = op.constant(0xFFFFFFFF, dtype=unsigned_dtype)
    elif dtype.bitwidth == 64:
        unsigned_dtype = ir.DataType.UINT64
        signed_dtype = ir.DataType.INT64
        mask = op.constant(
            0xFFFFFFFFFFFFFFFF, dtype=unsigned_dtype
        )  # 0xFFFFFFFFFFFFFFFF
    else:
        raise NotImplementedError(
            f"aten_bitwise_right_shift does not support dtype {dtype}. Use 8-, 16-, 32-, or 64-bit integer tensors."
        )

    negative = op.Less(self, 0)
    self = op.Cast(self, to=unsigned_dtype)
    other = op.Cast(other, to=unsigned_dtype)

    # Simulate arithmetic shift using logical shift
    # Clear the lower bits of an all one mask to create the mask to simulate the sign bit shifting
    mask = op.BitShift(mask, other, direction="RIGHT")
    mask = op.BitwiseNot(mask)
    # Do logical shift
    shifted = op.BitShift(self, other, direction="RIGHT")
    # Compute the arithmetic shifted value assuming the sign bit was set
    negative_shifted = op.BitwiseOr(shifted, mask)
    # Choose the shifted value based on the sign bit
    negative_result = op.Cast(negative_shifted, to=signed_dtype)
    positive_result = op.Cast(shifted, to=signed_dtype)
    return op.Where(negative, negative_result, positive_result)


@onnx_impl((aten.bitwise_right_shift.Tensor_Scalar, aten.__rshift__.Scalar))
def aten_bitwise_right_shift_tensor_scalar(
    op: TranslationContext, self: ir.Value, other: int
) -> ir.Value:
    """bitwise_right_shift.Tensor_Scalar(Tensor self, Scalar other) -> Tensor"""
    self, other_tensor = _promotion.promote(op, self, other)
    return aten_bitwise_right_shift(op, self, other_tensor)


@onnx_impl(aten.bitwise_right_shift.Scalar_Tensor)
def aten_bitwise_right_shift_scalar_tensor(
    op: TranslationContext, self: int, other: ir.Value
) -> ir.Value:
    """bitwise_right_shift.Scalar_Tensor(Scalar self, Tensor other) -> Tensor"""
    self_tensor, other = _promotion.promote(op, self, other)
    return aten_bitwise_right_shift(op, self_tensor, other)


@onnx_impl(aten.bitwise_xor.Tensor)
def aten_bitwise_xor(
    op: TranslationContext, self: ir.Value, other: ir.Value
) -> ir.Value:
    """bitwise_xor.Tensor(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other)

    if not (self.dtype == other.dtype or self.dtype is None or other.dtype is None):
        raise ValueError(
            f"aten_bitwise_xor requires matching tensor dtypes, got {self.dtype} and {other.dtype}. Cast operands to the same dtype before translation."
        )
    dtype = self.dtype if self.dtype is not None else other.dtype
    if dtype is None:
        raise ValueError(
            "aten_bitwise_xor requires a known tensor dtype. Set ir.Value.type before translation."
        )

    if dtype.is_integer():
        return op.BitwiseXor(self, other)
    if dtype == ir.DataType.BOOL:
        return op.Xor(self, other)
    raise NotImplementedError(
        f"aten_bitwise_xor does not support dtype {self.dtype}. Use integer or boolean tensors."
    )


@onnx_impl(aten.bitwise_xor.Scalar)
def aten_bitwise_xor_scalar(
    op: TranslationContext, self: ir.Value, other: int
) -> ir.Value:
    """bitwise_xor.Scalar(Tensor self, Scalar other) -> Tensor"""
    self, other_tensor = _promotion.promote(op, self, other)
    return aten_bitwise_xor(op, self, other_tensor)


@onnx_impl(aten.bitwise_xor.Scalar_Tensor)
def aten_bitwise_xor_scalar_tensor(
    op: TranslationContext, self: int, other: ir.Value
) -> ir.Value:
    """bitwise_xor.Scalar_Tensor(Scalar self, Tensor other) -> Tensor"""
    self_tensor, other = _promotion.promote(op, self, other)
    return aten_bitwise_xor(op, self_tensor, other)


@onnx_impl(aten.ceil.default)
def aten_ceil(op: TranslationContext, self: ir.Value) -> ir.Value:
    """ceil(Tensor self) -> Tensor"""

    if common_ops.require_dtype(op, self).is_integer():
        return op.Identity(self)
    return op.Ceil(self)


@onnx_impl(math.ceil)
def python_math_ceil(op: TranslationContext, self: ir.Value) -> ir.Value:
    """ceil(Tensor self) -> Tensor"""
    ceil = aten_ceil(op, self)
    return op.Cast(ceil, to=ir.DataType.INT64)


@onnx_impl(aten.clamp.default)
def aten_clamp(
    op: TranslationContext,
    self: ir.Value,
    min: float | None = None,
    max: float | None = None,
) -> ir.Value:
    """clamp(Tensor self, Scalar? min=None, Scalar? max=None) -> Tensor"""
    promoted_dtype = _promotion.dtypes(op, self, min, max)[1]
    self = _promotion.cast(op, self, promoted_dtype)
    min_tensor = _promotion.cast(op, min, promoted_dtype) if min is not None else None
    max_tensor = _promotion.cast(op, max, promoted_dtype) if max is not None else None

    if min is None and max is None:
        return op.Identity(self)

    if min_tensor is not None:
        min_tensor = op.cast_like(min_tensor, self)

    if max_tensor is not None:
        max_tensor = op.cast_like(max_tensor, self)

    if min_tensor is None:
        return op.Min(self, max_tensor)
    if max_tensor is None:
        return op.Max(self, min_tensor)
    return op.Clip(self, min_tensor, max_tensor)


@onnx_impl(aten.clamp.Tensor)
def aten_clamp_tensor(
    op: TranslationContext,
    self: ir.Value,
    min: ir.Value | None = None,
    max: ir.Value | None = None,
) -> ir.Value:
    """clamp.Tensor(Tensor self, Tensor? min=None, Tensor? max=None) -> Tensor"""
    promoted_dtype = _promotion.dtypes(op, self, min, max)[1]
    self = _promotion.cast(op, self, promoted_dtype)
    if min is not None:
        min = _promotion.cast(op, min, promoted_dtype)
    if max is not None:
        max = _promotion.cast(op, max, promoted_dtype)

    if min is None and max is None:
        return op.Identity(self)

    clamped = self

    # If min is greater than max torch.clamp(..., min, max)
    # sets all elements in input to the value of max.
    # So this order is important.
    if min is not None:
        min_clamp = op.cast_like(min, self)
        clamped = op.Max(clamped, min_clamp)

    if max is not None:
        max_clamp = op.cast_like(max, self)
        clamped = op.Min(clamped, max_clamp)

    return clamped


@onnx_impl(aten.clamp_max.default)
def aten_clamp_max(op: TranslationContext, self: ir.Value, max_: float) -> ir.Value:
    """clamp_max(Tensor self, Scalar max) -> Tensor"""
    self, max__tensor = _promotion.promote(op, self, max_)

    # This implementation does not intend to handle when self is an empty tensor
    max__tensor = op.cast_like(max__tensor, self)
    return op.Min(self, max__tensor)


@onnx_impl(aten.clamp_max.Tensor)
def aten_clamp_max_tensor(
    op: TranslationContext, self: ir.Value, max_: ir.Value
) -> ir.Value:
    """clamp_max.Tensor(Tensor self, Tensor max) -> Tensor"""
    self, max_ = _promotion.promote(op, self, max_)

    # This implementation does not intend to handle when self is an empty tensor
    max_rank = len(common_ops.require_shape(op, max_))
    if max_rank == 0:
        max_ = op.cast_like(max_, self)
        result = op.Min(self, max_)
    else:
        result = op.Min(self, max_)

    return result


@onnx_impl(aten.clamp_min.default)
def aten_clamp_min(op: TranslationContext, self: ir.Value, min_: float) -> ir.Value:
    """clamp_min(Tensor self, Scalar min) -> Tensor"""
    self, min__tensor = _promotion.promote(op, self, min_)

    # This implementation does not intend to handle when self is an empty tensor
    min__tensor = op.cast_like(min__tensor, self)
    return op.Max(self, min__tensor)


@onnx_impl(aten.clamp_min.Tensor)
def aten_clamp_min_tensor(
    op: TranslationContext, self: ir.Value, min_: ir.Value
) -> ir.Value:
    """clamp_min.Tensor(Tensor self, Tensor min) -> Tensor"""
    self, min_ = _promotion.promote(op, self, min_)

    # This implementation does not intend to handle when self is an empty tensor
    min_rank = len(common_ops.require_shape(op, min_))
    if min_rank == 0:
        min_ = op.cast_like(min_, self)
        result = op.Max(self, min_)
    else:
        result = op.Max(self, min_)

    return result


@onnx_impl(aten.clone.default)
def aten_clone(
    op: TranslationContext,
    self: ir.Value,
    memory_format: str = "",
) -> ir.Value:
    """clone(Tensor self, *, MemoryFormat? memory_format=None) -> Tensor"""

    return op.Identity(self)


@onnx_impl(aten.clone.default, complex=True)
def aten_clone_complex(
    op: TranslationContext,
    self: ir.Value,
    memory_format: str = "",  # pylint: disable=unused-argument
) -> ir.Value:
    """clone(Tensor self, *, MemoryFormat? memory_format=None) -> Tensor"""
    return op.Identity(self)


@onnx_impl((aten.conj.default, aten._conj.default))
def aten_conj(op: TranslationContext, self: ir.Value) -> ir.Value:
    """conj(Tensor(a) self) -> Tensor(a)"""

    return op.Identity(self)


def _complex_conjugate(op: TranslationContext, self: ir.Value) -> ir.Value:
    zero = op.constant([0], dtype=ir.DataType.INT64)
    one = op.constant([1], dtype=ir.DataType.INT64)
    two = op.constant([2], dtype=ir.DataType.INT64)
    neg_1 = op.constant([-1], dtype=ir.DataType.INT64)
    # The last dimension is the real and imaginary parts

    real = op.Slice(self, zero, one, neg_1)
    imag = op.Slice(self, one, two, neg_1)
    conjugated = op.Concat(real, op.Neg(imag), axis=-1)

    return conjugated


@onnx_impl((aten.conj.default, aten._conj.default), complex=True)
def aten_conj_complex(op: TranslationContext, self: ir.Value) -> ir.Value:
    """conj(Tensor(a) self) -> Tensor(a)"""
    return _complex_conjugate(op, self)


@onnx_impl(aten._to_copy.default)
def aten__to_copy(
    op: TranslationContext,
    self: ir.Value,
    dtype: int = -1,
    layout: str = "",
    device: str = "",
    pin_memory: bool = False,
    non_blocking: bool = False,
    memory_format: str = "",
) -> ir.Value:
    """_to_copy(Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, bool non_blocking=False, MemoryFormat? memory_format=None) -> Tensor"""

    if dtype == -1:
        return op.Identity(self)
    else:
        return common_ops.cast_to(op, self, dtype=dtype)


@onnx_impl(aten.cos.default)
def aten_cos(op: TranslationContext, self: ir.Value) -> ir.Value:
    """cos(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    return _floating_unary(op, "Cos", self)


@onnx_impl(aten.cosh.default)
def aten_cosh(op: TranslationContext, self: ir.Value) -> ir.Value:
    """cosh(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    return op.Cosh(self)


@onnx_impl(aten.deg2rad.default)
def aten_deg2rad(op: TranslationContext, self: ir.Value) -> ir.Value:
    """deg2rad(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    return op.Mul(self, op.cast_like(math.pi / 180.0, self))


@onnx_impl(
    (
        aten.div.Tensor,
        aten.div.Scalar,
        aten.divide.Tensor,
        aten.divide.Scalar,
        aten.true_divide.Tensor,
        aten.true_divide.Scalar,
    )
)
def aten_div(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    """div.Tensor(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other, kind="INT_TO_FLOAT")

    # Int inputs will be promoted to float by PyTorch
    return op.Div(self, other)


@onnx_impl(operator.truediv)
def operator_truediv(
    op: TranslationContext, self: ir.Value, other: ir.Value
) -> ir.Value:
    return op.Div(
        op.Cast(self, to=ir.DataType.FLOAT),
        op.Cast(other, to=ir.DataType.FLOAT),
    )


@onnx_impl(
    (
        aten.div.Tensor,
        aten.div.Scalar,
        aten.divide.Tensor,
        aten.divide.Scalar,
        aten.true_divide.Tensor,
        aten.true_divide.Scalar,
    ),
    complex=True,
)
def aten_div_complex(
    op: TranslationContext,
    self: ir.Value,
    other: ir.Value | complex | float | int | bool,
) -> ir.Value:
    """div.Tensor(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(
        op, self, other, kind="INT_TO_FLOAT", packed_complex=True
    )
    other = common_ops.complex_scalar(op, other, dtype=self.dtype)

    # Complex division. PyTorch type promotion ensures both arguments are complex numbers
    self_real = op.Slice(self, [0], [1], [-1])
    self_imag = op.Slice(self, [1], [2], [-1])
    other_real = op.Slice(other, [0], [1], [-1])
    other_imag = op.Slice(other, [1], [2], [-1])

    # Complex division
    # (a + bi) / (c + di) = (ac + bd) / (c^2 + d^2) + (bc - ad) / (c^2 + d^2)i
    # https://mathworld.wolfram.com/ComplexDivision.html
    ac = op.Mul(self_real, other_real)
    bd = op.Mul(self_imag, other_imag)
    bc = op.Mul(self_imag, other_real)
    ad = op.Mul(self_real, other_imag)
    denominator = op.Add(
        op.Mul(other_real, other_real),
        op.Mul(other_imag, other_imag),
    )
    real = op.Div(op.Add(ac, bd), denominator)
    imag = op.Div(op.Sub(bc, ad), denominator)

    return op.Concat(real, imag, axis=-1)


@onnx_impl((aten.div.Tensor_mode, aten.div.Scalar_mode))
def aten_div_mode(
    op: TranslationContext,
    self: ir.Value,
    other: ir.Value,
    rounding_mode: str | None = None,
) -> ir.Value:
    """div.Tensor_mode(Tensor self, Tensor other, *, str? rounding_mode) -> Tensor"""
    if rounding_mode not in {"trunc", "floor", None}:
        raise ValueError(
            f"Invalid rounding_mode={rounding_mode!r}. Use None, 'trunc', or 'floor'."
        )

    if rounding_mode == "floor":
        return aten_floor_divide(op, self, other)

    self, other = _promotion.promote(
        op, self, other, kind="INT_TO_FLOAT" if rounding_mode is None else "DEFAULT"
    )

    if common_ops.require_dtype(op, self).is_integer():
        # ONNX integer Div truncates toward zero without losing int64 bits.
        if rounding_mode == "trunc":
            return op.Div(self, other)
        return op.Div(
            op.Cast(self, to=ir.DataType.FLOAT), op.Cast(other, to=ir.DataType.FLOAT)
        )

    # Float inputs

    if rounding_mode == "trunc":
        # Rounds the results of the division towards zero.
        # Equivalent to C-style integer division
        quotient = op.Div(self, other)
        if self.dtype == ir.DataType.FLOAT16:
            quotient = op.Cast(quotient, to=ir.DataType.FLOAT16)
        return aten_trunc(op, quotient)

    return op.Div(self, other)


@onnx_impl((aten.eq.default, aten.eq.Tensor, aten.eq.Scalar, operator.eq))
def aten_eq(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    """eq.Tensor(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other)

    return op.Equal(self, other)


@onnx_impl(aten.exp.default)
def aten_exp(op: TranslationContext, self: ir.Value) -> ir.Value:
    """exp(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    return op.Exp(self)


@onnx_impl(aten.exp2.default)
def aten_exp2(op: TranslationContext, self: ir.Value) -> ir.Value:
    """exp2(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    two = op.cast_like(2, self)
    return op.Pow(two, self)


@onnx_impl(aten.floor.default)
def aten_floor(op: TranslationContext, self: ir.Value) -> ir.Value:
    """floor(Tensor self) -> Tensor"""

    if common_ops.require_dtype(op, self).is_integer():
        return op.Identity(self)
    return op.Floor(self)


@onnx_impl(math.floor)
def python_math_floor(op: TranslationContext, self: ir.Value) -> ir.Value:
    """floor(Tensor self) -> Tensor"""
    floor = aten_floor(op, self)
    return op.Cast(floor, to=ir.DataType.INT64)


def _floor_divide_float(
    op: TranslationContext, self: ir.Value, other: ir.Value
) -> ir.Value:
    # Match PyTorch's fmod-based floating-point floor division semantics
    # (torch._refs._floor_divide_float) so boundary ratios and special values
    # match ATen.
    dtype = common_ops.require_dtype(op, self)
    zero = op.constant(0.0, dtype=dtype)
    one = op.constant(1.0, dtype=dtype)
    half = op.constant(0.5, dtype=dtype)

    mod = op.Mod(self, other, fmod=1)
    quotient = op.Div(op.Sub(self, mod), other)

    different_sign = op.Xor(op.Less(self, zero), op.Less(other, zero))
    non_zero_mod = op.Not(op.Equal(mod, zero))
    quotient = op.Where(
        op.And(non_zero_mod, different_sign),
        op.Sub(quotient, one),
        quotient,
    )

    floor_div = op.Floor(quotient)
    floor_div = op.Where(
        op.Greater(op.Sub(quotient, floor_div), half),
        op.Add(floor_div, one),
        floor_div,
    )

    basic_div = op.Div(self, other)
    # When quotient == 0 and other != 0, either self == ±0 (so basic_div is ±0)
    # or 0 < self / other < 1; Floor(basic_div) yields ±0 with basic_div's sign.
    zero_signed = op.Floor(basic_div)
    nonzero_or_nan = op.Or(op.Greater(op.Abs(quotient), zero), op.IsNaN(quotient))
    floor_div = op.Where(nonzero_or_nan, floor_div, zero_signed)
    return op.Where(op.Equal(other, zero), basic_div, floor_div)


@onnx_impl(aten.floor_divide.default)
def aten_floor_divide(
    op: TranslationContext, self: ir.Value, other: ir.Value
) -> ir.Value:
    """floor_divide(Tensor self, Tensor other) -> Tensor"""
    computation, result_dtype = _promotion.dtypes(op, self, other)
    if result_dtype.is_floating_point:
        # PyTorch rounds the numerator to the result dtype before opmath
        # computation while preserving opmath precision for scalar divisors.
        lhs = _promotion.cast(op, self, result_dtype)
        if computation != result_dtype:
            lhs = _promotion.cast(op, lhs, computation)
        rhs = _promotion.cast(op, other, computation)
        result = _floor_divide_float(op, lhs, rhs)
        return _promotion.cast(op, result, result_dtype)

    self, other = _promotion.promote(op, self, other)

    if not common_ops.require_dtype(op, self).is_integer():
        raise ValueError(
            f"floor_divide requires real numeric tensors, got {self.dtype}. Cast the input to an integer or floating-point dtype."
        )

    if not common_ops.require_dtype(op, self).is_signed():
        return op.Div(self, other)

    # Convert truncation to flooring
    # Reference: https://github.com/pytorch/pytorch/blob/ffc645c870f0abd368606ba1e2b3b58cacb03046/torch/_refs/__init__.py#L1401C1-L1409C70
    # offset = (torch.signbit(a) != torch.signbit(b)).logical_and(torch.fmod(a, b) != 0)
    # return prims.div(a, b) - _maybe_convert_to_dtype(offset, a.dtype)
    # The sign-mismatch check ``signbit(a) != signbit(b)`` (for nonzero divisors)
    # is expressed as ``(a < 0) == (b > 0)``, which avoids Sign (limited integral
    # support on some EPs) and enables optimizations when ``self`` is provably
    # non-negative.
    offset = op.And(
        op.Equal(
            op.Less(self, 0),
            op.Greater(other, 0),
        ),
        op.Cast(op.Mod(self, other), to=ir.DataType.BOOL),
    )
    offset = op.Cast(offset, to=self.dtype)
    return op.Sub(op.Div(self, other), offset)


@onnx_impl(operator.floordiv)
def operator_floordiv(
    op: TranslationContext, self: ir.Value, other: ir.Value
) -> ir.Value:
    return aten_floor_divide(op, self, other)


@onnx_impl((aten.fmod.Tensor, aten.fmod.Scalar))
def aten_fmod(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    """fmod.Tensor(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other)

    return op.Mod(self, other, fmod=1)


@onnx_impl(aten.frac.default)
def aten_frac(op: TranslationContext, self: ir.Value) -> ir.Value:
    """frac(Tensor self) -> Tensor

    Computes the fractional portion of each element in input.
    """

    # https://pytorch.org/docs/stable/generated/torch.frac.html
    return op.Sub(self, aten_trunc(op, self))


@onnx_impl((aten.ge.Tensor, aten.ge.Scalar, aten.greater_equal.Tensor))
def aten_ge(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    """ge.Tensor(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other)

    if self.dtype == ir.DataType.BOOL:
        # self, other, self >= other
        #    F,    F,    T
        #    F,    T,    F
        #    T,    F,    T
        #    T,    T,    T
        return op.Or(self, op.Not(other))

    return op.GreaterOrEqual(self, other)


@onnx_impl(operator.ge)
def operator_ge(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    # operator.ge for SymInt
    return op.GreaterOrEqual(self, other)


@onnx_impl((aten.gt.Tensor, aten.gt.Scalar, aten.greater.Tensor))
def aten_gt(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    """gt.Tensor(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other)

    if self.dtype == ir.DataType.BOOL:
        # self, other, self > other
        #    F,    F,    F
        #    F,    T,    F
        #    T,    F,    T
        #    T,    T,    F

        return op.And(self, op.Not(other))

    return op.Greater(self, other)


@onnx_impl(operator.gt)
def operator_gt(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    # operator.gt for SymInt
    return op.Greater(self, other)


@onnx_impl(aten.isclose.default)
def aten_isclose(
    op: TranslationContext,
    self: ir.Value,
    other: ir.Value,
    rtol: float = 1e-05,
    atol: float = 1e-08,
    equal_nan: bool = False,
) -> ir.Value:
    """isclose(Tensor self, Tensor other, float rtol=1e-05, float atol=1e-08, bool equal_nan=False) -> Tensor"""

    # torch builds isclose out of three terms in aten/src/ATen/native/TensorCompare.cpp:
    # exact equality, NaN against NaN when equal_nan is set, and the tolerance band
    # restricted to the elements whose error is finite.
    result = op.Equal(self, other)

    # |self - other| <= atol + rtol x |other|
    actual_error = op.Abs(op.Sub(self, other))
    allowed_error = op.Add(
        op.cast_like(atol, other),
        op.Mul(
            op.cast_like(rtol, other),
            op.Abs(other),
        ),
    )

    if common_ops.require_dtype(op, self).is_floating_point():
        # Comparing the two sides of the band by subtraction carries the finiteness
        # restriction on its own, so no IsInf term is needed. An infinity on either side
        # puts a NaN into the subtraction whichever way it arrives: the error and the
        # allowance are both infinite and cancel, or the allowance is already NaN because
        # rtol is zero and zero times infinity is NaN. Every comparison against NaN is
        # false, which leaves the equality term above as the only way an infinity is
        # reported close. On finite values the sign of the difference and the direct
        # comparison agree exactly, so the band is unchanged.
        zero = op.constant(0, dtype=common_ops.require_dtype(op, self))
        within_tolerance = op.LessOrEqual(op.Sub(actual_error, allowed_error), zero)
        if equal_nan:
            result = op.Or(
                result,
                op.And(
                    op.IsNaN(self),
                    op.IsNaN(other),
                ),
            )
    else:
        # Integers are never infinite and never NaN, so they need no finiteness term, and
        # IsNaN does not accept them. The subtraction is left off here because it can
        # overflow a narrow integer type where the direct comparison cannot.
        within_tolerance = op.LessOrEqual(actual_error, allowed_error)

    return op.Or(result, within_tolerance)


@onnx_impl(aten.isfinite.default)
def aten_isfinite(op: TranslationContext, self: ir.Value) -> ir.Value:
    """isfinite(Tensor self) -> Tensor"""

    # IsInf only supports FLOAT and DOUBLE
    not_inf = op.Not(op.IsInf(self))
    # TODO: The test case doesn't cover this condition
    not_nan = op.Not(op.IsNaN(self))
    return op.And(not_inf, not_nan)


@onnx_impl(aten.isinf.default)
def aten_isinf(op: TranslationContext, self: ir.Value) -> ir.Value:
    """isinf(Tensor self) -> Tensor"""

    # Added Cast inside the function so it can support all real dtypes naturally
    self = op.Cast(self, to=ir.DataType.FLOAT)
    return op.IsInf(self)


@onnx_impl(aten.isnan.default)
def aten_isnan(op: TranslationContext, self: ir.Value) -> ir.Value:
    """isnan(Tensor self) -> Tensor"""

    return op.IsNaN(self)


@onnx_impl(aten.isneginf.default)
def aten_isneginf(op: TranslationContext, self: ir.Value) -> ir.Value:
    """isneginf(Tensor self) -> Tensor"""

    # Added Cast inside the function so it can support all real dtypes naturally
    self = op.Cast(self, to=ir.DataType.FLOAT)
    return op.And(op.Less(self, 0), op.IsInf(self))


@onnx_impl(aten.isposinf.default)
def aten_isposinf(op: TranslationContext, self: ir.Value) -> ir.Value:
    """isposinf(Tensor self) -> Tensor"""

    # Added Cast inside the function so it can support all real dtypes naturally
    self = op.Cast(self, to=ir.DataType.FLOAT)
    return op.And(op.Greater(self, 0), op.IsInf(self))


@onnx_impl((aten.le.Tensor, aten.le.Scalar, aten.less_equal.Tensor))
def aten_le(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    """le.Tensor(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other)

    if self.dtype == ir.DataType.BOOL:
        # self, other, self <= other
        #    F,    F,    T
        #    F,    T,    T
        #    T,    F,    F
        #    T,    T,    T

        return op.Or(other, op.Not(self))

    return op.LessOrEqual(self, other)


@onnx_impl(operator.le)
def operator_le(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    # operator.le for SymInt
    return op.LessOrEqual(self, other)


@onnx_impl((aten.lerp.Tensor, aten.lerp.Scalar))
def aten_lerp(
    op: TranslationContext, self: ir.Value, end: ir.Value, weight: ir.Value
) -> ir.Value:
    """lerp.Tensor(Tensor self, Tensor end, Tensor weight) -> Tensor"""
    self, end, weight = _promotion.promote(op, self, end, weight)

    weight = op.cast_like(weight, self)
    diff = op.Sub(end, self)
    return op.Where(
        op.Less(weight, 0.5),
        op.Add(self, op.Mul(weight, diff)),
        op.Sub(
            end,
            op.Mul(diff, op.Sub(1.0, weight)),
        ),
    )


@onnx_impl(aten.log.default)
def aten_log(op: TranslationContext, self: ir.Value) -> ir.Value:
    """log(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    return op.Log(self)


@onnx_impl(aten.log10.default)
def aten_log10(op: TranslationContext, self: ir.Value) -> ir.Value:
    """log10(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    return op.Div(
        op.Log(self),
        op.constant(math.log(10.0), dtype=common_ops.require_dtype(op, self)),
    )


@onnx_impl(aten.log1p.default)
def aten_log1p(op: TranslationContext, self: ir.Value) -> ir.Value:
    """log1p(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    return _special_math.log1p(op, self)


@onnx_impl(aten.log2.default)
def aten_log2(op: TranslationContext, self: ir.Value) -> ir.Value:
    """log2(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    return op.Div(
        op.Log(self),
        op.constant(math.log(2.0), dtype=common_ops.require_dtype(op, self)),
    )


@onnx_impl(aten.logaddexp.default)
def aten_logaddexp(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    """logaddexp(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other)

    return op.Log(
        op.Add(op.Exp(self), op.Exp(other)),
    )


@onnx_impl(aten.logaddexp2.default)
def aten_logaddexp2(
    op: TranslationContext, self: ir.Value, other: ir.Value
) -> ir.Value:
    """logaddexp2(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other)
    two = op.cast_like(2.0, self)
    summation = op.Add(op.Pow(two, self), op.Pow(two, other))

    return op.Div(op.Log(summation), op.Log(two))


@onnx_impl(aten.logical_and.default)
def aten_logical_and(
    op: TranslationContext, self: ir.Value, other: ir.Value
) -> ir.Value:
    """logical_and(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other)

    if self.dtype != other.dtype:
        raise ValueError(
            f"aten_logical_and requires matching tensor dtypes, got {self.dtype} and {other.dtype}. Cast operands to the same dtype before translation."
        )

    if self.dtype == ir.DataType.BOOL:
        return op.And(self, other)
    return op.And(
        op.Cast(self, to=ir.DataType.BOOL),
        op.Cast(other, to=ir.DataType.BOOL),
    )


@onnx_impl(aten.logical_not.default)
def aten_logical_not(op: TranslationContext, self: ir.Value) -> ir.Value:
    """logical_not(Tensor self) -> Tensor"""

    if self.dtype == ir.DataType.BOOL:
        return op.Not(self)
    return op.Not(op.Cast(self, to=ir.DataType.BOOL))


@onnx_impl(aten.logical_or.default)
def aten_logical_or(
    op: TranslationContext, self: ir.Value, other: ir.Value
) -> ir.Value:
    """logical_or(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other)

    if self.dtype != other.dtype:
        raise ValueError(
            f"aten_logical_or requires matching tensor dtypes, got {self.dtype} and {other.dtype}. Cast operands to the same dtype before translation."
        )

    if self.dtype == ir.DataType.BOOL:
        return op.Or(self, other)
    return op.Or(
        op.Cast(self, to=ir.DataType.BOOL),
        op.Cast(other, to=ir.DataType.BOOL),
    )


@onnx_impl(aten.logical_xor.default)
def aten_logical_xor(
    op: TranslationContext, self: ir.Value, other: ir.Value
) -> ir.Value:
    """logical_xor(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other)

    if self.dtype != other.dtype:
        raise ValueError(
            f"aten_logical_xor requires matching tensor dtypes, got {self.dtype} and {other.dtype}. Cast operands to the same dtype before translation."
        )

    if self.dtype == ir.DataType.BOOL:
        return op.Xor(self, other)
    return op.Xor(
        op.Cast(self, to=ir.DataType.BOOL),
        op.Cast(other, to=ir.DataType.BOOL),
    )


@onnx_impl(aten.logit.default)
def aten_logit(
    op: TranslationContext, self: ir.Value, eps: float | None = None
) -> ir.Value:
    """logit(Tensor self, float? eps=None) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")
    one = op.constant(1, dtype=common_ops.require_dtype(op, self))

    if eps is None:
        return op.Log(op.Div(self, op.Sub(one, self)))

    one_minus_eps = op.constant(1 - eps, dtype=common_ops.require_dtype(op, self))
    eps_tensor = op.constant(eps, dtype=common_ops.require_dtype(op, self))

    # Logit's lower-bound branch takes precedence even when eps > 0.5.
    upper_clamped = op.Where(
        op.Greater(self, one_minus_eps),
        one_minus_eps,
        self,
    )
    z = op.Where(op.Less(self, eps_tensor), eps_tensor, upper_clamped)

    return op.Log(op.Div(z, op.Sub(one, z)))


@onnx_impl((aten.lt.Tensor, aten.lt.Scalar, aten.less.Tensor))
def aten_lt(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    """lt.Tensor(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other)

    if self.dtype == ir.DataType.BOOL:
        # self, other, self < other
        #    F,    F,    F
        #    F,    T,    T
        #    T,    F,    F
        #    T,    T,    F
        return op.And(other, op.Not(self))

    return op.Less(self, other)


@onnx_impl(operator.lt)
def operator_lt(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    # operator.lt for SymInt
    return op.Less(self, other)


@onnx_impl(aten.maximum.default)
def aten_maximum(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    """maximum(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other)

    if self.dtype == ir.DataType.BOOL:
        return op.Or(self, other)

    return op.Max(self, other)


@onnx_impl(aten.minimum.default)
def aten_minimum(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    """minimum(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other)

    if self.dtype == ir.DataType.BOOL:
        return op.And(self, other)

    return op.Min(self, other)


@onnx_impl((aten.mul.default, aten.mul.Tensor, aten.multiply.Tensor))
def aten_mul(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    """mul.Tensor(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other)

    if self.dtype == ir.DataType.BOOL:
        return op.And(self, other)

    return op.Mul(self, other)


@onnx_impl(operator.mul)
def operator_mul(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    return op.Mul(self, other)


@onnx_impl((aten.mul.default, aten.mul.Tensor, aten.multiply.Tensor), complex=True)
def aten_mul_complex(
    op: TranslationContext,
    self: ir.Value,
    other: ir.Value | complex | float | int | bool,
) -> ir.Value:
    """mul.Tensor(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other, packed_complex=True)
    other = common_ops.complex_scalar(op, other, dtype=self.dtype)

    # TODO(justinchuby): Maybe use Split to simplify the logic
    self_real = op.Slice(self, [0], [1], [-1])
    self_imag = op.Slice(self, [1], [2], [-1])
    other_real = op.Slice(other, [0], [1], [-1])
    other_imag = op.Slice(other, [1], [2], [-1])

    # Complex multiplication
    # (a + bi) * (c + di) = (ac - bd) + (ad + bc)i

    ac = op.Mul(self_real, other_real)
    bd = op.Mul(self_imag, other_imag)
    ad = op.Mul(self_real, other_imag)
    bc = op.Mul(self_imag, other_real)

    real = op.Sub(ac, bd)
    imag = op.Add(ad, bc)

    return op.Concat(real, imag, axis=-1)


@onnx_impl((aten.mul.Scalar, aten.multiply.Scalar))
def aten_mul_scalar(op: TranslationContext, self: ir.Value, other: float) -> ir.Value:
    """mul.Scalar(Tensor self, Scalar other) -> Tensor"""
    self, other_tensor = _promotion.promote(op, self, other)

    return aten_mul(op, self, other_tensor)


@onnx_impl((aten.ne.default, aten.ne.Scalar, aten.ne.Tensor, operator.ne))
def aten_ne(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    """ne.Tensor(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other)

    return op.Not(op.Equal(self, other))


@onnx_impl((aten.neg.default, operator.neg))
def aten_neg(op: TranslationContext, self: ir.Value) -> ir.Value:
    """neg(Tensor self) -> Tensor"""

    if common_ops.require_dtype(op, self) == ir.DataType.UINT8:
        return op.Cast(
            op.Neg(op.Cast(self, to=ir.DataType.INT32)), to=ir.DataType.UINT8
        )
    return op.Neg(self)


@onnx_impl((aten.neg.default, operator.neg), complex=True)
def aten_neg_complex(op: TranslationContext, self: ir.Value) -> ir.Value:
    """neg(Tensor self) -> Tensor"""

    return op.Neg(self)


@onnx_impl((aten.pow.Tensor_Tensor, operator.pow))
def aten_pow(op: TranslationContext, self: ir.Value, exponent: ir.Value) -> ir.Value:
    """pow(Tensor self, Tensor exponent) -> Tensor"""
    self, exponent = _promotion.promote(op, self, exponent, kind="BOOL_TO_LONG")
    return _pow_with_integer_cast(op, self, exponent)


def _pow_with_integer_cast(
    op: TranslationContext, base: ir.Value, exponent: ir.Value
) -> ir.Value:
    dtype = common_ops.require_dtype(op, base)
    if dtype.is_integer() and dtype not in (ir.DataType.INT32, ir.DataType.INT64):
        return op.Cast(
            op.Pow(
                op.Cast(base, to=ir.DataType.INT64),
                op.Cast(exponent, to=ir.DataType.INT64),
            ),
            to=dtype,
        )
    return op.Pow(base, exponent)


@onnx_impl(aten.pow.Tensor_Scalar)
def aten_pow_tensor_scalar(
    op: TranslationContext, self: ir.Value, exponent: float
) -> ir.Value:
    """pow(Tensor self, Scalar exponent) -> Tensor"""
    if (
        isinstance(exponent, int)
        and exponent < 0
        and common_ops.require_dtype(op, self).is_integer()
    ):
        raise ValueError(
            "Integers to negative integer powers are not allowed. "
            "Cast the base to a floating-point dtype or use a nonnegative exponent."
        )
    self, exponent_tensor = _promotion.promote(op, self, exponent, kind="BOOL_TO_LONG")
    return _pow_with_integer_cast(op, self, exponent_tensor)


@onnx_impl(aten.pow.Scalar)
def aten_pow_scalar(
    op: TranslationContext, self: float, exponent: ir.Value
) -> ir.Value:
    """pow.Scalar(Scalar self, Tensor exponent) -> Tensor"""
    self_tensor, exponent = _promotion.promote(op, self, exponent, kind="BOOL_TO_LONG")
    return _pow_with_integer_cast(op, self_tensor, exponent)


@onnx_impl(aten.rad2deg.default)
def aten_rad2deg(op: TranslationContext, self: ir.Value) -> ir.Value:
    """rad2deg(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    return op.Mul(self, op.cast_like(180.0 / math.pi, self))


@onnx_impl(aten.reciprocal.default)
def aten_reciprocal(op: TranslationContext, self: ir.Value) -> ir.Value:
    """reciprocal(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    return op.Reciprocal(self)


@onnx_impl(aten.reciprocal.default, complex=True)
def aten_reciprocal_complex(op: TranslationContext, self: ir.Value) -> ir.Value:
    """reciprocal(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT", packed_complex=True)

    self_real = op.Slice(self, [0], [1], [-1])
    self_imag = op.Slice(self, [1], [2], [-1])

    # Complex reciprocal
    # 1 / (c + di) = c / (c^2 + d^2) - d / (c^2 + d^2) i
    denominator = op.Add(
        op.Mul(self_real, self_real),
        op.Mul(self_imag, self_imag),
    )
    real = op.Div(self_real, denominator)
    imag = op.Div(op.Neg(self_imag), denominator)

    return op.Concat(real, imag, axis=-1)


def _aten_remainder(
    op: TranslationContext, self: ir.Value, other: ir.Value, integer: bool
) -> ir.Value:
    if integer:
        return op.Mod(self, other)

    # Match PyTorch's fmod-based floating-point remainder semantics:
    # mod = fmod(a, b); if mod != 0 and ((b < 0) != (mod < 0)): mod += b
    dtype = common_ops.require_dtype(op, self)
    zero = op.constant(0.0, dtype=dtype)
    mod = op.Mod(self, other, fmod=1)
    different_sign = op.Xor(op.Less(other, zero), op.Less(mod, zero))
    needs_adjust = op.And(op.Not(op.Equal(mod, zero)), different_sign)
    return op.Where(needs_adjust, op.Add(mod, other), mod)


@onnx_impl((aten.remainder.Tensor, prims.remainder.default))
def aten_remainder(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    """remainder.Tensor(Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other)
    return _aten_remainder(
        op, self, other, integer=common_ops.require_dtype(op, self).is_integer()
    )


@onnx_impl(aten.remainder.Scalar)
def aten_remainder_scalar(
    op: TranslationContext, self: ir.Value, other: float
) -> ir.Value:
    """remainder.Scalar(Tensor self, Scalar other) -> Tensor"""
    self, other_tensor = _promotion.promote(op, self, other)

    return _aten_remainder(
        op, self, other_tensor, integer=common_ops.require_dtype(op, self).is_integer()
    )


@onnx_impl(aten.remainder.Scalar_Tensor)
def aten_remainder_scalar_tensor(
    op: TranslationContext, self: float, other: ir.Value
) -> ir.Value:
    """remainder.Scalar_Tensor(Scalar self, Tensor other) -> Tensor"""
    self_tensor, other = _promotion.promote(op, self, other)

    return _aten_remainder(
        op, self_tensor, other, integer=common_ops.require_dtype(op, other).is_integer()
    )


@onnx_impl(operator.mod)
def operator_mod(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    # Modulus operator % on SymInt
    return op.Mod(self, other)


@onnx_impl(aten.round.default)
def aten_round(op: TranslationContext, self: ir.Value) -> ir.Value:
    """round(Tensor self) -> Tensor"""

    if common_ops.require_dtype(op, self).is_integer():
        return op.Identity(self)
    return _floating_unary(op, "Round", self)


@onnx_impl(aten.round.decimals)
def aten_round_decimals(
    op: TranslationContext, self: ir.Value, decimals: int = 0
) -> ir.Value:
    """round.decimals(Tensor self, *, int decimals) -> Tensor"""

    # Scale the input by 10^decimals, round it, and scale it back.
    ten = op.cast_like(10.0, self)
    scale = op.Pow(ten, op.cast_like(decimals, self))
    self_scaled = op.Mul(self, scale)
    rounded = op.Round(self_scaled)
    return op.Div(rounded, scale)


@onnx_impl(aten.rsqrt.default)
def aten_rsqrt(op: TranslationContext, self: ir.Value) -> ir.Value:
    """rsqrt(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    return op.Reciprocal(op.Sqrt(self))


@onnx_impl(aten.scalar_tensor.default)
def aten_scalar_tensor(
    op: TranslationContext,
    s: ir.Value | float | int | bool,
    dtype: int = ir.DataType.FLOAT,
    layout: str = "",
    device: str = "",
    pin_memory: bool = False,
) -> ir.Value:
    """scalar_tensor(Scalar s, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor"""
    if dtype == -1:
        dtype = ir.DataType.FLOAT

    if isinstance(s, float) and dtype in (ir.DataType.DOUBLE, ir.DataType.COMPLEX128):
        s = op.constant(s, dtype=ir.DataType.DOUBLE)
    if not isinstance(s, ir.Value):
        real_dtype = ir.DataType(dtype)
        if real_dtype in (ir.DataType.COMPLEX64, ir.DataType.COMPLEX128):
            real_dtype = (
                ir.DataType.FLOAT
                if real_dtype == ir.DataType.COMPLEX64
                else ir.DataType.DOUBLE
            )
        s = op.constant(s, dtype=real_dtype)
    return common_ops.cast_to(op, s, dtype=dtype)


@onnx_impl(aten.scalar_tensor.default, complex=True)
def aten_scalar_tensor_complex(
    op: TranslationContext,
    s: ir.Value,
    dtype: int = ir.DataType.COMPLEX64,
    layout: str = "",
    device: str = "",
    pin_memory: bool = False,
) -> ir.Value:
    """scalar_tensor(Scalar s, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor"""
    # NOTE: When the input is originally in complex, this function is invoked.
    # On the other hand, when the input is originally in real, aten_scalar_tensor is used.
    # is invoked.
    if dtype == -1:
        dtype = ir.DataType.COMPLEX64
    if dtype == ir.DataType.COMPLEX128:
        result = op.Cast(s, to=ir.DataType.DOUBLE)
    elif dtype == ir.DataType.COMPLEX64:
        result = op.Cast(s, to=ir.DataType.FLOAT)
    else:
        # The source's no-op for non-complex dtype could hide an invalid conversion.
        raise TypeError(
            f"scalar_tensor with complex input cannot use dtype {dtype}. "
            "Use COMPLEX64 or COMPLEX128 for complex scalars."
        )
    return result


@onnx_impl(aten.sign.default)
def aten_sign(op: TranslationContext, self: ir.Value) -> ir.Value:
    """sign(Tensor self) -> Tensor"""

    if self.dtype == ir.DataType.BOOL:
        return op.Identity(self)

    return op.Sign(self)


@onnx_impl(aten.sin.default)
def aten_sin(op: TranslationContext, self: ir.Value) -> ir.Value:
    """sin(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    return _floating_unary(op, "Sin", self)


@onnx_impl(aten.sinh.default)
def aten_sinh(op: TranslationContext, self: ir.Value) -> ir.Value:
    """sinh(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    return op.Sinh(self)


@onnx_impl(aten.sqrt.default)
def aten_sqrt(op: TranslationContext, self: ir.Value) -> ir.Value:
    """sqrt(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    return op.Sqrt(self)


@onnx_impl((aten.sub.Tensor, aten.subtract.Tensor, operator.sub))
def aten_sub(
    op: TranslationContext, self: ir.Value, other: ir.Value, alpha: float = 1.0
) -> ir.Value:
    """sub.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor"""
    self, other = _promotion.promote(op, self, other)
    if alpha != 1.0:
        other = op.Mul(other, op.cast_like(alpha, other))
    return op.Sub(self, other)


@onnx_impl((aten.sub.Scalar, aten.subtract.Scalar))
def aten_sub_scalar(
    op: TranslationContext, self: ir.Value, other: float, alpha: float = 1.0
) -> ir.Value:
    """sub.Scalar(Tensor self, Scalar other, Scalar alpha=1) -> Tensor"""
    self, other_tensor = _promotion.promote(op, self, other)

    return aten_sub(op, self, other_tensor, alpha=alpha)


@onnx_impl(
    (aten.sub.Tensor, aten.sub.Scalar, aten.subtract.Tensor, aten.subtract.Scalar),
    complex=True,
)
def aten_sub_complex(
    op: TranslationContext,
    self: ir.Value,
    other: ir.Value | complex | float | int | bool,
    alpha: float = 1.0,
) -> ir.Value:
    """sub.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor"""
    self, other = _promotion.promote(op, self, other, packed_complex=True)
    other = common_ops.complex_scalar(op, other, dtype=self.dtype)
    return aten_sub(op, self, other, alpha=alpha)


@onnx_impl(aten.tan.default)
def aten_tan(op: TranslationContext, self: ir.Value) -> ir.Value:
    """tan(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    return _floating_unary(op, "Tan", self)


@onnx_impl(aten.tanh.default)
def aten_tanh(op: TranslationContext, self: ir.Value) -> ir.Value:
    """tanh(Tensor self) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    return op.Tanh(self)


@onnx_impl(aten.trunc.default)
def aten_trunc(op: TranslationContext, self: ir.Value) -> ir.Value:
    """trunc(Tensor self) -> Tensor"""
    if common_ops.require_dtype(op, self).is_integer():
        return op.Identity(self)
    rounded = op.Mul(_floating_unary(op, "Floor", op.Abs(self)), op.Sign(self))
    return op.Where(op.Or(op.Equal(self, 0), op.IsNaN(self)), self, rounded)


@onnx_impl(math.trunc)
def python_math_trunc(op: TranslationContext, self: ir.Value) -> ir.Value:
    """trunc(Tensor self) -> Tensor"""
    # NOTE: This is used in SymInt/SymBool/SymFloat context, so
    # we don't expect overflow to happen here.
    return op.Cast(self, to=ir.DataType.INT64)


@onnx_impl(aten.type_as.default)
def aten_type_as(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    """type_as(Tensor self, Tensor other) -> Tensor"""

    return op.cast_like(self, other)


_INT64_MAX = 9223372036854775807
_INT64_MIN = -9223372036854775808
_AS_STRIDED_STATIC_INDEX_SIZE_LIMIT = 512 * 512


@onnx_impl(aten.all.default)
def aten_all(op: TranslationContext, self: ir.Value) -> ir.Value:
    """all(Tensor self) -> Tensor"""

    if len(common_ops.require_shape(op, self)) == 0:
        result = op.Cast(self, to=ir.DataType.BOOL)
    else:
        self_bool = op.Cast(self, to=ir.DataType.BOOL)
        self_int = op.Cast(self_bool, to=ir.DataType.INT64)
        all_true = op.ReduceMin(self_int, keepdims=False)
        result = op.Cast(all_true, to=ir.DataType.BOOL)
    return _promotion.boolean_reduction(op, result, self)


@onnx_impl(aten._is_all_true.default)
def aten__is_all_true(op: TranslationContext, self: ir.Value) -> ir.Value:
    """_is_all_true(Tensor self) -> Tensor"""
    dtype = common_ops.require_dtype(op, self)
    if dtype != ir.DataType.BOOL:
        raise TypeError(
            f"_is_all_true requires BOOL input, got {dtype}. "
            "Compare the input or cast it to torch.bool before exporting."
        )
    return aten_all(op, self)


@onnx_impl(aten.all.dim)
def aten_all_dim(
    op: TranslationContext, self: ir.Value, dim: int, keepdim: bool = False
) -> ir.Value:
    """all.dim(Tensor self, int dim, bool keepdim=False) -> Tensor"""
    if len(common_ops.require_shape(op, self)) == 0:
        return _promotion.boolean_reduction(
            op, op.Cast(self, to=ir.DataType.BOOL), self
        )

    self_bool = op.Cast(self, to=ir.DataType.BOOL)
    self_int = op.Cast(self_bool, to=ir.DataType.INT64)
    dims = op.Reshape(dim, op.constant([-1], dtype=ir.DataType.INT64))
    all_true = op.ReduceMin(self_int, dims, keepdims=keepdim)
    return _promotion.boolean_reduction(
        op, op.Cast(all_true, to=ir.DataType.BOOL), self
    )


@onnx_impl(aten.all.dims)
def aten_all_dims(
    op: TranslationContext,
    self: ir.Value,
    dim: Sequence[int] = (),
    keepdim: bool = False,
) -> ir.Value:
    """all.dims(Tensor self, int[]? dim=None, bool keepdim=False) -> Tensor"""

    if not dim:
        return _promotion.boolean_reduction(
            op, _aten_all_dims_no_dim(op, self, keepdim), self
        )
    if len(common_ops.require_shape(op, self)) == 0:
        return _promotion.boolean_reduction(
            op, op.Cast(self, to=ir.DataType.BOOL), self
        )
    self_bool = op.Cast(self, to=ir.DataType.BOOL)
    self_int = op.Cast(self_bool, to=ir.DataType.INT64)
    result = op.ReduceMin(self_int, list(dim), keepdims=keepdim)
    return _promotion.boolean_reduction(op, op.Cast(result, to=ir.DataType.BOOL), self)


def _aten_all_dims_no_dim(
    op: TranslationContext, self: ir.Value, keepdims: bool
) -> ir.Value:
    """all.dims(Tensor self, int[]? dim=None, bool keepdim=False) -> Tensor"""

    if len(common_ops.require_shape(op, self)) == 0:
        result = op.Cast(self, to=ir.DataType.BOOL)
    else:
        self_bool = op.Cast(self, to=ir.DataType.BOOL)
        self_int = op.Cast(self_bool, to=ir.DataType.INT64)
        all_true = op.ReduceMin(self_int, keepdims=keepdims)
        result = op.Cast(all_true, to=ir.DataType.BOOL)
    return _promotion.boolean_reduction(op, result, self)


@onnx_impl(aten.amax.default)
def aten_amax(
    op: TranslationContext,
    self: ir.Value,
    dim: ir.Value | None = None,
    keepdim: bool = False,
) -> ir.Value:
    """amax(Tensor self, int[1] dim=[], bool keepdim=False) -> Tensor"""

    if self.dtype == ir.DataType.BOOL:
        return op.Cast(
            aten_amax(op, op.Cast(self, to=ir.DataType.INT64), dim, keepdim),
            to=ir.DataType.BOOL,
        )
    if dim is None:
        # dim defaults to the empty list in the aten schema, which means reduce every
        # dimension. noop_with_empty_axes keeps its default of 0, so ReduceMax without
        # an axes input reduces all of them.
        return op.ReduceMax(self, keepdims=keepdim)
    # An explicitly empty dim arrives here and reduces every dimension for the same reason
    return op.ReduceMax(self, dim, keepdims=keepdim)


@onnx_impl(aten.amin.default)
def aten_amin(
    op: TranslationContext,
    self: ir.Value,
    dim: ir.Value | None = None,
    keepdim: bool = False,
) -> ir.Value:
    """amin(Tensor self, int[1] dim=[], bool keepdim=False) -> Tensor"""

    if self.dtype == ir.DataType.BOOL:
        return op.Cast(
            aten_amin(op, op.Cast(self, to=ir.DataType.INT64), dim, keepdim),
            to=ir.DataType.BOOL,
        )
    if dim is None:
        # dim defaults to the empty list in the aten schema, which means reduce every
        # dimension. noop_with_empty_axes keeps its default of 0, so ReduceMin without
        # an axes input reduces all of them.
        return op.ReduceMin(self, keepdims=keepdim)
    # An explicitly empty dim arrives here and reduces every dimension for the same reason
    return op.ReduceMin(self, dim, keepdims=keepdim)


@onnx_impl(aten.any.default)
def aten_any(op: TranslationContext, self: ir.Value) -> ir.Value:
    """any(Tensor self) -> Tensor"""

    if len(common_ops.require_shape(op, self)) == 0:
        result = op.Cast(self, to=ir.DataType.BOOL)
    else:
        self_bool = op.Cast(self, to=ir.DataType.BOOL)
        # op.ReduceMax() in the next step cannot process BOOL inputs, so convert to INT64
        self_int = op.Cast(self_bool, to=ir.DataType.INT64)
        any_true = op.ReduceMax(self_int, keepdims=False)
        result = op.Greater(any_true, 0)
    return _promotion.boolean_reduction(op, result, self)


@onnx_impl(aten.any.dim)
def aten_any_dim(
    op: TranslationContext, self: ir.Value, dim: int, keepdim: bool = False
) -> ir.Value:
    """any.dim(Tensor self, int dim, bool keepdim=False) -> Tensor"""
    if len(common_ops.require_shape(op, self)) == 0:
        return _promotion.boolean_reduction(
            op, op.Cast(self, to=ir.DataType.BOOL), self
        )

    self_bool = op.Cast(self, to=ir.DataType.BOOL)
    # op.ReduceMax() in the next step cannot process BOOL inputs, so convert to INT64
    self_int = op.Cast(self_bool, to=ir.DataType.INT64)
    # Change dim from int to INT64[1]
    dims = op.Reshape(dim, op.constant([-1], dtype=ir.DataType.INT64))
    any_true = op.ReduceMax(self_int, dims, keepdims=keepdim)
    return _promotion.boolean_reduction(op, op.Greater(any_true, 0), self)


@onnx_impl(aten.any.dims)
def aten_any_dims(
    op: TranslationContext,
    self: ir.Value,
    dim: Sequence[int] = (),
    keepdim: bool = False,
) -> ir.Value:
    """any.dims(Tensor self, int[1]? dim=None, bool keepdim=False) -> Tensor"""

    if not dim:
        return _promotion.boolean_reduction(
            op, _aten_any_dims_no_dim(op, self, keepdim), self
        )
    if len(common_ops.require_shape(op, self)) == 0:
        return _promotion.boolean_reduction(
            op, op.Cast(self, to=ir.DataType.BOOL), self
        )
    self_bool = op.Cast(self, to=ir.DataType.BOOL)
    self_int = op.Cast(self_bool, to=ir.DataType.INT64)
    result = op.ReduceMax(self_int, list(dim), keepdims=keepdim)
    return _promotion.boolean_reduction(op, op.Greater(result, 0), self)


def _aten_any_dims_no_dim(
    op: TranslationContext, self: ir.Value, keepdims: bool
) -> ir.Value:
    if len(common_ops.require_shape(op, self)) == 0:
        result = op.Cast(self, to=ir.DataType.BOOL)
    else:
        self_bool = op.Cast(self, to=ir.DataType.BOOL)
        self_int = op.Cast(self_bool, to=ir.DataType.INT64)
        any_true = op.ReduceMax(self_int, keepdims=keepdims)
        result = op.Greater(any_true, 0)
    return _promotion.boolean_reduction(op, result, self)


@onnx_impl(aten.argmax.default)
def aten_argmax(
    op: TranslationContext,
    self: ir.Value,
    dim: int | None = None,
    keepdim: bool = False,
) -> ir.Value:
    """argmax(Tensor self, int? dim=None, bool keepdim=False) -> Tensor"""

    if dim is None:
        result = _aten_argmax(op, self, keepdim)
    else:
        result = _aten_argmax_dim(op, self, dim, keepdim)
    return result


def _aten_argmax(
    op: TranslationContext, self: ir.Value, keepdim: bool = False
) -> ir.Value:
    """argmax(Tensor self, int? dim=None, bool keepdim=False) -> Tensor"""

    rank = len(common_ops.require_shape(op, self))
    self = op.Reshape(self, op.constant([-1], dtype=ir.DataType.INT64))
    result = op.ArgMax(self, keepdims=False)
    if keepdim:
        result = op.Reshape(result, op.constant([1] * rank, dtype=ir.DataType.INT64))

    return result


def _aten_argmax_dim(
    op: TranslationContext, self: ir.Value, dim: int, keepdim: bool = False
) -> ir.Value:
    """argmax(Tensor self, int? dim=None, bool keepdim=False) -> Tensor"""

    self_is_scaler = len(common_ops.require_shape(op, self)) == 0
    if self_is_scaler:
        self = op.Reshape(self, op.constant([-1], dtype=ir.DataType.INT64))

    result = op.ArgMax(self, axis=dim, keepdims=keepdim)
    if self_is_scaler:
        result = op.Squeeze(result)

    return result


@onnx_impl(aten.argmin.default)
def aten_argmin(
    op: TranslationContext,
    self: ir.Value,
    dim: int | None = None,
    keepdim: bool = False,
) -> ir.Value:
    """argmax(Tensor self, int? dim=None, bool keepdim=False) -> Tensor"""

    if dim is None:
        result = _aten_argmin(op, self, keepdim)
    else:
        result = _aten_argmin_dim(op, self, dim, keepdim)
    return result


def _aten_argmin(
    op: TranslationContext, self: ir.Value, keepdim: bool = False
) -> ir.Value:
    """argmin(Tensor self, int? dim=None, bool keepdim=False) -> Tensor"""

    rank = len(common_ops.require_shape(op, self))
    self = op.Reshape(self, op.constant([-1], dtype=ir.DataType.INT64))
    result = op.ArgMin(self, keepdims=False)
    if keepdim:
        result = op.Reshape(result, op.constant([1] * rank, dtype=ir.DataType.INT64))

    return result


def _aten_argmin_dim(
    op: TranslationContext, self: ir.Value, dim: int, keepdim: bool = False
) -> ir.Value:
    """argmin(Tensor self, int? dim=None, bool keepdim=False) -> Tensor"""

    self_is_scaler = len(common_ops.require_shape(op, self)) == 0
    if self_is_scaler:
        self = op.Reshape(self, op.constant([-1], dtype=ir.DataType.INT64))

    result = op.ArgMin(self, axis=dim, keepdims=keepdim)
    if self_is_scaler:
        result = op.Squeeze(result)

    return result


@onnx_impl(aten.atleast_1d.default)
def aten_atleast_1d(op: TranslationContext, self: ir.Value) -> ir.Value:
    """atleast_1d(Tensor self) -> Tensor"""

    if len(common_ops.require_shape(op, self)) == 0:
        self = op.Reshape(self, op.constant([1], dtype=ir.DataType.INT64))
    return op.Identity(self)


@onnx_impl(aten.atleast_2d.default)
def aten_atleast_2d(op: TranslationContext, self: ir.Value) -> ir.Value:
    """atleast_2d(Tensor self) -> Tensor"""

    if len(common_ops.require_shape(op, self)) <= 1:
        self = op.Reshape(self, op.constant([1, -1], dtype=ir.DataType.INT64))
    return op.Identity(self)


@onnx_impl(aten.atleast_3d.default)
def aten_atleast_3d(op: TranslationContext, self: ir.Value) -> ir.Value:
    """atleast_3d(Tensor self) -> Tensor"""

    rank = len(common_ops.require_shape(op, self))
    if rank <= 1:
        self = op.Reshape(self, op.constant([1, -1, 1], dtype=ir.DataType.INT64))
    elif rank == 2:
        self = op.Unsqueeze(self, op.constant([-1], dtype=ir.DataType.INT64))
    return op.Identity(self)


@onnx_impl(aten.broadcast_to.default)
def aten_broadcast_to(
    op: TranslationContext, self: ir.Value, size: Sequence[int | ir.Value]
) -> ir.Value:
    """broadcast_to(Tensor(a) self, SymInt[] size) -> Tensor(a)"""
    target_size = common_ops.merge_dims(op, size)
    return op.Expand(self, target_size)


@onnx_impl(aten.cumsum.default)
def aten_cumsum(
    op: TranslationContext, self: ir.Value, dim: ir.Value, dtype: int = -1
) -> ir.Value:
    """cumsum(Tensor self, int dim, *, ScalarType? dtype=None) -> Tensor"""
    dtype, result_dtype = _promotion.reduction_dtypes(
        op, self, dtype, integral_to_long=True
    )

    # The accumulation type for int32 is int64.
    if dtype != -1 and dtype is not None:
        cast = op.Cast(self, to=dtype)
    elif (
        common_ops.require_dtype(op, self).is_integer()
        or self.dtype == ir.DataType.BOOL
    ):
        cast = op.Cast(self, to=ir.DataType.INT64)
    else:
        cast = self
    if len(common_ops.require_shape(op, self)) == 0:
        # A scalar
        result = op.Identity(cast)
    else:
        result = op.CumSum(cast, dim)
    return _promotion.reduction_result(op, result, result_dtype)


@onnx_impl(aten.expand.default)
def aten_expand(
    op: TranslationContext,
    self: ir.Value,
    size: Sequence[int | ir.Value],
    implicit: bool = False,
) -> ir.Value:
    """expand(Tensor(a) self, SymInt[] size, *, bool implicit=False) -> Tensor(a)"""
    # NOTE: PyTorch supports `not changing dim` by -1, but ONNX supports `not changing dim` by 1.
    # To support -1 dim, we need to convert -1 to 1.
    size = [1 if isinstance(s, int) and s == -1 else s for s in size]
    shape = common_ops.merge_dims(op, size)
    shape = op.Where(op.Equal(shape, -1), 1, shape)
    return op.Expand(self, shape)


@onnx_impl(aten.expand_as.default)
def aten_expand_as(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    """expand_as(Tensor(a) self, Tensor other) -> Tensor(a)"""

    shape = op.Shape(other)
    result = op.Expand(self, shape)
    return result


@onnx_impl(aten.cumprod.default, opset_introduced=26)
def aten_cumprod_opset26(
    op: TranslationContext, self: ir.Value, dim: int, dtype: int = -1
) -> ir.Value:
    """cumprod(Tensor self, int dim, *, ScalarType? dtype=None) -> Tensor"""
    compute_dtype, result_dtype = _promotion.reduction_dtypes(
        op, self, dtype, integral_to_long=True
    )
    value = op.Cast(self, to=compute_dtype) if self.dtype != compute_dtype else self
    if len(common_ops.require_shape(op, self)) == 0:
        return _promotion.reduction_result(op, value, result_dtype)
    return _promotion.reduction_result(op, op.CumProd(value, dim), result_dtype)


@onnx_impl(aten.log1p.default, opset_introduced=29)
def aten_log1p_opset29(op: TranslationContext, self: ir.Value) -> ir.Value:
    """Use the precision-preserving operator instead of log(1 + x)."""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")
    return op.Log1p(self)


@onnx_impl(aten.view.dtype, opset_introduced=26)
def aten_view_dtype_opset26(
    op: TranslationContext, self: ir.Value, dtype: int
) -> ir.Value:
    """Reinterpret equal-width elements without a numerical conversion."""
    target = ir.DataType(dtype)
    source = common_ops.require_dtype(op, self)
    if source.bitwidth != target.bitwidth:
        raise ValueError(
            f"view(dtype) cannot reinterpret {source} as {target} with ONNX BitCast: "
            "element bit widths differ. Reshape/repack the elements explicitly "
            "before export, or use an equal-width dtype."
        )
    result = op.BitCast(self, to=target)
    result.shape = self.shape
    return result


@onnx_impl(aten.flatten.using_ints)
def aten_flatten(
    op: TranslationContext, self: ir.Value, start_dim: int = 0, end_dim: int = -1
) -> ir.Value:
    """flatten.using_ints(Tensor(a) self, int start_dim=0, int end_dim=-1) -> Tensor(a)"""
    dim = len(common_ops.require_shape(op, self))
    if dim == 0:
        return op.Reshape(self, [1])
    if start_dim < 0:
        start_dim += dim
    if dim == 1:
        return op.Identity(self)
    # use ONNX's Flatten operator for cases where the output shape is 2D
    if start_dim == 1:
        if end_dim in (-1, dim - 1):
            return op.Flatten(self, axis=start_dim)
    elif start_dim == 0 and end_dim in (-2, dim - 2):
        return op.Flatten(self, axis=end_dim + 1)

    # if end_dim is negative add dim
    if end_dim < 0:
        end_dim = dim + end_dim

    input_size = op.Shape(self)
    dim_head = op.Slice(
        input_size,
        op.constant([0], dtype=ir.DataType.INT64),
        op.constant([start_dim], dtype=ir.DataType.INT64),
        op.constant([0], dtype=ir.DataType.INT64),
    )
    final_dims = [dim_head, op.constant([-1], dtype=ir.DataType.INT64)]
    if end_dim < dim - 1:
        dim_tail = op.Slice(
            input_size,
            op.constant([end_dim + 1], dtype=ir.DataType.INT64),
            op.constant([dim], dtype=ir.DataType.INT64),
            op.constant([0], dtype=ir.DataType.INT64),
        )
        final_dims = [
            dim_head,
            op.constant([-1], dtype=ir.DataType.INT64),
            dim_tail,
        ]

    final_shape = op.Concat(*final_dims, axis=0)
    return op.Reshape(self, final_shape)


@onnx_impl(aten.flip.default)
def aten_flip(op: TranslationContext, self: ir.Value, dims: Sequence[int]) -> ir.Value:
    """flip(Tensor self, int[] dims) -> Tensor"""

    if not dims:
        # Nothing to flip
        return op.Identity(self)

    rank = len(dims)
    starts = op.constant(
        [-1] * rank, dtype=ir.DataType.INT64
    )  # something like [-1, -1, -1]
    steps = starts  # something like [-1, -1, -1]
    ends = op.constant(
        [_INT64_MIN] * rank, dtype=ir.DataType.INT64
    )  # something like [-xxx, -xxx, -xxx]
    axes = op.constant(dims, dtype=ir.DataType.INT64)
    return op.Slice(self, starts, ends, axes, steps)


@onnx_impl(aten.flip.default, complex=True)
def aten_flip_complex(
    op: TranslationContext, self: ir.Value, dims: Sequence[int]
) -> ir.Value:
    """flip(Tensor self, int[] dims) -> Tensor"""
    # if dims is negative, take into account the complex dimension
    dims = [d - 1 if d < 0 else d for d in dims]
    return aten_flip(op, self, dims)


@onnx_impl(aten.gather.default)
def aten_gather(
    op: TranslationContext,
    self: ir.Value,
    dim: int,
    index: ir.Value,
    sparse_grad: bool = False,
) -> ir.Value:
    """gather(Tensor self, int dim, Tensor index, *, bool sparse_grad=False) -> Tensor"""

    if len(common_ops.require_shape(op, self)) == 0:
        self = op.Reshape(self, [1])

    is_scalar_index = len(common_ops.require_shape(op, index)) == 0
    if is_scalar_index:
        index = op.Unsqueeze(index, [0])

    index = op.Cast(index, to=ir.DataType.INT64)
    result = op.GatherElements(self, index, axis=dim)

    if is_scalar_index:
        result = op.Squeeze(result, [0])
    return result


def _are_consecutive(op: TranslationContext, sorted_list: Sequence[int]) -> bool:
    """Returns True if a sorted list contains consecutive numbers."""
    if not sorted_list:
        return True

    return sorted_list == list(range(min(sorted_list), max(sorted_list) + 1))


def _has_none_in_middle(
    op: TranslationContext, indices: Sequence[ir.Value | None]
) -> bool:
    """Returns True if there is a None in the middle of the list."""
    not_none_indices = [i for i, idx in enumerate(indices) if idx is not None]
    return not _are_consecutive(op, not_none_indices)


def _shape_of_broadcast_tensors(op: TranslationContext, *args: ir.Value) -> ir.Value:
    """Returns the broadcasted shape of the given tensors."""
    broadcasted = op.Max(*args)
    return op.Shape(broadcasted)


def _aten_index_onnx(
    op: TranslationContext,
    self: ir.Value,
    indices: Sequence[ir.Value | None],
    index_ranks: Sequence[int],
) -> ir.Value:
    self_rank = len(common_ops.require_shape(op, self))
    advanced_indexing_rank = max(index_ranks)

    # reordered_positions is the permutation of the index positions where
    # positions with None are move to the end of the list
    # For example, if indices = [None, 1, None, 2], then reordered_positions = [1, 3, 0, 2]
    reordered_positions = sorted(
        range(len(indices)), key=lambda i: (indices[i] is None, i)
    )

    # Fill the list with the remaining indices up to the rank of the tensor self.
    # For example, if indices = [None, 1, None, 2], and the rank of self is 6,
    # then reordered_positions = [1, 3, 0, 2, 4, 5]
    reordered_positions = [
        *reordered_positions,
        *range(len(reordered_positions), self_rank),
    ]
    # Transpose self according to the reordered positions
    self = op.Transpose(self, perm=reordered_positions)

    # Broadcast the indices to the same shape then concatenate
    not_none_indices = [idx for idx in indices if idx is not None]
    broadcast_shape = _shape_of_broadcast_tensors(op, *not_none_indices)
    final_index = op.Concat(
        *(
            op.Unsqueeze(op.Expand(idx, broadcast_shape), [-1])
            for idx in not_none_indices
        ),
        axis=-1,
    )

    self = op.GatherND(self, final_index, batch_dims=0)

    if _has_none_in_middle(op, indices):
        # If there is None in the middle, Advanced Indexing cannot decide where to put
        # the new dimensions. So it places them in the front, like GatherND does.
        return self

    # When the indices are consecutive, Advanced Indexing will place the new dimensions
    # (aka. the broadcasted shape) in the middle, replacing the original [x1, ..., xk] axes.
    #
    # Input index axes (three parts):
    #   [
    #      x_None_front_1, ... x_None_front_m,
    #      x1, ..., xk,
    #      x_None_back_1, ..., x_None_back_m
    #   ]
    # GatherND result axes:
    #   [
    #      *broadcasted_shape(x1, x2, ..., xk),
    #      x_None_front_1, ... x_None_front_m,
    #      x_None_back_1, ..., x_None_back_m
    #   ]
    # (Transpose here)
    # Advanced indexing result axes:
    #   [
    #      x_None_front_1, ... x_None_front_m,
    #      *brocasted_shape(x1, x2, ..., xk),
    #      x_None_back_1, ..., x_None_back_m
    #   ]
    #
    # Need to transpose the result of GatherND to match this axes ordering.
    first_not_none_position = reordered_positions[0]  # x_None_front_m + 1
    starting_position_of_none_in_back = (
        advanced_indexing_rank + first_not_none_position
    )  # x_None_back_1
    result_rank = self_rank - len(not_none_indices) + advanced_indexing_rank
    perm = [
        *range(
            advanced_indexing_rank, starting_position_of_none_in_back
        ),  # None_front_1...x_None_back_1
        *range(advanced_indexing_rank),  # 0...len(broadcasted_shape)
        *range(
            starting_position_of_none_in_back,
            result_rank,
        ),  # None_back_1...None_back_m
    ]

    return op.Transpose(self, perm=perm)


@onnx_impl((aten.index.Tensor, aten._unsafe_index.Tensor))
def aten_index(
    op: TranslationContext, self: ir.Value, indices: Sequence[ir.Value | None]
) -> ir.Value:
    """index.Tensor(Tensor self, Tensor?[] indices) -> Tensor

    NOTE: Understanding `aten::index`
    For `arg0` with shape `[7, 3, 4, 5, 6]`
    The indexing operation `arg0[0, :, 1:2, tensor([[4,5]])]` will be translated to

    ```
    +>  select: i64[3, 4, 5, 6] = torch.ops.aten.select.int(arg0, 0, 0);
    +>  slice_1: i64[3, 4, 5, 6] = torch.ops.aten.slice.Tensor(select, 0, 0, 9223372036854775807);
    +>  slice_2: i64[3, 1, 5, 6] = torch.ops.aten.slice.Tensor(slice_1, 1, 1, 2);
    +>  index: i64[3, 1, 1, 2, 6] = torch.ops.aten.index.Tensor(slice_2, [None, None, arg1]);
    ```

    Here,
    - `indices = [None, None, arg1]` is equivalent to `indices = [None, None, arg1, None]`
    - The operation `arg0[0, :, 1:2, tensor([[4,5]])]` is equivalent to `arg0[0, :, 1:2, tensor([[4,5]]), :]`

    None in `indices` are like fillers for dimensions that cannot be removed in the process.
    """
    # Handle Boolean indexing first
    if any(index is not None and index.dtype == ir.DataType.BOOL for index in indices):
        return _aten_index_bool(op, self, indices)

    index_ranks = [
        len(common_ops.require_shape(op, index))
        for index in indices
        if index is not None
    ]

    return _aten_index_onnx(op, self, indices, index_ranks)


def _aten_index_bool(
    op: TranslationContext, self: ir.Value, indices: Sequence[ir.Value | None]
) -> ir.Value:
    index_ranks = [
        len(common_ops.require_shape(op, index))
        for index in indices
        if index is not None
    ]

    if all(rank == 1 for rank in index_ranks):
        # indices contains scalar only.
        new_indices = [
            op.Transpose(op.NonZero(index), perm=[1, 0]) if index is not None else None
            for index in indices
        ]
        new_indices = [
            op.Squeeze(index, [1]) if index is not None else None
            for index in new_indices
        ]
        return _aten_index_onnx(op, self, new_indices, index_ranks)

    else:
        input_rank = len(common_ops.require_shape(op, self))
        # Prepare perm for transposing self tensor.
        # In indices, None meaning skip the corresponding dimension,
        # so we need to move this dimension to the end of the list.
        # After we gathered the final results, we transpose it back.
        # For example,
        # self's shape is [5, 5, 5, 5], indices is [None, (5, 5)]
        # the final result's shape should be [5, 16, 5].
        trans_perm = list(range(input_rank))
        trans_perm.append(trans_perm.pop(0))
        count_of_none = 0
        for index in indices:
            if index is None:
                self = op.Transpose(self, perm=trans_perm)
                count_of_none += 1
                continue

            new_indices = op.Transpose(op.NonZero(index), perm=[1, 0])
            result = op.GatherND(self, new_indices, batch_dims=0)
            final_rank = input_rank - (len(common_ops.require_shape(op, index)) - 1)
            trans_perm = list(range(final_rank))
            trans_perm = trans_perm[-1:] + trans_perm[:-1]
            for _ in range(count_of_none):
                result = op.Transpose(result, perm=trans_perm)
            # FIXME(justinchuby): Even though this logic passes the tests, it still looks strange:
            # why does it return early here instead of continuing to process the remaining indices?
            # I think the assumption here is that there can be only one Boolean index in the indices list?
            return result

    raise NotImplementedError(
        "Boolean indexing requires at least one non-None index. "
        "Use regular indexing when every dimension is unselected."
    )


@onnx_impl(aten.index_select.default)
def aten_index_select(
    op: TranslationContext, self: ir.Value, dim: int, index: ir.Value
) -> ir.Value:
    """index_select(Tensor self, int dim, Tensor index) -> Tensor"""

    self_is_scalar = len(common_ops.require_shape(op, self)) == 0
    if self_is_scalar:
        self = op.Reshape(self, op.constant([-1], dtype=ir.DataType.INT64))

    # Index may be a scalar. Reshape it to a rank 1 tensor.
    index = op.Reshape(index, op.constant([-1], dtype=ir.DataType.INT64))
    index = op.Cast(index, to=ir.DataType.INT64)
    result = op.Gather(self, index, axis=dim)

    if self_is_scalar:
        result = op.Squeeze(result)

    return result


@onnx_impl(aten.index_add.default)
def aten_index_add(
    op: TranslationContext,
    self: ir.Value,
    dim: int,
    index: ir.Value,
    source: ir.Value,
    alpha: float = 1,
) -> ir.Value:
    rank = len(common_ops.require_shape(op, self))
    if rank == 0:
        self, source = op.Reshape(self, [1]), op.Reshape(source, [1])
        rank = 1
        scalar = True
    else:
        scalar = False
    shape = [1] * rank
    shape[dim % rank] = -1
    index = op.Expand(op.Reshape(index, shape), op.Shape(source))
    if alpha != 1:
        source = op.Mul(
            source, op.constant(alpha, dtype=common_ops.require_dtype(op, source))
        )
    result = op.ScatterElements(self, index, source, axis=dim, reduction="add")
    return op.Reshape(result, []) if scalar else result


@onnx_impl(aten.index_copy.default)
def aten_index_copy(
    op: TranslationContext,
    self: ir.Value,
    dim: int,
    index: ir.Value,
    source: ir.Value,
) -> ir.Value:
    rank = len(common_ops.require_shape(op, self))
    scalar = rank == 0
    if scalar:
        self, source = op.Reshape(self, [1]), op.Reshape(source, [1])
        rank = 1
    shape = [1] * rank
    shape[dim % rank] = -1
    index = op.Expand(op.Reshape(index, shape), op.Shape(source))
    result = op.ScatterElements(self, index, source, axis=dim)
    return op.Reshape(result, []) if scalar else result


@onnx_impl((aten.index_fill.int_Scalar, aten.index_fill.int_Tensor))
def aten_index_fill(
    op: TranslationContext,
    self: ir.Value,
    dim: int,
    index: ir.Value,
    value: float | ir.Value,
) -> ir.Value:
    rank = len(common_ops.require_shape(op, self))
    scalar = rank == 0
    if scalar:
        self = op.Reshape(self, [1])
        rank = 1
    index = op.Reshape(index, [-1])
    shape = [1] * rank
    shape[dim % rank] = -1
    update_shape = op.ScatterElements(
        op.Shape(self), [dim % rank], op.Shape(index), axis=0
    )
    indices = op.Expand(op.Reshape(index, shape), update_shape)
    fill = (
        op.CastLike(value, self)
        if isinstance(value, ir.Value)
        else op.constant(value, dtype=common_ops.require_dtype(op, self))
    )
    updates = op.Expand(fill, update_shape)
    # Unlike index_copy, index_fill explicitly permits negative indices.
    result = op.ScatterElements(self, indices, updates, axis=dim)
    return op.Reshape(result, []) if scalar else result


@onnx_impl(aten.logsumexp.default)
def aten_logsumexp(
    op: TranslationContext, self: ir.Value, dim: ir.Value, keepdim: int = False
) -> ir.Value:
    """logsumexp(Tensor self, int[1] dim, bool keepdim=False) -> Tensor"""
    (self,) = _promotion.promote(op, self, kind="INT_TO_FLOAT")

    if len(common_ops.require_shape(op, self)) == 0:
        # A scalar
        result = self
    else:
        result = op.ReduceLogSumExp(self, dim, keepdims=keepdim)
    return result


@onnx_impl(aten.mH.default)
def aten_mH(op: TranslationContext, self: ir.Value) -> ir.Value:
    """mH(Tensor(a) self) -> Tensor(a)"""

    # Taking the conjugate transpose of a real matrix is the same as the transpose
    return op.Einsum(self, equation="...ij->...ji")


@onnx_impl(aten.mH.default, complex=True)
def aten_mH_complex(op: TranslationContext, self: ir.Value) -> ir.Value:
    """mH(Tensor(a) self) -> Tensor(a)"""

    # c is the last dimension being the real and imaginary parts
    transposed = op.Einsum(self, equation="...ijc->...jic")
    return _complex_conjugate(op, transposed)


@onnx_impl(aten.mT.default)
def aten_mT(op: TranslationContext, self: ir.Value) -> ir.Value:
    """mT(Tensor(a) self) -> Tensor(a)"""

    return op.Einsum(self, equation="...ij->...ji")


@onnx_impl(aten.mT.default, complex=True)
def aten_mT_complex(op: TranslationContext, self: ir.Value) -> ir.Value:
    """mT(Tensor(a) self) -> Tensor(a)"""

    # c is the last dimension being the real and imaginary parts
    return op.Einsum(self, equation="...ijc->...jic")


@onnx_impl((aten.masked_fill.Scalar, aten.masked_fill.Tensor))
def aten_masked_fill(
    op: TranslationContext, self: ir.Value, mask: ir.Value, value: ir.Value
) -> ir.Value:
    """masked_fill.Tensor(Tensor self, Tensor mask, Tensor value) -> Tensor"""
    # NOTE: Do not attempt to cast `mask` to BOOL because mask should not take any other types.
    # `mask` coming in as other types is often an error and should fail the model.
    if self.dtype == ir.DataType.BOOL:
        if isinstance(value, bool | int | float):
            return op.Or(self, mask) if bool(value) else op.And(self, op.Not(mask))
        if value.const_value is not None and value.const_value.size == 1:
            return (
                op.Or(self, mask)
                if bool(value.const_value.numpy().item())
                else op.And(self, op.Not(mask))
            )
        return op.Or(
            op.And(self, op.Not(mask)), op.And(mask, op.cast_like(value, self))
        )
    value_cast = op.cast_like(value, self)
    return op.Where(mask, value_cast, self)


@onnx_impl(aten.masked_scatter.default)
def aten_masked_scatter(
    op: TranslationContext, self: ir.Value, mask: ir.Value, source: ir.Value
) -> ir.Value:
    """masked_scatter(Tensor self, Tensor mask, Tensor source) -> Tensor"""

    # Broadcast self and mask to their common shape so NonZero enumerates every
    # masked element. The previous rank-only check missed same-rank broadcasting
    # (e.g. mask (1, S, 1) vs self (1, S, D)): it left mask un-expanded, so only a
    # subset of masked positions were scattered (pytorch/pytorch#186146).
    self = op.Expand(self, op.Shape(mask))
    mask = op.Expand(mask, op.Shape(self))
    flat_mask = op.Reshape(mask, [-1])
    positions = op.CumSum(op.Cast(flat_mask, to=ir.DataType.INT64), 0)
    positions = op.Where(flat_mask, positions, op.constant(0, dtype=ir.DataType.INT64))
    # Prefix the sentinel and use one-based selected indices. False positions
    # safely gather zero even for an empty source; an insufficient source still
    # produces out-of-bounds indices rather than silently selecting the sentinel.
    # Only a prefix of at most self.numel() is read/copied, even for a huge source.
    flat_source = op.Reshape(source, [-1])
    prefix_end = op.Min(op.Shape(flat_source), op.Shape(flat_mask))
    prefix = op.Slice(flat_source, [0], prefix_end, [0])
    padded = op.Concat(op.Reshape(op.cast_like(0, source), [1]), prefix, axis=0)
    gathered = op.Gather(padded, positions)
    result = op.Where(flat_mask, gathered, op.Reshape(self, [-1]))
    return op.Reshape(result, op.Shape(self), allowzero=1)


@onnx_impl(aten.max.default)
def aten_max(op: TranslationContext, self: ir.Value) -> ir.Value:
    """max(Tensor self) -> Tensor"""

    return aten_amax(op, self)


@onnx_impl(aten.max.dim)
def aten_max_dim(
    op: TranslationContext, self: ir.Value, dim: int, keepdim: bool = False
) -> tuple[ir.Value, ir.Value]:
    """max.dim(Tensor self, int dim, bool keepdim=False) -> (Tensor values, Tensor indices)"""

    if self.dtype == ir.DataType.BOOL:
        values, indices = aten_max_dim(
            op, op.Cast(self, to=ir.DataType.INT64), dim, keepdim
        )
        return op.Cast(values, to=ir.DataType.BOOL), indices
    if len(common_ops.require_shape(op, self)) == 0:
        result = self
        indices = op.constant(0, dtype=ir.DataType.INT64)
    else:
        dims = op.Reshape(dim, op.constant([-1], dtype=ir.DataType.INT64))
        result = op.ReduceMax(self, dims, keepdims=keepdim)
        indices = op.ArgMax(self, axis=dim, keepdims=keepdim)
    return result, indices


@onnx_impl(aten.mean.default)
def aten_mean(op: TranslationContext, self: ir.Value, dtype: int = -1) -> ir.Value:
    """mean(Tensor self, *, ScalarType? dtype=None) -> Tensor"""
    dtype, result_dtype = _promotion.reduction_dtypes(
        op, self, dtype, integral_to_long=False
    )

    if dtype != -1 and dtype is not None:
        # Cast before reducing so that the accumulation happens in the requested
        # dtype, matching PyTorch. Casting the result afterwards would keep the
        # precision loss of the input dtype.
        self = op.Cast(self, to=dtype)

    result = op.ReduceMean(self)
    return _promotion.reduction_result(op, op.Squeeze(result), result_dtype)


@onnx_impl(aten.mean.dim)
def aten_mean_dim(
    op: TranslationContext,
    self: ir.Value,
    dim: ir.Value,
    keepdim: bool = False,
    dtype: int = -1,
) -> ir.Value:
    """mean.dim(Tensor self, int[1]? dim, bool keepdim=False, *, ScalarType? dtype=None) -> Tensor"""
    dtype, result_dtype = _promotion.reduction_dtypes(
        op, self, dtype, integral_to_long=False
    )
    self_is_scalar = len(common_ops.require_shape(op, self)) == 0
    if dtype != -1 and dtype is not None:
        self = op.Cast(self, to=dtype)

    if self_is_scalar:
        result = self
    elif dim is None:
        result = op.ReduceMean(self, keepdims=keepdim)
    else:
        if not isinstance(dim, ir.Value):
            dim = op.constant(dim, dtype=ir.DataType.INT64)
        dims = op.Reshape(dim, op.constant([-1], dtype=ir.DataType.INT64))
        result = op.ReduceMean(self, dims, keepdims=keepdim)

    if dtype != -1 and dtype is not None:
        result = op.Cast(result, to=dtype)

    return _promotion.reduction_result(op, result, result_dtype)


@onnx_impl(aten.mean.default, complex=True)
def aten_mean_complex(
    op: TranslationContext, self: ir.Value, dtype: int = -1
) -> ir.Value:
    """mean(Tensor self, *, ScalarType? dtype=None) -> Tensor"""
    rank = len(common_ops.require_shape(op, self)) - 1
    if rank == 0:
        result = op.Identity(self)
    else:
        dim = op.constant(list(range(rank)), dtype=ir.DataType.INT64)
        result = op.ReduceMean(self, dim, keepdims=False)

    if dtype != -1 and dtype is not None:
        raise NotImplementedError(
            "Complex mean does not support the dtype argument; cast the input "
            "before export or omit dtype."
        )

    return result


@onnx_impl(aten.mean.dim, complex=True)
def aten_mean_dim_complex(
    op: TranslationContext,
    self: ir.Value,
    dim: ir.Value | Sequence[int] | None,
    keepdim: bool = False,
    dtype: int = -1,
) -> ir.Value:
    """mean.dim(Tensor self, int[1]? dim, bool keepdim=False, *, ScalarType? dtype=None) -> Tensor"""
    rank = len(common_ops.require_shape(op, self)) - 1
    if rank == 0:
        result = op.Identity(self)
    else:
        if dim is None:
            dims = op.constant(list(range(rank)), dtype=ir.DataType.INT64)
        else:
            if not isinstance(dim, ir.Value):
                dim = op.constant(dim, dtype=ir.DataType.INT64)
            dims = op.Reshape(dim, [-1])
            dims = op.Where(
                op.Less(dims, 0),
                op.Sub(dims, 1),
                dims,
            )
            end = op.Where(
                op.Equal(op.Size(dims), 0),
                rank,
                0,
            )
            all_dims = op.Range(0, end, 1)
            dims = op.Concat(dims, all_dims, axis=0)
        result = op.ReduceMean(self, dims, keepdims=keepdim)

    if dtype != -1 and dtype is not None:
        raise NotImplementedError(
            "Complex mean does not support the dtype argument; cast the input "
            "before export or omit dtype."
        )

    return result


@onnx_impl(aten.min.default)
def aten_min(op: TranslationContext, self: ir.Value) -> ir.Value:
    """min(Tensor self) -> Tensor"""

    return aten_amin(op, self)


@onnx_impl(aten.min.dim)
def aten_min_dim(
    op: TranslationContext, self: ir.Value, dim: int, keepdim: bool = False
) -> tuple[ir.Value, ir.Value]:
    """min.dim(Tensor self, int dim, bool keepdim=False) -> (Tensor values, Tensor indices)"""
    if self.dtype == ir.DataType.BOOL:
        values, indices = aten_min_dim(
            op, op.Cast(self, to=ir.DataType.INT64), dim, keepdim
        )
        return op.Cast(values, to=ir.DataType.BOOL), indices
    if len(common_ops.require_shape(op, self)) == 0:
        result = self
        indices = op.constant(0, dtype=ir.DataType.INT64)
    else:
        dims = op.Reshape(dim, op.constant([-1], dtype=ir.DataType.INT64))
        result = op.ReduceMin(self, dims, keepdims=keepdim)
        indices = op.ArgMin(self, axis=dim, keepdims=keepdim)

    return result, indices


@onnx_impl(aten.narrow.default)
def aten_narrow(
    op: TranslationContext,
    self: ir.Value,
    dim: ir.Value,
    start: ir.Value,
    length: ir.Value,
) -> ir.Value:
    """narrow(Tensor(a) self, int dim, SymInt start, SymInt length) -> Tensor(a)"""

    dim = op.Reshape(dim, op.constant([-1], dtype=ir.DataType.INT64))
    start = op.Reshape(start, op.constant([-1], dtype=ir.DataType.INT64))
    length = op.Reshape(length, op.constant([-1], dtype=ir.DataType.INT64))

    # Normalize negative start against the axis length before adding length so
    # slices reaching the end of the axis (e.g. start=-2, length=2) do not wrap
    # to end=0.
    dim_size = op.Gather(op.Shape(self), dim)
    zero = op.constant([0], dtype=ir.DataType.INT64)
    start = op.Where(op.Less(start, zero), op.Add(start, dim_size), start)
    end = op.Add(start, length)
    return op.Slice(self, start, end, dim)


@onnx_impl(aten.nonzero.default)
def aten_nonzero(op: TranslationContext, self: ir.Value) -> ir.Value:
    """nonzero(Tensor self) -> Tensor"""
    # NOTE: In torch the return shape is [n, d], while in onnx [d, n],
    # where `d` is rank of input tensor, `n` is number of nonzero elements.
    return op.Transpose(op.NonZero(self), perm=[1, 0])


@onnx_impl(aten.permute.default)
def aten_permute(
    op: TranslationContext, self: ir.Value, dims: Sequence[int]
) -> ir.Value:
    """permute(Tensor(a) self, int[] dims) -> Tensor(a)"""

    if not dims:
        return op.Transpose(self)

    # Handle negative axes
    dims = [axis + len(dims) if axis < 0 else axis for axis in dims]

    return op.Transpose(self, perm=dims)


@onnx_impl(aten.permute.default, complex=True)
def aten_permute_complex(
    op: TranslationContext, self: ir.Value, dims: Sequence[int]
) -> ir.Value:
    """permute(Tensor(a) self, int[] dims) -> Tensor(a)"""

    rank = len(common_ops.require_shape(op, self)) - 1

    # Handle negative axes
    dims = [axis + rank if axis < 0 else axis for axis in dims] + [rank]

    return op.Transpose(self, perm=dims)


@onnx_impl(aten.prod.default)
def aten_prod(op: TranslationContext, self: ir.Value, dtype: int = -1) -> ir.Value:
    """prod(Tensor self, *, ScalarType? dtype=None) -> Tensor"""
    dtype, result_dtype = _promotion.reduction_dtypes(
        op, self, dtype, integral_to_long=True
    )

    if dtype != -1 and dtype is not None:
        self = op.Cast(self, to=dtype)
    elif (
        common_ops.require_dtype(op, self).is_integer()
        or self.dtype == ir.DataType.BOOL
    ):
        self = op.Cast(self, to=ir.DataType.INT64)
    return _promotion.reduction_result(
        op, op.ReduceProd(self, keepdims=False), result_dtype
    )


@onnx_impl(aten.prod.dim_int)
def aten_prod_dim_int(
    op: TranslationContext,
    self: ir.Value,
    dim: int,
    keepdim: bool = False,
    dtype: int = -1,
) -> ir.Value:
    """prod.dim_int(Tensor self, int dim, bool keepdim=False, *, ScalarType? dtype=None) -> Tensor"""
    dtype, result_dtype = _promotion.reduction_dtypes(
        op, self, dtype, integral_to_long=True
    )
    self_is_scalar = len(common_ops.require_shape(op, self)) == 0

    if dtype != -1 and dtype is not None:
        self = op.Cast(self, to=dtype)
    elif (
        common_ops.require_dtype(op, self).is_integer()
        or self.dtype == ir.DataType.BOOL
    ):
        self = op.Cast(self, to=ir.DataType.INT64)
    if self_is_scalar:
        return _promotion.reduction_result(op, op.Identity(self), result_dtype)
    return _promotion.reduction_result(
        op, op.ReduceProd(self, [dim], keepdims=keepdim), result_dtype
    )


@onnx_impl(aten.repeat.default)
def aten_repeat(
    op: TranslationContext, self: ir.Value, repeats: Sequence[int | ir.Value]
) -> ir.Value:
    """repeat(Tensor self, SymInt[] repeats) -> Tensor"""

    if len(repeats) == 0:
        return self
    self_expanded = op.Expand(self, [1] * len(repeats))
    return op.Tile(self_expanded, common_ops.merge_dims(op, repeats))


@onnx_impl(aten.reshape.default)
def aten_reshape(
    op: TranslationContext, self: ir.Value, shape: Sequence[int | ir.Value]
) -> ir.Value:
    """reshape(Tensor(a) self, SymInt[] shape) -> Tensor(a)"""
    target_shape = common_ops.merge_dims(op, shape)
    return op.Reshape(self, target_shape)


@onnx_impl(aten.scatter.src)
def aten_scatter_src(
    op: TranslationContext,
    self: ir.Value,
    dim: int,  # we have to use int here because ScatterElements() will use this attribute
    index: ir.Value,
    src: ir.Value,
) -> ir.Value:
    """scatter.src(Tensor self, int dim, Tensor index, Tensor src) -> Tensor"""
    if len(common_ops.require_shape(op, index)) == 0:
        index = op.Unsqueeze(index, [0])
    if len(common_ops.require_shape(op, src)) == 0:
        src = op.Unsqueeze(src, [0])
    return op.ScatterElements(self, index, src, axis=dim)


@onnx_impl(aten.scatter.value)
def aten_scatter_value(
    op: TranslationContext,
    self: ir.Value,
    dim: int,  # we have to use int here because ScatterElements() will use this attribute
    index: ir.Value,
    value: float,
) -> ir.Value:
    """scatter.value(Tensor self, int dim, Tensor index, Scalar value) -> Tensor"""
    # Ensure value is a scalar tensor and expand it to match index shape
    if len(common_ops.require_shape(op, index)) == 0:
        index = op.Unsqueeze(index, [0])
    scalar_tensor = ir.tensor([value], dtype=self.dtype)
    src = op.ConstantOfShape(op.Shape(index), value=scalar_tensor)
    return op.ScatterElements(self, index, src, axis=dim)


@onnx_impl(aten.scatter_add.default)
def aten_scatter_add(
    op: TranslationContext,
    self: ir.Value,
    dim: int,  # we have to use int here because ScatterElements() will use this attribute
    index: ir.Value,
    src: ir.Value,
) -> ir.Value:
    """scatter_add(Tensor self, int dim, Tensor index, Tensor src) -> Tensor"""

    # PyTorch consumes only src's prefix bounded by index; ONNX requires equal shapes.
    rank = len(common_ops.require_shape(op, index))
    src = op.Slice(src, [0] * rank, op.Shape(index))
    return op.ScatterElements(self, index, src, axis=dim, reduction="add")


@onnx_impl(aten.masked_select.default)
def aten_masked_select(
    op: TranslationContext, self: ir.Value, mask: ir.Value
) -> ir.Value:
    """masked_select(Tensor self, Tensor mask) -> Tensor"""
    broadcast_shape = op.Shape(op.Where(mask, self, self))
    values = op.Reshape(op.Expand(self, broadcast_shape), [-1])
    condition = op.Reshape(op.Expand(mask, broadcast_shape), [-1])
    return op.Compress(values, condition, axis=0)


@onnx_impl(aten.scatter_reduce.two)
def aten_scatter_reduce(
    op: TranslationContext,
    self: ir.Value,
    dim: int,  # we have to use int here because ScatterElements() will use this attribute
    index: ir.Value,
    src: ir.Value,
    reduce: str,
    include_self: bool = True,
) -> ir.Value:
    """scatter_reduce.two(Tensor self, int dim, Tensor index, Tensor src, str reduce, *, bool include_self=True) -> Tensor"""
    builder = op.builder

    reduce_mode = {  # convert torch string name to onnx string name
        "mean": "none",  # 'mean' doesn't support in ONNX 1.14 definition
        "sum": "add",
        "prod": "mul",
        "amin": "min",
        "amax": "max",
    }
    if reduce not in reduce_mode:
        raise ValueError(
            f"Unknown scatter reduction {reduce!r}. Use sum, prod, amin, amax, or mean."
        )
    onnx_reduce = reduce_mode[reduce]
    dtype = src.dtype or self.dtype
    if dtype is None:
        raise ValueError(
            "scatter_reduce needs a known input dtype. Set the input IR tensor type."
        )

    self_is_scalar = len(common_ops.require_shape(op, self)) == 0
    index_rank = max(len(common_ops.require_shape(op, index)), 1)
    if self_is_scalar:  # assert (index_rank == 0 and rank_src == 0)
        neg_1 = op.constant([-1], dtype=ir.DataType.INT64)
        self = op.Reshape(self, neg_1)
        index = op.Reshape(index, neg_1)
        src = op.Reshape(src, neg_1)

    src = op.Slice(src, [0] * index_rank, op.Shape(index))
    if (
        reduce == "mean"
        and include_self
        and builder.opset >= 29
        and dtype.is_floating_point()
    ):
        result = op.ScatterElements(
            self,
            index,
            src,
            axis=dim,
            reduction="mean",
        )
        return op.Squeeze(result) if self_is_scalar else result
    if reduce == "mean":
        original = self
        zero = op.constant(0, dtype=dtype)
        one = op.constant(1, dtype=dtype)
        zeros = op.ConstantOfShape(
            op.Shape(self),
            value=ir.tensor([0], dtype=dtype),
        )
        ones = op.ConstantOfShape(
            op.Shape(src),
            value=ir.tensor([1], dtype=dtype),
        )
        counts = op.Add(zeros, one) if include_self else zeros
        if not include_self:
            updates_zero = op.Sub(ones, ones)
            self = op.ScatterElements(self, index, updates_zero, axis=dim)
        total = op.ScatterElements(self, index, src, axis=dim, reduction="add")
        counts = op.ScatterElements(counts, index, ones, axis=dim, reduction="add")
        divisor = op.Max(counts, one)
        mean = op.Div(total, divisor)
        if dtype.is_integer():
            remainder = op.Mod(total, divisor, fmod=0)
            round_down = op.And(
                op.Less(total, zero),
                op.Not(op.Equal(remainder, zero)),
            )
            mean = op.Sub(mean, op.cast_like(round_down, mean))
        result = op.Where(op.Equal(counts, zero), original, mean)
        return op.Squeeze(result) if self_is_scalar else result

    if not include_self:
        # onnx standard always assume the value from self is part of the reduction.
        # A first step is added to replace the impacted value by another one
        # chosen in a way that the results of the reduction is not changed
        # whether or not it takes part in it.
        # It is -inf if the reduction is max, inf for min, 0 for add, 1 for mul.
        # Mean is handled separately with explicit sums and counts.
        if onnx_reduce == "max":
            if (
                dtype
                in {
                    ir.DataType.FLOAT16,
                    ir.DataType.FLOAT,
                    ir.DataType.DOUBLE,
                }
                or dtype == ir.DataType.BFLOAT16
            ):
                value = ir.tensor([float("-inf")], dtype=dtype)
            elif dtype == ir.DataType.BOOL:
                value = ir.tensor([False], dtype=dtype)
            else:
                value = ir.tensor([np.iinfo(dtype.numpy()).min], dtype=dtype)
            reduction_init = "none"
        elif onnx_reduce == "min":
            if (
                dtype
                in {
                    ir.DataType.FLOAT16,
                    ir.DataType.FLOAT,
                    ir.DataType.DOUBLE,
                }
                or dtype == ir.DataType.BFLOAT16
            ):
                value = ir.tensor([float("inf")], dtype=dtype)
            elif dtype == ir.DataType.BOOL:
                value = ir.tensor([True], dtype=dtype)
            else:
                value = ir.tensor([np.iinfo(dtype.numpy()).max], dtype=dtype)
            reduction_init = "none"
        elif onnx_reduce == "add":
            value = ir.tensor([0], dtype=dtype)
            reduction_init = "none"
        elif onnx_reduce == "mul":
            value = ir.tensor([1], dtype=dtype)
            reduction_init = "none"
        else:
            value = ir.tensor([0], dtype=dtype)
            reduction_init = "none"

        cst = op.ConstantOfShape(op.Shape(src), value=value)
        self = op.ScatterElements(self, index, cst, axis=dim, reduction=reduction_init)

    result = op.ScatterElements(self, index, src, axis=dim, reduction=onnx_reduce)

    if self_is_scalar:
        result = op.Squeeze(result)
    return result


@onnx_impl(aten.select.int)
def aten_select(
    op: TranslationContext, self: ir.Value, dim: int, index: int
) -> ir.Value:
    """select(Tensor self, int dim, int index) -> Tensor"""

    return op.Gather(self, index, axis=dim)


@onnx_impl(aten.select_scatter.default)
def aten_select_scatter(
    op: TranslationContext, self: ir.Value, src: ir.Value, dim: int, index: int
) -> ir.Value:
    """select_scatter(Tensor self, Tensor src, int dim, int index) -> Tensor"""

    # Change src rank to self rank according to dim
    # e.g. if self is [2,3,4], src is [2,4], dim=1, then update is [2,1,4]
    update = op.Unsqueeze(src, [dim])
    # Change index rank to the same as 'update' [2,1,4]
    indices = op.Expand(index, op.Shape(update))
    return op.ScatterElements(self, indices, update, axis=dim, reduction="none")


@onnx_impl(aten.slice.Tensor, complex=True)
def aten_slice_complex(
    op: TranslationContext,
    self: ir.Value,
    dim: int = 0,
    start: ir.Value | None = None,
    end: ir.Value | None = None,
    step: ir.Value | None = None,
) -> ir.Value:
    """slice.Tensor(Tensor(a) self, int dim=0, SymInt? start=None, SymInt? end=None, SymInt step=1) -> Tensor(a)"""
    if dim < 0:
        # Account for the complex dimension in ONNX
        dim = len(common_ops.require_shape(op, self)) + dim - 1
    return aten_slice(op, self, dim, start, end, step)


@onnx_impl(aten.slice.Tensor)
def aten_slice(
    op: TranslationContext,
    self: ir.Value,
    dim: int = 0,
    start: ir.Value | None = None,
    end: ir.Value | None = None,
    step: ir.Value | None = None,
) -> ir.Value:
    """slice.Tensor(Tensor(a) self, int dim=0, SymInt? start=None, SymInt? end=None, SymInt step=1) -> Tensor(a)"""

    # TODO: using OptionalHasElement() to check start/end value
    if start is not None:
        start = op.Cast(start, to=ir.DataType.INT64)
        start = op.Reshape(start, op.constant([-1], dtype=ir.DataType.INT64))
    else:
        start = op.constant([0], dtype=ir.DataType.INT64)

    if end is not None:
        end = op.Cast(end, to=ir.DataType.INT64)
        end = op.Reshape(end, op.constant([-1], dtype=ir.DataType.INT64))
    else:
        end = op.constant([_INT64_MAX], dtype=ir.DataType.INT64)

    dim = op.Cast(dim, to=ir.DataType.INT64)
    dim = op.Reshape(dim, op.constant([-1], dtype=ir.DataType.INT64))

    if step is not None:
        step = op.Cast(step, to=ir.DataType.INT64)
        step = op.Reshape(step, op.constant([-1], dtype=ir.DataType.INT64))
    else:
        step = op.constant([1], dtype=ir.DataType.INT64)

    return op.Slice(self, start, end, dim, step)


@onnx_impl(aten.slice_scatter.default)
def aten_slice_scatter(
    op: TranslationContext,
    self: ir.Value,
    src: ir.Value,
    dim: int = 0,
    start: ir.Value | None = None,
    end: ir.Value | None = None,
    step: ir.Value | int = 1,
) -> ir.Value:
    """slice_scatter(Tensor self, Tensor src, int dim=0, SymInt? start=None, SymInt? end=None, SymInt step=1) -> Tensor"""

    # 'start' and 'end' are optional (aten schema: SymInt? start=None, SymInt? end=None).
    # When absent, default start to 0 and end to _INT64_MAX (a full slice), mirroring aten_slice.
    # Try torch sample to get more information:
    # https://pytorch.org/docs/master/generated/torch.slice_scatter.html?highlight=slice_scatter#torch.slice_scatter
    # Take (torch.zeros(8, 8), torch.ones(2, 8), 0, 6, 64, 1) as example:
    # Step 1: get 1D tensor from 0 to dim_size-1, then Slice it using start, end and step.
    # We cannot use Range(start, end, step) directly as start or end may out of range.
    # For the example, the output of this step is Slice([0, ..., 7], 6, 64, 1) = [6, 7]

    # Scatter ND
    zero = op.constant([0], dtype=ir.DataType.INT64)
    self_shape = op.Shape(self)
    dim_shape = op.Gather(self_shape, dim, axis=0)
    index_base = op.Range(0, dim_shape, 1)
    start_index = zero if start is None else op.Unsqueeze(start, zero)
    end_index = (
        op.constant([_INT64_MAX], dtype=ir.DataType.INT64)
        if end is None
        else op.Unsqueeze(end, zero)
    )
    index_base = op.Slice(
        index_base,
        start_index,
        end_index,
        zero,
        op.Unsqueeze(step, zero),
    )
    index_base = op.Unsqueeze(index_base, [-1])

    # Use trace only to construct the perm attribute in Transpose
    dims = None
    if dim != 0:
        src_rank = len(src.shape)  # type: ignore[attr-defined]

        if src_rank != 0:
            # Python code, change when onnxscript supports this
            dims = list(range(src_rank))
            dims[0], dims[dim] = dims[dim], dims[0]
            # Python code ends

            src = op.Transpose(src, perm=dims)
            self = op.Transpose(self, perm=dims)

    output = op.ScatterND(self, index_base, src)
    if dims is not None:
        output = op.Transpose(output, perm=dims)
    return output


@onnx_impl((aten.sort.default, aten.sort.stable))
def aten_sort(
    op: TranslationContext,
    self: ir.Value,
    dim: int = -1,
    descending: bool = False,
    stable: bool = False,
) -> tuple[ir.Value, ir.Value]:
    """sort(Tensor self, int dim=-1, bool descending=False, bool stable=False) -> (Tensor values, Tensor indices)"""

    self_is_scalar = len(common_ops.require_shape(op, self)) == 0
    if self_is_scalar:
        return op.Identity(self), op.constant(0, dtype=ir.DataType.INT64)
    shape = op.Shape(self)
    dim_size = op.Gather(shape, dim, axis=0)
    dim_size = op.Reshape(dim_size, op.constant([1], dtype=ir.DataType.INT64))
    # TopK excludes BOOL in every supported ONNX schema. Sorting 0/1 integers
    # preserves Boolean order; indices remain INT64 and values regain BOOL.
    boolean = common_ops.require_dtype(op, self) == ir.DataType.BOOL
    sortable = op.Cast(self, to=ir.DataType.INT64) if boolean else self
    values, indices = op.TopK(
        sortable, dim_size, axis=dim, largest=descending, sorted=True
    )
    if boolean:
        values = op.Cast(values, to=ir.DataType.BOOL)
    return values, indices


@onnx_impl(aten.squeeze.default)
def aten_squeeze(op: TranslationContext, self: ir.Value) -> ir.Value:
    """squeeze(Tensor(a) self) -> Tensor(a)"""

    return op.Squeeze(self)


@onnx_impl(aten.squeeze.dim)
def aten_squeeze_dim(op: TranslationContext, self: ir.Value, dim: int) -> ir.Value:
    shape = common_ops.require_shape(op, self)
    if len(shape) == 0:
        return op.Identity(self)
    axis = dim % len(shape)
    size = shape[axis]
    if isinstance(size, int):
        return op.Squeeze(self, [dim]) if size == 1 else op.Identity(self)

    # PyTorch leaves a nonunit dimension unchanged; ONNX Squeeze would reject it.
    then_graph = ir.Graph([], [], nodes=[], name=f"squeeze_axis_{axis}")
    then_op = TranslationContext(op.builder.subgraph(then_graph))
    common_ops.finish_subgraph(then_op, then_graph, [then_op.Squeeze(self, [axis])])
    else_graph = ir.Graph([], [], nodes=[], name=f"keep_axis_{axis}")
    else_op = TranslationContext(op.builder.subgraph(else_graph))
    common_ops.finish_subgraph(else_op, else_graph, [else_op.Identity(self)])
    return op.builder.node(
        "If",
        [op.Equal(op.Gather(op.Shape(self), axis), 1)],
        attributes={"then_branch": then_graph, "else_branch": else_graph},
        output_types=[self.type],
    )[0]


@onnx_impl(aten.squeeze.dim, complex=True)
def aten_squeeze_dim_complex(
    op: TranslationContext, self: ir.Value, dim: int
) -> ir.Value:
    if dim < 0:
        # Account for the complex dimension in ONNX
        dim = dim - 1

    if len(common_ops.require_shape(op, self)) == 1:
        # The single dimension is the complex dimension
        return op.Identity(self)
    return aten_squeeze_dim(op, self, dim)


@onnx_impl(aten.sum.default)
def aten_sum(op: TranslationContext, self: ir.Value, dtype: int = -1) -> ir.Value:
    """sum(Tensor self, *, ScalarType? dtype=None) -> Tensor"""
    dtype, result_dtype = _promotion.reduction_dtypes(
        op, self, dtype, integral_to_long=True
    )
    self_is_scalar = len(common_ops.require_shape(op, self)) == 0
    if dtype != -1 and dtype is not None:
        self = op.Cast(self, to=dtype)
    elif (
        common_ops.require_dtype(op, self).is_integer()
        or self.dtype == ir.DataType.BOOL
    ):
        self = op.Cast(self, to=ir.DataType.INT64)
    result = op.Identity(self) if self_is_scalar else op.ReduceSum(self, keepdims=False)
    if dtype != -1 and dtype is not None:
        result = op.Cast(result, to=dtype)
    return _promotion.reduction_result(op, result, result_dtype)


@onnx_impl(aten.sum.default, complex=True)
def aten_sum_complex(
    op: TranslationContext, self: ir.Value, dtype: int = -1
) -> ir.Value:
    """sum(Tensor self, *, ScalarType? dtype=None) -> Tensor"""
    if len(common_ops.require_shape(op, self)) == 1:
        result = op.Identity(self)
    else:
        rank = len(common_ops.require_shape(op, self)) - 1
        dim = op.constant(list(range(rank)), dtype=ir.DataType.INT64)
        result = op.ReduceSum(self, dim, keepdims=False)
    if dtype != -1 and dtype is not None:
        raise NotImplementedError(
            "support for the dtype argument is not implemented for complex tensors"
        )
    return result


@onnx_impl(aten.sum.dim_IntList)
def aten_sum_dim_IntList(
    op: TranslationContext,
    self: ir.Value,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    dtype: int = -1,
) -> ir.Value:
    """sum.dim_IntList(Tensor self, int[1]? dim, bool keepdim=False, *, ScalarType? dtype=None) -> Tensor"""
    dtype, result_dtype = _promotion.reduction_dtypes(
        op, self, dtype, integral_to_long=True
    )
    self_is_scalar = len(common_ops.require_shape(op, self)) == 0
    if dtype != -1 and dtype is not None:
        self = op.Cast(self, to=dtype)
    elif (
        common_ops.require_dtype(op, self).is_integer()
        or self.dtype == ir.DataType.BOOL
    ):
        self = op.Cast(self, to=ir.DataType.INT64)
    if self_is_scalar:
        result = op.Identity(self)
    elif dim is None or (isinstance(dim, Sequence) and len(dim) == 0):
        result = op.ReduceSum(self, keepdims=keepdim)
    else:
        dims = [dim] if isinstance(dim, int) else dim
        axes = common_ops.constant(op, dims, dtype=ir.DataType.INT64)
        result = op.ReduceSum(self, axes, keepdims=keepdim)

    if dtype != -1 and dtype is not None:
        result = op.Cast(result, to=dtype)

    return _promotion.reduction_result(op, result, result_dtype)


@onnx_impl(aten.sum.dim_IntList, complex=True)
def aten_sum_dim_IntList_complex(
    op: TranslationContext,
    self: ir.Value,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    dtype: int = -1,
) -> ir.Value:
    """sum.dim_IntList(Tensor self, int[1]? dim, bool keepdim=False, *, ScalarType? dtype=None) -> Tensor"""
    if len(common_ops.require_shape(op, self)) == 1:
        result = op.Identity(self)
    elif dim is None or (isinstance(dim, Sequence) and len(dim) == 0):
        rank = len(common_ops.require_shape(op, self)) - 1
        axes = op.constant(list(range(rank)), dtype=ir.DataType.INT64)
        result = op.ReduceSum(self, axes, keepdims=keepdim)
    else:
        dims = [dim] if isinstance(dim, int) else dim
        axes = [d - 1 if d < 0 else d for d in dims]
        result = op.ReduceSum(self, axes, keepdims=keepdim)

    if dtype != -1 and dtype is not None:
        raise NotImplementedError

    return result


@onnx_impl(aten.sym_size.int)
def aten_sym_size(op: TranslationContext, self: ir.Value, dim: int = 0) -> ir.Value:
    """sym_size.int(Tensor self, int dim) -> SymInt"""
    return op.Gather(op.Shape(self), dim, axis=0)


@onnx_impl(aten.sym_storage_offset.default)
def aten_sym_storage_offset(
    op: TranslationContext, self: ir.Value, dim: int = 0
) -> ir.Value:
    """sym_storage_offset(Tensor self, int dim) -> SymInt"""
    # storage offset is not used in onnx world.
    # the output of this function is not used.
    return op.constant(0, dtype=ir.DataType.INT64)


@onnx_impl(aten.t.default)
def aten_t(op: TranslationContext, self: ir.Value) -> ir.Value:
    """t(Tensor(a) self) -> Tensor(a)"""

    rank = len(common_ops.require_shape(op, self))
    return op.Transpose(self, perm=[1, 0]) if rank == 2 else self


@onnx_impl(aten.t.default, complex=True)
def aten_t_complex(op: TranslationContext, self: ir.Value) -> ir.Value:
    """t(Tensor(a) self) -> Tensor(a)"""

    rank = len(common_ops.require_shape(op, self)) - 1
    return op.Transpose(self, perm=[1, 0, 2]) if rank == 2 else op.Identity(self)


@onnx_impl(aten.topk.default)
def aten_topk(
    op: TranslationContext,
    self: ir.Value,
    k: int | ir.Value,
    dim: int = -1,
    largest: bool = True,
    sorted: bool = True,
) -> tuple[ir.Value, ir.Value]:
    """topk(Tensor self, int k, int dim=-1, bool largest=True, bool sorted=True) -> (Tensor values, Tensor indices)"""

    # We do not handle scalar inputs for topk
    k_value = (
        op.Reshape(op.Cast(k, to=ir.DataType.INT64), [1])
        if isinstance(k, ir.Value)
        else [k]
    )
    values, indices = op.TopK(self, k_value, axis=dim, largest=largest, sorted=sorted)
    return values, indices


@onnx_impl(aten.transpose.int)
def aten_transpose(
    op: TranslationContext, self: ir.Value, dim0: int, dim1: int
) -> ir.Value:
    """transpose.int(Tensor(a) self, int dim0, int dim1) -> Tensor(a)"""

    # Use trace only to construct the prem attribute in Transpose
    self_rank = len(self.shape)  # type: ignore[attr-defined]

    if self_rank == 0:
        result = self
    else:
        # Python code, change when onnxscript supports this
        dims = list(range(self_rank))
        dims[dim0], dims[dim1] = dims[dim1], dims[dim0]
        # Python code ends

        result = op.Transpose(self, perm=dims)

    return result


@onnx_impl(aten.transpose.int, complex=True)
def aten_transpose_complex(
    op: TranslationContext, self: ir.Value, dim0: int, dim1: int
) -> ir.Value:
    """transpose.int(Tensor(a) self, int dim0, int dim1) -> Tensor(a)"""

    # Use trace only to construct the prem attribute in Transpose
    self_rank = len(self.shape)  # type: ignore[attr-defined]

    if self_rank == 0:
        result = self
    else:
        # Python code, change when onnxscript supports this
        # Handle when dim0 or dim1 is negative. ONNX uses the last axis to
        # represent to complex axis so we need to move the dim one axis toward the start.
        if dim0 < 0:
            dim0 = dim0 - 1
        if dim1 < 0:
            dim1 = dim1 - 1
        dims = list(range(self_rank))
        dims[dim0], dims[dim1] = dims[dim1], dims[dim0]
        # Python code ends

        result = op.Transpose(self, perm=dims)

    return result


@onnx_impl(aten.unflatten.int)
def aten_unflatten(
    op: TranslationContext, self: ir.Value, dim: int, sizes: Sequence[int | ir.Value]
) -> ir.Value:
    """unflatten(Tensor(a) self, int dim, SymInt[] sizes) -> Tensor(a)"""

    self_size = op.Shape(self)

    # PyTorch accepts negative dim as reversed counting
    self_rank = len(common_ops.require_shape(op, self))
    if dim < 0:
        dim = self_rank + dim

    head_start_idx = op.constant([0], dtype=ir.DataType.INT64)
    head_end_idx = op.Reshape(dim, op.constant([1], dtype=ir.DataType.INT64))
    head_part_rank = op.Slice(self_size, head_start_idx, head_end_idx)

    tail_start_idx = op.Reshape(dim + 1, op.constant([1], dtype=ir.DataType.INT64))
    tail_end_idx = op.constant([_INT64_MAX], dtype=ir.DataType.INT64)
    tail_part_rank = op.Slice(self_size, tail_start_idx, tail_end_idx)

    sizes = [
        op.Reshape(size, op.constant([1], dtype=ir.DataType.INT64)) for size in sizes
    ]

    # corner case 1: head part is None
    if dim == 0:
        final_shape = op.Concat(*sizes, tail_part_rank, axis=0)
    # corner case 2: tail part is None
    elif dim == self_rank - 1:
        final_shape = op.Concat(head_part_rank, *sizes, axis=0)
    else:
        final_shape = op.Concat(head_part_rank, *sizes, tail_part_rank, axis=0)
    return op.Reshape(self, final_shape, allowzero=True)


@onnx_impl(aten.unfold.default)
def aten_unfold(
    op: TranslationContext, self: ir.Value, dimension: int, size: int, step: int
) -> ir.Value:
    """unfold(Tensor(a) self, int dimension, int size, int step) -> Tensor(a)"""

    self_rank = len(common_ops.require_shape(op, self))
    if self_rank == 0:
        result = op.Unsqueeze(self, [0])
    else:
        # Handle negative dimension
        if dimension < 0:
            dimension = dimension + self_rank

        input_shape = op.Shape(self)
        # Range requires rank 0 (scalar) inputs, so squeeze the [1] shaped
        # Gather result down to a scalar.
        dim_size = op.Squeeze(
            op.Gather(
                input_shape,
                op.constant([dimension], dtype=ir.DataType.INT64),
            ),
            op.constant([0], dtype=ir.DataType.INT64),
        )

        # Create indices for each window
        window_starts = op.Range(0, op.Sub(dim_size, size - 1), step)

        # Create the base indices for one window
        window_indices = list(range(size))

        # Broadcast to create all indices
        starts_expanded = op.Unsqueeze(window_starts, [1])  # [num_windows, 1]
        indices_expanded = op.Unsqueeze(window_indices, [0])  # [1, size]
        all_indices = op.Add(starts_expanded, indices_expanded)  # [num_windows, size]

        # Gather along the specified dimension
        result = op.Gather(self, all_indices, axis=dimension)

        # The result shape is now [..., num_windows, size, ...] with num_windows at position 'dimension'.
        # We need to move the size dimension to the end:
        #   Current shape: [..., num_windows, size, ...]
        #   Target shape:  [..., num_windows, ..., size]

        # Move the size dimension (at position dimension+1) to the end
        # perm need to be list[int], so have to be generated in trace_only mode
        perm = list(range(self_rank + 1))
        perm.append(perm.pop(dimension + 1))

        result = op.Transpose(result, perm=perm)

    return result


@onnx_impl(aten.unsqueeze.default)
def aten_unsqueeze(op: TranslationContext, self: ir.Value, dim: int) -> ir.Value:
    """unsqueeze(Tensor(a) self, int dim) -> Tensor(a)"""

    return op.Unsqueeze(self, [dim])


@onnx_impl(aten.unsqueeze.default, complex=True)
def aten_unsqueeze_complex(
    op: TranslationContext, self: ir.Value, dim: int
) -> ir.Value:
    """unsqueeze(Tensor(a) self, int dim) -> Tensor(a)"""

    if dim < 0:
        # Account for the complex dimension in ONNX
        dim = dim - 1
    return op.Unsqueeze(self, [dim])


@onnx_impl((aten.view.default, aten._unsafe_view.default))
def aten_view(
    op: TranslationContext, self: ir.Value, size: Sequence[int | ir.Value]
) -> ir.Value:
    """view(Tensor(a) self, SymInt[] size) -> Tensor(a)"""

    target_size = common_ops.merge_dims(op, size)
    return op.Reshape(self, target_size, allowzero=True)


@onnx_impl((aten.view.default, aten._unsafe_view.default), complex=True)
def aten_view_complex(
    op: TranslationContext, self: ir.Value, size: Sequence[int | ir.Value]
) -> ir.Value:
    """view(Tensor(a) self, SymInt[] size) -> Tensor(a)"""

    complex_size = common_ops.merge_dims(op, [*size, 2])
    return op.Reshape(self, complex_size, allowzero=True)


@onnx_impl(aten.view_as.default)
def aten_view_as(op: TranslationContext, self: ir.Value, other: ir.Value) -> ir.Value:
    """view_as(Tensor(a) self, Tensor other) -> Tensor(a)"""

    size = op.Shape(other)
    return op.Reshape(self, size, allowzero=True)


@onnx_impl(aten.view_as_complex.default)
def aten_view_as_complex(op: TranslationContext, self: ir.Value) -> ir.Value:
    """view_as_complex(Tensor(a) self) -> Tensor(a)"""

    # We always operate on the real representation of a complex number in torchlib
    # So this is a no-op
    return op.Identity(self)


@onnx_impl(aten.view_as_complex_copy.default)
def aten_view_as_complex_copy(op: TranslationContext, self: ir.Value) -> ir.Value:
    """view_as_complex_copy(Tensor self) -> Tensor"""

    # We always operate on the real representation of a complex number in torchlib
    # So this is a no-op
    return op.Identity(self)


@onnx_impl(aten.view_as_real.default, complex=True)
def aten_view_as_real(op: TranslationContext, self: ir.Value) -> ir.Value:
    """view_as_real(Tensor(a) self) -> Tensor(a)"""

    # We always operate on the real representation of a complex number in torchlib
    # So this is a no-op
    return op.Identity(self)


@onnx_impl(aten.view_as_real_copy.default, complex=True)
def aten_view_as_real_copy(op: TranslationContext, self: ir.Value) -> ir.Value:
    """view_as_real_copy(Tensor self) -> Tensor"""

    # We always operate on the real representation of a complex number in torchlib
    # So this is a no-op
    return op.Identity(self)


@onnx_impl(aten.view_copy.default)
def aten_view_copy(
    op: TranslationContext, self: ir.Value, size: Sequence[int | ir.Value]
) -> ir.Value:
    """view_copy(Tensor self, SymInt[] size) -> Tensor"""

    target_size = common_ops.merge_dims(op, size)
    return op.Reshape(self, target_size)


@onnx_impl(
    (aten.where.Scalar, aten.where.ScalarSelf, aten.where.ScalarOther, aten.where.self)
)
def aten_where(
    op: TranslationContext, condition: ir.Value, self: ir.Value, other: ir.Value
) -> ir.Value:
    """where.self(Tensor condition, Tensor self, Tensor other) -> Tensor"""
    self, other = _promotion.promote(op, self, other)

    return op.Where(condition, self, other)


@onnx_impl(aten.as_strided.default)
def aten_as_strided(
    op: TranslationContext,
    self: ir.Value,
    size: Sequence[int | ir.Value],
    stride: Sequence[int | ir.Value],
    storage_offset: ir.Value | int | None = None,
) -> ir.Value:
    """as_strided(Tensor(a) self, SymInt[] size, SymInt[] stride, SymInt? storage_offset=None) -> Tensor(a)"""

    # torch.as_strided produces a view of `self`'s underlying linear storage
    # with the requested `size` (the output shape) and `stride` (the step, in
    # elements of storage, taken along each output dimension), starting at
    # `storage_offset` elements into the storage. For an output element at
    # position (i_0, ..., i_{n-1}) the element read from storage lives at the flat
    # index storage_offset + sum_d i_d * stride[d]. So if we flatten `self` to 1-D
    # and gather it with a tensor of those flat indices shaped like the output, we
    # reproduce the view as a single Gather. This avoids the hard-to-fold loop of
    # the previous implementation.
    storage, base_offset, _ = _as_strided_storage(op, self)
    offset = base_offset if storage_offset is None else storage_offset
    shape = common_ops.require_shape(op, self)
    static_size = [value for value in size if isinstance(value, int)]
    static_stride = [value for value in stride if isinstance(value, int)]
    static_shape = [value for value in shape if isinstance(value, int)]
    if (
        isinstance(offset, int)
        and len(static_size) == len(size)
        and len(static_stride) == len(stride)
        and len(static_shape) == len(shape)
        and all(value > 0 for value in static_size)
    ):
        end = offset + sum(
            (length - 1) * step
            for length, step in zip(static_size, static_stride, strict=True)
        )
        if offset < base_offset or end >= base_offset + math.prod(static_shape):
            raise NotImplementedError(
                "as_strided reads storage outside the visible ONNX input. "
                "Pass the complete backing tensor and construct the view inside the model."
            )
    indices = _as_strided_indices(op, size, stride, offset)
    if base_offset:
        indices = op.Sub(indices, base_offset)
    self_flatten = op.Reshape(storage, [-1])
    return op.Gather(self_flatten, indices)


def _as_strided_indices(
    op: TranslationContext,
    size: Sequence[int | ir.Value],
    stride: Sequence[int | ir.Value],
    storage_offset: ir.Value | int | None,
) -> ir.Value:
    """Storage indices shared by strided reads and functional writes."""
    rank = len(size)
    # A missing storage_offset means "start at the beginning of the storage".
    if storage_offset is None:
        storage_offset = 0

    static_size = [s for s in size if isinstance(s, int)]
    static_stride = [s for s in stride if isinstance(s, int)]
    static_inputs = (
        len(static_size) == len(size)
        and len(static_stride) == len(stride)
        and isinstance(storage_offset, int)
    )
    static_index_count = math.prod(static_size) if static_inputs else None
    if (
        static_index_count is not None
        and static_index_count <= _AS_STRIDED_STATIC_INDEX_SIZE_LIMIT
    ):
        # Static fast path: every size/stride/offset is known at trace time, so we
        # compute the full index tensor with NumPy and emit it as a single
        # constant that downstream passes can fold trivially.
        # Start from the storage_offset; the per-dimension contributions are added in.
        indices = np.array(storage_offset, dtype=np.int64)
        for dim, (dim_size, dim_stride) in enumerate(
            zip(static_size, static_stride, strict=False)
        ):
            # Contribution of dimension `dim`: index i_dim contributes i_dim * stride[dim].
            add_value = np.arange(dim_size, dtype=np.int64) * dim_stride
            # Reshape that 1-D contribution so it broadcasts along `dim` only
            # (length dim_size at position `dim`, length 1 everywhere else), which
            # lets the running sum build the full n-D index grid.
            broadcast_shape = [1] * rank
            broadcast_shape[dim] = dim_size
            indices = indices + add_value.reshape(broadcast_shape)
        indices = op.Constant(value=ir.tensor(indices))
    else:
        # Build runtime indices when a SymInt is dynamic or a static index tensor
        # would exceed the optimizer's default folded-output size limit. The loop
        # is unrolled at trace time because rank is static, so no Loop/Scan is emitted.
        zero = op.constant(0, dtype=ir.DataType.INT64)
        one = op.constant(1, dtype=ir.DataType.INT64)
        # `scalar_shape` reshapes a value to a 0-D scalar (shape []).
        scalar_shape = op.Constant(value=ir.tensor(np.array([], dtype=np.int64)))
        # Start the running index from storage_offset as an INT64 scalar; SymInt
        # runtime values are assumed to be INT64.
        indices = op.Reshape(storage_offset, scalar_shape)
        for dim in range(rank):
            # Reshape this dimension's size and stride to INT64 scalars.
            dim_size = op.Reshape(size[dim], scalar_shape)
            dim_stride = op.Reshape(stride[dim], scalar_shape)
            # add_value = arange(dim_size) * dim_stride, a 1-D tensor of length dim_size
            # holding the storage offsets contributed by index 0..dim_size-1 along `dim`.
            add_value = op.Mul(op.Range(zero, dim_size, one), dim_stride)
            # Insert singleton axes everywhere except `dim` so this 1-D contribution
            # broadcasts along dimension `dim` only when added to the running index,
            # matching the NumPy `reshape(broadcast_shape)` in the static path.
            unsqueeze_axes = [axis for axis in range(rank) if axis != dim]
            if unsqueeze_axes:
                add_value = op.Unsqueeze(
                    add_value,
                    op.constant(unsqueeze_axes, dtype=ir.DataType.INT64),
                )
            indices = op.Add(indices, add_value)

    return indices


def _as_strided_storage(
    op: TranslationContext, self: ir.Value
) -> tuple[ir.Value, int, list[int] | None]:
    """Recover the visible dense storage order from captured tensor metadata."""
    producer = self.producer()
    node = self.meta.get("node")
    if node is None and producer is not None:
        node = producer.meta.get("node")
    tensor = node.meta.get("val") if node is not None else None
    permutation = None
    base_offset = 0
    if isinstance(tensor, torch.Tensor):
        base_offset = tensor.storage_offset()
        if not isinstance(base_offset, int):
            raise NotImplementedError(
                "as_strided requires a static base storage offset. Make the input contiguous before exporting."
            )
        if not tensor.is_contiguous():
            strides = tensor.stride()
            if not all(isinstance(step, int) for step in strides):
                raise NotImplementedError(
                    "as_strided requires a known dense storage order. Make the input contiguous before exporting."
                )
            permutation = sorted(
                range(tensor.ndim), key=lambda axis: strides[axis], reverse=True
            )
            if not tensor.permute(permutation).is_contiguous():
                raise NotImplementedError(
                    "as_strided cannot recover storage holes from an ONNX tensor input. "
                    "Pass the complete backing tensor and construct the view inside the model, "
                    "or make the input contiguous before applying as_strided."
                )
    # ONNX tensors store logical values. A dense permutation makes flattening
    # follow storage order; subtract the base offset because storage preceding
    # the visible input is not part of its ONNX value.
    storage = op.Transpose(self, perm=permutation) if permutation is not None else self
    return storage, base_offset, permutation


@onnx_impl((aten.as_strided_scatter.default, prims.as_strided_scatter.default))
def aten_as_strided_scatter(
    op: TranslationContext,
    self: ir.Value,
    src: ir.Value,
    size: Sequence[int | ir.Value],
    stride: Sequence[int | ir.Value],
    storage_offset: ir.Value | int | None = None,
) -> ir.Value:
    """Functional strided writes into a dense base, without materializing storage holes."""
    storage, base_offset, permutation = _as_strided_storage(op, self)
    offset = base_offset if storage_offset is None else storage_offset
    indices = _as_strided_indices(op, size, stride, offset)
    if base_offset:
        indices = op.Sub(indices, base_offset)
    indices = op.Reshape(indices, [-1])
    # A dense input may expose only a slice of its backing storage. Writes
    # outside that visible interval do not affect the returned logical tensor;
    # in particular, negative relative indices must not wrap as ONNX indices do.
    visible = op.And(op.GreaterOrEqual(indices, 0), op.Less(indices, op.Size(storage)))
    result = op.ScatterElements(
        op.Reshape(storage, [-1]),
        op.Compress(indices, visible, axis=0),
        op.Compress(op.Reshape(src, [-1]), visible, axis=0),
        axis=0,
    )
    result = op.Reshape(result, op.Shape(storage), allowzero=1)
    if permutation is not None:
        result = op.Transpose(
            result, perm=[permutation.index(axis) for axis in range(len(permutation))]
        )
    return result


@onnx_impl((aten.diagonal.default, aten.diagonal_copy.default))
def aten_diagonal(
    op: TranslationContext,
    self: ir.Value,
    offset: int = 0,
    dim1: int = 0,
    dim2: int = 1,
) -> ir.Value:
    """diagonal(Tensor(a) self, int offset=0, int dim1=0, int dim2=1) -> Tensor(a)"""

    is_bool = self.dtype == ir.DataType.BOOL

    # perm is used to transpose the tensor to make dim1 and dim2 as the last 2 dims
    # [0,1,2] -> [2,0,1] when dim1=0 and dim2=1
    # [0,1,2] -> [1,0,2] when dim1=0 and dim2=2
    # [0,1,2] -> [0,1,2] when dim1=1 and dim2=2
    if dim1 < 0:
        dim1 = dim1 + len(common_ops.require_shape(op, self))
    if dim2 < 0:
        dim2 = dim2 + len(common_ops.require_shape(op, self))

    self_rank = len(common_ops.require_shape(op, self))
    perm = list(range(self_rank))
    perm.remove(dim1)
    perm.remove(dim2)
    perm.append(dim1)
    perm.append(dim2)

    # If rank=2, then axes=[0]; if rank=3, then axes=[1]
    # This is because computing diagonal sum is on dim2 after transpose by perm
    axes = [self_rank - 2]

    neg_1 = op.constant([-1], dtype=ir.DataType.INT64)
    dim1_size = op.Reshape(
        op.Gather(op.Shape(self), dim1),
        neg_1,
    )  # row
    dim2_size = op.Reshape(
        op.Gather(op.Shape(self), dim2),
        neg_1,
    )  # col
    mask_shape = op.Concat(dim1_size, dim2_size, axis=0)
    mask = op.EyeLike(
        op.ConstantOfShape(mask_shape),
        k=offset,
        output_types=[ir.TensorType(ir.DataType.FLOAT)],
    )

    if is_bool:
        self_int = op.Cast(self, to=ir.DataType.INT64)
        mask_int = op.Cast(mask, to=ir.DataType.INT64)
        self_int_t = op.Transpose(self_int, perm=perm)
        result = op.Mul(self_int_t, mask_int)
    else:
        mask = op.cast_like(mask, self)
        self_t = op.Transpose(self, perm=perm)
        result = op.Mul(self_t, mask)
    result = op.ReduceSum(result, axes, keepdims=False)
    # min(row, col)
    min_dim_size = op.Min(dim1_size, dim2_size)
    # take 2 tensors as example:
    # one is 3x5 in size, min_dim_size = 3, dim1_size = 3
    # the other is 5x3 in size, min_dim_size = 3, dim1_size = 5
    # 3 rows x 5 cols     5 rows x 3 cols
    # offset  diagonal    offset  diagonal
    # ----------------    ----------------
    # -4      0           -6      0
    # -3      0           -5      0
    # -2      1           -4      1
    # -1      2           -3      2
    # 0       3           -2      3
    # 1       3           -1      3
    # 2       3           0       3
    # 3       2           1       2
    # 4       1           2       1
    # 5       0           3       0
    # 6       0           4       0

    # From above table, we can get the logic below
    offset_val = op.constant([offset], dtype=ir.DataType.INT64)
    if offset < 0:
        # row + offset
        length = op.Add(dim1_size, offset_val)
        start = op.constant([0], dtype=ir.DataType.INT64)
    else:  # offset >= 0
        # col - offset
        length = op.Sub(dim2_size, offset_val)
        start = offset_val

    # max(min(length, min(row, col)), 0)
    length = op.Max(
        op.Min(length, min_dim_size),
        op.constant([0], dtype=ir.DataType.INT64),
    )
    end = op.Add(start, length)
    result = op.Slice(result, start, end, axes)

    if is_bool:
        result = op.Cast(result, to=ir.DataType.BOOL)

    return result


@onnx_impl((aten.index_put.default, aten._unsafe_index_put.default))
def aten_index_put(
    op: TranslationContext,
    self: ir.Value,
    indices: Sequence[ir.Value | None],
    values: ir.Value,
    accumulate: bool = False,
) -> ir.Value:
    """index_put(Tensor self, Tensor?[] indices, Tensor values, bool accumulate=False) -> Tensor

    See implementation of `torch.onnx.symbolic_opset11.index_put
    <https://github.com/pytorch/pytorch/blob/main/torch/onnx/symbolic_opset11.py#L212>`_.
    """
    if any(index is not None and index.dtype == ir.DataType.BOOL for index in indices):
        return _aten_index_put_bool(op, self, indices, values, accumulate)

    # Ensure the number of indices matches the tensor rank by appending trailing Nones.
    self_rank = len(common_ops.require_shape(op, self))
    if len(indices) < self_rank:
        indices = list(indices) + [None] * (self_rank - len(indices))

    # The behavior of the op is dependent on whether there are advanced indices (i.e., non-scalar tensors)
    # and whether these advanced indices are contiguous.

    # Identify advanced indices.
    def is_advanced_index(op: TranslationContext, index):
        # Note: In this function, the index is assumed to be either None or an int64 Tensor.
        return index is not None

    advanced_indices: list[int] = []
    none_indices: list[int] = []
    num_advanced_indices = 0
    num_none_indices = 0

    for i, index in enumerate(indices):
        if is_advanced_index(op, index):
            advanced_indices.append(i)
            num_advanced_indices += 1
        elif index is None:
            none_indices.append(i)
            num_none_indices += 1
        else:
            raise ValueError(f"Unhandled index at position {i}: {index}")

    self_shape = op.Shape(self)
    if num_advanced_indices == 0:
        return op.Expand(values, self_shape)

    # More than one advanced index may require broadcasting of index values
    if num_advanced_indices > 1:
        # Check for special case where all advanced indices have same shape.
        # But need to ensure none of the shapes have None as a dimension, which
        # will invalidate equality-based check.
        first_shape = common_ops.require_shape(op, indices[advanced_indices[0]])

        def same_shape(op: TranslationContext, other_shape: ir.Shape | None) -> bool:
            return (
                first_shape is not None
                and other_shape is not None
                and not any(d is None for d in first_shape)
                and not any(d is None for d in other_shape)
                and other_shape == first_shape
            )

        all_same_shape = all(
            same_shape(op, common_ops.require_shape(op, indices[i]))
            for i in advanced_indices
        )
        if not all_same_shape:
            # Broadcast advanced indices to a common shape.
            advanced_index_rank = max(
                len(common_ops.require_shape(op, indices[i])) for i in advanced_indices
            )
            shapes = []
            for i in advanced_indices:
                index = indices[i]
                index_rank = len(common_ops.require_shape(op, index))
                index_shape = op.Shape(index)
                if index_rank < advanced_index_rank:
                    padding = op.constant(
                        [1 for _ in range(advanced_index_rank - index_rank)],
                        dtype=ir.DataType.INT64,
                    )
                    index_shape = op.Concat(padding, index_shape, axis=0)
                shapes.append(index_shape)
            advanced_indices_shape = op.Max(*shapes)
            indices = [
                op.Expand(index, advanced_indices_shape)
                if is_advanced_index(op, index)
                else index
                for index in indices
            ]
        else:
            advanced_indices_shape = op.Shape(indices[advanced_indices[0]])
            advanced_index_rank = len(
                common_ops.require_shape(op, indices[advanced_indices[0]])
            )
    else:
        advanced_indices_shape = op.Shape(indices[advanced_indices[0]])
        advanced_index_rank = len(
            common_ops.require_shape(op, indices[advanced_indices[0]])
        )

    # ONNX ScatterND supports only the case where all advanced indices appear first,
    # followed by None indices. So, we need to transpose self and values so that the
    # advanced indices appear first, and then transpose the result back to original
    # order at the end.

    none_indices_constant = op.constant(none_indices, dtype=ir.DataType.INT64)
    none_indices_shape = op.Gather(self_shape, none_indices_constant, axis=0)
    target_shape = op.Concat(advanced_indices_shape, none_indices_shape, axis=0)
    target_rank = advanced_index_rank + num_none_indices

    # Generate indices tensor required by ONNX ScatterND by unsqueezing an extra dimension and
    # concatenating all advanced indices along this new dimension.
    minus_one = op.constant([-1], dtype=ir.DataType.INT64)
    advanced_index_values = [
        op.Unsqueeze(indices[i], minus_one) for i in advanced_indices
    ]
    onnx_index = op.Concat(*advanced_index_values, axis=-1)

    # Check if advanced indices are contiguous:
    contiguous = not (
        advanced_indices
        and advanced_indices[-1] - advanced_indices[0] + 1 != len(advanced_indices)
    )

    # Bring advanced indices to front:
    perm = advanced_indices + none_indices
    transposed = op.Transpose(self, perm=perm)

    # Expand values to match target shape:
    # First, transpose values if necessary to match advanced indices order!
    if contiguous:
        # values may need to be transposed before expanding to target shape
        num_padded_dims = target_rank - len(common_ops.require_shape(op, values))
        if num_padded_dims > 0:
            unsqueezed_dims = op.constant(
                list(range(num_padded_dims)), dtype=ir.DataType.INT64
            )
            values = op.Unsqueeze(values, unsqueezed_dims)
        initial_none_index_positions = list(range(advanced_indices[0]))
        advanced_index_replacement_positions = list(
            range(advanced_indices[0], advanced_indices[0] + advanced_index_rank)
        )
        final_none_index_positions = list(
            range(advanced_indices[0] + advanced_index_rank, target_rank)
        )
        values_perm = (
            advanced_index_replacement_positions
            + initial_none_index_positions
            + final_none_index_positions
        )
        values = op.Transpose(values, perm=values_perm)

    expanded_values = op.Expand(values, target_shape)

    updated = op.ScatterND(
        transposed,
        onnx_index,
        expanded_values,
        reduction="add" if accumulate else None,
    )

    # Inverse transpose to restore original dimension order:

    inverse_perm = [0] * self_rank
    for i, p in enumerate(perm):
        inverse_perm[p] = i
    result = op.Transpose(updated, perm=inverse_perm)
    return result


def _aten_index_put_bool(
    op: TranslationContext,
    self: ir.Value,
    indices: Sequence[ir.Value | None],
    values: ir.Value,
    accumulate: bool = False,
) -> ir.Value:
    """index_put(Tensor self, Tensor?[] indices, Tensor values, bool accumulate=False) -> Tensor"""

    bool_mask = indices[0]
    if len(indices) > 1:
        if any(index is None for index in indices):
            raise NotImplementedError(
                "Boolean index_put with multiple indices does not support None indices."
            )

        selected_positions = []
        minus_one = op.constant([-1], dtype=ir.DataType.INT64)
        for index in indices:
            if (
                index is None
                or index.dtype != ir.DataType.BOOL
                or len(common_ops.require_shape(op, index)) != 1
            ):
                raise NotImplementedError(
                    "Boolean index_put with multiple indices supports only 1-D boolean masks."
                )
            positions = op.Reshape(
                op.Transpose(op.NonZero(index), perm=[1, 0]),
                minus_one,
            )
            selected_positions.append(positions)
        broadcast_shape = _shape_of_broadcast_tensors(op, *selected_positions)
        advanced_indices = [
            op.Unsqueeze(op.Expand(positions, broadcast_shape), minus_one)
            for positions in selected_positions
        ]
        onnx_index = op.Concat(*advanced_indices, axis=-1)
        target_shape = op.Concat(
            broadcast_shape,
            op.Slice(
                op.Shape(self),
                [len(indices)],
                [len(common_ops.require_shape(op, self))],
                [0],
            ),
            axis=0,
        )
        expanded_values = op.Expand(values, target_shape)
        return op.ScatterND(
            self,
            onnx_index,
            expanded_values,
            reduction="add" if accumulate else None,
        )

    if bool_mask is None or bool_mask.dtype != ir.DataType.BOOL:
        raise NotImplementedError(
            "Boolean index_put expects a boolean mask as the first index."
        )

    neg_1 = op.constant([-1], dtype=ir.DataType.INT64)
    self_rank = len(common_ops.require_shape(op, self))
    mask_rank = len(common_ops.require_shape(op, bool_mask))

    # Expand a lower-rank mask (e.g. a row mask) across the trailing dimensions of self
    # so it selects whole slices, then collect the coordinates of every selected element.
    # NonZero returns them in row-major order.
    expanded_mask = bool_mask
    for _ in range(self_rank - mask_rank):
        expanded_mask = op.Unsqueeze(expanded_mask, neg_1)
    expanded_mask = op.Expand(expanded_mask, op.Shape(self))
    # Scalar replacement needs no NonZero coordinates or ScatterND updates.
    # Keep the general selection-shape path below for non-scalar values.
    if (
        not accumulate
        and values.shape is not None
        and all(isinstance(dim, int) for dim in values.shape)
        and math.prod(values.shape) == 1
    ):
        return aten_masked_fill(op, self, expanded_mask, op.Reshape(values, []))
    if (
        not accumulate
        and 0 < mask_rank < self_rank
        and values.shape is not None
        and len(values.shape) <= self_rank - mask_rank + 1
    ):
        return _aten_index_put_bool_rows(op, self, bool_mask, expanded_mask, values)
    selected_indices = op.Transpose(op.NonZero(expanded_mask), perm=[1, 0])

    # Broadcast ``values`` to the selection shape ``[num_true, *self.shape[mask_rank:]]``
    # and flatten it to one update per selected element. This keeps scalar and
    # broadcastable ``values`` working, matching ``self[mask] = values`` semantics.
    num_true = op.ReduceSum(
        op.Cast(op.Reshape(bool_mask, neg_1), to=ir.DataType.INT64),
        keepdims=1,
    )
    trailing_shape = op.Slice(op.Shape(self), [mask_rank], [self_rank], [0])
    selection_shape = op.Concat(num_true, trailing_shape, axis=0)
    flat_values = op.Reshape(op.Expand(values, selection_shape), neg_1)

    return op.ScatterND(
        self,
        selected_indices,
        flat_values,
        reduction="add" if accumulate else None,
    )


def _aten_index_put_bool_rows(
    op: TranslationContext,
    self: ir.Value,
    mask: ir.Value,
    expanded_mask: ir.Value,
    values: ir.Value,
) -> ir.Value:
    """Gather selected rows without NonZero coordinates or data-sized buffers."""
    self_rank = len(common_ops.require_shape(op, self))
    mask_rank = len(common_ops.require_shape(op, mask))
    value_rank = len(common_ops.require_shape(op, values))
    row_rank = self_rank - mask_rank + 1
    rows = values
    if value_rank < row_rank:
        shape = op.Concat(
            op.constant([1] * (row_rank - value_rank), dtype=ir.DataType.INT64),
            op.Shape(values),
            axis=0,
        )
        rows = op.Reshape(values, shape, allowzero=1)
    flat_mask = op.Reshape(mask, [-1])
    mask_size = op.Shape(flat_mask)
    row_count = op.Shape(rows, start=0, end=1)
    positions = op.CumSum(op.Cast(flat_mask, to=ir.DataType.INT64), 0)
    positions = op.Where(
        op.Equal(row_count, 1), op.constant(1, dtype=ir.DataType.INT64), positions
    )
    positions = op.Where(flat_mask, positions, op.constant(0, dtype=ir.DataType.INT64))
    prefix_end = op.Min(row_count, mask_size)
    prefix = op.Slice(rows, [0], prefix_end, [0])
    # No dummy payload is allocated when the mask itself is empty. Otherwise
    # false entries select row zero, even when there are zero update rows.
    sentinel_rows = op.Cast(op.Greater(mask_size, 0), to=ir.DataType.INT64)
    sentinel_shape = op.Concat(sentinel_rows, op.Shape(rows, start=1), axis=0)
    sentinel = op.Expand(op.cast_like(0, values), sentinel_shape)
    gathered = op.Gather(op.Concat(sentinel, prefix, axis=0), positions, axis=0)
    target = op.Concat(mask_size, op.Shape(self, start=mask_rank), axis=0)
    updates = op.Reshape(op.Expand(gathered, target), op.Shape(self), allowzero=1)
    return aten_masked_fill(op, self, expanded_mask, updates)


def aten_std(op: TranslationContext, self: ir.Value, unbiased: bool = True) -> ir.Value:
    """std(Tensor self, bool unbiased=True) -> Tensor"""
    var = _aten_var_onnx(op, self, correction=float(unbiased), keepdim=False)
    return op.Sqrt(var)


def aten_std_dim(
    op: TranslationContext,
    self: ir.Value,
    dim: Sequence[int],
    unbiased: bool = True,
    keepdim: bool = False,
) -> ir.Value:
    """std.dim(Tensor self, int[1]? dim, bool unbiased=True, bool keepdim=False) -> Tensor"""

    var = _aten_var_dim_onnx(
        op, self, dims=dim, correction=float(unbiased), keepdim=keepdim
    )
    return op.Sqrt(var)


def aten_std_correction(
    op: TranslationContext,
    self: ir.Value,
    dim: int | Sequence[int] | None = None,
    correction: float | None = None,
    keepdim: bool = False,
) -> ir.Value:
    """std.correction(Tensor self, int[1]? dim=None, *, Scalar? correction=None, bool keepdim=False) -> Tensor"""

    if correction is None:
        correction = 1.0

    if dim is None:
        var = _aten_var_onnx(op, self, correction=correction, keepdim=keepdim)
    else:
        var = _aten_var_dim_onnx(
            op,
            self,
            dims=[dim] if isinstance(dim, int) else dim,
            correction=correction,
            keepdim=keepdim,
        )
    return op.Sqrt(var)


def aten_std_mean(
    op: TranslationContext, self: ir.Value, unbiased: bool = True
) -> tuple[ir.Value, ir.Value]:
    """std_mean(Tensor self, bool unbiased=True) -> (Tensor, Tensor)"""

    # Assume bool(True) and int(1) are same in ONNX, so pass "unbiased" directly as "correction"
    # If not this case, should be explicitly set correction value according to unbiased value
    var, mean = _aten_var_mean_onnx(op, self, correction=float(unbiased), keepdim=False)
    return op.Sqrt(var), mean


def aten_std_mean_dim(
    op: TranslationContext,
    self: ir.Value,
    dim: Sequence[int],
    unbiased: bool = True,
    keepdim: bool = False,
) -> tuple[ir.Value, ir.Value]:
    """std_mean.dim(Tensor self, int[1]? dim, bool unbiased=True, bool keepdim=False) -> (Tensor, Tensor)"""

    # Although dim is Optional in signature, but we assume it must have value for this overload
    # Assert(dim is not None)
    var, mean = _aten_var_mean_dim_onnx(
        op, self, dims=dim, correction=float(unbiased), keepdim=keepdim
    )
    return op.Sqrt(var), mean


def aten_std_mean_correction(
    op: TranslationContext,
    self: ir.Value,
    dim: int | Sequence[int] | None = None,
    correction: float | None = None,
    keepdim: bool = False,
) -> tuple[ir.Value, ir.Value]:
    """std_mean.correction(Tensor self, int[1]? dim=None, *, Scalar? correction=None, bool keepdim=False) -> (Tensor, Tensor)"""

    if correction is None:
        correction = 1.0

    if dim is None:
        var, mean = _aten_var_mean_onnx(
            op, self, correction=correction, keepdim=keepdim
        )
    else:
        var, mean = _aten_var_mean_dim_onnx(
            op,
            self,
            dims=[dim] if isinstance(dim, int) else dim,
            correction=correction,
            keepdim=keepdim,
        )
    return op.Sqrt(var), mean


def aten_var(op: TranslationContext, self: ir.Value, unbiased: bool = True) -> ir.Value:
    """var(Tensor self, bool unbiased=True) -> Tensor"""

    # Assume bool(True) and int(1) are same in ONNX, so pass "unbiased" directly as "correction"
    # If not this case, should be explicitly set correction value according to unbiased value
    return _aten_var_onnx(op, self, correction=float(unbiased), keepdim=False)


def aten_var_dim(
    op: TranslationContext,
    self: ir.Value,
    dim: Sequence[int],
    unbiased: bool = True,
    keepdim: bool = False,
) -> ir.Value:
    """var(Tensor self, int[1]? dim, bool unbiased=True, bool keepdim=False) -> Tensor"""

    return _aten_var_dim_onnx(
        op, self, dims=dim, correction=float(unbiased), keepdim=keepdim
    )


def aten_var_correction(
    op: TranslationContext,
    self: ir.Value,
    dim: int | Sequence[int] | None = None,
    correction: float | None = None,
    keepdim: bool = False,
) -> ir.Value:
    """var.correction(Tensor self, int[1]? dim=None, *, Scalar? correction=None, bool keepdim=False) -> Tensor"""

    if correction is None:
        correction = 1.0

    if dim is None:
        var = _aten_var_onnx(op, self, correction=correction, keepdim=keepdim)
    else:
        var = _aten_var_dim_onnx(
            op,
            self,
            dims=[dim] if isinstance(dim, int) else dim,
            correction=correction,
            keepdim=keepdim,
        )
    return var


def _aten_var_onnx(
    op: TranslationContext, self: ir.Value, correction: float, keepdim: bool = False
) -> ir.Value:
    mean = op.ReduceMean(self, keepdims=keepdim)
    sub_mean = op.Sub(self, mean)
    sqr_mean = op.Mul(sub_mean, sub_mean)
    var = op.ReduceMean(sqr_mean, keepdims=keepdim)
    # Adjust var according to correction value
    if correction > 0.0:
        self_shape = op.Shape(self)
        numel_float = op.cast_like(op.ReduceProd(self_shape, keepdims=False), self)
        mul = op.Mul(var, numel_float)
        sub = op.Sub(numel_float, op.cast_like(correction, self))
        var = op.Div(mul, sub)

    return var


def _aten_var_dim_onnx(
    op: TranslationContext,
    self: ir.Value,
    dims: Sequence[int],
    correction: float,
    keepdim: bool = False,
) -> ir.Value:
    dims = op.Reshape(
        common_ops.merge_dims(op, dims),
        op.constant([-1], dtype=ir.DataType.INT64),
    )
    # Computer mean and var
    sub_mean = op.Sub(self, op.ReduceMean(self, dims, keepdims=True))
    sqr_mean = op.Mul(sub_mean, sub_mean)
    var = op.ReduceMean(sqr_mean, dims, keepdims=keepdim)
    # Adjust var according to correction value
    if correction > 0.0:
        self_shape = op.Shape(self)
        dim_size = op.Gather(self_shape, dims, axis=0)
        numel_float = op.cast_like(op.ReduceProd(dim_size, keepdims=False), self)
        mul = op.Mul(var, numel_float)
        sub = op.Sub(numel_float, op.cast_like(correction, self))
        var = op.Div(mul, sub)

    return var


def aten_var_mean(
    op: TranslationContext, self: ir.Value, unbiased: bool = True
) -> tuple[ir.Value, ir.Value]:
    """var_mean(Tensor self, bool unbiased=True) -> (Tensor, Tensor)"""

    # Assume bool(True) and int(1) are same in ONNX, so pass "unbiased" directly as "correction"
    # If not this case, should be explicitly set correction value according to unbiased value
    return _aten_var_mean_onnx(op, self, correction=float(unbiased), keepdim=False)


def aten_var_mean_dim(
    op: TranslationContext,
    self: ir.Value,
    dim: Sequence[int],
    unbiased: bool = True,
    keepdim: bool = False,
) -> tuple[ir.Value, ir.Value]:
    """var_mean.dim(Tensor self, int[1]? dim, bool unbiased=True, bool keepdim=False) -> (Tensor, Tensor)"""

    # Although dim is Optional in signature, but we assume it must have value for this overload
    # Assert(dim is not None)
    return _aten_var_mean_dim_onnx(
        op, self, dims=dim, correction=float(unbiased), keepdim=keepdim
    )


def aten_var_mean_correction(
    op: TranslationContext,
    self: ir.Value,
    dim: int | Sequence[int] | None = None,
    correction: float | None = None,
    keepdim: bool = False,
) -> tuple[ir.Value, ir.Value]:
    """var_mean.correction(Tensor self, int[1]? dim=None, *, Scalar? correction=None, bool keepdim=False) -> (Tensor, Tensor)"""

    if correction is None:
        correction = 1.0

    if dim is None:
        var, mean = _aten_var_mean_onnx(
            op, self, correction=correction, keepdim=keepdim
        )
    else:
        var, mean = _aten_var_mean_dim_onnx(
            op,
            self,
            dims=[dim] if isinstance(dim, int) else dim,
            correction=correction,
            keepdim=keepdim,
        )
    return var, mean


def _aten_var_mean_onnx(
    op: TranslationContext,
    self: ir.Value,
    correction: float = 1.0,
    keepdim: bool = False,
) -> tuple[ir.Value, ir.Value]:
    # Compute mean and var
    mean = op.ReduceMean(self, keepdims=keepdim)
    sub_mean = op.Sub(self, mean)
    sqr_mean = op.Mul(sub_mean, sub_mean)
    var = op.ReduceMean(sqr_mean, keepdims=keepdim)
    # Adjust var according to correction value
    if correction > 0.0:
        self_shape = op.Shape(self)
        numel_float = op.cast_like(op.ReduceProd(self_shape, keepdims=False), self)
        mul = op.Mul(var, numel_float)
        sub = op.Sub(numel_float, op.cast_like(correction, self))
        var = op.Div(mul, sub)

    return var, mean


def _aten_var_mean_dim_onnx(
    op: TranslationContext,
    self: ir.Value,
    dims: Sequence[int],
    correction: float,
    keepdim: bool = False,
) -> tuple[ir.Value, ir.Value]:
    dims = op.Reshape(
        common_ops.merge_dims(op, dims),
        op.constant([-1], dtype=ir.DataType.INT64),
    )
    # Computer mean and var
    mean = op.ReduceMean(self, dims, keepdims=keepdim)
    sub_mean = op.Sub(self, op.ReduceMean(self, dims, keepdims=True))
    sqr_mean = op.Mul(sub_mean, sub_mean)
    var = op.ReduceMean(sqr_mean, dims, keepdims=keepdim)
    # Adjust var according to correction value
    if correction > 0.0:
        self_shape = op.Shape(self)
        dim_size = op.Gather(self_shape, dims, axis=0)
        numel_float = op.cast_like(op.ReduceProd(dim_size, keepdims=False), self)
        mul = op.Mul(var, numel_float)
        sub = op.Sub(numel_float, op.cast_like(correction, self))
        var = op.Div(mul, sub)

    return var, mean


@onnx_impl(aten.exp.default, complex=True)
def aten_exp_complex(op: TranslationContext, self: ir.Value) -> ir.Value:
    """Complex exp via Euler's formula over packed real/imaginary values."""
    real, imag = op.Gather(self, 0, axis=-1), op.Gather(self, 1, axis=-1)
    magnitude = op.Exp(real)
    real = op.Unsqueeze(op.Mul(magnitude, op.Cos(imag)), [-1])
    imag = op.Unsqueeze(op.Mul(magnitude, op.Sin(imag)), [-1])
    return op.Concat(real, imag, axis=-1)
