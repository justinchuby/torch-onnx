# Copyright: PyTorch contributors. See LICENSE-PYTORCH.
"""Helper-driven regressions from e2c2673d00500d268fcb1cc63fa7cc3173876505.

Removed in 6dca9f63bc4975ac323044a440c2c7e5f8512408. Original helpers
and comments are retained. The historical LessModel typo is corrected.
"""

import pytest
import torch
from _common.export_checks import _compare, _Function
from _common.runtime import RecoveredRuntimeHarness


@pytest.mark.parametrize("optimize", [False, True])
def test_empty_mean_keeps_native_graph_and_reference_nan(optimize):
    # pytorch/pytorch#208431: ORT 1.32 returns zero, unlike the ONNX reference.
    import onnx
    from onnx.reference import ReferenceEvaluator

    import torch_onnx

    x = torch.empty(0, 3)
    model = _Function(lambda x: x.mean(0)).eval()
    program = torch_onnx.export(
        model, (x,), opset_version=18, optimize=optimize, verbose=False
    )
    try:
        onnx.checker.check_model(program.model_proto, full_check=True)
        assert any(node.op_type == "ReduceMean" for node in program.model.graph)
        actual = ReferenceEvaluator(program.model_proto).run(
            None, {program.model.graph.inputs[0].name: x.numpy()}
        )[0]
        torch.testing.assert_close(torch.from_numpy(actual), model(x), equal_nan=True)
    finally:
        program.release()


class TestRecoveredHelpers(RecoveredRuntimeHarness):
    def _test_reduced_ops(self, op):
        class ReducedOpModule(torch.nn.Module):
            def forward(self, input):
                return op(input, dim=-1)

        if op != torch.mean:  # torch.mean only supports float types
            x = torch.randint(10, (4, 4), dtype=torch.uint8)
            self.run_test(ReducedOpModule(), x)

            x = torch.randint(10, (4, 4), dtype=torch.int8)
            self.run_test(ReducedOpModule(), x)

            x = torch.randint(10, (4, 4), dtype=torch.int16)
            self.run_test(ReducedOpModule(), x)

            x = torch.randint(10, (4, 4), dtype=torch.int32)
            self.run_test(ReducedOpModule(), x)

            x = torch.randint(10, (4, 4), dtype=torch.int64)
            self.run_test(ReducedOpModule(), x)

        # The historical suite excluded double mean/prod and half prod.
        # Current PyTorch and ORT support all three floating-point combinations.
        x = torch.randn(4, 5, dtype=torch.double)
        self.run_test(ReducedOpModule(), x)

        x = torch.randn(4, 4, dtype=torch.half)
        # Half prod can differ by one ULP with PyTorch's CPU accumulation.
        self.run_test(ReducedOpModule(), x, atol=1e-5 if op is torch.prod else 1e-7)

        x = torch.randn(4, 5, dtype=torch.float)
        self.run_test(ReducedOpModule(), x)

    def test_reduced_sum(self):
        return self._test_reduced_ops(op=torch.sum)

    def test_reduced_mean(self):
        return self._test_reduced_ops(op=torch.mean)

    def test_reduced_prod(self):
        return self._test_reduced_ops(op=torch.prod)

    def _test_compare_ops(self, model, num_inputs):
        x_float = torch.randn(1, 2, 3, 4, requires_grad=True)
        x_int = torch.randint(10, (3, 4), dtype=torch.int32)
        if num_inputs > 1:
            y_float = torch.randn(1, 2, 3, 4, requires_grad=True)
            y_int = torch.randint(10, (3, 4), dtype=torch.int32)
            self.run_test(model, (x_float, y_float))
            self.run_test(model, (x_float, y_int))
            self.run_test(model, (x_int, y_float))
            self.run_test(model, (x_int, y_int))
        else:
            self.run_test(model, x_float)
            self.run_test(model, x_int)

    def test_eq(self):
        class EqualModel(torch.nn.Module):
            def forward(self, input, other):
                return input == other

        self._test_compare_ops(EqualModel(), 2)

    def test_gt(self):
        class GreaterModel(torch.nn.Module):
            def forward(self, input, other):
                return input > other

        self._test_compare_ops(GreaterModel(), 2)

    def test_ge(self):
        class GreaterOrEqualModel(torch.nn.Module):
            def forward(self, input, other):
                return input >= other

        self._test_compare_ops(GreaterOrEqualModel(), 2)

    def test_gt_scalar(self):
        class GreaterModel(torch.nn.Module):
            def forward(self, input):
                return input > 1

        self._test_compare_ops(GreaterModel(), 1)

    def test_ge_scalar(self):
        class GreaterOrEqualModel(torch.nn.Module):
            def forward(self, input):
                return input >= 1

        self._test_compare_ops(GreaterOrEqualModel(), 1)

    def test_lt(self):
        class LessModel(torch.nn.Module):
            def forward(self, input, other):
                return input < other

        self._test_compare_ops(LessModel(), 2)

    def test_le(self):
        class LessOrEqualModel(torch.nn.Module):
            def forward(self, input, other):
                return input <= other

        self._test_compare_ops(LessOrEqualModel(), 2)

    def test_lt_scalar(self):
        class LessModel(torch.nn.Module):
            def forward(self, input):
                return input < 1

        self._test_compare_ops(LessModel(), 1)

    def test_le_scalar(self):
        class LessOrEqualModel(torch.nn.Module):
            def forward(self, input):
                return input <= 1

        self._test_compare_ops(LessOrEqualModel(), 1)


@pytest.mark.parametrize("operation", [torch.amax, torch.amin, torch.max, torch.min])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bool])
def test_full_reduction_default_dim(operation, dtype):
    # pytorch/pytorch#207667 and #206829.
    x = torch.tensor([[0, 1, 0], [1, 0, 0]], dtype=dtype)
    _compare(operation, (x,))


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


@pytest.mark.parametrize("operation", [torch.sum, torch.mean, torch.prod])
def test_empty_full_reduction_rank_is_scalar(operation):
    # pytorch/pytorch#207487 targets the retired frontend; verify the native path.
    # ORT 1.32 incorrectly returns zero for empty ReduceMean; the reference
    # evaluator preserves the ONNX NaN semantics and the scalar output rank.
    _compare(operation, (torch.empty(0, 4),), reference=operation is torch.mean)


@pytest.mark.parametrize("stable", [False, True])
def test_sort_explicit_stable_overload(stable):
    # pytorch/pytorch#206989.
    _compare(
        lambda x: torch.sort(x, stable=stable),
        (torch.tensor([2.0, 1.0, 2.0, -1.0, 1.0]),),
    )
