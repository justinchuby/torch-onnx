# Owner(s): ["module: onnx"]
"""PyTorch-owned translations construct IR without ONNX Script evaluation."""

from __future__ import annotations

import contextlib
import operator
from unittest import mock

import numpy as np
import onnx
import onnx_ir as ir
import onnxscript
import onnxscript.evaluator
import torch
from onnx.reference import ReferenceEvaluator
from torch.testing._internal import common_utils
from torch.testing._internal.common_utils import HardwareClassification

import torch_onnx
from torch_onnx import (
    _core,
    _custom_translation,
    _ir_builder,
    _registration,
    _schemas,
)
from torch_onnx._torchlib import _torchlib_registry
from torch_onnx._torchlib.ops import (
    core,
    hop,
    nn,
    quantized_decomposed,
    symbolic,
    symops,
)


@contextlib.contextmanager
def no_script():
    with (
        mock.patch.object(
            _ir_builder,
            "current_builder",
            side_effect=AssertionError("ambient builder lookup"),
        ),
        mock.patch.object(
            onnxscript, "script", side_effect=AssertionError("script called")
        ),
        mock.patch.object(
            onnxscript,
            "TracedOnnxFunction",
            side_effect=AssertionError("tracing called"),
        ),
        mock.patch.object(
            onnxscript.evaluator,
            "default_as",
            side_effect=AssertionError("evaluator called"),
        ),
    ):
        yield


@common_utils.instantiate_parametrized_tests
class TestNativeTorchlib(common_utils.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def evaluate(self, function, tensors, *, opset=18, **kwargs):
        graph = ir.Graph([], [], nodes=[], name="native", opset_imports={"": opset})
        builder = _ir_builder.GraphBuilder(graph, opset=opset)
        op = _ir_builder.TranslationContext(builder)
        values = [
            ir.Value(
                name=f"input_{i}",
                shape=ir.Shape(tensor.shape),
                type=ir.TensorType(ir.DataType.from_numpy(tensor.dtype)),
            )
            for i, tensor in enumerate(tensors)
        ]
        graph.inputs.extend(values)
        with no_script():
            outputs = function(op, *values, **kwargs)
        if isinstance(outputs, ir.Value):
            outputs = (outputs,)
        graph.outputs.extend(outputs)
        model = ir.Model(graph, ir_version=10)
        model.functions.update(builder.functions)
        proto = ir.to_proto(model)
        # Schema inference fills intermediate shapes, not translation-time tensor casts.
        proto = onnx.shape_inference.infer_shapes(proto, strict_mode=True)
        onnx.checker.check_model(proto)
        return ReferenceEvaluator(proto).run(
            None, dict(zip((value.name for value in values), tensors, strict=False))
        )

    @common_utils.parametrize(
        "counts", [(1, 3), (3, 1), (0, 1), (1, 0), (0, 0), (2, 2)]
    )
    @common_utils.parametrize("accumulate", [False, True])
    def test_boolean_index_put_broadcast(self, counts, accumulate):
        data = torch.arange(32, dtype=torch.float32).reshape(4, 4, 2)
        rows = torch.arange(4) < counts[0]
        columns = torch.arange(4) < counts[1]
        updates = torch.tensor([1.0, -2.0])
        args = (data, rows, columns, updates)

        def translation(op, value, row_mask, column_mask, update):
            return core.aten_index_put(
                op, value, [row_mask, column_mask], update, accumulate
            )

        class Model(torch.nn.Module):
            def forward(self, value, row_mask, column_mask, update):
                return torch.index_put(
                    value, (row_mask, column_mask), update, accumulate=accumulate
                )

        expected = Model()(*args)
        actual = self.evaluate(translation, [arg.numpy() for arg in args])
        self.assertEqual(torch.from_numpy(actual[0]), expected)
        program = torch_onnx.export(Model().eval(), args, verbose=False)
        onnx.checker.check_model(program.model_proto, full_check=True)
        self.assertEqual(program(*args)[0], expected)

    def test_registration_is_native_and_preserves_metadata(self):
        with no_script():
            entries = _torchlib_registry.get_torchlib_ops()
        self.assertTrue(entries)
        for entry in entries:
            self.assertIsInstance(
                entry.onnx_function, _custom_translation.NativeTranslation
            )
            self.assertFalse(entry.is_custom)
            self.assertTrue(entry.skip_signature_inference)
            self.assertIs(entry.signature, entry.onnx_function.signature)
        abs_meta = next(entry for entry in entries if entry.fx_target is operator.abs)
        self.assertIsNone(abs_meta.signature)
        self.assertIs(abs_meta.onnx_function.function, core.aten_abs)

    def test_registration_does_not_infer_or_compile(self):
        def translation(op, x: ir.Value) -> ir.Value:
            return op.builder.call("Neg", x)[0]

        with (
            no_script(),
            mock.patch.object(
                _schemas,
                "op_signature_from_function",
                side_effect=AssertionError("inference called"),
            ),
            mock.patch.object(_torchlib_registry, "_registry", []),
        ):
            self.assertIs(
                _torchlib_registry.onnx_impl(operator.neg)(translation), translation
            )
            self.assertIsNone(_torchlib_registry.get_torchlib_ops()[0].signature)

    @common_utils.parametrize("complex_input", [False, True])
    def test_native_export_does_not_evaluate_script(self, complex_input):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x.abs()

        # External fallback registrations are still allowed to load their source library.
        _registration.ONNXRegistry.from_torchlib()
        x = torch.tensor([-3.0, 4.0])
        if complex_input:
            x = torch.complex(x, x.flip(0))
        with (
            no_script(),
            mock.patch.object(
                _core,
                "_call_legacy_translation",
                side_effect=AssertionError("legacy translation called"),
            ),
        ):
            program = torch_onnx.export(
                Model(), (x,), opset_version=20, optimize=False, verbose=False
            )
        input_data = torch.view_as_real(x) if complex_input else x
        result = ReferenceEvaluator(ir.to_proto(program.model)).run(
            None, {program.model.graph.inputs[0].name: input_data.numpy()}
        )[0]
        self.assertEqual(torch.from_numpy(result), x.abs())

    def test_symbolic_export_does_not_evaluate_script(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                y = torch.onnx.ops.symbolic(
                    "::Identity", (x,), dtype=x.dtype, shape=x.shape
                )
                return torch.onnx.ops.symbolic_multi_out(
                    "::Dropout",
                    (y,),
                    dtypes=(x.dtype, torch.bool),
                    shapes=(x.shape, x.shape),
                )

        _registration.ONNXRegistry.from_torchlib()
        x = torch.tensor([-3.0, 4.0])
        with (
            no_script(),
            mock.patch.object(
                _core,
                "_call_legacy_translation",
                side_effect=AssertionError("legacy translation called"),
            ),
        ):
            program = torch_onnx.export(
                Model(), (x,), opset_version=20, optimize=False, verbose=False
            )
        onnx.checker.check_model(ir.to_proto(program.model))
        self.assertEqual(
            [node.op_type for node in program.model.graph], ["Identity", "Dropout"]
        )
        self.assertEqual(len(program.model.graph.outputs), 2)

    @common_utils.parametrize("opset", [18, 20, 23])
    def test_abs_and_complex_abs(self, opset):
        x = np.array([-3.0, 0.0, 4.0], dtype=np.float32)
        self.assertEqual(self.evaluate(core.aten_abs, [x], opset=opset)[0], abs(x))
        complex_x = np.array([[-3.0, 4.0], [0.0, -2.0]], dtype=np.float32)
        self.assertEqual(
            self.evaluate(core.aten_abs_complex, [complex_x], opset=opset)[0],
            np.array([5.0, 2.0], dtype=np.float32),
        )

    def test_symbolic_scalar_and_sequence_operations(self):
        x = np.array(3, dtype=np.int64)
        y = np.array(7, dtype=np.int64)
        for function, expected in ((symops.sym_max, 7), (symops.sym_min, 3)):
            self.assertEqual(self.evaluate(function, [x, y])[0], np.array(expected))
        self.assertEqual(
            self.evaluate(symops.sym_float, [x])[0], np.array(3, dtype=np.float32)
        )
        self.assertEqual(
            self.evaluate(lambda op, a, b: symops.sym_sum(op, [a, b, a]), [x, y])[0],
            np.array(13),
        )
        self.assertEqual(
            self.evaluate(lambda op: symops.sym_sum(op, []), [])[0], np.array(0)
        )
        self.assertEqual(
            self.evaluate(lambda op, a: symops.sym_sum(op, [a]), [x])[0], x
        )
        self.assertEqual(
            self.evaluate(symops.sym_not, [np.array(True)])[0], np.array(False)
        )
        self.assertEqual(self.evaluate(symops.sym_ite, [np.array(True), x, y])[0], x)

    @common_utils.parametrize("opset", [20, 23])
    @common_utils.parametrize("approximate", ["none", "tanh"])
    def test_gelu(self, opset, approximate):
        x = np.linspace(-3, 3, 12, dtype=np.float32)
        result = self.evaluate(
            nn.aten_gelu_opset20, [x], opset=opset, approximate=approximate
        )[0]
        self.assertEqual(
            torch.from_numpy(result),
            torch.nn.functional.gelu(torch.from_numpy(x), approximate=approximate),
        )

    def test_group_norm(self):
        x = np.linspace(-3, 3, 48, dtype=np.float32).reshape(2, 4, 6)
        result = self.evaluate(nn.aten_group_norm, [x], opset=21, num_groups=2)[0]
        self.assertEqual(
            torch.from_numpy(result),
            torch.nn.functional.group_norm(torch.from_numpy(x), 2),
        )

    def test_rms_norm(self):
        x = np.linspace(-3, 3, 24, dtype=np.float32).reshape(2, 3, 4)
        result = self.evaluate(
            nn.aten_rms_norm, [x], opset=23, normalized_shape=[4], eps=1e-5
        )[0]
        self.assertEqual(
            torch.from_numpy(result),
            torch.nn.functional.rms_norm(torch.from_numpy(x), [4], eps=1e-5),
        )

    def test_attention(self):
        x = np.linspace(-1, 1, 24, dtype=np.float32).reshape(1, 2, 3, 4)
        result = self.evaluate(
            nn.aten_scaled_dot_product_attention_23, [x, x, x], opset=23
        )[0]
        self.assertEqual(
            torch.from_numpy(result),
            torch.nn.functional.scaled_dot_product_attention(
                *(torch.from_numpy(x) for _ in range(3))
            ),
        )

    @common_utils.parametrize("masked", [False, True])
    def test_attention_primitive_helpers(self, masked):
        x = np.linspace(-1, 1, 24, dtype=np.float32).reshape(1, 2, 3, 4)

        def attention(op, q, k, v):
            scale = nn._attention_scale(op, q)
            if masked:
                mask = nn._causal_attention_mask(op, q, k)
                return nn._aten_scaled_dot_product_attention_float_mask_onnx(
                    op, q, k, v, mask, scale, 0.0
                )
            return nn._aten_scaled_dot_product_attention_no_mask_onnx(
                op, q, k, v, scale, 0.0
            )

        result = self.evaluate(attention, [x, x, x], opset=23)[0]
        self.assertEqual(
            torch.from_numpy(result),
            torch.nn.functional.scaled_dot_product_attention(
                *(torch.from_numpy(x) for _ in range(3)), is_causal=masked
            ),
        )

    def test_attention_float_mask_all_neginf_row_zeros_output(self):
        q = np.array([[[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]]], dtype=np.float32)
        k = np.array([[[[2.0, 0.0], [0.0, 1.0]]]], dtype=np.float32)
        v = np.array([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=np.float32)
        mask = np.array(
            [[[[-np.inf, -np.inf], [np.nan, 0.0], [0.0, -np.inf]]]],
            dtype=np.float32,
        )

        def attention(op, query, key, value, attn_mask):
            scale = nn._attention_scale(op, query)
            return nn._aten_scaled_dot_product_attention_float_mask_onnx(
                op, query, key, value, attn_mask, scale, 0.0
            )

        result = self.evaluate(attention, [q, k, v, mask], opset=23)[0]
        expected = torch.nn.functional.scaled_dot_product_attention(
            torch.from_numpy(q),
            torch.from_numpy(k),
            torch.from_numpy(v),
            attn_mask=torch.from_numpy(mask),
        )
        torch.testing.assert_close(torch.from_numpy(result), expected, equal_nan=True)

    def test_narrow_negative_start(self):
        x = np.arange(12, dtype=np.float32).reshape(3, 4)
        for dim, start, length in [
            (0, -2, 2),
            (0, -1, 1),
            (0, -3, 3),
            (-1, -2, 2),
            (-2, -1, 1),
            (-1, -1, 0),
        ]:
            result = self.evaluate(
                core.aten_narrow,
                [
                    x,
                    np.array(dim, dtype=np.int64),
                    np.array(start, dtype=np.int64),
                    np.array(length, dtype=np.int64),
                ],
                opset=18,
            )[0]
            expected = torch.narrow(torch.from_numpy(x), dim, start, length)
            self.assertEqual(torch.from_numpy(result), expected)

    @common_utils.parametrize("parameter_shape", [(), (1,), (1, 1)])
    @common_utils.parametrize("overload", ["tensor", "tensor2"])
    def test_dequantize_per_tensor_reshapes_single_element_parameters(
        self, parameter_shape, overload
    ):
        x = torch.tensor([[-10, 0, 10], [20, -30, 40]], dtype=torch.int8)
        scale = torch.tensor(0.5, dtype=torch.float32).reshape(parameter_shape)
        zero_point = torch.tensor(2, dtype=torch.int64).reshape(parameter_shape)

        class Dequantize(torch.nn.Module):
            def forward(self, inp, s, zp):
                if overload == "tensor2":
                    return torch.ops.quantized_decomposed.dequantize_per_tensor.tensor2(
                        inp, s, zp, torch.tensor(-128), torch.tensor(127), torch.int8
                    )
                return torch.ops.quantized_decomposed.dequantize_per_tensor.tensor(
                    inp, s, zp, -128, 127, torch.int8
                )

        model = Dequantize().eval()
        expected = model(x, scale, zero_point)
        program = torch_onnx.export(
            model,
            (x, scale, zero_point),
            opset_version=21,
            optimize=False,
            verbose=False,
        )
        try:
            onnx.checker.check_model(program.model_proto, full_check=True)
            dq_nodes = [
                node
                for node in program.model.graph
                if node.op_type == "DequantizeLinear"
            ]
            self.assertEqual(len(dq_nodes), 1)
            self.assertEqual(dq_nodes[0].inputs[1].shape, ir.Shape([]))
            self.assertEqual(dq_nodes[0].inputs[2].shape, ir.Shape([]))
            if parameter_shape == ():
                self.assertFalse(
                    any(node.op_type == "Reshape" for node in program.model.graph)
                )
            self.assertEqual(program(x, scale, zero_point)[0], expected)
            self.assertEqual(program.call_reference(x, scale, zero_point)[0], expected)
        finally:
            program.release()

    @common_utils.parametrize(
        "dtype,quant_min,quant_max",
        [
            (ir.DataType.INT8, -8, 7),
            (ir.DataType.UINT8, 0, 255),
            (ir.DataType.INT32, -(2**31), 2**31 - 1),
        ],
    )
    def test_quantization(self, dtype, quant_min, quant_max):
        x = np.array([-100.0, -0.75, 0.0, 1.25, 100.0], dtype=np.float32)
        result = self.evaluate(
            quantized_decomposed.quantized_decomposed_quantize_per_tensor,
            [x],
            scale=0.5,
            zero_point=1,
            quant_min=quant_min,
            quant_max=quant_max,
            dtype=dtype,
        )[0]
        expected = np.clip(np.round(x / 0.5) + 1, quant_min, quant_max).astype(
            dtype.numpy()
        )
        self.assertEqual(result, expected)

    @common_utils.parametrize("input_dtype", [torch.float16, torch.float32])
    @common_utils.parametrize(
        "output_dtype,ir_dtype,zero_point,quant_min,quant_max",
        [
            (torch.int8, ir.DataType.INT8, 0, -128, 127),
            (torch.uint8, ir.DataType.UINT8, 128, 0, 255),
        ],
    )
    @common_utils.parametrize("parameter_shape", [None, (), (1, 1, 1)])
    def test_quantization_reciprocal_rounding(
        self,
        input_dtype,
        output_dtype,
        ir_dtype,
        zero_point,
        quant_min,
        quant_max,
        parameter_shape,
    ):
        grid = torch.arange(-20, 21, dtype=torch.float32) * 0.2
        x = (grid[:, None] + grid[None, :]).flatten().to(input_dtype)
        if parameter_shape is not None:
            scale = torch.tensor(0.4, dtype=torch.float32).reshape(parameter_shape)
            zero = torch.tensor(zero_point, dtype=torch.int64).reshape(parameter_shape)
            expected = torch.ops.quantized_decomposed.quantize_per_tensor.tensor(
                x, scale, zero, quant_min, quant_max, output_dtype
            )
            result = self.evaluate(
                quantized_decomposed.quantized_decomposed_quantize_per_tensor,
                [x.numpy(), scale.numpy(), zero.numpy()],
                quant_min=quant_min,
                quant_max=quant_max,
                dtype=ir_dtype,
            )[0]
        else:
            expected = torch.ops.quantized_decomposed.quantize_per_tensor.default(
                x, 0.4, zero_point, quant_min, quant_max, output_dtype
            )
            result = self.evaluate(
                quantized_decomposed.quantized_decomposed_quantize_per_tensor,
                [x.numpy()],
                scale=0.4,
                zero_point=zero_point,
                quant_min=quant_min,
                quant_max=quant_max,
                dtype=ir_dtype,
            )[0]
        self.assertEqual(result, expected.numpy(), rtol=0, atol=0)

        class Model(torch.nn.Module):
            def forward(self, *args):
                if parameter_shape is None:
                    return torch.ops.quantized_decomposed.quantize_per_tensor.default(
                        args[0], 0.4, zero_point, quant_min, quant_max, output_dtype
                    )
                return torch.ops.quantized_decomposed.quantize_per_tensor.tensor(
                    *args, quant_min, quant_max, output_dtype
                )

        args = (x,) if parameter_shape is None else (x, scale, zero)
        for options in ({"opset_version": 20}, {}):
            program = torch_onnx.export(Model().eval(), args, verbose=False, **options)
            try:
                onnx.checker.check_model(program.model_proto, full_check=True)
                # ORT 1.32 has no QuantizeLinear-28 kernel. Preserve ORT coverage
                # at 20 and check the default graph with ONNX reference.
                actual = program(*args) if options else program.call_reference(*args)
                torch.testing.assert_close(actual[0], expected, rtol=0, atol=0)
            finally:
                program.release()

    def test_per_channel_quantization(self):
        x = np.array([[-1.0, 0.0, 1.0], [-4.0, 0.0, 4.0]], dtype=np.float32)
        scales = np.array([0.5, 2.0], dtype=np.float32)
        zeros = np.array([0, 1], dtype=np.int64)
        for dtype in (ir.DataType.INT8, ir.DataType.INT32):
            result = self.evaluate(
                quantized_decomposed.quantized_decomposed_quantize_per_channel,
                [x, scales, zeros],
                axis=0,
                quant_min=-128,
                quant_max=127,
                dtype=dtype,
            )[0]
            self.assertEqual(
                result,
                (np.round(x / scales[:, None]) + zeros[:, None]).astype(dtype.numpy()),
            )

    @common_utils.parametrize("input_dtype", [torch.float16, torch.bfloat16])
    @common_utils.parametrize("scale_dtype", [torch.float32, torch.float64])
    @common_utils.parametrize("opset", [18, 21])
    def test_quantize_per_channel_half_input_preserves_scale_precision(
        self, input_dtype, scale_dtype, opset
    ):
        if input_dtype == torch.float16:
            # 1e-8 underflows to 0.0 in float16 if scales are narrowed to input.dtype.
            x = torch.tensor([[1e-6, -5e-7, 0.0], [1.0, -0.5, 0.25]], dtype=input_dtype)
            scales = torch.tensor([1e-8, 0.05], dtype=scale_dtype)
        else:
            # 0.251 loses mantissa precision in bfloat16 if scales are narrowed.
            x = torch.tensor(
                [[10.0, 20.0, 30.0], [30.0, -30.0, 15.0]], dtype=input_dtype
            )
            scales = torch.tensor([0.251, 0.301], dtype=scale_dtype)
        zeros = torch.tensor([0, 3], dtype=torch.int64)

        class Model(torch.nn.Module):
            def forward(self, inp, sc, zp):
                return torch.ops.quantized_decomposed.quantize_per_channel.default(
                    inp, sc, zp, 0, -128, 127, torch.int8
                )

        model = Model().eval()
        expected = model(x, scales, zeros)
        program = torch_onnx.export(
            model, (x, scales, zeros), opset_version=opset, verbose=False
        )
        try:
            onnx.checker.check_model(program.model_proto, full_check=True)
            self.assertEqual(program(x, scales, zeros)[0], expected)
            if opset >= 19:
                self.assertEqual(program.call_reference(x, scales, zeros)[0], expected)
        finally:
            program.release()

    def test_quantize_per_channel_float32_avoids_extra_input_or_scale_casts(self):
        x = torch.tensor([[-1.0, 0.0, 1.0], [-4.0, 0.0, 4.0]], dtype=torch.float32)
        scales = torch.tensor([0.5, 2.0], dtype=torch.float32)
        zeros = torch.tensor([0, 1], dtype=torch.int64)

        class Model(torch.nn.Module):
            def forward(self, inp, sc, zp):
                return torch.ops.quantized_decomposed.quantize_per_channel.default(
                    inp, sc, zp, 0, -128, 127, torch.int8
                )

        model = Model().eval()
        program = torch_onnx.export(
            model,
            (x, scales, zeros),
            opset_version=21,
            optimize=False,
            verbose=False,
        )
        try:
            onnx.checker.check_model(program.model_proto, full_check=True)
            ql_nodes = [
                node for node in program.model.graph if node.op_type == "QuantizeLinear"
            ]
            self.assertEqual(len(ql_nodes), 1)
            self.assertIs(ql_nodes[0].inputs[0], program.model.graph.inputs[0])
            self.assertIs(ql_nodes[0].inputs[1], program.model.graph.inputs[1])
            self.assertEqual(program(x, scales, zeros)[0], model(x, scales, zeros))
        finally:
            program.release()

    def test_symbolic_raw_metadata_and_optional_inputs(self):
        graph = ir.Graph([], [], nodes=[], name="symbolic")
        builder = _ir_builder.GraphBuilder(graph)
        op = _ir_builder.TranslationContext(builder)
        x = ir.Value(name="x", type=ir.TensorType(ir.DataType.FLOAT))
        with no_script():
            outputs = symbolic._call_symbolic_op(
                op,
                "Custom",
                "test.native",
                [x, None, x, None],
                {"count": 2},
                [ir.DataType.FLOAT, ir.DataType.INT64],
                3,
                {"key": "value"},
            )
        node = outputs[0].producer()
        self.assertEqual(list(node.inputs), [x, None, x])
        self.assertEqual(
            [out.dtype for out in outputs], [ir.DataType.FLOAT, ir.DataType.INT64]
        )
        self.assertEqual(node.metadata_props["key"], "value")
        self.assertEqual(graph.opset_imports["test.native"], 3)
        with no_script():
            no_outputs = symbolic._call_symbolic_op(
                op, "Sink", "test.native", [x], {}, [], 3, {"sink": "true"}
            )
        self.assertEqual(no_outputs, ())
        self.assertEqual(next(reversed(graph)).metadata_props["sink"], "true")

    @common_utils.parametrize("opset", [18, 19, 20, 21, 23])
    def test_opset_fallback(self, opset):
        registry = _registration.ONNXRegistry.from_torchlib(opset)
        gelu = registry.get_decomps(torch.ops.aten.gelu.default)
        self.assertTrue(gelu)
        self.assertEqual(
            isinstance(gelu[0].onnx_function, _custom_translation.NativeTranslation),
            True,
        )
        self.assertTrue(registry.get_decomps(torch.ops.aten.add.Tensor))
        abs_entries = registry.get_decomps(torch.ops.aten.abs.default)
        self.assertEqual(len(abs_entries), 2)
        self.assertEqual({entry.is_complex for entry in abs_entries}, {False, True})
        self.assertTrue(
            all(
                isinstance(entry.onnx_function, _custom_translation.NativeTranslation)
                for entry in abs_entries
            )
        )

    def test_higher_order_cond_captures(self):
        def identity_function(name):
            value = ir.Value(
                name=f"{name}_in",
                type=ir.TensorType(ir.DataType.FLOAT),
                shape=ir.Shape([2]),
            )
            graph = ir.Graph([value], [], nodes=[], name=name)
            builder = _ir_builder.GraphBuilder(graph)
            graph.outputs.extend(builder.call("Identity", value))
            return ir.Function("test.function", name, graph=graph, attributes=[])

        true_func, false_func = identity_function("true"), identity_function("false")
        graph = ir.Graph([], [], nodes=[], name="cond")
        builder = _ir_builder.GraphBuilder(graph)
        op = _ir_builder.TranslationContext(builder)
        x = ir.Value(
            name="x", type=ir.TensorType(ir.DataType.FLOAT), shape=ir.Shape([2])
        )
        cond = ir.Value(
            name="cond", type=ir.TensorType(ir.DataType.BOOL), shape=ir.Shape([])
        )
        graph.inputs.extend([cond, x])
        with no_script():
            outputs = hop.higher_order_cond(op, cond, true_func, false_func, [x])
        outputs[0].type, outputs[0].shape = x.type, x.shape
        graph.outputs.extend(outputs)
        graph.opset_imports["test.function"] = 1
        model = ir.Model(graph, ir_version=10, functions=[true_func, false_func])
        proto = ir.to_proto(model)
        onnx.checker.check_model(proto)
        self.assertEqual(
            ReferenceEvaluator(proto).run(
                None,
                {"cond": np.array(True), "x": np.array([1.0, 2.0], dtype=np.float32)},
            )[0],
            np.array([1.0, 2.0], dtype=np.float32),
        )


if __name__ == "__main__":
    common_utils.run_tests()
