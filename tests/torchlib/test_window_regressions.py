"""Hamming overloads, native opset 29, and dtype-specific semantics."""

from unittest import mock

import numpy as np
import onnx
import onnx_ir as ir
import onnxruntime as ort
import pytest
import torch
from onnx.reference import ReferenceEvaluator

import torch_onnx
from torch_onnx._ir_builder import GraphBuilder, TranslationContext
from torch_onnx._torchlib.ops import factories


def _graph(length, periodic, alpha, beta, dtype, opset):
    graph = ir.Graph([], [], nodes=[], name="hamming", opset_imports={"": opset})
    op = TranslationContext(GraphBuilder(graph, opset=opset))
    result = factories.aten_hamming_window(
        op, length, periodic, alpha, beta, ir.DataType.from_numpy(dtype)
    )
    result.shape = ir.Shape([length])
    result.dtype = ir.DataType.from_numpy(dtype)
    graph.outputs.append(result)
    model = ir.Model(graph, ir_version=10)
    ir.passes.common.NameFixPass()(model)
    return ir.to_proto(model)


@pytest.mark.parametrize("opset", [18, 28, 29])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("length", [0, 1, 2, 8])
@pytest.mark.parametrize("coefficients", [(0.54, 0.46), (0.1234567890123, 0.2)])
def test_hamming_double_preserves_precision(opset, periodic, length, coefficients):
    alpha, beta = coefficients
    proto = _graph(length, periodic, alpha, beta, np.dtype("float64"), opset)
    assert not any(node.op_type == "HammingWindow" for node in proto.graph.node)
    onnx.checker.check_model(proto, full_check=True)
    (actual,) = ReferenceEvaluator(proto).run(None, {})
    expected = torch.hamming_window(
        length, periodic, alpha, beta, dtype=torch.float64
    ).numpy()
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-13)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype


@pytest.mark.parametrize("opset", [18, 29])
@pytest.mark.parametrize("periodic", [None, False, True])
@pytest.mark.parametrize(
    "parameters", [{}, {"alpha": 0.6}, {"alpha": 0.6, "beta": 0.2}]
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_hamming_export_overloads(opset, periodic, parameters, dtype):
    kwargs = {"dtype": dtype, **parameters}
    if periodic is not None or parameters:
        kwargs["periodic"] = True if periodic is None else periodic

    class Model(torch.nn.Module):
        def forward(self):
            return torch.hamming_window(8, **kwargs)

    program = torch_onnx.export(
        Model().eval(), (), opset_version=opset, optimize=False, verbose=False
    )
    try:
        proto = program.model_proto
        onnx.checker.check_model(proto, full_check=True)
        # Reference execution supports BF16 casts without an ORT BF16 kernel.
        (actual,) = ReferenceEvaluator(proto).run(None, {})
        expected = Model()()
        torch.testing.assert_close(
            torch.from_numpy(actual.astype(np.float32)),
            expected.float(),
            rtol={torch.float16: 1e-3, torch.bfloat16: 1.6e-2, torch.float32: 1e-5}[
                dtype
            ],
            atol={torch.float16: 1e-3, torch.bfloat16: 8e-3, torch.float32: 1e-6}[
                dtype
            ],
        )
        assert (
            proto.graph.output[0].type.tensor_type.elem_type
            == {
                torch.float16: onnx.TensorProto.FLOAT16,
                torch.bfloat16: onnx.TensorProto.BFLOAT16,
                torch.float32: onnx.TensorProto.FLOAT,
            }[dtype]
        )
    finally:
        program.release()


@pytest.mark.parametrize("missing", [False, True])
def test_hamming_missing_schema_retains_coefficient_fallback(missing):
    original = GraphBuilder._get_schema

    def lookup(builder, name, domain, version):
        if name == "HammingWindow":
            if missing:
                raise onnx.defs.SchemaError("HammingWindow schema unavailable")
            version = 17
        return original(builder, name, domain, version)

    with mock.patch.object(GraphBuilder, "_get_schema", lookup):
        proto = _graph(8, False, 0.6, 0.2, np.dtype("float32"), 29)
    assert not any(node.op_type == "HammingWindow" for node in proto.graph.node)
    onnx.checker.check_model(proto, full_check=True)
    (actual,) = ReferenceEvaluator(proto).run(None, {})
    np.testing.assert_allclose(
        actual, torch.hamming_window(8, False, 0.6, 0.2).numpy(), atol=1e-6
    )


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("length", [0, 1, 8])
def test_hamming_lower_opset_runtime(periodic, length):
    proto = _graph(length, periodic, 0.6, 0.2, np.dtype("float32"), 18)
    session = ort.InferenceSession(
        proto.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (actual,) = session.run(None, {})
    np.testing.assert_allclose(
        actual,
        torch.hamming_window(length, periodic, 0.6, 0.2).numpy(),
        atol=1e-6,
        rtol=1e-5,
    )


@pytest.mark.opset29
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("length", [0, 1, 2, 9])
@pytest.mark.parametrize(
    "coefficients", [(0.54, 0.46), (0.6, 0.2), (0.1234567890123, 0.2)]
)
def test_native_hamming29(periodic, length, coefficients):
    schema = onnx.defs.get_schema("HammingWindow", 29)
    if schema.since_version != 29:
        pytest.skip("Install an ONNX build containing HammingWindow-29")
    alpha, beta = coefficients
    proto = _graph(length, periodic, alpha, beta, np.dtype("float32"), 29)
    windows = [node for node in proto.graph.node if node.op_type == "HammingWindow"]
    assert len(windows) == int(length > 1)
    if windows:
        attributes = {
            a.name: onnx.helper.get_attribute_value(a) for a in windows[0].attribute
        }
        assert attributes["periodic"] == int(periodic)
        assert attributes["alpha"] == pytest.approx(alpha)
        assert attributes["beta"] == pytest.approx(beta)
    onnx.checker.check_model(proto, full_check=True)
    (actual,) = ReferenceEvaluator(proto).run(None, {})
    expected = torch.hamming_window(length, periodic, alpha, beta).numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
