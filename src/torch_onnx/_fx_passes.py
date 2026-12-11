from __future__ import annotations

import onnx
import torch
import torch.export
import torch.fx

from torch_onnx import _decomp, _registration


def decompose_with_registry(
    exported_program: torch.export.ExportedProgram, registry: _registration.ONNXRegistry
) -> torch.export.ExportedProgram:
    """Decompose the exported program with the given registry.

    This function is needed so it shows clearly on the profiler results.
    """
    onnx_registered_ops = set(_decomp.get_onnx_implemented_overloads(registry))
    # Native RNN has a narrower dtype contract than the tensor decomposition.
    # Preserve that decomposition (not a lossy cast) for unsupported inputs.
    from torch_onnx._core import torch_dtype_to_onnx_dtype

    rnn_targets = {torch.ops.aten.rnn_tanh.input, torch.ops.aten.rnn_relu.input}
    rnn_schema = onnx.defs.get_schema("RNN", registry.opset_version)
    rnn_types = next(
        constraint.allowed_type_strs
        for constraint in rnn_schema.type_constraints
        if constraint.type_param_str == rnn_schema.inputs[0].type_str
    )
    for module in exported_program.graph_module.modules():
        if not isinstance(module, torch.fx.GraphModule):
            continue
        for node in module.graph.nodes:
            if node.target not in rnn_targets:
                continue
            argument = node.args[0]
            tensor = (
                argument.meta.get("val")
                if isinstance(argument, torch.fx.Node)
                else None
            )
            if isinstance(tensor, torch.Tensor):
                if any(
                    entry.is_custom
                    and entry.is_complex == tensor.is_complex()
                    and entry.device in (None, tensor.device.type)
                    for entry in registry.get_decomps(node.target)
                ):
                    continue
                dtype = torch_dtype_to_onnx_dtype(tensor.dtype)
                if f"tensor({dtype.name.lower()})" not in rnn_types:
                    onnx_registered_ops.discard(node.target)
    decomp_table = _decomp.create_onnx_friendly_decomposition_table(onnx_registered_ops)
    return exported_program.run_decompositions(decomp_table)


def remove_assertion_nodes(graph_module: torch.fx.GraphModule) -> torch.fx.GraphModule:
    """Remove all assertion and check nodes from the FX graph"""
    aten_assertion_targets = {
        torch.ops.aten.sym_constrain_range_for_size.default,
        torch.ops.aten._assert_async.default,
        torch.ops.aten._assert_async.msg,
        torch.ops.aten._assert_scalar.default,
        torch.ops.aten._assert_tensor_metadata.default,
    }
    for gm in graph_module.modules():
        for node in gm.graph.nodes:  # type: ignore[union-attr]
            if node.op == "call_function" and node.target in aten_assertion_targets:
                gm.graph.erase_node(node)  # type: ignore[operator, union-attr]
        gm.recompile()  # type: ignore[operator]
    return graph_module
