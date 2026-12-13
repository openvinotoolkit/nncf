# Copyright (c) 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import operator
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import pytest
import torch
import torch.fx
from torch.quantization.fake_quantize import FakeQuantize
from torchao.quantization.pt2e.observer import MinMaxObserver
from torchao.quantization.pt2e.observer import PerChannelMinMaxObserver
from torchao.quantization.pt2e.utils import create_getattr_from_value

import nncf
import nncf.torch.graph.operator_metatypes as om
from nncf.common.graph.operator_metatypes import UnknownMetatype
from nncf.common.graph.transformations.commands import TargetType
from nncf.common.graph.transformations.layout import TransformationLayout
from nncf.common.quantization.structs import QuantizationScheme as QuantizationMode
from nncf.experimental.torch.fx.commands import FXModelExtractionCommand
from nncf.experimental.torch.fx.constant_folding import constant_fold
from nncf.experimental.torch.fx.model_transformer import FXModelTransformer
from nncf.experimental.torch.fx.nncf_graph_builder import GraphConverter
from nncf.experimental.torch.fx.node_utils import get_graph_node_by_name
from nncf.experimental.torch.fx.node_utils import get_node_args
from nncf.experimental.torch.fx.node_utils import get_tensor_constant_from_node
from nncf.experimental.torch.fx.transformations import _set_new_node_meta
from nncf.experimental.torch.fx.transformations import compress_post_quantize_transformation
from nncf.experimental.torch.fx.transformations import constant_update_transformation_builder
from nncf.experimental.torch.fx.transformations import fold_constant_except_qdq
from nncf.experimental.torch.fx.transformations import leaf_module_insertion_transformation_builder
from nncf.experimental.torch.fx.transformations import mark_non_agnostic_getitem_nodes
from nncf.experimental.torch.fx.transformations import module_insertion_transformation_builder
from nncf.experimental.torch.fx.transformations import node_removal_transformation_builder
from nncf.experimental.torch.fx.transformations import output_insertion_transformation_builder
from nncf.experimental.torch.fx.transformations import qdq_insertion_transformation_builder
from nncf.experimental.torch.fx.transformations import remove_split_getitem_nodes
from nncf.torch.graph.transformations.commands import PTTargetPoint
from nncf.torch.utils import get_model_device
from tests.cross_fw.shared.nx_graph import compare_nx_graph_with_reference
from tests.cross_fw.shared.paths import TEST_ROOT
from tests.cross_fw.test_templates.helpers import ConcatWithInput
from tests.cross_fw.test_templates.helpers import ConcatWithReluInput
from tests.torch.fx.helpers import get_torch_fx_model
from tests.torch.test_models.synthetic import ConstantFoldingTestModel
from tests.torch.test_models.synthetic import ConvolutionWithAllConstantInputsModel
from tests.torch.test_models.synthetic import ConvolutionWithNotTensorBiasModel
from tests.torch.test_models.synthetic import ConvolutionWithSeveralOutputs
from tests.torch.test_models.synthetic import MultiBranchesConnectedModel
from tests.torch.test_models.synthetic import MultiBranchesConnectedModelWithConcat
from tests.torch.test_models.synthetic import ScalarCloneTestModel
from tests.torch.test_models.synthetic import SplitBlockModel
from tests.torch.test_models.synthetic import TopKModel

REF_DIR = TEST_ROOT / "torch" / "data" / "fx"

EXTRACTED_GRAPHS_DIR_NAME = REF_DIR / "extracted"
TRANSFORMED_GRAPH_DIR_NAME = REF_DIR / "transformed"


@dataclass
class ModelExtractionTestCase:
    model: torch.nn.Module
    input_shape: tuple[int, ...]
    command: FXModelExtractionCommand


MODEL_EXTRACTION_CASES = (
    ModelExtractionTestCase(
        ConvolutionWithNotTensorBiasModel, (1, 1, 3, 3), FXModelExtractionCommand([("conv2d", 0)], [("conv2d", 0)])
    ),
    ModelExtractionTestCase(
        ConvolutionWithAllConstantInputsModel, (1, 1, 3, 3), FXModelExtractionCommand([("conv2d", 0)], [("conv2d", 0)])
    ),
    ModelExtractionTestCase(
        MultiBranchesConnectedModel, (1, 3, 3, 3), FXModelExtractionCommand([("conv2d_1", 0)], [("add__1", 0)])
    ),
    ModelExtractionTestCase(
        MultiBranchesConnectedModel, (1, 3, 3, 3), FXModelExtractionCommand([("conv2d", 0)], [("add_", 0), ("add", 0)])
    ),
    ModelExtractionTestCase(
        MultiBranchesConnectedModel,
        (1, 3, 3, 3),
        FXModelExtractionCommand([("conv2d", 0), ("conv2d_1", 0)], [("add_", 0), ("add__1", 0)]),
    ),
    ModelExtractionTestCase(
        MultiBranchesConnectedModel, (1, 3, 3, 3), FXModelExtractionCommand([("conv2d", 0)], [("conv2d_2", 0)])
    ),
    ModelExtractionTestCase(
        MultiBranchesConnectedModel, (1, 3, 3, 3), FXModelExtractionCommand([("conv2d", 0)], [("add__1", 0)])
    ),
    ModelExtractionTestCase(
        ConcatWithInput,
        ConcatWithInput.INPUT_SIZE,
        FXModelExtractionCommand([("cat", 1), ("conv2d", 0)], [("cat", 0)]),
    ),
    ModelExtractionTestCase(
        ConcatWithReluInput,
        ConcatWithReluInput.INPUT_SIZE,
        FXModelExtractionCommand([("cat", 1), ("conv2d", 0)], [("cat", 0)]),
    ),
)


def get_test_id(test_case: ModelExtractionTestCase):
    input_names = [name for name, _ in test_case.command.input_ids]
    output_names = [name for name, _ in test_case.command.output_ids]
    model_name = test_case.model.__name__
    return model_name + "_".join(input_names + output_names)


def idfn(value: Any):
    if isinstance(value, ModelExtractionTestCase):
        return get_test_id(value)
    return None


def _target_point_to_str(target_point: PTTargetPoint) -> str:
    return "_".join(
        map(str, (target_point.target_node_name, target_point.target_type.value, target_point.input_port_id))
    )


@pytest.mark.parametrize("test_case", MODEL_EXTRACTION_CASES, ids=idfn)
def test_model_extraction(test_case: ModelExtractionTestCase):
    captured_model = get_torch_fx_model(test_case.model(), torch.ones(test_case.input_shape))
    _, nncf_graph = _extract_model(test_case, captured_model)

    path_to_dot = EXTRACTED_GRAPHS_DIR_NAME / f"{get_test_id(test_case)}.dot"
    nx_graph = nncf_graph.get_graph_for_structure_analysis(extended=True)
    compare_nx_graph_with_reference(nx_graph, path_to_dot.as_posix())


@pytest.mark.parametrize(
    "test_case,tuple_output,ref_output",
    (
        (
            ModelExtractionTestCase(
                ConvolutionWithNotTensorBiasModel,
                (1, 1, 3, 3),
                FXModelExtractionCommand([("conv2d", 0)], [("output", 0)]),
            ),
            False,
            "(conv2d,)",
        ),
        (
            ModelExtractionTestCase(
                ConvolutionWithNotTensorBiasModel,
                (1, 1, 3, 3),
                FXModelExtractionCommand([("conv2d", 0)], [("conv2d", 0), ("output", 0), ("conv2d", 0)]),
            ),
            False,
            "(conv2d, conv2d, conv2d)",
        ),
        (
            ModelExtractionTestCase(
                ConvolutionWithSeveralOutputs, (1, 1, 3, 3), FXModelExtractionCommand([("conv2d", 0)], [("output", 0)])
            ),
            False,
            "([conv2d, add],)",
        ),
        (
            ModelExtractionTestCase(
                ConvolutionWithSeveralOutputs,
                (1, 1, 3, 3),
                FXModelExtractionCommand([("conv2d", 0)], [("conv2d", 0), ("output", 0), ("conv2d", 0)]),
            ),
            False,
            "(conv2d, [conv2d, add], conv2d)",
        ),
        (
            ModelExtractionTestCase(
                ConvolutionWithNotTensorBiasModel,
                (1, 1, 3, 3),
                FXModelExtractionCommand([("conv2d", 0)], [("output", 0)]),
            ),
            True,
            "(conv2d,)",
        ),
        (
            ModelExtractionTestCase(
                ConvolutionWithNotTensorBiasModel,
                (1, 1, 3, 3),
                FXModelExtractionCommand([("conv2d", 0)], [("conv2d", 0), ("output", 0), ("conv2d", 0)]),
            ),
            True,
            "(conv2d, conv2d, conv2d)",
        ),
        (
            ModelExtractionTestCase(
                ConcatWithReluInput,
                ConcatWithReluInput.INPUT_SIZE,
                FXModelExtractionCommand([("cat", 1)], [("output", 0)]),
            ),
            False,
            "(conv2d_1,)",
        ),
    ),
    ids=idfn,
)
def test_model_extraction_with_original_output(test_case: ModelExtractionTestCase, tuple_output: bool, ref_output: str):
    captured_model = get_torch_fx_model(test_case.model(), torch.ones(test_case.input_shape))
    if tuple_output:
        output_node = [node for node in captured_model.graph.nodes if node.op == "output"][0]
        output_node.args = (output_node.args[0][0],)
        captured_model.recompile()
    extracted_model, nncf_graph = _extract_model(test_case, captured_model)

    path_to_dot = EXTRACTED_GRAPHS_DIR_NAME / f"{get_test_id(test_case)}.dot"
    nx_graph = nncf_graph.get_graph_for_structure_analysis(extended=True)
    compare_nx_graph_with_reference(nx_graph, path_to_dot.as_posix())

    output_node = [node for node in extracted_model.graph.nodes if node.op == "output"][0]
    assert str(output_node.args[0]) == ref_output


def _extract_model(test_case: ModelExtractionTestCase, captured_model: torch.fx.GraphModule):
    layout = TransformationLayout()
    layout.register(test_case.command)
    extracted_model = FXModelTransformer(captured_model).transform(layout)
    return extracted_model, GraphConverter.create_nncf_graph(extracted_model)


MultiBranchesConnectedModelWithConcat_TARGET_POINTS = (
    PTTargetPoint(TargetType.OPERATOR_PRE_HOOK, "conv2d", input_port_id=0),
    PTTargetPoint(TargetType.OPERATOR_PRE_HOOK, "conv2d", input_port_id=1),
    PTTargetPoint(TargetType.OPERATION_WITH_WEIGHTS, "conv2d_1", input_port_id=1),
    PTTargetPoint(TargetType.OPERATOR_POST_HOOK, "conv2d"),
    PTTargetPoint(TargetType.OPERATOR_PRE_HOOK, "cat", input_port_id=1),
    PTTargetPoint(TargetType.OPERATION_WITH_WEIGHTS, "cat", input_port_id=2),
)


@pytest.mark.parametrize("leaf", [False, True], ids=["no_leaf", "leaf"])
def test_model_insertion_transformation(leaf: bool):
    class TestInsertModule(torch.nn.Module):
        def forward(self, x):
            return x + 1

    target_points = list(MultiBranchesConnectedModelWithConcat_TARGET_POINTS)
    target_node_name = "TEST_MODULE"
    test_module_instance = TestInsertModule()
    builder = leaf_module_insertion_transformation_builder if leaf else module_insertion_transformation_builder
    transformation = builder(test_module_instance, target_points, target_node_name)

    model = MultiBranchesConnectedModelWithConcat()
    captured_model = get_torch_fx_model(model, torch.ones(MultiBranchesConnectedModelWithConcat.INPUT_SIZE))
    transformation(captured_model)

    nncf_graph = GraphConverter.create_nncf_graph(captured_model)
    assert getattr(captured_model, target_node_name) is test_module_instance

    path_to_dot = TRANSFORMED_GRAPH_DIR_NAME / f"model_insertion{'_leaf' if leaf else ''}.dot"
    nx_graph = nncf_graph.get_graph_for_structure_analysis(extended=True)
    compare_nx_graph_with_reference(nx_graph, path_to_dot.as_posix())


@pytest.mark.parametrize("concat", [False, True])
def test_constant_update_transformation(concat: bool):
    model = MultiBranchesConnectedModelWithConcat()
    captured_model = get_torch_fx_model(model, torch.ones(MultiBranchesConnectedModelWithConcat.INPUT_SIZE))
    nncf_graph = GraphConverter.create_nncf_graph(captured_model)
    target_node_name = "cat" if concat else "add_"
    target_node = nncf_graph.get_node_by_name(target_node_name)
    input_port_id = 2 if concat else 1

    builder = constant_update_transformation_builder
    new_value = torch.tensor((42.0,))
    transformation = builder(target_node, value=new_value, input_port_id=input_port_id)
    transformation(captured_model)

    target_graph_node = get_graph_node_by_name(captured_model.graph, target_node_name)
    new_const_node = get_node_args(target_graph_node)[input_port_id]
    assert get_tensor_constant_from_node(new_const_node, captured_model) == new_value

    transformed_nncf_graph = GraphConverter.create_nncf_graph(captured_model)

    path_to_dot = TRANSFORMED_GRAPH_DIR_NAME / f"{'cat_' if concat else ''}constant_update.dot"
    nx_graph = transformed_nncf_graph.get_graph_for_structure_analysis(extended=True)
    compare_nx_graph_with_reference(nx_graph, path_to_dot.as_posix())


def test_constant_update_transformation_no_constant():
    model = MultiBranchesConnectedModel()
    captured_model = get_torch_fx_model(model, torch.ones((1, 3, 3, 3)))
    nncf_graph = GraphConverter.create_nncf_graph(captured_model)
    target_node = nncf_graph.get_node_by_name("add")

    new_value = torch.tensor((42.0,))
    transformation = constant_update_transformation_builder(target_node, value=new_value, input_port_id=1)
    with pytest.raises(nncf.InternalError):
        transformation(captured_model)


@pytest.mark.parametrize(
    "q_min,q_max,dtype",
    [(-128, 127, torch.qint8), (0, 255, torch.quint8)],
    ids=["int8", "uint8"],
)
class TestQDQInsertion:
    REF_SCALE = torch.tensor([1.0])
    REF_ZERO_POINT = torch.tensor([0.0])

    def _get_quantizer(
        self, per_channel: bool, symmetric: bool, q_min: torch.Tensor, q_max: torch.Tensor, dtype: torch.dtype
    ) -> FakeQuantize:
        if symmetric:
            qscheme = torch.per_channel_symmetric if per_channel else torch.per_tensor_symmetric
        else:
            qscheme = torch.per_channel_affine if per_channel else torch.per_tensor_affine
        observer = PerChannelMinMaxObserver if per_channel else MinMaxObserver

        quantizer = FakeQuantize(
            observer=observer,
            quant_min=q_min,
            quant_max=q_max,
            dtype=dtype,
            qscheme=qscheme,
            eps=1e-5,
        )
        quantizer.scale = self.REF_SCALE
        quantizer.zero_point = self.REF_ZERO_POINT

        return quantizer

    def _check_qdq_params(
        self, captured_model: torch.fx.GraphModule, target_point: PTTargetPoint, dtype: torch.dtype, per_channel: bool
    ):
        target_node = get_graph_node_by_name(captured_model.graph, target_point.target_node_name)
        if target_point.target_type in [TargetType.OPERATION_WITH_WEIGHTS, TargetType.OPERATOR_PRE_HOOK]:
            dq_node = get_node_args(target_node)[target_point.input_port_id]
            q_node = dq_node.args[0]
        else:
            q_node = list(target_node.users)[0]

        ref_dtype = torch.int8 if dtype == torch.qint8 else torch.uint8
        if per_channel:

            def get_value(node: torch.fx.Node):
                return get_tensor_constant_from_node(node, captured_model)

        else:

            def get_value(node: torch.fx.Node):
                return node

        assert q_node.args[-1] == ref_dtype
        assert get_value(q_node.args[1]) == self.REF_SCALE
        assert get_value(q_node.args[2]) == self.REF_ZERO_POINT
        for dq_node in q_node.users:
            assert get_value(dq_node.args[1]) == self.REF_SCALE
            assert get_value(dq_node.args[2]) == self.REF_ZERO_POINT
            assert dq_node.args[-1] == ref_dtype

    @pytest.mark.parametrize("target_point", MultiBranchesConnectedModelWithConcat_TARGET_POINTS)
    def test_one_target_point(
        self,
        is_per_channel: bool,
        quantization_mode: QuantizationMode,
        q_min: int,
        q_max: int,
        dtype: torch.dtype,
        target_point: PTTargetPoint,
    ):
        symmetric = quantization_mode == QuantizationMode.SYMMETRIC
        quantizer = self._get_quantizer(is_per_channel, symmetric, q_min, q_max, dtype)
        transformation = qdq_insertion_transformation_builder(quantizer, [target_point])

        model = MultiBranchesConnectedModelWithConcat()
        captured_model = get_torch_fx_model(model, torch.ones(MultiBranchesConnectedModelWithConcat.INPUT_SIZE))
        transformation(captured_model)

        self._check_qdq_params(captured_model, target_point, dtype, is_per_channel)

        nncf_graph = GraphConverter.create_nncf_graph(captured_model)
        ref_name = (
            f"qdq_insert_{_target_point_to_str(target_point)}_{'per_channel' if is_per_channel else 'per_tensor'}.dot"
        )

        path_to_dot = TRANSFORMED_GRAPH_DIR_NAME / ref_name
        nx_graph = nncf_graph.get_graph_for_structure_analysis(extended=True)
        compare_nx_graph_with_reference(nx_graph, path_to_dot.as_posix())

    @pytest.mark.parametrize(
        "target_points,weights",
        [
            (
                [
                    PTTargetPoint(TargetType.OPERATOR_PRE_HOOK, "conv2d", input_port_id=0),
                    PTTargetPoint(TargetType.OPERATOR_PRE_HOOK, "conv2d", input_port_id=1),
                    PTTargetPoint(TargetType.OPERATOR_POST_HOOK, "conv2d"),
                ],
                False,
            ),
            (
                [
                    PTTargetPoint(TargetType.OPERATION_WITH_WEIGHTS, "conv2d", input_port_id=1),
                    PTTargetPoint(TargetType.OPERATION_WITH_WEIGHTS, "conv2d_1", input_port_id=1),
                ],
                True,
            ),
        ],
    )
    def test_shared_target_point(
        self,
        is_per_channel: bool,
        quantization_mode: QuantizationMode,
        q_min: int,
        q_max: int,
        dtype: torch.dtype,
        target_points: PTTargetPoint,
        weights: bool,
    ):
        symmetric = quantization_mode == QuantizationMode.SYMMETRIC
        quantizer = self._get_quantizer(is_per_channel, symmetric, q_min, q_max, dtype)
        transformation = qdq_insertion_transformation_builder(quantizer, target_points)

        model = MultiBranchesConnectedModelWithConcat()
        captured_model = get_torch_fx_model(model, torch.ones(MultiBranchesConnectedModelWithConcat.INPUT_SIZE))
        if not weights:
            with pytest.raises(nncf.InternalError):
                transformation(captured_model)
            return

        transformation(captured_model)

        for target_point in target_points:
            self._check_qdq_params(captured_model, target_point, dtype, is_per_channel)

        nncf_graph = GraphConverter.create_nncf_graph(captured_model)
        ref_name = (
            f"qdq_shared_insert_{'weights' if weights else 'activations'}"
            f"_{'per_channel' if is_per_channel else 'per_tensor'}.dot"
        )
        path_to_dot = TRANSFORMED_GRAPH_DIR_NAME / ref_name
        nx_graph = nncf_graph.get_graph_for_structure_analysis(extended=True)
        compare_nx_graph_with_reference(nx_graph, path_to_dot.as_posix())


def test_node_removal_transformation():
    model = MultiBranchesConnectedModel()
    captured_model = get_torch_fx_model(model, torch.ones((1, 3, 3, 3)))
    nncf_graph = GraphConverter.create_nncf_graph(captured_model)
    node = nncf_graph.get_node_by_name("conv2d")
    transformation = node_removal_transformation_builder(node, input_port_id=0)
    transformation(captured_model)
    transformed_nncf_graph = GraphConverter.create_nncf_graph(captured_model)
    path_to_dot = TRANSFORMED_GRAPH_DIR_NAME / "node_removal_ref.dot"
    nx_graph = transformed_nncf_graph.get_graph_for_structure_analysis(extended=True)
    compare_nx_graph_with_reference(nx_graph, path_to_dot.as_posix())


@pytest.mark.parametrize("tuple_output", [False, True], ids=["node_out", "tuple_out"])
@pytest.mark.parametrize("target_point", MultiBranchesConnectedModelWithConcat_TARGET_POINTS)
def test_output_insertion_transformation(tuple_output: bool, target_point: PTTargetPoint):
    model = MultiBranchesConnectedModelWithConcat()
    captured_model = get_torch_fx_model(model, torch.ones(MultiBranchesConnectedModelWithConcat.INPUT_SIZE))

    if not tuple_output:
        output_node = [node for node in captured_model.graph.nodes if node.op == "output"][0]
        output_node.args = (output_node.args[0][0],)
        captured_model.recompile()

    transformation = output_insertion_transformation_builder(target_point)
    transformation(captured_model)

    nncf_graph = GraphConverter.create_nncf_graph(captured_model)
    ref_name = f"output_insertion_{_target_point_to_str(target_point)}.dot"

    path_to_dot = TRANSFORMED_GRAPH_DIR_NAME / ref_name
    nx_graph = nncf_graph.get_graph_for_structure_analysis(extended=True)
    compare_nx_graph_with_reference(nx_graph, path_to_dot.as_posix())


def count_constants(model: torch.fx.GraphModule) -> int:
    num_constant_nodes = 0
    for node in model.graph.nodes:
        if node.op == "get_attr":
            num_constant_nodes += 1
    return num_constant_nodes


def insert_qdq_nodes(
    model: torch.fx.GraphModule,
    correct_pattern: bool,
    per_channel: bool,
    node_name: str = "conv2d",
    w_const_node_name: str = "conv_a_weight",
):
    const_node = get_graph_node_by_name(model.graph, w_const_node_name)
    if per_channel:
        quantize_op = torch.ops.quantized_decomposed.quantize_per_channel.default
        dequantize_op = torch.ops.quantized_decomposed.dequantize_per_channel.default
    else:
        quantize_op = torch.ops.quantized_decomposed.quantize_per_tensor.default
        dequantize_op = torch.ops.quantized_decomposed.dequantize_per_tensor.default

    conv_node = get_graph_node_by_name(model.graph, node_name)
    model_device = get_model_device(model)
    if per_channel:
        with model.graph.inserting_before(conv_node):
            # Passing device is neccesary to avoid large models to be cached by torchao.
            scale_node = create_getattr_from_value(
                model,
                model.graph,
                "scale_node",
                torch.ones([3]),
                device=model_device,
            )
            zp_node = create_getattr_from_value(
                model,
                model.graph,
                "weight_node",
                torch.ones([3]),
                device=model_device,
            )
        qdq_args = (scale_node, zp_node, 0, -128, 127, torch.int8)
    else:
        qdq_args = (1.0, 1, -128, 127, torch.int8)
    with model.graph.inserting_before(conv_node):
        q_node = model.graph.create_node("call_function", quantize_op, (const_node,) + qdq_args, {})
        if not correct_pattern:
            add_op = torch.ops.aten.add.Tensor
            add_node = model.graph.create_node("call_function", add_op, (q_node, 0), {})
            dq_node = model.graph.create_node("call_function", dequantize_op, (add_node,) + qdq_args, {})
            _set_new_node_meta(q_node, (const_node,) + qdq_args, quantize_op, model)
            _set_new_node_meta(add_node, (q_node, 0), add_op, model)
            _set_new_node_meta(dq_node, (add_node,) + qdq_args, dequantize_op, model)
        else:
            dq_node = model.graph.create_node("call_function", dequantize_op, (q_node,) + qdq_args, {})
            _set_new_node_meta(q_node, (const_node,) + qdq_args, quantize_op, model)
            _set_new_node_meta(dq_node, (q_node,) + qdq_args, dequantize_op, model)
    conv_node.replace_input_with(const_node, dq_node)
    model.graph.eliminate_dead_code()
    model.recompile()


def test_compress_post_quantize_transformation(is_per_channel: bool):
    model = MultiBranchesConnectedModel()
    ex_input = torch.ones(1, 3, 224, 224)

    model_with_correct_pattern = get_torch_fx_model(model, ex_input)
    insert_qdq_nodes(model_with_correct_pattern, correct_pattern=True, per_channel=is_per_channel)
    compress_post_quantize_transformation(model_with_correct_pattern)
    graph_name = f"compress_post_quantize_{'per_channel' if is_per_channel else 'per_tensor'}_valid.dot"

    path_to_dot = TRANSFORMED_GRAPH_DIR_NAME / graph_name
    nx_graph = nncf.build_graph(model_with_correct_pattern).get_graph_for_structure_analysis(extended=True)
    compare_nx_graph_with_reference(nx_graph, path_to_dot.as_posix())

    model_with_incorrect_pattern = get_torch_fx_model(model, ex_input)
    insert_qdq_nodes(model_with_incorrect_pattern, correct_pattern=False, per_channel=is_per_channel)
    compress_post_quantize_transformation(model_with_incorrect_pattern)
    graph_name = f"compress_post_quantize_{'per_channel' if is_per_channel else 'per_tensor'}_invalid.dot"
    path_to_dot = TRANSFORMED_GRAPH_DIR_NAME / graph_name
    nx_graph = nncf.build_graph(model_with_incorrect_pattern).get_graph_for_structure_analysis(extended=True)
    compare_nx_graph_with_reference(nx_graph, path_to_dot.as_posix())


def test_constant_folding():
    model = ConstantFoldingTestModel()
    ex_inputs = (torch.ones(model.INPUT_SIZE), torch.ones((1,)))
    captured_model = get_torch_fx_model(model, ex_inputs)
    folded_model = deepcopy(captured_model)
    constant_fold(folded_model)

    # Check the folded const does not require gradient
    assert not folded_model._frozen_param0.requires_grad

    assert torch.allclose(captured_model(*ex_inputs), folded_model(*ex_inputs))

    path_to_dot = TRANSFORMED_GRAPH_DIR_NAME / "folded_model.dot"
    nncf_graph = GraphConverter.create_nncf_graph(folded_model)
    nx_graph = nncf_graph.get_graph_for_structure_analysis(extended=True)
    compare_nx_graph_with_reference(nx_graph, path_to_dot.as_posix())


def test_constant_folding_scalar_clone(use_cuda):
    if not use_cuda:
        pytest.skip("Cuda-only test")
    model = ScalarCloneTestModel().cuda()

    ex_input = torch.ones(model.INPUT_SIZE).cuda()
    with torch.no_grad():
        # Use export function instead of export_for_training to
        # reproduce SWIN model capturing
        captured_model = (
            torch.export.export(model, args=(ex_input,), strict=True)
            .run_decompositions(decomp_table={})
            .module(check_guards=False)
        )
    assert captured_model.lifted_tensor_0.device == torch.device("cpu")

    folded_model = deepcopy(captured_model)
    constant_fold(folded_model)
    assert torch.allclose(captured_model(ex_input), folded_model(ex_input))

    path_to_dot = TRANSFORMED_GRAPH_DIR_NAME / "folded_scalar_clone_model.dot"
    nncf_graph = GraphConverter.create_nncf_graph(folded_model)
    nx_graph = nncf_graph.get_graph_for_structure_analysis(extended=True)
    compare_nx_graph_with_reference(nx_graph, path_to_dot.as_posix())


def test_constant_folding_with_constraints(is_per_channel):
    model = ConstantFoldingTestModel()
    ex_inputs = (torch.ones(model.INPUT_SIZE), torch.ones((1,)))
    model_with_correct_pattern = get_torch_fx_model(model, ex_inputs)

    insert_qdq_nodes(
        model_with_correct_pattern,
        correct_pattern=True,
        per_channel=is_per_channel,
        node_name="linear_1",
        w_const_node_name="linear_act_weight",
    )
    fold_constant_except_qdq(model_with_correct_pattern)

    nncf_graph = GraphConverter.create_nncf_graph(model_with_correct_pattern)
    dot_file_name = f"folded_model_with_constraints_{'per_channel' if is_per_channel else 'per_tensor'}.dot"
    path_to_dot = TRANSFORMED_GRAPH_DIR_NAME / dot_file_name
    nx_graph = nncf_graph.get_graph_for_structure_analysis(extended=True)
    compare_nx_graph_with_reference(nx_graph, path_to_dot.as_posix())


def test_remove_split_getitem_nodes():
    ex_inputs = torch.ones(SplitBlockModel.INPUT_SHAPE)
    captured_model = get_torch_fx_model(SplitBlockModel(), ex_inputs)
    nncf_graph = GraphConverter.create_nncf_graph(captured_model)

    split_nodes = nncf_graph.get_nodes_by_metatypes([om.PTSplitMetatype])
    getitem_nodes = [node for node in nncf_graph.get_all_nodes() if node.node_type == "__getitem__"]

    getitem_consumers = {n.node_name for getitem_node in getitem_nodes for n in nncf_graph.get_next_nodes(getitem_node)}

    remove_split_getitem_nodes(nncf_graph)

    # All getitem nodes are removed
    assert [node for node in nncf_graph.get_all_nodes() if node.node_type == "__getitem__"] == []
    # The split node now connects exactly to the consumers of the getitem nodes.
    split_next = {node.node_name for node in nncf_graph.get_next_nodes(split_nodes[0])}
    assert split_next == getitem_consumers


def test_remove_split_getitem_nodes_keeps_non_split_getitems():
    model = TopKModel()
    ex_inputs = torch.ones(TopKModel.INPUT_SHAPE)
    captured_model = get_torch_fx_model(model, ex_inputs)
    nncf_graph = GraphConverter.create_nncf_graph(captured_model)
    getitem_nodes_before = {node.node_name for node in nncf_graph.get_all_nodes() if node.node_type == "__getitem__"}
    nodes_before = len(nncf_graph.get_all_nodes())

    remove_split_getitem_nodes(nncf_graph)

    # getitem nodes that are not after a split are not removed.
    getitem_nodes_after = {node.node_name for node in nncf_graph.get_all_nodes() if node.node_type == "__getitem__"}
    assert getitem_nodes_after == getitem_nodes_before
    assert len(nncf_graph.get_all_nodes()) == nodes_before


def test_mark_non_agnostic_getitem_nodes_for_tuple_output():
    model = TopKModel()
    ex_inputs = torch.ones(TopKModel.INPUT_SHAPE)
    captured_model = get_torch_fx_model(model, ex_inputs)
    nncf_graph = GraphConverter.create_nncf_graph(captured_model)

    # Before inference transformation, PTGatherMetatype is preserved on NNCFGraph
    getitem_nodes = [node for node in nncf_graph.get_all_nodes() if node.node_type == "__getitem__"]
    assert getitem_nodes
    assert all(node.metatype is om.PTGatherMetatype for node in getitem_nodes)

    mark_non_agnostic_getitem_nodes(nncf_graph)
    assert all(node.metatype is UnknownMetatype for node in getitem_nodes)


@pytest.mark.parametrize(
    ("index_spec", "expected_metatype"),
    [
        (slice(0, 2), UnknownMetatype),                 # Reduces numel (16 -> 8)
        (0, UnknownMetatype),                           # Integer index reduces numel (16 -> 4)
        ([0, 0, 0, 0], UnknownMetatype),                # Duplicate advanced indexing (same numel, drops rows 1..3!)
        (slice(None), om.PTGatherMetatype),             # Identity slice preserves 1-to-1 elements
        ((slice(None), None), om.PTGatherMetatype),     # Unsqueeze via None preserves 1-to-1 elements
        ((Ellipsis, slice(None)), om.PTGatherMetatype), # Ellipsis full view preserves 1-to-1 elements
    ],
)
def test_mark_non_agnostic_getitem_nodes_by_index_and_numel(index_spec, expected_metatype):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty(4, 4)
    getitem_node = graph.call_function(operator.getitem, args=(x, index_spec))
    getitem_node.meta["val"] = torch.empty(4, 4)[index_spec]
    graph.output(getitem_node)
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    nncf_graph = GraphConverter.create_nncf_graph(gm)
    mark_non_agnostic_getitem_nodes(nncf_graph)

    nncf_getitem = nncf_graph.get_node_by_name(getitem_node.name)
    assert nncf_getitem.metatype is expected_metatype


def test_mark_non_agnostic_getitem_nodes_non_tensor_dict():
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = {"logits": torch.empty(2, 4)}
    getitem_node = graph.call_function(operator.getitem, args=(x, "logits"))
    getitem_node.meta["val"] = torch.empty(2, 4)
    graph.output(getitem_node)
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    nncf_graph = GraphConverter.create_nncf_graph(gm)
    mark_non_agnostic_getitem_nodes(nncf_graph)

    assert nncf_graph.get_node_by_name(getitem_node.name).metatype is UnknownMetatype


@pytest.mark.parametrize(
    ("slice_spec", "expected_metatype"),
    [
        ((slice(None), slice(0, 4)), UnknownMetatype),      # (s0, 8)[:, :4] -> (s0, 4)
        ((slice(None), slice(None)), om.PTGatherMetatype),  # (s0, 8)[:, :]  -> (s0, 8)
    ],
)
def test_mark_non_agnostic_getitem_nodes_dynamic_shapes(slice_spec, expected_metatype):
    from torch._dynamo.source import ConstantSource
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        s0 = shape_env.create_symintnode(shape_env.create_symbol(4, source=ConstantSource("s0")), hint=4)
        fake_in = torch.empty((s0, 8), device="cpu")
        fake_out = fake_in[slice_spec]

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = fake_in
    getitem_node = graph.call_function(operator.getitem, args=(x, slice_spec))
    getitem_node.meta["val"] = fake_out
    graph.output(getitem_node)
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    nncf_graph = GraphConverter.create_nncf_graph(gm)
    mark_non_agnostic_getitem_nodes(nncf_graph)

    nncf_getitem = nncf_graph.get_node_by_name(getitem_node.name)
    assert nncf_getitem.metatype is expected_metatype


def test_quantize_topk_tuple_getitem():
    class TopKLinearModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(4, 4)

        def forward(self, x):
            vals, _ = torch.topk(x, 4, dim=1)
            return self.fc(vals)

    inp = torch.randn(2, 8)
    gm = get_torch_fx_model(TopKLinearModel().eval(), inp)
    quantized_model = nncf.quantize(gm, nncf.Dataset([inp]), subset_size=1)

    out = quantized_model(inp)
    assert out.shape == (2, 4)

    getitem_nodes = [n for n in quantized_model.graph.nodes if n.target == operator.getitem]
    assert len(getitem_nodes) == 1
    getitem_users = list(getitem_nodes[0].users)
    assert len(getitem_users) == 1
    assert "quantize_per_tensor" in str(getitem_users[0].target)
