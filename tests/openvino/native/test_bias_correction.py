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

from typing import Any

import numpy as np
import openvino as ov
import pytest
import torch

from nncf.common.factory import build_graph
from nncf.openvino.graph.model_utils import remove_fq_from_inputs
from nncf.openvino.graph.nncf_graph_builder import GraphConverter
from nncf.openvino.graph.node_utils import get_bias_value
from nncf.quantization.algorithms.bias_correction.algorithm import SubgraphData
from nncf.quantization.algorithms.bias_correction.openvino_backend import OVBiasCorrectionAlgoBackend
from tests.cross_fw.test_templates.helpers import ConvTestModel
from tests.cross_fw.test_templates.helpers import DepthwiseConvTestModel
from tests.cross_fw.test_templates.helpers import MultipleConvTestModel
from tests.cross_fw.test_templates.helpers import SplittedModel
from tests.cross_fw.test_templates.helpers import TransposeConvTestModel
from tests.cross_fw.test_templates.test_bias_correction import TemplateTestBCAlgorithm
from tests.openvino.native.common import compare_nncf_graphs
from tests.openvino.native.common import convert_torch_model


class TestOVBCAlgorithm(TemplateTestBCAlgorithm):
    @staticmethod
    def list_to_backend_type(data: list) -> np.ndarray:
        return np.array(data)

    @staticmethod
    def get_backend() -> OVBiasCorrectionAlgoBackend:
        return OVBiasCorrectionAlgoBackend

    @staticmethod
    def backend_specific_model(model: torch.nn.Module, tmp_dir: str) -> ov.Model:
        return convert_torch_model(model, model.INPUT_SIZE)

    @staticmethod
    def fn_to_type(tensor) -> np.ndarray:
        return np.array(tensor)

    @staticmethod
    def get_transform_fn() -> callable:
        def transform_fn(data_item):
            tensor, _ = data_item
            return tensor

        return transform_fn

    @staticmethod
    def map_references(ref_biases: dict, model_cls: Any) -> dict[str, list]:
        node_names = {
            "/linear/MatMul": "MatMul_1",
            "/conv/ConvTranspose": "ConvolutionBackpropData_1",
            "/conv/Conv": "GroupConvolution_1" if model_cls is DepthwiseConvTestModel else "Convolution_1",
            **{f"/conv_{index}/Conv": f"Convolution_{index}" for index in range(1, 5)},
        }
        return {node_names[name]: bias for name, bias in ref_biases.items()}

    @staticmethod
    def remove_fq_from_inputs(model: ov.Model) -> ov.Model:
        graph = GraphConverter.create_nncf_graph(model)
        return remove_fq_from_inputs(model, graph)

    @staticmethod
    def compare_nncf_graphs(model: ov.Model, ref_path: str) -> None:
        return compare_nncf_graphs(model, ref_path)

    @staticmethod
    def check_bias(model: ov.Model, ref_biases: dict) -> None:
        nncf_graph = build_graph(model)
        for ref_name, ref_value in ref_biases.items():
            node = nncf_graph.get_node_by_name(ref_name)
            ref_value = np.array(ref_value)
            curr_value = get_bias_value(node, nncf_graph, model)
            curr_value = curr_value.reshape(ref_value.shape)
            assert np.all(np.isclose(curr_value, ref_value, atol=0.0001)), f"{curr_value} != {ref_value}"

    @pytest.mark.parametrize(
        "layer_name, ref_data",
        (
            (
                "Convolution_1",
                {
                    "collected_inputs": {
                        ("Concat_1", 1): ("Parameter_1", 0),
                        ("Convolution_1", 0): ("Concat_1", 0),
                    },
                    "subgraph_data": SubgraphData(
                        input_ids={("Convolution_1", 0)},
                        output_ids={("Slice_1", 0), ("MaxPool_1", 0), ("Slice_2", 0)},
                    ),
                },
            ),
            (
                "Convolution_2",
                {
                    "collected_inputs": {
                        ("Convolution_1", 0): ("Concat_1", 0),
                        ("Convolution_2", 0): ("MaxPool_1", 0),
                        ("Convolution_4", 0): ("Slice_1", 0),
                        ("Convolution_6", 0): ("Slice_2", 0),
                    },
                    "subgraph_data": SubgraphData(
                        input_ids={("Convolution_2", 0)},
                        output_ids={("Relu_2", 0)},
                    ),
                },
            ),
            (
                "Convolution_3",
                {
                    "collected_inputs": {
                        ("Convolution_1", 0): ("Concat_1", 0),
                        ("Convolution_2", 0): ("MaxPool_1", 0),
                        ("Convolution_3", 0): ("Relu_2", 0),
                        ("Convolution_4", 0): ("Slice_1", 0),
                        ("Convolution_6", 0): ("Slice_2", 0),
                    },
                    "subgraph_data": SubgraphData(
                        input_ids={("Convolution_1", 0), ("Convolution_3", 0)},
                        output_ids={("Slice_1", 0), ("Slice_2", 0)},
                    ),
                },
            ),
            (
                "Convolution_4",
                {
                    "collected_inputs": {
                        ("Convolution_4", 0): ("Slice_1", 0),
                        ("Convolution_6", 0): ("Slice_2", 0),
                    },
                    "subgraph_data": SubgraphData(
                        input_ids={("Convolution_4", 0)},
                        output_ids={("Relu_3", 0)},
                    ),
                },
            ),
            (
                "Convolution_6",
                {
                    "collected_inputs": {
                        ("Convolution_5", 0): ("Relu_3", 0),
                        ("Convolution_6", 0): ("Slice_2", 0),
                    },
                    "subgraph_data": SubgraphData(
                        input_ids={("Convolution_5", 0), ("Convolution_6", 0)},
                        output_ids={("Add_11", 0), ("Concat_2", 0)},
                    ),
                },
            ),
            (
                "Convolution_10",
                {
                    "collected_inputs": {
                        ("Convolution_8", 0): ("Add_9", 0),
                        ("Convolution_9", 0): ("Add_11", 0),
                        ("Convolution_10", 0): ("Concat_1", 0),
                    },
                    "subgraph_data": SubgraphData(
                        input_ids={
                            ("Convolution_8", 0),
                            ("Convolution_9", 0),
                            ("Convolution_10", 0),
                        },
                        output_ids={("Concat_3", 0)},
                    ),
                },
            ),
            (
                "MatMul_1",
                {
                    "collected_inputs": {
                        ("MatMul_1", 0): ("Reshape_1", 0),
                    },
                    "subgraph_data": SubgraphData(
                        input_ids={("MatMul_1", 0)},
                        output_ids={("Reshape_2", 0), ("Add_15", 0)},
                    ),
                },
            ),
        ),
    )
    def test__get_subgraph_data_for_node(self, quantized_test_model, layer_name, ref_data):
        return super().test__get_subgraph_data_for_node(quantized_test_model, layer_name, ref_data)

    @pytest.mark.parametrize(
        "model_cls, ref_stat_inputs_map",
        (
            (
                SplittedModel,
                {
                    ("Convolution_1", 0): ("Concat_1", 0),
                    ("Concat_1", 1): ("Parameter_1", 0),
                },
            ),
            (
                MultipleConvTestModel,
                {
                    ("Convolution_1", 0): ("Parameter_1", 0),
                    ("Convolution_3", 0): ("Parameter_1", 0),
                },
            ),
            (ConvTestModel, {("Convolution_1", 0): ("Parameter_1", 0)}),
            (DepthwiseConvTestModel, {("GroupConvolution_1", 0): ("Parameter_1", 0)}),
            (TransposeConvTestModel, {("ConvolutionBackpropData_1", 0): ("Parameter_1", 0)}),
        ),
    )
    def test_verify_collected_stat_inputs_map(self, model_cls, ref_stat_inputs_map, tmpdir):
        return super().test_verify_collected_stat_inputs_map(model_cls, ref_stat_inputs_map, tmpdir)
