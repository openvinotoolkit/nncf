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

from abc import abstractmethod
from typing import Any, Callable, TypeVar

import pytest

import nncf
from nncf import Scope
from nncf.common.factory import StatisticsAggregatorFactory
from nncf.common.graph.graph import NNCFNode
from nncf.common.tensor_statistics.collectors import AbsMaxReducer
from nncf.common.tensor_statistics.collectors import ShapeReducer
from nncf.parameters import ModelType
from nncf.quantization.advanced_parameters import AdvancedQuantizationParameters
from nncf.quantization.advanced_parameters import AdvancedSmoothQuantParameters
from nncf.quantization.advanced_parameters import OverflowFix
from nncf.quantization.algorithms.post_training.algorithm import PostTrainingQuantization
from nncf.quantization.algorithms.smooth_quant.algorithm import SmoothQuant
from nncf.quantization.algorithms.smooth_quant.backend import SmoothQuantAlgoBackend
from tests.cross_fw.test_templates.helpers import ConvTestModel
from tests.cross_fw.test_templates.helpers import LinearMultiShapeModel
from tests.cross_fw.test_templates.helpers import NonZeroLinearModel
from tests.cross_fw.test_templates.helpers import ShareWeghtsConvAndShareLinearModel
from tests.cross_fw.test_templates.helpers import get_static_dataset

TModel = TypeVar("TModel")
TTensor = TypeVar("TTensor")


class TemplateTestSQAlgorithm:
    @staticmethod
    def backend_supports_shared_layers() -> bool:
        """
        Returns False if backend does not support shared layers yet.
        """

    @staticmethod
    def fn_to_type(tensor) -> TTensor:
        return tensor

    @pytest.fixture
    @abstractmethod
    def inplace_statistics(self) -> bool:
        """
        Returns all possible values for inplace parameter.
        """

    @abstractmethod
    def get_node_name_map(self, model_cls) -> dict[str, str]:
        """
        Return backend specific map from the given model class labels
        to nncf_grpah nodes names.
        """

    @staticmethod
    @abstractmethod
    def get_transform_fn() -> Callable:
        """
        Get transformation function for dataset.
        """

    @staticmethod
    @abstractmethod
    def backend_specific_model(model: TModel, tmp_dir: str) -> TModel:
        """
        Return backend specific model.
        """

    @staticmethod
    @abstractmethod
    def check_scales(model: TModel, reference_values: dict[str, TTensor], model_cls) -> None:
        """
        Checking scales from model with references.
        """

    @staticmethod
    @abstractmethod
    def get_backend() -> type[SmoothQuantAlgoBackend]:
        """
        Returns backend-specific SmoothQuantAlgoBackend.
        """

    @staticmethod
    @abstractmethod
    def get_matmul_metatype():
        """
        Returns backend-specific MatMul metatype
        """

    @staticmethod
    def get_ignored_scope(model_cls: Any) -> Scope:
        """
        Returns quantization ignored scope for given model class.
        Default implementation is an empty ignored scope.
        """
        return Scope()

    @staticmethod
    def get_quantization_algorithm(ignored_scope: Scope):
        return PostTrainingQuantization(
            subset_size=1,
            model_type=ModelType.TRANSFORMER,
            ignored_scope=ignored_scope,
            advanced_parameters=AdvancedQuantizationParameters(
                overflow_fix=OverflowFix.DISABLE,
                smooth_quant_alphas=AdvancedSmoothQuantParameters(matmul=0.95, convolution=0.95),
                inplace_statistics=False,
            ),
        )

    @pytest.mark.parametrize(
        "model_cls, reference_values",
        (
            (
                LinearMultiShapeModel,
                {
                    ("MatMul1", "MatMul2"): [[[[1.0594617, 1.1019668, 1.2208323, 1.1003988]]]],
                    ("MatMul3",): [
                        [
                            [
                                0.3251956,
                                0.3326432,
                                1.5490624,
                                0.7233769,
                                0.3689916,
                                0.4845651,
                                1.2022541,
                                1.3118246,
                            ]
                        ]
                    ],
                    ("MatMul4",): [[[0.4699388], [0.3369332], [0.3674589]]],
                    ("MatMul5",): [[0.1242606]],
                    ("MatMul6",): [
                        [0.08709318, 0.08033343, 0.67289335, 0.33452678, 0.14223875, 0.19858328, 0.46314085, 0.68816555]
                    ],
                    ("MatMul7",): [0.25238913, 0.38786113, 0.15471783, 0.27681994, 0.53814197, 0.18316744],
                    ("MatMul8",): [1.562704, 1.1183096, 2.3738348, 2.382382, 0.9243705, 1.8179475],
                    ("Linear1",): [[[[1.1276343, 0.7605822]]]],
                    ("Linear2",): [[[[0.32575992, 0.33121374]]]],
                    ("Linear3", "Linear4"): [[[[0.33630377, 0.3288621, 0.9898262, 0.7217065]]]],
                },
            ),
            (
                ConvTestModel,
                {
                    ("Conv1",): [[[[1.0723]]]],
                },
            ),
        ),
    )
    def test_smooth_quant_algo(self, model_cls, reference_values, tmpdir):
        model = self.backend_specific_model(model_cls(), tmpdir)
        dataset = get_static_dataset(model_cls.INPUT_SIZE, self.get_transform_fn(), self.fn_to_type)

        quantization_algorithm = self.get_quantization_algorithm(self.get_ignored_scope(model_cls))
        graph = nncf.build_graph(model)
        quantized_model = quantization_algorithm.apply(model, graph, dataset=dataset)

        self.check_scales(quantized_model, reference_values, model_cls)

    @pytest.mark.parametrize(
        "model_cls, references",
        (
            (
                LinearMultiShapeModel,
                [
                    ("MatMul1", 0),
                    ("MatMul2", 0),
                    ("MatMul3", 0),
                    ("MatMul4", 1),
                    ("MatMul5", 1),
                    ("MatMul6", 0),
                    ("MatMul7", 0),
                    ("MatMul8", 1),
                    ("Linear1", 0),
                    ("Linear2", 0),
                    ("Linear3", 0),
                    ("Linear4", 0),
                ],
            ),
            (ConvTestModel, [("Conv1", 0)]),
            (ShareWeghtsConvAndShareLinearModel, []),
        ),
    )
    def test__get_nodes_to_smooth_data(self, model_cls, references, tmpdir):
        if not self.backend_supports_shared_layers() and model_cls is ShareWeghtsConvAndShareLinearModel:
            pytest.skip("Current backend does not support shared weights yet.")

        model = self.backend_specific_model(model_cls(), tmpdir)
        nncf_graph = nncf.build_graph(model)

        algo = SmoothQuant()
        algo._set_backend_entity(model)
        alpha_map = algo._get_alpha_map()
        smooth_data = algo._get_nodes_to_smooth_data(nncf_graph, alpha_map.keys())
        smooth_data = {node.node_name: input_act_port for node, input_act_port in smooth_data}

        name_map = self.get_node_name_map(model_cls)
        assert len(name_map) == len(smooth_data)
        matched = 0
        for ref_node_name, ref_port_id in references:
            if ref_node_name not in name_map:
                continue
            matched += 1
            assert smooth_data[name_map[ref_node_name]] == ref_port_id
        assert matched == len(smooth_data)

    def test_empty_stats(self, mocker, tmpdir):
        model_cls = NonZeroLinearModel
        model = self.backend_specific_model(model_cls(), tmpdir)
        dataset = get_static_dataset(model_cls.INPUT_SIZE, self.get_transform_fn(), self.fn_to_type)

        graph = nncf.build_graph(model)
        algo = SmoothQuant(subset_size=1, inplace_statistics=False)
        algo_statistic_points = algo.get_statistic_points(model, graph)
        statistics_aggregator = StatisticsAggregatorFactory.create(model, dataset)
        statistics_aggregator.register_statistic_points(algo_statistic_points)
        statistics_aggregator.collect_statistics(model, graph)

        weight_update_mock = mocker.MagicMock()
        scale_insertion_mock = mocker.MagicMock()
        backend_entity = algo._backend_entity
        backend_entity.weight_update_command = weight_update_mock
        backend_entity.scale_insertion_command = scale_insertion_mock
        algo._set_backend_entity = lambda model: backend_entity

        mocked_transformer = mocker.MagicMock()
        empty_shapes = [
            (node, port, ()) for node, port in algo._get_nodes_to_smooth_data(graph, algo._get_alpha_map().keys())
        ]
        mocker.patch("nncf.common.factory.ModelTransformerFactory.create", return_value=mocked_transformer)
        mocker.patch(
            "nncf.quantization.algorithms.smooth_quant.algorithm.SmoothQuant._retrieve_shape", return_value=empty_shapes
        )
        algo.apply(model, graph, algo_statistic_points)

        mocked_transformer.transform.assert_called_once()
        arg = mocked_transformer.transform.call_args.args[0]
        assert len(arg.transformations) == 2

        mm_metatype = self.get_matmul_metatype()
        target_matmul = [node for node in graph.topological_sort() if node.metatype in mm_metatype][1]

        # Check weights update command
        weight_update_mock.assert_called_once()
        assert target_matmul == target_matmul

        # Check scale insertion command
        scale_insertion_mock.assert_called_once()
        target_nodes = scale_insertion_mock.call_args.args[3]
        assert target_nodes == [target_matmul]

    def test_get_activation_channel_axis(self, node_metatype, layer_attributes, port_id, reference_value):
        backend = self.get_backend()

        attributes = {
            NNCFNode.METATYPE_ATTR: node_metatype,
            NNCFNode.LAYER_ATTRIBUTES: layer_attributes,
            NNCFNode.NODE_NAME_ATTR: "test_node",
            NNCFNode.ID_NODE_ATTR: 0,
        }
        node = NNCFNode(attributes)

        if reference_value is nncf.InternalError:
            with pytest.raises(
                nncf.InternalError, match=f"{node.metatype.name} can not take more than 2 input tensors."
            ):
                backend.get_activation_channel_axis(node, port_id)
        else:
            activation_channel_axis = backend.get_activation_channel_axis(node, port_id)
            assert activation_channel_axis == reference_value

    def test_get_weight_channel_axis(self, node_metatype, layer_attributes, reference_value):
        backend = self.get_backend()

        attributes = {
            NNCFNode.METATYPE_ATTR: node_metatype,
            NNCFNode.LAYER_ATTRIBUTES: layer_attributes,
            NNCFNode.NODE_NAME_ATTR: "test_node",
            NNCFNode.ID_NODE_ATTR: 0,
        }
        node = NNCFNode(attributes)

        try:
            activation_channel_axis = backend.get_weight_channel_axis(node)
        except RuntimeError as e:
            if isinstance(e, reference_value):
                pytest.xfail("Expected exception")

        assert activation_channel_axis == reference_value

    def test_reducers_cls(self):
        backend = self.get_backend()
        assert backend.get_abs_max_reducer_cls() is AbsMaxReducer
        assert backend.get_shape_reducer_cls() is ShapeReducer

    def test_ignored_scope(self, tmpdir):
        model = self.backend_specific_model(LinearMultiShapeModel(), tmpdir)
        nncf_graph = nncf.build_graph(model)
        name_map = self.get_node_name_map(LinearMultiShapeModel)
        ignored_node = name_map["Linear1"]
        kept_node = name_map["Linear2"]

        non_weight_node = next(
            node.node_name
            for node in nncf_graph.get_all_nodes()
            if node.node_name not in {ignored_node, kept_node}
        )

        algo = SmoothQuant(ignored_scope=Scope(names=[ignored_node, non_weight_node], validate=True))
        algo._set_backend_entity(model)
        smooth_data = algo._get_nodes_to_smooth_data(nncf_graph, algo._get_alpha_map().keys())
        smoothed_nodes = {node.node_name for node, _ in smooth_data}

        assert ignored_node not in smoothed_nodes
        assert kept_node in smoothed_nodes

        stat_points = algo.get_statistic_points(model, nncf_graph)
        stat_nodes = {sp.target_point.target_node_name for sps in stat_points.values() for sp in sps}
        assert ignored_node not in stat_nodes
        assert kept_node in stat_nodes

        SmoothQuant(ignored_scope=Scope(names=["non_existent_node"], validate=False)).get_statistic_points(
            model, nncf_graph
        )

        with pytest.raises(nncf.ValidationError):
            SmoothQuant(ignored_scope=Scope(names=["non_existent_node"], validate=True)).get_statistic_points(
                model, nncf_graph
            )
