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

import inspect
import os
from collections import defaultdict
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Callable
from unittest.mock import patch

import numpy as np
import openvino as ov
import pandas as pd
import pytest
from openvino import opset13 as opset

import nncf
import nncf.openvino.optimized_functions as opt_fns
from nncf import CompressWeightsMode
from nncf import SensitivityMetric
from nncf.common.factory import build_graph
from nncf.common.tensor_statistics.collectors import AggregatorBase
from nncf.common.utils.debug import nncf_debug
from nncf.common.utils.helpers import set_env_variable
from nncf.data.dataset import Dataset
from nncf.openvino.cpu_info import is_arm_cpu
from nncf.openvino.graph.model_transformer import OVModelTransformer
from nncf.openvino.graph.node_utils import get_const_value_as_numpy_tensor
from nncf.openvino.optimized_functions import astype
from nncf.parameters import BackupMode
from nncf.parameters import CompressionFormat
from nncf.quantization import compress_weights
from nncf.quantization.advanced_parameters import AdvancedAdaptiveCodebookParameters as CodebookParams
from nncf.quantization.advanced_parameters import AdvancedCompressionParameters
from nncf.quantization.advanced_parameters import AdvancedCompressionParameters as CompressionParams
from nncf.quantization.advanced_parameters import AdvancedGPTQParameters as GPTQParams
from nncf.quantization.advanced_parameters import AdvancedLoraCorrectionParameters as LoraParams
from nncf.quantization.advanced_parameters import GroupSizeFallbackMode
from nncf.quantization.algorithms.weight_compression.config import WeightCompressionConfig
from nncf.quantization.algorithms.weight_compression.config import WeightCompressionParameters
from nncf.quantization.algorithms.weight_compression.mixed_precision import MIXED_PRECISION_CRITERIA
from nncf.quantization.algorithms.weight_compression.openvino_backend import OVWeightCompressionAlgoBackend
from nncf.quantization.algorithms.weight_compression.weight_lowering import MIN_INPUT_SIZE_FOR_OPTIMIZED_COMPRESSION
from nncf.quantization.algorithms.weight_compression.weight_lowering import _calculate_float_quantized_weight
from nncf.quantization.algorithms.weight_compression.weight_lowering import _calculate_normalized_weight
from nncf.quantization.algorithms.weight_compression.weight_lowering import do_float_dequantization
from nncf.quantization.algorithms.weight_compression.weight_lowering import do_float_quantization
from nncf.quantization.algorithms.weight_compression.weight_lowering import do_integer_quantization
from nncf.quantization.algorithms.weight_compression.weight_lowering import get_integer_quantization_error
from nncf.quantization.algorithms.weight_compression.weight_lowering import reshape_weight_for_grouped_quantization
from nncf.scopes import Scope
from nncf.tensor import Tensor
from nncf.tensor import TensorDataType
from tests.cross_fw.shared.comparator import compare_stats
from tests.cross_fw.shared.json import dump_to_json
from tests.cross_fw.shared.json import load_json
from tests.cross_fw.test_templates.template_test_weights_compression import ACTIVATION
from tests.cross_fw.test_templates.template_test_weights_compression import TemplateWeightCompression
from tests.openvino.native.common import get_actual_reference_for_current_openvino
from tests.openvino.native.models import AWQActMatmulModel
from tests.openvino.native.models import AWQMatmulModel
from tests.openvino.native.models import AWQModel
from tests.openvino.native.models import AWQModel_fp16_overlow
from tests.openvino.native.models import DifferentChannelSizeMatmulModel
from tests.openvino.native.models import EmbeddingMatmulConvModel
from tests.openvino.native.models import GatherAndMatmulShareData
from tests.openvino.native.models import GatherWithTwoReductionAxes
from tests.openvino.native.models import GroupedMatMulModel
from tests.openvino.native.models import IdentityMatmul
from tests.openvino.native.models import IntegerModel
from tests.openvino.native.models import MatMul
from tests.openvino.native.models import ModelNamedConsts
from tests.openvino.native.models import OVReferenceModel
from tests.openvino.native.models import Phi3dot5RoPEModel
from tests.openvino.native.models import RoPEModelWC
from tests.openvino.native.models import SAMPEModel
from tests.openvino.native.models import SequentialMatmulModel
from tests.openvino.native.models import SimpleMoEModel
from tests.openvino.native.models import WeightsModel
from tests.openvino.native.quantization.test_fq_params_calculation import REFERENCE_SCALES_DIR

SCOPED_CONFIGS_REFERENCES_DIR = Path("references_scoped_configs")

TEST_MODELS = {
    IntegerModel: ["matmul_2_data", "gather_2_data", "matmul_1_data"],
    WeightsModel: ["weights_0", "weights_1"],
}

DATA_BASED_SENSITIVITY_METRICS = (
    SensitivityMetric.HESSIAN_INPUT_ACTIVATION,
    SensitivityMetric.MEAN_ACTIVATION_VARIANCE,
    SensitivityMetric.MAX_ACTIVATION_VARIANCE,
    SensitivityMetric.MEAN_ACTIVATION_MAGNITUDE,
)

ALL_SENSITIVITY_METRICS = DATA_BASED_SENSITIVITY_METRICS + (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR,)

INT8_MODES = (CompressWeightsMode.INT8_SYM, CompressWeightsMode.INT8_ASYM)
INT4_NF4_MODES = (CompressWeightsMode.INT4_SYM, CompressWeightsMode.INT4_ASYM, CompressWeightsMode.NF4)
INT4_MODES = (CompressWeightsMode.INT4_SYM, CompressWeightsMode.INT4_ASYM)
INT2_3_MODES = (CompressWeightsMode.INT2_SYM, CompressWeightsMode.INT3_SYM)


class LMLinearModel(OVReferenceModel):
    OUTPUT_DIM = 32
    HIDDEN_DIM = 16
    INPUT_SHAPE = [1, 24, HIDDEN_DIM]  # [B, SeqLen, HiddenDim]

    def _create_ov_model(
        self, transpose_b: bool = True, transpose_a: bool = False, input_shape: list[int] | None = None
    ):
        self._input_shape = self.INPUT_SHAPE if input_shape is None else input_shape
        hdim_axis = -2 if transpose_a else -1
        self._hidden_dim = self._input_shape[hdim_axis]
        input_1 = opset.parameter(self._input_shape, name="Input")
        weight_shape = self.get_weight_shape(transpose_b)
        data = self._rng.random(weight_shape).astype(np.float32)
        opset_constant = opset.constant(data, name="Weights")
        matmul = opset.matmul(input_1, opset_constant, transpose_a=transpose_a, transpose_b=transpose_b, name="MatMul")
        result = opset.result(matmul, name="Result")
        result.get_output_tensor(0).set_names(set(["Result"]))
        model = ov.Model([result], [input_1])
        return model

    @property
    def hidden_dim(self):
        return self._hidden_dim

    def get_weight_shape(self, transpose_b: bool = True):
        return [self.OUTPUT_DIM, self.hidden_dim] if transpose_b else [self.hidden_dim, self.OUTPUT_DIM]


def get_next_node(node):
    target_inputs = node.output(0).get_target_inputs()
    assert len(target_inputs) == 1
    next_node = next(iter(target_inputs)).get_node()
    return next_node


def get_prev_node(op: ov.Node, input_port_ids: list[int]) -> ov.Node:
    next_node = op.input_value(input_port_ids[0]).get_node()
    if len(input_port_ids) == 1:
        return next_node
    return get_prev_node(next_node, input_port_ids[1:])


def get_shape_for_second_input(op_with_weights: ov.Node) -> list[int]:
    return list(op_with_weights.inputs()[1].get_shape())


def check_int8_node(op: ov.Node, mode: CompressWeightsMode = CompressWeightsMode.INT8_ASYM):
    dtype = ov.Type.u8 if mode == CompressWeightsMode.INT8_ASYM else ov.Type.i8
    assert op.get_element_type() == dtype
    compressed_weight = get_const_value_as_numpy_tensor(op)
    stats = {"compressed_weight": compressed_weight}

    convert_node = get_next_node(op)
    assert convert_node.get_type_name() == "Convert"

    if mode == CompressWeightsMode.INT8_ASYM:
        sub_node = get_next_node(convert_node)
        assert sub_node.get_type_name() == "Subtract"

        convert_node = sub_node.input_value(1).get_node()
        assert convert_node.get_type_name() == "Convert"

        zero_point_node = convert_node.input_value(0).get_node()
        zero_point = get_const_value_as_numpy_tensor(zero_point_node)
        stats["zero_point"] = zero_point
        reduced_weight_shape = list(op.shape)
        reduced_weight_shape[-1] = 1
        assert list(zero_point_node.shape) == reduced_weight_shape
        mul_node = get_next_node(sub_node)
    else:
        mul_node = get_next_node(convert_node)

    assert mul_node.get_type_name() == "Multiply"
    scale_node = mul_node.input_value(1).get_node()
    scale = get_const_value_as_numpy_tensor(scale_node)
    stats["scale"] = scale
    return stats


def check_int4_grouped(op: ov.Node, mode: CompressWeightsMode, group_size: int = 3):
    dtype = ov.Type.u4 if mode == CompressWeightsMode.INT4_ASYM else ov.Type.i4
    assert op.get_element_type() == dtype

    compressed_weight = astype(Tensor(op.get_tensor_view()), TensorDataType.float16)
    stats = {"compressed_weight": compressed_weight.as_numpy_tensor().data}

    weight_shape = op.shape
    # NOTE: get_const_value_as_numpy_tensor doesn't work for 4-bit types
    assert list(weight_shape)[-1] == group_size
    reduced_weight_shape = list(weight_shape)
    reduced_weight_shape[-1] = 1

    convert_node = get_next_node(op)
    assert convert_node.get_type_name() == "Convert"

    if mode == CompressWeightsMode.INT4_ASYM:
        sub_node = get_next_node(convert_node)
        assert sub_node.get_type_name() == "Subtract"

        convert_node = sub_node.input_value(1).get_node()
        assert convert_node.get_type_name() == "Convert"

        zero_point_node = convert_node.input_value(0).get_node()
        assert zero_point_node.get_element_type() == dtype
        assert list(zero_point_node.shape) == reduced_weight_shape

        zp = astype(Tensor(zero_point_node.get_tensor_view()), TensorDataType.float16)
        stats["zero_point"] = zp.as_numpy_tensor().data

        mul_node = get_next_node(sub_node)
    else:
        mul_node = get_next_node(convert_node)

    assert mul_node.get_type_name() == "Multiply"
    scale_node = mul_node.input_value(1).get_node()
    assert list(scale_node.shape) == reduced_weight_shape

    reshape_node = get_next_node(mul_node)
    assert reshape_node.get_type_name() == "Reshape"

    convert_node = get_next_node(reshape_node)
    assert convert_node.get_type_name() == "Convert"

    stats["scale"] = get_const_value_as_numpy_tensor(scale_node)
    return stats


def check_fp(op: ov.Node, mode: CompressWeightsMode, group_size: int = 3):
    dtype = (
        ov.Type.f4e2m1
        if mode in (CompressWeightsMode.MXFP4, CompressWeightsMode.FP4, CompressWeightsMode.NVFP4)
        else ov.Type.f8e4m3
    )
    assert op.get_element_type() == dtype

    compressed_weight = astype(Tensor(op.get_tensor_view()), TensorDataType.float16)
    stats = {"compressed_weight": compressed_weight.as_numpy_tensor().data}

    weight_shape = op.shape
    # NOTE: get_const_value_as_numpy_tensor doesn't work for 4-bit types
    assert list(weight_shape)[-1] == group_size
    reduced_weight_shape = list(weight_shape)
    reduced_weight_shape[-1] = 1

    convert_node = get_next_node(op)
    assert convert_node.get_type_name() == "Convert"

    mul_node = get_next_node(convert_node)
    assert mul_node.get_type_name() == "Multiply"
    scale_node = get_prev_node(mul_node, [1])
    assert list(scale_node.shape) == reduced_weight_shape
    if mode == CompressWeightsMode.NVFP4:
        sec_order_scale = get_prev_node(scale_node, [0, 1])
        stats["sec_order_scale"] = get_const_value_as_numpy_tensor(sec_order_scale)

    if mode in (CompressWeightsMode.MXFP8_E4M3, CompressWeightsMode.MXFP4, CompressWeightsMode.NVFP4):
        # Propagate through a convert node

        scale_node = get_prev_node(scale_node, [0])
        if mode == CompressWeightsMode.NVFP4:
            scale_node = get_prev_node(scale_node, [0, 0])

    stats["scale"] = get_const_value_as_numpy_tensor(scale_node)

    reshape_node = get_next_node(mul_node)
    assert reshape_node.get_type_name() == "Reshape"

    if mode in (CompressWeightsMode.MXFP4, CompressWeightsMode.MXFP8_E4M3):
        assert mul_node.get_element_type() == ov.Type.f32
    else:
        convert_node = get_next_node(reshape_node)
        assert convert_node.get_type_name() == "Convert"

    return stats


def check_nf4_grouped(op: ov.Node, group_size: int = 3):
    assert op.get_element_type() == ov.Type.nf4

    compressed_weight = astype(Tensor(op.get_tensor_view()), TensorDataType.float16)
    stats = {"compressed_weight": compressed_weight.as_numpy_tensor().data}

    weight_shape = op.shape
    # NOTE: get_const_value_as_numpy_tensor doesn't work for 4-bit types
    assert list(weight_shape)[-1] == group_size
    reduced_weight_shape = list(weight_shape)
    reduced_weight_shape[-1] = 1

    convert_node = get_next_node(op)
    assert convert_node.get_type_name() == "Convert"

    mul_node = get_next_node(convert_node)
    assert mul_node.get_type_name() == "Multiply"
    scale_node = mul_node.input_value(1).get_node()
    assert list(scale_node.shape) == reduced_weight_shape

    reshape_node = get_next_node(mul_node)
    assert reshape_node.get_type_name() == "Reshape"

    convert_node = get_next_node(reshape_node)
    assert convert_node.get_type_name() == "Convert"
    stats["scale"] = get_const_value_as_numpy_tensor(scale_node)
    return stats


def check_codebook_grouped(op: ov.Node, group_size: int = 3, dtype=ov.Type.f8e4m3):
    assert op.get_element_type() == dtype

    if dtype == ov.Type.f16:
        convert_node = op
    else:
        convert_node = get_next_node(op)
        assert convert_node.get_type_name() == "Convert"

    gather_node = get_next_node(convert_node)
    assert gather_node.get_type_name() == "Gather"

    weight_shape = gather_node.shape
    # NOTE: get_const_value_as_numpy_tensor doesn't work for 4-bit types
    assert list(weight_shape)[-1] == group_size
    reduced_weight_shape = list(weight_shape)
    reduced_weight_shape[-1] = 1

    mul_node = get_next_node(gather_node)
    assert mul_node.get_type_name() == "Multiply"
    scale_node = mul_node.input_value(1).get_node()
    assert list(scale_node.shape) == reduced_weight_shape

    reshape_node = get_next_node(mul_node)
    assert reshape_node.get_type_name() == "Reshape"

    convert_node = get_next_node(reshape_node)
    assert convert_node.get_type_name() == "Convert"

    return {"scale": get_const_value_as_numpy_tensor(scale_node)}


def check_codebook_indexes(op: ov.Node, dtype=ov.Type.u4):
    assert op.get_element_type() == dtype

    if dtype == ov.Type.u4:
        convert_node = get_next_node(op)
        assert convert_node.get_type_name() == "Convert"
    else:
        convert_node = op

    gather_node = get_next_node(convert_node)
    assert gather_node.get_type_name() == "Gather"

    return {
        "indexes": get_const_value_as_numpy_tensor(op),
    }


def check_int4_sym_grouped(op: ov.Node):
    return check_int4_grouped(op, mode=CompressWeightsMode.INT4_SYM)


def check_int4_asym_grouped(op: ov.Node):
    return check_int4_grouped(op, mode=CompressWeightsMode.INT4_ASYM)


def check_int8_sym(op: ov.Node):
    return check_int8_node(op, mode=CompressWeightsMode.INT8_SYM)


def check_mxfp4(op: ov.Node):
    return check_fp(op, mode=CompressWeightsMode.MXFP4, group_size=32)


def check_mxfp8(op: ov.Node):
    return check_fp(op, mode=CompressWeightsMode.MXFP8_E4M3, group_size=32)


def check_fp8(op: ov.Node):
    return check_fp(op, mode=CompressWeightsMode.FP8_E4M3, group_size=3)


def check_fp4(op: ov.Node):
    return check_fp(op, mode=CompressWeightsMode.FP4, group_size=3)


def check_nvfp4(op: ov.Node):
    return check_fp(op, mode=CompressWeightsMode.NVFP4, group_size=16)


def get_mixed_mapping(primary_fn: Callable, list_layers: list[str]):
    if primary_fn in (check_fp8, check_fp4):
        backup_fn = check_fp8
    elif primary_fn in (check_mxfp4, check_mxfp8):
        backup_fn = check_mxfp8
    else:
        backup_fn = check_int8_node

    mapping = {node_name: backup_fn for node_name in list_layers}
    primary_node_name = TEST_MODELS[IntegerModel][0]
    mapping[primary_node_name] = primary_fn
    return mapping


@pytest.mark.parametrize(
    ("mode", "group_size", "check_fn_per_node_map"),
    (
        (CompressWeightsMode.INT8_ASYM, -1, {node_name: check_int8_node for node_name in TEST_MODELS[IntegerModel]}),
        (CompressWeightsMode.INT8_SYM, -1, {node_name: check_int8_sym for node_name in TEST_MODELS[IntegerModel]}),
        (CompressWeightsMode.INT4_SYM, 3, get_mixed_mapping(check_int4_sym_grouped, TEST_MODELS[IntegerModel])),
        (CompressWeightsMode.INT4_ASYM, 3, get_mixed_mapping(check_int4_asym_grouped, TEST_MODELS[IntegerModel])),
        (CompressWeightsMode.NF4, 3, get_mixed_mapping(check_nf4_grouped, TEST_MODELS[IntegerModel])),
        (CompressWeightsMode.CB4, 3, get_mixed_mapping(check_codebook_grouped, TEST_MODELS[IntegerModel])),
        (CompressWeightsMode.MXFP4, 32, get_mixed_mapping(check_mxfp4, TEST_MODELS[IntegerModel])),
        (CompressWeightsMode.MXFP8_E4M3, 32, get_mixed_mapping(check_mxfp8, TEST_MODELS[IntegerModel])),
        (CompressWeightsMode.FP8_E4M3, 3, get_mixed_mapping(check_fp8, TEST_MODELS[IntegerModel])),
        (CompressWeightsMode.FP4, 3, get_mixed_mapping(check_fp4, TEST_MODELS[IntegerModel])),
        (CompressWeightsMode.NVFP4, 16, get_mixed_mapping(check_nvfp4, TEST_MODELS[IntegerModel])),
    ),
)
def test_compare_compressed_weights(mode, group_size, check_fn_per_node_map):
    mode_vs_dim3 = {
        CompressWeightsMode.MXFP4: 32,
        CompressWeightsMode.MXFP8_E4M3: 32,
        CompressWeightsMode.NVFP4: 16,
    }
    model = IntegerModel(
        dim2=group_size if group_size > 0 else 3,
        dim3=mode_vs_dim3.get(
            mode,
            6,
        ),
        positive_w=False,
    ).ov_model
    compressed_model = compress_weights(model, mode=mode, group_size=group_size)
    actual_stats = {}
    for op in compressed_model.get_ops():
        op_name = op.get_friendly_name()
        if op.get_type_name() == "Constant" and op_name in check_fn_per_node_map:
            check_fn = check_fn_per_node_map[op_name]
            actual_stats[op_name] = check_fn(op)

    ref_stats_path = get_actual_reference_for_current_openvino(
        REFERENCE_SCALES_DIR / f"IntegerModel_compressed_weights_{mode.value}.json"
    )

    if os.getenv("NNCF_TEST_REGEN_DOT") is not None:
        dump_to_json(ref_stats_path, actual_stats)

    ref_stats = load_json(ref_stats_path)
    compare_stats(ref_stats, actual_stats)


@pytest.mark.parametrize(
    "codebook, codebook_dtype, index_dtype, name",
    [
        (np.array([i for i in range(16)], np.uint8), ov.Type.u8, ov.Type.u4, "u8_u4"),
        (np.array([0.1 * i for i in range(-8, 8)], np.float16), ov.Type.f16, ov.Type.u4, "f16_u4"),
        (
            Tensor(np.array([0.35 * i for i in range(-10, 11)], np.float16))
            .as_openvino_tensor()
            .astype(TensorDataType.f8e4m3),
            ov.Type.f8e4m3,
            ov.Type.u8,
            "f8e4m3_u8",
        ),
        (
            Tensor(np.array([i for i in range(-10, 11)], np.int8)).as_openvino_tensor().astype(TensorDataType.int8),
            ov.Type.i8,
            ov.Type.u8,
            "i8_u8",
        ),
    ],
)
def test_codebook_compression_for_different_dtypes(codebook, codebook_dtype, index_dtype, name):
    group_size = 3
    model = IntegerModel(dim2=group_size, positive_w=False).ov_model

    compressed_model = compress_weights(
        model,
        mode=CompressWeightsMode.CODEBOOK,
        group_size=group_size,
        advanced_parameters=nncf.AdvancedCompressionParameters(codebook=codebook),
    )
    actual_stats = {}
    for op in compressed_model.get_ops():
        op_name = op.get_friendly_name()
        if op.get_type_name() == "Constant":
            if op_name == "matmul_2_data":
                actual_stats[op_name] = check_codebook_grouped(op, group_size=group_size, dtype=codebook_dtype)
            elif op_name == "matmul_2_data_nncf_codebook_idxs":
                actual_stats[op_name] = check_codebook_indexes(op, dtype=index_dtype)

    ref_stats_path = get_actual_reference_for_current_openvino(
        REFERENCE_SCALES_DIR / f"IntegerModel_codebook_{name}.json"
    )

    if os.getenv("NNCF_TEST_REGEN_DOT") is not None:
        dump_to_json(ref_stats_path, actual_stats)

    ref_stats = load_json(ref_stats_path)
    compare_stats(ref_stats, actual_stats)


@pytest.mark.parametrize("metric", DATA_BASED_SENSITIVITY_METRICS)
def test_gather_in_4_bit_if_all_layers_with_data(metric):
    dim1 = 2  # sequence length dimension
    dim2 = 7
    max_input_value = 6
    model = IntegerModel(
        dim1=dim1, dim2=dim2, max_input_value=max_input_value, add_batch_dimension=True, positive_w=False
    ).ov_model

    input_shape = (dim1, dim2, dim1)
    n_inputs = input_shape[0] * input_shape[1] * input_shape[2]
    n_copies = int(np.ceil(n_inputs / (max_input_value + 1)))
    # Rolling is needed to ensure non-zero variance
    input_ = [np.roll(np.arange(max_input_value + 1), i + 1) for i in range(n_copies)]
    input_ = np.hstack(input_)[:n_inputs]
    input_ = input_.reshape(input_shape)

    dataset = Dataset([input_])
    compressed_model = compress_weights(
        model,
        mode=CompressWeightsMode.INT4_SYM,
        ratio=0.5,
        group_size=1,
        all_layers=True,
        sensitivity_metric=metric,
        dataset=dataset,
    )
    int4_reference_node_names = ["gather_2_data"]
    nodes_map = {op.get_friendly_name(): op for op in compressed_model.get_ordered_ops()}
    for node_name in int4_reference_node_names:
        node = nodes_map[node_name]
        assert node.get_type_name() == "Constant"
        assert node.get_element_type() == ov.Type.i4


def test_gather_can_be_8_bit_if_all_layers_without_data():
    model = IntegerModel(positive_w=True).ov_model
    compressed_model = compress_weights(
        model,
        mode=CompressWeightsMode.INT4_SYM,
        ratio=0.5,
        group_size=1,
        all_layers=True,
    )
    int8_reference_node_names = ["gather_2_data", "gather_2_data/zero_point"]
    nodes_map = {op.get_friendly_name(): op for op in compressed_model.get_ordered_ops()}
    for node_name in int8_reference_node_names:
        node = nodes_map[node_name]
        assert node.get_type_name() == "Constant"
        assert node.get_element_type() == ov.Type.u8


@pytest.mark.parametrize("mode", (CompressWeightsMode.INT8_SYM, CompressWeightsMode.INT8_ASYM))
def test_conv_in_8_bit_if_mode_8bit(mode):
    model = WeightsModel().ov_model
    compressed_model = compress_weights(model, mode=mode)
    int8_reference_node_names = ["conv_weights_0", "conv_weights_1"]
    nodes_map = {op.get_friendly_name(): op for op in compressed_model.get_ordered_ops()}
    dtype = ov.Type.u8 if mode == CompressWeightsMode.INT8_ASYM else ov.Type.i8
    for node_name in int8_reference_node_names:
        node = nodes_map[node_name]
        assert node.get_type_name() == "Constant"
        assert node.get_element_type() == dtype


@pytest.mark.parametrize("all_layers", (True, False))
def test_conv_in_8_bit_if_mode_4bit(all_layers):
    model = WeightsModel().ov_model
    compressed_model = compress_weights(
        model,
        mode=CompressWeightsMode.INT4_SYM,
        ratio=1,
        group_size=1,
        all_layers=all_layers,
    )
    for op in compressed_model.get_ordered_ops():
        if op.get_type_name() == "Constant":
            if op.get_friendly_name() in [
                "conv_weights_0",
                "conv_weights_0/zero_point",
                "conv_weights_1",
                "conv_weights_1/zero_point",
            ]:
                assert ov.Type.u8 == op.get_element_type()
            elif op.get_friendly_name() in ["weights_1", "weights_1/zero_point"]:
                assert ov.Type.i4 == op.get_element_type()
            elif op.get_friendly_name() in ["weights_0", "weights_0/zero_point"]:
                dtype = ov.Type.i4 if all_layers else ov.Type.u8
                assert dtype == op.get_element_type()


def test_gather_can_be_4_bit_if_all_layers_without_data():
    model = IntegerModel(positive_w=False).ov_model
    compressed_model = compress_weights(
        model,
        mode=CompressWeightsMode.INT4_SYM,
        ratio=1,
        group_size=1,
        all_layers=True,
    )
    int4_reference_node_names = ["gather_2_data"]
    nodes_map = {op.get_friendly_name(): op for op in compressed_model.get_ordered_ops()}
    for node_name in int4_reference_node_names:
        node = nodes_map[node_name]
        assert node.get_type_name() == "Constant"
        assert node.get_element_type() == ov.Type.i4


@pytest.mark.parametrize("metric", ALL_SENSITIVITY_METRICS)
def test_gather_in_8_bit_if_not_all_layers(metric):
    model = IntegerModel(add_batch_dimension=True, positive_w=False).ov_model
    dataset = Dataset([np.ones([1, 7, 1])])
    compressed_model = compress_weights(
        model,
        mode=CompressWeightsMode.INT4_SYM,
        ratio=0.5,
        group_size=1,
        all_layers=False,
        sensitivity_metric=metric,
        dataset=dataset,
    )
    int8_reference_node_names = ["gather_2_data", "gather_2_data/zero_point"]
    nodes_map = {op.get_friendly_name(): op for op in compressed_model.get_ordered_ops()}
    for node_name in int8_reference_node_names:
        node = nodes_map[node_name]
        assert node.get_type_name() == "Constant"
        assert node.get_element_type() == ov.Type.u8


@pytest.mark.parametrize("mode", (CompressWeightsMode.INT8_SYM, CompressWeightsMode.INT8_ASYM))
def test_quantize_Gather_with_multiple_reduction_axes_in_8bit(mode):
    model = GatherWithTwoReductionAxes().ov_model
    compressed_model = compress_weights(model, mode=mode)
    dtype = ov.Type.u8 if mode == CompressWeightsMode.INT8_ASYM else ov.Type.i8
    for op in compressed_model.get_ordered_ops():
        if op.get_type_name() == "Constant" and op.get_friendly_name() == "gather_1_data":
            assert op.get_element_type() == dtype


@pytest.mark.parametrize("mode", (CompressWeightsMode.INT4_SYM, CompressWeightsMode.INT4_ASYM))
@pytest.mark.parametrize("all_layers", (True, False))
def test_quantize_Gather_with_multiple_reduction_axes_if_mode_4bit(mode, all_layers):
    model = GatherWithTwoReductionAxes().ov_model
    compressed_model = compress_weights(model, mode=mode, all_layers=all_layers)
    for op in compressed_model.get_ordered_ops():
        if op.get_type_name() == "Constant" and op.get_friendly_name() == "gather_1_data":
            assert op.get_element_type() == ov.Type.u8


@pytest.mark.parametrize("mode", (CompressWeightsMode.INT4_SYM, CompressWeightsMode.INT4_ASYM))
def test_shared_gather(mode):
    weight_name_vs_type = {
        "gather_2_data": ov.Type.u8,
        "shared_data": ov.Type.u8,
        "matmul_1_data": ov.Type.i4 if mode == CompressWeightsMode.INT4_SYM else ov.Type.u4,
    }
    model = GatherAndMatmulShareData().ov_model
    compressed_model = compress_weights(model, mode=mode, group_size=3)
    for op in compressed_model.get_ordered_ops():
        op_name = op.get_friendly_name()
        if op.get_type_name() == "Constant" and op_name in weight_name_vs_type:
            assert op.get_element_type() == weight_name_vs_type[op_name]


@pytest.mark.parametrize("all_layers", (True, False))
def test_shared_gather_all_layers(all_layers):
    weight_name_vs_type = {
        "gather_2_data": ov.Type.u4 if all_layers else ov.Type.u8,
        "shared_data": ov.Type.u4 if all_layers else ov.Type.u8,
        "matmul_1_data": ov.Type.u4,
    }
    model = GatherAndMatmulShareData().ov_model
    compressed_model = compress_weights(model, mode=CompressWeightsMode.INT4_ASYM, group_size=-1, all_layers=all_layers)
    for op in compressed_model.get_ordered_ops():
        op_name = op.get_friendly_name()
        if op.get_type_name() == "Constant" and op_name in weight_name_vs_type:
            assert op.get_element_type() == weight_name_vs_type[op_name]


@dataclass
class QuantErrorDesc:
    weight: list[float]
    ref_error: int = 0
    axis: tuple[int, ...] = (1,)
    name: str = ""
    atol: float = None
    config: WeightCompressionConfig = field(default_factory=WeightCompressionConfig)

    def __str__(self):
        prefix = "exact_match_" if self.ref_error == 0 else ""
        name = self.name.replace(" ", "_") if self.name else self.__class__.__name__
        return prefix + name


SCALE_1 = 1.2
SCALE_2 = 3.4
SCALE_3 = 5.6
SCALE_4 = 7.8
LINSPACE = np.arange(0, 256, 17, dtype=np.float32)

TWO_ROWS_LINSPACE = np.vstack((LINSPACE * SCALE_1, LINSPACE * SCALE_2))

LINSPACE_INT4_ASYM = np.arange(0, 16, dtype=np.float32)
TWO_ROWS_LINSPACE_INT4_ASYM = np.vstack((LINSPACE_INT4_ASYM * SCALE_1, LINSPACE_INT4_ASYM * SCALE_2))

LINSPACE_INT4_SYM = np.arange(-8, 7, dtype=np.float32)
TWO_ROWS_LINSPACE_INT4_SYM = np.vstack((LINSPACE_INT4_SYM * SCALE_1, LINSPACE_INT4_SYM * SCALE_2))

TWO_OTHER_ROWS_LINSPACE_INT4_SYM = np.vstack((LINSPACE_INT4_SYM * SCALE_3, LINSPACE_INT4_SYM * SCALE_4))
TWO_GROUPS_IN_TWO_ROWS_SYM = np.hstack((TWO_ROWS_LINSPACE_INT4_SYM, TWO_OTHER_ROWS_LINSPACE_INT4_SYM))

TWO_OTHER_ROWS_LINSPACE_INT4_ASYM = np.vstack((LINSPACE_INT4_ASYM * SCALE_3, LINSPACE_INT4_ASYM * SCALE_4))
TWO_GROUPS_IN_TWO_ROWS_ASYM = np.hstack((TWO_ROWS_LINSPACE_INT4_ASYM, TWO_OTHER_ROWS_LINSPACE_INT4_ASYM))


int4_sym_config = WeightCompressionConfig(mode=CompressWeightsMode.INT4_SYM, group_size=-1)
int4_asym_config = WeightCompressionConfig(mode=CompressWeightsMode.INT4_ASYM, group_size=-1)
int4_sym_grouped_config = WeightCompressionConfig(mode=CompressWeightsMode.INT4_SYM, group_size=15)
int4_asym_grouped_config = WeightCompressionConfig(mode=CompressWeightsMode.INT4_ASYM, group_size=16)
LIST_DESCS = [
    # zero error
    QuantErrorDesc(name="2 rows of scaled [0, 255] linspace", weight=TWO_ROWS_LINSPACE),
    QuantErrorDesc(name="2 rows of scaled [-7, 7] linspace", weight=TWO_ROWS_LINSPACE_INT4_SYM, config=int4_sym_config),
    QuantErrorDesc(
        name="2 rows of scaled [0, 15] linspace", weight=TWO_ROWS_LINSPACE_INT4_ASYM, config=int4_asym_config
    ),
    QuantErrorDesc(
        name="two groups in two rows sym",
        weight=TWO_GROUPS_IN_TWO_ROWS_SYM,
        config=int4_sym_grouped_config,
    ),
    QuantErrorDesc(
        name="two groups in two rows asym",
        weight=TWO_GROUPS_IN_TWO_ROWS_ASYM,
        config=int4_asym_grouped_config,
    ),
    QuantErrorDesc(name="2 rows scaled [1, 254] linspace", weight=TWO_ROWS_LINSPACE[:, 1:-1], ref_error=0, atol=1),
    QuantErrorDesc(
        name="2 columns of scaled [0, 255] linspace", weight=np.transpose(TWO_ROWS_LINSPACE), ref_error=0, atol=1
    ),
    QuantErrorDesc(
        name="2 columns of [0-15] linspace for asym",
        weight=np.transpose(TWO_ROWS_LINSPACE_INT4_ASYM),
        config=int4_asym_config,
        ref_error=0,
        atol=1,
    ),
    # non-zero error
    QuantErrorDesc(
        name="2 rows of scaled [0, 15] linspace for sym",
        weight=TWO_ROWS_LINSPACE_INT4_ASYM,
        config=int4_sym_config,
        ref_error=4.12,
        atol=1,
    ),
    QuantErrorDesc(
        name="2 columns of of scaled [0, 15] linspace for sym",
        weight=np.transpose(TWO_ROWS_LINSPACE_INT4_ASYM),
        config=int4_sym_config,
        ref_error=0.63,
        atol=1,
    ),
    QuantErrorDesc(
        name="2 rows [1,14] linspace for asym",
        weight=TWO_ROWS_LINSPACE_INT4_ASYM[:, 1:-1],
        config=int4_asym_config,
        ref_error=1.49,
        atol=1,
    ),
]


@pytest.mark.parametrize("desc", LIST_DESCS, ids=map(str, LIST_DESCS))
def test_quantization_error_calculation(desc: QuantErrorDesc):
    weight = Tensor(desc.weight)
    axis = 1
    actual_error = get_integer_quantization_error(weight, axis, desc.config, reduction="max_mean")
    ref_error = desc.ref_error
    atol = desc.atol if desc.atol is not None else 1e-8
    assert np.allclose(actual_error, ref_error, atol=atol)


WEIGHTS_2x4 = np.array([[-4, -3, -2, -1], [0, 11, 2, 3]])  # [2, 4]
WEIGHTS_abs_max = np.array([4, 2, 11, 3])  # [4]


@dataclass
class CalculateScaleDesc:
    weight: np.array
    ref_scale: np.array
    axis: int
    group_size: int


CALCULATE_SCALE_DESCS = [
    CalculateScaleDesc(weight=WEIGHTS_2x4, ref_scale=WEIGHTS_abs_max.reshape([2, 2, 1]), axis=1, group_size=2),
    CalculateScaleDesc(weight=WEIGHTS_2x4, ref_scale=np.abs(WEIGHTS_2x4).reshape([2, 1, 4]), axis=0, group_size=1),
    CalculateScaleDesc(
        weight=WEIGHTS_2x4.reshape([1, 2, 4, 1]),
        ref_scale=WEIGHTS_abs_max.reshape([1, 2, 2, 1, 1]),
        axis=2,
        group_size=2,
    ),
    CalculateScaleDesc(
        weight=WEIGHTS_2x4.reshape([1, 2, 4, 1]),
        ref_scale=np.abs(WEIGHTS_2x4.reshape([1, 2, 4, 1])),
        axis=0,
        group_size=1,
    ),
    CalculateScaleDesc(
        weight=WEIGHTS_2x4.reshape([2, 2, 2]), ref_scale=WEIGHTS_abs_max.reshape([2, 2, 1, 1]), axis=2, group_size=2
    ),
    CalculateScaleDesc(
        weight=WEIGHTS_2x4.reshape([2, 2, 2]),
        ref_scale=np.array([4, 3, 2, 11]).reshape([2, 1, 1, 2]),
        axis=1,
        group_size=2,
    ),
    CalculateScaleDesc(
        weight=WEIGHTS_2x4.reshape([2, 2, 2]),
        ref_scale=np.array([4, 11, 2, 3]).reshape([1, 1, 2, 2]),
        axis=0,
        group_size=2,
    ),
]


@dataclass
class ParamIgnoredScope:
    name: str
    ignored_scope: Scope
    ref: set[str]

    def __str__(self) -> str:
        return self.name


@pytest.mark.parametrize(
    "param",
    (
        ParamIgnoredScope(name="empty", ignored_scope=Scope(), ref=3),
        ParamIgnoredScope(name="type", ignored_scope=Scope(types=["Gather"]), ref=2),
        ParamIgnoredScope(name="name_const", ignored_scope=Scope(names=["matmul_1_data"]), ref=2),
        ParamIgnoredScope(name="name_op", ignored_scope=Scope(names=["MatMul_1"]), ref=2),
        ParamIgnoredScope(name="pattern_const", ignored_scope=Scope(patterns=[".*data"]), ref=0),
        ParamIgnoredScope(name="pattern_op", ignored_scope=Scope(patterns=["Mat.*"]), ref=1),
    ),
    ids=str,
)
def test_weight_compress_with_ignored_scope(param: ParamIgnoredScope):
    model = IntegerModel(positive_w=False).ov_model
    compressed_model = compress_weights(model, ignored_scope=param.ignored_scope)
    ref_compressed_weights = TEST_MODELS[IntegerModel]
    act_num = 0
    for op in compressed_model.get_ops():
        if (
            op.get_type_name() == "Constant"
            and op.get_friendly_name() in ref_compressed_weights
            and op.get_element_type() == ov.Type.u8
        ):
            act_num += 1
    assert act_num == param.ref


@pytest.mark.parametrize("desc", CALCULATE_SCALE_DESCS)
def test_calculate_scale_per_group(desc: CalculateScaleDesc):
    reshaped_weight, reduction_axis = reshape_weight_for_grouped_quantization(
        desc.weight, reduction_axes=desc.axis, group_size=desc.group_size
    )
    act_scale = np.max(np.abs(reshaped_weight), axis=reduction_axis, keepdims=True)  # [a1, r//gs, 1, a2]
    assert np.allclose(act_scale, desc.ref_scale)


def test_raise_error_for_many_axes():
    with pytest.raises(nncf.UnsupportedModelError):
        reshape_weight_for_grouped_quantization(WEIGHTS_2x4, reduction_axes=(0, 1), group_size=1)


@pytest.mark.parametrize("mode", INT8_MODES)
@pytest.mark.parametrize(
    "params",
    (
        {"ratio": 0.5},
        {"all_layers": True},
        {"all_layers": False},
        *({"sensitivity_metric": metric} for metric in ALL_SENSITIVITY_METRICS),
        {"dataset": "anything"},
        {"scale_estimation": True},
        {"lora_correction": True},
        {"gptq": True},
        {"awq": True},
        {"backup_mode": BackupMode.NONE},
        {"backup_mode": BackupMode.INT8_ASYM},
        {"backup_mode": BackupMode.INT8_SYM},
        {"compression_format": CompressionFormat.FQ},
        {"compression_format": CompressionFormat.FQ_LORA},
        {"advanced_parameters": AdvancedCompressionParameters(statistics_path="anything")},
    ),
)
def test_raise_error_with_unsupported_params_for_int8(mode, params):
    with pytest.raises(nncf.ParameterNotSupportedError):
        compress_weights(ov.Model([], []), mode=mode, **params)


@pytest.mark.parametrize("mode", INT4_NF4_MODES + INT2_3_MODES)
@pytest.mark.parametrize(
    "params",
    (
        {"dataset": "anything", "lora_correction": True, "gptq": True},
        {"compression_format": CompressionFormat.FQ},
        {"compression_format": CompressionFormat.FQ_LORA},
    ),
)
def test_raise_error_with_unsupported_params_for_int4(mode, params):
    with pytest.raises(nncf.ParameterNotSupportedError):
        compress_weights(ov.Model([], []), mode=mode, **params)


@pytest.mark.parametrize("mode", [CompressWeightsMode.MXFP4, CompressWeightsMode.MXFP8_E4M3, CompressWeightsMode.NVFP4])
class TestUnsupportedParams:
    @pytest.mark.parametrize(
        "algo",
        (
            "lora_correction",
            "awq",
            "scale_estimation",
            "gptq",
        ),
    )
    def test_raise_error_with_unsupported_algo(self, algo, mode):
        if algo == "scale_estimation" and mode in (CompressWeightsMode.MXFP4, CompressWeightsMode.MXFP8_E4M3):
            pytest.skip("Scale estimation is supported for MXFP4 and MXFP8_E4M3.")
        with pytest.raises(nncf.ParameterNotSupportedError):
            compress_weights(ov.Model([], []), dataset="anything", mode=mode, **{algo: True})

    def test_raise_error_with_mxfp_scale_estimation_combined_with_other_algo(self, mode):
        if mode == CompressWeightsMode.NVFP4:
            pytest.skip("Covered by test_raise_error_with_unsupported_algo.")
        for other_algo in ("lora_correction", "awq", "gptq"):
            with pytest.raises(nncf.ParameterNotSupportedError):
                compress_weights(
                    ov.Model([], []), dataset="anything", mode=mode, scale_estimation=True, **{other_algo: True}
                )

    def test_raise_error_with_mxfp_backup_mode_and_unsupported_algo(self, mode) -> None:
        if mode != CompressWeightsMode.MXFP8_E4M3:
            pytest.skip("Covered by MXFP8_E4M3 case.")
        for algo in ("lora_correction", "awq", "gptq"):
            with pytest.raises(nncf.ParameterNotSupportedError):
                compress_weights(
                    ov.Model([], []),
                    dataset="anything",
                    mode=CompressWeightsMode.INT4_SYM,
                    backup_mode=BackupMode.MXFP8_E4M3,
                    **{algo: True},
                )

    def test_raise_error_with_unsupported_group_size(self, mode):
        with pytest.raises(nncf.ValidationError):
            compress_weights(ov.Model([], []), dataset="anything", mode=mode, group_size=64)

    def test_raise_error_with_unsupported_fallback_mode(self, mode):
        with pytest.raises(nncf.ValidationError):
            compress_weights(
                ov.Model([], []),
                dataset="anything",
                mode=mode,
                advanced_parameters=AdvancedCompressionParameters(
                    group_size_fallback_mode=GroupSizeFallbackMode.ADJUST
                ),
            )


def test_nvfp4_precomputed_scales():
    data = np.array([42])
    with pytest.raises(nncf.InternalError):
        do_float_quantization(
            Tensor(data), WeightCompressionConfig(mode=CompressWeightsMode.NVFP4), precomputed_scale=Tensor(data)
        )


def test_nvfp4_optimized_scale_compression():
    """
    Reproduces the ValueError that occurs when NVFP4 compression hits the optimized OV path
    for the second-level scale quantization (FP8_E4M3). In NVFP4, the weight is first compressed
    to FP4, producing a group-level scale. That scale is then quantized to FP8_E4M3 with
    reduction_axes=None (per-tensor). When this second call takes the optimized OV path,
    get_float_quantization_model receives scale_shape=None and reduction_axes=None, which triggers:
        ValueError: Reduction axes must be provided if scale shape is not provided.
    in _prepare_quantization_model_inputs.

    The optimized path is forced via patching to avoid needing a large weight tensor.
    """
    weight = Tensor(np.random.randn(2, 16).astype(np.float32))
    config = WeightCompressionConfig(mode=CompressWeightsMode.NVFP4)
    reduction_axes = -1

    # Force the optimized OV path for all tensors regardless of size
    with patch(
        "nncf.quantization.algorithms.weight_compression.weight_lowering._can_run_optimized",
        return_value=True,
    ):
        result = do_float_quantization(weight, config, reduction_axes)

    assert result.tensor is not None
    assert result.scale is not None
    assert result.global_scale is not None


@pytest.mark.parametrize("mode", INT4_NF4_MODES)
@pytest.mark.parametrize(
    "algo",
    (
        "lora_correction",
        "scale_estimation",
        "gptq",
    ),
)
def test_raise_error_with_unsupported_params_for_empty_dataset(mode, algo):
    with pytest.raises(nncf.ParameterNotSupportedError):
        compress_weights(ov.Model([], []), dataset=None, mode=mode, **{algo: True})


@pytest.mark.parametrize("mode", INT4_NF4_MODES)
@pytest.mark.parametrize("metric", DATA_BASED_SENSITIVITY_METRICS)
def test_raise_error_with_data_metric_and_without_dataset(mode, metric):
    model = IntegerModel(positive_w=False).ov_model
    with pytest.raises(nncf.ValidationError):
        compress_weights(model, mode=mode, sensitivity_metric=metric, group_size=-1, ratio=0.8)


@pytest.mark.parametrize("mode", INT4_NF4_MODES)
def test_call_max_var_criterion_with_dataset_by_default(mocker, mode):
    model = IntegerModel(add_batch_dimension=True, positive_w=False).ov_model
    dataset = Dataset([np.ones([1, 7, 1])])
    criterion_cls = MIXED_PRECISION_CRITERIA.get(SensitivityMetric.MAX_ACTIVATION_VARIANCE)
    scores_spy = mocker.spy(criterion_cls, "_calc_sensitivity")

    compress_weights(model, mode=mode, ratio=0.8, group_size=-1, dataset=dataset)

    scores_spy.assert_called()


@pytest.mark.parametrize("mode", INT4_MODES + INT2_3_MODES)
def test_call_max_var_criterion_with_dataset_by_default_awq(mode):
    model = AWQMatmulModel().ov_model
    dataset = Dataset([np.ones([2, 8, 8])])

    compress_weights(model, mode=mode, ratio=1.0, group_size=2, dataset=dataset, awq=True)


@pytest.mark.parametrize("mode", INT4_NF4_MODES + INT2_3_MODES)
def test_call_max_var_criterion_with_dataset_awq_for_compressed_model(mode):
    model = AWQMatmulModel(is_int8=True).ov_model
    dataset = Dataset([np.ones([2, 8, 8])])

    compress_weights(model, mode=mode, ratio=1.0, group_size=2, dataset=dataset, awq=True)


@pytest.mark.parametrize("mode", INT4_NF4_MODES + INT2_3_MODES)
def test_call_max_var_criterion_with_dataset_awq_neg_group_size(mode):
    model = AWQMatmulModel().ov_model
    dataset = Dataset([np.ones([2, 8, 8])])
    compress_weights(model, mode=mode, ratio=1.0, group_size=-1, dataset=dataset, awq=True)


def test_data_type_for_num_weights(mocker):
    stub = mocker.stub()
    params = WeightCompressionParameters(stub, stub, stub, stub, (1,), stub, stub)
    assert isinstance(params.num_weights, np.uint64)


def check_compressed_matmul_subgraph(start_node, activation_dtype, weight_dtype, is_adapter=False):
    # Weight scale should be in fp16 nevertheless the weight data type
    assert start_node.input_value(1).get_node().get_element_type() == ov.Type.f16

    next_node = start_node
    if not is_adapter:
        # lora adapters are int8 - no reshape for group quantization, it's only for int4 weights
        next_node = get_next_node(start_node)
        assert next_node.get_type_name() == "Reshape"

    next_node = get_next_node(next_node)
    if activation_dtype == ov.Type.f16:
        # There should be no convert node after multiply if both weights and activations are in f16
        assert next_node.get_type_name() != "Convert"
    else:
        assert next_node.get_type_name() == "Convert"
        # In case precision of weight and activation were equal, but not f16, the convert node is manually inserted
        # In case of lora adapter the convert is always manually inserted
        if (activation_dtype == weight_dtype and weight_dtype != ov.Type.f16) or is_adapter:
            ref_name = start_node.get_friendly_name() + "/convert"
            assert next_node.get_friendly_name() == ref_name


@pytest.mark.parametrize(
    "weight_dtype, activation_dtype",
    [
        (ov.Type.f32, ov.Type.f32),
        (ov.Type.f16, ov.Type.f32),
        (ov.Type.bf16, ov.Type.f32),
        (ov.Type.f8e4m3, ov.Type.f32),
        (ov.Type.f8e5m2, ov.Type.f32),
        (ov.Type.f16, ov.Type.f16),
        (ov.Type.f8e4m3, ov.Type.f16),
        (ov.Type.f8e5m2, ov.Type.f16),
        (ov.Type.bf16, ov.Type.bf16),
        (ov.Type.f8e4m3, ov.Type.bf16),
        (ov.Type.f8e5m2, ov.Type.bf16),
    ],
    ids=[
        "w32a32",
        "w16a32",
        "wb16a32",
        "wf8e4m3a32",
        "wf8e5m2a32",
        "w16a16",
        "wf8e4m3a16",
        "wf8e5m2a16",
        "wb16a16",
        "wf8e4m3ab16",
        "wf8e5m2ab16",
    ],
)
class TestActivationWeightDtype:
    @staticmethod
    def test_compression_for_different_dtypes(weight_dtype, activation_dtype):
        model = IdentityMatmul(weights_dtype=weight_dtype, activation_dtype=activation_dtype).ov_model

        compressed_model = compress_weights(
            model, mode=CompressWeightsMode.INT4_SYM, ratio=1, group_size=1, all_layers=True
        )
        name_to_node_map = {op.get_friendly_name(): op for op in compressed_model.get_ops()}
        scale_multiply_node = name_to_node_map["weights/fq_weights_1"]
        check_compressed_matmul_subgraph(scale_multiply_node, activation_dtype, weight_dtype)

    @staticmethod
    def test_set_weight(weight_dtype, activation_dtype, tmp_path):
        model = GatherAndMatmulShareData(weights_dtype=weight_dtype, activation_dtype=activation_dtype).ov_model
        ov_backend = OVWeightCompressionAlgoBackend(model)
        graph = build_graph(model)
        node_key = "5 MatMul_2"
        weight_node = graph.get_node_by_key(node_key)
        weight_port_id = 1
        weight = ov_backend.get_weight(weight_node, weight_port_id, model, graph)
        scaled_weight = weight * 2
        ov_backend.set_weight(weight_node, weight_port_id, model, graph, scaled_weight)
        ov.save_model(model, tmp_path / "model.xml", compress_to_fp16=True)


DATASET_SIZE = 5


@pytest.mark.parametrize(
    ("dataset_size", "subset_size", "ref_size"),
    (
        (DATASET_SIZE, 1, 1),
        (DATASET_SIZE, DATASET_SIZE, DATASET_SIZE),
        (DATASET_SIZE, DATASET_SIZE + 1, DATASET_SIZE),
    ),
)
@pytest.mark.parametrize(
    ("compression_args", "multiplier_of_calls"),
    [
        ({"mode": CompressWeightsMode.INT4_ASYM, "ratio": 1}, 0),  # data-free, no reducers
        ({"mode": CompressWeightsMode.INT4_ASYM, "ratio": 1, "awq": True}, 2),  # mean & shape reducer for AWQ
        (
            {"mode": CompressWeightsMode.INT4_ASYM, "ratio": 0.5, "awq": True},
            3,
        ),  # 2 - for AWQ + 1 - for Mixed Precision
        (
            {
                "mode": CompressWeightsMode.INT4_ASYM,
                "ratio": 0.5,
                "sensitivity_metric": nncf.SensitivityMetric.HESSIAN_INPUT_ACTIVATION,
            },
            1,
        ),  # 1 reducer for mixed precision
        (
            {
                "mode": CompressWeightsMode.INT4_ASYM,
                "ratio": 0.5,
                "sensitivity_metric": nncf.SensitivityMetric.MEAN_ACTIVATION_VARIANCE,
            },
            1,
        ),  # 1 reducer for mixed precision
        (
            {
                "mode": CompressWeightsMode.INT4_ASYM,
                "ratio": 0.5,
                "sensitivity_metric": nncf.SensitivityMetric.MAX_ACTIVATION_VARIANCE,
            },
            1,
        ),  # 1 reducer for mixed precision
        (
            {
                "mode": CompressWeightsMode.INT4_ASYM,
                "ratio": 0.5,
                "sensitivity_metric": nncf.SensitivityMetric.MEAN_ACTIVATION_MAGNITUDE,
            },
            1,
        ),  # 1 reducer for mixed precision
        (
            {
                "mode": CompressWeightsMode.INT4_ASYM,
                "ratio": 0.5,
                "sensitivity_metric": nncf.SensitivityMetric.WEIGHT_QUANTIZATION_ERROR,
            },
            0,
        ),  # 0 - data-free method
    ],
)
def test_number_of_reduced_statistics_for_subset_size(
    mocker, dataset_size, subset_size, ref_size, compression_args, multiplier_of_calls
):
    model = IdentityMatmul().ov_model
    dataset = Dataset([np.array(ACTIVATION)] * dataset_size)
    stats_spy = mocker.spy(AggregatorBase, "register_reduced_input")

    compress_weights(model, dataset=dataset, subset_size=subset_size, **compression_args)

    assert stats_spy.call_count == ref_size * multiplier_of_calls


def test_default_subset_value():
    default_value = inspect.signature(compress_weights).parameters["subset_size"].default
    assert default_value == 128


@pytest.mark.parametrize("subset_size", (-1, 0))
def test_invalid_subset_size(subset_size):
    model = IdentityMatmul().ov_model
    dataset = Dataset([np.array(ACTIVATION)])
    with pytest.raises(nncf.ValidationError):
        compress_weights(model, mode=CompressWeightsMode.INT4_ASYM, ratio=0.5, dataset=dataset, subset_size=subset_size)


def test_duplicate_names_generation():
    model = ModelNamedConsts().ov_model
    compressed_model = compress_weights(model)
    op_names = set()
    for op in compressed_model.get_ops():
        name = op.get_friendly_name()
        assert name not in op_names
        op_names.add(name)


@pytest.mark.parametrize(
    ("mode", "compressed_weight_dtype"),
    (
        (CompressWeightsMode.INT4_SYM, TensorDataType.int8),
        (CompressWeightsMode.INT4_ASYM, TensorDataType.uint8),
        (CompressWeightsMode.NF4, TensorDataType.float32),
    ),
)
def test_call_max_var_criterion_with_dataset_by_default_scale_estimation(mode, compressed_weight_dtype, mocker):
    model = AWQMatmulModel().ov_model
    dataset = Dataset([np.ones([1, 8, 8])])
    from nncf.quantization.algorithms.weight_compression import scale_estimation
    from nncf.quantization.algorithms.weight_compression.algorithm import ScaleEstimation

    se_spy = mocker.spy(ScaleEstimation, "apply")
    tzm_spy = mocker.spy(scale_estimation, "get_target_zero_mask")

    compress_weights(model, mode=mode, ratio=1.0, group_size=2, dataset=dataset, scale_estimation=True)

    assert se_spy.call_count == 1
    assert tzm_spy.call_args_list[0][0][0].dtype == compressed_weight_dtype


@pytest.mark.parametrize("mode", INT4_NF4_MODES + INT2_3_MODES)
def test_call_max_var_criterion_with_dataset_scale_estimation_for_compressed_model(mode):
    model = AWQMatmulModel(is_int8=True).ov_model
    dataset = Dataset([np.ones([1, 8, 8])])

    compress_weights(model, mode=mode, ratio=1.0, group_size=2, dataset=dataset, scale_estimation=True)


@pytest.mark.parametrize("mode", INT4_NF4_MODES + INT2_3_MODES)
def test_call_max_var_criterion_with_dataset_scale_estimation_neg_group_size(mode):
    model = AWQMatmulModel().ov_model
    dataset = Dataset([np.ones([1, 8, 8])])

    compress_weights(model, mode=mode, ratio=1.0, group_size=-1, dataset=dataset, scale_estimation=True)


@pytest.mark.parametrize("mode", INT4_NF4_MODES + INT2_3_MODES)
def test_call_gptq(mode):
    model = AWQMatmulModel().ov_model
    dataset = Dataset([np.ones([1, 8, 8])])

    compress_weights(model, mode=mode, ratio=1.0, group_size=2, dataset=dataset, gptq=True)


@pytest.mark.parametrize("mode", INT4_NF4_MODES + INT2_3_MODES)
def test_call_gptq_with_dataset_scale_estimation_neg_group_size(mode):
    model = AWQMatmulModel().ov_model
    dataset = Dataset([np.ones([1, 8, 8])])

    compress_weights(model, mode=mode, ratio=1.0, group_size=-1, dataset=dataset, gptq=True, scale_estimation=True)


@pytest.mark.parametrize(
    ("sensitivity_metric", "all_layers", "ratio", "ref_ids", "group_size"),
    (
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, True, 1, [0, 1, 2, 3, 4], None),
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, True, 0.8, [0, 3, 4], None),
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, True, 0.4, [0], None),
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, True, 0.2, [], None),
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, False, 1, [0, 1, 2, 3], None),
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, False, 0.8, [0, 1, 3], None),
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, False, 0.4, [0], None),
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, False, 0.2, [], None),
        (SensitivityMetric.HESSIAN_INPUT_ACTIVATION, True, 0.8, [0, 1, 2], None),
        (SensitivityMetric.HESSIAN_INPUT_ACTIVATION, False, 0.8, [0, 1, 2], None),
        (SensitivityMetric.MEAN_ACTIVATION_VARIANCE, True, 0.8, [0, 1, 2], None),
        (SensitivityMetric.MEAN_ACTIVATION_VARIANCE, False, 0.8, [0, 1, 2], None),
        (SensitivityMetric.MAX_ACTIVATION_VARIANCE, True, 0.8, [0, 1, 2], None),
        (SensitivityMetric.MAX_ACTIVATION_VARIANCE, False, 0.8, [0, 1, 2], None),
        (SensitivityMetric.MEAN_ACTIVATION_MAGNITUDE, True, 0.8, [0, 1, 2], None),
        (SensitivityMetric.MEAN_ACTIVATION_MAGNITUDE, False, 0.8, [0, 1, 2], None),
        # One test to check manual group size setup is working as expected
        (SensitivityMetric.MEAN_ACTIVATION_MAGNITUDE, False, 0.8, [0, 1, 2], 32),
    ),
)
@pytest.mark.parametrize(
    "mode, ov_type",
    [
        (CompressWeightsMode.MXFP8_E4M3, ov.Type.f8e4m3),
        (CompressWeightsMode.MXFP4, ov.Type.f4e2m1),
    ],
)
def test_mixed_precision_mxfp(sensitivity_metric, all_layers, ratio, ref_ids, mode, ov_type, group_size):
    # Use hidden dim % 32 == 0 to make it possible to quantize in MX format
    model = SequentialMatmulModel(mm_hidden_dim=32).ov_model
    dataset = Dataset([np.ones([1, 4, 32]), np.arange(128).reshape(1, 4, 32)])
    kwargs = {}
    if group_size is not None:
        kwargs["group_size"] = group_size
    compressed_model = compress_weights(
        model,
        mode=mode,
        ratio=ratio,
        all_layers=all_layers,
        sensitivity_metric=sensitivity_metric,
        dataset=dataset,
        backup_mode=nncf.BackupMode.INT8_ASYM,
        **kwargs,
    )
    ops = []
    for op in compressed_model.get_ordered_ops():
        if op.get_element_type() == ov_type:
            # Check effective default group size == 32
            assert tuple(op.shape) == (32, 1, 32)
            ops.append(op)

    names_fp = {op.get_friendly_name() for op in ops}
    ref_fp_nodes = {f"weights_{i}" for i in ref_ids}

    assert ref_fp_nodes == names_fp

    names_e8m0 = {
        op.get_friendly_name() for op in compressed_model.get_ordered_ops() if op.get_element_type() == ov.Type.f8e8m0
    }
    ref_e8m0_nodes = {f"weights_{i}/scale" for i in ref_ids}
    assert ref_e8m0_nodes == names_e8m0


@pytest.mark.parametrize("mode", [CompressWeightsMode.MXFP8_E4M3, CompressWeightsMode.MXFP4])
@pytest.mark.parametrize("initial_steps, scale_steps", [(5, 0), (0, 10), (5, 10)])
@pytest.mark.parametrize("optimized_mxfp_se", ["0", "1"], ids=["default_se", "optimized_se"])
def test_mxfp_scale_estimation(
    mode: CompressWeightsMode, initial_steps: int, scale_steps: int, optimized_mxfp_se: str
) -> None:
    rng = np.random.default_rng(42)
    # 2 groups of 32 channels (64 input channels):
    # - Group 0 has small weights on active channels and one large outlier on a near-zero activation channel,
    #   so halving the E8M0 scale in scale_steps clips the unimportant outlier and improves subnormal precision.
    # - Group 1 has all-zero calibration activations to test the zero-importance guard.
    weight_data = np.zeros((4, 64), dtype=np.float32)
    if mode == CompressWeightsMode.MXFP8_E4M3:
        weight_data[:, :31] = rng.uniform(-0.015, 0.015, size=(4, 31)).astype(np.float32)
        weight_data[:, 31] = 350.0
    else:
        weight_data[:, :31] = rng.uniform(-0.45, 0.45, size=(4, 31)).astype(np.float32)
        weight_data[:, 31] = 5.0
    weight_data[:, 32:] = rng.uniform(-1.0, 1.0, size=(4, 32)).astype(np.float32)

    def create_model() -> ov.Model:
        inp = opset.parameter([1, 4, 64], dtype=ov.Type.f32)
        w_const = opset.constant(weight_data.copy(), dtype=ov.Type.f32)
        mm = opset.matmul(inp, w_const, transpose_a=False, transpose_b=True)
        return ov.Model([opset.result(mm)], [inp])

    samples = []
    for _ in range(3):
        act = np.zeros((1, 4, 64), dtype=np.float32)
        act[:, :, :31] = rng.uniform(1.0, 2.0, size=(1, 4, 31)).astype(np.float32)
        act[:, :, 31] = 1e-5
        samples.append([act])

    fp_model = ov.compile_model(create_model(), "CPU")
    fp_out = fp_model(samples[0])[0]

    baseline_model = compress_weights(create_model(), mode=mode, group_size=32, all_layers=True)
    baseline_out = ov.compile_model(baseline_model, "CPU")(samples[0])[0]
    baseline_mse = float(np.mean((fp_out - baseline_out) ** 2))

    outputs_by_opt: dict[bool, np.ndarray] = {}
    with set_env_variable("NNCF_OPTIMIZED_MXFP_SCALE_ESTIMATION", optimized_mxfp_se):
        for use_optimized in (False, True):
            with patch(
                "nncf.quantization.algorithms.weight_compression.weight_lowering._can_run_optimized",
                return_value=use_optimized,
            ):
                compressed_model = compress_weights(
                    create_model(),
                    mode=mode,
                    group_size=32,
                    all_layers=True,
                    scale_estimation=True,
                    dataset=Dataset(samples),
                    subset_size=3,
                    advanced_parameters=AdvancedCompressionParameters(
                        scale_estimation_params=nncf.AdvancedScaleEstimationParameters(
                            subset_size=3,
                            initial_steps=initial_steps,
                            scale_steps=scale_steps,
                        )
                    ),
                )
            se_out = ov.compile_model(compressed_model, "CPU")(samples[0])[0]
            assert not np.any(np.isnan(se_out))
            outputs_by_opt[use_optimized] = se_out

            se_mse = float(np.mean((fp_out - se_out) ** 2))
            if scale_steps > 0:
                assert se_mse < baseline_mse
            else:
                assert se_mse <= baseline_mse

    np.testing.assert_allclose(outputs_by_opt[False], outputs_by_opt[True], atol=0, rtol=0)


def test_mxfp_scale_estimation_optimized_underflow_and_small_scale() -> None:
    """
    Verifies the NNCF_OPTIMIZED_MXFP_SCALE_ESTIMATION branch recovers active channels that underflow
    to zero at baseline scale, handles small E8M0 scales (<= 2^-26), and caps scale reduction to 0.5 * scale.
    """
    weight_data = np.zeros((4, 64), dtype=np.float32)
    weight_data[:, :31] = 0.2
    weight_data[:, 31] = 5.0
    weight_data[:, 32:63] = np.float32(0.2 * 2.0**-26)
    weight_data[:, 63] = np.float32(5.0 * 2.0**-26)

    def create_model() -> ov.Model:
        inp = opset.parameter([1, 4, 64], dtype=ov.Type.f32)
        w_const = opset.constant(weight_data.copy(), dtype=ov.Type.f32)
        mm = opset.matmul(inp, w_const, transpose_a=False, transpose_b=True)
        return ov.Model([opset.result(mm)], [inp])

    act = np.ones((1, 4, 64), dtype=np.float32)
    act[:, :, 31] = 1e-5
    act[:, :, 63] = 1e-5
    samples = [[act], [act * 1.1]]

    fp_out = ov.compile_model(create_model(), "CPU")(samples[0])[0]
    baseline_model = compress_weights(create_model(), mode=CompressWeightsMode.MXFP4, group_size=32, all_layers=True)
    baseline_out = ov.compile_model(baseline_model, "CPU")(samples[0])[0]
    baseline_mse = float(np.mean((fp_out - baseline_out) ** 2))

    with set_env_variable("NNCF_OPTIMIZED_MXFP_SCALE_ESTIMATION", "1"):
        se_model = compress_weights(
            create_model(),
            mode=CompressWeightsMode.MXFP4,
            group_size=32,
            all_layers=True,
            scale_estimation=True,
            dataset=Dataset(samples),
            subset_size=2,
            advanced_parameters=AdvancedCompressionParameters(
                scale_estimation_params=nncf.AdvancedScaleEstimationParameters(
                    subset_size=2,
                    initial_steps=0,
                    scale_steps=5,
                )
            ),
        )
    se_out = ov.compile_model(se_model, "CPU")(samples[0])[0]
    se_mse = float(np.mean((fp_out - se_out) ** 2))
    assert se_mse < baseline_mse * 0.1

    scale_ops = [op for op in se_model.get_ordered_ops() if op.get_element_type() == ov.Type.f8e8m0]
    assert len(scale_ops) == 1
    scales = Tensor(scale_ops[0].get_tensor_view()).as_numpy_tensor().data.reshape(4, 2)
    assert np.all(scales[:, 0] == 0.5)
    assert np.all(scales[:, 1] == 2.0**-27)


def test_mxfp_scale_estimation_small_scale() -> None:
    """
    Verifies MXFP ScaleEstimation works accurately for small E8M0 scales (<= 2^-26) without
    premature convergence from floating-point absolute tolerance, and matches between NumPy and OV paths.
    """
    rng = np.random.default_rng(42)
    scale_factor = np.float32(2.0**-26)
    weight_data = np.zeros((4, 32), dtype=np.float32)
    weight_data[:, :31] = np.float32(0.30) * scale_factor
    weight_data[:, 31] = np.float32(5.0) * scale_factor

    def create_model() -> ov.Model:
        inp = opset.parameter([1, 4, 32], dtype=ov.Type.f32)
        w_const = opset.constant(weight_data.copy(), dtype=ov.Type.f32)
        mm = opset.matmul(inp, w_const, transpose_a=False, transpose_b=True)
        return ov.Model([opset.result(mm)], [inp])

    samples = []
    for _ in range(3):
        act = np.zeros((1, 4, 32), dtype=np.float32)
        act[:, :, :31] = rng.uniform(1.0, 2.0, size=(1, 4, 31)).astype(np.float32)
        act[:, :, 31] = 1e-5
        samples.append([act])

    fp_out = ov.compile_model(create_model(), "CPU")(samples[0])[0]
    baseline_model = compress_weights(create_model(), mode=CompressWeightsMode.MXFP4, group_size=32, all_layers=True)
    baseline_out = ov.compile_model(baseline_model, "CPU")(samples[0])[0]
    baseline_mse = float(np.mean((fp_out - baseline_out) ** 2))

    outputs_by_opt: dict[bool, np.ndarray] = {}
    for use_optimized in (False, True):
        with patch(
            "nncf.quantization.algorithms.weight_compression.weight_lowering._can_run_optimized",
            return_value=use_optimized,
        ):
            se_model = compress_weights(
                create_model(),
                mode=CompressWeightsMode.MXFP4,
                group_size=32,
                all_layers=True,
                scale_estimation=True,
                dataset=Dataset(samples),
                subset_size=3,
                advanced_parameters=AdvancedCompressionParameters(
                    scale_estimation_params=nncf.AdvancedScaleEstimationParameters(
                        subset_size=3,
                        initial_steps=5,
                        scale_steps=0,
                    )
                ),
            )
        se_out = ov.compile_model(se_model, "CPU")(samples[0])[0]
        assert np.all(np.isfinite(se_out))
        outputs_by_opt[use_optimized] = se_out

        se_mse = float(np.mean((fp_out - se_out) ** 2))
        assert se_mse < baseline_mse

        scale_ops = [op for op in se_model.get_ordered_ops() if op.get_element_type() == ov.Type.f8e8m0]
        assert len(scale_ops) == 1
        scales = Tensor(scale_ops[0].get_tensor_view()).as_numpy_tensor().data.reshape(-1)
        assert np.all(scales == 2.0**-27)

    np.testing.assert_allclose(outputs_by_opt[False], outputs_by_opt[True], atol=0, rtol=0)


@pytest.mark.parametrize("mode", [CompressWeightsMode.MXFP4, CompressWeightsMode.MXFP8_E4M3])
@pytest.mark.parametrize("weight_val", [1e-5, 5e5], ids=["small_e8m0_scale", "large_e8m0_scale"])
def test_mxfp_e8m0_dynamic_range_and_ov_numpy_parity(mode: CompressWeightsMode, weight_val: float) -> None:
    """
    Verifies E8M0 scales outside fp16 range (<= 2^-25 or >= 2^16) remain accurate in OV IR
    and that NumPy and optimized OV quantization paths produce identical scales and outputs.
    """
    weight_data = np.full((4, 32), weight_val, dtype=np.float32)
    weight_data[0, 0] = 0.0

    def create_model() -> ov.Model:
        inp = opset.parameter([1, 1, 32], dtype=ov.Type.f32)
        w_const = opset.constant(weight_data.copy(), dtype=ov.Type.f32)
        mm = opset.matmul(inp, w_const, transpose_a=False, transpose_b=True)
        return ov.Model([opset.result(mm)], [inp])

    x = np.ones((1, 1, 32), dtype=np.float32)
    fp_out = ov.compile_model(create_model(), "CPU")([x])[0]

    outputs_by_opt: dict[bool, np.ndarray] = {}
    for use_optimized in (False, True):
        with patch(
            "nncf.quantization.algorithms.weight_compression.weight_lowering._can_run_optimized",
            return_value=use_optimized,
        ):
            cm = compress_weights(create_model(), mode=mode, all_layers=True)
            out = ov.compile_model(cm, "CPU")([x])[0]
        assert np.all(np.isfinite(out))
        assert np.allclose(out, fp_out, rtol=0.35)
        outputs_by_opt[use_optimized] = out

    np.testing.assert_allclose(outputs_by_opt[False], outputs_by_opt[True], atol=0, rtol=0)


def test_mxfp_scale_exact_ceil_nextafter_parity() -> None:
    """
    Verifies ceil(log2(scale)) is exact for float32 values adjacent to powers of two and matches between NumPy and OV.
    """
    exps = np.arange(-20, 118, dtype=np.int32)
    for mode, max_val in ((CompressWeightsMode.MXFP4, 6.0), (CompressWeightsMode.MXFP8_E4M3, 448.0)):
        cfg = WeightCompressionConfig(mode=mode, group_size=32)
        exact = np.repeat((max_val * (2.0 ** exps.astype(np.float64))).astype(np.float32)[:, None], 32, axis=1)
        next_up = np.nextafter(exact, np.float32(np.inf))
        raw_scale = next_up[:, 0] / np.float32(max_val)

        with patch(
            "nncf.quantization.algorithms.weight_compression.weight_lowering._can_run_optimized",
            return_value=False,
        ):
            s_np = do_float_quantization(Tensor(next_up), cfg, reduction_axes=1).scale.data.reshape(-1)
        with patch(
            "nncf.quantization.algorithms.weight_compression.weight_lowering._can_run_optimized",
            return_value=True,
        ):
            s_ov = do_float_quantization(Tensor(next_up), cfg, reduction_axes=1).scale.data.reshape(-1)

        np.testing.assert_allclose(s_np, s_ov, atol=0, rtol=0)
        assert np.all(s_np >= raw_scale)


def test_mxfp_conv_and_ignore_fallback_with_backup_layer() -> None:
    """
    Verifies multi-axis weights (e.g. Convolutions) and non-divisible backup layers under
    GroupSizeFallbackMode.IGNORE are kept in original precision when using default backup_mode=MXFP8_E4M3.
    """
    inp = opset.parameter([1, 32, 4, 4], dtype=ov.Type.f32)
    conv_w = opset.constant(np.ones((32, 32, 3, 3), dtype=np.float32), name="conv_w")
    conv = opset.convolution(inp, conv_w, strides=[1, 1], pads_begin=[0, 0], pads_end=[0, 0], dilations=[1, 1])
    flat = opset.reshape(conv, [1, -1, 32], special_zero=False)
    mm1_w = opset.constant(np.ones((48, 32), dtype=np.float32), name="mm1_w")
    mm1 = opset.matmul(flat, mm1_w, transpose_a=False, transpose_b=True)
    # Last MatMul (backup layer) has hidden_dim=48 (not divisible by 32).
    mm2_w = opset.constant(np.ones((16, 48), dtype=np.float32), name="mm2_w")
    mm2 = opset.matmul(mm1, mm2_w, transpose_a=False, transpose_b=True)
    model = ov.Model([opset.result(mm2)], [inp])

    compressed_model = compress_weights(
        model,
        mode=CompressWeightsMode.MXFP4,
        all_layers=False,
        advanced_parameters=AdvancedCompressionParameters(group_size_fallback_mode=GroupSizeFallbackMode.IGNORE),
    )
    const_types = {
        op.get_friendly_name(): op.get_element_type()
        for op in compressed_model.get_ordered_ops()
        if op.get_type_name() == "Constant"
    }
    assert const_types["mm1_w"] == ov.Type.f4e2m1
    assert const_types["conv_w"] == ov.Type.f32
    assert const_types["mm2_w"] == ov.Type.f32


@pytest.mark.parametrize(
    ("sensitivity_metric", "all_layers", "ratio", "ref_ids", "group_size"),
    (
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, True, 1, [0, 1, 2, 3, 4], None),
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, True, 0.8, [0, 1, 4], None),
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, True, 0.4, [1], None),
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, True, 0.2, [], None),
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, False, 1, [0, 1, 2, 3], None),
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, False, 0.8, [0, 1, 3], None),
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, False, 0.4, [1], None),
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, False, 0.2, [], None),
        (SensitivityMetric.HESSIAN_INPUT_ACTIVATION, True, 0.8, [0, 1, 2], None),
        (SensitivityMetric.HESSIAN_INPUT_ACTIVATION, False, 0.8, [0, 1, 2], None),
        (SensitivityMetric.MEAN_ACTIVATION_VARIANCE, True, 0.8, [0, 1, 2], None),
        (SensitivityMetric.MEAN_ACTIVATION_VARIANCE, False, 0.8, [0, 1, 2], None),
        (SensitivityMetric.MAX_ACTIVATION_VARIANCE, True, 0.8, [0, 1, 2], None),
        (SensitivityMetric.MAX_ACTIVATION_VARIANCE, False, 0.8, [0, 1, 2], None),
        (SensitivityMetric.MEAN_ACTIVATION_MAGNITUDE, True, 0.8, [0, 1, 2], None),
        (SensitivityMetric.MEAN_ACTIVATION_MAGNITUDE, False, 0.8, [0, 1, 2], None),
        # One test to check manual group size setup is working as expected
        (SensitivityMetric.MEAN_ACTIVATION_MAGNITUDE, False, 0.8, [0, 1, 2], 16),
    ),
)
@pytest.mark.parametrize(
    "mode, weight_type",
    [
        (CompressWeightsMode.FP8_E4M3, ov.Type.f8e4m3),
        (CompressWeightsMode.FP4, ov.Type.f4e2m1),
        (CompressWeightsMode.NVFP4, ov.Type.f4e2m1),
    ],
    ids=["FP8", "FP4", "NVFP4"],
)
def test_mixed_precision_fp(sensitivity_metric, all_layers, ratio, ref_ids, mode, weight_type, group_size):
    model = SequentialMatmulModel(mm_hidden_dim=128).ov_model
    dataset = Dataset([np.ones([1, 4, 128]), np.arange(512).reshape(1, 4, 128)])
    kwargs = {}
    if group_size is not None:
        kwargs["group_size"] = group_size
    compressed_model = compress_weights(
        model,
        mode=mode,
        ratio=ratio,
        all_layers=all_layers,
        sensitivity_metric=sensitivity_metric,
        dataset=dataset,
        backup_mode=nncf.BackupMode.INT8_SYM,
        **kwargs,
    )
    ops = []
    for op in compressed_model.get_ordered_ops():
        if op.get_element_type() == weight_type:
            # Check effective default group size
            ref_shape = (128, 8, 16) if mode == CompressWeightsMode.NVFP4 or group_size == 16 else (128, 1, 128)
            assert tuple(op.shape) == ref_shape
            ops.append(op)

    names_fp = {op.get_friendly_name() for op in ops}
    ref_fp_nodes = {f"weights_{i}" for i in ref_ids}

    assert ref_fp_nodes == names_fp
    scale_dtypes = (ov.Type.f16, ov.Type.f8e4m3)
    names_scales = {
        op.get_friendly_name()
        for op in compressed_model.get_ordered_ops()
        if op.get_element_type() in scale_dtypes and "scale" in op.get_friendly_name()
    }
    ref_scale_nodes = {f"weights_{i}/scale" for i in range(5)}
    assert ref_scale_nodes == names_scales


@pytest.mark.parametrize(
    ("mode", "all_layers", "ratio", "ref_ids"),
    (
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, True, 1, 5),
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, True, 0.8, 3),
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, True, 0.4, 1),
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, True, 0.2, 0),
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, False, 1, 4),
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, False, 0.8, 3),
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, False, 0.4, 1),
        (SensitivityMetric.WEIGHT_QUANTIZATION_ERROR, False, 0.2, 0),
    ),
)
def test_mixed_precision_codebook(mode, all_layers, ratio, ref_ids):
    model = SequentialMatmulModel().ov_model
    compressed_model = compress_weights(
        model,
        mode=CompressWeightsMode.CB4,
        ratio=ratio,
        group_size=1,
        all_layers=all_layers,
        sensitivity_metric=mode,
    )
    names_codebook = {
        op.get_friendly_name() for op in compressed_model.get_ordered_ops() if op.get_element_type() == ov.Type.f8e4m3
    }

    assert ref_ids == len(names_codebook)


@pytest.mark.parametrize(
    ("codebook", "dst_type", "n_layers"),
    (
        (np.array([i for i in range(-8, 8)], np.int8), ov.Type.i8, 5),
        (np.array([i for i in range(-(2**6), 2**6)], np.int8), ov.Type.i8, 5),
        (
            Tensor(np.array([np.sign(i) * 2 ** np.abs(i) for i in range(-6, 6)]))
            .as_openvino_tensor()
            .astype(TensorDataType.f8e4m3),
            ov.Type.f8e4m3,
            5,
        ),
    ),
)
@pytest.mark.parametrize("group_size", (1, -1))
def test_codebook(codebook, n_layers, dst_type, group_size):
    model = SequentialMatmulModel().ov_model
    compressed_model = compress_weights(
        model,
        mode=CompressWeightsMode.CODEBOOK,
        ratio=1.0,
        group_size=group_size,
        all_layers=True,
        advanced_parameters=AdvancedCompressionParameters(codebook=codebook),
    )
    names_codebook = [
        op.get_friendly_name()
        for op in compressed_model.get_ordered_ops()
        if op.get_friendly_name().endswith("nncf_codebook")
    ]

    assert len(names_codebook) == n_layers

    names_codebook = [
        op.get_friendly_name() for op in compressed_model.get_ordered_ops() if op.get_element_type() == dst_type
    ]

    assert len(names_codebook) == n_layers


@pytest.mark.parametrize(
    ("mode", "data"),
    (
        (CompressWeightsMode.INT4_SYM, [-8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0]),
        (CompressWeightsMode.INT4_SYM, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        (
            CompressWeightsMode.INT4_SYM,
            [-8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        ),
        (CompressWeightsMode.INT3_SYM, [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]),
        (CompressWeightsMode.INT2_SYM, [-2.0, -1.0, 0.0, 1.0]),
    ),
)
def test_int_compressed_weighs_range(mode, data):
    data = np.array(data).astype(np.float32)
    w = Tensor(data)

    config = WeightCompressionConfig(mode=mode)
    compressed_weight = do_integer_quantization(w, config, -1)

    assert np.allclose(np.abs(compressed_weight.tensor.data), np.abs(w.data))


FP4_REF = {
    "neg": [
        -8.0,
        -8.0,
        -5.333333492279053,
        -5.333333492279053,
        -4.0,
        -2.6666667461395264,
        -2.0,
        -1.3333333730697632,
        -0.0,
    ],
    "pos": [-0.0, 1.3333333730697632, 2.0, 2.6666667461395264, 4.0, 5.333333492279053, 5.333333492279053, 8.0, 8.0],
    "neg-pos": [
        -8.0,
        -8.0,
        -5.333333492279053,
        -5.333333492279053,
        -4.0,
        -2.6666667461395264,
        -2.0,
        -1.3333333730697632,
        -0.0,
        1.3333333730697632,
        2.0,
        2.6666667461395264,
        4.0,
        5.333333492279053,
        5.333333492279053,
        8.0,
    ],
}

TEST_FLOAT_COMPRESSED_REFS = {
    CompressWeightsMode.MXFP4: {
        "neg": [-8.0, -8.0, -6.0, -4.0, -4.0, -3.0, -2.0, -1.0, -0.0],
        "pos": [-0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 6.0, 8.0, 8.0],
        "neg-pos": [-8.0, -8.0, -6.0, -4.0, -4.0, -3.0, -2.0, -1.0, -0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 6.0, 8.0],
    },
    CompressWeightsMode.NVFP4: FP4_REF,
    CompressWeightsMode.FP4: FP4_REF,
    CompressWeightsMode.FP8_E4M3: {
        "neg": [
            -8.0,
            -6.857143402099609,
            -5.714285850524902,
            -5.142857551574707,
            -4.0,
            -2.857142925262451,
            -2.0,
            -1.0,
            0.0,
        ],
        "pos": [0.0, 1.0, 2.0, 2.857142925262451, 4.0, 5.142857551574707, 5.714285850524902, 6.857143402099609, 8.0],
        "neg-pos": [
            -8.0,
            -6.857143402099609,
            -5.714285850524902,
            -5.142857551574707,
            -4.0,
            -2.857142925262451,
            -2.0,
            -1.0,
            0.0,
            1.0,
            2.0,
            2.857142925262451,
            4.0,
            5.142857551574707,
            5.714285850524902,
            6.857143402099609,
        ],
    },
}


@pytest.mark.parametrize(
    "mode",
    (
        CompressWeightsMode.NVFP4,
        CompressWeightsMode.FP4,
        CompressWeightsMode.MXFP4,
        CompressWeightsMode.FP8_E4M3,
        CompressWeightsMode.MXFP8_E4M3,
    ),
)
@pytest.mark.parametrize(
    "id_,data",
    (
        ("neg", [-8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0]),
        ("pos", [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        ("neg-pos", [-8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
    ),
)
def test_float_compressed_weighs_range(mode, id_, data):
    data = np.array(data).astype(np.float32)
    w = Tensor(data)

    config = WeightCompressionConfig(mode=mode)
    cw = do_float_quantization(w, config, -1)

    decompressed_weight = do_float_dequantization(cw, -1).data
    if mode in TEST_FLOAT_COMPRESSED_REFS:
        ref = TEST_FLOAT_COMPRESSED_REFS[mode][id_]
        fp32_ref = np.array(ref).astype(np.float32)
        assert np.allclose(decompressed_weight.data, fp32_ref)
    else:
        assert np.allclose(decompressed_weight, w.data)


@pytest.mark.parametrize(
    ("data"),
    (
        ([-8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0]),
        ([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        ([-8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
        ([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5]),
    ),
)
def test_codebook_weights_range(data):
    data = np.array(data).astype(np.float32)
    codebook = data
    max_diff = 0.1
    w = Tensor(data + (np.random.rand(*data.shape) - 0.5) * max_diff)
    config = WeightCompressionConfig(mode=CompressWeightsMode.CODEBOOK, codebook_values=Tensor(data))
    cw = do_float_quantization(w, config, -1)

    uncompressed_data = codebook[cw.tensor.data] * cw.scale.data

    indexes = cw.tensor.flatten()
    target = np.arange(indexes.shape[0])
    assert np.allclose(indexes.data, target)
    assert np.all(np.abs(uncompressed_data.data - data) <= max_diff)
    assert np.allclose(do_float_dequantization(cw).data, uncompressed_data)


@pytest.mark.parametrize(
    ("config", "precompute_scale", "precompute_zero_point", "raises"),
    [
        (WeightCompressionConfig(CompressWeightsMode.INT8_ASYM), False, False, False),
        (WeightCompressionConfig(CompressWeightsMode.INT8_ASYM), True, True, False),
        (WeightCompressionConfig(CompressWeightsMode.INT8_ASYM), True, False, True),
        (WeightCompressionConfig(CompressWeightsMode.INT8_ASYM), False, True, True),
        (WeightCompressionConfig(CompressWeightsMode.INT4_ASYM), False, False, False),
        (WeightCompressionConfig(CompressWeightsMode.INT4_ASYM), True, True, False),
        (WeightCompressionConfig(CompressWeightsMode.INT4_ASYM), True, False, True),
        (WeightCompressionConfig(CompressWeightsMode.INT4_ASYM), False, True, True),
        (WeightCompressionConfig(CompressWeightsMode.INT8_SYM), True, False, False),
        (WeightCompressionConfig(CompressWeightsMode.INT8_SYM), False, False, False),
        (WeightCompressionConfig(CompressWeightsMode.INT4_SYM), True, False, False),
        (WeightCompressionConfig(CompressWeightsMode.INT4_SYM), False, False, False),
        (WeightCompressionConfig(CompressWeightsMode.INT3_SYM), True, False, False),
        (WeightCompressionConfig(CompressWeightsMode.INT3_SYM), False, False, False),
        (WeightCompressionConfig(CompressWeightsMode.INT2_SYM), True, False, False),
        (WeightCompressionConfig(CompressWeightsMode.INT2_SYM), False, False, False),
    ],
)
def test_int_quantization_with_precomputed_parameters(config, precompute_scale, precompute_zero_point, raises):
    precomputed_scale, precomputed_zero_point = None, None
    weight = Tensor(((np.arange(11) - 5) / 10).astype(np.float32)[:, None])
    if precompute_scale:
        precomputed_scale = Tensor(-((np.arange(11) - 5) / 100).astype(np.float32)[:, None])
    if precompute_zero_point:
        precomputed_zero_point = Tensor(np.arange(11).astype(np.int32)[:, None])

    if raises:
        with pytest.raises(ValueError) as exc_info:
            do_integer_quantization(weight, config, -1, precomputed_scale, precomputed_zero_point)
            assert exc_info.value == (
                "If precomputed quantization parameters are provided, both scale and zero point "
                "are required for asymmetric quantization."
            )
        return
    compressed_weight = do_integer_quantization(weight, config, -1, precomputed_scale, precomputed_zero_point)
    scale, zero_point = compressed_weight.scale, compressed_weight.zero_point

    if precompute_scale:
        assert np.allclose(scale.data, precomputed_scale.data)
    if config.is_asym_mode:
        if precompute_zero_point:
            assert np.allclose(zero_point.data, precomputed_zero_point.data)
    else:
        assert zero_point is None


@pytest.mark.parametrize("mode", INT4_MODES)
def test_one_dimentional_samples(mode):
    model = AWQMatmulModel().ov_model
    sz = 8
    n_samples = 10
    dataset = Dataset([np.ones([1, i + 1, sz]) for i in range(n_samples)])

    compressed_model = compress_weights(model, mode=mode, ratio=1.0, group_size=-1, dataset=dataset, awq=True)

    for op in compressed_model.get_ordered_ops():
        op_name = op.get_friendly_name()
        if op.get_type_name() == "Constant" and ("/zero_point" in op_name or "/scale" in op_name):
            assert op.get_shape() == [sz, 1]


@pytest.mark.parametrize("mode", INT4_NF4_MODES)
def test_call_max_var_criterion_with_dataset_gptq_neg_group_size(mode):
    model = AWQMatmulModel().ov_model
    sz = 8
    dataset = Dataset([np.ones([1, sz, sz])])

    compressed_model = compress_weights(model, mode=mode, ratio=1.0, group_size=-1, dataset=dataset, gptq=True)

    for op in compressed_model.get_ordered_ops():
        op_name = op.get_friendly_name()
        if op.get_type_name() == "Constant" and ("/zero_point" in op_name or "/scale" in op_name):
            assert op.get_shape() == [sz, 1]


@pytest.mark.parametrize(
    "params, transpose_b",
    ((None, True), (LoraParams(adapter_rank=4, use_int8_adapters=False), False)),
)
def test_lora_adapters_in_the_graph(params, transpose_b):
    advanced_parameters = CompressionParams() if params is None else CompressionParams(lora_correction_params=params)
    model = LMLinearModel(transpose_b=transpose_b)
    ov_model = model.ov_model
    dataset = Dataset(np.ones(inp.shape) for inp in ov_model.inputs)

    compressed_model = compress_weights(
        ov_model,
        mode=CompressWeightsMode.INT4_SYM,
        ratio=1.0,
        group_size=8,
        dataset=dataset,
        all_layers=True,
        lora_correction=True,
        advanced_parameters=advanced_parameters,
    )
    input_node = compressed_model.inputs[0].node
    target_inputs = input_node.output(0).get_target_inputs()
    assert len(target_inputs) == 2
    for target_input in target_inputs:
        next_node = target_input.get_node()
        assert next_node.type_info.name == "MatMul"
        shape = get_shape_for_second_input(next_node)
        if shape != model.get_weight_shape(transpose_b):
            assert shape == [advanced_parameters.lora_correction_params.adapter_rank, model.hidden_dim]
            node = get_next_node(next_node)
            assert node.type_info.name == "MatMul"
            assert get_shape_for_second_input(node) == [
                LMLinearModel.OUTPUT_DIM,
                advanced_parameters.lora_correction_params.adapter_rank,
            ]
        else:
            node = get_next_node(next_node)
            assert node.type_info.name == "Add"

    num_u8 = sum(1 for op in compressed_model.get_ordered_ops() if op.get_element_type() == ov.Type.u8)
    ref_u8 = 4 if advanced_parameters.lora_correction_params.use_int8_adapters else 0
    assert ref_u8 == num_u8


@pytest.mark.parametrize(
    "mode, apply_regularization, is_per_channel",
    (
        (CompressWeightsMode.INT4_SYM, True, False),
        (CompressWeightsMode.NF4, True, False),
        (CompressWeightsMode.NF4, True, True),
    ),
)
def test_lora_adapters_reduce_noise(zero_seed, mode, apply_regularization, is_per_channel, mocker, tmp_path):
    mocker.patch("nncf.quantization.algorithms.weight_compression.lora_correction.DEBUG_LOG_DIR", str(tmp_path))

    model = LMLinearModel()
    group_size = -1 if is_per_channel else model.hidden_dim // 2
    model = model.ov_model
    n_iters = 1
    ie = ov.Core()
    input_data = [np.ones(inp.shape) for inp in model.inputs]
    dataset = Dataset(input_data)

    compiled_model = ie.compile_model(model, "CPU")
    infer_request = compiled_model.create_infer_request()
    fp32_out = infer_request.infer(input_data, share_inputs=True)
    fp32_out = next(iter(fp32_out.values()))
    int4_model = compress_weights(model, mode=mode, ratio=1.0, group_size=group_size, dataset=dataset, all_layers=True)
    compiled_model = ie.compile_model(int4_model, "CPU")
    infer_request = compiled_model.create_infer_request()
    int4_out = infer_request.infer(input_data, share_inputs=True)
    int4_out = next(iter(int4_out.values()))
    noise_before = np.mean(np.abs(fp32_out - int4_out))

    model = LMLinearModel().ov_model

    with nncf_debug():
        int4_model = compress_weights(
            model,
            mode=mode,
            ratio=1.0,
            group_size=group_size,
            dataset=dataset,
            all_layers=True,
            lora_correction=True,
            advanced_parameters=CompressionParams(
                lora_correction_params=LoraParams(
                    apply_regularization=apply_regularization, num_iterations=n_iters, adapter_rank=2
                )
            ),
        )
    compiled_model = ie.compile_model(int4_model, "CPU")
    infer_request = compiled_model.create_infer_request()
    int4_out = infer_request.infer(input_data, share_inputs=True)
    int4_out = next(iter(int4_out.values()))
    noise_after = np.mean(np.abs(fp32_out - int4_out))
    assert noise_after < noise_before

    # expect dumping of quantization noise N times: initial noise + noise after SVD + twice per each iteration
    df = pd.read_csv(tmp_path / "lora" / "noises.csv")
    assert len(df.index) == n_iters * 2 + 2

    # difference between initial and final noise expected to be positive
    df = df.drop(df.columns[[0]], axis=1)
    noise_reduction = df.iloc[0] - df.iloc[-1]
    assert all(noise_reduction > 0)


@pytest.mark.parametrize(
    "activation_dtype, weight_dtype",
    [
        (ov.Type.f32, ov.Type.f32),
        (ov.Type.f32, ov.Type.f16),
        (ov.Type.f32, ov.Type.bf16),
        (ov.Type.f32, ov.Type.f8e4m3),
        (ov.Type.f32, ov.Type.f8e5m2),
        (ov.Type.f16, ov.Type.f16),
        (ov.Type.f16, ov.Type.f8e4m3),
        (ov.Type.f16, ov.Type.f8e5m2),
        (ov.Type.bf16, ov.Type.bf16),
        (ov.Type.bf16, ov.Type.f8e4m3),
        (ov.Type.bf16, ov.Type.f8e5m2),
    ],
)
def test_compression_with_lora_for_different_dtypes(activation_dtype, weight_dtype):
    model = IdentityMatmul(weights_dtype=weight_dtype, activation_dtype=activation_dtype).ov_model

    data_type = np.float16 if activation_dtype in [ov.Type.f16, ov.Type.bf16] else np.float32
    input_data = [np.ones(inp.shape, dtype=data_type) for inp in model.inputs]
    dataset = Dataset(input_data)

    compressed_model = compress_weights(
        model,
        mode=CompressWeightsMode.INT4_SYM,
        ratio=1.0,
        group_size=1,
        dataset=dataset,
        all_layers=True,
        lora_correction=True,
        advanced_parameters=CompressionParams(
            lora_correction_params=LoraParams(num_iterations=0, adapter_rank=3, use_int8_adapters=True)
        ),
    )

    name_to_node_map = {op.get_friendly_name(): op for op in compressed_model.get_ops()}
    scale_multiply_node = name_to_node_map["weights/fq_weights_1"]
    check_compressed_matmul_subgraph(scale_multiply_node, activation_dtype, weight_dtype)

    v_adapter_node = name_to_node_map["MatMul_lora_A/fq_weights_1"]
    check_compressed_matmul_subgraph(v_adapter_node, activation_dtype, weight_dtype, True)

    u_adapter_node = name_to_node_map["MatMul_lora_B/fq_weights_1"]
    check_compressed_matmul_subgraph(u_adapter_node, activation_dtype, weight_dtype, True)


def test_compression_with_lora_with_subset_size(mocker):
    subset_size = 2
    dataset_size = 4
    model = LMLinearModel()
    ov_model = model.ov_model
    input_data = [np.ones(inp.shape) for inp in ov_model.inputs] * dataset_size
    dataset = Dataset(input_data)

    from nncf.quantization.algorithms.weight_compression import lora_correction

    get_stats_spy = mocker.spy(lora_correction, "process_stats")

    compress_weights(
        ov_model,
        mode=CompressWeightsMode.INT4_SYM,
        ratio=1.0,
        group_size=8,
        dataset=dataset,
        all_layers=True,
        lora_correction=True,
        advanced_parameters=CompressionParams(
            lora_correction_params=LoraParams(
                num_iterations=0, adapter_rank=3, use_int8_adapters=False, subset_size=subset_size
            )
        ),
    )

    get_stats_spy.assert_called_once()
    s, X = get_stats_spy.spy_return
    assert X.shape == (model.hidden_dim, subset_size)
    assert s.shape == (model.hidden_dim,)


def test_lora_with_mixed_precision():
    model = AWQMatmulModel().ov_model
    sz = 8
    dataset = Dataset([np.ones([1, sz, sz])])

    compressed_model = compress_weights(
        model, mode=CompressWeightsMode.INT4_ASYM, ratio=0.5, group_size=-1, dataset=dataset, lora_correction=True
    )
    for op in compressed_model.get_ordered_ops():
        op_name = op.get_friendly_name()
        if op.get_type_name() == "Constant" and ("/zero_point" in op_name or "/scale" in op_name):
            assert op.get_shape() == [sz, 1]


@pytest.mark.parametrize("backup_mode", [BackupMode.NONE, BackupMode.INT8_ASYM, BackupMode.INT8_SYM])
def test_data_free_compression_with_backup_mode(backup_mode):
    model = AWQMatmulModel().ov_model
    compressed_model = compress_weights(
        model,
        mode=CompressWeightsMode.NF4,
        ratio=0.7,
        group_size=-1,
        backup_mode=backup_mode,
    )
    act_num = 0
    num_compressed = 3
    if backup_mode == BackupMode.INT8_ASYM:
        backup_ov_mode = ov.Type.u8
    elif backup_mode == BackupMode.INT8_SYM:
        backup_ov_mode = ov.Type.i8
    else:
        backup_ov_mode = ov.Type.f32
    for op in compressed_model.get_ops():
        if op.get_type_name() == "Constant":
            if op.get_element_type() == ov.Type.nf4:
                act_num += 1
            elif "/scale" in op.get_friendly_name():
                assert op.get_element_type() == ov.Type.f16
            else:
                assert op.get_element_type() == backup_ov_mode
    assert act_num == num_compressed


@pytest.mark.parametrize("use_scoped_config", [False, True], ids=["default", "scoped_config"])
@pytest.mark.parametrize("backup_mode", [BackupMode.NONE, BackupMode.INT8_ASYM, BackupMode.INT8_SYM])
@pytest.mark.parametrize(
    ("params", "num_compressed"),
    (
        ({"all_layers": True}, 8),
        ({"all_layers": False}, 6),
        ({"sensitivity_metric": SensitivityMetric.HESSIAN_INPUT_ACTIVATION}, 6),
        ({"sensitivity_metric": SensitivityMetric.MEAN_ACTIVATION_VARIANCE}, 6),
        ({"sensitivity_metric": SensitivityMetric.MAX_ACTIVATION_VARIANCE}, 6),
        ({"sensitivity_metric": SensitivityMetric.MEAN_ACTIVATION_MAGNITUDE}, 6),
        ({"scale_estimation": True}, 6),
        ({"lora_correction": True}, 6),
        ({"gptq": True}, 6),
        ({"awq": True}, 6),
    ),
)
def test_data_based_compression_with_backup_mode(backup_mode, params, num_compressed, use_scoped_config):
    model = AWQMatmulModel().ov_model
    sz = 8
    n_samples = 10
    dataset = Dataset([np.ones([1, i + 1, sz]) for i in range(n_samples)])

    scoped_configs = None
    if use_scoped_config:
        scoped_configs = [nncf.ScopedConfig(names=["MatMul_1"], mode=CompressWeightsMode.INT4_SYM, group_size=-1)]
        num_compressed = 6

    compressed_model = compress_weights(
        model,
        mode=CompressWeightsMode.INT4_ASYM,
        ratio=0.8,
        group_size=-1,
        dataset=dataset,
        backup_mode=backup_mode,
        scoped_configs=scoped_configs,
        **params,
    )
    act_num = 0
    scoped_num = 0
    if backup_mode == BackupMode.INT8_ASYM:
        backup_ov_mode = ov.Type.u8
    elif backup_mode == BackupMode.INT8_SYM:
        backup_ov_mode = ov.Type.i8
    else:
        backup_ov_mode = ov.Type.f32
    for op in compressed_model.get_ops():
        if op.get_type_name() == "Constant":
            if op.get_element_type() == ov.Type.u4:
                act_num += 1
            elif op.get_element_type() == ov.Type.i4:
                scoped_num += 1
            elif "/scale" in op.get_friendly_name():
                assert op.get_element_type() == ov.Type.f16
            elif "_lora_" in op.get_friendly_name():
                assert op.get_element_type() == ov.Type.u8
            else:
                assert op.get_element_type() == backup_ov_mode
    assert act_num == num_compressed
    assert scoped_num == (1 if use_scoped_config else 0)


@pytest.mark.parametrize(
    (
        "compress_mode",
        "backup_mode",
        "num_compressed",
        "scale_type",
    ),
    [
        # FP4
        (CompressWeightsMode.FP4, BackupMode.NONE, 3, ov.Type.f16),
        (CompressWeightsMode.FP4, BackupMode.FP8_E4M3, 3, ov.Type.f16),
        (CompressWeightsMode.FP4, None, 3, ov.Type.f16),
        # MXFP4
        (CompressWeightsMode.MXFP4, BackupMode.NONE, 3, ov.Type.f8e8m0),
        (CompressWeightsMode.MXFP4, BackupMode.MXFP8_E4M3, 3, ov.Type.f8e8m0),
        (CompressWeightsMode.MXFP4, None, 3, ov.Type.f8e8m0),
    ],
)
def test_fp4_compression_with_backup_mode(
    compress_mode,
    backup_mode,
    num_compressed,
    scale_type,
):
    model = SequentialMatmulModel(mm_hidden_dim=32).ov_model

    compressed_model = compress_weights(
        model,
        mode=compress_mode,
        ratio=0.8,
        group_size=32,
        backup_mode=backup_mode,
    )

    backup_ov_type = ov.Type.f32 if backup_mode == BackupMode.NONE else ov.Type.f8e4m3
    act_num = 0
    for op in compressed_model.get_ops():
        if op.get_type_name() != "Constant":
            continue

        if op.get_element_type() == ov.Type.f4e2m1:
            act_num += 1
        elif "/scale" in op.get_friendly_name():
            assert op.get_element_type() == scale_type
        elif "Constant_" in op.get_friendly_name():
            continue
        else:
            assert op.get_element_type() == backup_ov_type

    assert act_num == num_compressed


NVFP4_MatMul_REFERENCE_OUTPUT = np.array(
    [
        [
            [
                1.1840625,
                3.8781247,
                6.0718746,
                9.1375,
                12.570938,
                14.572499,
                17.49,
                20.4,
                23.31,
                26.234999,
                29.144999,
                29.144999,
                32.07,
                34.98,
                37.89,
                40.8,
            ]
        ]
    ]
)


@pytest.mark.xfail(
    is_arm_cpu(),
    reason="Ticket: 176785.",
)
def test_nvfp4_openvino_compilation_sanity():
    model = MatMul(input_shape=[1, 1, 16], output_dim=16).ov_model
    input_data = np.ones([1, 1, 16], dtype=np.float32) * 0.01

    compressed_model = compress_weights(
        model,
        mode=CompressWeightsMode.NVFP4,
        ratio=1.0,
        all_layers=True,
    )

    has_nvfp4_weights = any(
        op.get_type_name() == "Constant" and op.get_element_type() == ov.Type.f4e2m1
        for op in compressed_model.get_ops()
    )
    assert has_nvfp4_weights

    compressed_compiled_model = ov.compile_model(compressed_model, device_name="CPU")
    compressed_output = compressed_compiled_model(input_data)[0]

    assert np.allclose(compressed_output, NVFP4_MatMul_REFERENCE_OUTPUT)


def test_awq_fp16_overflow_fix(mocker):
    """
    Special model with low magnitude activations for testing the fix for overflow in AWQ fp16 quantization.
    """
    dim = 8
    model = AWQModel_fp16_overlow(dim=8).ov_model
    dataset = Dataset(16 * [0.01 * np.ones((1, 2 * dim + 1, dim))])

    from nncf.quantization.algorithms.weight_compression.algorithm import AWQ

    awq_spy = mocker.spy(AWQ, "_clamp_scale")

    compress_weights(model, mode=CompressWeightsMode.INT4_SYM, group_size=-1, dataset=dataset, awq=True, ratio=1.0)

    assert awq_spy.call_count == 36

    for call, res in zip(awq_spy.call_args_list, awq_spy.spy_return_list):
        scale = call[0][2]
        clamped_scale = call[0][3]
        assert np.all(scale.data <= clamped_scale.data)
        assert np.all(scale.data <= res.data)
        assert np.any(scale.data < res.data)


@pytest.mark.parametrize("n_extra_dims", [0, 1, 2])
def test_data_aware_algo_with_different_activation_dimensions(n_extra_dims):
    model = AWQMatmulModel(n_extra_dims=n_extra_dims).ov_model
    dataset = Dataset([np.ones([1] * n_extra_dims + [8, 8])])
    compress_weights(
        model,
        mode=CompressWeightsMode.INT4_ASYM,
        group_size=-1,
        dataset=dataset,
        awq=True,
        ratio=0.5,
        sensitivity_metric=SensitivityMetric.MEAN_ACTIVATION_MAGNITUDE,
    )


@pytest.mark.parametrize(
    "input_shape",
    [
        LMLinearModel.INPUT_SHAPE,
        [3, 5, 16],
        [1, 1, 16],
    ],
)
@pytest.mark.parametrize(
    "kwargs",
    [
        dict(scale_estimation=True),
        dict(lora_correction=True),
        dict(
            gptq=True,
            scale_estimation=True,
            advanced_parameters=CompressionParams(gptq_params=GPTQParams(subset_size=2)),
        ),
        dict(
            awq=True,
            gptq=True,
            scale_estimation=True,
            advanced_parameters=CompressionParams(gptq_params=GPTQParams(subset_size=2)),
        ),
    ],
)
def test_compression_with_different_algo_combinations(input_shape, kwargs):
    dataset_size = 4
    model = LMLinearModel(input_shape=input_shape).ov_model
    input_data = [np.ones(inp.shape) for inp in model.inputs] * dataset_size
    dataset = Dataset(input_data)

    compress_weights(
        model,
        mode=CompressWeightsMode.INT4_SYM,
        ratio=1.0,
        group_size=8,
        subset_size=2,
        dataset=dataset,
        all_layers=True,
        **kwargs,
    )


@pytest.mark.parametrize("disabled", [False, True])
def test_disabled_optimized_compression(disabled):
    hidden_dim = (MIN_INPUT_SIZE_FOR_OPTIMIZED_COMPRESSION // LMLinearModel.OUTPUT_DIM) + 1
    model = LMLinearModel(input_shape=[1, 24, hidden_dim]).ov_model

    def run_compression():
        compress_weights(model, mode=CompressWeightsMode.INT8_ASYM)

    fn_to_patch = opt_fns.do_integer_quantization
    patch_path = f"nncf.openvino.optimized_functions.{fn_to_patch.__name__}"
    with patch(patch_path, side_effect=fn_to_patch) as mock:
        if disabled:
            with set_env_variable("NNCF_DISABLE_OPTIMIZED_COMPRESSION", "1"):
                run_compression()
            mock.assert_not_called()
        else:
            run_compression()
            mock.assert_called_once()


@pytest.mark.parametrize(
    "weight,scale", [(np.array([-0.07263] * 2, np.float16), np.array([0.08564102] * 2, np.float32))]
)
def test_nf4_quantization_mid_quant(weight, scale):
    weight = Tensor(weight)
    scale = Tensor(scale)
    # norm_weight equals -0.8480964 (one bit away from the first NF4 quantile center)
    norm_weight = _calculate_normalized_weight(weight, scale)
    nf4_quant = _calculate_float_quantized_weight(norm_weight, TensorDataType.nf4)

    norm_weight_ov_backend = Tensor(ov.Tensor(norm_weight.data, norm_weight.shape, ov.Type.f32))
    ref_nf4_quant = norm_weight_ov_backend.astype(TensorDataType.nf4).as_numpy_tensor()

    np.testing.assert_allclose(nf4_quant.data, ref_nf4_quant.data, atol=0, rtol=0)


@pytest.mark.parametrize(
    "input_val,expected_val,description",
    [
        (-7.0, -6.0, "Lower than quantile range"),
        (7.0, 6.0, "Higher than quantile range"),
        (-np.inf, -6.0, "Negative inf should saturate to -6.0 (OCP MX v1.0 Sec. 5.3.3)"),
        (np.inf, 6.0, "Positive inf should saturate to +6.0 (OCP MX v1.0 Sec. 5.3.3)"),
        (-5.0, -4.0, "Should pick nearest EVEN index (index 2: -4.0)"),
        (-3.5, -4.0, "Should pick nearest EVEN index (index 2: -4.0)"),
        (1.75, 2.0, "Should pick nearest EVEN index (index 12: 2.0)"),
        (2.5, 2.0, "Should pick nearest EVEN index (index 12: 2.0)"),
        (-4.0, -4.0, "Exactly on a quantile"),
        (0.0, 0.0, "Value 0.0 is on quantile boundary"),
        (-0.0, 0.0, "Value -0.0 is on quantile boundary"),
        (-0.25, 0.0, "Should round up, 0.0 (even index)"),
        (0.25, 0.0, "Should round down, 0.0 (even index)"),
        (-0.49, -0.5, "Closer to -0.5"),
        (-0.51, -0.5, "Closer to -0.5)"),
    ],
)
def test_mxfp4_quantization_edge_cases(input_val, expected_val, description):
    norm_weight = Tensor(np.array([input_val], dtype=np.float32))
    result = _calculate_float_quantized_weight(norm_weight, TensorDataType.f4e2m1)

    assert result.data[0] == expected_val, (
        f"{description}: Expected {expected_val}, got {result.data[0]} for input value {input_val}"
    )
    if expected_val == 0.0 and not np.signbit(input_val):
        assert not np.signbit(result.data[0])


@pytest.mark.parametrize(
    "input_val,expected_val,description",
    [
        # --- Zeros ---
        (0.0, 0.0, "Positive zero should stay 0.0"),
        (-0.0, 0.0, "Negative zero should quantize to +0.0 (LUT[0])"),
        # --- Small subnormals & underflow (based on LUT[0..15]) ---
        # LUT[1] = 0.001953125
        (0.0005, 0.0, "Too small magnitude should underflow to 0.0"),
        (0.001, 0.001953125, "Small positive should become smallest positive subnormal (LUT[1])"),
        (-0.001, -0.001953125, "Negative small should become smallest negative subnormal (-LUT[1])"),
        # A few more subnormal points (LUT[2] and LUT[4])
        # LUT[2] = 0.00390625, LUT[4] = 0.0078125
        (0.003, 0.00390625, "Should round up to subnormal 0.00390625 (LUT[2])"),
        (0.006, 0.005859375, "Should round to subnormal 0.005859375 (LUT[3])"),
        (-0.006, -0.005859375, "Negative should round to -0.005859375 (LUT[3])"),
        # --- Around the transition into 'larger' subnormals / small normals ---
        # LUT[16] = 0.03125
        (0.03125, 0.03125, "0.03125 exactly representable (LUT[16])"),
        (0.030, 0.029296875, "0.030 should round to 0.029296875 (LUT[15])"),
        (-0.030, -0.029296875, "Negative rounding around -0.029296875"),
        # --- Normal range values (taken directly from LUT for guaranteed exactness) ---
        # From LUT around 0.0625..0.25
        (0.0625, 0.0625, "0.0625 exactly representable (LUT[24])"),
        (0.0703125, 0.0703125, "0.0703125 exactly representable (LUT[25])"),
        (0.078125, 0.078125, "0.078125 exactly representable (LUT[26])"),
        (0.109375, 0.109375, "0.109375 exactly representable (LUT[30])"),
        (0.125, 0.125, "0.125 exactly representable (LUT[32])"),
        (0.25, 0.25, "0.25 exactly representable (LUT[40])"),
        # A couple of midpoints to test rounding-to-nearest-even-ish behavior
        (0.26, 0.25, "0.26 closer to 0.25 than 0.28125 – should round to 0.25"),
        (0.28, 0.28125, "0.28 closer to 0.28125 (LUT[41]) – should round up"),
        # --- Symmetry around zero for normals ---
        (0.5, 0.5, "0.5 exactly representable (LUT[48])"),
        (-0.5, -0.5, "-0.5 exactly representable"),
        (1.0, 1.0, "1.0 exactly representable (LUT[56])"),
        (-1.0, -1.0, "-1.0 exactly representable"),
        (1.75, 1.75, "1.75 exactly representable (LUT[62])"),
        (-1.75, -1.75, "-1.75 exactly representable"),
        # --- Values in the 'integer-like' region ---
        (2.0, 2.0, "2.0 exactly representable (LUT[64])"),
        (3.0, 3.0, "3.0 exactly representable (LUT[68])"),
        (4.0, 4.0, "4.0 exactly representable (LUT[72])"),
        (5.0, 5.0, "5.0 exactly representable (LUT[74])"),
        (6.0, 6.0, "6.0 exactly representable (LUT[76])"),
        (7.0, 7.0, "7.0 exactly representable (LUT[78])"),
        (8.0, 8.0, "8.0 exactly representable (LUT[80])"),
        (-8.0, -8.0, "-8.0 exactly representable"),
        # --- Larger finite values near high end of LUT ---
        (16.0, 16.0, "16.0 exactly representable (LUT[88])"),
        (32.0, 32.0, "32.0 exactly representable (LUT[96])"),
        (64.0, 64.0, "64.0 exactly representable (LUT[104])"),
        (128.0, 128.0, "128.0 exactly representable (LUT[112])"),
        (256.0, 256.0, "256.0 exactly representable (LUT[120])"),
        (448.0, 448.0, "448.0 exactly representable (LUT[126], max finite)"),
        # --- Rounding near the max finite value ---
        (400.0, 384.0, "400.0 should round to the nearest representable (LUT[116] = 384.0)"),
        (460.0, 448.0, "460.0 should round to max finite 448.0 (LUT[126])"),
        # --- Overflow / NaN / Inf handling ---
        (500.0, np.nan, "Above max finite range, should overflow to NaN"),
        (1e4, np.nan, "Way above max finite range, should overflow to NaN"),
        (np.inf, np.nan, "+inf should map to NaN (no Inf representation)"),
        (-np.inf, np.nan, "-inf should map to NaN (no Inf representation)"),
        (np.nan, np.nan, "NaN input should remain NaN after quantization/dequantization"),
    ],
)
@pytest.mark.parametrize("backend", ["numpy", "openvino"])
def test_f8e4m3_quantization_edge_cases(input_val, expected_val, description, backend):
    norm_weight = Tensor(np.array([input_val], dtype=np.float32))
    if backend == "numpy":
        result = _calculate_float_quantized_weight(norm_weight, TensorDataType.f8e4m3)
    else:
        result = (
            norm_weight.as_openvino_tensor()
            .astype(TensorDataType.f8e4m3)
            .astype(TensorDataType.float32)
            .as_numpy_tensor()
        )

    out = result.data[0]

    if isinstance(expected_val, float) and np.isnan(expected_val):
        assert np.isnan(out), f"{description}: Expected NaN, got {out} for input value {input_val}"
    else:
        assert out == expected_val, f"{description}: Expected {expected_val}, got {out} for input value {input_val}"


@pytest.mark.parametrize(
    "codebook",
    [
        np.array([0.2, 0.2, 0.3, 0.4], dtype=np.float32),
        np.array([0.5, 0.2, 0.3, 0.4], dtype=np.float32),
        np.array([[-1, 0, 1, 2, 3], [-1, 0, 1, 2, 3]], dtype=np.float32),
        np.array([5], dtype=np.float32),
    ],
)
def test_codebook_is_correct_array(codebook):
    model = SequentialMatmulModel().ov_model

    # The codebook should be a non empty 1D numpy array and sorted
    with pytest.raises(nncf.ValidationError):
        compress_weights(
            model,
            mode=CompressWeightsMode.CODEBOOK,
            group_size=-1,
            advanced_parameters=nncf.AdvancedCompressionParameters(codebook=codebook),
        )


@pytest.mark.parametrize("value_type", [None, TensorDataType.float16, TensorDataType.f8e4m3, TensorDataType.int8])
@pytest.mark.parametrize("group_size", [-1, 4])
def test_adaptive_codebooks(value_type, group_size):
    model = AWQMatmulModel().ov_model
    dataset = Dataset([np.ones([1, 8, 8])])
    advanced_parameters = (
        CompressionParams()
        if value_type is None
        else CompressionParams(adaptive_codebook_params=CodebookParams(value_type=value_type))
    )

    n_matmuls = 0
    for op in model.get_ordered_ops():
        if op.get_type_name() == "MatMul":
            n_matmuls += 1

    compressed_model = compress_weights(
        model,
        mode=CompressWeightsMode.ADAPTIVE_CODEBOOK,
        group_size=group_size,
        dataset=dataset,
        advanced_parameters=advanced_parameters,
    )

    n_gathers = 0
    for op in compressed_model.get_ordered_ops():
        if op.get_type_name() == "Gather":
            n_gathers += 1

    # For each MatMul except lm_head, there should be one Gather operation to fetch from the codebook
    assert n_gathers == n_matmuls - 1


class TestOVTemplateWeightCompression(TemplateWeightCompression):
    @staticmethod
    def get_matmul_model() -> ov.Model:
        return IdentityMatmul().ov_model

    @staticmethod
    def get_RoPE_model(degree: int) -> ov.Model:
        return RoPEModelWC(degree=degree).ov_model

    @staticmethod
    def get_SAM_PE_model() -> ov.Model:
        return SAMPEModel().ov_model

    @staticmethod
    def get_sequential_matmul_model(transpose_a: bool) -> ov.Model:
        return SequentialMatmulModel(transpose_a=transpose_a).ov_model

    @staticmethod
    def get_model_for_test_scale_estimation(transpose_a: bool):
        return MatMul(transpose_a=transpose_a).ov_model

    @staticmethod
    def get_moe_model_for_test_scale_estimation(transpose_a: bool, grouped_mm: bool = False):
        if grouped_mm:
            return GroupedMatMulModel().ov_model
        return SimpleMoEModel(transpose_a=transpose_a).ov_model

    @staticmethod
    def get_awq_model(non_mergable_pattern: bool, is_3d_weights: bool, grouped_mm: bool = False) -> ov.Model:
        if grouped_mm:
            return GroupedMatMulModel(mergeable=not non_mergable_pattern).ov_model
        # if is_3d_weights:
        #     return AWQMatmulModel3D(non_mergable_pattern=non_mergable_pattern).ov_model
        return AWQMatmulModel(non_mergable_pattern=non_mergable_pattern, is_3d_weights=is_3d_weights).ov_model

    @staticmethod
    def get_different_channel_size_model(channel_sizes: list[int]) -> ov.Model:
        return DifferentChannelSizeMatmulModel(channel_sizes=channel_sizes).ov_model

    @staticmethod
    def get_awq_act_model(is_3d_weights, with_multiply, n_layers):
        return AWQActMatmulModel(with_multiply=with_multiply, n_layers=n_layers, is_3d_weights=is_3d_weights).ov_model

    @staticmethod
    def get_transposable_awq_model(transpose_a, transpose_b, input_shape=None, is_3d_weights: bool = False):
        ov_model = AWQModel(
            transpose_a=transpose_a, transpose_b=transpose_b, input_shape=input_shape, is_3d_weights=is_3d_weights
        ).ov_model
        return ov_model

    @staticmethod
    def to_tensor(x) -> np.ndarray:
        return np.array(x)

    @staticmethod
    def cast_to(x: np.ndarray, dtype: TensorDataType) -> np.ndarray:
        if dtype is TensorDataType.float32:
            return x.astype(np.float32)
        if dtype is TensorDataType.float16:
            return x.astype(np.float16)
        raise NotImplementedError

    @staticmethod
    def check_weights(model: ov.Model, ref_ids: list[int], transpose_a=False) -> None:
        names = {op.get_friendly_name() for op in model.get_ordered_ops() if op.get_element_type() == ov.Type.i4}
        low_precision_nodes = {f"weights_{i}" for i in ref_ids}
        assert low_precision_nodes == names

    @staticmethod
    def get_not_supported_algorithms() -> list[str]:
        return []

    @staticmethod
    def wrap_model(model, data):
        return model

    @staticmethod
    def get_scale_estimation_ref_path() -> Path:
        return get_actual_reference_for_current_openvino(REFERENCE_SCALES_DIR / "scale_estimation_ref.json")

    @staticmethod
    def get_orig_weight(model: ov.Model) -> Tensor:
        for op in model.get_ordered_ops():
            op_name = op.get_friendly_name()
            if op.get_type_name() == "Constant" and op_name == "Weights":
                return Tensor(op.data)

    @staticmethod
    def get_decompressed_weight(compressed_model: ov.Model, input: np.ndarray) -> Tensor:
        # Insert extra output to get the compressed weights.
        node = [op for op in compressed_model.get_ops() if op.get_friendly_name() == "Weights/fq_weights_1/convert"][0]
        output = node.output(0)
        extra_outputs = [(output, 0, None)]
        model = OVModelTransformer._insert_outputs(compressed_model, extra_outputs)
        compiled_model = ov.compile_model(model, device_name="CPU")
        weight_output = compiled_model(input)[1]
        return Tensor(weight_output)

    @staticmethod
    def get_ignored_scope_name(is_3d_weights) -> str:
        return "MatMul_5"

    @classmethod
    def get_num_int4_nodes(cls, model: ov.Model) -> int:
        return cls._get_num_typed_nodes(model, [ov.Type.i4, ov.Type.u4])

    @classmethod
    def get_num_int8_nodes(cls, model: ov.Model) -> int:
        return cls._get_num_typed_nodes(model, [ov.Type.i8, ov.Type.u8])

    @staticmethod
    def _get_num_typed_nodes(model: ov.Model, types: list[ov.Type]) -> int:
        num = 0
        for op in model.get_ops():
            if op.get_type_name() == "Constant" and op.get_element_type() in types:
                num += 1
        return num

    @staticmethod
    def get_num_int4_group_sizes(model: ov.Model) -> dict[int, int]:
        num = defaultdict(int)
        for op in model.get_ops():
            if op.get_type_name() == "Constant" and op.get_element_type() in [ov.Type.i4, ov.Type.u4]:
                num[op.get_output_shape(0)[-1]] += 1
        return num

    @pytest.fixture(params=INT4_NF4_MODES)
    def int4_mode(self, request):
        return request.param

    @staticmethod
    def get_num_multiply_from_awq(model):
        awq_num = 0
        for op in model.get_ops():
            if op.get_type_name() == "Constant" and "awq" in op.get_friendly_name():
                awq_num += 1
        return awq_num

    @staticmethod
    def get_awq_scale_ref_path() -> Path:
        return get_actual_reference_for_current_openvino(REFERENCE_SCALES_DIR / "awq_scale_ref.json")

    @staticmethod
    def get_shared_weight_model() -> ov.Model:
        return GatherAndMatmulShareData().ov_model

    @staticmethod
    def get_shared_weight_node_name() -> str:
        return "MatMul_2"

    @staticmethod
    def get_node_with_shared_weight_name() -> str:
        return "Gather_1"

    @staticmethod
    def get_scoped_configs_ref_path(ref_name: str) -> Path:
        return get_actual_reference_for_current_openvino(SCOPED_CONFIGS_REFERENCES_DIR / f"{ref_name}.json")

    @staticmethod
    def supports_int8_group_wise() -> bool:
        return True

    @pytest.fixture
    def transpose_a_supported(self) -> bool:
        return True

    def test_phi_rope_model(self):
        model = Phi3dot5RoPEModel().ov_model
        compressed_model = compress_weights(
            model,
            mode=CompressWeightsMode.INT8_SYM,
            group_size=-1,
        )
        assert self.get_num_int8_nodes(compressed_model) == 0

    @pytest.mark.parametrize("use_scoped_config", [False, True], ids=["mode", "scoped_config"])
    @pytest.mark.parametrize(
        ("group_size", "fallback_mode"),
        [
            # The reduction channel sizes of all the weights with a single reduction axis are divisible by 4
            (4, GroupSizeFallbackMode.ERROR),
            # The reduction channel sizes 24 and 20 are not divisible by 16
            (16, GroupSizeFallbackMode.IGNORE),
            (16, GroupSizeFallbackMode.ADJUST),
        ],
        ids=["group_size_4_fallback_error", "group_size_16_fallback_ignore", "group_size_16_fallback_adjust"],
    )
    @pytest.mark.parametrize("mode", INT8_MODES, ids=[mode.value for mode in INT8_MODES])
    def test_int8_group_wise(self, mode, group_size, fallback_mode, use_scoped_config):
        """
        Compares the compression config assigned to each weight node with the reference one when an INT8 mode is used
        with a group size: the weights with a single reduction axis are quantized group-wise, and the weights with
        several reduction axes, e.g. of convolutions, per-channel. The INT8 mode and the group size given by a scoped
        config that matches all the nodes are expected to result in the same configs.

        Set the NNCF_TEST_REGEN_DOT environment variable to regenerate the reference file.
        """
        advanced_parameters = AdvancedCompressionParameters(
            group_size_fallback_mode=fallback_mode, min_adjusted_group_size=8
        )
        if use_scoped_config:
            # The scoped config overrides the default INT8_ASYM per-channel configuration for all the nodes
            kwargs = dict(scoped_configs=[nncf.ScopedConfig(patterns=[".*"], mode=mode, group_size=group_size)])
        else:
            kwargs = dict(mode=mode, group_size=group_size)

        configs = self._compress_and_get_configs(
            model=EmbeddingMatmulConvModel().ov_model, advanced_parameters=advanced_parameters, **kwargs
        )

        ref_path = self.get_scoped_configs_ref_path(
            f"int8_group_wise_{mode.value}_group_size_{group_size}_fallback_{fallback_mode.value}"
        )
        # The reference is generated with the mode and the group size, and the scoped config is compared with it
        if os.getenv("NNCF_TEST_REGEN_DOT") is not None and not use_scoped_config:
            dump_to_json(ref_path, configs)

        assert configs == load_json(ref_path)
