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
import copy
import dataclasses
import operator
from collections import OrderedDict
from collections import defaultdict
from functools import reduce
from typing import Any, TypeVar

import nncf
from nncf import Dataset
from nncf.common.factory import StatisticsAggregatorFactory
from nncf.common.graph.graph import NNCFGraph
from nncf.common.graph.graph import NNCFNode
from nncf.common.graph.graph import get_node_names_matching_graph_pattern
from nncf.common.graph.transformations.commands import TargetType
from nncf.common.logging import nncf_logger
from nncf.common.logging.track_progress import track
from nncf.common.scopes import should_consider_scope
from nncf.common.tensor_statistics.statistic_point import StatisticPoint
from nncf.common.tensor_statistics.statistic_point import StatisticPointsContainer
from nncf.common.tensor_statistics.statistics import WCTensorStatistic
from nncf.common.utils.backend import BackendType
from nncf.common.utils.backend import get_backend
from nncf.common.utils.helpers import create_table
from nncf.experimental.quantization.algorithms.weight_compression.codebook_estimation import CodebookEstimation
from nncf.parameters import BackupMode
from nncf.parameters import CompressionFormat
from nncf.parameters import CompressWeightsMode
from nncf.parameters import SensitivityMetric
from nncf.quantization.advanced_parameters import AdvancedCompressionParameters
from nncf.quantization.advanced_parameters import GroupSizeFallbackMode
from nncf.quantization.advanced_parameters import ScopedConfig
from nncf.quantization.advanced_parameters import convert_to_dict_recursively
from nncf.quantization.algorithms.algorithm import Algorithm
from nncf.quantization.algorithms.weight_compression.awq import AWQ
from nncf.quantization.algorithms.weight_compression.config import FIXED_GROUP_SIZE_MODES
from nncf.quantization.algorithms.weight_compression.config import INT8_MODES
from nncf.quantization.algorithms.weight_compression.config import WeightCompressionParameters
from nncf.quantization.algorithms.weight_compression.config import get_default_group_size
from nncf.quantization.algorithms.weight_compression.constants import CB4_QUANTILES
from nncf.quantization.algorithms.weight_compression.gptq import GPTQ
from nncf.quantization.algorithms.weight_compression.lora_correction import LoraCorrectionAlgorithm
from nncf.quantization.algorithms.weight_compression.mixed_precision import MIXED_PRECISION_CRITERIA
from nncf.quantization.algorithms.weight_compression.scale_estimation import ScaleEstimation
from nncf.quantization.algorithms.weight_compression.weight_lowering import WeightCompressionConfig
from nncf.quantization.algorithms.weight_compression.weight_lowering import get_reduction_channel_size
from nncf.scopes import IgnoredScope
from nncf.scopes import Scope
from nncf.scopes import get_node_names_from_scope
from nncf.tensor import Tensor
from nncf.tensor import functions as fns
from nncf.tensor.definitions import TensorDataType

TModel = TypeVar("TModel")
TTensor = TypeVar("TTensor")

SUPPORTED_DATA_TYPES = [
    TensorDataType.float16,
    TensorDataType.bfloat16,
    TensorDataType.float32,
    TensorDataType.float64,
    TensorDataType.f8e4m3,
    TensorDataType.f8e5m2,
]


def get_weight_compression_configuration(
    mode: CompressWeightsMode = CompressWeightsMode.INT8_ASYM,
    dataset: Dataset | None = None,
    ratio: float | None = None,
    group_size: int | None = None,
    all_layers: bool | None = None,
    awq: bool | None = None,
    scale_estimation: bool | None = None,
    gptq: bool | None = None,
    lora_correction: bool | None = None,
    ignored_scope: Scope | IgnoredScope | None = None,
    sensitivity_metric: SensitivityMetric | None = None,
    backup_mode: BackupMode | None = None,
    advanced_parameters: AdvancedCompressionParameters | None = None,
    scoped_configs: list[ScopedConfig] | None = None,
) -> dict[str, Any]:
    """
    Generates a configuration dictionary for weight compression based on the provided parameters.
    """
    if group_size is None:
        group_size = get_default_group_size(mode)
    if backup_mode is None:
        if mode in [CompressWeightsMode.MXFP4, CompressWeightsMode.MXFP8_E4M3]:
            backup_mode = BackupMode.MXFP8_E4M3
        elif mode in [CompressWeightsMode.FP4, CompressWeightsMode.FP8_E4M3]:
            backup_mode = BackupMode.FP8_E4M3
        else:
            backup_mode = BackupMode.INT8_ASYM

    return {
        "mode": mode,
        "ratio": ratio or 1,
        "group_size": group_size,
        "all_layers": all_layers or False,
        "awq": awq or False,
        "scale_estimation": scale_estimation or False,
        "gptq": gptq or False,
        "lora_correction": lora_correction or False,
        "ignored_scope": ignored_scope or Scope(),
        "sensitivity_metric": (
            (
                SensitivityMetric.WEIGHT_QUANTIZATION_ERROR
                if dataset is None
                else SensitivityMetric.MAX_ACTIVATION_VARIANCE
            )
            if sensitivity_metric is None
            else sensitivity_metric
        ),
        "backup_mode": backup_mode,
        "advanced_parameters": advanced_parameters or AdvancedCompressionParameters(),
        "scoped_configs": scoped_configs,
    }


def validate_fixed_group_size(
    mode: CompressWeightsMode, group_size: int | None, advanced_parameters: AdvancedCompressionParameters | None = None
) -> None:
    """
    Validates the group size requested for a mode which accepts only specific group sizes.

    :param mode: Compression mode to validate.
    :param group_size: Group size requested for the given mode. None means that the default value is used.
    :param advanced_parameters: Advanced compression parameters that may affect the validation.
    """
    fixed_group_size = FIXED_GROUP_SIZE_MODES.get(mode)
    if fixed_group_size is not None and group_size not in [None, fixed_group_size]:
        msg = f"{mode.value} type only supports group size of {fixed_group_size}, group size of {group_size} is given"
        raise nncf.ValidationError(msg)
    if (
        fixed_group_size is not None
        and advanced_parameters
        and advanced_parameters.group_size_fallback_mode is GroupSizeFallbackMode.ADJUST
    ):
        msg = (
            f"{mode.value} type only supports group size of {fixed_group_size}, so it does not support the group size"
            f" fallback mode {advanced_parameters.group_size_fallback_mode.value}."
            " Please use other group size fallback mode."
        )
        raise nncf.ValidationError(msg)


def validate_scoped_configs(
    scoped_configs: list[ScopedConfig] | None,
    advanced_parameters: AdvancedCompressionParameters | None = None,
) -> None:
    """
    Validates the user-defined scoped configs.

    :param scoped_configs: List of scoped configs to validate.
    :param advanced_parameters: Advanced compression parameters that may affect the validation.
    """
    if not scoped_configs:
        return

    if not isinstance(scoped_configs, (list, tuple)):
        msg = (
            "The scoped_configs option expects a list of nncf.ScopedConfig instances, "
            f"but {type(scoped_configs).__name__} is given."
        )
        raise nncf.ValidationError(msg)

    for scoped_config in scoped_configs:
        if not isinstance(scoped_config, ScopedConfig):
            msg = (
                "The scoped_configs option expects a list of nncf.ScopedConfig instances, "
                f"but an element of type {type(scoped_config).__name__} is given."
            )
            raise nncf.ValidationError(msg)

        # Validates the given group size
        config = scoped_config.compression_config
        if config.is_codebook:
            msg = (
                "Codebook compression modes are not supported by the scoped configs, but the "
                f"{config.mode.value} mode is given."
            )
            raise nncf.ParameterNotSupportedError(msg)

        validate_fixed_group_size(config.mode, config.group_size, advanced_parameters)


def check_user_compression_configuration(
    mode: CompressWeightsMode,
    subset_size: int,
    dataset: Dataset | None,
    ratio: float | None,
    group_size: int | None,
    all_layers: bool | None,
    awq: bool | None,
    scale_estimation: bool | None,
    gptq: bool | None,
    lora_correction: bool | None,
    ignored_scope: Scope | IgnoredScope | None,
    sensitivity_metric: SensitivityMetric | None,
    backup_mode: BackupMode | None,
    compression_format: CompressionFormat | None,
    advanced_parameters: AdvancedCompressionParameters | None,
    scoped_configs: list[ScopedConfig] | None,
) -> None:
    """
    Validates the user's weight compression configuration for correctness.
    """
    validate_scoped_configs(scoped_configs, advanced_parameters)
    if mode in INT8_MODES:
        if ratio and ratio != 1:
            msg = (
                "INT8 modes require quantization of all layers in 8 bit. "
                "Default value of `ratio` (1) cannot be overridden."
            )
            raise nncf.ParameterNotSupportedError(msg)

        if advanced_parameters and advanced_parameters.statistics_path:
            msg = "INT8 modes do not support the `statistics_path` option in `AdvancedCompressionParameters`."
            raise nncf.ParameterNotSupportedError(msg)

        unsupported_options = {
            "all_layers": all_layers,
            "sensitivity_metric": sensitivity_metric,
            "dataset": dataset,
            "awq": awq,
            "scale_estimation": scale_estimation,
            "gptq": gptq,
            "lora_correction": lora_correction,
            "backup_mode": backup_mode,
        }
        unsupported_for_int8 = [name for name, value in unsupported_options.items() if value is not None]
        if unsupported_for_int8:
            msg = f"INT8 modes do not support {', '.join(unsupported_for_int8)} option(s). Set them to None."
            raise nncf.ParameterNotSupportedError(msg)

    if ratio is not None and not (0 <= ratio <= 1):
        msg = f"The ratio should be between 0 and 1, but ratio={ratio} is specified."
        raise nncf.ValidationError(msg)

    values_to_check = [subset_size]
    ranks = []
    if advanced_parameters:
        values_to_check.extend(
            [
                advanced_parameters.awq_params.subset_size,
                advanced_parameters.scale_estimation_params.subset_size,
                advanced_parameters.gptq_params.subset_size,
                advanced_parameters.lora_correction_params.subset_size,
            ]
        )
        ranks = [advanced_parameters.lora_adapter_rank, advanced_parameters.lora_correction_params.adapter_rank]

        codebook = advanced_parameters.codebook
        if codebook is not None:
            # OpenVINO Tensor is not support functions to validate codebook
            np_codebook = Tensor(codebook).as_numpy_tensor()
            msg = None
            if np_codebook.ndim != 1:
                msg = "The codebook must be a 1D array, but a multi-dimensional array is given."
            elif np_codebook.size < 2:
                msg = (
                    "The codebook must contain at least two unique elements,"
                    "but a single-element or empty array is given."
                )
            elif fns.any(np_codebook[:-1] >= np_codebook[1:]):
                msg = "The codebook must be a sorted 1D array with unique elements, but an unsorted array is given."
            if msg:
                raise nncf.ValidationError(msg)

        if (
            advanced_parameters.adaptive_codebook_params is not None
            and codebook is not None
            and mode == CompressWeightsMode.ADAPTIVE_CODEBOOK
        ):
            cb_params = advanced_parameters.adaptive_codebook_params
            if cb_params.num_elements is not None and cb_params.num_elements != np_codebook.size:
                msg = (
                    "The 'num_elements' parameter in Adaptive Codebook parameters "
                    "must match the size of the provided codebook. "
                    f"Expected {np_codebook.size}, but got {cb_params.num_elements}."
                )
                raise nncf.ValidationError(msg)

            if cb_params.across_blocks and (group_size and group_size != -1):
                msg = (
                    "When 'across_blocks' is set to True in Adaptive Codebook parameters, "
                    "the 'group_size' must be -1 (no grouping) or None."
                )
                raise nncf.ValidationError(msg)

    for size in values_to_check:
        if size <= 0:
            msg = f"The subset_size value should be positive, but subset_size={size} is given."
            raise nncf.ValidationError(msg)

    for rank in ranks:
        if rank <= 0:
            msg = f"The lora adapter rank should be positive, but rank={rank} is given."
            raise nncf.ValidationError(msg)

    if (
        ratio
        and dataset is None
        and sensitivity_metric is not None
        and sensitivity_metric != SensitivityMetric.WEIGHT_QUANTIZATION_ERROR
    ):
        msg = f"Mixed precision selection with sensitivity metric={sensitivity_metric.value} \
            requires a dataset, but it's not provided."
        raise nncf.ValidationError(msg)

    if lora_correction and compression_format in [
        CompressionFormat.FQ,
        CompressionFormat.FQ_LORA,
        CompressionFormat.FQ_LORA_NLS,
    ]:
        msg = "LoRA Correction algorithm is not compatible with FQ, FQ_LORA and FQ_LORA_NLS compression formats."
        raise nncf.ValidationError(msg)

    selected_modes = [mode] + [config.compression_config.mode for config in scoped_configs or []]
    for selected_mode in selected_modes:
        if selected_mode in [CompressWeightsMode.INT2_SYM, CompressWeightsMode.INT3_SYM] and compression_format in [
            CompressionFormat.FQ,
            CompressionFormat.FQ_LORA_NLS,
        ]:
            msg = f"{selected_mode.value} mode is not compatible with {compression_format.value} compression format."
            raise nncf.ValidationError(msg)

    if mode == CompressWeightsMode.CODEBOOK and (advanced_parameters is None or advanced_parameters.codebook is None):
        msg = "Codebook compression mode requires codebook parameters to be specified in advanced_parameters."
        raise nncf.ValidationError(msg)

    if advanced_parameters and not isinstance(advanced_parameters.group_size_fallback_mode, GroupSizeFallbackMode):
        msg = (
            f"Unsupported group size fallback mode: {advanced_parameters.group_size_fallback_mode.value}. "
            f"Supported modes are: {[e.value for e in GroupSizeFallbackMode]}."
        )
        raise nncf.ValidationError(msg)
    validate_fixed_group_size(mode, group_size, advanced_parameters)


class WeightCompression(Algorithm):
    """
    Post-training Weight Compression algorithm implementation.

    Compresses weights of Linear and Embedding layers to 8-bit integer or
    to 4-bit integer/float depending on mode, ratio and group size.
    """

    def __init__(
        self,
        mode: CompressWeightsMode,
        ratio: float,
        group_size: int,
        ignored_scope: Scope | IgnoredScope,
        all_layers: bool,
        sensitivity_metric: SensitivityMetric,
        awq: bool,
        subset_size: int,
        scale_estimation: bool,
        gptq: bool,
        lora_correction: bool,
        backup_mode: BackupMode,
        compression_format: CompressionFormat = CompressionFormat.DQ,
        advanced_parameters: AdvancedCompressionParameters | None = None,
        scoped_configs: list[ScopedConfig] | None = None,
    ):
        """
        :param mode: Defines a mode for weight compression.
            INT8_SYM stands for 8-bit integer symmetric quantization of all weights.
                Weights are quantized symmetrically without zero point.
            INT8_ASYM is the same as INT8_SYM mode, but weights are quantized to a primary precision asymmetrically
                with a typical non-fixed zero point.
            INT4_SYM stands for a mixed-precision weights quantization with 4-bit integer as a primary precision.
                Weights are quantized to a primary precision symmetrically without zero point.
                All embeddings and the last layer are always compressed to a backup_mode, which is INT8_ASYM,
                by default. All others are quantized whether to 4-bit integer or to a backup_mode depending on
                criteria and the given ratio.
            INT4_ASYM is the same as INT4_SYM mode, but weights are quantized to a primary precision asymmetrically
                with a typical non-fixed zero point.
            NF4 is the same as INT4_SYM mode, but primary precision is NF4 data type without zero point.
            MXFP4 is MX-compliant FP4 with E2M1 values sharing group-level E8M0 scale. The size of group is 32.
            MXFP8_E4M3 is MX-compliant FP8 with E4M3 values sharing group-level E8M0 scale. The size of group is 32.
            FP8_E4M3 is FP8 with E4M3 values sharing group-level FP16 scale.
            FP4 is FP4 with E2M1 values sharing group-level FP16 scale.
            NVFP4 is FP4 format with E2M1 values sharing group-level E4M3 scale and FP32 per weight scale.
                The size of group is 16.
        :param ratio: the ratio between primary and backup precisions (e.g. 0.9 means 90% of layers quantized to NF4
            and the rest to backup_mode).
        :param group_size: number of weights (e.g. 128) in the channel dimension
            that share quantization parameters (scale). The value -1 means no grouping.
        :param ignored_scope: An ignored scope that defined the list of model control
            flow graph nodes to be ignored during quantization.
        :param all_layers: Indicates whether embeddings and last MatMul layers should be compressed to a primary
            precision. By default, the backup precision is assigned for the embeddings and last MatMul layers.
        :param sensitivity_metric: The sensitivity metric for assigning quantization precision to layers. In order to
            preserve the accuracy of the model, the more sensitive layers receives a higher precision.
        :param awq: determines whether to use or not modified AWQ algorithm.
        :param subset_size: Number of data samples to calculate activation statistics used for assigning different
            quantization precision.
        :param scale_estimation: determines whether to use or not scale estimation for 4 bit layers.
        :param gptq: determines whether to use or not GPTQ algorithm.
        :param lora_correction: determines whether to use or not LoRA Correction algorithm.
        :param backup_mode: Defines a backup mode for mixed-precision weight compression.
            NONE stands for original floating-point precision of the model weights.
                In this mode, weights are retained in their original precision without any quantization.
            INT8_SYM stands for 8-bit integer symmetric quantization without zero point.
            INT8_ASYM stands for 8-bit integer asymmetric quantization with a typical non-fixed zero point.
            MXFP8_E4M3 stands for MX-compliant FP8 format with E4M3 values sharing group-level E8M0 scale.
            FP8_E4M3 stands for FP8 format with E4M3 values sharing group-level fp16 scale.
        :param compression_format: Describes the format in which the model is saved after weight compression.
        :param advanced_parameters: advanced parameters for algorithms in compression pipeline.
        :param scoped_configs: A list of user-defined weight compression configurations bound to portions of
            the model. The configuration of a scoped config takes precedence over the one assigned by the
            algorithm for all the matched nodes. If several scoped configs match the same node, the last one in the
            list takes precedence.
        """
        super().__init__()
        self._mode = mode
        self._group_size = group_size
        self._ratio = ratio
        self._ignored_scope = ignored_scope
        self._backend_entity = None
        self._backend = None
        self._algorithm_key = f"CW_{hash(self)}"
        self._statistics = {}
        self._all_layers = all_layers
        self._sensitivity_metric = sensitivity_metric
        self._awq = awq
        self._subset_size = subset_size
        self._scale_estimation = scale_estimation
        self._gptq = gptq
        self._lora_correction = lora_correction
        self._codebook_estimation = mode == CompressWeightsMode.ADAPTIVE_CODEBOOK
        self._backup_mode = backup_mode
        self._compression_format = compression_format
        self._advanced_parameters = (
            advanced_parameters if advanced_parameters is not None else AdvancedCompressionParameters()
        )
        self._scoped_configs = scoped_configs

        criterion_cls = MIXED_PRECISION_CRITERIA.get(self._sensitivity_metric)
        self._mixed_precision_algo = criterion_cls(self._ratio, self._subset_size)
        self._statistics_path = self._advanced_parameters.statistics_path

        self._group_size_fallback_mode = self._advanced_parameters.group_size_fallback_mode
        self._min_adjusted_group_size = self._advanced_parameters.min_adjusted_group_size

        if self._awq:
            awq_params = self._advanced_parameters.awq_params
            self.awq_algo = AWQ(
                awq_params.subset_size,
                awq_params.percent_to_apply,
                awq_params.alpha_min,
                awq_params.alpha_max,
                awq_params.steps,
                awq_params.prefer_data_aware_scaling,
            )
        if self._gptq:
            gptq_params = self._advanced_parameters.gptq_params
            self._gptq_algo = GPTQ(
                damp_percent=gptq_params.damp_percent,
                block_size=gptq_params.block_size,
                subset_size=gptq_params.subset_size,
                scale_estimation=self._scale_estimation,
            )
        if self._scale_estimation:
            scale_estimation_params = self._advanced_parameters.scale_estimation_params
            self._scale_estimation_algo = ScaleEstimation(
                scale_estimation_params.subset_size,
                scale_estimation_params.initial_steps,
                scale_estimation_params.scale_steps,
                scale_estimation_params.weight_penalty,
            )

        if self._codebook_estimation:
            codebook_estimation_params = self._advanced_parameters.adaptive_codebook_params
            self._codebook_estimation_algo = CodebookEstimation(
                codebook_estimation_params.value_type,
                codebook_estimation_params.across_blocks,
                codebook_estimation_params.num_elements,
            )

        self._data_aware_mixed_precision = (
            self._sensitivity_metric != SensitivityMetric.WEIGHT_QUANTIZATION_ERROR and self._ratio != 1.0
        )
        self._data_aware_compression = (
            (self._awq and self._advanced_parameters.awq_params.prefer_data_aware_scaling)
            or self._scale_estimation
            or self._lora_correction
            or self._gptq
            or self._codebook_estimation
        )

    @property
    def available_backends(self) -> list[BackendType]:
        return [BackendType.OPENVINO, BackendType.TORCH, BackendType.TORCH_FX, BackendType.ONNX]

    @property
    def mode(self) -> CompressWeightsMode:
        return self._mode

    @property
    def group_size(self) -> int:
        return self._group_size

    @property
    def all_layers(self) -> bool:
        return self._all_layers

    @property
    def backup_mode(self) -> CompressWeightsMode:
        return self._backup_mode

    def set_ignored_scope(self, ignored_scope: Scope | IgnoredScope) -> None:
        """
        Set target ignored scope for the Weight Compression algorithm.

        :param ignored_scope: The ignored scope to set to the Weight Compression algorithm.
        """
        self._ignored_scope = ignored_scope

    def set_backend_entity(self, model: TModel) -> None:
        """
        Creates a helper class with a backed-specific logic of the algorithm.

        :param model: Backend-specific input model.
        """
        model_backend = get_backend(model)
        if model_backend == BackendType.OPENVINO:
            from nncf.quantization.algorithms.weight_compression.openvino_backend import OVWeightCompressionAlgoBackend

            self._backend_entity = OVWeightCompressionAlgoBackend(model)
        elif model_backend == BackendType.TORCH:
            from nncf.quantization.algorithms.weight_compression.torch_backend import PTWeightCompressionAlgoBackend

            self._backend_entity = PTWeightCompressionAlgoBackend()
        elif model_backend == BackendType.TORCH_FX:
            from nncf.quantization.algorithms.weight_compression.torch_fx_backend import FXWeightCompressionAlgoBackend

            self._backend_entity = FXWeightCompressionAlgoBackend()
        elif model_backend == BackendType.ONNX:
            from nncf.quantization.algorithms.weight_compression.onnx_backend import ONNXWeightCompressionAlgoBackend

            self._backend_entity = ONNXWeightCompressionAlgoBackend(model)
        else:
            msg = f"Cannot return backend-specific entity because {model_backend.value} is not supported!"
            raise nncf.UnsupportedBackendError(msg)
        self._backend = model_backend

    def get_ignored_node_names(self, nncf_graph: NNCFGraph) -> set[str]:
        """
        Gets a set of ignored node names for weight compression.

        The ignored nodes are determined based on the provided ignored scope
        and a set of backend-specific ignored patterns.

        :param nncf_graph: The NNCF graph to analyze.
        :return: A set of node names to be ignored during weight compression.
        """
        ignored_names = get_node_names_from_scope(self._ignored_scope, nncf_graph, strict=self._ignored_scope.validate)

        autogenerated_ignored_names = get_node_names_matching_graph_pattern(
            nncf_graph, self._backend_entity.get_ignored_patterns()
        )
        return ignored_names.union(autogenerated_ignored_names)

    def get_nodes_to_compress(self, nncf_graph: NNCFGraph) -> list[NNCFNode]:
        """
        Collects nodes in the model's graph corresponding to the layers for weight compression.

        :param nncf_graph: NNCFGraph instance.
        :return: List with the data for each layer.
        """
        weighted_metatypes = (
            self._backend_entity.matmul_metatypes
            + self._backend_entity.embedding_metatypes
            + self._backend_entity.convolution_metatypes
        )

        ordered_nodes_to_compress = []
        for node in nncf_graph.topological_sort():
            is_node_with_weights = self._backend_entity.is_node_with_weights(node, nncf_graph)
            if node.metatype in weighted_metatypes and is_node_with_weights:
                ordered_nodes_to_compress.append(node)
        return ordered_nodes_to_compress

    def _get_ratio_defining_params(
        self, all_weight_params: list[WeightCompressionParameters], is_last_layer_skipped: bool
    ) -> list[WeightCompressionParameters]:
        """
        Returns the information about weights that are used for ratio calculation between primary
        and backup precisions.

        :param all_weight_params: List of all weight parameters.
        :param is_last_layer_skipped: Indicates whether the last layer was already excluded from compression.
        :return: Information about each weight node that is considered for mixed precision.
        """
        if self._mode in [CompressWeightsMode.INT8_SYM, CompressWeightsMode.INT8_ASYM]:
            return all_weight_params

        ratio_defining_params = list(
            filter(
                lambda wp: wp.node_with_weight.metatype in self._backend_entity.matmul_metatypes,
                all_weight_params,
            )
        )

        # The last MatMul layer is quantized to 4-bits if all_layers=True
        if not self._all_layers and not is_last_layer_skipped:
            ratio_defining_params = ratio_defining_params[:-1]

        # Embedding layers are quantized to 4-bits only if all_layers=True.
        if self._all_layers:
            embedding_params = list(
                filter(
                    lambda wp: (
                        wp.node_with_weight.metatype in self._backend_entity.embedding_metatypes
                        and len(wp.reduction_axes) == 1
                    ),
                    all_weight_params,
                )
            )
            ratio_defining_params.extend(embedding_params)

        return ratio_defining_params

    def _get_backup_config(self, weight_dtype: TensorDataType) -> WeightCompressionConfig | None:
        """
        Returns the backup weight compression configuration based on the algorithm's backup mode.

        :param weight_dtype: Data type of the weight tensor.
        :return: A WeightCompressionConfig object for the backup precision, or None if backup is
        disabled or unsupported.
        """
        if self._backup_mode == BackupMode.NONE:
            return None

        if self._backup_mode == BackupMode.FP8_E4M3:
            mode = CompressWeightsMode.FP8_E4M3
            group_size = self._group_size
        elif self._backup_mode == BackupMode.MXFP8_E4M3:
            mode = CompressWeightsMode.MXFP8_E4M3
            group_size = 32
        elif self._backup_mode == BackupMode.INT8_SYM:
            mode = CompressWeightsMode.INT8_SYM
            group_size = -1
        else:
            mode = CompressWeightsMode.INT8_ASYM
            group_size = -1

        if not self.is_weight_compression_supported(weight_dtype, mode):
            return None
        return WeightCompressionConfig(mode=mode, group_size=group_size)

    def _get_primary_config(self, group_size: int) -> WeightCompressionConfig:
        codebook_values = None

        if self._mode == CompressWeightsMode.CB4:
            codebook_values = Tensor(CB4_QUANTILES)
        elif self._mode == CompressWeightsMode.CODEBOOK:
            codebook_values = Tensor(self._advanced_parameters.codebook)
        elif self._mode == CompressWeightsMode.ADAPTIVE_CODEBOOK:
            codebook_values = Tensor(
                self._advanced_parameters.codebook if self._advanced_parameters.codebook is not None else CB4_QUANTILES
            )

        return WeightCompressionConfig(
            mode=self._mode,
            group_size=group_size,
            codebook_values=codebook_values,
        )

    def apply_mixed_precision(
        self,
        ratio_defining_params: list[WeightCompressionParameters],
        model: TModel,
        graph: NNCFGraph,
        statistics_points: StatisticPointsContainer,
    ) -> None:
        """
        Applies mixed precision compression by selecting weights for primary precision based on the
        configured ratio, and assigning backup precision to the remaining weights.

        :param ratio_defining_params: Information about weights that are used for calculating ratio between primary and
            backup precisions.
        :param model: The model.
        :param graph: The model graph associated with the model.
        :param statistics_points: Statistics points.
        """
        if self._ratio < 1 and len(ratio_defining_params) > 0:
            primary_precision_weight_params = self._mixed_precision_algo.apply(
                model, graph, statistics_points, weight_params=ratio_defining_params
            )
            # At this point ratio_defining_params are all in primary precision. Below we update parameters
            # which need to be set to the backup precision.
            primary_precision_node_names = set(
                param.node_with_weight.node_name for param in primary_precision_weight_params
            )
            for weight_param in ratio_defining_params:
                if weight_param.node_with_weight.node_name not in primary_precision_node_names:
                    weight_param.compression_config = self._get_backup_config(weight_param.weight_dtype)

    def validate_group_size(
        self,
        weight_params: list[WeightCompressionParameters],
    ) -> None:
        """
        Validates that the configured group size is divisible by the reduction channel size for all weights.

        :param weight_params: Information about weights to validate. Typically, the weights that are used for
            calculating ratio between primary and backup precisions.
        """
        # Check if group size is valid for each weight in weight_params
        failed_nodes = []
        for w_params in weight_params:
            if w_params.compression_config is None or w_params.compression_config.group_size == -1:
                continue
            group_size = w_params.compression_config.group_size
            reduction_channel_size, _ = get_reduction_channel_size(w_params.weight_shape, w_params.reduction_axes)
            if reduction_channel_size % group_size != 0:
                failed_nodes.append((w_params.node_with_weight.node_name, reduction_channel_size, group_size))
        if len(failed_nodes) > 0:
            names = "\n\t".join(
                f'"{name}" (channel size: {channel_size}, group size: {group_size})'
                for name, channel_size, group_size in failed_nodes
            )
            msg = (
                "Failed to apply group-wise quantization with the requested group size value.\n"
                "Ensure that the group size is divisible by the channel size, "
                "or consider setting `group_size_fallback_mode` to IGNORE or ADJUST. Failed nodes:\n\t" + names
            )
            raise nncf.InvalidGroupSizeError(msg)

    @staticmethod
    def _get_requested_group_sizes(
        weight_params: list[WeightCompressionParameters], group_size: int | None = None
    ) -> dict[str, int]:
        """
        Returns the group size that is requested for each of the given weight parameters.

        :param weight_params: List of weight parameters.
        :param group_size: Group size requested for all the given weight parameters. If None, the group size is
            taken from the compression config of each weight parameter.
        :return: A dictionary mapping weight names to the requested group size values.
        """
        if group_size is not None:
            return {w_params.weight_name: group_size for w_params in weight_params}
        return {w_params.weight_name: w_params.compression_config.group_size for w_params in weight_params}

    def _handle_ignore_group_size_fallback(
        self,
        all_weight_params: list[WeightCompressionParameters],
        target_weight_params: list[WeightCompressionParameters],
        skipped_weight_params: list[WeightCompressionParameters],
        group_sizes: dict[str, int],
    ) -> tuple[list[WeightCompressionParameters], list[WeightCompressionParameters], list[WeightCompressionParameters]]:
        """
        Removes nodes that cannot be quantized with the requested group size from the lists of weight parameters.

        :param all_weight_params: List of all weight parameters that can be compressed.
        :param target_weight_params: List of weight parameters to check.
        :param skipped_weight_params: List of weight parameters that are not compressed.
        :param group_sizes: A dictionary mapping weight names to the requested group size values.
        :return: The updated tuple of all, target and skipped weight compression parameters.
        """
        nodes_to_exclude = {}
        for w_params in target_weight_params:
            group_size = group_sizes[w_params.weight_name]
            if group_size == -1:
                continue
            reduction_channel_size, _ = get_reduction_channel_size(w_params.weight_shape, w_params.reduction_axes)
            if reduction_channel_size % group_size != 0:
                nodes_to_exclude[w_params.node_with_weight.node_name] = w_params.weight_shape
                skipped_weight_params.append(dataclasses.replace(w_params, compression_config=None))

        if nodes_to_exclude:
            target_weight_params = [
                w_params
                for w_params in target_weight_params
                if w_params.node_with_weight.node_name not in nodes_to_exclude
            ]
            all_weight_params = [
                w_params
                for w_params in all_weight_params
                if w_params.node_with_weight.node_name not in nodes_to_exclude
            ]

            nncf_logger.warning(
                "Group-wise quantization with the requested group size can't be applied to some nodes. "
                "They will be ignored and kept with original precision.\n"
                "Consider changing group size value or setting group size fallback parameter to ADJUST, which enables "
                "automatic adjustment to smaller group size values."
            )

        return all_weight_params, target_weight_params, skipped_weight_params

    def _handle_adjust_group_size_fallback(
        self, weight_params: list[WeightCompressionParameters], group_sizes: dict[str, int]
    ) -> tuple[list[WeightCompressionParameters], dict[str, int]]:
        """
        Calculates adjusted group size for weight parameters that cannot be quantized with the requested group size.

        :param weight_params: List of weight parameters to process.
        :param group_sizes: A dictionary mapping weight names to the requested group size values.
        :return: A tuple containing two elements:
            - A list of weight parameters that can be quantized with the requested or adjusted group size.
            - A dictionary mapping weight names to their group size values.
        """
        group_size_values = {}
        valid_weight_params = []
        invalid_weight_params = []
        adjusted_weight_params = []
        for w_params in weight_params:
            group_size = group_sizes[w_params.weight_name]
            # get_reduction_channel_size() raises for weights with several reduction axes (e.g. of convolutions),
            # while per-channel quantization does not need the channel size
            if group_size == -1:
                valid_weight_params.append(w_params)
                group_size_values[w_params.weight_name] = group_size
                continue
            reduction_channel_size, _ = get_reduction_channel_size(w_params.weight_shape, w_params.reduction_axes)
            if reduction_channel_size % group_size == 0:
                valid_weight_params.append(w_params)
                group_size_values[w_params.weight_name] = group_size
                continue

            # The maximal power of two that divides reduction_channel_size
            adjusted_group_size = reduction_channel_size & (~reduction_channel_size + 1)
            if adjusted_group_size >= self._min_adjusted_group_size:
                valid_weight_params.append(w_params)
                group_size_values[w_params.weight_name] = adjusted_group_size
                adjusted_weight_params.append((w_params, adjusted_group_size))
                continue

            invalid_weight_params.append(w_params)

        if adjusted_weight_params:
            # Adjusted group size value for some nodes
            nncf_logger.info(
                "Some nodes can't be quantized with the requested group size. Adjusted group size values will be used."
            )

        if invalid_weight_params:
            # Valid adjusted group size wasn't found
            nncf_logger.info(
                "A valid adjusted group size value can't be found for some nodes. They will be quantized using the "
                f"{self._backup_mode.value} backup mode."
            )

        return valid_weight_params, group_size_values

    def _handle_lora_rank_compatible_params_fallback(
        self, weight_params: list[WeightCompressionParameters]
    ) -> list[WeightCompressionParameters]:
        """
        Filters weight parameters to include only those compatible with LoRA rank.

        :param weight_params: List of weight compression parameters.
        :return: List of weight compression parameters compatible with LoRA rank.
        """
        if self._backend is not BackendType.TORCH or self._compression_format not in [
            CompressionFormat.FQ_LORA,
            CompressionFormat.FQ_LORA_NLS,
        ]:
            return weight_params
        lora_rank = self._advanced_parameters.lora_adapter_rank

        compatible_params = []
        for w_params in weight_params:
            shape = w_params.weight_shape
            if any(dim < lora_rank for dim in shape[-2:]):
                nncf_logger.info(
                    f"Node {w_params.weight_name} with shape {shape} can't be quantized with the requested LoRA rank:"
                    f" {lora_rank}. It will be skipped."
                )
                continue
            compatible_params.append(w_params)
        return compatible_params

    @staticmethod
    def _proportion_str(num_weights_list: list[int], total_num_weights: int, total_num_params: int) -> str:
        """
        Generates a string with proportion between target parameters and all model parameters by number of weights.

        :param num_weights_list: List of number of weights of target model parameters.
        :param total_num_weights: The total number of weights.
        :param total_num_params: The total number of model parameters.
        :return: The string with proportion between target parameters and all model parameters by number of weights.
        """
        percentage = sum(num_weights_list) / max(total_num_weights, 1) * 100
        return f"{percentage:.0f}% ({len(num_weights_list)} / {total_num_params})"

    def get_bitwidth_distribution_str(
        self,
        all_params: list[WeightCompressionParameters],
        ratio_defining_params: list[WeightCompressionParameters],
        skipped_weight_params: list[WeightCompressionParameters],
    ) -> str:
        """
        Generates a table that shows the ratio of weights quantized to different number of bits.
        Additionally, splits modes into sub-rows by `group_size` (e.g., "int4_asym group size 64").

        :param all_params: Information about each weight node.
        :param ratio_defining_params: Information about weights that are used for calculating ratio between primary and
            backup precisions.
        :param skipped_weight_params: Information about weight nodes that were skipped.
        :return: A string containing the table.
        """
        dtype_vs_num_weights_map = {}
        ratio_defining_weight_names = set(wp.weight_name for wp in ratio_defining_params)
        for data in all_params:
            if data.compression_config is None:
                label, n_bits = "float", 32
            else:
                n_bits = data.compression_config.num_bits
                gs = data.compression_config.group_size
                gs_label = f"group size {gs}" if gs != -1 else "per-channel"
                label = f"{data.compression_config.mode}, {gs_label}"
            dtype_key = (label, n_bits)

            n_total, n_ratio_defining = dtype_vs_num_weights_map.get(dtype_key, ([], []))
            if data.weight_name in ratio_defining_weight_names:
                n_ratio_defining.append(data.num_weights)
            n_total.append(data.num_weights)
            dtype_vs_num_weights_map[dtype_key] = (n_total, n_ratio_defining)

        n_skipped_float = [ws.num_weights for ws in skipped_weight_params if ws.weight_dtype.is_float()]
        if n_skipped_float:
            n_total, n_ratio_defining = dtype_vs_num_weights_map.get(("float", 32), ([], []))
            dtype_vs_num_weights_map[("float", 32)] = (n_total + n_skipped_float, n_ratio_defining)

        num_total_skipped_weights = sum(ws.num_weights for ws in skipped_weight_params)
        num_ratio_defining_weights = sum(ws.num_weights for ws in ratio_defining_params)
        num_ratio_defining_params = len(ratio_defining_params)
        num_total_weights = sum(ws.num_weights for ws in all_params) + num_total_skipped_weights
        num_params = len(all_params) + len(n_skipped_float)

        def _sort_dtype(dtype_label: str, dtype_bits: int):
            if ", group size " in dtype_label:
                base, gs_str = dtype_label.rsplit(", group size ", 1)
                return -dtype_bits, base, int(gs_str)
            return -dtype_bits, dtype_label, -1

        dtype_vs_num_weights_map = OrderedDict(
            sorted(dtype_vs_num_weights_map.items(), key=lambda kv: _sort_dtype(*kv[0]))
        )
        header = ["Weight compression mode", "% all parameters (layers)", "% ratio-defining parameters (layers)"]
        rows = []
        for (label, _), (n_total, n_ratio_defining) in dtype_vs_num_weights_map.items():
            rows.append(
                [
                    label,
                    self._proportion_str(n_total, num_total_weights, num_params),
                    self._proportion_str(n_ratio_defining, num_ratio_defining_weights, num_ratio_defining_params),
                ]
            )

        table = create_table(header, rows)
        pretty_string = f"Statistics of the bitwidth distribution:\n{table}"
        return pretty_string

    def _get_ignored_scope_weight_statistics(self, model: TModel, graph: NNCFGraph) -> list[int]:
        """
        Collect the weight statistics for nodes in the ignored scope.

        :param model: Model for statistics collection.
        :param graph: Model graph.
        :return: A list of weight sizes for the ignored nodes.
        """
        ignored_names = get_node_names_from_scope(self._ignored_scope, graph, strict=False)
        weighted_metatypes = (
            self._backend_entity.matmul_metatypes
            + self._backend_entity.embedding_metatypes
            + self._backend_entity.convolution_metatypes
        )
        ignored_scope_weight_statistics = []
        for node_name in ignored_names:
            node = graph.get_node_by_name(node_name)
            is_node_with_weights = self._backend_entity.is_node_with_weights(node, graph)
            if not is_node_with_weights or node.metatype not in weighted_metatypes:
                continue
            for _, weight_port_id in self._backend_entity.get_weight_names_and_port_ids(node, graph):
                weight_dtype = self._backend_entity.get_weight_dtype(node, weight_port_id, model, graph)
                if weight_dtype not in SUPPORTED_DATA_TYPES:
                    continue
                weight_shape = self._backend_entity.get_weight_shape(node, weight_port_id, graph)
                weight_size = reduce(operator.mul, weight_shape, 1)
                ignored_scope_weight_statistics.append(weight_size)
        return ignored_scope_weight_statistics

    def is_weight_compression_supported(
        self, weight_dtype: TensorDataType, compression_mode: CompressWeightsMode
    ) -> bool:
        """
        Determines if a given weight data type and compression mode combination is supported for weight compression.

        :param weight_dtype: The data type of the weights to be compressed.
        :param compression_mode: The compression mode to be applied.
        :return: True if the combination of weight_dtype and compression_mode is supported for compression,
            False otherwise. Specifically, returns False if the data type is one of the supported
            float8 types and the mode is an INT8 mode (i.e., same-bit compression is not supported).
        """
        is_supported_dtype = weight_dtype in SUPPORTED_DATA_TYPES

        no_bit_reduction = False
        if compression_mode in INT8_MODES:
            no_bit_reduction = weight_dtype in [TensorDataType.f8e4m3, TensorDataType.f8e5m2]
        elif compression_mode == CompressWeightsMode.CODEBOOK:
            codebook_bits = Tensor(self._advanced_parameters.codebook).size.bit_length() - 1
            no_bit_reduction = codebook_bits >= weight_dtype.itemsize()

        return is_supported_dtype and not no_bit_reduction

    def collect_statistics_and_statistic_points(
        self,
        model: TModel,
        graph: NNCFGraph,
        statistic_points: StatisticPointsContainer | None,
        dataset: Dataset,
        ratio_defining_params: list[WeightCompressionParameters],
        all_weight_params: list[WeightCompressionParameters],
    ) -> tuple[dict[str, WCTensorStatistic] | None, StatisticPointsContainer]:
        """
        Collects and computes statistics required for weight compression.

        :param model: Backend-specific model instance.
        :param graph: Corresponding NNCFGraph of the model.
        :param statistic_points: Container with pre-collected statistics, if available.
        :param dataset: Dataset used for collecting statistics when not provided.
        :param ratio_defining_params: List of parameters defining compression ratios.
        :param all_weight_params: List of all weight compression parameters.
        :return: A tuple containing collected statistics for weight compression and the updated statistic_points.
        """
        if not dataset or not (self._data_aware_mixed_precision or self._data_aware_compression):
            return None, statistic_points
        weight_params = all_weight_params
        if self._backup_mode == BackupMode.NONE:
            # Only the compressed weights need statistics. When backup mode is none, only ratio defining params are
            # considered. In the case of scoped configs, some weights may be considered backup nodes, but they
            # may also be matched by a scoped config. This ensures that such nodes are also considered for statistics
            # collection.
            ratio_defining_weight_names = set(wp.weight_name for wp in ratio_defining_params)
            weight_params = ratio_defining_params + [
                wp
                for wp in all_weight_params
                if wp.weight_name not in ratio_defining_weight_names and wp.compression_config is not None
            ]
        matmul_nodes_to_compress = [
            wp.node_with_weight
            for wp in weight_params
            if wp.node_with_weight.metatype in self._backend_entity.matmul_metatypes
        ]
        matmul_input_to_output_nodes_map = self.get_matmul_input_to_output_nodes_map(matmul_nodes_to_compress, graph)
        if statistic_points is None:
            statistic_points = self.get_statistic_points(model, graph, matmul_input_to_output_nodes_map)
            statistic_points = self._collect_statistics(dataset, graph, model, statistic_points)
        statistics = self._get_statistics_for_weights_compression(matmul_input_to_output_nodes_map, statistic_points)
        return statistics, statistic_points

    @staticmethod
    def _maybe_get_ov_version() -> tuple | None:
        """
        Parse OpenVINO version strings like:
            '2026.0.0-20595-5d95073296d'
        into a tuple:
            (2026, 0, 0, 20595)
        """
        try:
            import re

            import openvino as ov

            base, rest = ov.__version__.split("-", 1)
            major, minor, patch = map(int, base.split("."))

            m = re.match(r"(\d+)", rest)
            build = int(m.group(1))

            return major, minor, patch, build
        except Exception:
            return None

    def get_weight_compression_parameters(
        self,
        model: TModel,
        graph: NNCFGraph,
    ) -> tuple[
        list[WeightCompressionParameters],
        list[WeightCompressionParameters],
        list[WeightCompressionParameters],
    ]:
        """
        This function does the following:

        * Generates a list of weight compression parameters based on the algorithm configuration.
        * Determines the appropriate quantization parameters for each node eligible for weight compression.
        * Generates a subset of parameters that can be compressed in both primary and backup precisions,
        called ratio-defining parameters. All ratio-defining parameters are set to the primary precision.
        * Generates a subset of parameters that will not be compressed, based on the ignored scope or
        compression configuration restrictions.

        :param model: Backend-specific input model.
        :param graph: NNCFGraph instance.
        :return: A tuple consisting of:
            1. a list of all weight compression parameters that can be compressed,
            2. a list of ratio-defining parameters, which can be set to either primary or backup precisions,
            3. and a list of weight compression parameters that can not be compressed.
        """
        nodes_to_compress = self.get_nodes_to_compress(graph)

        all_weight_params: list[WeightCompressionParameters] = []
        skipped_weight_params: list[WeightCompressionParameters] = []

        weight_names = set()
        is_last_layer_skipped = False
        n = len(nodes_to_compress)
        ignored_names = self.get_ignored_node_names(graph)

        for i, node in enumerate(nodes_to_compress):
            is_target_node = should_consider_scope(node.node_name, ignored_names)
            for weight_name, weight_port_id in self._backend_entity.get_weight_names_and_port_ids(node, graph):
                is_last_layer = i == n - 1
                if weight_name in weight_names:
                    # If the last layer has shared weights then skip it
                    # to avoid processing the same weight more than once
                    is_last_layer_skipped = is_last_layer
                    continue

                weight_dtype = self._backend_entity.get_weight_dtype(node, weight_port_id, model, graph)
                weight_shape = self._backend_entity.get_weight_shape(node, weight_port_id, graph)
                reduction_axes = self._backend_entity.get_reduction_axes(node, weight_port_id, graph)

                wc_config = None
                if (
                    is_target_node
                    and weight_name not in ignored_names
                    and self.is_weight_compression_supported(weight_dtype, self._mode)
                ):
                    if (
                        self._group_size != -1
                        and self._all_layers
                        and node.metatype in self._backend_entity.embedding_metatypes
                        and isinstance(reduction_axes, tuple)
                        and len(reduction_axes) != 1
                        and self._backup_mode != BackupMode.MXFP8_E4M3
                    ):
                        # NNCF supports multiple reduction axes only for ops with group_size != -1.
                        # Convolution ops are always kept in backup mode.
                        # Embedding layers are quantized to 4-bits only if all_layers=True.
                        # MatMul ops can't have multiple reduction axes.
                        nncf_logger.warning(
                            f"Weight compression expects a single reduction axis, but {len(reduction_axes)} given. "
                            f"Weight shape: {weight_shape}, reduction axes: {reduction_axes}, "
                            f"node name: {node.node_name}. The node will be in {self._backup_mode} mode."
                        )

                    model_backend = get_backend(model)
                    if model_backend == BackendType.TORCH and (
                        self._data_aware_compression or self._data_aware_mixed_precision
                    ):
                        from nncf.torch.graph.operator_metatypes import PTGroupedMatMulMetatype

                        if node.metatype == PTGroupedMatMulMetatype:
                            msg = (
                                "Data-aware weight compression is not supported for GroupedMatMul in the Torch "
                                f"backend. Node with weight: {node.node_name}."
                            )
                            raise nncf.ParameterNotSupportedError(msg)

                    ov_version = self._maybe_get_ov_version()
                    if (
                        model_backend == BackendType.OPENVINO
                        and len(weight_shape) == 3
                        and ov_version
                        and ov_version < (2026, 0, 0, 20483)
                        and node.metatype in self._backend_entity.matmul_metatypes
                        and (
                            self._data_aware_compression
                            or self._awq
                            or self._sensitivity_metric == SensitivityMetric.HESSIAN_INPUT_ACTIVATION
                        )
                    ):
                        # MoE operations are usually matmuls, so the check for matmul metatype is done
                        # This is to avoid raising the error for non-MoE cases with 3D weights.
                        parsed_ov_version = f"{ov_version[0]}.{ov_version[1]}.{ov_version[2]}-{ov_version[3]}"
                        msg = f"""NNCF compression algorithms do not support 3D weights with current version of
                                OpenVINO {parsed_ov_version} due to a known issue in statistics collection
                                Ticket - 176465. Please update to the latest OpenVINO nightly version.
                                Node with weight: {node.node_name}."""
                        raise nncf.UnsupportedModelError(msg)

                    wc_config = self._get_backup_config(weight_dtype)
                    # Fix (Issue 7 - multi-axis weights like Convolutions crashing under group-wise backup modes
                    # such as default backup_mode=MXFP8_E4M3 with group_size=32):
                    # Group-wise quantization requires a single reduction axis; fixed-group-size modes cannot fall back
                    # to per-channel (-1), so keep multi-axis weights in original precision (None).
                    if wc_config is not None and wc_config.group_size != -1 and len(reduction_axes) != 1:
                        if wc_config.mode in FIXED_GROUP_SIZE_MODES:
                            nncf_logger.warning(
                                f"Weight compression with {wc_config.mode.value} requires a single reduction axis, "
                                f"but {len(reduction_axes)} given for node {node.node_name}. "
                                "The node will be kept in original precision."
                            )
                            wc_config = None
                        else:
                            wc_config = dataclasses.replace(wc_config, group_size=-1)
                    weight_params = WeightCompressionParameters(
                        weight_name, node, weight_port_id, weight_dtype, weight_shape, reduction_axes, wc_config
                    )
                    all_weight_params.append(weight_params)
                    weight_names.add(weight_name)
                else:
                    is_last_layer_skipped = is_last_layer
                    skipped_weight_params.append(
                        WeightCompressionParameters(
                            weight_name, node, weight_port_id, weight_dtype, weight_shape, reduction_axes, wc_config
                        )
                    )

        # Get subset of nodes to define compression ratio
        ratio_defining_params = self._get_ratio_defining_params(all_weight_params, is_last_layer_skipped)

        # Handle group size fallback modes
        group_size_values = self._get_requested_group_sizes(ratio_defining_params, self._group_size)
        if self._mode in INT8_MODES:
            # Group-wise quantization needs a single reduction axis: the weights with several reduction axes
            # (e.g. of convolutions) are quantized per-channel
            for weight_param in ratio_defining_params:
                if len(weight_param.reduction_axes) != 1:
                    group_size_values[weight_param.weight_name] = -1
        if self._group_size_fallback_mode == GroupSizeFallbackMode.IGNORE:
            # Fix (Issue 7 - GroupSizeFallbackMode.IGNORE missing group-wise backup layers such as MXFP8_E4M3):
            # Include non-ratio-defining backup layers whose backup config has group_size != -1 so layers like
            # lm_head/embeddings with non-divisible channel sizes are also ignored instead of failing validation.
            ignore_group_sizes = dict(group_size_values)
            for wp in all_weight_params:
                if wp.weight_name not in ignore_group_sizes and wp.compression_config is not None:
                    ignore_group_sizes[wp.weight_name] = wp.compression_config.group_size
            ignore_target_params = [wp for wp in all_weight_params if wp.weight_name in ignore_group_sizes]
            all_weight_params, _, skipped_weight_params = self._handle_ignore_group_size_fallback(
                all_weight_params, ignore_target_params, skipped_weight_params, ignore_group_sizes
            )
            remaining_weight_names = {wp.weight_name for wp in all_weight_params}
            ratio_defining_params = [wp for wp in ratio_defining_params if wp.weight_name in remaining_weight_names]
        if self._group_size_fallback_mode == GroupSizeFallbackMode.ADJUST:
            ratio_defining_params, group_size_values = self._handle_adjust_group_size_fallback(
                ratio_defining_params, group_size_values
            )

        ratio_defining_params = self._handle_lora_rank_compatible_params_fallback(ratio_defining_params)

        # Set each ratio defining parameter to primary config
        for weight_param in ratio_defining_params:
            weight_param.compression_config = self._get_primary_config(group_size_values[weight_param.weight_name])

        return all_weight_params, ratio_defining_params, skipped_weight_params

    def _get_node_name_to_weight_names_mapping(self, graph: NNCFGraph) -> dict[str, list[str]]:
        """
        Maps the name of each node that can be compressed to the names of its weights.

        :param graph: NNCFGraph instance.
        :return: A mapping from a node name to the names of the weights of that node.
        """
        return {
            node.node_name: [name for name, _ in self._backend_entity.get_weight_names_and_port_ids(node, graph)]
            for node in self.get_nodes_to_compress(graph)
        }

    @staticmethod
    def _get_weight_name_to_config_mapping(
        scoped_configs: list[ScopedConfig],
        graph: NNCFGraph,
        node_name_to_weight_names_mapping: dict[str, list[str]],
    ) -> tuple[dict[str, WeightCompressionConfig], set[str]]:
        """
        Matches the scoped configs against the weights of the nodes that can be compressed.

        :param scoped_configs: List of user-defined scoped configs.
        :param graph: NNCFGraph instance.
        :param node_name_to_weight_names_mapping: A mapping from a node name to the names of the weights of that node.
        :return: A tuple of the mapping from a weight name to the scoped configuration and the weight names
            matched by several scoped configs.
        """
        weight_name_to_config_mapping: dict[str, WeightCompressionConfig] = {}
        overlapped_weight_names = set()
        for scoped_config in scoped_configs:
            scoped_node_names = get_node_names_from_scope(scoped_config.scope, graph, strict=scoped_config.validate)
            scoped_weight_names = set()
            for node_name in scoped_node_names:
                weight_names = node_name_to_weight_names_mapping.get(node_name)
                if weight_names is not None:
                    scoped_weight_names.update(weight_names)
            # The weights matched by the current scoped config overlap with the ones matched before it
            overlapped_weight_names.update(
                name for name in scoped_weight_names if name in weight_name_to_config_mapping
            )
            config = scoped_config.compression_config
            for weight_name in scoped_weight_names:
                weight_name_to_config_mapping[weight_name] = config

        return weight_name_to_config_mapping, overlapped_weight_names

    def _get_scoped_configs_mapping(
        self, scoped_configs: list[ScopedConfig], graph: NNCFGraph
    ) -> dict[str, WeightCompressionConfig]:
        """
        Maps the weights matched by the scoped configs to the user-defined weight compression configuration.

        :param scoped_configs: List of user-defined scoped configs.
        :param graph: NNCFGraph instance.
        :return: A mapping from a weight name to the user-defined weight compression configuration.
        """
        node_name_to_weight_names_mapping = self._get_node_name_to_weight_names_mapping(graph)

        weight_name_to_config_mapping, overlapped_weight_names = self._get_weight_name_to_config_mapping(
            scoped_configs, graph, node_name_to_weight_names_mapping
        )

        if overlapped_weight_names:
            overlapped_configs = []
            for weight_name in sorted(overlapped_weight_names):
                config = weight_name_to_config_mapping[weight_name]
                node_names = sorted(
                    node_name
                    for node_name, weight_names in node_name_to_weight_names_mapping.items()
                    if weight_name in weight_names
                )
                overlapped_configs.append(f"{', '.join(node_names)} ({config.mode.value}, {config.group_size})")
            nncf_logger.warning(
                "Several scoped configs match the same nodes. The configuration of the last matched scoped "
                "config takes precedence and is used for the following nodes:\n\t" + "\n\t".join(overlapped_configs)
            )
        return weight_name_to_config_mapping

    def _drop_scoped_configs_that_can_not_be_assigned(
        self,
        weight_name_to_config_mapping: dict[str, WeightCompressionConfig],
        all_weight_params: list[WeightCompressionParameters],
        skipped_weight_params: list[WeightCompressionParameters],
    ) -> dict[str, WeightCompressionConfig]:
        """
        Validate and drop the scoped configurations that can not be assigned to a weight

        :param weight_name_to_config_mapping: A mapping from a weight name to the scoped compression configuration.
        :param all_weight_params: List of all weight compression parameters that can be compressed.
        :param skipped_weight_params: List of weight compression parameters that are not compressed.
        :return: The mapping with the configurations that can not be assigned dropped.
        """
        unsupported_weight_names = set()
        unsupported_node_names = set()
        for w_params in all_weight_params + skipped_weight_params:
            if w_params.weight_name not in weight_name_to_config_mapping:
                continue
            config = weight_name_to_config_mapping[w_params.weight_name]
            if not self.is_weight_compression_supported(w_params.weight_dtype, config.mode):
                unsupported_weight_names.add(w_params.weight_name)
                unsupported_node_names.add(w_params.node_with_weight.node_name)
        if unsupported_node_names:
            nncf_logger.warning(
                "The compression mode defined by the scoped configs is not supported for the data type of the "
                "following nodes. They are kept in primary precision:\n\t" + "\n\t".join(sorted(unsupported_node_names))
            )

        weight_name_to_config_mapping = {
            weight_name: config
            for weight_name, config in weight_name_to_config_mapping.items()
            if weight_name not in unsupported_weight_names
        }
        return weight_name_to_config_mapping

    @staticmethod
    def _assign_scoped_configs(
        weight_name_to_config_mapping: dict[str, WeightCompressionConfig],
        all_weight_params: list[WeightCompressionParameters],
        ratio_defining_params: list[WeightCompressionParameters],
    ) -> list[WeightCompressionParameters]:
        """
        Assigns the scoped configurations to the matched weight parameters.

        :param weight_name_to_config_mapping: A mapping from a weight name to the scoped compression configuration.
        :param all_weight_params: List of all weight compression parameters that can be compressed.
        :param ratio_defining_params: List of ratio-defining parameters.
        :return: The updated list of ratio-defining parameters.
        """
        scoped_weight_names = set()
        for w_params in all_weight_params:
            config = weight_name_to_config_mapping.get(w_params.weight_name)
            if config is not None:
                if config.mode in INT8_MODES and len(w_params.reduction_axes) != 1:
                    # Group-wise quantization needs a single reduction axis: the weights with several reduction axes
                    # (e.g. of convolutions) are quantized per-channel
                    config = dataclasses.replace(config, group_size=-1)
                # A deep copy is required for some methods/modes like codebook
                w_params.compression_config = copy.deepcopy(config)
                scoped_weight_names.add(w_params.weight_name)

        # The scoped parameters are excluded from the ratio-defining ones, so that the mixed precision
        # algorithm, the `all_layers` and the last layer rules can not override the scoped configuration
        return [w_params for w_params in ratio_defining_params if w_params.weight_name not in scoped_weight_names]

    @staticmethod
    def _move_scoped_ignored_nodes_from_skipped_to_compressed(
        weight_name_to_config_mapping: dict[str, WeightCompressionConfig],
        graph: NNCFGraph,
        all_weight_params: list[WeightCompressionParameters],
        skipped_weight_params: list[WeightCompressionParameters],
    ) -> tuple[list[WeightCompressionParameters], list[WeightCompressionParameters]]:
        """
        Moves the scoped weight parameters that are not compressed, e.g. the ignored ones, from the skipped
        parameters to the compressed ones, so that scoped config takes precedence over the ignored scope.

        :param weight_name_to_config_mapping: A mapping from a weight name to the scoped compression configuration.
        :param graph: NNCFGraph instance.
        :param all_weight_params: List of all weight compression parameters that can be compressed.
        :param skipped_weight_params: List of weight compression parameters that are not compressed.
        :return: The updated tuple of all and skipped weight compression parameters.
        """
        compressed_weight_names = {w_params.weight_name for w_params in all_weight_params}
        restored_weight_params = []
        for w_params in skipped_weight_params:
            is_scoped = w_params.weight_name in weight_name_to_config_mapping
            if is_scoped and w_params.weight_name not in compressed_weight_names:
                compressed_weight_names.add(w_params.weight_name)
                restored_weight_params.append(w_params)

        if not restored_weight_params:
            return all_weight_params, skipped_weight_params

        nncf_logger.warning(
            "The following nodes are excluded from the compression, e.g. by the ignored scope, but are matched "
            "by the scoped configs. They will be compressed with the user-defined configuration:\n\t"
            + "\n\t".join(sorted(w_params.node_with_weight.node_name for w_params in restored_weight_params))
        )
        restored_weight_names = {w_params.weight_name for w_params in restored_weight_params}
        skipped_weight_params = [
            w_params for w_params in skipped_weight_params if w_params.weight_name not in restored_weight_names
        ]
        # Keep the topological order of the weight parameters
        node_name_to_position_mapping = {node.node_name: i for i, node in enumerate(graph.topological_sort())}
        all_weight_params = all_weight_params + restored_weight_params
        all_weight_params.sort(key=lambda wp: node_name_to_position_mapping[wp.node_with_weight.node_name])
        return all_weight_params, skipped_weight_params

    def apply_scoped_configs(
        self,
        graph: NNCFGraph,
        all_weight_params: list[WeightCompressionParameters],
        ratio_defining_params: list[WeightCompressionParameters],
        skipped_weight_params: list[WeightCompressionParameters],
    ) -> tuple[
        list[WeightCompressionParameters],
        list[WeightCompressionParameters],
        list[WeightCompressionParameters],
    ]:
        """
        Applies the user-defined weight compression configurations to the parameters matched by the scoped configs.
        The flow of this function is as follows:
        1. Convert the scoped configs to a mapping from a weight name to the configuration.
        2. Drop the scoped configurations that can not be assigned to a weight.
        3. Move the scoped weight parameters that are not compressed initially, e.g. the ignored ones, to the
           compressed ones.
        4. Assign the remaining configurations to the matched weight parameters.
        5. Apply the group size fallback mode to the scoped group size values.

        :param graph: NNCFGraph instance.
        :param all_weight_params: List of all weight compression parameters that can be compressed.
        :param ratio_defining_params: List of ratio-defining parameters.
        :param skipped_weight_params: List of weight compression parameters that are not compressed.
        :return: The updated tuple of all, ratio-defining and skipped weight compression parameters.
        """
        if not self._scoped_configs:
            return all_weight_params, ratio_defining_params, skipped_weight_params

        weight_name_to_config_mapping = self._get_scoped_configs_mapping(self._scoped_configs, graph)
        weight_name_to_config_mapping = self._drop_scoped_configs_that_can_not_be_assigned(
            weight_name_to_config_mapping, all_weight_params, skipped_weight_params
        )
        # There might be some nodes which were ignored but a scoped config was passed for them.
        # Such nodes are stored in skipped_weight_params. They should be assigned a config from the scoped
        # configs if available.
        all_weight_params, skipped_weight_params = self._move_scoped_ignored_nodes_from_skipped_to_compressed(
            weight_name_to_config_mapping, graph, all_weight_params, skipped_weight_params
        )
        ratio_defining_params = self._assign_scoped_configs(
            weight_name_to_config_mapping, all_weight_params, ratio_defining_params
        )
        # The resulting group size values are validated together with the rest of the weights in the apply() method
        all_weight_params, skipped_weight_params = self._handle_group_size_fallback(
            weight_name_to_config_mapping, all_weight_params, skipped_weight_params
        )

        return all_weight_params, ratio_defining_params, skipped_weight_params

    def _handle_group_size_fallback(
        self,
        weight_name_to_config_mapping: dict[str, WeightCompressionConfig],
        all_weight_params: list[WeightCompressionParameters],
        skipped_weight_params: list[WeightCompressionParameters],
    ) -> tuple[list[WeightCompressionParameters], list[WeightCompressionParameters]]:
        """
        Applies the configured group size fallback mode to the weights matched by the scoped configs.

        The group size of a scoped weight is defined by the user, so the fallback mode is applied to that value
        instead of the group size configured for the algorithm.

        :param weight_name_to_config_mapping: A mapping from a weight name to the applied scoped configuration.
        :param all_weight_params: List of all weight compression parameters that can be compressed.
        :param skipped_weight_params: List of weight compression parameters that are not compressed.
        :return: The updated tuple of all and skipped weight compression parameters.
        """
        scoped_weight_params = [
            w_params for w_params in all_weight_params if w_params.weight_name in weight_name_to_config_mapping
        ]
        group_sizes = self._get_requested_group_sizes(scoped_weight_params)
        if self._group_size_fallback_mode == GroupSizeFallbackMode.IGNORE:
            all_weight_params, scoped_weight_params, skipped_weight_params = self._handle_ignore_group_size_fallback(
                all_weight_params, scoped_weight_params, skipped_weight_params, group_sizes
            )
        elif self._group_size_fallback_mode == GroupSizeFallbackMode.ADJUST:
            valid_weight_params, group_size_values = self._handle_adjust_group_size_fallback(
                scoped_weight_params, group_sizes
            )
            valid_weight_names = set(w_params.weight_name for w_params in valid_weight_params)
            for w_params in scoped_weight_params:
                if w_params.weight_name in valid_weight_names:
                    w_params.compression_config = dataclasses.replace(
                        w_params.compression_config, group_size=group_size_values[w_params.weight_name]
                    )
                else:
                    # A valid adjusted group size wasn't found, the scoped config can not be applied
                    w_params.compression_config = self._get_backup_config(w_params.weight_dtype)
            scoped_weight_params = valid_weight_params

        return all_weight_params, skipped_weight_params

    def apply(
        self,
        model: TModel,
        graph: NNCFGraph,
        statistic_points: StatisticPointsContainer | None = None,
        dataset: Dataset | None = None,
    ) -> TModel:
        self.set_backend_entity(model)

        # Get processed weight compression parameters ready for compression
        all_weight_params, ratio_defining_params, skipped_weight_params = self.get_weight_compression_parameters(
            model, graph
        )
        # Assign the user-defined weight compression configurations
        all_weight_params, ratio_defining_params, skipped_weight_params = self.apply_scoped_configs(
            graph, all_weight_params, ratio_defining_params, skipped_weight_params
        )
        # Collect statistics for the weights compression
        statistics, statistic_points = self.collect_statistics_and_statistic_points(
            model, graph, statistic_points, dataset, ratio_defining_params, all_weight_params
        )
        # Apply Mixed precision algorithm to ratio defining parameters
        self.apply_mixed_precision(ratio_defining_params, model, graph, statistic_points)
        # All the weights are validated, since the group size of a weight can also be defined by the scoped configs
        self.validate_group_size(all_weight_params)

        # Print statistics
        nncf_logger.info(
            self.get_bitwidth_distribution_str(all_weight_params, ratio_defining_params, skipped_weight_params)
        )

        # Filter all_weight_params by excluding nodes that should remain in their original floating-point precision
        all_weight_params = [w_params for w_params in all_weight_params if w_params.compression_config is not None]

        return self.apply_with_parameters(
            model,
            graph,
            dataset,
            statistics,
            all_weight_params,
        )

    def apply_with_parameters(
        self,
        model: TModel,
        graph: NNCFGraph,
        dataset: Dataset,
        statistics: dict[str, WCTensorStatistic] | None,
        all_weight_params: list[WeightCompressionParameters],
    ) -> TModel:
        """
        Applies the Weight Compression algorithm using precomputed parameters and optional
        advanced algorithms (AWQ, GPTQ, scale estimation, LoRA correction). The method collects
        statistics, optimizes compression parameters using advanced algorithms,
        and performs the model transformation with appropriate decompression operations

        :param model: Backend-specific model to be compressed.
        :param graph: NNCFGraph instance.
        :param dataset: Dataset to collect statistics.
        :param statistics: Input activation statistics for each node.
        :param all_weight_params: List of all weight parameters.
        :return: Transformed model with compressed weights and inserted backend-specific decompressor.
        """
        if self._awq:
            model = self.awq_algo.apply(model, graph, all_weight_params, statistics, self._backend_entity)
            # After applying AWQ we need to update statistics since AWQ alters the activations
            statistics = self.awq_algo.update_statistics(statistics)
            # del is used to prematurely mark non-necessary data as free for garbage collection
            del self.awq_algo

        precomputed_compressed_weights = None
        lora_correction_algo = None
        description = "Applying Weight Compression"

        if self._codebook_estimation:
            precomputed_compressed_weights = self._codebook_estimation_algo.apply(
                model=model,
                graph=graph,
                all_weight_params=all_weight_params,
                statistics=statistics,
                backend_entity=self._backend_entity,
            )

        if self._gptq:
            del statistics
            model, precomputed_compressed_weights = self._gptq_algo.apply(
                model=model,
                graph=graph,
                dataset=dataset,
                weight_compression_parameters=all_weight_params,
                backend_entity=self._backend_entity,
            )
        else:
            if self._scale_estimation:
                precomputed_compressed_weights = self._scale_estimation_algo.apply(
                    model=model,
                    graph=graph,
                    all_weight_params=all_weight_params,
                    statistics=statistics,
                    backend_entity=self._backend_entity,
                )

            if self._lora_correction:
                for wc_params in all_weight_params:
                    if self._backend_entity.matmul_has_transposed_activations(wc_params.node_with_weight, graph):
                        msg = "Transposed activations are not supported yet for the LoRa correction algorithm"
                        raise nncf.UnsupportedModelError(msg)

                lora_correction_params = self._advanced_parameters.lora_correction_params
                lora_correction_algo = LoraCorrectionAlgorithm(statistics, lora_correction_params)
                description += " with correction of low-rank adapters"
            del statistics

        # Sort weight params to start compression with the bigger constants. This lowers peak memory footprint.
        all_weight_params = sorted(all_weight_params, key=lambda wp: wp.num_weights, reverse=True)
        all_weight_sizes = [wp.num_weights for wp in all_weight_params]

        # Compress model using weight compression parameters
        transformed_model = self._backend_entity.transform_model(
            model,
            graph,
            track(all_weight_params, description=description, weights=all_weight_sizes),
            precomputed_compressed_weights,
            lora_correction_algo,
            self._compression_format,
            self._advanced_parameters,
        )

        self._backend_entity.dump_parameters(
            model,
            parameters={
                "mode": self._mode.value,
                "group_size": self._group_size,
                "ratio": self._ratio,
                "all_layers": self._all_layers,
                "ignored_scope": self._ignored_scope,
                "sensitivity_metric": self._sensitivity_metric.value,
                "awq": self._awq,
                "scale_estimation": self._scale_estimation,
                "gptq": self._gptq,
                "lora_correction": self._lora_correction,
                "backup_mode": self._backup_mode.value,
                "compression_format": self._compression_format.value,
                "advanced_parameters": convert_to_dict_recursively(self._advanced_parameters),
                "scoped_configs": self._scoped_configs or [],
            },
            algo_name="weight_compression",
        )
        return transformed_model

    def _get_activation_node_port_and_channel(self, node: NNCFNode, nncf_graph: NNCFGraph) -> tuple[NNCFNode, int, int]:
        """
        This method returns the activation layer, corresponding port id and channel axis for the given node.

        :param node: NNCFGraph node for which the activation is sought.
        :param nncf_graph: NNCFGraph instance with the node.
        :return: Tuple with the activation node, port id and channel axis.
        """
        activation_port = self._backend_entity.get_activation_port_id(node, nncf_graph)
        activation_edge = nncf_graph.get_input_edge_by_port_id(node, activation_port)
        activation_node = activation_edge.from_node
        activation_channel_axis = self._backend_entity.get_activation_channel_axis(
            node, activation_edge.input_port_id, activation_edge.tensor_shape
        )
        return activation_node, activation_edge.output_port_id, activation_channel_axis

    def get_matmul_input_to_output_nodes_map(
        self, matmul_nodes: list[NNCFNode], graph: NNCFGraph
    ) -> dict[tuple[NNCFNode, int], list[NNCFNode]]:
        """
        Maps activation nodes to their corresponding MatMul nodes in the graph.

        Each weighted MatMul node takes two inputs: an activation and a weight.
        An activation node may serve as an input to multiple MatMul nodes.
        This function returns a mapping where each key is a tuple consisting of an
        activation node and its output port ID, and the value is a list of MatMul
        nodes that use this activation as input.

        :param matmul_nodes: A list of MatMul nodes from the computation graph.
        :param graph: An instance of NNCFGraph representing the computation graph.
        :return: A dictionary mapping from a tuple of (activation node, port ID)
        to a list of corresponding MatMul nodes that accept the activation as input.
        """
        matmul_input_to_output_nodes_map = defaultdict(list)
        for node in matmul_nodes:
            act_node, output_port_id, act_channel_axis = self._get_activation_node_port_and_channel(node, graph)
            matmul_input_to_output_nodes_map[(act_node, output_port_id, act_channel_axis)].append(node)
        return matmul_input_to_output_nodes_map

    def get_compression_nodes_info(
        self, graph: NNCFGraph
    ) -> tuple[list[NNCFNode], dict[tuple[NNCFNode, int], list[NNCFNode]]]:
        """
        Retrieves the nodes to compress along with a mapping of activation nodes
        to their corresponding MatMul nodes.

        This function first identifies all nodes that can be compressed from the
        provided graph. It then filters these nodes to find those that are of
        MatMul type and generates a mapping of activation nodes to their
        corresponding MatMul nodes using the
        `get_matmul_input_to_output_nodes_map` function.

        :param graph: An instance of NNCFGraph representing the computation graph.
        :return: A tuple containing:
        - Nodes for compression.
        - A dictionary mapping from a tuple of (activation node, port ID)
        to a list of MatMul nodes that accept the activation as input.
        """
        nodes_to_compress = self.get_nodes_to_compress(graph)
        matmul_nodes_to_compress = [
            node for node in nodes_to_compress if node.metatype in self._backend_entity.matmul_metatypes
        ]
        matmul_input_to_output_nodes_map = self.get_matmul_input_to_output_nodes_map(matmul_nodes_to_compress, graph)
        return nodes_to_compress, matmul_input_to_output_nodes_map

    def _collect_statistics(
        self,
        dataset: Dataset,
        graph: NNCFGraph,
        model: TModel,
        statistic_points: StatisticPointsContainer,
    ):
        """
        Creates statistics aggregator, registers all statistics specified for algorithm, and then collect them.

        :param dataset: Dataset to collect values.
        :param graph: Model graph.
        :param model: Model for statistics collection.
        :param statistic_points: Statistics points.
        """
        statistics_aggregator = StatisticsAggregatorFactory.create(model, dataset)
        statistics_aggregator.register_statistic_points(statistic_points)
        statistics_aggregator.collect_statistics(model, graph)
        return statistics_aggregator.statistic_points

    def get_statistic_points(
        self,
        model: TModel,
        graph: NNCFGraph,
        matmul_input_to_output_nodes_map: dict[tuple[NNCFNode, int], list[NNCFNode]],
    ) -> StatisticPointsContainer:
        """
        Returns statistic points, for which StatisticsCollector should collect statistics.

        :param model: Model for statistics collection.
        :param graph: Model graph.
        :param matmul_input_to_output_nodes_map: A mapping from activation node and a port id to corresponding matmul
            nodes which accept this activation as an input.
        :return: Statistic points, for which StatisticsCollector should collect statistics.
        """
        statistic_container = StatisticPointsContainer()

        # Statistics for data aware algorithms
        if self._data_aware_compression:
            for (
                node,
                output_port_id,
                input_channel_axis,
            ), node_with_weights in matmul_input_to_output_nodes_map.items():
                statistic_point = self._backend_entity.target_point(
                    TargetType.POST_LAYER_OPERATION, node.node_name, port_id=output_port_id
                )
                all_weight_dims = []
                for node_with_weight in node_with_weights:
                    _, weight_port_ids = zip(
                        *self._backend_entity.get_weight_names_and_port_ids(node_with_weight, graph)
                    )
                    weight_dims = [
                        len(self._backend_entity.get_weight_shape(node_with_weight, weight_port_id, graph))
                        for weight_port_id in weight_port_ids
                    ]
                    all_weight_dims.extend(weight_dims)

                # Reduce activations across all but the hidden dimension.
                n_dims = len(graph.get_output_edges_by_port_id(node, output_port_id)[0].tensor_shape)
                # negative axis (e.g. -1 for the last axis) is converted into corresponding positive value
                input_channel_axis = input_channel_axis % n_dims
                reduction_axes = tuple(i for i in range(n_dims) if i != input_channel_axis)

                # For 3D weights, keep the batch (per-expert) dimension only when activation
                # and weight dimensions are same.
                if any(weight_dim == 3 for weight_dim in all_weight_dims) and n_dims == 3:
                    assert len(reduction_axes) == 2
                    reduction_axes = reduction_axes[1:]

                stat_collector = self._backend_entity.mean_statistic_collector(
                    reduction_axes=reduction_axes, subset_size=self._subset_size
                )
                statistic_container.add_statistic_point(
                    StatisticPoint(
                        target_point=statistic_point, tensor_collector=stat_collector, algorithm=self._algorithm_key
                    )
                )
        # Statistics for mixed precision algorithm
        if self._data_aware_mixed_precision:
            mixed_precision_statistics = self._mixed_precision_algo.get_statistic_points(
                model, graph, matmul_input_to_output_nodes_map.keys()
            )
            for points in mixed_precision_statistics.values():
                for point in points:
                    statistic_container.add_statistic_point(point)

        return statistic_container

    def _get_statistics_for_weights_compression(
        self,
        matmul_input_to_output_nodes_map: dict[tuple[NNCFNode, int], list[NNCFNode]],
        statistic_points: StatisticPointsContainer,
    ) -> dict[str, WCTensorStatistic]:
        """
        Retrieve collected statistics only for WeightCompression algorithm and not for MixedPrecision.

        :param matmul_input_to_output_nodes_map: A mapping from activation node and a port id to corresponding matmul
            nodes which accept this activation as an input.
        :param statistic_points: Statistic points object.
        :return: Collected statistics.
        """
        # For each node we store statistics in a WCTensorStatistics data-class. It contains the following fields:
        #   mean_values=[mean_value_1, ..., mean_value_n]
        #   shapes=[shape_1, ..., shape_n]
        # Where mean_value is a 1D tensor representing an activation reduced over batch and sequence length dimensions,
        # shape is an original shape of an activation before reduction, n is the size of the dataset (or subset_size).
        statistics = {}
        for (act_node, output_port_id, _), matmul_nodes in matmul_input_to_output_nodes_map.items():
            tensor_collectors = list(
                statistic_points.get_algo_statistics_for_node(
                    act_node.node_name,
                    self._backend_entity.get_filter_fn_for_statistics(output_port_id, self._algorithm_key),
                    self._algorithm_key,
                )
            )
            # Statistics could be empty in case when the statistics is registered for another algorithm,
            # e.g. mixed precision.
            if tensor_collectors:
                assert len(tensor_collectors) == 1
                stats = tensor_collectors[0].get_statistics()

                # Each activation node may have multiple MatMul nodes which it is an input to
                for node in matmul_nodes:
                    statistics[node.node_name] = copy.deepcopy(stats)
        return statistics
