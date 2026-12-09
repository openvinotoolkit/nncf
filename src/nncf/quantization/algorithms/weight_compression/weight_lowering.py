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
import os
from copy import deepcopy

import nncf
from nncf.common.logging.logger import nncf_logger
from nncf.common.utils.backend import is_openvino_at_least
from nncf.common.utils.backend import is_openvino_available
from nncf.errors import InvalidGroupSizeError
from nncf.errors import UnsupportedModelError
from nncf.parameters import CompressWeightsMode
from nncf.quantization.algorithms.weight_compression.config import WeightCompressionConfig
from nncf.quantization.algorithms.weight_compression.constants import CENTER_OF_F4E2M1_QUANTILES
from nncf.quantization.algorithms.weight_compression.constants import CENTER_OF_NF4_QUANTILES
from nncf.quantization.algorithms.weight_compression.constants import F4E2M1_QUANTILES
from nncf.quantization.algorithms.weight_compression.constants import FP_MAX_VALUES
from nncf.quantization.algorithms.weight_compression.constants import MIN_INPUT_SIZE_FOR_OPTIMIZED_COMPRESSION
from nncf.quantization.algorithms.weight_compression.constants import NF4_QUANTILES
from nncf.quantization.algorithms.weight_compression.constants import OPTIMIZED_COMPRESSION_COMPATIBLE_MODES
from nncf.quantization.algorithms.weight_compression.fp8_conversion import fp32_to_fp8e4m3
from nncf.quantization.algorithms.weight_compression.parameters import CompressedWeight
from nncf.quantization.fake_quantize import calculate_scale_zero_point
from nncf.tensor import Tensor
from nncf.tensor import functions as fns
from nncf.tensor.definitions import TensorBackend
from nncf.tensor.definitions import TensorDataType

ReductionAxes = int | tuple[int, ...]


def get_reduction_channel_size(weight_shape: tuple[int, ...], reduction_axes: ReductionAxes) -> tuple[int, int]:
    """
    Returns the size of the channel dimension for group quantization.

    :param weight_shape: Shape of the weight tensor.
    :param reduction_axes: Axes, along which to reduce (collect) different statistics (e.g. min, max).
    :return: Size of the channel dimension and new reduction axis.
    """
    if isinstance(reduction_axes, tuple) and len(reduction_axes) == 1:
        reduction_axes = reduction_axes[0]
    if not isinstance(reduction_axes, int):
        msg = f"Group-wise quantization expects a single reduction axis, but given: {reduction_axes}."
        raise UnsupportedModelError(msg)
    channel_size = weight_shape[reduction_axes]
    return channel_size, reduction_axes


def reshape_weight_for_grouped_quantization(
    weight: Tensor, reduction_axes: ReductionAxes, group_size: int
) -> tuple[Tensor, int]:
    """
    Reshapes weight for group-wise quantization and return a reduction axis for collecting statistics per group
    dimension. Having a transposed weight with shapes [c_out, c_in] and group size = 128, shape of reshaped weight is
    [c_out, c_in // 128, 128], reduction axis = 1 and the returned reduction axis = 2.

    :param weight: Weight array to compress.
    :param reduction_axes: Axes, along which to reduce (collect) different statistics (e.g. min, max).
    :param group_size: Number of weights (e.g. 128) in the channel dimension that share quantization parameters (scale).
    :return: reshaped weight and new reduction axis.
    """
    assert group_size != -1
    channel_size, reduction_axes = get_reduction_channel_size(weight.shape, reduction_axes)
    if channel_size % group_size != 0:
        msg = f"Channel size {channel_size} should be divisible by size of group {group_size}."
        raise InvalidGroupSizeError(msg)

    num_groups_per_channel = channel_size // group_size
    shape = list(weight.shape)  # [a1, r, a2] - "r" refers to number of channels along reduction axis
    shape[reduction_axes : reduction_axes + 1] = (num_groups_per_channel, group_size)
    reshaped_weight = weight.reshape(shape)
    reduction_axes += 1
    return reshaped_weight, reduction_axes


def convert_to_mxfp_scale(scale: Tensor, round_up: bool = True) -> Tensor:
    """
    Converts floating-point scale into the scale of MX-compliant formats: MXFP8_E4M3, MXFP4.
    MXFP types are using E8M0 type scale.
    It can only contain values [2**(-127), 2**(-126), ..., 2**(126), 2**(127)].

    :param scale: Scale tensor to be converted to E8M0 format.
    :param round_up: If True, quantizes each element to the smallest E8M0 power of two greater than or equal
        to the element (`ceil` in log2 domain) so normalized values stay within range. If False, rounds to the
        nearest power of two (`round` in log2 domain), which is suited for rectifying estimated scales.
    :return: Scale tensor in E8M0 format.
    """
    # Fix (Issue 4 - float32 log2 precision loss breaking ceil/round):
    # Compute log2 in float64 so exact powers of two and adjacent float32 values (e.g., nextafter(2^k, +inf))
    # round accurately without losing mantissa precision, then cast back to the original dtype.
    orig_dtype = scale.dtype
    scale = fns.clip(fns.abs(scale), 2.0**-127, 2.0**127)
    log2_scale = fns.log2(scale.astype(TensorDataType.float64))
    log2_scale = fns.ceil(log2_scale) if round_up else fns.round(log2_scale)
    log2_scale = fns.clip(log2_scale, -127.0, 127.0)
    return (2.0**log2_scale).astype(orig_dtype)


def calculate_float_quantization_params(
    weight: Tensor, reduction_axes: ReductionAxes, config: WeightCompressionConfig, signed: bool = False
) -> Tensor:
    """
    Calculates the scale for nf4 or mxfp8_e4m3/mxfp4/fp8_e4m3/fp4 quantization.

    :param weight: Weight array to compress.
    :param reduction_axes: Axes along which to reduce (collect) different statistics (e.g., min, max).
    :param config: Weight compression configuration.
    :param signed: Whether to use signed scale for quantization.
    :return: Scale tensor of float32 type for float quantization.
    """
    assert not config.is_integer

    if weight.dtype != TensorDataType.float32:
        weight = weight.astype(TensorDataType.float32)

    if signed:
        scale_neg = fns.min(weight, axis=reduction_axes, keepdims=True)
        scale_pos = fns.max(weight, axis=reduction_axes, keepdims=True)
        scale = fns.where(fns.abs(scale_neg) >= fns.abs(scale_pos), scale_neg, scale_pos)
    else:
        scale = fns.max(fns.abs(weight), axis=reduction_axes, keepdims=True)
    if config.mode != CompressWeightsMode.NF4:
        if config.compression_dtype in FP_MAX_VALUES:
            max_val = FP_MAX_VALUES[config.compression_dtype]
        else:
            max_val = fns.max(fns.abs(config.codebook_values.as_numpy_tensor()))
        scale = scale / max_val

    if config.mode in [CompressWeightsMode.MXFP4, CompressWeightsMode.MXFP8_E4M3]:
        # Fix (Issue 3 - MXFP minimum scale / NumPy-OV parity):
        # E8M0 supports scales down to 2^-127; avoid clamping MXFP scales to float32 eps (2^-23)
        # so small-magnitude weight groups retain precision and match the optimized OV path.
        scale = convert_to_mxfp_scale(scale)
    else:
        # NOTE: adding machine epsilon to avoid division by zero
        eps = fns.finfo(weight).eps
        scale = fns.where(fns.abs(scale) < eps, eps, scale)

    return scale


def do_float_dequantization(compressed_weight: CompressedWeight, reduction_axis: int = -1) -> Tensor:
    """
    Dequantize the float-quantized weight tensor.

    :param compressed_weight: CompressedWeight instance.
    :param reduction_axis: axis along which weights were reshaped for group quantization and will be reshaped back to
        original shapes. If equals to -1, weights are not reshaped, assumed not a group quantization. Defaults to -1.
    :return: Decompressed weight tensor.
    """
    if compressed_weight.global_scale is not None:
        scale = compressed_weight.scale * compressed_weight.global_scale
    else:
        scale = compressed_weight.scale

    decompressed_weight = compressed_weight.get_unscaled_tensor() * scale
    if reduction_axis != -1:
        decompressed_weight = ungroup_weights(decompressed_weight, reduction_axis)
    return decompressed_weight


def do_float_quantization(
    weight: Tensor,
    config: WeightCompressionConfig,
    reduction_axes: ReductionAxes | None = None,
    precomputed_scale: Tensor | None = None,
) -> CompressedWeight:
    """
    Computes quantization scale if not provided and performs corresponding weight quantization.
    NF4 format uses 16 levels in [-1, 1] range, MXFP4 uses 16 levels in [-6, 6], and MXFP8_E4M3 uses 256 levels
    in [-448, 448].
    For CODEBOOK quantization currently returns normalized weight without quantization.

    :param weight: Weight array to compress.
    :param config: Weight compression configuration.
    :param reduction_axes: Axes, along which to reduce (collect) different statistics.
    :param precomputed_scale: Optional precomputed scale.
    :return: CompressedWeight instance containing the compressed weight tensor, scale,
        and optionally global scale (for NVFP4 two-level scaling) or codebook with indexes.
    """
    if config.mode != CompressWeightsMode.NVFP4:
        return _do_float_quantization_single_scale(
            weight=weight, config=config, reduction_axes=reduction_axes, precomputed_scale=precomputed_scale
        )

    if precomputed_scale is not None:
        msg = "Pre-computed scale option is not supported for the NVFP4 type yet."
        raise nncf.InternalError(msg)

    weight_config = deepcopy(config)
    weight_config.mode = CompressWeightsMode.FP4
    compressed_weight = _do_float_quantization_single_scale(weight, weight_config, reduction_axes)

    scale_config = WeightCompressionConfig(mode=CompressWeightsMode.FP8_E4M3)
    # Explicit reduction_axes are required for the optimized OV path,
    # which does not support reduction_axes=None.
    scale_reduction_axes = tuple(range(compressed_weight.scale.ndim))
    compressed_scale = _do_float_quantization_single_scale(
        compressed_weight.scale, scale_config, reduction_axes=scale_reduction_axes
    )
    return CompressedWeight(
        tensor=compressed_weight.tensor, scale=compressed_scale.tensor, global_scale=compressed_scale.scale
    )


def _do_float_quantization_single_scale(
    weight: Tensor,
    config: WeightCompressionConfig,
    reduction_axes: ReductionAxes | None = None,
    precomputed_scale: Tensor | None = None,
) -> CompressedWeight:
    """
    Computes quantization scale if not provided and performs corresponding weight quantization
    for non-compound compression types that use a single level of scaling (as opposed to NVFP4
    two-level scaling with global scale).

    :param weight: Weight array to compress.
    :param config: Weight compression configuration.
    :param reduction_axes: Axes, along which to reduce (collect) different statistics.
    :param precomputed_scale: Optional precomputed scale tensor.
    :return: CompressedWeight instance containing the compressed weight tensor and scale,
        or codebook with indexes for CODEBOOK mode.
    """
    assert not config.is_integer

    if config.group_size != -1 and reduction_axes is not None:
        # weights are reshaped: [a1, r, a2] -> [a1, r//gs, gs, a2]
        weight, reduction_axes = reshape_weight_for_grouped_quantization(weight, reduction_axes, config.group_size)

    # Optimized implementation
    if _can_run_optimized(weight, config.mode):
        from nncf.openvino.optimized_functions import do_float_quantization as do_float_quantization_ov

        return do_float_quantization_ov(weight, config, reduction_axes, precomputed_scale)

    original_weight_backend = weight.backend
    if weight.backend == TensorBackend.ov:
        weight = weight.as_numpy_tensor()
    if weight.dtype != TensorDataType.float32:
        weight = weight.astype(TensorDataType.float32)

    scale = precomputed_scale
    if scale is None:
        scale = calculate_float_quantization_params(weight, reduction_axes, config)
    norm_weight = _calculate_normalized_weight(weight, scale)
    if config.is_codebook:
        indexes = _calculate_codebook_indexes(norm_weight, quantiles=config.codebook_values.as_numpy_tensor())
        return CompressedWeight(
            indexes,
            scale,
            codebook=config.codebook_values,
        )

    if config.compression_dtype == TensorDataType.f8e4m3:
        max_val = FP_MAX_VALUES[TensorDataType.f8e4m3]
        norm_weight = fns.clip(norm_weight, -max_val, max_val)

    if original_weight_backend == TensorBackend.ov:
        # Can convert through OpenVINO and return OpenVINO-native low-precision tensor
        compressed_weight = norm_weight.as_openvino_tensor().astype(config.compression_dtype)
    else:
        compressed_weight = _calculate_float_quantized_weight(norm_weight, config.compression_dtype)

    return CompressedWeight(compressed_weight, scale)


def float_quantize_dequantize_weight(
    weight: Tensor,
    config: WeightCompressionConfig,
    reduction_axes: ReductionAxes | None = None,
    precomputed_scale: Tensor | None = None,
    return_compressed_weight: bool | None = False,
) -> Tensor | tuple[Tensor, CompressedWeight]:
    """
    First quantizes the given weight tensor to float dtype and then dequantizes it back to obtain float32 values.

    :param weight: The weight tensor to quantize-dequantize.
    :param config: Compression configuration.
    :param reduction_axes: Axes along which to reduce statistics. Not required if precomputed scale are provided.
    :param precomputed_scale: Optional precomputed scale tensor.
    :param return_compressed_weight: If True, besides decompressed weight will also return compressed weight.
    :return: Dequantized weight tensor, or a tuple of the dequantized weight tensor and CompressedWeight instance
        if return_compressed_weight is True.
    """
    # Optimized implementation
    if _can_run_optimized(weight, config.mode):
        from nncf.openvino.optimized_functions import (
            float_quantize_dequantize_weight as float_quantize_dequantize_weight_ov,
        )

        return float_quantize_dequantize_weight_ov(
            weight,
            config,
            reduction_axes,
            precomputed_scale,
            return_compressed_weight,
        )

    # Reference implementation
    compressed_weight = do_float_quantization(weight, config, reduction_axes, precomputed_scale)
    decompressed_weight = do_float_dequantization(compressed_weight)
    if return_compressed_weight:
        return decompressed_weight, compressed_weight
    return decompressed_weight


def calculate_integer_quantization_params(
    weight: Tensor,
    reduction_axes: ReductionAxes,
    config: WeightCompressionConfig,
) -> tuple[Tensor, Tensor]:
    """
    Calculates the scale and zero point for uniform quantization (INT4, INT8), when the range of values is divided into
    equal intervals, and each interval is assigned a quant.

    :param weight: Weight array to compress.
    :param reduction_axes: Axes, along which to reduce (collect) different statistics (e.g. min, max).
    :param config: Weight compression configuration.
    :return: Scale and zero point tensors.
    """
    if not config.is_integer:
        msg = "The function supports integer quantization only"
        raise nncf.InternalError(msg)

    num_bits = config.num_bits

    if weight.dtype != TensorDataType.float32:
        weight = weight.astype(TensorDataType.float32)

    if config.is_asym_mode:
        level_low = 0
        level_high = 2**num_bits - 1
        min_values = fns.min(weight, axis=reduction_axes, keepdims=True)  # [a1, r, a2] -> [a1, 1, a2]
        max_values = fns.max(weight, axis=reduction_axes, keepdims=True)  # [a1, r, a2] -> [a1, 1, a2]

        zero = fns.zeros_like(min_values)
        min_values = fns.minimum(zero, min_values)
        max_values = fns.maximum(zero, max_values)

        scale, zero_point = calculate_scale_zero_point(
            min_values, max_values, level_low, level_high, narrow_range=False
        )
        return scale, zero_point

    scale = _calculate_signed_scale(weight, reduction_axes, num_bits)
    return scale, None


def get_integer_quantization_error(
    weight: Tensor,
    reduction_axes: ReductionAxes,
    config: WeightCompressionConfig,
    reduction: str,
) -> float:
    """
    Calculates a quantity characterizing the difference between floating point weights and fake quantized
    (compressed and decompressed) to integer ones.

    The error is computed as follows:
    error = max(mean((decompressed_weight - weight)^2, axis=reduction_axes))

    :param weight: Weight array to compress.
    :param reduction_axes: Axes, along which to reduce (collect) different statistics (e.g. min, max).
    :param config: Information on how to compress (quantize) a specific weight.
    :param reduction: Reduction mode to aggregate error values. Supported modes: "max_mean", "frobenius".
    :return: The quantity characterizing the error of integer quantization.
    """
    if reduction not in ["max_mean", "frobenius"]:
        exception_str = f"Unsupported aggregation mode: {reduction}."
        raise nncf.InternalError(exception_str)

    # Optimized implementation
    if _can_run_optimized(weight, config.mode):
        from nncf.openvino.optimized_functions import (
            get_integer_quantization_error as get_integer_quantization_error_ov,
        )

        return get_integer_quantization_error_ov(weight, reduction_axes, config, reduction)

    if weight.backend == TensorBackend.ov:
        weight = weight.as_numpy_tensor()

    if weight.dtype != TensorDataType.float32:
        weight = weight.astype(TensorDataType.float32)

    decompressed_weight = integer_quantize_dequantize_weight(weight, config, reduction_axes)
    decompressed_weight = decompressed_weight.reshape(weight.shape)

    if reduction == "max_mean":
        diff = (decompressed_weight - weight) ** 2
        layer_err = fns.mean(diff, axis=reduction_axes)
        val = fns.max(layer_err)
    else:
        val = fns.linalg.norm(decompressed_weight - weight, ord="fro")
    return val.item()


def compress_weight(
    weight: Tensor,
    reduction_axes: ReductionAxes,
    config: WeightCompressionConfig,
    precomputed_compressed_weight: CompressedWeight = None,
) -> CompressedWeight:
    """
    Compress weight using compression configuration.

    :param weight: The weight to compress.
    :param reduction_axes: Axes, along which to reduce (collect) different statistics (e.g. min, max).
    :param config: Compression configuration.
    :param precomputed_compressed_weight: Contains precomputed scale and zero point.
    :return: The compressed weight and decompression parameters as instance of CompressedWeight
    """
    precomputed_scale, precomputed_zero_point = (
        (precomputed_compressed_weight.scale, precomputed_compressed_weight.zero_point)
        if precomputed_compressed_weight
        else (None, None)
    )

    if not config.is_integer:
        if (
            precomputed_compressed_weight is not None
            and precomputed_compressed_weight.tensor is not None
            and precomputed_compressed_weight.codebook is not None
        ):
            return precomputed_compressed_weight

        return do_float_quantization(weight, config, reduction_axes, precomputed_scale)
    return do_integer_quantization(weight, config, reduction_axes, precomputed_scale, precomputed_zero_point)


def ungroup_weights(weights: Tensor, reduction_axis: int) -> Tensor:
    """
    Reshapes weights used for group quantization back to original shape.

    :param weights: The weight to reshape.
    :param reduction_axis: The axis, along which weights were reshaped for group quantization and will be reshaped back
        to original shapes. If equals to -1, weights are not reshaped, assumed not a group quantization. Default to -1.
    :return: Reshaped weight.
    """
    shape = list(weights.shape)  # [a1, r, a2] - "r" refers to number of channels along reduction axis
    shape[reduction_axis] = shape[reduction_axis] * shape[reduction_axis + 1]
    shape[reduction_axis + 1] = 1
    reshaped_weight = weights.reshape(shape)
    reshaped_weight = fns.squeeze(reshaped_weight)
    weights = reshaped_weight
    return weights


def do_integer_dequantization(compressed_weights: CompressedWeight, reduction_axis: int = -1) -> Tensor:
    """
    The method dequantizes the given integer weights to float point data type in accordance with the scale and
    zero_point data type.

    :param compressed_weights: CompressedWeight instance.
    :param reduction_axis: axis along which weights were reshaped for group quantization and will be reshaped back to
        original shapes. If equals to -1: weights are not reshaped, assumed not a group quantization. Default to -1.
    :return: dequantized/decompressed weights.
    """
    tensor = compressed_weights.tensor
    zero_point = compressed_weights.zero_point
    scale = compressed_weights.scale

    decompressed_weight = tensor.astype(TensorDataType.int32) - zero_point if zero_point is not None else tensor
    decompressed_weight = decompressed_weight.astype(scale.dtype) * scale

    if reduction_axis > -1:
        decompressed_weight = ungroup_weights(decompressed_weight, reduction_axis)

    return decompressed_weight


def do_integer_quantization(
    weight: Tensor,
    config: WeightCompressionConfig,
    reduction_axes: ReductionAxes | None = None,
    precomputed_scale: Tensor = None,
    precomputed_zero_point: Tensor = None,
) -> CompressedWeight:
    """
    Performs integer quantization on the given weight tensor.

    :param weight: The weight tensor to quantize.
    :param config: The weight compression configuration.
    :param reduction_axes: Axes along which to reduce (collect) statistics (e.g., min, max). Not required if
        precomputed scale (and zero point) are provided.
    :param precomputed_scale: Optional precomputed scale tensor.
    :param precomputed_zero_point: Optional precomputed zero point tensor.
    :return: CompressedWeight instance containing the compressed weight, scale, and zero point tensors.
    """
    if not config.is_integer:
        msg = "The function supports integer quantization only"
        raise nncf.InternalError(msg)
    if config.is_asym_mode and (precomputed_scale is None) != (precomputed_zero_point is None):
        msg = (
            "If precomputed quantization parameters are provided, both scale and zero point are required "
            "for asymmetric quantization."
        )
        raise ValueError(msg)

    # When reduction axes are not provided, assuming that the weights are already reshaped
    if config.group_size != -1 and reduction_axes is not None:
        # weights are reshaped from [a1, r, a2] to [a1, r//gs, gs, a2]
        weight, reduction_axes = reshape_weight_for_grouped_quantization(weight, reduction_axes, config.group_size)

    # Optimized implementation
    if _can_run_optimized(weight, config.mode):
        from nncf.openvino.optimized_functions import do_integer_quantization as do_integer_quantization_ov

        return do_integer_quantization_ov(weight, config, reduction_axes, precomputed_scale, precomputed_zero_point)

    # Reference implementation
    if weight.backend == TensorBackend.ov:
        weight = weight.as_numpy_tensor()
    if weight.dtype != TensorDataType.float32:
        weight = weight.astype(TensorDataType.float32)

    scale, zero_point = None, None
    if precomputed_scale is None or (config.is_asym_mode and precomputed_zero_point is None):
        if reduction_axes is None:
            msg = "Reduction axes are required for computing the scale and (zero point) vectors."
            raise ValueError(msg)
        scale, zero_point = calculate_integer_quantization_params(weight, reduction_axes, config)
    if precomputed_scale is not None:
        scale = precomputed_scale
    if precomputed_zero_point is not None:
        zero_point = precomputed_zero_point

    compressed_weights = _calculate_integer_quantized_weight(weight, config, scale, zero_point)
    return CompressedWeight(compressed_weights, scale, zero_point)


def integer_quantize_dequantize_weight(
    weight: Tensor,
    config: WeightCompressionConfig,
    reduction_axes: ReductionAxes | None = None,
    precomputed_scale: Tensor | None = None,
    precomputed_zero_point: Tensor | None = None,
    return_compressed_weight: bool | None = False,
) -> Tensor | tuple[Tensor, CompressedWeight]:
    """
    First quantizes the given weight tensor to integer dtype and then dequantizes it back to obtain float32 values.

    :param weight: The weight tensor to quantize-dequantize.
    :param config: Compression configuration.
    :param reduction_axes: Axes along which to reduce (collect) statistics (e.g., min, max). Not required if
        precomputed scale (and zero point) are provided.
    :param precomputed_scale: Optional precomputed scale tensor.
    :param precomputed_zero_point: Optional precomputed zero point tensor.
    :param return_compressed_weight: If True, besides decompressed weight will also return compressed weight.
    :return: Dequantized weight tensor, or a tuple of the dequantized weight tensor and CompressedWeight instance
        if return_compressed_weight is True.
    """
    # Optimized implementation
    if _can_run_optimized(weight, config.mode):
        from nncf.openvino.optimized_functions import (
            integer_quantize_dequantize_weight as integer_quantize_dequantize_weight_ov,
        )

        return integer_quantize_dequantize_weight_ov(
            weight,
            config,
            reduction_axes,
            precomputed_scale,
            precomputed_zero_point,
            return_compressed_weight,
        )

    # Reference implementation
    compressed_weight = do_integer_quantization(
        weight, config, reduction_axes, precomputed_scale, precomputed_zero_point
    )
    decompressed_weight = do_integer_dequantization(compressed_weight)
    if return_compressed_weight:
        return decompressed_weight, compressed_weight
    return decompressed_weight


def _calculate_float_quantized_weight(norm_weight: Tensor, compression_dtype: TensorDataType) -> Tensor:
    """
    Performs float quantization. Look-up table is used to "round" or "quantize" to the closest quant.

    :param norm_weight: Normalized weight tensor to quantize.
    :param compression_dtype: Target floating-point data type for quantization.
    :return: Tensor with floating-point values, where each of them corresponds to 1 out of N quants.
    """
    assert compression_dtype in [TensorDataType.f8e4m3, TensorDataType.f4e2m1, TensorDataType.nf4]

    if compression_dtype == TensorDataType.f8e4m3:
        # Fix (Issue 1 - failing test_f8e4m3_quantization_edge_cases / OVF parity with OpenVINO):
        # Saturation clamping to [-448, 448] is performed upstream in _do_float_quantization_single_scale;
        # keep _calculate_float_quantized_weight unclamped so it matches OpenVINO Convert(f32 -> f8e4m3) OVF semantics.
        return fp32_to_fp8e4m3(norm_weight)

    if compression_dtype == TensorDataType.f4e2m1:
        # Fix (Issue 5 - OCP MX v1.0 Sec. 5.3.3 saturation for -inf in FP4 E2M1):
        # Clip before tie-breaking so -inf does not yield (inf == inf) and erroneously round to -4.0 instead of -6.0.
        max_val = FP_MAX_VALUES[TensorDataType.f4e2m1]
        norm_weight = fns.clip(norm_weight, -max_val, max_val)

    is_nf4 = compression_dtype == TensorDataType.nf4
    quantiles_np = NF4_QUANTILES if is_nf4 else F4E2M1_QUANTILES
    quantile_centers_np = CENTER_OF_NF4_QUANTILES if is_nf4 else CENTER_OF_F4E2M1_QUANTILES
    quantile_centers = fns.from_numpy(quantile_centers_np, backend=norm_weight.backend)
    indexes = fns.searchsorted(quantile_centers, norm_weight)
    quantiles = fns.from_numpy(quantiles_np, backend=indexes.backend)

    if compression_dtype == TensorDataType.f4e2m1:
        # If in-between two quantiles, round to the nearest even quantile.
        shifted_indexes = fns.clip(indexes + 1, 0, quantiles.size - 1)
        dist_left = fns.abs(norm_weight - quantiles[indexes])
        dist_right = fns.abs(norm_weight - quantiles[shifted_indexes])
        choose_right = (dist_right < dist_left) | ((dist_left == dist_right) & ((shifted_indexes + 1) % 2 == 0))
        indexes = fns.where(choose_right, shifted_indexes, indexes)

    quantized_weight = quantiles[indexes]
    return quantized_weight


def _calculate_codebook_indexes(
    norm_weight: Tensor, quantiles: Tensor = None, center_of_quantiles: Tensor = None
) -> Tensor:
    """
    Quantizes the normalized weight by finding the closest codebook entry for each element.
    Uses searchsorted on the midpoints between adjacent quantiles to assign each value to an index.
    Returns the assigned indexes.

    :param norm_weight: Weight tensor to quantize, already normalized to the codebook range.
    :param quantiles: Codebook values (quantization levels). If None, center_of_quantiles must be provided.
    :param center_of_quantiles: Decision boundaries between adjacent quantiles. If None, computed as the
        average of adjacent quantiles.
    :return: Tensor of integer indexes into the codebook, one per weight element.
    """
    assert quantiles is not None or center_of_quantiles is not None, (
        "Either quantiles or center_of_quantiles should be provided"
    )

    if center_of_quantiles is None:
        center_of_quantiles = 0.5 * (quantiles[1:] + quantiles[:-1])
    center_of_quantiles = fns.from_numpy(center_of_quantiles.data, backend=norm_weight.backend)
    return fns.searchsorted(center_of_quantiles, norm_weight)


def _calculate_normalized_weight(weight: Tensor, scale: Tensor) -> Tensor:
    """
    Normalizes the weight tensor using the provided scale.

    :param weight: Weight tensor to normalize.
    :param scale: Scale tensor used for normalization.
    :return: Normalized weight tensor.
    """
    if weight.dtype != TensorDataType.float32:
        weight = weight.astype(TensorDataType.float32)
    if scale.dtype != TensorDataType.float32:
        scale = scale.astype(TensorDataType.float32)

    return weight / scale


def _calculate_signed_scale(weight: Tensor, reduction_axes: ReductionAxes, num_bits=4) -> Tensor:
    """
    Calculates the signed scale for symmetric quantization.

    :param weight: Weight array to compress.
    :param reduction_axes: Axes along which to reduce (collect) different statistics (e.g., min, max).
    :param num_bits: number of bits in compression.
    :return: Scale tensor.
    """
    factor = 2 ** (num_bits - 1)

    w_abs_min = fns.abs(fns.min(weight, axis=reduction_axes, keepdims=True))
    w_max = fns.max(weight, axis=reduction_axes, keepdims=True)

    scale = fns.where(w_abs_min >= w_max, w_abs_min, -w_max)
    scale /= factor

    eps = fns.finfo(scale).eps
    scale = fns.where(fns.abs(scale) < eps, eps, scale)

    return scale


def _calculate_integer_quantized_weight(
    weight: Tensor,
    config: WeightCompressionConfig,
    scale: Tensor,
    zero_point: Tensor | None = None,
) -> Tensor:
    """
    Quantizes the weight tensor using the provided scale and zero point.

    :param weight: Weight tensor to quantize.
    :param config: Weight compression configuration.
    :param scale: Scale tensor used for quantization.
    :param zero_point: Zero point tensor used for quantization.
    :return: Quantized weight tensor of uint8 or int8 type.
    """
    if weight.dtype != TensorDataType.float32:
        weight = weight.astype(TensorDataType.float32)
    if scale.dtype != TensorDataType.float32:
        scale = scale.astype(TensorDataType.float32)

    num_bits = config.num_bits
    asym_quant = config.is_asym_mode
    dtype = TensorDataType.uint8 if asym_quant else TensorDataType.int8
    level_low = 0 if asym_quant else -(2 ** (num_bits - 1))
    level_high = 2**num_bits - 1 if asym_quant else 2 ** (num_bits - 1) - 1

    compressed_weights = weight / scale
    if zero_point is not None:
        compressed_weights += zero_point.astype(weight.dtype)
    compressed_weights = fns.round(compressed_weights)
    compressed_weights = fns.clip(compressed_weights, level_low, level_high).astype(dtype)

    return compressed_weights


def _can_run_optimized(inp: Tensor, mode: CompressWeightsMode) -> bool:
    if (
        inp.backend in [TensorBackend.ov, TensorBackend.numpy]
        and inp.size >= MIN_INPUT_SIZE_FOR_OPTIMIZED_COMPRESSION
        and os.environ.get("NNCF_DISABLE_OPTIMIZED_COMPRESSION") is None
        and mode in OPTIMIZED_COMPRESSION_COMPATIBLE_MODES
    ):
        if is_openvino_available():
            from nncf.openvino.cpu_info import is_arm_cpu

            # Due to a bug in CPU plugin compression models can fail at compilation on ARM CPUs. Ticket: 164135.
            return not is_arm_cpu() or is_openvino_at_least("2025.2")
        nncf_logger.info_once(
            "OpenVINO optimizations are disabled. Install OpenVINO to enable them and improve the performance."
        )
    return False
