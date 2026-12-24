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


import numpy as np
import torch

import nncf
from nncf.torch.quantization.layers import AsymmetricQuantizer
from nncf.torch.quantization.layers import BaseQuantizer
from nncf.torch.quantization.layers import INT4AsymmetricWeightsDecompressor
from nncf.torch.quantization.layers import INT4SymmetricWeightsDecompressor
from nncf.torch.quantization.layers import INT8AsymmetricWeightsDecompressor
from nncf.torch.quantization.layers import INT8SymmetricWeightsDecompressor
from nncf.torch.quantization.layers import NativeFakeQuantize
from nncf.torch.quantization.layers import SymmetricQuantizer
from nncf.torch.quantization.quantize_functions import TuneRange

SUPPORTED_NUM_BITS_FOR_STRIP_MODEL = [8]


def convert_to_torch_fakequantizer(nncf_quantizer: BaseQuantizer) -> NativeFakeQuantize:
    """
    Convert an NNCF quantizer to a frozen module using native PyTorch operators.

    :param nncf_quantizer: NNCF quantizer to convert.
    :return: A fake quantizer with fixed quantization parameters.
    """
    nncf_quantizer.set_levels()

    if nncf_quantizer.num_bits not in SUPPORTED_NUM_BITS_FOR_STRIP_MODEL:
        msg = (
            "Converting nncf quantizer module to torch native only supports "
            f"for num_bits in {SUPPORTED_NUM_BITS_FOR_STRIP_MODEL}."
        )
        raise nncf.InternalError(msg)

    quant_min, quant_max, scale, zero_point = nncf_quantizer.get_parameters_for_torch_fq()
    ch_axis = None
    if nncf_quantizer.per_channel:
        ch_axis = int(np.argmax(nncf_quantizer.scale_shape))
    else:
        scale = scale.squeeze()
        zero_point = zero_point.squeeze()

    return NativeFakeQuantize(scale, zero_point, quant_min, quant_max, ch_axis)


def asym_fq_to_decompressor(
    quantizer: AsymmetricQuantizer, weight: torch.Tensor
) -> tuple[INT8AsymmetricWeightsDecompressor | INT4AsymmetricWeightsDecompressor, torch.Tensor]:
    """
    Converts an asymmetric quantizer and original weight tensor to a decompressor and quantized weight tensor.

    :param quantizer: The asymmetric quantizer instance.
    :param weight: The weight tensor to be compressed and used in decompressor.
    :return: The decompressor and quantized weight corresponding to the given quantizer and original weight.
    """
    assert isinstance(quantizer, AsymmetricQuantizer)
    weight_dtype = weight.dtype
    weight_shape = weight.shape
    float_dtype = torch.float32
    integer_dtype = torch.uint8

    eps = torch.finfo(float_dtype).eps
    qdq_weight = quantizer.quantize(weight)
    if hasattr(quantizer, "_lspec"):
        # Reshape for group-wise quantization, implemented for classes with lora spec only
        qdq_weight = qdq_weight.reshape(quantizer._lspec.weight_shape)
    qdq_weight = qdq_weight.to(float_dtype)

    input_range_safe = abs(quantizer.input_range) + quantizer.eps
    input_low, input_range = TuneRange.apply(quantizer.input_low, input_range_safe, quantizer.levels)

    input_low = input_low.to(float_dtype)
    input_range = input_range.to(float_dtype)

    scale = input_range / quantizer.level_high
    scale = torch.where(torch.abs(scale) < eps, eps, scale)
    scale = scale.to(float_dtype)

    zero_point = quantizer.level_low - torch.round(input_low / scale)
    zero_point = torch.clip(zero_point, quantizer.level_low, quantizer.level_high)
    zero_point = zero_point.to(float_dtype)

    q_weight = qdq_weight / scale
    q_weight = q_weight + zero_point
    q_weight = torch.round(q_weight)
    q_weight = torch.clip(q_weight, quantizer.level_low, quantizer.level_high)

    q_weight = q_weight.to(integer_dtype)
    zero_point = zero_point.data.to(integer_dtype)

    if quantizer.num_bits == 8:
        decompressor = INT8AsymmetricWeightsDecompressor(scale=scale, zero_point=zero_point, result_dtype=weight_dtype)
    else:
        decompressor = INT4AsymmetricWeightsDecompressor(
            scale=scale,
            zero_point=zero_point,
            compressed_weight_shape=q_weight.shape,
            result_shape=weight_shape,
            result_dtype=weight_dtype,
        )
    return decompressor, q_weight


def sym_fq_to_decompressor(
    quantizer: SymmetricQuantizer, weight: torch.Tensor
) -> tuple[INT8SymmetricWeightsDecompressor | INT4SymmetricWeightsDecompressor, torch.Tensor]:
    """
    Converts an asymmetric quantizer and original weight tensor to a decompressor and quantized weight tensor.

    :param quantizer: The asymmetric quantizer instance.
    :param weight: The weight tensor to be compressed and used in decompressor.
    :return: The decompressor and quantized weight corresponding to the given quantizer and original weight.
    """
    assert isinstance(quantizer, SymmetricQuantizer)
    weight_dtype = weight.dtype
    weight_shape = weight.shape
    float_dtype = torch.float32
    integer_dtype = torch.int8

    eps = torch.finfo(float_dtype).eps
    qdq_weight = quantizer.quantize(weight)
    if hasattr(quantizer, "_lspec"):
        # Reshape for group-wise quantization, implemented for classes with lora spec only
        qdq_weight = qdq_weight.reshape(quantizer._lspec.weight_shape)
    qdq_weight = qdq_weight.to(float_dtype)

    scale = quantizer.scale.to(float_dtype) / abs(quantizer.level_low)
    scale = torch.where(torch.abs(scale) < eps, eps, scale)
    scale = scale.to(float_dtype)

    q_weight = qdq_weight / scale
    q_weight = torch.round(q_weight)
    q_weight = torch.clip(q_weight, quantizer.level_low, quantizer.level_high)

    q_weight = q_weight.to(integer_dtype)

    if quantizer.num_bits == 8:
        decompressor = INT8SymmetricWeightsDecompressor(scale=scale, result_dtype=weight_dtype)
    else:
        decompressor = INT4SymmetricWeightsDecompressor(
            scale=scale,
            compressed_weight_shape=q_weight.shape,
            result_shape=weight_shape,
            result_dtype=weight_dtype,
        )
    return decompressor, q_weight
