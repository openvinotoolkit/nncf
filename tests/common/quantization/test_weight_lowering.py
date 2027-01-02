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
import pytest

from nncf.parameters import CompressWeightsMode
from nncf.quantization.algorithms.weight_compression.config import WeightCompressionConfig
from nncf.quantization.algorithms.weight_compression.weight_lowering import get_integer_quantization_error
from nncf.quantization.algorithms.weight_compression.weight_lowering import integer_quantize_dequantize_weight
from nncf.tensor import Tensor
from nncf.tensor.definitions import TensorDataType


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize(
    "shape,reduction_axes",
    [
        ((4, 8), (1,)),
        ((2, 4, 8), (2,)),
        ((2, 4, 8), (1,)),
        ((2, 3, 4, 8), (3,)),
    ],
)
@pytest.mark.parametrize("mode", [CompressWeightsMode.INT8_SYM, CompressWeightsMode.INT8_ASYM])
def test_get_integer_quantization_error_frobenius_nd(backend, shape, reduction_axes, mode):
    rng = np.random.default_rng(42)
    arr = rng.standard_normal(shape).astype(np.float32)
    if backend == "torch":
        torch = pytest.importorskip("torch")
        weight = Tensor(torch.from_numpy(arr))
    else:
        weight = Tensor(arr)
    config = WeightCompressionConfig(mode=mode)

    actual = get_integer_quantization_error(weight, reduction_axes, config, reduction="frobenius")

    weight_f32 = weight.astype(TensorDataType.float32)
    decompressed = integer_quantize_dequantize_weight(weight_f32, config, reduction_axes).reshape(weight.shape)
    diff = (decompressed.as_numpy_tensor().data - arr).reshape(-1)
    expected = float(np.sqrt(np.sum(diff**2)))

    assert np.isfinite(actual)
    assert np.isclose(actual, expected, rtol=1e-5, atol=1e-6)
