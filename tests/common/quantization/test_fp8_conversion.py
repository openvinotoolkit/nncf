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

from nncf.quantization.algorithms.weight_compression.fp8_conversion import fp32_to_fp8e4m3
from nncf.tensor import Tensor


@pytest.mark.parametrize(
    ("values", "ref"),
    [
        # Exactly representable values
        ([0.0, 1.0, -1.75, 448.0], [0.0, 1.0, -1.75, 448.0]),
        # Exact ties are rounded to the even mantissa
        ([76.0, 84.0, -168.0], [80.0, 80.0, -160.0]),
        # Values which become a tie after rounding to float16 are rounded to the nearest float8 value
        ([75.99, 84.01, -168.01], [72.0, 88.0, -176.0]),
        ([0.5936, 0.2968, 0.1484], [0.5625, 0.28125, 0.140625]),
        ([-0.6564, -0.2968, -0.1484], [-0.6875, -0.28125, -0.140625]),
        # Subnormal values
        ([0.001953125, 0.003, -0.00098], [0.001953125, 0.00390625, -0.001953125]),
    ],
)
def test_fp32_to_fp8e4m3(values: list[float], ref: list[float]) -> None:
    result = fp32_to_fp8e4m3(Tensor(np.array(values, dtype=np.float32)))
    assert result.data.dtype == np.float32
    np.testing.assert_array_equal(result.data, np.array(ref, dtype=np.float32))
