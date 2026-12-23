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
import openvino as ov
import openvino.opset13 as opset
import pytest

import nncf.openvino.optimized_functions as opt_fns
import nncf.tensor.functions as fns
from nncf.tensor import Tensor
from nncf.tensor import TensorDataType
from nncf.tensor.definitions import TensorBackend
from nncf.tensor.definitions import TensorDeviceType
from nncf.tensor.functions.numpy_numeric import DTYPE_MAP as DTYPE_MAP_NP
from nncf.tensor.functions.openvino_numeric import DTYPE_MAP as DTYPE_MAP_OV


def _cast_values(dtype: TensorDataType) -> np.ndarray:
    if dtype == TensorDataType.nf4:
        values = np.array([-1, 0, 1], dtype=np.float32)
    elif dtype == TensorDataType.f8e8m0:
        values = np.array([0.25, 0.5, 1, 2, 4], dtype=np.float32)
    elif dtype == TensorDataType.f4e2m1 or dtype.is_float():
        values = np.array([-6, -1.5, -0.5, 0, 0.5, 1.5, 6], dtype=np.float32)
    elif DTYPE_MAP_OV[dtype].is_signed():
        values = np.arange(-8, 8, dtype=np.int8)
    else:
        values = np.arange(2 ** min(6, DTYPE_MAP_OV[dtype].get_bitwidth()), dtype=np.uint8)
    return np.resize(values, (5, 13))


class TestOVNNCFTensorOperators:
    @staticmethod
    def to_tensor(x, backend=TensorBackend.ov, dtype=TensorDataType.float32):
        no_numpy_support_dtypes = [
            TensorDataType.bfloat16,
            TensorDataType.uint4,
            TensorDataType.int4,
            TensorDataType.nf4,
            TensorDataType.f8e5m2,
            TensorDataType.f8e4m3,
        ]

        if backend == TensorBackend.ov:
            if dtype in no_numpy_support_dtypes:
                ov_const = opset.constant(x, dtype=DTYPE_MAP_OV[dtype])
                return ov.Tensor(ov_const.data, ov_const.data.shape, DTYPE_MAP_OV[dtype])
            return ov.Tensor(np.array(x, dtype=DTYPE_MAP_NP[dtype]))
        if backend == TensorBackend.numpy:
            if dtype in no_numpy_support_dtypes:
                msg = f"Can't create NumPY tensor in dtype {dtype}"
                raise ValueError(msg)
            return np.array(x, dtype=DTYPE_MAP_NP[dtype])
        msg = "Unsupported backend"
        raise ValueError(msg)

    @staticmethod
    def backend() -> TensorBackend:
        return TensorBackend.ov

    def test_property_backend(self):
        tensor_a = Tensor(self.to_tensor([1, 2]))
        assert tensor_a.backend == self.backend()

    def test_device(self):
        tensor = Tensor(self.to_tensor([1]))
        assert tensor.device == TensorDeviceType.CPU

    def test_size(self):
        tensor = Tensor(self.to_tensor([1, 1]))
        res = tensor.size
        assert res == 2

    def test_astype(self):
        tensor = Tensor(self.to_tensor([1]))
        res = tensor.astype(TensorDataType.int8)
        assert isinstance(res, Tensor)
        assert res.dtype == TensorDataType.int8
        assert res.device == tensor.device

    @pytest.mark.parametrize("dtype", list(TensorDataType))
    def test_astype_round_trip(self, dtype: TensorDataType) -> None:
        values = _cast_values(dtype)
        converted = Tensor(ov.Tensor(values)).astype(dtype)
        assert converted.dtype == dtype
        assert converted.shape == values.shape
        assert dtype.itemsize() == DTYPE_MAP_OV[dtype].get_bitwidth()
        assert converted.data.byte_size == (values.size * dtype.itemsize() + 7) // 8
        unpacked = converted.as_numpy_tensor()
        expected_dtype = {
            TensorDataType.int4: TensorDataType.int8,
            TensorDataType.uint4: TensorDataType.uint8,
            TensorDataType.uint6: TensorDataType.uint8,
        }.get(dtype, dtype if dtype in DTYPE_MAP_NP else TensorDataType.float32)
        assert unpacked.dtype == expected_dtype
        np.testing.assert_array_equal(unpacked.data, values)

    @pytest.mark.parametrize("dtype", list(TensorDataType))
    def test_optimized_astype(self, dtype: TensorDataType) -> None:
        values = _cast_values(dtype)
        converted = opt_fns.astype(Tensor(values), dtype)
        assert converted.dtype == dtype
        assert converted.shape == values.shape
        unpacked = opt_fns.astype(converted, TensorDataType.float16)
        assert unpacked.dtype == TensorDataType.float16
        np.testing.assert_array_equal(unpacked.as_numpy_tensor().data, values)

    def test_fn_astype(self):
        tensor = Tensor(self.to_tensor([1]))
        res = fns.astype(tensor, TensorDataType.int8)
        assert isinstance(res, Tensor)
        assert res.dtype == TensorDataType.int8

    def test_reshape(self):
        tensor = Tensor(self.to_tensor([1, 1]))
        res = tensor.reshape((1, 2))
        assert tensor.shape == (2,)
        assert res.shape == (1, 2)
        assert res.device == tensor.device

    @pytest.mark.parametrize("shape, ref_shape", (((1, 2), (1, 2)), ((-1, 1), (2, 1)), (-1, (2,)), (2, (2,))))
    def test_fn_reshape(self, shape, ref_shape):
        tensor = Tensor(self.to_tensor([1, 1]))
        res = fns.reshape(tensor, shape)
        assert tensor.shape == (2,)
        assert res.shape == ref_shape
        assert res.device == tensor.device

    @pytest.mark.parametrize("from_backend", [TensorBackend.numpy, TensorBackend.ov])
    def test_as_numpy_tensor(self, from_backend):
        tensor1 = Tensor(self.to_tensor([1], backend=from_backend))
        assert tensor1.backend == from_backend
        tensor2 = tensor1.as_numpy_tensor()
        assert tensor2.backend == TensorBackend.numpy
        assert tensor1.dtype == tensor2.dtype
        assert tensor1.shape == tensor2.shape
        assert tensor1.device == tensor2.device
