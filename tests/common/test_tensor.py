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

import subprocess
import sys

import numpy as np
import pytest

import nncf
from nncf.common.utils.backend import BackendType
from nncf.tensor import Tensor
from nncf.tensor.definitions import TensorBackend
from nncf.tensor.definitions import TensorDeviceType
from nncf.tensor.tensor import get_tensor_backend
from nncf.tensor.tensor import unwrap_index
from nncf.tensor.tensor import unwrap_tensor_data
from tests.cross_fw.test_templates.template_test_nncf_tensor_vs_numpy import TemplateTestNNCFTensorVsNumpy


def test_lazy_tensor_backend_registration() -> None:
    """Use a fresh interpreter because test collection can register tensor implementations."""
    script = """
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from nncf.tensor import Tensor
from nncf.tensor.definitions import TensorBackend
from nncf.tensor.functions import io, linalg

assert "nncf.tensor.functions.numpy_io" not in sys.modules
assert "nncf.tensor.functions.numpy_numeric" not in sys.modules
assert "nncf.tensor.functions.numpy_linalg" not in sys.modules
tensor = Tensor(np.eye(2))
with TemporaryDirectory() as folder:
    path = Path(folder) / "tensor.safetensors"
    io.save_file({"tensor": tensor}, path)
    assert path.is_file()
assert "nncf.tensor.functions.numpy_numeric" not in sys.modules
assert Tensor(np.float32(1)).backend == TensorBackend.numpy
assert tensor.backend == TensorBackend.numpy
assert "nncf.tensor.functions.numpy_linalg" not in sys.modules
assert np.array_equal(linalg.inv(tensor).data, tensor.data)
assert "torch" not in sys.modules
assert "openvino" not in sys.modules

if find_spec("torch") is not None:
    import torch

    assert "nncf.tensor.functions.torch_numeric" not in sys.modules
    tensor = Tensor(torch.nn.Parameter(torch.eye(2)))
    assert tensor.backend == TensorBackend.torch
    assert tensor.size == 4
    assert "nncf.tensor.functions.torch_linalg" not in sys.modules
    assert torch.equal(linalg.inv(tensor).data, tensor.data)
    assert "nncf.tensor.functions.torch_io" not in sys.modules
    with TemporaryDirectory() as folder:
        path = Path(folder) / "tensor.safetensors"
        io.save_file({"tensor": tensor}, path)
        assert path.is_file()
    assert "openvino" not in sys.modules

if find_spec("openvino") is not None:
    import openvino as ov

    assert "nncf.tensor.functions.openvino_numeric" not in sys.modules
    assert Tensor(ov.Tensor(np.ones(2))).backend == TensorBackend.ov
"""
    subprocess.run([sys.executable, "-c", script], check=True)


class TestNPNNCFTensorVsNumpy(TemplateTestNNCFTensorVsNumpy):
    @staticmethod
    def to_tensor(x: np.ndarray) -> np.ndarray:
        return x

    @staticmethod
    def backend() -> TensorBackend:
        return TensorBackend.numpy

    @staticmethod
    def device() -> TensorDeviceType:
        return TensorDeviceType.CPU


def test_unwrap_tensor_data() -> None:
    data = np.array([1, 2])
    assert unwrap_tensor_data(Tensor(data)) is data
    assert unwrap_tensor_data(data) is data
    assert unwrap_tensor_data(1) == 1
    assert unwrap_tensor_data(None) is None


def test_unwrap_index() -> None:
    data = np.array([1, 2])
    index_slice = slice(0, 1)

    assert unwrap_index(Tensor(data)) is data
    assert unwrap_index(1) == 1
    assert unwrap_index(index_slice) is index_slice

    res = unwrap_index((Tensor(data), 1, index_slice, None, ...))
    assert isinstance(res, tuple)
    assert res[0] is data
    assert res[1:] == (1, index_slice, None, ...)


@pytest.mark.parametrize(
    "backend, ref",
    (
        (BackendType.OPENVINO, TensorBackend.numpy),
        (BackendType.ONNX, TensorBackend.numpy),
        (BackendType.TORCH, TensorBackend.torch),
        (BackendType.TORCH_FX, TensorBackend.torch),
    ),
)
def test_get_tensor_backend(backend: BackendType, ref: TensorBackend) -> None:
    assert get_tensor_backend(backend) == ref


def test_get_tensor_backend_covers_all_backends() -> None:
    for backend in BackendType:
        assert isinstance(get_tensor_backend(backend), TensorBackend)


def test_get_tensor_backend_unsupported() -> None:
    with pytest.raises(nncf.ValidationError, match="Unsupported backend type"):
        get_tensor_backend("unsupported")
