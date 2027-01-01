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
import torch

from nncf.tensor import Tensor
from nncf.tensor.definitions import TensorBackend
from nncf.tensor.definitions import TensorDeviceType
from tests.cross_fw.test_templates.template_test_nncf_tensor_vs_numpy import TemplateTestNNCFTensorVsNumpy


def test_lazy_tensor_backend_registration() -> None:
    """Check Torch registration in a fresh interpreter, before other tests load the backend."""
    script = """
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from nncf.tensor import Tensor
from nncf.tensor.definitions import TensorBackend
from nncf.tensor.functions import io, linalg

assert "torch" not in sys.modules
import torch

tensor = Tensor(torch.nn.Parameter(torch.eye(2)))
assert "nncf.tensor.functions.torch_io" not in sys.modules
with TemporaryDirectory() as folder:
    path = Path(folder) / "tensor.safetensors"
    io.save_file({"tensor": tensor}, path)
    assert "nncf.tensor.functions.torch_numeric" not in sys.modules
    assert tensor.backend == TensorBackend.torch
    assert tensor.size == 4
    loaded = io.load_file(path, backend=TensorBackend.torch)
    assert torch.equal(loaded["tensor"].data, tensor.data)
assert "nncf.tensor.functions.torch_linalg" not in sys.modules
assert torch.equal(linalg.inv(tensor).data, tensor.data)
assert "openvino" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)


class TestPTNNCFTensorVsNumpy(TemplateTestNNCFTensorVsNumpy):
    @staticmethod
    def to_tensor(x: np.ndarray) -> torch.Tensor:
        return torch.tensor(x)

    @staticmethod
    def backend() -> TensorBackend:
        return TensorBackend.torch

    @staticmethod
    def device() -> TensorDeviceType:
        return TensorDeviceType.CPU


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Skipping for CPU-only setups")
class TestCudaPTNNCFTensorVsNumpy(TemplateTestNNCFTensorVsNumpy):
    @staticmethod
    def to_tensor(x: np.ndarray) -> torch.Tensor:
        return torch.tensor(x).cuda()

    @staticmethod
    def backend() -> TensorBackend:
        return TensorBackend.torch

    @staticmethod
    def device() -> TensorDeviceType:
        return TensorDeviceType.GPU

    def test_device(self) -> None:
        tensor = Tensor(self.to_tensor(np.array([1])))
        assert tensor.device == TensorDeviceType.GPU
