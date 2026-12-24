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

import onnx
import pytest
import torch

import nncf
from tests.onnx.quantization.common import get_random_dataset_for_test

TEST_OPSETS = [7, 10, 13]  # NON SUPPORTED  # PER-TENSOR ONLY  # FULLY SUPPORTED


@pytest.mark.parametrize("opset_version", TEST_OPSETS)
def test_model_opset_version(tmp_path, opset_version):
    model = torch.nn.Conv2d(3, 8, 3).eval()
    x = torch.randn(1, 3, 8, 8)
    torch.onnx.export(model, x, tmp_path / "model.onnx", opset_version=opset_version, dynamo=True)

    model = onnx.load_model(tmp_path / "model.onnx")
    assert model.opset_import[0].version == opset_version
    dataset = get_random_dataset_for_test(model, False)
    if opset_version == 7:
        with pytest.raises(Exception):
            _ = nncf.quantize(model, dataset, subset_size=1)
        return
    quantized_model = nncf.quantize(model, dataset, subset_size=1)
    if opset_version == 10:
        nodes_with_axis = []
        for node in filter(
            lambda node: node.op_type in ["QuantizeLinear", "DequantizeLinear"], quantized_model.graph.node
        ):
            for attr in node.attribute:
                if attr.HasField("name") and "axis" in attr.name:
                    nodes_with_axis.append(node)
        assert not nodes_with_axis
    if opset_version == 13:
        nodes_with_axis = []
        for node in filter(
            lambda node: node.op_type in ["QuantizeLinear", "DequantizeLinear"], quantized_model.graph.node
        ):
            for attr in node.attribute:
                if attr.HasField("name") and "axis" in attr.name:
                    nodes_with_axis.append(node)
        assert nodes_with_axis
