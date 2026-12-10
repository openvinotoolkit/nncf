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

import pytest
import torch
from torchao.quantization.pt2e import move_exported_model_to_eval
from torchao.quantization.pt2e import move_exported_model_to_train
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e
from torchao.quantization.pt2e.quantizer.x86_inductor_quantizer import X86InductorQuantizer
from torchao.quantization.pt2e.quantizer.x86_inductor_quantizer import get_default_x86_inductor_quantization_config

import nncf
from nncf.experimental.torch.fx import quantize_qat_pt2e


class _ConvBNRelu(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 3, padding=1)
        self.bn = torch.nn.BatchNorm2d(4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.bn(self.conv(x)))


def _export_conv_bn_relu() -> tuple[torch.fx.GraphModule, torch.Tensor]:
    model = _ConvBNRelu().eval()
    example_input = torch.randn(2, 3, 8, 8)
    exported = torch.export.export(model, (example_input,)).module()
    return exported, example_input


def _make_qat_quantizer() -> X86InductorQuantizer:
    return X86InductorQuantizer().set_global(get_default_x86_inductor_quantization_config(is_qat=True))


def test_quantize_qat_pt2e_prepare_and_train_convert():
    gm, example_input = _export_conv_bn_relu()
    orig_nodes = [n.name for n in gm.graph.nodes]

    quantizer = _make_qat_quantizer()
    dataset = nncf.Dataset([example_input, torch.randn_like(example_input)])
    qat_model = quantize_qat_pt2e(
        gm,
        quantizer,
        calibration_dataset=dataset,
        subset_size=1,
        do_copy=True,
    )

    # do_copy=True leaves the original GraphModule unmodified
    assert [n.name for n in gm.graph.nodes] == orig_nodes

    # FakeQuantize observers are inserted and calibrated
    fq_modules = [m for m in qat_model.modules() if hasattr(m, "scale") and hasattr(m, "zero_point")]
    assert len(fq_modules) > 0

    # QAT training step updates gradients on trainable parameters
    move_exported_model_to_train(qat_model)
    optimizer = torch.optim.SGD(qat_model.parameters(), lr=1e-2)
    out = qat_model(example_input)
    out.sum().backward()
    assert any(p.grad is not None for p in qat_model.parameters())
    optimizer.step()

    # Conversion to Q/DQ succeeds after QAT
    move_exported_model_to_eval(qat_model)
    converted = convert_pt2e(qat_model)
    q_targets = [
        n.target for n in converted.graph.nodes if n.op == "call_function" and "quantized_decomposed" in str(n.target)
    ]
    assert len(q_targets) > 0


def test_quantize_qat_pt2e_without_dataset():
    gm, _ = _export_conv_bn_relu()
    quantizer = _make_qat_quantizer()
    qat_model = quantize_qat_pt2e(gm, quantizer)
    assert any(n.op == "call_module" and "activation_post_process" in str(n.target) for n in qat_model.graph.nodes)


def test_quantize_qat_pt2e_invalid_subset_size():
    gm, _ = _export_conv_bn_relu()
    quantizer = _make_qat_quantizer()
    with pytest.raises(nncf.ValidationError, match="Subset size must be positive"):
        quantize_qat_pt2e(gm, quantizer, subset_size=0)
