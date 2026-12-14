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
from abc import abstractmethod

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import BatchNorm2d
from torch.nn import Dropout
from torch.nn import Parameter
from torchvision.models.swin_transformer import PatchMergingV2
from torchvision.models.swin_transformer import SwinTransformer
from torchvision.models.swin_transformer import SwinTransformerBlockV2
from torchvision.transforms.functional import normalize

from tests.torch.helpers import create_bn
from tests.torch.helpers import create_conv
from tests.torch.helpers import create_depthwise_conv


class ModelWithDummyParameter(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy_param = Parameter(torch.zeros(1))

    @abstractmethod
    def forward(self, x):
        pass


class ManyNonEvalModules(ModelWithDummyParameter):
    class AuxBranch(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(1, 1)
            self.weight = Parameter(torch.ones([1, 1]))

        def forward(self, x):
            x = F.linear(x, self.weight)
            x = self.linear(x)
            x = F.relu(x)
            return x

    class CustomWeightModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = Parameter(torch.ones([1, 1]))

        def forward(self, x):
            x = F.linear(x, self.weight)
            return x

    class ModuleWithMixedModules(nn.Module):
        def __init__(self):
            super().__init__()
            self.custom = ManyNonEvalModules.CustomWeightModule()
            self.not_called_linear = nn.Linear(1, 1)
            self.called_linear = nn.Linear(1, 1)

        def forward(self, x):
            x = Dropout(p=0.2)(x)
            x = self.custom(x)
            x = Dropout(p=0.2)(x)
            x = self.called_linear(x)
            return x

    def __init__(self):
        super().__init__()
        self.aux_branch = self.AuxBranch()
        self.mixed_modules = self.ModuleWithMixedModules()
        self.avg_pool = nn.AvgPool2d(1)

    def forward(self, x):
        x = self.avg_pool(x)
        if self.training:
            aux = self.aux_branch(x)
        x = self.mixed_modules(x)
        return (x, aux) if self.training else x


class PoolUnPool(ModelWithDummyParameter):
    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool3d(3, stride=2, return_indices=True)
        self.unpool = nn.MaxUnpool3d(3, stride=2)

    def forward(self, x):
        output, indices = self.pool(x)
        return self.unpool(output, indices)


class ArangeModel(ModelWithDummyParameter):
    def forward(self, dummy_x):
        return torch.arange(0, dummy_x.size(0), dtype=torch.int64)


class TransposeModel(ModelWithDummyParameter):
    def forward(self, x):
        o1 = x.transpose(dim0=0, dim1=0)
        o2 = x.permute(dims=[0])
        return o1, o2


class GatherModel(ModelWithDummyParameter):
    def forward(self, x):
        index = torch.zeros(1, dtype=torch.int64).to(x.device)
        o1 = torch.where(self.dummy_param > 0, x, self.dummy_param)
        o2 = torch.index_select(x, dim=0, index=index)
        o3 = x.index_select(dim=0, index=index)
        o4 = x[0]
        return o1, o2, o3, o4


class MaskedFillModel(ModelWithDummyParameter):
    def forward(self, x):
        o1 = x.masked_fill_(self.dummy_param > 0, 1.0)
        o2 = x.masked_fill(self.dummy_param > 0, 1.0)
        return o1, o2


class ReshapeModel(ModelWithDummyParameter):
    def forward(self, x):
        torch.squeeze(x)
        torch.unsqueeze(x, dim=0)
        torch.flatten(x)
        return x.reshape([1]), x.squeeze(), x.flatten(), x.unsqueeze(dim=0), x.view([1])


class MultiBranchesModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_a = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=3, padding=1, groups=3)
        self.max_pool_b = nn.MaxPool2d(kernel_size=3)
        self.conv_b = nn.Conv2d(in_channels=3, out_channels=1, kernel_size=5, padding=3)
        self.conv_c = nn.Conv2d(in_channels=3, out_channels=1, kernel_size=3, padding=3)
        self.conv_d = nn.Conv2d(in_channels=3, out_channels=1, kernel_size=3, padding=0)

    def forward(self, x):
        x = nn.ReLU()(x)
        xa = self.conv_a(x)
        xb = self.conv_b(self.max_pool_b(x))
        xc = self.conv_c(x)
        xd = self.conv_d(x)
        return xa, xb, xc, xd


class TopKModel(nn.Module):
    INPUT_SHAPE = (1, 10)

    def forward(self, x):
        values, indices = torch.topk(x, k=5, dim=-1)
        return values, indices


class PartlyNonDifferentialOutputsModel(nn.Module):
    def __init__(self, input_size=None):
        super().__init__()
        self.input_size = [1, 1, 4, 4] if input_size is None else input_size
        self.conv1 = torch.nn.Conv2d(in_channels=self.input_size[1], out_channels=1, kernel_size=3)
        self.conv2_1 = torch.nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3)
        self.conv2_2 = torch.nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3)

    def forward(self, x):
        # first and seconds outputs with requires_grad=True
        # third output with requires_grad = False
        xa = self.conv1(x)
        xb = self.conv2_1(xa)
        with torch.no_grad():
            xc = self.conv2_2(xa)
        return xa, xb, xc


class ContainersOutputsModel(nn.Module):
    def __init__(self, input_size=None):
        super().__init__()
        self.input_size = [1, 1, 4, 4] if input_size is None else input_size
        self.conv1 = torch.nn.Conv2d(in_channels=self.input_size[1], out_channels=1, kernel_size=3)
        self.conv2_1 = torch.nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3)
        self.conv2_2 = torch.nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3)

    def forward(self, x):
        xa = self.conv1(x)
        xb = self.conv2_1(xa)
        xc = self.conv2_2(xa)
        return {"xa": xa, "xb_and_xc": (xb, xc)}


class EmbeddingSumModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(10, 10)
        self.embeddingbag = nn.EmbeddingBag(10, 10)

    def forward(self, x):
        y1 = self.embedding(x)
        y2 = self.embeddingbag(x)
        return y1 + y2


class EmbeddingCatLinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding1 = nn.Embedding(10, 10)
        self.embedding2 = nn.Embedding(10, 10)
        self.linear = nn.Linear(10, 1)

    def forward(self, x):
        y1 = self.embedding1(x)
        y2 = self.embedding2(x)
        z = torch.cat([y1, y2])
        return self.linear(z)


class MultiOutputSameTensorModel(torch.nn.Module):
    def forward(self, x):
        return x, x * x, x


#       fq_2
#        \
# fq_2 - conv_1 - fq_6
#                   \
#        fq_4       add
#         \         /
# fq_4 - conv_2 - fq_6
#
class AddTwoConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = create_conv(1, 2, 2, -1, -2)
        self.conv2 = create_conv(1, 2, 2, -1, -2)

    def forward(self, x):
        return self.conv1(x) + self.conv2(x)


class MatMulDivConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = create_conv(1, 2, 2, 2)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        z = torch.matmul(x, y) / 2
        return self.conv(z)


class MMDivConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = create_conv(1, 1, 1, 2)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        z = torch.mm(x, y) / 2
        z = z.unsqueeze(0)
        z = z.unsqueeze(0)
        return self.conv(z)


class ConvRelu6HSwishHSigmoid(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = create_conv(1, 2, 2, 2)
        self.conv2 = create_conv(2, 2, 2, 2)
        self.relu6 = torch.nn.ReLU6()

    def _hswish(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.relu6(x + 3) / 6

    def _hsigmoid(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu6(x + 3) / 6

    def forward(self, x: torch.Tensor):
        z = self.conv1(x)
        z = self._hswish(z)
        z = self.conv2(z)
        z = self._hsigmoid(z)
        return z


class ConvGeluGetItem(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(6, 8)
        self.dp = nn.Dropout()
        self.conv1 = nn.Conv1d(8, 8, kernel_size=3, padding=2)

    def forward(self, x):
        x = self.fc1(x)
        x = self.dp(x)
        x1 = x.transpose(2, 1)
        x1 = self.conv1(x1)
        x1 = F.gelu(x1[:, :, :-2])

        return x + x1.transpose(2, 1)


class ConvBNLeakyReLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = create_conv(1, 2, 2, 2)
        self.bn = BatchNorm2d(2)

    def forward(self, x: torch.Tensor):
        z = self.conv(x)
        z = self.bn(z)
        z = torch.nn.functional.leaky_relu(z)
        return z


class FC_ConstMul(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(6, 6)
        self.dp = nn.Dropout()

    def forward(self, x):
        x = self.dp(x)
        x1 = self.fc1(x)
        x1 = x1 * 2
        return x + x1


class Baddbmm(torch.nn.Module):
    def forward(self, x, y, z):
        return torch.baddbmm(x, y, z)


class ScaledDotProductModel(nn.Module):
    EMBED_DIM = 4
    INPUT_SIZES = [2, 1, EMBED_DIM]

    def forward(self, x):
        shape = x.shape
        x = x.view(-1).view(shape)
        return nn.functional.scaled_dot_product_attention(x, x, x)


class MHA_single_input(torch.nn.Module):
    EMBED_DIM = 4
    INPUT_SIZES = [2, 1, EMBED_DIM]

    def __init__(self):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=self.EMBED_DIM, num_heads=2)

    def forward(self, x):
        return self.mha(x, x, x)


class OrdinaryModelWithRecurrentInName(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = create_conv(1, 1, 1)

    def forward(self, x):
        quantize_agnostic = x[:2]
        return self.conv(quantize_agnostic)


class ShiftScaleParametrized(torch.nn.Module):
    NUM_CHANNELS = 3
    INPUT_SIZES = [1, NUM_CHANNELS, 2, 2]

    def __init__(self, is_single_input: bool, use_normalize: bool):
        super().__init__()
        self.conv = create_conv(self.NUM_CHANNELS, 1, 1)
        self.is_single_input = is_single_input
        self.use_normalize = use_normalize

    @classmethod
    def get_name(cls, is_single_input: bool, use_normalize: bool):
        suffix_1 = "single" if is_single_input else "multi"
        suffix_2 = "__normalize" if use_normalize else ""
        return f"ShiftScale{suffix_2}__{suffix_1}_input_branch"

    def forward(self, x):
        values = [1] * self.NUM_CHANNELS
        if self.use_normalize:
            pre_proc = normalize(x, values, values, inplace=False)
        else:
            vector = torch.Tensor(values).unsqueeze(dim=0).unsqueeze(dim=2).unsqueeze(dim=3)
            pre_proc = (x - vector) / vector

        output = self.conv(pre_proc)
        if self.is_single_input:
            return output
        return output, self.conv(x)


class ModelForGraphBuildingTestWithConcat(nn.Module):
    INPUT_SHAPE = (1, 1, 1, 1)

    def forward(self, x):
        outputs = []
        outputs.append(torch.stack([x, x]))
        outputs.append(torch.stack(tensors=[x, x, x]))
        outputs.append(torch.stack([x, x, x, x], dim=3))
        outputs.append(torch.stack(tensors=[x, x, x, x, x], dim=2))
        outputs.append(torch.cat([x, x]))
        outputs.append(torch.cat(tensors=[x, x, x]))
        outputs.append(torch.cat([x, x, x, x], dim=3))
        outputs.append(torch.cat(tensors=[x, x, x, x, x], dim=2))
        return outputs


class ModelWithPermute(nn.Module):
    def forward(self, x: torch.Tensor):
        # x.shape == [1, 10, 20, 10]
        # without kwargs
        x = x.transpose(1, 3)
        x = x.permute(3, 2, 1, 0)
        # with kwargs
        x = x.transpose(1, dim1=3)
        x = x.transpose(dim0=1, dim1=3)
        x = x.permute(dims=[3, 2, 1, 0])
        return x


class ConvolutionWithNotTensorBiasModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._conv_w = nn.Parameter(torch.ones((1, 1, 1, 1)))

    def forward(self, x):
        w = self._conv_w + 10
        return nn.functional.conv2d(x, w)


class ConvolutionWithSeveralOutputs(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = create_conv(1, 1, 1)

    def forward(self, x):
        x = self.conv(x)
        return x, x + 2


class ConvolutionWithAllConstantInputsModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._conv_w = nn.Parameter(torch.ones((1, 1, 1, 1)))
        self._conv_i = nn.Parameter(torch.ones((1, 1, 1, 1)))

    def forward(self, x):
        w = self._conv_w + 10
        return x + nn.functional.conv2d(self._conv_i, w)


class ConvolutionWithMinModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._conv_w = nn.Parameter(torch.ones((1, 1, 1, 1)))

    def forward(self, x):
        w = self._conv_w + 10
        t = nn.functional.conv2d(x, w)
        return torch.minimum(t, torch.ones_like(t))


class MultiBranchesConnectedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_a = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=1)
        self.conv_b = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=1)
        self.conv_c = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=1)
        self.bias = torch.tensor([1])

    def forward(self, x):
        a = self.conv_a(x)
        b = self.conv_b(a)
        a += self.bias
        b += self.bias
        y = a + b
        return self.conv_c(y) + self.bias


class MultiBranchesConnectedModelWithConcat(torch.nn.Module):
    INPUT_SIZE = (1, 3, 3, 3)

    def __init__(self):
        super().__init__()
        self.conv_a = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=1)
        self.conv_b = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=1)
        self.conv_c = nn.Conv2d(in_channels=9, out_channels=3, kernel_size=1)
        self.const = nn.Parameter(torch.ones(self.INPUT_SIZE))
        self.bias = torch.tensor([1])

    def forward(self, x):
        a = self.conv_a(x)
        b = self.conv_b(a)
        a += self.bias
        b += self.bias
        y = torch.cat([a, b, self.const], dim=1)
        return self.conv_c(y) + self.bias


class LinearPTQParamsTestModel(nn.Module):
    INPUT_SIZE = None

    def __init__(self):
        super().__init__()
        self.conv1 = create_conv(3, 3, 1)
        self.bn1 = create_bn(3)
        self.relu = nn.ReLU()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv2 = create_conv(3, 1, 1)
        self.bn2 = create_bn(1)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.bn1(x)
        x = self.avg_pool(x)
        x = self.relu(self.conv2(x))
        x = self.bn2(x)
        return x


class ConstantFoldingTestModel(nn.Module):
    INPUT_SIZE = (1, 3, 3, 3)

    def __init__(self):
        super().__init__()
        self.linear_act = nn.Linear(3, 3)
        self.linear_act.weight.data = 2 * torch.ones((3, 3))

        self.linear_w = nn.Linear(3, 3)
        self.linear_w.weight.data = 3 * torch.ones((3, 3))

        self.param = nn.Parameter(4 * torch.ones((3, 3)))

    def forward(self, x, dummy_disconnected_input):
        y = self.linear_w(self.param)
        # Inplace relu to check
        # that inplace operations are
        # removed as well
        y = torch.relu_(y)
        y += 10
        x = self.linear_act(x)
        return x + y


class ScalarCloneTestModel(nn.Module):
    INPUT_SIZE = (1, 3, 3, 3)

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 3)

    def forward(self, x: torch.Tensor):
        # Emulating part of the torchvision SWIN masks generation impelemntation
        y = x.new_zeros((3, 3))
        # Explicit tensors are required: since torch 2.15 python scalars are not lifted as CPU constants
        y[1, :] = torch.tensor(2.0)
        y[2, :] = torch.tensor(3.0)
        return self.linear(x) + y


class ShortTransformer(torch.nn.Module):
    def __init__(self, in_features, num_embeddings, share_weights=False):
        super().__init__()
        self.wte = torch.nn.Embedding(num_embeddings, in_features)
        self.linear = torch.nn.Linear(in_features, in_features)
        self.lm_head = torch.nn.Linear(in_features, num_embeddings)

        if share_weights:
            self.lm_head.weight = self.wte.weight

    def forward(self, input_ids):
        x = self.wte(input_ids)
        x = self.linear(x)
        res = self.lm_head(x)
        return res


class LinearModel(torch.nn.Module):
    def __init__(self, weight: torch.Tensor = torch.ones(size=(256, 256), dtype=torch.float32)):
        super().__init__()
        self.linear = torch.nn.Linear(weight.shape[0], weight.shape[1], False)
        self.linear.weight = torch.nn.Parameter(weight)

    def forward(self, input):
        return self.linear(input)


class GroupedMatMulModel(torch.nn.Module):
    NUM_GROUPS = 2
    C_IN = 8
    C_OUT = 16
    NUM_TOKENS = 6
    INPUT_SHAPE = (NUM_TOKENS, C_IN)
    INPUT_DTYPE = torch.bfloat16

    def __init__(self, transposed_weight: bool = False):
        super().__init__()
        self.transposed_weight = transposed_weight
        shape = (
            (self.NUM_GROUPS, self.C_OUT, self.C_IN) if transposed_weight else (self.NUM_GROUPS, self.C_IN, self.C_OUT)
        )
        weight = torch.arange(1, self.NUM_GROUPS * self.C_IN * self.C_OUT + 1, dtype=self.INPUT_DTYPE)
        self.weight = torch.nn.Parameter(weight.reshape(shape))
        self.register_buffer("offs", torch.tensor([self.NUM_TOKENS // 2, self.NUM_TOKENS], dtype=torch.int32))

    def forward(self, x):
        weight = self.weight.transpose(-2, -1) if self.transposed_weight else self.weight
        return torch._grouped_mm(x, weight, offs=self.offs)


class YOLO11N_SDPABlock(torch.nn.Module):
    INPUT_SIZE = (1, 2, 4)

    def __init__(self):
        super().__init__()
        self.kqv = nn.Linear(4, 12, bias=False)
        self.fc = nn.Linear

    def forward(self, x):
        x = self.kqv(x)
        k = x[:, :, :4]
        q = x[:, :, 4:8]
        v = x[:, :, 8:]
        kq = torch.matmul(k, torch.transpose(q, 1, 2))
        kq /= 2**-2
        kq = torch.softmax(kq, -1)
        return torch.matmul(torch.transpose(kq, 1, 2), v)


class ConcatSDPABlock(torch.nn.Module):
    Q_INPUT_SHAPE = [2, 10, 6]
    KV_INPUT_SHAPE = [2, 10, 12]

    def __init__(self):
        super().__init__()

    def forward(self, x, y, z, w):
        concatenated_input = torch.cat((x, y), dim=-1)
        query = concatenated_input
        key = z
        value = w
        attn_output = torch.nn.functional.scaled_dot_product_attention(query, key, value)

        return attn_output


class SimpleConcatModel(torch.nn.Module):
    INPUT_SHAPE = (1, 3, 3, 3)

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 1, 1, bias=False)
        self.conv.weight.data = 0.5 * torch.ones_like(self.conv.weight.data)

        self.conv1 = torch.nn.Conv2d(3, 1, 1, bias=False)
        self.conv1.weight.data = 0.33 * torch.ones_like(self.conv1.weight.data)

        self.conv2 = torch.nn.Conv2d(2, 1, 1, bias=False)
        self.conv2.weight.data = 0.25 * torch.ones_like(self.conv2.weight.data)

    def forward(self, x):
        a = self.conv(x)
        b = self.conv1(x)
        c = torch.cat([a, b], dim=1)
        return self.conv2(c)


class ConcatModelWithTwoOutputs(SimpleConcatModel):
    def forward(self, x):
        a = self.conv(x)
        b = self.conv1(x)
        c = torch.cat([a, b], dim=1)
        return self.conv2(c), a


class ConcatSameTensorModel(nn.Module):
    INPUT_SHAPE = (1, 3, 3, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, x, x], dim=1)


class SplitCatModel(nn.Module):
    INPUT_SHAPE = (1, 9, 3, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        chunks = torch.split(x, 3, dim=1)
        return torch.cat(list(chunks), dim=1)


class SplitBlockModel(nn.Module):
    r"""
    Like the YOLO C2f split block, with a weighted op on a single branch only.
    conv -> chunk -> conv -> cat
               \_____________/
    """

    INPUT_SHAPE = (1, 4, 8, 8)

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(4, 4, 1, bias=False)
        self.conv2 = nn.Conv2d(2, 2, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(x)
        a, b = y.chunk(2, dim=1)
        return torch.cat([self.conv2(a), b], dim=1)


class ConvReluBranchModel(nn.Module):
    INPUT_SHAPE = (1, 3, 3, 3)

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 1)
        self.conv_a = nn.Conv2d(3, 3, 1)
        self.conv_b = nn.Conv2d(3, 3, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = torch.relu(self.conv(x))
        return self.conv_a(y), self.conv_b(y)


class OneDepthwiseConvModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.depthwise_conv = create_depthwise_conv(3, 1, 1, 1)

    def forward(self, x):
        # input_shape = [1, 3, 32, 32]
        return self.depthwise_conv(x)


class SwinV2SingleBlock(nn.Module):
    """Minimal Swin Transformer V2 model with a single block for testing."""

    INPUT_SHAPE = (1, 3, 224, 224)

    def __init__(self):
        super().__init__()
        self.model = SwinTransformer(
            patch_size=[4, 4],
            embed_dim=96,
            depths=[1, 1, 1, 1],
            num_heads=[3, 6, 12, 24],
            window_size=[8, 8],
            stochastic_depth_prob=0.2,
            num_classes=10,
            block=SwinTransformerBlockV2,
            downsample_layer=PatchMergingV2,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
