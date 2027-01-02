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

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from nncf.common.tensor_statistics.statistics import WCTensorStatistic
from nncf.parameters import CompressWeightsMode
from nncf.quantization.algorithms.weight_compression.awq import AWQ
from nncf.quantization.algorithms.weight_compression.awq import FP16_MAX_VALUE
from nncf.quantization.algorithms.weight_compression.awq import FP16_OVERFLOW_MARGIN
from nncf.quantization.algorithms.weight_compression.awq import AWQCompressionInfo
from nncf.quantization.algorithms.weight_compression.config import WeightCompressionConfig
from nncf.tensor import Tensor


class _FakeAWQBackend:
    def __init__(self, weights, reduction_axes, act_ch_axis=1, act_shape=(1, 8)):
        self._weights = dict(weights)
        self._reduction_axes = dict(reduction_axes)
        self._act_ch_axis = act_ch_axis
        self._act_shape = act_shape

    def is_node_with_weights(self, node, graph):
        return node.node_name in self._weights

    def get_weight_names_and_port_ids(self, node, graph):
        return [(f"{node.node_name}_w", 1)]

    def get_weight_shape(self, node, port_id, graph):
        return self._weights[node.node_name].shape

    def get_weight(self, node, port_id, model, graph):
        return self._weights[node.node_name]

    def set_weight(self, node, port_id, model, graph, new_weight):
        self._weights[node.node_name] = new_weight

    def get_reduction_axes(self, node, port_id, graph):
        return self._reduction_axes[node.node_name]

    def get_activation_channel_axis_and_shape(self, graph, node):
        return self._act_ch_axis, self._act_shape


class _FakeModelTransformer:
    def transform(self, layout):
        return None


def _make_wc_stats(rng, n_samples, channel_dim):
    return WCTensorStatistic(
        mean_values=[Tensor(np.abs(rng.standard_normal((channel_dim,)).astype(np.float32))) for _ in range(n_samples)],
        shape_values=[(1, channel_dim)] * n_samples,
    )


@pytest.mark.parametrize(
    "merge_tb,target_tb,merge_dtype,target_dtype",
    [
        (False, True, np.float32, np.float32),
        (True, False, np.float32, np.float32),
        (False, True, np.float16, np.float32),
        (True, False, np.float32, np.float16),
        (False, False, np.float16, np.float32),
        (True, True, np.float32, np.float16),
    ],
)
def test_awq_apply_mixed_transpose_b_and_dtype_2d(merge_tb, target_tb, merge_dtype, target_dtype):
    rng = np.random.default_rng(123)
    in_dim, mid_dim, out_dim = 4, 8, 6

    w1_logical = rng.standard_normal((in_dim, mid_dim)).astype(merge_dtype)
    w2_logical = rng.standard_normal((mid_dim, out_dim)).astype(target_dtype)
    w1_arr = w1_logical.T.copy() if merge_tb else w1_logical.copy()
    w2_arr = w2_logical.T.copy() if target_tb else w2_logical.copy()

    merge_node = SimpleNamespace(node_name="merge")
    target_node = SimpleNamespace(node_name="target")
    wc_cfg = WeightCompressionConfig(mode=CompressWeightsMode.INT4_ASYM, group_size=-1)
    wp = SimpleNamespace(
        weight_name="target_w",
        node_with_weight=target_node,
        weight_port_id=1,
        reduction_axes=(1 if target_tb else 0,),
        compression_config=wc_cfg,
    )
    backend = _FakeAWQBackend(
        weights={"merge": Tensor(w1_arr), "target": Tensor(w2_arr)},
        reduction_axes={"merge": (1 if merge_tb else 0,), "target": (1 if target_tb else 0,)},
        act_ch_axis=1,
        act_shape=(1, mid_dim),
    )
    statistics = {
        "merge": _make_wc_stats(rng, 2, in_dim),
        "target": _make_wc_stats(rng, 2, mid_dim),
    }

    awq = AWQ(
        subset_size=2,
        percent_to_apply=0.5,
        alpha_min=0.0,
        alpha_max=1.0,
        steps=5,
        prefer_data_aware_scaling=True,
    )
    awq._backend_entity = backend
    awq._patterns = {}

    with (
        patch.object(awq, "_set_backend_entity"),
        patch.object(awq, "_get_awq_data", return_value={"target": AWQCompressionInfo(wp, target_node, merge_node)}),
        patch(
            "nncf.quantization.algorithms.weight_compression.awq.ModelTransformerFactory.create",
            return_value=_FakeModelTransformer(),
        ),
    ):
        awq.apply(model=object(), graph=object(), all_weight_params=[wp], statistics=statistics)

    new_w1 = backend._weights["merge"]
    new_w2 = backend._weights["target"]

    # Each weight must preserve its own original dtype.
    assert new_w1.data.dtype == merge_dtype
    assert new_w2.data.dtype == target_dtype

    # Scaling merge_node output channels and target_node input channels must preserve W1 @ W2.
    w1_out = new_w1.data.T if merge_tb else new_w1.data
    w2_out = new_w2.data.T if target_tb else new_w2.data
    expected = w1_logical.astype(np.float32) @ w2_logical.astype(np.float32)
    actual = w1_out.astype(np.float32) @ w2_out.astype(np.float32)
    atol = 1e-2 if (merge_dtype == np.float16 or target_dtype == np.float16) else 1e-5
    rtol = 1e-2 if (merge_dtype == np.float16 or target_dtype == np.float16) else 1e-5
    assert np.allclose(actual, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("merge_tb,target_tb", [(False, True), (True, False)])
def test_awq_apply_mixed_transpose_b_3d_weight_2d_act(merge_tb, target_tb):
    rng = np.random.default_rng(7)
    experts, in_dim, mid_dim, out_dim = 2, 4, 8, 6

    w1_logical = rng.standard_normal((experts, in_dim, mid_dim)).astype(np.float32)
    w2_logical = rng.standard_normal((experts, mid_dim, out_dim)).astype(np.float32)
    w1_arr = np.swapaxes(w1_logical, -1, -2).copy() if merge_tb else w1_logical.copy()
    w2_arr = np.swapaxes(w2_logical, -1, -2).copy() if target_tb else w2_logical.copy()

    merge_node = SimpleNamespace(node_name="merge")
    target_node = SimpleNamespace(node_name="target")
    wc_cfg = WeightCompressionConfig(mode=CompressWeightsMode.INT4_ASYM, group_size=-1)
    wp = SimpleNamespace(
        weight_name="target_w",
        node_with_weight=target_node,
        weight_port_id=1,
        reduction_axes=(2 if target_tb else 1,),
        compression_config=wc_cfg,
    )
    backend = _FakeAWQBackend(
        weights={"merge": Tensor(w1_arr), "target": Tensor(w2_arr)},
        reduction_axes={"merge": (2 if merge_tb else 1,), "target": (2 if target_tb else 1,)},
        act_ch_axis=1,
        act_shape=(1, mid_dim),
    )
    statistics = {
        "merge": _make_wc_stats(rng, 2, in_dim),
        "target": _make_wc_stats(rng, 2, mid_dim),
    }

    awq = AWQ(
        subset_size=2,
        percent_to_apply=0.5,
        alpha_min=0.0,
        alpha_max=1.0,
        steps=5,
        prefer_data_aware_scaling=True,
    )
    awq._backend_entity = backend
    awq._patterns = {}

    with (
        patch.object(awq, "_set_backend_entity"),
        patch.object(awq, "_get_awq_data", return_value={"target": AWQCompressionInfo(wp, target_node, merge_node)}),
        patch(
            "nncf.quantization.algorithms.weight_compression.awq.ModelTransformerFactory.create",
            return_value=_FakeModelTransformer(),
        ),
    ):
        awq.apply(model=object(), graph=object(), all_weight_params=[wp], statistics=statistics)

    w1_out = np.swapaxes(backend._weights["merge"].data, -1, -2) if merge_tb else backend._weights["merge"].data
    w2_out = np.swapaxes(backend._weights["target"].data, -1, -2) if target_tb else backend._weights["target"].data
    assert np.allclose(w1_out @ w2_out, w1_logical @ w2_logical, rtol=1e-5, atol=1e-5)


def test_awq_data_aware_overflow_uses_prev_reduction_axis():
    # Both transpose_b=False: weight [mid_dim=8, out_dim=6], prev_weight [in_dim=4, mid_dim=8].
    # Previously, lines 319-320 mutated reduction_axis from 1 -> 2, causing
    # prev_weight.shape[reduction_axis] to read mid_dim (8) instead of in_dim (4).
    in_dim, mid_dim, out_dim = 4, 8, 6
    wc_cfg = WeightCompressionConfig(mode=CompressWeightsMode.INT4_ASYM, group_size=-1)
    wp = SimpleNamespace(reduction_axes=(0,), compression_config=wc_cfg)

    w1 = Tensor(np.ones((in_dim, mid_dim), dtype=np.float32))
    w2 = Tensor(np.ones((mid_dim, out_dim), dtype=np.float32))
    prev_s_val = 1e4
    stat1 = WCTensorStatistic(
        mean_values=[Tensor(np.full((in_dim,), prev_s_val, dtype=np.float32))],
        shape_values=[(1, in_dim)],
    )
    stat2 = WCTensorStatistic(
        mean_values=[Tensor(np.full((mid_dim,), 2.0, dtype=np.float32))],
        shape_values=[(1, mid_dim)],
    )

    awq = AWQ(
        subset_size=1,
        percent_to_apply=1.0,
        alpha_min=0.0,
        alpha_max=0.0,
        steps=1,
        prefer_data_aware_scaling=True,
    )
    scale = awq._data_aware_step(
        wp,
        w2,
        stat2,
        act_ch_axis=1,
        prev_weight=w1,
        prev_statistics=stat1,
        prev_reduction_axis=0,
    )

    threshold = FP16_OVERFLOW_MARGIN * FP16_MAX_VALUE
    expected_clamped = 1.0 * prev_s_val * in_dim / threshold
    assert np.allclose(scale.data, expected_clamped, rtol=1e-5, atol=1e-5)
