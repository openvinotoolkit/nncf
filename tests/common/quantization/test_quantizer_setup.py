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

from typing import Any

import pytest

from nncf.common.quantization.quantizer_setup import ActivationQuantizationInsertionPoint
from nncf.common.quantization.quantizer_setup import QuantizationInsertionPointBase
from nncf.common.quantization.quantizer_setup import SingleConfigQuantizationPoint
from nncf.common.quantization.quantizer_setup import SingleConfigQuantizerSetup
from nncf.common.quantization.quantizer_setup import WeightQuantizationInsertionPoint
from nncf.common.quantization.structs import QuantizationScheme
from nncf.common.quantization.structs import QuantizerConfig
from nncf.common.quantization.structs import TypedQuantizerConfig
from nncf.common.stateful_classes_registry import CommonStatefulClassesRegistry
from nncf.tensor.definitions import TensorDataType

QCONFIG_CLASS_KEY = "qconfig_class"


def _qconfigs() -> list[QuantizerConfig]:
    return [
        QuantizerConfig(num_bits=8, mode=QuantizationScheme.SYMMETRIC, per_channel=False),
        QuantizerConfig(num_bits=8, mode=QuantizationScheme.ASYMMETRIC, per_channel=True),
        TypedQuantizerConfig(num_bits=8, mode=QuantizationScheme.SYMMETRIC, dest_dtype=TensorDataType.int8),
        TypedQuantizerConfig(
            num_bits=8, mode=QuantizationScheme.ASYMMETRIC, signedness_to_force=False, dest_dtype=TensorDataType.uint8
        ),
    ]


def _insertion_points() -> list[QuantizationInsertionPointBase]:
    return [
        WeightQuantizationInsertionPoint("node_A"),
        ActivationQuantizationInsertionPoint("node_B", input_port_id=0),
        ActivationQuantizationInsertionPoint("node_C", input_port_id=None),
    ]


@pytest.mark.parametrize("qconfig_cls", [QuantizerConfig, TypedQuantizerConfig])
def test_quantizer_configs_are_registered(qconfig_cls: type) -> None:
    name = CommonStatefulClassesRegistry.get_registered_name(qconfig_cls)
    assert name == qconfig_cls.__name__
    assert CommonStatefulClassesRegistry.get_registered_class(name) is qconfig_cls


@pytest.mark.parametrize("qconfig", _qconfigs(), ids=lambda q: f"{type(q).__name__}-{q.mode}")
def test_point_state_stores_qconfig_class_name(qconfig: QuantizerConfig) -> None:
    point = SingleConfigQuantizationPoint(WeightQuantizationInsertionPoint("node_A"), qconfig, ["node_A"])
    assert point.get_state()[QCONFIG_CLASS_KEY] == type(qconfig).__name__


@pytest.mark.parametrize("insertion_point", _insertion_points(), ids=lambda ip: type(ip).__name__)
@pytest.mark.parametrize("qconfig", _qconfigs(), ids=lambda q: f"{type(q).__name__}-{q.mode}")
def test_point_state_roundtrip(insertion_point: QuantizationInsertionPointBase, qconfig: QuantizerConfig) -> None:
    original = SingleConfigQuantizationPoint(insertion_point, qconfig, ["node"])

    restored = SingleConfigQuantizationPoint.from_state(original.get_state())

    assert restored == original
    assert type(restored.qconfig) is type(qconfig)
    if isinstance(qconfig, TypedQuantizerConfig):
        assert restored.qconfig.dest_dtype == qconfig.dest_dtype


def test_state_without_qconfig_class_is_loaded_as_quantizer_config() -> None:
    qconfig = QuantizerConfig(num_bits=8, mode=QuantizationScheme.SYMMETRIC)
    state = SingleConfigQuantizationPoint(WeightQuantizationInsertionPoint("node_A"), qconfig, ["node_A"]).get_state()
    del state[QCONFIG_CLASS_KEY]

    restored = SingleConfigQuantizationPoint.from_state(state)

    assert type(restored.qconfig) is QuantizerConfig
    assert restored.qconfig == qconfig


def test_state_with_unknown_qconfig_class_raises() -> None:
    state: dict[str, Any] = SingleConfigQuantizationPoint(
        WeightQuantizationInsertionPoint("node_A"), QuantizerConfig(), ["node_A"]
    ).get_state()
    state[QCONFIG_CLASS_KEY] = "UnknownQuantizerConfig"

    with pytest.raises(KeyError, match="UnknownQuantizerConfig"):
        SingleConfigQuantizationPoint.from_state(state)


def _make_setup() -> SingleConfigQuantizerSetup:
    setup = SingleConfigQuantizerSetup()
    setup.add_independent_quantization_point(
        SingleConfigQuantizationPoint(
            WeightQuantizationInsertionPoint("conv/weight"),
            QuantizerConfig(num_bits=8, mode=QuantizationScheme.SYMMETRIC, per_channel=False),
            ["conv/weight"],
        )
    )
    setup.add_independent_quantization_point(
        SingleConfigQuantizationPoint(
            ActivationQuantizationInsertionPoint("relu/output", input_port_id=0),
            TypedQuantizerConfig(num_bits=8, mode=QuantizationScheme.ASYMMETRIC, dest_dtype=TensorDataType.uint8),
            ["relu/output"],
        )
    )
    return setup


def test_setup_state_roundtrip_keeps_qconfig_classes() -> None:
    original = _make_setup()

    restored = SingleConfigQuantizerSetup.from_state(original.get_state())

    assert restored.quantization_points.keys() == original.quantization_points.keys()
    for qp_id, original_qp in original.quantization_points.items():
        restored_qp = restored.quantization_points[qp_id]
        assert restored_qp == original_qp
        assert type(restored_qp.qconfig) is type(original_qp.qconfig)


def test_setup_state_roundtrip_keeps_unified_scale_groups() -> None:
    setup = _make_setup()
    qp_ids = list(setup.quantization_points)
    setup.register_unified_scale_group(qp_ids)

    restored = SingleConfigQuantizerSetup.from_state(setup.get_state())

    assert list(restored.unified_scale_groups.values()) == [set(qp_ids)]
