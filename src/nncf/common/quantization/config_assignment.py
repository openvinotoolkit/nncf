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
from copy import deepcopy
from typing import Any

from nncf.common.graph import NNCFNode
from nncf.common.hardware.config import HWConfig
from nncf.common.quantization.structs import QuantizationConstraints
from nncf.common.quantization.structs import QuantizerConfig


def get_scoped_quantizer_config(
    base_config: QuantizerConfig, scope_str: str, scope_overrides: dict[str, Any] | None = None
) -> QuantizerConfig:
    """
    Returns a QuantizerConfig which is based on a given config, which will have overrides
    applied on top of it according to the dictionary of per-scope overrides.

    :param base_config: The base quantizer configuration - corresponding parameters will
      be used in the returned qconfig if no override for this parameter is given.
    :param scope_str: Exact name of the node associated with this quantizer.
    :param scope_overrides: Quantizer configuration overrides keyed by node name.
    :return: The base configuration with overrides applied on top of it.
    """
    qconfig = deepcopy(base_config)
    overrides = (scope_overrides or {}).get(scope_str, {})
    if overrides.get("bits") is not None:
        qconfig.num_bits = overrides["bits"]
    if overrides.get("mode") is not None:
        qconfig.mode = overrides["mode"]
    if overrides.get("per_channel") is not None:
        qconfig.per_channel = overrides["per_channel"]
    if overrides.get("signed") is not None:
        qconfig.signedness_to_force = overrides["signed"]
    if overrides.get("narrow_range") is not None:
        qconfig.narrow_range = overrides["narrow_range"]
    return qconfig


def assign_qconfig_lists_to_modules(
    nodes_with_weights: list[NNCFNode],
    default_weight_qconfig: QuantizerConfig,
    global_weight_constraints: QuantizationConstraints | None = None,
    scope_overrides_dict: dict[str, Any] | None = None,
    hw_config: HWConfig | None = None,
) -> dict[NNCFNode, list[QuantizerConfig]]:
    """
    Assigns a list of possible quantizer configurations (as determined by HW config, defaults and overrides)
    to each weighted node that was passed.

    :param nodes_with_weights: The nodes in NNCFGraph that correspond to weighted operations.
    :param default_weight_qconfig: The default quantizer configuration for weights, to be used if
      no other information is given.
    :param global_weight_constraints: The constraints imposed on all weights, such
      as "all symmetric" or "all per-channel" etc.
    :param scope_overrides_dict: The dictionary of strings vs dict of overrides for a given weight quantizer.
      The strings are matched against the name of the NNCFNodes in nodes_with_weights.
    :param hw_config: The HWConfig object to be used for device-specific constraints on allowed weights.
    :return: A dict of each weighted node vs. the list of quantizer configs allowed for quantizing the associated
      weights
    """
    retval: dict[NNCFNode, list[QuantizerConfig]] = {}
    default_qconfig = deepcopy(default_weight_qconfig)
    if global_weight_constraints is not None:
        default_qconfig = global_weight_constraints.apply_constraints_to(default_qconfig)
    if scope_overrides_dict is None:
        scope_overrides_dict = {}
    weight_overrides = scope_overrides_dict.get("weights")
    if hw_config is not None:
        meta_vs_qconfig_map = hw_config.get_metatype_vs_quantizer_configs_map(for_weights=True)
    for node in nodes_with_weights:
        if hw_config is None:
            qconfig_list = [get_scoped_quantizer_config(default_qconfig, node.node_name, weight_overrides)]
        else:
            metatype = node.metatype
            qconfig_list = meta_vs_qconfig_map[metatype]  # type: ignore
            if HWConfig.is_wildcard_quantization(qconfig_list):  # Empty list = wildcard quantization
                qconfig_list = [default_qconfig]
            elif HWConfig.is_qconf_list_corresponding_to_unspecified_op(qconfig_list):
                continue  # The module will not have its weights quantized

            local_constraints = global_weight_constraints
            node_overrides = scope_overrides_dict.get(node.node_name)
            if node_overrides is not None:
                scope_constraints = QuantizationConstraints.from_config_dict(node_overrides)
                local_constraints = local_constraints.get_updated_constraints(scope_constraints)  # type: ignore
            qconfig_list = local_constraints.constrain_qconfig_list(  # type: ignore
                node.node_name, hw_config.target_device, qconfig_list
            )

        retval[node] = qconfig_list
    return retval
