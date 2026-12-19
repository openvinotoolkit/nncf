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


import os
from typing import Any

import numpy as np
import openvino as ov
from openvino import Type
from openvino.properties.hint import inference_precision

from nncf.common.engine import Engine
from nncf.definitions import NNCF_DATASET_RESET_STATE_KEY
from nncf.openvino.graph.model_utils import model_has_state

DEVICE_ENV_VARIABLE = "NNCF_OV_CALIBRATION_DEVICE"
DEFAULT_DEVICE = "CPU"

_device: str | None = None


def set_calibration_device(device: str | None) -> None:
    """
    Sets the OpenVINO device used to infer models during calibration.
    Takes precedence over the `NNCF_OV_CALIBRATION_DEVICE` environment variable.

    :param device: OpenVINO device name (e.g. "CPU", "GPU", "GPU.0", "AUTO:GPU,CPU").
        None resets the device to the default behavior.
    """
    global _device
    _device = device


def get_calibration_device() -> str:
    """
    Returns the OpenVINO device used to infer models during calibration.
    Priority: `set_calibration_device()`, the `NNCF_OV_CALIBRATION_DEVICE` environment variable, "CPU".

    :return: OpenVINO device name.
    """
    return _device or os.environ.get(DEVICE_ENV_VARIABLE) or DEFAULT_DEVICE


class OVCompiledModelEngine(Engine):
    """
    Implementation of the engine to infer OpenVINO compiled model.

    OVCompiledModelEngine uses
    [OpenVINO Runtime](https://docs.openvino.ai/latest/openvino_docs_OV_UG_OV_Runtime_User_Guide.html)
    to infer the compiled model.
    """

    def __init__(self, compiled_model: ov.CompiledModel, stateful: bool):
        self.infer_request = compiled_model.create_infer_request()
        self.reset_state = stateful and hasattr(self.infer_request, "reset_state")

    def infer(self, input_data: Any) -> dict[str, np.ndarray[Any, Any]]:
        """
        Runs model on the provided input via OpenVINO Runtime.
        Returns the dictionary of model outputs by node names.

        :param input_data: Inputs for the model.
        :return output_data: Model's output.
        """
        if isinstance(input_data, dict) and NNCF_DATASET_RESET_STATE_KEY in input_data:
            # In this case state resetting is controlled by the input data flag
            input_data = input_data.copy()
            if input_data.pop(NNCF_DATASET_RESET_STATE_KEY):
                if self.reset_state:
                    self.infer_request.reset_state()
                else:
                    msg = "Cannot reset state of a stateless model."
                    raise RuntimeError(msg)
        elif self.reset_state:
            self.infer_request.reset_state()

        model_outputs = self.infer_request.infer(input_data, share_inputs=True)

        output_data = {}
        for tensor, value in model_outputs.items():
            for tensor_name in tensor.get_names():
                output_data[tensor_name] = value
        return output_data


class OVNativeEngine(Engine):
    """
    Implementation of the engine for OpenVINO backend.

    OVNativeEngine uses
    [OpenVINO Runtime](https://docs.openvino.ai/latest/openvino_docs_OV_UG_OV_Runtime_User_Guide.html)
    to infer the model.
    """

    def __init__(self, model: ov.Model, use_fp32_precision: bool = True):
        """
        :param model: Model.
        :param use_fp32_precision: A flag that determines whether to force the engine to use FP32
            precision during inference.
        """
        config = None
        if use_fp32_precision:
            config = {inference_precision: Type.f32}
        ie = ov.Core()
        stateful = model_has_state(model)
        compiled_model = ie.compile_model(model, device_name=get_calibration_device(), config=config)
        self.engine = OVCompiledModelEngine(compiled_model, stateful)

    def infer(self, input_data: Any) -> dict[str, np.ndarray[Any, Any]]:
        """
        Runs model on the provided input via OpenVINO Runtime.
        Returns the dictionary of model outputs by node names.

        :param input_data: Inputs for the model.
        :return output_data: Model's output.
        """
        return self.engine.infer(input_data)
