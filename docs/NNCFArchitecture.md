# NNCF Architectural Overview

## Introduction

Neural Networks Compression Framework is a set of compression algorithms and tools to implement compression algorithms that is designed to work atop PyTorch.
In essence, all of the compression algorithms present in NNCF do certain manipulations with the data inside the control flow graph of a DNN - be it the process of quantizing the values of an input tensor for a fully connected layer, or setting certain values of a convolutional layer to zero, etc.
A general way to express these manipulations is by using hooks inserted in specific points of the DNN control flow graph.

## NNCFGraph

To abstract away the compression logic from specifics of the backend, NNCF builds an `NNCFGraph` object for each incoming model object to be compressed.
`NNCFGraph` is a wrapper over a regular directed acyclic graph that represents a control flow/execution graph of a DNN.
Each node corresponds to a call of a backend-specific function ("operator").
It is built both for the original, unmodified model, and for the model with compression algorithms applied (which, in general, may have additional operations when compared to the original model).

## Backend-specific details

### OpenVINO

#### Calibration device

Algorithms infer the model on the calibration dataset through `OVNativeEngine`, which is created by `EngineFactory` or directly by the OpenVINO-specific code.
`OVNativeEngine` compiles the model for the device returned by `nncf.openvino.get_calibration_device()`: the value passed to `nncf.openvino.set_calibration_device()`, otherwise the `NNCF_OV_CALIBRATION_DEVICE` environment variable, otherwise `CPU`.

To get all devices available in the current OpenVINO runtime, use `ov.Core().available_devices` in Python. This returns the devices detected by OpenVINO, for example, `CPU`, `GPU.0`, or `NPU`, depending on the hardware and installed plugins. Note that device availability does not guarantee that a particular model can be compiled for that device.

The device is resolved inside the engine, so the common algorithm code does not pass it explicitly.

The following inference does not go through `OVNativeEngine` and always runs on `CPU`:

- Model validation and ranking in `nncf.quantize_with_accuracy_control()` (`OVPreparedModel`).
- Computations over the weights in `nncf.compress_weights()` (`nncf.openvino.optimized_functions`).

Usage:

```python
import nncf
import nncf.openvino

nncf.openvino.set_calibration_device("GPU")  # any OpenVINO device name, e.g. "GPU.0" or "AUTO:GPU,CPU"
quantized_model = nncf.quantize(model, calibration_dataset)  # model is openvino.Model object
nncf.openvino.set_calibration_device(None)  # reset to the default behavior
```

```bash
NNCF_OV_CALIBRATION_DEVICE=GPU python quantize.py
```

Limitations:

- The setting is process-wide and applies to all subsequent calls until it is changed. Other backends ignore it.
- The device name is not validated by NNCF. An unavailable device leads to an OpenVINO error when the model is compiled.
- Statistics collected on different devices may differ slightly, which can result in slightly different compression parameters.
