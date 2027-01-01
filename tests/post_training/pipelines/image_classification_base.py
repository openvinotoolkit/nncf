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

# From https://docs.pytorch.org/docs/stable/torch.compiler_aot_inductor.html:
# For better performance during CPU inference,
# it is suggested to enable freezing by setting export TORCHINDUCTOR_FREEZING=1 before running the Python script below.
# The same behavior works in an environment with Intel® GPU as well.
os.environ["TORCHINDUCTOR_FREEZING"] = "1"

import copy
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import openvino as ov
import torch
from datasets import Split
from datasets import load_dataset_builder
from PIL import Image
from sklearn.metrics import accuracy_score
from torchvision import transforms

import nncf
from nncf.common.logging.track_progress import track
from tests.post_training.pipelines.base import DEFAULT_VAL_THREADS
from tests.post_training.pipelines.base import FX_BACKENDS
from tests.post_training.pipelines.base import PT_BACKENDS
from tests.post_training.pipelines.base import BackendType
from tests.post_training.pipelines.base import PTQTestPipeline


def _transform_imagenet_batch(
    examples: dict[str, Any], model_transform: Callable[[Image.Image], torch.Tensor]
) -> dict[str, Any]:
    grayscale = transforms.Grayscale(num_output_channels=3)
    examples["image"] = [
        model_transform(grayscale(image) if len(image.getbands()) < 3 else image) for image in examples["image"]
    ]
    return examples


def hf_imagenet_1k_val(model_transform):
    """
    Download only VAL subset of ImageNet-1k dataset from Hugging Face.
    load_dataset("imagenet-1k") loads full dataset, which is not needed.
    """

    builder_instance = load_dataset_builder("ILSVRC/imagenet-1k", revision="49e2ee26f3810fb5a7536bbf732a7b07389a47b5")

    builder_instance.info.splits = {"validation": builder_instance.info.splits["validation"]}
    builder_instance.config.data_files = {"validation": builder_instance.config.data_files["validation"]}

    builder_instance.download_and_prepare()
    dataset = builder_instance.as_dataset(split=Split.VALIDATION)

    dataset.set_transform(partial(_transform_imagenet_batch, model_transform=model_transform))
    return dataset


class ImageClassificationBase(PTQTestPipeline):
    """Base pipeline for Image Classification models"""

    def prepare_calibration_dataset(self):
        dataset = hf_imagenet_1k_val(self.transform)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, num_workers=2, shuffle=False)
        self.calibration_dataset = nncf.Dataset(loader, self.get_transform_calibration_fn())

    def _validate_ov(
        self,
        val_loader: torch.utils.data.DataLoader,
        predictions: np.ndarray,
        references: np.ndarray,
        dataset_size: int,
    ):
        core = ov.Core()
        if os.environ.get("INFERENCE_NUM_THREADS"):
            # Set CPU_THREADS_NUM for OpenVINO inference
            inference_num_threads = os.environ.get("INFERENCE_NUM_THREADS")
            core.set_property("CPU", properties={"INFERENCE_NUM_THREADS": str(inference_num_threads)})

        ov_model = core.read_model(self.path_compressed_ir)
        compiled_model = core.compile_model(ov_model, device_name="CPU")

        jobs = int(os.environ.get("NUM_VAL_THREADS", DEFAULT_VAL_THREADS))
        infer_queue = ov.AsyncInferQueue(compiled_model, jobs)

        with track(total=dataset_size, description="Validation") as pbar:

            def process_result(request, userdata):
                output_data = request.get_output_tensor().data
                predicted_label = np.argmax(output_data, axis=1)
                predictions[userdata] = predicted_label[0]
                pbar.update(advance=1)

            infer_queue.set_callback(process_result)

            for i, data in enumerate(val_loader):
                images = data["image"]
                target = data["label"]
                # W/A for memory leaks when using torch DataLoader and OpenVINO
                image_copies = copy.deepcopy(images.numpy())
                infer_queue.start_async(image_copies, userdata=i)
                references[i] = target

            infer_queue.wait_all()
        return predictions, references

    def _validate_torch_compile(
        self, val_loader: torch.utils.data.DataLoader, predictions: np.ndarray, references: np.ndarray
    ):
        if self.backend in [
            BackendType.FX_TORCH,
            BackendType.CUDA_FX_TORCH,
        ]:
            compiled_model = torch.compile(
                self.compressed_model.cpu(), backend="openvino", options={"aot_autograd": True}
            )
        else:
            compiled_model = torch.compile(self.compressed_model)
        for i, data in enumerate(val_loader):
            images = data["image"]
            target = data["label"]
            # W/A for memory leaks when using torch DataLoader and OpenVINO
            pred = compiled_model(images)
            pred = torch.argmax(pred, dim=1)
            predictions[i] = pred.numpy()[0]
            references[i] = target.numpy()[0]
        return predictions, references

    def _validate(self) -> None:
        val_dataset = hf_imagenet_1k_val(self.transform)
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1, num_workers=2, shuffle=False)

        dataset_size = len(val_loader)

        # Initialize result tensors for async inference support.
        predictions = np.zeros(dataset_size)
        references = -1 * np.ones(dataset_size)

        if self.backend in FX_BACKENDS:
            predictions, references = self._validate_torch_compile(val_loader, predictions, references)
        else:
            predictions, references = self._validate_ov(val_loader, predictions, references, dataset_size)

        acc_top1 = accuracy_score(predictions, references)

        self.run_info.metric_name = "Acc@1"
        self.run_info.metric_value = acc_top1
        return []

    def get_transform_calibration_fn(self):
        if self.backend in FX_BACKENDS + PT_BACKENDS:
            device = torch.device(
                "cuda" if self.backend in [BackendType.CUDA_TORCH, BackendType.CUDA_FX_TORCH] else "cpu"
            )

            def transform_fn(data_item):
                return data_item["image"].to(device)

        else:

            def transform_fn(data_item):
                return {self.input_name: np.array(data_item["image"], dtype=np.float32)}

        return transform_fn
