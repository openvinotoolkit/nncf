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
from pathlib import Path

import numpy as np


def download_imagenette(dataset_path: Path) -> Path:
    """Return the cached Imagenette 320px dataset, downloading and extracting it if needed."""
    from torchvision.datasets.utils import download_and_extract_archive

    dataset_path = dataset_path.expanduser()
    extracted = dataset_path / "extracted" / "imagenette2-320"
    if not (extracted / "val").is_dir():
        download_and_extract_archive(
            "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz",
            download_root=dataset_path / "downloaded",
            extract_root=extracted.parent,
            md5="3df6f0d01a2c9592104656642f5e78a3",
        )
    return extracted


class MockDataset:
    def __init__(self, shape: list[int]):
        self.n = 0
        self.shape = deepcopy(shape)

    def __iter__(self):
        return self

    def __next__(self):
        if self.n < 1:
            self.n += 1
            return np.ones(self.shape, dtype=np.float32)
        raise StopIteration
