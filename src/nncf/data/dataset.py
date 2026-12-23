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

from collections.abc import Sized
from typing import Any, Callable, Iterable, Iterator, Sequence

from nncf.common.utils.api_marker import api


@api(canonical_alias="nncf.Dataset")
class Dataset:
    """
    Provides NNCF compression algorithms with data for model inference and validation.

    Use `get_data()` to access the original samples and `get_inference_data()` to access model inputs.
    By default, both methods yield the original samples. If you provide `transform_func`,
    only `get_inference_data()` applies it to each sample.

    For OpenVINO, set `nncf.definitions.NNCF_DATASET_RESET_STATE_KEY` in a sample's input
    dictionary to `True` to reset the model state before inference or `False` to preserve it.

    :param data_source: An iterable of samples.
    :param transform_func: Optional function that extracts model inputs from a sample.
        For example, use `lambda sample: sample[0]` for `(image, label)` pairs.
    """

    def __init__(self, data_source: Iterable[Any], transform_func: Callable[..., Any] | None = None) -> None:
        self._data_source = data_source
        self._transform_func = transform_func

    def get_data(self, indices: Sequence[int] | None = None) -> Iterable[Any]:
        """
        Returns the iterable object that contains selected data items from the data source as-is.

        :param indices: Zero-based positions to select. If omitted, all items are selected.
            For iterable-style sources, indices must be non-negative and are sorted automatically.
        :return: The iterable object that contains selected data items from the data source as-is.
        """
        return DataProvider(self._data_source, None, indices)

    def get_inference_data(self, indices: Sequence[int] | None = None) -> Iterable[Any]:
        """
        Returns the iterable object that contains selected data items from the data source, for which
        the transformation function was applied. The item, which was returned per iteration from this
        iterable, can be used as the model's input for model inference.

        :param indices: Zero-based positions to select. If omitted, all items are selected.
            For iterable-style sources, indices must be non-negative and are sorted automatically.
        :return: The iterable object that contains selected data items from the data source, for which
            the transformation function was applied.
        """
        return DataProvider(self._data_source, self._transform_func, indices)

    def get_length(self) -> int | None:
        """
        Tries to fetch length of the underlying dataset.
        :return: The length of the data_source if __len__() is implemented for it, and None otherwise.
        """
        if isinstance(self._data_source, Sized):
            return len(self._data_source)
        return None

    def get_batch_size(self) -> int | None:
        """
        Tries to fetch batch size of the underlying dataset.
        :return: The value of batch_size or _batch_size attributes of the data_source if exist, and None otherwise.
        """
        if hasattr(self._data_source, "batch_size"):
            # Torch dataloader
            return self._data_source.batch_size  # type: ignore[no-any-return]
        return None


class DataProvider:
    def __init__(
        self,
        data_source: Iterable[Any],
        transform_func: Callable[..., Any] | None,
        indices: Sequence[int] | None = None,
    ) -> None:
        self._data_source = data_source
        self._transform_func = transform_func
        self._indices = indices

    def __iter__(self) -> Iterator[Any]:
        if self._indices is None:
            items = self._data_source
        elif hasattr(self._data_source, "__getitem__"):
            items = self._get_iterator_for_map_style(self._data_source, self._indices)
        else:
            items = self._get_iterator_for_iter(self._data_source, self._indices)

        return iter(items) if self._transform_func is None else map(self._transform_func, items)

    @staticmethod
    def _get_iterator_for_map_style(data_source: Iterable[Any], indices: Sequence[int]) -> Iterator[Any]:
        for index in indices:
            yield data_source[index]  # type: ignore[index]

    @staticmethod
    def _get_iterator_for_iter(data_source: Iterable[Any], indices: Sequence[int]) -> Iterator[Any]:
        indices = sorted(indices)
        if not indices:
            return
        if indices[0] < 0:
            msg = f"Dataset index {indices[0]} must be non-negative."
            raise IndexError(msg)

        pos = 0
        num_indices = len(indices)
        for idx, data_item in enumerate(data_source):
            while idx == indices[pos]:
                yield data_item
                pos += 1
                if pos == num_indices:
                    return

        msg = f"Dataset index {indices[pos]} is out of range."
        raise IndexError(msg)
