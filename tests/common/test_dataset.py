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
from unittest.mock import MagicMock
from unittest.mock import Mock

import pytest

from nncf import Dataset


def test_dataset_construction_is_lazy() -> None:
    source = MagicMock(spec=["__iter__"])
    source.__iter__.return_value = iter([1, 2])
    transform = Mock(side_effect=str)

    dataset = Dataset(source, transform_func=transform)

    source.__iter__.assert_not_called()
    transform.assert_not_called()
    assert list(dataset.get_inference_data()) == ["1", "2"]


def test_dataset_with_getitem_only_source() -> None:
    source = MagicMock(spec=["__getitem__"])
    source.__getitem__.side_effect = [10, 20].__getitem__

    dataset = Dataset(source)

    source.__getitem__.assert_not_called()
    assert list(dataset.get_data()) == [10, 20]


def test_dataset():
    raw_data = list(range(50))
    dataset = Dataset(raw_data)

    data_provider = dataset.get_data()
    retrieved_data_items = list(data_provider)
    assert all(raw_data[i] == retrieved_data_items[i] for i in range(len(raw_data)))


def test_dataset_with_transform_func():
    raw_data = list(range(50))
    dataset = Dataset(raw_data, transform_func=lambda it: 2 * it)

    data_provider = dataset.get_inference_data()
    retrieved_data_items = list(data_provider)
    assert all(2 * raw_data[i] == retrieved_data_items[i] for i in range(len(raw_data)))


def test_dataset_with_indices():
    raw_data = list(range(50))
    dataset = Dataset(raw_data)

    data_provider = dataset.get_data(indices=list(range(0, 50, 2)))
    retrieved_data_items = list(data_provider)
    assert all(raw_data[2 * i] == retrieved_data_items[i] for i in range(len(raw_data) // 2))


@pytest.mark.parametrize(("indices", "next_item"), [([], 0), ([0], 1), ([0, 5], 6)])
def test_dataset_does_not_read_past_selected_indices(indices: list[int], next_item: int) -> None:
    source = iter(range(10))
    dataset = Dataset(source)

    assert list(dataset.get_data(indices)) == indices
    assert next(source) == next_item


def test_map_style_dataset_supports_negative_index() -> None:
    dataset = Dataset([10, 20])

    assert list(dataset.get_data([-1])) == [20]
    with pytest.raises(IndexError):
        list(dataset.get_data([-3]))


def test_iterable_dataset_rejects_negative_index() -> None:
    data = [10, 20]
    source = iter(data)

    with pytest.raises(IndexError, match="-1"):
        list(Dataset(source).get_data([-1]))
    assert list(source) == data


@pytest.mark.parametrize("map_style", [True, False], ids=["map", "iterable"])
def test_dataset_raises_on_missing_index_after_valid_items(map_style: bool) -> None:
    data = [10, 20]
    dataset = Dataset(data if map_style else iter(data), transform_func=str)
    items = iter(dataset.get_inference_data([0, 1, 1, 2]))

    assert next(items) == "10"
    assert next(items) == "20"
    assert next(items) == "20"
    with pytest.raises(IndexError):
        next(items)


@pytest.mark.parametrize("map_style", [True, False], ids=["map", "iterable"])
def test_dataset_raises_on_index_into_empty_source(map_style: bool) -> None:
    dataset = Dataset([] if map_style else iter(()))

    with pytest.raises(IndexError):
        list(dataset.get_data([0]))


def test_dataset_with_transform_func_with_indices():
    raw_data = list(range(50))
    dataset = Dataset(raw_data, transform_func=lambda it: 2 * it)

    data_provider = dataset.get_inference_data(indices=list(range(0, 50, 2)))
    retrieved_data_items = list(data_provider)
    assert all(2 * raw_data[2 * i] == retrieved_data_items[i] for i in range(len(raw_data) // 2))


def test_dataset_without_length():
    raw_data = list(range(50))
    dataset_with_length = Dataset(raw_data)
    dataset_without_length = Dataset(iter(raw_data))
    assert dataset_with_length.get_length() == 50
    assert dataset_without_length.get_length() is None

    data_provider = dataset_with_length.get_data()
    retrieved_data_items = list(data_provider)
    assert all(raw_data[i] == retrieved_data_items[i] for i in range(len(raw_data)))

    data_provider = dataset_without_length.get_data()
    retrieved_data_items = list(data_provider)
    assert all(raw_data[i] == retrieved_data_items[i] for i in range(len(raw_data)))
