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
"""
Table-driven tests for nncf.Tensor and nncf.tensor.functions.

Every case is executed twice: on the backend under test and on numpy, which is used as the reference.
The results must have the same structure, shape, dtype and values.
"""

import inspect
import itertools
import math
import operator
from abc import abstractmethod
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import pytest

import nncf
from nncf.common.tensor_statistics import statistical_functions as s_fns
from nncf.tensor import Tensor
from nncf.tensor import TensorDataType
from nncf.tensor import TensorDeviceType
from nncf.tensor.definitions import TensorBackend
from nncf.tensor.definitions import TypeInfo
from nncf.tensor.functions import io
from nncf.tensor.functions import linalg
from nncf.tensor.functions import numeric


class Placeholder(Enum):
    """Argument that is replaced with the backend or the device of the tested class."""

    BACKEND = "backend"
    DEVICE = "device"


@dataclass(frozen=True, eq=False)
class Raw:
    """Array that is passed as a backend tensor without the nncf.Tensor wrapper."""

    data: np.ndarray


@dataclass(frozen=True, eq=False)
class Keep:
    """Array that is passed as numpy.ndarray for every backend."""

    data: np.ndarray


@dataclass(frozen=True, eq=False)
class Case:
    """
    Description of a single call.

    :param target: Name of the tested function, e.g. `numeric.max` or `Tensor.__add__`.
    :param fn: Callable to execute.
    :param args: Positional arguments. numpy.ndarray is converted to nncf.Tensor of the tested backend,
        including arrays nested in tuples, lists and dicts.
    :param kwargs: Keyword arguments, converted in the same way as `args`.
    :param check_dtype: Whether the dtype of the result should be the same as for numpy.
    :param check_device: Whether the result should be on the device of the tested class.
    :param raises: Exception that is expected for both numpy and the tested backend.
    :param rtol: Relative tolerance for floating point values.
    :param atol: Absolute tolerance for floating point values.
    """

    target: str
    fn: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any] = field(default_factory=dict)
    check_dtype: bool = True
    check_device: bool = True
    raises: type[Exception] | tuple[type[Exception], ...] | None = None
    rtol: float = 1e-5
    atol: float = 1e-6
    expected_backend: TensorBackend | None = None
    expected_device: TensorDeviceType | None = None

    @property
    def name(self) -> str:
        args = [_describe(a) for a in self.args] + [f"{k}={_describe(v)}" for k, v in self.kwargs.items()]
        return f"{self.target}({','.join(args)})".replace(" ", "")


def _describe(obj: Any) -> str:
    if isinstance(obj, Raw):
        return f"raw_{_describe(obj.data)}"
    if isinstance(obj, Keep):
        return f"numpy_{_describe(obj.data)}"
    if isinstance(obj, np.ndarray):
        return f"{obj.dtype}{list(obj.shape)}"
    if isinstance(obj, slice):
        return f"{obj.start}:{obj.stop}:{obj.step}"
    if isinstance(obj, tuple):
        return f"({','.join(_describe(o) for o in obj)})"
    if isinstance(obj, list):
        return f"[{','.join(_describe(o) for o in obj)}]"
    if isinstance(obj, dict):
        return f"{{{','.join(f'{k}:{_describe(v)}' for k, v in obj.items())}}}"
    if isinstance(obj, Enum):
        return obj.name
    if obj is ...:
        return "..."
    return repr(obj)


def _prepare(obj: Any, to_tensor: Callable[[np.ndarray], Any], backend: TensorBackend, device: TensorDeviceType) -> Any:
    """
    Converts the description of an argument to the argument for the given backend.
    """
    if isinstance(obj, Raw):
        return to_tensor(obj.data.copy())
    if isinstance(obj, Keep):
        return obj.data.copy()
    if isinstance(obj, np.ndarray):
        return Tensor(to_tensor(obj.copy()))
    if isinstance(obj, tuple):
        return tuple(_prepare(o, to_tensor, backend, device) for o in obj)
    if isinstance(obj, list):
        return [_prepare(o, to_tensor, backend, device) for o in obj]
    if isinstance(obj, dict):
        return {k: _prepare(v, to_tensor, backend, device) for k, v in obj.items()}
    if obj is Placeholder.BACKEND:
        return backend
    if obj is Placeholder.DEVICE:
        return device
    return obj


def _to_numpy(tensor: Tensor) -> np.ndarray:
    # as_numpy_tensor is not implemented for numpy scalars
    if isinstance(tensor.data, (np.ndarray, np.generic)):
        return np.asarray(tensor.data)
    return np.asarray(tensor.as_numpy_tensor().data)


def _assert_matches(res: Any, ref: Any, case: Case, device: TensorDeviceType) -> None:
    """
    Checks that the result has the same structure, shape, dtype and values as the reference.
    """
    if isinstance(ref, Tensor):
        assert isinstance(res, Tensor)
        if case.check_device:
            assert res.device == device
        if case.expected_backend is not None:
            assert res.backend == case.expected_backend
        if case.expected_device is not None:
            assert res.device == case.expected_device
        res_data, ref_data = _to_numpy(res), _to_numpy(ref)
        assert res_data.shape == ref_data.shape
        if case.check_dtype:
            assert res_data.dtype == ref_data.dtype, f"Expected dtype {ref_data.dtype}, but got {res_data.dtype}"
        if ref_data.dtype.kind == "f":
            np.testing.assert_allclose(res_data, ref_data, rtol=case.rtol, atol=case.atol, equal_nan=True)
        else:
            np.testing.assert_array_equal(res_data, ref_data)
    elif isinstance(ref, (tuple, list)):
        assert type(res) is type(ref)
        assert len(res) == len(ref)
        for res_item, ref_item in zip(res, ref):
            _assert_matches(res_item, ref_item, case, device)
    elif isinstance(ref, dict):
        assert isinstance(res, dict)
        assert res.keys() == ref.keys()
        for key in ref:
            _assert_matches(res[key], ref[key], case, device)
    elif isinstance(ref, TypeInfo):
        assert res == ref
    elif isinstance(ref, float):
        assert type(res) is float
        assert (math.isnan(res) and math.isnan(ref)) or res == pytest.approx(ref, rel=case.rtol, abs=case.atol)
    else:
        assert type(res) is type(ref)
        assert res == ref


# Data, with explicit dtypes so every backend starts from the same tensors

RNG = np.random.default_rng(0)

F32_2D = np.array([[1.5, -2.0, 3.25], [-4.0, 5.5, 6.0]], dtype=np.float32)
F32_2D_B = np.array([[0.5, -2.0, -1.25], [4.0, 1.5, 7.0]], dtype=np.float32)
F32_POS = np.array([[1.5, 2.0, 3.25], [4.0, 5.5, 6.0]], dtype=np.float32)
F32_ROW = np.array([2.0, 0.5, 4.0], dtype=np.float32)
F32_1D = np.array([3.0, -1.5, 2.0, 0.5, 7.25], dtype=np.float32)
F32_ZEROS = np.array([[0.0, -2.0, 0.0], [4.0, 0.0, 6.0]], dtype=np.float32)
F32_FRAC = np.array([[1.26, -2.75, 3.5], [-0.5, 2.5, 7.04]], dtype=np.float32)
F16_2D = F32_FRAC.astype(np.float16)
F32_3D = (RNG.permutation(24).astype(np.float32) * 1.5 - 10.0).reshape(2, 3, 4)
F32_EMPTY = np.array([], dtype=np.float32)
F32_0D = np.array(1.5, dtype=np.float32)
F32_NAN = np.array([1.0, np.nan, 3.0], dtype=np.float32)

I64_2D = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
I64_2D_B = np.array([[3, 2, 1], [1, 5, 9]], dtype=np.int64)
I64_ROW = np.array([1, 2, 3], dtype=np.int64)
I64_0D = np.array(42, dtype=np.int64)
I64_SQUEEZE = np.arange(4, dtype=np.int64).reshape(1, 2, 2, 1)
I64_COUNTS = np.array([0, 1, 1, 3, 2, 1, 7], dtype=np.int64)
I64_SQUARE = np.arange(9, dtype=np.int64).reshape(3, 3)

BOOL_2D = np.array([[True, False, True], [False, False, True]])
BOOL_2D_B = np.array([[True, True, False], [False, True, False]])
BOOL_0D = np.array(True)
# No row or column is masked completely
MASK_2D = np.array([[True, False, False], [False, False, True]])

F64_2X3 = np.array([[1.0, 2.0, -3.0], [4.0, -5.0, 6.5]], dtype=np.float64)
F64_3X2 = np.array([[1.0, 2.0], [3.0, -4.0], [5.5, 6.0]], dtype=np.float64)
F64_1D = np.array([3.0, -4.0, 0.0, 1.5], dtype=np.float64)
F64_0D = np.array(1.75, dtype=np.float64)
F64_SPD = np.array([[4.0, 1.0, 2.0], [1.0, 3.0, 0.0], [2.0, 0.0, 5.0]], dtype=np.float64)
F64_SPD_LOWER = np.linalg.cholesky(F64_SPD)
F64_SPD_UPPER = F64_SPD_LOWER.T.copy()
F64_3D = RNG.standard_normal((2, 3, 4))
F64_4D = RNG.standard_normal((2, 3, 2, 2))
F64_EMPTY = np.array([], dtype=np.float64)
F64_INF = np.array([[1.0, np.inf], [3.0, 4.0]], dtype=np.float64)
F64_NAN = np.array([[1.0, 2.0], [np.nan, 4.0]], dtype=np.float64)

F16_3D = F32_3D.astype(np.float16)

SORTED_1D = np.array([1.0, 3.0, 5.0, 7.0], dtype=np.float32)
UNSORTED_1D = np.array([5.0, 1.0, 7.0, 3.0], dtype=np.float32)
UNSORTED_1D_SORTER = np.argsort(UNSORTED_1D)
SEARCH_VALUES = np.array([0.0, 3.0, 4.0, 8.0], dtype=np.float32)

DTYPES = [
    TensorDataType.float16,
    TensorDataType.float32,
    TensorDataType.float64,
    TensorDataType.int8,
    TensorDataType.int32,
    TensorDataType.int64,
    TensorDataType.uint8,
]
NUMPY_DTYPES = [np.float16, np.float32, np.float64, np.int8, np.int32, np.int64, np.uint8]

AXES_3D = (None, 0, 1, -1, (0, 1), (0, 2))
KEEPDIMS = (False, True)

INDEXES = [
    1,
    -1,
    slice(0, 1),
    slice(None, None, 2),
    [1, 0],
    (1, 2),
    (slice(None), 1),
    (0, slice(1, None)),
    (..., 0),
    (None, 0),
    # numpy.ndarray is converted to nncf.Tensor
    np.array([1, 0]),
    (np.array(1), np.array(2)),
    (np.array([0, 1]), np.array([2, 0])),
    (np.array([0, 1]), slice(None)),
    I64_2D > 2,
]

ARITHMETIC_OPERATORS = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "pow": operator.pow,
    "truediv": operator.truediv,
    "floordiv": operator.floordiv,
    "mod": operator.mod,
}
INPLACE_OPERATORS = {
    "iadd": operator.iadd,
    "isub": operator.isub,
    "imul": operator.imul,
    "ipow": operator.ipow,
    "itruediv": operator.itruediv,
    "ifloordiv": operator.ifloordiv,
    "imod": operator.imod,
}
BITWISE_OPERATORS = {"and": operator.and_, "or": operator.or_, "xor": operator.xor}
SHIFT_OPERATORS = {"lshift": operator.lshift, "rshift": operator.rshift}
COMPARISON_OPERATORS = {
    "lt": operator.lt,
    "le": operator.le,
    "eq": operator.eq,
    "ne": operator.ne,
    "gt": operator.gt,
    "ge": operator.ge,
}
# `number < tensor` is executed as `tensor > number`
SWAPPED_COMPARISON = {"lt": "gt", "le": "ge", "eq": "eq", "ne": "ne", "gt": "lt", "ge": "le"}


def _inplace(fn: Callable[[Any, Any], Any]) -> Callable[[Tensor, Any], tuple[Tensor, bool, bool]]:
    def wrapper(a: Tensor, b: Any) -> tuple[Tensor, bool, bool]:
        data = a.data
        res = fn(a, b)
        return res, res is a, res.data is data

    wrapper.__name__ = fn.__name__
    return wrapper


def _setitem(a: Tensor, index: Any, value: Any) -> tuple[Tensor, bool]:
    data = a.data
    a[index] = value
    return a, a.data is data


def _is_assignable(value: Any, shape: tuple[int, ...]) -> bool:
    try:
        np.broadcast_to(value, shape)
    except ValueError:
        return False
    return True


def _clone_and_modify(a: Tensor) -> tuple[Tensor, Tensor]:
    cloned = a.clone()
    cloned[0] = 42
    return a, cloned


def _svd(a: Tensor, **kwargs: Any) -> tuple[Tensor, Tensor, tuple[int, ...], tuple[int, ...]]:
    # U and Vh are defined up to a sign, so the singular values and the reconstructed matrix are compared
    u, s, vh = linalg.svd(a, **kwargs)
    k = s.shape[0]
    return s, (u[:, :k] * s) @ vh[:k], u.shape, vh.shape


def _method(name: str) -> Callable[..., Any]:
    def wrapper(a: Tensor, *args: Any, **kwargs: Any) -> Any:
        return getattr(a, name)(*args, **kwargs)

    return wrapper


def _method_and_function(name: str, args: tuple[Any, ...], **kwargs: Any) -> Iterator[Case]:
    """
    Generates cases for a method of nncf.Tensor and for the function with the same name.
    """
    yield Case(f"Tensor.{name}", _method(name), args, **kwargs)
    yield Case(f"numeric.{name}", getattr(numeric, name), args, **kwargs)


def _operator_cases() -> Iterator[Case]:
    for name, fn in ARITHMETIC_OPERATORS.items():
        # The dtype of `int / int` is float64 for numpy and float32 for torch
        check_int_dtype = name != "truediv"
        for other in (F32_2D_B, F32_ROW, Raw(F32_ROW), 2.0, 2, 0.0):
            yield Case(f"Tensor.__{name}__", fn, (F32_POS, other))
        for other in (I64_2D_B, I64_ROW, 2):
            yield Case(f"Tensor.__{name}__", fn, (I64_2D, other), check_dtype=check_int_dtype)
        for other in (Raw(F32_ROW), 2.0, 2, 0.0):
            yield Case(f"Tensor.__r{name}__", fn, (other, F32_POS))
        yield Case(f"Tensor.__r{name}__", fn, (2, I64_2D), check_dtype=check_int_dtype)

    for name, fn in INPLACE_OPERATORS.items():
        for other in (F32_2D_B, F32_ROW, Raw(F32_ROW), 2.0):
            yield Case(f"Tensor.__{name}__", _inplace(fn), (F32_POS, other))

    for name, fn in BITWISE_OPERATORS.items():
        for other in (BOOL_2D_B, Raw(BOOL_2D_B), True):
            yield Case(f"Tensor.__{name}__", fn, (BOOL_2D, other))
            yield Case(f"Tensor.__r{name}__", fn, (other, BOOL_2D))
        for other in (I64_2D_B, 3):
            yield Case(f"Tensor.__{name}__", fn, (I64_2D, other))
        yield Case(f"Tensor.__r{name}__", fn, (3, I64_2D))

    for name, fn in SHIFT_OPERATORS.items():
        for other in (1, I64_ROW, Raw(I64_ROW)):
            yield Case(f"Tensor.__{name}__", fn, (I64_2D_B, other))
        yield Case(f"Tensor.__r{name}__", fn, (Raw(I64_2D_B), I64_ROW))

    for name, fn in COMPARISON_OPERATORS.items():
        for other in (F32_2D_B, F32_ROW, Raw(F32_2D_B), 1.5):
            yield Case(f"Tensor.__{name}__", fn, (F32_2D, other))
        for other in (I64_2D_B, 2):
            yield Case(f"Tensor.__{name}__", fn, (I64_2D, other))
        yield Case(f"Tensor.__{SWAPPED_COMPARISON[name]}__", fn, (1.5, F32_2D))

    yield Case("Tensor.__matmul__", operator.matmul, (F32_2D, F32_2D_B.T))
    yield Case("Tensor.__matmul__", operator.matmul, (F32_2D, F32_ROW))
    yield Case("Tensor.__matmul__", operator.matmul, (F32_ROW, F32_ROW))
    yield Case("Tensor.__matmul__", operator.matmul, (F32_2D, Raw(F32_ROW)))
    yield Case("Tensor.__rmatmul__", operator.matmul, (Raw(F32_2D), F32_2D_B.T))

    for data in (F32_2D, I64_2D):
        yield Case("Tensor.__neg__", operator.neg, (data,))
        yield Case("Tensor.__abs__", abs, (-data,))
    for data in (BOOL_2D, I64_2D):
        yield Case("Tensor.__invert__", operator.invert, (data,))


def _tensor_cases() -> Iterator[Case]:
    for data in (F32_0D, F32_EMPTY, F32_1D, F32_2D, F32_3D):
        yield Case("Tensor.shape", operator.attrgetter("shape"), (data,))
        yield Case("Tensor.ndim", operator.attrgetter("ndim"), (data,))
        yield Case("Tensor.size", operator.attrgetter("size"), (data,))
        yield Case("numeric.size", numeric.size, (data,))
    for dtype in NUMPY_DTYPES:
        data = np.array([1, 2], dtype=dtype)
        yield Case("Tensor.dtype", operator.attrgetter("dtype"), (data,))
        yield Case("numeric.dtype", numeric.dtype, (data,))

    for data in (F32_0D, I64_0D, BOOL_0D, np.array(0.0, dtype=np.float32), np.array([1]), np.array([0])):
        yield Case("Tensor.__bool__", bool, (data,))
    yield Case("Tensor.__bool__", bool, (F32_1D,), raises=(ValueError, RuntimeError))

    for data in (F32_EMPTY, F32_1D, F32_2D, F32_3D):
        yield Case("Tensor.__len__", len, (data,))
        yield Case("Tensor.__iter__", list, (data,))
    yield Case("Tensor.__len__", len, (F32_0D,), raises=TypeError)
    yield Case("Tensor.__iter__", iter, (F32_0D,), raises=TypeError)

    for index in INDEXES:
        yield Case("Tensor.__getitem__", operator.getitem, (I64_2D, index))
        for value in (42, I64_0D, I64_ROW):
            if not _is_assignable(value, I64_2D[index].shape):
                continue
            yield Case("Tensor.__setitem__", _setitem, (I64_2D, index, value))
    yield Case("Tensor.__getitem__", operator.getitem, (I64_2D, 5), raises=IndexError)


def _method_cases() -> Iterator[Case]:
    for axis in (None, 0, -1, (0, 3)):
        yield from _method_and_function("squeeze", (I64_SQUEEZE,), kwargs={"axis": axis})
    yield from _method_and_function("squeeze", (I64_SQUEEZE, 0))
    for axis in (1, (0, 1)):
        yield from _method_and_function("squeeze", (I64_SQUEEZE,), kwargs={"axis": axis}, raises=ValueError)
    for axis in (42, (0, 42)):
        yield from _method_and_function("squeeze", (I64_SQUEEZE,), kwargs={"axis": axis}, raises=IndexError)

    for data in (F32_0D, F32_1D, F32_3D):
        yield from _method_and_function("flatten", (data,))
        yield from _method_and_function("clone", (data,))
        yield from _method_and_function("tolist", (data,))
        yield from _method_and_function(
            "as_numpy_tensor",
            (data,),
            check_device=False,
            expected_backend=TensorBackend.numpy,
            expected_device=TensorDeviceType.CPU,
        )
    yield from _method_and_function("tolist", (I64_2D,))
    yield from _method_and_function(
        "as_numpy_tensor",
        (F32_EMPTY,),
        check_device=False,
        expected_backend=TensorBackend.numpy,
        expected_device=TensorDeviceType.CPU,
    )
    yield Case("Tensor.clone", _clone_and_modify, (I64_2D,))

    for name in ("max", "min"):
        yield from _method_and_function(name, (F32_3D,))
        yield from _method_and_function(name, (F32_3D, 1, True))
        yield from _method_and_function(name, (I64_2D,), kwargs={"axis": 0})
        for axis, keepdims in itertools.product(AXES_3D, KEEPDIMS):
            yield from _method_and_function(name, (F32_3D,), kwargs={"axis": axis, "keepdims": keepdims})
        yield from _method_and_function(name, (F32_0D,), kwargs={"keepdims": True})

    for data in (F32_2D, I64_2D - 3, F32_0D):
        yield from _method_and_function("abs", (data,))

    for data in (F32_EMPTY, F32_0D, F32_1D, F32_2D):
        yield from _method_and_function("isempty", (data,))

    for dtype in DTYPES:
        yield from _method_and_function("astype", (F32_POS, dtype))
        yield from _method_and_function("astype", (I64_2D, dtype))

    for data, dtype in (
        (F32_2D, TensorDataType.int32),
        (F32_2D, TensorDataType.uint8),
        (I64_2D, TensorDataType.float64),
        (I64_2D, TensorDataType.int32),
    ):
        yield from _method_and_function("view", (data, dtype))

    for shape in (6, (6,), (-1,), (3, 2), (1, 6), (2, -1), (1, 2, 3, 1)):
        yield from _method_and_function("reshape", (F32_2D, shape))

    for data in (F32_0D, I64_0D, BOOL_0D, np.array([2.5], dtype=np.float64), np.array([[7]], dtype=np.int32)):
        yield from _method_and_function("item", (data,))


def _numeric_cases() -> Iterator[Case]:
    for minlength in (0, 10):
        yield Case("numeric.bincount", numeric.bincount, (I64_COUNTS,), {"weights": None, "minlength": minlength})
        weights = np.arange(len(I64_COUNTS), dtype=np.float32)
        yield Case("numeric.bincount", numeric.bincount, (I64_COUNTS,), {"weights": weights, "minlength": minlength})

    for repeats, axis in ((2, None), (2, 0), (3, 1), (I64_ROW, 1), (np.array([2, 1]), 0)):
        yield Case("numeric.repeat", numeric.repeat, (F32_2D, repeats), {"axis": axis})

    for data in (F32_0D, F32_1D, F32_2D):
        yield Case("numeric.atleast_1d", numeric.atleast_1d, (data,))
        yield Case("numeric.ones_like", numeric.ones_like, (data,))
        yield Case("numeric.zeros_like", numeric.zeros_like, (data,))
    yield Case("numeric.ones_like", numeric.ones_like, (I64_2D,))
    yield Case("numeric.zeros_like", numeric.zeros_like, (I64_2D,))

    for axis in (None, 0, 1, -1, (0, 1)):
        for data in (BOOL_2D, BOOL_2D_B, np.ones((2, 3), dtype=bool), np.zeros((2, 3), dtype=bool)):
            yield Case("numeric.all", numeric.all, (data,), {"axis": axis})
            yield Case("numeric.any", numeric.any, (data,), {"axis": axis})
        for data in (F32_ZEROS, BOOL_2D, I64_2D - 2):
            yield Case("numeric.count_nonzero", numeric.count_nonzero, (data,), {"axis": axis})

    for b in (F32_2D + 1e-4, Raw(F32_2D), F32_ROW, 1.5):
        for kwargs in ({}, {"rtol": 1e-2}, {"atol": 1e-2}, {"rtol": 0.0, "atol": 0.0}):
            yield Case("numeric.allclose", numeric.allclose, (F32_2D, b), kwargs)
            yield Case("numeric.isclose", numeric.isclose, (F32_2D, b), kwargs)
    for equal_nan in (False, True):
        yield Case("numeric.allclose", numeric.allclose, (F32_NAN, F32_NAN), {"equal_nan": equal_nan})
        yield Case("numeric.isclose", numeric.isclose, (F32_NAN, F32_NAN), {"equal_nan": equal_nan})

    for bins, range_ in itertools.product((3, 5), (None, (0.0, 5.0))):
        yield Case("numeric.histogram", numeric.histogram, (F32_1D,), {"bins": bins, "range": range_})

    for other in (F32_2D_B, F32_ROW, 1.0):
        yield Case("numeric.maximum", numeric.maximum, (F32_2D, other))
        yield Case("numeric.minimum", numeric.minimum, (F32_2D, other))
        yield Case("numeric.multiply", numeric.multiply, (F32_2D, other))
        yield Case("numeric.power", numeric.power, (F32_POS, other))
    yield Case("numeric.maximum", numeric.maximum, (I64_ROW, [2, 1, 4]))
    yield Case("numeric.minimum", numeric.minimum, (I64_ROW, [2, 1, 4]))

    yield Case("numeric.where", numeric.where, (BOOL_2D, F32_2D, F32_2D_B))
    yield Case("numeric.where", numeric.where, (BOOL_2D, F32_2D, 0.0))
    yield Case("numeric.where", numeric.where, (BOOL_2D, 1.0, F32_2D_B))
    yield Case("numeric.where", numeric.where, (BOOL_2D, 1.0, 0.0), check_dtype=False)

    for data in (BOOL_2D, F32_ZEROS, F32_1D):
        yield Case("numeric.nonzero", numeric.nonzero, (data,))
    for data in (F32_ZEROS, I64_2D - 3):
        yield Case("numeric.sign", numeric.sign, (data,))

    for axis in (0, 1, 2, -1):
        yield Case("numeric.stack", numeric.stack, ([F32_2D, F32_2D_B],), {"axis": axis})
        yield Case("numeric.unstack", numeric.unstack, (F32_3D,), {"axis": axis})
        yield Case("numeric.cumsum", numeric.cumsum, (F32_3D,), {"axis": axis})
        yield Case("numeric.unsqueeze", numeric.unsqueeze, (F32_2D,), {"axis": axis})
        yield Case("numeric.expand_dims", numeric.expand_dims, (F32_2D,), {"axis": axis})
        yield Case("numeric.argmin", numeric.argmin, (F32_3D,), {"axis": axis})
    yield Case("numeric.stack", numeric.stack, ([F32_2D, F32_2D_B, F32_POS],))
    yield Case("numeric.stack", numeric.stack, ((F32_2D, F32_2D_B),))
    yield Case("numeric.unstack", numeric.unstack, (F32_3D,))
    yield Case("numeric.argmin", numeric.argmin, (F32_3D,))
    yield Case("numeric.expand_dims", numeric.expand_dims, (F32_2D,), {"axis": (0, 1)})
    yield Case("numeric.expand_dims", numeric.expand_dims, (F32_2D,), {"axis": (0, 3)})
    for data, axis in (
        (F32_0D, 0),
        (F32_0D, -1),
        (F32_0D, (0, 1)),
        (F32_ROW, -2),
        (F32_ROW, (0, 1, 2)),
        (F32_ROW, (0, 1, 3)),
        (I64_SQUEEZE, -4),
        (I64_SQUEEZE, (0, 3, -5)),
    ):
        yield Case("numeric.expand_dims", numeric.expand_dims, (data, axis))
    for axis in (2, -3, (0, 10), (0, 0)):
        yield Case("numeric.expand_dims", numeric.expand_dims, (F32_ROW, axis), raises=ValueError)

    for axis in (0, 1, -1):
        yield Case("numeric.concatenate", numeric.concatenate, ([F32_2D, F32_2D_B],), {"axis": axis})
    yield Case("numeric.concatenate", numeric.concatenate, ([F32_2D, F32_2D_B, F32_POS],))

    for source, destination in ((0, -1), (0, 2), (2, 0), ((0, 1), (1, 0)), ((0, 1), (-1, -2))):
        yield Case("numeric.moveaxis", numeric.moveaxis, (F32_3D, source, destination))

    for axis, keepdims in itertools.product(AXES_3D, KEEPDIMS):
        kwargs = {"axis": axis, "keepdims": keepdims}
        for dtype in (None, TensorDataType.float64):
            yield Case("numeric.mean", numeric.mean, (F32_3D,), {**kwargs, "dtype": dtype})
        yield Case("numeric.median", numeric.median, (F32_3D,), kwargs)
        yield Case("numeric.sum", numeric.sum, (F32_3D,), kwargs)
        for ddof in (0, 1):
            yield Case("numeric.var", numeric.var, (F32_3D,), {**kwargs, "ddof": ddof})
        for q in (0.5, [0.1, 0.9], (0.25, 0.75)):
            yield Case("numeric.quantile", numeric.quantile, (F32_3D, q), kwargs)
        for q in (50.0, [10.0, 90.0]):
            yield Case("numeric.percentile", numeric.percentile, (F32_3D, q), kwargs)
    yield Case("numeric.mean", numeric.mean, (F32_3D,))
    yield Case("numeric.median", numeric.median, (F32_3D,))
    for data, axis in itertools.product((I64_2D, F64_2X3, F16_3D[0]), (None, 0, 1)):
        yield Case("numeric.median", numeric.median, (data,), {"axis": axis})
    yield Case("numeric.sum", numeric.sum, (F32_3D,))
    yield Case("numeric.sum", numeric.sum, (I64_2D,), {"axis": 0})
    yield Case("numeric.var", numeric.var, (F32_3D,))
    yield Case("numeric.quantile", numeric.quantile, (F32_3D, 0.5))
    for axis, keepdims in itertools.product((None, 0, (0, 1)), KEEPDIMS):
        kwargs = {"axis": axis, "keepdims": keepdims}
        yield Case("numeric.quantile", numeric.quantile, (F16_3D, [0.1, 0.9]), kwargs, rtol=1e-3)
        yield Case("numeric.percentile", numeric.percentile, (F16_3D, [10.0, 90.0]), kwargs, rtol=1e-3)

    for axis, keepdims in itertools.product((None, 0, 1, (0, 1)), KEEPDIMS):
        kwargs = {"axis": axis, "keepdims": keepdims}
        for data in (F16_2D, F32_2D, F64_2X3, I64_2D, BOOL_2D):
            yield Case("numeric.masked_mean", numeric.masked_mean, (data, MASK_2D), kwargs)
            yield Case("numeric.masked_median", numeric.masked_median, (data, MASK_2D), kwargs)

    yield Case("numeric.floor", numeric.floor, (F32_FRAC,))
    yield Case("numeric.ceil", numeric.ceil, (F32_FRAC,))
    yield Case("numeric.round", numeric.round, (F32_FRAC,))
    for decimals in (0, 1, 2):
        yield Case("numeric.round", numeric.round, (F32_FRAC,), {"decimals": decimals})
    yield Case("numeric.log2", numeric.log2, (F32_POS,))
    yield Case("numeric.log2", numeric.log2, (F32_0D,))

    for dtype in (np.float16, np.float32, np.float64):
        yield Case("numeric.finfo", numeric.finfo, (np.array([1.0], dtype=dtype),))

    for a_min, a_max in ((-1.0, 2.0), (F32_2D_B - 1.0, F32_2D_B + 1.0)):
        yield Case("numeric.clip", numeric.clip, (F32_2D, a_min, a_max))
    yield Case("numeric.clip", numeric.clip, (F32_2D, F32_ROW, None))
    yield Case("numeric.clip", numeric.clip, (F32_2D, None, F32_ROW))
    for data in (I64_2D, F32_2D):
        yield Case("numeric.clip", numeric.clip, (data, F64_2X3 + 0.5, F64_2X3 + 1.5))
    # A 0-d bound, e.g. a result of quantile, takes part in the type promotion as any other array
    for a_min, a_max in ((F64_0D, None), (None, F64_0D)):
        for data in (F32_0D, I64_2D):
            yield Case("numeric.clip", numeric.clip, (data, a_min, a_max))
    for data in (F32_0D, F32_ROW[:1], F32_2D, I64_2D):
        yield Case("numeric.clip", numeric.clip, (data, F64_0D, F64_2X3 + 2.0))
    yield Case("numeric.clip", numeric.clip, (F32_2D, F32_0D, 4.5))

    yield Case("numeric.as_tensor_like", numeric.as_tensor_like, (F32_2D, [1, 2, 3]))
    yield Case("numeric.as_tensor_like", numeric.as_tensor_like, (I64_2D, [[1, 2], [3, 4]]))

    yield Case("numeric.matmul", numeric.matmul, (F32_2D, F32_2D_B.T))
    yield Case("numeric.matmul", numeric.matmul, (F32_2D, F32_ROW))
    yield Case("numeric.matmul", numeric.matmul, (F32_ROW, F32_ROW))

    for data in (F32_0D, F32_1D, F32_2D):
        yield Case("numeric.transpose", numeric.transpose, (data,))
    for axes in (None, (1, 0, 2), (2, 0, 1)):
        yield Case("numeric.transpose", numeric.transpose, (F32_3D,), {"axes": axes})

    for axis, descending, stable in itertools.product((-1, 0, 1), (False, True), (False, True)):
        kwargs = {"axis": axis, "descending": descending, "stable": stable}
        yield Case("numeric.argsort", numeric.argsort, (F32_3D,), kwargs)
    yield Case("numeric.argsort", numeric.argsort, (F32_1D,))

    for data, k in itertools.product((F32_1D, I64_SQUARE), (0, 1, -1)):
        yield Case("numeric.diag", numeric.diag, (data,), {"k": k})
    yield Case("numeric.diag", numeric.diag, (I64_SQUARE,))

    yield Case("numeric.logical_or", numeric.logical_or, (BOOL_2D, BOOL_2D_B))

    for side in ("left", "right"):
        yield Case("numeric.searchsorted", numeric.searchsorted, (SORTED_1D, SEARCH_VALUES), {"side": side})
        kwargs = {"side": side, "sorter": UNSORTED_1D_SORTER}
        yield Case("numeric.searchsorted", numeric.searchsorted, (UNSORTED_1D, SEARCH_VALUES), kwargs)
    yield Case("numeric.searchsorted", numeric.searchsorted, (SORTED_1D, SEARCH_VALUES))
    yield Case("numeric.searchsorted", numeric.searchsorted, (SORTED_1D, SEARCH_VALUES, "error"), raises=ValueError)
    yield Case("numeric.searchsorted", numeric.searchsorted, (F32_2D, SEARCH_VALUES), raises=ValueError)


def _creation_cases() -> Iterator[Case]:
    for dtype in (None, *DTYPES):
        # The default dtype is float64 for numpy and float32 for torch
        params: dict[str, Any] = {"check_dtype": dtype is not None}
        kwargs = {"backend": Placeholder.BACKEND, "dtype": dtype, "device": Placeholder.DEVICE}
        yield Case("numeric.zeros", numeric.zeros, ((2, 3),), kwargs, **params)
        yield Case("numeric.eye", numeric.eye, (3,), kwargs, **params)
        yield Case("numeric.eye", numeric.eye, (2, 4), kwargs, **params)
        yield Case("numeric.tensor", numeric.tensor, ([[1, 2], [3, 4]],), kwargs, check_dtype=True)
        yield Case("numeric.tensor", numeric.tensor, ([1.0, 2.0],), kwargs, **params)
        yield Case("numeric.arange", numeric.arange, (5,), kwargs, check_dtype=True)
        yield Case("numeric.arange", numeric.arange, (1, 5), kwargs, check_dtype=True)
        yield Case("numeric.arange", numeric.arange, (0, 10, 3), kwargs, check_dtype=True)
    for dtype in (None, TensorDataType.float32, TensorDataType.float64):
        params = {"check_dtype": dtype is not None}
        kwargs = {"backend": Placeholder.BACKEND, "dtype": dtype, "device": Placeholder.DEVICE}
        yield Case("numeric.linspace", numeric.linspace, (0.0, 1.0, 5), kwargs, **params)
        yield Case("numeric.linspace", numeric.linspace, (-2.0, 2.0, 1), kwargs, **params)
        yield Case("numeric.linspace", numeric.linspace, (-2, 2, 6), kwargs, **params)
        yield Case("numeric.arange", numeric.arange, (0.0, 2.0, 0.5), kwargs, **params)
        yield Case("numeric.arange", numeric.arange, (2, -1, -1), kwargs, check_dtype=True)
        yield Case("numeric.eye", numeric.eye, (2, 1), kwargs, **params)
        yield Case("numeric.eye", numeric.eye, (1, 2), kwargs, **params)
    # Without dtype and device the defaults of the backend are used
    params = {"check_dtype": False, "check_device": False}
    yield Case("numeric.zeros", numeric.zeros, ((2, 3),), {"backend": Placeholder.BACKEND}, **params)
    yield Case("numeric.eye", numeric.eye, (3,), {"backend": Placeholder.BACKEND}, **params)

    for data in (F32_2D, I64_2D, BOOL_2D, F32_0D):
        kwargs = {"backend": Placeholder.BACKEND}
        yield Case(
            "numeric.from_numpy",
            numeric.from_numpy,
            (Keep(data),),
            kwargs,
            check_device=False,
            expected_device=TensorDeviceType.CPU,
        )


def _linalg_cases() -> Iterator[Case]:
    inf = float("inf")
    for ord_, keepdims in itertools.product((None, 0, 1, 2, inf, -inf), KEEPDIMS):
        yield Case("linalg.norm", linalg.norm, (F64_1D,), {"ord": ord_, "keepdims": keepdims})
        for axis in (0, 1, -1):
            yield Case("linalg.norm", linalg.norm, (F64_2X3,), {"ord": ord_, "axis": axis, "keepdims": keepdims})
    for ord_, keepdims in itertools.product((None, "fro", "nuc", 1, -1, 2, -2, inf, -inf), KEEPDIMS):
        yield Case("linalg.norm", linalg.norm, (F64_2X3,), {"ord": ord_, "axis": (0, 1), "keepdims": keepdims})
    for ord_, keepdims in itertools.product((None, "fro", "nuc"), KEEPDIMS):
        yield Case("linalg.norm", linalg.norm, (F64_2X3,), {"ord": ord_, "keepdims": keepdims})
    yield Case("linalg.norm", linalg.norm, (F64_2X3,))
    yield Case("linalg.norm", linalg.norm, (F32_2D,))

    for data, keepdims in itertools.product((F64_3D, F64_4D), KEEPDIMS):
        for ord_, axis in itertools.product((None, 0, 1, 2, inf, -inf), (0, 1, -1)):
            yield Case("linalg.norm", linalg.norm, (data,), {"ord": ord_, "axis": axis, "keepdims": keepdims})
        for ord_, axis in itertools.product((None, "fro", "nuc", 1, -1, 2, -2, inf, -inf), ((0, 1), (1, 2), (0, 2))):
            yield Case("linalg.norm", linalg.norm, (data,), {"ord": ord_, "axis": axis, "keepdims": keepdims})
        yield Case("linalg.norm", linalg.norm, (data,), {"keepdims": keepdims})

    # Differ behavior in numpy 2.2 and 2.5, but empty arrays are generally not used
    # for ord_ in (None, 0, 1, 2):
    #     yield Case("linalg.norm", linalg.norm, (F64_EMPTY,), {"ord": ord_})
    # yield Case("linalg.norm", linalg.norm, (F64_EMPTY,), {"ord": inf}, raises=(ValueError, RuntimeError))

    for data, ord_ in itertools.product((F64_INF, F64_NAN), (None, 0, 1, 2, inf, -inf)):
        yield Case("linalg.norm", linalg.norm, (data.flatten(),), {"ord": ord_})
        for axis in (0, 1):
            yield Case("linalg.norm", linalg.norm, (data,), {"ord": ord_, "axis": axis})

    yield Case("linalg.cholesky", linalg.cholesky, (F64_SPD,))
    yield Case("linalg.cholesky_inverse", linalg.cholesky_inverse, (F64_SPD_LOWER,))
    for upper in (False, True):
        factor = F64_SPD_UPPER if upper else F64_SPD_LOWER
        yield Case("linalg.cholesky", linalg.cholesky, (F64_SPD,), {"upper": upper})
        yield Case("linalg.cholesky_inverse", linalg.cholesky_inverse, (factor,), {"upper": upper})

    yield Case("linalg.inv", linalg.inv, (F64_SPD,))
    for data in (F64_2X3, F64_3X2, F64_SPD):
        yield Case("linalg.pinv", linalg.pinv, (data,))
        yield Case("linalg.svd", _svd, (data,))
        for full_matrices in (False, True):
            yield Case("linalg.svd", _svd, (data,), {"full_matrices": full_matrices})

    yield Case("linalg.lstsq", linalg.lstsq, (F64_3X2, F64_3X2[:, :1] * 2.0))
    yield Case("linalg.lstsq", linalg.lstsq, (F64_3X2, F64_2X3.T), {"driver": None})
    yield Case("linalg.lstsq", linalg.lstsq, (F64_SPD, F64_2X3.T), {"driver": None})


CASES = [
    *_operator_cases(),
    *_tensor_cases(),
    *_method_cases(),
    *_numeric_cases(),
    *_creation_cases(),
    *_linalg_cases(),
]


def _map_float32_arrays(obj: Any, dtype: np.dtype) -> Any:
    if isinstance(obj, Raw):
        return Raw(_map_float32_arrays(obj.data, dtype))
    if isinstance(obj, Keep):
        return Keep(_map_float32_arrays(obj.data, dtype))
    if isinstance(obj, np.ndarray):
        return obj.astype(dtype) if obj.dtype == np.float32 else obj
    if isinstance(obj, tuple):
        return tuple(_map_float32_arrays(item, dtype) for item in obj)
    if isinstance(obj, list):
        return [_map_float32_arrays(item, dtype) for item in obj]
    if isinstance(obj, dict):
        return {key: _map_float32_arrays(value, dtype) for key, value in obj.items()}
    return obj


def _contains_float32(obj: Any) -> bool:
    if isinstance(obj, (Raw, Keep)):
        return _contains_float32(obj.data)
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.float32
    if isinstance(obj, (tuple, list)):
        return any(_contains_float32(item) for item in obj)
    if isinstance(obj, dict):
        return any(_contains_float32(value) for value in obj.values())
    return False


_FLOAT_DTYPE_VARIANT_EXCLUSIONS = {
    "Tensor.dtype",
    "Tensor.view",
    "linalg.cholesky",
    "linalg.cholesky_inverse",
    "linalg.inv",
    "linalg.lstsq",
    "linalg.norm",
    "linalg.pinv",
    "linalg.svd",
    "numeric.dtype",
    "numeric.finfo",
    "numeric.view",
}
_FLOAT16_VARIANT_EXCLUSIONS = {"numeric.histogram"}


def _add_float_dtype_variants(cases: list[Case]) -> list[Case]:
    variants = []
    for case in cases:
        variants.append(case)
        if case.target in _FLOAT_DTYPE_VARIANT_EXCLUSIONS or not (
            _contains_float32(case.args) or _contains_float32(case.kwargs)
        ):
            continue
        for dtype in (np.float16, np.float64):
            if dtype is np.float16 and case.target in _FLOAT16_VARIANT_EXCLUSIONS:
                continue
            variants.append(
                replace(
                    case,
                    args=_map_float32_arrays(case.args, np.dtype(dtype)),
                    kwargs=_map_float32_arrays(case.kwargs, np.dtype(dtype)),
                    rtol=max(case.rtol, 1e-3) if dtype is np.float16 else case.rtol,
                    atol=max(case.atol, 1e-3) if dtype is np.float16 else case.atol,
                )
            )
    return variants


CASES = _add_float_dtype_variants(CASES)

# Functions that can not be compared with numpy and are covered by the dedicated tests
DEDICATED_TESTS = {
    "Tensor.__init__": "test_init",
    "Tensor.data": "test_init",
    "Tensor.__str__": "test_str_and_repr",
    "Tensor.__repr__": "test_str_and_repr",
    "Tensor.device": "test_device_and_backend",
    "Tensor.backend": "test_device_and_backend",
    "numeric.device": "test_device_and_backend",
    "numeric.backend": "test_device_and_backend",
    "io.save_file": "test_save_and_load_file",
    "io.load_file": "test_save_and_load_file",
    "Tensor.as_openvino_tensor": "tests/openvino/test_tensor.py",
}

# Data types that are supported only by the OpenVINO backend
OPENVINO_DTYPES = [
    TensorDataType.int2,
    TensorDataType.int3,
    TensorDataType.int4,
    TensorDataType.uint4,
    TensorDataType.uint6,
    TensorDataType.nf4,
    TensorDataType.f4e2m1,
    TensorDataType.f8e8m0,
    TensorDataType.f8e4m3,
    TensorDataType.f8e5m2,
]

MEAN_PER_CHANNEL_4D = [
    [[[9.0, 6.0], [8.0, 5.0]], [[3.0, 9.0], [4.0, 6.0]]],
    [[[3.0, 9.0], [9.0, 2.0]], [[2.0, 4.0], [2.0, 5.0]]],
]


def _get_public_api() -> set[str]:
    api = set()
    for module in (numeric, linalg, io):
        prefix = module.__name__.rsplit(".", maxsplit=1)[-1]
        for name, obj in vars(module).items():
            if inspect.isfunction(obj) and obj.__module__ == module.__name__ and not name.startswith("_"):
                api.add(f"{prefix}.{name}")
    for name, obj in vars(Tensor).items():
        if callable(obj) or isinstance(obj, property):
            api.add(f"Tensor.{name}")
    return api


class TemplateTestNNCFTensorVsNumpy:
    @staticmethod
    @abstractmethod
    def to_tensor(x: np.ndarray) -> Any:
        """
        Converts numpy.ndarray to the tensor of the tested backend, keeping the dtype.
        """

    @staticmethod
    @abstractmethod
    def backend() -> TensorBackend:
        pass

    @staticmethod
    @abstractmethod
    def device() -> TensorDeviceType:
        pass

    @pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
    def test_matches_numpy(self, case: Case) -> None:
        ref_args = _prepare(case.args, lambda x: x, TensorBackend.numpy, TensorDeviceType.CPU)
        ref_kwargs = _prepare(case.kwargs, lambda x: x, TensorBackend.numpy, TensorDeviceType.CPU)
        args = _prepare(case.args, self.to_tensor, self.backend(), self.device())
        kwargs = _prepare(case.kwargs, self.to_tensor, self.backend(), self.device())

        if case.raises is not None:
            with pytest.raises(case.raises):
                case.fn(*ref_args, **ref_kwargs)
            with pytest.raises(case.raises):
                case.fn(*args, **kwargs)
            return

        ref = case.fn(*ref_args, **ref_kwargs)
        res = case.fn(*args, **kwargs)

        _assert_matches(res, ref, case, self.device())

    def test_all_functions_are_covered(self) -> None:
        covered = {c.target for c in CASES} | DEDICATED_TESTS.keys()
        assert not _get_public_api() - covered

    def test_init(self) -> None:
        data = self.to_tensor(F32_2D)
        tensor = Tensor(data)
        assert tensor.data is data
        assert Tensor(tensor).data is data

    def test_str_and_repr(self) -> None:
        data = self.to_tensor(I64_ROW)
        tensor = Tensor(data)
        assert str(tensor) == f"nncf.Tensor({data})"
        assert repr(tensor) == f"nncf.Tensor({data!r})"

    def test_device_and_backend(self) -> None:
        tensor = Tensor(self.to_tensor(F32_2D))
        assert tensor.device == numeric.device(tensor) == self.device()
        assert tensor.backend == numeric.backend(tensor) == self.backend()

    def test_save_and_load_file(self, tmp_path: Path) -> None:
        data = {"float": F32_2D, "int": I64_2D}
        file_path = tmp_path / "tensors.safetensors"

        io.save_file({k: Tensor(self.to_tensor(v)) for k, v in data.items()}, file_path)

        case = Case("io.load_file", io.load_file, (file_path,))
        ref = {k: Tensor(v) for k, v in data.items()}
        res = io.load_file(file_path, backend=self.backend(), device=self.device())
        _assert_matches(res, ref, case, self.device())
        res_numpy = io.load_file(file_path, backend=TensorBackend.numpy)
        _assert_matches(res_numpy, ref, case, TensorDeviceType.CPU)

    def test_save_and_load_symlink_error(self, tmp_path: Path) -> None:
        symlink_path = tmp_path / "symlink_tensors"
        symlink_path.symlink_to(tmp_path / "tensors")
        data = {"key": Tensor(self.to_tensor(I64_ROW))}

        with pytest.raises(nncf.ValidationError, match="symbolic link"):
            io.save_file(data, symlink_path)
        with pytest.raises(nncf.ValidationError, match="symbolic link"):
            io.load_file(symlink_path, backend=self.backend())

    def test_not_implemented(self) -> None:
        with pytest.raises(NotImplementedError, match="is not implemented for"):
            numeric.device({})

    def _get_supported_dtypes(self) -> list[TensorDataType]:
        unsupported = list(OPENVINO_DTYPES)
        if self.backend() == TensorBackend.numpy:
            unsupported.append(TensorDataType.bfloat16)
        return [dtype for dtype in TensorDataType if dtype not in unsupported]

    def test_zeros_for_all_dtypes(self) -> None:
        for dtype in self._get_supported_dtypes():
            tensor = numeric.zeros((2, 2), backend=self.backend(), dtype=dtype, device=self.device())
            assert tensor.device == self.device()
            assert tensor.backend == self.backend()
            assert tensor.dtype == dtype
            assert tensor.shape == (2, 2)
            assert numeric.all(tensor == 0)

    def test_eye_for_all_dtypes(self) -> None:
        for dtype in self._get_supported_dtypes():
            if dtype in (TensorDataType.uint16, TensorDataType.uint32):
                continue
            tensor = numeric.eye(2, 3, backend=self.backend(), dtype=dtype, device=self.device())
            assert tensor.device == self.device()
            assert tensor.backend == self.backend()
            assert tensor.dtype == dtype
            assert numeric.allclose(tensor, [[1, 0, 0], [0, 1, 0]])

    @pytest.mark.parametrize(
        "val, axis, ref",
        (
            ([[9.0, 9.0], [7.0, 1.0]], 0, [8.0, 5.0]),
            ([[[9.0, 9.0], [0.0, 3.0]], [[5.0, 1.0], [7.0, 1.0]]], 0, [5.25, 3.5]),
            ([[[9.0, 9.0], [0.0, 3.0]], [[5.0, 1.0], [7.0, 1.0]]], 2, [5.25, 3.5]),
            (MEAN_PER_CHANNEL_4D, 0, [6.25, 4.5]),
            (MEAN_PER_CHANNEL_4D, 1, [6.375, 4.375]),
            (MEAN_PER_CHANNEL_4D, -1, [5.0, 5.75]),
        ),
    )
    def test_mean_per_channel(self, val: list[Any], axis: int, ref: list[float]) -> None:
        tensor = Tensor(self.to_tensor(np.array(val, dtype=np.float32)))
        res = s_fns.mean_per_channel(tensor, axis)
        assert isinstance(res, Tensor)
        assert res.device == self.device()
        assert numeric.allclose(res, ref)

    @pytest.mark.parametrize("axis", (3, 4, -4, -5))
    def test_mean_per_channel_incorrect_axis(self, axis: int) -> None:
        tensor = Tensor(self.to_tensor(np.zeros((2, 2, 2), dtype=np.float32)))
        with pytest.raises(ValueError, match="is out of bounds for array of dimension"):
            s_fns.mean_per_channel(tensor, axis)
