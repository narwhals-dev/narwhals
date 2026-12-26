from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from packaging.version import Version as PkgVersion

pytest.importorskip("numpy")
import numpy as np

import narwhals as nw
from tests.utils import NUMPY_VERSION, PANDAS_VERSION, ConstructorEager

if TYPE_CHECKING:
    from typing_extensions import CapsuleType

    from narwhals._translate import DLPackExportable
    from narwhals.typing import _NDArray

# numpy<1.24 raises `TypeError` for dtypes DLPack can't represent.
NUMPY_UNSUPPORTED_DTYPE_ERROR = (
    BufferError if NUMPY_VERSION >= PkgVersion("1.24") else TypeError
)


class UnversionedConsumerView:
    """Call `__dlpack__` the way consumers older than DLPack 1.0 do."""

    def __init__(self, producer: DLPackExportable) -> None:
        self._producer = producer

    def __dlpack__(self, *, stream: Any = None) -> CapsuleType:
        return self._producer.__dlpack__(stream=stream)

    def __dlpack_device__(self) -> tuple[int, int]:
        return self._producer.__dlpack_device__()


def from_dlpack(producer: DLPackExportable | UnversionedConsumerView) -> _NDArray[Any]:
    """Import on the producer's device, then move the result to the host."""
    if producer.__dlpack_device__()[0] != 1:  # pragma: no cover
        import cupy as cp

        return cp.from_dlpack(producer).get()  # type: ignore[no-any-return]
    return np.from_dlpack(producer)  # type: ignore[no-any-return]


def unsupported_dtype_error(s: nw.Series[Any]) -> type[Exception]:
    return BufferError if s.implementation.is_cudf() else NUMPY_UNSUPPORTED_DTYPE_ERROR


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([1, 2, 3], np.array([1, 2, 3], dtype="int64")),
        ([1.5, 2.0, 3.0], np.array([1.5, 2.0, 3.0])),
        ([True, False, True], np.array([True, False, True])),
        ([1, None, 3], np.array([1.0, np.nan, 3.0])),
    ],
)
def test_dlpack(
    request: pytest.FixtureRequest,
    constructor_eager: ConstructorEager,
    values: list[Any],
    expected: _NDArray[Any],
) -> None:
    if expected.dtype == bool and NUMPY_VERSION < PkgVersion("1.25"):  # pragma: no cover
        # numpy<1.25 can't export booleans via DLPack.
        request.applymarker(pytest.mark.xfail(raises=NUMPY_UNSUPPORTED_DTYPE_ERROR))
    s = nw.from_native(constructor_eager({"a": values}), eager_only=True)["a"]
    assert s.__dlpack_device__()[0] == (2 if s.implementation.is_cudf() else 1)
    result = from_dlpack(s)
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)


def test_dlpack_float32_with_nulls(
    request: pytest.FixtureRequest, constructor_eager: ConstructorEager
) -> None:
    if "pandas_pyarrow_constructor" in str(
        constructor_eager
    ) and PANDAS_VERSION < PkgVersion("2.2"):  # pragma: no cover
        # `Series.to_numpy` returns `object` for pyarrow-backed floats with nulls.
        request.applymarker(pytest.mark.xfail(raises=NUMPY_UNSUPPORTED_DTYPE_ERROR))
    df = nw.from_native(constructor_eager({"a": [1.5, None]}), eager_only=True)
    result = from_dlpack(df["a"].cast(nw.Float32))
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, np.array([1.5, np.nan], dtype=np.float32))


def test_dlpack_unversioned_consumer(constructor_eager: ConstructorEager) -> None:
    s = nw.from_native(constructor_eager({"a": [1, 2, 3]}), eager_only=True)["a"]
    result = from_dlpack(UnversionedConsumerView(s))
    np.testing.assert_array_equal(result, np.array([1, 2, 3]))
    # Unversioned consumers can't tell that shared memory is read-only.
    assert not np.shares_memory(result, s.to_numpy())


@pytest.mark.skipif(
    NUMPY_VERSION < PkgVersion("2.1"), reason="`copy` requires versioned DLPack"
)
def test_dlpack_is_writable_only_if_copied(constructor_eager: ConstructorEager) -> None:
    s = nw.from_native(constructor_eager({"a": [1, 2]}), eager_only=True)["a"]
    if s.implementation.is_cudf():  # pragma: no cover
        pytest.skip(reason="CuPy can't mark arrays as read-only")
    assert not np.from_dlpack(s).flags.writeable
    assert not np.from_dlpack(s, copy=False).flags.writeable
    result = np.from_dlpack(s, copy=True)
    result[0] = 99
    assert s.to_list() == [1, 2]
    with pytest.raises(BufferError):
        s.__dlpack__(copy=False)


@pytest.mark.parametrize("values", [["1", "2"], ["1", None], [True, None, False]])
def test_dlpack_unsupported_dtype(
    constructor_eager: ConstructorEager, values: list[str | None] | list[bool | None]
) -> None:
    s = nw.from_native(constructor_eager({"a": values}), eager_only=True)["a"]
    with pytest.raises(unsupported_dtype_error(s)):
        from_dlpack(s)


def test_dlpack_defers_to_native(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    received: dict[str, Any] = {}
    capsule = object()

    def native_dlpack(_self: pd.Series, **kwds: Any) -> object:
        received.update(kwds)
        return capsule

    monkeypatch.setattr(pd.Series, "__dlpack__", native_dlpack, raising=False)
    monkeypatch.setattr(
        pd.Series, "__dlpack_device__", lambda _self: (2, 0), raising=False
    )
    s = nw.from_native(pd.Series([1, 2, 3]), series_only=True)

    assert s.__dlpack_device__() == (2, 0)
    assert s.__dlpack__(max_version=(1, 0), copy=False) is capsule
    # Unset options are not forwarded, so older producers don't reject them.
    assert received == {"max_version": (1, 0), "copy": False}
