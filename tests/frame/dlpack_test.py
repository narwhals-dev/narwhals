from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from packaging.version import Version as PkgVersion

pytest.importorskip("numpy")
import numpy as np

import narwhals as nw
from tests.utils import NUMPY_VERSION, ConstructorEager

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


def unsupported_dtype_error(df: nw.DataFrame[Any]) -> type[Exception]:
    return BufferError if df.implementation.is_cudf() else NUMPY_UNSUPPORTED_DTYPE_ERROR


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ({"a": [1, 2, 3]}, np.array([[1], [2], [3]], dtype="int64")),
        (
            {"a": [1, 2, 3], "b": [4, 5, 6]},
            np.array([[1, 4], [2, 5], [3, 6]], dtype="int64"),
        ),
        ({"a": [1, 2, 3], "b": [4.5, 5.0, 6.0]}, np.array([[1, 4.5], [2, 5], [3, 6]])),
        (
            {"a": [True, False, True], "b": [False, False, True]},
            np.array([[True, False], [False, False], [True, True]]),
        ),
        ({"a": [1, None, 3], "b": [4, 5, 6]}, np.array([[1, 4], [np.nan, 5], [3, 6]])),
    ],
)
def test_dlpack(
    request: pytest.FixtureRequest,
    constructor_eager: ConstructorEager,
    data: dict[str, Any],
    expected: _NDArray[Any],
) -> None:
    if expected.dtype == bool and NUMPY_VERSION < PkgVersion("1.25"):  # pragma: no cover
        # numpy<1.25 can't export booleans via DLPack.
        request.applymarker(pytest.mark.xfail(raises=NUMPY_UNSUPPORTED_DTYPE_ERROR))
    if expected.dtype == bool and any(
        name in str(constructor_eager) for name in ("nullable", "_pyarrow_constructor")
    ):
        # `DataFrame.to_numpy` returns `object` for pandas `boolean` and `bool[pyarrow]`
        # columns, unlike `Series.to_numpy`.
        request.applymarker(pytest.mark.xfail(raises=NUMPY_UNSUPPORTED_DTYPE_ERROR))
    df = nw.from_native(constructor_eager(data), eager_only=True)
    assert df.__dlpack_device__()[0] == (2 if df.implementation.is_cudf() else 1)
    result = from_dlpack(df)
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)


def test_dlpack_float32_with_nulls(
    request: pytest.FixtureRequest, constructor_eager: ConstructorEager
) -> None:
    if "pandas_pyarrow_constructor" in str(constructor_eager):
        # `DataFrame.to_numpy` returns `object` for pandas pyarrow-backed float columns
        # with nulls, unlike `Series.to_numpy` (Modin isn't affected).
        request.applymarker(pytest.mark.xfail(raises=NUMPY_UNSUPPORTED_DTYPE_ERROR))
    data = {"a": [1.5, None], "b": [2.5, 3.5]}
    df = nw.from_native(constructor_eager(data), eager_only=True)
    result = from_dlpack(df.with_columns(nw.all().cast(nw.Float32)))
    assert result.dtype == np.float32
    expected = np.array([[1.5, 2.5], [np.nan, 3.5]], dtype=np.float32)
    np.testing.assert_array_equal(result, expected)


def test_dlpack_unversioned_consumer(constructor_eager: ConstructorEager) -> None:
    df = nw.from_native(constructor_eager({"a": [1, 2], "b": [3, 4]}), eager_only=True)
    result = from_dlpack(UnversionedConsumerView(df))
    np.testing.assert_array_equal(result, np.array([[1, 3], [2, 4]]))
    # Unversioned consumers can't tell that shared memory is read-only.
    assert not np.shares_memory(result, df.to_numpy())


@pytest.mark.skipif(
    NUMPY_VERSION < PkgVersion("2.1"), reason="`copy` requires versioned DLPack"
)
def test_dlpack_is_writable_only_if_copied(constructor_eager: ConstructorEager) -> None:
    df = nw.from_native(constructor_eager({"a": [1, 2]}), eager_only=True)
    if df.implementation.is_cudf():  # pragma: no cover
        pytest.skip(reason="CuPy can't mark arrays as read-only")
    assert not np.from_dlpack(df).flags.writeable
    assert not np.from_dlpack(df, copy=False).flags.writeable
    result = np.from_dlpack(df, copy=True)
    result[0] = 99
    assert df["a"].to_list() == [1, 2]
    with pytest.raises(BufferError):
        df.__dlpack__(copy=False)


@pytest.mark.parametrize("values", [["1", "2"], ["1", None]])
def test_dlpack_unsupported_dtype(
    constructor_eager: ConstructorEager, values: list[str | None]
) -> None:
    # The null in "a" and the numeric-looking strings must not lead cuDF to parse "b".
    data = {"a": [1, None], "b": values}
    df = nw.from_native(constructor_eager(data), eager_only=True)
    with pytest.raises(unsupported_dtype_error(df)):
        from_dlpack(df)


def test_dlpack_defers_to_native(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    received: dict[str, Any] = {}
    capsule = object()

    def native_dlpack(_self: pd.DataFrame, **kwds: Any) -> object:
        received.update(kwds)
        return capsule

    monkeypatch.setattr(pd.DataFrame, "__dlpack__", native_dlpack, raising=False)
    monkeypatch.setattr(
        pd.DataFrame, "__dlpack_device__", lambda _self: (2, 0), raising=False
    )
    df = nw.from_native(pd.DataFrame({"a": [1, 2]}), eager_only=True)

    assert df.__dlpack_device__() == (2, 0)
    assert df.__dlpack__(stream=1, dl_device=(1, 0)) is capsule
    # Unset options are not forwarded, so older producers don't reject them.
    assert received == {"stream": 1, "dl_device": (1, 0)}
