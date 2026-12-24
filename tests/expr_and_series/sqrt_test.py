from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from tests.utils import (
    NOT_INSTALLED,
    PANDAS_VERSION,
    PYARROW_VERSION,
    Constructor,
    ConstructorEager,
    assert_equal_data,
)

if TYPE_CHECKING:
    from narwhals.typing import DTypeBackend

data = {"a": [-1, 0, 1, 2, 4]}

expected = [float("nan"), 0, 1, 1.414213, 2]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_sqrt_expr(constructor: Constructor) -> None:
    df = nw.from_native(constructor(data))
    result = df.select(nw.col("a").sqrt())
    assert_equal_data(result, {"a": expected})


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_sqrt_series(constructor_eager: ConstructorEager) -> None:
    series = nw.from_native(constructor_eager(data), eager_only=True)["a"]
    result = series.sqrt()
    assert_equal_data({"a": result}, {"a": expected})


PYARROW_UNAVAILABLE = PYARROW_VERSION == NOT_INSTALLED
reason = "nullable types require pandas2+"
require_pd_2_0_pyarrow = pytest.mark.skipif(
    PANDAS_VERSION < PkgVersion("2") or PYARROW_UNAVAILABLE, reason=reason
)
require_pd_2_0 = pytest.mark.skipif(PANDAS_VERSION < PkgVersion("2"), reason=reason)


@pytest.mark.parametrize(
    "dtype_backend",
    [
        pytest.param("pyarrow", marks=require_pd_2_0_pyarrow),
        pytest.param("numpy_nullable", marks=require_pd_2_0),
        None,
    ],
)
def test_sqrt_dtype_pandas(dtype_backend: DTypeBackend) -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    s = pd.Series([1.0, None, 2.0], name="a", dtype="float32", index=[8, 7, 6])
    if dtype_backend:
        s = s.convert_dtypes(dtype_backend=dtype_backend)

    # if working with nullable types, type is cast float32->Int64 by convert_dtypes
    # then Int64->Float64 by the operation
    expected_dtype = "float32" if not dtype_backend else "float64"
    expected = pd.Series(
        [1.0, None, 1.414213], name="a", dtype=expected_dtype, index=[8, 7, 6]
    )
    if dtype_backend:
        expected = expected.convert_dtypes(dtype_backend=dtype_backend)
    result = nw.from_native(s, series_only=True).sqrt().to_native()
    pd.testing.assert_series_equal(result, expected)


@pytest.mark.skipif(
    PANDAS_VERSION < PkgVersion("2"), reason="nullable types require pandas2+"
)
def test_sqrt_dtype_pandas_pyarrow() -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    import pandas as pd

    s = pd.Series([1.0, None, 2.0], name="a", dtype="Float32[pyarrow]", index=[8, 7, 6])
    result = nw.from_native(s, series_only=True).sqrt().to_native()
    expected = pd.Series(
        [1, None, 1.414213], name="a", dtype="Float64[pyarrow]", index=[8, 7, 6]
    )
    pd.testing.assert_series_equal(result, expected)
