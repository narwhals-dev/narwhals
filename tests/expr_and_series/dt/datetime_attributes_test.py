from __future__ import annotations

from datetime import date, datetime
from typing import TYPE_CHECKING, cast

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from tests.utils import (
    DASK_PYARROW_DTYPES,
    PANDAS_VERSION,
    Constructor,
    ConstructorEager,
    assert_equal_data,
    xfail_if_builtin_dask,
)

if TYPE_CHECKING:
    import dask.dataframe as dd

data = {
    "a": [datetime(2021, 3, 1, 12, 34, 56, 49000), datetime(2020, 1, 2, 2, 4, 14, 715000)]
}


@pytest.mark.parametrize(
    ("attribute", "expected"),
    [
        ("date", [date(2021, 3, 1), date(2020, 1, 2)]),
        ("year", [2021, 2020]),
        ("month", [3, 1]),
        ("day", [1, 2]),
        ("hour", [12, 2]),
        ("minute", [34, 4]),
        ("second", [56, 14]),
        ("millisecond", [49, 715]),
        ("microsecond", [49000, 715000]),
        ("nanosecond", [49000000, 715000000]),
        ("ordinal_day", [60, 2]),
        ("weekday", [1, 4]),
    ],
)
def test_datetime_attributes(
    request: pytest.FixtureRequest,
    constructor: Constructor,
    attribute: str,
    expected: list[int],
) -> None:
    if (
        attribute == "date"
        and "pandas" in str(constructor)
        and "pyarrow" not in str(constructor)
    ):
        request.applymarker(pytest.mark.xfail)
    if attribute == "date" and "cudf" in str(constructor):
        request.applymarker(pytest.mark.xfail)
    if attribute == "nanosecond" and "ibis" in str(constructor):
        request.applymarker(pytest.mark.xfail)

    df = nw.from_native(constructor(data))
    if attribute in {
        "millisecond",
        "microsecond",
        "nanosecond",
    } and PANDAS_VERSION < PkgVersion("3"):
        xfail_if_builtin_dask(df, request, when=DASK_PYARROW_DTYPES)
    result = df.select(getattr(nw.col("a").dt, attribute)())
    assert_equal_data(result, {"a": expected})


@pytest.mark.parametrize(
    ("attribute", "expected"),
    [
        ("date", [date(2021, 3, 1), date(2020, 1, 2)]),
        ("year", [2021, 2020]),
        ("month", [3, 1]),
        ("day", [1, 2]),
        ("hour", [12, 2]),
        ("minute", [34, 4]),
        ("second", [56, 14]),
        ("millisecond", [49, 715]),
        ("microsecond", [49000, 715000]),
        ("nanosecond", [49000000, 715000000]),
        ("ordinal_day", [60, 2]),
        ("weekday", [1, 4]),
    ],
)
def test_datetime_attributes_series(
    request: pytest.FixtureRequest,
    constructor_eager: ConstructorEager,
    attribute: str,
    expected: list[int],
) -> None:
    if (
        attribute == "date"
        and "pandas" in str(constructor_eager)
        and "pyarrow" not in str(constructor_eager)
    ):
        request.applymarker(pytest.mark.xfail)
    if attribute == "date" and "cudf" in str(constructor_eager):
        request.applymarker(pytest.mark.xfail)

    df = nw.from_native(constructor_eager(data), eager_only=True)
    result = df.select(getattr(df["a"].dt, attribute)())
    assert_equal_data(result, {"a": expected})


def test_ordinal_day_preserves_null(constructor: Constructor) -> None:
    data_with_null = {"a": [datetime(2021, 3, 1), None]}
    df = nw.from_native(constructor(data_with_null))
    result = df.select(nw.col("a").dt.ordinal_day())
    assert_equal_data(result, {"a": [60, None]})


def test_arrow_fractional_second_fields(
    arrow_constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    pa = pytest.importorskip("pyarrow")
    values = pa.array([123_456_789, 456_000, None], type=pa.timestamp("ns"))
    df = nw.from_native(arrow_constructor({"a": list(values)}))
    if PANDAS_VERSION < PkgVersion("3"):
        xfail_if_builtin_dask(df, request)
    dt = nw.col("a").dt
    result = df.select(ms=dt.millisecond(), us=dt.microsecond(), ns=dt.nanosecond())
    assert_equal_data(
        result,
        {
            "ms": [123, 0, None],
            "us": [123456, 456, None],
            "ns": [123456789, 456000, None],
        },
    )


def test_datetime_chained_attributes(
    request: pytest.FixtureRequest, constructor_eager: ConstructorEager
) -> None:
    if "pandas" in str(constructor_eager) and "pyarrow" not in str(constructor_eager):
        request.applymarker(pytest.mark.xfail)
    if "modin" in str(constructor_eager) and "pyarrow" not in str(constructor_eager):
        request.applymarker(pytest.mark.xfail)
    if "cudf" in str(constructor_eager):
        request.applymarker(pytest.mark.xfail)

    df = nw.from_native(constructor_eager(data), eager_only=True)
    result = df.select(df["a"].dt.date().dt.year())
    assert_equal_data(result, {"a": [2021, 2020]})

    result = df.select(nw.col("a").dt.date().dt.year())
    assert_equal_data(result, {"a": [2021, 2020]})


def test_to_date(request: pytest.FixtureRequest, constructor: Constructor) -> None:
    if any(
        x in str(constructor)
        for x in (
            "pandas_constructor",
            "pandas_nullable_constructor",
            "cudf",
            "modin_constructor",
        )
    ):
        request.applymarker(pytest.mark.xfail)
    dates = {"a": [datetime(2001, 1, 1), None, datetime(2001, 1, 3)]}
    if "dask" in str(constructor):
        df_dask = cast("dd.DataFrame", constructor(dates))
        df_dask = cast("dd.DataFrame", df_dask.astype({"a": "timestamp[ns][pyarrow]"}))
        df = nw.from_native(df_dask)
    else:
        df = nw.from_native(constructor(dates))
    result = df.select(nw.col("a").dt.date())
    assert result.collect_schema() == {"a": nw.Date}


def test_weekday_whole_week(constructor: Constructor) -> None:
    # Monday 2024-01-01 to Sunday 2024-01-07: Monday is 1 and Sunday is 7
    week = {"a": [datetime(2024, 1, day) for day in range(1, 8)]}
    df = nw.from_native(constructor(week))
    result = df.select(nw.col("a").dt.weekday())
    assert_equal_data(result, {"a": [1, 2, 3, 4, 5, 6, 7]})
