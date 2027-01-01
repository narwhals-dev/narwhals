from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
import narwhals.selectors as ncs
from narwhals.exceptions import InvalidOperationError
from tests.utils import (
    PANDAS_VERSION,
    POLARS_VERSION,
    PYARROW_VERSION,
    Constructor,
    assert_equal_data,
    is_windows,
)

if TYPE_CHECKING:
    from collections.abc import Callable

data = {
    "a": [1, 1, 2],
    "b": ["a", "b", "c"],
    "c": [4.1, 5.0, 6.0],
    "d": [True, False, True],
}

data_regex = {"foo": ["x", "y"], "bar": [123, 456], "baz": [2.0, 5.5], "zap": [0, 1]}


def test_selectors(constructor: Constructor) -> None:
    df = nw.from_native(constructor(data))
    result = df.select(ncs.by_dtype([nw.Int64, nw.Float64]) + 1)
    expected = {"a": [2, 2, 3], "c": [5.1, 6.0, 7.0]}
    assert_equal_data(result, expected)


def test_matches(constructor: Constructor) -> None:
    df = nw.from_native(constructor(data_regex))
    result = df.select(ncs.matches("[^z]a") + 1)
    expected = {"bar": [124, 457], "baz": [3.0, 6.5]}
    assert_equal_data(result, expected)


@pytest.mark.parametrize(
    ("rename", "names"),
    [
        (lambda expr: expr.name.suffix("_s"), ["bar_s", "baz_s"]),
        (lambda expr: expr.name.prefix("p_"), ["p_bar", "p_baz"]),
        (lambda expr: expr.name.map(str.upper), ["BAR", "BAZ"]),
        (lambda expr: expr.name.to_uppercase(), ["BAR", "BAZ"]),
        (lambda expr: expr.name.to_lowercase(), ["bar", "baz"]),
    ],
)
def test_matches_name(
    constructor: Constructor, rename: Callable[[nw.Expr], nw.Expr], names: list[str]
) -> None:
    df = nw.from_native(constructor(data_regex))
    result = df.select(rename(ncs.matches("^ba")))
    assert_equal_data(result, dict(zip(names, ([123, 456], [2.0, 5.5]), strict=True)))


def test_numeric(constructor: Constructor) -> None:
    df = nw.from_native(constructor(data))
    result = df.select(ncs.numeric() + 1)
    expected = {"a": [2, 2, 3], "c": [5.1, 6.0, 7.0]}
    assert_equal_data(result, expected)


def test_boolean(constructor: Constructor) -> None:
    df = nw.from_native(constructor(data))
    result = df.select(ncs.boolean())
    expected = {"d": [True, False, True]}
    assert_equal_data(result, expected)


def test_string(constructor: Constructor) -> None:
    df = nw.from_native(constructor(data))
    result = df.select(ncs.string())
    expected = {"b": ["a", "b", "c"]}
    assert_equal_data(result, expected)


def test_categorical(request: pytest.FixtureRequest, constructor: Constructor) -> None:
    if "pyarrow_table_constructor" in str(constructor) and PYARROW_VERSION < PkgVersion(
        "15"
    ):  # pragma: no cover
        request.applymarker(pytest.mark.xfail)
    if (
        "pyspark" in str(constructor)
        or "duckdb" in str(constructor)
        or "ibis" in str(constructor)
    ):
        request.applymarker(pytest.mark.xfail)
    expected = {"b": ["a", "b", "c"]}

    df = nw.from_native(constructor(data)).cast({"b": nw.Categorical})
    result = df.select(ncs.categorical())
    assert_equal_data(result, expected)


@pytest.mark.parametrize(
    "selector",
    [ncs.enum(), ncs.by_dtype(nw.Enum), ncs.by_dtype(nw.Enum(["a", "b", "c"]))],
)
def test_enum(
    request: pytest.FixtureRequest, constructor: Constructor, selector: ncs.Selector
) -> None:
    # Backends that do not (yet) support the Enum dtype.
    if any(
        backend in str(constructor)
        for backend in ("pyarrow_table", "sqlframe", "pyspark", "ibis")
    ):
        request.applymarker(pytest.mark.xfail)
    if "polars" in str(constructor) and POLARS_VERSION < PkgVersion("0.20.6"):
        reason = "Polars only accepts the bare `pl.Enum` class in `by_dtype` from 0.20.6."
        pytest.skip(reason=reason)

    categories = ["a", "b", "c"]
    result = (
        nw.from_native(constructor(data))
        .cast({"b": nw.Enum(categories)})
        .select(selector)
        .collect_schema()
        .names()
    )

    assert result == ["b"]


@pytest.mark.parametrize(
    ("selector", "expected"),
    [
        (ncs.categorical(), ["cat"]),
        (ncs.enum(), ["enum"]),
        (ncs.by_dtype(nw.Categorical, nw.Enum), ["cat", "enum"]),
        (ncs.categorical() | ncs.enum(), ["cat", "enum"]),
    ],
)
def test_enum_distinct_from_categorical(
    request: pytest.FixtureRequest,
    constructor: Constructor,
    selector: ncs.Selector,
    expected: list[str],
) -> None:
    # `enum` and `categorical` are intentionally distinct selectors: neither
    # matches the other's dtype.
    # See https://github.com/narwhals-dev/narwhals/issues/3720
    if any(
        backend in str(constructor)
        for backend in ("pyarrow_table", "duckdb", "sqlframe", "pyspark", "ibis")
    ):
        request.applymarker(pytest.mark.xfail)
    if "polars" in str(constructor) and POLARS_VERSION < PkgVersion("0.20.6"):
        # Polars only accepts the bare `pl.Enum` class in `by_dtype` from 0.20.6.
        pytest.skip()

    result = (
        nw.from_native(constructor(data))
        .with_columns(
            cat=nw.col("b").cast(nw.Categorical),
            enum=nw.col("b").cast(nw.Enum(["a", "b", "c"])),
        )
        .select(selector)
        .collect_schema()
        .names()
    )

    assert result == expected


def test_datetime(constructor: Constructor, request: pytest.FixtureRequest) -> None:
    if (
        "pyspark" in str(constructor)
        or "duckdb" in str(constructor)
        or "dask" in str(constructor)
        or "ibis" in str(constructor)
        # https://github.com/pola-rs/polars/issues/23767
        # TODO(FBruzzesi): Manage polars version
        or ("polars" in str(constructor) and POLARS_VERSION >= PkgVersion("1.32"))
    ):
        request.applymarker(pytest.mark.xfail)
    if ("pyarrow" in str(constructor) and is_windows()) or (
        "pandas" in str(constructor) and PANDAS_VERSION < PkgVersion("2")
    ):
        pytest.skip()
    if "modin" in str(constructor):
        pytest.skip(reason="too slow")

    ts1 = datetime(2000, 11, 20, 18, 12, 16, 600000)
    ts2 = datetime(2020, 10, 30, 10, 20, 25, 123000)

    data = {"numeric": [3.14, 6.28], "ts": [ts1, ts2]}
    time_units: list[Literal["ns", "us", "ms", "s"]] = ["ms", "us", "ns"]

    df = nw.from_native(constructor(data)).select(
        nw.col("numeric"),
        *[
            nw.col("ts").cast(nw.Datetime(time_unit=tu)).alias(f"ts_{tu}")
            for tu in time_units
        ],
        *[
            nw.col("ts")
            .dt.replace_time_zone("Europe/Lisbon")
            .cast(nw.Datetime(time_zone="Europe/Lisbon", time_unit=tu))
            .alias(f"ts_lisbon_{tu}")
            for tu in time_units
        ],
        *[
            nw.col("ts")
            .dt.replace_time_zone("Europe/Berlin")
            .cast(nw.Datetime(time_zone="Europe/Berlin", time_unit=tu))
            .alias(f"ts_berlin_{tu}")
            for tu in time_units
        ],
    )

    assert df.select(ncs.datetime()).collect_schema().names() == [
        "ts_ms",
        "ts_us",
        "ts_ns",
        "ts_lisbon_ms",
        "ts_lisbon_us",
        "ts_lisbon_ns",
        "ts_berlin_ms",
        "ts_berlin_us",
        "ts_berlin_ns",
    ]
    assert df.select(ncs.datetime(time_unit="ms")).collect_schema().names() == [
        "ts_ms",
        "ts_lisbon_ms",
        "ts_berlin_ms",
    ]
    assert df.select(ncs.datetime(time_unit=["us", "ns"])).collect_schema().names() == [
        "ts_us",
        "ts_ns",
        "ts_lisbon_us",
        "ts_lisbon_ns",
        "ts_berlin_us",
        "ts_berlin_ns",
    ]

    assert df.select(ncs.datetime(time_zone=None)).collect_schema().names() == [
        "ts_ms",
        "ts_us",
        "ts_ns",
    ]
    assert df.select(ncs.datetime(time_zone="*")).collect_schema().names() == [
        "ts_lisbon_ms",
        "ts_lisbon_us",
        "ts_lisbon_ns",
        "ts_berlin_ms",
        "ts_berlin_us",
        "ts_berlin_ns",
    ]
    assert df.select(
        ncs.datetime(time_zone=[None, "Europe/Berlin"])
    ).collect_schema().names() == [
        "ts_ms",
        "ts_us",
        "ts_ns",
        "ts_berlin_ms",
        "ts_berlin_us",
        "ts_berlin_ns",
    ]

    assert df.select(
        ncs.datetime(time_unit="ns", time_zone=[None, "Europe/Berlin"])
    ).collect_schema().names() == ["ts_ns", "ts_berlin_ns"]

    assert df.with_columns(
        nw.col("ts_ms").dt.replace_time_zone("UTC").alias("ts_utc")
    ).select(
        ncs.datetime(time_unit=["ms", "us"], time_zone=[None, UTC])
    ).collect_schema().names() == ["ts_ms", "ts_us", "ts_utc"]


def test_datetime_no_tz(constructor: Constructor) -> None:
    ts1 = datetime(2000, 11, 20, 18, 12, 16, 600000)
    ts2 = datetime(2020, 10, 30, 10, 20, 25, 123000)

    data = {"numeric": [3.14, 6.28], "ts": [ts1, ts2]}

    df = nw.from_native(constructor(data))
    assert df.select(ncs.datetime()).collect_schema().names() == ["ts"]
    assert_equal_data(df.select(ncs.datetime().dt.year()), {"ts": [2000, 2020]})


@pytest.mark.parametrize(
    ("selector", "expected"),
    [
        (ncs.numeric() | ncs.boolean(), ["a", "c", "d"]),
        (ncs.boolean() | ncs.numeric(), ["a", "c", "d"]),
        (ncs.numeric() & ncs.boolean(), []),
        (ncs.numeric() & ncs.by_dtype(nw.Int64), ["a"]),
        (ncs.numeric() | ncs.by_dtype(nw.Int64), ["a", "c"]),
        (ncs.numeric() - ncs.by_dtype(nw.Int64), ["c"]),
        (ncs.all() - ncs.numeric(), ["b", "d"]),
        ((ncs.boolean() | ncs.numeric()) - ncs.by_dtype(nw.Int64), ["c", "d"]),
        (~ncs.numeric(), ["b", "d"]),
        (ncs.boolean() & True, ["d"]),
        (ncs.boolean() | True, ["d"]),
        (ncs.numeric() - 1, ["a", "c"]),
        (ncs.numeric() ^ ncs.boolean(), ["a", "c", "d"]),
        (ncs.boolean() ^ ncs.numeric(), ["a", "c", "d"]),
        (ncs.numeric() ^ ncs.by_dtype(nw.Int64), ["c"]),
        (ncs.by_dtype(nw.Int64) ^ ncs.numeric(), ["c"]),
        (ncs.numeric() ^ ncs.numeric(), []),
        (ncs.all(), ["a", "b", "c", "d"]),
    ],
)
def test_set_ops(
    constructor: Constructor, selector: nw.selectors.Selector, expected: list[str]
) -> None:
    df = nw.from_native(constructor(data))
    if not expected and df.implementation in {
        nw.Implementation.DUCKDB,
        nw.Implementation.IBIS,
        nw.Implementation.SQLFRAME,
    }:
        with pytest.raises(InvalidOperationError, match="zero columns"):
            df.select(selector)
        return
    result = df.select(selector).collect_schema().names()
    assert result == expected


def test_subtract_expr(constructor: Constructor) -> None:
    if "polars" in str(constructor) and POLARS_VERSION < PkgVersion("0.20.27"):
        # In old Polars versions, cs.numeric() - col('a')
        # would exclude column 'a' from the result, as opposed to
        # subtracting it.
        pytest.skip()
    df = nw.from_native(constructor(data))
    result = df.select(ncs.numeric() - nw.col("a"))
    expected = {"a": [0, 0, 0], "c": [3.1, 4.0, 4.0]}
    assert_equal_data(result, expected)


def test_xor_expr(constructor: Constructor) -> None:
    df = nw.from_native(constructor(data))
    result = df.select(ncs.boolean() ^ nw.col("d"))
    expected = {"d": [False, False, False]}
    assert_equal_data(result, expected)


@pytest.mark.parametrize(
    ("selector", "expected"),
    [
        (ncs.numeric().or_(ncs.boolean()), ["a", "c", "d"]),
        (ncs.numeric().and_(ncs.by_dtype(nw.Int64)), ["a"]),
        (ncs.numeric().sub(ncs.by_dtype(nw.Int64)), ["c"]),
        (ncs.numeric().xor(ncs.by_dtype(nw.Int64)), ["c"]),
    ],
)
def test_set_ops_aliases(
    constructor: Constructor, selector: nw.selectors.Selector, expected: list[str]
) -> None:
    df = nw.from_native(constructor(data))
    result = df.select(selector).collect_schema().names()
    assert result == expected


def test_add_alias(constructor: Constructor) -> None:
    df = nw.from_native(constructor(data))
    result = df.select(ncs.by_dtype(nw.Int64).add(1))
    assert_equal_data(result, {"a": [2, 2, 3]})
    with pytest.raises(
        TypeError,
        match=re.escape("unsupported operand type(s) for op: ('Selector' + 'Selector')"),
    ):
        ncs.boolean().add(ncs.numeric())


def test_set_ops_invalid(constructor: Constructor) -> None:
    df = nw.from_native(constructor(data))
    with pytest.raises((NotImplementedError, ValueError)):
        df.select(1 - ncs.numeric())
    with pytest.raises((NotImplementedError, ValueError)):
        df.select(1 | ncs.numeric())
    with pytest.raises((NotImplementedError, ValueError)):
        df.select(1 & ncs.numeric())
    with pytest.raises((NotImplementedError, ValueError)):
        df.select(1 ^ ncs.numeric())

    with pytest.raises(
        TypeError,
        match=re.escape("unsupported operand type(s) for op: ('Selector' + 'Selector')"),
    ):
        df.select(ncs.boolean() + ncs.numeric())


@pytest.mark.skipif(is_windows(), reason="windows is what it is")
def test_tz_aware(constructor: Constructor, request: pytest.FixtureRequest) -> None:
    if (
        "duckdb" in str(constructor)
        or "pyspark" in str(constructor)
        or "ibis" in str(constructor)
    ):
        # replace_time_zone not implemented
        request.applymarker(pytest.mark.xfail)

    data = {"a": [datetime(2020, 1, 1), datetime(2020, 1, 2)], "c": [4, 5]}
    df = nw.from_native(constructor(data)).with_columns(
        b=nw.col("a").dt.replace_time_zone("Asia/Kathmandu")
    )
    result = df.select(nw.selectors.by_dtype(nw.Datetime)).collect_schema().names()
    expected = ["a", "b"]
    assert result == expected
    result = df.select(nw.selectors.by_dtype(nw.Int64())).collect_schema().names()
    expected = ["c"]
    assert result == expected
