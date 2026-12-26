from __future__ import annotations

from typing import Any

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from narwhals.exceptions import DuplicateError
from tests.utils import (
    DUCKDB_VERSION,
    NOT_INSTALLED,
    PANDAS_VERSION,
    PYARROW_VERSION,
    Constructor,
    ConstructorEager,
    assert_equal_data,
    maybe_collect,
)

data = {"a": [1, 2, 3], "b": ["dogs", "cats", None], "c": ["play", "swim", "walk"]}

UNSUPPORTED_BACKENDS = ("dask",)


def maybe_skip(constructor: Constructor | ConstructorEager) -> None:
    if "pandas" in str(constructor) and (
        PANDAS_VERSION < PkgVersion("2.2") or PYARROW_VERSION == NOT_INSTALLED
    ):
        reason = "pandas is too old or pyarrow not installed"
        pytest.skip(reason=reason)

    if "duckdb" in str(constructor) and DUCKDB_VERSION < PkgVersion("1.3"):
        reason = "duckdb requires v1.3.0"
        pytest.skip(reason=reason)


@pytest.mark.parametrize(
    "exprs",
    [
        (nw.col("a"), nw.col("b"), nw.col("c")),
        ([nw.col("a"), nw.col("b"), nw.col("c")]),
        (nw.all(),),
        ("a", "b", "c"),
    ],
)
def test_struct_positional_exprs(
    request: pytest.FixtureRequest,
    constructor: Constructor,
    exprs: tuple[nw.Expr | list[nw.Expr], ...],
) -> None:
    if any(x in str(constructor) for x in UNSUPPORTED_BACKENDS):
        request.applymarker(pytest.mark.xfail)

    maybe_skip(constructor=constructor)

    df = nw.from_native(constructor(data))
    result = df.select(nw.struct(*exprs))

    expected = {
        "a": [
            {"a": 1, "b": "dogs", "c": "play"},
            {"a": 2, "b": "cats", "c": "swim"},
            {"a": 3, "b": None, "c": "walk"},
        ]
    }

    assert_equal_data(result, expected)


def test_struct_named_exprs(
    request: pytest.FixtureRequest, constructor: Constructor
) -> None:
    if any(x in str(constructor) for x in UNSUPPORTED_BACKENDS):
        request.applymarker(pytest.mark.xfail)

    maybe_skip(constructor=constructor)

    df = nw.from_native(constructor(data))
    result = df.select(nw.struct(x="a", y="b").alias("struct"))

    expected = {
        "struct": [{"x": 1, "y": "dogs"}, {"x": 2, "y": "cats"}, {"x": 3, "y": None}]
    }

    assert_equal_data(result, expected)


def test_struct_positional_and_named(
    request: pytest.FixtureRequest, constructor: Constructor
) -> None:
    if any(x in str(constructor) for x in UNSUPPORTED_BACKENDS):
        request.applymarker(pytest.mark.xfail)

    maybe_skip(constructor=constructor)

    df = nw.from_native(constructor(data))
    result = df.select(nw.struct("a", z="c").alias("struct"))

    expected = {
        "struct": [{"a": 1, "z": "play"}, {"a": 2, "z": "swim"}, {"a": 3, "z": "walk"}]
    }

    assert_equal_data(result, expected)


def test_struct_with_expressions(
    request: pytest.FixtureRequest, constructor: Constructor
) -> None:
    if any(x in str(constructor) for x in UNSUPPORTED_BACKENDS):
        request.applymarker(pytest.mark.xfail)

    maybe_skip(constructor=constructor)

    df = nw.from_native(constructor(data))
    result = df.select(
        nw.struct(nw.col("a") * 2, nw.col("c").str.len_chars()).alias("struct")
    )

    expected = {"struct": [{"a": 2, "c": 4}, {"a": 4, "c": 4}, {"a": 6, "c": 4}]}

    assert_equal_data(result, expected)


def test_struct_with_literals(
    request: pytest.FixtureRequest, constructor: Constructor
) -> None:
    if any(x in str(constructor) for x in UNSUPPORTED_BACKENDS):
        request.applymarker(pytest.mark.xfail)

    maybe_skip(constructor=constructor)

    df = nw.from_native(constructor(data))
    result = df.select(nw.struct("a", x="c", y=nw.lit(False)).alias("struct"))

    expected = {
        "struct": [
            {"a": 1, "x": "play", "y": False},
            {"a": 2, "x": "swim", "y": False},
            {"a": 3, "x": "walk", "y": False},
        ]
    }

    assert_equal_data(result, expected)


@pytest.mark.parametrize("chunks", [[], [[]], [[1]]], ids=["zero_chunk", "empty", "one"])
@pytest.mark.parametrize(
    ("fields", "dtypes"),
    [
        ({"value": None, "flag": False}, [nw.Int64(), nw.Boolean()]),
        ({"value": None}, [nw.Int64()]),
        ({"x": 1, "y": "a"}, [nw.Int64(), nw.String()]),
        ({"x": 1}, [nw.Int64()]),
    ],
    ids=["column_and_lit", "single_column", "all_lit", "single_lit"],
)
def test_struct_pyarrow_with_zero_or_one_row(
    chunks: list[list[int]], fields: dict[str, Any], dtypes: list[nw.dtypes.DType]
) -> None:
    # `None` marks the "value" column, any other value is a literal.
    pa = pytest.importorskip("pyarrow")
    df = nw.from_native(pa.table({"value": pa.chunked_array(chunks, type=pa.int64())}))
    exprs = {k: "value" if v is None else nw.lit(v) for k, v in fields.items()}

    result = df.select(nw.struct(**exprs).alias("packed"))

    assert result.schema["packed"] == nw.Struct(dict(zip(fields, dtypes, strict=True)))
    # Literal-only structs are not broadcast in `select`, so they have one row.
    values = [v for chunk in chunks for v in chunk] if "value" in fields else [None]
    expected = [{k: val if v is None else v for k, v in fields.items()} for val in values]
    assert_equal_data(result, {"packed": expected})


def test_struct_raise_no_exprs(constructor: Constructor) -> None:
    df = nw.from_native(constructor(data))
    with pytest.raises(ValueError, match="expected at least 1 expression in 'struct'"):
        df.select(nw.struct().alias("struct"))

    with pytest.raises(ValueError, match="expected at least 1 expression in 'struct'"):
        df.select(nw.struct().alias("struct"))


def test_struct_with_schema(
    request: pytest.FixtureRequest, constructor: Constructor
) -> None:
    if any(x in str(constructor) for x in UNSUPPORTED_BACKENDS):
        request.applymarker(pytest.mark.xfail)

    maybe_skip(constructor=constructor)

    data_numeric = {"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]}
    schema = {"a": nw.Float64(), "b": nw.Float32()}
    df = nw.from_native(constructor(data_numeric))
    result = df.select(nw.struct("a", "b").cast(nw.Struct(schema)).alias("struct"))
    assert result.collect_schema()["struct"] == nw.Struct(schema)

    expected = {
        "struct": [{"a": 1.0, "b": 4.0}, {"a": 2.0, "b": 5.0}, {"a": 3.0, "b": 6.0}]
    }
    assert_equal_data(result, expected)


def test_struct_nested(request: pytest.FixtureRequest, constructor: Constructor) -> None:
    if any(x in str(constructor) for x in UNSUPPORTED_BACKENDS):
        request.applymarker(pytest.mark.xfail)

    maybe_skip(constructor=constructor)

    df = nw.from_native(constructor({"a": [1, 2], "b": ["x", "y"], "c": ["p", "q"]}))
    result = df.select(nw.struct(nw.struct("a", "b").alias("inner"), "c").alias("s"))

    assert result.collect_schema()["s"] == nw.Struct(
        {"inner": nw.Struct({"a": nw.Int64(), "b": nw.String()}), "c": nw.String()}
    )

    expected = {
        "s": [
            {"inner": {"a": 1, "b": "x"}, "c": "p"},
            {"inner": {"a": 2, "b": "y"}, "c": "q"},
        ]
    }

    assert_equal_data(result, expected)


@pytest.mark.parametrize(
    "exprs",
    [(nw.col("a"), nw.col("a")), (nw.col("a").alias("x"), nw.col("b").alias("x"))],
)
def test_struct_duplicate_names_raises(
    request: pytest.FixtureRequest, constructor: Constructor, exprs: tuple[nw.Expr, ...]
) -> None:
    if any(x in str(constructor) for x in UNSUPPORTED_BACKENDS):
        request.applymarker(pytest.mark.xfail)

    maybe_skip(constructor=constructor)

    df = nw.from_native(constructor({"a": [1, 2], "b": [3, 4]}))

    with pytest.raises(DuplicateError):
        maybe_collect(df.select(nw.struct(*exprs).alias("s")))


def test_struct_with_series(constructor_eager: ConstructorEager) -> None:
    maybe_skip(constructor=constructor_eager)

    df = nw.from_native(constructor_eager(data), eager_only=True)
    s_a, s_b = df.get_column("a"), df.get_column("b")
    result = df.select(nw.struct(s_a, s_b).alias("struct"))

    expected = {
        "struct": [{"a": 1, "b": "dogs"}, {"a": 2, "b": "cats"}, {"a": 3, "b": None}]
    }

    assert_equal_data(result, expected)


def test_struct_mixed_series_and_exprs(constructor_eager: ConstructorEager) -> None:
    maybe_skip(constructor=constructor_eager)

    df = nw.from_native(constructor_eager(data), eager_only=True)
    s_a = df.get_column("a")
    result = df.select(nw.struct(s_a, nw.col("c")).alias("struct"))

    expected = {
        "struct": [{"a": 1, "c": "play"}, {"a": 2, "c": "swim"}, {"a": 3, "c": "walk"}]
    }

    assert_equal_data(result, expected)


def test_struct_named_with_series(constructor_eager: ConstructorEager) -> None:
    maybe_skip(constructor=constructor_eager)

    df = nw.from_native(constructor_eager(data), eager_only=True)
    s_a = df.get_column("a")
    result = df.select(nw.struct(x=s_a, y="b").alias("struct"))

    expected = {
        "struct": [{"x": 1, "y": "dogs"}, {"x": 2, "y": "cats"}, {"x": 3, "y": None}]
    }

    assert_equal_data(result, expected)
