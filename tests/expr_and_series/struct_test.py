from __future__ import annotations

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


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        ([], {"packed": []}),
        ([1], {"packed": [{"value": 1, "flag": False}]}),
        ([1, 2], {"packed": [{"value": 1, "flag": False}, {"value": 2, "flag": False}]}),
    ],
)
def test_struct_empty_and_single_row_with_literal(
    request: pytest.FixtureRequest,
    constructor: Constructor,
    rows: list[int],
    expected: dict[str, list[dict[str, object]]],
) -> None:
    if any(x in str(constructor) for x in UNSUPPORTED_BACKENDS):
        request.applymarker(pytest.mark.xfail)

    maybe_skip(constructor=constructor)

    base = nw.from_native(constructor({"value": [1]}))
    schema = base.collect_schema()
    df = base.head(0) if not rows else nw.from_native(constructor({"value": rows}))
    df = df.cast({"value": schema["value"]})

    selected = df.select(nw.struct("value", flag=nw.lit(False)).alias("packed"))
    assert selected.collect_schema()["packed"] == nw.Struct(
        {"value": schema["value"], "flag": nw.Boolean()}
    )
    assert_equal_data(selected, expected)

    single_col = df.select(nw.struct("value").alias("packed"))
    assert single_col.collect_schema()["packed"] == nw.Struct({"value": schema["value"]})
    assert_equal_data(single_col, {"packed": [{"value": r} for r in rows]})

    with_col = df.with_columns(
        nw.struct("value", flag=nw.lit(False)).alias("packed")
    ).select("packed")
    assert_equal_data(with_col, expected)


def test_struct_all_literals_and_nested_single_row(
    request: pytest.FixtureRequest, constructor: Constructor
) -> None:
    if any(x in str(constructor) for x in UNSUPPORTED_BACKENDS):
        request.applymarker(pytest.mark.xfail)

    maybe_skip(constructor=constructor)

    df = nw.from_native(constructor({"value": [1]}))
    lit_only = df.select(nw.struct(a=nw.lit(1), b=nw.lit(False)).alias("packed"))
    assert_equal_data(lit_only, {"packed": [{"a": 1, "b": False}]})

    nested = df.select(
        nw.struct(
            nw.struct("value", flag=nw.lit(False)).alias("inner"), nw.lit("ok").alias("k")
        ).alias("packed")
    )
    assert_equal_data(
        nested, {"packed": [{"inner": {"value": 1, "flag": False}, "k": "ok"}]}
    )
