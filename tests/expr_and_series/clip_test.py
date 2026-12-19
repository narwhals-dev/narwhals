from __future__ import annotations

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from narwhals.exceptions import MultiOutputExpressionError
from tests.utils import POLARS_VERSION, Constructor, ConstructorEager, assert_equal_data


@pytest.mark.parametrize(
    ("lower", "upper", "expected"),
    [
        (3, 4, [3, 3, 3, 3, 4]),
        (0, 4, [1, 2, 3, 0, 4]),
        (None, 4, [1, 2, 3, -4, 4]),
        (-2, 0, [0, 0, 0, -2, 0]),
        (-2, None, [1, 2, 3, -2, 5]),
    ],
)
def test_clip_expr(
    constructor: Constructor, lower: int | None, upper: int | None, expected: list[int]
) -> None:
    df = nw.from_native(constructor({"a": [1, 2, 3, -4, 5]}))
    result = df.select(result=nw.col("a").clip(lower_bound=lower, upper_bound=upper))
    assert_equal_data(result, {"result": expected})


def test_clip_expr_expressified(constructor: Constructor) -> None:
    data = {"a": [1, 2, 3, -4, 5], "lb": [3, 2, 1, 1, 1], "ub": [4, 4, 2, 2, 2]}
    df = nw.from_native(constructor(data))
    result = df.select(nw.col("a").clip("lb", nw.col("ub") + 1))
    expected_dict = {"a": [3, 2, 3, 1, 3]}
    assert_equal_data(result, expected_dict)


@pytest.mark.parametrize(
    ("lower", "upper", "expected"),
    [
        (3, 4, [3, 3, 3, 3, 4]),
        (0, 4, [1, 2, 3, 0, 4]),
        (None, 4, [1, 2, 3, -4, 4]),
        (-2, 0, [0, 0, 0, -2, 0]),
        (-2, None, [1, 2, 3, -2, 5]),
    ],
)
def test_clip_series(
    constructor_eager: ConstructorEager,
    lower: int | None,
    upper: int | None,
    expected: list[int],
) -> None:
    df = nw.from_native(constructor_eager({"a": [1, 2, 3, -4, 5]}), eager_only=True)
    result = {"result": df["a"].clip(lower_bound=lower, upper_bound=upper)}

    assert_equal_data(result, {"result": expected})


def test_clip_series_expressified(constructor_eager: ConstructorEager) -> None:
    data = {"a": [1, 2, 3, -4, 5], "lb": [3, 2, 1, 1, 1], "ub": [4, 4, 2, 2, 2]}
    df = nw.from_native(constructor_eager(data), eager_only=True)
    result = df["a"].clip(df["lb"], df["ub"] + 1).to_frame()
    expected_dict = {"a": [3, 2, 3, 1, 3]}
    assert_equal_data(result, expected_dict)


def test_clip_invalid(constructor: Constructor) -> None:
    df = nw.from_native(constructor({"a": [1, 2, 3], "b": [4, 5, 6]}))
    with pytest.raises(MultiOutputExpressionError):
        df.select(nw.col("a").clip(nw.all(), nw.col("a", "b")))


def test_clip_preserves_null(constructor: Constructor) -> None:
    # A null value must stay null through clip, not be replaced by a bound.
    df = nw.from_native(constructor({"a": [1, None, 3, -4, None]}))
    result = df.select(a=nw.col("a").clip(lower_bound=0, upper_bound=2))
    assert_equal_data(result, {"a": [1, None, 2, 0, None]})


@pytest.mark.parametrize(
    ("lower", "upper", "expected"),
    [
        ("lb", "ub", {"a": [2, 4, 9, None, 7], "b": [2, 4, 9, 4, 7]}),
        ("lb", None, {"a": [2, 5, 9, None, 7], "b": [2, 5, 9, 4, 7]}),
        (None, "ub", {"a": [1, 4, 9, None, 7], "b": [1, 4, 9, 3, 7]}),
    ],
)
def test_clip_null_bound(
    constructor: Constructor,
    request: pytest.FixtureRequest,
    lower: str | None,
    upper: str | None,
    expected: dict[str, list[int | None]],
) -> None:
    if "polars" in str(constructor) and POLARS_VERSION < PkgVersion("1.0"):
        pytest.skip(reason="Polars<1.0 returns null where a bound is null")
    if any(x in str(constructor) for x in ("pandas_nullable", "modin", "cudf")):
        reason = "fills a null bound with `-inf`/`inf`, or returns null"
        request.applymarker(pytest.mark.xfail(reason=reason))
    data = {
        "a": [1, 5, 9, None, 7],
        "b": [1.0, 5.0, 9.0, 3.0, 7.0],
        "lb": [2, None, 3, 4, None],
        "ub": [8, 4, None, 5, None],
    }
    df = nw.from_native(constructor(data))
    result = df.select(nw.col("a", "b").clip(lower, upper))
    assert_equal_data(result, expected)


def test_clip_scalar_receiver_pyarrow() -> None:
    pa = pytest.importorskip("pyarrow")
    df = nw.from_native(pa.table({"u": [3, None], "x": [10, 10]}), eager_only=True)
    result = df.select(
        a=nw.lit(5).clip(upper_bound=nw.col("u")),
        b=nw.lit(None, nw.Int64).clip(upper_bound=nw.col("u")),
        c=nw.col("x").max().clip(upper_bound=nw.col("u")),
    )
    assert_equal_data(result, {"a": [3, 5], "b": [None, None], "c": [3, 10]})


def test_clip_nan_numpy_values_pyarrow_bound() -> None:
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    data = {
        "a": [float("nan"), 1.0, 5.0],
        "ub": pd.array([2.0, None, 2.0], dtype="double[pyarrow]"),
    }
    df = nw.from_native(pd.DataFrame(data), eager_only=True)
    result = df.select(
        nw.col("a").clip(upper_bound="ub"),
        is_nan=nw.col("a").clip(upper_bound="ub").is_nan(),
    )
    assert_equal_data(
        result, {"a": [float("nan"), 1.0, 2.0], "is_nan": [True, False, False]}
    )
