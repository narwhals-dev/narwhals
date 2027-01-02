from __future__ import annotations

import math
from typing import Any

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from tests.utils import POLARS_VERSION, ConstructorEager, assert_equal_data

nan = float("nan")
inf = float("inf")
data = {"a": [1.0, 2.0, nan, 4.0, 5.0, 6.0, 7.0]}


def assert_nan_is_not_null(result: nw.DataFrame[Any], expected: list[Any]) -> None:
    """`assert_equal_data` treats a null and a NaN as equal, so check which one each row is."""
    for value, wanted in zip(result["a"].to_list(), expected, strict=True):
        if wanted is None:
            assert value is None
        elif isinstance(wanted, float) and math.isnan(wanted):
            assert value is not None
            assert math.isnan(value)


def skip_unsupported(constructor_eager: ConstructorEager, method: str) -> None:
    if (
        "polars" in str(constructor_eager)
        and POLARS_VERSION < PkgVersion("1")
        and method in {"rolling_var", "rolling_std"}
    ):
        pytest.skip()


@pytest.mark.parametrize(
    ("method", "kwargs", "expected"),
    [
        ("rolling_sum", {}, [None, 3, nan, nan, 9, 11, 13]),
        ("rolling_mean", {}, [None, 1.5, nan, nan, 4.5, 5.5, 6.5]),
        ("rolling_var", {}, [None, 0.5, nan, nan, 0.5, 0.5, 0.5]),
        ("rolling_std", {}, [None, 0.5**0.5, nan, nan, 0.5**0.5, 0.5**0.5, 0.5**0.5]),
        ("rolling_sum", {"center": True}, [None, 3, nan, nan, 9, 11, 13]),
    ],
)
def test_rolling_nan_only_affects_its_own_windows(
    constructor_eager: ConstructorEager,
    method: str,
    kwargs: dict[str, Any],
    expected: list[Any],
) -> None:
    skip_unsupported(constructor_eager, method)
    df = nw.from_native(constructor_eager(data), eager_only=True)
    result = df.select(getattr(nw.col("a"), method)(2, **kwargs))
    assert_equal_data(result, {"a": expected})
    if not any(x in str(constructor_eager) for x in ("pandas", "modin", "cudf")):
        assert_nan_is_not_null(result, expected)


def test_rolling_nan_centered(constructor_eager: ConstructorEager) -> None:
    df = nw.from_native(constructor_eager(data), eager_only=True)
    result = df.select(nw.col("a").rolling_mean(3, center=True))
    assert_equal_data(result, {"a": [None, nan, nan, nan, 5, 6, None]})


@pytest.mark.parametrize(
    ("method", "values", "expected"),
    [
        ("rolling_sum", [1.0, inf, 2.0, 3.0], [None, inf, inf, 5]),
        ("rolling_mean", [1.0, inf, 2.0, 3.0], [None, inf, inf, 2.5]),
        ("rolling_sum", [1.0, -inf, 2.0, 3.0], [None, -inf, -inf, 5]),
        ("rolling_sum", [1.0, -inf, inf, 3.0], [None, -inf, nan, inf]),
        ("rolling_sum", [inf, inf, 1.0, 2.0], [None, inf, inf, 3]),
        ("rolling_sum", [inf, nan, 1.0, 2.0], [None, nan, nan, 3]),
        ("rolling_var", [1.0, inf, 2.0, 3.0], [None, nan, nan, 0.5]),
        ("rolling_std", [1.0, -inf, 2.0, 3.0], [None, nan, nan, 0.5**0.5]),
    ],
)
def test_rolling_infinity_follows_ieee_within_its_windows(
    constructor_eager: ConstructorEager,
    method: str,
    values: list[float],
    expected: list[Any],
) -> None:
    if any(x in str(constructor_eager) for x in ("pandas", "modin", "cudf")):
        # pandas skips infinities in rolling windows; it does not follow IEEE sums.
        pytest.skip()
    skip_unsupported(constructor_eager, method)
    df = nw.from_native(constructor_eager({"a": values}), eager_only=True)
    result = df.select(getattr(nw.col("a"), method)(2))
    assert_equal_data(result, {"a": expected})
    assert_nan_is_not_null(result, expected)
