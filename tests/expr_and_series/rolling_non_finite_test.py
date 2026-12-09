from __future__ import annotations

from typing import Any

import pytest

import narwhals as nw
from tests.utils import ConstructorEager, assert_equal_data

nan = float("nan")
data = {"a": [1.0, 2.0, nan, 4.0, 5.0, 6.0, 7.0]}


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
    df = nw.from_native(constructor_eager(data), eager_only=True)
    result = df.select(getattr(nw.col("a"), method)(2, **kwargs))
    assert_equal_data(result, {"a": expected})


def test_rolling_nan_centered(constructor_eager: ConstructorEager) -> None:
    df = nw.from_native(constructor_eager(data), eager_only=True)
    result = df.select(nw.col("a").rolling_mean(3, center=True))
    assert_equal_data(result, {"a": [None, nan, nan, nan, 5, 6, None]})
