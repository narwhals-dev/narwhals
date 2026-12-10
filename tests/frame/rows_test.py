from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

import pytest

import narwhals as nw
from tests.utils import is_pd_na

if TYPE_CHECKING:
    from tests.utils import ConstructorEager

data = {"a": [1, 3, 2], "b": [4, 4, 6], "z": [7.0, 8.0, 9.0]}
data_na = {"a": [None, 3, 2], "b": [4, 4, 6], "z": [7.0, None, 9]}


@pytest.mark.parametrize(
    ("named", "expected"),
    [
        (False, [(1, 4, 7.0, 5), (3, 4, 8.0, 6), (2, 6, 9.0, 7)]),
        (
            True,
            [
                {"a": 1, "_b": 4, "z": 7.0, "1": 5},
                {"a": 3, "_b": 4, "z": 8.0, "1": 6},
                {"a": 2, "_b": 6, "z": 9.0, "1": 7},
            ],
        ),
    ],
)
def test_iter_rows(
    request: Any,
    constructor_eager: ConstructorEager,
    named: bool,  # noqa: FBT001
    expected: list[tuple[Any, ...]] | list[dict[str, Any]],
) -> None:
    if "cudf" in str(constructor_eager):
        request.applymarker(pytest.mark.xfail)

    data = {"a": [1, 3, 2], "_b": [4, 4, 6], "z": [7.0, 8.0, 9.0], "1": [5, 6, 7]}
    df = nw.from_native(constructor_eager(data), eager_only=True)
    result = list(df.iter_rows(named=named))
    assert result == expected
    assert list(df.iter_rows(named=named, buffer_size=2)) == expected
    assert list(df.iter_rows(named=named, buffer_size=0)) == expected


def test_iter_rows_across_chunks(
    constructor_eager: ConstructorEager, request: pytest.FixtureRequest
) -> None:
    if "cudf" in str(constructor_eager):
        reason = "cuDF doesn't support iter_rows"
        request.applymarker(pytest.mark.xfail(reason=reason))
    # More cells than one pandas-like chunk holds (65_536).
    data = {"a": list(range(70_000))}
    df = nw.from_native(constructor_eager(data), eager_only=True)
    assert [a for (a,) in df.iter_rows()] == data["a"]


@pytest.mark.filterwarnings(
    "ignore:.*all arguments of to_dict except for the argument:FutureWarning"
)
@pytest.mark.parametrize(
    ("named", "expected"),
    [
        (False, [(1, 4, 7.0), (3, 4, 8.0), (2, 6, 9.0)]),
        (
            True,
            [
                {"a": 1, "b": 4, "z": 7.0},
                {"a": 3, "b": 4, "z": 8.0},
                {"a": 2, "b": 6, "z": 9.0},
            ],
        ),
    ],
)
def test_rows(
    constructor_eager: ConstructorEager,
    named: bool,  # noqa: FBT001
    expected: list[tuple[Any, ...]] | list[dict[str, Any]],
) -> None:
    df = nw.from_native(constructor_eager(data), eager_only=True)
    result = df.rows(named=named)
    assert result == expected


@pytest.mark.filterwarnings(
    r"ignore:.*Starting with pandas version 3\.0 all arguments of to_dict"
)
@pytest.mark.parametrize(
    ("named", "expected"),
    [
        (False, [(1, 4, 7.0, 5), (3, 4, 8.0, 6), (2, 6, 9.0, 7)]),
        (
            True,
            [
                {"a": 1, "_b": 4, "z": 7.0, "1": 5},
                {"a": 3, "_b": 4, "z": 8.0, "1": 6},
                {"a": 2, "_b": 6, "z": 9.0, "1": 7},
            ],
        ),
    ],
)
def test_rows_eager(
    constructor_eager: Any,
    named: bool,  # noqa: FBT001
    expected: list[tuple[Any, ...]] | list[dict[str, Any]],
) -> None:
    # posit-dev/py-shiny relies on `.rows(named=False)` to return unnamed rows
    data = {"a": [1, 3, 2], "_b": [4, 4, 6], "z": [7.0, 8.0, 9.0], "1": [5, 6, 7]}
    df = nw.from_native(constructor_eager(data), eager_only=True)
    result = df.rows(named=named)
    assert result == expected


def test_rows_with_nulls_unnamed(
    constructor_eager: ConstructorEager, request: pytest.FixtureRequest
) -> None:
    if "cudf" in str(constructor_eager):
        reason = "cuDF doesn't support iter_rows"
        request.applymarker(pytest.mark.xfail(reason=reason))
    df = nw.from_native(constructor_eager(data_na), eager_only=True)
    result = list(df.iter_rows(named=False))
    expected = [(None, 4, 7.0), (3, 4, None), (2, 6, 9.0)]
    for i, row in enumerate(expected):
        for j, value in enumerate(row):
            value_in_result = result[i][j]
            if value is None:
                assert value_in_result is None or is_pd_na(
                    value_in_result
                )  # because float('nan') != float('nan')
            else:
                assert value_in_result == value


def test_rows_with_nulls_named(
    constructor_eager: ConstructorEager, request: pytest.FixtureRequest
) -> None:
    if "cudf" in str(constructor_eager):
        reason = "cuDF doesn't support iter_rows"
        request.applymarker(pytest.mark.xfail(reason=reason))
    df = nw.from_native(constructor_eager(data_na), eager_only=True)
    result = list(df.iter_rows(named=True))
    expected: list[dict[str, Any]] = [
        {"a": None, "b": 4, "z": 7.0},
        {"a": 3, "b": 4, "z": None},
        {"a": 2, "b": 6, "z": 9.0},
    ]
    for i, row in enumerate(expected):
        for col, value in row.items():
            value_in_result = result[i][col]
            if value is None:
                assert value_in_result is None or is_pd_na(
                    value_in_result
                )  # because float('nan') != float('nan')
            else:
                assert value_in_result == value


def rows_per_api(df: nw.DataFrame[Any]) -> list[list[tuple[Any, ...]]]:
    return [
        df.rows(named=False),
        list(df.iter_rows(named=False)),
        [tuple(row.values()) for row in df.rows(named=True)],
        [tuple(row.values()) for row in df.iter_rows(named=True)],
        [df.row(i) for i in range(len(df))],
    ]


@pytest.mark.filterwarnings(
    "ignore:.*all arguments of to_dict except for the argument:FutureWarning"
)
def test_rows_python_scalars(
    constructor_eager: ConstructorEager, request: pytest.FixtureRequest
) -> None:
    # https://github.com/narwhals-dev/narwhals/issues/4091
    if "cudf" in str(constructor_eager):
        reason = "cuDF doesn't support iter_rows"
        request.applymarker(pytest.mark.xfail(reason=reason))
    df = nw.from_native(constructor_eager(data), eager_only=True)
    for rows in rows_per_api(df):
        assert [tuple(type(v) for v in row) for row in rows] == [(int, int, float)] * 3


def test_rows_pandas_nullable_dtypes() -> None:
    # https://github.com/narwhals-dev/narwhals/issues/4091
    pd = pytest.importorskip("pandas")
    native = pd.DataFrame(
        {
            "a": pd.array([1, None], dtype="Int64"),
            "b": pd.array([True, None], dtype="boolean"),
        }
    )
    df = nw.from_native(native, eager_only=True)
    for rows in rows_per_api(df):
        (a, b), (a_missing, b_missing) = rows
        assert type(a) is int
        assert type(b) is bool
        assert is_pd_na(a_missing)
        assert is_pd_na(b_missing)


@pytest.mark.filterwarnings(
    "ignore:.*all arguments of to_dict except for the argument:FutureWarning"
)
def test_rows_temporal(
    constructor_eager: ConstructorEager, request: pytest.FixtureRequest
) -> None:
    if "cudf" in str(constructor_eager):
        reason = "cuDF doesn't support iter_rows"
        request.applymarker(pytest.mark.xfail(reason=reason))
    data: dict[str, list[Any]] = {
        "date": [datetime(2026, 1, 1)],
        "duration": [timedelta(days=1)],
    }
    df = nw.from_native(constructor_eager(data), eager_only=True)
    for rows in rows_per_api(df):
        [(date, duration)] = rows
        assert isinstance(date, datetime)
        assert date == data["date"][0]
        assert isinstance(duration, timedelta)
        assert duration == data["duration"][0]
