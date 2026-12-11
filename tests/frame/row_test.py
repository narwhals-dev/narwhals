from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from narwhals.exceptions import NarwhalsError, OutOfBoundsError
from tests.utils import POLARS_VERSION

if TYPE_CHECKING:
    from tests.utils import ConstructorEager


@pytest.mark.parametrize(
    ("index", "expected"), [(2, (3.0, 13)), (-1, (6.0, 16)), (-6, (1.0, 11))]
)
def test_row(
    request: pytest.FixtureRequest,
    constructor_eager: ConstructorEager,
    index: int,
    expected: tuple[float, int],
) -> None:
    if "cudf" in str(constructor_eager):
        reason = "cuDF does not support `row`"
        request.applymarker(pytest.mark.xfail(reason=reason))

    data = {"a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "b": [11, 12, 13, 14, 15, 16]}
    result = nw.from_native(constructor_eager(data), eager_only=True).row(index)
    assert result == expected


@pytest.mark.parametrize("drop", [[], ["a"]])
@pytest.mark.parametrize("index", [-4, 3])
def test_row_out_of_range(
    constructor_eager: ConstructorEager, drop: list[str], index: int
) -> None:
    df = nw.from_native(constructor_eager({"a": [1, 2, 3]}), eager_only=True).drop(drop)
    with pytest.raises(OutOfBoundsError, match="out of bounds") as exc_info:
        df.row(index)
    # Catchable as `IndexError`, and as `NarwhalsError` as Polars' error used to be.
    assert isinstance(exc_info.value, IndexError)
    assert isinstance(exc_info.value, NarwhalsError)


def test_row_without_columns(
    request: pytest.FixtureRequest, constructor_eager: ConstructorEager
) -> None:
    if "cudf" in str(constructor_eager):
        reason = "cuDF does not support `row`"
        request.applymarker(pytest.mark.xfail(reason=reason))
    if "polars" in str(constructor_eager) and POLARS_VERSION < PkgVersion("2"):
        reason = "Polars<2 drops the rows of a frame along with its last column"
        request.applymarker(pytest.mark.xfail(reason=reason))

    df = nw.from_native(constructor_eager({"a": [1, 2, 3]}), eager_only=True).drop("a")
    assert df.row(-1) == ()
