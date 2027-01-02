from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest
from packaging.version import Version as PkgVersion

pytest.importorskip("numpy")
import numpy as np

import narwhals as nw
from tests.utils import POLARS_VERSION, assert_equal_data

if TYPE_CHECKING:
    from narwhals._typing import EagerAllowed
    from narwhals.typing import _2DArray


arr: _2DArray = cast("_2DArray", np.array([[5, 2, 0, 1], [1, 4, 7, 8], [1, 2, 3, 9]]))
expected = {
    "column_0": [5, 1, 1],
    "column_1": [2, 4, 2],
    "column_2": [0, 7, 3],
    "column_3": [1, 8, 9],
}


def test_from_numpy(eager_backend: EagerAllowed) -> None:
    result = nw.DataFrame.from_numpy(arr, backend=eager_backend)
    assert_equal_data(result, expected)
    assert isinstance(result, nw.DataFrame)


def test_from_numpy_schema_dict(eager_backend: EagerAllowed) -> None:
    schema = {"c": nw.Int16(), "d": nw.Float32(), "e": nw.Int16(), "f": nw.Float64()}
    result = nw.DataFrame.from_numpy(arr, backend=eager_backend, schema=schema)
    assert result.collect_schema() == schema


def test_from_numpy_schema_string_preserves_nulls(eager_backend: EagerAllowed) -> None:
    if "polars" in str(eager_backend) and POLARS_VERSION < PkgVersion("0.20.6"):
        pytest.skip(reason="casting Object to String requires Polars >= 0.20.6")
    rows = [["nan", None], [None, None], ["None", None]]
    data = np.array(rows, dtype=object)
    schema = {"flag": nw.String(), "absent": nw.String()}
    result = nw.DataFrame.from_numpy(data, schema=schema, backend=eager_backend)
    assert result.collect_schema() == schema
    assert result["flag"].is_null().to_list() == [False, True, False]
    assert result["absent"].is_null().all()
    assert_equal_data(result, {"flag": ["nan", None, "None"], "absent": [None] * 3})
    assert data.tolist() == rows


def test_from_numpy_schema_list(eager_backend: EagerAllowed) -> None:
    schema = ["c", "d", "e", "f"]
    result = nw.DataFrame.from_numpy(arr, backend=eager_backend, schema=schema)
    assert result.columns == schema


def test_from_numpy_schema_notvalid(eager_backend: EagerAllowed) -> None:
    with pytest.raises(TypeError, match=r"`schema.*expected.*types"):
        nw.DataFrame.from_numpy(arr, schema=5, backend=eager_backend)  # type: ignore[arg-type]


def test_from_numpy_non_eager() -> None:
    pytest.importorskip("duckdb")
    with pytest.raises(ValueError, match="lazy-only"):
        nw.DataFrame.from_numpy(arr, backend="duckdb")  # type: ignore[arg-type]


def test_from_numpy_not2d(eager_backend: EagerAllowed) -> None:
    with pytest.raises(ValueError, match="`from_numpy` only accepts 2D numpy arrays"):
        nw.DataFrame.from_numpy(np.array([0]), backend=eager_backend)


@pytest.mark.parametrize("schema", [None, ["x", "y", "z"]])
def test_from_numpy_square(eager_backend: EagerAllowed, schema: list[str] | None) -> None:
    # See https://github.com/narwhals-dev/narwhals/issues/3716:
    # Fortran-contiguous square array (as returned by polars' `to_numpy`) used to be
    # silently transposed on the polars backend, since polars infers column
    # orientation when the schema length matches both axes.
    rows = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    columns = [f"column_{i}" for i in range(3)] if schema is None else schema
    expected = {name: values for name, *values in zip(columns, *rows, strict=True)}

    square_arr = np.asfortranarray(rows)
    result = nw.DataFrame.from_numpy(square_arr, backend=eager_backend, schema=schema)
    assert_equal_data(result, expected)


def test_from_numpy_square_roundtrip(eager_backend: EagerAllowed) -> None:
    schema = ["a", "b", "c"]
    square_arr = np.asfortranarray([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    df = nw.DataFrame.from_numpy(square_arr, backend=eager_backend, schema=schema)
    result = nw.DataFrame.from_numpy(df.to_numpy(), backend=eager_backend, schema=schema)
    assert_equal_data(result, {"a": [0, 3, 6], "b": [1, 4, 7], "c": [2, 5, 8]})
