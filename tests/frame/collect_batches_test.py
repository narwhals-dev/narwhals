from __future__ import annotations

from typing import Any

import pytest

import narwhals as nw
import narwhals.stable.v1 as nw_v1
import narwhals.stable.v2 as nw_v2
from narwhals._utils import Implementation
from narwhals.exceptions import InvalidOperationError, NarwhalsUnstableWarning
from tests.utils import Constructor, assert_equal_data

data = {"a": [1, 2, 3, 4, 5], "b": [6.0, 7.0, 8.0, 9.0, 10.0]}


@pytest.mark.parametrize("chunk_size", [None, 1, 2, 5, 10])
def test_collect_batches(constructor: Constructor, chunk_size: int | None) -> None:
    lf = nw.from_native(constructor(data)).lazy()
    batches = list(lf.collect_batches(chunk_size=chunk_size))

    assert batches
    assert all(len(batch) > 0 for batch in batches)
    assert all(batch.collect_schema() == lf.collect_schema() for batch in batches)
    if chunk_size is not None:
        assert all(len(batch) <= chunk_size for batch in batches)
    result = nw.concat(batches).sort("a")
    assert_equal_data(result, data)


@pytest.mark.parametrize("chunk_size", [None, 2])
def test_collect_batches_empty(constructor: Constructor, chunk_size: int | None) -> None:
    lf = nw.from_native(constructor(data)).lazy().filter(nw.col("a") > 10)
    assert list(lf.collect_batches(chunk_size=chunk_size)) == []


@pytest.mark.parametrize("module", ["pandas", "polars", "pyarrow"])
@pytest.mark.parametrize("form", ["str", "implementation", "module"])
def test_collect_batches_to_backend(
    constructor: Constructor, module: str, form: str
) -> None:
    native = pytest.importorskip(module)
    pytest.importorskip("pyarrow")
    backend: Any = {
        "str": module,
        "implementation": {
            "pandas": Implementation.PANDAS,
            "polars": Implementation.POLARS,
            "pyarrow": Implementation.PYARROW,
        }[module],
        "module": native,
    }[form]
    expected_cls = native.Table if module == "pyarrow" else native.DataFrame
    lf = nw.from_native(constructor(data)).lazy()

    batches = list(lf.collect_batches(chunk_size=2, backend=backend))

    assert all(isinstance(batch.to_native(), expected_cls) for batch in batches)
    assert_equal_data(nw.concat(batches).sort("a"), data)


@pytest.mark.parametrize("chunk_size", [0, -1, True, 1.5])
def test_collect_batches_invalid_chunk_size(
    constructor: Constructor, chunk_size: Any
) -> None:
    lf = nw.from_native(constructor(data)).lazy()
    with pytest.raises(ValueError, match="`chunk_size` must be a positive integer"):
        lf.collect_batches(chunk_size=chunk_size)


@pytest.mark.parametrize("backend", ["duckdb", "foo", Implementation.DASK])
def test_collect_batches_invalid_backend(constructor: Constructor, backend: Any) -> None:
    lf = nw.from_native(constructor(data)).lazy()
    with pytest.raises(ValueError, match="Unsupported `backend` value"):
        lf.collect_batches(backend=backend)


def test_collect_batches_polars_error() -> None:
    pl = pytest.importorskip("polars")
    lf = nw.from_native(pl.LazyFrame({"a": ["x"]})).with_columns(
        nw.col("a").cast(nw.Int64)
    )
    batches = lf.collect_batches()
    with pytest.raises(InvalidOperationError):
        next(batches)


def test_collect_batches_duckdb_duplicate_names() -> None:
    duckdb = pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    lf = nw.from_native(duckdb.sql("SELECT 1 AS a, 2 AS a WHERE 1 = 0"))
    with pytest.raises(nw.exceptions.DuplicateError):
        list(lf.collect_batches())


@pytest.mark.parametrize("nw_stable", [nw_v1, nw_v2])
def test_collect_batches_stable(constructor: Constructor, nw_stable: Any) -> None:
    lf = nw_stable.from_native(constructor(data)).lazy()
    with pytest.warns(NarwhalsUnstableWarning, match="collect_batches"):
        batches = list(lf.collect_batches(chunk_size=2))
    assert all(isinstance(batch, nw_stable.DataFrame) for batch in batches)
    assert_equal_data(nw_stable.concat(batches).sort("a"), data)
