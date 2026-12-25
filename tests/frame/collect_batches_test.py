from __future__ import annotations

from typing import Any

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
import narwhals.stable.v1 as nw_v1
import narwhals.stable.v2 as nw_v2
from narwhals._utils import Implementation
from narwhals.exceptions import InvalidOperationError
from tests.utils import DUCKDB_VERSION, Constructor, assert_equal_data, sqlframe_session

data = {"a": [1, 2, 3, 4, 5], "b": [6.0, 7.0, 8.0, 9.0, 10.0]}

EAGER = {
    Implementation.PANDAS,
    Implementation.MODIN,
    Implementation.CUDF,
    Implementation.PYARROW,
}
MIN_VERSIONS: dict[Implementation, tuple[int, ...]] = {
    Implementation.POLARS: (1, 37),
    Implementation.DUCKDB: (0,),
    Implementation.IBIS: (0,),
    Implementation.SQLFRAME: (0,),
    Implementation.PYSPARK: (4, 2),
    Implementation.PYSPARK_CONNECT: (4, 2),
}


def can_stream(lf: nw.LazyFrame[Any]) -> bool:
    impl = lf.implementation
    if impl in EAGER:
        return True
    return impl in MIN_VERSIONS and impl._backend_version() >= MIN_VERSIONS[impl]


def lazy_or_skip(constructor: Constructor) -> nw.LazyFrame[Any]:
    lf = nw.from_native(constructor(data)).lazy()
    if not can_stream(lf):
        pytest.skip(reason="backend can't stream")
    if lf.implementation.is_ibis() and DUCKDB_VERSION >= PkgVersion("2"):
        pytest.skip(reason="https://github.com/ibis-project/ibis/issues/12196")
    return lf


def test_collect_batches_not_implemented(constructor: Constructor) -> None:
    lf = nw.from_native(constructor(data)).lazy()
    if can_stream(lf):
        pytest.skip(reason="backend can stream")
    # Raises on the call, not on the first batch.
    with pytest.raises(NotImplementedError, match="collect_batches"):
        lf.collect_batches()


@pytest.mark.parametrize("chunk_size", [None, 1, 2, 5, 10])
def test_collect_batches(constructor: Constructor, chunk_size: int | None) -> None:
    lf = lazy_or_skip(constructor)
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
    lf = lazy_or_skip(constructor).filter(nw.col("a") > 10)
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
    lf = lazy_or_skip(constructor)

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


@pytest.mark.parametrize("chunk_size", [None, 1])
def test_collect_batches_polars_error(chunk_size: int | None) -> None:
    # The failing value comes after a valid one, so a backend that ends the
    # stream early instead of raising would yield a partial result.
    pl = pytest.importorskip("polars")
    lf = nw.from_native(pl.LazyFrame({"a": ["1", "x", "3"]})).with_columns(
        nw.col("a").cast(nw.Int64)
    )
    if not can_stream(lf):
        pytest.skip(reason="requires polars>=1.37")
    with pytest.raises(InvalidOperationError):
        list(lf.collect_batches(chunk_size=chunk_size))


def test_collect_batches_duckdb_duplicate_names() -> None:
    duckdb = pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    lf = nw.from_native(duckdb.sql("SELECT 1 AS a, 2 AS a WHERE 1 = 0"))
    with pytest.raises(nw.exceptions.DuplicateError):
        list(lf.collect_batches())


def test_collect_batches_duckdb_error_releases_connection() -> None:
    duckdb = pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    con = duckdb.connect()
    lf = nw.from_native(con.sql("SELECT 1 AS a, 2 AS a FROM range(100000)"))
    # The exception info stays alive, as it would for a caller that keeps it.
    with pytest.raises(nw.exceptions.DuplicateError) as excinfo:
        list(lf.collect_batches(chunk_size=10))
    assert excinfo.value is not None
    assert con.execute("SELECT 42").fetchall() == [(42,)]


@pytest.mark.parametrize("nw_stable", [nw_v1, nw_v2])
def test_collect_batches_not_in_stable(nw_stable: Any) -> None:
    pl = pytest.importorskip("polars")
    lf = nw_stable.from_native(pl.LazyFrame(data))
    with pytest.raises(NotImplementedError, match="'collect_batches' is not implemented"):
        lf.collect_batches()


def test_collect_batches_does_not_collect(
    constructor: Constructor, monkeypatch: pytest.MonkeyPatch
) -> None:
    lf = lazy_or_skip(constructor)
    if lf.implementation in EAGER:
        pytest.skip(reason="already in memory")

    def collect(*_: Any, **__: Any) -> Any:  # pragma: no cover
        msg = "should not collect"
        raise AssertionError(msg)

    monkeypatch.setattr(type(lf._compliant_frame), "collect", collect)
    batches = list(lf.collect_batches(chunk_size=2))
    assert_equal_data(nw.concat(batches).sort("a"), data)


def test_collect_batches_sqlframe_duplicate_names() -> None:
    pytest.importorskip("sqlframe")
    pytest.importorskip("duckdb")
    # Without rows, so that no batch is there to be validated.
    lf = nw.from_native(sqlframe_session().sql("SELECT 1 AS a, 2 AS a WHERE 1 = 0"))
    with pytest.raises(nw.exceptions.DuplicateError):
        list(lf.collect_batches())


def _spark_session(constructor: Constructor) -> Any:  # pragma: no cover
    lf = nw.from_native(constructor(data)).lazy()
    impl = lf.implementation
    if not (impl.is_pyspark() or impl.is_pyspark_connect()) or not can_stream(lf):
        pytest.skip(reason="requires pyspark>=4.2")
    native: Any = lf.to_native()
    return native.sparkSession


@pytest.mark.parametrize("value", ["true", "TRUE", " True "])
def test_collect_batches_pyspark_large_types(
    constructor: Constructor, value: str
) -> None:  # pragma: no cover
    session = _spark_session(constructor)
    option = "spark.sql.execution.arrow.useLargeVarTypes"
    lf = nw.from_native(session.sql("SELECT concat('v', id) AS a FROM range(5)"))
    session.conf.set(option, value)
    try:
        with pytest.raises(NotImplementedError, match="SPARK-63318"):
            lf.collect_batches()
    finally:
        session.conf.unset(option)


def test_collect_batches_pyspark_errors(
    constructor: Constructor,
) -> None:  # pragma: no cover
    session = _spark_session(constructor)
    lf = nw.from_native(session.sql("SELECT 1 AS a, 2 AS a"))
    with pytest.raises(nw.exceptions.DuplicateError):
        list(lf.collect_batches())
    # The failing row comes last: the stream must not end early without raising.
    lf = nw.from_native(
        session.sql("SELECT IF(id = 19, raise_error('boom'), id) AS a FROM range(20)")
    )
    with pytest.raises(Exception, match="boom"):
        list(lf.collect_batches(chunk_size=2))
    lf = nw.from_native(session.range(3))
    with pytest.raises(nw.exceptions.ColumnNotFoundError):
        list(lf.select("missing").collect_batches())


@pytest.mark.parametrize("expr", ["{}", "array({})", "struct({} AS b)"])
def test_collect_batches_pyspark_timestamp(
    constructor: Constructor, expr: str
) -> None:  # pragma: no cover
    session = _spark_session(constructor)
    value = expr.format("TIMESTAMP_LTZ'2026-07-01 12:00:00'")
    lf = nw.from_native(session.sql(f"SELECT {value} AS a"))
    with pytest.raises(NotImplementedError, match="SPARK-62550"):
        list(lf.collect_batches())
