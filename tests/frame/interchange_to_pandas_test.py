from __future__ import annotations

import pytest
from packaging.version import Version as PkgVersion

# `pd.api.interchange.from_dataframe` raises on non-pandas columns before pandas 1.5.3.
pytest.importorskip("pandas", minversion="1.5.3")
import pandas as pd

import narwhals.stable.v1 as nw_v1
from tests.utils import DUCKDB_VERSION, PANDAS_VERSION, interchange_frame

data = {"a": [1, 2, 3], "b": [4.0, 5.0, 6.0], "z": ["x", "y", "z"]}


@pytest.mark.filterwarnings("ignore:.*Interchange Protocol:DeprecationWarning")
def test_interchange_to_pandas() -> None:
    df_raw = pd.DataFrame(data)
    df = nw_v1.from_native(interchange_frame(df_raw), eager_or_interchange_only=True)
    assert df.to_pandas().equals(df_raw)


def test_interchange_ibis_to_pandas(
    tmpdir: pytest.TempdirFactory, request: pytest.FixtureRequest
) -> None:  # pragma: no cover
    pytest.importorskip("ibis")
    import ibis

    try:
        ibis.set_backend("duckdb")
    except ImportError:
        request.applymarker(pytest.mark.xfail)
    df_raw = pd.DataFrame(data)

    filepath = str(tmpdir / "file.parquet")  # type: ignore[operator]
    df_raw.to_parquet(filepath)

    tbl = ibis.read_parquet(filepath)
    df = nw_v1.from_native(tbl, eager_or_interchange_only=True)

    assert df.to_pandas().equals(df_raw)


def test_interchange_duckdb_to_pandas(request: pytest.FixtureRequest) -> None:
    pytest.importorskip("duckdb")
    import duckdb

    if PANDAS_VERSION >= PkgVersion("3") and DUCKDB_VERSION < PkgVersion("1.4.4"):
        # https://github.com/duckdb/duckdb/issues/18297
        request.applymarker(pytest.mark.xfail)

    df_raw = pd.DataFrame(data)
    con = duckdb.connect()
    rel = con.sql("select * from df_raw")
    df = nw_v1.from_native(rel, eager_or_interchange_only=True)

    assert df.to_pandas().equals(df_raw)
