from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
import narwhals.selectors as cs
from tests.utils import (
    DUCKDB_VERSION,
    POLARS_VERSION,
    Constructor,
    assert_equal_data,
    skip_if_no_windowed_corr_cov,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import TypeAlias

    from narwhals.typing import JoinStrategy

    Operation: TypeAlias = Callable[[nw.LazyFrame[Any], str], nw.LazyFrame[Any]]

# `d` is there to be mixed up with `c.d`.
DATA = {"i": [0, 1, 2], "c": [1, 1, None], "d": [4.0, 5.0, 6.0]}

NAMES = pytest.mark.parametrize("name", ["c.d", "c`d", "it's", 'c"d', "Mixed", "2c"])


def lazy_frame(
    constructor: Constructor, name: str, data: dict[str, Any] = DATA
) -> nw.LazyFrame[Any]:
    if "duckdb" in str(constructor):
        if DUCKDB_VERSION < PkgVersion("1.3"):
            pytest.skip("window functions need DuckDB 1.3")
        if ("." in name or '"' in name) and DUCKDB_VERSION < PkgVersion("2.0"):
            pytest.skip("DuckDB parses names with dots or double quotes")
    if "polars" in str(constructor) and POLARS_VERSION < PkgVersion("1.9"):
        pytest.skip("`over(order_by=...)` needs Polars 1.9")
    return nw.from_native(constructor(data)).lazy().rename({"c": name})


@NAMES
@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        pytest.param(lambda lf, c: lf.select("i", c), {"i": [0, 1, 2], "c": [1, 1, None]}, id="select"),
        pytest.param(lambda lf, _: lf.select("i", nw.nth(1)), {"i": [0, 1, 2], "c": [1, 1, None]}, id="nth"),
        pytest.param(lambda lf, _: lf.select(cs.numeric()), DATA, id="selector"),
        pytest.param(lambda lf, c: lf.with_columns(nw.col(c) + 1), DATA | {"c": [2, 2, None]}, id="with_columns-replace"),
        pytest.param(lambda lf, c: lf.rename({c: "x"}).with_columns(nw.col("x").alias(c)).drop("x"), {"i": [0, 1, 2], "d": [4.0, 5.0, 6.0], "c": [1, 1, None]}, id="with_columns-add"),
        pytest.param(lambda lf, c: lf.filter(nw.col(c) == 1), {"i": [0, 1], "c": [1, 1], "d": [4.0, 5.0]}, id="filter"),
        pytest.param(lambda lf, c: lf.drop(c), {"i": [0, 1, 2], "d": [4.0, 5.0, 6.0]}, id="drop"),
        pytest.param(lambda lf, c: lf.drop_nulls(c), {"i": [0, 1], "c": [1, 1], "d": [4.0, 5.0]}, id="drop_nulls"),
        pytest.param(lambda lf, c: lf.top_k(2, by=c), {"i": [0, 1], "c": [1, 1], "d": [4.0, 5.0]}, id="top_k"),
        pytest.param(lambda lf, c: lf.unique(c, keep="last", order_by="i"), {"i": [1, 2], "c": [1, None], "d": [5.0, 6.0]}, id="unique"),
        pytest.param(lambda lf, c: lf.with_columns(nw.col(c).fill_null(0)).with_row_index("i2", order_by=[c, "i"]), {"i2": [1, 2, 0], **DATA, "c": [1, 1, 0]}, id="with_row_index"),
        pytest.param(lambda lf, c: lf.group_by(c).agg(nw.col("i").max()), {"c": [1, None], "i": [1, 2]}, id="group_by"),
        pytest.param(lambda lf, c: lf.group_by("i", c).agg(), {"i": [0, 1, 2], "c": [1, 1, None]}, id="group_by-no_aggs"),
        pytest.param(lambda lf, c: lf.group_by(c, drop_null_keys=True).agg(nw.col("i").max()), {"c": [1], "i": [1]}, id="group_by-drop_null_keys"),
        pytest.param(lambda lf, c: lf.select("i", nw.col("d").sum().over(c)), {"i": [0, 1, 2], "d": [9.0, 9.0, 6.0]}, id="over-partition_by"),
        pytest.param(lambda lf, c: lf.with_columns(nw.col(c).fill_null(0)).select("i", nw.col("i").cum_sum().over(order_by=[c, "i"]).alias("s")), {"i": [0, 1, 2], "s": [2, 3, 2]}, id="over-order_by"),
        pytest.param(lambda lf, c: lf.select("i", c).unpivot(on=[c], index=["i"]), {"i": [0, 1, 2], "variable": ["c", "c", "c"], "value": [1, 1, None]}, id="unpivot-on"),
        pytest.param(lambda lf, c: lf.unpivot(on=["d"], index=[c, "i"]), {"c": [1, 1, None], "i": [0, 1, 2], "variable": ["d", "d", "d"], "value": [4.0, 5.0, 6.0]}, id="unpivot-index"),
        pytest.param(lambda lf, c: lf.drop(c).unpivot(on=["d"], index=["i"], variable_name=c), {"i": [0, 1, 2], "c": ["d", "d", "d"], "value": [4.0, 5.0, 6.0]}, id="unpivot-variable_name"),
    ],
)  # fmt: skip
def test_operation(
    constructor: Constructor,
    name: str,
    operation: Operation,
    expected: dict[str, Any],
    request: pytest.FixtureRequest,
) -> None:
    if "sqlframe" in str(constructor):
        node_id = request.node.callspec.id
        special = any(ch in name for ch in ".`'\"")
        sqlframe_bug = (
            (special and any(op in node_id for op in ("with_columns", "with_row_index")))
            or (name in {"c`d", "it's", 'c"d'} and "over-order_by" in node_id)
            or (
                name == "c.d"
                and any(op in node_id for op in ("-drop-", "unpivot-variable_name"))
            )
            or (name != "2c" and "unpivot-on" in node_id)
        )
        if sqlframe_bug:
            request.applymarker(
                pytest.mark.xfail(
                    reason="SQLFrame parses column names in `withColumns`/`drop` and alters `unpivot` labels."
                )
            )
    lf = lazy_frame(constructor, name)
    result = operation(lf, name)
    expected = {
        name if key == "c" else key: [name if value == "c" else value for value in values]
        for key, values in expected.items()
    }
    sort_by = "i" if "i" in expected else name
    assert_equal_data(result.sort(sort_by), expected)


@NAMES
@pytest.mark.parametrize("descending", [True, False])
def test_sort(constructor: Constructor, name: str, *, descending: bool) -> None:
    result = lazy_frame(constructor, name).sort(
        name, "i", descending=descending, nulls_last=True
    )
    expected = [1, 0, 2] if descending else [0, 1, 2]
    assert_equal_data(result.select("i"), {"i": expected})


@pytest.mark.filterwarnings(
    "ignore:.*Merging dataframes with merge column data type mismatches:UserWarning:dask"
)
@NAMES
@pytest.mark.parametrize(
    ("how", "expected"),
    [
        ("inner", {"i": [0, 1], "c": [1, 1], "d": [4.0, 5.0], "d_right": [7, 7]}),
        ("left", {**DATA, "d_right": [7, 7, None]}),
        ("full", {"i": [0, 1, 2, None], "c": [1, 1, None, None], "d": [4.0, 5.0, 6.0, None], "d_right": [7, 7, None, 8], "c_right": [1, 1, None, 3]}),
        ("semi", {"i": [0, 1], "c": [1, 1], "d": [4.0, 5.0]}),
        ("anti", {"i": [2], "c": [None], "d": [6.0]}),
        ("cross", {"i": [0, 0, 1, 1, 2, 2], "c": [1, 1, 1, 1, None, None], "d": [4.0, 4.0, 5.0, 5.0, 6.0, 6.0], "d_right": [7, 8, 7, 8, 7, 8], "c_right": [1, 3, 1, 3, 1, 3]}),
    ],
)  # fmt: skip
def test_join(
    constructor: Constructor, name: str, how: JoinStrategy, expected: dict[str, Any]
) -> None:
    left = lazy_frame(constructor, name)
    right = lazy_frame(constructor, name, {"d": [7, 8], "c": [1, 3]})
    on = None if how == "cross" else name
    result = left.join(right, on=on, how=how)
    expected = {
        key.replace("c", name) if key[0] == "c" else key: v for key, v in expected.items()
    }
    by = [col for col in ("i", "d_right") if col in expected]
    assert_equal_data(result.sort(by, nulls_last=True), expected)
    assert result.collect_schema().names() == list(expected)


@NAMES
def test_corr_cov_over(constructor: Constructor, name: str) -> None:
    skip_if_no_windowed_corr_cov(constructor)
    lf = lazy_frame(constructor, name).filter(~nw.col(name).is_null())
    result = lf.select(corr=nw.corr("i", "d").over(name), cov=nw.cov("i", "d").over(name))
    assert_equal_data(result, {"corr": [1.0, 1.0], "cov": [0.5, 0.5]})


@NAMES
def test_explode(constructor: Constructor, name: str) -> None:
    if any(x in str(constructor) for x in ("pandas", "pyarrow", "modin", "cudf", "dask")):
        pytest.skip("`explode` needs a nested dtype")
    data = {"i": [0, 1, 2], "c": [[1, 2], None, []]}
    lf = lazy_frame(constructor, name, data)
    result = lf.explode(name).sort("i", name)
    assert_equal_data(result, {"i": [0, 0, 1, 2], name: [1, 2, None, None]})
    result = lf.explode(name, empty_as_null=False, keep_nulls=False).sort("i", name)
    assert_equal_data(result, {"i": [0, 0], name: [1, 2]})
    result = lf.with_columns(x=nw.col(name)).explode("x").sort("i", "x")
    assert_equal_data(
        result.select("i", "x"), {"i": [0, 0, 1, 2], "x": [1, 2, None, None]}
    )


def test_wide_unpivot(constructor: Constructor, request: pytest.FixtureRequest) -> None:
    if "sqlframe" in str(constructor):
        request.applymarker(
            pytest.mark.xfail(reason="SQLFrame lowercases `unpivot` variable labels.")
        )
    n = 400
    lf = nw.from_native(constructor({f"C{i}": [i] for i in range(n)})).lazy()
    result = lf.unpivot().collect()
    name_to_value = dict(result.select("variable", "value").iter_rows())
    assert name_to_value == {f"C{i}": i for i in range(n)}


def test_name_with_leading_digit(constructor: Constructor) -> None:
    lf = nw.from_native(constructor({"i": [0], "2c": [1], "d": [2]})).lazy()
    assert lf.collect_schema().names() == ["i", "2c", "d"]
    assert_equal_data(lf.drop("i"), {"2c": [1], "d": [2]})
    assert_equal_data(lf.rename({"i": "j"}), {"j": [0], "2c": [1], "d": [2]})
    assert_equal_data(lf.with_columns(nw.all() + 1), {"i": [1], "2c": [2], "d": [3]})


def test_names_differ_in_case(constructor: Constructor) -> None:
    if any(x in str(constructor) for x in ("duckdb", "sqlframe", "ibis")):
        pytest.skip("DuckDB ignores case, so `x` and `X` are ambiguous")
    data = {"x": [1, 1], "y": [2, 2], "z": [3, 3]}
    lf = nw.from_native(constructor(data)).lazy().rename({"y": "X"})
    assert_equal_data(lf.drop("z"), {"x": [1, 1], "X": [2, 2]})
    assert_equal_data(lf.unique("z"), {"x": [1], "X": [2], "z": [3]})
