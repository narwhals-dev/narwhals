from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any, get_args

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from narwhals.exceptions import InvalidOperationError
from narwhals.typing import NullPolicy
from tests.utils import (
    PANDAS_VERSION,
    POLARS_VERSION,
    ConstructorEager,
    assert_equal_data,
    assert_equal_series,
    skip_if_no_tz_support,
    uses_pyarrow_backend,
)

if TYPE_CHECKING:
    from narwhals.dtypes import DType

NULL_POLICIES = get_args(NullPolicy)


def make_series(constructor: ConstructorEager, values: Any) -> nw.Series[Any]:
    if "polars" in str(constructor) and POLARS_VERSION < PkgVersion("1.0.0"):
        pytest.skip(reason="replace_strict only available after 1.0")
    if (
        constructor.__name__ == "pandas_constructor"
        and len(values) > 0
        and all(v is None for v in values)
    ):
        import pandas as pd

        # pandas would otherwise infer `object` for an all-None column
        values = pd.Series(values, dtype=float)
    return nw.from_native(constructor({"a": values}), eager_only=True)["a"]


def assert_encoded_invariants(series: nw.Series[Any], encoded: nw.Encoded) -> None:
    codes, uniques = encoded
    assert codes.name == "codes"
    assert uniques.name == "uniques"
    assert codes.dtype == nw.Int64
    assert uniques.dtype == series.dtype
    assert len(codes) == len(series)

    assert (codes.drop_nulls() >= 0).all()
    decoded = [
        None if is_null else uniques[code]
        for code, is_null in zip(codes.to_list(), codes.is_null().to_list(), strict=True)
    ]
    assert_equal_data(series.to_frame(), {"a": decoded})

    assert_equal_series(uniques, [*encoded.mapping.keys()], name="uniques")
    assert [*encoded.mapping.values()] == [*range(len(uniques))]


@pytest.mark.parametrize(
    ("values", "expected_uniques"),
    [
        ([], []),
        ([*"abcabc"], ["a", "b", "c"]),
        ([1, 2, 3, 2], [1, 2, 3]),
        ([1.1, 2.2, 3.3, 2.2], [1.1, 2.2, 3.3]),
        (
            [date(1970, 1, 1), date(1971, 1, 1), date(1970, 1, 1)],
            [date(1970, 1, 1), date(1971, 1, 1)],
        ),
        (
            [datetime(1970, 1, 1), datetime(1971, 1, 1), datetime(1970, 1, 1)],
            [datetime(1970, 1, 1), datetime(1971, 1, 1)],
        ),
    ],
)
@pytest.mark.parametrize("null_policy", NULL_POLICIES)
def test_factorize_nonnull(
    constructor_eager: ConstructorEager,
    *,
    values: list[Any],
    null_policy: NullPolicy,
    expected_uniques: list[Any],
) -> None:
    series = make_series(constructor_eager, values)
    encoded = series.factorize(null_policy=null_policy)
    assert_encoded_invariants(series, encoded)
    assert_equal_series(encoded.uniques, expected_uniques, name="uniques")


@pytest.mark.parametrize(
    ("values", "null_policy", "expected_uniques"),
    [
        ([None, None], "preserve", []),
        ([None, None], "encode", [None]),
        ([*"abcabc", None, None], "preserve", ["a", "b", "c"]),
        ([*"abcabc", None, None], "encode", ["a", "b", "c", None]),
        ([1, 2, 3, 2, None, None], "preserve", [1, 2, 3]),
        ([1, 2, 3, 2, None, None], "encode", [1, 2, 3, None]),
        ([1.1, 2.2, 3.3, 2.2, None, None], "preserve", [1.1, 2.2, 3.3]),
        ([1.1, 2.2, 3.3, 2.2, None, None], "encode", [1.1, 2.2, 3.3, None]),
    ],
)
def test_factorize_null(
    constructor_eager: ConstructorEager,
    *,
    values: list[Any],
    null_policy: NullPolicy,
    expected_uniques: list[Any],
) -> None:
    series = make_series(constructor_eager, values)
    encoded = series.factorize(null_policy=null_policy)
    assert_encoded_invariants(series, encoded)
    assert_equal_series(encoded.uniques, expected_uniques, name="uniques")


@pytest.mark.parametrize(
    ("null_policy", "expected_codes"),
    [("preserve", [0, None, 1, 2, 0]), ("encode", [0, 1, 2, 3, 0])],
)
def test_factorize_unsorted_is_first_appearance(
    constructor_eager: ConstructorEager,
    *,
    null_policy: NullPolicy,
    expected_codes: list[int | None],
) -> None:
    series = make_series(constructor_eager, ["c", None, "a", "b", "c"])
    encoded = series.factorize(null_policy=null_policy)
    assert_encoded_invariants(series, encoded)
    assert_equal_series(encoded.codes, expected_codes, name="codes")


@pytest.mark.parametrize(
    ("values", "expected_uniques", "expected_codes"),
    [
        ([], [], []),
        ([*"cabca"], ["a", "b", "c"], [2, 0, 1, 2, 0]),
        ([3, 1, 2, 1], [1, 2, 3], [2, 0, 1, 0]),
        ([3.3, 1.1, 2.2, 1.1], [1.1, 2.2, 3.3], [2, 0, 1, 0]),
    ],
)
@pytest.mark.parametrize("null_policy", NULL_POLICIES)
def test_factorize_sort_nonnull(
    constructor_eager: ConstructorEager,
    *,
    values: list[Any],
    null_policy: NullPolicy,
    expected_uniques: list[Any],
    expected_codes: list[int],
) -> None:
    series = make_series(constructor_eager, values)
    encoded = series.factorize(sort=True, null_policy=null_policy)
    assert_encoded_invariants(series, encoded)
    assert_equal_series(encoded.uniques, expected_uniques, name="uniques")
    assert_equal_series(encoded.codes, expected_codes, name="codes")


@pytest.mark.parametrize(
    ("values", "null_policy", "expected_uniques", "expected_codes"),
    [
        ([None, None], "preserve", [], [None, None]),
        ([None, None], "encode", [None], [0, 0]),
        (["b", None, "a", None], "preserve", ["a", "b"], [1, None, 0, None]),
        (["b", None, "a", None], "encode", ["a", "b", None], [1, 2, 0, 2]),
        ([12, None, 10, 11], "preserve", [10, 11, 12], [2, None, 0, 1]),
        ([12, None, 10, 11], "encode", [10, 11, 12, None], [2, 3, 0, 1]),
    ],
)
def test_factorize_sort_null(
    constructor_eager: ConstructorEager,
    *,
    values: list[Any],
    null_policy: NullPolicy,
    expected_uniques: list[Any],
    expected_codes: list[int | None],
) -> None:
    series = make_series(constructor_eager, values)
    encoded = series.factorize(sort=True, null_policy=null_policy)
    assert_encoded_invariants(series, encoded)
    assert_equal_series(encoded.uniques, expected_uniques, name="uniques")
    assert_equal_series(encoded.codes, expected_codes, name="codes")


@pytest.mark.parametrize(
    ("values", "null_policy", "expected", "expected_pandas"),
    [
        # `expected*` are `(uniques, codes)`; pandas-like backends treat NaN as null.
        (
            [1.1, 2.2, 1.1, float("nan")],
            "preserve",
            ([1.1, 2.2, float("nan")], [0, 1, 0, 2]),
            ([1.1, 2.2], [0, 1, 0, None]),
        ),
        (
            [1.1, 2.2, 1.1, float("nan")],
            "encode",
            ([1.1, 2.2, float("nan")], [0, 1, 0, 2]),
            ([1.1, 2.2, None], [0, 1, 0, 2]),
        ),
        (
            [1.1, 2.2, 1.1, float("nan"), None],
            "preserve",
            ([1.1, 2.2, float("nan")], [0, 1, 0, 2, None]),
            ([1.1, 2.2], [0, 1, 0, None, None]),
        ),
        (
            [1.1, 2.2, 1.1, float("nan"), None],
            "encode",
            ([1.1, 2.2, float("nan"), None], [0, 1, 0, 2, 3]),
            ([1.1, 2.2, None], [0, 1, 0, 2, 2]),
        ),
    ],
)
def test_factorize_nan_semantics(
    constructor_eager: ConstructorEager,
    *,
    values: list[float | None],
    null_policy: NullPolicy,
    expected: tuple[list[Any], list[Any]],
    expected_pandas: tuple[list[Any], list[Any]],
) -> None:
    # cuDF converts NaN to null on construction
    is_pandas_backend = any(
        x in str(constructor_eager) for x in ("pandas", "modin", "cudf")
    )
    expected_uniques, expected_codes = expected_pandas if is_pandas_backend else expected

    series = make_series(constructor_eager, values)
    codes, uniques = series.factorize(sort=True, null_policy=null_policy)
    assert_equal_series(uniques, expected_uniques, name="uniques")
    assert_equal_series(codes, expected_codes, name="codes")

    # `assert_equal_series` treats NaN and null as equal; check them separately where
    # the backend keeps them distinct.
    if not is_pandas_backend:
        expected_null = [v is None for v in expected_uniques]
        expected_nan = [isinstance(v, float) and math.isnan(v) for v in expected_uniques]
        assert uniques.is_null().to_list() == expected_null
        assert uniques.is_nan().fill_null(value=False).to_list() == expected_nan


@pytest.mark.parametrize("sort", [True, False])
@pytest.mark.parametrize(
    ("null_policy", "expected_n_uniques"), [("preserve", 2), ("encode", 3)]
)
def test_factorize_categoricals(
    constructor_eager: ConstructorEager,
    *,
    sort: bool,
    null_policy: NullPolicy,
    expected_n_uniques: int,
) -> None:
    # The null comes last, so it is the last unique whether or not `sort` is set.
    values: Any = ["b", "a", "b", None]
    if "pyarrow_table" in str(constructor_eager):
        import pyarrow as pa
        import pyarrow.compute as pc

        values = pc.dictionary_encode(pa.array(values))

    series = make_series(constructor_eager, values).cast(nw.Categorical)
    encoded = series.factorize(sort=sort, null_policy=null_policy)
    assert_encoded_invariants(series, encoded)
    expected_is_null = [False, False, True][:expected_n_uniques]
    assert encoded.uniques.is_null().to_list() == expected_is_null


@pytest.mark.parametrize(
    "dtype", [nw.Int8(), nw.Int32(), nw.UInt8(), nw.Float32(), nw.Boolean()]
)
def test_factorize_keeps_narrow_dtypes(
    constructor_eager: ConstructorEager, dtype: DType
) -> None:
    series = make_series(constructor_eager, [1, 0, 1]).cast(dtype)
    if series.dtype != dtype:
        # Modin 0.22 leaves `.dtype` stale after `astype` to int32/float32
        pytest.skip()
    assert series.factorize().uniques.dtype == series.dtype


def test_factorize_keeps_pandas_float16() -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    s = nw.from_native(pd.Series([1.0, 0.0], dtype="float16"), series_only=True)
    assert s.factorize().uniques.to_native().dtype == "float16"


@pytest.mark.parametrize(
    ("index_type", "per_chunk", "expected_index_type"),
    [("int8", 50, "int8"), ("int8", 100, "int32"), ("uint8", 100, "uint8")],
)
def test_factorize_dictionary_index_type(
    index_type: str, per_chunk: int, expected_index_type: str
) -> None:
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    # Two chunks with disjoint dictionaries: 2 * `per_chunk` uniques in total.
    dtype = pa.dictionary(getattr(pa, index_type)(), pa.string())
    chunks = [
        pa.array([f"{prefix}{i}" for i in range(per_chunk)])
        .dictionary_encode()
        .cast(dtype)
        for prefix in "ab"
    ]
    s = nw.from_native(pa.chunked_array(chunks), series_only=True)
    codes, uniques = s.factorize()
    assert codes.to_list() == list(range(2 * per_chunk))
    assert uniques.to_list() == s.to_list()
    expected = pa.dictionary(getattr(pa, expected_index_type)(), pa.string())
    assert uniques.to_native().type == expected


@pytest.mark.parametrize(
    "value",
    [
        date(2020, 1, 1),
        datetime(2020, 1, 1),
        datetime(2020, 1, 1, tzinfo=UTC),
        timedelta(days=1),
    ],
)
def test_factorize_empty_temporal(
    constructor_eager: ConstructorEager, value: Any
) -> None:
    if "modin_pyarrow" in str(constructor_eager):
        # Modin loses the pyarrow dtype when slicing a frame's column to length 0
        pytest.skip()
    series = make_series(constructor_eager, [value]).head(0)
    codes, uniques = series.factorize()
    assert codes.dtype == nw.Int64
    assert uniques.dtype == series.dtype
    assert len(codes) == len(uniques) == 0


def test_factorize_empty_decimal() -> None:
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    native = pa.chunked_array([pa.array([], pa.decimal128(5, 2))])
    s = nw.from_native(native, series_only=True)
    codes, uniques = s.factorize()
    assert uniques.to_native().type == pa.decimal128(5, 2)
    assert len(codes) == len(uniques) == 0


def test_factorize_empty_dictionary() -> None:
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    native = pa.chunked_array([], pa.dictionary(pa.uint32(), pa.string()))
    codes, uniques = nw.from_native(native, series_only=True).factorize()
    assert uniques.to_native().type == native.type
    assert len(codes) == len(uniques) == 0


@pytest.mark.parametrize("time_zone", ["UTC", "Europe/Rome"])
def test_factorize_tz_aware_null(
    constructor_eager: ConstructorEager, time_zone: str
) -> None:
    if time_zone != "UTC":
        skip_if_no_tz_support(constructor_eager)
    if uses_pyarrow_backend(constructor_eager) and PANDAS_VERSION < PkgVersion("2.1"):
        # `convert_time_zone` isn't supported for pyarrow-backed pandas<2.1
        pytest.skip()
    values = [
        datetime(2021, 1, 1, tzinfo=UTC),
        None,
        datetime(2020, 1, 1, tzinfo=UTC),
        datetime(2021, 1, 1, tzinfo=UTC),
    ]
    series = make_series(constructor_eager, values).dt.convert_time_zone(time_zone)
    encoded = series.factorize(null_policy="encode")
    assert_encoded_invariants(series, encoded)
    assert_equal_series(encoded.codes, [0, 1, 2, 0], name="codes")


def test_factorize_invalid_null_policy(constructor_eager: ConstructorEager) -> None:
    series = make_series(constructor_eager, ["a"])
    with pytest.raises(ValueError, match=r"'preserve', 'encode'.*found 'drop'"):
        series.factorize(null_policy="drop")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "dtype",
    [
        "object",
        pytest.param(
            "large_string[pyarrow]",
            marks=pytest.mark.skipif(
                PANDAS_VERSION < PkgVersion("2"),
                reason="pyarrow-backed dtypes require pandas>=2",
            ),
        ),
    ],
)
@pytest.mark.parametrize("null_policy", NULL_POLICIES)
def test_factorize_preserves_pandas_index(dtype: str, null_policy: NullPolicy) -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    import pandas as pd

    index = pd.Index([10, 20, 30, 40])
    native = pd.Series(["b", "a", "b", None], index=index, dtype=dtype)
    s = nw.from_native(native, series_only=True)
    codes, _ = s.factorize(null_policy=null_policy)
    pd.testing.assert_index_equal(codes.to_native().index, index)


def test_factorize_nested_dtype_raises(constructor_eager: ConstructorEager) -> None:
    s = nw.from_native(constructor_eager({"a": [[1], [2], [1]]}))["a"]
    if not s.dtype.is_nested():
        pytest.skip(reason="pandas stores Python lists as object dtype")
    with pytest.raises(InvalidOperationError, match="not supported for nested dtypes"):
        s.factorize()
    with pytest.raises(ValueError, match="`null_policy` must be one of"):
        s.factorize(null_policy="drop")  # type: ignore[arg-type]


def test_encoded_is_namedtuple(constructor_eager: ConstructorEager) -> None:
    s = make_series(constructor_eager, ["b", "a", "b"])
    result = s.factorize(sort=True)
    assert isinstance(result, tuple)
    assert isinstance(result, nw.Encoded)
    assert len(result) == 2
    assert result._fields == ("codes", "uniques")
    assert_equal_series(result[0], [1, 0, 1], name="codes")
    assert_equal_series(result[1], ["a", "b"], name="uniques")
    assert result.mapping == {"a": 0, "b": 1}
