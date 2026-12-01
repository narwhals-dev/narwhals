from __future__ import annotations

import math
from datetime import date, datetime
from typing import TYPE_CHECKING, Any, get_args

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from narwhals._typing import (
    Encode,
    NullPolicyLiteral,
    Preserve,
    Sentinel,
    parse_null_policy,
)
from narwhals._utils import NO_DEFAULT
from narwhals.exceptions import InvalidOperationError
from tests.utils import (
    PANDAS_VERSION,
    POLARS_VERSION,
    ConstructorEager,
    assert_equal_data,
    assert_equal_series,
)

if TYPE_CHECKING:
    from narwhals._typing import NoDefault


def factorize_frame(constructor: ConstructorEager, values: Any) -> nw.DataFrame[Any]:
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
    return nw.from_native(constructor({"a": values}), eager_only=True)


NULL_ARGS = [
    NULL_PRESERVE := {"null_policy": "preserve"},
    NULL_ENCODE := {"null_policy": "encode"},
    NULL_SENTINEL_NEG1 := {"null_policy": "sentinel", "sentinel": -1},
    NULL_SENTINEL_NEG2 := {"null_policy": "sentinel", "sentinel": -2},
]


@pytest.mark.parametrize(
    ("values", "expected_unique"),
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
@pytest.mark.parametrize("null_policy_args", NULL_ARGS)
def test_factorize_nonnull(
    constructor_eager: ConstructorEager,
    *,
    values: list[Any],
    null_policy_args: dict[str, Any],
    expected_unique: list[Any],
) -> None:
    df = factorize_frame(constructor_eager, values)
    encoded_result = df["a"].factorize(**null_policy_args)
    codes, uniqs = encoded_result

    reconstructed_values = {"a": [uniqs[i] if i >= 0 else None for i in codes]}
    assert_equal_data(df, reconstructed_values)
    assert uniqs.dtype == df["a"].dtype
    assert len(uniqs) == len(expected_unique)

    assert codes.dtype == nw.Int64
    assert len(codes) == len(values)

    assert (codes >= 0).all()
    assert codes.name == "codes"
    assert uniqs.name == "uniques"

    assert_equal_series(
        encoded_result.uniques, [*encoded_result.mapping.keys()], name=uniqs.name
    )
    assert [*encoded_result.mapping.values()] == [*range(len(encoded_result.uniques))]


@pytest.mark.parametrize(
    ("values", "null_policy_args", "expected_unique"),
    [
        ([None], NULL_PRESERVE, []),
        ([None], NULL_ENCODE, [None]),
        ([None], NULL_SENTINEL_NEG2, []),
        ([*"abcabc", None], NULL_PRESERVE, ["a", "b", "c"]),
        ([*"abcabc", None], NULL_ENCODE, ["a", "b", "c", None]),
        ([*"abcabc", None], NULL_SENTINEL_NEG2, ["a", "b", "c"]),
        ([1, 2, 3, 2, None], NULL_PRESERVE, [1, 2, 3]),
        ([1, 2, 3, 2, None], NULL_ENCODE, [1, 2, 3, None]),
        ([1, 2, 3, 2, None], NULL_SENTINEL_NEG2, [1, 2, 3]),
        ([1.1, 2.2, 3.3, 2.2, None], NULL_PRESERVE, [1.1, 2.2, 3.3]),
        ([1.1, 2.2, 3.3, 2.2, None], NULL_ENCODE, [1.1, 2.2, 3.3, None]),
        ([1.1, 2.2, 3.3, 2.2, None], NULL_SENTINEL_NEG2, [1.1, 2.2, 3.3]),
        ([None, None], NULL_PRESERVE, []),
        ([None, None], NULL_ENCODE, [None]),
        ([None, None], NULL_SENTINEL_NEG2, []),
        ([*"abcabc", None, None], NULL_PRESERVE, ["a", "b", "c"]),
        ([*"abcabc", None, None], NULL_ENCODE, ["a", "b", "c", None]),
        ([*"abcabc", None, None], NULL_SENTINEL_NEG2, ["a", "b", "c"]),
        ([1, 2, 3, 2, None, None], NULL_PRESERVE, [1, 2, 3]),
        ([1, 2, 3, 2, None, None], NULL_ENCODE, [1, 2, 3, None]),
        ([1, 2, 3, 2, None, None], NULL_SENTINEL_NEG2, [1, 2, 3]),
        ([1.1, 2.2, 3.3, 2.2, None, None], NULL_PRESERVE, [1.1, 2.2, 3.3]),
        ([1.1, 2.2, 3.3, 2.2, None, None], NULL_ENCODE, [1.1, 2.2, 3.3, None]),
        ([1.1, 2.2, 3.3, 2.2, None, None], NULL_SENTINEL_NEG2, [1.1, 2.2, 3.3]),
    ],
)
def test_factorize_null(
    constructor_eager: ConstructorEager,
    *,
    values: list[Any],
    null_policy_args: dict[str, Any],
    expected_unique: list[Any],
) -> None:
    df = factorize_frame(constructor_eager, values)
    encoded_result = df["a"].factorize(**null_policy_args)
    codes, uniqs = encoded_result

    reconstructed_values = {
        "a": [
            uniqs[i] if (not is_null and i >= 0) else None
            for i, is_null in zip(codes, codes.is_null(), strict=True)
        ]
    }
    assert_equal_data(df, reconstructed_values)
    assert uniqs.dtype == df["a"].dtype
    assert len(uniqs) == len(expected_unique)

    assert codes.dtype == nw.Int64
    assert len(codes) == len(values)

    assert codes.name == "codes"
    assert uniqs.name == "uniques"

    assert_equal_series(
        encoded_result.uniques, [*encoded_result.mapping.keys()], name=uniqs.name
    )
    assert [*encoded_result.mapping.values()] == [*range(len(encoded_result.uniques))]


@pytest.mark.parametrize(
    ("values", "expected_uniqs", "expected_codes"),
    [
        ([], [], []),
        ([*"abcabc"], ["a", "b", "c"], [0, 1, 2, 0, 1, 2]),
        ([1, 2, 3, 2], [1, 2, 3], [0, 1, 2, 1]),
        ([1.1, 2.2, 3.3, 2.2], [1.1, 2.2, 3.3], [0, 1, 2, 1]),
        ([*"cabca"], ["a", "b", "c"], [2, 0, 1, 2, 0]),
        ([3, 1, 2, 1], [1, 2, 3], [2, 0, 1, 0]),
        ([3.3, 1.1, 2.2, 1.1], [1.1, 2.2, 3.3], [2, 0, 1, 0]),
    ],
)
@pytest.mark.parametrize("null_policy_args", NULL_ARGS)
def test_factorize_sort_nonnull(
    constructor_eager: ConstructorEager,
    *,
    values: list[Any],
    null_policy_args: dict[str, Any],
    expected_uniqs: list[Any],
    expected_codes: list[int],
) -> None:
    df = factorize_frame(constructor_eager, values)
    codes, uniqs = df["a"].factorize(sort=True, **null_policy_args)

    assert_equal_series(uniqs, expected_uniqs, name="uniques")
    assert_equal_series(codes, expected_codes, name="codes")
    assert codes.dtype == nw.Int64


@pytest.mark.parametrize(
    ("values", "null_policy_args", "expected_uniqs", "expected_codes"),
    [
        ([None], NULL_PRESERVE, [], [None]),
        ([None], NULL_ENCODE, [None], [0]),
        ([None], NULL_SENTINEL_NEG2, [], [NULL_SENTINEL_NEG2["sentinel"]]),
        ([*"abcabc", None], NULL_PRESERVE, [*"abc"], [0, 1, 2, 0, 1, 2, None]),
        ([*"abcabc", None], NULL_ENCODE, [*"abc", None], [0, 1, 2, 0, 1, 2, 3]),
        (
            [*"abcabc", None],
            NULL_SENTINEL_NEG2,
            [*"abc"],
            [0, 1, 2, 0, 1, 2, NULL_SENTINEL_NEG2["sentinel"]],
        ),
        ([10, 11, 12, None], NULL_PRESERVE, [10, 11, 12], [0, 1, 2, None]),
        ([10, 11, 12, None], NULL_ENCODE, [10, 11, 12, None], [0, 1, 2, 3]),
        (
            [10, 11, 12, None],
            NULL_SENTINEL_NEG2,
            [10, 11, 12],
            [0, 1, 2, NULL_SENTINEL_NEG2["sentinel"]],
        ),
        ([12, None, 10, 11], NULL_PRESERVE, [10, 11, 12], [2, None, 0, 1]),
        ([12, None, 10, 11], NULL_ENCODE, [10, 11, 12, None], [2, 3, 0, 1]),
        ([12, None, 10, 11], NULL_SENTINEL_NEG1, [10, 11, 12], [2, -1, 0, 1]),
        ([12, None, 10, 11], NULL_SENTINEL_NEG2, [10, 11, 12], [2, -2, 0, 1]),
        ([None, None], NULL_PRESERVE, [], [None, None]),
        ([None, None], NULL_ENCODE, [None], [0, 0]),
        (
            [None, None],
            NULL_SENTINEL_NEG2,
            [],
            [NULL_SENTINEL_NEG2["sentinel"], NULL_SENTINEL_NEG2["sentinel"]],
        ),
        (
            [*"abcabc", None, None],
            NULL_PRESERVE,
            [*"abc"],
            [0, 1, 2, 0, 1, 2, None, None],
        ),
        ([*"abcabc", None, None], NULL_ENCODE, [*"abc", None], [0, 1, 2, 0, 1, 2, 3, 3]),
        (
            [*"abcabc", None, None],
            NULL_SENTINEL_NEG2,
            [*"abc"],
            [
                0,
                1,
                2,
                0,
                1,
                2,
                NULL_SENTINEL_NEG2["sentinel"],
                NULL_SENTINEL_NEG2["sentinel"],
            ],
        ),
        ([10, 11, 12, None, None], NULL_PRESERVE, [10, 11, 12], [0, 1, 2, None, None]),
        ([10, 11, 12, None, None], NULL_ENCODE, [10, 11, 12, None], [0, 1, 2, 3, 3]),
        (
            [10, 11, 12, None, None],
            NULL_SENTINEL_NEG2,
            [10, 11, 12],
            [0, 1, 2, NULL_SENTINEL_NEG2["sentinel"], NULL_SENTINEL_NEG2["sentinel"]],
        ),
    ],
)
def test_factorize_sort_null(
    constructor_eager: ConstructorEager,
    *,
    values: list[Any],
    null_policy_args: dict[str, Any],
    expected_uniqs: list[Any],
    expected_codes: list[int],
) -> None:
    df = factorize_frame(constructor_eager, values)
    codes, uniqs = df["a"].factorize(sort=True, **null_policy_args)

    assert_equal_series(uniqs, expected_uniqs, name="uniques")
    assert_equal_series(codes, expected_codes, name="codes")
    assert codes.dtype == nw.Int64


@pytest.mark.parametrize(
    ("values", "null_policy_args", "expected", "expected_pandas"),
    [
        # `expected*` are `(uniques, codes)`; pandas-like backends treat NaN as null.
        (
            [1.1, 2.2, 1.1, float("nan")],
            NULL_PRESERVE,
            ([1.1, 2.2, float("nan")], [0, 1, 0, 2]),
            ([1.1, 2.2], [0, 1, 0, None]),
        ),
        (
            [1.1, 2.2, 1.1, float("nan")],
            NULL_ENCODE,
            ([1.1, 2.2, float("nan")], [0, 1, 0, 2]),
            ([1.1, 2.2, None], [0, 1, 0, 2]),
        ),
        (
            [1.1, 2.2, 1.1, float("nan")],
            NULL_SENTINEL_NEG2,
            ([1.1, 2.2, float("nan")], [0, 1, 0, 2]),
            ([1.1, 2.2], [0, 1, 0, -2]),
        ),
        (
            [1.1, 2.2, 1.1, float("nan"), None],
            NULL_PRESERVE,
            ([1.1, 2.2, float("nan")], [0, 1, 0, 2, None]),
            ([1.1, 2.2], [0, 1, 0, None, None]),
        ),
        (
            [1.1, 2.2, 1.1, float("nan"), None],
            NULL_ENCODE,
            ([1.1, 2.2, float("nan"), None], [0, 1, 0, 2, 3]),
            ([1.1, 2.2, None], [0, 1, 0, 2, 2]),
        ),
        (
            [1.1, 2.2, 1.1, float("nan"), None],
            NULL_SENTINEL_NEG2,
            ([1.1, 2.2, float("nan")], [0, 1, 0, 2, -2]),
            ([1.1, 2.2], [0, 1, 0, -2, -2]),
        ),
    ],
)
def test_factorize_nan_semantics(
    constructor_eager: ConstructorEager,
    *,
    values: list[float | None],
    null_policy_args: dict[str, Any],
    expected: tuple[list[Any], list[Any]],
    expected_pandas: tuple[list[Any], list[Any]],
) -> None:
    is_pandas_backend = any(x in str(constructor_eager) for x in ("pandas", "modin"))
    expected_uniques, expected_codes = expected_pandas if is_pandas_backend else expected

    df = factorize_frame(constructor_eager, values)

    codes, uniques = df["a"].factorize(sort=True, **null_policy_args)
    assert_equal_series(uniques, expected_uniques, name="uniques")
    assert_equal_series(codes, expected_codes, name="codes")

    # `assert_equal_series` treats NaN and null as equal; check them separately where
    # the backend keeps them distinct.
    if not is_pandas_backend:
        expected_null = [v is None for v in expected_uniques]
        expected_nan = [isinstance(v, float) and math.isnan(v) for v in expected_uniques]
        assert uniques.is_null().to_list() == expected_null
        assert uniques.is_nan().fill_null(value=False).to_list() == expected_nan


@pytest.mark.parametrize(("values", "expected_unique"), [([*"abcabc"], ["a", "b", "c"])])
@pytest.mark.parametrize("null_policy_args", NULL_ARGS)
def test_factorize_categoricals(
    constructor_eager: ConstructorEager,
    *,
    values: list[Any],
    expected_unique: list[Any],
    null_policy_args: dict[str, Any],
) -> None:
    native_values: Any = values
    if "pyarrow_table" in str(constructor_eager):
        import pyarrow as pa
        import pyarrow.compute as pc

        native_values = pc.dictionary_encode(pa.array(values))

    df = factorize_frame(constructor_eager, native_values).select(
        nw.col("a").cast(nw.Categorical)
    )
    encoded_result = df["a"].factorize(**null_policy_args)
    codes, uniqs = encoded_result

    reconstructed_values = {"a": [uniqs[i] if i >= 0 else None for i in codes]}
    assert_equal_data(df, reconstructed_values)
    assert uniqs.dtype == nw.Categorical
    assert len(uniqs) == len(expected_unique)

    assert codes.dtype == nw.Int64
    assert len(codes) == len(values)

    assert (codes >= 0).all()
    assert codes.name == "codes"
    assert uniqs.name == "uniques"

    assert_equal_series(
        encoded_result.uniques, [*encoded_result.mapping.keys()], name=uniqs.name
    )
    assert [*encoded_result.mapping.values()] == [*range(len(encoded_result.uniques))]


INVALID_ARGS: list[tuple[dict[str, Any], type[Exception], str]] = [
    (
        {"null_policy": "sentinel"},
        ValueError,
        "Must supply `sentinel` when null_policy='sentinel'",
    ),
    (
        {"null_policy": "preserve", "sentinel": -1},
        ValueError,
        "Argument `sentinel` is ignored when null_policy='preserve'",
    ),
    ({"null_policy": "drop"}, ValueError, "`null_policy` must be one of"),
    ({"null_policy": "drop", "sentinel": -1}, ValueError, "`null_policy` must be one of"),
    *(
        (
            {"null_policy": "sentinel", "sentinel": bad},
            ValueError,
            r"`sentinel` must be in the range \[-2\*\*63, -1\]",
        )
        for bad in (0, 1, True, 2**40, -(2**63) - 1)
    ),
    *(
        (
            {"null_policy": "sentinel", "sentinel": bad},
            TypeError,
            "`sentinel` must be an int",
        )
        for bad in (-2.5, None, "-1")
    ),
]


@pytest.mark.parametrize(("kwargs", "exception", "match"), INVALID_ARGS)
def test_factorize_invalid_args(
    kwargs: dict[str, Any], exception: type[Exception], match: str
) -> None:
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    s = nw.from_native(pa.chunked_array([["x", None, "z"]]), series_only=True)
    with pytest.raises(exception, match=match):
        s.factorize(**kwargs)


@pytest.mark.parametrize(("kwargs", "exception", "match"), INVALID_ARGS)
def test_parse_null_policy_invalid(
    kwargs: dict[str, Any], exception: type[Exception], match: str
) -> None:
    with pytest.raises(exception, match=match):
        parse_null_policy(kwargs["null_policy"], kwargs.get("sentinel", NO_DEFAULT))


@pytest.mark.parametrize(
    ("null_policy", "sentinel", "expected"),
    [
        ("preserve", NO_DEFAULT, Preserve),
        ("encode", NO_DEFAULT, Encode),
        ("sentinel", -1, Sentinel),
        ("sentinel", -(2**63), Sentinel),
    ],
)
def test_parse_null_policy(
    null_policy: NullPolicyLiteral, sentinel: int | NoDefault, expected: type[Any]
) -> None:
    policy = parse_null_policy(null_policy, sentinel)
    assert type(policy) is expected
    if isinstance(policy, Sentinel):
        assert policy.value == sentinel


def test_parse_null_policy_handles_every_literal() -> None:
    # Runtime counterpart to the `assert_never` in `parse_null_policy`: a value added to
    # `NullPolicyLiteral` without a parser case raises `AssertionError` here.
    for null_policy in get_args(NullPolicyLiteral):
        sentinel = -1 if null_policy == "sentinel" else NO_DEFAULT
        parse_null_policy(null_policy, sentinel)


def test_parse_null_policy_error_lists_every_option() -> None:
    with pytest.raises(ValueError, match="`null_policy` must be one of") as exc_info:
        parse_null_policy("drop", NO_DEFAULT)  # type: ignore[arg-type]
    for option in get_args(NullPolicyLiteral):
        assert repr(option) in str(exc_info.value)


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
@pytest.mark.parametrize("null_policy_args", NULL_ARGS)
def test_factorize_preserves_pandas_index(
    dtype: str, null_policy_args: dict[str, Any]
) -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    import pandas as pd

    index = pd.Index([10, 20, 30, 40])
    native = pd.Series(["b", "a", "b", None], index=index, dtype=dtype)
    s = nw.from_native(native, series_only=True)
    codes, _ = s.factorize(**null_policy_args)
    pd.testing.assert_index_equal(codes.to_native().index, index)


@pytest.mark.parametrize("sentinel", [-3, -(2**63)])
def test_factorize_sentinel_values(
    constructor_eager: ConstructorEager, sentinel: int
) -> None:
    s = factorize_frame(constructor_eager, ["b", None, "a"])["a"]
    codes, uniques = s.factorize(sort=True, null_policy="sentinel", sentinel=sentinel)
    assert_equal_series(codes, [1, sentinel, 0], name="codes")
    assert_equal_series(uniques, ["a", "b"], name="uniques")
    assert codes.dtype == nw.Int64


def test_factorize_nested_dtype_raises(constructor_eager: ConstructorEager) -> None:
    s = nw.from_native(constructor_eager({"a": [[1], [2], [1]]}))["a"]
    if not s.dtype.is_nested():
        pytest.skip(reason="pandas stores Python lists as object dtype")
    with pytest.raises(InvalidOperationError, match="not supported for nested dtypes"):
        s.factorize()
    with pytest.raises(ValueError, match="`null_policy` must be one of"):
        s.factorize(null_policy="drop")  # type: ignore[arg-type]


def test_encoded_is_namedtuple(constructor_eager: ConstructorEager) -> None:
    s = factorize_frame(constructor_eager, ["b", "a", "b"])["a"]
    result = s.factorize(sort=True)
    assert isinstance(result, tuple)
    assert isinstance(result, nw.Encoded)
    assert len(result) == 2
    assert result._fields == ("codes", "uniques")
    assert_equal_series(result[0], [1, 0, 1], name="codes")
    assert_equal_series(result[1], ["a", "b"], name="uniques")
    assert result.mapping == {"a": 0, "b": 1}
