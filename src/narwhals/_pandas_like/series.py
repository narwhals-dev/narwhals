from __future__ import annotations

import operator
import warnings
from typing import TYPE_CHECKING, Any, Literal, overload

from narwhals._compliant import EagerSeries, EagerSeriesHist
from narwhals._pandas_like.series_cat import PandasLikeSeriesCatNamespace
from narwhals._pandas_like.series_dt import PandasLikeSeriesDateTimeNamespace
from narwhals._pandas_like.series_list import PandasLikeSeriesListNamespace
from narwhals._pandas_like.series_map import PandasLikeSeriesMapNamespace
from narwhals._pandas_like.series_str import PandasLikeSeriesStringNamespace
from narwhals._pandas_like.series_struct import PandasLikeSeriesStructNamespace
from narwhals._pandas_like.utils import (
    NUMPY_VERSION,
    PANDAS_VERSION,
    align_and_extract_native,
    binary_string_sum_fallback,
    broadcast_series_to_index,
    floordiv_null_on_zero,
    get_dtype_backend,
    import_array_module,
    is_dtype_pyarrow,
    is_pandas_or_modin,
    narwhals_to_native_dtype,
    native_to_narwhals_dtype,
    object_native_to_narwhals_dtype,
    rename,
    select_columns_by_name,
    set_index,
)
from narwhals._typing_compat import assert_never
from narwhals._utils import (
    NO_DEFAULT,
    Implementation,
    _into_arrow_chunked_array,
    bin_search_edges,
    is_list_of,
    isinstance_or_issubclass,
)
from narwhals.dependencies import is_numpy_array_1d, is_pandas_like_series
from narwhals.dtypes import String
from narwhals.exceptions import ComputeError, InvalidOperationError

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable, Iterator, Sequence
    from types import ModuleType
    from typing import Self, TypeAlias

    import pandas as pd
    import polars as pl
    import pyarrow as pa
    from typing_extensions import TypeIs

    from narwhals._arrow.typing import ChunkedArrayAny
    from narwhals._compliant.series import HistData
    from narwhals._pandas_like.dataframe import PandasLikeDataFrame
    from narwhals._pandas_like.namespace import PandasLikeNamespace
    from narwhals._pandas_like.typing import NativeSeriesT
    from narwhals._translate import IntoArrowSeries
    from narwhals._typing import NoDefault
    from narwhals._utils import Version, _LimitedContext
    from narwhals.dtypes import DType, Enum
    from narwhals.typing import (
        ClosedInterval,
        FillNullStrategy,
        Into1DArray,
        IntoDType,
        ModeKeepStrategy,
        NonNestedLiteral,
        PythonLiteral,
        RankMethod,
        RollingInterpolationMethod,
        SizedMultiIndexSelector,
        _1DArray,
        _1DArrayBool,
        _1DArrayInt,
        _SliceIndex,
    )

    PandasHistData: TypeAlias = "HistData[pd.Series[Any], list[float]]"


PANDAS_TO_NUMPY_DTYPE_NO_MISSING = {
    "Int64": "int64",
    "int64[pyarrow]": "int64",
    "Int32": "int32",
    "int32[pyarrow]": "int32",
    "Int16": "int16",
    "int16[pyarrow]": "int16",
    "Int8": "int8",
    "int8[pyarrow]": "int8",
    "UInt64": "uint64",
    "uint64[pyarrow]": "uint64",
    "UInt32": "uint32",
    "uint32[pyarrow]": "uint32",
    "UInt16": "uint16",
    "uint16[pyarrow]": "uint16",
    "UInt8": "uint8",
    "uint8[pyarrow]": "uint8",
    "Float64": "float64",
    "float64[pyarrow]": "float64",
    "Float32": "float32",
    "float32[pyarrow]": "float32",
    "halffloat[pyarrow]": "float16",
}
PANDAS_TO_NUMPY_DTYPE_MISSING = {
    "Int64": "float64",
    "int64[pyarrow]": "float64",
    "Int32": "float64",
    "int32[pyarrow]": "float64",
    "Int16": "float64",
    "int16[pyarrow]": "float64",
    "Int8": "float64",
    "int8[pyarrow]": "float64",
    "UInt64": "float64",
    "uint64[pyarrow]": "float64",
    "UInt32": "float64",
    "uint32[pyarrow]": "float64",
    "UInt16": "float64",
    "uint16[pyarrow]": "float64",
    "UInt8": "float64",
    "uint8[pyarrow]": "float64",
    "Float64": "float64",
    "float64[pyarrow]": "float64",
    "Float32": "float32",
    "float32[pyarrow]": "float32",
    "halffloat[pyarrow]": "float16",
}


class PandasLikeSeries(EagerSeries[Any]):
    def __init__(
        self, native_series: Any, *, implementation: Implementation, version: Version
    ) -> None:
        self._name = native_series.name
        self._native_series = native_series
        self._implementation = implementation
        self._version = version
        # Flag which indicates if, in the final step before applying an operation,
        # the single value behind the PandasLikeSeries should be extract and treated
        # as a Scalar. For example, in `nw.col('a') - nw.lit(3)`, the latter would
        # become a Series of length 1. Rather that doing a full broadcast so it matches
        # the length of the whole dataframe, we just extract the scalar.
        self._broadcast = False

    @property
    def native(self) -> Any:
        return self._native_series

    def __native_namespace__(self) -> ModuleType:
        if self._implementation.is_pandas_like():
            return self._implementation.to_native_namespace()

        msg = f"Expected pandas/modin/cudf, got: {type(self._implementation)}"  # pragma: no cover
        raise AssertionError(msg)

    def __narwhals_namespace__(self) -> PandasLikeNamespace:
        from narwhals._pandas_like.namespace import PandasLikeNamespace

        return PandasLikeNamespace(self._implementation, self._version)

    def _gather(self, rows: SizedMultiIndexSelector[pd.Series[Any]]) -> Self:
        rows = list(rows) if isinstance(rows, tuple) else rows
        return self._with_native(self.native.iloc[rows])

    def _gather_slice(self, rows: _SliceIndex | range) -> Self:
        return self._with_native(
            self.native.iloc[slice(rows.start, rows.stop, rows.step)]
        )

    def _with_version(self, version: Version) -> Self:
        return self.__class__(
            self.native, implementation=self._implementation, version=version
        )

    def _with_native(self, series: Any, *, preserve_broadcast: bool = False) -> Self:
        result = self.__class__(
            series, implementation=self._implementation, version=self._version
        )
        if preserve_broadcast:
            result._broadcast = self._broadcast
        return result

    @classmethod
    def from_iterable(
        cls,
        data: Iterable[Any],
        *,
        context: _LimitedContext,
        name: str = "",
        dtype: IntoDType | None = None,
        index: Any = None,
    ) -> Self:
        implementation = context._implementation
        version = context._version
        ns = implementation.to_native_namespace()
        kwds: dict[str, Any] = {}
        if dtype:
            kwds["dtype"] = narwhals_to_native_dtype(dtype, None, implementation, version)
        else:
            if implementation.is_pandas():
                kwds["copy"] = False
            else:  # pragma: no cover
                pass
            if index is not None and len(index):
                kwds["index"] = index
        return cls.from_native(ns.Series(data, name=name, **kwds), context=context)

    @staticmethod
    def _is_native(obj: Any) -> TypeIs[Any]:
        return is_pandas_like_series(obj)  # pragma: no cover

    @classmethod
    def from_native(cls, data: Any, /, *, context: _LimitedContext) -> Self:
        return cls(data, implementation=context._implementation, version=context._version)

    @classmethod
    def from_numpy(cls, data: Into1DArray, /, *, context: _LimitedContext) -> Self:
        implementation = context._implementation
        arr = data if is_numpy_array_1d(data) else [data]
        kwds: dict[str, Any] = {"copy": False} if implementation.is_pandas() else {}
        native = implementation.to_native_namespace().Series(arr, name="", **kwds)
        return cls.from_native(native, context=context)

    @classmethod
    def from_arrow(cls, data: IntoArrowSeries, /, *, context: _LimitedContext) -> Self:
        import pyarrow as pa  # ignore-banned-import

        from narwhals._pandas_like.dataframe import PandasLikeDataFrame

        tbl = pa.Table.from_arrays([_into_arrow_chunked_array(data, context)], names=[""])
        df = PandasLikeDataFrame.from_arrow(tbl, context=context)
        return cls.from_native(df.get_column("").native, context=context)

    @classmethod
    def _align_full_broadcast(cls, *series: Self) -> Sequence[Self]:
        Series = series[0].__native_namespace__().Series
        lengths = [len(s) for s in series]
        target_length = max(
            length for length, s in zip(lengths, series, strict=False) if not s._broadcast
        )
        idx = series[lengths.index(target_length)].native.index
        reindexed = []
        for s in series:
            if s._broadcast:
                native = broadcast_series_to_index(
                    s.native, idx, is_nested=s.dtype.is_nested(), series_class=Series
                )
                compliant = s._with_native(native)
            elif s.native.index is not idx:
                native = set_index(s.native, idx, implementation=s._implementation)
                compliant = s._with_native(native)
            else:
                compliant = s
            reindexed.append(compliant)
        return reindexed

    @property
    def name(self) -> str:
        return self._name

    @property
    def dtype(self) -> DType:
        native_dtype = self.native.dtype
        return (
            native_to_narwhals_dtype(native_dtype, self._version, self._implementation)
            if native_dtype != "object"
            else object_native_to_narwhals_dtype(
                self.native, self._version, self._implementation
            )
        )

    @property
    def _array_funcs(self):  # type: ignore[no-untyped-def] # noqa: ANN202
        if TYPE_CHECKING:
            import numpy as np

            return np
        return import_array_module(self._implementation)

    def ewm_mean(
        self,
        *,
        com: float | None,
        span: float | None,
        half_life: float | None,
        alpha: float | None,
        adjust: bool,
        min_samples: int,
        ignore_nulls: bool,
    ) -> Self:
        ser = self.native
        mask_na = ser.isna()
        if self._implementation is Implementation.CUDF:
            if (min_samples == 0 and not ignore_nulls) or (not mask_na.any()):
                result = ser.ewm(
                    com=com, span=span, halflife=half_life, alpha=alpha, adjust=adjust
                ).mean()
            else:
                msg = (
                    "cuDF only supports `ewm_mean` when there are no missing values "
                    "or when both `min_period=0` and `ignore_nulls=False`"
                )
                raise NotImplementedError(msg)
        else:
            result = ser.ewm(
                com, span, half_life, alpha, min_samples, adjust, ignore_na=ignore_nulls
            ).mean()
        result[mask_na] = None
        return self._with_native(result)

    @overload
    def scatter(
        self, indices: Self, values: Self, *, in_place: Literal[True]
    ) -> None: ...
    @overload
    def scatter(
        self, indices: Self, values: Self, *, in_place: Literal[False] = False
    ) -> Self: ...

    def scatter(
        self, indices: Self, values: Self, *, in_place: bool = False
    ) -> Self | None:
        # !NOTE: See conversation at https://github.com/narwhals-dev/narwhals/pull/3444#discussion_r2787546529
        # to understand why signature differs from `CompliantSeries`
        import numpy as np  # ignore-banned-import

        impl = self._implementation
        native_series, indices_native = self.native, indices.native
        if indices_native.isna().any():
            msg = "Index values should not be null"
            raise ComputeError(msg)
        target_index = native_series.index[indices_native]
        values_native = values.native
        values_dtype, target_dtype = values_native.dtype, native_series.dtype
        if (
            values_dtype != target_dtype
            and isinstance(values_dtype, np.dtype)
            and isinstance(target_dtype, np.dtype)
            and values_dtype.kind in {"i", "u"}
            and target_dtype.kind in {"i", "u"}
        ):
            # pandas 3 refuses to set e.g. int64 values into an int32 column (pandas 2
            # upcasts the column instead), so cast them, but only when they fit:
            # `astype` to a narrower integer wraps around instead of raising.
            info = np.iinfo(target_dtype)
            if info.min <= values_native.min() and values_native.max() <= info.max:
                values_native = values_native.astype(target_dtype)
        if len(values_native) == 1 and len(target_index) > 1:
            values_native = values_native.repeat(len(target_index))
        if len(values_native) == len(target_index):
            # Pyarrow-backed dtypes keep the *first* value for a repeated position on
            # `iloc` assignment, whereas Polars (and NumPy) keep the last one.
            positions = indices_native.to_numpy().astype(np.intp) % len(native_series)
            _, last_from_end = np.unique(positions[::-1], return_index=True)
            if len(last_from_end) < len(positions):
                keep = np.sort(len(positions) - 1 - last_from_end)
                indices_native = indices_native.iloc[keep]
                values_native = values_native.iloc[keep]
                target_index = target_index[keep]
        values_native = set_index(values_native, target_index, implementation=impl)
        series = native_series if in_place else native_series.copy(deep=True)

        if impl.is_pandas() and in_place and NUMPY_VERSION < (2,):  # pragma: no cover
            values_native = values_native.copy()

        series.iloc[indices_native] = values_native

        return None if in_place else self._with_native(series)

    def cast(self, dtype: IntoDType) -> Self:
        if self.dtype == dtype and self.native.dtype != "object":
            # Avoid dealing with pandas' type-system if we can. Note that it's only
            # safe to do this if we're not starting with object dtype, see tests/expr_and_series/cast_test.py::test_cast_object_pandas
            # for an example of why.
            return self._with_native(self.native, preserve_broadcast=True)
        pd_dtype = narwhals_to_native_dtype(
            dtype,
            dtype_backend=get_dtype_backend(self.native.dtype, self._implementation),
            implementation=self._implementation,
            version=self._version,
        )
        result = self.native.astype(pd_dtype)
        if (
            pd_dtype is str
            and is_pandas_or_modin(self._implementation)
            and PANDAS_VERSION < (3,)
            and (null_mask := self.native.isna()).any()
        ):
            # NOTE: pandas<3.0.0, `astype(str)` renders nulls as `'None'` / `'nan'`
            # instead of keeping them null. Newer versions cast to a string dtype which
            # preserves them, and cuDF's string conversions keep the null mask,
            # so in neither case is there anything to restore.
            # NOTE: `astype` already returned a new object, so mask it in place.
            result.mask(null_mask, None, inplace=True)  # noqa: PD002
        return self._with_native(result, preserve_broadcast=True)

    def item(self, index: int | None = None) -> Any:
        # cuDF doesn't have Series.item().
        if index is None:
            if len(self) != 1:
                msg = (
                    "can only call '.item()' if the Series is of length 1,"
                    f" or an explicit index is provided (Series is of length {len(self)})"
                )
                raise ValueError(msg)
            return self.native.iloc[0]
        return self.native.iloc[index]

    def to_frame(self) -> PandasLikeDataFrame:
        from narwhals._pandas_like.dataframe import PandasLikeDataFrame

        return PandasLikeDataFrame(
            self.native.to_frame(),
            implementation=self._implementation,
            version=self._version,
            validate_column_names=False,
        )

    def to_list(self) -> list[Any]:
        is_cudf = self._implementation.is_cudf()
        return self.native.to_arrow().to_pylist() if is_cudf else self.native.to_list()

    def is_between(
        self, lower_bound: Any, upper_bound: Any, closed: ClosedInterval
    ) -> Self:
        ser = self.native
        _, lower_bound = align_and_extract_native(self, lower_bound)
        _, upper_bound = align_and_extract_native(self, upper_bound)
        if closed == "left":
            res = ser.ge(lower_bound) & ser.lt(upper_bound)
        elif closed == "right":
            res = ser.gt(lower_bound) & ser.le(upper_bound)
        elif closed == "none":
            res = ser.gt(lower_bound) & ser.lt(upper_bound)
        elif closed == "both":
            res = ser.ge(lower_bound) & ser.le(upper_bound)
        else:
            assert_never(closed)
        return self._with_native(res).alias(ser.name)

    def is_in(self, other: Any) -> Self:
        ser = self.native
        res = ser.isin(other)
        dtype_backend = get_dtype_backend(ser.dtype, self._implementation)
        if dtype_backend is not None:
            res = res.convert_dtypes(dtype_backend=dtype_backend)
            if self._implementation.is_pandas() and self._backend_version < (3, 0):
                res.mask(ser.isna(), inplace=True)  # noqa: PD002
            else:
                res = res.mask(ser.isna())
        return self._with_native(res)

    def arg_true(self) -> Self:
        ser = self.native
        size = len(ser)
        data = self._array_funcs.arange(size)
        result = ser.__class__(data, name=ser.name, index=ser.index).loc[ser]
        return self._with_native(result)

    def arg_min(self) -> int | None:
        return self._arg_extremum(self.native.argmin)

    def arg_max(self) -> int | None:
        return self._arg_extremum(self.native.argmax)

    def _arg_extremum(self, func: Callable[[], int]) -> int | None:
        if self._implementation.is_pandas() and self._backend_version >= (3,):
            # pandas>=3 raises for empty and all-null input on every dtype.
            try:
                return func()
            except ValueError:
                if self.native.count():
                    raise
                return None
        # NOTE: pandas<3 returns -1 (and warns) for all-NaN float and object input.
        return func() if self.native.count() else None  # pragma: no cover

    # Binary comparisons

    def filter(self, predicate: Any) -> Self:
        if not is_list_of(predicate, bool):
            _, other_native = align_and_extract_native(self, predicate)
        else:
            other_native = predicate
        return self._with_native(self.native.loc[other_native]).alias(self.name)

    def first(self) -> PythonLiteral:
        return self.native.iloc[0] if len(self.native) else None

    def last(self) -> PythonLiteral:
        return self.native.iloc[-1] if len(self.native) else None

    def _with_binary(self, op: Callable[..., pd.Series], other: Any) -> Self:
        ser, other_native = align_and_extract_native(self, other)
        preserve_broadcast = self._broadcast and getattr(other, "_broadcast", True)
        try:
            res = op(ser, other_native)
        except TypeError:  # pragma: no cover
            # Fixed in pandas 3.0.3
            if (
                op.__name__ == "add"
                and self.dtype == String
                and (
                    isinstance(other, str)
                    or (isinstance(other, self.__class__) and other.dtype == String)
                )
            ):
                pdx = self.__native_namespace__()
                res = binary_string_sum_fallback(ser, other_native, pdx)
            else:
                raise
        return self._with_native(res, preserve_broadcast=preserve_broadcast).alias(
            self.name
        )

    def _with_binary_right(self, op: Callable[..., pd.Series], other: Any) -> Self:
        return self._with_binary(lambda x, y: op(y, x), other).alias(self.name)

    def __eq__(self, other: object) -> Self:  # type: ignore[override]
        return self._with_binary(operator.eq, other)

    def __ne__(self, other: object) -> Self:  # type: ignore[override]
        return self._with_binary(operator.ne, other)

    def __ge__(self, other: Any) -> Self:
        return self._with_binary(operator.ge, other)

    def __gt__(self, other: Any) -> Self:
        return self._with_binary(operator.gt, other)

    def __le__(self, other: Any) -> Self:
        return self._with_binary(operator.le, other)

    def __lt__(self, other: Any) -> Self:
        return self._with_binary(operator.lt, other)

    def __and__(self, other: Any) -> Self:
        return self._with_binary(operator.and_, other)

    def __rand__(self, other: Any) -> Self:
        return self._with_binary_right(operator.and_, other)

    def __or__(self, other: Any) -> Self:
        return self._with_binary(operator.or_, other)

    def __ror__(self, other: Any) -> Self:
        return self._with_binary_right(operator.or_, other)

    def __xor__(self, other: Any) -> Self:
        return self._with_binary(operator.xor, other)

    def __rxor__(self, other: Any) -> Self:
        return self._with_binary_right(operator.xor, other)

    def __add__(self, other: Any) -> Self:
        return self._with_binary(operator.add, other)

    def __radd__(self, other: Any) -> Self:
        return self._with_binary_right(operator.add, other)

    def __sub__(self, other: Any) -> Self:
        return self._with_binary(operator.sub, other)

    def __rsub__(self, other: Any) -> Self:
        return self._with_binary_right(operator.sub, other)

    def __mul__(self, other: Any) -> Self:
        return self._with_binary(operator.mul, other)

    def __rmul__(self, other: Any) -> Self:
        return self._with_binary_right(operator.mul, other)

    def __truediv__(self, other: Any) -> Self:
        return self._with_binary(operator.truediv, other)

    def __rtruediv__(self, other: Any) -> Self:
        return self._with_binary_right(operator.truediv, other)

    def __floordiv__(self, other: Any) -> Self:
        return self._with_binary(floordiv_null_on_zero, other)

    def __rfloordiv__(self, other: Any) -> Self:
        return self._with_binary_right(floordiv_null_on_zero, other)

    def __pow__(self, other: Any) -> Self:
        return self._with_binary(operator.pow, other)

    def __rpow__(self, other: Any) -> Self:
        return self._with_binary_right(operator.pow, other)

    def __mod__(self, other: Any) -> Self:
        return self._with_binary(operator.mod, other)

    def __rmod__(self, other: Any) -> Self:
        return self._with_binary_right(operator.mod, other)

    # Unary

    def __invert__(self) -> Self:
        return self._with_native(~self.native)

    def __neg__(self) -> Self:
        return self._with_native(-self.native)

    # Reductions

    def any(self) -> bool:
        return self.native.any()

    def all(self) -> bool:
        return self.native.all()

    def min(self) -> Any:
        return self.native.min()

    def max(self) -> Any:
        return self.native.max()

    def sum(self) -> float:
        return self.native.sum()

    def count(self) -> int:
        return self.native.count()

    def mean(self) -> float:
        return self.native.mean()

    def median(self) -> float:
        if not self.dtype.is_numeric():
            msg = "`median` operation not supported for non-numeric input type."
            raise InvalidOperationError(msg)
        return self.native.median()

    def std(self, *, ddof: int) -> float:
        return self.native.std(ddof=ddof)

    def var(self, *, ddof: int) -> float:
        return self.native.var(ddof=ddof)

    def skew(self) -> float | None:
        ser_not_null = self.native.dropna()
        if len(ser_not_null) == 0:
            return None
        if len(ser_not_null) == 1:
            return float("nan")
        if len(ser_not_null) == 2:
            return 0.0
        m = ser_not_null - ser_not_null.mean()
        m_squared = m * m
        m2 = m_squared.mean()
        m3 = (m_squared * m).mean()
        return m3 / (m2**1.5) if m2 != 0 else float("nan")

    def kurtosis(self) -> float | None:
        ser_not_null = self.native.dropna()
        if len(ser_not_null) == 0:
            return None
        if len(ser_not_null) == 1:
            return float("nan")
        m = ser_not_null - ser_not_null.mean()
        m_squared = m * m
        m2 = m_squared.mean()
        m4 = (m_squared * m_squared).mean()
        return m4 / (m2**2) - 3.0 if m2 != 0 else float("nan")

    def len(self) -> int:
        return len(self.native)

    # Transformations

    def is_null(self) -> Self:
        return self._with_native(self.native.isna(), preserve_broadcast=True)

    def is_nan(self) -> Self:
        ser = self.native
        if not self.dtype.is_numeric():
            msg = f"`.is_nan` only supported for numeric dtype and not {self.dtype}, did you mean `.is_null`?"
            raise InvalidOperationError(msg)
        # TODO(Unassigned): If/when pandas exposes an API which distinguishes NaN vs null, use that.
        return self._with_native(ser != ser, preserve_broadcast=True)  # noqa: PLR0124

    def fill_null(
        self,
        value: Self | NonNestedLiteral,
        strategy: FillNullStrategy | None,
        limit: int | None,
    ) -> Self:
        ser = self.native
        kwargs = (
            {"downcast": False}
            if self._implementation is Implementation.PANDAS
            and self._backend_version < (3,)
            else {}
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", "The 'downcast' keyword .*is deprecated", category=FutureWarning
            )
            if value is not None:
                _, native_value = align_and_extract_native(self, value)
                res_ser = self._with_native(
                    ser.fillna(value=native_value, **kwargs), preserve_broadcast=True
                )
            else:
                res_ser = self._with_native(
                    ser.ffill(limit=limit, **kwargs)
                    if strategy == "forward"
                    else ser.bfill(limit=limit, **kwargs),
                    preserve_broadcast=True,
                )
        return res_ser

    def fill_nan(self, value: float | None) -> Self:
        impl = self._implementation
        if impl.is_cudf() and (value is None):
            # TODO(Unassigned): https://github.com/narwhals-dev/narwhals/issues/3231
            msg = "`fill_nan(value=None)` is not support for CuDF backend"
            raise NotImplementedError(msg)
        if not self.dtype.is_numeric():  # pragma: no cover
            msg = f"`.fill_nan` only supported for numeric dtype and not {self.dtype}, did you mean `.fill_null`?"
            raise InvalidOperationError(msg)
        s = self.native
        fill = s.array.dtype.na_value if value is None else value
        # If/when pandas exposes an API which distinguishes NaN vs null, use that.
        mask = s != s  # noqa: PLR0124
        backend_version = impl._backend_version()
        if impl.is_pandas() and backend_version < (3, 0):  # pragma: no cover
            # Carefully use `inplace`, as `mask` isn't provided by the user.
            mask.fillna(False, inplace=True)  # noqa: PD002
        else:
            mask = mask.fillna(False)

        return self._with_native(s.mask(mask, fill), preserve_broadcast=True)

    def drop_nulls(self) -> Self:
        return self._with_native(self.native.dropna())

    def n_unique(self) -> int:
        return self.native.nunique(dropna=False)

    def sample(self, n: int, *, with_replacement: bool, seed: int | None) -> Self:
        return self._with_native(
            self.native.sample(n=n, replace=with_replacement, random_state=seed)
        )

    def abs(self) -> Self:
        return self._with_native(self.native.abs())

    def cum_sum(self, *, reverse: bool) -> Self:
        native = self.native
        dtype = native.dtype
        # pyarrow-backed accumulation keeps the input width and raises on overflow.
        if (
            is_dtype_pyarrow(dtype)
            and dtype.kind in "iu"
            and dtype.pyarrow_dtype.bit_width < 64
        ):
            native = native.astype("int64[pyarrow]")
        result = (
            native.cumsum(skipna=True)
            if not reverse
            else native[::-1].cumsum(skipna=True)[::-1]
        )
        return self._with_native(result)

    def unique(self, *, maintain_order: bool = True) -> Self:
        """Pandas always maintains order, as per its docstring.

        > Uniques are returned in order of appearance.
        """
        return self._with_native(type(self.native)(self.native.unique(), name=self.name))

    def diff(self) -> Self:
        return self._with_native(self.native.diff())

    def shift(self, n: int) -> Self:
        return self._with_native(self.native.shift(n))

    def replace_strict(
        self,
        default: PandasLikeSeries | NoDefault,
        old: Sequence[Any],
        new: Sequence[Any],
        *,
        return_dtype: IntoDType | None,
    ) -> PandasLikeSeries:
        namespace = self.__native_namespace__()
        array_funcs = self._array_funcs
        native = self.native
        dtype_backend = get_dtype_backend(native.dtype, self._implementation)
        dtypes = self._version.dtypes
        if (
            return_dtype is not None
            and dtype_backend == "pyarrow"
            # Categoricals are pandas' own, not pyarrow-backed.
            and not isinstance_or_issubclass(
                return_dtype, (dtypes.Categorical, dtypes.Enum)
            )
        ):
            return self._replace_strict_via_arrow(default, old, new, return_dtype)

        # Use pandas Index.get_indexer to find positions of values in old
        idxs = namespace.Index(old).get_indexer(native)
        was_matched = idxs >= 0

        default_native: pd.Series[Any] | object = None
        if default is NO_DEFAULT:
            # Check that all non-null input values were matched
            unmatched_mask = native.notna() & (~was_matched)
            if unmatched_mask.any():
                unmatched_values = (
                    self._with_native(native[unmatched_mask])
                    .unique(maintain_order=False)
                    .to_list()
                )
                msg = (
                    "replace_strict did not replace all non-null values.\n\n"
                    f"The following did not get replaced: {unmatched_values}"
                )
                raise InvalidOperationError(msg)
        else:
            default_native = align_and_extract_native(self, default)[1]

        if return_dtype is not None:
            return self._replace_strict_with_return_dtype(
                new, idxs, was_matched, default_native, return_dtype
            )

        new_series = namespace.Series(new, name=self.name)
        if dtype_backend is not None:
            new_series = new_series.convert_dtypes(dtype_backend=dtype_backend)

        # Take values from new_series, using index or 0 (will be masked for unmatched)
        native_result = new_series.iloc[array_funcs.where(was_matched, idxs, 0)]
        native_result.index = native.index
        return self._with_native(native_result.where(was_matched, default_native))

    def _replace_strict_via_arrow(
        self,
        default: PandasLikeSeries | NoDefault,
        old: Sequence[Any],
        new: Sequence[Any],
        return_dtype: IntoDType,
    ) -> PandasLikeSeries:
        """Delegate to `ArrowSeries`, as pyarrow can't build mixed values like `[10, "x"]`."""
        from narwhals._arrow.series import ArrowSeries

        native = self.native
        arrow_default: ArrowSeries | object = default
        if default is not NO_DEFAULT:
            default_native = align_and_extract_native(self, default)[1]
            if self._is_native(default_native):
                arrow_default = ArrowSeries.from_arrow(
                    self._with_native(default_native).to_arrow(), context=self
                )
            else:
                # `pd.NA` can't be a pyarrow scalar.
                is_null = self.__native_namespace__().isna(default_native)
                arrow_default = None if is_null else default_native
        # `__arrow_array__`, as pandas<2.1 has no `_pa_array`.
        result = ArrowSeries.from_native(
            native.array.__arrow_array__(), context=self
        ).replace_strict(arrow_default, old, new, return_dtype=return_dtype)
        native_dtype = narwhals_to_native_dtype(
            return_dtype, "pyarrow", self._implementation, self._version
        )
        return self._with_native(
            type(native)(
                result.native, dtype=native_dtype, index=native.index, name=self.name
            )
        )

    def _replace_strict_with_return_dtype(
        self,
        new: Sequence[Any],
        idxs: _1DArrayInt,
        was_matched: _1DArrayBool,
        default_native: pd.Series[Any] | object,
        return_dtype: IntoDType,
    ) -> PandasLikeSeries:
        """Build only the values in use with `return_dtype`, then take them into place.

        The constructor casts strictly, so values that don't fit raise, while castable
        strings are parsed.
        """
        ns = self.__native_namespace__()
        array_funcs = self._array_funcs
        impl = self._implementation
        dtype_backend = get_dtype_backend(self.native.dtype, impl)
        native_dtype = narwhals_to_native_dtype(
            return_dtype, dtype_backend, impl, self._version
        )
        # NumPy ints and bools can't hold nulls, and on pandas<2 NumPy ints only warn
        # on overflow: build with the nullable dtype, cast back when there's no null.
        is_numpy_int_or_bool = (
            dtype_backend is None
            and not impl.is_cudf()
            and (return_dtype.is_integer() or return_dtype.is_boolean())
        )
        # Nullable bools reject numbers other than 0 and 1, and bools mixed with numbers
        # (on pandas<3.2): build Boolean targets as numbers, then compare them to 0.
        is_boolean = return_dtype.is_boolean() and not impl.is_cudf()
        build_dtype = narwhals_to_native_dtype(
            self._version.dtypes.Float64 if is_boolean else return_dtype,
            "numpy_nullable" if is_boolean or is_numpy_int_or_bool else dtype_backend,
            impl,
            self._version,
        )

        defaults_in_use: pd.Series[Any] | None = (
            default_native[~was_matched] if self._is_native(default_native) else None
        )
        slots = array_funcs.where(was_matched, idxs, len(new))
        is_slot_in_use = array_funcs.zeros(len(new) + 1, dtype=bool)
        is_slot_in_use[slots] = True
        is_slot_in_use[-1] &= defaults_in_use is None
        slot_values = [*new, default_native if defaults_in_use is None else None]
        values_in_use = [
            slot_values[i] for i in array_funcs.flatnonzero(is_slot_in_use).tolist()
        ]
        positions = (array_funcs.cumsum(is_slot_in_use) - 1)[slots]

        if isinstance(return_dtype, self._version.dtypes.Enum):
            self._raise_if_not_in_categories(values_in_use, defaults_in_use, return_dtype)
        elif return_dtype.is_boolean():
            self._raise_if_any_string(values_in_use, defaults_in_use)

        result = ns.Series(
            self._as_floats(values_in_use) if is_boolean else values_in_use,
            dtype=build_dtype,
            name=self.name,
        )
        if defaults_in_use is not None:
            positions = array_funcs.where(
                was_matched, positions, len(result) + array_funcs.cumsum(~was_matched) - 1
            )
            result = ns.concat(
                [
                    result,
                    ns.Series(
                        self._as_floats(defaults_in_use),
                        dtype=build_dtype,
                        name=self.name,
                    )
                    if is_boolean
                    else self._build_defaults(defaults_in_use, build_dtype),
                ],
                ignore_index=True,
            )
            if isinstance_or_issubclass(return_dtype, self._version.dtypes.Categorical):
                # Categoricals with different categories concatenate as objects.
                result = result.astype(native_dtype)
        if is_boolean:
            result = result != 0
        if is_numpy_int_or_bool and not result.isna().any():
            result = result.astype(native_dtype)
        result = result.iloc[positions]
        result.index = self.native.index
        return self._with_native(result)

    def _build_defaults(
        self, defaults_in_use: pd.Series[Any], build_dtype: Any
    ) -> pd.Series[Any]:
        ns = self.__native_namespace__()
        is_null = defaults_in_use.isna()
        if defaults_in_use.dtype.kind not in "iu" or not is_null.any():
            return ns.Series(
                defaults_in_use.to_numpy(), dtype=build_dtype, name=self.name
            )
        # `to_numpy` turns nullable ints with nulls into floats (inexact past 2**53) or
        # objects (which NumPy<2 wraps on overflow): build from ints, then mask nulls.
        ints = defaults_in_use.to_numpy(
            dtype=f"{defaults_in_use.dtype.kind}8", na_value=0
        )
        return ns.Series(ints, dtype=build_dtype, name=self.name).mask(is_null.to_numpy())

    def _as_floats(self, values: list[Any] | pd.Series[Any]) -> list[float] | _1DArray:
        nan = float("nan")
        if not self._is_native(values):
            na = self.__native_namespace__().NA
            return [
                nan if value is None or value is na else float(value) for value in values
            ]
        if values.dtype != object:
            return values.to_numpy(dtype="float64", na_value=nan)
        # Old pandas can't turn `pd.NA` objects into floats, so nulls go through NaN.
        return values.to_numpy(dtype=object, na_value=nan).astype("float64")

    def _raise_if_not_in_categories(
        self,
        values_in_use: list[Any],
        defaults_in_use: pd.Series[Any] | None,
        return_dtype: Enum,
    ) -> None:
        # The constructor turns values outside the categories into nulls.
        ns = self.__native_namespace__()
        values = self._with_native(ns.Series(values_in_use, dtype=object))
        values = values.drop_nulls().to_list()
        if defaults_in_use is not None:
            defaults = self._with_native(defaults_in_use).drop_nulls().unique()
            values.extend(defaults.to_list())
        categories = set(return_dtype.categories)
        unknown = [v for v in dict.fromkeys(values) if v not in categories]
        if unknown:
            msg = (
                "replace_strict has values in use that are not in the categories of "
                f"{return_dtype}: {unknown}"
            )
            raise InvalidOperationError(msg)

    def _raise_if_any_string(
        self, values_in_use: list[Any], defaults_in_use: pd.Series[Any] | None
    ) -> None:
        # pandas casts any truthy value to `True` (the string "False" included).
        has_string = any(isinstance(value, str) for value in values_in_use) or (
            defaults_in_use is not None
            and isinstance(
                self._with_native(defaults_in_use).dtype, self._version.dtypes.String
            )
            and defaults_in_use.notna().any()
        )
        if has_string:
            msg = "replace_strict can't cast strings in use to Boolean."
            raise InvalidOperationError(msg)

    def sort(self, *, descending: bool, nulls_last: bool) -> PandasLikeSeries:
        na_position = "last" if nulls_last else "first"
        return self._with_native(
            self.native.sort_values(ascending=not descending, na_position=na_position)
        ).alias(self.name)

    def alias(self, name: str | Hashable) -> Self:
        if name != self.name:
            return self._with_native(
                rename(self.native, name, implementation=self._implementation),
                preserve_broadcast=True,
            )
        return self

    def __array__(self, dtype: Any, *, copy: bool | None) -> _1DArray:
        # pandas used to always return object dtype for nullable dtypes.
        # So, we intercept __array__ and pass to `to_numpy` ourselves to make
        # sure an appropriate numpy dtype is returned.
        return self.to_numpy(dtype=dtype, copy=copy)

    def to_numpy(self, dtype: Any = None, *, copy: bool | None = None) -> _1DArray:
        # the default is meant to be None, but pandas doesn't allow it?
        # https://numpy.org/doc/stable/reference/generated/numpy.ndarray.__array__.html
        dtypes = self._version.dtypes
        self_dtype = self.dtype
        if isinstance(self_dtype, dtypes.Datetime) and self_dtype.time_zone is not None:
            s = self.dt.convert_time_zone("UTC").dt.replace_time_zone(None).native
        else:
            s = self.native

        kwargs: dict[Any, Any] = {"copy": copy or self._implementation.is_cudf()}
        dtype_str = str(s.dtype)
        if (
            dtype_str in PANDAS_TO_NUMPY_DTYPE_MISSING
            or dtype_str in PANDAS_TO_NUMPY_DTYPE_NO_MISSING
        ):
            has_missing = s.isna().any()
            if has_missing and dtype_str in PANDAS_TO_NUMPY_DTYPE_MISSING:
                kwargs.update({"na_value": float("nan")})
                dtype = dtype or PANDAS_TO_NUMPY_DTYPE_MISSING[dtype_str]
            if not has_missing and dtype_str in PANDAS_TO_NUMPY_DTYPE_NO_MISSING:
                dtype = dtype or PANDAS_TO_NUMPY_DTYPE_NO_MISSING[dtype_str]
        return s.to_numpy(dtype=dtype, **kwargs)

    def to_pandas(self) -> pd.Series[Any]:
        if self._implementation is Implementation.PANDAS:
            return self.native
        if self._implementation is Implementation.CUDF:  # pragma: no cover
            return self.native.to_pandas()
        if self._implementation is Implementation.MODIN:
            return self.native._to_pandas()
        msg = f"Unknown implementation: {self._implementation}"  # pragma: no cover
        raise AssertionError(msg)

    def to_polars(self) -> pl.Series:
        import polars as pl  # ignore-banned-import

        return pl.from_pandas(self.to_pandas())

    # --- descriptive ---
    def is_unique(self) -> Self:
        return self._with_native(~self.native.duplicated(keep=False)).alias(self.name)

    def null_count(self) -> int:
        return self.native.isna().sum()

    def is_first_distinct(self) -> Self:
        return self._with_native(~self.native.duplicated(keep="first")).alias(self.name)

    def is_last_distinct(self) -> Self:
        return self._with_native(~self.native.duplicated(keep="last")).alias(self.name)

    def is_sorted(self, *, descending: bool) -> bool:
        if not isinstance(descending, bool):
            msg = f"argument 'descending' should be boolean, found {type(descending)}"
            raise TypeError(msg)

        if descending:
            return self.native.is_monotonic_decreasing
        return self.native.is_monotonic_increasing

    def value_counts(
        self, *, sort: bool, parallel: bool, name: str | None, normalize: bool
    ) -> PandasLikeDataFrame:
        """Parallel is unused, exists for compatibility."""
        from narwhals._pandas_like.dataframe import PandasLikeDataFrame

        index_name_ = "index" if self._name is None else self._name
        value_name_ = name or ("proportion" if normalize else "count")
        val_count = self.native.value_counts(
            dropna=False, sort=False, normalize=normalize
        ).reset_index()

        val_count.columns = [index_name_, value_name_]

        if sort:
            val_count = val_count.sort_values(value_name_, ascending=False)

        return PandasLikeDataFrame.from_native(val_count, context=self)

    def quantile(
        self, quantile: float, interpolation: RollingInterpolationMethod
    ) -> float:
        return self.native.quantile(q=quantile, interpolation=interpolation)

    def zip_with(self, mask: Any, other: Any) -> Self:
        ser = self.native
        _, mask = align_and_extract_native(self, mask)
        _, other = align_and_extract_native(self, other)
        res = ser.where(mask, other)
        return self._with_native(res)

    def head(self, n: int) -> Self:
        return self._with_native(self.native.head(n))

    def tail(self, n: int) -> Self:
        return self._with_native(self.native.tail(n))

    def round(self, decimals: int) -> Self:
        return self._with_native(self.native.round(decimals=decimals))

    def floor(self) -> Self:
        native = self.native
        if self.is_native_dtype_pyarrow(native.dtype):
            import pyarrow.compute as pc

            result_native = self._apply_pyarrow_compute_func(native, pc.floor)
        else:
            array_func = self._array_funcs.floor
            result_native = self._apply_array_func(native, array_func)
        return self._with_native(result_native)

    def ceil(self) -> Self:
        native = self.native
        if self.is_native_dtype_pyarrow(native.dtype):
            import pyarrow.compute as pc

            result_native = self._apply_pyarrow_compute_func(native, pc.ceil)
        else:
            array_func = self._array_funcs.ceil
            result_native = self._apply_array_func(native, array_func)
        return self._with_native(result_native)

    def to_dummies(self, *, separator: str, drop_first: bool) -> PandasLikeDataFrame:
        from narwhals._pandas_like.dataframe import PandasLikeDataFrame

        plx = self.__native_namespace__()
        series = self.native
        name = str(self._name) if self._name else ""

        null_col_pl = f"{name}{separator}null"

        has_nulls = series.isna().any()
        result = plx.get_dummies(
            series,
            prefix=name,
            prefix_sep=separator,
            drop_first=drop_first,
            # Adds a null column at the end, depending on whether or not there are any.
            dummy_na=has_nulls,
            dtype="int8",
        )
        if has_nulls:
            *cols, null_col_pd = list(result.columns)
            output_order = [null_col_pd, *cols]
            result = rename(
                select_columns_by_name(result, output_order),
                columns={null_col_pd: null_col_pl},
                implementation=self._implementation,
            )
        return PandasLikeDataFrame.from_native(result, context=self)

    def gather_every(self, n: int, offset: int) -> Self:
        return self._with_native(self.native.iloc[offset::n])

    def clip(self, lower_bound: Self, upper_bound: Self) -> Self:
        _, lower = align_and_extract_native(self, lower_bound)
        _, upper = align_and_extract_native(self, upper_bound)
        impl = self._implementation
        kwargs: dict[str, Any] = {"axis": 0} if impl.is_modin() else {}
        result = self.native

        if not impl.is_pandas():  # pragma: no cover
            # Workaround for both cudf and modin when clipping with a series
            #   * cudf: https://github.com/rapidsai/cudf/issues/17682
            #   * modin: https://github.com/modin-project/modin/issues/7415
            if self._is_native(lower):
                result = result.where(result >= lower, lower)
                lower = None
            if self._is_native(upper):
                result = result.where(result <= upper, upper)
                upper = None

        return self._with_native(result.clip(lower, upper, **kwargs))

    def clip_lower(self, lower_bound: Self) -> Self:
        _, lower = align_and_extract_native(self, lower_bound)
        impl = self._implementation
        kwargs: dict[str, Any] = {"axis": 0} if impl.is_modin() else {}
        result = self.native

        if not impl.is_pandas() and self._is_native(lower):  # pragma: no cover
            # Workaround for both cudf and modin when clipping with a series
            #   * cudf: https://github.com/rapidsai/cudf/issues/17682
            #   * modin: https://github.com/modin-project/modin/issues/7415
            result = result.where(result >= lower, lower)
            lower = None

        return self._with_native(result.clip(lower, **kwargs))

    def clip_upper(self, upper_bound: Self) -> Self:
        _, upper = align_and_extract_native(self, upper_bound)
        impl = self._implementation
        kwargs: dict[str, Any] = {"axis": 0} if impl.is_modin() else {}
        result = self.native

        if not impl.is_pandas() and self._is_native(upper):  # pragma: no cover
            # Workaround for both cudf and modin when clipping with a series
            #   * cudf: https://github.com/rapidsai/cudf/issues/17682
            #   * modin: https://github.com/modin-project/modin/issues/7415
            result = result.where(result <= upper, upper)
            upper = None

        return self._with_native(result.clip(upper=upper, **kwargs))

    def to_arrow(self) -> pa.Array[Any]:
        if self._implementation is Implementation.CUDF:
            return self.native.to_arrow()

        import pyarrow as pa  # ignore-banned-import()

        return pa.Array.from_pandas(self.native)

    def mode(self, *, keep: ModeKeepStrategy) -> Self:
        native = self.native
        if (
            self._implementation.is_pandas()
            and self._backend_version >= (3,)
            and native.dtype != "boolean"
        ):
            result = native.mode(dropna=False)
        else:
            # `mode(dropna=False)` is broken for nullable dtypes before pandas 3
            # (pandas-dev/pandas#58926) and for nullable booleans before 3.2
            # (pandas-dev/pandas#70487), so nulls are counted separately.
            result = native.mode()
            if null_count := native.isna().sum():
                mode_count = (native == result.iloc[0]).sum() if len(result) else 0
                if null_count >= mode_count:
                    modes = result if null_count == mode_count else result.iloc[:0]
                    # One label past the end appends a null of the same dtype.
                    result = modes.reindex(range(len(modes) + 1))
        result.name = self.name
        return self._with_native(result.head(1) if keep == "any" else result)

    def cum_count(self, *, reverse: bool) -> Self:
        not_na_series = ~self.native.isna()
        result = (
            not_na_series.cumsum()
            if not reverse
            else not_na_series.sum() - not_na_series.cumsum() + not_na_series
        )
        return self._with_native(result)

    def cum_min(self, *, reverse: bool) -> Self:
        result = (
            self.native.cummin(skipna=True)
            if not reverse
            else self.native[::-1].cummin(skipna=True)[::-1]
        )
        return self._with_native(result)

    def cum_max(self, *, reverse: bool) -> Self:
        result = (
            self.native.cummax(skipna=True)
            if not reverse
            else self.native[::-1].cummax(skipna=True)[::-1]
        )
        return self._with_native(result)

    def cum_prod(self, *, reverse: bool) -> Self:
        result = (
            self.native.cumprod(skipna=True)
            if not reverse
            else self.native[::-1].cumprod(skipna=True)[::-1]
        )
        return self._with_native(result)

    def rolling_sum(self, window_size: int, *, min_samples: int, center: bool) -> Self:
        result = self.native.rolling(
            window=window_size, min_periods=min_samples, center=center
        ).sum()
        return self._with_native(result)

    def rolling_mean(self, window_size: int, *, min_samples: int, center: bool) -> Self:
        result = self.native.rolling(
            window=window_size, min_periods=min_samples, center=center
        ).mean()
        return self._with_native(result)

    def rolling_var(
        self, window_size: int, *, min_samples: int, center: bool, ddof: int
    ) -> Self:
        result = self.native.rolling(
            window=window_size, min_periods=min_samples, center=center
        ).var(ddof=ddof)
        return self._with_native(result)

    def rolling_std(
        self, window_size: int, *, min_samples: int, center: bool, ddof: int
    ) -> Self:
        result = self.native.rolling(
            window=window_size, min_periods=min_samples, center=center
        ).std(ddof=ddof)
        return self._with_native(result)

    def __iter__(self) -> Iterator[Any]:
        if self._implementation.is_cudf():
            msg = (
                "Iterating over a cuDF Series, DataFrame or Index is not supported. "
                "For more information see: https://docs.rapids.ai/api/cudf/stable/user_guide/pandas-comparison/#iteration"
            )
            raise NotImplementedError(msg)

        yield from self.native.__iter__()

    def __contains__(self, other: Any) -> bool:
        return self.native.isna().any() if other is None else (self.native == other).any()

    def is_finite(self) -> Self:
        native = self.native
        if self.is_native_dtype_pyarrow(native.dtype):
            import pyarrow.compute as pc

            result_native = self._apply_pyarrow_compute_func(
                native,
                pc.is_finite,  # type: ignore[arg-type]
            )
        else:
            array_func = self._array_funcs.isfinite
            result_native = self._apply_array_func(native, array_func)
        return self._with_native(result_native)

    def rank(self, method: RankMethod, *, descending: bool) -> Self:
        pd_method = "first" if method == "ordinal" else method
        name = self.name
        if (
            self._implementation is Implementation.PANDAS
            and self._backend_version < (3,)
            and get_dtype_backend(self.native.dtype, self._implementation)
            == "numpy_nullable"
            and self.dtype.is_integer()
            and (null_mask := self.is_null()).any()
        ):
            # crazy workaround for the case of `na_option="keep"` and nullable
            # integer dtypes. This should be supported in pandas > 3.0
            # https://github.com/pandas-dev/pandas/issues/56976
            mask_name = f"{name}_is_null"
            plx = self.__narwhals_namespace__()
            df = (
                self.to_frame()
                .with_columns(plx._expr._from_series(null_mask).alias(mask_name))
                .native
            )
            return self._with_native(
                df.groupby(mask_name)
                .rank(
                    method=pd_method,
                    na_option="keep",
                    ascending=not descending,
                    pct=False,
                )
                .iloc[:, 0]
            ).alias(self.name)
        return self._with_native(
            self.native.rank(
                method=pd_method, na_option="keep", ascending=not descending, pct=False
            )
        )

    def bin_intervals(
        self,
        intervals: Sequence[float],
        *,
        labels: Sequence[str] | Literal[False],
        right_closed: bool,
    ) -> Self:
        ns = self.__native_namespace__()
        native = self.native
        impl, version = self._implementation, self._version
        search = bin_search_edges(
            self.dtype, version, intervals, right_closed=right_closed
        )
        native_dtype = narwhals_to_native_dtype(search.dtype, None, impl, version)
        null_mask = native.isna()
        values = native.where(~null_mask, 0).astype(native_dtype)
        edges = ns.Series(search.edges, dtype=native_dtype)
        indices = edges.searchsorted(values, side="left" if right_closed else "right")
        if search.offset:
            indices += search.offset
        dtypes = version.dtypes
        out_dtype = dtypes.UInt32() if labels is False else dtypes.Enum(labels)
        result_dtype = narwhals_to_native_dtype(
            out_dtype, get_dtype_backend(native.dtype, impl), impl, version
        )
        if labels is not False:
            indices = ns.CategoricalIndex(labels, dtype=result_dtype).take(indices)
        result = ns.Series(
            indices, dtype=result_dtype, index=native.index, name=self.name
        )
        return self._with_native(result.where(~null_mask), preserve_broadcast=True)

    def hist_from_bins(
        self, bins: list[float], *, include_breakpoint: bool
    ) -> PandasLikeDataFrame:
        return (
            _PandasHist.from_series(self, include_breakpoint=include_breakpoint)
            .with_bins(bins)
            .to_frame()
        )

    def hist_from_bin_count(
        self, bin_count: int, *, include_breakpoint: bool
    ) -> PandasLikeDataFrame:
        return (
            _PandasHist.from_series(self, include_breakpoint=include_breakpoint)
            .with_bin_count(bin_count)
            .to_frame()
        )

    def log(self, base: float) -> Self:
        native = self.native
        if self.is_native_dtype_pyarrow(native.dtype):
            import pyarrow.compute as pc

            def pc_log(ca: ChunkedArrayAny) -> ChunkedArrayAny:
                return pc.logb(ca, base)  # type: ignore[return-value]

            result_native = self._apply_pyarrow_compute_func(native, pc_log)
        else:
            log_func = self._array_funcs.log

            def array_log(arr: NativeSeriesT) -> NativeSeriesT:
                return log_func(arr) / log_func(base)  # pyright: ignore[reportArgumentType, reportCallIssue]

            result_native = self._apply_array_func(native, array_log)
        return self._with_native(result_native)

    def exp(self) -> Self:
        native = self.native
        if self.is_native_dtype_pyarrow(native.dtype):
            import pyarrow.compute as pc

            result_native = self._apply_pyarrow_compute_func(native, pc.exp)
        else:
            array_func = self._array_funcs.exp
            result_native = self._apply_array_func(native, array_func)

        return self._with_native(result_native)

    def sqrt(self) -> Self:
        native = self.native
        if self.is_native_dtype_pyarrow(native.dtype):
            import pyarrow as pa  # ignore-banned-import()
            import pyarrow.compute as pc

            def pc_sqrt(ca: ChunkedArrayAny) -> ChunkedArrayAny:
                result = pc.sqrt(pc.cast(ca, pa.float64()))
                null = pa.scalar(None, pa.float64())
                return pc.if_else(pc.is_nan(result), null, result)

            result_native = self._apply_pyarrow_compute_func(native, pc_sqrt)
        else:
            array_func = self._array_funcs.sqrt
            result_native = self._apply_array_func(native, array_func)
        return self._with_native(result_native)

    def sin(self) -> Self:
        native = self.native
        if self.is_native_dtype_pyarrow(native.dtype):
            import pyarrow.compute as pc

            result_native = self._apply_pyarrow_compute_func(
                native,
                pc.sin,  # type: ignore[arg-type]
            )
        else:
            array_func = self._array_funcs.sin
            result_native = self._apply_array_func(native, array_func)

        return self._with_native(result_native)

    def cos(self) -> Self:
        native = self.native
        if self.is_native_dtype_pyarrow(native.dtype):
            import pyarrow.compute as pc

            result_native = self._apply_pyarrow_compute_func(
                native,
                pc.cos,  # type: ignore[arg-type]
            )
        else:
            array_func = self._array_funcs.cos
            result_native = self._apply_array_func(native, array_func)

        return self._with_native(result_native)

    def is_native_dtype_pyarrow(self, native_dtype: Any) -> bool:
        impl = self._implementation
        return get_dtype_backend(native_dtype, implementation=impl) == "pyarrow"

    def _apply_pyarrow_compute_func(
        self, native: NativeSeriesT, pc_func: Callable[[ChunkedArrayAny], ChunkedArrayAny]
    ) -> NativeSeriesT:
        from narwhals._arrow.utils import native_to_narwhals_dtype

        native_cls = type(native)
        result_arr = pc_func(native.array._pa_array)  # type: ignore[attr-defined]
        nw_dtype = native_to_narwhals_dtype(result_arr.type, self._version)
        out_dtype = narwhals_to_native_dtype(
            nw_dtype, "pyarrow", self._implementation, self._version
        )
        return native_cls(
            result_arr, dtype=out_dtype, index=native.index, name=native.name
        )

    def _apply_array_func(
        self, native: NativeSeriesT, array_func: Callable[[NativeSeriesT], NativeSeriesT]
    ) -> NativeSeriesT:
        native_cls = type(native)
        result_arr = array_func(native)
        return (
            native_cls(result_arr, index=native.index, name=native.name)
            if self._implementation.is_cudf()
            else result_arr
        )

    def any_value(self, *, ignore_nulls: bool) -> PythonLiteral:
        return self.drop_nulls().first() if ignore_nulls else self.first()

    @property
    def str(self) -> PandasLikeSeriesStringNamespace:
        return PandasLikeSeriesStringNamespace(self)

    @property
    def dt(self) -> PandasLikeSeriesDateTimeNamespace:
        return PandasLikeSeriesDateTimeNamespace(self)

    @property
    def cat(self) -> PandasLikeSeriesCatNamespace:
        return PandasLikeSeriesCatNamespace(self)

    @property
    def list(self) -> PandasLikeSeriesListNamespace:
        if not hasattr(self.native, "list"):
            msg = "Series must be of PyArrow List type to support list namespace."
            raise TypeError(msg)
        return PandasLikeSeriesListNamespace(self)

    @property
    def map(self) -> PandasLikeSeriesMapNamespace:
        if not isinstance(self.dtype, self._version.dtypes.Map):
            msg = "Series must be of PyArrow Map type to support map namespace."
            raise TypeError(msg)
        return PandasLikeSeriesMapNamespace(self)

    @property
    def struct(self) -> PandasLikeSeriesStructNamespace:
        if not hasattr(self.native, "struct"):
            msg = "Series must be of PyArrow Struct type to support struct namespace."
            raise TypeError(msg)
        return PandasLikeSeriesStructNamespace(self)


class _PandasHist(EagerSeriesHist["pd.Series[Any]", "list[float]"]):
    _series: PandasLikeSeries

    def to_frame(self) -> PandasLikeDataFrame:
        from_native = self._series.__narwhals_namespace__()._dataframe.from_native
        DataFrame = self._series.__native_namespace__().DataFrame
        return from_native(DataFrame(self._data), context=self._series)

    # NOTE: *Could* be handled at narwhals-level
    def is_empty_series(self) -> bool:
        return self._series.count() < 1

    # NOTE: *Could* be handled at narwhals-level, **iff** we add `nw.repeat`, `nw.linear_space`
    # See https://github.com/narwhals-dev/narwhals/pull/2839#discussion_r2215630696
    def series_empty(self, arg: int | list[float], /) -> PandasHistData:
        count = self._zeros(arg)
        if self._breakpoint:
            return {"breakpoint": self._calculate_breakpoint(arg), "count": count}
        return {"count": count}

    def _zeros(self, arg: int | list[float], /) -> _1DArray:
        zeros = self._series._array_funcs.zeros
        n = arg if isinstance(arg, int) else len(arg) - 1
        return zeros(n, dtype="int64")

    # NOTE: Based on `pl.Expr.cut`
    def _cut(
        self,
        breaks: list[float] | _1DArray,
        *,
        labels: Sequence[str] | None = None,
        closed: Literal["left", "right"] = "right",
    ) -> pd.Series[Any]:
        # NOTE: Polars 1.27.0 always includes the lowest bin
        cut = self._series.__native_namespace__().cut
        return cut(
            self.native,
            bins=breaks,
            right=closed == "right",
            labels=labels,
            include_lowest=True,
        )

    def _linear_space(
        self,
        start: float,
        end: float,
        num_samples: int,
        *,
        closed: Literal["both", "none"] = "both",
    ) -> _1DArray:
        return self._series._array_funcs.linspace(
            start=start, stop=end, num=num_samples, endpoint=closed == "both"
        )

    def _calculate_bins(self, bin_count: int) -> _1DArray:
        """Prepare bins for histogram calculation from bin_count."""
        lower, upper = self.native.min(), self.native.max()
        if lower == upper:
            lower -= 0.5
            upper += 0.5
        return self._linear_space(lower, upper, bin_count + 1)

    def _calculate_hist(self, bins: list[float] | _1DArray) -> PandasHistData:
        # pandas (2.2.*) .value_counts(bins=[...]) adjusts the lowest bin which should not
        #   happen since the bins were explicitly passed in.
        categories = self._cut(bins)
        # modin (0.32.0) .value_counts(...) silently drops bins with empty observations,
        #   .reindex is necessary to restore these bins.
        count = categories.value_counts(dropna=True, sort=False).reindex(
            categories.cat.categories, fill_value=0
        )
        impl = self._series._implementation
        if impl.is_pandas() and impl._backend_version() < (3, 0):  # pragma: no cover
            # NOTE: Keep `inplace=True` to avoid making a redundant copy.
            count.reset_index(drop=True, inplace=True)  # noqa: PD002
        else:
            count = count.reset_index(drop=True)
        if self._breakpoint:
            return {"breakpoint": bins[1:], "count": count}
        return {"count": count}
