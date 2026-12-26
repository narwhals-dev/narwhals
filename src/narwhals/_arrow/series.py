from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast, overload

import pyarrow as pa
import pyarrow.compute as pc

from narwhals._arrow.series_cat import ArrowSeriesCatNamespace
from narwhals._arrow.series_dt import ArrowSeriesDateTimeNamespace
from narwhals._arrow.series_list import ArrowSeriesListNamespace
from narwhals._arrow.series_map import ArrowSeriesMapNamespace
from narwhals._arrow.series_str import ArrowSeriesStringNamespace
from narwhals._arrow.series_struct import ArrowSeriesStructNamespace
from narwhals._arrow.utils import (
    BACKEND_VERSION,
    arange,
    bin_interval_indices,
    cast_for_truediv,
    chunked_array,
    extract_native,
    floordiv_compat,
    is_array_or_scalar,
    lit,
    narwhals_to_native_dtype,
    native_to_narwhals_dtype,
    nulls_like,
    pad_series,
    repeat,
    sortable,
    zeros,
)
from narwhals._compliant import EagerSeries, EagerSeriesHist
from narwhals._typing_compat import assert_never
from narwhals._utils import (
    NO_DEFAULT,
    Implementation,
    bin_search_edges,
    generate_temporary_column_name,
    is_list_of,
    not_implemented,
    qualified_type_name,
    supports_arrow_c_array,
    supports_arrow_c_stream,
)
from narwhals.dependencies import is_numpy_array_1d
from narwhals.exceptions import ComputeError, InvalidOperationError, ShapeError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence
    from types import ModuleType
    from typing import Self, TypeAlias

    import pandas as pd
    import polars as pl
    from typing_extensions import TypeIs

    from narwhals._arrow.dataframe import ArrowDataFrame
    from narwhals._arrow.namespace import ArrowNamespace
    from narwhals._arrow.typing import (  # type: ignore[attr-defined]
        ArrayAny,
        ArrayOrChunkedArray,
        ArrayOrScalar,
        ChunkedArrayAny,
        Incomplete,
        NullPlacement,
        Order,
        ScalarAny,
        TieBreaker,
        _AsPyType,
        _BasicDataType,
    )
    from narwhals._compliant.series import HistData
    from narwhals._translate import IntoArrowSeries
    from narwhals._typing import NoDefault
    from narwhals._utils import Version, _LimitedContext
    from narwhals.dtypes import DType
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
        _2DArray,
        _SliceIndex,
    )

    ArrowHistData: TypeAlias = (
        "HistData[ChunkedArrayAny, list[ScalarAny] | pa.Int64Array | list[float]]"
    )


# TODO @dangotbanned: move into `_arrow.utils`
# Lots of modules are importing inline
@overload
def maybe_extract_py_scalar(
    value: pa.Scalar[_BasicDataType[_AsPyType]],
    return_py_scalar: bool,  # noqa: FBT001
) -> _AsPyType: ...


@overload
def maybe_extract_py_scalar(
    value: pa.Scalar[pa.StructType],
    return_py_scalar: bool,  # noqa: FBT001
) -> list[dict[str, Any]]: ...


@overload
def maybe_extract_py_scalar(
    value: pa.Scalar[pa.ListType[_BasicDataType[_AsPyType]]],
    return_py_scalar: bool,  # noqa: FBT001
) -> list[_AsPyType]: ...


@overload
def maybe_extract_py_scalar(
    value: pa.Scalar[Any] | Any,
    return_py_scalar: bool,  # noqa: FBT001
) -> Any: ...


def maybe_extract_py_scalar(value: Any, return_py_scalar: bool) -> Any:  # noqa: FBT001
    if TYPE_CHECKING:
        return value.as_py()
    if return_py_scalar:
        return getattr(value, "as_py", lambda: value)()
    return value


class ArrowSeries(EagerSeries["ChunkedArrayAny"]):
    _implementation = Implementation.PYARROW

    def __init__(
        self, native_series: ChunkedArrayAny, *, name: str, version: Version
    ) -> None:
        self._name = name
        self._native_series: ChunkedArrayAny = native_series
        self._version = version
        self._broadcast = False

    @property
    def native(self) -> ChunkedArrayAny:
        return self._native_series

    def _with_version(self, version: Version) -> Self:
        return self.__class__(self.native, name=self._name, version=version)

    def _with_native(
        self, series: ArrayOrScalar, *, preserve_broadcast: bool = False
    ) -> Self:
        result = self.from_native(chunked_array(series), name=self.name, context=self)
        if preserve_broadcast:
            result._broadcast = self._broadcast
        return result

    def _with_binary(self, op: Callable[..., ArrayOrScalar], other: Any) -> Self:
        ser, other_native = extract_native(self, other)
        preserve_broadcast = self._broadcast and getattr(other, "_broadcast", True)
        return self._with_native(
            op(ser, other_native), preserve_broadcast=preserve_broadcast
        ).alias(self.name)

    def _with_binary_right(self, op: Callable[..., ArrayOrScalar], other: Any) -> Self:
        return self._with_binary(lambda x, y: op(y, x), other).alias(self.name)

    @classmethod
    def from_iterable(
        cls,
        data: Iterable[Any],
        *,
        context: _LimitedContext,
        name: str = "",
        dtype: IntoDType | None = None,
    ) -> Self:
        version = context._version
        if dtype is not None:
            dtype_pa: pa.DataType | None = narwhals_to_native_dtype(dtype, version)
            if is_array_or_scalar(data):
                data = data.cast(dtype_pa)
                dtype_pa = None
            native = data if cls._is_native(data) else chunked_array([data], dtype_pa)
        else:
            native = chunked_array([data])
        return cls.from_native(native, context=context, name=name)

    def _from_scalar(self, value: Any) -> Self:
        if isinstance(value, pa.Scalar):
            if isinstance(value, pa.ExtensionScalar) and self._backend_version < (24,):
                # `pa.array` accepts extension scalars only from pyarrow 24.
                return super()._from_scalar(value.as_py())
            # `as_py` drops the type, so nulls become `pa.null()` and narrow types widen.
            return self._with_native(pa.array([value]))
        return super()._from_scalar(value)

    @staticmethod
    def _is_native(obj: ChunkedArrayAny | Any) -> TypeIs[ChunkedArrayAny]:
        return isinstance(obj, pa.ChunkedArray)

    @classmethod
    def from_native(
        cls, data: ChunkedArrayAny, /, *, context: _LimitedContext, name: str = ""
    ) -> Self:
        return cls(data, version=context._version, name=name)

    @classmethod
    def from_numpy(cls, data: Into1DArray, /, *, context: _LimitedContext) -> Self:
        return cls.from_iterable(
            data if is_numpy_array_1d(data) else [data], context=context
        )

    @classmethod
    def from_arrow(cls, data: IntoArrowSeries, /, *, context: _LimitedContext) -> Self:
        # NOTE: The stubs don't accept PyCapsule objects in `pa.array` and `pa.chunked_array`
        array_from_capsule: Incomplete = pa.array
        chunked_array_from_capsule: Incomplete = pa.chunked_array
        if isinstance(data, (pa.Array, pa.ChunkedArray)):
            native = chunked_array(data)
        # Prefer the stream: it keeps chunks zero-copy, while `__arrow_c_array__`
        # may combine them (e.g. `nw.Series` exposes both).
        elif supports_arrow_c_stream(data) and BACKEND_VERSION >= (16,):
            native = chunked_array_from_capsule(data)
        elif supports_arrow_c_array(data) and BACKEND_VERSION >= (14,):
            native = chunked_array(array_from_capsule(data))
        elif supports_arrow_c_array(data) or supports_arrow_c_stream(data):
            msg = f"'pyarrow>=14.0.0' (`__arrow_c_array__`) or 'pyarrow>=16.0.0' (`__arrow_c_stream__`) is required for `Series.from_arrow` for object of type {qualified_type_name(data)!r}."
            raise ModuleNotFoundError(msg)
        else:  # pragma: no cover
            # Unreachable via the public API: `nw.Series.from_arrow` validates `data` first.
            msg = f"`Series.from_arrow` is not supported for object of type {qualified_type_name(data)!r}."
            raise TypeError(msg)
        return cls.from_native(native, context=context)

    @classmethod
    def _align_full_broadcast(cls, *series: Self) -> Sequence[Self]:
        lengths = [len(s) for s in series]
        target_length = max(
            length for length, s in zip(lengths, series, strict=False) if not s._broadcast
        )
        fast_path = all(_len == target_length for _len in lengths)
        if fast_path:
            return series
        reshaped = []
        for s in series:
            if s._broadcast:
                compliant = s._with_native(pa.repeat(s.native[0], target_length))
            elif (actual_len := len(s)) != target_length:
                msg = f"Expected object of length {target_length}, got {actual_len}."
                raise ShapeError(msg)
            else:
                compliant = s
            reshaped.append(compliant)
        return reshaped

    def __narwhals_namespace__(self) -> ArrowNamespace:
        from narwhals._arrow.namespace import ArrowNamespace

        return ArrowNamespace(version=self._version)

    def __eq__(self, other: object) -> Self:  # type: ignore[override]
        return self._with_binary(pc.equal, other)

    def __ne__(self, other: object) -> Self:  # type: ignore[override]
        return self._with_binary(pc.not_equal, other)

    def __ge__(self, other: Any) -> Self:
        return self._with_binary(pc.greater_equal, other)

    def __gt__(self, other: Any) -> Self:
        return self._with_binary(pc.greater, other)

    def __le__(self, other: Any) -> Self:
        return self._with_binary(pc.less_equal, other)

    def __lt__(self, other: Any) -> Self:
        return self._with_binary(pc.less, other)

    def __and__(self, other: Any) -> Self:
        return self._with_binary(pc.and_kleene, other)

    def __rand__(self, other: Any) -> Self:
        return self._with_binary_right(pc.and_kleene, other)

    def __or__(self, other: Any) -> Self:
        return self._with_binary_right(pc.or_kleene, other)

    def __ror__(self, other: Any) -> Self:
        return self._with_binary_right(pc.or_kleene, other)

    def __xor__(self, other: Any) -> Self:
        return self._with_binary(pc.xor, other)

    def __rxor__(self, other: Any) -> Self:
        return self._with_binary_right(pc.xor, other)

    def __add__(self, other: Any) -> Self:
        return self._with_binary(pc.add, other)

    def __radd__(self, other: Any) -> Self:
        return self._with_binary_right(pc.add, other)

    def __sub__(self, other: Any) -> Self:
        return self._with_binary(pc.subtract, other)

    def __rsub__(self, other: Any) -> Self:
        return self._with_binary_right(pc.subtract, other)

    def __mul__(self, other: Any) -> Self:
        return self._with_binary(pc.multiply, other)

    def __rmul__(self, other: Any) -> Self:
        return self._with_binary_right(pc.multiply, other)

    def __pow__(self, other: Any) -> Self:
        return self._with_binary(pc.power, other)

    def __rpow__(self, other: Any) -> Self:
        return self._with_binary_right(pc.power, other)

    def __floordiv__(self, other: Any) -> Self:
        return self._with_binary(floordiv_compat, other)

    def __rfloordiv__(self, other: Any) -> Self:
        return self._with_binary_right(floordiv_compat, other)

    def __truediv__(self, other: Any) -> Self:
        return self._with_binary(lambda x, y: pc.divide(*cast_for_truediv(x, y)), other)

    def __rtruediv__(self, other: Any) -> Self:
        return self._with_binary_right(
            lambda x, y: pc.divide(*cast_for_truediv(x, y)), other
        )

    def __mod__(self, other: Any) -> Self:
        preserve_broadcast = self._broadcast and getattr(other, "_broadcast", True)
        floor_div = (self // other).native
        ser, other = extract_native(self, other)
        res = pc.subtract(ser, pc.multiply(floor_div, other))
        return self._with_native(res, preserve_broadcast=preserve_broadcast)

    def __rmod__(self, other: Any) -> Self:
        preserve_broadcast = self._broadcast and getattr(other, "_broadcast", True)
        floor_div = (other // self).native
        ser, other = extract_native(self, other)
        res = pc.subtract(other, pc.multiply(floor_div, ser))
        return self._with_native(res, preserve_broadcast=preserve_broadcast)

    def __invert__(self) -> Self:
        return self._with_native(pc.invert(self.native), preserve_broadcast=True)

    def __neg__(self) -> Self:
        return self._with_native(pc.negate(self.native), preserve_broadcast=True)

    @property
    def _type(self) -> pa.DataType:
        return self.native.type

    def len(self, *, _return_py_scalar: bool = True) -> int:
        return maybe_extract_py_scalar(len(self.native), _return_py_scalar)

    def filter(self, predicate: ArrowSeries | list[bool | None]) -> Self:
        other_native: Any
        if not is_list_of(predicate, bool):
            _, other_native = extract_native(self, predicate)
        else:
            other_native = predicate
        return self._with_native(self.native.filter(other_native))

    def first(self, *, _return_py_scalar: bool = True) -> PythonLiteral:
        result = self.native[0] if len(self.native) else nulls_like(1, self)[0]
        return maybe_extract_py_scalar(result, _return_py_scalar)

    def last(self, *, _return_py_scalar: bool = True) -> PythonLiteral:
        ca = self.native
        result = ca[height - 1] if (height := len(ca)) else nulls_like(1, self)[0]
        return maybe_extract_py_scalar(result, _return_py_scalar)

    def mean(self, *, _return_py_scalar: bool = True) -> float:
        return maybe_extract_py_scalar(pc.mean(self.native), _return_py_scalar)

    def median(self, *, _return_py_scalar: bool = True) -> float:
        if not self.dtype.is_numeric():
            msg = "`median` operation not supported for non-numeric input type."
            raise InvalidOperationError(msg)

        return maybe_extract_py_scalar(
            pc.quantile(self.native, q=0.5, interpolation="linear")[0], _return_py_scalar
        )

    def min(self, *, _return_py_scalar: bool = True) -> Any:
        return maybe_extract_py_scalar(pc.min(self.native), _return_py_scalar)

    def max(self, *, _return_py_scalar: bool = True) -> Any:
        return maybe_extract_py_scalar(pc.max(self.native), _return_py_scalar)

    def arg_min(self, *, _return_py_scalar: bool = True) -> int | None:
        return self._arg_extremum(pc.min, _return_py_scalar=_return_py_scalar)

    def arg_max(self, *, _return_py_scalar: bool = True) -> int | None:
        return self._arg_extremum(pc.max, _return_py_scalar=_return_py_scalar)

    def _arg_extremum(
        self, func: Callable[[ChunkedArrayAny], ScalarAny], *, _return_py_scalar: bool
    ) -> int | None:
        value = func(self.native)
        result = pc.index(self.native, value) if value.is_valid else lit(None, pa.int64())
        return maybe_extract_py_scalar(result, _return_py_scalar)

    def sum(self, *, _return_py_scalar: bool = True) -> float:
        return maybe_extract_py_scalar(
            pc.sum(self.native, min_count=0), _return_py_scalar
        )

    def drop_nulls(self) -> Self:
        return self._with_native(self.native.drop_null())

    def shift(self, n: int) -> Self:
        if n == 0:
            return self._with_native(self.native)
        length = len(self.native)
        # Cap the number of null padding values at the length of the series:
        # shifting by at least the length must still return a series of the
        # same length (all null), and must not desync the array lengths that
        # rolling windows rely on.
        null_array = nulls_like(min(abs(n), length), self)
        if abs(n) >= length:
            # Every value is shifted out, so the result is all null; return it
            # directly and skip the slice and concat.
            return self._with_native(null_array)
        if n > 0:
            arrays = [null_array, *self.native[:-n].chunks]
        else:
            arrays = [*self.native[-n:].chunks, null_array]
        return self._with_native(pa.concat_arrays(arrays))

    def std(self, *, ddof: int, _return_py_scalar: bool = True) -> float:
        return maybe_extract_py_scalar(
            pc.stddev(self.native, ddof=ddof), _return_py_scalar
        )

    def var(self, *, ddof: int, _return_py_scalar: bool = True) -> float:
        return maybe_extract_py_scalar(
            pc.variance(self.native, ddof=ddof), _return_py_scalar
        )

    def skew(self, *, _return_py_scalar: bool = True) -> float | None:
        ser_not_null = self.native.drop_null()
        if len(ser_not_null) == 0:
            return maybe_extract_py_scalar(lit(None, pa.float64()), _return_py_scalar)
        if len(ser_not_null) == 1:
            return float("nan")
        if len(ser_not_null) == 2:
            return 0.0
        m = pc.subtract(ser_not_null, pc.mean(ser_not_null))
        m2 = pc.mean(pc.power(m, lit(2)))
        m3 = pc.mean(pc.power(m, lit(3)))
        biased_population_skewness = pc.divide(m3, pc.power(m2, lit(1.5)))
        return maybe_extract_py_scalar(biased_population_skewness, _return_py_scalar)

    def kurtosis(self, *, _return_py_scalar: bool = True) -> float | None:
        ser_not_null = self.native.drop_null()
        if len(ser_not_null) == 0:
            return maybe_extract_py_scalar(lit(None, pa.float64()), _return_py_scalar)
        if len(ser_not_null) == 1:
            return float("nan")
        m = pc.subtract(ser_not_null, pc.mean(ser_not_null))
        m2 = pc.mean(pc.power(m, lit(2)))
        m4 = pc.mean(pc.power(m, lit(4)))
        k = pc.subtract(pc.divide(m4, pc.power(m2, lit(2))), lit(3))
        return maybe_extract_py_scalar(k, _return_py_scalar)

    def count(self, *, _return_py_scalar: bool = True) -> int:
        return maybe_extract_py_scalar(pc.count(self.native), _return_py_scalar)

    def n_unique(self, *, _return_py_scalar: bool = True) -> int:
        return maybe_extract_py_scalar(
            pc.count(self.native.unique(), mode="all"), _return_py_scalar
        )

    def __native_namespace__(self) -> ModuleType:
        if self._implementation is Implementation.PYARROW:
            return self._implementation.to_native_namespace()

        msg = f"Expected pyarrow, got: {type(self._implementation)}"  # pragma: no cover
        raise AssertionError(msg)

    @property
    def name(self) -> str:
        return self._name

    def _gather(self, rows: SizedMultiIndexSelector[ChunkedArrayAny]) -> Self:
        if len(rows) == 0:
            return self._with_native(self.native.slice(0, 0))
        if self._backend_version < (18,) and isinstance(rows, tuple):
            rows = list(rows)
        return self._with_native(self.native.take(rows))

    def _gather_slice(self, rows: _SliceIndex | range) -> Self:
        start = rows.start or 0
        stop = rows.stop if rows.stop is not None else len(self.native)
        if start < 0:
            start = len(self.native) + start
        if stop < 0:
            stop = len(self.native) + stop
        if rows.step is not None and rows.step != 1:
            msg = "Slicing with step is not supported on PyArrow tables"
            raise NotImplementedError(msg)
        return self._with_native(self.native.slice(start, stop - start))

    def scatter(self, indices: Self, values: Self) -> Self:
        n_values, n_indices = len(values), len(indices)
        if n_values not in {1, n_indices}:
            msg = f"Expected object of length {n_indices}, got length: {n_values}"
            raise ShapeError(msg)
        values_native = (
            values.native.cast(self._type)
            if values.native.type != self._type
            else values.native
        )
        if indices.native.null_count:
            msg = "Index values should not be null"
            raise ComputeError(msg)
        n = len(self)
        indices_native = pc.if_else(
            pc.less(indices.native, lit(0)),
            pc.add(indices.native, lit(n)),
            indices.native,
        )
        min_max = pc.min_max(indices_native)
        if min_max["min"].as_py() < 0 or min_max["max"].as_py() >= n:
            msg = f"Scatter indices are out of bounds for Series of length {n}."
            raise IndexError(msg)
        # `replace_with_mask` fills masked slots in ascending order, so sort (stably)
        # by index and keep only the last occurrence of each, matching Polars.
        order = pc.sort_indices(indices_native)
        sorted_indices = indices_native.take(order)
        nulls: Incomplete = pa.nulls
        next_indices = pa.concat_arrays(
            [*sorted_indices[1:].chunks, nulls(1, sorted_indices.type)]
        )
        keep = cast(
            "pa.BooleanArray", pc.not_equal(sorted_indices, next_indices).fill_null(True)
        )
        if n_values == n_indices:
            replacements = values_native.take(order).filter(keep).combine_chunks()
        else:
            replacements = repeat(values_native[0], pc.sum(keep).as_py())
        return self._with_native(
            _replace_sorted(self.native, indices_native, replacements)
        )

    def to_list(self) -> list[Any]:
        return self.native.to_pylist()

    def __array__(self, dtype: Any = None, *, copy: bool | None = None) -> _1DArray:
        return self.native.__array__(dtype=dtype, copy=copy)

    def to_numpy(self, dtype: Any = None, *, copy: bool | None = None) -> _1DArray:
        return self.native.to_numpy()

    def alias(self, name: str) -> Self:
        ret = self.__class__(self.native, name=name, version=self._version)
        ret._broadcast = self._broadcast
        return ret

    @property
    def dtype(self) -> DType:
        return native_to_narwhals_dtype(self.native.type, self._version)

    def abs(self) -> Self:
        return self._with_native(pc.abs(self.native))

    def cum_sum(self, *, reverse: bool) -> Self:
        cum_sum = pc.cumulative_sum
        native = self.native
        if pa.types.is_integer(native.type) and native.type.bit_width < 64:
            native = pc.cast(native, pa.int64())
        result = (
            cum_sum(native, skip_nulls=True)
            if not reverse
            else cum_sum(native[::-1], skip_nulls=True)[::-1]
        )
        return self._with_native(result)

    def round(self, decimals: int) -> Self:
        return self._with_native(
            pc.round(self.native, decimals, round_mode="half_towards_infinity")
        )

    def floor(self) -> Self:
        return self._with_native(pc.floor(self.native))

    def ceil(self) -> Self:
        return self._with_native(pc.ceil(self.native))

    def diff(self) -> Self:
        return self._with_native(pc.pairwise_diff(self.native.combine_chunks()))

    def any(self, *, _return_py_scalar: bool = True) -> bool:
        return maybe_extract_py_scalar(
            pc.any(self.native, min_count=0), _return_py_scalar
        )

    def all(self, *, _return_py_scalar: bool = True) -> bool:
        return maybe_extract_py_scalar(
            pc.all(self.native, min_count=0), _return_py_scalar
        )

    def is_between(
        self, lower_bound: Any, upper_bound: Any, closed: ClosedInterval
    ) -> Self:
        _, lower_bound = extract_native(self, lower_bound)
        _, upper_bound = extract_native(self, upper_bound)
        if closed == "left":
            ge = pc.greater_equal(self.native, lower_bound)
            lt = pc.less(self.native, upper_bound)
            res = pc.and_kleene(ge, lt)
        elif closed == "right":
            gt = pc.greater(self.native, lower_bound)
            le = pc.less_equal(self.native, upper_bound)
            res = pc.and_kleene(gt, le)
        elif closed == "none":
            gt = pc.greater(self.native, lower_bound)
            lt = pc.less(self.native, upper_bound)
            res = pc.and_kleene(gt, lt)
        elif closed == "both":
            ge = pc.greater_equal(self.native, lower_bound)
            le = pc.less_equal(self.native, upper_bound)
            res = pc.and_kleene(ge, le)
        else:
            assert_never(closed)
        return self._with_native(res)

    def is_null(self) -> Self:
        return self._with_native(self.native.is_null(), preserve_broadcast=True)

    def is_nan(self) -> Self:
        return self._with_native(pc.is_nan(self.native), preserve_broadcast=True)

    def cast(self, dtype: IntoDType) -> Self:
        data_type = narwhals_to_native_dtype(dtype, self._version)
        return self._with_native(pc.cast(self.native, data_type), preserve_broadcast=True)

    def null_count(self, *, _return_py_scalar: bool = True) -> int:
        return maybe_extract_py_scalar(self.native.null_count, _return_py_scalar)

    def head(self, n: int) -> Self:
        if n >= 0:
            return self._with_native(self.native.slice(0, n))
        num_rows = len(self)
        return self._with_native(self.native.slice(0, max(0, num_rows + n)))

    def tail(self, n: int) -> Self:
        if n >= 0:
            num_rows = len(self)
            return self._with_native(self.native.slice(max(0, num_rows - n)))
        return self._with_native(self.native.slice(abs(n)))

    def is_in(self, other: Any) -> Self:
        if self._is_native(other):
            value_set: ArrayOrChunkedArray = other
        else:
            value_set = pa.array(other)
        native = self.native
        is_in = pc.is_in(native, value_set=value_set)
        return self._with_native(pc.if_else(native.is_null(), None, is_in))

    def arg_true(self) -> Self:
        import numpy as np  # ignore-banned-import

        res = np.flatnonzero(self.native)
        return self.from_iterable(res, name=self.name, context=self)

    def item(self, index: int | None = None) -> Any:
        if index is None:
            if len(self) != 1:
                msg = (
                    "can only call '.item()' if the Series is of length 1,"
                    f" or an explicit index is provided (Series is of length {len(self)})"
                )
                raise ValueError(msg)
            return maybe_extract_py_scalar(self.native[0], return_py_scalar=True)
        return maybe_extract_py_scalar(self.native[index], return_py_scalar=True)

    def value_counts(
        self, *, sort: bool, parallel: bool, name: str | None, normalize: bool
    ) -> ArrowDataFrame:
        """Parallel is unused, exists for compatibility."""
        from narwhals._arrow.dataframe import ArrowDataFrame

        index_name_ = "index" if self._name is None else self._name
        value_name_ = name or ("proportion" if normalize else "count")

        val_counts = pc.value_counts(self.native)
        values = val_counts.field("values")
        counts = cast("pa.Int64Array", val_counts.field("counts"))
        if normalize:
            counts = pc.divide(*cast_for_truediv(counts, pc.sum(counts)))
        arrays = values, counts
        val_count = pa.Table.from_arrays(arrays, names=[index_name_, value_name_])

        if sort:
            val_count = val_count.sort_by([(value_name_, "descending")])

        return ArrowDataFrame(
            val_count, version=self._version, validate_column_names=True
        )

    def zip_with(self, mask: Self, other: Self) -> Self:
        cond = mask.native.combine_chunks()
        return self._with_native(pc.if_else(cond, self.native, other.native))

    def sample(self, n: int, *, with_replacement: bool, seed: int | None) -> Self:
        import numpy as np  # ignore-banned-import

        rng = np.random.default_rng(seed=seed)
        indices = rng.choice(np.arange(n), size=n, replace=with_replacement)
        return self._with_native(self.native.take(pa.array(indices, type=pa.uint64())))

    def fill_nan(self, value: float | None) -> Self:
        result = pc.if_else(pc.is_nan(self.native), value, self.native)
        return self._with_native(result, preserve_broadcast=True)

    def fill_null(
        self,
        value: Self | NonNestedLiteral,
        strategy: FillNullStrategy | None,
        limit: int | None,
    ) -> Self:
        def fill_null_forward_limit(arr: ChunkedArrayAny, limit: int) -> ChunkedArrayAny:
            # this algorithm first finds the indices of the valid values to fill all the null value positions
            # then it calculates the distance of each new index and the original index
            # if the distance is equal to or less than the limit and the original value is null, it is replaced
            sentinel = lit(-1)
            is_not_null = pc.is_valid(arr)
            index = arange(0, len(arr), 1)
            index_not_null = pc.cumulative_max(
                cast("ArrayAny", pc.if_else(is_not_null, index, sentinel))
            )
            # NOTE: The correction here is for nulls at either end of the array
            # They should be preserved when the `strategy` would need an out-of-bounds index
            not_oob = pc.not_equal(index_not_null, sentinel)
            index_not_null = cast("ArrayAny", pc.if_else(not_oob, index_not_null, None))
            beyond_limit = pc.greater(pc.subtract(index, index_not_null), lit(limit))
            return pc.if_else(
                pc.or_(is_not_null, beyond_limit), arr, arr.take(index_not_null)
            )

        native = self.native
        if value is not None:
            _, native_value = extract_native(self, value)
            series: ArrayOrScalar = pc.fill_null(native, native_value)
        elif limit is None:
            series = (
                pc.fill_null_forward(native)
                if strategy == "forward"
                else pc.fill_null_backward(native)
            )
        else:
            series = (
                fill_null_forward_limit(native, limit)
                if strategy == "forward"
                else fill_null_forward_limit(native[::-1], limit)[::-1]
            )
        return self._with_native(series, preserve_broadcast=True)

    def to_frame(self) -> ArrowDataFrame:
        from narwhals._arrow.dataframe import ArrowDataFrame

        df = pa.Table.from_arrays([self.native], names=[self.name])
        return ArrowDataFrame(df, version=self._version, validate_column_names=False)

    def to_pandas(self) -> pd.Series[Any]:
        import pandas as pd  # ignore-banned-import()

        # NOTE: `pandas-stubs` doesn't know `pd.Series` accepts arrow-native input
        return pd.Series(self.native, name=self.name)  # pyright: ignore[reportCallIssue, reportArgumentType]

    def to_polars(self) -> pl.Series:
        import polars as pl  # ignore-banned-import

        return cast("pl.Series", pl.from_arrow(self.native))

    def is_unique(self) -> ArrowSeries:
        return self.to_frame().is_unique().alias(self.name)

    def is_first_distinct(self) -> Self:
        import numpy as np  # ignore-banned-import

        row_number = pa.array(np.arange(len(self)))
        col_token = generate_temporary_column_name(n_bytes=8, columns=[self.name])
        first_distinct_index = (
            pa.Table.from_arrays([self.native], names=[self.name])
            .append_column(col_token, row_number)
            .group_by(self.name)
            .aggregate([(col_token, "min")])
            .column(f"{col_token}_min")
        )

        return self._with_native(pc.is_in(row_number, first_distinct_index))

    def is_last_distinct(self) -> Self:
        import numpy as np  # ignore-banned-import

        row_number = pa.array(np.arange(len(self)))
        col_token = generate_temporary_column_name(n_bytes=8, columns=[self.name])
        last_distinct_index = (
            pa.Table.from_arrays([self.native], names=[self.name])
            .append_column(col_token, row_number)
            .group_by(self.name)
            .aggregate([(col_token, "max")])
            .column(f"{col_token}_max")
        )

        return self._with_native(pc.is_in(row_number, last_distinct_index))

    def is_sorted(self, *, descending: bool) -> bool:
        if not isinstance(descending, bool):
            msg = f"argument 'descending' should be boolean, found {type(descending)}"
            raise TypeError(msg)
        # `min_count=0`: a series with less than two values has nothing to compare, and
        # is sorted, but `pc.all` would return null.
        if descending:
            result = pc.all(
                pc.greater_equal(self.native[:-1], self.native[1:]), min_count=0
            )
        else:
            result = pc.all(pc.less_equal(self.native[:-1], self.native[1:]), min_count=0)
        return maybe_extract_py_scalar(result, return_py_scalar=True)

    def unique(self, *, maintain_order: bool = True) -> Self:
        # TODO(marco): `pc.unique` seems to always maintain order, is that guaranteed?
        return self._with_native(self.native.unique())

    def replace_strict(
        self,
        default: Any | NoDefault,
        old: Sequence[Any],
        new: Sequence[Any],
        *,
        return_dtype: IntoDType | None,
    ) -> Self:
        # https://stackoverflow.com/a/79111029/4451315
        idxs = pc.index_in(self.native, pa.array(old))
        # Tracks which values were found in the mapping (even if mapped to None)
        was_matched = pc.is_valid(idxs)
        result_native = pc.take(pa.array(new), idxs)
        if return_dtype is not None:
            result_native = result_native.cast(
                narwhals_to_native_dtype(return_dtype, self._version)
            )
        result = self._with_native(result_native)
        if default is NO_DEFAULT:
            # Check that all non-null input values were matched
            # (result may have more nulls if mapping contains {value: None})
            unmatched_mask = pc.and_(pc.is_valid(self.native), pc.invert(was_matched))
            if maybe_extract_py_scalar(
                pc.any(unmatched_mask, min_count=0), return_py_scalar=True
            ):
                unmatched_values = (
                    self.filter(self._with_native(unmatched_mask))
                    .unique(maintain_order=False)
                    .to_list()
                )
                msg = (
                    "replace_strict did not replace all non-null values.\n\n"
                    f"The following did not get replaced: {unmatched_values}"
                )
                raise InvalidOperationError(msg)
        else:
            result_native, default = extract_native(result, default)
            # Only fill with default where the value wasn't matched (not where result is null due to mapping)
            # If was_matched, keep result.native; otherwise use default
            result = self._with_native(pc.if_else(was_matched, result.native, default))
        return result

    def sort(self, *, descending: bool, nulls_last: bool) -> Self:
        order: Order = "descending" if descending else "ascending"
        null_placement: NullPlacement = "at_end" if nulls_last else "at_start"
        sorted_indices = pc.array_sort_indices(
            sortable(self.native), order=order, null_placement=null_placement
        )
        return self._with_native(self.native.take(sorted_indices))

    def to_dummies(self, *, separator: str, drop_first: bool) -> ArrowDataFrame:
        import numpy as np  # ignore-banned-import

        from narwhals._arrow.dataframe import ArrowDataFrame

        name = self._name
        # NOTE: stub is missing attributes (https://arrow.apache.org/docs/python/generated/pyarrow.DictionaryArray.html)
        da: Incomplete = self.native.combine_chunks().dictionary_encode("encode")

        columns: _2DArray = np.zeros((len(da.dictionary), len(da)), np.int8)
        columns[da.indices, np.arange(len(da))] = 1
        null_col_pa, null_col_pl = f"{name}{separator}None", f"{name}{separator}null"
        cols = [
            {null_col_pa: null_col_pl}.get(
                f"{name}{separator}{v}", f"{name}{separator}{v}"
            )
            for v in da.dictionary
        ]

        output_order = (
            [
                null_col_pl,
                *sorted([c for c in cols if c != null_col_pl])[int(drop_first) :],
            ]
            if null_col_pl in cols
            else sorted(cols)[int(drop_first) :]
        )
        return ArrowDataFrame(
            pa.Table.from_arrays(columns, names=cols),
            version=self._version,
            validate_column_names=True,
        ).simple_select(*output_order)

    def approx_quantile(
        self, quantile: float, *, _return_py_scalar: bool = True
    ) -> float:
        native = self.native
        if pa.types.is_null(native.type):
            native = native.cast(pa.float64())
        return maybe_extract_py_scalar(
            pc.tdigest(native, q=quantile)[0], _return_py_scalar
        )

    def quantile(
        self,
        quantile: float,
        interpolation: RollingInterpolationMethod,
        *,
        _return_py_scalar: bool = True,
    ) -> float:
        return maybe_extract_py_scalar(
            pc.quantile(self.native, q=quantile, interpolation=interpolation)[0],
            _return_py_scalar,
        )

    def gather_every(self, n: int, offset: int = 0) -> Self:
        return self._with_native(self.native[offset::n])

    def clip(self, lower_bound: Self, upper_bound: Self) -> Self:
        _, lower = extract_native(self, lower_bound)
        _, upper = extract_native(self, upper_bound)
        return self._with_native(
            pc.max_element_wise(
                pc.min_element_wise(self.native, upper, skip_nulls=False),
                lower,
                skip_nulls=False,
            )
        )

    def clip_lower(self, lower_bound: Self) -> Self:
        _, lower = extract_native(self, lower_bound)
        return self._with_native(
            pc.max_element_wise(self.native, lower, skip_nulls=False)
        )

    def clip_upper(self, upper_bound: Self) -> Self:
        _, upper = extract_native(self, upper_bound)
        return self._with_native(
            pc.min_element_wise(self.native, upper, skip_nulls=False)
        )

    def to_arrow(self) -> ArrayAny:
        return self.native.combine_chunks()

    def mode(self, *, keep: ModeKeepStrategy) -> ArrowSeries:
        plx = self.__narwhals_namespace__()
        col_token = generate_temporary_column_name(n_bytes=8, columns=[self.name])
        counts = self.value_counts(
            name=col_token, normalize=False, sort=False, parallel=False
        )
        result = counts.filter(
            plx.col(col_token) == plx.col(col_token).max().broadcast()
        ).get_column(self.name)
        return result.head(1) if keep == "any" else result

    def is_finite(self) -> Self:
        return self._with_native(pc.is_finite(self.native))

    def cum_count(self, *, reverse: bool) -> Self:
        dtypes = self._version.dtypes
        return (~self.is_null()).cast(dtypes.UInt32()).cum_sum(reverse=reverse)

    def _cum_min_max(
        self, func: Callable[..., ChunkedArrayAny], inf: float, *, reverse: bool
    ) -> Self:
        native = self.native
        # PyArrow<26 seeds float accumulators with finite values instead of `±inf`:
        # https://github.com/apache/arrow/issues/51194
        start = (
            pa.scalar(inf, native.type)
            if BACKEND_VERSION < (26,) and pa.types.is_floating(native.type)
            else None
        )
        if reverse:
            return self._with_native(
                func(native[::-1], start=start, skip_nulls=True)[::-1]
            )
        return self._with_native(func(native, start=start, skip_nulls=True))

    def cum_min(self, *, reverse: bool) -> Self:
        return self._cum_min_max(pc.cumulative_min, float("inf"), reverse=reverse)

    def cum_max(self, *, reverse: bool) -> Self:
        return self._cum_min_max(pc.cumulative_max, float("-inf"), reverse=reverse)

    def cum_prod(self, *, reverse: bool) -> Self:
        result = (
            pc.cumulative_prod(self.native, skip_nulls=True)
            if not reverse
            else pc.cumulative_prod(self.native[::-1], skip_nulls=True)[::-1]
        )
        return self._with_native(result)

    def _rolling_finite(
        self, padded_series: ArrowSeries, window_size: int
    ) -> tuple[ArrowSeries, tuple[ChunkedArrayAny, ...] | None]:
        """Split the non-finite values from a padded series for a rolling sum.

        The rolling functions subtract cumulative sums, and a NaN or an infinity in
        a cumulative sum would spoil every window after it. The sums use a copy with
        nulls in their place. The masks say which windows hold a NaN, a positive
        infinity and a negative infinity.
        """
        native = padded_series.native
        if not pa.types.is_floating(native.type):
            return padded_series, None
        int64 = self._version.dtypes.Int64()

        def in_window(flag: ChunkedArrayAny) -> ChunkedArrayAny:
            counts = (
                padded_series._with_native(pc.fill_null(flag, False))
                .cast(int64)
                .cum_sum(reverse=False)
            )
            held = counts - counts.shift(window_size).fill_null(
                value=0, strategy=None, limit=None
            )
            return (held > 0).native

        is_nan = pc.is_nan(native)
        is_positive = pc.equal(native, lit(float("inf"), native.type))
        is_negative = pc.equal(native, lit(float("-inf"), native.type))
        non_finite = pc.fill_null(pc.or_(pc.or_(is_nan, is_positive), is_negative), False)
        finite = pc.if_else(non_finite, lit(None, native.type), native)
        masks = (in_window(is_nan), in_window(is_positive), in_window(is_negative))
        return padded_series._with_native(finite), masks

    def _nan_where_non_finite(
        self,
        result: Self,
        masks: tuple[ChunkedArrayAny, ...] | None,
        enough: ArrowSeries,
        *,
        keep_infinity: bool,
    ) -> Self:
        """Give the windows that held a NaN or an infinity the result IEEE arithmetic does.

        With `keep_infinity`, as for sums and means, a window holding only positive
        infinities gives `inf`, one holding only negative infinities gives `-inf`,
        and one holding a NaN or both kinds gives NaN. Without it, as for variances,
        every such window gives NaN.
        """
        if masks is None:
            return result
        has_nan, has_positive, has_negative = masks
        native = result.native
        if keep_infinity:
            mixed = pc.or_(has_nan, pc.and_(has_positive, has_negative))
            only_positive = pc.and_(
                has_positive, pc.invert(pc.or_(has_nan, has_negative))
            )
            only_negative = pc.and_(
                has_negative, pc.invert(pc.or_(has_nan, has_positive))
            )
            native = pc.if_else(
                pc.and_(only_positive, enough.native),
                lit(float("inf"), native.type),
                native,
            )
            native = pc.if_else(
                pc.and_(only_negative, enough.native),
                lit(float("-inf"), native.type),
                native,
            )
        else:
            mixed = pc.or_(pc.or_(has_nan, has_positive), has_negative)
        native = pc.if_else(
            pc.and_(mixed, enough.native), lit(float("nan"), native.type), native
        )
        return self._with_native(native)

    def rolling_sum(self, window_size: int, *, min_samples: int, center: bool) -> Self:
        min_samples = min_samples if min_samples is not None else window_size
        padded_series, offset = pad_series(self, window_size=window_size, center=center)
        summable, non_finite = self._rolling_finite(padded_series, window_size)

        cum_sum = summable.cum_sum(reverse=False).fill_null(
            value=None, strategy="forward", limit=None
        )
        rolling_sum = (
            cum_sum
            - cum_sum.shift(window_size).fill_null(value=0, strategy=None, limit=None)
            if window_size != 0
            else cum_sum
        )

        valid_count = padded_series.cum_count(reverse=False)
        count_in_window = valid_count - valid_count.shift(window_size).fill_null(
            value=0, strategy=None, limit=None
        )

        result = self._with_native(
            pc.if_else((count_in_window >= min_samples).native, rolling_sum.native, None)
        )
        result = self._nan_where_non_finite(
            result, non_finite, count_in_window >= min_samples, keep_infinity=True
        )
        return result._gather_slice(slice(offset, None))

    def rolling_mean(self, window_size: int, *, min_samples: int, center: bool) -> Self:
        min_samples = min_samples if min_samples is not None else window_size
        padded_series, offset = pad_series(self, window_size=window_size, center=center)
        summable, non_finite = self._rolling_finite(padded_series, window_size)

        cum_sum = summable.cum_sum(reverse=False).fill_null(
            value=None, strategy="forward", limit=None
        )
        rolling_sum = (
            cum_sum
            - cum_sum.shift(window_size).fill_null(value=0, strategy=None, limit=None)
            if window_size != 0
            else cum_sum
        )

        valid_count = padded_series.cum_count(reverse=False)
        count_in_window = valid_count - valid_count.shift(window_size).fill_null(
            value=0, strategy=None, limit=None
        )

        result = (
            self._with_native(
                pc.if_else(
                    (count_in_window >= min_samples).native, rolling_sum.native, None
                )
            )
            / count_in_window
        )
        result = self._nan_where_non_finite(
            result, non_finite, count_in_window >= min_samples, keep_infinity=True
        )
        return result._gather_slice(slice(offset, None))

    def rolling_var(
        self, window_size: int, *, min_samples: int, center: bool, ddof: int
    ) -> Self:
        min_samples = min_samples if min_samples is not None else window_size
        padded_series, offset = pad_series(self, window_size=window_size, center=center)
        summable, non_finite = self._rolling_finite(padded_series, window_size)

        cum_sum = summable.cum_sum(reverse=False).fill_null(
            value=None, strategy="forward", limit=None
        )
        rolling_sum = (
            cum_sum
            - cum_sum.shift(window_size).fill_null(value=0, strategy=None, limit=None)
            if window_size != 0
            else cum_sum
        )

        cum_sum_sq = (
            pow(summable, 2)
            .cum_sum(reverse=False)
            .fill_null(value=None, strategy="forward", limit=None)
        )
        rolling_sum_sq = (
            cum_sum_sq
            - cum_sum_sq.shift(window_size).fill_null(value=0, strategy=None, limit=None)
            if window_size != 0
            else cum_sum_sq
        )

        valid_count = padded_series.cum_count(reverse=False)
        count_in_window = valid_count - valid_count.shift(window_size).fill_null(
            value=0, strategy=None, limit=None
        )

        result = self._with_native(
            pc.if_else(
                (count_in_window >= min_samples).native,
                (rolling_sum_sq - (rolling_sum**2 / count_in_window)).native,
                None,
            )
        ) / self._with_native(
            pc.max_element_wise((count_in_window - ddof).native, lit(0))
        )
        result = self._nan_where_non_finite(
            result, non_finite, count_in_window >= min_samples, keep_infinity=False
        )

        return result._gather_slice(slice(offset, None, None))

    def rolling_std(
        self, window_size: int, *, min_samples: int, center: bool, ddof: int
    ) -> Self:
        return (
            self.rolling_var(
                window_size=window_size, min_samples=min_samples, center=center, ddof=ddof
            )
            ** 0.5
        )

    def rank(self, method: RankMethod, *, descending: bool) -> Self:
        sort_keys: Order = "descending" if descending else "ascending"

        native_series: ArrayOrChunkedArray
        sortable_series = sortable(self.native)
        # `pc.rank` on zero chunks raises on pyarrow<20, and segfaults with `max` on <26
        if self._backend_version < (14, 0, 0) or not sortable_series.num_chunks:
            native_series = sortable_series.combine_chunks()
        else:
            native_series = sortable_series

        null_mask = pc.is_null(native_series)

        if method == "average":
            # Arrow arrays only support `+` and `/` from pyarrow 24
            rank_min = pc.rank(native_series, sort_keys=sort_keys, tiebreaker="min")
            rank_max = pc.rank(native_series, sort_keys=sort_keys, tiebreaker="max")
            rank = pc.divide(pc.add(rank_min, rank_max), 2.0)
        else:
            tiebreaker: TieBreaker = "first" if method == "ordinal" else method
            rank = pc.rank(native_series, sort_keys=sort_keys, tiebreaker=tiebreaker)

        result = pc.if_else(null_mask, lit(None, rank.type), rank)
        return self._with_native(result)

    def bin_intervals(
        self,
        intervals: Sequence[float],
        *,
        labels: Sequence[str] | Literal[False],
        right_closed: bool,
    ) -> Self:
        search = bin_search_edges(
            self.dtype, self._version, intervals, right_closed=right_closed
        )
        values = self.native.cast(narwhals_to_native_dtype(search.dtype, self._version))
        edges = pa.array(search.edges, type=values.type)
        result = bin_interval_indices(
            values, edges, offset=search.offset, right_closed=right_closed
        )
        if labels is not False:
            dictionary = pa.array(labels, pa.string())
            index_type = pa.int64()
            result = chunked_array(
                [
                    pa.DictionaryArray.from_arrays(chunk.cast(index_type), dictionary)
                    for chunk in chunked_array(result).chunks
                ],
                pa.dictionary(index_type, dictionary.type),
            )
        return self._with_native(result, preserve_broadcast=True)

    def hist_from_bins(
        self, bins: list[float], *, include_breakpoint: bool
    ) -> ArrowDataFrame:
        return (
            _ArrowHist.from_series(self, include_breakpoint=include_breakpoint)
            .with_bins(bins)
            .to_frame()
        )

    def hist_from_bin_count(
        self, bin_count: int, *, include_breakpoint: bool
    ) -> ArrowDataFrame:
        return (
            _ArrowHist.from_series(self, include_breakpoint=include_breakpoint)
            .with_bin_count(bin_count)
            .to_frame()
        )

    def __iter__(self) -> Iterator[Any]:
        for x in self.native:
            yield maybe_extract_py_scalar(x, return_py_scalar=True)

    def __contains__(self, other: Any) -> bool:
        from pyarrow import (
            ArrowInvalid,  # ignore-banned-imports
            ArrowNotImplementedError,  # ignore-banned-imports
            ArrowTypeError,  # ignore-banned-imports
        )

        try:
            other_ = lit(other) if other is not None else lit(None, type=self._type)
            return maybe_extract_py_scalar(
                pc.is_in(other_, self.native), return_py_scalar=True
            )
        except (ArrowInvalid, ArrowNotImplementedError, ArrowTypeError) as exc:
            msg = f"Unable to compare other of type {type(other)} with series of type {self.dtype}."
            raise InvalidOperationError(msg) from exc

    def log(self, base: float) -> Self:
        return self._with_native(pc.logb(self.native, lit(base)))

    def exp(self) -> Self:
        return self._with_native(pc.exp(self.native))

    def sqrt(self) -> Self:
        return self._with_native(pc.sqrt(self.native))

    def sin(self) -> Self:
        return self._with_native(pc.sin(self.native))

    def cos(self) -> Self:
        return self._with_native(pc.cos(self.native))

    def any_value(
        self, *, ignore_nulls: bool, _return_py_scalar: bool = True
    ) -> PythonLiteral:
        ser = self.drop_nulls() if ignore_nulls else self
        return ser.first(_return_py_scalar=_return_py_scalar)

    @property
    def dt(self) -> ArrowSeriesDateTimeNamespace:
        return ArrowSeriesDateTimeNamespace(self)

    @property
    def cat(self) -> ArrowSeriesCatNamespace:
        return ArrowSeriesCatNamespace(self)

    @property
    def str(self) -> ArrowSeriesStringNamespace:
        return ArrowSeriesStringNamespace(self)

    @property
    def list(self) -> ArrowSeriesListNamespace:
        return ArrowSeriesListNamespace(self)

    @property
    def map(self) -> ArrowSeriesMapNamespace:
        if not pa.types.is_map(self.native.type):
            msg = "Series must be of PyArrow Map type to support map namespace."
            raise TypeError(msg)
        return ArrowSeriesMapNamespace(self)

    @property
    def struct(self) -> ArrowSeriesStructNamespace:
        return ArrowSeriesStructNamespace(self)

    ewm_mean = not_implemented()


class _ArrowHist(
    EagerSeriesHist["ChunkedArrayAny", "list[ScalarAny] | pa.Int64Array | list[float]"]
):
    _series: ArrowSeries

    def to_frame(self) -> ArrowDataFrame:
        # NOTE: Constructor typing is too strict for `TypedDict`
        table: Incomplete = pa.Table.from_pydict
        from_native = self._series.__narwhals_namespace__()._dataframe.from_native
        return from_native(table(self._data), context=self._series)

    # NOTE: *Could* be handled at narwhals-level
    def is_empty_series(self) -> bool:
        # NOTE: `ChunkedArray.combine_chunks` returns the concrete array type
        # Stubs say `Array[pa.BooleanScalar]`, which is missing properties
        # https://github.com/zen-xu/pyarrow-stubs/blob/6bedee748bc74feb8513b24bf43d64b24c7fddc8/pyarrow-stubs/__lib_pxi/array.pyi#L2395-L2399
        is_null = self.native.is_null(nan_is_null=True)
        arr = cast("pa.BooleanArray", is_null.combine_chunks())
        return arr.false_count == 0

    # NOTE: *Could* be handled at narwhals-level, **iff** we add `nw.repeat`, `nw.linear_space`
    # See https://github.com/narwhals-dev/narwhals/pull/2839#discussion_r2215630696
    def series_empty(self, arg: int | list[float], /) -> ArrowHistData:
        count = self._zeros(arg)
        if self._breakpoint:
            return {"breakpoint": self._calculate_breakpoint(arg), "count": count}
        return {"count": count}

    def _zeros(self, arg: int | list[float], /) -> pa.Int64Array:
        return zeros(arg) if isinstance(arg, int) else zeros(len(arg) - 1)

    def _linear_space(
        self,
        start: float,
        end: float,
        num_samples: int,
        *,
        closed: Literal["both", "none"] = "both",
    ) -> _1DArray:
        from numpy import linspace  # ignore-banned-import

        return linspace(start=start, stop=end, num=num_samples, endpoint=closed == "both")

    def _calculate_bins(self, bin_count: int) -> _1DArray:
        """Prepare bins for histogram calculation from bin_count."""
        d = pc.min_max(self.native)
        lower, upper = d["min"].as_py(), d["max"].as_py()
        if lower == upper:
            lower -= 0.5
            upper += 0.5
        return self._linear_space(lower, upper, bin_count + 1)

    def _calculate_hist(self, bins: list[float] | _1DArray) -> ArrowHistData:
        ser = self.native
        # NOTE: `mypy` refuses to resolve `ndarray.__getitem__`
        # Previously annotated as `list[float]`, but
        # - wasn't accurate to how we implemented it
        # - `pa.scalar` overloads fail to match on `float | np.float64` (but runtime is fine)
        bins = cast("list[float]", bins)
        # Handle single bin case
        if len(bins) == 2:
            is_between_bins = pc.and_(
                pc.greater_equal(ser, lit(bins[0])), pc.less_equal(ser, lit(bins[1]))
            )
            count = pc.sum(is_between_bins.cast(pa.uint8())).cast(pa.int64())
            if self._breakpoint:
                return {"breakpoint": [bins[-1]], "count": [count]}
            return {"count": [count]}

        # Handle multiple bins
        import numpy as np  # ignore-banned-import

        bin_indices = np.searchsorted(bins, ser, side="left")
        # lowest bin is inclusive
        bin_indices = pc.if_else(pc.equal(ser, lit(bins[0])), 1, bin_indices)  # type: ignore[call-overload]

        # Align unique categories and counts appropriately
        obs_cats, obs_counts = np.unique(bin_indices, return_counts=True)
        obj_cats = np.arange(1, len(bins))
        counts = np.zeros_like(obj_cats)
        counts[np.isin(obj_cats, obs_cats)] = obs_counts[np.isin(obs_cats, obj_cats)]

        if self._breakpoint:
            return {"breakpoint": bins[1:], "count": counts}
        return {"count": counts}


def _replace_sorted(
    native: ChunkedArrayAny, indices: ChunkedArrayAny, replacements: ArrayAny
) -> ChunkedArrayAny:
    """Replace `native` at unique, non-negative `indices` (`replacements` sorted by index)."""
    n = len(native)
    positions = arange(start=0, end=n, step=1)
    mask = pc.is_in(positions, indices)
    try:
        return pc.replace_with_mask(native, mask, replacements)
    except pa.ArrowNotImplementedError:
        # No `replace_with_mask` kernel for dictionary, duration and nested types:
        # append the replacements and `take` each masked slot's replacement from the
        # tail instead.
        offsets = pc.add(pc.cumulative_sum(mask.cast(pa.int64())), lit(n - 1))
        return pa.chunked_array([*native.chunks, replacements], type=native.type).take(
            pc.if_else(mask, offsets, positions)
        )
