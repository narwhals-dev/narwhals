from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from narwhals._compliant.any_namespace import ListNamespace
from narwhals._pandas_like.utils import (
    PandasLikeSeriesNamespace,
    get_dtype_backend,
    narwhals_to_native_dtype,
)
from narwhals._utils import not_implemented

if TYPE_CHECKING:
    from typing import Literal

    from narwhals._pandas_like.series import PandasLikeSeries
    from narwhals.typing import NonNestedLiteral


class PandasLikeSeriesListNamespace(
    PandasLikeSeriesNamespace, ListNamespace["PandasLikeSeries"]
):
    def len(self) -> PandasLikeSeries:
        result = self.native.list.len()
        implementation = self.implementation
        backend_version = self.backend_version
        if implementation.is_pandas() and backend_version < (3, 0):  # pragma: no cover
            # `result` is a new object so it's safe to do this inplace.
            result.index = self.native.index
        dtype = narwhals_to_native_dtype(
            self.version.dtypes.UInt32(),
            get_dtype_backend(result.dtype, implementation),
            implementation,
            self.version,
        )
        return self.with_native(result.astype(dtype)).alias(self.native.name)

    def contains(self, item: NonNestedLiteral) -> PandasLikeSeries:
        self._raise_if_not_pyarrow_backend()

        from narwhals._arrow.utils import list_contains

        result_native = self.compliant._apply_pyarrow_compute_func(
            self.native, partial(list_contains, item=item)
        )
        return self.with_native(result_native)

    def get(self, index: int) -> PandasLikeSeries:
        native = self.native
        list_accessor = native.list  # Raises `TypeError` for non-pyarrow dtypes.
        if self.implementation.is_cudf():  # pragma: no cover
            result = list_accessor[index]
            result.name = native.name
            return self.with_native(result)

        from narwhals._arrow.utils import list_get

        result_arr = list_get(native.array._pa_array, index)
        # Not `_apply_pyarrow_compute_func`: it doesn't round-trip every value type.
        dtype = type(native.dtype)(result_arr.type)
        result = type(native)(
            result_arr, dtype=dtype, index=native.index, name=native.name
        )
        return self.with_native(result)

    def _raise_if_not_pyarrow_backend(self) -> None:
        dtype_backend = get_dtype_backend(
            self.native.dtype, self.compliant._implementation
        )
        if dtype_backend != "pyarrow":  # pragma: no cover
            msg = "Only pyarrow backend is currently supported."
            raise NotImplementedError(msg)

    def _agg(
        self, func: Literal["min", "max", "mean", "approximate_median", "sum"]
    ) -> PandasLikeSeries:
        self._raise_if_not_pyarrow_backend()

        from narwhals._arrow.utils import list_agg

        result_native = self.compliant._apply_pyarrow_compute_func(
            self.native, partial(list_agg, func=func)
        )
        return self.with_native(result_native)

    def min(self) -> PandasLikeSeries:
        return self._agg("min")

    def max(self) -> PandasLikeSeries:
        return self._agg("max")

    def mean(self) -> PandasLikeSeries:
        return self._agg("mean")

    def median(self) -> PandasLikeSeries:
        return self._agg("approximate_median")

    def sum(self) -> PandasLikeSeries:
        return self._agg("sum")

    def sort(self, *, descending: bool, nulls_last: bool) -> PandasLikeSeries:
        self._raise_if_not_pyarrow_backend()

        from narwhals._arrow.utils import list_sort

        result_native = self.compliant._apply_pyarrow_compute_func(
            self.native, partial(list_sort, descending=descending, nulls_last=nulls_last)
        )
        return self.with_native(result_native)

    unique = not_implemented()
