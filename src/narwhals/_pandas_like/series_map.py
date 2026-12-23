from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from narwhals._compliant.any_namespace import MapNamespace
from narwhals._pandas_like.utils import PandasLikeSeriesNamespace, to_chunked_array

if TYPE_CHECKING:
    from narwhals._arrow.typing import ChunkedArrayAny
    from narwhals._pandas_like.series import PandasLikeSeries
    from narwhals.typing import NonNestedLiteral


class PandasLikeSeriesMapNamespace(
    PandasLikeSeriesNamespace, MapNamespace["PandasLikeSeries"]
):
    def get(self, key: NonNestedLiteral) -> PandasLikeSeries:
        from narwhals._arrow.utils import map_get

        native = self.native
        result = map_get(to_chunked_array(native), key)
        # A round trip through narwhals dtypes would garble dictionary value types.
        result_native = type(native)(
            pd.arrays.ArrowExtensionArray(result), index=native.index, name=native.name
        )
        return self.with_native(result_native)

    def len(self) -> PandasLikeSeries:
        from narwhals._arrow.utils import map_len

        return self.with_native(
            self.compliant._apply_pyarrow_compute_func(self.native, map_len)
        )

    def _with_arrow_result(self, result: ChunkedArrayAny) -> PandasLikeSeries:
        native = self.native
        # A round trip through Narwhals dtypes would lose dictionary index types.
        result_native = type(native)(
            result, dtype=pd.ArrowDtype(result.type), index=native.index, name=native.name
        )
        return self.with_native(result_native)
