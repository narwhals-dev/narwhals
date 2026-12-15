from __future__ import annotations

from typing import TYPE_CHECKING

from narwhals._arrow.utils import ArrowSeriesNamespace, map_get, map_len
from narwhals._compliant.any_namespace import MapNamespace
from narwhals._utils import not_implemented

if TYPE_CHECKING:
    from narwhals._arrow.series import ArrowSeries
    from narwhals.typing import NonNestedLiteral


class ArrowSeriesMapNamespace(ArrowSeriesNamespace, MapNamespace["ArrowSeries"]):
    def get(self, key: NonNestedLiteral) -> ArrowSeries:
        return self.with_native(map_get(self.native, key))

    keys = not_implemented()

    def len(self) -> ArrowSeries:
        return self.with_native(map_len(self.native))
