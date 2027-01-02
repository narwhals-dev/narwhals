from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.compute as pc

from narwhals._arrow.utils import (
    ArrowSeriesNamespace,
    extract_native,
    lit,
    parse_datetime_format,
    parse_time_format,
)
from narwhals._compliant.any_namespace import StringNamespace
from narwhals._utils import parse_str_strip_chars, str_slice_stop

if TYPE_CHECKING:
    from narwhals._arrow.series import ArrowSeries
    from narwhals._arrow.typing import Incomplete


_MAX_LIST_OFFSETS = 2**31 - 1


def _check_offset_limit(count: int) -> None:
    if count > _MAX_LIST_OFFSETS:
        msg = (
            "Cannot split a chunk with more than 2**31 - 1 code points "
            "into a 32-bit offset PyArrow list array"
        )
        raise OverflowError(msg)


def _check_utf8_code_point_limit(raw: Any) -> None:
    import numpy as np  # ignore-banned-import

    # In UTF-8, continuation bytes match 0b10xxxxxx; all other bytes start a code point.
    # Count in 64 MiB blocks so oversized chunks fail before allocating rel_starts.
    block_size = 1 << 26
    total = 0
    for i in range(0, len(raw), block_size):
        block = raw[i : i + block_size]
        total += int(np.count_nonzero((block & 0xC0) != 0x80))
        _check_offset_limit(total)


def _split_empty_chunk(chunk: pa.Array[Any]) -> pa.Array[Any]:
    import numpy as np  # ignore-banned-import

    elem_type = chunk.type
    if getattr(pa.types, "is_string_view", lambda _: False)(elem_type):
        chunk = chunk.cast(pa.large_string())
        elem_type = pa.large_string()
    non_null = chunk.fill_null("")
    _, off_buf, data_buf = non_null.buffers()
    off_dtype = np.int64 if pa.types.is_large_string(elem_type) else np.int32
    str_offsets = np.frombuffer(off_buf, dtype=off_dtype)[
        non_null.offset : non_null.offset + len(non_null) + 1
    ]
    start, end = int(str_offsets[0]), int(str_offsets[-1])
    if end == start:
        values: pa.Array[Any] = pa.array([], type=elem_type)
        list_offsets = pa.array(np.zeros(len(non_null) + 1, dtype=np.int32))
    else:
        raw = np.frombuffer(data_buf, dtype=np.uint8, count=end - start, offset=start)
        _check_utf8_code_point_limit(raw)
        rel_starts = np.flatnonzero((raw & 0xC0) != 0x80)
        char_offsets = np.empty(len(rel_starts) + 1, dtype=off_dtype)
        char_offsets[:-1] = rel_starts
        char_offsets[-1] = end - start
        values = pa.Array.from_buffers(
            elem_type,
            len(rel_starts),
            [None, pa.py_buffer(char_offsets), data_buf.slice(start, end - start)],
        )
        list_offsets = pa.array(
            np.searchsorted(char_offsets, str_offsets - start).astype(
                np.int32, copy=False
            )
        )
    return pa.ListArray.from_arrays(list_offsets, values, mask=chunk.is_null())


def split_empty(native: pa.ChunkedArray[Any] | pa.Array[Any]) -> Any:
    """Split a PyArrow string array or chunked array into single UTF-8 code points."""
    if isinstance(native, pa.ChunkedArray):
        is_sv = getattr(pa.types, "is_string_view", lambda _: False)(native.type)
        list_type = pa.list_(pa.large_string() if is_sv else native.type)
        chunks = [_split_empty_chunk(chunk) for chunk in native.chunks]
        return pa.chunked_array(chunks, type=list_type)
    return _split_empty_chunk(native)


class ArrowSeriesStringNamespace(ArrowSeriesNamespace, StringNamespace["ArrowSeries"]):
    def len_chars(self) -> ArrowSeries:
        return self.with_native(pc.utf8_length(self.native))

    def replace(
        self, value: ArrowSeries, pattern: str, *, literal: bool, n: int
    ) -> ArrowSeries:
        fn = pc.replace_substring if literal else pc.replace_substring_regex
        _, value_native = extract_native(self.compliant, value)
        if not isinstance(value_native, pa.StringScalar):
            msg = "PyArrow backed `.str.replace` only supports str replacement values"
            raise TypeError(msg)
        arr = fn(
            self.native, pattern, replacement=value_native.as_py(), max_replacements=n
        )
        return self.with_native(arr)

    def replace_all(
        self, value: ArrowSeries, pattern: str, *, literal: bool
    ) -> ArrowSeries:
        return self.replace(value, pattern, literal=literal, n=-1)

    def strip_chars(self, characters: str | None) -> ArrowSeries:
        return self.with_native(
            pc.utf8_trim(self.native, parse_str_strip_chars(characters))
        )

    def strip_chars_start(self, characters: str) -> ArrowSeries:
        return self.with_native(pc.utf8_ltrim(self.native, characters))

    def strip_chars_end(self, characters: str) -> ArrowSeries:
        return self.with_native(pc.utf8_rtrim(self.native, characters))

    def starts_with(self, prefix: ArrowSeries) -> ArrowSeries:
        _, prefix_native = extract_native(self.compliant, prefix)
        if not isinstance(prefix_native, pa.StringScalar):
            msg = "`.str.starts_with` only supports str prefix values for pyarrow backend"
            raise TypeError(msg)
        return self.with_native(pc.starts_with(self.native, prefix_native.as_py()))

    def ends_with(self, suffix: ArrowSeries) -> ArrowSeries:
        _, suffix_native = extract_native(self.compliant, suffix)
        if not isinstance(suffix_native, pa.StringScalar):
            msg = "`.str.ends_with` only supports str suffix values for pyarrow backend"
            raise TypeError(msg)
        return self.with_native(pc.ends_with(self.native, suffix_native.as_py()))

    def contains(self, pattern: ArrowSeries, *, literal: bool) -> ArrowSeries:
        _, pattern_native = extract_native(self.compliant, pattern)
        if not isinstance(pattern_native, pa.StringScalar):
            msg = "`.str.contains` only supports str pattern values for pyarrow backend"
            raise TypeError(msg)
        fn = pc.match_substring if literal else pc.match_substring_regex
        return self.with_native(fn(self.native, pattern_native.as_py()))

    def slice(self, offset: int, length: int | None) -> ArrowSeries:
        stop = str_slice_stop(offset, length)
        return self.with_native(
            pc.utf8_slice_codeunits(self.native, start=offset, stop=stop)
        )

    def split(self, by: str) -> ArrowSeries:
        if by == "":
            return self.with_native(split_empty(self.native))
        split_series = pc.split_pattern(self.native, by)  # type: ignore[call-overload]
        return self.with_native(split_series)

    def to_datetime(self, format: str | None) -> ArrowSeries:
        format = parse_datetime_format(self.native) if format is None else format
        timestamp_array = pc.strptime(self.native, format=format, unit="us")
        return self.with_native(timestamp_array)

    def to_date(self, format: str | None) -> ArrowSeries:
        return self.to_datetime(format=format).dt.date()

    def to_time(self, format: str | None) -> ArrowSeries:
        format = parse_time_format(self.native) if format is None else format
        timestamp_array = pc.strptime(self.native, format=format, unit="us")

        nw_time_dtype = self.version.dtypes.Time()
        return self.with_native(timestamp_array).cast(nw_time_dtype)

    def to_uppercase(self) -> ArrowSeries:
        return self.with_native(pc.utf8_upper(self.native))

    def to_lowercase(self) -> ArrowSeries:
        return self.with_native(pc.utf8_lower(self.native))

    def to_titlecase(self) -> ArrowSeries:
        return self.with_native(pc.utf8_title(self.native))

    def zfill(self, width: int) -> ArrowSeries:
        if width == 0:
            return self.compliant
        binary_join: Incomplete = pc.binary_join_element_wise
        native = self.native
        hyphen, plus = lit("-"), lit("+")
        first_char, remaining_chars = (
            self.slice(0, 1).native,
            self.slice(1, None).native,
        )

        # Conditions
        less_than_width = pc.less(pc.utf8_length(native), lit(width))
        starts_with_hyphen = pc.equal(first_char, hyphen)
        starts_with_plus = pc.equal(first_char, plus)

        conditions = pc.make_struct(
            pc.and_(starts_with_hyphen, less_than_width),
            pc.and_(starts_with_plus, less_than_width),
            less_than_width,
        )

        # Cases
        padded_remaining_chars = pc.utf8_lpad(remaining_chars, width - 1, padding="0")

        result = pc.case_when(
            conditions,
            binary_join(
                pa.repeat(hyphen, len(native)), padded_remaining_chars, ""
            ),  # starts with hyphen and less than width
            binary_join(
                pa.repeat(plus, len(native)), padded_remaining_chars, ""
            ),  # starts with plus and less than width
            pc.utf8_lpad(native, width=width, padding="0"),  # less than width
            native,
        )
        return self.with_native(result)

    def pad_start(self, length: int, fill_char: str) -> ArrowSeries:
        return self.with_native(
            pc.utf8_lpad(self.native, width=length, padding=fill_char)
        )

    def pad_end(self, length: int, fill_char: str) -> ArrowSeries:
        return self.with_native(
            pc.utf8_rpad(self.native, width=length, padding=fill_char)
        )
