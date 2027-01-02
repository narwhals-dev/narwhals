"""The dtypes of frames' columns, worked out from operations, without any data.

Frames made from data infer their dtypes from it (see `DictDataFrame._declared_schema`)
or read them from metadata (Parquet), and every other frame, eager or lazy, gets them
from its inputs' by the rules here. The dtypes are those `pizzlies` uses for values,
e.g. every integer dtype is `Int64` and every float dtype `Float64`, but, as in Polars,
they don't depend on the data: e.g. `fill_null(1.5)` on an integer column is `Float64`,
even without nulls to fill. Where a rule can't tell (e.g. for `lit(None)`), the dtype
is `Unknown`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple, cast

from narwhals.dependencies import is_narwhals_series, is_numpy_array_1d
from narwhals.utils import Version
from pizzlies._plugin._vendored import (
    check_column_names_are_unique,
    evaluate_output_names_and_aliases,
)
from pizzlies._plugin.utils import _as_instance, _dtype_of_value, asof_excluded_right

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence

    from narwhals.dtypes import DType
    from narwhals.typing import IntoDType
    from pizzlies._plugin.expr import DictExpr


def value_dtype(  # noqa: PLR0911
    dtype: IntoDType, version: Version, *, plain_decimals: bool = False
) -> DType:
    """The dtype which values cast to `dtype` are inferred as.

    With `plain_decimals`, for values which are plain `decimal.Decimal`s (e.g. from
    Arrow), rather than cast ones: their dtype only knows the scale.
    """
    dtypes = version.dtypes
    dtype = _as_instance(dtype)
    if dtype.is_integer():
        return dtypes.Int64()
    if dtype.is_float():
        return dtypes.Float64()
    if isinstance(dtype, dtypes.Categorical):
        return dtypes.String()
    if isinstance(dtype, dtypes.Datetime):
        return dtypes.Datetime("us", dtype.time_zone)
    if isinstance(dtype, dtypes.Duration):
        return dtypes.Duration()
    if isinstance(dtype, dtypes.Decimal) and plain_decimals:
        return dtypes.Decimal(None, dtype.scale)
    if isinstance(dtype, (dtypes.List, dtypes.Array)):
        return dtypes.List(
            value_dtype(dtype.inner, version, plain_decimals=plain_decimals)
        )
    if isinstance(dtype, dtypes.Struct):
        return dtypes.Struct(
            {
                field.name: value_dtype(
                    field.dtype, version, plain_decimals=plain_decimals
                )
                for field in dtype.fields
            }
        )
    if version is Version.V1 and isinstance(dtype, dtypes.Enum):
        return dtypes.Enum()  # type: ignore[call-arg]
    return dtype


def supertype(dtypes_: Iterable[DType], version: Version) -> DType:
    """The dtype of values of `dtypes_` together, as `infer_dtype` would infer it."""
    dtypes = version.dtypes
    found: list[DType] = []
    for dtype in dtypes_:
        if not isinstance(dtype, dtypes.Unknown) and dtype not in found:
            found.append(dtype)
    if not found:
        return dtypes.Unknown()
    if len(found) == 1:
        return found[0]
    if all(dtype in {dtypes.Int64(), dtypes.Float64()} for dtype in found):
        return dtypes.Float64()
    # Nested dtypes differ when e.g. one has an empty list, i.e. a `List(Unknown)`.
    if all(isinstance(dtype, dtypes.List) for dtype in found):
        return dtypes.List(supertype((dtype.inner for dtype in found), version))  # type: ignore[attr-defined]
    structs = [dtype for dtype in found if isinstance(dtype, dtypes.Struct)]
    names = [field.name for field in structs[0].fields] if structs else None
    if len(structs) == len(found) and all(
        [field.name for field in dtype.fields] == names for dtype in structs
    ):
        return dtypes.Struct(
            {
                name: supertype(
                    (_as_instance(dtype.fields[i].dtype) for dtype in structs), version
                )
                for i, name in enumerate(names or ())
            }
        )
    return dtypes.Unknown()


_ROOT_KINDS = {"COL", "ALL", "EXCLUDE", "NTH", "SELECTOR"}
_SET_OPS = {"__and__", "__or__", "__sub__", "__xor__"}
_REFLECTED = {
    "__radd__": "__add__",
    "__rsub__": "__sub__",
    "__rmul__": "__mul__",
    "__rtruediv__": "__truediv__",
    "__rfloordiv__": "__floordiv__",
    "__rmod__": "__mod__",
    "__rpow__": "__pow__",
    "__rand__": "__and__",
    "__ror__": "__or__",
    "__rxor__": "__xor__",
}
_COMPARISONS = {"__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__"}

# Methods whose result dtype doesn't depend on the input's.
_FIXED: dict[str, str] = {
    **dict.fromkeys(
        (
            "count",
            "n_unique",
            "null_count",
            "len",
            "cum_count",
            "str.len_chars",
            "list.len",
            "dt.year",
            "dt.month",
            "dt.day",
            "dt.hour",
            "dt.minute",
            "dt.second",
            "dt.millisecond",
            "dt.microsecond",
            "dt.nanosecond",
            "dt.ordinal_day",
            "dt.weekday",
            "dt.total_minutes",
            "dt.total_seconds",
            "dt.total_milliseconds",
            "dt.total_microseconds",
            "dt.total_nanoseconds",
            "dt.timestamp",
        ),
        "Int64",
    ),
    **dict.fromkeys(
        (
            "any",
            "all",
            "is_null",
            "is_nan",
            "is_finite",
            "is_in",
            "is_between",
            "is_duplicated",
            "is_unique",
            "is_first_distinct",
            "is_last_distinct",
            "str.contains",
            "str.starts_with",
            "str.ends_with",
            "list.contains",
            "all_horizontal",
            "any_horizontal",
            *_COMPARISONS,
        ),
        "Boolean",
    ),
    **dict.fromkeys(
        (
            "mean",
            "median",
            "std",
            "var",
            "skew",
            "kurtosis",
            "quantile",
            "approx_quantile",
            "sqrt",
            "exp",
            "log",
            "sin",
            "cos",
            "ewm_mean",
            "rolling_mean",
            "rolling_std",
            "rolling_var",
            "corr",
            "cov",
            "list.mean",
            "list.median",
            "mean_horizontal",
            "_is_close_float_promote",
        ),
        "Float64",
    ),
    **dict.fromkeys(
        (
            "str.to_lowercase",
            "str.to_uppercase",
            "str.to_titlecase",
            "str.strip_chars",
            "str.strip_chars_start",
            "str.strip_chars_end",
            "str.slice",
            "str.replace",
            "str.replace_all",
            "str.pad_start",
            "str.pad_end",
            "str.zfill",
            "dt.to_string",
            "cat.get_categories",
            "concat_str",
        ),
        "String",
    ),
    "str.to_date": "Date",
    "dt.date": "Date",
    "str.to_time": "Time",
}

# Methods whose result has the input's dtype.
_SAME = {
    "alias",
    "name.keep",
    "name.map",
    "name.prefix",
    "name.suffix",
    "name.to_lowercase",
    "name.to_uppercase",
    "over",
    "filter",
    "drop_nulls",
    "unique",
    "mode",
    "min",
    "max",
    "first",
    "last",
    "any_value",
    "shift",
    "cum_min",
    "cum_max",
    "list.sort",
    "list.unique",
    "dt.truncate",
    "dt.offset_by",
}


_BINARY = {
    "__add__",
    "__sub__",
    "__mul__",
    "__truediv__",
    "__floordiv__",
    "__mod__",
    "__pow__",
    "__and__",
    "__or__",
    "__xor__",
    "__neg__",
    "__invert__",
}

# Methods with a rule in `Inference._method`, see `apply_dtype_rules`.
RULE_NAMES = frozenset(
    {
        *_FIXED,
        *_SAME,
        *_BINARY,
        *_REFLECTED,
        "cast",
        "sum",
        "cum_sum",
        "cum_prod",
        "rolling_sum",
        "floor",
        "ceil",
        "abs",
        "round",
        "rank",
        "bin_intervals",
        "fill_null",
        "fill_nan",
        "clip",
        "clip_lower",
        "clip_upper",
        "diff",
        "replace_strict",
        "list.sum",
        "list.get",
        "list.min",
        "list.max",
        "str.split",
        "str.to_datetime",
        "dt.replace_time_zone",
        "dt.convert_time_zone",
        "struct.field",
    }
)

# Methods whose rule doesn't depend on the input's dtype.
INPUT_INDEPENDENT = frozenset({*_FIXED, "cast", "bin_intervals"})

# The arguments of Series methods whose dtypes the rules combine with the input's
# (in expressions, the node's `exprs`). Binary operators combine `other`.
SERIES_OPERANDS: dict[str, tuple[str, ...]] = {
    "fill_null": ("value",),
    "fill_nan": ("value",),
    "clip": ("lower_bound", "upper_bound"),
    "clip_lower": ("lower_bound",),
    "clip_upper": ("upper_bound",),
    "replace_strict": ("default",),
}


class _Node(NamedTuple):
    name: str
    kwargs: Mapping[str, Any]


class Inference:
    """Works out the dtypes of expressions evaluated on `frame` (eager or lazy)."""

    def __init__(
        self,
        version: Version,
        frame: Any = None,
        schema: Mapping[str, DType] | None = None,
    ) -> None:
        self.frame = frame
        self.schema = schema or {}
        self.version = version
        self.dtypes = version.dtypes
        self._unknown = self.dtypes.Unknown()

    def expr(self, expr: DictExpr, exclude: Sequence[str] = ()) -> list[DType]:
        """The dtype of each column `expr` outputs."""
        names, _ = evaluate_output_names_and_aliases(expr, self.frame, exclude)
        if (metadata := expr._opt_metadata) is None:
            return [self._unknown] * len(names)  # e.g. built by Narwhals internally
        nodes = list(metadata.iter_nodes_reversed())[::-1]
        root, *rest = nodes
        if root.kind.name in _ROOT_KINDS:
            dtypes = [self.schema.get(name, self._unknown) for name in names]
            # Selector set operations only change which columns are selected.
            while rest and rest[0].allow_multi_output and rest[0].name in _SET_OPS:
                rest = rest[1:]
        else:
            dtypes = self._root(root)
        for node in rest:
            args = [self._arg(arg, node.str_as_lit) for arg in node.exprs]
            dtypes = [self._method(node, dtype, args) for dtype in dtypes]
        return dtypes

    def _arg(self, arg: Any, str_as_lit: bool) -> list[DType]:  # noqa: FBT001
        if isinstance(arg, str):
            if str_as_lit:
                return [self.dtypes.String()]
            return [self.schema.get(arg, self._unknown)]
        namespace = self.frame.__narwhals_namespace__()
        if hasattr(arg, "_nodes"):
            return self.expr(arg._to_compliant_expr(namespace))
        if is_narwhals_series(arg):
            return [arg._compliant_series.dtype]
        if is_numpy_array_1d(arg):
            return [namespace._series.from_numpy(arg, context=namespace).dtype]
        return [self._literal(arg)]

    def _literal(self, value: Any) -> DType:
        if value is None:
            return self._unknown
        return _dtype_of_value(value, self.version)

    def _root(self, node: Any) -> list[DType]:  # noqa: PLR0911
        name, kwargs = node.name, node.kwargs
        if name == "lit":
            if (dtype := kwargs["dtype"]) is not None:
                return [value_dtype(dtype, self.version)]
            return [self._literal(kwargs["value"])]
        if name == "len":
            return [self.dtypes.Int64()]
        if name == "_expr._from_series":
            return [kwargs["series"].dtype]
        args = [dtype for arg in node.exprs for dtype in self._arg(arg, node.str_as_lit)]
        if name == "struct":
            namespace = self.frame.__narwhals_namespace__()
            fields = [
                alias
                for arg in node.exprs
                for alias in evaluate_output_names_and_aliases(
                    self._compile(arg, namespace), self.frame, ()
                )[1]
            ]
            return [self.dtypes.Struct(dict(zip(fields, args, strict=True)))]
        if name == "list":
            return [self.dtypes.List(supertype(args, self.version))]
        if name == "when_then":
            return [supertype(args[1:], self.version)]
        if name == "sum_horizontal":
            return [self._sum(supertype(map(self._sum, args), self.version))]
        if name in {"min_horizontal", "max_horizontal", "coalesce"}:
            return [supertype(args, self.version)]
        return [self._method(node, self._unknown, [[dtype] for dtype in args])]

    def _compile(self, arg: Any, namespace: Any) -> Any:
        if isinstance(arg, str):
            return namespace.col(arg)
        return arg._to_compliant_expr(namespace)

    def _sum(self, dtype: DType) -> DType:
        dtypes = self.dtypes
        if isinstance(dtype, (dtypes.Boolean, dtypes.Int64)):
            return dtypes.Int64()
        return dtype

    def _method(  # noqa: C901, PLR0911, PLR0912
        self, node: Any, dtype: DType, args: list[list[DType]]
    ) -> DType:
        name, kwargs, dtypes = node.name, node.kwargs, self.dtypes
        if (fixed := _FIXED.get(name)) is not None:
            return getattr(dtypes, fixed)()
        if name in _SAME:
            return dtype
        other = supertype((dtype for arg in args for dtype in arg), self.version)
        if name == "cast":
            return value_dtype(kwargs["dtype"], self.version)
        if name in {"sum", "cum_sum", "cum_prod", "rolling_sum", "list.sum"}:
            inner = self._inner(dtype) if name == "list.sum" else dtype
            return self._sum(inner)
        if name in {"list.get", "list.min", "list.max"}:
            return self._inner(dtype)
        if name in {"floor", "ceil"}:
            return dtypes.Int64() if dtype.is_numeric() else self._unknown
        if name in {"abs", "__neg__"}:
            return self._sum(dtype)
        if name == "round":
            return dtype if dtype.is_float() or dtype.is_integer() else self._unknown
        if name == "rank":
            average = kwargs["method"] == "average"
            return dtypes.Float64() if average else dtypes.Int64()
        if name == "bin_intervals":
            labels = kwargs["labels"]
            bins = dtypes.Int64() if labels is False else dtypes.Enum(labels)
            return value_dtype(bins, self.version)
        if name in {"fill_null", "clip", "clip_lower", "clip_upper"}:
            if name == "fill_null" and kwargs["strategy"] is not None:
                return dtype
            return supertype((dtype, other), self.version)
        if name == "fill_nan":
            return supertype((dtype, other), self.version)
        if name == "diff":
            if isinstance(dtype, (dtypes.Datetime, dtypes.Date)):
                return dtypes.Duration()
            return self._sum(dtype)
        if name == "__invert__":
            return dtype if isinstance(dtype, dtypes.Boolean) else self._sum(dtype)
        if name in _REFLECTED:
            return self._binary(_REFLECTED[name], other, dtype)
        if name.startswith("__"):
            return self._binary(name, dtype, other)
        if name == "replace_strict":
            if (return_dtype := kwargs["return_dtype"]) is not None:
                return value_dtype(return_dtype, self.version)
            new = [self._literal(value) for value in kwargs["new"]]
            return supertype((*new, other), self.version)
        if name == "str.split":
            return dtypes.List(dtypes.String())
        if name == "str.to_datetime":
            # Without a format, as in Polars, the dtype is time zone naive, but values
            # with UTC offsets are converted to UTC.
            format = kwargs["format"] or ""
            return dtypes.Datetime("us", "UTC" if "%z" in format else None)
        if name in {"dt.replace_time_zone", "dt.convert_time_zone"}:
            return dtypes.Datetime("us", kwargs["time_zone"])
        if name == "struct.field":
            fields = cast("Any", dtype).fields if isinstance(dtype, dtypes.Struct) else ()
            for field in fields:
                if field.name == kwargs["name"]:
                    return _as_instance(field.dtype)
            return self._unknown
        return self._unknown

    def _inner(self, dtype: DType) -> DType:
        if isinstance(dtype, self.dtypes.List):
            return _as_instance(cast("Any", dtype).inner)
        return self._unknown

    def _binary(  # noqa: C901, PLR0911, PLR0912
        self, name: str, left: DType, right: DType
    ) -> DType:
        dtypes = self.dtypes
        if isinstance(left, dtypes.Unknown) or isinstance(right, dtypes.Unknown):
            return self._unknown
        if name in {"__and__", "__or__", "__xor__"}:
            if isinstance(left, dtypes.Boolean) and isinstance(right, dtypes.Boolean):
                return left
            integer = (dtypes.Int64, dtypes.Boolean)
            if isinstance(left, integer) and isinstance(right, integer):
                return dtypes.Int64()
            return self._unknown
        temporal = (dtypes.Datetime, dtypes.Date)
        if isinstance(left, temporal) and isinstance(right, temporal):
            return dtypes.Duration() if name == "__sub__" else self._unknown
        if isinstance(left, temporal) and isinstance(right, dtypes.Duration):
            return left if name in {"__add__", "__sub__"} else self._unknown
        if isinstance(left, dtypes.Duration):
            if isinstance(right, temporal):
                return right if name == "__add__" else self._unknown
            if isinstance(right, dtypes.Duration):
                if name in {"__add__", "__sub__", "__mod__"}:
                    return left
                if name == "__truediv__":
                    return dtypes.Float64()
                return dtypes.Int64() if name == "__floordiv__" else self._unknown
            if right.is_numeric():
                return (
                    left
                    if name in {"__mul__", "__truediv__", "__floordiv__"}
                    else self._unknown
                )
        if isinstance(right, dtypes.Duration) and left.is_numeric():
            return right if name == "__mul__" else self._unknown
        if isinstance(left, dtypes.String) and isinstance(right, dtypes.String):
            return left if name == "__add__" else self._unknown
        numeric = (dtypes.Int64, dtypes.Float64, dtypes.Boolean)
        if not (isinstance(left, numeric) and isinstance(right, numeric)):
            return self._unknown
        if name == "__truediv__":
            return dtypes.Float64()
        if dtypes.Float64() in {left, right}:
            return dtypes.Float64()
        return dtypes.Int64()


def frame_dtypes(
    exprs: Iterable[DictExpr],
    frame: Any,
    schema: Mapping[str, DType],
    exclude: Sequence[str] = (),
) -> list[DType]:
    inference = Inference(frame._version, frame, schema)
    return [dtype for expr in exprs for dtype in inference.expr(expr, exclude)]


def method_dtype(
    name: str,
    dtype: DType,
    kwargs: Mapping[str, Any],
    operands: Iterable[DType],
    version: Version,
) -> DType:
    """The dtype of method `name`'s result on a Series of `dtype`."""
    args = [[operand] for operand in operands]
    return Inference(version)._method(_Node(name, kwargs), dtype, args)


# --- Operations ----------------------------------------------------------------------


def aliases(exprs: Iterable[Any], frame: Any, exclude: Sequence[str] = ()) -> list[str]:
    # Evaluated against the lazy input: dtype selectors use its schema.
    return [
        alias
        for expr in exprs
        for alias in evaluate_output_names_and_aliases(expr, frame, exclude)[1]
    ]


def join_names(
    left: Sequence[str],
    right: Sequence[str],
    *,
    exclude_right: Collection[str],
    suffix: str,
) -> dict[str, str]:
    """Right column names to output names, as `DictDataFrame._join_output_names`."""
    left_set = set(left)
    right_names = {
        name: f"{name}{suffix}" if name in left_set else name
        for name in right
        if name not in exclude_right
    }
    check_column_names_are_unique([*left, *right_names.values()])
    return right_names


def op_dtypes(  # noqa: C901, PLR0911, PLR0912, PLR0914
    name: str,
    args: Sequence[Any],
    kwargs: Mapping[str, Any],
    *,
    frame: Any,
    schemas: Sequence[Mapping[str, DType]],
    names: Sequence[str],
) -> list[DType]:
    """The dtypes of the `names` which operation `name` outputs.

    `frame` is its (first) input, eager or lazy, with the schema `schemas[0]`, and
    `schemas` are the schemas of all its inputs.
    """
    version: Version = frame._version
    schema = schemas[0]
    if name in {"select", "aggregate"}:
        return frame_dtypes(args, frame, schema)
    if name == "with_columns":
        result = dict(schema)
        new = aliases(args, frame)
        result.update(zip(new, frame_dtypes(args, frame, schema), strict=True))
        return [result[column] for column in names]
    if name == "group_by":
        keys, aggs = kwargs["keys"], kwargs["aggs"]
        key_names = [key for key in keys if isinstance(key, str)]
        key_exprs = [key for key in keys if not isinstance(key, str)]
        output_keys = [*key_names, *aliases(key_exprs, frame)]
        return [
            *(schema[key] for key in key_names),
            *frame_dtypes(key_exprs, frame, schema),
            *frame_dtypes(aggs, frame, schema, exclude=[*key_names, *output_keys]),
        ]
    if name == "cast":
        casts: Mapping[str, IntoDType] = args[0]
        return [
            value_dtype(casts[column], version) if column in casts else schema[column]
            for column in names
        ]
    if name == "explode":
        unknown = version.dtypes.Unknown()
        return [
            getattr(schema[column], "inner", unknown)
            if column in args[0]
            else schema[column]
            for column in names
        ]
    if name == "rename":
        inverse = {new: old for old, new in args[0].items()}
        return [schema[inverse.get(column, column)] for column in names]
    if name == "with_row_index":
        return [version.dtypes.Int64(), *schema.values()]
    if name == "unpivot":
        *index, _, _ = names
        on = args[0] if args[0] is not None else [c for c in schema if c not in index]
        value = supertype((schema[column] for column in on), version)
        return [*(schema[c] for c in index), version.dtypes.String(), value]
    if name in {"join", "join_asof"}:
        if kwargs.get("how") in {"semi", "anti"}:
            return list(schema.values())
        right = schemas[1]
        left = list(schema)
        if name == "join_asof":
            exclude = asof_excluded_right(
                kwargs["left_on"], kwargs["right_on"], kwargs["by_right"]
            )
        else:
            how = kwargs["how"]
            exclude = set(kwargs["right_on"]) if how in {"inner", "left"} else set()
        right_names = join_names(
            left, list(right), exclude_right=exclude, suffix=kwargs["suffix"]
        )
        return [*schema.values(), *(right[column] for column in right_names)]
    if name == "concat":
        if kwargs["how"] == "horizontal":
            return [dtype for child in schemas for dtype in child.values()]
        return [
            supertype((child[c] for child in schemas if c in child), version)
            for c in names
        ]
    # Operations which keep (some of) their input's columns as they are.
    return [schema[column] for column in names]
