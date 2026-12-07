# Schema inference from row dictionaries

When you call [`DataFrame.from_dicts`][narwhals.dataframe.DataFrame.from_dicts]
without a schema, the backend decides which keys become columns. For an inferred
column, rows missing that key get null. If a key is never seen during inference,
it does not become a column.

For example, suppose the first 100 records contain only an `id` and the next
record adds a `quality_flag`:

```python exec="yes" source="above" result="text" session="schema_inference"
import narwhals as nw
from polars.exceptions import ComputeError

rows = [{"id": i} for i in range(100)]
rows.append({"id": 100, "quality_flag": "review"})

for backend in ("pandas", "pyarrow", "polars"):
    try:
        frame = nw.DataFrame.from_dicts(rows, backend=backend)
    except ComputeError as exc:
        print(backend, type(exc).__name__)
    else:
        print(backend, frame.columns)
```

pandas sees the new key because it looks at all rows. PyArrow takes column names
from the first row only, so it silently drops `quality_flag`. Polars infers from
the first 100 rows by default. Before Polars 2.2, this example also silently drops
`quality_flag`; starting with Polars 2.2, it raises `ComputeError`.

Pass an explicit `schema` when downstream code expects the same columns across
backends. All three backends then keep `quality_flag` and its final value,
`"review"`. The null counts can differ: with default pandas settings before
3.0, casting to `String` turns the first 100 missing values into the string
`"nan"` rather than keeping them null.

```python exec="yes" source="above" result="text" session="schema_inference"
schema = {"id": nw.Int64(), "quality_flag": nw.String()}

for backend in ("pandas", "pyarrow", "polars"):
    frame = nw.DataFrame.from_dicts(rows, schema=schema, backend=backend)
    print(backend, frame.columns, frame["quality_flag"].null_count())
```
