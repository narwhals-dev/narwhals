# Schema inference from row dictionaries

When you call [`DataFrame.from_dicts`][narwhals.dataframe.DataFrame.from_dicts]
without a schema, the backend decides which keys become columns. A missing key
in a row is not the same as a column that was never inferred.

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

pandas sees the new key because it looks at all rows. PyArrow infers column names
from the first row, so it can omit `quality_flag` without an error. Polars inspects
the first 100 rows by default; in Polars 2.2, the unexpected key in row 101 raises
`ComputeError`.

Pass an explicit `schema` when downstream code expects the same columns across
backends. Here, all three backends keep `quality_flag`, with missing values for
the first 100 rows and `"review"` for the last row:

```python exec="yes" source="above" session="schema_inference"
schema = {"id": nw.Int64(), "quality_flag": nw.String()}

for backend in ("pandas", "pyarrow", "polars"):
    frame = nw.DataFrame.from_dicts(rows, schema=schema, backend=backend)
    flags = frame["quality_flag"]
    assert flags.is_null().sum() == 100
    assert flags[-1] == "review"
```
