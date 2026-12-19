# Contributing

Thank you for your interest in contributing to Narwhals! Any kind of improvement is welcome!

## **TLDR**

If you've got experience with open source contributions, the following instructions might suffice:

- Install [uv](https://docs.astral.sh/uv/getting-started/installation/) (required).
- Clone repo: `git clone git@github.com:narwhals-dev/narwhals.git narwhals-dev`
- `cd narwhals-dev/`
- `git remote rename origin upstream`
- `git remote add origin <your fork goes here>`
- `uv sync --group local-dev` (creates `.venv` and installs project + dev deps)
- Install prek as a git hook: `uv run prek install`
- To run tests: `uv run pytest`
- To run ruff formatting and linting: `make lint`
- To run all pre-commit checks (which include ruff): `uv run prek run --all-files`
- To run static typing checks: `make typing`

For more detailed and beginner-friendly instructions, see below!

## 0. Prerequisites

Narwhals uses [uv](https://docs.astral.sh/uv/) as its package and environment manager. You must have `uv` installed to follow the rest of this guide. The Makefile targets, dependency groups, and lockfile (`uv.lock`) all assume `uv` is present.

To install `uv`, follow the official instructions at [uv installation](https://docs.astral.sh/uv/getting-started/installation/). If you already have `uv`, keep it up-to-date with:

```terminal
uv self update
```

### Dependency management with uv

A few useful `uv` workflows when contributing:

- `uv add --group local-dev <package>` — add a dependency to a group (e.g. `local-dev`)
- `uv add --optional dask <package>` — add a dependency to an extra (e.g. `dask`)
- `uv remove <package>` — remove a dependency (with `--group`/`--optional` as appropriate)
- `uv lock` — refresh the lockfile without changing pins
- `uv lock --upgrade` — upgrade everything

After editing `pyproject.toml` (or `uv.lock`) manually, the right order to refresh things is `uv lock` then `uv sync` (the `uv add`/`uv remove` commands above already do both for you).

All of these update `pyproject.toml` and `uv.lock`. Commit both files together when changing dependencies.

See also the relevant `uv` docs: [`uv sync`](https://docs.astral.sh/uv/reference/cli/#uv-sync), [`uv lock`](https://docs.astral.sh/uv/reference/cli/#uv-lock), [syncing the environment](https://docs.astral.sh/uv/concepts/projects/sync/#syncing-the-environment), and [upgrading locked versions](https://docs.astral.sh/uv/concepts/projects/sync/#upgrading-locked-package-versions).

### Optional: Java for PySpark tests

If you want to run PySpark-related tests, you'll also need to have Java installed. Refer to the [Spark documentation](https://spark.apache.org/docs/latest/#downloading) for more information. As an alternative to a system-wide install, `conda` / `pixi` / `mamba` users can pull a compatible JDK from conda-forge ([`openjdk`](https://anaconda.org/conda-forge/openjdk)).

## 1. Setting up your dev environment

You can contribute to Narwhals in your local development environment, using `uv`, git and your editor of choice.
You can also contribute to Narwhals using [Github Codespaces](https://docs.github.com/en/codespaces/overview) - a development environment that's hosted in the cloud.
This way you can easily start to work from your browser without installing git and cloning the repo.

Once your environment is set up, the rest of the workflow is the same for everyone, please follow the
[Working on your issue](#2-working-on-your-issue) through [Pull requests](#6-pull-requests) sections.

### a. Local development

#### 1. Make sure you have git on your machine and a GitHub account

Open your terminal and run the following command:

```bash
git --version
```

If the output looks like `git version 2.34.1` and you have a personal account on GitHub - you're good to go to the next step.
If the terminal output informs about `command not found` you need to [install git](https://docs.github.com/en/get-started/quickstart/set-up-git).

If you're new to GitHub, you'll need to create an account on [GitHub.com](https://github.com/) and verify your email address.

You should also [check for existing SSH keys](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/checking-for-existing-ssh-keys) and
[generate and add a new SSH key](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/generating-a-new-ssh-key-and-adding-it-to-the-ssh-agent)
if you don't have one already.

#### 2. Fork the repository

Go to the [main project page](https://github.com/narwhals-dev/narwhals).
Fork the repository by clicking on the fork button. You can find it in the right corner on the top of the page.

#### 3. Clone the repository

Go to the forked repository on your GitHub account - you'll find it on your account in the tab Repositories.
Click on the green `Code` button and then click the `Copy url to clipboard` icon.
Open a terminal, choose the directory where you would like to have Narwhals repository and run the following git command:

```bash
git clone <url you just copied>
```

for example:

```bash
git clone git@github.com:YOUR-GITHUB-USERNAME/narwhals.git narwhals-dev
```

You should then navigate to the folder you just created:

```bash
cd narwhals-dev
```

#### 4. Add the `upstream` remote and fetch from it

```bash
git remote add upstream git@github.com:narwhals-dev/narwhals.git
git fetch upstream
```

Check to see the remote has been added with `git remote -v`, you should see something like this:

```bash
git remote -v
origin   git@github.com:YOUR-GITHUB-USERNAME/narwhals.git (fetch)
origin   git@github.com:YOUR-GITHUB-USERNAME/narwhals.git (push)
upstream git@github.com:narwhals-dev/narwhals.git (fetch)
upstream git@github.com:narwhals-dev/narwhals.git (push)
```

where `YOUR-GITHUB-USERNAME` will be your GitHub user name.

#### 5. Setting up your environment

With `uv` already installed (see [Prerequisites](#0-prerequisites)), set up the project by running:

```terminal
uv sync --group local-dev
```

This creates a `.venv` and installs the project together with the `local-dev` [dependency group](https://docs.astral.sh/uv/concepts/projects/dependencies/#dependency-groups) (fast-ish core libraries and dev dependencies). The `--group local-dev` flag is what pulls in the dev dependencies: a bare `uv sync` would only install the project and its required dependencies.

If you also want to test other libraries like Dask and PySpark, add their extras:

```terminal
uv sync --group local-dev --extra dask --extra pyspark
```

You don't need to pin a Python version manually: `uv` will pick a compatible interpreter (downloading one if needed) based on `pyproject.toml`. If you want a specific version, pass `--python 3.12` (or similar) to `uv sync`.

You then have two options to run commands inside the project environment:

- **Recommended:** prefix commands with `uv run` (e.g. `uv run pytest`). `uv` will re-sync the environment if needed.
- Activate the venv (`. .venv/bin/activate` on Linux/macOS, `.\.venv\Scripts\activate` on Windows) and run commands directly (e.g. `pytest`).

The pre commit tool ([`prek`](https://prek.j178.dev/)) is installed as part of the `local-dev` dependency group.
Run `uv run prek install` to install prek as a git hook.

This will automatically format and lint your code before each commit, and it will block the commit if any issues are found.

Static typing is run separately from `prek` pre commit hooks, as it's quite slow. Assuming you followed all the instructions above, you can run it with `make typing` (which itself invokes `uv run --group typing ...` under the hood).

### b. Codespaces

Codespaces is a great way to work on Narwhals without the need of configuring your local development environment.
Every GitHub.com user has a monthly quota of free use of GitHub Codespaces, and you can start working in a codespace without providing any payment details.
You'll be informed per email if you'll be close to using 100% of included services.
To learn more about it visit [GitHub Docs](https://docs.github.com/en/codespaces/overview)

#### 1. Make sure you have GitHub account

If you're new to GitHub, you'll need to create an account on [GitHub.com](https://github.com/) and verify your email address.

#### 2. Fork the repository

Go to the [main project page](https://github.com/narwhals-dev/narwhals).
Fork the repository by clicking on the fork button. You can find it in the right corner on the top of the page.

#### 3. Create codespace

Go to the forked repository on your GitHub account - you'll find it on your account in the tab Repositories.
Click on the green `Code` button and navigate to the `Codespaces` tab.
Click on the green button `Create codespace on main` - it will open a browser version of VSCode,
with the complete repository and git installed. If `uv` is not installed already, install it via the [uv installation instructions](https://docs.astral.sh/uv/getting-started/installation/) before continuing.
You can now proceed with [5. Setting up your environment](#5-setting-up-your-environment) from the local development steps above.

## 2. Working on your issue

Create a new git branch from the `main` branch in your local repository.
Note that your work cannot be merged if the tests below fail.
If you add code that should be tested, please add tests.

## 3. Running tests

- To run tests: `uv run pytest`. To check coverage: `uv run pytest --cov=src`
- To run tests on the doctests, use `uv run pytest src --doctest-modules`
- To run unit tests and doctests at the same time, run `uv run pytest src tests --cov=src --doctest-modules`
- To run tests multiprocessed, you may also want to use [pytest-xdist](https://github.com/pytest-dev/pytest-xdist) (optional)
- To choose which backends to run tests with, you can use the `--constructors` flag:
  - To only run tests for pandas, Polars, and PyArrow, use `uv run pytest --constructors="pandas,pyarrow,polars[eager]"`
  - To run tests for all CPU constructors, use `uv run --extra modin --extra pyspark pytest --all-cpu-constructors`
  - By default, tests run for `pandas,pandas[pyarrow],polars[eager],pyarrow,duckdb,sqlframe,ibis`. You can override this with the `NARWHALS_DEFAULT_CONSTRUCTORS` environment variable.
  - To run tests using `cudf.pandas`, run `NARWHALS_DEFAULT_CONSTRUCTORS=pandas uv run --extra cudf --module cudf.pandas --module pytest`
  - To run tests using `polars[gpu]`, run `NARWHALS_POLARS_GPU=1 uv run pytest --constructors="polars[lazy]"`
- To run all test with coverage, use `make test-full-coverage`

Tip: passing extras (`--extra <name>`) or groups (`--group <name>`) to `uv run` will transparently sync the environment to include those dependencies before running the command.

See also [Test Failure Patterns](#test-failure-patterns) in Rules and conventions for the conventions we use to mark xfail/skipif/raises tests.

### Static typing

We run `mypy`, `pyright`, and `pyrefly` in CI. All of them are included in `--group typing` and are installed as needed when running `make typing`.

Run them with:

```console
make typing
```

to verify type completeness / correctness.

Note that:

- In `_pandas_like`, we type all native objects as if they are pandas ones, though
  in reality this package is shared between pandas, Modin, and cuDF.
- In `_spark_like`, we type all native objects as if they are SQLFrame ones, though
  in reality this package is shared between SQLFrame and PySpark.

## 4. Writing the doc(strings)

If you are adding a new feature or changing an existing one, you should also update the documentation and the docstrings
to reflect the changes.

Writing the docstring in Narwhals is not an exact science, but we have some high level guidelines (if in doubt just ask us in the PR):

- The examples should be clear and to the point.
- The examples should import _one_ dataframe library, create a dataframe and exemplify the Narwhals functionality.
- We strive for balancing the use of different backend across all our docstrings examples.
- There are exceptions to the above rules!

Here an example of a docstring:

```python
>>> import pyarrow as pa
>>> import narwhals as nw
>>> df_native = pa.table({"foo": [1, 2], "bar": [6.0, 7.0]})
>>> df = nw.from_native(df_native)
>>> df.estimated_size()
32
```

Full discussion at [narwhals#1943](https://github.com/narwhals-dev/narwhals/issues/1943).

## 5. Building the docs

To serve the docs locally, run:

```terminal
make docs-serve
```

and then open the link provided in a browser.

The docs should refresh when you make changes. If they don't, press `ctrl+C`, and then run:

```terminal
make docs-clean-serve
```

which rebuilds everything from a clean state (via `make docs-build`) before serving.

### Where a new page goes

The docs follow [Diátaxis](https://diataxis.fr/), and the nav in `zensical.toml` has one
group per quadrant: tutorial (`docs/basics/`), how-to guides (`docs/how-to/`), concepts
(`docs/concepts/`), and reference (`docs/api-reference/`, generated from docstrings).

Two rules:

- A `session="..."` name must be unique per page: `markdown_exec` shares those globals
  across the whole build. Enforced by the `check-docs-sessions` hook.
- Moving a page changes its URL, and some URLs are linked from released versions of
  Narwhals. Map the old path to the new one under `redirect_maps` in `zensical.toml`.

## 6. Pull requests

When you have resolved your issue, [open a pull request](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/creating-a-pull-request-from-a-fork) in the Narwhals repository.

Please adhere to the following guidelines:

1. Start your pull request title with a [conventional commit](https://www.conventionalcommits.org/) tag. This helps us add your contribution to the right section of the changelog. We use "Type" from the [Angular convention](https://github.com/angular/angular/blob/22b96b9/CONTRIBUTING.md#type).
   **TLDR**: The PR title should start with any of these abbreviations:
   `build`, `chore`, `ci`, `depr`, `docs`, `feat`, `fix`, `perf`, `refactor`, `release`, `test`.
   Add a `!`at the end, if it is a breaking change. For example `refactor!`.
2. This text will end up in the [changelog](https://github.com/narwhals-dev/narwhals/releases).
3. Please follow the instructions in the pull request form and submit.

## How it works

If Narwhals looks like underwater unicorn magic to you, then please read
[how it works](https://narwhals-dev.github.io/narwhals/how_it_works/).

## Rules and conventions

These are non-negotiable and the most common source of review comments.

- **Zero dependencies.** Narwhals must never add a runtime dependency. It only uses what the user
  passes in.
- **Never import anything for `isinstance` checks.** Use the functions in [src/narwhals/dependencies.py](src/narwhals/dependencies.py)
  (e.g. `is_pandas_dataframe`). See the [Import section](#imports) below.
- **Never iterate over rows.** Assume infinite rows. Column iteration is acceptable. See the [Dataframe considerations](#general-dataframe-considerations) below.
- **Never modify user input data.** Especially with pandas: no inplace operations on user-provided objects.
- **100% branch coverage** is enforced by the full-coverage CI job. When a branch is genuinely
  unreachable (e.g. gated on an unsupported backend version), mark it `# pragma: no cover` with a one-line reason.
- **Breaking changes never land in `narwhals.stable.v1` or `narwhals.stable.v2`.** New public APIs
  land in the main `narwhals` namespace and graduate into the next stable version. See
  [docs/backcompat.md](docs/backcompat.md), and add an entry to its `main` vs `stable.*` diff when the namespaces diverge.

### General dataframe considerations

In general we assume that dataframes are used to store and process columnar data. Therefore:

- Iterating over rows in Python is never allowed. Assume that there's an infinite number of rows.
- Iterating over columns is acceptable (though native APIs that do the iteration in a low-level language are preferred if possible!).

### Backend-specific considerations

- pandas:
  - Don't use `apply` or `map`. The only place we currently use `apply` is in `group_by` for operations
    which the pandas API just doesn't support, and even then, it's accompanied by a big warning.
  - Don't use inplace methods, unless you're creating a new object and are sure it's safe to modify
    it. In particular, you should never ever modify the user's input data.
  - Please remember that `assign`, `drop`, `reset_index`, and `rename`, though seemingly harmless, make
    full copies of the input data.
    - Instead of `assign`, prefer using `with_columns` at the compliant level.
    - For `drop` and `reset_index`, use `inplace=True`, so long as you're only modifying a new object which
      you created. Again, you should never modify user input. This may need updating if/when it's
      deprecated/removed, but please keep it for older pandas versions
      https://github.com/pandas-dev/pandas/pull/51466/files.
    - Instead of `rename`, prefer `alias` at the compliant level.
  - pandas supports any hashable object as a column name, whereas other libraries tend to only support
    strings. We tend to just type `: str` in places which accept column names, with the understanding
    that for pandas, other data types will silently work.
- Polars:
  - Never use `map_elements`.
- DuckDB / PySpark / anything lazy-only:
  - Never assume that your data is ordered in any pre-defined way.
  - Never materialise your data (only exception: `collect`).
  - Avoid calling the schema / column names unnecessarily.
- DuckDB, in addition to the above:
  - Use the Python API as much as possible, only falling
    back to SQL as the last resort for operations not yet supported
    in their Python API (e.g. `over`).
  - Use standard SQL constructs where possible instead of non-standard
    ones such as `GROUP BY ALL` or `EXCLUDE`.
- Dask:
  - Dask support is moving to the `narwhals-dask` plugin in `packages/narwhals-dask`.
    The built-in `src/narwhals/_dask` is frozen and only kept as a fallback during the
    deprecation period: make fixes and new features in the plugin only.

### Test Failure Patterns

We aim to use three standard patterns for handling test failures:

Note: While we're not currently totally consistent with these patterns, any efforts towards our aim are appreciated and welcome.

1. `request.applymarker(pytest.mark.xfail)`: Used for features that are planned but not yet supported.

   ```python
   def test_future_feature(request: pytest.FixtureRequest) -> None:
       request.applymarker(pytest.mark.xfail(reason="Not implemented"))
       # Test implementation for planned feature
   ```
2. `pytest.mark.skipif`: Used when there's a condition under which the test cannot run (e.g., unsupported pandas versions).

   ```python
   from packaging.version import Version as PkgVersion

   from tests.utils import PANDAS_VERSION

   @pytest.mark.skipif(PANDAS_VERSION < PkgVersion("2"), reason="requires pandas 2.0+")
   def test_version_dependent() -> None:
       # Test implementation
   ```
3. `pytest.raises`: Used for testing that code raises expected exceptions.

   ```python
   def test_invalid_input() -> None:
       with pytest.raises(ValueError, match="expected error message"):
           # Code that should raise the error
   ```

Give every skip/xfail a clear reason in its `reason` argument, not in a code comment, so it shows up in the test report.

#### Time-zone-aware test data

Build it with `constructor_with_tz` from [tests/utils.py](tests/utils.py), which skips the backends that cannot
hold the requested time zone:

```python
def test_offset_by_tz(constructor: Constructor) -> None:
    data = {"a": [datetime(2024, 1, 1, tzinfo=UTC), None]}
    df = nw.from_native(
        constructor_with_tz(constructor, data, time_zone="Asia/Kathmandu")
    )
```

Datetimes in `data` must be time-zone-aware. Aware datetimes compare as instants, so `assert_equal_data` does not
notice a wrong time zone: check the dtype's `time_zone` as well.

#### Nanosecond test data

Use `constructor_with_ns` from [tests/utils.py](tests/utils.py) to build timestamps from integer nanoseconds
since the Unix epoch (or `None` for nulls). Name the timestamp columns explicitly; other columns are unchanged.

```python
def test_nanosecond_values(constructor: Constructor) -> None:
    data = {"a": [1577836800123456789, None], "b": [0, 1]}
    df = nw.from_native(constructor_with_ns(constructor, data, columns=("a",)))
    assert df.collect_schema()["a"] == nw.Datetime("ns")
    result = maybe_collect(df)
    assert result["a"].drop_nulls().cast(nw.Int64).to_list() == [1577836800123456789]
```

The helper skips constructors that cannot preserve nanoseconds. Compare integer ticks rather than Python
datetimes, which only show microseconds. Drop nulls before casting: NumPy-backed pandas casts a null
`datetime64[ns]` to the minimum `Int64` value.

#### Hypothesis tests

We use Hypothesis to generate some random tests, to check for robustness.
To keep local test suite times down, not all of these run by default - you can
run them by passing the `--runslow` flag to PyTest (e.g. `uv run pytest --runslow`).

#### Testing Dask and Modin

To keep local development test times down, Dask and Modin are excluded from dev
dependencies, and their tests only run in CI. If you re-sync with their extras:

```terminal
uv sync --group local-dev --extra dask --extra modin
```

then their tests will run too.

#### Testing cuDF

We can't currently test in CI against cuDF, but you can test it manually in Kaggle using GPUs. Please follow this [Kaggle notebook](https://www.kaggle.com/code/marcogorelli/testing-cudf-in-narwhals) to run the tests.

### Imports

In Narwhals, we are very particular about imports. When it comes to importing
heavy third-party libraries (pandas, NumPy, Polars, etc...) please follow these rules:

- Never import anything to do `isinstance` checks. Instead, just use the functions
  in `narwhals.dependencies` (such as `is_pandas_dataframe`);
- If you need to import anything, do it in a place where you know that the import
  is definitely available. For example, NumPy is a required dependency of PyArrow,
  so it's OK to import NumPy to implement a PyArrow function - however, NumPy
  should never be imported to implement a Polars function. The only exception is
  for when there's simply no way around it by definition - for example, `Series.to_numpy`
  always requires NumPy to be installed.
- Don't place a third-party import at the top of a file. Instead, place it in the
  function where it's used, so that we minimise the chances of it being imported
  unnecessarily.

We're trying to be really lightweight and minimal-overhead, and
unnecessary imports can slow things down.

## AI-assisted contributions

We do not categorically reject AI-assisted contributions, but we ask for transparency and accountability.

The aim is to keep maintainer time focused on review quality, not on triaging machine-generated noise.

1. **Disclose AI usage in the PR description**: when opening a pull request, the template
   has a dedicated field that must be flagged to disclose whether or not the changes are
   AI assisted and which tools and models were used to achieve that.
   Disclosure is for transparency; it does not affect whether your PR is accepted.
2. **You are responsible for every line you submit, regardless of how it was produced**:
   the disclosure does not transfer responsibility to the tool.
   Before opening a PR, read through your diff and make sure you can explain and defend each change in review.
3. **Engage with review feedback**: we reserve the right to close, without extended discussion,
   pull requests where the author does not engage with reviewer comments.
   **This applies whether or not AI was used.**
4. **First-time contributors** are asked to keep at most one open pull request at a time, so
   reviewers can give it proper attention before you open the next one.
5. When interacting in issues, pull requests, discussion, discord, etc., **do not use LLMs to speak for you**,
   except for translation or grammar edits. Human-to-human communication is foundational to open source communities.

## Claiming issues

If you start working on an issue, it's usually a good idea to let others know about this
in order to avoid duplicating work.

Do:

- When you're about to start working on an issue, and have understood the requirements
  and have some idea of what a solution would involve, comment "I've started working on this".
- Push partial work (even if unfinished) to a branch, which you can open in "draft" state.
- If someone else has commented that they're working on an issue but hadn't made any public
  work for 1-2 weeks, it's usually OK to assume that they're no longer working on it.

Don't:

- Don't claim issues that you intend to work on at a later date. For example, if it's Monday and
  you see an issue that interests you and you would like to work on it on Sunday, then the
  correct time to write "I'm working on this" is on Sunday when you start working on it.
- Don't ask for permission to work on issues, or to be assigned them. You have permission, we
  accept (and welcome!) contributions from everyone!

## Behaviour towards other contributors or maintainers

Above all else, please assume good intentions and go the extra mile to be super-extra-nice.

Some general guidelines:

- If in doubt, err on the side of being warm rather than being cold.
- If in doubt, put one extra positive emoji than one fewer one.
- Never delete or dismiss other maintainers' comments.
- Non-maintainers' comments should only be deleted if they are unambiguously spam
  (e.g. crypto adverts). In cases of rude or abusive behaviour, please contact the
  project author (`@MarcoGorelli`).
- Avoid escalating conflicts. People type harder than they speak, and online discourse
  is especially difficult. Again, please assume good intentions.

## Happy contributing!

Please remember to abide by the code of conduct, else you'll be conducted away from this project.

## Community Calendar

We have a community call every 2 weeks, all welcome to attend.

[Subscribe to our calendar](https://calendar.google.com/calendar/embed?src=27ff6dc5f598c1d94c1f6e627a1aaae680e2fac88f848bda1f2c7946ae74d5ab%40group.calendar.google.com).
