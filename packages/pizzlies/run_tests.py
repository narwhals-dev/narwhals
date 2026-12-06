#!/usr/bin/env python3
"""Run `pizzlies`' own tests, and narwhals' test suite against it.

Mirrors the approach of `narwhals-daft`: narwhals' `tests/conftest.py` skips its
own constructor parametrization when `--use-external-constructor` is passed, and
the `pizzlies.testing` pytest plugin injects a plain-dict constructor
instead. Tests that are known to fail (mostly `not_implemented` functionality)
are listed in `known_failures.txt` and excluded via `--deselect`, keyed by full
`file::name` node id so that same-named tests in different files are not
conflated.

The suite runs in this package's own environment (`packages/pizzlies/.venv`,
see `pyproject.toml`), where neither `test-plugin` nor `narwhals-dask` is installed.

Usage, from anywhere inside the repository:

    python packages/pizzlies/run_tests.py             # excludes known failures
    python packages/pizzlies/run_tests.py --all       # includes known failures
    python packages/pizzlies/run_tests.py --update    # regenerate known_failures.txt
    python packages/pizzlies/run_tests.py -x -q ...   # extra args pass through to pytest
    python packages/pizzlies/run_tests.py --pyodide=wasm/bin/python  # see below

`--pyodide=PATH` runs the suite with the `python` of a Pyodide venv, against
`known_failures_pyodide.txt`. Set that venv up as the `pytest-pizzlies-pyodide` job
in `.github/workflows/pytest-pizzlies.yml` does.

Fixing a `not_implemented` method? Run with `--update` afterwards to shrink the list.
`--update` prints what it added and removed, and exits non-zero on any addition,
so a new failure cannot be absorbed into the baseline unnoticed.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parents[1]
KNOWN_FAILURES = PACKAGE_ROOT / "known_failures.txt"
PYODIDE_KNOWN_FAILURES = PACKAGE_ROOT / "known_failures_pyodide.txt"

PYTEST_ARGS = [
    "tests",
    "packages/pizzlies/tests",
    "-p",
    "pizzlies.testing",
    "--use-external-constructor",
]

# The parametrization id is part of the node id, so one failing case does not
# deselect every other case of the same test.
FAILED_PATTERN = re.compile(
    # Parameter ids may nest brackets or contain spaces (e.g. `[dict-dtype mismatch]`), so
    # the id runs up to the ` - ` before the message (or the end of the line).
    r"^(?:FAILED|ERROR) ((?:packages/pizzlies/)?tests/\S+?::\w+(?:\[.*?\])?)(?: - |$)",
    re.MULTILINE,
)


def _env() -> dict[str, str]:
    # Never sync into whichever environment is active: `uv sync` is exact, so it would
    # uninstall everything this package doesn't depend on.
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    env["UV_PROJECT_ENVIRONMENT"] = str(PACKAGE_ROOT / ".venv")
    return env


def _pytest_command(pyodide_python: Path | None) -> list[str]:
    if pyodide_python is not None:
        return [str(pyodide_python), "-m", "pytest", *PYTEST_ARGS]
    return ["uv", "run", "--project", str(PACKAGE_ROOT), "pytest", *PYTEST_ARGS]


def read_known_failures(known_failures: Path, *, required: bool) -> list[str]:
    if known_failures.exists():
        # One node id per line: ids may contain spaces (e.g. `[dict-dtype mismatch]`),
        # and a blank line would be an empty `--deselect` prefix, matching every test.
        lines = known_failures.read_text(encoding="utf-8").splitlines()
        return [line for line in lines if line]
    if required:
        msg = (
            f"{known_failures} is missing; run with --update to generate it, "
            f"or --all to skip deselection."
        )
        raise SystemExit(msg)
    return []


def run_tests(
    extra_args: list[str],
    known_failures: Path,
    *,
    deselect_known_failures: bool,
    pyodide_python: Path | None,
) -> int:
    command = [*_pytest_command(pyodide_python), *extra_args]
    if deselect_known_failures:
        for node_id in read_known_failures(known_failures, required=True):
            command.extend(["--deselect", node_id])
    return subprocess.run(command, check=False, cwd=REPO_ROOT, env=_env()).returncode  # noqa: S603


def update_known_failures(known_failures: Path, *, pyodide_python: Path | None) -> int:
    command = [
        *_pytest_command(pyodide_python),
        "-p",
        "no:randomly",
        "--tb=no",
        "-q",
        "--color=no",  # `PY_COLORS=1` (as in CI) would hide `FAILED` behind escape codes
    ]
    if pyodide_python is None:  # WebAssembly has no subprocesses, so no xdist workers
        command.append("--numprocesses=logical")
    # The baseline must come from a full run, which e.g. `-x` or `--lf` would cut short.
    env = {k: v for k, v in _env().items() if k not in {"PYTEST_ADDOPTS", "PY_COLORS"}}
    result = subprocess.run(  # noqa: S603
        command, check=False, cwd=REPO_ROOT, env=env, capture_output=True, text=True
    )
    # Only rc 0 (all passed) and rc 1 (some failed) describe the suite. Anything
    # else is a crash, and rewriting the baseline from it would destroy it.
    if result.returncode not in {0, 1}:
        sys.stdout.write(result.stdout[-4000:])
        msg = f"pytest exited {result.returncode}; {known_failures.name} left untouched."
        raise SystemExit(msg)

    failures = sorted(set(FAILED_PATTERN.findall(result.stdout)))
    if result.returncode == 1 and not failures:
        sys.stdout.write(result.stdout[-4000:])
        msg = f"pytest failed, but no failures were parsed; {known_failures.name} left untouched."
        raise SystemExit(msg)
    previous = set(read_known_failures(known_failures, required=False))
    added = sorted(set(failures) - previous)
    removed = sorted(previous - set(failures))
    known_failures.write_text("\n".join(failures) + "\n", encoding="utf-8")

    for node_id in removed:
        sys.stdout.write(f"  fixed: {node_id}\n")
    for node_id in added:
        sys.stdout.write(f"  NEW:   {node_id}\n")
    sys.stdout.write(f"Updated {known_failures.name} with {len(failures)} entries.\n")
    if added:
        sys.stdout.write(
            f"{len(added)} new failure(s) added to the baseline -- review them.\n"
        )
    return 1 if added else 0


if __name__ == "__main__":
    args = sys.argv[1:]
    pyodide_args = [arg for arg in args if arg.startswith("--pyodide=")]
    args = [arg for arg in args if arg not in pyodide_args]
    # Not `.resolve()`: the venv's `python` is a symlink that finds its venv from the
    # path it is run by. Absolute, as pytest runs from the repository root.
    pyodide_python = (
        Path(pyodide_args[-1].removeprefix("--pyodide=")).absolute()
        if pyodide_args
        else None
    )
    known_failures = KNOWN_FAILURES if pyodide_python is None else PYODIDE_KNOWN_FAILURES
    if "--update" in args:
        raise SystemExit(
            update_known_failures(known_failures, pyodide_python=pyodide_python)
        )
    include_known = "--all" in args
    args = [arg for arg in args if arg != "--all"]
    raise SystemExit(
        run_tests(
            args,
            known_failures,
            deselect_known_failures=not include_known,
            pyodide_python=pyodide_python,
        )
    )
