"""Suite-wide test configuration.

Some research tests read datasets that are deliberately NOT in git: they are
large, regenerable, and the exchange that serves them is unreachable from CI
(Binance answers 451 to GitHub's runners). On a machine without those files the
tests cannot say anything about the code, so they are reported as SKIPPED with
the missing path named — never as passed, and never as a failure that hides
real ones.

Only the two "dataset absent" conditions below are converted. Any other
exception, including a FundingDataUnavailable raised for a gap or a range
problem inside a dataset that exists, still fails the test.
"""
from __future__ import annotations

import os

import pytest

# Gitignored, regenerable inputs (see .gitignore).
_UNTRACKED_DATA_PREFIXES = ("data/",)
_UNTRACKED_DATA_FILES = {"reports/s3/s3_results.json", "reports/s2/s2_labels.json"}


def _missing_dataset(exc: BaseException) -> str | None:
    """The path of an absent untracked dataset, if that is what `exc` reports."""
    if type(exc).__name__ == "FundingDataUnavailable":
        msg = str(exc)
        if msg.startswith("no funding dataset at "):
            return msg.split("no funding dataset at ", 1)[1].split(";", 1)[0]
        return None
    if isinstance(exc, FileNotFoundError) and exc.filename:
        name = os.path.relpath(str(exc.filename)).replace(os.sep, "/")
        if name in _UNTRACKED_DATA_FILES or name.startswith(_UNTRACKED_DATA_PREFIXES):
            return name
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if call.excinfo is None or report.outcome != "failed":
        return
    path = _missing_dataset(call.excinfo.value)
    if path is None:
        return
    report.outcome = "skipped"
    report.longrepr = (str(item.fspath), item.location[1] or 0,
                       f"Skipped: untracked dataset absent: {path}")
