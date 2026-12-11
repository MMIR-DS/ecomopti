"""Repository-wide pytest policy: skips are failures in required CI suites."""

import pytest

_skipped_reports = []


def pytest_runtest_logreport(report):
    if report.skipped:
        _skipped_reports.append(report)


def pytest_sessionfinish(session, exitstatus):
    if _skipped_reports:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
