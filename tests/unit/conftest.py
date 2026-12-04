"""Shared configuration for the unit tests."""

import pytest


def pytest_itemcollected(item):
    """Mark every test in this directory as a unit test.

    CI runs ``pytest -m "unit and not slow"``, so a test file without the
    marker is silently left out.
    """
    item.add_marker(pytest.mark.unit)
