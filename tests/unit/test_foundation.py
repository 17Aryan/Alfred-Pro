"""Foundational tests for Alfred Pro."""

import alfred_pro


def test_package_version():
    assert alfred_pro.__version__ == "0.1.0"


def test_package_name():
    assert alfred_pro.__name__ == "alfred_pro"


def test_foundation_math():
    assert 2 + 2 == 4
