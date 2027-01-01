"""Builds a small version of the models once, in a temporary folder, for all tests."""

import os
import tempfile

os.environ["PAKKADEKHA_BUILT"] = tempfile.mkdtemp(prefix="pakkadekha-")  # before the package is imported

import pytest  # noqa: E402

from pakkadekha import lab  # noqa: E402
from pakkadekha.guard import Assistant  # noqa: E402


@pytest.fixture(scope="session")
def helper() -> Assistant:
    lab.build(quick=True)
    return Assistant()
