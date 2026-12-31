import os
import tempfile

# Keep tests from reading or writing the real user settings and recovery copies.
os.environ["XDG_CONFIG_HOME"] = tempfile.mkdtemp(prefix="rcad-test-config-")
os.environ["XDG_DATA_HOME"] = tempfile.mkdtemp(prefix="rcad-test-data-")  # recovery copies
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Rebuild in-process (as the kernel does) unless a test opts in to the worker process.
os.environ["RCAD_INLINE_REBUILD"] = "1"

import pytest  # noqa: E402  (after the folders are set)


@pytest.fixture(autouse=True)
def _view_choices_forgotten():
    """What the view remembers between runs doesn't go from one test to the next."""
    yield
    from PySide6.QtCore import QSettings
    s = QSettings("rcad", "rcad")
    s.remove("planes")
    s.remove("snap_to_model")
