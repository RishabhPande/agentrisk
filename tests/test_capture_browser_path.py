import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "telemetry"))

import capture  # noqa: E402


def test_env_var_wins(tmp_path):
    present = tmp_path / "chromium"
    present.write_text("")
    assert capture.chromium_path({"PW_CHROMIUM_PATH": "/x/chrome"}, str(present)) == "/x/chrome"


def test_default_used_when_it_exists(tmp_path):
    present = tmp_path / "chromium"
    present.write_text("")
    assert capture.chromium_path({}, str(present)) == str(present)


def test_none_when_default_missing_so_playwright_uses_its_own(tmp_path):
    assert capture.chromium_path({}, str(tmp_path / "missing")) is None


def test_empty_env_var_is_ignored(tmp_path):
    assert capture.chromium_path({"PW_CHROMIUM_PATH": ""}, str(tmp_path / "missing")) is None


def test_import_does_not_launch_a_browser():
    # Importing the module must not run the capture; main is guarded.
    assert callable(capture.main)
    assert capture.DEFAULT_CHROMIUM == "/opt/pw-browsers/chromium"
