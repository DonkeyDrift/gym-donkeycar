"""Regression tests for package metadata and contributor guidance."""

import runpy
from pathlib import Path

import setuptools

ROOT = Path(__file__).resolve().parents[1]


def test_setup_metadata_matches_python_floor_and_optional_examples(monkeypatch):
    captured = {}
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: captured.update(kwargs))

    runpy.run_path(str(ROOT / "setup.py"), run_name="__main__")

    assert captured["python_requires"] == ">=3.8"
    assert "Programming Language :: Python :: 3.7" not in captured["classifiers"]
    requirement_names = {requirement.split(">=")[0].lower() for requirement in captured["install_requires"]}
    assert not requirement_names.intersection({"tensorflow", "donkeycar", "imageio"})


def test_contributing_uses_current_python_and_pytest_commands():
    contributing = (ROOT / "CONTRIBUTING.rst").read_text()

    assert "Python 3.8 and newer" in contributing
    assert "python -m pytest tests/" in contributing
    assert "python -m pytest tests/test_gym_donkeycar.py" in contributing
    assert "python -m pytest tests/core/test_client_decode.py" in contributing
    assert "python setup.py test" not in contributing
    assert "py.test tests.test_gym_donkeycar" not in contributing
    assert "Python 3.6, 3.7" not in contributing


def test_history_does_not_reference_missing_migration_document():
    history = (ROOT / "HISTORY.rst").read_text()

    assert "tests/UPDATE_GYM2GYMNASIUM.md" not in history
