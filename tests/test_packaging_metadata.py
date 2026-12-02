"""Regression tests for package metadata and contributor guidance."""

import runpy
import shutil
from pathlib import Path

import setuptools
from setuptools.command.egg_info import FileList, manifest_maker
from setuptools.dist import Distribution

ROOT = Path(__file__).resolve().parents[1]


def test_setup_metadata_matches_python_floor_and_optional_examples(monkeypatch):
    captured = {}
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: captured.update(kwargs))

    runpy.run_path(str(ROOT / "setup.py"), run_name="__main__")

    assert captured["python_requires"] == ">=3.8"
    assert captured["long_description_content_type"] == "text/markdown"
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


def test_history_current_release_matches_package_version():
    version = (ROOT / "gym_donkeycar" / "version.txt").read_text().strip()
    history = (ROOT / "HISTORY.rst").read_text()
    current_release = next(line for line in history.splitlines() if line[:1].isdigit())

    assert current_release.split()[0] == version


def test_wheel_tag_is_python3_only(monkeypatch):
    monkeypatch.chdir(ROOT)
    distribution = Distribution()
    distribution.script_name = "setup.py"
    distribution.parse_config_files()
    command = distribution.get_command_obj("bdist_wheel")
    command.ensure_finalized()

    assert command.universal is False
    assert command.get_tag()[0] == "py3"


def test_ci_covers_currently_tested_python_versions():
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text()

    # setup-python cannot provision EOL Python 3.8/3.9 on ubuntu-latest
    # (Ubuntu 26.04), so the matrix covers the versions the project
    # actively tests: Python 3.10.
    for version in ("3.10",):
        assert '"%s"' % version in workflow


def test_windows_validation_requires_successful_simulator_exit():
    workflow = (ROOT / ".github" / "workflows" / "windows-simulator-validation.yml").read_text()

    assert "$process.ExitCode -ne 0" in workflow
    assert "simulator exited with nonzero code" in workflow


def test_sdist_manifest_includes_examples_assets_and_manual_test(tmp_path, monkeypatch):
    for relative_path in ("setup.py", "README.md", "MANIFEST.in", "gym_donkeycar/version.txt"):
        source = ROOT / relative_path
        destination = tmp_path / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    shutil.copytree(
        ROOT / "examples",
        tmp_path / "examples",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copytree(
        ROOT / "gym_donkeycar" / "test",
        tmp_path / "gym_donkeycar" / "test",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    monkeypatch.chdir(tmp_path)

    distribution = Distribution()
    distribution.script_name = "setup.py"
    maker = manifest_maker(distribution)
    maker.template = str(tmp_path / "MANIFEST.in")
    maker.manifest = str(tmp_path / "SOURCES.txt")
    maker.filelist = FileList()
    maker.write_manifest = lambda: None
    maker.get_file_list()
    files = set(maker.filelist.files)

    assert {
        "examples/README.md",
        "examples/reinforcement_learning/ddqn.py",
        "examples/genetic_alg/simple_gen.py",
        "examples/genetic_alg/simple_gen_driver.py",
        "examples/supervised_learning/train.py",
        "examples/supervised_learning/models/example_model.h5",
        "gym_donkeycar/test/client.test.py",
        "gym_donkeycar/test/README.rst",
    } <= files
    assert not (tmp_path / "SOURCES.txt").exists()
    assert not (tmp_path / "build").exists()
    assert not (tmp_path / "gym_donkeycar.egg-info").exists()
