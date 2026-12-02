#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Tests for `gym_donkeycar.core.simulator_updater`.

The module under test is loaded directly from its source file so that the test suite does
not require the runtime dependencies of the gym_donkeycar package (gymnasium is not
installed in every environment).  All tests are hermetic: an autouse fixture blocks every
network access, and tests that exercise downloads or the GitHub API install fakes.
"""

import errno
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import stat
import struct
import subprocess
import sys
import time
import urllib.error
import zipfile
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

_MODULE_FILE = pathlib.Path(__file__).resolve().parents[2] / "gym_donkeycar" / "core" / "simulator_updater.py"


def _load_simulator_updater():
    spec = importlib.util.spec_from_file_location("gym_donkeycar.core.simulator_updater", _MODULE_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


su = _load_simulator_updater()

DIGEST_HEX = "ab" * 32


def digest_of(payload):
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def make_release(**overrides):
    fields = {
        "tag": "v25.10.06",
        "asset_name": "DonkeySimMac.zip",
        "asset_url": "https://downloads.invalid/DonkeySimMac.zip",
        "asset_size": 0,
        "asset_sha256": "sha256:" + DIGEST_HEX,
        "published_at": "2025-10-06T00:00:00Z",
    }
    fields.update(overrides)
    return su.SimulatorRelease(**fields)


def github_release_payload(
    tag="v25.10.06",
    asset_name=None,
    digest=None,
    size=None,
    url="https://downloads.invalid/DonkeySimMac.zip",
):
    # Real releases carry all platform assets. Keeping the default helper
    # multi-platform prevents API/cache tests from silently depending on the
    # host OS (the old Mac-only payload passed locally on macOS but failed all
    # updater tests on the Linux CI runner). An explicit asset_name still
    # produces a single-asset payload for missing/unsupported-platform tests.
    names = [asset_name] if asset_name is not None else ["DonkeySimMac.zip", "DonkeySimWin.zip", "DonkeySimLinux.zip"]
    assets = []
    for name in names:
        asset = {
            "name": name,
            "browser_download_url": url.replace("DonkeySimMac.zip", name),
            "digest": digest if digest is not None else "sha256:" + DIGEST_HEX,
        }
        if size is not None:
            asset["size"] = size
        assets.append(asset)
    return {"tag_name": tag, "published_at": "2025-10-06T00:00:00Z", "assets": assets}


def mac_zip_bytes(entry="DonkeySimMac/donkey_sim.app/Contents/MacOS/donkey_sim", content=b"#!/bin/sh\nexit 0\n"):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(entry, content)
    return buffer.getvalue()


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status = status
        self._pos = 0

    def getcode(self):
        return self.status

    def read(self, size=-1):
        if self._pos >= len(self._payload):
            return b""
        if size is None or size < 0:
            chunk = self._payload[self._pos :]
            self._pos = len(self._payload)
            return chunk
        chunk = self._payload[self._pos : self._pos + size]
        self._pos += len(chunk)
        return chunk

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class LegacyFileUrlResponse(FakeResponse):
    """file:// responses expose status=None and report 200 through getcode()."""

    def __init__(self, payload):
        super().__init__(payload)
        self.status = None


class InterruptedResponse(FakeResponse):
    """Serve up to ``stop_after`` bytes, then raise as if the connection dropped."""

    def __init__(self, payload, stop_after):
        super().__init__(payload)
        self._stop_after = stop_after

    def read(self, size=-1):
        if self._pos >= self._stop_after:
            raise OSError("connection reset")
        step = 32 if size is None or size < 0 else min(size, 32)
        return super().read(step)


def http_error(url, code, message="error", body=b""):
    return urllib.error.HTTPError(url, code, message, {}, io.BytesIO(body) if body else None)


def install_urlopen(monkeypatch, handler):
    calls = []

    def fake_urlopen(request, timeout=None):
        calls.append((request, timeout))
        result = handler(request, timeout)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(su.urllib.request, "urlopen", fake_urlopen)
    return calls


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def blocked(request, timeout=None):
        raise AssertionError("test attempted network access to %s" % request.full_url)

    monkeypatch.setattr(su.urllib.request, "urlopen", blocked)


def write_zip(path, files):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(path), "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return path


def write_zip_with_symlink(path, name, target):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(path), "w") as archive:
        info = zipfile.ZipInfo(name)
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(info, target)
    return path


def write_zip_entries(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(path), "w") as archive:
        for name, content in entries:
            archive.writestr(name, content)
    return path


def write_zip_with_invalid_utf8_name(path, name, content):
    """Mark a ZIP filename as UTF-8 and replace one name byte with invalid UTF-8."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, content)
    payload = bytearray(buffer.getvalue())
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        local_offset = archive.getinfo(name).header_offset
    eocd_offset = payload.rfind(b"PK\x05\x06")
    central_offset = struct.unpack_from("<I", payload, eocd_offset + 16)[0]
    for header_offset, flag_offset, name_offset in (
        (local_offset, 6, 30),
        (central_offset, 8, 46),
    ):
        flags = struct.unpack_from("<H", payload, header_offset + flag_offset)[0]
        struct.pack_into("<H", payload, header_offset + flag_offset, flags | 0x800)
        payload[header_offset + name_offset] = 0xFF
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def write_current_json(root, tag, executable):
    current = {
        "tag": tag,
        "executable": executable,
        "asset_name": "DonkeySimMac.zip",
        "asset_sha256": "sha256:" + DIGEST_HEX,
        "asset_size": 10,
        "installed_at": "2025-10-06T00:00:00+00:00",
    }
    root.mkdir(parents=True, exist_ok=True)
    with open(str(root / "current.json"), "w") as fh:
        json.dump(current, fh)
    return current


def make_installed_version(root, tag, platform="darwin"):
    safe_tag = su.sanitize_tag(tag)
    version_dir = root / "versions" / safe_tag
    if platform == "darwin":
        executable = version_dir / "DonkeySimMac" / "donkey_sim.app" / "Contents" / "MacOS" / "donkey_sim"
    elif platform == "linux":
        executable = version_dir / "DonkeySimLinux" / "donkey_sim"
    else:
        executable = version_dir / "DonkeySimWin" / "donkey_sim.exe"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"#!/bin/sh\n")
    metadata = version_dir / "version.json"
    metadata.write_text(
        json.dumps(
            {
                "tag": tag,
                "asset_name": "asset.zip",
                "asset_sha256": "sha256:" + DIGEST_HEX,
                "asset_size": 10,
                "installed_at": "2025-10-06T00:00:00+00:00",
            }
        )
    )
    return version_dir, executable


@contextmanager
def spawn_sleeper(seconds):
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(%s)" % seconds])
    try:
        yield process
    finally:
        if process.poll() is None:
            process.terminate()
        process.wait()


# ---------------------------------------------------------------------------
# constants, construction, platform mapping
# ---------------------------------------------------------------------------


def test_default_repo_constant():
    assert su.DEFAULT_SIMULATOR_UPDATE_REPO == "DonkeyDrift/gym-donkeycar"


def test_default_root_is_home_donkeycar_simulators():
    updater = su.SimulatorUpdater()
    assert updater.root == pathlib.Path.home() / ".donkeycar" / "simulators"


def test_custom_root(tmp_path):
    updater = su.SimulatorUpdater(root=str(tmp_path))
    assert updater.root == tmp_path
    assert updater.root.is_absolute()


def test_platform_asset_names():
    assert su.SimulatorUpdater(platform="darwin")._asset_name() == "DonkeySimMac.zip"
    assert su.SimulatorUpdater(platform="win32")._asset_name() == "DonkeySimWin.zip"
    assert su.SimulatorUpdater(platform="linux")._asset_name() == "DonkeySimLinux.zip"
    assert su.SimulatorUpdater(platform="linux2")._asset_name() == "DonkeySimLinux.zip"


@pytest.mark.parametrize(
    ("platform", "asset_name"),
    [
        ("darwin", "DonkeySimMac.zip"),
        ("win32", "DonkeySimWin.zip"),
        ("linux", "DonkeySimLinux.zip"),
        ("linux2", "DonkeySimLinux.zip"),
    ],
)
def test_release_payload_selects_the_platform_asset(platform, asset_name):
    payload = github_release_payload()
    release = su.SimulatorUpdater(platform=platform)._release_from_api(payload)
    assert release.asset_name == asset_name
    assert release.asset_url.endswith(asset_name)


def test_unsupported_platform_raises(tmp_path):
    updater = su.SimulatorUpdater(root=str(tmp_path), platform="freebsd")
    with pytest.raises(su.SimulatorUpdateError, match="unsupported platform"):
        updater.fetch_latest()


def test_invalid_repo_raises(tmp_path):
    updater = su.SimulatorUpdater(root=str(tmp_path), repo="not-a-repo")
    with pytest.raises(su.SimulatorUpdateError, match="repository"):
        updater.fetch_latest()


# ---------------------------------------------------------------------------
# fetch_latest: release parsing, asset selection, caching, errors
# ---------------------------------------------------------------------------


def test_fetch_latest_parses_release_and_selects_platform_asset(tmp_path, monkeypatch):
    payload = github_release_payload(size=123, digest="sha256:" + DIGEST_HEX)
    calls = install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(json.dumps(payload).encode()))

    updater = su.SimulatorUpdater(root=str(tmp_path), platform="darwin")
    release = updater.fetch_latest()

    assert release.tag == "v25.10.06"
    assert release.asset_name == "DonkeySimMac.zip"
    assert release.asset_url == "https://downloads.invalid/DonkeySimMac.zip"
    assert release.asset_size == 123
    assert release.asset_sha256 == "sha256:" + DIGEST_HEX
    assert release.published_at == "2025-10-06T00:00:00Z"
    assert calls[0][0].full_url == "https://api.github.com/repos/DonkeyDrift/gym-donkeycar/releases/latest"
    assert (
        calls[0][0].get_header("User-agent")
        == "gym-donkeycar-simulator-updater/1.0 (+https://github.com/DonkeyDrift/gym-donkeycar)"
    )
    assert json.loads((tmp_path / "last_check.json").read_text())["release"]["tag"] == "v25.10.06"


def test_fetch_latest_prerelease_uses_releases_list(tmp_path, monkeypatch):
    stable = github_release_payload(tag="v25.10.06")
    pre = github_release_payload(tag="v25.11.50")
    pre["prerelease"] = True
    calls = install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(json.dumps([stable, pre]).encode()))

    updater = su.SimulatorUpdater(root=str(tmp_path), platform="darwin", prerelease=True)
    release = updater.fetch_latest()

    assert release.tag == "v25.11.50"
    assert calls[0][0].full_url == "https://api.github.com/repos/DonkeyDrift/gym-donkeycar/releases?per_page=30"
    assert json.loads((tmp_path / "last_check.json").read_text())["channel"] == "prerelease"


def test_fetch_latest_prerelease_picks_highest_semver_not_list_order(tmp_path, monkeypatch):
    # 回归（2026-11-20 实测）：v1.4.1 由三天前的草稿发布而来，created_at 早于
    # v1.4.0，API 列表把它排在下面——必须按语义化版本择优，不能信列表顺序。
    draft_created = github_release_payload(tag="v1.4.1")
    draft_created["prerelease"] = True
    fresh_created = github_release_payload(tag="v1.4.0")
    fresh_created["prerelease"] = True
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(json.dumps([fresh_created, draft_created]).encode()))

    updater = su.SimulatorUpdater(root=str(tmp_path), platform="darwin", prerelease=True)
    release = updater.fetch_latest()

    assert release.tag == "v1.4.1"


@pytest.mark.parametrize(
    "tags, expected",
    [
        (["v1.9.9", "v2.0.0-rc.1"], "v2.0.0-rc.1"),
        (["v1.4.9-rc.1", "v1.4.10-rc.1"], "v1.4.10-rc.1"),
        (["v1.4.10-rc.2", "v1.4.10-rc.10"], "v1.4.10-rc.10"),
        (["v1.4.10-rc.10", "v1.4.10-rc.alpha"], "v1.4.10-rc.alpha"),
        (["v1.4.10-rc.alpha", "v1.4.10-rc.alpha.1"], "v1.4.10-rc.alpha.1"),
        (["v1.4.10-rc.1", "v1.4.10"], "v1.4.10"),
    ],
)
def test_fetch_latest_prerelease_uses_semver_precedence(tmp_path, monkeypatch, tags, expected):
    payloads = []
    for tag in tags:
        payload = github_release_payload(tag=tag)
        payload["prerelease"] = True
        payloads.append(payload)
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(json.dumps(payloads).encode()))

    release = su.SimulatorUpdater(root=str(tmp_path), platform="darwin", prerelease=True).fetch_latest()

    assert release.tag == expected


def test_fetch_latest_prerelease_skips_entries_without_platform_asset(tmp_path, monkeypatch):
    other = github_release_payload(tag="v2.0.0", asset_name="DonkeySimPS5.zip")
    other["prerelease"] = True
    mine = github_release_payload(tag="v1.4.1")
    mine["prerelease"] = True
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(json.dumps([other, mine]).encode()))

    updater = su.SimulatorUpdater(root=str(tmp_path), platform="darwin", prerelease=True)
    release = updater.fetch_latest()

    assert release.tag == "v1.4.1"
    assert release.asset_name == "DonkeySimMac.zip"


def test_fetch_latest_prerelease_without_any_raises(tmp_path, monkeypatch):
    stable = github_release_payload(tag="v25.10.06")
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(json.dumps([stable]).encode()))

    updater = su.SimulatorUpdater(root=str(tmp_path), platform="darwin", prerelease=True)
    with pytest.raises(su.SimulatorUpdateError, match="no pre-release"):
        updater.fetch_latest()


def test_fetch_latest_cache_is_channel_isolated(tmp_path, monkeypatch):
    payload = github_release_payload()

    def handler(request, timeout):
        if request.full_url.endswith("/releases?per_page=30"):
            return FakeResponse(json.dumps([payload]).encode())
        return FakeResponse(json.dumps(payload).encode())

    calls = install_urlopen(monkeypatch, handler)

    stable_updater = su.SimulatorUpdater(root=str(tmp_path), platform="darwin")
    assert stable_updater.fetch_latest().tag == "v25.10.06"
    assert len(calls) == 1

    stable_again = su.SimulatorUpdater(root=str(tmp_path), platform="darwin")
    assert stable_again.fetch_latest().tag == "v25.10.06"
    assert len(calls) == 1  # stable cache hit

    pre_updater = su.SimulatorUpdater(root=str(tmp_path), platform="darwin", prerelease=True)
    with pytest.raises(su.SimulatorUpdateError, match="no pre-release"):
        pre_updater.fetch_latest()
    assert len(calls) == 2  # prerelease misses the stable cache and hits the API


def test_fetch_latest_cache_is_repository_isolated(tmp_path, monkeypatch):
    payload = github_release_payload(tag="v1.0.0")
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(json.dumps(payload).encode()))
    first = su.SimulatorUpdater(root=str(tmp_path), repo="owner/first")
    assert first.fetch_latest().tag == "v1.0.0"
    assert json.loads((tmp_path / "last_check.json").read_text())["repo"] == "owner/first"

    calls = install_urlopen(monkeypatch, lambda request, timeout: AssertionError("second repo accessed network"))
    second = su.SimulatorUpdater(root=str(tmp_path), repo="owner/second")
    assert second._read_cached_release() is None
    with pytest.raises(AssertionError, match="second repo accessed network"):
        second.fetch_latest()
    assert len(calls) == 1


def test_fetch_latest_caches_within_24_hours(tmp_path, monkeypatch):
    payload = github_release_payload()
    calls = install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(json.dumps(payload).encode()))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    first = updater.fetch_latest()
    second = updater.fetch_latest()

    assert first == second
    assert len(calls) == 1


def test_fetch_latest_force_bypasses_cache(tmp_path, monkeypatch):
    payload = github_release_payload()
    calls = install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(json.dumps(payload).encode()))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    updater.fetch_latest()
    updater.fetch_latest(force=True)

    assert len(calls) == 2


def test_fetch_latest_honors_custom_cache_ttl(tmp_path, monkeypatch):
    payload = github_release_payload()
    calls = install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(json.dumps(payload).encode()))
    updater = su.SimulatorUpdater(root=str(tmp_path), cache_seconds=3600)
    cache_path = tmp_path / "last_check.json"

    updater.fetch_latest()
    cache = json.loads(cache_path.read_text())
    cache["checked_at"] = (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat()
    cache_path.write_text(json.dumps(cache))
    updater.fetch_latest()

    assert len(calls) == 1

    cache["checked_at"] = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    cache_path.write_text(json.dumps(cache))
    updater.fetch_latest()

    assert len(calls) == 2


def test_fetch_latest_stale_cache_refetches(tmp_path, monkeypatch):
    stale = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat()
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "last_check.json").write_text(
        json.dumps(
            {
                "checked_at": stale,
                "release": su.SimulatorRelease(
                    tag="vold",
                    asset_name="DonkeySimMac.zip",
                    asset_url="https://x.invalid",
                    asset_size=1,
                    asset_sha256="sha256:" + DIGEST_HEX,
                    published_at="2020-01-01T00:00:00Z",
                ).__dict__,
            }
        )
    )
    payload = github_release_payload()
    calls = install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(json.dumps(payload).encode()))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    assert updater.fetch_latest().tag == "v25.10.06"
    assert len(calls) == 1


def test_fetch_latest_corrupted_cache_refetches(tmp_path, monkeypatch):
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "last_check.json").write_text("{not json")
    payload = github_release_payload()
    calls = install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(json.dumps(payload).encode()))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    assert updater.fetch_latest().tag == "v25.10.06"
    assert len(calls) == 1
    assert json.loads((tmp_path / "last_check.json").read_text())["checked_at"]


def test_fetch_latest_nonfinite_cached_asset_size_refetches(tmp_path, monkeypatch):
    cache = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "repo": su.DEFAULT_SIMULATOR_UPDATE_REPO,
        "channel": "stable",
        "release": make_release().__dict__,
    }
    cache_text = json.dumps(cache).replace('"asset_size": 0', '"asset_size": 1e999')
    (tmp_path / "last_check.json").write_text(cache_text)
    payload = github_release_payload(size=123)
    calls = install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(json.dumps(payload).encode()))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    release = updater.fetch_latest()

    assert release.asset_size == 123
    assert len(calls) == 1


@pytest.mark.parametrize("asset_size", [float("inf"), float("nan"), -1, su._MAX_ASSET_SIZE + 1, 1.5, True])
def test_get_installed_rejects_invalid_asset_size(tmp_path, asset_size):
    executable = tmp_path / "versions" / "v1" / "donkey_sim"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"x")
    current = write_current_json(tmp_path, "v1", str(executable))
    current["asset_size"] = asset_size
    (tmp_path / "current.json").write_text(json.dumps(current))

    with pytest.raises(su.SimulatorUpdateError, match="asset_size"):
        su.SimulatorUpdater(root=str(tmp_path)).get_installed()


def test_get_installed_wraps_deeply_nested_current_json(tmp_path):
    (tmp_path / "current.json").write_text('{"nested":' + "[" * 2000 + "0" + "]" * 2000 + "}")

    with pytest.raises(su.SimulatorUpdateError, match="cannot read.*current.json"):
        su.SimulatorUpdater(root=str(tmp_path)).get_installed()


def test_fetch_latest_rate_limit_raises(tmp_path, monkeypatch):
    def handler(request, timeout):
        return http_error(request.full_url, 403, "Forbidden", b"You have triggered an abuse detection mechanism")

    install_urlopen(monkeypatch, handler)
    updater = su.SimulatorUpdater(root=str(tmp_path))
    with pytest.raises(su.SimulatorRateLimitError, match="abuse"):
        updater.fetch_latest()


def test_fetch_latest_http_429_raises(tmp_path, monkeypatch):
    install_urlopen(monkeypatch, lambda request, timeout: http_error(request.full_url, 429, "Too Many Requests"))
    updater = su.SimulatorUpdater(root=str(tmp_path))
    with pytest.raises(su.SimulatorRateLimitError, match="rate limit"):
        updater.fetch_latest()


def test_fetch_latest_http_403_raises(tmp_path, monkeypatch):
    install_urlopen(monkeypatch, lambda request, timeout: http_error(request.full_url, 403, "Forbidden"))
    updater = su.SimulatorUpdater(root=str(tmp_path))
    with pytest.raises(su.SimulatorRateLimitError, match="403"):
        updater.fetch_latest()


def test_fetch_latest_http_404_raises(tmp_path, monkeypatch):
    install_urlopen(monkeypatch, lambda request, timeout: http_error(request.full_url, 404, "Not Found"))
    updater = su.SimulatorUpdater(root=str(tmp_path))
    with pytest.raises(su.SimulatorDownloadError, match="404"):
        updater.fetch_latest()


def test_fetch_latest_network_error_raises(tmp_path, monkeypatch):
    install_urlopen(monkeypatch, lambda request, timeout: urllib.error.URLError("boom"))
    updater = su.SimulatorUpdater(root=str(tmp_path))
    with pytest.raises(su.SimulatorDownloadError, match="boom"):
        updater.fetch_latest()


def test_fetch_latest_invalid_json_raises(tmp_path, monkeypatch):
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(b"not json at all"))
    updater = su.SimulatorUpdater(root=str(tmp_path))
    with pytest.raises(su.SimulatorUpdateError, match="invalid JSON"):
        updater.fetch_latest()


def test_fetch_latest_missing_platform_asset_raises(tmp_path, monkeypatch):
    payload = {"tag_name": "v25.10.06", "assets": [{"name": "DonkeySimWin.zip", "browser_download_url": "https://x.invalid"}]}
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(json.dumps(payload).encode()))
    updater = su.SimulatorUpdater(root=str(tmp_path), platform="darwin")
    with pytest.raises(su.SimulatorUpdateError, match="DonkeySimMac.zip"):
        updater.fetch_latest()


# ---------------------------------------------------------------------------
# get_installed / check_for_update
# ---------------------------------------------------------------------------


def test_get_installed_returns_none_when_absent(tmp_path):
    assert su.SimulatorUpdater(root=str(tmp_path)).get_installed() is None


def test_get_installed_corrupted_current_raises(tmp_path):
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "current.json").write_text("{broken")
    with pytest.raises(su.SimulatorUpdateError, match="current.json"):
        su.SimulatorUpdater(root=str(tmp_path)).get_installed()


def test_get_installed_returns_record(tmp_path):
    root = tmp_path
    executable = root / "versions" / "v1" / "donkey_sim"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"x")
    write_current_json(root, "v1", str(executable))

    installed = su.SimulatorUpdater(root=str(root)).get_installed()
    assert installed.tag == "v1"
    assert installed.executable == str(executable)
    assert installed.asset_size == 10


def test_get_installed_none_when_executable_missing(tmp_path):
    root = tmp_path
    write_current_json(root, "v1", str(root / "versions" / "v1" / "gone"))
    assert su.SimulatorUpdater(root=str(root)).get_installed() is None


def test_check_for_update_nothing_installed(tmp_path, monkeypatch):
    payload = github_release_payload()
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(json.dumps(payload).encode()))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    result = updater.check_for_update()

    assert result.installed is None
    assert result.latest.tag == "v25.10.06"
    assert result.update_available is True
    datetime.fromisoformat(result.checked_at)


def test_check_for_update_same_tag_not_available(tmp_path, monkeypatch):
    payload = github_release_payload()
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(json.dumps(payload).encode()))
    root = tmp_path
    version_dir, executable = make_installed_version(root, "v25.10.06")
    write_current_json(root, "v25.10.06", str(executable))

    result = su.SimulatorUpdater(root=str(root)).check_for_update()

    assert result.update_available is False
    assert result.installed.tag == "v25.10.06"


def test_check_for_update_newer_tag_available(tmp_path, monkeypatch):
    payload = github_release_payload(tag="v26.0.0")
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(json.dumps(payload).encode()))
    root = tmp_path
    version_dir, executable = make_installed_version(root, "v25.10.06")
    write_current_json(root, "v25.10.06", str(executable))

    result = su.SimulatorUpdater(root=str(root)).check_for_update()

    assert result.update_available is True
    assert result.latest.tag == "v26.0.0"


def test_check_for_update_older_release_is_not_an_update(tmp_path, monkeypatch):
    payload = github_release_payload(tag="v1.9.9")
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(json.dumps(payload).encode()))
    root = tmp_path
    version_dir, executable = make_installed_version(root, "v2.0.0")
    write_current_json(root, "v2.0.0", str(executable))

    result = su.SimulatorUpdater(root=str(root)).check_for_update()

    assert result.update_available is False


def test_check_for_update_compares_prerelease_versions(tmp_path, monkeypatch):
    payload = github_release_payload(tag="v1.4.10-rc.1")
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(json.dumps(payload).encode()))
    root = tmp_path
    version_dir, executable = make_installed_version(root, "v1.4.9-rc.1")
    write_current_json(root, "v1.4.9-rc.1", str(executable))

    result = su.SimulatorUpdater(root=str(root)).check_for_update()

    assert result.update_available is True


# ---------------------------------------------------------------------------
# staging: digest requirements, download, resume, verification
# ---------------------------------------------------------------------------


def test_stage_refuses_missing_digest(tmp_path):
    updater = su.SimulatorUpdater(root=str(tmp_path))
    for bad in ("", None):
        release = make_release(asset_sha256=bad)
        with pytest.raises(su.SimulatorDownloadError, match="digest"):
            updater.stage_update(release)


def test_stage_refuses_malformed_digest(tmp_path):
    updater = su.SimulatorUpdater(root=str(tmp_path))
    for bad in ("sha256:xyz", DIGEST_HEX, "sha256:" + "ab" * 32 + ":", "md5:" + "ab" * 32):
        release = make_release(asset_sha256=bad)
        with pytest.raises(su.SimulatorDownloadError, match="digest"):
            updater.stage_update(release)


def test_stage_accepts_response_without_status_attribute(tmp_path, monkeypatch):
    payload = mac_zip_bytes()
    release = make_release(asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: LegacyFileUrlResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path), platform="darwin")

    staged = updater.stage_update(release)

    assert staged["tag"] == "v25.10.06"
    assert pathlib.Path(staged["executable"]).is_file()


def test_stage_downloads_extracts_and_writes_staged_json(tmp_path, monkeypatch):
    payload = mac_zip_bytes()
    release = make_release(asset_size=len(payload), asset_sha256=digest_of(payload))
    calls = install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path), platform="darwin")

    staged = updater.stage_update(release)

    assert len(calls) == 1
    assert staged["tag"] == "v25.10.06"
    assert staged["safe_tag"] == "v25.10.06"
    assert staged["executable"].endswith("donkey_sim.app/Contents/MacOS/donkey_sim")
    assert staged["asset_name"] == "DonkeySimMac.zip"
    assert staged["asset_sha256"] == digest_of(payload)
    assert staged["staging_dir"].startswith(str(tmp_path))
    assert pathlib.Path(staged["executable"]).is_file()
    assert os.access(staged["executable"], os.X_OK)
    assert json.loads((tmp_path / "staged.json").read_text())["tag"] == "v25.10.06"
    assert (tmp_path / "downloads" / "v25.10.06-DonkeySimMac.zip").is_file()
    assert (tmp_path / "updates.lock").exists()


def test_stage_rejects_sanitized_tag_collision_with_installed_version(tmp_path, monkeypatch):
    version_dir, _ = make_installed_version(tmp_path, "v1_2")
    (version_dir / "PREEXISTING").write_text("keep me")
    payload = mac_zip_bytes()
    release = make_release(tag="v1/2", asset_size=len(payload), asset_sha256=digest_of(payload))
    calls = install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path), platform="darwin")

    with pytest.raises(su.SimulatorUpdateError, match="collid"):
        updater.stage_update(release)

    assert calls == []
    assert (version_dir / "PREEXISTING").read_text() == "keep me"
    assert not (tmp_path / "staged.json").exists()


def test_stage_allows_same_tag_installed_replacement(tmp_path, monkeypatch):
    make_installed_version(tmp_path, "v1_2")
    payload = mac_zip_bytes()
    release = make_release(tag="v1_2", asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))

    staged = su.SimulatorUpdater(root=str(tmp_path), platform="darwin").stage_update(release)

    assert staged["tag"] == "v1_2"
    assert pathlib.Path(staged["executable"]).is_file()


def test_stage_rejects_sanitized_tag_collision_with_staged_version(tmp_path, monkeypatch):
    payload = mac_zip_bytes()
    release = make_release(tag="v1_2", asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path), platform="darwin")
    original = updater.stage_update(release)
    original_pointer = (tmp_path / "staged.json").read_bytes()
    calls = install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    colliding = make_release(tag="v1/2", asset_size=len(payload), asset_sha256=digest_of(payload))

    with pytest.raises(su.SimulatorUpdateError, match="collid"):
        updater.stage_update(colliding)

    assert calls == []
    assert pathlib.Path(original["staging_dir"]).is_dir()
    assert (tmp_path / "staged.json").read_bytes() == original_pointer


def test_failed_restage_preserves_previous_staging_and_pointer(tmp_path, monkeypatch):
    payload = mac_zip_bytes()
    release = make_release(asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path), platform="darwin")
    original = updater.stage_update(release)
    original_pointer = (tmp_path / "staged.json").read_bytes()

    def fail_download(release, downloads_dir):
        raise su.SimulatorDownloadError("replacement download failed")

    monkeypatch.setattr(updater, "_download", fail_download)
    with pytest.raises(su.SimulatorDownloadError, match="replacement download failed"):
        updater.stage_update(release)

    assert pathlib.Path(original["staging_dir"]).is_dir()
    assert pathlib.Path(original["executable"]).is_file()
    assert (tmp_path / "staged.json").read_bytes() == original_pointer


def test_same_tag_restage_swaps_pointer_then_removes_old_staging(tmp_path, monkeypatch):
    old_payload = mac_zip_bytes(content=b"#!/bin/sh\necho old\n")
    old_release = make_release(asset_size=len(old_payload), asset_sha256=digest_of(old_payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(old_payload))
    updater = su.SimulatorUpdater(root=str(tmp_path), platform="darwin")
    original = updater.stage_update(old_release)
    new_payload = mac_zip_bytes(content=b"#!/bin/sh\necho new\n")
    new_release = make_release(asset_size=len(new_payload), asset_sha256=digest_of(new_payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(new_payload))

    replacement = updater.stage_update(new_release)

    assert replacement["staging_dir"] != original["staging_dir"]
    assert pathlib.Path(replacement["executable"]).read_bytes() == b"#!/bin/sh\necho new\n"
    assert json.loads((tmp_path / "staged.json").read_text())["staging_dir"] == replacement["staging_dir"]
    assert not pathlib.Path(original["staging_dir"]).exists()


def test_stage_resumes_interrupted_download(tmp_path, monkeypatch):
    payload = mac_zip_bytes()
    release = make_release(asset_size=len(payload), asset_sha256=digest_of(payload))
    state = {"calls": 0}

    def handler(request, timeout):
        state["calls"] += 1
        if state["calls"] == 1:
            assert request.get_header("Range") is None
            return InterruptedResponse(payload, len(payload) // 2)
        part_path = tmp_path / "downloads" / "v25.10.06-DonkeySimMac.zip.part"
        part_size = part_path.stat().st_size
        assert request.get_header("Range") == "bytes=%d-" % part_size
        return FakeResponse(payload[part_size:], status=206)

    install_urlopen(monkeypatch, handler)
    updater = su.SimulatorUpdater(root=str(tmp_path))

    with pytest.raises(su.SimulatorDownloadError, match="partial kept"):
        updater.stage_update(release)
    assert (tmp_path / "downloads" / "v25.10.06-DonkeySimMac.zip.part").exists()

    staged = updater.stage_update(release)
    assert state["calls"] == 2
    assert staged["tag"] == "v25.10.06"
    downloaded = (tmp_path / "downloads" / "v25.10.06-DonkeySimMac.zip").read_bytes()
    assert downloaded == payload
    assert not (tmp_path / "downloads" / "v25.10.06-DonkeySimMac.zip.part").exists()


def test_stage_restarts_when_server_ignores_range(tmp_path, monkeypatch):
    payload = mac_zip_bytes()
    release = make_release(asset_size=len(payload), asset_sha256=digest_of(payload))
    state = {"calls": 0}

    def handler(request, timeout):
        state["calls"] += 1
        if state["calls"] == 1:
            return InterruptedResponse(payload, len(payload) // 3)
        return FakeResponse(payload, status=200)

    install_urlopen(monkeypatch, handler)
    updater = su.SimulatorUpdater(root=str(tmp_path))

    with pytest.raises(su.SimulatorDownloadError):
        updater.stage_update(release)
    updater.stage_update(release)

    downloaded = (tmp_path / "downloads" / "v25.10.06-DonkeySimMac.zip").read_bytes()
    assert downloaded == payload


def test_stage_digest_mismatch_discards_part_and_raises(tmp_path, monkeypatch):
    payload = mac_zip_bytes()
    tampered = payload[:-1] + bytes([payload[-1] ^ 0xFF])
    release = make_release(asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(tampered))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    with pytest.raises(su.SimulatorDownloadError, match="sha256 mismatch"):
        updater.stage_update(release)
    assert not (tmp_path / "downloads" / "v25.10.06-DonkeySimMac.zip.part").exists()
    assert not (tmp_path / "downloads" / "v25.10.06-DonkeySimMac.zip").exists()
    assert not (tmp_path / "staged.json").exists()


def test_stage_size_mismatch_raises(tmp_path, monkeypatch):
    payload = mac_zip_bytes()
    release = make_release(asset_size=len(payload) + 7, asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    with pytest.raises(su.SimulatorDownloadError, match="size mismatch"):
        updater.stage_update(release)


def test_stage_progress_callback_reports_bytes(tmp_path, monkeypatch):
    payload = mac_zip_bytes()
    release = make_release(asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    reports = []
    updater = su.SimulatorUpdater(root=str(tmp_path), progress=lambda done, total: reports.append((done, total)))

    updater.stage_update(release)

    assert reports
    assert reports[-1] == (len(payload), len(payload))
    assert all(b >= a for (a, _), (b, _) in zip(reports, reports[1:]))


def test_stage_progress_callback_may_clean_without_deadlock(tmp_path):
    zip_path = write_zip(
        tmp_path / "progress.zip",
        {"DonkeySimMac/donkey_sim.app/Contents/MacOS/donkey_sim": b"#!/bin/sh\n"},
    )
    root = tmp_path / "managed"
    script = (
        "import hashlib, importlib.util, pathlib\n"
        "p = pathlib.Path(%r)\n" % str(_MODULE_FILE)
        + "spec = importlib.util.spec_from_file_location('gym_donkeycar.core.simulator_updater', p)\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(m)\n"
        "payload = pathlib.Path(%r).read_bytes()\n" % str(zip_path) + "class Response:\n"
        "    status = 200\n"
        "    def read(self, size=-1):\n"
        "        data, self._payload = self._payload[:size], self._payload[size:]\n"
        "        return data\n"
        "    def close(self): pass\n"
        "def urlopen(request, timeout=None):\n"
        "    response = Response()\n"
        "    response._payload = payload\n"
        "    return response\n"
        "m.urllib.request.urlopen = urlopen\n"
        "called = []\n"
        "def progress(done, total):\n"
        "    if not called:\n"
        "        called.append(True)\n"
        "        updater.clean()\n"
        "updater = m.SimulatorUpdater(root=%r, progress=progress)\n" % str(root)
        + "release = m.SimulatorRelease('v1', 'DonkeySimMac.zip', 'https://downloads.invalid/x', len(payload), "
        "'sha256:' + hashlib.sha256(payload).hexdigest(), '')\n"
        "staged = updater.stage_update(release)\n"
        "assert called and pathlib.Path(staged['staging_dir']).is_dir()\n"
        "print('ok')\n"
    )

    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=15, check=False)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_stage_progress_callback_cannot_recursively_stage(tmp_path):
    zip_path = write_zip(
        tmp_path / "recursive-progress.zip",
        {"DonkeySimMac/donkey_sim.app/Contents/MacOS/donkey_sim": b"#!/bin/sh\n"},
    )
    root = tmp_path / "managed"
    script = (
        "import hashlib, importlib.util, pathlib\n"
        "p = pathlib.Path(%r)\n" % str(_MODULE_FILE)
        + "spec = importlib.util.spec_from_file_location('gym_donkeycar.core.simulator_updater', p)\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(m)\n"
        "payload = pathlib.Path(%r).read_bytes()\n" % str(zip_path) + "class Response:\n"
        "    status = 200\n"
        "    def read(self, size=-1):\n"
        "        data, self._payload = self._payload[:size], self._payload[size:]\n"
        "        return data\n"
        "    def close(self): pass\n"
        "def urlopen(request, timeout=None):\n"
        "    response = Response()\n"
        "    response._payload = payload\n"
        "    return response\n"
        "m.urllib.request.urlopen = urlopen\n"
        "release = m.SimulatorRelease('v1', 'DonkeySimMac.zip', 'https://downloads.invalid/x', len(payload), "
        "'sha256:' + hashlib.sha256(payload).hexdigest(), '')\n"
        "def progress(done, total):\n"
        "    updater.stage_update(release)\n"
        "updater = m.SimulatorUpdater(root=%r, progress=progress)\n" % str(root) + "updater.stage_update(release)\n"
    )

    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=5, check=False)

    assert result.returncode != 0
    assert "recursive stage_update()" in result.stderr
    assert not list(root.glob(".staging-*"))
    assert not (root / "staged.json").exists()


def test_stage_reuses_verified_existing_download(tmp_path, monkeypatch):
    payload = mac_zip_bytes()
    release = make_release(asset_size=len(payload), asset_sha256=digest_of(payload))
    downloads = tmp_path / "downloads"
    downloads.mkdir(parents=True)
    (downloads / "v25.10.06-DonkeySimMac.zip").write_bytes(payload)
    calls = install_urlopen(monkeypatch, lambda request, timeout: AssertionError("network accessed"))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    updater.stage_update(release)

    assert calls == []


def test_stage_redownloads_corrupt_existing_download(tmp_path, monkeypatch):
    payload = mac_zip_bytes()
    release = make_release(asset_size=len(payload), asset_sha256=digest_of(payload))
    downloads = tmp_path / "downloads"
    downloads.mkdir(parents=True)
    (downloads / "v25.10.06-DonkeySimMac.zip").write_bytes(b"corrupted bytes")
    calls = install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    updater.stage_update(release)

    assert len(calls) == 1
    downloaded_hash = hashlib.sha256((downloads / "v25.10.06-DonkeySimMac.zip").read_bytes()).hexdigest()
    assert downloaded_hash == hashlib.sha256(payload).hexdigest()


def test_stage_rate_limit_during_download_raises(tmp_path, monkeypatch):
    release = make_release()
    install_urlopen(monkeypatch, lambda request, timeout: http_error(request.full_url, 403, "Forbidden"))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    with pytest.raises(su.SimulatorRateLimitError):
        updater.stage_update(release)
    assert not (tmp_path / "staged.json").exists()


# ---------------------------------------------------------------------------
# safe extraction: zip-slip, symlinks, executable discovery
# ---------------------------------------------------------------------------


def test_extract_rejects_absolute_paths(tmp_path):
    updater = su.SimulatorUpdater(root=str(tmp_path))
    for name in ("/absolute/path.txt", "//server/share.txt", "C:/evil.txt", "C:\\evil.txt"):
        zip_path = write_zip(tmp_path / "abs.zip", {name: b"x"})
        staging = tmp_path / "staging"
        staging.mkdir(exist_ok=True)
        with pytest.raises(su.SimulatorUpdateError, match="absolute"):
            updater._extract(zip_path, staging)
    assert not (tmp_path / "path.txt").exists()
    assert not (tmp_path / "evil.txt").exists()


def test_extract_rejects_parent_traversal(tmp_path):
    updater = su.SimulatorUpdater(root=str(tmp_path))
    for name in ("../evil.txt", "a/../../evil.txt", "..\\evil.txt", "a/..\\evil.txt"):
        zip_path = write_zip(tmp_path / "trav.zip", {name: b"x"})
        staging = tmp_path / "staging"
        staging.mkdir(exist_ok=True)
        with pytest.raises(su.SimulatorUpdateError, match="escapes"):
            updater._extract(zip_path, staging)
    assert not (tmp_path / "evil.txt").exists()


def test_stage_rejects_normalized_duplicate_executable_entries(tmp_path, monkeypatch):
    entry = "DonkeySimMac/donkey_sim.app/Contents/MacOS/donkey_sim"
    duplicate = "./DonkeySimMac//donkey_sim.app/Contents/./MacOS/donkey_sim"
    payload = write_zip_entries(tmp_path / "duplicate.zip", [(entry, b"first"), (duplicate, b"second")]).read_bytes()
    release = make_release(asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    with pytest.raises(su.SimulatorUpdateError, match="duplicate"):
        updater.stage_update(release)

    assert not list(tmp_path.glob(".staging-*"))
    assert not (tmp_path / "staged.json").exists()


def test_stage_rejects_case_colliding_executable_entries(tmp_path, monkeypatch):
    entries = [
        ("DonkeySimMac/donkey_sim.app/Contents/MacOS/donkey_sim", b"first"),
        ("donkeysimmac/donkey_sim.app/Contents/MacOS/donkey_sim", b"second"),
    ]
    payload = write_zip_entries(tmp_path / "case.zip", entries).read_bytes()
    release = make_release(asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    with pytest.raises(su.SimulatorUpdateError, match="case-colliding"):
        updater.stage_update(release)

    assert not list(tmp_path.glob(".staging-*"))
    assert not (tmp_path / "staged.json").exists()


@pytest.mark.parametrize(
    "entries",
    [
        [("foo", b"file"), ("foo/bar", b"child")],
        [("foo/bar", b"child"), ("foo", b"file")],
    ],
)
def test_extract_rejects_file_directory_conflicts(tmp_path, entries):
    zip_path = write_zip_entries(tmp_path / "conflict.zip", entries)
    staging = tmp_path / "staging"
    staging.mkdir()

    with pytest.raises(su.SimulatorUpdateError, match="conflicts"):
        su.SimulatorUpdater(root=str(tmp_path))._extract(zip_path, staging)

    assert list(staging.iterdir()) == []


def test_stage_normalizes_backslash_and_dot_components(tmp_path, monkeypatch):
    entry = r".\DonkeySimMac\\donkey_sim.app\.\Contents\\MacOS\donkey_sim"
    payload = write_zip_entries(tmp_path / "backslash.zip", [(entry, b"#!/bin/sh\n")]).read_bytes()
    release = make_release(asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    staged = updater.stage_update(release)

    expected = pathlib.Path(staged["staging_dir"]) / "DonkeySimMac" / "donkey_sim.app" / "Contents" / "MacOS" / "donkey_sim"
    assert pathlib.Path(staged["executable"]) == expected
    assert expected.read_bytes() == b"#!/bin/sh\n"
    assert not any("\\" in part for path in pathlib.Path(staged["staging_dir"]).rglob("*") for part in path.parts)


def test_extract_rejects_symlink_entries(tmp_path):
    updater = su.SimulatorUpdater(root=str(tmp_path))
    zip_path = write_zip_with_symlink(tmp_path / "link.zip", "DonkeySimMac/link.txt", "/etc/passwd")
    staging = tmp_path / "staging"
    staging.mkdir()
    with pytest.raises(su.SimulatorUpdateError, match="symbolic link"):
        updater._extract(zip_path, staging)
    assert not (tmp_path / "staging" / "DonkeySimMac" / "link.txt").exists()


def test_extract_rejects_reserved_version_metadata(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("DonkeySimMac/donkey_sim.app/Contents/MacOS/donkey_sim", b"#!/bin/sh\n")
        archive.writestr("./version.json", json.dumps({"tag": "v999"}))
    payload = buffer.getvalue()
    release = make_release(tag="v1", asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    with pytest.raises(su.SimulatorUpdateError, match="reserved version metadata"):
        updater.stage_update(release)

    assert not list(tmp_path.glob(".staging-*"))
    assert not (tmp_path / "staged.json").exists()


@pytest.mark.parametrize("budget", ["entry", "cumulative", "count"])
def test_stage_enforces_extraction_budgets(tmp_path, monkeypatch, budget):
    files = {
        "DonkeySimMac/donkey_sim.app/Contents/MacOS/donkey_sim": b"#!/bin/sh\n",
        "DonkeySimMac/large.bin": b"x" * 2048,
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    payload = buffer.getvalue()
    if budget == "entry":
        monkeypatch.setattr(su, "_MAX_ZIP_ENTRY_BYTES", 1024)
        message = "per-entry size limit"
    elif budget == "cumulative":
        monkeypatch.setattr(su, "_MAX_ZIP_TOTAL_BYTES", 1024)
        message = "cumulative size limit"
    else:
        monkeypatch.setattr(su, "_MAX_ZIP_ENTRIES", 1)
        message = "entry-count limit"
    release = make_release(asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    with pytest.raises(su.SimulatorUpdateError, match=message):
        updater.stage_update(release)

    assert not list(tmp_path.glob(".staging-*"))
    assert not (tmp_path / "staged.json").exists()


def test_stage_wraps_invalid_utf8_zip_name_and_cleans_staging(tmp_path, monkeypatch):
    zip_path = write_zip_with_invalid_utf8_name(
        tmp_path / "invalid-name.zip",
        "DonkeySimMac/donkey_sim.app/Contents/MacOS/donkey_sim",
        b"#!/bin/sh\n",
    )
    payload = zip_path.read_bytes()
    release = make_release(asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    with pytest.raises(su.SimulatorUpdateError, match="not a valid zip"):
        updater.stage_update(release)

    assert not list(tmp_path.glob(".staging-*"))
    assert not (tmp_path / "staged.json").exists()


def test_stage_wraps_corrupt_deflate_and_cleans_staging(tmp_path, monkeypatch):
    entry = "DonkeySimMac/donkey_sim.app/Contents/MacOS/donkey_sim"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(entry, b"#!/bin/sh\nexit 0\n" * 32)
    payload = bytearray(buffer.getvalue())
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        info = archive.getinfo(entry)
    name_length, extra_length = struct.unpack_from("<HH", payload, info.header_offset + 26)
    data_offset = info.header_offset + 30 + name_length + extra_length
    payload[data_offset] = (payload[data_offset] & 0xF8) | 0x07  # invalid DEFLATE block type
    payload = bytes(payload)
    release = make_release(asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    with pytest.raises(su.SimulatorUpdateError, match="failed to extract"):
        updater.stage_update(release)

    assert not list(tmp_path.glob(".staging-*"))
    assert not (tmp_path / "staged.json").exists()


def test_extract_preserves_safe_helper_permissions(tmp_path):
    zip_path = tmp_path / "modes.zip"
    with zipfile.ZipFile(str(zip_path), "w") as archive:
        helper = zipfile.ZipInfo("DonkeySimLinux/helper")
        helper.create_system = 3
        helper.external_attr = (stat.S_IFREG | 0o4751) << 16
        archive.writestr(helper, b"#!/bin/sh\n")
        data = zipfile.ZipInfo("DonkeySimLinux/data.txt")
        data.create_system = 3
        data.external_attr = (stat.S_IFREG | 0o640) << 16
        archive.writestr(data, b"data")
    staging = tmp_path / "staging"
    staging.mkdir()

    su.SimulatorUpdater(root=str(tmp_path))._extract(zip_path, staging)

    assert stat.S_IMODE((staging / "DonkeySimLinux" / "helper").stat().st_mode) == 0o751
    assert stat.S_IMODE((staging / "DonkeySimLinux" / "data.txt").stat().st_mode) == 0o640


def test_stage_hostile_tag_cannot_escape_root(tmp_path, monkeypatch):
    payload = mac_zip_bytes()
    release = make_release(tag="../../evil", asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    staged = updater.stage_update(release)

    root = tmp_path.resolve()
    staging_dir = pathlib.Path(staged["staging_dir"]).resolve()
    assert staging_dir.parent == root
    assert not staged["safe_tag"].startswith(".")
    assert staged["safe_tag"] not in (".", "..")
    assert "/" not in staged["safe_tag"]
    assert "\\" not in staged["safe_tag"]


def test_stage_linux_executable_discovery(tmp_path, monkeypatch):
    files = {"DonkeySimLinux/readme.txt": b"hi", "DonkeySimLinux/bin/donkey_sim": b"#!/bin/sh\n"}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    payload = buffer.getvalue()
    release = make_release(asset_name="DonkeySimLinux.zip", asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path), platform="linux")

    staged = updater.stage_update(release)

    assert staged["executable"].endswith("DonkeySimLinux/bin/donkey_sim")
    assert os.access(staged["executable"], os.X_OK)


def test_stage_windows_prefers_donkey_sim_exe(tmp_path, monkeypatch):
    files = {"DonkeySimWin/other.exe": b"x", "DonkeySimWin/donkey_sim.exe": b"x"}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    payload = buffer.getvalue()
    release = make_release(asset_name="DonkeySimWin.zip", asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path), platform="win32")

    staged = updater.stage_update(release)

    assert staged["executable"].endswith("donkey_sim.exe")


def test_stage_windows_falls_back_to_any_donkey_sim_exe(tmp_path, monkeypatch):
    files = {"DonkeySimWin/donkey_sim_launcher.exe": b"x", "DonkeySimWin/other.exe": b"x"}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    payload = buffer.getvalue()
    release = make_release(asset_name="DonkeySimWin.zip", asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path), platform="win32")

    staged = updater.stage_update(release)

    assert staged["executable"].endswith("donkey_sim_launcher.exe")


def test_stage_windows_rejects_archive_with_only_unrelated_exes(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("DonkeySimWin/UnityCrashHandler64.exe", b"x")
    payload = buffer.getvalue()
    release = make_release(asset_name="DonkeySimWin.zip", asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path), platform="win32")

    with pytest.raises(su.SimulatorUpdateError, match="Donkey Sim.exe"):
        updater.stage_update(release)

    assert not (tmp_path / "staged.json").exists()
    assert not list(tmp_path.glob(".staging-*"))


def test_stage_mac_discovers_renamed_app_bundle(tmp_path, monkeypatch):
    payload = mac_zip_bytes(entry="DonkeySimMac/Donkey Sim.app/Contents/MacOS/Donkey Sim")
    release = make_release(asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path), platform="darwin")

    staged = updater.stage_update(release)

    assert staged["executable"].endswith("Donkey Sim.app/Contents/MacOS/Donkey Sim")
    assert os.access(staged["executable"], os.X_OK)


def test_stage_mac_prefers_renamed_bundle_over_legacy(tmp_path, monkeypatch):
    entries = {
        "DonkeySimMac/donkey_sim.app/Contents/MacOS/donkey_sim": b"#!/bin/sh\nexit 0\n",
        "DonkeySimMac/Donkey Sim.app/Contents/MacOS/Donkey Sim": b"#!/bin/sh\nexit 0\n",
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    payload = buffer.getvalue()
    release = make_release(asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path), platform="darwin")

    staged = updater.stage_update(release)

    assert staged["executable"].endswith("Donkey Sim.app/Contents/MacOS/Donkey Sim")


def test_stage_mac_skips_macosx_apple_double_entries(tmp_path, monkeypatch):
    entries = {
        "__MACOSX/donkey_sim.app/Contents/MacOS/.__donkey_sim": b"junk",
        "DonkeySimMac/donkey_sim.app/Contents/MacOS/donkey_sim": b"#!/bin/sh\nexit 0\n",
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    payload = buffer.getvalue()
    release = make_release(asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path), platform="darwin")

    staged = updater.stage_update(release)

    assert staged["executable"].endswith("DonkeySimMac/donkey_sim.app/Contents/MacOS/donkey_sim")


def test_stage_windows_discovers_renamed_exe(tmp_path, monkeypatch):
    files = {"DonkeySimWin/UnityCrashHandler64.exe": b"x", "DonkeySimWin/Donkey Sim.exe": b"x"}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    payload = buffer.getvalue()
    release = make_release(asset_name="DonkeySimWin.zip", asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path), platform="win32")

    staged = updater.stage_update(release)

    assert staged["executable"].endswith("Donkey Sim.exe")


def test_stage_linux_discovers_renamed_binary(tmp_path, monkeypatch):
    files = {"DonkeySimLinux/readme.txt": b"hi", "DonkeySimLinux/Donkey Sim.x86_64": b"#!/bin/sh\n"}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    payload = buffer.getvalue()
    release = make_release(asset_name="DonkeySimLinux.zip", asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path), platform="linux")

    staged = updater.stage_update(release)

    assert staged["executable"].endswith("Donkey Sim.x86_64")
    assert os.access(staged["executable"], os.X_OK)


def test_stage_no_executable_raises_and_cleans_staging(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("readme.txt", "no simulator here")
    payload = buffer.getvalue()
    release = make_release(asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    with pytest.raises(su.SimulatorUpdateError, match="executable"):
        updater.stage_update(release)
    assert not list(tmp_path.glob(".staging-*"))
    assert not (tmp_path / "staged.json").exists()


def test_stage_invalid_zip_raises(tmp_path, monkeypatch):
    payload = b"this is not a zip archive"
    release = make_release(asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    with pytest.raises(su.SimulatorUpdateError, match="not a valid zip"):
        updater.stage_update(release)
    assert not (tmp_path / "staged.json").exists()


# ---------------------------------------------------------------------------
# apply: rename, current.json, pid wait, reuse, corruption
# ---------------------------------------------------------------------------


def _stage_via_fake(tmp_path, monkeypatch, platform="darwin", tag="v25.10.06"):
    if platform == "darwin":
        payload = mac_zip_bytes()
        asset_name = "DonkeySimMac.zip"
    else:
        files = {"DonkeySimLinux/donkey_sim": b"#!/bin/sh\n"}
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for name, content in files.items():
                archive.writestr(name, content)
        payload = buffer.getvalue()
        asset_name = "DonkeySimLinux.zip"
    release = make_release(tag=tag, asset_name=asset_name, asset_size=len(payload), asset_sha256=digest_of(payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(payload))
    updater = su.SimulatorUpdater(root=str(tmp_path), platform=platform)
    updater.stage_update(release)
    return updater


def test_apply_moves_staging_and_writes_current(tmp_path, monkeypatch):
    updater = _stage_via_fake(tmp_path, monkeypatch)

    record = updater.apply_staged_update()

    version_dir = tmp_path / "versions" / "v25.10.06"
    assert record.tag == "v25.10.06"
    assert pathlib.Path(record.executable).is_file()
    assert record.executable.startswith(str(version_dir))
    assert record.executable.endswith("donkey_sim.app/Contents/MacOS/donkey_sim")
    assert (version_dir / "version.json").is_file()
    assert not (tmp_path / "staged.json").exists()
    assert not list(tmp_path.glob(".staging-*"))
    current = json.loads((tmp_path / "current.json").read_text())
    assert current["tag"] == "v25.10.06"
    assert current["executable"] == record.executable
    installed = updater.get_installed()
    assert installed.tag == "v25.10.06"
    assert installed.executable == record.executable


def test_apply_reuses_only_verified_identical_version_dir(tmp_path, monkeypatch):
    updater = _stage_via_fake(tmp_path, monkeypatch)
    first = updater.apply_staged_update()
    payload = mac_zip_bytes()
    release = make_release(asset_size=len(payload), asset_sha256=digest_of(payload))
    updater.stage_update(release)

    record = updater.apply_staged_update()

    assert record.executable == first.executable
    assert (tmp_path / "staged.json").exists() is False
    assert not list(tmp_path.glob(".staging-*"))


def test_apply_rejects_unverified_existing_target(tmp_path, monkeypatch):
    updater = _stage_via_fake(tmp_path, monkeypatch)
    staged = json.loads((tmp_path / "staged.json").read_text())
    attacker = tmp_path / "versions" / "v25.10.06" / "DonkeySimMac" / "donkey_sim.app" / "Contents" / "MacOS" / "donkey_sim"
    attacker.parent.mkdir(parents=True)
    attacker.write_bytes(b"attacker executable")

    with pytest.raises(su.SimulatorUpdateError, match="unverified"):
        updater.apply_staged_update()

    assert attacker.read_bytes() == b"attacker executable"
    assert pathlib.Path(staged["staging_dir"]).is_dir()
    assert not (tmp_path / "current.json").exists()


def test_apply_rejects_changed_bytes_under_same_tag(tmp_path, monkeypatch):
    updater = _stage_via_fake(tmp_path, monkeypatch)
    original = updater.apply_staged_update()
    original_current = (tmp_path / "current.json").read_bytes()
    original_metadata = (tmp_path / "versions" / "v25.10.06" / "version.json").read_bytes()
    new_payload = mac_zip_bytes(content=b"#!/bin/sh\necho changed\n")
    new_release = make_release(asset_size=len(new_payload), asset_sha256=digest_of(new_payload))
    install_urlopen(monkeypatch, lambda request, timeout: FakeResponse(new_payload))
    staged = updater.stage_update(new_release)

    with pytest.raises(su.SimulatorUpdateError, match="does not match staged release"):
        updater.apply_staged_update()

    assert pathlib.Path(original.executable).read_bytes() == b"#!/bin/sh\nexit 0\n"
    assert (tmp_path / "current.json").read_bytes() == original_current
    assert (tmp_path / "versions" / "v25.10.06" / "version.json").read_bytes() == original_metadata
    assert pathlib.Path(staged["staging_dir"]).is_dir()
    assert (tmp_path / "staged.json").is_file()


@pytest.mark.parametrize("location", ["outside", "non-staging-root-child"])
def test_apply_rejects_illegitimate_staging_directory(tmp_path, location):
    root = tmp_path / "managed"
    root.mkdir()
    victim = tmp_path / "outside" if location == "outside" else root / "victim"
    victim.mkdir()
    executable = victim / "donkey_sim"
    executable.write_bytes(b"keep me")
    (root / "staged.json").write_text(json.dumps({"tag": "v1", "staging_dir": str(victim), "executable": str(executable)}))

    with pytest.raises(su.SimulatorUpdateError, match="staging directory"):
        su.SimulatorUpdater(root=str(root)).apply_staged_update()

    assert executable.read_bytes() == b"keep me"
    assert victim.is_dir()


def test_apply_rejects_staging_symlink_to_outside_directory(tmp_path):
    root = tmp_path / "managed"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    executable = outside / "donkey_sim"
    executable.write_bytes(b"keep me")
    staging_link = root / ".staging-v1-abcdef"
    try:
        staging_link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks are unavailable")
    (root / "staged.json").write_text(
        json.dumps({"tag": "v1", "staging_dir": str(staging_link), "executable": str(executable)})
    )

    with pytest.raises(su.SimulatorUpdateError, match="staging directory"):
        su.SimulatorUpdater(root=str(root)).apply_staged_update()

    assert executable.read_bytes() == b"keep me"
    assert staging_link.is_symlink()


def test_apply_rejects_staged_executable_symlink_escape(tmp_path):
    root = tmp_path / "managed"
    staging_dir = root / ".staging-v1-abcdef"
    staging_dir.mkdir(parents=True)
    outside = tmp_path / "outside-donkey_sim"
    outside.write_bytes(b"keep me")
    executable_link = staging_dir / "donkey_sim"
    try:
        executable_link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("file symlinks are unavailable")
    (root / "staged.json").write_text(
        json.dumps({"tag": "v1", "staging_dir": str(staging_dir), "executable": str(executable_link)})
    )

    with pytest.raises(su.SimulatorUpdateError, match="escapes"):
        su.SimulatorUpdater(root=str(root)).apply_staged_update()

    assert outside.read_bytes() == b"keep me"
    assert executable_link.is_symlink()


def test_apply_rejects_colliding_installed_tag(tmp_path, monkeypatch):
    updater = _stage_via_fake(tmp_path, monkeypatch, tag="v1/2")
    staged = json.loads((tmp_path / "staged.json").read_text())
    version_dir, _ = make_installed_version(tmp_path, "v1_2")
    (version_dir / "PREEXISTING").write_text("keep me")

    with pytest.raises(su.SimulatorUpdateError, match="collid"):
        updater.apply_staged_update()

    assert (version_dir / "PREEXISTING").read_text() == "keep me"
    assert pathlib.Path(staged["staging_dir"]).is_dir()
    assert not (tmp_path / "current.json").exists()


def test_apply_rolls_back_move_when_current_write_fails(tmp_path, monkeypatch):
    updater = _stage_via_fake(tmp_path, monkeypatch)
    staged = json.loads((tmp_path / "staged.json").read_text())
    staging_dir = pathlib.Path(staged["staging_dir"])
    target = tmp_path / "versions" / "v25.10.06"
    original_atomic_write = su._atomic_write_json

    def fail_current(path, data):
        if path == updater.current_path:
            raise su.SimulatorUpdateError("cannot write current.json: injected failure")
        return original_atomic_write(path, data)

    monkeypatch.setattr(su, "_atomic_write_json", fail_current)
    with pytest.raises(su.SimulatorUpdateError, match="current.json"):
        updater.apply_staged_update()

    assert not target.exists()
    assert staging_dir.is_dir()
    assert pathlib.Path(staged["executable"]).is_file()
    assert json.loads((tmp_path / "staged.json").read_text())["staging_dir"] == str(staging_dir)
    assert not (tmp_path / "current.json").exists()

    monkeypatch.setattr(su, "_atomic_write_json", original_atomic_write)
    record = updater.apply_staged_update()
    assert record.tag == "v25.10.06"
    assert target.is_dir()
    assert not (tmp_path / "staged.json").exists()


def test_apply_keeps_staging_when_reusing_target_and_current_write_fails(tmp_path, monkeypatch):
    updater = _stage_via_fake(tmp_path, monkeypatch)
    updater.apply_staged_update()
    original_current = (tmp_path / "current.json").read_bytes()
    payload = mac_zip_bytes()
    release = make_release(asset_size=len(payload), asset_sha256=digest_of(payload))
    updater.stage_update(release)
    staged = json.loads((tmp_path / "staged.json").read_text())
    staging_dir = pathlib.Path(staged["staging_dir"])
    original_atomic_write = su._atomic_write_json

    def fail_current(path, data):
        if path == updater.current_path:
            raise su.SimulatorUpdateError("cannot write current.json: injected failure")
        return original_atomic_write(path, data)

    monkeypatch.setattr(su, "_atomic_write_json", fail_current)
    with pytest.raises(su.SimulatorUpdateError, match="current.json"):
        updater.apply_staged_update()

    assert staging_dir.is_dir()
    assert (tmp_path / "staged.json").is_file()
    assert (tmp_path / "current.json").read_bytes() == original_current

    monkeypatch.setattr(su, "_atomic_write_json", original_atomic_write)
    record = updater.apply_staged_update()
    assert record.tag == "v25.10.06"
    assert not staging_dir.exists()
    assert not (tmp_path / "staged.json").exists()


def test_apply_repairs_metadata_when_move_rollback_fails(tmp_path, monkeypatch):
    updater = _stage_via_fake(tmp_path, monkeypatch)
    staged = json.loads((tmp_path / "staged.json").read_text())
    staging_dir = pathlib.Path(staged["staging_dir"])
    target = tmp_path / "versions" / "v25.10.06"
    original_atomic_write = su._atomic_write_json
    original_replace = su.os.replace

    def fail_current(path, data):
        if path == updater.current_path:
            raise su.SimulatorUpdateError("cannot write current.json: injected failure")
        return original_atomic_write(path, data)

    def fail_rollback(source, destination):
        if pathlib.Path(source) == target and pathlib.Path(destination) == staging_dir:
            raise OSError("injected rollback failure")
        return original_replace(source, destination)

    monkeypatch.setattr(su, "_atomic_write_json", fail_current)
    monkeypatch.setattr(su.os, "replace", fail_rollback)
    with pytest.raises(su.SimulatorUpdateError, match="use_version"):
        updater.apply_staged_update()

    assert target.is_dir()
    assert not staging_dir.exists()
    assert not (tmp_path / "staged.json").exists()

    monkeypatch.setattr(su, "_atomic_write_json", original_atomic_write)
    record = updater.use_version("v25.10.06")
    assert record.executable.startswith(str(target))
    assert updater.get_installed().tag == "v25.10.06"


def test_apply_without_staged_raises(tmp_path):
    updater = su.SimulatorUpdater(root=str(tmp_path))
    with pytest.raises(su.SimulatorUpdateError, match="no staged update"):
        updater.apply_staged_update()


def test_apply_corrupted_staged_raises(tmp_path):
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "staged.json").write_text("{broken")
    updater = su.SimulatorUpdater(root=str(tmp_path))
    with pytest.raises(su.SimulatorUpdateError, match="staged.json"):
        updater.apply_staged_update()


def test_apply_rejects_nonfinite_staged_asset_size(tmp_path):
    (tmp_path / "staged.json").write_text(
        json.dumps(
            {
                "tag": "v1",
                "staging_dir": str(tmp_path / ".staging-v1-test"),
                "executable": str(tmp_path / ".staging-v1-test" / "donkey_sim"),
                "asset_size": float("inf"),
            }
        )
    )

    with pytest.raises(su.SimulatorUpdateError, match="asset_size"):
        su.SimulatorUpdater(root=str(tmp_path)).apply_staged_update()


def test_apply_waits_for_pid(tmp_path, monkeypatch):
    updater = _stage_via_fake(tmp_path, monkeypatch)
    with spawn_sleeper(30) as sleeper:
        assert not su.wait_for_pid(sleeper.pid, timeout=0.2)
        with pytest.raises(su.SimulatorUpdateError, match="still running"):
            updater.apply_staged_update(pid=sleeper.pid, timeout=0.2)
        assert not (tmp_path / "current.json").exists()
        sleeper.terminate()
        sleeper.wait()
        record = updater.apply_staged_update(pid=sleeper.pid, timeout=5)
    assert record.tag == "v25.10.06"
    assert (tmp_path / "current.json").exists()


def test_apply_ignores_pid_none(tmp_path, monkeypatch):
    updater = _stage_via_fake(tmp_path, monkeypatch)
    record = updater.apply_staged_update(pid=None)
    assert record.tag == "v25.10.06"


def test_atomic_writes_leave_no_temp_files(tmp_path, monkeypatch):
    updater = _stage_via_fake(tmp_path, monkeypatch)
    updater.apply_staged_update()
    assert list(tmp_path.rglob("*.tmp-*")) == []


# ---------------------------------------------------------------------------
# install_update end to end
# ---------------------------------------------------------------------------


def test_install_update_end_to_end(tmp_path, monkeypatch):
    payload = mac_zip_bytes()
    release_payload = github_release_payload(size=len(payload), digest=digest_of(payload))
    calls = install_urlopen(
        monkeypatch,
        lambda request, timeout: (
            FakeResponse(json.dumps(release_payload).encode())
            if "api.github.com" in request.full_url
            else FakeResponse(payload)
        ),
    )
    updater = su.SimulatorUpdater(root=str(tmp_path))

    record = updater.install_update()

    assert record.tag == "v25.10.06"
    assert pathlib.Path(record.executable).is_file()
    assert updater.get_installed().tag == "v25.10.06"
    assert updater.check_for_update().update_available is False
    assert len(calls) == 2


# ---------------------------------------------------------------------------
# apply_staged_update concurrency
# ---------------------------------------------------------------------------


def test_apply_rejects_concurrently_replaced_staged_record(tmp_path, monkeypatch):
    first_payload = mac_zip_bytes(content=b"#!/bin/sh\necho first\n")
    second_payload = mac_zip_bytes(content=b"#!/bin/sh\necho second\n")
    first_release = make_release(tag="v1.0.0", asset_size=len(first_payload), asset_sha256=digest_of(first_payload))
    second_release = make_release(tag="v2.0.0", asset_size=len(second_payload), asset_sha256=digest_of(second_payload))
    responses = iter([FakeResponse(first_payload), FakeResponse(second_payload)])
    install_urlopen(monkeypatch, lambda request, timeout: next(responses))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    first_staged = updater.stage_update(first_release)
    updater.stage_update(second_release)

    with pytest.raises(su.SimulatorUpdateError, match="staged update changed"):
        updater.apply_staged_update(expected_staged=first_staged)

    assert json.loads((tmp_path / "staged.json").read_text())["tag"] == "v2.0.0"
    assert pathlib.Path(first_staged["staging_dir"]).is_dir()


# ---------------------------------------------------------------------------
# use_version
# ---------------------------------------------------------------------------


def test_use_version_switches_current(tmp_path):
    root = tmp_path
    _, old_executable = make_installed_version(root, "v1")
    _, new_executable = make_installed_version(root, "v2")
    write_current_json(root, "v2", str(new_executable))
    updater = su.SimulatorUpdater(root=str(root))

    record = updater.use_version("v1")

    assert record.tag == "v1"
    assert record.executable == str(old_executable)
    assert updater.get_installed().tag == "v1"
    assert json.loads((root / "current.json").read_text())["executable"] == str(old_executable)


def test_use_version_missing_raises(tmp_path):
    updater = su.SimulatorUpdater(root=str(tmp_path))
    with pytest.raises(su.SimulatorUpdateError, match="not installed"):
        updater.use_version("v9.9.9")


def test_use_version_rejects_traversal_tag(tmp_path):
    root = tmp_path
    make_installed_version(root, "v1")
    updater = su.SimulatorUpdater(root=str(root))
    with pytest.raises(su.SimulatorUpdateError):
        updater.use_version("../../etc")
    assert not (root / "versions" / "etc").exists()


def test_use_version_rejects_sanitized_tag_collision(tmp_path):
    version_dir, _ = make_installed_version(tmp_path, "v1_2")
    updater = su.SimulatorUpdater(root=str(tmp_path))

    with pytest.raises(su.SimulatorUpdateError, match="collid"):
        updater.use_version("v1/2")

    assert version_dir.is_dir()
    assert not (tmp_path / "current.json").exists()


# ---------------------------------------------------------------------------
# sanitize_tag
# ---------------------------------------------------------------------------


def test_sanitize_tag():
    assert su.sanitize_tag("v1.0") == "v1.0"
    assert su.sanitize_tag("release_2-rc.1") == "release_2-rc.1"
    assert su.sanitize_tag(".") == "unknown"
    assert su.sanitize_tag("..") == "unknown"
    for tag in ("", None, 123, "   "):
        with pytest.raises(su.SimulatorUpdateError, match="invalid"):
            su.sanitize_tag(tag)
    for hostile in ("../../etc/passwd", "..\\..\\windows", "/abs", "v1.0/"):
        safe = su.sanitize_tag(hostile)
        assert safe not in (".", "..")
        assert "/" not in safe and "\\" not in safe
        assert not safe.startswith(".")
    assert len(su.sanitize_tag("a" * 500)) <= 120


# ---------------------------------------------------------------------------
# clean
# ---------------------------------------------------------------------------


def _make_version_dirs(root, tags):
    for tag in tags:
        make_installed_version(root, tag)
    return [root / "versions" / su.sanitize_tag(tag) for tag in tags]


def test_clean_keeps_newest_and_protects_current(tmp_path):
    root = tmp_path
    oldest, middle, newest = _make_version_dirs(root, ["v1", "v2", "v3"])
    now = time.time()
    os.utime(str(oldest), (now - 300, now - 300))
    os.utime(str(middle), (now - 200, now - 200))
    os.utime(str(newest), (now - 100, now - 100))
    write_current_json(root, "v1", str(oldest / "DonkeySimMac" / "donkey_sim.app" / "Contents" / "MacOS" / "donkey_sim"))

    removed = su.SimulatorUpdater(root=str(root)).clean(keep_versions=2)

    assert removed == ["v2"]
    assert oldest.is_dir() and newest.is_dir()
    assert not middle.exists()


def test_clean_protects_staged_version(tmp_path):
    root = tmp_path
    old, new = _make_version_dirs(root, ["v1", "v2"])
    now = time.time()
    os.utime(str(old), (now - 200, now - 200))
    os.utime(str(new), (now - 100, now - 100))
    (root / "staged.json").write_text(
        json.dumps({"tag": "v1", "staging_dir": str(root / "staging-x"), "executable": str(root / "staging-x" / "s")})
    )

    removed = su.SimulatorUpdater(root=str(root)).clean(keep_versions=1)

    assert removed == ["v2"]
    assert old.is_dir()
    assert not new.exists()


def test_clean_rejects_symlinked_versions_root_and_preserves_external_victim(tmp_path):
    external = tmp_path / "external"
    external_version, _ = make_installed_version(external, "v1")
    victim = external_version / "victim.txt"
    victim.write_text("keep me")
    root = tmp_path / "managed"
    root.mkdir()
    try:
        (root / "versions").symlink_to(external, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks are unavailable")

    with pytest.raises(su.SimulatorUpdateError, match="symbolic link"):
        su.SimulatorUpdater(root=str(root)).clean(keep_versions=1)

    assert victim.read_text() == "keep me"
    assert (root / "versions").is_symlink()


def test_clean_protects_actual_current_executable_when_tag_mismatches(tmp_path):
    tagged = _make_version_dirs(tmp_path, ["v1"])[0]
    actual = _make_version_dirs(tmp_path, ["v2"])[0]
    actual_executable = actual / "DonkeySimMac" / "donkey_sim.app" / "Contents" / "MacOS" / "donkey_sim"
    write_current_json(tmp_path, "v1", str(actual_executable))
    now = time.time()
    os.utime(str(tagged), (now - 200, now - 200))
    os.utime(str(actual), (now - 100, now - 100))

    removed = su.SimulatorUpdater(root=str(tmp_path)).clean(keep_versions=1)

    assert removed == []
    assert tagged.is_dir()
    assert actual.is_dir()
    assert actual_executable.is_file()


def test_clean_protects_staging_directory_through_path_alias(tmp_path):
    _make_version_dirs(tmp_path, ["v2"])
    staging = tmp_path / ".staging-v2-abcdef"
    staging.mkdir()
    (staging / "payload").write_text("keep me")
    alias_parent = tmp_path / "alias"
    alias_parent.mkdir()
    aliased = alias_parent / ".." / staging.name
    (tmp_path / "staged.json").write_text(
        json.dumps({"tag": "v2", "staging_dir": str(aliased), "executable": str(staging / "payload")})
    )

    removed = su.SimulatorUpdater(root=str(tmp_path)).clean(keep_versions=1)

    assert removed == []
    assert (staging / "payload").read_text() == "keep me"


def test_clean_ignores_non_version_dirs(tmp_path):
    root = tmp_path
    version_dir, _ = make_installed_version(root, "v1")
    weird = root / "versions" / "weird name!!"
    weird.mkdir(parents=True)
    (weird / "keep.txt").write_text("x")
    now = time.time()
    os.utime(str(version_dir), (now - 100, now - 100))
    os.utime(str(weird), (now - 50, now - 50))

    removed = su.SimulatorUpdater(root=str(root)).clean(keep_versions=1)

    assert removed == []
    assert (weird / "keep.txt").is_file()


def test_clean_removes_orphan_staging_dirs(tmp_path):
    root = tmp_path
    orphan = root / ".staging-v9-abcdef"
    orphan.mkdir(parents=True)
    (orphan / "file").write_text("x")

    su.SimulatorUpdater(root=str(root)).clean(keep_versions=2)

    assert not orphan.exists()


def test_clean_raises_when_version_removal_fails(tmp_path, monkeypatch):
    root = tmp_path
    old, new = _make_version_dirs(root, ["v1", "v2"])
    os.utime(str(old), (time.time() - 200, time.time() - 200))
    os.utime(str(new), (time.time() - 100, time.time() - 100))

    def fail_rmtree(path, *args, **kwargs):
        raise OSError("injected deletion failure")

    monkeypatch.setattr(su.shutil, "rmtree", fail_rmtree)
    with pytest.raises(su.SimulatorUpdateError, match="cannot remove"):
        su.SimulatorUpdater(root=str(root)).clean(keep_versions=1)

    assert old.is_dir()


def test_clean_raises_when_orphan_staging_removal_fails(tmp_path, monkeypatch):
    orphan = tmp_path / ".staging-v9-abcdef"
    orphan.mkdir()

    def fail_rmtree(path, *args, **kwargs):
        raise OSError("injected deletion failure")

    monkeypatch.setattr(su.shutil, "rmtree", fail_rmtree)
    with pytest.raises(su.SimulatorUpdateError, match="cannot remove"):
        su.SimulatorUpdater(root=str(tmp_path)).clean(keep_versions=2)

    assert orphan.is_dir()


def test_clean_invalid_keep_raises(tmp_path):
    updater = su.SimulatorUpdater(root=str(tmp_path))
    for bad in (0, -1, True, "2"):
        with pytest.raises(su.SimulatorUpdateError, match="keep_versions"):
            updater.clean(keep_versions=bad)


def test_clean_tolerates_corrupted_current(tmp_path):
    root = tmp_path
    old, new = _make_version_dirs(root, ["v1", "v2"])
    now = time.time()
    os.utime(str(old), (now - 200, now - 200))
    os.utime(str(new), (now - 100, now - 100))
    (root / "current.json").write_text("{broken")

    removed = su.SimulatorUpdater(root=str(root)).clean(keep_versions=1)

    assert removed == ["v1"]
    assert new.is_dir()


# ---------------------------------------------------------------------------
# locking
# ---------------------------------------------------------------------------


def test_lock_serializes_concurrent_clean(tmp_path):
    fcntl = pytest.importorskip("fcntl", reason="POSIX flock required")
    root = tmp_path
    old, new = _make_version_dirs(root, ["v1", "v2"])
    now = time.time()
    os.utime(str(old), (now - 200, now - 200))
    os.utime(str(new), (now - 100, now - 100))

    script = (
        "import importlib.util, pathlib\n"
        "p = pathlib.Path(%r)\n" % str(_MODULE_FILE)
        + "spec = importlib.util.spec_from_file_location('gym_donkeycar.core.simulator_updater', p)\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(m)\n"
        "u = m.SimulatorUpdater(root=%r)\n" % str(root) + "print(u.clean(1))\n"
    )
    lock_file = open(str(root / "updates.lock"), "a+b")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        process = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        time.sleep(1.0)
        assert process.poll() is None, "clean() must block while another process holds updates.lock"
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        stdout, stderr = process.communicate(timeout=30)
    finally:
        lock_file.close()
        if "process" in locals() and process.poll() is None:
            process.terminate()
    assert process.returncode == 0, stderr.decode()
    assert "v1" in stdout.decode()


def test_lock_released_after_failed_stage(tmp_path, monkeypatch):
    fcntl = pytest.importorskip("fcntl", reason="POSIX flock required")
    release = make_release()
    install_urlopen(monkeypatch, lambda request, timeout: urllib.error.URLError("boom"))
    updater = su.SimulatorUpdater(root=str(tmp_path))

    with pytest.raises(su.SimulatorDownloadError):
        updater.stage_update(release)

    lock_file = open(str(tmp_path / "updates.lock"), "a+b")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    finally:
        lock_file.close()


def test_windows_lock_retries_contention_errors(tmp_path, monkeypatch):
    lock_calls = []
    sleeps = []

    def locking(fd, mode, count):
        lock_calls.append(mode)
        if mode == 1 and lock_calls.count(1) == 1:
            raise OSError(errno.EACCES, "lock contention")

    fake_msvcrt = SimpleNamespace(locking=locking, LK_NBLCK=1, LK_UNLCK=2)
    monkeypatch.setattr(su, "msvcrt", fake_msvcrt, raising=False)
    monkeypatch.setattr(su, "os", SimpleNamespace(name="nt", fstat=os.fstat))
    monkeypatch.setattr(su.time, "sleep", lambda seconds: sleeps.append(seconds))

    with su._FileLock(tmp_path / "updates.lock"):
        pass

    assert lock_calls == [1, 1, 2]
    assert sleeps == [0.25]


def test_windows_lock_raises_non_contention_errors_immediately(tmp_path, monkeypatch):
    lock_calls = []
    sleeps = []

    def locking(fd, mode, count):
        lock_calls.append(mode)
        raise OSError(errno.EIO, "lock device failure")

    fake_msvcrt = SimpleNamespace(locking=locking, LK_NBLCK=1, LK_UNLCK=2)
    monkeypatch.setattr(su, "msvcrt", fake_msvcrt, raising=False)
    monkeypatch.setattr(su, "os", SimpleNamespace(name="nt", fstat=os.fstat))
    monkeypatch.setattr(su.time, "sleep", lambda seconds: sleeps.append(seconds))

    with pytest.raises(OSError, match="lock device failure"):
        with su._FileLock(tmp_path / "updates.lock"):
            pass

    assert lock_calls == [1]
    assert sleeps == []


# ---------------------------------------------------------------------------
# wait_for_pid
# ---------------------------------------------------------------------------


def test_wait_for_pid_exited_process():
    with spawn_sleeper(0.3) as sleeper:
        sleeper.wait()
        assert su.wait_for_pid(sleeper.pid, timeout=5) is True


def test_wait_for_pid_live_process_times_out():
    with spawn_sleeper(30) as sleeper:
        started = time.monotonic()
        assert su.wait_for_pid(sleeper.pid, timeout=0.3) is False
        assert time.monotonic() - started < 5


def test_wait_for_pid_live_process_without_timeout():
    with spawn_sleeper(0.5) as sleeper:
        assert su.wait_for_pid(sleeper.pid) is True


def test_wait_for_pid_invalid_pids():
    assert su.wait_for_pid(0) is True
    assert su.wait_for_pid(-1) is True
    assert su.wait_for_pid(None) is True


# ---------------------------------------------------------------------------
# resolve_managed_executable
# ---------------------------------------------------------------------------


def test_resolve_managed_executable_missing_root(tmp_path):
    assert su.resolve_managed_executable(root=str(tmp_path / "nope")) is None


def test_resolve_managed_executable_valid(tmp_path):
    executable = tmp_path / "sim" / "donkey_sim"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"x")
    write_current_json(tmp_path, "v1", str(executable))

    assert su.resolve_managed_executable(root=str(tmp_path)) == str(executable)


def test_resolve_managed_executable_corrupted_raises(tmp_path):
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "current.json").write_text("{broken")
    with pytest.raises(su.SimulatorUpdateError, match="current.json"):
        su.resolve_managed_executable(root=str(tmp_path))


def test_resolve_managed_executable_gone_file(tmp_path):
    write_current_json(tmp_path, "v1", str(tmp_path / "gone" / "donkey_sim"))
    assert su.resolve_managed_executable(root=str(tmp_path)) is None
