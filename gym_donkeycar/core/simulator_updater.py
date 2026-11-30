"""Managed installation and updates for the Donkey Car simulator.

The Donkey Unity simulator ships as a GitHub release asset: ``DonkeySimMac.zip`` on macOS,
``DonkeySimWin.zip`` on Windows and ``DonkeySimLinux.zip`` on Linux.  This module downloads,
verifies and installs those assets into a managed directory and keeps the most recent
versions available for quick switching.

The managed directory (``~/.donkeycar/simulators`` by default) contains::

    versions/       installed simulator versions, one directory per tag
    downloads/      downloaded archives and their ``*.part`` partial files
    current.json    record of the version currently selected for use
    staged.json     a staged update waiting to be applied
    last_check.json cache of the most recent GitHub release lookup (24 h TTL)
    updates.lock    cross-process lock guarding mutating operations

Only the standard library is used.  The GitHub API is queried with ``urllib`` exactly once
per attempt (no automatic retries); HTTP 403 / 429 / abuse-detection responses raise
``SimulatorRateLimitError``.  Archives must carry a ``sha256:<hex>`` digest on their release
asset, or the download is refused.  Downloads resume through HTTP ``Range`` requests, are
verified against the digest and the asset size, and are moved into place atomically.
Extraction rejects absolute paths, ``..`` components and symbolic links.  A pending update
is staged under ``.staging-<safe-tag>-<uuid>`` and becomes live through
``apply_staged_update()``, which renames the staging directory into ``versions/`` and
atomically rewrites ``current.json``.
"""

import datetime
import errno
import filecmp
import hashlib
import json
import logging
import math
import os
import re
import shutil
import socket
import stat
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
import zipfile
import zlib
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

if os.name == "nt":
    import msvcrt
else:
    import fcntl

logger = logging.getLogger(__name__)
_download_lock_state = threading.local()

DEFAULT_SIMULATOR_UPDATE_REPO = "DonkeyDrift/gym-donkeycar"

_DEFAULT_CACHE_TTL_SECONDS = 24 * 60 * 60
_CHUNK_SIZE = 64 * 1024
_MAX_ZIP_ENTRIES = 50_000
_MAX_ZIP_ENTRY_BYTES = 1024 * 1024 * 1024
_MAX_ZIP_TOTAL_BYTES = 4 * 1024 * 1024 * 1024
_MAX_ASSET_SIZE = (1 << 63) - 1
_API_LATEST_URL = "https://api.github.com/repos/{repo}/releases/latest"
_API_RELEASES_URL = "https://api.github.com/repos/{repo}/releases?per_page=30"
_USER_AGENT = "gym-donkeycar-simulator-updater/1.0 (+https://github.com/DonkeyDrift/gym-donkeycar)"
_VERSION_METADATA_NAME = "version.json"
_SEMVER_RE = re.compile(
    r"^v?(\d+)\.(\d+)\.(\d+)" r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?" r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$"
)

_PLATFORM_ASSET_NAMES = {
    "darwin": "DonkeySimMac.zip",
    "win32": "DonkeySimWin.zip",
    "linux": "DonkeySimLinux.zip",
    "linux2": "DonkeySimLinux.zip",
}


def _normalized_sim_name(name: str) -> str:
    """Fold ``Donkey Sim`` and the legacy ``donkey_sim`` spellings together."""
    return name.lower().replace(" ", "_")


_SHA256_DIGEST_RE = re.compile(r"^sha256:([0-9a-fA-F]{64})$")
_SAFE_TAG_RE = re.compile(r"[^A-Za-z0-9._-]")
_MAX_TAG_LENGTH = 120


class SimulatorUpdateError(Exception):
    """Base class for all simulator update failures."""


class SimulatorDownloadError(SimulatorUpdateError):
    """Downloading or verifying a simulator asset failed."""


class SimulatorRateLimitError(SimulatorDownloadError):
    """GitHub refused the request (HTTP 403, rate limit, or abuse detection)."""


@dataclass
class SimulatorRelease:
    """A published simulator release and the asset to download for this platform."""

    tag: str
    asset_name: str
    asset_url: str
    asset_size: int
    asset_sha256: str
    published_at: str


@dataclass
class InstalledSimulator:
    """A simulator version installed in the managed directory."""

    tag: str
    executable: str
    asset_name: str
    asset_sha256: str
    asset_size: int
    installed_at: str


@dataclass
class UpdateCheck:
    """Result of checking the installed version against the latest release."""

    installed: Optional[InstalledSimulator]
    latest: Optional[SimulatorRelease]
    update_available: bool
    checked_at: str


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _coerce_asset_size(value: Any) -> int:
    """Return a finite, non-negative asset size that is safe on every supported platform."""
    if isinstance(value, bool):
        raise ValueError("asset_size must be an integer")
    if isinstance(value, int):
        size = value
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError("asset_size must be a finite integer")
        size = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text.isascii() or not text.isdigit():
            raise ValueError("asset_size must be a non-negative integer")
        size = int(text)
    else:
        raise ValueError("asset_size must be an integer")
    if size < 0 or size > _MAX_ASSET_SIZE:
        raise ValueError("asset_size must be between 0 and %d" % _MAX_ASSET_SIZE)
    return size


def _silent_unlink(path: Path) -> None:
    try:
        os.unlink(str(path))
    except OSError:
        pass


def _is_windows_lock_contention(exc: OSError) -> bool:
    return exc.errno in (errno.EACCES, errno.EAGAIN) or getattr(exc, "winerror", None) == 33


def _parse_semver(tag: Any) -> Optional[tuple]:
    """Return a SemVer precedence key, accepting the project's legacy zero-padded core."""
    if not isinstance(tag, str):
        return None
    match = _SEMVER_RE.match(tag.strip())
    if match is None:
        return None
    core = tuple(int(part) for part in match.groups()[:3])
    prerelease = match.group(4)
    if prerelease is None:
        return (core, 1, ())
    identifiers = []
    for identifier in prerelease.split("."):
        if identifier.isdigit():
            if len(identifier) > 1 and identifier.startswith("0"):
                return None
            identifiers.append((0, int(identifier)))
        else:
            identifiers.append((1, identifier))
    return (core, 0, tuple(identifiers))


def _tag_sort_key(entry: Any) -> tuple:
    """Comparable key for a release entry's tag using SemVer precedence when parseable."""
    tag = entry.get("tag_name") if isinstance(entry, dict) else None
    parsed = _parse_semver(tag)
    if parsed is None:
        return (0, (), tag if isinstance(tag, str) else "")
    return (1, parsed, tag)


def _version_is_newer(candidate: str, installed: str) -> bool:
    """Return whether ``candidate`` has higher SemVer precedence than ``installed``."""
    if candidate == installed:
        return False
    candidate_key = _parse_semver(candidate)
    installed_key = _parse_semver(installed)
    if candidate_key is not None and installed_key is not None:
        return candidate_key > installed_key
    # Preserve the historical behavior for non-version tags, where no ordering is defined.
    return True


def sanitize_tag(tag: Any) -> str:
    """Return ``tag`` as a directory name that can never escape the managed root."""
    if not isinstance(tag, str) or not tag.strip():
        raise SimulatorUpdateError("invalid simulator version tag: %r" % (tag,))
    safe = _SAFE_TAG_RE.sub("_", tag).lstrip(".")
    safe = safe.rstrip(". ")[:_MAX_TAG_LENGTH]
    return safe or "unknown"


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    """Write ``data`` as JSON to ``path`` atomically (temp file + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / ("%s.tmp-%s" % (path.name, uuid.uuid4().hex))
    try:
        with open(str(tmp_path), "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
    except OSError as exc:
        _silent_unlink(tmp_path)
        raise SimulatorUpdateError("cannot write %s: %s" % (path, exc)) from exc


def _load_json_file(path: Path) -> Dict[str, Any]:
    """Load a managed JSON file, raising a clear error instead of crashing on corruption."""
    try:
        with open(str(path), "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError, OverflowError, RecursionError) as exc:
        raise SimulatorUpdateError("cannot read %s: %s" % (path, exc)) from exc
    if not isinstance(data, dict):
        raise SimulatorUpdateError("invalid format in %s: expected a JSON object" % path)
    return data


def _installed_to_dict(record: InstalledSimulator) -> Dict[str, Any]:
    return {
        "tag": record.tag,
        "executable": record.executable,
        "asset_name": record.asset_name,
        "asset_sha256": record.asset_sha256,
        "asset_size": record.asset_size,
        "installed_at": record.installed_at,
    }


def _release_to_dict(release: SimulatorRelease) -> Dict[str, Any]:
    return {
        "tag": release.tag,
        "asset_name": release.asset_name,
        "asset_url": release.asset_url,
        "asset_size": release.asset_size,
        "asset_sha256": release.asset_sha256,
        "published_at": release.published_at,
    }


def _release_from_dict(data: Dict[str, Any]) -> SimulatorRelease:
    return SimulatorRelease(
        tag=data["tag"],
        asset_name=data["asset_name"],
        asset_url=data["asset_url"],
        asset_size=_coerce_asset_size(data["asset_size"]),
        asset_sha256=data["asset_sha256"],
        published_at=data["published_at"],
    )


def _parse_sha256_digest(value: Any, asset_name: str) -> str:
    """Return the hex digest from a ``sha256:<hex>`` value, refusing anything else."""
    match = _SHA256_DIGEST_RE.match(value or "")
    if match:
        return match.group(1)
    raise SimulatorDownloadError("asset %r has no valid 'sha256:<hex>' digest; refusing to download" % asset_name)


def _pid_exists_windows(pid: int) -> bool:
    import ctypes

    process_query_limited_information = 0x1000
    error_invalid_parameter = 87
    win_dll = getattr(ctypes, "WinDLL")
    get_last_error = getattr(ctypes, "get_last_error")
    kernel32 = win_dll("kernel32", use_last_error=True)
    handle = kernel32.OpenProcess(process_query_limited_information, False, int(pid))
    if handle:
        kernel32.CloseHandle(handle)
        return True
    if get_last_error() == error_invalid_parameter:
        return False
    return True


def _pid_exists(pid: Optional[int]) -> bool:
    if pid is None or int(pid) <= 0:
        return False
    if os.name == "nt":
        return _pid_exists_windows(int(pid))
    try:
        waited = os.waitpid(int(pid), os.WNOHANG)
    except ChildProcessError:
        waited = (0, 0)
    if waited != (0, 0):
        # A child of this process that already exited: reap it and report it gone.
        # kill(pid, 0) would keep succeeding for an unreaped zombie forever.
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def wait_for_pid(pid: int, timeout: Optional[float] = None) -> bool:
    """Block until process ``pid`` exits.

    Return ``True`` once the process is gone and ``False`` if it is still running when the
    optional ``timeout`` (seconds) elapses.  With ``timeout=None`` this waits indefinitely.
    If ``pid`` is a child of this process it is reaped once it exits, so the wait also
    works for child processes that nobody else waits on.
    """
    deadline = None if timeout is None else time.monotonic() + max(float(timeout), 0.0)
    while True:
        if not _pid_exists(pid):
            return True
        if deadline is not None and time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def resolve_managed_executable(root: Optional[str] = None) -> Optional[str]:
    """Return the executable path recorded in the managed ``current.json``, or ``None``.

    ``None`` is returned when the managed root does not exist yet, when no version is
    selected, or when the recorded executable has disappeared from disk.  A corrupted or
    malformed ``current.json`` raises :class:`SimulatorUpdateError`.
    """
    root_path = _managed_root(root)
    current_path = root_path / "current.json"
    if not current_path.exists():
        return None
    data = _load_json_file(current_path)
    executable = data.get("executable")
    if not isinstance(executable, str) or not executable.strip():
        raise SimulatorUpdateError("current.json has no valid 'executable' entry: %s" % current_path)
    executable_path = Path(executable)
    if not executable_path.is_file():
        logger.warning("managed simulator executable not found: %s", executable_path)
        return None
    return str(executable_path)


def _managed_root(root: Optional[str]) -> Path:
    if root is None:
        return Path.home() / ".donkeycar" / "simulators"
    return Path(os.path.abspath(os.path.expanduser(str(root))))


class _FileLock:
    """Advisory cross-process lock file (fcntl on Unix, msvcrt on Windows)."""

    def __init__(self, path: Path):
        self.path = path

    def __enter__(self) -> "_FileLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(str(self.path), "a+b")
        if os.name == "nt":
            if os.fstat(self._fh.fileno()).st_size == 0:
                self._fh.write(b"\0")
                self._fh.flush()
            locking = getattr(msvcrt, "locking")
            lock_nonblocking = int(getattr(msvcrt, "LK_NBLCK"))
            while True:
                self._fh.seek(0)
                try:
                    locking(self._fh.fileno(), lock_nonblocking, 1)
                    break
                except OSError as exc:
                    if not _is_windows_lock_contention(exc):
                        self._fh.close()
                        raise
                    time.sleep(0.25)
        else:
            fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if os.name == "nt":
                self._fh.seek(0)
                locking = getattr(msvcrt, "locking")
                locking(self._fh.fileno(), int(getattr(msvcrt, "LK_UNLCK")), 1)
            else:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        finally:
            self._fh.close()


class SimulatorUpdater:
    """Download, verify, stage and apply updates for the Donkey Car simulator.

    :param repo: GitHub repository holding the releases (``owner/name``).
    :param root: managed directory; defaults to ``~/.donkeycar/simulators``.
    :param platform: ``sys.platform`` value selecting the asset to install.
    :param timeout: network timeout in seconds for API calls and downloads.
    :param progress: optional callback ``progress(downloaded_bytes, total_bytes)`` called
        while a download is streaming, without holding the managed-update lock.
    :param cache_seconds: how long a GitHub release lookup stays valid; ``0`` disables cache reads.
    :param prerelease: when true, resolve updates from the newest pre-release instead of
        the latest stable release.
    """

    def __init__(
        self,
        repo: str = DEFAULT_SIMULATOR_UPDATE_REPO,
        root: Optional[str] = None,
        platform: str = sys.platform,
        timeout: float = 15.0,
        progress: Optional[Callable[[int, int], None]] = None,
        cache_seconds: float = _DEFAULT_CACHE_TTL_SECONDS,
        prerelease: bool = False,
    ):
        self.repo = repo
        self.root = _managed_root(root)
        self.platform = platform
        self.timeout = float(timeout)
        self.progress = progress
        self.cache_seconds = max(float(cache_seconds), 0.0)
        self.prerelease = bool(prerelease)

    def _channel_name(self) -> str:
        return "prerelease" if self.prerelease else "stable"

    @property
    def versions_dir(self) -> Path:
        return self.root / "versions"

    @property
    def downloads_dir(self) -> Path:
        return self.root / "downloads"

    @property
    def current_path(self) -> Path:
        return self.root / "current.json"

    @property
    def staged_path(self) -> Path:
        return self.root / "staged.json"

    @property
    def cache_path(self) -> Path:
        return self.root / "last_check.json"

    @property
    def lock_path(self) -> Path:
        return self.root / "updates.lock"

    @property
    def _downloads_lock_path(self) -> Path:
        return self.root / "downloads.lock"

    def _ensure_dirs(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        for path in (self.versions_dir, self.downloads_dir):
            if path.is_symlink():
                raise SimulatorUpdateError("managed directory is a symbolic link, refusing: %s" % path)
            path.mkdir(exist_ok=True)

    def _installed_tag_for_target(self, target: Path) -> Optional[str]:
        metadata_path = target / _VERSION_METADATA_NAME
        if metadata_path.exists():
            data = _load_json_file(metadata_path)
            tag = data.get("tag")
            if isinstance(tag, str) and tag.strip():
                return tag
        current_tag = self._read_optional_tag(self.current_path)
        if current_tag is not None and sanitize_tag(current_tag) == target.name:
            return current_tag
        return None

    def _check_tag_collision(self, tag: str, safe_tag: str, target: Path) -> None:
        """Refuse to reuse a sanitized directory that belongs to a different tag."""
        other_tags = [self._read_optional_tag(self.current_path)]
        staged_tag, _ = self._read_optional_staged()
        other_tags.append(staged_tag)
        for other_tag in other_tags:
            if other_tag is not None and other_tag != tag and sanitize_tag(other_tag) == safe_tag:
                raise SimulatorUpdateError(
                    "simulator version tag %r collides with installed or staged tag %r at %s" % (tag, other_tag, target)
                )
        if target.is_symlink():
            raise SimulatorUpdateError("installed version path is a symbolic link, refusing: %s" % target)
        if target.is_dir():
            installed_tag = self._installed_tag_for_target(target)
            if installed_tag is not None and installed_tag != tag:
                raise SimulatorUpdateError(
                    "simulator version tag %r collides with installed tag %r at %s" % (tag, installed_tag, target)
                )
            if installed_tag is None and target.name != tag:
                raise SimulatorUpdateError(
                    "simulator version tag %r collides with an unverified installed directory at %s" % (tag, target)
                )

    def _validated_staging_dir(self, staged: Dict[str, Any]) -> Path:
        raw_path = Path(staged["staging_dir"])
        if not raw_path.is_absolute():
            raise SimulatorUpdateError("staging directory must be an absolute managed path: %s" % raw_path)
        try:
            staging_dir = raw_path.resolve()
            root = self.root.resolve()
        except (OSError, RuntimeError) as exc:
            raise SimulatorUpdateError("cannot resolve staging directory %s: %s" % (raw_path, exc)) from exc
        if staging_dir.parent != root or not staging_dir.name.startswith(".staging-"):
            raise SimulatorUpdateError("staging directory is outside the managed staging root: %s" % raw_path)
        if not staging_dir.is_dir():
            raise SimulatorUpdateError("staging directory is missing: %s" % staging_dir)
        return staging_dir

    def _validated_staged_executable(self, staged: Dict[str, Any], staging_dir: Path) -> Tuple[Path, Path]:
        raw_path = Path(staged["executable"])
        if not raw_path.is_absolute():
            raise SimulatorUpdateError("staged executable must be an absolute managed path: %s" % raw_path)
        try:
            executable = raw_path.resolve()
        except (OSError, RuntimeError) as exc:
            raise SimulatorUpdateError("cannot resolve staged executable %s: %s" % (raw_path, exc)) from exc
        try:
            relative = executable.relative_to(staging_dir)
        except ValueError as exc:
            raise SimulatorUpdateError("staged executable escapes the staging directory: %s" % raw_path) from exc
        return executable, relative

    @staticmethod
    def _directory_manifest(directory: Path) -> Dict[str, Tuple[Any, ...]]:
        """Describe a tree without following links; root version metadata is updater-owned."""
        manifest: Dict[str, Tuple[Any, ...]] = {}
        pending = [directory]
        while pending:
            current = pending.pop()
            for child in current.iterdir():
                relative = child.relative_to(directory)
                if len(relative.parts) == 1 and relative.name == _VERSION_METADATA_NAME:
                    continue
                info = child.lstat()
                key = str(relative)
                if stat.S_ISLNK(info.st_mode):
                    manifest[key] = ("symlink", os.readlink(str(child)))
                elif stat.S_ISDIR(info.st_mode):
                    manifest[key] = ("directory", stat.S_IMODE(info.st_mode))
                    pending.append(child)
                elif stat.S_ISREG(info.st_mode):
                    manifest[key] = ("file", stat.S_IMODE(info.st_mode), info.st_size)
                else:
                    manifest[key] = ("other", info.st_mode)
        return manifest

    def _verify_existing_target(self, target: Path, staging_dir: Path, staged: Dict[str, Any]) -> None:
        """Refuse to reuse an installed directory unless it exactly matches verified staging."""
        metadata_path = target / _VERSION_METADATA_NAME
        if metadata_path.is_symlink() or not metadata_path.is_file():
            raise SimulatorUpdateError("existing version directory is unverified: %s" % target)
        try:
            metadata = _load_json_file(metadata_path)
        except SimulatorUpdateError as exc:
            raise SimulatorUpdateError("existing version directory is unverified: %s" % target) from exc
        try:
            installed_size = _coerce_asset_size(metadata.get("asset_size", 0))
        except (TypeError, ValueError, OverflowError):
            installed_size = -1
        installed_digest = metadata.get("asset_sha256")
        staged_digest = staged.get("asset_sha256")
        staged_size = _coerce_asset_size(staged.get("asset_size"))
        if (
            metadata.get("tag") != staged["tag"]
            or metadata.get("asset_name") != staged["asset_name"]
            or not isinstance(installed_digest, str)
            or not isinstance(staged_digest, str)
            or installed_digest.lower() != staged_digest.lower()
            or installed_size != staged_size
        ):
            raise SimulatorUpdateError("existing version directory does not match staged release: %s" % target)
        try:
            installed_manifest = self._directory_manifest(target)
            staged_manifest = self._directory_manifest(staging_dir)
            if installed_manifest.keys() != staged_manifest.keys():
                raise SimulatorUpdateError("existing version directory does not match staged release: %s" % target)
            for relative, installed_entry in installed_manifest.items():
                if installed_entry != staged_manifest[relative]:
                    raise SimulatorUpdateError("existing version directory does not match staged release: %s" % target)
                if installed_entry[0] == "file" and not filecmp.cmp(
                    str(target / relative), str(staging_dir / relative), shallow=False
                ):
                    raise SimulatorUpdateError("existing version directory does not match staged release: %s" % target)
        except OSError as exc:
            raise SimulatorUpdateError("cannot verify existing version directory %s: %s" % (target, exc)) from exc

    def _cleanup_staging_dirs(self, safe_tag: str, keep: Path) -> None:
        prefix = ".staging-%s-" % safe_tag
        try:
            root = self.root.resolve()
            leftovers = list(self.root.glob("%s*" % prefix))
        except OSError as exc:
            logger.warning("cannot enumerate superseded staging directories: %s", exc)
            return
        for leftover in leftovers:
            try:
                resolved = leftover.resolve()
                if resolved == keep or resolved.parent != root or not resolved.name.startswith(prefix):
                    continue
                if leftover.is_symlink() or not leftover.is_dir():
                    continue
            except (OSError, RuntimeError):
                continue
            try:
                shutil.rmtree(str(leftover))
            except OSError as exc:
                logger.warning("cannot remove superseded staging directory %s: %s", leftover, exc)

    def _rollback_staging_move(self, target: Path, staging_dir: Path, tag: str) -> None:
        try:
            os.replace(str(target), str(staging_dir))
        except OSError as exc:
            # The installed directory is still usable through use_version(); do not leave
            # staged.json claiming that a movable staging directory exists.
            _silent_unlink(self.staged_path)
            raise SimulatorUpdateError(
                "update was installed at %s but staged metadata could not be restored; "
                "recover with use_version(%r): %s" % (target, tag, exc)
            ) from exc

    def _asset_name(self) -> str:
        try:
            return _PLATFORM_ASSET_NAMES[self.platform]
        except KeyError as exc:
            raise SimulatorUpdateError(
                "unsupported platform %r for simulator updates (expected darwin, win32 or linux)" % self.platform
            ) from exc

    def _read_cached_release(self) -> Optional[SimulatorRelease]:
        if self.cache_seconds <= 0:
            return None
        if not self.cache_path.exists():
            return None
        try:
            data = _load_json_file(self.cache_path)
        except SimulatorUpdateError:
            logger.warning("ignoring corrupted release cache: %s", self.cache_path)
            return None
        checked_at = data.get("checked_at")
        try:
            parsed = datetime.datetime.fromisoformat(checked_at) if isinstance(checked_at, str) else None
            if parsed is None or datetime.datetime.now(datetime.timezone.utc) - parsed > datetime.timedelta(
                seconds=self.cache_seconds
            ):
                return None
        except (TypeError, ValueError):
            return None
        if data.get("channel", "stable") != self._channel_name():
            return None
        if data.get("repo") != self.repo:
            return None
        release_data = data.get("release")
        if not isinstance(release_data, dict):
            return None
        try:
            release = _release_from_dict(release_data)
        except (KeyError, TypeError, ValueError, OverflowError):
            logger.warning("ignoring malformed release cache: %s", self.cache_path)
            return None
        if release.asset_name != self._asset_name():
            return None
        return release

    def _release_from_api(self, data: Any) -> SimulatorRelease:
        if not isinstance(data, dict):
            raise SimulatorUpdateError("unexpected GitHub API response format")
        tag = data.get("tag_name")
        if not isinstance(tag, str) or not tag.strip():
            raise SimulatorUpdateError("GitHub API release has no tag_name")
        asset_name = self._asset_name()
        selected = None
        for asset in data.get("assets") or []:
            if isinstance(asset, dict) and asset.get("name") == asset_name:
                selected = asset
                break
        if selected is None:
            raise SimulatorUpdateError("release %r has no %r asset for platform %r" % (tag, asset_name, self.platform))
        asset_url = selected.get("browser_download_url")
        if not isinstance(asset_url, str) or not asset_url.strip():
            raise SimulatorUpdateError("asset %r has no download URL" % asset_name)
        try:
            asset_size = _coerce_asset_size(selected.get("size") or 0)
        except (TypeError, ValueError, OverflowError):
            asset_size = 0
        digest = selected.get("digest")
        published_at = data.get("published_at")
        return SimulatorRelease(
            tag=tag,
            asset_name=asset_name,
            asset_url=asset_url,
            asset_size=asset_size,
            asset_sha256=digest if isinstance(digest, str) else "",
            published_at=published_at if isinstance(published_at, str) else "",
        )

    def _write_cache(self, release: SimulatorRelease) -> None:
        _atomic_write_json(
            self.cache_path,
            {
                "checked_at": _now_iso(),
                "repo": self.repo,
                "channel": self._channel_name(),
                "release": _release_to_dict(release),
            },
        )

    def _fetch_api_json(self, url: str) -> Any:
        request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "application/vnd.github+json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = response.read()
        except urllib.error.HTTPError as exc:
            body = b""
            try:
                body = exc.read() or b""
            except Exception:
                pass
            message = "GitHub API returned HTTP %s for %s" % (exc.code, url)
            if exc.code in (403, 429):
                if b"abuse" in body.lower():
                    message += ": GitHub abuse detection triggered, wait before retrying"
                elif exc.code == 429:
                    message += ": rate limit exceeded, wait before retrying"
                else:
                    message += ": access denied or rate limited"
                raise SimulatorRateLimitError(message) from exc
            raise SimulatorDownloadError(message) from exc
        except (urllib.error.URLError, HTTPException, socket.timeout, TimeoutError, OSError) as exc:
            raise SimulatorDownloadError("cannot reach GitHub API at %s: %s" % (url, exc)) from exc
        try:
            return json.loads(payload.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise SimulatorUpdateError("GitHub API returned invalid JSON for %s: %s" % (url, exc)) from exc

    def fetch_latest(self, force: bool = False) -> SimulatorRelease:
        """Return the latest :class:`SimulatorRelease` for this platform.

        The result is cached in ``last_check.json`` for 24 hours; pass ``force=True`` to
        bypass the cache.  With ``prerelease=True`` the newest pre-release is resolved
        instead of the latest stable release.  The GitHub API is called exactly once per
        attempt (no retries); HTTP 403 / 429 / abuse-detection responses raise
        :class:`SimulatorRateLimitError`.
        """
        if not isinstance(self.repo, str) or "/" not in self.repo:
            raise SimulatorUpdateError("invalid GitHub repository: %r" % (self.repo,))
        if not force:
            cached = self._read_cached_release()
            if cached is not None:
                return cached
        self._asset_name()  # fail fast on unsupported platforms, before any network call
        if self.prerelease:
            return self._fetch_latest_prerelease()
        url = _API_LATEST_URL.format(repo=self.repo)
        data = self._fetch_api_json(url)
        release = self._release_from_api(data)
        self._write_cache(release)
        return release

    def _fetch_latest_prerelease(self) -> SimulatorRelease:
        url = _API_RELEASES_URL.format(repo=self.repo)
        data = self._fetch_api_json(url)
        if not isinstance(data, list):
            raise SimulatorUpdateError("unexpected GitHub API response format for %s" % url)
        asset_name = self._asset_name()
        candidates = [
            item
            for item in data
            if isinstance(item, dict)
            and item.get("prerelease") is True
            and any(isinstance(asset, dict) and asset.get("name") == asset_name for asset in item.get("assets") or [])
        ]
        # Pick by highest semantic tag, not by list order: the API sorts by
        # created_at, and a release published from a long-standing draft keeps
        # an old created_at and can list below an older tag (observed live
        # 2026-11-20: v1.4.0 sorted above v1.4.1). Candidates whose tags do
        # not parse as semver sort below parseable ones.
        candidates.sort(key=_tag_sort_key, reverse=True)
        if not candidates:
            raise SimulatorUpdateError(
                "no pre-release with a %r asset for platform %r in the latest releases of %s"
                % (asset_name, self.platform, self.repo)
            )
        release = self._release_from_api(candidates[0])
        self._write_cache(release)
        return release

    def get_installed(self) -> Optional[InstalledSimulator]:
        """Return the currently selected installed version, or ``None`` if none exists."""
        if not self.current_path.exists():
            return None
        data = _load_json_file(self.current_path)
        if not isinstance(data.get("tag"), str) or not isinstance(data.get("executable"), str):
            raise SimulatorUpdateError("current.json is missing 'tag' or 'executable': %s" % self.current_path)
        executable = Path(data["executable"])
        if not executable.is_file():
            logger.warning("recorded simulator executable does not exist: %s", executable)
            return None
        try:
            asset_size = _coerce_asset_size(data.get("asset_size", 0))
        except (TypeError, ValueError, OverflowError) as exc:
            raise SimulatorUpdateError("current.json has invalid 'asset_size': %s" % self.current_path) from exc
        return InstalledSimulator(
            tag=data["tag"],
            executable=str(executable),
            asset_name=data.get("asset_name") or "",
            asset_sha256=data.get("asset_sha256") or "",
            asset_size=asset_size,
            installed_at=data.get("installed_at") or "",
        )

    def check_for_update(self, force: bool = False) -> UpdateCheck:
        """Compare the installed version with the latest release (network unless cached)."""
        installed = self.get_installed()
        latest = self.fetch_latest(force=force)
        update_available = installed is None or _version_is_newer(latest.tag, installed.tag)
        return UpdateCheck(installed=installed, latest=latest, update_available=update_available, checked_at=_now_iso())

    def _verify_file(self, path: Path, digest_hex: str, expected_size: int) -> bool:
        if expected_size > 0 and path.stat().st_size != expected_size:
            return False
        hasher = hashlib.sha256()
        try:
            with open(str(path), "rb") as fh:
                for chunk in iter(lambda: fh.read(_CHUNK_SIZE), b""):
                    hasher.update(chunk)
        except OSError:
            return False
        return hasher.hexdigest().lower() == digest_hex.lower()

    def _download(self, release: SimulatorRelease, downloads_dir: Path) -> Path:
        """Download ``release`` with resume support, verify it, and return the final path.

        An interrupted transfer keeps its ``.part`` file for resumption.  A partial file
        that fails digest or size verification is discarded so the next attempt starts
        clean instead of resuming from corrupt data.
        """
        digest_hex = _parse_sha256_digest(release.asset_sha256, release.asset_name)
        try:
            expected_size = _coerce_asset_size(release.asset_size)
        except (TypeError, ValueError, OverflowError) as exc:
            raise SimulatorUpdateError("release %r has invalid 'asset_size': %s" % (release.tag, exc)) from exc
        downloads_dir.mkdir(parents=True, exist_ok=True)
        safe_tag = sanitize_tag(release.tag)
        zip_name = "%s-%s" % (safe_tag, release.asset_name)
        part_path = downloads_dir / ("%s.part" % zip_name)
        final_path = downloads_dir / zip_name

        if final_path.exists():
            if self._verify_file(final_path, digest_hex, expected_size):
                return final_path
            _silent_unlink(final_path)

        resume_from = part_path.stat().st_size if part_path.exists() else 0
        if resume_from > 0 and expected_size > 0 and resume_from >= expected_size:
            _silent_unlink(part_path)
            resume_from = 0

        headers = {"User-Agent": _USER_AGENT, "Accept": "application/octet-stream"}
        if resume_from > 0:
            headers["Range"] = "bytes=%d-" % resume_from
        request = urllib.request.Request(release.asset_url, headers=headers)
        try:
            response = urllib.request.urlopen(request, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            body = b""
            try:
                body = exc.read() or b""
            except Exception:
                pass
            message = "download of %r failed: HTTP %s" % (release.asset_name, exc.code)
            if exc.code in (403, 429):
                if b"abuse" in body.lower():
                    message += ": GitHub abuse detection triggered, wait before retrying"
                elif exc.code == 429:
                    message += ": rate limit exceeded, wait before retrying"
                else:
                    message += ": access denied or rate limited"
                raise SimulatorRateLimitError(message) from exc
            raise SimulatorDownloadError(message) from exc
        except (urllib.error.URLError, HTTPException, socket.timeout, TimeoutError, OSError) as exc:
            raise SimulatorDownloadError(
                "download interrupted for %r: %s (partial kept at %s)" % (release.asset_name, exc, part_path)
            ) from exc

        status = getattr(response, "status", None)
        if status is None:
            status = response.getcode() or 200
        if status == 200:
            mode = "wb"
            downloaded = 0
            hasher = hashlib.sha256()
        elif status == 206 and resume_from > 0:
            mode = "ab"
            downloaded = resume_from
            hasher = hashlib.sha256()
            with open(str(part_path), "rb") as fh:
                for chunk in iter(lambda: fh.read(_CHUNK_SIZE), b""):
                    hasher.update(chunk)
        else:
            response.close()
            raise SimulatorDownloadError("unexpected HTTP status %s while downloading %r" % (status, release.asset_name))

        try:
            with open(str(part_path), mode) as fh:
                try:
                    while True:
                        chunk = response.read(_CHUNK_SIZE)
                        if not chunk:
                            break
                        fh.write(chunk)
                        hasher.update(chunk)
                        downloaded += len(chunk)
                        if self.progress is not None:
                            self.progress(downloaded, expected_size)
                except (OSError, HTTPException, socket.timeout, TimeoutError, urllib.error.URLError) as exc:
                    raise SimulatorDownloadError(
                        "download interrupted for %r: %s (partial kept at %s)" % (release.asset_name, exc, part_path)
                    ) from exc
                finally:
                    try:
                        response.close()
                    except Exception:
                        pass
        except OSError as exc:
            raise SimulatorDownloadError("cannot write partial download %s: %s" % (part_path, exc)) from exc

        if expected_size > 0 and downloaded != expected_size:
            _silent_unlink(part_path)
            raise SimulatorDownloadError(
                "size mismatch for %r: got %d bytes, expected %d (corrupt partial discarded)"
                % (release.asset_name, downloaded, expected_size)
            )
        if hasher.hexdigest().lower() != digest_hex.lower():
            _silent_unlink(part_path)
            raise SimulatorDownloadError(
                "sha256 mismatch for %r (corrupt partial discarded; the next attempt starts over)" % release.asset_name
            )
        os.replace(str(part_path), str(final_path))
        return final_path

    def _check_zip_entry(self, info: zipfile.ZipInfo) -> Tuple[Tuple[str, ...], bool]:
        name = info.filename
        normalized = name.replace("\\", "/")
        if not normalized:
            raise SimulatorUpdateError("archive contains an entry with an empty name")
        if normalized.startswith("/") or (len(normalized) >= 2 and normalized[0].isalpha() and normalized[1] == ":"):
            raise SimulatorUpdateError("archive entry has an absolute path, refusing: %r" % name)
        if any(part == ".." for part in normalized.split("/")):
            raise SimulatorUpdateError("archive entry escapes the staging directory, refusing: %r" % name)
        parts = tuple(part for part in normalized.split("/") if part not in ("", "."))
        if not parts:
            raise SimulatorUpdateError("archive contains an entry with no usable path, refusing: %r" % name)
        if len(parts) == 1 and parts[0].lower() == _VERSION_METADATA_NAME:
            raise SimulatorUpdateError("archive contains reserved version metadata, refusing: %r" % name)
        mode = stat.S_IFMT(info.external_attr >> 16)
        if mode == stat.S_IFLNK:
            raise SimulatorUpdateError("archive entry is a symbolic link, refusing: %r" % name)
        is_directory = normalized.endswith("/") or mode == stat.S_IFDIR
        return parts, is_directory

    def _extract(self, zip_path: Path, staging_dir: Path) -> None:
        try:
            archive = zipfile.ZipFile(str(zip_path))
        except (zipfile.BadZipFile, OSError, UnicodeError) as exc:
            raise SimulatorUpdateError("downloaded archive is not a valid zip file: %s" % exc) from exc
        with archive:
            entries = archive.infolist()
            if len(entries) > _MAX_ZIP_ENTRIES:
                raise SimulatorUpdateError("archive exceeds the entry-count limit: %d" % len(entries))
            declared_total = 0
            normalized_entries = []
            explicit_targets = set()
            file_targets = set()
            directory_targets = set()
            for info in entries:
                parts, is_directory = self._check_zip_entry(info)
                folded_parts = tuple(part.casefold() for part in parts)
                if folded_parts in explicit_targets or (is_directory and folded_parts in directory_targets):
                    raise SimulatorUpdateError("archive contains a duplicate or case-colliding path: %r" % info.filename)
                for length in range(1, len(folded_parts)):
                    prefix = folded_parts[:length]
                    if prefix in file_targets:
                        raise SimulatorUpdateError("archive entry %r conflicts with an existing file target" % info.filename)
                    directory_targets.add(prefix)
                if is_directory:
                    if folded_parts in file_targets:
                        raise SimulatorUpdateError("archive entry %r conflicts with an existing file target" % info.filename)
                    directory_targets.add(folded_parts)
                else:
                    if folded_parts in directory_targets:
                        raise SimulatorUpdateError(
                            "archive entry %r conflicts with an existing directory target" % info.filename
                        )
                    file_targets.add(folded_parts)
                explicit_targets.add(folded_parts)
                normalized_entries.append((info, parts, is_directory))
                if info.file_size > _MAX_ZIP_ENTRY_BYTES:
                    raise SimulatorUpdateError(
                        "archive entry %r exceeds the per-entry size limit: %d" % (info.filename, info.file_size)
                    )
                declared_total += info.file_size
                if declared_total > _MAX_ZIP_TOTAL_BYTES:
                    raise SimulatorUpdateError("archive exceeds the cumulative size limit: %d" % declared_total)
            extracted_total = 0
            for info, parts, is_directory in normalized_entries:
                target = staging_dir.joinpath(*parts)
                if is_directory:
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                extracted_entry = 0
                try:
                    with archive.open(info) as src, open(str(target), "wb") as dst:
                        while True:
                            chunk = src.read(_CHUNK_SIZE)
                            if not chunk:
                                break
                            extracted_entry += len(chunk)
                            extracted_total += len(chunk)
                            if extracted_entry > _MAX_ZIP_ENTRY_BYTES or extracted_total > _MAX_ZIP_TOTAL_BYTES:
                                raise SimulatorUpdateError("archive exceeds the extraction size budget")
                            if extracted_entry > info.file_size:
                                raise SimulatorUpdateError(
                                    "archive entry %r exceeds its declared uncompressed size" % info.filename
                                )
                            dst.write(chunk)
                    permissions = (info.external_attr >> 16) & 0o777
                    if permissions:
                        os.chmod(str(target), permissions)
                except (RuntimeError, OSError, UnicodeError, zipfile.BadZipFile, zlib.error) as exc:
                    raise SimulatorUpdateError("failed to extract %r: %s" % (info.filename, exc)) from exc

    def _find_executable(self, directory: Path) -> Path:
        """Locate the simulator executable inside an extracted archive or version dir.

        Release archives ship the app as ``Donkey Sim``; older ones used ``donkey_sim``.
        Both spellings are accepted on every platform, with the current spelling preferred.
        """
        platform = self.platform
        if platform == "darwin":
            app_dirs = []
            for pattern in ("Donkey Sim.app", "donkey_sim.app"):
                app_dirs.extend(path for path in directory.rglob(pattern) if "__MACOSX" not in path.parts)
            app_dirs.sort(key=lambda path: (path.name != "Donkey Sim.app", str(path)))
            for app_dir in app_dirs:
                macos_dir = app_dir / "Contents" / "MacOS"
                if not macos_dir.is_dir():
                    continue
                candidates = sorted(path for path in macos_dir.iterdir() if path.is_file())
                if candidates:
                    preferred = [path for path in candidates if _normalized_sim_name(path.name) == "donkey_sim"]
                    return (preferred or candidates)[0]
            raise SimulatorUpdateError("no Donkey Sim.app or donkey_sim.app executable found in the downloaded archive")
        if platform == "win32":
            executables = sorted(path for path in directory.rglob("*.exe") if path.is_file())
            donkey_exes = [path for path in executables if _normalized_sim_name(path.name).startswith("donkey_sim")]
            if donkey_exes:
                preferred = [path for path in donkey_exes if _normalized_sim_name(path.name) == "donkey_sim.exe"]
                return (preferred or donkey_exes)[0]
            raise SimulatorUpdateError("no Donkey Sim.exe or donkey_sim.exe executable found in the downloaded archive")
        if platform in ("linux", "linux2"):
            candidates = []
            for pattern in ("Donkey Sim*", "donkey_sim*"):
                candidates.extend(path for path in directory.rglob(pattern) if path.is_file())
            candidates = sorted(set(candidates))
            if candidates:
                preferred = [path for path in candidates if _normalized_sim_name(path.name) == "donkey_sim"]
                return (preferred or candidates)[0]
            raise SimulatorUpdateError("no Donkey Sim or donkey_sim executable found in the downloaded archive")
        raise SimulatorUpdateError("unsupported platform %r" % platform)

    def stage_update(self, release: Optional[SimulatorRelease] = None) -> Dict[str, Any]:
        """Download and extract a release into ``.staging-<safe-tag>-<uuid>``.

        When ``release`` is ``None`` the latest release is fetched (cached).  The staging
        record is written atomically to ``staged.json``; call :meth:`apply_staged_update`
        to make it the current version.  Returns the staged record as a dict.
        """
        if release is None:
            release = self.fetch_latest()
        if not isinstance(release, SimulatorRelease):
            raise SimulatorUpdateError("stage_update() expects a SimulatorRelease, got %r" % (release,))
        self._ensure_dirs()
        safe_tag = sanitize_tag(release.tag)
        with _FileLock(self.lock_path):
            self._check_tag_collision(release.tag, safe_tag, self.versions_dir / safe_tag)
        # Downloading invokes user progress callbacks. Keep it outside updates.lock so a
        # callback may safely call clean(), while downloads.lock still serializes writers.
        download_lock_path = self._downloads_lock_path.resolve()
        held_locks = getattr(_download_lock_state, "paths", None)
        if held_locks is None:
            held_locks = set()
            _download_lock_state.paths = held_locks
        if download_lock_path in held_locks:
            raise SimulatorUpdateError("recursive stage_update() while downloads.lock is held is not allowed")
        held_locks.add(download_lock_path)
        try:
            with _FileLock(self._downloads_lock_path):
                zip_path = self._download(release, self.downloads_dir)
        finally:
            held_locks.remove(download_lock_path)
        with _FileLock(self.lock_path):
            return self._stage_locked(release, zip_path)

    def _stage_locked(self, release: SimulatorRelease, zip_path: Path) -> Dict[str, Any]:
        safe_tag = sanitize_tag(release.tag)
        self._check_tag_collision(release.tag, safe_tag, self.versions_dir / safe_tag)
        staging_dir = self.root / (".staging-%s-%s" % (safe_tag, uuid.uuid4().hex))
        staged_successfully = False
        try:
            staging_dir.mkdir(parents=True)
            self._extract(zip_path, staging_dir)
            executable = self._find_executable(staging_dir)
            if os.name == "posix":
                os.chmod(
                    str(executable),
                    executable.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH,
                )
            staged = {
                "tag": release.tag,
                "safe_tag": safe_tag,
                "executable": str(executable),
                "asset_name": release.asset_name,
                "asset_sha256": release.asset_sha256,
                "asset_size": release.asset_size,
                "staging_dir": str(staging_dir),
                "staged_at": _now_iso(),
            }
            resolved_staging_dir = staging_dir.resolve()
            _atomic_write_json(self.staged_path, staged)
            self._cleanup_staging_dirs(safe_tag, resolved_staging_dir)
            staged_successfully = True
            return dict(staged)
        except SimulatorUpdateError:
            raise
        except OSError as exc:
            raise SimulatorUpdateError("failed to stage release %r: %s" % (release.tag, exc)) from exc
        finally:
            if not staged_successfully:
                shutil.rmtree(str(staging_dir), ignore_errors=True)

    def _load_staged(self) -> Dict[str, Any]:
        if not self.staged_path.exists():
            raise SimulatorUpdateError("no staged update found; call stage_update() first")
        data = _load_json_file(self.staged_path)
        for key in ("tag", "staging_dir", "executable"):
            if not isinstance(data.get(key), str) or not data[key].strip():
                raise SimulatorUpdateError("staged.json is missing required field %r" % key)
        data.setdefault("asset_name", "")
        data.setdefault("asset_sha256", "")
        try:
            data["asset_size"] = _coerce_asset_size(data.get("asset_size", 0))
        except (TypeError, ValueError, OverflowError) as exc:
            raise SimulatorUpdateError("staged.json has invalid 'asset_size': %s" % self.staged_path) from exc
        return data

    def _write_version_metadata(self, target: Path, staged: Dict[str, Any], installed_at: str) -> None:
        metadata_path = target / _VERSION_METADATA_NAME
        _atomic_write_json(
            metadata_path,
            {
                "tag": staged["tag"],
                "asset_name": staged["asset_name"],
                "asset_sha256": staged["asset_sha256"],
                "asset_size": staged["asset_size"],
                "installed_at": installed_at,
            },
        )

    def apply_staged_update(
        self,
        pid: Optional[int] = None,
        timeout: Optional[float] = None,
        expected_staged: Optional[Dict[str, Any]] = None,
    ) -> InstalledSimulator:
        """Make the staged update the current version and return its record.

        If ``pid`` is given, the process is waited for (up to ``timeout`` seconds) before
        the staged directory is moved into place; when no pid is given the caller
        guarantees that no simulator process is still using the old version.  An existing
        same-tag directory is reused only when its metadata and complete contents match the
        verified staging directory; otherwise the apply is refused without discarding staging.
        When ``expected_staged`` is supplied, the current staged record must still match it
        exactly so a concurrent staging operation cannot substitute a different release.
        """
        self._ensure_dirs()
        with _FileLock(self.lock_path):
            staged = self._load_staged()
            if expected_staged is not None:
                expected_keys = (
                    "tag",
                    "safe_tag",
                    "staging_dir",
                    "executable",
                    "asset_name",
                    "asset_sha256",
                    "asset_size",
                    "staged_at",
                )
                if any(staged.get(key) != expected_staged.get(key) for key in expected_keys):
                    raise SimulatorUpdateError("staged update changed before apply; refusing to install a different release")
            tag = staged["tag"]
            safe_tag = sanitize_tag(tag)
            if staged.get("safe_tag") not in (None, safe_tag):
                raise SimulatorUpdateError("staged.json has a mismatched safe_tag for version %r" % tag)
            staging_dir = self._validated_staging_dir(staged)
            executable, relative_executable = self._validated_staged_executable(staged, staging_dir)
            target = self.versions_dir / safe_tag
            self._check_tag_collision(tag, safe_tag, target)
            if pid is not None and not wait_for_pid(pid, timeout=timeout):
                raise SimulatorUpdateError("simulator process %s is still running; cannot apply the update" % pid)
            installed_at = _now_iso()
            moved = False
            try:
                if target.is_dir():
                    self._verify_existing_target(target, staging_dir, staged)
                    executable = self._find_executable(target)
                    self._write_version_metadata(target, staged, installed_at)
                else:
                    if not executable.is_file():
                        raise SimulatorUpdateError("staged executable is missing: %s" % executable)
                    # Write metadata before the move so a metadata failure cannot strand the
                    # staged pointer after the directory has changed locations.
                    self._write_version_metadata(staging_dir, staged, installed_at)
                    try:
                        os.replace(str(staging_dir), str(target))
                    except OSError as exc:
                        raise SimulatorUpdateError("cannot move staged update into place: %s" % exc) from exc
                    moved = True
                    executable = target / relative_executable
                    if not executable.is_file():
                        raise SimulatorUpdateError("staged executable is missing after install: %s" % executable)
                record = InstalledSimulator(
                    tag=tag,
                    executable=str(executable),
                    asset_name=staged["asset_name"],
                    asset_sha256=staged["asset_sha256"],
                    asset_size=int(staged["asset_size"]),
                    installed_at=installed_at,
                )
                _atomic_write_json(self.current_path, _installed_to_dict(record))
            except Exception:
                if moved:
                    self._rollback_staging_move(target, staging_dir, tag)
                raise
            if staging_dir.is_dir():
                shutil.rmtree(str(staging_dir), ignore_errors=True)
            _silent_unlink(self.staged_path)
            return record

    def install_update(
        self, release: Optional[SimulatorRelease] = None, pid: Optional[int] = None, timeout: Optional[float] = None
    ) -> InstalledSimulator:
        """Stage the latest release (or ``release``) and apply it immediately."""
        staged = self.stage_update(release=release)
        return self.apply_staged_update(pid=pid, timeout=timeout, expected_staged=staged)

    def use_version(self, tag: str) -> InstalledSimulator:
        """Select an already installed version directory and return its record."""
        self._ensure_dirs()
        with _FileLock(self.lock_path):
            safe_tag = sanitize_tag(tag)
            target = self.versions_dir / safe_tag
            if not target.is_dir():
                raise SimulatorUpdateError("simulator version %r is not installed (looked in %s)" % (tag, target))
            self._check_tag_collision(tag, safe_tag, target)
            executable = self._find_executable(target)
            metadata = {}
            metadata_path = target / _VERSION_METADATA_NAME
            if metadata_path.exists():
                metadata = _load_json_file(metadata_path)
            try:
                asset_size = _coerce_asset_size(metadata.get("asset_size", 0))
            except (TypeError, ValueError, OverflowError) as exc:
                raise SimulatorUpdateError("version metadata has invalid 'asset_size': %s" % metadata_path) from exc
            record = InstalledSimulator(
                tag=tag,
                executable=str(executable),
                asset_name=metadata.get("asset_name") or "",
                asset_sha256=metadata.get("asset_sha256") or "",
                asset_size=asset_size,
                installed_at=_now_iso(),
            )
            _atomic_write_json(self.current_path, _installed_to_dict(record))
            return record

    def clean(self, keep_versions: int = 2) -> List[str]:
        """Remove older version directories, keeping the ``keep_versions`` newest.

        The version referenced by ``current.json`` or ``staged.json`` is never removed, nor
        are directories whose names do not look like sanitized tags, nor orphaned staging
        directories referenced by a pending ``staged.json``.  Returns the removed tags.
        """
        self._ensure_dirs()
        with _FileLock(self.lock_path):
            if isinstance(keep_versions, bool) or not isinstance(keep_versions, int) or keep_versions < 1:
                raise SimulatorUpdateError("keep_versions must be a positive integer, got %r" % (keep_versions,))
            current_tag, current_executable = self._read_optional_current()
            staged_tag, staged_dir = self._read_optional_staged()
            protected = set()
            if current_tag is not None:
                protected.add(sanitize_tag(current_tag))
            if staged_tag is not None:
                protected.add(sanitize_tag(staged_tag))
            root = self.root.resolve()
            versions_root = self.versions_dir.resolve()
            current_version = self._current_version_name(current_executable, versions_root)
            if current_version is not None:
                protected.add(current_version)
            versions = self._cleanable_version_dirs(versions_root)
            protected_count = len([path for path in versions if path.name in protected])
            quota = max(keep_versions - protected_count, 0)
            removed = []
            for path in versions:
                if path.name in protected:
                    continue
                if quota > 0:
                    quota -= 1
                    continue
                try:
                    if path.is_symlink() or path.resolve().parent != versions_root:
                        continue
                    shutil.rmtree(str(path))
                except OSError as exc:
                    raise SimulatorUpdateError("cannot remove old simulator version %s: %s" % (path, exc)) from exc
                removed.append(path.name)
            self._remove_orphan_staging_dirs(staged_dir, root)
            return removed

    def _cleanable_version_dirs(self, versions_root: Path) -> List[Path]:
        versions = []
        for path in self.versions_dir.iterdir():
            if path.is_symlink() or not path.is_dir() or path.name != sanitize_tag(path.name):
                continue
            try:
                if path.resolve().parent != versions_root:
                    continue
                path.stat()
            except (OSError, RuntimeError) as exc:
                raise SimulatorUpdateError("cannot inspect simulator version %s: %s" % (path, exc)) from exc
            versions.append(path)
        versions.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        return versions

    def _remove_orphan_staging_dirs(self, staged_dir: Optional[str], root: Path) -> None:
        staged_reference = self._resolved_staging_reference(staged_dir)
        for staging in self.root.glob(".staging-*"):
            if staging.is_symlink() or not staging.is_dir():
                continue
            try:
                resolved = staging.resolve()
            except (OSError, RuntimeError):
                continue
            if resolved.parent != root or not resolved.name.startswith(".staging-"):
                continue
            # A malformed pending pointer is too ambiguous to justify deleting anything;
            # a valid alias still protects its resolved target.
            if staged_dir is not None and (staged_reference is None or resolved == staged_reference):
                continue
            try:
                shutil.rmtree(str(staging))
            except OSError as exc:
                raise SimulatorUpdateError("cannot remove orphaned staging directory %s: %s" % (staging, exc)) from exc

    def _resolved_staging_reference(self, raw_path: Optional[str]) -> Optional[Path]:
        if not isinstance(raw_path, str) or not raw_path.strip():
            return None
        path = Path(raw_path)
        if not path.is_absolute() or path.is_symlink():
            return None
        try:
            resolved = path.resolve()
            root = self.root.resolve()
        except (OSError, RuntimeError):
            return None
        if resolved.parent != root or not resolved.name.startswith(".staging-"):
            return None
        return resolved

    @staticmethod
    def _current_version_name(executable: Optional[str], versions_root: Path) -> Optional[str]:
        if not isinstance(executable, str) or not executable.strip():
            return None
        try:
            relative = Path(executable).resolve().relative_to(versions_root)
        except (OSError, RuntimeError, ValueError):
            return None
        if not relative.parts:
            return None
        name = relative.parts[0]
        return name if name == sanitize_tag(name) else None

    def _read_optional_current(self) -> Tuple[Optional[str], Optional[str]]:
        try:
            data = _load_json_file(self.current_path)
        except SimulatorUpdateError:
            return None, None
        tag = data.get("tag")
        executable = data.get("executable")
        return (
            tag if isinstance(tag, str) and tag.strip() else None,
            executable if isinstance(executable, str) and executable.strip() else None,
        )

    def _read_optional_tag(self, path: Path) -> Optional[str]:
        try:
            data = _load_json_file(path)
        except SimulatorUpdateError:
            return None
        tag = data.get("tag")
        return tag if isinstance(tag, str) and tag.strip() else None

    def _read_optional_staged(self) -> Tuple[Optional[str], Optional[str]]:
        try:
            data = _load_json_file(self.staged_path)
        except SimulatorUpdateError:
            return None, None
        tag = data.get("tag")
        staging_dir = data.get("staging_dir")
        if not isinstance(tag, str) or not isinstance(staging_dir, str):
            return None, None
        return tag, staging_dir


__all__ = [
    "DEFAULT_SIMULATOR_UPDATE_REPO",
    "InstalledSimulator",
    "SimulatorDownloadError",
    "SimulatorRateLimitError",
    "SimulatorRelease",
    "SimulatorUpdateError",
    "SimulatorUpdater",
    "UpdateCheck",
    "resolve_managed_executable",
    "sanitize_tag",
    "wait_for_pid",
]
