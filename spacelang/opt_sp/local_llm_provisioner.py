"""Stdlib-only One-Click Local 4B AI Provisioner for OPT_SP.

Invariant Contract (see docs/ENGINEERING_PRINCIPLES.md):
  State Invariants:
    - Strictly standard library only (zero third-party runtime dependencies).
    - Downloads exclusively from pinned official/configured HTTPS origins
      (``github.com``, ``api.github.com``, ``*.githubusercontent.com``,
      ``huggingface.co``, ``*.hf.co``, ``*.huggingface.co``).
    - Strips ``Authorization`` headers on every cross-origin redirect so
      ``HF_TOKEN`` / ``GITHUB_TOKEN`` never leaks to third-party CDNs.
    - Verifies byte size, SHA-256 digest (fail-closed by default from trusted
      release/LFS metadata), and GGUF magic bytes (``b"GGUF"``) before
      atomically promoting ``.part`` files to final paths.
    - Validates release/model filenames as pure basenames contained within
      their cache subdirectories and verifies cached binary/model reuse against
      persisted provenance in ``local_ai.json`` and ``MIN_QWEN35_LLAMA_BUILD``.
    - Extracts multi-file ``llama.cpp`` archives safely (rejecting path
      traversal, symlinks/hardlinks, and zip bombs) into a versioned
      user-scoped directory so sibling ``.dll``/``.dylib``/``.so`` libs stay
      intact alongside ``llama-server``.
    - Persists resolved paths atomically to the trusted non-symlink
      ``local_ai.json`` config file (``0o600`` on POSIX), preserving CLI and
      environment overrides.
"""

from __future__ import annotations

from dataclasses import dataclass
import ctypes.util
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import re
import secrets
import shutil
import stat
import sys
import tarfile
from threading import Event, Lock
import time
from typing import Any, Callable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urljoin, urlparse
from urllib.request import HTTPRedirectHandler, OpenerDirector, Request, build_opener
import zipfile

from .local_llm import (
    _default_config_path,
    _load_trusted_local_config,
)

DEFAULT_HF_MODEL_REPO = "dawenwenL/spacelang-qwen3.5-4b-gguf"
DEFAULT_HF_MODEL_FILENAME = "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf"
DEFAULT_LLAMA_CPP_REPO = "ggml-org/llama.cpp"
DEFAULT_LLAMA_CPP_TAG = "latest"
MIN_QWEN35_LLAMA_BUILD = 7973

ENV_CACHE_DIR = "SPACELANG_CACHE_DIR"
ENV_HF_REPO = "SPACELANG_LOCAL_AI_HF_REPO"
ENV_HF_FILE = "SPACELANG_LOCAL_AI_HF_FILE"
ENV_HF_TOKEN = "HF_TOKEN"
ENV_HF_TOKEN_ALT = "HUGGING_FACE_HUB_TOKEN"
ENV_LLAMA_TAG = "SPACELANG_LLAMA_CPP_TAG"
ENV_GITHUB_TOKEN = "GITHUB_TOKEN"

_ALLOWED_EXACT_HOSTS: frozenset[str] = frozenset(
    {
        "github.com",
        "api.github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "huggingface.co",
        "hf.co",
    }
)
_ALLOWED_HOST_SUFFIXES: tuple[str, ...] = (
    ".githubusercontent.com",
    ".hf.co",
    ".huggingface.co",
)
_HF_AUTH_HOSTS: frozenset[str] = frozenset({"huggingface.co"})
_GH_AUTH_HOSTS: frozenset[str] = frozenset({"api.github.com", "github.com"})

_DOWNLOAD_CHUNK_BYTES = 64 * 1024
_DEFAULT_FREE_BUFFER_BYTES = 512 * 1024 * 1024
_MAX_ARCHIVE_EXTRACT_BYTES = 512 * 1024 * 1024
_MAX_ARCHIVE_MEMBERS = 2048
_MAX_REDIRECTS = 10
_BUILD_TAG_RE = re.compile(r"^b(\d+)$", re.IGNORECASE)
_REPO_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_DEST_LOCKS_GUARD = Lock()
_DEST_LOCKS: dict[str, Lock] = {}


def _resolve_user_agent() -> str:
    try:
        from .. import __version__

        if isinstance(__version__, str) and __version__.strip():
            return f"SpaceLang-OPT-SP/{__version__.strip()}"
    except Exception:  # noqa: BLE001
        pass
    return "SpaceLang-OPT-SP/0.3.0"


_USER_AGENT = _resolve_user_agent()


def _validate_repo_slug(raw_repo: str, *, label: str = "repository") -> str:
    """Validate a GitHub/Hugging Face ``owner/name`` slug before URL interpolation."""
    repo = raw_repo.strip()
    if (
        not repo
        or not _REPO_SLUG_RE.fullmatch(repo)
        or ".." in repo
        or any(seg in (".", "..") for seg in repo.split("/"))
    ):
        raise ProvisionError(
            "invalid_repo",
            f"Invalid {label} {raw_repo!r}: expected 'owner/name' with alphanumeric, '.', '_', or '-' characters.",
        )
    return repo


def _dest_staging_lock(dest_path: Path) -> Lock:
    key = str(dest_path.resolve())
    with _DEST_LOCKS_GUARD:
        lock = _DEST_LOCKS.get(key)
        if lock is None:
            lock = Lock()
            _DEST_LOCKS[key] = lock
        return lock


# ------------------------------------------------------------------ Errors & Models


class ProvisionError(RuntimeError):
    """Actionable, structured provisioning failure."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)


class ProvisionCancelled(ProvisionError):
    """Raised when the user cancels an in-flight provisioning job."""

    def __init__(self, message: str = "Local AI setup was cancelled.") -> None:
        super().__init__("cancelled", message)


@dataclass(frozen=True)
class HostPlatform:
    os_family: str  # "darwin", "windows", "linux"
    arch: str  # "arm64", "x86_64"
    accelerator: str  # "metal", "vulkan", "cpu"
    asset_suffixes: tuple[str, ...]
    binary_name: str  # "llama-server.exe" or "llama-server"


@dataclass(frozen=True)
class ResolvedBinaryAsset:
    tag: str
    asset_name: str
    url: str
    size: int | None
    sha256: str | None


@dataclass(frozen=True)
class ResolvedModelAsset:
    repo: str
    filename: str
    local_name: str
    url: str
    size: int | None
    sha256: str | None


@dataclass(frozen=True)
class ProvisionResult:
    binary_path: Path
    model_path: Path
    config_path: Path
    release_tag: str | None
    model_repo: str
    model_file: str
    binary_reused: bool
    model_reused: bool


ProgressCallback = Callable[[str, dict[str, Any]], None]


# ------------------------------------------------------------------ Paths & Platform Detection


def default_cache_root(cache_dir: str | Path | None = None) -> Path:
    """Return user-scoped SpaceLang cache root (default ``~/.spacelang``)."""
    if cache_dir is not None and str(cache_dir).strip():
        return Path(cache_dir).expanduser()
    env_dir = os.environ.get(ENV_CACHE_DIR, "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".spacelang"


def _detect_vulkan(os_family: str) -> bool:
    if os_family == "windows":
        sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        return (sys_root / "System32" / "vulkan-1.dll").is_file()
    if os_family == "linux":
        candidates = (
            Path("/usr/lib/x86_64-linux-gnu/libvulkan.so.1"),
            Path("/usr/lib64/libvulkan.so.1"),
            Path("/usr/lib/libvulkan.so.1"),
        )
        if any(p.is_file() for p in candidates):
            return True
        try:
            return bool(ctypes.util.find_library("vulkan"))
        except Exception:  # noqa: BLE001
            return False
    return False


def detect_host_platform(
    *,
    system_override: str | None = None,
    machine_override: str | None = None,
    has_vulkan_override: bool | None = None,
) -> HostPlatform:
    """Detect host OS/arch/accelerator and return ordered `llama.cpp` release asset suffixes."""
    raw_sys = (system_override if system_override is not None else sys.platform).strip().lower()
    raw_mach = (machine_override if machine_override is not None else platform.machine()).strip().lower()

    if raw_sys.startswith("darwin") or raw_sys == "macos":
        os_family = "darwin"
    elif raw_sys.startswith("win") or raw_sys in ("nt", "cygwin", "msys"):
        os_family = "windows"
    elif raw_sys.startswith("linux"):
        os_family = "linux"
    else:
        raise ProvisionError(
            "unsupported_platform",
            f"Unsupported operating system for one-click llama-server setup: {raw_sys!r}. "
            "Install llama-server manually and pass --local-ai-bin.",
        )

    if raw_mach in ("arm64", "aarch64"):
        arch = "arm64"
    elif raw_mach in ("x86_64", "amd64", "x64"):
        arch = "x86_64"
    else:
        raise ProvisionError(
            "unsupported_platform",
            f"Unsupported CPU architecture for one-click llama-server setup: {raw_mach!r}. "
            "Install llama-server manually and pass --local-ai-bin.",
        )

    binary_name = "llama-server.exe" if os_family == "windows" else "llama-server"

    if os_family == "darwin":
        if arch == "arm64":
            return HostPlatform(
                os_family="darwin",
                arch="arm64",
                accelerator="metal",
                asset_suffixes=("-bin-macos-arm64.tar.gz", "-bin-macos-arm64.zip"),
                binary_name=binary_name,
            )
        return HostPlatform(
            os_family="darwin",
            arch="x86_64",
            accelerator="cpu",
            asset_suffixes=("-bin-macos-x64.tar.gz", "-bin-macos-x64.zip"),
            binary_name=binary_name,
        )

    has_vulkan = bool(has_vulkan_override) if has_vulkan_override is not None else _detect_vulkan(os_family)

    if os_family == "windows":
        if arch == "arm64":
            return HostPlatform(
                os_family="windows",
                arch="arm64",
                accelerator="cpu",
                asset_suffixes=("-bin-win-cpu-arm64.zip",),
                binary_name=binary_name,
            )
        if has_vulkan:
            return HostPlatform(
                os_family="windows",
                arch="x86_64",
                accelerator="vulkan",
                asset_suffixes=("-bin-win-vulkan-x64.zip", "-bin-win-cpu-x64.zip"),
                binary_name=binary_name,
            )
        return HostPlatform(
            os_family="windows",
            arch="x86_64",
            accelerator="cpu",
            asset_suffixes=("-bin-win-cpu-x64.zip", "-bin-win-vulkan-x64.zip"),
            binary_name=binary_name,
        )

    # Linux
    if arch == "arm64":
        return HostPlatform(
            os_family="linux",
            arch="arm64",
            accelerator="cpu",
            asset_suffixes=("-bin-ubuntu-arm64.tar.gz", "-bin-ubuntu-arm64.zip"),
            binary_name=binary_name,
        )
    if has_vulkan:
        return HostPlatform(
            os_family="linux",
            arch="x86_64",
            accelerator="vulkan",
            asset_suffixes=(
                "-bin-ubuntu-vulkan-x64.tar.gz",
                "-bin-ubuntu-vulkan-x64.zip",
                "-bin-ubuntu-x64.tar.gz",
                "-bin-ubuntu-x64.zip",
            ),
            binary_name=binary_name,
        )
    return HostPlatform(
        os_family="linux",
        arch="x86_64",
        accelerator="cpu",
        asset_suffixes=("-bin-ubuntu-x64.tar.gz", "-bin-ubuntu-x64.zip"),
        binary_name=binary_name,
    )


def _extract_build_number(tag_or_name: str | None) -> int | None:
    if not tag_or_name:
        return None
    text = str(tag_or_name).strip()
    if text.lower().startswith("llama-cpp-"):
        text = text[len("llama-cpp-") :]
    match = _BUILD_TAG_RE.match(text)
    return int(match.group(1)) if match else None


def _validate_safe_filename(raw_name: Any, *, label: str = "filename") -> str:
    """Validate that a remote asset or model name is a pure single-segment basename."""
    name = str(raw_name or "").strip()
    if (
        not name
        or "\x00" in name
        or "/" in name
        or "\\" in name
        or ":" in name
        or name in (".", "..")
        or Path(name).name != name
    ):
        raise ProvisionError("archive_error", f"Refusing unsafe {label}: {raw_name!r}")
    return name


def _resolve_contained_path(base_dir: Path, filename: str, *, label: str = "filename") -> Path:
    """Resolve `base_dir / filename` after enforcing basename and directory containment."""
    safe_name = _validate_safe_filename(filename, label=label)
    root_resolved = base_dir.resolve()
    candidate = (root_resolved / safe_name).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ProvisionError(
            "archive_error",
            f"Refusing {label} escaping target directory: {filename!r}",
        ) from exc
    return base_dir / safe_name


def _is_within_dir(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except (OSError, ValueError):
        return False


def find_cached_llama_binary(
    cache_root: Path,
    *,
    binary_name: str | None = None,
    min_build: int = MIN_QWEN35_LLAMA_BUILD,
) -> Path | None:
    """Locate an already-extracted `llama-server` (`>= min_build`) under `<cache_root>/bin/llama-cpp-*/`."""
    bin_root = cache_root / "bin"
    if not bin_root.is_dir():
        return None
    want = binary_name or ("llama-server.exe" if os.name == "nt" else "llama-server")
    eligible: list[tuple[int, float, Path]] = []
    for d in bin_root.iterdir():
        if d.is_symlink() or not d.is_dir() or not d.name.startswith("llama-cpp-"):
            continue
        build_num = _extract_build_number(d.name)
        if build_num is None or build_num < min_build:
            continue
        try:
            mtime = d.stat().st_mtime
        except OSError:
            mtime = 0.0
        eligible.append((build_num, mtime, d))
    eligible.sort(key=lambda item: (item[0], item[1]), reverse=True)
    for _, _, d in eligible:
        d_resolved = d.resolve()
        for candidate in (d / want, d / "build" / "bin" / want):
            if not candidate.is_symlink() and candidate.is_file() and _is_within_dir(candidate, d_resolved):
                return candidate
        for hit in d.rglob(want):
            if not hit.is_symlink() and hit.is_file() and _is_within_dir(hit, d_resolved):
                return hit
    return None


# ------------------------------------------------------------------ URL Security & Redirects


def validate_download_url(
    url: str,
    *,
    allow_loopback_http: bool = False,
) -> tuple[str, str]:
    """Validate that `url` targets a pinned HTTPS origin (or loopback in tests)."""
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if not host:
        raise ProvisionError("network_error", f"Invalid download URL (missing host): {url!r}")
    if allow_loopback_http and scheme in ("http", "https") and host in ("127.0.0.1", "localhost", "::1"):
        return scheme, host
    if scheme != "https":
        raise ProvisionError(
            "network_error",
            f"Refusing insecure non-HTTPS download URL: {scheme}://{host}",
        )
    if host in _ALLOWED_EXACT_HOSTS or any(host.endswith(sfx) for sfx in _ALLOWED_HOST_SUFFIXES):
        return scheme, host
    raise ProvisionError(
        "network_error",
        f"Refusing download from untrusted host {host!r} (outside official GitHub/Hugging Face allowlist).",
    )


class _SafeRedirectHandler(HTTPRedirectHandler):
    """Validate redirect targets against the origin allowlist and strip auth cross-origin."""

    def __init__(
        self,
        *,
        auth_hosts: frozenset[str],
        allow_loopback_http: bool = False,
    ) -> None:
        super().__init__()
        self._auth_hosts = auth_hosts
        self._allow_loopback_http = allow_loopback_http
        self._redirect_count = 0

    def redirect_request(
        self,
        req: Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> Request | None:
        self._redirect_count += 1
        if self._redirect_count > _MAX_REDIRECTS:
            raise ProvisionError("network_error", f"Too many redirects (>{_MAX_REDIRECTS}) while downloading.")
        resolved = urljoin(req.full_url, newurl)
        _, new_host = validate_download_url(resolved, allow_loopback_http=self._allow_loopback_http)
        new_req = super().redirect_request(req, fp, code, msg, headers, resolved)
        if new_req is None:
            return None
        # Strip Authorization whenever redirecting to any host not explicitly authorized for tokens.
        if new_host not in self._auth_hosts:
            for hdr_name in list(new_req.headers.keys()):
                if hdr_name.lower() == "authorization":
                    new_req.remove_header(hdr_name)
            for hdr_name in list(new_req.unredirected_hdrs.keys()):
                if hdr_name.lower() == "authorization":
                    del new_req.unredirected_hdrs[hdr_name]
        return new_req


def _build_safe_opener(*, auth_hosts: frozenset[str], allow_loopback_http: bool = False) -> OpenerDirector:
    return build_opener(
        _SafeRedirectHandler(auth_hosts=auth_hosts, allow_loopback_http=allow_loopback_http)
    )


def _fetch_json(
    url: str,
    *,
    token: str | None = None,
    auth_hosts: frozenset[str] = frozenset(),
    timeout: float = 20.0,
    allow_loopback_http: bool = False,
) -> Any:
    _, host = validate_download_url(url, allow_loopback_http=allow_loopback_http)
    headers = {"User-Agent": _USER_AGENT, "Accept": "application/json"}
    if token and (host in auth_hosts or allow_loopback_http):
        headers["Authorization"] = f"Bearer {token}"
    req = Request(url, headers=headers, method="GET")
    opener = _build_safe_opener(auth_hosts=auth_hosts, allow_loopback_http=allow_loopback_http)
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read(8 * 1024 * 1024)
            return json.loads(raw.decode("utf-8"))
    except HTTPError as exc:
        if exc.code in (401, 403):
            if "github.com" in host and exc.headers and exc.headers.get("X-RateLimit-Remaining") == "0":
                raise ProvisionError(
                    "rate_limited",
                    "GitHub API rate limit reached while looking up llama-server releases. "
                    "Wait a few minutes or set GITHUB_TOKEN / SPACELANG_LOCAL_AI_BIN.",
                ) from exc
            raise ProvisionError(
                "auth_required",
                f"Access denied (HTTP {exc.code}) for {url}. "
                "If using a private Hugging Face repo, set the HF_TOKEN environment variable and retry.",
            ) from exc
        if exc.code == 404:
            raise ProvisionError("model_not_found", f"Resource not found (HTTP 404): {url}") from exc
        raise ProvisionError("network_error", f"HTTP {exc.code} fetching metadata from {host}.") from exc
    except (URLError, OSError, TimeoutError, http.client.HTTPException, ValueError) as exc:
        if isinstance(exc, ProvisionError):
            raise
        raise ProvisionError("network_error", f"Network error contacting {host}: {exc}") from exc


# ------------------------------------------------------------------ Release & Model Resolution


def _parse_sha256_digest(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip().strip('"').lower()
    if text.startswith("sha256:"):
        text = text[len("sha256:") :]
    if len(text) == 64 and all(ch in "0123456789abcdef" for ch in text):
        return text
    return None


def _select_release_asset(
    release_payload: Mapping[str, Any],
    host_platform: HostPlatform,
    *,
    allow_loopback_http: bool = False,
    require_sha256: bool = True,
) -> ResolvedBinaryAsset:
    tag = str(release_payload.get("tag_name") or "").strip()
    m = _BUILD_TAG_RE.match(tag)
    if m and int(m.group(1)) < MIN_QWEN35_LLAMA_BUILD:
        raise ProvisionError(
            "unsupported_platform",
            f"llama.cpp release {tag} is older than b{MIN_QWEN35_LLAMA_BUILD} (required for Qwen3.5).",
        )
    assets = release_payload.get("assets")
    if not isinstance(assets, list) or not assets:
        raise ProvisionError("network_error", f"No downloadable assets found in llama.cpp release {tag or 'latest'}.")

    by_suffix: list[tuple[int, Mapping[str, Any]]] = []
    for asset in assets:
        if not isinstance(asset, Mapping):
            continue
        name = str(asset.get("name") or "")
        low = name.lower()
        if not low.startswith("llama-"):
            continue
        for prio, suffix in enumerate(host_platform.asset_suffixes):
            if low.endswith(suffix):
                by_suffix.append((prio, asset))
                break

    if not by_suffix:
        raise ProvisionError(
            "unsupported_platform",
            f"No prebuilt llama.cpp archive matching {host_platform.os_family}/{host_platform.arch} "
            f"({', '.join(host_platform.asset_suffixes)}) found in release {tag or 'latest'}.",
        )
    by_suffix.sort(key=lambda pair: pair[0])
    chosen = by_suffix[0][1]
    asset_name = _validate_safe_filename(chosen.get("name"), label="release asset name")
    url = str(chosen.get("browser_download_url") or "").strip()
    validate_download_url(url, allow_loopback_http=allow_loopback_http)
    raw_size = chosen.get("size")
    size = int(raw_size) if isinstance(raw_size, int) and raw_size > 0 else None
    sha256 = _parse_sha256_digest(chosen.get("digest"))
    if require_sha256 and sha256 is None:
        raise ProvisionError(
            "integrity_error",
            f"llama.cpp release {tag or 'latest'} asset {asset_name!r} is missing a trusted SHA-256 digest.",
        )
    return ResolvedBinaryAsset(
        tag=tag or "latest",
        asset_name=asset_name,
        url=url,
        size=size,
        sha256=sha256,
    )


def _select_asset_from_releases(
    releases: Sequence[Mapping[str, Any]],
    host_platform: HostPlatform,
    *,
    allow_loopback_http: bool = False,
    require_sha256: bool = True,
) -> ResolvedBinaryAsset:
    """Pick the newest non-draft `b<num>` (`>= b7973`) release containing a matching `llama-*` archive.

    Skips metadata-only semver releases (such as `v1.2.0` shipping only `nightly-tag.txt`),
    draft releases, and in-flight CI builds that do not yet include the host platform archive.
    """
    build_candidates: list[tuple[int, Mapping[str, Any]]] = []
    other_candidates: list[Mapping[str, Any]] = []

    for rel in releases:
        if not isinstance(rel, Mapping) or rel.get("draft"):
            continue
        tag = str(rel.get("tag_name") or "").strip()
        m = _BUILD_TAG_RE.match(tag)
        if m:
            build_num = int(m.group(1))
            if build_num >= MIN_QWEN35_LLAMA_BUILD:
                build_candidates.append((build_num, rel))
        else:
            other_candidates.append(rel)

    build_candidates.sort(key=lambda pair: pair[0], reverse=True)
    ordered = [rel for _, rel in build_candidates] + other_candidates
    last_err: ProvisionError | None = None

    for rel in ordered:
        try:
            return _select_release_asset(
                rel,
                host_platform,
                allow_loopback_http=allow_loopback_http,
                require_sha256=require_sha256,
            )
        except ProvisionError as exc:
            if exc.code == "archive_error":
                raise
            last_err = exc
            continue

    if last_err is not None:
        raise last_err
    raise ProvisionError(
        "unsupported_platform",
        f"No prebuilt llama.cpp release (>= b{MIN_QWEN35_LLAMA_BUILD}) matching "
        f"{host_platform.os_family}/{host_platform.arch} was found.",
    )


def resolve_llama_release_asset(
    host_platform: HostPlatform,
    *,
    repo: str = DEFAULT_LLAMA_CPP_REPO,
    tag: str | None = None,
    github_token: str | None = None,
    api_base_url: str = "https://api.github.com",
    allow_loopback_http: bool = False,
    require_sha256: bool = True,
) -> ResolvedBinaryAsset:
    """Resolve the matching `ggml-org/llama.cpp` release archive for `host_platform`."""
    safe_repo = _validate_repo_slug(repo, label="GitHub repository")
    eff_tag = (tag or os.environ.get(ENV_LLAMA_TAG, "").strip() or DEFAULT_LLAMA_CPP_TAG).strip()
    tok = github_token if github_token is not None else (os.environ.get(ENV_GITHUB_TOKEN, "").strip() or None)

    if eff_tag.lower() == "latest":
        url = f"{api_base_url.rstrip('/')}/repos/{safe_repo}/releases?per_page=15"
        payload = _fetch_json(
            url,
            token=tok,
            auth_hosts=_GH_AUTH_HOSTS,
            allow_loopback_http=allow_loopback_http,
        )
        if not isinstance(payload, list):
            raise ProvisionError("network_error", "Unexpected GitHub releases list API response format.")
        return _select_asset_from_releases(
            payload,
            host_platform,
            allow_loopback_http=allow_loopback_http,
            require_sha256=require_sha256,
        )

    url = f"{api_base_url.rstrip('/')}/repos/{safe_repo}/releases/tags/{quote(eff_tag, safe='')}"
    payload = _fetch_json(
        url,
        token=tok,
        auth_hosts=_GH_AUTH_HOSTS,
        allow_loopback_http=allow_loopback_http,
    )
    if not isinstance(payload, Mapping):
        raise ProvisionError("network_error", "Unexpected GitHub releases API response format.")
    return _select_release_asset(
        payload,
        host_platform,
        allow_loopback_http=allow_loopback_http,
        require_sha256=require_sha256,
    )


def _select_gguf_from_tree(
    tree_entries: Sequence[Mapping[str, Any]],
    *,
    repo: str,
    preferred_filename: str | None,
    hf_base_url: str = "https://huggingface.co",
    require_sha256: bool = True,
) -> ResolvedModelAsset:
    gguf_files = [
        e for e in tree_entries
        if isinstance(e, Mapping)
        and str(e.get("type") or "file") == "file"
        and str(e.get("path") or "").lower().endswith(".gguf")
    ]
    if not gguf_files:
        raise ProvisionError(
            "model_not_found",
            f"No .gguf model files found in Hugging Face repository {repo!r}.",
        )

    def _pick_newest_prefer_root(candidates: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
        roots = [e for e in candidates if "/" not in str(e.get("path") or "").lstrip("/")]
        pool = roots if roots else list(candidates)
        return max(pool, key=lambda e: str(e.get("path") or "").lstrip("/"))

    chosen: Mapping[str, Any] | None = None
    if preferred_filename:
        pref_norm = preferred_filename.strip().lstrip("/")
        for entry in gguf_files:
            p = str(entry.get("path") or "").lstrip("/")
            if p == pref_norm:
                chosen = entry
                break
        if chosen is None:
            basename_hits = [
                entry
                for entry in gguf_files
                if (
                    str(entry.get("path") or "").lstrip("/").lower().endswith("/" + pref_norm.lower())
                    or Path(str(entry.get("path") or "")).name.lower() == pref_norm.lower()
                )
            ]
            if basename_hits:
                chosen = _pick_newest_prefer_root(basename_hits)
        if chosen is None and os.environ.get(ENV_HF_FILE, "").strip():
            raise ProvisionError(
                "model_not_found",
                f"Configured GGUF file {pref_norm!r} was not found in repository {repo!r}.",
            )

    if chosen is None:
        # Prefer Q4_K_M quantizations (root files first, then lexicographically newest subfolder).
        q4 = [e for e in gguf_files if "q4_k_m" in str(e.get("path") or "").lower()]
        chosen = _pick_newest_prefer_root(q4 if q4 else gguf_files)

    remote_path = str(chosen["path"]).lstrip("/")
    if "\\" in remote_path or "\x00" in remote_path or any(seg in ("", ".", "..") for seg in remote_path.split("/")):
        raise ProvisionError("archive_error", f"Refusing unsafe Hugging Face model path: {remote_path!r}")
    local_name = _validate_safe_filename(remote_path.split("/")[-1], label="model filename")
    lfs = chosen.get("lfs") if isinstance(chosen.get("lfs"), Mapping) else {}
    raw_size = lfs.get("size") if isinstance(lfs.get("size"), int) else chosen.get("size")
    size = int(raw_size) if isinstance(raw_size, int) and raw_size > 0 else None
    sha256 = _parse_sha256_digest(lfs.get("oid"))
    if require_sha256 and sha256 is None:
        raise ProvisionError(
            "integrity_error",
            f"Model {remote_path!r} in Hugging Face repository {repo!r} is missing an LFS SHA-256 digest.",
        )
    encoded_path = "/".join(quote(seg, safe="") for seg in remote_path.split("/"))
    url = f"{hf_base_url.rstrip('/')}/{repo}/resolve/main/{encoded_path}"
    return ResolvedModelAsset(
        repo=repo,
        filename=remote_path,
        local_name=local_name,
        url=url,
        size=size,
        sha256=sha256,
    )


def resolve_hf_model_asset(
    *,
    repo: str | None = None,
    filename: str | None = None,
    hf_token: str | None = None,
    hf_base_url: str = "https://huggingface.co",
    allow_loopback_http: bool = False,
    require_sha256: bool = True,
) -> ResolvedModelAsset:
    """Resolve the GGUF model download URL, exact byte size, and LFS SHA-256 from Hugging Face."""
    eff_repo = _validate_repo_slug(
        repo or os.environ.get(ENV_HF_REPO, "").strip() or DEFAULT_HF_MODEL_REPO,
        label="Hugging Face repository",
    )
    eff_file = (
        filename
        if filename is not None
        else (os.environ.get(ENV_HF_FILE, "").strip() or DEFAULT_HF_MODEL_FILENAME)
    )
    tok = (
        hf_token
        if hf_token is not None
        else (
            os.environ.get(ENV_HF_TOKEN, "").strip()
            or os.environ.get(ENV_HF_TOKEN_ALT, "").strip()
            or None
        )
    )
    tree_url = f"{hf_base_url.rstrip('/')}/api/models/{eff_repo}/tree/main?recursive=true"
    entries = _fetch_json(
        tree_url,
        token=tok,
        auth_hosts=_HF_AUTH_HOSTS,
        allow_loopback_http=allow_loopback_http,
    )
    if not isinstance(entries, list):
        raise ProvisionError("network_error", f"Unexpected Hugging Face tree response for {eff_repo!r}.")
    return _select_gguf_from_tree(
        entries,
        repo=eff_repo,
        preferred_filename=eff_file,
        hf_base_url=hf_base_url,
        require_sha256=require_sha256,
    )


# ------------------------------------------------------------------ Resumable Download & Integrity


def _sha256_file(path: Path, *, cancel_event: Event | None = None) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise ProvisionCancelled()
            chunk = fh.read(256 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _check_disk_space(target_dir: Path, required_bytes: int, *, buffer_bytes: int) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(target_dir).free
    need = max(0, int(required_bytes)) + max(0, int(buffer_bytes))
    if free_bytes < need:
        need_gb = need / (1024**3)
        free_gb = free_bytes / (1024**3)
        raise ProvisionError(
            "insufficient_disk_space",
            f"Insufficient disk space in {target_dir}: need {need_gb:.2f} GB free, only {free_gb:.2f} GB available.",
        )


def download_file_resumable(
    url: str,
    dest_path: Path,
    *,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    require_sha256: bool = True,
    require_gguf_magic: bool = False,
    token: str | None = None,
    auth_hosts: frozenset[str] = frozenset(),
    cancel_event: Event | None = None,
    cleanup_part_on_cancel: bool = False,
    progress_cb: Callable[[int, int | None, float], None] | None = None,
    timeout: float = 30.0,
    min_free_buffer_bytes: int = _DEFAULT_FREE_BUFFER_BYTES,
    allow_loopback_http: bool = False,
) -> Path:
    """Download `url` to `dest_path` via `<name>.part` with Range resume, cancel & fail-closed SHA-256."""
    if cancel_event is not None and cancel_event.is_set():
        raise ProvisionCancelled()
    _, host = validate_download_url(url, allow_loopback_http=allow_loopback_http)

    verified_sha256: str | None = None
    if expected_sha256 is not None:
        verified_sha256 = _parse_sha256_digest(expected_sha256)
        if verified_sha256 is None:
            raise ProvisionError(
                "integrity_error",
                f"Invalid expected SHA-256 digest for {dest_path.name}.",
            )
    elif require_sha256:
        raise ProvisionError(
            "integrity_error",
            f"Refusing unverified download of {dest_path.name}: missing trusted SHA-256 digest in metadata.",
        )

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_lock = _dest_staging_lock(dest_path)
    owns_shared_part = dest_lock.acquire(blocking=False)
    if owns_shared_part:
        part_path = dest_path.with_name(dest_path.name + ".part")
    else:
        part_path = dest_path.with_name(f"{dest_path.name}.part.{os.getpid()}.{secrets.token_hex(6)}")

    try:
        resume_offset = 0
        if owns_shared_part and part_path.is_file():
            part_size = part_path.stat().st_size
            if expected_size is not None and part_size > expected_size:
                part_path.unlink(missing_ok=True)
                resume_offset = 0
            else:
                resume_offset = part_size

        if expected_size is not None:
            _check_disk_space(
                dest_path.parent,
                max(0, expected_size - resume_offset),
                buffer_bytes=min_free_buffer_bytes,
            )

        need_download = not (
            owns_shared_part
            and expected_size is not None
            and resume_offset == expected_size
            and part_path.is_file()
        )
        if need_download:
            headers = {"User-Agent": _USER_AGENT}
            if token and (host in auth_hosts or allow_loopback_http):
                headers["Authorization"] = f"Bearer {token}"
            if resume_offset > 0:
                headers["Range"] = f"bytes={resume_offset}-"

            req = Request(url, headers=headers, method="GET")
            opener = _build_safe_opener(auth_hosts=auth_hosts, allow_loopback_http=allow_loopback_http)

            try:
                resp = opener.open(req, timeout=timeout)
            except HTTPError as exc:
                if exc.code == 416 and expected_size is not None and resume_offset == expected_size:
                    need_download = False
                    resp = None
                elif exc.code in (401, 403):
                    raise ProvisionError(
                        "auth_required",
                        f"Download authentication required (HTTP {exc.code}) for {url}. "
                        "Set HF_TOKEN if accessing a private repository.",
                    ) from exc
                elif exc.code == 404:
                    raise ProvisionError("model_not_found", f"Download target not found (HTTP 404): {url}") from exc
                else:
                    raise ProvisionError("network_error", f"HTTP {exc.code} while downloading {dest_path.name}.") from exc
            except (URLError, OSError, TimeoutError, http.client.HTTPException) as exc:
                if isinstance(exc, ProvisionError):
                    raise
                raise ProvisionError("network_error", f"Network error downloading {dest_path.name}: {exc}") from exc

            if need_download and resp is not None:
                try:
                    status = getattr(resp, "status", 200)
                    resp_headers = resp.headers
                    content_len_hdr = resp_headers.get("Content-Length") if resp_headers else None
                    resp_len = int(content_len_hdr) if content_len_hdr and content_len_hdr.isdigit() else None

                    if status == 206 and resume_offset > 0:
                        file_mode = "ab"
                        downloaded = resume_offset
                        total_bytes = (
                            expected_size
                            if expected_size is not None
                            else (resume_offset + resp_len if resp_len is not None else None)
                        )
                    else:
                        file_mode = "wb"
                        resume_offset = 0
                        downloaded = 0
                        total_bytes = expected_size if expected_size is not None else resp_len

                    if total_bytes is not None and expected_size is None:
                        _check_disk_space(
                            dest_path.parent,
                            max(0, total_bytes - downloaded),
                            buffer_bytes=min_free_buffer_bytes,
                        )

                    t_start = time.monotonic()
                    session_bytes = 0
                    last_emit = 0.0
                    if progress_cb is not None:
                        progress_cb(downloaded, total_bytes, 0.0)

                    with part_path.open(file_mode) as fh:
                        while True:
                            if cancel_event is not None and cancel_event.is_set():
                                raise ProvisionCancelled()
                            chunk = resp.read(_DOWNLOAD_CHUNK_BYTES)
                            if not chunk:
                                break
                            if cancel_event is not None and cancel_event.is_set():
                                raise ProvisionCancelled()
                            fh.write(chunk)
                            n = len(chunk)
                            downloaded += n
                            session_bytes += n
                            now = time.monotonic()
                            if progress_cb is not None and (now - last_emit >= 0.1 or (total_bytes and downloaded >= total_bytes)):
                                elapsed = max(1e-3, now - t_start)
                                speed_mbps = (session_bytes / (1024 * 1024)) / elapsed
                                progress_cb(downloaded, total_bytes, speed_mbps)
                                last_emit = now
                        fh.flush()
                except ProvisionCancelled:
                    if cleanup_part_on_cancel or not owns_shared_part:
                        part_path.unlink(missing_ok=True)
                    raise
                except (OSError, TimeoutError, http.client.HTTPException, URLError) as exc:
                    if not owns_shared_part:
                        part_path.unlink(missing_ok=True)
                    raise ProvisionError("network_error", f"Download interrupted for {dest_path.name}: {exc}") from exc
                finally:
                    try:
                        resp.close()
                    except Exception:  # noqa: BLE001
                        pass

        # Final integrity verification before atomic rename.
        actual_size = part_path.stat().st_size if part_path.is_file() else 0
        if expected_size is not None and actual_size != expected_size:
            part_path.unlink(missing_ok=True)
            raise ProvisionError(
                "integrity_error",
                f"Size mismatch for {dest_path.name}: got {actual_size} bytes, expected {expected_size} bytes.",
            )

        if require_gguf_magic:
            with part_path.open("rb") as fh:
                magic = fh.read(4)
            if magic != b"GGUF":
                part_path.unlink(missing_ok=True)
                raise ProvisionError(
                    "integrity_error",
                    f"Downloaded model {dest_path.name} is not a valid GGUF file (bad header magic).",
                )

        if verified_sha256:
            actual_sha = _sha256_file(part_path, cancel_event=cancel_event)
            if actual_sha.lower() != verified_sha256.lower():
                part_path.unlink(missing_ok=True)
                raise ProvisionError(
                    "integrity_error",
                    f"SHA-256 verification failed for {dest_path.name} (got {actual_sha[:12]}..., expected {verified_sha256[:12]}...).",
                )

        os.replace(part_path, dest_path)
        if progress_cb is not None:
            progress_cb(actual_size, actual_size, 0.0)
        return dest_path
    finally:
        if not owns_shared_part:
            part_path.unlink(missing_ok=True)
        else:
            dest_lock.release()


# ------------------------------------------------------------------ Safe Archive Extraction


def _validate_archive_member_path(raw_name: str, dest_root: Path) -> Path:
    norm = raw_name.replace("\\", "/")
    if not norm or norm.startswith("/") or (len(norm) >= 2 and norm[0].isalpha() and norm[1] == ":"):
        raise ProvisionError("archive_error", f"Refusing unsafe absolute archive entry: {raw_name!r}")
    parts = [p for p in norm.split("/") if p and p != "."]
    if any(p == ".." for p in parts):
        raise ProvisionError("archive_error", f"Refusing path-traversal archive entry: {raw_name!r}")
    if not parts:
        return dest_root
    target = (dest_root / Path(*parts)).resolve()
    root_resolved = dest_root.resolve()
    try:
        target.relative_to(root_resolved)
    except ValueError as exc:
        raise ProvisionError("archive_error", f"Archive entry escapes target directory: {raw_name!r}") from exc
    return target


def extract_llama_archive(
    archive_path: Path,
    dest_dir: Path,
    *,
    binary_name: str,
    cancel_event: Event | None = None,
) -> Path:
    """Safely extract a multi-file `llama.cpp` `.zip` or `.tar.gz` archive and return `llama-server`."""
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dest_dir.with_name(f"{dest_dir.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    total_written = 0
    member_count = 0
    low_name = archive_path.name.lower()

    try:
        if low_name.endswith(".zip"):
            with zipfile.ZipFile(archive_path, "r") as zf:
                for info in zf.infolist():
                    if cancel_event is not None and cancel_event.is_set():
                        raise ProvisionCancelled()
                    member_count += 1
                    if member_count > _MAX_ARCHIVE_MEMBERS:
                        raise ProvisionError("archive_error", "Archive contains too many entries.")
                    # Reject symlinks encoded in POSIX external_attr.
                    unix_mode = (info.external_attr >> 16) & 0xFFFF
                    if stat.S_ISLNK(unix_mode):
                        raise ProvisionError("archive_error", f"Refusing symlink inside zip archive: {info.filename!r}")
                    out_path = _validate_archive_member_path(info.filename, tmp_dir)
                    if info.is_dir():
                        out_path.mkdir(parents=True, exist_ok=True)
                        continue
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src, out_path.open("wb") as dst:
                        while True:
                            chunk = src.read(_DOWNLOAD_CHUNK_BYTES)
                            if not chunk:
                                break
                            total_written += len(chunk)
                            if total_written > _MAX_ARCHIVE_EXTRACT_BYTES:
                                raise ProvisionError("archive_error", "Archive exceeded maximum extracted size limit.")
                            dst.write(chunk)
                    if os.name != "nt" and (unix_mode & 0o111):
                        os.chmod(out_path, 0o755)
        elif low_name.endswith(".tar.gz") or low_name.endswith(".tgz"):
            with tarfile.open(archive_path, "r:gz") as tf:
                for member in tf.getmembers():
                    if cancel_event is not None and cancel_event.is_set():
                        raise ProvisionCancelled()
                    member_count += 1
                    if member_count > _MAX_ARCHIVE_MEMBERS:
                        raise ProvisionError("archive_error", "Archive contains too many entries.")
                    if member.issym() or member.islnk() or member.isdev():
                        raise ProvisionError("archive_error", f"Refusing symlink/special entry in tar archive: {member.name!r}")
                    out_path = _validate_archive_member_path(member.name, tmp_dir)
                    if member.isdir():
                        out_path.mkdir(parents=True, exist_ok=True)
                        continue
                    if not member.isfile():
                        continue
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        continue
                    with extracted, out_path.open("wb") as dst:
                        while True:
                            chunk = extracted.read(_DOWNLOAD_CHUNK_BYTES)
                            if not chunk:
                                break
                            total_written += len(chunk)
                            if total_written > _MAX_ARCHIVE_EXTRACT_BYTES:
                                raise ProvisionError("archive_error", "Archive exceeded maximum extracted size limit.")
                            dst.write(chunk)
                    if os.name != "nt" and (member.mode & 0o111):
                        os.chmod(out_path, 0o755)
        else:
            raise ProvisionError("archive_error", f"Unsupported llama.cpp archive format: {archive_path.name}")

        # Verify expected binary exists inside extracted tree before promoting.
        found_tmp: Path | None = None
        for hit in tmp_dir.rglob(binary_name):
            if hit.is_file():
                found_tmp = hit
                break
        if found_tmp is None:
            raise ProvisionError(
                "archive_error",
                f"Extracted archive {archive_path.name} did not contain {binary_name!r}.",
            )
        if os.name != "nt":
            os.chmod(found_tmp, 0o755)

        rel_bin = found_tmp.relative_to(tmp_dir)
        if dest_dir.exists():
            shutil.rmtree(dest_dir, ignore_errors=True)
        os.replace(tmp_dir, dest_dir)
        return dest_dir / rel_bin
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


# ------------------------------------------------------------------ Trusted Config Persistence


def save_trusted_local_config(
    *,
    model_path: Path,
    binary_path: Path,
    config_path: Path | None = None,
    extra_meta: Mapping[str, Any] | None = None,
    clear_keys: Sequence[str] = (),
) -> Path:
    """Persist provisioned paths atomically into the trusted non-symlink `local_ai.json`."""
    cfg_path = config_path or _default_config_path()
    try:
        st = os.lstat(cfg_path)
        if stat.S_ISLNK(st.st_mode):
            raise ProvisionError("archive_error", f"Refusing to write symlinked config file: {cfg_path}")
    except FileNotFoundError:
        pass

    existing = _load_trusted_local_config(cfg_path)
    merged: dict[str, Any] = dict(existing)
    for key in clear_keys:
        merged.pop(key, None)
    merged["model_path"] = str(model_path)
    merged["binary_path"] = str(binary_path)
    if extra_meta:
        for k, v in extra_meta.items():
            if v is not None:
                merged[k] = v

    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cfg_path.with_name(f"{cfg_path.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}")
    data = json.dumps(merged, indent=2) + "\n"
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp_path, flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    if os.name != "nt":
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
    os.replace(tmp_path, cfg_path)
    return cfg_path


# ------------------------------------------------------------------ Top-Level Provisioning Workflow


def _verify_cached_binary(
    candidate: Path,
    *,
    trusted_cfg: Mapping[str, Any],
    cache_root: Path,
    cancel_event: Event | None = None,
) -> tuple[bool, str | None, str | None, str | None]:
    """Verify a cached `llama-server` against `MIN_QWEN35_LLAMA_BUILD` and trusted SHA-256 metadata."""
    try:
        if candidate.is_symlink() or not candidate.is_file():
            return False, None, None, None
        cand_resolved = candidate.resolve()
    except OSError:
        return False, None, None, None

    dir_tag: str | None = None
    dir_build: int | None = None
    bin_root = cache_root / "bin"
    in_cache_bin = _is_within_dir(cand_resolved, bin_root)
    if in_cache_bin:
        try:
            rel_parts = cand_resolved.relative_to(bin_root.resolve()).parts
        except ValueError:
            rel_parts = ()
        if rel_parts and rel_parts[0].startswith("llama-cpp-"):
            dir_tag = rel_parts[0][len("llama-cpp-") :]
            dir_build = _extract_build_number(rel_parts[0])
        if dir_build is None or dir_build < MIN_QWEN35_LLAMA_BUILD:
            return False, None, None, None

    cfg_tag = str(trusted_cfg.get("provisioned_tag") or "").strip() or None
    cfg_build = _extract_build_number(cfg_tag)
    if cfg_build is not None and cfg_build < MIN_QWEN35_LLAMA_BUILD:
        return False, None, None, None
    if in_cache_bin and cfg_tag is None:
        cfg_tag = dir_tag

    recorded_raw = str(trusted_cfg.get("binary_path") or "").strip()
    recorded_sha = _parse_sha256_digest(trusted_cfg.get("provisioned_binary_sha256"))
    if not recorded_raw or recorded_sha is None:
        return False, None, None, None
    try:
        recorded_resolved = Path(recorded_raw).expanduser().resolve()
    except OSError:
        return False, None, None, None
    if recorded_resolved != cand_resolved:
        return False, None, None, None

    try:
        actual_sha = _sha256_file(cand_resolved, cancel_event=cancel_event)
    except OSError:
        return False, None, None, None
    if actual_sha.lower() != recorded_sha.lower():
        return False, None, None, None

    archive_sha = _parse_sha256_digest(trusted_cfg.get("provisioned_archive_sha256"))
    return True, cfg_tag, recorded_sha, archive_sha


def _verify_cached_model(
    candidate: Path,
    *,
    expected_size: int | None,
    expected_sha256: str | None,
    cancel_event: Event | None = None,
) -> tuple[bool, str | None, int | None]:
    """Verify a cached `.gguf` file against size, `b'GGUF'` magic, and trusted SHA-256 metadata."""
    parsed_sha = _parse_sha256_digest(expected_sha256)
    if parsed_sha is None:
        return False, None, None
    try:
        if candidate.is_symlink() or not candidate.is_file():
            return False, None, None
        actual_size = candidate.stat().st_size
        if expected_size is not None and actual_size != expected_size:
            return False, None, None
        with candidate.open("rb") as fh:
            if fh.read(4) != b"GGUF":
                return False, None, None
        actual_sha = _sha256_file(candidate, cancel_event=cancel_event)
    except OSError:
        return False, None, None
    if actual_sha.lower() != parsed_sha.lower():
        return False, None, None
    return True, parsed_sha, actual_size


def _find_system_path_llama_binary(binary_name: str) -> Path | None:
    names = (binary_name, "llama-server") if binary_name != "llama-server" else ("llama-server",)
    for name in names:
        found = shutil.which(name)
        if found:
            cand = Path(found)
            if cand.is_file():
                return cand
    return None


def provision_local_ai(
    *,
    existing_model_path: Path | None = None,
    existing_binary_path: Path | None = None,
    cache_dir: str | Path | None = None,
    config_path: Path | None = None,
    hf_repo: str | None = None,
    hf_filename: str | None = None,
    hf_token: str | None = None,
    llama_repo: str = DEFAULT_LLAMA_CPP_REPO,
    llama_tag: str | None = None,
    github_token: str | None = None,
    cancel_event: Event | None = None,
    cleanup_part_on_cancel: bool = False,
    progress_cb: ProgressCallback | None = None,
    host_platform: HostPlatform | None = None,
    github_api_base: str = "https://api.github.com",
    hf_base_url: str = "https://huggingface.co",
    min_free_buffer_bytes: int = _DEFAULT_FREE_BUFFER_BYTES,
    allow_loopback_http: bool = False,
    search_system_path: bool = True,
    allow_unverified: bool = False,
) -> ProvisionResult:
    """Provision `llama-server` and the default SpaceLang 4B GGUF model, then persist `local_ai.json`."""
    cache_root = default_cache_root(cache_dir)
    plat = host_platform or detect_host_platform()
    trusted_cfg = _load_trusted_local_config(config_path)
    require_sha256 = not bool(allow_unverified)

    def _emit(phase: str, *, asset_name: str = "", downloaded: int = 0, total: int | None = None, speed: float = 0.0, detail: str = "") -> None:
        if progress_cb is None:
            return
        pct = round((downloaded * 100.0) / total, 1) if (total is not None and total > 0) else None
        progress_cb(
            phase,
            {
                "phase": phase,
                "asset_name": asset_name,
                "bytes_downloaded": int(downloaded),
                "total_bytes": int(total) if total is not None else None,
                "percent": pct,
                "speed_mbps": round(float(speed), 2),
                "detail": detail,
            },
        )

    # 1. Resolve or acquire llama-server binary.
    binary_path: Path | None = None
    binary_reused = False
    release_tag: str | None = None
    binary_sha256: str | None = None
    archive_sha256: str | None = None

    recorded_bin_raw = str(trusted_cfg.get("binary_path") or "").strip()
    recorded_bin_resolved = Path(recorded_bin_raw).expanduser().resolve() if recorded_bin_raw else None

    if existing_binary_path is not None and not existing_binary_path.is_symlink() and existing_binary_path.is_file():
        is_managed_bin = _is_within_dir(existing_binary_path, cache_root / "bin") or (
            recorded_bin_resolved is not None and existing_binary_path.resolve() == recorded_bin_resolved
        )
        if is_managed_bin:
            ok_bin, tag_bin, sha_bin, arch_sha = _verify_cached_binary(
                existing_binary_path,
                trusted_cfg=trusted_cfg,
                cache_root=cache_root,
                cancel_event=cancel_event,
            )
            if ok_bin:
                binary_path = existing_binary_path
                binary_reused = True
                release_tag = tag_bin
                binary_sha256 = sha_bin
                archive_sha256 = arch_sha
        else:
            binary_path = existing_binary_path
            binary_reused = True

    if binary_path is None:
        cached_bin = find_cached_llama_binary(cache_root, binary_name=plat.binary_name)
        if cached_bin is not None:
            ok_bin, tag_bin, sha_bin, arch_sha = _verify_cached_binary(
                cached_bin,
                trusted_cfg=trusted_cfg,
                cache_root=cache_root,
                cancel_event=cancel_event,
            )
            if ok_bin:
                binary_path = cached_bin
                binary_reused = True
                release_tag = tag_bin
                binary_sha256 = sha_bin
                archive_sha256 = arch_sha

    if binary_path is None and search_system_path:
        path_bin = _find_system_path_llama_binary(plat.binary_name)
        if path_bin is not None:
            binary_path = path_bin
            binary_reused = True

    if binary_path is None:
        if cancel_event is not None and cancel_event.is_set():
            raise ProvisionCancelled()
        _emit(
            "downloading_binary",
            detail=f"Resolving llama-server ({plat.os_family}/{plat.arch}, {plat.accelerator})...",
        )
        bin_asset = resolve_llama_release_asset(
            plat,
            repo=llama_repo,
            tag=llama_tag,
            github_token=github_token,
            api_base_url=github_api_base,
            allow_loopback_http=allow_loopback_http,
            require_sha256=require_sha256,
        )
        release_tag = bin_asset.tag
        safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", bin_asset.tag)
        archive_dest = _resolve_contained_path(
            cache_root / "downloads",
            bin_asset.asset_name,
            label="release asset name",
        )
        extract_dir = cache_root / "bin" / f"llama-cpp-{safe_tag}"

        download_file_resumable(
            bin_asset.url,
            archive_dest,
            expected_size=bin_asset.size,
            expected_sha256=bin_asset.sha256,
            require_sha256=require_sha256,
            token=github_token or (os.environ.get(ENV_GITHUB_TOKEN, "").strip() or None),
            auth_hosts=_GH_AUTH_HOSTS,
            cancel_event=cancel_event,
            cleanup_part_on_cancel=cleanup_part_on_cancel,
            progress_cb=lambda dl, tot, spd: _emit(
                "downloading_binary",
                asset_name=bin_asset.asset_name,
                downloaded=dl,
                total=tot,
                speed=spd,
                detail=f"Downloading {bin_asset.asset_name}...",
            ),
            min_free_buffer_bytes=min_free_buffer_bytes,
            allow_loopback_http=allow_loopback_http,
        )
        _emit(
            "downloading_binary",
            asset_name=bin_asset.asset_name,
            downloaded=bin_asset.size or 0,
            total=bin_asset.size,
            detail=f"Extracting {bin_asset.asset_name}...",
        )
        try:
            binary_path = extract_llama_archive(
                archive_dest,
                extract_dir,
                binary_name=plat.binary_name,
                cancel_event=cancel_event,
            )
            binary_sha256 = _sha256_file(binary_path, cancel_event=cancel_event)
            archive_sha256 = bin_asset.sha256
        finally:
            archive_dest.unlink(missing_ok=True)

    # 2. Resolve or download SpaceLang 4B GGUF model.
    model_path: Path | None = None
    model_reused = False
    model_sha256: str | None = None
    model_size: int | None = None
    eff_repo = (hf_repo or os.environ.get(ENV_HF_REPO, "").strip() or DEFAULT_HF_MODEL_REPO).strip()
    eff_file_name = hf_filename or os.environ.get(ENV_HF_FILE, "").strip() or DEFAULT_HF_MODEL_FILENAME

    recorded_model_raw = str(trusted_cfg.get("model_path") or "").strip()
    recorded_model_resolved = Path(recorded_model_raw).expanduser().resolve() if recorded_model_raw else None

    if (
        existing_model_path is not None
        and not existing_model_path.is_symlink()
        and existing_model_path.is_file()
        and existing_model_path.suffix.lower() == ".gguf"
    ):
        is_managed_model = _is_within_dir(existing_model_path, cache_root / "models") or (
            recorded_model_resolved is not None and existing_model_path.resolve() == recorded_model_resolved
        )
        if is_managed_model:
            rec_model_size = trusted_cfg.get("provisioned_model_size")
            exp_rec_size = int(rec_model_size) if isinstance(rec_model_size, int) and rec_model_size > 0 else None
            ok_mod, sha_mod, sz_mod = _verify_cached_model(
                existing_model_path,
                expected_size=exp_rec_size,
                expected_sha256=trusted_cfg.get("provisioned_model_sha256"),
                cancel_event=cancel_event,
            )
            if ok_mod:
                model_path = existing_model_path
                model_reused = True
                model_sha256 = sha_mod
                model_size = sz_mod
                eff_file_name = str(trusted_cfg.get("provisioned_file") or existing_model_path.name)
                eff_repo = str(trusted_cfg.get("provisioned_repo") or eff_repo)
        else:
            try:
                with existing_model_path.open("rb") as fh:
                    if fh.read(4) == b"GGUF":
                        model_path = existing_model_path
                        model_reused = True
                        eff_file_name = existing_model_path.name
            except OSError:
                pass

    if model_path is None:
        if cancel_event is not None and cancel_event.is_set():
            raise ProvisionCancelled()
        _emit("downloading_model", detail=f"Resolving model metadata from {eff_repo}...")
        model_asset = resolve_hf_model_asset(
            repo=eff_repo,
            filename=hf_filename,
            hf_token=hf_token,
            hf_base_url=hf_base_url,
            allow_loopback_http=allow_loopback_http,
            require_sha256=require_sha256,
        )
        eff_repo = model_asset.repo
        eff_file_name = model_asset.filename
        dest_model = _resolve_contained_path(
            cache_root / "models",
            model_asset.local_name,
            label="model filename",
        )

        # Reuse already-downloaded GGUF only when size, magic, and SHA-256 integrity all verify.
        if dest_model.is_file() and not dest_model.is_symlink():
            expected_cached_sha = model_asset.sha256
            if expected_cached_sha is None and not require_sha256:
                if recorded_model_resolved is not None and dest_model.resolve() == recorded_model_resolved:
                    expected_cached_sha = trusted_cfg.get("provisioned_model_sha256")
            if expected_cached_sha is not None:
                _emit(
                    "downloading_model",
                    asset_name=model_asset.local_name,
                    detail=f"Verifying cached {model_asset.local_name}...",
                )
                ok_mod, sha_mod, sz_mod = _verify_cached_model(
                    dest_model,
                    expected_size=model_asset.size,
                    expected_sha256=expected_cached_sha,
                    cancel_event=cancel_event,
                )
                if ok_mod:
                    model_path = dest_model
                    model_reused = True
                    model_sha256 = sha_mod
                    model_size = sz_mod

        if model_path is None:
            tok = (
                hf_token
                if hf_token is not None
                else (
                    os.environ.get(ENV_HF_TOKEN, "").strip()
                    or os.environ.get(ENV_HF_TOKEN_ALT, "").strip()
                    or None
                )
            )
            model_path = download_file_resumable(
                model_asset.url,
                dest_model,
                expected_size=model_asset.size,
                expected_sha256=model_asset.sha256,
                require_sha256=require_sha256,
                require_gguf_magic=True,
                token=tok,
                auth_hosts=_HF_AUTH_HOSTS,
                cancel_event=cancel_event,
                cleanup_part_on_cancel=cleanup_part_on_cancel,
                progress_cb=lambda dl, tot, spd: _emit(
                    "downloading_model",
                    asset_name=model_asset.local_name,
                    downloaded=dl,
                    total=tot,
                    speed=spd,
                    detail=f"Downloading {model_asset.local_name}...",
                ),
                min_free_buffer_bytes=min_free_buffer_bytes,
                allow_loopback_http=allow_loopback_http,
            )
            model_sha256 = model_asset.sha256 or _sha256_file(model_path, cancel_event=cancel_event)
            model_size = model_path.stat().st_size

    # 3. Persist resolved paths & provenance atomically into trusted local_ai.json.
    clear_keys: list[str] = []
    if binary_sha256 is None:
        clear_keys.extend(["provisioned_tag", "provisioned_binary_sha256", "provisioned_archive_sha256"])
    if model_sha256 is None:
        clear_keys.extend(["provisioned_model_sha256", "provisioned_model_size"])

    saved_cfg = save_trusted_local_config(
        model_path=model_path,
        binary_path=binary_path,
        config_path=config_path,
        clear_keys=clear_keys,
        extra_meta={
            "provisioned_tag": release_tag,
            "provisioned_binary_sha256": binary_sha256,
            "provisioned_archive_sha256": archive_sha256,
            "provisioned_repo": eff_repo,
            "provisioned_file": eff_file_name,
            "provisioned_model_sha256": model_sha256,
            "provisioned_model_size": model_size,
        },
    )
    return ProvisionResult(
        binary_path=binary_path,
        model_path=model_path,
        config_path=saved_cfg,
        release_tag=release_tag,
        model_repo=eff_repo,
        model_file=eff_file_name,
        binary_reused=binary_reused,
        model_reused=model_reused,
    )


__all__ = [
    "DEFAULT_HF_MODEL_FILENAME",
    "DEFAULT_HF_MODEL_REPO",
    "DEFAULT_LLAMA_CPP_REPO",
    "DEFAULT_LLAMA_CPP_TAG",
    "ENV_CACHE_DIR",
    "ENV_GITHUB_TOKEN",
    "ENV_HF_FILE",
    "ENV_HF_REPO",
    "ENV_HF_TOKEN",
    "ENV_LLAMA_TAG",
    "HostPlatform",
    "MIN_QWEN35_LLAMA_BUILD",
    "ProvisionCancelled",
    "ProvisionError",
    "ProvisionResult",
    "ResolvedBinaryAsset",
    "ResolvedModelAsset",
    "default_cache_root",
    "detect_host_platform",
    "download_file_resumable",
    "extract_llama_archive",
    "find_cached_llama_binary",
    "provision_local_ai",
    "resolve_hf_model_asset",
    "resolve_llama_release_asset",
    "save_trusted_local_config",
    "validate_download_url",
]
