"""Model weight source resolution: ModelScope first, HuggingFace fallback.

``source`` comes from run.yaml ``download.source``:

- ``auto``        (default) ModelScope -> HuggingFace -> engine's own downloader
- ``modelscope``  ModelScope only (fails loudly if unreachable)
- ``huggingface`` HuggingFace only

Heavy deps (``modelscope``, ``huggingface_hub``) are imported lazily so the
package installs and imports fine without either. ModelScope repo ids default
to the HuggingFace id (the depth-anything and facebook orgs use the same
names on both hubs — verified 2026-09).
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable

SOURCE_AUTO = "auto"
SOURCE_MODELSCOPE = "modelscope"
SOURCE_HF = "huggingface"
VALID_SOURCES = (SOURCE_AUTO, SOURCE_MODELSCOPE, SOURCE_HF)


class HubError(RuntimeError):
    """Raised when a hard-requested source fails (source != auto)."""


def sanitize_ssl_env() -> None:
    """Defuse a stale ``SSL_CERT_FILE``.

    Some conda activation scripts point ``SSL_CERT_FILE`` at a CA bundle path
    that does not exist; httpx then raises FileNotFoundError on any request
    (observed on Windows: ``<env>/ssl/cacert.pem``). If the variable is set
    but missing, repoint it to certifi's bundle (or drop it entirely).
    """
    value = os.environ.get("SSL_CERT_FILE")
    if value and not os.path.isfile(value):
        try:
            import certifi

            os.environ["SSL_CERT_FILE"] = certifi.where()
        except ImportError:
            os.environ.pop("SSL_CERT_FILE", None)


sanitize_ssl_env()


# -- availability -----------------------------------------------------------
def has_modelscope() -> bool:
    try:
        import modelscope  # noqa: F401
        return True
    except ImportError:
        return False


def has_huggingface_hub() -> bool:
    try:
        import huggingface_hub  # noqa: F401
        return True
    except ImportError:
        return False


def _latest_cached_snapshot(repo_dir, required: list[str]) -> str | None:
    """Return the newest snapshot directory containing all ``required`` files."""
    from pathlib import Path

    repo_dir = Path(repo_dir)
    snaps_root = repo_dir / "snapshots"
    candidates = []
    if snaps_root.is_dir():
        candidates = [p for p in snaps_root.iterdir() if p.is_dir()]
    elif repo_dir.is_dir():
        candidates = [repo_dir]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for snap in candidates:
        if all(_file_looks_complete(snap / name) for name in required):
            return str(snap)
    return None


def _file_looks_complete(path) -> bool:
    """Reject missing/zero-byte files and truncated safetensors headers.

    Small placeholder files (used in unit tests) are accepted; a real
    safetensors file whose 8-byte little-endian JSON header length exceeds the
    file size indicates an interrupted download.
    """
    try:
        if not path.is_file():
            return False
        size = path.stat().st_size
        if size <= 0:
            return False
        if str(path).endswith(".safetensors") and size >= 8:
            with open(path, "rb") as f:
                head = f.read(8)
            if len(head) < 8:
                return False
            header_len = int.from_bytes(head, "little")
            if header_len <= 0 or header_len > size - 8:
                return False
        return True
    except OSError:
        return False


def _find_cached_files(kind: str, repo_id: str, filenames: list[str]) -> str | None:
    """Offline lookup in the ModelScope / HuggingFace local caches."""
    from pathlib import Path

    if not repo_id or not filenames:
        return None
    if kind == SOURCE_MODELSCOPE:
        folder = repo_id.replace("/", "--")
        owner, _sep, name = repo_id.partition("/")
        bases = []
        env = os.environ.get("MODELSCOPE_CACHE")
        if env:
            base = Path(env)
            bases.extend([base, base / "models"])
        home = Path.home() / ".cache" / "modelscope"
        bases.extend([home, home / "models"])
        seen = set()
        for base in bases:
            if base in seen:
                continue
            seen.add(base)
            candidates = [base / folder, base / "models" / folder]
            if owner and name:
                # Older SDK layouts (pre-"models/" restructuring / flat caches)
                candidates.extend([
                    base / "hub" / owner / name,
                    base / owner / name,
                ])
            for candidate in candidates:
                hit = _latest_cached_snapshot(candidate, filenames)
                if hit:
                    return hit
        return None
    # HuggingFace hub cache layout
    folder = "models--" + repo_id.replace("/", "--")
    bases = []
    env_cache = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if env_cache:
        bases.append(Path(env_cache))
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        bases.append(Path(hf_home) / "hub")
    bases.append(Path.home() / ".cache" / "huggingface" / "hub")
    for base in bases:
        hit = _latest_cached_snapshot(base / folder, filenames)
        if hit:
            return hit
    return None


# -- thin download wrappers (isolated for monkeypatching) --------------------
def _ms_snapshot(repo_id: str, revision: str | None = None) -> str:
    from modelscope import snapshot_download

    kwargs = {"revision": revision} if revision else {}
    try:
        return snapshot_download(repo_id, **kwargs)
    except TypeError:  # older signature
        return snapshot_download(model_id=repo_id, **kwargs)


def _ms_file(repo_id: str, filename: str, revision: str | None = None) -> str:
    from modelscope.hub.file_download import model_file_download

    kwargs = {"revision": revision} if revision else {}
    try:
        return model_file_download(repo_id, filename, **kwargs)
    except TypeError:
        return model_file_download(
            model_id=repo_id, file_path=filename, **kwargs
        )


def _hf_snapshot(repo_id: str, revision: str | None = None) -> str:
    from huggingface_hub import snapshot_download

    kwargs = {"revision": revision} if revision else {}
    return snapshot_download(repo_id, **kwargs)


def _hf_file(repo_id: str, filename: str, revision: str | None = None) -> str:
    from huggingface_hub import hf_hub_download

    kwargs = {"revision": revision} if revision else {}
    return hf_hub_download(repo_id=repo_id, filename=filename, **kwargs)


ProgressFn = Callable[[str], None] | None


def _download_files(
    fn: Callable[..., str],
    repo_id: str,
    filenames: list[str],
    revision: str | None = None,
    progress: ProgressFn = None,
    retries: int = 3,
) -> list[str]:
    """Fetch multiple files concurrently with per-file retries.

    The single large weights file dominates wall time, but tokenizer/config
    downloads previously ran serially with one API round-trip after another.
    All wrappers keep their 2-arg call shape when no revision is requested so
    existing monkeypatched test doubles remain compatible.
    """
    def fetch_one(name: str) -> str:
        last: Exception | None = None
        for attempt in range(max(1, retries)):
            if progress is not None:
                try:
                    progress(name)
                except Exception:  # noqa: BLE001 - UI callback must not fail downloads
                    pass
            try:
                if revision:
                    return fn(repo_id, name, revision)
                return fn(repo_id, name)
            except Exception as exc:  # noqa: BLE001 - retry transient network errors
                last = exc
                if attempt + 1 < retries:
                    time.sleep(min(2.0, 0.2 * (2 ** attempt)))
        assert last is not None
        raise last

    if len(filenames) <= 1:
        return [fetch_one(filenames[0])] if filenames else []
    with ThreadPoolExecutor(max_workers=min(4, len(filenames))) as pool:
        return list(pool.map(fetch_one, filenames))


def _order(source: str) -> list[str]:
    if source == SOURCE_MODELSCOPE:
        return [SOURCE_MODELSCOPE]
    if source == SOURCE_HF:
        return [SOURCE_HF]
    if source != SOURCE_AUTO:
        raise HubError(
            f"Unknown download source '{source}'. Valid: {', '.join(VALID_SOURCES)}"
        )
    return [SOURCE_MODELSCOPE, SOURCE_HF]


# -- public API --------------------------------------------------------------
def check_cached_files(
    snapshot_dir: str | Path, filenames: list[str], *, compute_hash: bool = False
) -> dict:
    """Check cached files for completeness; optionally compute SHA-256."""
    import hashlib
    from pathlib import Path

    root = Path(snapshot_dir)
    issues: list[str] = []
    hashes: dict[str, str] = {}
    for name in filenames:
        target = root / name
        if not _file_looks_complete(target):
            issues.append(f"{name}: missing or truncated")
            continue
        if compute_hash:
            h = hashlib.sha256()
            try:
                with open(target, "rb") as f:
                    while True:
                        chunk = f.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        h.update(chunk)
                hashes[name] = h.hexdigest()
            except OSError as exc:
                issues.append(f"{name}: unreadable ({exc})")
    return {"issues": issues, "hashes": hashes}


def cached_model_dir(
    hf_id: str,
    ms_id: str = "",
    filenames: list[str] | None = None,
    source: str = SOURCE_AUTO,
) -> str | None:
    """Return a local cached snapshot containing ``filenames`` (no network)."""
    filenames = filenames or ["config.json"]
    ms_id = ms_id or hf_id
    for src in _order(source):
        cached = _find_cached_files(
            src, ms_id if src == SOURCE_MODELSCOPE else hf_id, filenames
        )
        if cached:
            return cached
    return None


def resolve_model_dir(
    hf_id: str,
    ms_id: str = "",
    source: str = SOURCE_AUTO,
    revision: str = "",
) -> str:
    """Local directory usable by ``transformers.from_pretrained``.

    Tries sources in order; as the last resort returns ``hf_id`` itself so
    transformers performs its own (cached) HuggingFace download. With
    ``source="modelscope"`` failures raise instead of falling back.
    """
    ms_id = ms_id or hf_id
    order = _order(source)
    # Check every local cache before touching the network: an HF-cached model
    # should be usable offline even when the ModelScope mirror is reachable.
    for src in order:
        cached = _find_cached_files(
            src, ms_id if src == SOURCE_MODELSCOPE else hf_id, ["config.json"]
        )
        if cached:
            return cached
    errors: list[str] = []
    for src in order:
        try:
            if src == SOURCE_MODELSCOPE:
                if not has_modelscope():
                    raise HubError("package 'modelscope' not installed (pip install modelscope)")
                if revision:
                    return _ms_snapshot(ms_id, revision)
                return _ms_snapshot(ms_id)
            # HuggingFace
            if has_huggingface_hub():
                if revision:
                    return _hf_snapshot(hf_id, revision)
                return _hf_snapshot(hf_id)
            return hf_id  # no huggingface_hub: transformers will try itself
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{src}: {exc}")
    if source == SOURCE_AUTO:
        return hf_id
    raise HubError(f"Model dir resolution failed -> {'; '.join(errors)}")


def resolve_model_dir_files(
    hf_id: str,
    ms_id: str = "",
    filenames: list[str] | None = None,
    source: str = SOURCE_AUTO,
    revision: str = "",
    progress: ProgressFn = None,
) -> str | None:
    """Ensure a specific set of files exists locally and return the snapshot
    directory that contains them.

    Unlike ``resolve_model_dir`` (full snapshot download), this pulls only the
    named files — useful when the mirror hosts extra large files a loader
    does not need. Files are fetched concurrently with per-file retries.
    Returns None when unreachable under ``source="auto"``; raises for
    hard-requested sources.
    """
    filenames = filenames or []
    if not filenames:
        raise HubError("resolve_model_dir_files needs at least one filename")
    ms_id = ms_id or hf_id
    order = _order(source)
    # Fast path: check every source's local cache before any network access
    # (avoids per-file ModelScope API/SSL checks that cost ~10s per load, and
    # allows an HF-cached snapshot to work offline when MS is reachable).
    for src in order:
        cached = _find_cached_files(
            src, ms_id if src == SOURCE_MODELSCOPE else hf_id, filenames
        )
        if cached:
            return cached
    errors: list[str] = []
    rev = revision or None
    for src in order:
        try:
            if src == SOURCE_MODELSCOPE:
                if not has_modelscope():
                    raise HubError("package 'modelscope' not installed (pip install modelscope)")
                paths = _download_files(
                    _ms_file, ms_id, filenames, rev, progress
                )
                _check_downloaded(paths)
                return _common_parent(paths)
            if has_huggingface_hub():
                paths = _download_files(
                    _hf_file, hf_id, filenames, rev, progress
                )
                _check_downloaded(paths)
                return _common_parent(paths)
            return None
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{src}: {exc}")
    if source == SOURCE_AUTO:
        return None
    raise HubError(f"File resolution failed -> {'; '.join(errors)}")


def _check_downloaded(paths: list[str]) -> None:
    """Validate files that exist on disk (skip non-existent test doubles)."""
    for path in paths:
        if not path:
            continue
        from pathlib import Path

        p = Path(path)
        if p.exists() and not _file_looks_complete(p):
            raise HubError(f"downloaded file looks incomplete/truncated: {p}")


def _common_parent(paths: list[str]) -> str | None:
    """Directory containing downloaded files (they normally share a snapshot)."""
    usable = [p for p in paths if p]
    if not usable:
        return None
    parents = {os.path.dirname(p) for p in usable}
    if len(parents) == 1:
        return os.path.dirname(usable[0]) or None
    # Fall back to the directory of the last file (previous behavior).
    return os.path.dirname(usable[-1]) or None
