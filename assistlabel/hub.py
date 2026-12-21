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

import json
import os
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable
from pathlib import Path
from typing import Any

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


def _latest_cached_snapshot(
    repo_dir, required: list[str], revision: str | None = None
) -> str | None:
    """Return a snapshot directory containing all ``required`` files.

    An explicitly requested ``revision`` is matched by snapshot name first
    (so switching revisions reuses the right cached snapshot even when another
    snapshot is newer); otherwise the newest complete snapshot wins.
    """
    repo_dir = Path(repo_dir)
    snaps_root = repo_dir / "snapshots"
    candidates = []
    if snaps_root.is_dir():
        candidates = [p for p in snaps_root.iterdir() if p.is_dir()]
    elif repo_dir.is_dir():
        candidates = [repo_dir]
    if not candidates:
        return None
    if revision:
        safe_rev = str(revision).replace("/", "--")
        preferred = [p for p in candidates if p.name in (revision, safe_rev)]
        preferred.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for snap in preferred:
            if all(_file_looks_complete(snap / name) for name in required):
                return str(snap)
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


def _find_cached_files(
    kind: str, repo_id: str, filenames: list[str], revision: str | None = None
) -> str | None:
    """Offline lookup in the ModelScope / HuggingFace local caches."""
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
                hit = _latest_cached_snapshot(candidate, filenames, revision)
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
        hit = _latest_cached_snapshot(base / folder, filenames, revision)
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


# -- direct chunked HTTP downloader ----------------------------------------
# Optional fast path used by the default file downloaders. It resolves the
# public ModelScope/HF URL, then downloads large files with multiple HTTP
# Range connections into a snapshot directory compatible with our cache
# scanner. Any failure falls back to the official SDK downloader, so auth,
# private repos and unusual mirrors keep working unchanged.
ByteProgressFn = Callable[[str, int, int], None] | None
_DOWNLOAD_CHUNK = 16 * 1024 * 1024
_RANGE_MIN_BYTES = 8 * 1024 * 1024


def _download_connections() -> int:
    raw = os.environ.get("ASSISTLABEL_DOWNLOAD_CONNECTIONS", "4").strip()
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = 4
    return max(0, min(16, value))


def _download_headers(source: str) -> dict[str, str]:
    headers = {"User-Agent": "assistlabel"}
    if source == SOURCE_HF:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
    return headers


def _source_file_url(
    source: str, repo_id: str, filename: str, revision: str | None = None
) -> str:
    if source == SOURCE_MODELSCOPE:
        endpoint = (
            os.environ.get("MODELSCOPE_ENDPOINT") or "https://www.modelscope.cn"
        ).rstrip("/")
        rev = revision or "master"
        return (
            f"{endpoint}/api/v1/models/{repo_id}/repo"
            f"?Revision={urllib.parse.quote_plus(rev)}"
            f"&FilePath={urllib.parse.quote_plus(filename)}"
        )
    endpoint = (
        os.environ.get("HF_ENDPOINT") or "https://huggingface.co"
    ).rstrip("/")
    rev = urllib.parse.quote(revision or "main", safe="")
    path = urllib.parse.quote(filename, safe="/")
    return f"{endpoint}/{repo_id}/resolve/{rev}/{path}"


def _direct_snapshot_target(
    source: str, repo_id: str, revision: str | None = None
) -> tuple[Path, Path]:
    if source == SOURCE_MODELSCOPE:
        folder = repo_id.replace("/", "--")
        env = os.environ.get("MODELSCOPE_CACHE")
        base = Path(env) if env else Path.home() / ".cache" / "modelscope"
        repo_dir = base / "models" / folder
        snap_name = str(revision or "master").replace("/", "--")
    else:
        folder = "models--" + repo_id.replace("/", "--")
        cache = os.environ.get("HF_HUB_CACHE") or os.environ.get(
            "HUGGINGFACE_HUB_CACHE"
        )
        if cache:
            base = Path(cache)
        elif os.environ.get("HF_HOME"):
            base = Path(os.environ["HF_HOME"]) / "hub"
        else:
            base = Path.home() / ".cache" / "huggingface" / "hub"
        repo_dir = base / folder
        snap_name = str(revision or "main").replace("/", "--")
    return repo_dir, repo_dir / "snapshots" / snap_name


def _find_reusable_cached_file(repo_dir: Path, filename: str) -> Path | None:
    """Find a complete copy of ``filename`` in any snapshot of this repo."""
    snaps_root = repo_dir / "snapshots"
    if not snaps_root.is_dir():
        return None
    candidates = sorted(
        snaps_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True
    )
    for snap in candidates:
        if not snap.is_dir():
            continue
        cand = snap / filename
        if _file_looks_complete(cand):
            return cand
    return None


def _link_or_copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".reuse.tmp")
    try:
        if tmp.exists():
            tmp.unlink()
        try:
            os.link(src, tmp)
        except OSError:
            shutil.copyfile(src, tmp)
        os.replace(tmp, dest)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def _open_url(url: str, headers: dict[str, str], range_header: str | None, timeout: float):
    req_headers = dict(headers)
    if range_header:
        req_headers["Range"] = range_header
    req = urllib.request.Request(url, headers=req_headers, method="GET")
    return urllib.request.urlopen(req, timeout=timeout)


def _parse_content_range(value: str | None) -> int | None:
    if not value or "/" not in value:
        return None
    tail = value.rsplit("/", 1)[1].strip()
    try:
        total = int(tail)
    except ValueError:
        return None
    return total if total >= 0 else None


def _sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sha256_from_headers(headers: Any) -> str | None:
    """Extract a SHA-256 digest from common response headers (HF/LFS/S3)."""
    if headers is None:
        return None
    candidates = []
    for key in ("X-Checksum-Sha256", "X-Linked-Etag", "X-Amz-Meta-Sha256"):
        value = headers.get(key)
        if value:
            candidates.append(value)
    etag = headers.get("ETag")
    if etag:
        candidates.append(etag)
    for value in candidates:
        cleaned = str(value).strip()
        if cleaned.startswith("W/"):
            cleaned = cleaned[2:].strip()
        cleaned = cleaned.strip('"').strip().lower()
        if len(cleaned) == 64 and all(c in "0123456789abcdef" for c in cleaned):
            return cleaned
    return None


def download_file_parallel(
    url: str,
    dest: str | Path,
    *,
    connections: int = 4,
    headers: dict[str, str] | None = None,
    progress: Callable[[int, int], None] | None = None,
    retries: int = 3,
    timeout: float = 30.0,
    chunk_size: int = _DOWNLOAD_CHUNK,
    min_range_bytes: int = _RANGE_MIN_BYTES,
    expected_sha256: str | None = None,
    resume: bool = True,
) -> str:
    """Download ``url`` to ``dest`` atomically, using HTTP Range chunks.

    Large files are split across up to ``connections`` concurrent Range
    requests (each resuming from its current offset on retry); servers that
    ignore Range or fail the probe transparently use one streaming request.
    A partial ``.part`` file from an interrupted single-stream download is
    resumed via ``Range: bytes=<offset>-`` (kept across calls when
    ``resume=True``). ``progress(done, total)`` is called with cumulative
    bytes; optional ``expected_sha256`` verifies content before the atomic
    rename. ETag/size changes between range requests abort the download.
    """
    destination = Path(dest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(destination.name + ".part")
    meta_path = destination.with_name(destination.name + ".part.meta")
    headers = dict(headers or {})
    connections = max(1, int(connections))
    lock = threading.Lock()
    state = {"done": 0, "total": 0}
    preserve_partial = False
    effective_sha = expected_sha256.strip().lower() if expected_sha256 else None

    def report(inc: int = 0, total: int | None = None, reset: bool = False) -> None:
        with lock:
            if reset:
                state["done"] = 0
            if total is not None:
                state["total"] = total
            state["done"] += max(0, int(inc))
            done = state["done"]
            total_val = state["total"]
            if progress is not None:
                try:
                    progress(done, total_val)
                except Exception:  # noqa: BLE001 - UI callback must not fail download
                    pass

    def validate_and_commit(expected_size: int = 0) -> str:
        if expected_size and tmp.exists() and tmp.stat().st_size != expected_size:
            actual = tmp.stat().st_size
            try:
                tmp.unlink()
            except OSError:
                pass
            raise HubError(
                f"downloaded size mismatch for {destination.name}: "
                f"{actual} != {expected_size}"
            )
        if effective_sha and tmp.exists():
            actual_hash = _sha256_file(tmp)
            if actual_hash.lower() != effective_sha:
                try:
                    tmp.unlink()
                except OSError:
                    pass
                raise HubError(
                    f"downloaded sha256 mismatch for {destination.name}: "
                    f"{actual_hash} != {effective_sha}"
                )
        os.replace(tmp, destination)
        if not _file_looks_complete(destination):
            try:
                destination.unlink()
            except OSError:
                pass
            raise HubError(f"downloaded file looks incomplete/truncated: {destination}")
        return str(destination)

    # Probe Range support with a 1-byte request when concurrency is possible.
    total = 0
    range_ok = False
    probe_etag: str | None = None
    if connections > 1:
        try:
            with _open_url(url, headers, "bytes=0-0", timeout) as resp:
                status = getattr(resp, "status", None) or resp.getcode()
                content_range = resp.headers.get("Content-Range")
                parsed = _parse_content_range(content_range)
                if parsed is not None:
                    total = parsed
                    range_ok = True
                    probe_etag = resp.headers.get("ETag")
                    if effective_sha is None:
                        effective_sha = _sha256_from_headers(resp.headers)
                    try:
                        resp.read(1)
                    except Exception:  # noqa: BLE001
                        pass
                elif status == 206:
                    length = resp.headers.get("Content-Length")
                    try:
                        parsed_len = int(length or 0)
                    except ValueError:
                        parsed_len = 0
                    if parsed_len > 0:
                        total = parsed_len
                        range_ok = True
                        probe_etag = resp.headers.get("ETag")
                        if effective_sha is None:
                            effective_sha = _sha256_from_headers(resp.headers)
                        try:
                            resp.read(1)
                        except Exception:  # noqa: BLE001
                            pass
        except Exception:  # noqa: BLE001 - probe failure -> single stream
            range_ok = False

    try:
        if range_ok and total >= max(1, int(min_range_bytes)):
            range_chunk = max(1, int(chunk_size))
            num_chunks = max(1, (total + range_chunk - 1) // range_chunk)
            completed: set[int] = set()
            if resume and tmp.exists() and meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if (
                        isinstance(meta, dict)
                        and int(meta.get("total", -1)) == total
                        and int(meta.get("chunk_size", -1)) == range_chunk
                        and tmp.stat().st_size == total
                        and (
                            not probe_etag
                            or not meta.get("etag")
                            or meta.get("etag") == probe_etag
                        )
                    ):
                        completed = {
                            int(i) for i in meta.get("completed", [])
                            if 0 <= int(i) < num_chunks
                        }
                    else:
                        completed = set()
                except (OSError, ValueError, TypeError):
                    completed = set()
            if not completed and (tmp.exists() or meta_path.exists()):
                for leftover in (tmp, meta_path):
                    try:
                        leftover.unlink()
                    except OSError:
                        pass
            if not tmp.exists():
                with open(tmp, "wb") as f:
                    f.truncate(total)
            elif tmp.stat().st_size != total:
                tmp.unlink()
                with open(tmp, "wb") as f:
                    f.truncate(total)
                completed.clear()
            meta_lock = threading.Lock()

            def write_meta() -> None:
                payload = {
                    "version": 1, "total": total,
                    "chunk_size": range_chunk,
                    "completed": sorted(completed),
                    "etag": probe_etag,
                }
                meta_tmp = meta_path.with_name(meta_path.name + ".tmp")
                with open(meta_tmp, "w", encoding="utf-8") as mf:
                    json.dump(payload, mf, separators=(",", ":"))
                os.replace(meta_tmp, meta_path)

            def chunk_bounds(index: int) -> tuple[int, int]:
                start_pos = index * range_chunk
                return start_pos, min(total, start_pos + range_chunk)

            if completed:
                done_bytes = sum(
                    chunk_bounds(i)[1] - chunk_bounds(i)[0] for i in completed
                )
                report(done_bytes, total=total, reset=True)
            else:
                report(0, total=total)
                with meta_lock:
                    write_meta()
            missing = [i for i in range(num_chunks) if i not in completed]
            last_error: list[BaseException] = []

            def fetch_chunk(index: int) -> None:
                start, end = chunk_bounds(index)
                pos = start
                if pos >= end:
                    return
                last: BaseException | None = None
                for attempt in range(max(1, int(retries))):
                    try:
                        with _open_url(
                            url, headers, f"bytes={pos}-{end - 1}", timeout
                        ) as resp:
                            status = getattr(resp, "status", None) or resp.getcode()
                            cr = resp.headers.get("Content-Range")
                            if status == 200 and not cr:
                                raise IOError(
                                    "server ignored Range on chunk request"
                                )
                            cr_total = _parse_content_range(cr)
                            if cr_total is not None and cr_total != total:
                                raise IOError(
                                    f"remote size changed during download "
                                    f"({total} -> {cr_total})"
                                )
                            if probe_etag:
                                etag = resp.headers.get("ETag")
                                if etag and etag != probe_etag:
                                    raise IOError(
                                        "remote ETag changed during download"
                                    )
                            with open(tmp, "r+b") as f:
                                f.seek(pos)
                                while pos < end:
                                    data = resp.read(
                                        min(int(chunk_size), end - pos)
                                    )
                                    if not data:
                                        break
                                    f.write(data)
                                    n = len(data)
                                    pos += n
                                    report(n)
                                if pos < end:
                                    raise IOError(
                                        f"short read at {pos} (expected {end})"
                                    )
                        with meta_lock:
                            completed.add(index)
                            write_meta()
                        return
                    except Exception as exc:  # noqa: BLE001
                        last = exc
                        if attempt + 1 < max(1, int(retries)):
                            time.sleep(min(2.0, 0.2 * (2 ** attempt)))
                assert last is not None
                last_error.append(last)
                raise last

            try:
                with ThreadPoolExecutor(
                    max_workers=max(1, min(connections, len(missing) or 1))
                ) as pool:
                    list(pool.map(fetch_chunk, missing))
            except HubError:
                raise
            except Exception as exc:
                if resume and completed:
                    preserve_partial = True
                if last_error:
                    raise last_error[0] from exc
                raise
            try:
                return validate_and_commit(total)
            finally:
                try:
                    if meta_path.exists():
                        meta_path.unlink()
                except OSError:
                    pass

        # Single streaming request with resume + retries.
        if meta_path.exists():
            # Stale range-chunk metadata from a previous multi-connection
            # attempt: its preallocated .part is not a valid stream prefix.
            for leftover in (tmp, meta_path):
                if leftover.exists():
                    try:
                        leftover.unlink()
                    except OSError:
                        pass
        if tmp.exists() and (not resume or tmp.stat().st_size == 0):
            tmp.unlink()
        partial = tmp.stat().st_size if tmp.exists() else 0
        if partial:
            report(reset=True)
            report(partial)
        pos = partial
        last: BaseException | None = None
        for attempt in range(max(1, int(retries))):
            try:
                range_header = f"bytes={pos}-" if pos > 0 else None
                with _open_url(url, headers, range_header, timeout) as resp:
                    status = getattr(resp, "status", None) or resp.getcode()
                    cr = resp.headers.get("Content-Range")
                    cr_total = _parse_content_range(cr)
                    length = resp.headers.get("Content-Length")
                    try:
                        declared = int(length or 0)
                    except ValueError:
                        declared = 0
                    if probe_etag:
                        etag = resp.headers.get("ETag")
                        if etag and etag != probe_etag:
                            raise IOError("remote ETag changed during download")
                    if effective_sha is None:
                        header_sha = _sha256_from_headers(resp.headers)
                        if header_sha:
                            effective_sha = header_sha
                    if pos > 0 and status == 206:
                        mode = "ab"
                        total_expected = cr_total or (pos + declared)
                        report(reset=True, total=total_expected)
                        report(pos)
                    else:
                        # Fresh response (200) or server ignored Range: restart.
                        pos = 0
                        mode = "wb"
                        total_expected = (
                            declared if declared > 0
                            else (cr_total or 0)
                        )
                        report(reset=True, total=total_expected)
                    with open(tmp, mode) as f:
                        while True:
                            data = resp.read(int(chunk_size))
                            if not data:
                                break
                            f.write(data)
                            n = len(data)
                            pos += n
                            report(n)
                    actual_size = tmp.stat().st_size
                    if total_expected > 0:
                        if actual_size < total_expected:
                            raise IOError(
                                f"short read: got {actual_size} of "
                                f"{total_expected} bytes"
                            )
                        if actual_size > total_expected:
                            raise IOError(
                                f"downloaded more bytes than expected "
                                f"({actual_size} > {total_expected})"
                            )
                return validate_and_commit(total_expected)
            except HubError:
                raise
            except urllib.error.HTTPError as exc:
                last = exc
                if exc.code == 416 and pos > 0:
                    # Range start beyond remote size: local partial is stale.
                    pos = 0
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                if attempt + 1 < max(1, int(retries)):
                    time.sleep(min(2.0, 0.2 * (2 ** attempt)))
                continue
            except Exception as exc:  # noqa: BLE001
                last = exc
                try:
                    preserve_partial = (
                        resume and tmp.exists() and tmp.stat().st_size > 0
                    )
                except OSError:
                    preserve_partial = False
                if attempt + 1 < max(1, int(retries)):
                    time.sleep(min(2.0, 0.2 * (2 ** attempt)))
                continue
        assert last is not None
        raise last
    finally:
        # Successful commits moved tmp onto destination. Keep partial file +
        # range resume metadata on interrupted downloads; remove leftovers.
        if not preserve_partial:
            for leftover in (tmp, meta_path):
                if leftover.exists():
                    try:
                        leftover.unlink()
                    except OSError:
                        pass
        elif not tmp.exists() and meta_path.exists():
            try:
                meta_path.unlink()
            except OSError:
                pass


def _direct_download_file(
    source: str,
    repo_id: str,
    filename: str,
    revision: str | None = None,
    byte_progress: ByteProgressFn = None,
    connections: int | None = None,
) -> str | None:
    conn = _download_connections() if connections is None else max(0, int(connections))
    if conn <= 0:
        return None
    repo_dir, target_dir = _direct_snapshot_target(source, repo_id, revision)
    dest = target_dir / filename
    if _file_looks_complete(dest):
        if byte_progress is not None:
            size = dest.stat().st_size
            try:
                byte_progress(filename, size, size)
            except Exception:  # noqa: BLE001
                pass
        return str(dest)
    reusable = _find_reusable_cached_file(repo_dir, filename)
    if reusable is not None:
        _link_or_copy(reusable, dest)
        if _file_looks_complete(dest):
            if byte_progress is not None:
                size = dest.stat().st_size
                try:
                    byte_progress(filename, size, size)
                except Exception:  # noqa: BLE001
                    pass
            return str(dest)
    url = _source_file_url(source, repo_id, filename, revision)
    headers = _download_headers(source)

    def _on_bytes(done: int, total: int) -> None:
        if byte_progress is not None:
            byte_progress(filename, done, total)

    download_file_parallel(
        url, dest, connections=conn, headers=headers, progress=_on_bytes
    )
    return str(dest)


def _ms_file_download(
    repo_id: str,
    filename: str,
    revision: str | None = None,
    *,
    byte_progress: ByteProgressFn = None,
) -> str:
    try:
        direct = _direct_download_file(
            SOURCE_MODELSCOPE, repo_id, filename, revision, byte_progress
        )
        if direct:
            return direct
    except Exception:  # noqa: BLE001 - fall back to official SDK
        pass
    from modelscope.hub.file_download import model_file_download

    kwargs = {"revision": revision} if revision else {}
    try:
        return model_file_download(repo_id, filename, **kwargs)
    except TypeError:
        return model_file_download(
            model_id=repo_id, file_path=filename, **kwargs
        )


def _hf_file_download(
    repo_id: str,
    filename: str,
    revision: str | None = None,
    *,
    byte_progress: ByteProgressFn = None,
) -> str:
    try:
        direct = _direct_download_file(
            SOURCE_HF, repo_id, filename, revision, byte_progress
        )
        if direct:
            return direct
    except Exception:  # noqa: BLE001 - fall back to official SDK
        pass
    from huggingface_hub import hf_hub_download

    kwargs = {"revision": revision} if revision else {}
    return hf_hub_download(repo_id=repo_id, filename=filename, **kwargs)


def _ms_file(repo_id: str, filename: str, revision: str | None = None) -> str:
    return _ms_file_download(repo_id, filename, revision)


def _hf_snapshot(repo_id: str, revision: str | None = None) -> str:
    from huggingface_hub import snapshot_download

    kwargs = {"revision": revision} if revision else {}
    return snapshot_download(repo_id, **kwargs)


def _hf_file(repo_id: str, filename: str, revision: str | None = None) -> str:
    return _hf_file_download(repo_id, filename, revision)


_DEFAULT_MS_FILE = _ms_file
_DEFAULT_HF_FILE = _hf_file

ProgressFn = Callable[[str], None] | None


def _download_files(
    fn: Callable[..., str],
    repo_id: str,
    filenames: list[str],
    revision: str | None = None,
    progress: ProgressFn = None,
    retries: int = 3,
    byte_progress: ByteProgressFn = None,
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
                if byte_progress is not None and fn is _DEFAULT_MS_FILE:
                    return _ms_file_download(
                        repo_id, name, revision, byte_progress=byte_progress
                    )
                if byte_progress is not None and fn is _DEFAULT_HF_FILE:
                    return _hf_file_download(
                        repo_id, name, revision, byte_progress=byte_progress
                    )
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


def _cached_repo_dirs(kind: str, repo_id: str) -> list[Path]:
    """Candidate local repo cache directories for one source."""
    if not repo_id:
        return []
    dirs: list[Path] = []
    if kind == SOURCE_MODELSCOPE:
        folder = repo_id.replace("/", "--")
        owner, _sep, name = repo_id.partition("/")
        bases: list[Path] = []
        env = os.environ.get("MODELSCOPE_CACHE")
        if env:
            base = Path(env)
            bases.extend([base, base / "models"])
        home = Path.home() / ".cache" / "modelscope"
        bases.extend([home, home / "models"])
        seen: set[Path] = set()
        for base in bases:
            if base in seen:
                continue
            seen.add(base)
            candidates = [base / folder, base / "models" / folder]
            if owner and name:
                candidates.extend([
                    base / "hub" / owner / name,
                    base / owner / name,
                ])
            for c in candidates:
                if c.is_dir() and c not in dirs:
                    dirs.append(c)
        return dirs
    folder = "models--" + repo_id.replace("/", "--")
    bases = []
    env_cache = os.environ.get("HF_HUB_CACHE") or os.environ.get(
        "HUGGINGFACE_HUB_CACHE"
    )
    if env_cache:
        bases.append(Path(env_cache))
    if os.environ.get("HF_HOME"):
        bases.append(Path(os.environ["HF_HOME"]) / "hub")
    bases.append(Path.home() / ".cache" / "huggingface" / "hub")
    for base in bases:
        c = base / folder
        if c.is_dir() and c not in dirs:
            dirs.append(c)
    return dirs


def prune_cached_snapshots(
    kind: str, repo_id: str, keep: int = 2, *, dry_run: bool = True
) -> list[str]:
    """Remove old snapshot directories for one repo, keeping newest ``keep``.

    Only directories under ``<repo>/snapshots`` are removed (active/current
    snapshot stays). ``dry_run`` is the default; pass ``dry_run=False`` (CLI
    ``--delete``) to actually delete. Returns paths selected for removal.
    """
    keep = max(1, int(keep))
    removed: list[str] = []
    for repo_dir in _cached_repo_dirs(kind, repo_id):
        snaps_root = repo_dir / "snapshots"
        if not snaps_root.is_dir():
            continue
        snaps = [p for p in snaps_root.iterdir() if p.is_dir()]
        snaps.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for old in snaps[keep:]:
            removed.append(str(old))
            if not dry_run:
                shutil.rmtree(old, ignore_errors=True)
    return removed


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
            src, ms_id if src == SOURCE_MODELSCOPE else hf_id,
            ["config.json"], revision or None,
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
    byte_progress: ByteProgressFn = None,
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
    rev_key = revision or None
    for src in order:
        cached = _find_cached_files(
            src, ms_id if src == SOURCE_MODELSCOPE else hf_id, filenames,
            rev_key,
        )
        if cached:
            if byte_progress is not None:
                for name in filenames:
                    try:
                        target = Path(cached) / name
                        size = target.stat().st_size if target.is_file() else 0
                        byte_progress(name, size, size)
                    except Exception:  # noqa: BLE001
                        pass
            return cached
    errors: list[str] = []
    rev = revision or None
    for src in order:
        try:
            if src == SOURCE_MODELSCOPE:
                if not has_modelscope():
                    raise HubError("package 'modelscope' not installed (pip install modelscope)")
                paths = _download_files(
                    _ms_file, ms_id, filenames, rev, progress,
                    byte_progress=byte_progress,
                )
                _check_downloaded(paths)
                return _common_parent(paths)
            if has_huggingface_hub():
                paths = _download_files(
                    _hf_file, hf_id, filenames, rev, progress,
                    byte_progress=byte_progress,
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
