"""Image discovery, content hashing and output-path conventions.

Output layout (per PLAN.md):

    out_dir/
      manifest.jsonl
      images/            copies of source images
      depth/             16-bit PNG + *_meta.json + *_color.jpg
      labels/            labelme .json per image
      viz/               detection overlays for eyeballing
      coco/              export target
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def scan_images(
    image_dir: str | Path,
    patterns: list[str] | None = None,
    exclude_dir: str | Path | None = None,
) -> list[Path]:
    """Recursively discover images under ``image_dir``.

    ``patterns`` are glob patterns (e.g. ``*.jpg``); when given, they override
    the default suffix list. Matching is case-insensitive on every platform
    (pathlib rglob is case-sensitive on POSIX). ``exclude_dir`` skips a
    subtree (typically ``out_dir`` when it lives under ``image_dir``) so
    generated previews/PNGs are never picked up as inputs. Results are sorted
    for deterministic runs.
    """
    root = Path(image_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"image_dir does not exist: {root}")

    excl = Path(exclude_dir) if exclude_dir is not None else None
    pats = [p.lower() for p in patterns] if patterns else None
    found: list[Path] = []
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if excl is not None and _is_under(p, excl):
            continue
        if pats is not None:
            name = p.name.lower()
            rel = p.relative_to(root).as_posix().lower()
            if not any(fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel, pat) for pat in pats):
                continue
        found.append(p)
    return sorted(found, key=lambda p: str(p).lower())


def output_stem(image_path: str | Path, image_dir: str | Path | None = None) -> str:
    """Flattened output stem for one image.

    When the image lives in a subdirectory of ``image_dir``, relative path
    parts are joined with ``__`` (``sub/img.png`` -> ``sub__img``) so
    recursively-scanned datasets cannot collide on output files.
    """
    image_path = Path(image_path)
    stem = image_path.stem
    if image_dir is not None:
        try:
            rel = image_path.resolve().relative_to(Path(image_dir).resolve())
            if len(rel.parts) > 1:
                stem = "__".join(rel.with_suffix("").parts)
        except (ValueError, OSError):
            pass
    return stem


def relative_image_name(image_path: str | Path, image_dir: str | Path | None = None) -> str:
    """Portable COCO ``file_name``: relative to image_dir, forward slashes."""
    if image_dir is not None:
        try:
            return os.path.relpath(str(image_path), str(image_dir)).replace("\\", "/")
        except ValueError:
            pass
    return Path(image_path).name


def file_hash(path: str | Path, head_bytes: int = 64 * 1024) -> str:
    """Fast, stable content hash: sha1 of (file size + first head_bytes)."""
    path = Path(path)
    h = hashlib.sha1()
    size = path.stat().st_size
    h.update(size.to_bytes(8, "little"))
    with open(path, "rb") as f:
        h.update(f.read(head_bytes))
    return h.hexdigest()[:16]


def out_paths(out_dir: str | Path, image_path: str | Path, image_dir: str | Path | None = None):
    """Canonical output paths for one source image.

    Returns a dict of Paths keyed by role. When ``image_dir`` is given and the image lives
    in a subdirectory of it, the relative path is flattened into the stem with
    ``__`` separators (``sub/img.png`` -> ``sub__img``) so recursively-scanned
    datasets cannot collide on output files. Without ``image_dir`` (or for
    top-level images) the plain stem is used.
    """
    out_dir = Path(out_dir)
    image_path = Path(image_path)
    stem = output_stem(image_path, image_dir)
    return {
        "manifest": out_dir / "manifest.jsonl",
        "detect_json": out_dir / "annotations.json",
        "classes_txt": out_dir / "classes.txt",
        "semantic_viz": out_dir / "semantic_viz" / f"{stem}.jpg",
        "depth_png": out_dir / "depth" / f"{stem}.png",
        "depth_viz": out_dir / "depth_viz" / f"{stem}.jpg",
        "detect_viz": out_dir / "detect_viz" / f"{stem}.jpg",
        "ultralytics_dir": out_dir / "ultralytics",
    }
