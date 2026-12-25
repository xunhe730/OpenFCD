"""Discovery of the recorded frames."""

from __future__ import annotations

import re
from pathlib import Path

_IMAGE_EXTS = [
    "jpg",
    "JPG",
    "jpeg",
    "JPEG",
    "png",
    "PNG",
    "tif",
    "TIF",
    "tiff",
    "TIFF",
    "bmp",
    "BMP",
]


def detect_pattern(frames_dir: str | Path) -> str:
    """Return the glob pattern of the most common image extension in ``frames_dir``.

    Falls back to ``"Img*.jpg"`` when no image is found.
    """
    frames_dir = Path(frames_dir)
    best_ext, best_count = "jpg", 0
    for ext in _IMAGE_EXTS:
        n = sum(not path.name.startswith(".") for path in frames_dir.glob(f"*.{ext}"))
        if n > best_count:
            best_count, best_ext = n, ext
    return f"*.{best_ext}" if best_count > 0 else "Img*.jpg"


def scan_frames(frames_dir: str | Path, pattern: str = "Img*.jpg") -> list[Path]:
    """Return the matching files in recording order.

    Files are sorted by the numbers in their names, from left to right, or by
    path if any name has no number. Hidden files are left out, such as the
    ``._*`` companions that macOS writes on external drives.
    """
    paths = sorted(p for p in Path(frames_dir).glob(pattern) if not p.name.startswith("."))
    numbers = {path: [int(n) for n in re.findall(r"\d+", path.stem)] for path in paths}
    if all(numbers.values()):
        paths.sort(key=numbers.__getitem__)
    return paths
