"""Dataset versions and the preprocessing cache they map to.

A dataset version is one archive, `<datasets_root>/<dataset>/<version>.tar.gz`.
Versions sort by name, so name them by date (`20261208`) and "latest" is the
last one.

Preprocessing is expensive (a MediaPipe pass over every image) and depends
on two things: the raw data and the preprocessing code in `src/data`. The
cache is keyed on both, so new data or a change to that code builds a fresh
cache, and anything else reuses the existing one:

    <cache_root>/<dataset>/<version>/<code hash>/<cache dir>/
    <cache_root>/<dataset>/<version>/<code hash>/_COMPLETE

`_COMPLETE` is written last, so a half-copied cache is never used.
"""

import hashlib
from pathlib import Path

ARCHIVE_SUFFIX = ".tar.gz"
COMPLETE_MARKER = "_COMPLETE"
DATA_CODE_DIR = Path(__file__).resolve().parents[1] / "data"


def preprocessing_hash(code_dir: Path = DATA_CODE_DIR) -> str:
    """Short hash of every Python file under `code_dir` (names and contents)."""
    digest = hashlib.sha256()
    files = sorted(code_dir.rglob("*.py"))
    if not files:
        raise ValueError(f"no preprocessing code found under {code_dir}")
    for path in files:
        digest.update(path.relative_to(code_dir).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()[:12]


def dataset_versions(datasets_root: Path, dataset: str) -> list[str]:
    """Every version of `dataset`, oldest first."""
    folder = datasets_root / dataset
    if not folder.is_dir():
        return []
    return sorted(
        path.name.removesuffix(ARCHIVE_SUFFIX)
        for path in folder.iterdir()
        if path.is_file() and path.name.endswith(ARCHIVE_SUFFIX)
    )


def resolve_version(datasets_root: Path, dataset: str, version: str) -> str:
    """Turn "latest" into the newest version; check any other version exists."""
    versions = dataset_versions(datasets_root, dataset)
    if not versions:
        raise FileNotFoundError(
            f"no {dataset} versions under {datasets_root / dataset}"
            f" (expected <version>{ARCHIVE_SUFFIX} archives)"
        )
    if version == "latest":
        return versions[-1]
    if version not in versions:
        raise FileNotFoundError(
            f"{dataset} has no version {version!r}; have {versions}"
        )
    return version


def archive_path(datasets_root: Path, dataset: str, version: str) -> Path:
    return datasets_root / dataset / f"{version}{ARCHIVE_SUFFIX}"


def cache_dir(cache_root: Path, dataset: str, version: str, code_hash: str) -> Path:
    return cache_root / dataset / version / code_hash


def is_complete(cache: Path) -> bool:
    return (cache / COMPLETE_MARKER).is_file()


def mark_complete(cache: Path) -> None:
    (cache / COMPLETE_MARKER).write_text("ok\n", encoding="utf-8")
