#!/usr/bin/env python3
"""Create a portable non-dataset archive for workspace migration.

The archive intentionally keeps experiment outputs and checkpoints for a
Google Drive hand-off, while excluding raw datasets, virtual environments,
Git metadata, and the archive itself.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent
DEFAULT_ARCHIVE = "naist_research_non_dataset_migration_20261218.zip"

EXCLUDED_DIRS = {
    ".git",
    ".venv",
    ".venv_executorch",
    ".venv_labelstudio",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}

# Paths are relative to the workspace root. These contain raw data or
# regenerable environments and must be transferred separately.
EXCLUDED_PREFIXES = {
    "self_learning_wesad",
    "case_dataset",
    "WESAD_TTA/data",
    "DELTA/dataset",
    "OFTTA/data",
    "RealisticTTA/datasets",
    "pytorch-classification/data",
    "wesad/data",
    "Personalized_Affective_Computing/archives",
    "Personalized_Affective_Computing/data",
    "ml_training/data",
    "ml_training/outputs",
    "ml_training/checkpoints",
    "ml_training/labelstudio_data/media",
    "M1GP/dataset",
}


def is_excluded(relative: Path, archive_name: str) -> bool:
    relative_posix = relative.as_posix()
    if relative_posix == archive_name or relative_posix == f"{archive_name}.sha256":
        return True
    if relative.suffixes[-2:] == [".tar", ".gz"]:
        return True
    if any(part in EXCLUDED_DIRS for part in relative.parts):
        return True
    return any(
        relative_posix == prefix or relative_posix.startswith(f"{prefix}/")
        for prefix in EXCLUDED_PREFIXES
    )


def create_archive(archive_path: Path) -> tuple[int, int]:
    file_count = 0
    byte_count = 0
    with ZipFile(archive_path, "w", compression=ZIP_DEFLATED, compresslevel=6,
                 allowZip64=True) as archive:
        for directory, subdirs, filenames in os.walk(ROOT):
            directory_path = Path(directory)
            relative_directory = directory_path.relative_to(ROOT)
            subdirs[:] = [
                subdir for subdir in subdirs
                if not is_excluded(relative_directory / subdir, archive_path.name)
            ]
            for filename in filenames:
                source = directory_path / filename
                relative = source.relative_to(ROOT)
                if is_excluded(relative, archive_path.name):
                    continue
                if source.is_symlink() or not source.is_file():
                    continue
                archive.write(source, relative.as_posix())
                file_count += 1
                byte_count += source.stat().st_size
    return file_count, byte_count


def write_checksum(archive_path: Path) -> Path:
    digest = hashlib.sha256()
    with archive_path.open("rb") as archive:
        for chunk in iter(lambda: archive.read(1024 * 1024), b""):
            digest.update(chunk)
    checksum_path = archive_path.with_suffix(archive_path.suffix + ".sha256")
    checksum_path.write_text(f"{digest.hexdigest()}  {archive_path.name}\n")
    return checksum_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=DEFAULT_ARCHIVE)
    args = parser.parse_args()
    archive_path = ROOT / args.output
    if archive_path.exists():
        raise SystemExit(f"Refusing to overwrite existing archive: {archive_path}")
    count, raw_bytes = create_archive(archive_path)
    checksum_path = write_checksum(archive_path)
    print(f"archive={archive_path}")
    print(f"files={count}")
    print(f"uncompressed_bytes={raw_bytes}")
    print(f"sha256_file={checksum_path}")


if __name__ == "__main__":
    main()
