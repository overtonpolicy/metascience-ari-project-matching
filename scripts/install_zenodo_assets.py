#!/usr/bin/env python3
"""Verify and install the project assets downloaded from Zenodo.

The script expects the three release ZIP archives in one directory. It checks
their SHA-256 hashes when SHA256SUMS.txt is present, validates each ZIP, and
places the released files at the paths used by the repository.

Existing destinations are never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath


DATASET_VERSION = "v1.0.0"
DATASET_DIRECTORY = f"metascience-ari-project-matching-datasets-{DATASET_VERSION}"
DATASET_ARCHIVE = f"{DATASET_DIRECTORY}.zip"
EMBEDDING_MODEL = "gte-large-finetuned-metascience-v1"
RERANKER_MODEL = "reranker-finetuned-metascience-v1"
EMBEDDING_ARCHIVE = f"{EMBEDDING_MODEL}.zip"
RERANKER_ARCHIVE = f"{RERANKER_MODEL}.zip"

REQUIRED_ARCHIVES = (
    DATASET_ARCHIVE,
    EMBEDDING_ARCHIVE,
    RERANKER_ARCHIVE,
)

DATASET_TARGETS = {
    "ARIdataset_20260512.parquet": Path("data/ARIdataset_20260512.parquet"),
    "ARIdataset_20260512_rewrittenFields.parquet": Path(
        "data/ARIdataset_20260512_rewrittenFields.parquet"
    ),
    "GTR_projects_after_2015-10-31.parquet": Path(
        "data/GTR_projects_after_2015-10-31.parquet"
    ),
    "Horizon2020_projects.parquet": Path("data/Horizon2020_projects.parquet"),
    "HorizonEurope_projects.parquet": Path("data/HorizonEurope_projects.parquet"),
    "training_data_final.parquet": Path("processing/data/training_data_final.parquet"),
    "final_dataset_clean.parquet": Path(
        "processing/data/production_labeling/final_dataset_clean.parquet"
    ),
    "final_dataset.xlsx": Path("processing/data/final_dataset.xlsx"),
    "human_validation/set_human_20260209.xlsx": Path(
        "processing/data/llm_human_validation/set_human_20260209.xlsx"
    ),
    "human_validation/set_human_20260209_a.xlsx": Path(
        "processing/data/llm_human_validation/evaluated/set_human_20260209_annotator_a.xlsx"
    ),
    "human_validation/set_human_20260209_b.xlsx": Path(
        "processing/data/llm_human_validation/evaluated/set_human_20260209_annotator_b.xlsx"
    ),
    "human_validation/set_human_20260209_c.xlsx": Path(
        "processing/data/llm_human_validation/evaluated/set_human_20260209_annotator_c.xlsx"
    ),
    "human_validation/set_human_20260209_d.xlsx": Path(
        "processing/data/llm_human_validation/evaluated/set_human_20260209_annotator_d.xlsx"
    ),
    "human_validation/set_human_20260209_e.xlsx": Path(
        "processing/data/llm_human_validation/evaluated/set_human_20260209_annotator_e.xlsx"
    ),
    "human_validation/set_human_20260304.csv": Path(
        "processing/data/llm_human_validation/set_human_20260304.csv"
    ),
}

MODEL_ARCHIVES = {
    EMBEDDING_ARCHIVE: EMBEDDING_MODEL,
    RERANKER_ARCHIVE: RERANKER_MODEL,
}

MODEL_REQUIRED_FILES = {
    EMBEDDING_MODEL: {
        "config.json",
        "model.safetensors",
        "modules.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "1_Pooling/config.json",
    },
    RERANKER_MODEL: {
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    },
}


class InstallError(RuntimeError):
    """Raised when the release assets cannot be installed safely."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_checksums(path: Path) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise InstallError(f"Malformed checksum line {line_number} in {path}")
        filename = Path(parts[1].lstrip("* ")).name
        checksums[filename] = parts[0].lower()
    return checksums


def verify_archives(download_dir: Path) -> None:
    missing = [name for name in REQUIRED_ARCHIVES if not (download_dir / name).is_file()]
    if missing:
        raise InstallError("Missing required archive(s): " + ", ".join(missing))

    checksum_path = download_dir / "SHA256SUMS.txt"
    if checksum_path.is_file():
        checksums = read_checksums(checksum_path)
        for name in REQUIRED_ARCHIVES:
            expected = checksums.get(name)
            if expected is None:
                raise InstallError(f"No SHA-256 entry for {name} in {checksum_path.name}")
            actual = sha256(download_dir / name)
            if actual != expected:
                raise InstallError(f"SHA-256 mismatch for {name}")
            print(f"Checksum OK: {name}")
    else:
        print("Warning: SHA256SUMS.txt not found; checking ZIP integrity only.")

    for name in REQUIRED_ARCHIVES:
        try:
            with zipfile.ZipFile(download_dir / name) as archive:
                bad_member = archive.testzip()
        except zipfile.BadZipFile as exc:
            raise InstallError(f"Invalid ZIP archive: {name}") from exc
        if bad_member is not None:
            raise InstallError(f"CRC failure in {name}: {bad_member}")
        print(f"ZIP OK: {name}")


def safe_members(archive: zipfile.ZipFile, expected_root: str) -> list[zipfile.ZipInfo]:
    members = archive.infolist()
    for member in members:
        path = PurePosixPath(member.filename)
        if path.is_absolute() or ".." in path.parts:
            raise InstallError(f"Unsafe archive member: {member.filename}")
        if not path.parts or path.parts[0] != expected_root:
            raise InstallError(
                f"Unexpected top-level path in archive: {member.filename}; "
                f"expected {expected_root}/"
            )
        file_type = (member.external_attr >> 16) & 0o170000
        if file_type == 0o120000:
            raise InstallError(f"Symbolic links are not allowed in archives: {member.filename}")
    return members


def inspect_dataset_archive(path: Path) -> dict[str, zipfile.ZipInfo]:
    with zipfile.ZipFile(path) as archive:
        members = safe_members(archive, DATASET_DIRECTORY)
        files: dict[str, zipfile.ZipInfo] = {}
        for member in members:
            if member.is_dir():
                continue
            member_path = PurePosixPath(member.filename)
            if len(member_path.parts) < 2:
                raise InstallError(f"Unexpected dataset archive member: {member.filename}")
            relative_path = PurePosixPath(*member_path.parts[1:]).as_posix()
            if relative_path in files:
                raise InstallError(
                    f"Duplicate dataset archive member: {relative_path}"
                )
            files[relative_path] = member

    expected = set(DATASET_TARGETS)
    actual = set(files)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        details = []
        if missing:
            details.append("missing: " + ", ".join(missing))
        if extra:
            details.append("unexpected: " + ", ".join(extra))
        raise InstallError("Dataset archive contents differ from the release manifest (" + "; ".join(details) + ")")
    return files


def inspect_model_archive(path: Path, model_name: str) -> None:
    with zipfile.ZipFile(path) as archive:
        members = safe_members(archive, model_name)
        present = {
            PurePosixPath(*PurePosixPath(member.filename).parts[1:]).as_posix()
            for member in members
            if not member.is_dir()
        }
    missing = sorted(MODEL_REQUIRED_FILES[model_name] - present)
    if missing:
        raise InstallError(
            f"{path.name} is missing required model file(s): " + ", ".join(missing)
        )


def existing_destinations(repo_root: Path) -> list[Path]:
    destinations = [repo_root / relative for relative in DATASET_TARGETS.values()]
    destinations.extend(
        repo_root / "processing/models" / model_name
        for model_name in MODEL_ARCHIVES.values()
    )
    return [path for path in destinations if path.exists() or path.is_symlink()]


def preflight(repo_root: Path, download_dir: Path) -> None:
    if not (repo_root / "pyproject.toml").is_file() or not (repo_root / "processing").is_dir():
        raise InstallError(f"Not a project repository root: {repo_root}")

    models_directory = repo_root / "processing/models"
    if models_directory.is_symlink():
        raise InstallError(
            f"Refusing to install through symbolic link: {models_directory}. "
            "Remove the testing symlink first."
        )

    verify_archives(download_dir)
    inspect_dataset_archive(download_dir / DATASET_ARCHIVE)
    for archive_name, model_name in MODEL_ARCHIVES.items():
        inspect_model_archive(download_dir / archive_name, model_name)



def extract_dataset(download_dir: Path, stage_root: Path) -> None:
    archive_path = download_dir / DATASET_ARCHIVE
    with zipfile.ZipFile(archive_path) as archive:
        members = inspect_dataset_archive(archive_path)
        for filename, relative_target in DATASET_TARGETS.items():
            destination = stage_root / relative_target
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(members[filename]) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)


def extract_model(download_dir: Path, stage_root: Path, archive_name: str, model_name: str) -> None:
    archive_path = download_dir / archive_name
    destination = stage_root / "processing/models"
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        safe_members(archive, model_name)
        archive.extractall(destination)


def install_staged(stage_root: Path, repo_root: Path) -> None:
    staged_files = [stage_root / relative for relative in DATASET_TARGETS.values()]
    for source in staged_files:
        relative = source.relative_to(stage_root)
        destination = repo_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.replace(source, destination)

    for model_name in MODEL_ARCHIVES.values():
        source = stage_root / "processing/models" / model_name
        destination = repo_root / "processing/models" / model_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.replace(source, destination)


def install(download_dir: Path, repo_root: Path, verify_only: bool = False) -> None:
    download_dir = download_dir.expanduser().resolve()
    repo_root = repo_root.expanduser().resolve()
    if not download_dir.is_dir():
        raise InstallError(f"Zenodo download directory does not exist: {download_dir}")

    preflight(repo_root, download_dir)
    print("Release manifest OK")
    if verify_only:
        print("Verification complete; no files were installed.")
        return

    existing = existing_destinations(repo_root)
    if existing:
        formatted = "\n".join(f"  - {path}" for path in existing)
        raise InstallError(
            "Refusing to overwrite existing release assets:\n" + formatted
        )

    with tempfile.TemporaryDirectory(prefix=".zenodo-assets-", dir=repo_root) as temporary:
        stage_root = Path(temporary)
        extract_dataset(download_dir, stage_root)
        for archive_name, model_name in MODEL_ARCHIVES.items():
            extract_model(download_dir, stage_root, archive_name, model_name)
        install_staged(stage_root, repo_root)

    print("Installed release assets:")
    for relative in DATASET_TARGETS.values():
        print(f"  {relative}")
    for model_name in MODEL_ARCHIVES.values():
        print(f"  processing/models/{model_name}/")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "download_dir",
        type=Path,
        help="directory containing the three Zenodo ZIP archives",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repository root (default: inferred from this script)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify archives and destinations without installing files",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        install(args.download_dir, args.repo_root, args.verify_only)
    except (InstallError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
