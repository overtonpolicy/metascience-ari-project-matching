import hashlib
import importlib.util
import zipfile
from pathlib import Path

import pytest


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts/install_zenodo_assets.py"
SPEC = importlib.util.spec_from_file_location("install_zenodo_assets", SCRIPT_PATH)
installer = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(installer)


def write_zip(path: Path, files: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)


def create_release(download_dir: Path) -> None:
    dataset_files = {
        f"{installer.DATASET_DIRECTORY}/{name}": name.encode()
        for name in installer.DATASET_TARGETS
    }
    write_zip(download_dir / installer.DATASET_ARCHIVE, dataset_files)

    for archive_name, model_name in installer.MODEL_ARCHIVES.items():
        required = installer.MODEL_REQUIRED_FILES[model_name]
        write_zip(
            download_dir / archive_name,
            {f"{model_name}/{name}": name.encode() for name in required},
        )

    checksum_lines = []
    for archive_name in installer.REQUIRED_ARCHIVES:
        content = (download_dir / archive_name).read_bytes()
        checksum_lines.append(f"{hashlib.sha256(content).hexdigest()}  ./{archive_name}")
    (download_dir / "SHA256SUMS.txt").write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8"
    )


def create_repo(repo_root: Path) -> None:
    (repo_root / "processing").mkdir(parents=True)
    (repo_root / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")


def test_installs_release_files_at_expected_paths(tmp_path):
    download_dir = tmp_path / "download"
    repo_root = tmp_path / "repo"
    download_dir.mkdir()
    repo_root.mkdir()
    create_release(download_dir)
    create_repo(repo_root)

    installer.install(download_dir, repo_root)

    for filename, relative_target in installer.DATASET_TARGETS.items():
        assert (repo_root / relative_target).read_bytes() == filename.encode()
    for model_name in installer.MODEL_ARCHIVES.values():
        for required_file in installer.MODEL_REQUIRED_FILES[model_name]:
            assert (repo_root / "processing/models" / model_name / required_file).is_file()


def test_verify_only_allows_existing_assets(tmp_path):
    download_dir = tmp_path / "download"
    repo_root = tmp_path / "repo"
    download_dir.mkdir()
    repo_root.mkdir()
    create_release(download_dir)
    create_repo(repo_root)

    target = repo_root / next(iter(installer.DATASET_TARGETS.values()))
    target.parent.mkdir(parents=True)
    target.write_bytes(b"existing")

    installer.install(download_dir, repo_root, verify_only=True)

    assert target.read_bytes() == b"existing"


def test_refuses_to_overwrite_existing_asset(tmp_path):
    download_dir = tmp_path / "download"
    repo_root = tmp_path / "repo"
    download_dir.mkdir()
    repo_root.mkdir()
    create_release(download_dir)
    create_repo(repo_root)
    target = repo_root / next(iter(installer.DATASET_TARGETS.values()))
    target.parent.mkdir(parents=True)
    target.write_bytes(b"existing")

    with pytest.raises(installer.InstallError, match="Refusing to overwrite"):
        installer.install(download_dir, repo_root)

    assert target.read_bytes() == b"existing"


def test_refuses_models_symlink(tmp_path):
    download_dir = tmp_path / "download"
    repo_root = tmp_path / "repo"
    private_models = tmp_path / "private-models"
    download_dir.mkdir()
    repo_root.mkdir()
    private_models.mkdir()
    create_release(download_dir)
    create_repo(repo_root)
    (repo_root / "processing/models").symlink_to(private_models, target_is_directory=True)

    with pytest.raises(installer.InstallError, match="symbolic link"):
        installer.install(download_dir, repo_root)
