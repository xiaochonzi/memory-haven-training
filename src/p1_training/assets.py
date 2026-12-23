"""FLAME-2023 asset verification and automated download into ``p1-training/assets/flame``."""

from __future__ import annotations

import shutil
import tarfile
import tempfile
from pathlib import Path

from p1_training.enums import (
    ALL_REQUIRED_FLAME_FILES,
    REQUIRED_FLAME_DOWNLOAD_FILES,
    FlameAssetSource,
)
from p1_training.paths import FLAME_ASSETS_DIR
from p1_training.schemas import FlameAssetStatus

HF_LAM_ASSETS_REPO: str = "3DAIGC/LAM-assets"
MS_LAM_ASSETS_REPO: str = "Damo_XR_Lab/LAM-assets"
LAM_HUMAN_MODEL_ARCHIVE: str = "LAM_human_model.tar"


def check_flame_assets(assets_dir: Path = FLAME_ASSETS_DIR) -> FlameAssetStatus:
    """Verify which required FLAME-2023 assets exist in ``assets_dir``.

    Args:
        assets_dir: Shared FLAME assets directory.

    Returns:
        ``FlameAssetStatus`` listing present and missing filenames.
    """
    present: list[str] = []
    missing: list[str] = []
    for filename in ALL_REQUIRED_FLAME_FILES:
        if (assets_dir / filename).is_file():
            present.append(filename)
        else:
            missing.append(filename)
    return FlameAssetStatus(
        assets_dir=assets_dir,
        present_files=present,
        missing_files=missing,
    )


def require_flame_assets(assets_dir: Path = FLAME_ASSETS_DIR) -> None:
    """Raise ``FileNotFoundError`` with actionable instructions if any FLAME-2023 file is missing.

    Args:
        assets_dir: Shared FLAME assets directory.

    Raises:
        FileNotFoundError: If one or more required FLAME files are absent.
    """
    status = check_flame_assets(assets_dir)
    if not status.is_complete:
        missing_str = ", ".join(status.missing_files)
        msg = (
            f"Missing FLAME-2023 assets in {assets_dir}: {missing_str}. "
            "Run `uv run p1-train --stage fetch-assets --asset-source huggingface` "
            "(or `--asset-source modelscope`) to download them."
        )
        raise FileNotFoundError(msg)


def fetch_flame_assets(
    source: FlameAssetSource = FlameAssetSource.HUGGINGFACE,
    assets_dir: Path = FLAME_ASSETS_DIR,
) -> FlameAssetStatus:
    """Download ``LAM_human_model.tar`` and extract ``flame2023.pkl`` & ``FLAME_masks.pkl``.

    Args:
        source: Remote hub (``huggingface`` for Colab/international, ``modelscope`` for CN).
        assets_dir: Destination directory for shared FLAME-2023 assets.

    Returns:
        Updated ``FlameAssetStatus`` after extraction.

    Raises:
        RuntimeError: If the archive cannot be downloaded or does not contain the expected files.
    """
    assets_dir.mkdir(parents=True, exist_ok=True)
    status = check_flame_assets(assets_dir)
    if status.is_complete:
        return status

    with tempfile.TemporaryDirectory(prefix="p1_flame_dl_") as tmp_str:
        tmp_dir = Path(tmp_str)
        archive_path = _download_human_model_tar(source=source, dest_dir=tmp_dir)
        extract_dir = tmp_dir / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path, "r:*") as tar:
            tar.extractall(path=extract_dir)

        for filename in REQUIRED_FLAME_DOWNLOAD_FILES:
            matches = sorted(extract_dir.rglob(filename))
            if not matches:
                msg = f"Archive {archive_path.name} did not contain required file: {filename}"
                raise RuntimeError(msg)
            shutil.copy2(matches[0], assets_dir / filename)

    final_status = check_flame_assets(assets_dir)
    if not final_status.is_complete:
        msg = (
            f"FLAME asset fetch finished but files are still missing: {final_status.missing_files}"
        )
        raise RuntimeError(msg)
    return final_status


def _download_human_model_tar(source: FlameAssetSource, dest_dir: Path) -> Path:
    """Download ``LAM_human_model.tar`` from the chosen hub into ``dest_dir``."""
    if source == FlameAssetSource.HUGGINGFACE:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=HF_LAM_ASSETS_REPO,
            repo_type="model",
            filename=LAM_HUMAN_MODEL_ARCHIVE,
            local_dir=str(dest_dir),
        )
        return Path(downloaded)

    from modelscope import snapshot_download

    repo_dir = Path(
        snapshot_download(
            MS_LAM_ASSETS_REPO,
            allow_patterns=[f"*{LAM_HUMAN_MODEL_ARCHIVE}"],
            local_dir=str(dest_dir),
        )
    )
    matches = sorted(repo_dir.rglob(LAM_HUMAN_MODEL_ARCHIVE))
    if not matches:
        msg = f"ModelScope download succeeded but {LAM_HUMAN_MODEL_ARCHIVE} not found in {repo_dir}"
        raise RuntimeError(msg)
    return matches[0]
