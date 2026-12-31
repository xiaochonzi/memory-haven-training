"""Tests for project-internal paths, vendored engine patches, schemas, and take discovery."""

from __future__ import annotations

from pathlib import Path

import pytest

from p1_training.assets import check_flame_assets
from p1_training.enums import (
    REQUIRED_FLAME_STATIC_FILES,
    FlameTopologyConst,
    Gvb1Const,
    PipelineStage,
    WebBinaryMagic,
)
from p1_training.paths import (
    FLAME_ASSETS_DIR,
    GAUSSIAN_AVATARS_DIR,
    PROJECT_ROOT,
    VHAP_SRC_DIR,
    build_pipeline_paths,
    discover_takes,
)
from p1_training.schemas import MergeManifest, TrainingConfig, WebExportSummary
from p1_training.train_gv import verify_gaussian_avatars_patches


def test_vendored_engines_are_internal_and_self_contained() -> None:
    """Verify VHAP and GaussianAvatars live inside p1-training/ with zero third_party refs."""
    paths = build_pipeline_paths()
    assert paths.project_root == PROJECT_ROOT
    assert paths.vhap_src_dir == VHAP_SRC_DIR
    assert paths.gaussian_avatars_dir == GAUSSIAN_AVATARS_DIR
    assert paths.flame_assets_dir == FLAME_ASSETS_DIR

    assert paths.vhap_src_dir.is_relative_to(PROJECT_ROOT)
    assert paths.gaussian_avatars_dir.is_relative_to(PROJECT_ROOT)
    assert paths.flame_assets_dir.is_relative_to(PROJECT_ROOT)
    assert (paths.vhap_src_dir / "model" / "flame.py").is_file()
    assert (paths.vhap_src_dir / "export_as_nerf_dataset.py").is_file()
    assert (paths.gaussian_avatars_dir / "train.py").is_file()
    assert "third_party" not in str(paths.vhap_src_dir)
    assert "third_party" not in str(paths.gaussian_avatars_dir)


def test_vendored_engine_patches_and_shared_flame_asset_paths() -> None:
    """Verify GV compatibility patches and internal assets/flame path wiring."""
    verify_gaussian_avatars_patches(GAUSSIAN_AVATARS_DIR)

    vhap_flame_src = (VHAP_SRC_DIR / "model" / "flame.py").read_text(encoding="utf-8")
    gv_flame_src = (GAUSSIAN_AVATARS_DIR / "flame_model" / "flame.py").read_text(encoding="utf-8")
    assert "P1_FLAME_ASSETS_DIR" in vhap_flame_src
    assert "P1_FLAME_ASSETS_DIR" in gv_flame_src
    assert 'FLAME_MODEL_PATH = "asset/flame/flame2023.pkl"' not in vhap_flame_src
    assert 'FLAME_MODEL_PATH = "flame_model/assets/flame/flame2023.pkl"' not in gv_flame_src

    asset_status = check_flame_assets(FLAME_ASSETS_DIR)
    for static_file in REQUIRED_FLAME_STATIC_FILES:
        assert static_file in asset_status.present_files


def test_discover_takes_auto_and_explicit(tmp_path: Path) -> None:
    """Verify dynamic take discovery supports arbitrary subject take counts and validates files."""
    takes_root = tmp_path / "takes"
    for name in ("take_0003", "take_0001", "take_0002"):
        take_dir = takes_root / name
        take_dir.mkdir(parents=True)
        (take_dir / "video.mp4").write_bytes(b"fake")
    # Non-take or missing video dir should be ignored during auto-discovery
    (takes_root / "notes").mkdir()
    (takes_root / "take_0099").mkdir()

    assert discover_takes(tmp_path) == ["take_0001", "take_0002", "take_0003"]
    assert discover_takes(tmp_path, explicit_takes=["take_0002"]) == ["take_0002"]

    with pytest.raises(FileNotFoundError):
        discover_takes(tmp_path, explicit_takes=["take_0099"])


def test_enums_and_schema_defaults() -> None:
    """Verify pipeline enums and default values on TrainingConfig, MergeManifest, and export."""
    assert PipelineStage.FETCH_ASSETS.value == "fetch-assets"
    assert PipelineStage.EXPORT_WEB.value == "export-web"
    assert WebBinaryMagic.GV_BLENDSHAPES.value == "GVB1"
    assert int(Gvb1Const.DEFAULT_NUM_BASES) == 6
    assert int(FlameTopologyConst.NUM_VERTS) == 5143
    assert int(FlameTopologyConst.NUM_FACES) == 10144
    assert int(FlameTopologyConst.DRIVE_STRIDE) == 118

    cfg = TrainingConfig()
    assert cfg.orbit_batch_size == 4
    assert cfg.enable_reduced_blendshapes is True
    assert cfg.num_blendshape_bases == 6

    manifest = MergeManifest(
        total_frames=10,
        orbit_frames=5,
        total_timesteps=6,
        takes=[],
    )
    assert manifest.backproj_teeth_colored == 0
    assert manifest.backproj_sclera_colored == 0
    assert manifest.backproj_teeth_frames_used == 0
    assert manifest.backproj_sclera_frames_used == 0

    summary = WebExportSummary(
        iteration=30_000,
        gaussian_count=100,
        face_count=10144,
        gv_avatar_path=Path("/tmp/gv_avatar.bin"),
        flame_model_path=Path("/tmp/flame_model.bin"),
        drive_track_paths={},
        used_finetuned_params=True,
    )
    assert summary.gv_blendshapes_path is None
    assert summary.blendshape_active_splats == 0
