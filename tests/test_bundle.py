"""Tests for the cloud training bundle and resumable stage markers."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

from p1_training.bundle import (
    BUNDLE_MANIFEST_NAME,
    BUNDLE_ROOT_NAME,
    build_training_bundle,
    is_stage_done,
    mark_stage_done,
    verify_bundle,
)


def _make_orbit(root: Path) -> None:
    """Create a 2-frame synthetic orbit dataset."""
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir()
    (root / "flame_param").mkdir()
    (root / "sparse" / "0").mkdir(parents=True)
    frames = []
    for i in range(2):
        rgba = np.zeros((8, 8, 4), dtype=np.uint8)
        rgba[..., 3] = 255
        Image.fromarray(rgba, mode="RGBA").save(root / "images" / f"frame_{i:06d}.png")
        Image.fromarray(np.full((8, 8), 255, np.uint8)).save(root / "masks" / f"mask_{i:06d}.png")
        frames.append({"file_path": f"images/frame_{i:06d}.png"})
    (root / "transforms_train.json").write_text(json.dumps({"frames": frames}))
    np.savez(root / "flame_param" / "00000.npz", shape=np.zeros(300))
    (root / "face_rois.json").write_text("{}")
    (root / "sparse" / "0" / "cameras.txt").write_text("1 PINHOLE 8 8 4 4 4 4\n")


def test_bundle_round_trip_and_verify(tmp_path: Path) -> None:
    """Bundle contains orbit/outer/takes, manifest digests verify, JPEG paths are rewritten."""
    orbit = tmp_path / "orbit_src"
    _make_orbit(orbit)
    dyn = tmp_path / "face_dynamic"
    (dyn / "takes" / "take_0001").mkdir(parents=True)
    (dyn / "takes" / "take_0001" / "video.mp4").write_bytes(b"fake-video")
    ply = tmp_path / "avatar_360.ply"
    ply.write_bytes(b"ply\n")

    out = tmp_path / "out"
    manifest = build_training_bundle(
        orbit_dir=orbit,
        face_dynamic_dir=dyn,
        outer_ply=ply,
        takes=["take_0001"],
        output_dir=out,
        reencode_video=False,
    )
    assert manifest.orbit_frame_count == 2
    assert manifest.archive_path.is_file()
    root = out / BUNDLE_ROOT_NAME
    assert verify_bundle(root) == []
    doc = json.loads((root / "orbit" / "transforms_train.json").read_text())
    assert all(f["file_path"].endswith(".jpg") for f in doc["frames"])
    for rel in (
        "orbit/masks/mask_000001.png",
        "orbit/flame_param/00000.npz",
        "orbit/face_rois.json",
        "orbit/sparse/0/cameras.txt",
        "outer/avatar_360.ply",
        "face_dynamic/takes/take_0001/video.mp4",
    ):
        assert (root / rel).is_file(), rel
    with tarfile.open(manifest.archive_path) as tar:
        assert f"{BUNDLE_ROOT_NAME}/{BUNDLE_MANIFEST_NAME}" in tar.getnames()

    (root / "outer" / "avatar_360.ply").write_bytes(b"tampered")
    assert verify_bundle(root) == ["outer/avatar_360.ply"]


def test_stage_markers(tmp_path: Path) -> None:
    """Markers are per stage and optionally per take."""
    assert not is_stage_done(tmp_path, "track", "take_0001")
    mark_stage_done(tmp_path, "track", "take_0001", output="x")
    assert is_stage_done(tmp_path, "track", "take_0001")
    assert not is_stage_done(tmp_path, "track", "take_0002")
    mark_stage_done(tmp_path, "train")
    assert is_stage_done(tmp_path, "train")
