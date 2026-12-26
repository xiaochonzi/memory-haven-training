"""Unit tests for merged static 360-degree orbit reconstruction modules inside p1-training."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from p1_training.orbit.coordinate_transforms import (
    colmap_qvec_to_rotmat,
    rotmat_to_colmap_qvec,
    umeyama_similarity_alignment,
)
from p1_training.orbit.stage_e_brush_train import parse_binary_ply, write_binary_ply
from p1_training.orbit.stage_f_flame_align import (
    extract_facial_anchors_from_face_rois,
    fit_flame_to_facial_anchors,
)
from p1_training.paths import DEFAULT_ORBIT_DIR


def test_orbit_colmap_quaternion_and_umeyama_round_trip() -> None:
    """Verify right-handed COLMAP quaternion conversion and 7-DoF Umeyama alignment."""
    theta = 0.42
    rot_true = np.array(
        [
            [np.cos(theta), 0.0, np.sin(theta)],
            [0.0, 1.0, 0.0],
            [-np.sin(theta), 0.0, np.cos(theta)],
        ],
        dtype=np.float64,
    )
    qvec = rotmat_to_colmap_qvec(rot_true)
    rot_back = colmap_qvec_to_rotmat(qvec[0], qvec[1], qvec[2], qvec[3])
    np.testing.assert_allclose(rot_back, rot_true, atol=1e-6)

    rng = np.random.default_rng(7)
    src = rng.normal(size=(32, 3))
    t_true = np.array([0.12, -0.05, 0.31], dtype=np.float64)
    dst = 1.18 * (src @ rot_true.T) + t_true
    scale, rot_est, t_est = umeyama_similarity_alignment(src, dst)
    assert abs(scale - 1.18) < 1e-6
    np.testing.assert_allclose(rot_est, rot_true, atol=1e-6)
    np.testing.assert_allclose(t_est, t_true, atol=1e-6)


def test_orbit_binary_ply_write_and_parse_round_trip(tmp_path: Path) -> None:
    """Verify binary_little_endian 3DGS PLY serialization round-trips losslessly."""
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "element vertex 3\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
    )
    verts = np.array([[0.1, 0.2, 0.3], [-0.4, 0.5, 0.6], [0.0, -0.1, 0.9]], dtype=np.float32)
    out_ply = tmp_path / "sample.ply"
    write_binary_ply(out_ply, header, verts)
    _hdr, props, parsed = parse_binary_ply(out_ply)
    assert props == ["x", "y", "z"]
    np.testing.assert_allclose(parsed, verts, atol=1e-7)


def test_static_flame_align_on_migrated_orbit_dataset() -> None:
    """Verify migrated samples/current_subject/orbit_360 dataset parses anchors cleanly."""
    if not (DEFAULT_ORBIT_DIR / "face_rois.json").is_file():
        return
    anchors = extract_facial_anchors_from_face_rois(DEFAULT_ORBIT_DIR)
    fit = fit_flame_to_facial_anchors(anchors)
    assert fit.shape_params.shape == (300,)
    assert fit.static_offset.shape == (1, 5143, 3)
    assert fit.landmark_rmse_mm < 5.0
