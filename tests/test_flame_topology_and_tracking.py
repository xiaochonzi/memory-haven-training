"""Unit tests for universal FLAME semantic topology, 70-point pupil gaze, and articulation gate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from p1_training.enums import FlameTopologyConst
from p1_training.flame_topology import (
    load_flame_semantic_topology,
    solve_eyeball_rotation_rotvec,
)
from p1_training.paths import build_pipeline_paths
from p1_training.vhap_track import (
    augment_star_landmarks_with_pupils,
    detect_2d_pupil_landmarks,
    verify_tracked_sequence_articulation,
)


def test_flame_semantic_topology_partitions_real_assets_disjointly() -> None:
    """Verify UV-mask + teeth topology partitions all 10,144 FLAME triangles without overlap."""
    topo = load_flame_semantic_topology()
    nf = int(FlameTopologyConst.NUM_FACES)
    assert len(topo.eyeball_faces) == nf
    assert int(topo.eyeball_faces.sum()) == 2176
    assert int(topo.iris_faces.sum()) == 384
    assert int(topo.sclera_faces.sum()) == 1792
    assert int(topo.eyelid_faces.sum()) == 584
    assert int(topo.inner_mouth_faces.sum()) == 224
    assert int(topo.teeth_faces.sum()) == 168
    assert int(topo.upper_teeth_labial_faces.sum()) == 28
    assert int(topo.lower_teeth_labial_faces.sum()) == 28

    # Exterior skin must NEVER overlap eyeballs, inner mouth mucosa, or teeth
    assert not np.any(topo.exterior_skin_faces & topo.eyeball_faces)
    assert not np.any(topo.exterior_skin_faces & topo.inner_mouth_faces)
    assert not np.any(topo.exterior_skin_faces & topo.teeth_faces)
    assert np.array_equal(topo.iris_faces | topo.sclera_faces, topo.eyeball_faces)
    assert not np.any(topo.iris_faces & topo.sclera_faces)


def test_solve_eyeball_rotation_rotvec_recovers_exact_gaze_direction() -> None:
    """Shortest-arc SO(3) eyeball rotation must align canonical pupil vector with target gaze."""
    d_can = np.array([0.02, 0.01, 0.999], dtype=np.float64)
    d_can /= np.linalg.norm(d_can)
    d_tgt = np.array([0.11, -0.14, 0.984], dtype=np.float64)
    d_tgt /= np.linalg.norm(d_tgt)

    rv = solve_eyeball_rotation_rotvec(d_can, d_tgt, max_angle_rad=0.42)
    d_rot = Rotation.from_rotvec(rv.astype(np.float64)).apply(d_can)
    np.testing.assert_allclose(d_rot, d_tgt, atol=1e-6)


def test_detect_2d_pupil_landmarks_handles_open_gaze_and_closed_blink() -> None:
    """Subpixel pupil detector must locate shifted dark iris when open and zero conf on blink."""
    rgb = np.full((120, 160, 3), 220, dtype=np.uint8)
    lmk68 = np.full((68, 3), 50.0, dtype=np.float32)
    lmk68[:, 2] = 1.0

    # Right eye (36..41) wide open centered at (50, 50), width=30, height=12 (EAR = 0.40)
    lmk68[36, :2] = [35.0, 50.0]
    lmk68[37, :2] = [44.0, 44.0]
    lmk68[38, :2] = [56.0, 44.0]
    lmk68[39, :2] = [65.0, 50.0]
    lmk68[40, :2] = [56.0, 56.0]
    lmk68[41, :2] = [44.0, 56.0]

    # Paint dark iris shifted +4px right at (54, 50) + tiny white catchlight at (53, 49)
    yy, xx = np.ogrid[:120, :160]
    iris_disc = (xx - 54) ** 2 + (yy - 50) ** 2 <= 4**2
    rgb[iris_disc] = 25
    rgb[49, 53] = 255  # specular catchlight must be rejected

    # Left eye (42..47) closed in a blink (height=1px, width=30px -> EAR = 0.033 < 0.14)
    lmk68[42, :2] = [95.0, 50.0]
    lmk68[43, :2] = [104.0, 49.5]
    lmk68[44, :2] = [116.0, 49.5]
    lmk68[45, :2] = [125.0, 50.0]
    lmk68[46, :2] = [116.0, 50.5]
    lmk68[47, :2] = [104.0, 50.5]

    pupils = detect_2d_pupil_landmarks(rgb, lmk68)
    assert pupils.shape == (2, 3)
    # Right pupil (68) must have full confidence and detect +X iris shift (~54, ~50)
    assert float(pupils[0, 2]) > 0.95
    assert abs(float(pupils[0, 0]) - 54.0) < 1.2
    assert abs(float(pupils[0, 1]) - 50.0) < 1.2
    # Left pupil (69) is blinking -> confidence must be 0.0
    assert float(pupils[1, 2]) == 0.0


def test_verify_tracked_sequence_articulation_catches_frozen_jaw(tmp_path: Path) -> None:
    """Articulation gate must pass valid speech tracks and reject frozen-jaw failure cases."""
    paths = build_pipeline_paths(work_dir=tmp_path / "work")
    take_name = "take_test"
    star_dir = paths.vhap_data_dir / take_name / "landmark2d" / "STAR"
    star_dir.mkdir(parents=True)
    run_dir = paths.vhap_out_dir / take_name / "2026-12-26_12-00-00"
    run_dir.mkdir(parents=True)

    n_f = 40
    t = np.linspace(0.0, 2.0 * np.pi, n_f)
    open_wave = 0.5 * (1.0 - np.cos(2.0 * t))  # 0 .. 1 speech opening wave

    lmk70 = np.zeros((n_f, 70, 3), dtype=np.float32)
    lmk70[:, :, 2] = 1.0
    lmk70[:, 36, :2] = [400.0, 500.0]
    lmk70[:, 45, :2] = [600.0, 500.0]  # 200px eye span
    lmk70[:, [61, 62, 63], 1] = 700.0
    # 0 .. 28px opening -> 0.14 normalized range (> 0.045 threshold)
    lmk70[:, [65, 66, 67], 1] = (700.0 + 28.0 * open_wave)[:, None].astype(np.float32)
    np.savez(star_dir / "0.npz", face_landmark_2d=lmk70)

    # 1. Valid articulated track (jaw_x 0 .. 0.16 rad) must pass
    jaw_good = np.zeros((n_f, 3), dtype=np.float32)
    jaw_good[:, 0] = (0.16 * open_wave).astype(np.float32)
    np.savez(
        run_dir / "tracked_flame_params_20.npz",
        jaw_pose=jaw_good,
        expr=np.zeros((n_f, 100), dtype=np.float32),
        shape=np.zeros(300, dtype=np.float32),
    )
    rep = verify_tracked_sequence_articulation(take_name, paths, run_dir)
    assert rep.lip_open_correlation > 0.90
    assert rep.pupil_valid_ratio == 1.0

    # 2. Frozen jaw bug (jaw_x <= 0.015 rad, like broken Run v2) must raise RuntimeError!
    jaw_frozen = np.zeros((n_f, 3), dtype=np.float32)
    jaw_frozen[:, 0] = 0.01
    np.savez(
        run_dir / "tracked_flame_params_20.npz",
        jaw_pose=jaw_frozen,
        expr=np.zeros((n_f, 100), dtype=np.float32),
        shape=np.zeros(300, dtype=np.float32),
    )
    with pytest.raises(RuntimeError, match="Kinematic tracking quality gate failed"):
        verify_tracked_sequence_articulation(take_name, paths, run_dir)


def test_augment_star_landmarks_with_pupils_supports_normalized_star_npz(tmp_path: Path) -> None:
    """Monocular VHAP landmark2d/STAR.npz in [0, 1] coordinates must augment cleanly to 70 pts."""
    from PIL import Image

    seq_dir = tmp_path / "take_norm"
    (seq_dir / "images").mkdir(parents=True)
    (seq_dir / "landmark2d").mkdir(parents=True)

    width, height = 160, 120
    rgb = np.full((height, width, 3), 220, dtype=np.uint8)
    yy, xx = np.ogrid[:height, :width]
    rgb[(xx - 54) ** 2 + (yy - 50) ** 2 <= 4**2] = 20
    rgb[(xx - 110) ** 2 + (yy - 50) ** 2 <= 4**2] = 20
    Image.fromarray(rgb, mode="RGB").save(seq_dir / "images" / "000000.jpg", quality=98)

    lmk68 = np.full((1, 68, 3), 0.5, dtype=np.float32)
    lmk68[:, :, 2] = 1.0
    lmk68[0, 36:42, :2] = np.array(
        [[35, 50], [44, 44], [56, 44], [65, 50], [56, 56], [44, 56]], dtype=np.float32
    ) / np.array([width, height], dtype=np.float32)
    lmk68[0, 42:48, :2] = np.array(
        [[95, 50], [104, 44], [116, 44], [125, 50], [116, 56], [104, 56]], dtype=np.float32
    ) / np.array([width, height], dtype=np.float32)
    np.savez(seq_dir / "landmark2d" / "STAR.npz", face_landmark_2d=lmk68)

    n_valid = augment_star_landmarks_with_pupils(seq_dir)
    assert n_valid == 1
    with np.load(seq_dir / "landmark2d" / "STAR.npz") as out_npz:
        aug = out_npz["face_landmark_2d"]
    assert aug.shape == (1, 70, 3)
    assert float(aug[0, 68, 2]) > 0.90
    assert abs(float(aug[0, 68, 0]) * width - 54.0) < 1.5
