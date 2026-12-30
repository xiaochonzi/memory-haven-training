"""Unit tests for WebGL2 FLAME binary packers (FLM1 / GVA2 / DRV1) and live web asset parity."""

from __future__ import annotations

import struct

import numpy as np
from numpy.typing import NDArray

from p1_training.enums import FlameTopologyConst, OuterShellConst, WebBinaryMagic
from p1_training.export_web import (
    MAX_EXPORT_WORLD_SCALE_M,
    MAX_EYES_POSE_RAD,
    MAX_NECK_NOD_RAD,
    NEUTRAL_CALM_EXPR_BLEND,
    TARGET_STRAIGHT_GAZE_ELEV_RAD,
    calibrate_dual_axis_gaze_from_composited_eyes,
    calibrate_frontal_eyes_pose_from_trained_iris,
    derive_calm_frontal_neutral_row,
    derive_subject_frontal_eyes_pose,
    harmonize_trained_inner_with_outer_shell,
    pack_drive_track_bytes,
    pack_flame_model_bytes,
    pack_gv_avatar_bytes,
    resample_drive_track_118,
    stabilize_dynamic_drive_track,
)
from p1_training.paths import DEFAULT_WEB_FLAME_DIR
from p1_training.web_codec import expected_gva3_size


def test_pack_binary_formats_round_trip() -> None:
    """Verify FLM1, GVA2, and DRV1 binary headers and byte sizes match flameAvatar.ts."""
    nv, nf, nj, nexpr, npose = 10, 4, 5, 3, 2
    flm_bytes = pack_flame_model_bytes(
        v_shaped_fixed=np.zeros((nv, 3), dtype=np.float32),
        expr_dirs=np.zeros((nexpr, nv * 3), dtype=np.float32),
        posedirs=np.zeros((npose, nv * 3), dtype=np.float32),
        j_regressor=np.zeros((nj, nv), dtype=np.float32),
        lbs_weights=np.zeros((nv, nj), dtype=np.float32),
        parents=np.array([-1, 0, 1, 1, 1], dtype=np.int32),
        faces=np.zeros((nf, 3), dtype=np.int32),
    )
    assert flm_bytes[:4] == WebBinaryMagic.FLAME_MODEL.value.encode("ascii")
    assert struct.unpack("<6I", flm_bytes[4:28]) == (nv, nf, nj, nexpr, npose, 0)
    expected_flm_len = 28 + (nv * 3 * (1 + nexpr + npose) + nj * nv * 2 + nj + nf * 3) * 4
    assert len(flm_bytes) == expected_flm_len

    n_splats = 7
    gva_bytes = pack_gv_avatar_bytes(
        local_xyz=np.zeros((n_splats, 3), dtype=np.float32),
        local_rot_wxyz=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_splats, 1)),
        local_scale=np.ones((n_splats, 3), dtype=np.float32),
        opacity=np.full((n_splats,), 0.5, dtype=np.float32),
        dc=np.zeros((n_splats, 3), dtype=np.float32),
        sh_rest_channel_major=np.zeros((n_splats, 45), dtype=np.float32),
        binding=np.arange(n_splats, dtype=np.int32) % nf,
        num_faces=nf,
    )
    assert gva_bytes[:4] == WebBinaryMagic.GV_AVATAR_SH3.value.encode("ascii")
    assert struct.unpack("<3I", gva_bytes[4:16]) == (n_splats, nf, 0)
    assert len(gva_bytes) == 16 + n_splats * (3 + 4 + 3 + 1 + 3 + 45 + 1) * 4

    drv_arr = np.zeros((5, int(FlameTopologyConst.DRIVE_STRIDE)), dtype=np.float32)
    drv_bytes = pack_drive_track_bytes(drv_arr)
    assert drv_bytes[:4] == WebBinaryMagic.DRIVE_TRACK.value.encode("ascii")
    assert struct.unpack("<2I", drv_bytes[4:12]) == (5, int(FlameTopologyConst.DRIVE_STRIDE))
    assert len(drv_bytes) == 12 + 5 * int(FlameTopologyConst.DRIVE_STRIDE) * 4


def test_live_web_flame_binaries_match_exporter_layout() -> None:
    """Verify existing avatar-360-web/public/flame binaries match our exporter binary schema."""
    gv_path = DEFAULT_WEB_FLAME_DIR / "gv_avatar.bin"
    fm_path = DEFAULT_WEB_FLAME_DIR / "flame_model.bin"
    if not (gv_path.is_file() and fm_path.is_file()):
        return

    gv_bytes = gv_path.read_bytes()
    magic = gv_bytes[:4]
    assert magic in (b"GVA1", b"GVA2", b"GVA3")
    n_splats, nf, _ = struct.unpack("<3I", gv_bytes[4:16])
    assert nf in (
        int(FlameTopologyConst.NUM_FACES),
        int(OuterShellConst.EXTENDED_NUM_FACES),
    )
    if magic == b"GVA3":
        assert len(gv_bytes) == expected_gva3_size(n_splats)
    else:
        per_splat_floats = 60 if magic == b"GVA2" else 24
        assert len(gv_bytes) == 16 + n_splats * per_splat_floats * 4

    fm_bytes = fm_path.read_bytes()
    assert fm_bytes[:4] == b"FLM1"
    nv, nf2, nj, nexpr, npose, _ = struct.unpack("<6I", fm_bytes[4:28])
    assert nf2 == nf
    assert nv in (
        int(FlameTopologyConst.NUM_VERTS),
        int(OuterShellConst.EXTENDED_NUM_VERTS),
    )
    assert (nj, nexpr, npose) == (
        int(FlameTopologyConst.NUM_JOINTS),
        int(FlameTopologyConst.NUM_EXPR_PARAMS),
        int(FlameTopologyConst.NUM_POSE_BASIS),
    )
    assert len(fm_bytes) == 28 + (nv * 3 * (1 + nexpr + npose) + nj * nv * 2 + nj + nf2 * 3) * 4

    for name in ("drive_neutral.bin", "drive_take2.bin", "drive_take5.bin"):
        p = DEFAULT_WEB_FLAME_DIR / name
        if p.is_file():
            raw = p.read_bytes()
            assert raw[:4] == b"DRV1"
            t_count, stride = struct.unpack("<2I", raw[4:12])
            assert stride == int(FlameTopologyConst.DRIVE_STRIDE)
            assert len(raw) == 12 + t_count * stride * 4


def test_stabilize_dynamic_drive_track_locks_translation_and_centers_gaze() -> None:
    """Neck-pivot stabilization must zero global rotation, lock translation, and center gaze."""
    rng = np.random.default_rng(123)
    raw = rng.normal(scale=0.35, size=(40, int(FlameTopologyConst.DRIVE_STRIDE))).astype(np.float32)
    # Add constant camera-offset bias to eyes_pose; stabilization must remove median gaze bias
    raw[:, 109:115] += 0.25
    t0 = np.array([-0.00015, 0.01487, 0.03864], dtype=np.float32)
    stab = stabilize_dynamic_drive_track(raw, t0)

    assert stab.shape == raw.shape
    np.testing.assert_allclose(stab[:, 100:103], 0.0, atol=1e-7)
    np.testing.assert_allclose(stab[:, 115:118], np.broadcast_to(t0, (40, 3)), atol=1e-6)
    assert float(np.max(np.abs(stab[:, 103:106]))) <= MAX_NECK_NOD_RAD + 1e-6
    assert float(np.max(np.abs(stab[:, 109:115]))) <= MAX_EYES_POSE_RAD + 1e-6
    assert abs(float(np.mean(stab[:, 109]))) < 0.03


def test_resample_and_calm_frontal_neutral_derivation() -> None:
    """Resampling and neutral rest state derivation must keep jaw/eyes zeroed at rest."""
    stride = int(FlameTopologyConst.DRIVE_STRIDE)
    src_track = np.zeros((10, stride), dtype=np.float32)
    src_track[:, 106] = np.linspace(0.0, 0.18, 10, dtype=np.float32)
    up_track = resample_drive_track_118(src_track, 19)
    assert up_track.shape == (19, stride)
    assert np.isclose(float(up_track[0, 106]), 0.0, atol=1e-6)
    assert np.isclose(float(up_track[-1, 106]), 0.18, atol=1e-6)

    all_118 = np.zeros((25, stride), dtype=np.float32)
    all_118[1:, 0] = 0.6  # subtle alert baseline expr[0]
    all_118[1:, 106] = np.linspace(0.0, 0.20, 24, dtype=np.float32)
    all_118[1:, 109] = 0.06  # subject camera-facing pitch L
    all_118[1:, 112] = 0.06  # subject camera-facing pitch R
    all_118[0, 109] = 0.15  # off-gaze orbit timestep 0
    t0 = np.array([0.001, 0.014, 0.038], dtype=np.float32)
    frontal_gaze = derive_subject_frontal_eyes_pose(all_118, start_dynamic_ts=1)
    np.testing.assert_allclose(frontal_gaze, [0.06, 0.0, 0.0, 0.06, 0.0, 0.0], atol=1e-6)
    neutral = derive_calm_frontal_neutral_row(all_118, t0, start_dynamic_ts=1)
    assert neutral.shape == (1, stride)
    np.testing.assert_allclose(neutral[0, 100:109], 0.0, atol=1e-7)
    np.testing.assert_allclose(neutral[0, 109:115], frontal_gaze, atol=1e-6)
    np.testing.assert_allclose(neutral[0, 115:118], t0, atol=1e-7)
    assert np.isclose(float(neutral[0, 0]), NEUTRAL_CALM_EXPR_BLEND * 0.6, atol=1e-5)


def test_harmonize_trained_inner_preserves_central_skin_watertightness() -> None:
    """Central-face skin splats remain watertight without destructive hole-punching."""
    v_shaped = np.array(
        [
            [0.0, 0.0, 0.08],
            [0.01, 0.0, 0.08],
            [0.0, 0.01, 0.08],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    j_reg = np.zeros((5, 3), dtype=np.float32)
    j_reg[:, 0] = 1.0
    lbs = np.zeros((3, 5), dtype=np.float32)
    lbs[:, 1] = 1.0

    local_xyz = np.array([[0.0, 0.0, 0.0], [0.0, -0.25, 0.0]], dtype=np.float32)
    local_rot = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    local_scale = np.array([[0.30, 0.30, 0.30], [2.00, 0.25, 0.25]], dtype=np.float32)
    opacity = np.array([0.95, 0.99], dtype=np.float32)
    dc = np.array([[0.8, 0.5, 0.3], [0.4, 0.3, 0.2]], dtype=np.float32)
    sh_rest = np.zeros((2, 45), dtype=np.float32)
    binding = np.array([0, 0], dtype=np.int32)

    out_xyz, _, out_sc, out_op, _, _, _ = harmonize_trained_inner_with_outer_shell(
        local_xyz=local_xyz,
        local_rot_wxyz=local_rot,
        local_scale=local_scale,
        opacity=opacity,
        dc=dc,
        sh_rest_cm=sh_rest,
        binding=binding,
        v_shaped_fixed=v_shaped,
        base_faces=faces,
        j_regressor=j_reg,
        lbs_weights=lbs,
        canonical_translation=np.zeros(3, dtype=np.float32),
        outer_bundle=None,
    )
    assert len(out_xyz) == 2
    assert float(out_op[0]) > 0.90
    assert float(np.max(out_sc) * 0.01) <= MAX_EXPORT_WORLD_SCALE_M + 1e-6


def test_calibrate_frontal_eyes_pose_aligns_downward_iris_upward() -> None:
    """Downward-pitched trained irises must receive negative +X rotation to lift straight ahead."""
    v_shaped = np.array(
        [
            [0.030, 0.020, 0.020],
            [0.035, 0.020, 0.020],
            [0.030, 0.025, 0.020],
            [-0.030, 0.020, 0.020],
            [-0.025, 0.020, 0.020],
            [-0.030, 0.025, 0.020],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    j_reg = np.zeros((5, 6), dtype=np.float32)
    j_reg[3, 0] = 1.0
    j_reg[4, 3] = 1.0
    lbs = np.zeros((6, 5), dtype=np.float32)
    lbs[:3, 3] = 1.0
    lbs[3:, 4] = 1.0

    from p1_training.outer_shell import SH0_C0, compute_triangle_frames

    f_c, f_m, f_s = compute_triangle_frames(v_shaped.astype(np.float64), faces)
    r_eye = 0.013
    elev_l, elev_r = -0.075, +0.035
    p_l = v_shaped[0].astype(np.float64) + np.array(
        [0.0, r_eye * np.sin(elev_l), r_eye * np.cos(elev_l)]
    )
    p_r = v_shaped[3].astype(np.float64) + np.array(
        [0.0, r_eye * np.sin(elev_r), r_eye * np.cos(elev_r)]
    )
    lxyz_l = (f_m[0].T @ (p_l - f_c[0])) / f_s[0]
    lxyz_r = (f_m[1].T @ (p_r - f_c[1])) / f_s[1]
    local_xyz = np.vstack([np.tile(lxyz_l, (12, 1)), np.tile(lxyz_r, (12, 1))]).astype(np.float32)
    binding = np.array([0] * 12 + [1] * 12, dtype=np.int32)
    opacity = np.full(24, 0.85, dtype=np.float32)
    dark_dc = np.full((24, 3), (0.08 - 0.5) / SH0_C0, dtype=np.float32)
    fallback = np.array([0.09, 0.0, 0.0, 0.09, 0.0, 0.0], dtype=np.float32)

    pose = calibrate_frontal_eyes_pose_from_trained_iris(
        local_xyz=local_xyz,
        opacity=opacity,
        dc=dark_dc,
        binding=binding,
        v_shaped_fixed=v_shaped,
        j_regressor=j_reg,
        lbs_weights=lbs,
        base_faces=faces,
        canonical_translation=np.zeros(3, dtype=np.float32),
        fallback_eyes_pose=fallback,
    )
    np.testing.assert_allclose(pose[0], elev_l - TARGET_STRAIGHT_GAZE_ELEV_RAD, atol=1e-4)
    np.testing.assert_allclose(pose[3], elev_r - TARGET_STRAIGHT_GAZE_ELEV_RAD, atol=1e-4)
    assert pose[0] < 0.0
    assert pose[3] > 0.0


def test_calibrate_dual_axis_gaze_centers_rightward_shifted_irises() -> None:
    """Rightward-shifted binocular irises must receive negative conjugate yaw to center gaze."""
    v_shaped = np.array(
        [
            [0.032, 0.038, 0.060],
            [0.037, 0.038, 0.060],
            [0.032, 0.043, 0.060],
            [-0.032, 0.038, 0.060],
            [-0.027, 0.038, 0.060],
            [-0.032, 0.043, 0.060],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    j_reg = np.zeros((5, 6), dtype=np.float32)
    j_reg[3, 0] = 1.0
    j_reg[4, 3] = 1.0
    lbs = np.zeros((6, 5), dtype=np.float32)
    lbs[:3, 3] = 1.0
    lbs[3:, 4] = 1.0

    from p1_training.outer_shell import SH0_C0, compute_triangle_frames

    f_c, f_m, f_s = compute_triangle_frames(v_shaped.astype(np.float64), faces)
    r_eye = 0.012
    iris_az_shift_rad = np.radians(8.0)

    lxyz_rows: list[NDArray[np.float64]] = []
    bind_rows: list[int] = []
    dc_rows: list[list[float]] = []
    for face_idx, joint_pos in (
        (0, v_shaped[0].astype(np.float64)),
        (1, v_shaped[3].astype(np.float64)),
    ):
        for az_deg in range(-36, 37, 4):
            for el_deg in range(-18, 13, 4):
                az = np.radians(float(az_deg))
                el = np.radians(float(el_deg))
                pt = joint_pos + np.array(
                    [
                        r_eye * np.cos(el) * np.sin(az),
                        r_eye * np.sin(el),
                        r_eye * np.cos(el) * np.cos(az),
                    ]
                )
                lxyz = (f_m[face_idx].T @ (pt - f_c[face_idx])) / f_s[face_idx]
                is_iris = np.hypot(az - iris_az_shift_rad, el - np.radians(-6.0)) < np.radians(15.0)
                luma = 0.07 if is_iris else 0.72
                c0 = (luma - 0.5) / SH0_C0
                lxyz_rows.append(lxyz)
                bind_rows.append(face_idx)
                dc_rows.append([c0, c0, c0])

    n_splats = len(bind_rows)
    local_xyz = np.asarray(lxyz_rows, dtype=np.float32)
    binding = np.asarray(bind_rows, dtype=np.int32)
    local_scale = np.full((n_splats, 3), 0.14, dtype=np.float32)
    opacity = np.full(n_splats, 0.85, dtype=np.float32)
    dc = np.asarray(dc_rows, dtype=np.float32)
    sh_rest = np.zeros((n_splats, 45), dtype=np.float32)
    expr_dirs = np.zeros((4, 6, 3), dtype=np.float32)
    neutral_expr = np.zeros(4, dtype=np.float32)
    fallback = np.array([0.09, 0.0, 0.0, 0.09, 0.0, 0.0], dtype=np.float32)

    pose = calibrate_dual_axis_gaze_from_composited_eyes(
        local_xyz=local_xyz,
        local_scale=local_scale,
        opacity=opacity,
        dc=dc,
        sh_rest_cm=sh_rest,
        binding=binding,
        v_shaped_fixed=v_shaped,
        expr_dirs=expr_dirs,
        neutral_expr=neutral_expr,
        j_regressor=j_reg,
        lbs_weights=lbs,
        base_faces=faces,
        canonical_translation=np.zeros(3, dtype=np.float32),
        fallback_eyes_pose=fallback,
    )
    assert np.degrees(pose[1]) < -5.0
    assert np.degrees(pose[4]) < -5.0
    assert abs(np.degrees(pose[1] - pose[4])) <= 3.1
    assert np.degrees(pose[0]) <= 0.5
    assert np.degrees(pose[3]) <= 0.5
