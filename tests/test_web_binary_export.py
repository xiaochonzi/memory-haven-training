"""Unit tests for WebGL2 FLAME binary packers (FLM1 / GVA2 / DRV1) and live web asset parity."""

from __future__ import annotations

import struct

import numpy as np

from p1_training.enums import FlameTopologyConst, OuterShellConst, WebBinaryMagic
from p1_training.export_web import (
    evaluate_wet_palpebral_aperture_weight,
    fuse_trained_apertures_with_p0_skin,
    pack_drive_track_bytes,
    pack_flame_model_bytes,
    pack_gv_avatar_bytes,
    resample_drive_track_118,
    stabilize_dynamic_drive_track,
)
from p1_training.outer_shell import OuterShellBundle
from p1_training.paths import DEFAULT_WEB_FLAME_DIR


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
    assert magic in (b"GVA1", b"GVA2")
    n_splats, nf, _ = struct.unpack("<3I", gv_bytes[4:16])
    assert nf in (
        int(FlameTopologyConst.NUM_FACES),
        int(OuterShellConst.EXTENDED_NUM_FACES),
    )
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


def test_stabilize_dynamic_drive_track_locks_translation_and_bounds_nod() -> None:
    """Neck-pivot stabilization must zero global rotation, lock translation, and bound neck nod."""
    rng = np.random.default_rng(123)
    raw = rng.normal(scale=0.35, size=(40, int(FlameTopologyConst.DRIVE_STRIDE))).astype(np.float32)
    t0 = np.array([-0.00015, 0.01487, 0.03864], dtype=np.float32)
    stab = stabilize_dynamic_drive_track(raw, t0)

    assert stab.shape == raw.shape
    np.testing.assert_allclose(stab[:, 100:103], 0.0, atol=1e-7)
    np.testing.assert_allclose(stab[:, 115:118], np.broadcast_to(t0, (40, 3)), atol=1e-6)
    assert float(np.max(np.abs(stab[:, 103:106]))) <= 0.115 + 1e-6
    assert float(np.max(np.abs(stab[:, 109:115]))) <= 0.10 + 1e-6


def test_resample_drive_track_and_aperture_fusion_rejects_skin_blotches() -> None:
    """Aperture fusion must keep trained wet-eye/teeth splats while rejecting skin blotch clones."""
    src_track = np.zeros((10, int(FlameTopologyConst.DRIVE_STRIDE)), dtype=np.float32)
    src_track[:, 106] = np.linspace(0.0, 0.18, 10, dtype=np.float32)
    up_track = resample_drive_track_118(src_track, 19)
    assert up_track.shape == (19, int(FlameTopologyConst.DRIVE_STRIDE))
    assert np.isclose(float(up_track[0, 106]), 0.0, atol=1e-6)
    assert np.isclose(float(up_track[-1, 106]), 0.18, atol=1e-6)

    le = np.array([0.033, 0.039, 0.063], dtype=np.float64)
    re = np.array([-0.033, 0.037, 0.063], dtype=np.float64)
    pts = np.array(
        [
            [0.033, 0.0378, 0.0745],  # Inside left wet palpebral slit
            [0.000, -0.0550, 0.0880],  # Chin skin (must be 0.0)
            [0.000, 0.0500, 0.0950],  # Glabella skin (must be 0.0)
        ],
        dtype=np.float64,
    )
    w_tot, w_l, w_r = evaluate_wet_palpebral_aperture_weight(pts, le, re)
    assert float(w_tot[0]) > 0.95
    assert float(w_l[0]) > 0.95 and float(w_r[0]) == 0.0
    assert float(w_tot[1]) == 0.0 and float(w_tot[2]) == 0.0

    # Build minimal 2-triangle mesh: face 0 on chin skin, face 1 inside left wet eye slit
    v_world = np.zeros((6, 3), dtype=np.float64)
    v_world[0:3] = np.array([[0.0, -0.055, 0.088], [0.004, -0.055, 0.088], [0.0, -0.051, 0.088]])
    v_world[3:6] = np.array(
        [[0.032, 0.0378, 0.0745], [0.034, 0.0378, 0.0745], [0.032, 0.0388, 0.0745]]
    )
    base_faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)

    empty_f32 = np.zeros((0, 3), dtype=np.float32)
    bundle = OuterShellBundle(
        outer_pos_up=empty_f32,
        outer_quat_up_wxyz=np.zeros((0, 4), dtype=np.float32),
        outer_scale_up=empty_f32,
        outer_opacity=np.zeros((0,), dtype=np.float32),
        outer_dc=empty_f32,
        outer_sh_rest_cm=np.zeros((0, 45), dtype=np.float32),
        outer_head_weight=np.zeros((0,), dtype=np.float32),
        outer_local_xyz=empty_f32,
        outer_local_rot_wxyz=np.zeros((0, 4), dtype=np.float32),
        outer_local_scale=empty_f32,
        outer_binding=np.zeros((0,), dtype=np.int32),
        anchor_v_shaped=np.zeros((15, 3), dtype=np.float32),
        anchor_lbs_weights=np.zeros((15, 5), dtype=np.float32),
        anchor_faces=np.zeros((5, 3), dtype=np.int32),
        active_face_indices=np.array([0, 1], dtype=np.int32),
        vertex_inner_weights=np.ones((6,), dtype=np.float32),
        neck_pivot_world=np.zeros((3,), dtype=np.float32),
        left_eye_world=le.astype(np.float32),
        right_eye_world=re.astype(np.float32),
        inner_local_xyz=np.zeros((2, 3), dtype=np.float32),
        inner_local_rot_wxyz=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (2, 1)),
        inner_local_scale=np.full((2, 3), 0.25, dtype=np.float32),
        inner_opacity=np.array([0.90, 0.85], dtype=np.float32),
        inner_dc=np.array([[0.8, 0.7, 0.6], [0.2, 0.2, 0.2]], dtype=np.float32),
        inner_sh_rest_cm=np.zeros((2, 45), dtype=np.float32),
        inner_binding=np.array([0, 1], dtype=np.int32),
        eye_region_face_mask=np.array([False, True], dtype=np.bool_),
    )

    # Trained splat 0 is a chin blotch clone (face 0); trained splat 1 is centered wet iris (face 1)
    fused_xyz, _, _, _, fused_dc, _, fused_bind = fuse_trained_apertures_with_p0_skin(
        trained_local_xyz=np.zeros((2, 3), dtype=np.float32),
        trained_local_rot_wxyz=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (2, 1)),
        trained_local_scale=np.full((2, 3), 0.25, dtype=np.float32),
        trained_opacity=np.array([0.85, 0.92], dtype=np.float32),
        trained_dc=np.array([[-1.2, -1.2, -1.2], [-0.9, -0.9, -0.9]], dtype=np.float32),
        trained_sh_rest_cm=np.zeros((2, 45), dtype=np.float32),
        trained_binding=np.array([0, 1], dtype=np.int32),
        outer_bundle=bundle,
        v_neutral_world=v_world,
        base_faces=base_faces,
    )
    assert len(fused_xyz) == 2
    # Chin face (0) must come exclusively from P0 bundle ([0.8, 0.7, 0.6]), rejecting dark blotch!
    chin_idx = np.where(fused_bind == 0)[0]
    assert len(chin_idx) == 1
    np.testing.assert_allclose(fused_dc[chin_idx[0]], [0.8, 0.7, 0.6], atol=1e-6)
