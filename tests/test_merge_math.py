"""Unit tests for Umeyama alignment, FLAME root-joint pivot transform, and white compositing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from p1_training.merge import (
    align_dynamic_frame_ray_depth_rigid,
    calibrate_take_eyelid_expression_baseline,
    composite_over_white,
    compute_umeyama_similarity,
    convert_orbit_c2w_to_upright_world,
    project_points_centered,
    recenter_image_to_principal_point,
    resolve_orbit_to_upright_canonical_transform,
    solve_rigid_kabsch,
    transform_flame_pose_to_orbit,
)


def test_umeyama_recovers_exact_similarity_transform() -> None:
    """Verify Umeyama recovers known scale, rotation, and translation to machine precision."""
    rng = np.random.default_rng(42)
    src = rng.normal(size=(500, 3)).astype(np.float64)
    gt_scale = 0.975
    gt_rot = Rotation.from_euler("xyz", [3.5, -2.0, 1.2], degrees=True).as_matrix()
    gt_trans = np.array([0.0022, 0.0395, 0.0978], dtype=np.float64)
    dst = gt_scale * (src @ gt_rot.T) + gt_trans

    scale, rot, trans = compute_umeyama_similarity(src, dst)
    assert abs(scale - gt_scale) < 1e-10
    np.testing.assert_allclose(rot, gt_rot, atol=1e-10)
    np.testing.assert_allclose(trans, gt_trans, atol=1e-10)


def test_transform_flame_pose_to_orbit_matches_vertex_similarity() -> None:
    """Verify root-joint pivot formula ``(sR - I) J0 + s(R t) + t_align`` aligns posed vertices."""
    rng = np.random.default_rng(7)
    j0 = np.array([-0.0016, -0.1460, -0.0824], dtype=np.float64)
    v_rest = rng.normal(scale=0.1, size=(64, 3)).astype(np.float64)

    rot_v = np.array([0.03, -0.02, 0.01], dtype=np.float64)
    trans_v = np.array([0.004, 0.08, 0.02], dtype=np.float64)
    r_v = Rotation.from_rotvec(rot_v).as_matrix()

    # Rigid global FLAME motion about root joint J0: v_vhap = R_v (v_rest - J0) + J0 + trans_v
    v_vhap = (v_rest - j0) @ r_v.T + j0 + trans_v

    # For scale=1 rigid alignment, transformed pose maps v_rest identically to R_align @ v_vhap + t
    rot_align = Rotation.from_euler("xyz", [4.0, -1.5, 0.8], degrees=True).as_matrix()
    trans_align = np.array([-0.005, 0.02, 0.04], dtype=np.float64)
    c2w_vhap = np.eye(4, dtype=np.float64)
    c2w_vhap[:3, 3] = np.array([0.0, 0.0, 1.0])

    new_rot, new_trans, new_c2w = transform_flame_pose_to_orbit(
        rot_vec=rot_v,
        trans_vec=trans_v,
        c2w_mat=c2w_vhap,
        scale=1.0,
        rot_align=rot_align,
        trans_align=trans_align,
        root_joint_j0=j0,
    )

    r_new = Rotation.from_rotvec(new_rot.astype(np.float64)).as_matrix()
    v_orbit_from_pose = (v_rest - j0) @ r_new.T + j0 + new_trans.astype(np.float64)
    v_orbit_expected = v_vhap @ rot_align.T + trans_align
    np.testing.assert_allclose(v_orbit_from_pose, v_orbit_expected, atol=1e-6)
    np.testing.assert_allclose(
        new_c2w[:3, 3], rot_align @ c2w_vhap[:3, 3] + trans_align, atol=1e-10
    )


def test_composite_over_white_rgba_and_rgb_mask(tmp_path: Path) -> None:
    """Verify white-background compositing for both RGBA and RGB + external mask inputs."""
    rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    rgba[:, :, :3] = [100, 50, 0]
    rgba[0:2, :, 3] = 255
    rgba[2:4, :, 3] = 0
    out_rgba = np.asarray(composite_over_white(Image.fromarray(rgba, mode="RGBA")))
    np.testing.assert_array_equal(out_rgba[0, 0], [100, 50, 0])
    np.testing.assert_array_equal(out_rgba[3, 0], [255, 255, 255])

    rgb = np.full((4, 4, 3), [100, 50, 0], dtype=np.uint8)
    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[0:2, :] = 255
    mask_path = tmp_path / "mask.png"
    Image.fromarray(mask, mode="L").save(mask_path)
    out_rgb = np.asarray(composite_over_white(Image.fromarray(rgb, mode="RGB"), mask_path))
    np.testing.assert_array_equal(out_rgb[0, 0], [100, 50, 0])
    np.testing.assert_array_equal(out_rgb[3, 0], [255, 255, 255])


def test_convert_orbit_c2w_to_upright_world_restores_upright_projection() -> None:
    """Legacy Stage-F orbit c2w (COLMAP world) must be flipped into upright FLAME world."""
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    # Upright world camera at +Z looking toward origin (OpenGL axes right/up/back = X/Y/Z).
    upright_stored = np.eye(4, dtype=np.float64)
    upright_stored[:3, 3] = [0.0, 0.0, 0.5]
    legacy_stored = flip @ upright_stored

    fixed = convert_orbit_c2w_to_upright_world(legacy_stored)
    np.testing.assert_allclose(fixed, upright_stored, atol=1e-12)

    # GaussianAvatars reader flips camera axes 1:3 again to OpenCV right/down/forward.
    gv_c2w = fixed.copy()
    gv_c2w[:3, 1:3] *= -1.0
    w2c = np.linalg.inv(gv_c2w)
    p_cam = w2c[:3, :3] @ np.array([0.0, 0.1, 0.0]) + w2c[:3, 3]
    assert p_cam[2] > 0.0
    assert p_cam[1] < 0.0  # upright +Y point lands above image center


def test_resolve_orbit_to_upright_canonical_transform_recovers_yaw_and_translation(
    tmp_path: Path,
) -> None:
    """Procrustes solver on face_rois.json must recover Stage-E yaw canonicalization + YZ flip."""
    import json

    rng = np.random.default_rng(19)
    lm_raw_col = rng.normal(scale=0.06, size=(58, 3)).astype(np.float64)
    yaw_rad = np.radians(-34.9)
    rot_yaw = Rotation.from_euler("y", yaw_rad).as_matrix()
    flip_yz3 = np.diag([1.0, -1.0, -1.0])
    gt_rot = rot_yaw @ flip_yz3
    gt_trans = np.array([-0.0034, 0.0, -0.0118], dtype=np.float64)

    lm_can_up = lm_raw_col @ gt_rot.T + gt_trans
    lm_can_col = lm_can_up * np.array([1.0, -1.0, -1.0])
    (tmp_path / "face_rois.json").write_text(
        json.dumps(
            {
                "landmarks_3d_colmap": lm_raw_col.tolist(),
                "landmarks_3d_canonical_colmap": lm_can_col.tolist(),
            }
        ),
        encoding="utf-8",
    )

    mat = resolve_orbit_to_upright_canonical_transform(tmp_path)
    np.testing.assert_allclose(mat[:3, :3], gt_rot, atol=1e-10)
    np.testing.assert_allclose(mat[:3, 3], gt_trans, atol=1e-10)

    # Fallback when face_rois.json is absent
    empty_dir = tmp_path / "no_roi"
    empty_dir.mkdir()
    np.testing.assert_allclose(
        resolve_orbit_to_upright_canonical_transform(empty_dir),
        np.diag([1.0, -1.0, -1.0, 1.0]),
        atol=1e-12,
    )


def test_recenter_image_to_principal_point_shifts_feature_to_centered_ray() -> None:
    """Feature at (cx + dx, cy + dy) must move to (W/2 + dx, H/2 + dy) after recentering."""
    width, height = 100, 120
    cx, cy = 47.0, 68.0
    dx, dy = 10, -15
    arr = np.zeros((height, width), dtype=np.uint8)
    src_x = int(cx) + dx
    src_y = int(cy) + dy
    arr[src_y - 1 : src_y + 2, src_x - 1 : src_x + 2] = 255

    recentered = np.asarray(
        recenter_image_to_principal_point(Image.fromarray(arr, mode="L"), cx, cy, is_mask=True)
    )
    dst_x = width // 2 + dx
    dst_y = height // 2 + dy
    assert int(recentered[dst_y, dst_x]) >= 250
    assert int(recentered[src_y, src_x]) == 0


def test_align_dynamic_frame_ray_depth_rigid_preserves_exact_2d_projection() -> None:
    """Ray-depth scale=1 rigid alignment must preserve 0.000px 2D projection even when alpha!=1."""
    rng = np.random.default_rng(314)
    n_verts = 80
    fit_idx = np.arange(n_verts)
    fit_w = np.ones(n_verts, dtype=np.float64)

    # Orbit-shaped unrotated local mesh (scale = 1.0)
    j0_t = np.array([-0.001, 0.005, -0.014], dtype=np.float64)
    v_orbit_local = rng.uniform(-0.05, 0.05, size=(n_verts, 3)).astype(np.float64)

    # VHAP tracked take mesh has slightly larger metric scale (1 / 0.968) + arbitrary global pose
    ray_alpha = 0.968
    v_take_local = v_orbit_local / ray_alpha
    r_vhap = Rotation.from_euler("xyz", [-8.0, 5.5, -2.0], degrees=True).as_matrix()
    t_vhap = np.array([0.012, -0.025, 0.040], dtype=np.float64)
    v_vhap_world = (v_take_local @ r_vhap.T) + t_vhap

    c2w_vhap_gl = np.eye(4, dtype=np.float64)
    c2w_vhap_gl[:3, 3] = [0.01, -0.02, 1.15]

    c2w_orbit_gl = np.eye(4, dtype=np.float64)
    c2w_orbit_gl[:3, :3] = Rotation.from_euler("y", 4.0, degrees=True).as_matrix()
    c2w_orbit_gl[:3, 3] = [-0.03, 0.01, 1.10]

    new_rot, new_trans = align_dynamic_frame_ray_depth_rigid(
        verts_vhap_world=v_vhap_world,
        c2w_vhap_gl=c2w_vhap_gl,
        c2w_orbit_gl=c2w_orbit_gl,
        verts_orbit_local=v_orbit_local,
        root_joint_j0_t=j0_t,
        ray_depth_scale=ray_alpha,
        fit_indices=fit_idx,
        fit_weights=fit_w,
    )

    r0_new = Rotation.from_rotvec(new_rot.astype(np.float64)).as_matrix()
    v_orbit_posed = ((v_orbit_local - j0_t) @ r0_new.T) + j0_t + new_trans.astype(np.float64)

    # Verify rigid unit-scale preservation on orbit mesh AND 0.00px 2D projection match vs VHAP!
    d_orig = np.linalg.norm(v_orbit_local[1:] - v_orbit_local[0], axis=1)
    d_posed = np.linalg.norm(v_orbit_posed[1:] - v_orbit_posed[0], axis=1)
    np.testing.assert_allclose(d_posed, d_orig, atol=1e-6)

    u_vhap, v_vhap, _, _ = project_points_centered(v_vhap_world, c2w_vhap_gl, 0.52, 1080, 1920)
    u_orb, v_orb, _, _ = project_points_centered(v_orbit_posed, c2w_orbit_gl, 0.52, 1080, 1920)
    np.testing.assert_allclose(u_orb, u_vhap, atol=1e-3)
    np.testing.assert_allclose(v_orb, v_vhap, atol=1e-3)

    r_kab, t_kab = solve_rigid_kabsch(v_orbit_local, v_orbit_posed, weights=fit_w)
    assert abs(float(np.linalg.det(r_kab)) - 1.0) < 1e-10
    assert np.isfinite(t_kab).all()


def test_calibrate_take_eyelid_expression_baseline_lifts_resting_droop_preserving_blinks() -> None:
    """Eyelid expression calibration removes constant droop while keeping blinks & lips intact."""
    rng = np.random.default_rng(7)
    n_expr, n_verts, n_frames = 100, 40, 60
    expr_dirs = rng.normal(0.0, 0.00005, size=(n_expr, n_verts, 3))
    upper_el = np.arange(0, 8, dtype=np.intp)
    lip_vids = np.arange(8, 20, dtype=np.intp)
    expr_dirs[4, upper_el, 1] = 0.0020
    expr_dirs[4, lip_vids, :] = 0.0
    expr_dirs[0, upper_el, :] = 0.0
    expr_dirs[0, lip_vids, 1] = 0.0030
    expr_dirs[1:4, lip_vids, :] = rng.normal(0.0, 0.0015, size=(3, len(lip_vids), 3))

    expr_arr = np.zeros((n_frames, n_expr), dtype=np.float32)
    expr_arr[:, 4] = -1.0
    expr_arr[:6, 4] = -2.0
    expr_arr[:, 0] = np.linspace(-1.0, 1.0, n_frames, dtype=np.float32)

    cal, lifted_mm = calibrate_take_eyelid_expression_baseline(
        expr_arr=expr_arr,
        expr_dirs=expr_dirs,
        upper_eyelid_vids=upper_el,
        lip_vids=lip_vids,
    )
    assert lifted_mm > 1.5
    u_lid = expr_dirs[:, upper_el, 1].mean(axis=1)
    dy_after = (cal.astype(np.float64) @ u_lid) * 1000.0
    assert abs(float(np.percentile(dy_after, 75.0))) < 1e-3
    assert float(np.mean(dy_after[:6])) < -1.5
    lip_diff = np.tensordot(cal - expr_arr, expr_dirs[:, lip_vids, :], axes=1)
    assert float(np.max(np.abs(lip_diff))) * 1000.0 < 0.05
