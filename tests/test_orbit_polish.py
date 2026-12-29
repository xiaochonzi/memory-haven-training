"""Unit tests for GNM-inspired multi-view 6-DoF orbit camera refinement and exposure matching."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from p1_training.merge import OPENGL_TO_OPENCV_CAM, project_points_centered
from p1_training.orbit_polish import (
    ORBIT_CREVICE_FULL_ELEV_DEG,
    ORBIT_CREVICE_MIN_SKIN_WEIGHT,
    ORBIT_EYE_LEVEL_MAX_ELEV_DEG,
    evaluate_orbit_elevation_skin_weight,
    polish_orbit_cameras_and_exposures,
)


def _build_synthetic_face_sheet() -> tuple[
    NDArray[np.float64], NDArray[np.int32], NDArray[np.bool_], NDArray[np.float64]
]:
    """Create a curved front-facing 3D skin patch (+Z front) with rich multi-frequency texture."""
    nx, ny = 22, 22
    xs = np.linspace(-0.055, 0.055, nx, dtype=np.float64)
    ys = np.linspace(-0.055, 0.055, ny, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    gz = 0.085 - 4.2 * (gx * gx + 0.65 * gy * gy)
    verts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    faces_list: list[list[int]] = []
    for r in range(ny - 1):
        for c in range(nx - 1):
            i0 = r * nx + c
            i1 = i0 + 1
            i2 = i0 + nx
            i3 = i2 + 1
            faces_list.append([i0, i1, i2])
            faces_list.append([i1, i3, i2])
    faces = np.asarray(faces_list, dtype=np.int32)
    skin_mask = np.ones(len(faces), dtype=bool)
    head_center = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    return verts, faces, skin_mask, head_center


def _make_lookat_opengl_c2w(
    cam_pos: NDArray[np.float64], target: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Construct an OpenGL camera-to-world matrix (+X right, +Y up, -Z forward)."""
    forward_cv = target - cam_pos
    forward_cv = forward_cv / np.linalg.norm(forward_cv)
    up_world = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right_cv = np.cross(forward_cv, up_world)
    right_cv = right_cv / np.linalg.norm(right_cv)
    down_cv = np.cross(forward_cv, right_cv)
    c2w_cv = np.eye(4, dtype=np.float64)
    c2w_cv[:3, 0] = right_cv
    c2w_cv[:3, 1] = down_cv
    c2w_cv[:3, 2] = forward_cv
    c2w_cv[:3, 3] = cam_pos
    return (c2w_cv @ OPENGL_TO_OPENCV_CAM).astype(np.float64)


def _render_analytic_face_image(
    opengl_c2w_true: NDArray[np.float64],
    fovx_rad: float,
    width: int,
    height: int,
    exposure_scale: NDArray[np.float64],
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Render the synthetic curved face patch ``z(x, y)`` accurately by ray-surface intersection."""
    c2w_cv = opengl_c2w_true @ OPENGL_TO_OPENCV_CAM
    r_c2w = c2w_cv[:3, :3]
    cam_pos = c2w_cv[:3, 3]
    fx = 0.5 * float(width) / math.tan(0.5 * fovx_rad)

    uu, vv = np.meshgrid(
        np.arange(width, dtype=np.float64) + 0.5,
        np.arange(height, dtype=np.float64) + 0.5,
    )
    dirs_cam = np.stack(
        [(uu - 0.5 * width) / fx, (vv - 0.5 * height) / fx, np.ones_like(uu)], axis=-1
    )
    dirs_w = dirs_cam @ r_c2w.T

    # Fixed-point ray march onto z = 0.085 - 4.2*(x^2 + 0.65*y^2)
    t = (0.082 - cam_pos[2]) / np.where(np.abs(dirs_w[..., 2]) > 1e-6, dirs_w[..., 2], -1.0)
    for _ in range(5):
        px = cam_pos[0] + t * dirs_w[..., 0]
        py = cam_pos[1] + t * dirs_w[..., 1]
        z_surf = 0.085 - 4.2 * (px * px + 0.65 * py * py)
        t = (z_surf - cam_pos[2]) / np.where(np.abs(dirs_w[..., 2]) > 1e-6, dirs_w[..., 2], -1.0)

    px = cam_pos[0] + t * dirs_w[..., 0]
    py = cam_pos[1] + t * dirs_w[..., 1]
    hit = (t > 0.1) & (np.abs(px) <= 0.054) & (np.abs(py) <= 0.054)

    # Smooth pore/brow/lip-like multi-scale spatial texture on (px, py)
    p1 = 0.5 + 0.5 * np.sin(px * 145.0) * np.cos(py * 135.0)
    p2 = np.exp(-(((px - 0.012) / 0.014) ** 2 + ((py + 0.010) / 0.009) ** 2))
    p3 = 0.5 + 0.5 * np.cos((px + 0.7 * py) * 260.0)
    base_r = 0.62 + 0.14 * p1 - 0.18 * p2 + 0.06 * p3
    base_g = 0.49 + 0.12 * p1 - 0.15 * p2 + 0.05 * p3
    base_b = 0.42 + 0.10 * p1 - 0.12 * p2 + 0.05 * p3
    fg_rgb = np.stack([base_r, base_g, base_b], axis=-1) * exposure_scale[None, None, :]

    img = np.ones((height, width, 3), dtype=np.float64)
    img[hit] = np.clip(fg_rgb[hit], 0.0, 1.0)
    mask_u8 = np.where(hit, 255, 0).astype(np.uint8)
    img_u8 = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)
    return img_u8, mask_u8


def test_elevation_skin_weight_prioritizes_eye_level_over_crevice_rings() -> None:
    """Eye-level views receive weight 1.0 while steep overhead/low-angle rings taper smoothly."""
    assert evaluate_orbit_elevation_skin_weight(0.0) == 1.0
    assert evaluate_orbit_elevation_skin_weight(-ORBIT_EYE_LEVEL_MAX_ELEV_DEG) == 1.0
    mid = evaluate_orbit_elevation_skin_weight(
        0.5 * (ORBIT_EYE_LEVEL_MAX_ELEV_DEG + ORBIT_CREVICE_FULL_ELEV_DEG)
    )
    assert ORBIT_CREVICE_MIN_SKIN_WEIGHT < mid < 1.0
    assert (
        abs(
            evaluate_orbit_elevation_skin_weight(ORBIT_CREVICE_FULL_ELEV_DEG + 5.0)
            - ORBIT_CREVICE_MIN_SKIN_WEIGHT
        )
        < 1e-9
    )


def test_polish_orbit_recovers_subpixel_6dof_alignment_and_exposure_gain() -> None:
    """Gauss-Newton 6-DoF refinement eliminates ~5px camera drift and 8% exposure drop."""
    verts, faces, skin_mask, head_center = _build_synthetic_face_sheet()
    width, height = 360, 360
    fovx = 0.42

    c2w_front_true = _make_lookat_opengl_c2w(
        np.array([0.0, 0.0, 0.56], dtype=np.float64),
        np.array([0.0, 0.0, 0.08], dtype=np.float64),
    )
    c2w_side_true = _make_lookat_opengl_c2w(
        np.array([0.11, 0.01, 0.55], dtype=np.float64),
        np.array([0.0, 0.0, 0.08], dtype=np.float64),
    )

    img0, m0 = _render_analytic_face_image(
        c2w_front_true, fovx, width, height, np.array([1.0, 1.0, 1.0], dtype=np.float64)
    )
    true_atten = np.array([0.92, 0.94, 0.91], dtype=np.float64)
    img1, m1 = _render_analytic_face_image(c2w_side_true, fovx, width, height, true_atten)

    # Inject realistic ~4-5px COLMAP camera drift (+1.5mm translation + 0.45 deg rotation) on view 1
    c2w_cv_true = c2w_side_true @ OPENGL_TO_OPENCV_CAM
    w2c_true = np.linalg.inv(c2w_cv_true)
    d_rot_err = Rotation.from_rotvec(np.radians([0.28, -0.35, 0.12])).as_matrix()
    d_tr_err = np.array([0.0013, -0.0010, 0.0006], dtype=np.float64)
    w2c_noisy = np.eye(4, dtype=np.float64)
    w2c_noisy[:3, :3] = d_rot_err @ w2c_true[:3, :3]
    w2c_noisy[:3, 3] = (d_rot_err @ w2c_true[:3, 3]) + d_tr_err
    c2w_side_noisy = np.linalg.inv(w2c_noisy) @ OPENGL_TO_OPENCV_CAM

    u_true, v_true, _, _ = project_points_centered(verts, c2w_side_true, fovx, width, height)
    u_init, v_init, _, _ = project_points_centered(verts, c2w_side_noisy, fovx, width, height)
    err_px_init = float(np.median(np.hypot(u_init - u_true, v_init - v_true)))
    assert err_px_init > 2.5

    refined_c2ws, gains, telems, summary = polish_orbit_cameras_and_exposures(
        images_rgb_u8=[img0, img1],
        fg_masks_u8=[m0, m1],
        opengl_c2ws=[c2w_front_true, c2w_side_noisy],
        fovxs_rad=[fovx, fovx],
        verts_world=verts,
        faces=faces,
        skin_face_mask=skin_mask,
        head_center_world=head_center,
    )

    assert summary.anchor_frame_index == 0
    assert summary.refined_views == 1
    assert summary.mean_err_after < summary.mean_err_before * 0.55

    # Anchor view is strictly untouched
    np.testing.assert_allclose(refined_c2ws[0], c2w_front_true, atol=1e-12)
    np.testing.assert_allclose(gains[0], np.ones(3, dtype=np.float32), atol=1e-6)

    # View 1 reprojection error drops from ~4px down to sub-pixel (< 0.75px)!
    u_ref, v_ref, _, _ = project_points_centered(verts, refined_c2ws[1], fovx, width, height)
    err_px_after = float(np.median(np.hypot(u_ref - u_true, v_ref - v_true)))
    assert err_px_after < 0.75, (
        f"Expected sub-pixel recovery, got {err_px_init:.2f} -> {err_px_after:.2f} px"
    )

    # Exposure gain recovers 1 / true_atten within 2%
    expected_gain = 1.0 / true_atten
    np.testing.assert_allclose(gains[1], expected_gain, rtol=0.025)
    assert telems[1].is_eye_level is True
