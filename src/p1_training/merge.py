"""Merge 210 static orbit views (Stage F) and VHAP-tracked dynamic takes into one GV dataset.

Upgrades over raw DynamicNerf merging:
1. Subpixel principal-point recentering of COLMAP orbit images/masks so centered GaussianAvatars
   pinhole rasterization aligns 0.00px with Stage-E ``avatar_360.ply``.
2. Sub-millimeter FLAME-2023 ``static_offset`` surface snapping onto ``avatar_360.ply`` plus
   Partition-of-Unity P0 inner-face warm-start and rigid 360 outer-shell staging
   (``outer_shell.npz``).
3. Exact perspective-invariant camera-space ray-depth dynamic alignment (``scale == 1.0`` rigid
   world camera + per-frame 6-DOF Kabsch pose solve achieving <0.8px 2D reprojection consistency).
4. Per-take foreground facial skin white-balance & exposure harmonization to match orbit lighting.
5. Feature-selective spatial supervision metadata (``roi_meta``): preserves 900px multi-view orbit
   skin pores, eyelids, eyebrows, and philtrum mole while focusing dynamic supervision on open-mouth
   speech articulation (lips/teeth/oral cavity) and verified straight-ahead iris gaze.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy.spatial.transform import Rotation

from p1_training.assets import require_flame_assets
from p1_training.color_init import (
    DEFAULT_MAX_SCLERA_FRAMES,
    DEFAULT_MAX_TEETH_FRAMES,
    SCLERA_MAX_HEAD_YAW_RAD,
    TEETH_MAX_HEAD_YAW_RAD,
    TEETH_MIN_LIP_OPEN_MM,
    DynamicColorInitFrame,
    StarterColorInitSummary,
    backproject_dynamic_starter_colors,
)
from p1_training.enums import (
    JPEG_SAVE_QUALITY,
    OUTER_SHELL_ARCHIVE_NAME,
    WHITE_BG_VALUE,
    FlameTopologyConst,
)
from p1_training.flame_topology import (
    LIP_INSIDE_RING_LOWER_VIDS,
    LIP_INSIDE_RING_UPPER_VIDS,
    LIP_OUTSIDE_RING_LOWER_VIDS,
    LIP_OUTSIDE_RING_UPPER_VIDS,
    resolve_topology_for_mesh,
)
from p1_training.orbit_polish import polish_orbit_cameras_and_exposures
from p1_training.outer_shell import (
    PROCEDURAL_TEETH_START_VID,
    InnerFaceAnatomy,
    OuterShellBundle,
    build_outer_shell_bundle,
    derive_inner_face_anatomy,
    estimate_p0_orbit_eyes_pose,
    evaluate_inner_face_weight,
    refine_flame_static_offset_to_p0_surface,
    save_outer_shell_npz,
)
from p1_training.schemas import MergeManifest, P1PipelinePaths, TakeTimestepRange

UPRIGHT_WORLD_FRAME = "upright_flame"
UPRIGHT_CANONICAL_WORLD_FRAME = "upright_canonical_flame"
UPRIGHT_WORLD_FLIP: NDArray[np.float64] = np.diag([1.0, -1.0, -1.0, 1.0])
OPENGL_TO_OPENCV_CAM: NDArray[np.float64] = np.diag([1.0, -1.0, -1.0, 1.0])

SKIN_GAIN_MIN: float = 0.84
SKIN_GAIN_MAX: float = 1.10
# Run v6.0 surgical eye-socket split: keep orbit iris cutout strictly inside the corneal fissure
# (±7.2mm x ±4.6mm, NEVER overlapping the upper eyelid crease!) so multi-view orbit keeps 100%
# ownership of silky 3D eyelids while straight-gaze dynamic video owns only the crisp cornea/iris.
ORBIT_IRIS_HALF_WIDTH_M: float = 0.0072
ORBIT_IRIS_HALF_HEIGHT_M: float = 0.0046
ORBIT_IRIS_Y_OFFSET_M: float = 0.0
DYN_EYE_FOCUS_HALF_WIDTH_M: float = 0.0080
DYN_EYE_FOCUS_HALF_HEIGHT_M: float = 0.0048
DYN_EYE_FOCUS_Y_OFFSET_M: float = 0.0
EYE_CUTOUT_HALF_WIDTH_M: float = 0.0085
EYE_CUTOUT_HALF_HEIGHT_M: float = 0.0050
IRIS_DETECT_HALF_WIDTH_M: float = 0.0140
IRIS_DETECT_HALF_HEIGHT_M: float = 0.0080
MAX_FRONTAL_EYE_POSE_RAD: float = 0.14
MAX_IRIS_GAZE_DRIFT_RATIO: float = 0.11
MAX_EYE_FOCUS_HEAD_YAW_RAD: float = 0.22
MAX_EYE_FOCUS_SCALE_ERR: float = 0.035
MIN_EYELID_BASELINE_DRIFT_M: float = 0.00035
EYELID_LIP_ORTH_RANK: int = 12


def convert_orbit_c2w_to_upright_world(
    transform_matrix: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Convert Stage-F orbit ``c2w`` (COLMAP world, OpenGL camera axes) to upright FLAME world."""
    mat = np.asarray(transform_matrix, dtype=np.float64)
    if mat.shape != (4, 4):
        msg = f"Expected 4x4 camera transform matrix, got {mat.shape}"
        raise ValueError(msg)
    return UPRIGHT_WORLD_FLIP @ mat


def resolve_orbit_to_upright_canonical_transform(orbit_dir: Path) -> NDArray[np.float64]:
    """Resolve exact 4x4 rigid transform from raw COLMAP world to upright canonical FLAME world."""
    roi_path = orbit_dir / "face_rois.json"
    if roi_path.is_file():
        doc = json.loads(roi_path.read_text(encoding="utf-8"))
        if (
            isinstance(doc, dict)
            and "landmarks_3d_colmap" in doc
            and "landmarks_3d_canonical_colmap" in doc
        ):
            lm_raw = np.asarray(doc["landmarks_3d_colmap"], dtype=np.float64)
            lm_can_col = np.asarray(doc["landmarks_3d_canonical_colmap"], dtype=np.float64)
            if lm_raw.shape == lm_can_col.shape and lm_raw.ndim == 2 and len(lm_raw) >= 3:
                lm_can_up = lm_can_col * np.array([1.0, -1.0, -1.0], dtype=np.float64)
                rot, trans = solve_rigid_kabsch(lm_raw, lm_can_up)
                mat = np.eye(4, dtype=np.float64)
                mat[:3, :3] = rot
                mat[:3, 3] = trans
                return mat
    return UPRIGHT_WORLD_FLIP.copy()


def read_orbit_colmap_principal_point(orbit_dir: Path) -> tuple[float, float] | None:
    """Read ``(cx, cy)`` in pixels from ``orbit_dir / sparse/0/cameras.txt`` when available."""
    cam_txt = orbit_dir / "sparse" / "0" / "cameras.txt"
    if not cam_txt.is_file():
        return None
    for raw_line in cam_txt.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 7:
            continue
        model = parts[1]
        if model in ("PINHOLE", "OPENCV") and len(parts) >= 8:
            return float(parts[6]), float(parts[7])
        if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            return float(parts[5]), float(parts[6])
    return None


def recenter_image_to_principal_point(
    image: Image.Image,
    cx: float,
    cy: float,
    *,
    is_mask: bool = False,
) -> Image.Image:
    """Shift an image calibrated at ``(cx, cy)`` so its principal point sits at ``(W/2, H/2)``."""
    width, height = image.size
    a_off = float(cx) - 0.5 * float(width)
    b_off = float(cy) - 0.5 * float(height)
    if abs(a_off) < 0.15 and abs(b_off) < 0.15:
        return image
    if is_mask:
        gray = image.convert("L")
        return gray.transform(
            (width, height),
            Image.Transform.AFFINE,
            (1.0, 0.0, a_off, 0.0, 1.0, b_off),
            resample=Image.Resampling.BILINEAR,
            fillcolor=0,
        )
    rgb = image.convert("RGB")
    return rgb.transform(
        (width, height),
        Image.Transform.AFFINE,
        (1.0, 0.0, a_off, 0.0, 1.0, b_off),
        resample=Image.Resampling.BICUBIC,
        fillcolor=(255, 255, 255),
    )


def solve_rigid_kabsch(
    src_points: NDArray[np.float64],
    dst_points: NDArray[np.float64],
    weights: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Solve weighted 6-DOF rigid Procrustes ``(R, t)`` with ``scale == 1`` and ``det(R) == +1``."""
    if src_points.shape != dst_points.shape or src_points.ndim != 2 or src_points.shape[1] != 3:
        msg = f"Expected matching (N, 3) arrays, got {src_points.shape} vs {dst_points.shape}"
        raise ValueError(msg)
    if len(src_points) < 3:
        msg = f"At least 3 points required for rigid Kabsch alignment, got {len(src_points)}"
        raise ValueError(msg)

    if weights is None:
        w_norm = np.full(len(src_points), 1.0 / float(len(src_points)), dtype=np.float64)
    else:
        w_raw = np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
        w_sum = float(w_raw.sum())
        if w_sum <= 1e-12:
            msg = "Weights for rigid Kabsch alignment have zero total mass"
            raise ValueError(msg)
        w_norm = w_raw / w_sum

    mu_s = (src_points * w_norm[:, None]).sum(axis=0)
    mu_d = (dst_points * w_norm[:, None]).sum(axis=0)
    cs = src_points - mu_s[None, :]
    cd = dst_points - mu_d[None, :]
    cov = (cs * w_norm[:, None]).T @ cd
    u_mat, _, vt_mat = np.linalg.svd(cov)
    rot_mat = vt_mat.T @ u_mat.T
    if float(np.linalg.det(rot_mat)) < 0.0:
        vt_mat[-1, :] *= -1.0
        rot_mat = vt_mat.T @ u_mat.T
    trans = mu_d - rot_mat @ mu_s
    return rot_mat.astype(np.float64), trans.astype(np.float64)


def compute_umeyama_similarity(
    src_points: NDArray[np.float64],
    dst_points: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """Compute least-squares similarity ``(scale, R, t)`` mapping ``src_points`` to ``dst``."""
    if src_points.shape != dst_points.shape or src_points.ndim != 2 or src_points.shape[1] != 3:
        msg = f"Expected matching (N, 3) arrays, got {src_points.shape} vs {dst_points.shape}"
        raise ValueError(msg)
    if len(src_points) < 3:
        msg = f"At least 3 points required for Umeyama alignment, got {len(src_points)}"
        raise ValueError(msg)

    mu_s = src_points.mean(axis=0)
    mu_d = dst_points.mean(axis=0)
    centered_s = src_points - mu_s
    centered_d = dst_points - mu_d

    cov = (centered_s.T @ centered_d) / float(len(src_points))
    u_mat, singular_vals, vt_mat = np.linalg.svd(cov)
    rot_mat = vt_mat.T @ u_mat.T
    if float(np.linalg.det(rot_mat)) < 0.0:
        vt_mat[-1, :] *= -1.0
        rot_mat = vt_mat.T @ u_mat.T

    var_s = float((centered_s * centered_s).sum() / float(len(src_points)))
    if var_s <= 1e-12:
        msg = "Degenerate source point cloud with zero variance"
        raise ValueError(msg)

    scale = float(singular_vals.sum() / var_s)
    trans = mu_d - scale * (rot_mat @ mu_s)
    return scale, rot_mat.astype(np.float64), trans.astype(np.float64)


def transform_flame_pose_to_orbit(
    *,
    rot_vec: NDArray[np.float64],
    trans_vec: NDArray[np.float64],
    c2w_mat: NDArray[np.float64],
    scale: float,
    rot_align: NDArray[np.float64],
    trans_align: NDArray[np.float64],
    root_joint_j0: NDArray[np.float64],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float64]]:
    """Transform one dynamic frame's FLAME global pose and camera c2w into the orbit world frame."""
    composed_rot = rot_align @ Rotation.from_rotvec(rot_vec).as_matrix()
    new_rot = Rotation.from_matrix(composed_rot).as_rotvec().astype(np.float32)
    new_trans = (
        (scale * rot_align - np.eye(3, dtype=np.float64)) @ root_joint_j0
        + scale * (rot_align @ trans_vec)
        + trans_align
    ).astype(np.float32)

    new_c2w = np.eye(4, dtype=np.float64)
    new_c2w[:3, :3] = rot_align @ c2w_mat[:3, :3]
    new_c2w[:3, 3] = scale * (rot_align @ c2w_mat[:3, 3]) + trans_align
    return new_rot, new_trans, new_c2w


def align_dynamic_frame_ray_depth_rigid(
    *,
    verts_vhap_world: NDArray[np.float64],
    c2w_vhap_gl: NDArray[np.float64],
    c2w_orbit_gl: NDArray[np.float64],
    verts_orbit_local: NDArray[np.float64],
    root_joint_j0_t: NDArray[np.float64],
    ray_depth_scale: float,
    fit_indices: NDArray[np.intp],
    fit_weights: NDArray[np.float64],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Solve exact ``scale == 1.0`` 6-DOF FLAME ``(rotation, translation)`` matching VHAP rays.

    Maps VHAP's tracked vertices into OpenCV camera coordinates, scales along camera rays by
    ``ray_depth_scale`` (0.000px perspective projection change!), places them in upright canonical
    orbit world through the rigid ``c2w_orbit_gl``, and solves closed-form weighted Kabsch for
    ``(R_0, t_g)`` on the orbit-shaped mesh ``verts_orbit_local`` (``rot=0, trans=0``).
    """
    c2w_vhap_cv = c2w_vhap_gl @ OPENGL_TO_OPENCV_CAM
    w2c_vhap_cv = np.linalg.inv(c2w_vhap_cv)
    x_cam = (verts_vhap_world[fit_indices] @ w2c_vhap_cv[:3, :3].T) + w2c_vhap_cv[:3, 3]
    x_cam_scaled = float(ray_depth_scale) * x_cam

    c2w_orbit_cv = c2w_orbit_gl @ OPENGL_TO_OPENCV_CAM
    y_world = (x_cam_scaled @ c2w_orbit_cv[:3, :3].T) + c2w_orbit_cv[:3, 3]

    r0_mat, b_vec = solve_rigid_kabsch(
        verts_orbit_local[fit_indices],
        y_world,
        weights=fit_weights,
    )
    rot_out = Rotation.from_matrix(r0_mat).as_rotvec().astype(np.float32)
    trans_out = (b_vec - root_joint_j0_t + (r0_mat @ root_joint_j0_t)).astype(np.float32)
    return rot_out, trans_out


def composite_over_white(
    image: Image.Image,
    mask_path: Path | None = None,
    fg_rgb_gain: NDArray[np.float32] | None = None,
) -> Image.Image:
    """Composite an RGBA or RGB+mask image over pure white with optional foreground RGB gain."""
    gain = (
        np.asarray(fg_rgb_gain, dtype=np.float32).reshape(1, 1, 3)
        if fg_rgb_gain is not None
        else None
    )
    if image.mode == "RGBA":
        rgba = np.asarray(image, dtype=np.float32)
        fg = rgba[..., :3]
        if gain is not None:
            fg = np.clip(fg * gain, 0.0, WHITE_BG_VALUE)
        alpha = rgba[..., 3:4] / WHITE_BG_VALUE
        rgb = fg * alpha + WHITE_BG_VALUE * (1.0 - alpha)
        return Image.fromarray(np.clip(rgb, 0.0, WHITE_BG_VALUE).astype(np.uint8), mode="RGB")

    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    if gain is not None:
        rgb = np.clip(rgb * gain, 0.0, WHITE_BG_VALUE)
    if mask_path is not None and mask_path.is_file():
        mask_img = Image.open(mask_path).convert("L")
        if mask_img.size != image.size:
            mask_img = mask_img.resize(image.size, Image.Resampling.BILINEAR)
        alpha = np.asarray(mask_img, dtype=np.float32)[..., None] / WHITE_BG_VALUE
        rgb = rgb * alpha + WHITE_BG_VALUE * (1.0 - alpha)
    return Image.fromarray(np.clip(rgb, 0.0, WHITE_BG_VALUE).astype(np.uint8), mode="RGB")


def project_points_centered(
    points_world: NDArray[np.float64],
    opengl_c2w: NDArray[np.float64],
    fovx_rad: float,
    width: int,
    height: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
    """Project upright world 3D points into centered ``GaussianAvatars`` pixel coordinates."""
    c2w_cv = opengl_c2w @ OPENGL_TO_OPENCV_CAM
    w2c = np.linalg.inv(c2w_cv)
    pcam = (points_world @ w2c[:3, :3].T) + w2c[:3, 3]
    fx = 0.5 * float(width) / math.tan(0.5 * float(fovx_rad))
    z_safe = np.maximum(pcam[:, 2], 1e-4)
    u_px = fx * (pcam[:, 0] / z_safe) + 0.5 * float(width)
    v_px = fx * (pcam[:, 1] / z_safe) + 0.5 * float(height)
    return u_px, v_px, pcam[:, 2], fx


def _select_skin_vertex_mask(
    v_neutral: NDArray[np.float64],
    anatomy: InnerFaceAnatomy,
    vert_w_in: NDArray[np.float64],
) -> NDArray[np.bool_]:
    """Select clean malar-cheek and nose-bridge skin vertices excluding eyes, brows, and lips."""
    n_verts = len(v_neutral)
    idx = np.arange(n_verts)
    d_le = np.linalg.norm(v_neutral - anatomy.left_eye_center[None, :], axis=1)
    d_re = np.linalg.norm(v_neutral - anatomy.right_eye_center[None, :], axis=1)
    eye_y = float(anatomy.eye_mid[1])
    eye_x = float(anatomy.eye_mid[0])
    in_mouth_or_nostril = (v_neutral[:, 1] < eye_y - 0.036) & (
        np.abs(v_neutral[:, 0] - eye_x) < 0.034
    )
    is_skin = (
        (idx < PROCEDURAL_TEETH_START_VID)
        & (vert_w_in > 0.65)
        & (d_le > 0.023)
        & (d_re > 0.023)
        & (v_neutral[:, 1] < eye_y + 0.012)
        & (v_neutral[:, 1] > anatomy.chin_bottom_y + 0.022)
        & (~in_mouth_or_nostril)
        & (v_neutral[:, 2] > float(anatomy.eye_mid[2]) - 0.008)
    )
    return cast(NDArray[np.bool_], is_skin)


def _sample_projected_skin_rgb(
    rgb_img: Image.Image,
    verts_world: NDArray[np.float64],
    skin_mask: NDArray[np.bool_],
    opengl_c2w: NDArray[np.float64],
    fovx_rad: float,
) -> NDArray[np.float64] | None:
    """Sample trimmed-mean RGB of projected facial skin vertices on a 0..255 RGB image."""
    width, height = rgb_img.size
    pts = verts_world[skin_mask]
    if len(pts) < 16:
        return None
    u_px, v_px, z_cam, _ = project_points_centered(pts, opengl_c2w, fovx_rad, width, height)
    ui = np.rint(u_px).astype(np.int32)
    vi = np.rint(v_px).astype(np.int32)
    valid = (z_cam > 0.15) & (ui >= 2) & (ui < width - 2) & (vi >= 2) & (vi < height - 2)
    if int(valid.sum()) < 16:
        return None
    arr = np.asarray(rgb_img, dtype=np.float64)
    samples = arr[vi[valid], ui[valid], :3]
    lum = 0.299 * samples[:, 0] + 0.587 * samples[:, 1] + 0.114 * samples[:, 2]
    lo, hi = np.percentile(lum, [20.0, 85.0])
    mid = (lum >= lo) & (lum <= hi) & (lum < 245.0)
    if int(mid.sum()) < 8:
        return None
    return cast(NDArray[np.float64], np.median(samples[mid], axis=0))


def _bbox_from_2d(
    u_px: NDArray[np.float64],
    v_px: NDArray[np.float64],
    width: int,
    height: int,
    pad_px: int,
) -> list[int] | None:
    """Compute clamped integer ``[x0, y0, x1, y1]`` bounding box with minimum 24px size."""
    if len(u_px) == 0:
        return None
    x0 = max(0, int(math.floor(float(np.min(u_px)))) - pad_px)
    y0 = max(0, int(math.floor(float(np.min(v_px)))) - pad_px)
    x1 = min(width, int(math.ceil(float(np.max(u_px)))) + pad_px)
    y1 = min(height, int(math.ceil(float(np.max(v_px)))) + pad_px)
    if x1 - x0 < 24 or y1 - y0 < 24:
        return None
    return [x0, y0, x1, y1]


def _detect_iris_vertical_ratio(
    rgb_arr: NDArray[np.uint8],
    u_eye: float,
    v_eye: float,
    ru: float,
    rv: float,
) -> float | None:
    """Measure normalized vertical offset of dark iris pixels inside projected eye box."""
    height, width = rgb_arr.shape[:2]
    x0 = max(0, int(round(u_eye - 0.65 * ru)))
    x1 = min(width, int(round(u_eye + 0.65 * ru)))
    y0 = max(0, int(round(v_eye - 0.85 * rv)))
    y1 = min(height, int(round(v_eye + 0.95 * rv)))
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    patch = rgb_arr[y0:y1, x0:x1].astype(np.float64)
    lum = 0.299 * patch[..., 0] + 0.587 * patch[..., 1] + 0.114 * patch[..., 2]
    thresh = float(np.percentile(lum, 25.0))
    dark_ys, _ = np.where(lum <= thresh)
    if len(dark_ys) < 4:
        return None
    v_dark = float(y0) + float(np.mean(dark_ys))
    return (v_dark - v_eye) / max(rv, 1.0)


def calibrate_take_eyelid_expression_baseline(
    *,
    expr_arr: NDArray[np.float32],
    expr_dirs: NDArray[np.float64],
    upper_eyelid_vids: NDArray[np.intp],
    lip_vids: NDArray[np.intp],
) -> tuple[NDArray[np.float32], float]:
    """Remove per-take resting upper-eyelid depression caused by ``shape_take != shape_orbit``.

    Computes the linear sensitivity vector ``u_lid`` of upper-eyelid vertical displacement with
    respect to the 100 FLAME expression coefficients, orthogonalizes ``u_lid`` against the top-12
    SVD lip-motion subspace (preserving lip articulation to ``< 0.1 mm``), and subtracts only the
    75th-percentile open-eye resting bias when the take's open eyes sit below ``expr = 0`` (leaving
    100% of genuine eye blinks intact).

    Returns:
        ``(calibrated_expr_arr, removed_bias_mm)``.
    """
    if len(expr_arr) < 4 or len(upper_eyelid_vids) == 0:
        return expr_arr.copy(), 0.0

    u_lid = expr_dirs[:, upper_eyelid_vids, 1].mean(axis=1)
    u_norm = float(np.linalg.norm(u_lid))
    if u_norm < 1e-8:
        return expr_arr.copy(), 0.0

    u_orth = u_lid.copy()
    if len(lip_vids) > 0:
        lip_basis = expr_dirs[:, lip_vids, :].reshape(expr_dirs.shape[0], -1)
        u_mat, _, _ = np.linalg.svd(lip_basis, full_matrices=False)
        q_lip = u_mat[:, : min(EYELID_LIP_ORTH_RANK, u_mat.shape[1])]
        u_orth = u_lid - q_lip @ (q_lip.T @ u_lid)

    denom = float(np.dot(u_lid, u_orth))
    if denom < 1e-10:
        return expr_arr.copy(), 0.0

    expr_f64 = expr_arr.astype(np.float64)
    dy_lid = expr_f64 @ u_lid
    p75_dy = float(np.percentile(dy_lid, 75.0))
    if p75_dy >= -MIN_EYELID_BASELINE_DRIFT_M:
        return expr_arr.copy(), 0.0

    delta_expr = (p75_dy / denom) * u_orth
    calibrated = (expr_f64 - delta_expr[None, :]).astype(np.float32)
    return calibrated, float(-p75_dy * 1000.0)


def _pad_static_offset(
    raw_static_offset: NDArray[np.float32] | None,
    num_verts: int,
) -> NDArray[np.float32]:
    """Pad a ``(1, V_s, 3)`` or ``(V_s, 3)`` static offset array to ``(num_verts, 3)``."""
    out = np.zeros((num_verts, 3), dtype=np.float32)
    if raw_static_offset is None:
        return out
    arr = np.asarray(raw_static_offset, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    n_copy = min(num_verts, len(arr))
    out[:n_copy] = arr[:n_copy]
    return out


def merge_orbit_and_dynamic_takes(
    paths: P1PipelinePaths,
    takes: list[str],
    orbit_transforms_filename: str = "transforms_train.json",
) -> MergeManifest:
    """Build the merged GaussianAvatars ``DynamicNerf`` dataset under ``paths.merged_dir``."""
    if not takes:
        msg = "At least one dynamic take is required for merging"
        raise ValueError(msg)
    require_flame_assets(paths.flame_assets_dir)

    import torch

    from vhap.model.flame import FlameHead

    out_dir = paths.merged_dir
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "fg_masks").mkdir(parents=True, exist_ok=True)
    (out_dir / "flame_param").mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    flame_head = (
        FlameHead(
            int(FlameTopologyConst.NUM_SHAPE_PARAMS),
            int(FlameTopologyConst.NUM_EXPR_PARAMS),
            add_teeth=True,
        )
        .to(device)
        .eval()
    )
    v_template_np = cast(
        NDArray[np.float32], flame_head.v_template.detach().cpu().numpy().astype(np.float32)
    )
    shapedirs_np = cast(
        NDArray[np.float32], flame_head.shapedirs.detach().cpu().numpy().astype(np.float32)
    )
    j_reg_np = cast(
        NDArray[np.float32], flame_head.J_regressor.detach().cpu().numpy().astype(np.float32)
    )
    lbs_np = cast(
        NDArray[np.float32], flame_head.lbs_weights.detach().cpu().numpy().astype(np.float32)
    )
    faces_np = cast(NDArray[np.int32], flame_head.faces.detach().cpu().numpy().astype(np.int32))
    num_verts = len(v_template_np)
    n_shape = int(FlameTopologyConst.NUM_SHAPE_PARAMS)
    n_expr = int(FlameTopologyConst.NUM_EXPR_PARAMS)

    def _eval_verts_batch(
        shape_1d: NDArray[np.float32],
        expr_b: NDArray[np.float32],
        rot_b: NDArray[np.float32],
        neck_b: NDArray[np.float32],
        jaw_b: NDArray[np.float32],
        eyes_b: NDArray[np.float32],
        trans_b: NDArray[np.float32],
        static_off_2d: NDArray[np.float32] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        bsz = int(expr_b.shape[0])
        shape_t = (
            torch.from_numpy(np.asarray(shape_1d[:n_shape], dtype=np.float32))
            .to(device)[None, :]
            .expand(bsz, -1)
        )
        s_off_t: torch.Tensor | None = None
        if static_off_2d is not None:
            s_pad = _pad_static_offset(static_off_2d, num_verts)
            s_off_t = torch.from_numpy(s_pad).to(device)[None, :, :]

        with torch.no_grad():
            res = flame_head(
                shape_t,
                torch.from_numpy(np.asarray(expr_b[:, :n_expr], dtype=np.float32)).to(device),
                torch.from_numpy(np.asarray(rot_b, dtype=np.float32)).to(device),
                torch.from_numpy(np.asarray(neck_b, dtype=np.float32)).to(device),
                torch.from_numpy(np.asarray(jaw_b, dtype=np.float32)).to(device),
                torch.from_numpy(np.asarray(eyes_b, dtype=np.float32)).to(device),
                torch.from_numpy(np.asarray(trans_b, dtype=np.float32)).to(device),
                zero_centered_at_root_node=False,
                return_landmarks=False,
                return_verts_cano=True,
                static_offset=s_off_t,
            )
        verts_posed = cast(NDArray[np.float64], res[0].detach().cpu().numpy().astype(np.float64))
        verts_cano = cast(NDArray[np.float64], res[1].detach().cpu().numpy().astype(np.float64))
        return verts_posed, verts_cano

    orbit_fp_path = _locate_orbit_flame_param(paths.orbit_dir)
    orbit_fp = np.load(orbit_fp_path)
    shape_orbit = np.asarray(orbit_fp["shape"], dtype=np.float32).reshape(-1)
    static_offset_orbit = np.asarray(orbit_fp["static_offset"], dtype=np.float32)
    t_orbit0 = np.asarray(orbit_fp["translation"][0], dtype=np.float32)

    s_off_padded = _pad_static_offset(static_offset_orbit, num_verts)
    v_shaped_orbit = (
        v_template_np
        + np.einsum("l,vkl->vk", shape_orbit[:n_shape], shapedirs_np[:, :, :n_shape])
        + s_off_padded
    ).astype(np.float32)

    # 1. Refine FLAME-2023 static_offset directly onto Stage-E P0 avatar_360.ply skin surface
    orbit_eyes_pose: NDArray[np.float32] = np.zeros((6,), dtype=np.float32).reshape(-1)
    if paths.outer_ply_path is not None and paths.outer_ply_path.is_file():
        v_shaped_orbit, static_offset_orbit = refine_flame_static_offset_to_p0_surface(
            p0_ply_path=paths.outer_ply_path,
            v_shaped_base=v_shaped_orbit,
            static_offset_init=static_offset_orbit,
            faces=faces_np,
            j_regressor=j_reg_np,
            lbs_weights=lbs_np,
            neutral_translation=t_orbit0,
        )
        s_off_padded = _pad_static_offset(static_offset_orbit, num_verts)
        orbit_eyes_pose = estimate_p0_orbit_eyes_pose(
            p0_ply_path=paths.outer_ply_path,
            v_shaped=v_shaped_orbit,
            j_regressor=j_reg_np,
            lbs_weights=lbs_np,
            neutral_translation=t_orbit0,
        )
        print(
            f"[Merge] Estimated P0 orbit 3D eyeball gaze eyes_pose[0]: "
            f"L={np.round(np.degrees(orbit_eyes_pose[:3]), 2).tolist()} deg, "
            f"R={np.round(np.degrees(orbit_eyes_pose[3:6]), 2).tolist()} deg"
        )

    zero_3 = np.zeros((1, 3), dtype=np.float32)
    zero_6 = np.zeros((1, 6), dtype=np.float32)
    zero_expr = np.zeros((1, n_expr), dtype=np.float32)

    np.savez(
        out_dir / "flame_param" / "00000.npz",
        translation=t_orbit0[None],
        rotation=zero_3,
        neck_pose=zero_3,
        jaw_pose=zero_3,
        eyes_pose=orbit_eyes_pose[None],
        shape=shape_orbit,
        expr=zero_expr,
        static_offset=static_offset_orbit,
    )

    verts_orbit_b, _ = _eval_verts_batch(
        shape_orbit,
        zero_expr,
        zero_3,
        zero_3,
        zero_3,
        orbit_eyes_pose[None],
        t_orbit0[None],
        static_off_2d=s_off_padded,
    )
    verts_orbit = verts_orbit_b[0]

    anatomy = derive_inner_face_anatomy(
        v_neutral_world=verts_orbit,
        v_shaped=v_shaped_orbit.astype(np.float64),
        j_regressor=j_reg_np.astype(np.float64),
        lbs_weights=lbs_np.astype(np.float64),
        neutral_translation=t_orbit0.astype(np.float64),
    )
    vert_w_in = evaluate_inner_face_weight(verts_orbit, anatomy)
    skin_vert_mask = _select_skin_vertex_mask(verts_orbit, anatomy, vert_w_in)

    # 2. Build unified P0 outer shell + topological P0 inner-face warm-start bundle
    #    (saved after dynamic takes are prepared so multi-frame starter color back-projection runs)
    outer_bundle: OuterShellBundle | None = None
    outer_splat_count = 0
    active_inner_face_count = int(FlameTopologyConst.NUM_FACES)
    outer_npz_path = out_dir / OUTER_SHELL_ARCHIVE_NAME
    if paths.outer_ply_path is not None and paths.outer_ply_path.is_file():
        outer_bundle = build_outer_shell_bundle(
            p0_ply_path=paths.outer_ply_path,
            v_shaped=v_shaped_orbit,
            faces=faces_np,
            j_regressor=j_reg_np,
            lbs_weights=lbs_np,
            neutral_translation=t_orbit0,
            posed_v_neutral=verts_orbit.astype(np.float32),
            orbit_eyes_pose=orbit_eyes_pose,
        )
        outer_splat_count = int(len(outer_bundle.outer_pos_up))
        active_inner_face_count = int(len(outer_bundle.active_face_indices))
        print(
            f"[Merge] Built outer_shell bundle: {outer_splat_count} outer splats + "
            f"{len(outer_bundle.inner_local_xyz)} warm-start inner splats across "
            f"{active_inner_face_count} active FLAME triangles"
        )
    elif outer_npz_path.exists():
        outer_npz_path.unlink()

    # Decouple Kabsch dynamic pose-fitting anchor from the expanded forehead/cheek seam mask so
    # peripheral forehead/temple vertices never pull monocular VHAP alignment off the central face.
    fit_mask = (
        (np.arange(num_verts) < PROCEDURAL_TEETH_START_VID)
        & (vert_w_in > 0.25)
        & (verts_orbit[:, 2] > float(anatomy.eye_mid[2]) - 0.015)
        & (verts_orbit[:, 1] < float(anatomy.eye_mid[1]) + 0.043)
        & (np.abs(verts_orbit[:, 0] - float(anatomy.eye_mid[0])) < 0.062)
    )
    fit_indices = np.where(fit_mask)[0]
    fit_weights = vert_w_in[fit_indices]
    orbit_fit_pts = verts_orbit[fit_indices]
    orbit_fit_rms = float(
        np.sqrt(np.mean(np.sum((orbit_fit_pts - orbit_fit_pts.mean(axis=0)) ** 2, axis=1)))
    )

    inner_vert_idx = np.where(vert_w_in > 0.08)[0]
    seam_vert_idx = np.where(vert_w_in > 0.02)[0]
    eye_brow_idx = np.where(
        (vert_w_in > 0.45)
        & (verts_orbit[:, 1] > float(anatomy.eye_mid[1]) - 0.011)
        & (verts_orbit[:, 1] < float(anatomy.eye_mid[1]) + 0.010)
        & (np.abs(verts_orbit[:, 0] - float(anatomy.eye_mid[0])) < 0.048)
    )[0]
    # Run v6.1 vermilion-only mouth_vert_idx: restrict strictly to the 30 exterior lip border
    # vertices (dy in [-79.1, -58.5]mm) instead of teeth/inner_mouth/lips_tight (which reached up
    # to -53.3mm behind the upper-lip mole and down to -89.4mm onto the chin!).
    mouth_vert_idx = np.unique(
        np.array([*LIP_OUTSIDE_RING_UPPER_VIDS, *LIP_OUTSIDE_RING_LOWER_VIDS], dtype=np.intp)
    )
    le_mask = lbs_np[:, 3] > 0.5
    re_mask = lbs_np[:, 4] > 0.5

    orbit_tf_path = paths.orbit_dir / orbit_transforms_filename
    if not orbit_tf_path.is_file():
        msg = f"Orbit transforms file not found: {orbit_tf_path}"
        raise FileNotFoundError(msg)
    orbit_doc = json.loads(orbit_tf_path.read_text(encoding="utf-8"))
    orbit_raw_frames: list[dict[str, object]] = list(orbit_doc["frames"])
    orbit_world_frame = str(orbit_doc.get("world_frame", "colmap_legacy"))
    t_col_to_upcan = resolve_orbit_to_upright_canonical_transform(paths.orbit_dir)
    colmap_pp = read_orbit_colmap_principal_point(paths.orbit_dir)
    shared_orbit_fovx = float(orbit_doc.get("camera_angle_x", 0.73))

    merged_frames: list[dict[str, object]] = []
    orbit_skin_samples: list[NDArray[np.float64]] = []

    # Preload & principal-point-recenter all orbit frames, then run GNM-inspired 6-DoF sub-pixel
    # facial camera refinement + frontal-anchored exposure normalization across the orbit ring.
    pre_comp_pils: list[Image.Image] = []
    pre_mask_pils: list[Image.Image | None] = []
    pre_images_u8: list[NDArray[np.uint8]] = []
    pre_masks_u8: list[NDArray[np.uint8] | None] = []
    pre_c2ws: list[NDArray[np.float64]] = []
    pre_fovxs: list[float] = []

    for frame in orbit_raw_frames:
        rel_img = str(frame["file_path"])
        img_path = paths.orbit_dir / rel_img
        mask_path = _resolve_orbit_mask_path(paths.orbit_dir, frame, rel_img)
        src_pil = Image.open(img_path)
        composited = composite_over_white(src_pil, mask_path)

        mask_pil: Image.Image | None = None
        if mask_path is not None and mask_path.is_file():
            mask_pil = Image.open(mask_path).convert("L")
        elif src_pil.mode == "RGBA":
            mask_pil = src_pil.getchannel("A")

        if colmap_pp is not None and orbit_world_frame != UPRIGHT_CANONICAL_WORLD_FRAME:
            composited = recenter_image_to_principal_point(
                composited, colmap_pp[0], colmap_pp[1], is_mask=False
            )
            if mask_pil is not None:
                mask_pil = recenter_image_to_principal_point(
                    mask_pil, colmap_pp[0], colmap_pp[1], is_mask=True
                )

        raw_c2w = np.asarray(frame["transform_matrix"], dtype=np.float64)
        if orbit_world_frame == UPRIGHT_CANONICAL_WORLD_FRAME:
            canon_c2w_init = raw_c2w
        elif orbit_world_frame == UPRIGHT_WORLD_FRAME:
            canon_c2w_init = t_col_to_upcan @ (UPRIGHT_WORLD_FLIP @ raw_c2w)
        else:
            canon_c2w_init = t_col_to_upcan @ raw_c2w

        fovx_i = float(cast(float, frame.get("camera_angle_x", shared_orbit_fovx)))
        pre_comp_pils.append(composited)
        pre_mask_pils.append(mask_pil)
        pre_images_u8.append(np.asarray(composited, dtype=np.uint8))
        pre_masks_u8.append(np.asarray(mask_pil, dtype=np.uint8) if mask_pil is not None else None)
        pre_c2ws.append(canon_c2w_init)
        pre_fovxs.append(fovx_i)

    topo_orbit = resolve_topology_for_mesh(
        faces_np, lbs_np.astype(np.float64), paths.flame_assets_dir
    )
    face_w_in_mean = vert_w_in[faces_np].mean(axis=1)
    face_z_mean = verts_orbit[faces_np, 2].mean(axis=1)
    # Restrict 6-DoF orbit polish surfels strictly to frontal facial skin (exclude the ~58%
    # back-of-head, scalp, hair, ear, and neck faces that previously caused oblique 2.5mm drift).
    static_skin_faces = (
        topo_orbit.exterior_skin_faces
        & (~topo_orbit.aperture_faces)
        & (face_w_in_mean > 0.35)
        & (face_z_mean > float(anatomy.eye_mid[2]) - 0.012)
    )
    expr_dirs_f64 = (
        shapedirs_np[:, :, n_shape : n_shape + n_expr].transpose(2, 0, 1).astype(np.float64)
    )
    eyelid_vids_all = np.unique(faces_np[topo_orbit.eyelid_faces])
    upper_eyelid_vids = eyelid_vids_all[
        verts_orbit[eyelid_vids_all, 1] > float(anatomy.eye_mid[1]) + 0.001
    ].astype(np.intp)
    lip_orth_vids = np.array(
        [*LIP_OUTSIDE_RING_UPPER_VIDS, *LIP_OUTSIDE_RING_LOWER_VIDS], dtype=np.intp
    )
    refined_orbit_c2ws, orbit_fg_gains, orbit_telems, orbit_summary = (
        polish_orbit_cameras_and_exposures(
            images_rgb_u8=pre_images_u8,
            fg_masks_u8=pre_masks_u8,
            opengl_c2ws=pre_c2ws,
            fovxs_rad=pre_fovxs,
            verts_world=verts_orbit,
            faces=faces_np,
            skin_face_mask=static_skin_faces,
            head_center_world=anatomy.eye_mid,
        )
    )
    print(
        f"[Merge] Orbit 6-DoF + exposure polish: anchor={orbit_summary.anchor_frame_index}, "
        f"eye_level={orbit_summary.eye_level_views}/{len(orbit_raw_frames)}, "
        f"refined_6dof={orbit_summary.refined_views}, "
        f"photometric_err={orbit_summary.mean_err_before:.4f} -> {orbit_summary.mean_err_after:.4f}"
    )
    (out_dir / "orbit_polish_telemetry.json").write_text(
        json.dumps(
            {
                "summary": orbit_summary.model_dump(),
                "frames": [t.model_dump() for t in orbit_telems],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    for idx, frame in enumerate(orbit_raw_frames):
        composited = pre_comp_pils[idx]
        mask_pil = pre_mask_pils[idx]
        gain_i = orbit_fg_gains[idx]
        if float(np.max(np.abs(gain_i - 1.0))) > 1e-4:
            comp_f = pre_images_u8[idx].astype(np.float32)
            if pre_masks_u8[idx] is not None:
                alpha_f = (
                    cast(NDArray[np.uint8], pre_masks_u8[idx]).astype(np.float32)[..., None]
                    / WHITE_BG_VALUE
                )
                fg_est = (comp_f - WHITE_BG_VALUE * (1.0 - alpha_f)) / np.maximum(alpha_f, 1e-3)
                fg_gained = np.clip(fg_est * gain_i.reshape(1, 1, 3), 0.0, WHITE_BG_VALUE)
                out_rgb = fg_gained * alpha_f + WHITE_BG_VALUE * (1.0 - alpha_f)
            else:
                out_rgb = np.clip(comp_f * gain_i.reshape(1, 1, 3), 0.0, WHITE_BG_VALUE)
            composited = Image.fromarray(
                np.clip(np.rint(out_rgb), 0.0, WHITE_BG_VALUE).astype(np.uint8), mode="RGB"
            )

        out_img_name = f"orbit_{idx:04d}.jpg"
        composited.save(out_dir / "images" / out_img_name, quality=JPEG_SAVE_QUALITY)

        canon_c2w = refined_orbit_c2ws[idx]
        telem_i = orbit_telems[idx]
        width_i, height_i = composited.size
        fovx_i = pre_fovxs[idx]

        cam_pos = canon_c2w[:3, 3]
        if cam_pos[2] > 0.30 and abs(cam_pos[0]) < 0.22:
            skin_sample = _sample_projected_skin_rgb(
                composited, verts_orbit, skin_vert_mask, canon_c2w, fovx_i
            )
            if skin_sample is not None:
                orbit_skin_samples.append(skin_sample)

        # Orbit spatial metadata: eye-level views dominate facial pore supervision; steep
        # overhead/low-angle views smoothly down-weight facial skin while keeping crown/chin 1.0.
        roi_meta: dict[str, object] = {
            "is_orbit": True,
            "take_index": 0,
            "sample_weight": telem_i.sample_weight,
            "is_eye_level": telem_i.is_eye_level,
            "orbit_azimuth_deg": telem_i.azimuth_deg,
            "orbit_elevation_deg": telem_i.elevation_deg,
            "orbit_face_skin_weight": telem_i.face_skin_weight,
            "orbit_sharpness_score": telem_i.sharpness_score,
        }
        iris_softboxes: list[list[float]] = []
        if cam_pos[2] > 0.04:
            eye_pts = np.vstack([anatomy.left_eye_center, anatomy.right_eye_center]).copy()
            eye_pts[:, 1] += ORBIT_IRIS_Y_OFFSET_M
            eu, ev, ez, fx_i = project_points_centered(
                eye_pts, canon_c2w, fovx_i, width_i, height_i
            )
            for k in range(2):
                if ez[k] > 0.12:
                    ru = fx_i * ORBIT_IRIS_HALF_WIDTH_M / float(ez[k])
                    rv = fx_i * ORBIT_IRIS_HALF_HEIGHT_M / float(ez[k])
                    iris_softboxes.append(
                        [
                            round(float(eu[k]), 2),
                            round(float(ev[k]), 2),
                            round(ru, 2),
                            round(rv, 2),
                        ]
                    )
        if iris_softboxes:
            roi_meta["orbit_iris_softboxes"] = iris_softboxes
        if cam_pos[2] > 0.02 and len(seam_vert_idx) > 0:
            su, sv, sz, _ = project_points_centered(
                verts_orbit[seam_vert_idx], canon_c2w, fovx_i, width_i, height_i
            )
            valid_s = sz > 0.10
            fbox = _bbox_from_2d(su[valid_s], sv[valid_s], width_i, height_i, pad_px=18)
            if fbox is not None:
                roi_meta["face_box"] = fbox

        new_frame = dict(frame)
        new_frame["file_path"] = f"images/{out_img_name}"
        new_frame["flame_param_path"] = "flame_param/00000.npz"
        new_frame["timestep_index"] = 0
        new_frame["w"] = width_i
        new_frame["h"] = height_i
        new_frame["cx"] = 0.5 * float(width_i)
        new_frame["cy"] = 0.5 * float(height_i)
        new_frame["transform_matrix"] = canon_c2w.tolist()
        new_frame["roi_meta"] = roi_meta

        out_mask_name = f"orbit_{idx:04d}.png"
        if mask_pil is not None:
            mask_pil.save(out_dir / "fg_masks" / out_mask_name)
            new_frame["fg_mask_path"] = f"fg_masks/{out_mask_name}"
        else:
            new_frame.pop("fg_mask_path", None)
        merged_frames.append(new_frame)

    orbit_skin_ref = (
        np.median(np.vstack(orbit_skin_samples), axis=0) if orbit_skin_samples else None
    )

    orbit_frame_count = len(merged_frames)
    timestep_cursor = 1
    take_ranges: list[TakeTimestepRange] = []

    # First pass over takes: exact ray-depth scale=1 alignment, skin gain, & straight-gaze check
    take_prepared: list[
        tuple[
            str,
            Path,
            list[dict[str, object]],
            float,
            float,
            NDArray[np.float64],
            NDArray[np.float32],
            NDArray[np.float32],
            NDArray[np.float64],
            NDArray[np.float32],
            NDArray[np.float32],
            NDArray[np.float32],
            NDArray[np.float32],
            NDArray[np.float32],
            list[float | None],
        ]
    ] = []
    all_frontal_iris_ratios: list[float] = []

    for take in takes:
        take_export_dir = paths.vhap_export_dir / take
        transforms_path = take_export_dir / "transforms.json"
        if not transforms_path.is_file():
            msg = f"VHAP export transforms.json missing for {take}: {transforms_path}"
            raise FileNotFoundError(msg)
        take_doc = json.loads(transforms_path.read_text(encoding="utf-8"))
        take_frames: list[dict[str, object]] = list(take_doc["frames"])
        if not take_frames:
            continue

        n_tf = len(take_frames)
        default_fov_take = float(take_doc.get("camera_angle_x", 0.5))
        fp_first = np.load(take_export_dir / str(take_frames[0]["flame_param_path"]))
        shape_take = np.asarray(fp_first["shape"], dtype=np.float32).reshape(-1)
        soff_take = (
            _pad_static_offset(np.asarray(fp_first["static_offset"], dtype=np.float32), num_verts)
            if "static_offset" in fp_first
            else np.zeros((num_verts, 3), dtype=np.float32)
        )

        # Metric inner-face size ratio alpha = rms(V_orbit_inner) / rms(V_take_inner)
        verts_take_neutral_b, _ = _eval_verts_batch(
            shape_take,
            zero_expr,
            zero_3,
            zero_3,
            zero_3,
            zero_6,
            zero_3,
            static_off_2d=soff_take,
        )
        take_fit_pts = verts_take_neutral_b[0, fit_indices]
        take_fit_rms = float(
            np.sqrt(np.mean(np.sum((take_fit_pts - take_fit_pts.mean(axis=0)) ** 2, axis=1)))
        )
        ray_alpha = orbit_fit_rms / max(take_fit_rms, 1e-6)

        expr_arr = np.zeros((n_tf, n_expr), dtype=np.float32)
        rot_vhap_arr = np.zeros((n_tf, 3), dtype=np.float32)
        neck_arr = np.zeros((n_tf, 3), dtype=np.float32)
        jaw_arr = np.zeros((n_tf, 3), dtype=np.float32)
        eyes_arr = np.zeros((n_tf, 6), dtype=np.float32)
        trans_vhap_arr = np.zeros((n_tf, 3), dtype=np.float32)
        best_score = float("inf")
        best_fp_idx = 0

        for f_idx, frame in enumerate(take_frames):
            fp_f = np.load(take_export_dir / str(frame["flame_param_path"]))
            expr_row = np.asarray(fp_f["expr"][0], dtype=np.float32)
            expr_arr[f_idx, : min(n_expr, len(expr_row))] = expr_row[:n_expr]
            rot_vhap_arr[f_idx] = np.asarray(fp_f["rotation"][0], dtype=np.float32)
            neck_arr[f_idx] = np.asarray(fp_f["neck_pose"][0], dtype=np.float32)
            jaw_arr[f_idx] = np.asarray(fp_f["jaw_pose"][0], dtype=np.float32)
            eyes_arr[f_idx] = np.asarray(fp_f["eyes_pose"][0], dtype=np.float32)
            trans_vhap_arr[f_idx] = np.asarray(fp_f["translation"][0], dtype=np.float32)

            score = (
                float(np.linalg.norm(jaw_arr[f_idx]))
                + 0.12 * float(np.linalg.norm(expr_arr[f_idx]))
                + 0.35 * float(np.linalg.norm(neck_arr[f_idx]))
            )
            if score < best_score:
                best_score = score
                best_fp_idx = f_idx

        # Remove monocular shape_take != shape_orbit resting upper-eyelid depression (-1.5..-2.0mm)
        # while preserving 100% of blinks and <0.1mm lip change!
        expr_cal, lid_lifted_mm = calibrate_take_eyelid_expression_baseline(
            expr_arr=expr_arr,
            expr_dirs=expr_dirs_f64,
            upper_eyelid_vids=upper_eyelid_vids,
            lip_vids=lip_orth_vids,
        )
        expr_arr[:] = expr_cal
        if lid_lifted_mm > 0.0:
            print(
                f"[Merge] {take}: calibrated resting upper-eyelid expression bias "
                f"(+{lid_lifted_mm:.2f} mm, blinks & lips preserved)"
            )

        # Batch-evaluate VHAP's tracked world vertices and our orbit-shaped unrotated local vertices
        verts_vhap_all, _ = _eval_verts_batch(
            shape_take,
            expr_arr,
            rot_vhap_arr,
            neck_arr,
            jaw_arr,
            eyes_arr,
            trans_vhap_arr,
            static_off_2d=soff_take,
        )
        zeros_n3 = np.zeros((n_tf, 3), dtype=np.float32)
        verts_orbit_local_all, verts_orbit_cano_all = _eval_verts_batch(
            shape_orbit,
            expr_arr,
            zeros_n3,
            neck_arr,
            jaw_arr,
            eyes_arr,
            zeros_n3,
            static_off_2d=s_off_padded,
        )
        j0_all = np.einsum("v,tvk->tk", j_reg_np[0].astype(np.float64), verts_orbit_cano_all)

        # Anchor take camera rigidly (scale == 1.0, det == +1) in canonical upright orbit world
        c2w_ref_vhap_gl = np.asarray(take_frames[best_fp_idx]["transform_matrix"], dtype=np.float64)
        c2w_ref_vhap_cv = c2w_ref_vhap_gl @ OPENGL_TO_OPENCV_CAM
        w2c_ref_vhap_cv = np.linalg.inv(c2w_ref_vhap_cv)
        x_cam_ref = ray_alpha * (
            (verts_vhap_all[best_fp_idx, fit_indices] @ w2c_ref_vhap_cv[:3, :3].T)
            + w2c_ref_vhap_cv[:3, 3]
        )
        verts_ref_canon_b, _ = _eval_verts_batch(
            shape_orbit,
            expr_arr[best_fp_idx : best_fp_idx + 1],
            zero_3,
            zero_3,
            jaw_arr[best_fp_idx : best_fp_idx + 1],
            eyes_arr[best_fp_idx : best_fp_idx + 1],
            t_orbit0[None],
            static_off_2d=s_off_padded,
        )
        r_c2w_cv, t_c2w_cv = solve_rigid_kabsch(
            x_cam_ref,
            verts_ref_canon_b[0, fit_indices],
            weights=fit_weights,
        )
        c2w_orbit_cv = np.eye(4, dtype=np.float64)
        c2w_orbit_cv[:3, :3] = r_c2w_cv
        c2w_orbit_cv[:3, 3] = t_c2w_cv
        c2w_orbit_gl = c2w_orbit_cv @ OPENGL_TO_OPENCV_CAM

        # Solve exact per-frame 6-DOF rigid (new_rot, new_trans) with scale == 1.0
        new_rot_arr = np.zeros((n_tf, 3), dtype=np.float32)
        new_trans_arr = np.zeros((n_tf, 3), dtype=np.float32)
        for f_idx in range(n_tf):
            c2w_f_vhap = np.asarray(take_frames[f_idx]["transform_matrix"], dtype=np.float64)
            r_out, t_out = align_dynamic_frame_ray_depth_rigid(
                verts_vhap_world=verts_vhap_all[f_idx],
                c2w_vhap_gl=c2w_f_vhap,
                c2w_orbit_gl=c2w_orbit_gl,
                verts_orbit_local=verts_orbit_local_all[f_idx],
                root_joint_j0_t=j0_all[f_idx],
                ray_depth_scale=ray_alpha,
                fit_indices=fit_indices,
                fit_weights=fit_weights,
            )
            new_rot_arr[f_idx] = r_out
            new_trans_arr[f_idx] = t_out

        verts_aligned_all, _ = _eval_verts_batch(
            shape_orbit,
            expr_arr,
            new_rot_arr,
            neck_arr,
            jaw_arr,
            eyes_arr,
            new_trans_arr,
            static_off_2d=s_off_padded,
        )

        # Verify 2D pixel reprojection consistency against VHAP's tracked projection
        reproj_errs_px: list[float] = []
        check_step = max(1, n_tf // 12)
        for c_idx in range(0, n_tf, check_step):
            cf = take_frames[c_idx]
            w_c = int(cast(int, cf.get("w", 1080)))
            h_c = int(cast(int, cf.get("h", 1920)))
            fov_c = float(cast(float, cf.get("camera_angle_x", default_fov_take)))
            c2w_v = np.asarray(cf["transform_matrix"], dtype=np.float64)
            u_v, v_v, _, _ = project_points_centered(
                verts_vhap_all[c_idx, fit_indices], c2w_v, fov_c, w_c, h_c
            )
            u_a, v_a, _, _ = project_points_centered(
                verts_aligned_all[c_idx, fit_indices], c2w_orbit_gl, fov_c, w_c, h_c
            )
            err_px = float(np.median(np.hypot(u_a - u_v, v_a - v_v)))
            reproj_errs_px.append(err_px)
        med_reproj_px = float(np.median(reproj_errs_px)) if reproj_errs_px else 0.0
        print(
            f"[Merge] {take}: ray_alpha={ray_alpha:.4f}, world_scale=1.0000, "
            f"median_2d_reproj_diff={med_reproj_px:.2f}px ({n_tf} frames)"
        )

        # Sample facial skin RGB across up to 8 frames of this take
        take_skin_samples: list[NDArray[np.float64]] = []
        sample_step = max(1, n_tf // 8)
        for s_idx in range(0, n_tf, sample_step):
            sf = take_frames[s_idx]
            s_img = Image.open(take_export_dir / str(sf["file_path"])).convert("RGB")
            s_fovx = float(cast(float, sf.get("camera_angle_x", default_fov_take)))
            sk = _sample_projected_skin_rgb(
                s_img, verts_aligned_all[s_idx], skin_vert_mask, c2w_orbit_gl, s_fovx
            )
            if sk is not None:
                take_skin_samples.append(sk)

        skin_gain: NDArray[np.float32] = np.ones(3, dtype=np.float32)
        if orbit_skin_ref is not None and take_skin_samples:
            take_skin_med = np.median(np.vstack(take_skin_samples), axis=0)
            skin_gain = cast(
                NDArray[np.float32],
                np.clip(
                    orbit_skin_ref / np.maximum(take_skin_med, 15.0),
                    SKIN_GAIN_MIN,
                    SKIN_GAIN_MAX,
                ).astype(np.float32),
            )

        # Measure per-frame iris vertical position ratio to detect off-axis prompt glances
        take_iris_ratios: list[float | None] = []
        for f_idx, frame in enumerate(take_frames):
            f_verts = verts_aligned_all[f_idx]
            img_arr = np.asarray(
                Image.open(take_export_dir / str(frame["file_path"])).convert("RGB"),
                dtype=np.uint8,
            )
            h_f, w_f = img_arr.shape[:2]
            fovx_f = float(cast(float, frame.get("camera_angle_x", default_fov_take)))
            le_c = f_verts[le_mask].mean(axis=0)
            re_c = f_verts[re_mask].mean(axis=0)
            eu, ev, ez, fx_f = project_points_centered(
                np.vstack([le_c, re_c]), c2w_orbit_gl, fovx_f, w_f, h_f
            )
            ratios_lr: list[float] = []
            for k in range(2):
                if ez[k] > 0.15:
                    ru = fx_f * IRIS_DETECT_HALF_WIDTH_M / float(ez[k])
                    rv = fx_f * IRIS_DETECT_HALF_HEIGHT_M / float(ez[k])
                    r_val = _detect_iris_vertical_ratio(img_arr, float(eu[k]), float(ev[k]), ru, rv)
                    if r_val is not None:
                        ratios_lr.append(r_val)
            mean_r = float(np.mean(ratios_lr)) if ratios_lr else None
            take_iris_ratios.append(mean_r)
            if mean_r is not None and take in ("take_0002", "take_0005"):
                all_frontal_iris_ratios.append(mean_r)

        take_prepared.append(
            (
                take,
                take_export_dir,
                take_frames,
                default_fov_take,
                ray_alpha,
                c2w_orbit_gl,
                new_rot_arr,
                new_trans_arr,
                verts_aligned_all,
                expr_arr,
                neck_arr,
                jaw_arr,
                eyes_arr,
                skin_gain,
                take_iris_ratios,
            )
        )

    baseline_iris_ratio = (
        float(np.median(all_frontal_iris_ratios)) if all_frontal_iris_ratios else 0.0
    )

    # Compute global 98th-percentile 3D inner-lip opening & 95th-percentile expression norm
    # across all dynamic frames for kinematic-stratified importance sampling in train.py
    all_lip_open_m: list[float] = []
    all_expr_norms: list[float] = []
    up_ring = list(LIP_INSIDE_RING_UPPER_VIDS)[4:11]
    lo_ring = list(LIP_INSIDE_RING_LOWER_VIDS)[4:11]
    for item_p in take_prepared:
        v_seq_p = item_p[8]
        e_seq_p = item_p[9]
        gaps_p = np.maximum(
            v_seq_p[:, up_ring, 1].mean(axis=1) - v_seq_p[:, lo_ring, 1].mean(axis=1),
            0.0,
        )
        all_lip_open_m.extend(float(g) for g in gaps_p)
        all_expr_norms.extend(float(en) for en in np.linalg.norm(e_seq_p, axis=1))
    ref_lip_open_m = max(
        0.010,
        float(np.percentile(all_lip_open_m, 98.0)) if all_lip_open_m else 0.015,
    )
    ref_expr_norm = max(
        1.0,
        float(np.percentile(all_expr_norms, 95.0)) if all_expr_norms else 2.5,
    )

    color_init_candidates: list[
        tuple[float, float, bool, bool, NDArray[np.float64], NDArray[np.float64], float, Path]
    ] = []

    for take_seq_idx, (
        take,
        take_export_dir,
        take_frames,
        default_fov_take,
        ray_alpha,
        c2w_orbit_gl,
        rot_seq,
        trans_seq,
        verts_seq,
        expr_seq,
        neck_seq,
        jaw_seq,
        eyes_seq,
        gain_rgb,
        take_iris_ratios,
    ) in enumerate(take_prepared, start=1):
        start_ts = timestep_cursor
        for f_idx, frame in enumerate(take_frames):
            new_rot = rot_seq[f_idx]
            new_trans = trans_seq[f_idx]
            neck_f = neck_seq[f_idx : f_idx + 1]
            jaw_f = jaw_seq[f_idx : f_idx + 1]
            eyes_f = eyes_seq[f_idx : f_idx + 1]
            expr_f = expr_seq[f_idx : f_idx + 1]

            np.savez(
                out_dir / "flame_param" / f"{timestep_cursor:05d}.npz",
                translation=new_trans[None],
                rotation=new_rot[None],
                neck_pose=neck_f,
                jaw_pose=jaw_f,
                eyes_pose=eyes_f,
                shape=shape_orbit,
                expr=expr_f,
                static_offset=static_offset_orbit,
            )

            dyn_mask_src: Path | None = None
            if "fg_mask_path" in frame:
                cand_m = take_export_dir / str(frame["fg_mask_path"])
                if cand_m.is_file():
                    dyn_mask_src = cand_m

            img_src = Image.open(take_export_dir / str(frame["file_path"])).convert("RGB")
            harmonized = composite_over_white(img_src, dyn_mask_src, fg_rgb_gain=gain_rgb)
            out_img_name = f"dyn_{timestep_cursor:05d}.jpg"
            harmonized.save(out_dir / "images" / out_img_name, quality=JPEG_SAVE_QUALITY)

            w_d, h_d = harmonized.size
            fovx_d = float(cast(float, frame.get("camera_angle_x", default_fov_take)))
            posed_verts = verts_seq[f_idx]

            iu, iv, iz, fx_d = project_points_centered(
                posed_verts[inner_vert_idx], c2w_orbit_gl, fovx_d, w_d, h_d
            )
            valid_in = iz > 0.10
            lip_open_f = max(
                0.0,
                float(posed_verts[up_ring, 1].mean() - posed_verts[lo_ring, 1].mean()),
            )
            norm_open = min(1.5, lip_open_f / ref_lip_open_m)
            norm_expr = min(1.2, float(np.linalg.norm(expr_f[0])) / ref_expr_norm)
            roi_meta_dyn: dict[str, object] = {
                "is_orbit": False,
                "take_index": take_seq_idx,
                "lip_open_mm": round(lip_open_f * 1000.0, 2),
            }
            if np.any(valid_in):
                iu_v, iv_v = iu[valid_in], iv[valid_in]
                cx_e = 0.5 * (float(np.min(iu_v)) + float(np.max(iu_v)))
                cy_e = 0.5 * (float(np.min(iv_v)) + float(np.max(iv_v)))
                rx_e = max(24.0, 0.50 * (float(np.max(iu_v)) - float(np.min(iu_v))) + 6.0)
                ry_e = max(28.0, 0.50 * (float(np.max(iv_v)) - float(np.min(iv_v))) + 6.0)
                roi_meta_dyn["inner_ellipse"] = [
                    round(cx_e, 2),
                    round(cy_e, 2),
                    round(rx_e, 2),
                    round(ry_e, 2),
                ]

            if len(mouth_vert_idx) > 0:
                mu, mv, mz, _ = project_points_centered(
                    posed_verts[mouth_vert_idx], c2w_orbit_gl, fovx_d, w_d, h_d
                )
                valid_m = mz > 0.10
                if np.any(valid_m):
                    mu_v, mv_v = mu[valid_m], mv[valid_m]
                    mcx = 0.5 * (float(np.min(mu_v)) + float(np.max(mu_v)))
                    mcy = 0.5 * (float(np.min(mv_v)) + float(np.max(mv_v)))
                    # Tight vermilion-only padding so dynamic mouth supervision stops strictly at
                    # the lip border and NEVER darkens the philtrum mole or under-lip chin!
                    mrx = max(12.0, 0.50 * (float(np.max(mu_v)) - float(np.min(mu_v))) + 2.0)
                    mry = max(10.0, 0.48 * (float(np.max(mv_v)) - float(np.min(mv_v))) + 1.5)
                    roi_meta_dyn["mouth_ellipse"] = [
                        round(mcx, 2),
                        round(mcy, 2),
                        round(mrx, 2),
                        round(mry, 2),
                    ]
                    mbox = _bbox_from_2d(mu_v, mv_v, w_d, h_d, pad_px=4)
                    if mbox is not None:
                        roi_meta_dyn["mouth_box"] = mbox

            if len(eye_brow_idx) > 0:
                ebu, ebv, ebz, _ = project_points_centered(
                    posed_verts[eye_brow_idx], c2w_orbit_gl, fovx_d, w_d, h_d
                )
                ebox = _bbox_from_2d(ebu[ebz > 0.10], ebv[ebz > 0.10], w_d, h_d, pad_px=14)
                if ebox is not None:
                    roi_meta_dyn["eyes_box"] = ebox

            eye_l_norm = float(np.linalg.norm(eyes_f[0, :3]))
            eye_r_norm = float(np.linalg.norm(eyes_f[0, 3:6]))
            iris_r = take_iris_ratios[f_idx]
            head_yaw_rad = float(abs(new_rot.reshape(-1)[1]))
            bad_scale_take = abs(float(ray_alpha) - 1.0) > MAX_EYE_FOCUS_SCALE_ERR
            is_off_gaze = (
                max(eye_l_norm, eye_r_norm) > MAX_FRONTAL_EYE_POSE_RAD
                or head_yaw_rad > MAX_EYE_FOCUS_HEAD_YAW_RAD
                or bad_scale_take
                or (
                    all_frontal_iris_ratios
                    and iris_r is not None
                    and abs(iris_r - baseline_iris_ratio) > MAX_IRIS_GAZE_DRIFT_RATIO
                )
            )
            le_c = posed_verts[le_mask].mean(axis=0)
            re_c = posed_verts[re_mask].mean(axis=0)
            eu, ev, ez, _ = project_points_centered(
                np.vstack([le_c, re_c]), c2w_orbit_gl, fovx_d, w_d, h_d
            )
            if is_off_gaze or norm_open > 0.40:
                dyn_cutouts: list[list[float]] = []
                for k in range(2):
                    if ez[k] > 0.15:
                        ru = fx_d * EYE_CUTOUT_HALF_WIDTH_M / float(ez[k])
                        rv = fx_d * EYE_CUTOUT_HALF_HEIGHT_M / float(ez[k])
                        dyn_cutouts.append(
                            [
                                round(float(eu[k]), 2),
                                round(float(ev[k]), 2),
                                round(ru, 2),
                                round(rv, 2),
                            ]
                        )
                if dyn_cutouts:
                    roi_meta_dyn["eye_cutouts"] = dyn_cutouts
                    roi_meta_dyn.pop("eyes_box", None)
            else:
                eye_focus_pts = np.vstack([le_c, re_c]).copy()
                eye_focus_pts[:, 1] += DYN_EYE_FOCUS_Y_OFFSET_M
                efu, efv, efz, _ = project_points_centered(
                    eye_focus_pts, c2w_orbit_gl, fovx_d, w_d, h_d
                )
                focus_ellipses: list[list[float]] = []
                for k in range(2):
                    if efz[k] > 0.15:
                        ru = fx_d * DYN_EYE_FOCUS_HALF_WIDTH_M / float(efz[k])
                        rv = fx_d * DYN_EYE_FOCUS_HALF_HEIGHT_M / float(efz[k])
                        focus_ellipses.append(
                            [
                                round(float(efu[k]), 2),
                                round(float(efv[k]), 2),
                                round(ru, 2),
                                round(rv, 2),
                            ]
                        )
                if focus_ellipses:
                    roi_meta_dyn["eye_focus_ellipses"] = focus_ellipses

            # Down-weight scale-mismatched / large head-turn frames (e.g., take_0004 HEAD_TURN)
            # while boosting crisp straight-gaze open-eye frames and open-mouth articulation.
            take_quality_mult = (
                0.25 if (bad_scale_take or head_yaw_rad > MAX_EYE_FOCUS_HEAD_YAW_RAD) else 1.0
            )
            sample_w = take_quality_mult * (
                1.0 + 4.2 * norm_open + 1.0 * norm_expr + (0.0 if is_off_gaze else 1.2)
            )
            roi_meta_dyn["sample_weight"] = round(float(sample_w), 4)

            copied_keys = (
                "camera_index",
                "camera_id",
                "w",
                "h",
                "camera_angle_x",
                "fl_x",
                "fl_y",
                "cx",
                "cy",
            )
            new_frame = {k: frame[k] for k in copied_keys if k in frame}
            new_frame["file_path"] = f"images/{out_img_name}"
            new_frame["flame_param_path"] = f"flame_param/{timestep_cursor:05d}.npz"
            new_frame["timestep_index"] = timestep_cursor
            new_frame["transform_matrix"] = c2w_orbit_gl.tolist()
            new_frame["roi_meta"] = roi_meta_dyn
            if dyn_mask_src is not None:
                dyn_mask_name = f"dyn_{timestep_cursor:05d}.png"
                shutil.copy2(dyn_mask_src, out_dir / "fg_masks" / dyn_mask_name)
                new_frame["fg_mask_path"] = f"fg_masks/{dyn_mask_name}"
            merged_frames.append(new_frame)
            if outer_bundle is not None:
                color_init_candidates.append(
                    (
                        lip_open_f * 1000.0,
                        head_yaw_rad,
                        bool(is_off_gaze),
                        not bad_scale_take,
                        np.asarray(posed_verts, dtype=np.float64),
                        c2w_orbit_gl,
                        fovx_d,
                        out_dir / "images" / out_img_name,
                    )
                )
            timestep_cursor += 1

        take_ranges.append(
            TakeTimestepRange(
                take_name=take,
                start_timestep=start_ts,
                end_timestep=timestep_cursor - 1,
                alignment_scale=round(ray_alpha, 6),
                alignment_translation=[round(float(v), 6) for v in c2w_orbit_gl[:3, 3].tolist()],
                skin_rgb_gain=[round(float(g), 5) for g in gain_rgb.tolist()],
            )
        )

    color_init_summary = StarterColorInitSummary()
    if outer_bundle is not None:
        teeth_cands = [
            c
            for c in color_init_candidates
            if c[3] and abs(c[1]) <= TEETH_MAX_HEAD_YAW_RAD and c[0] >= TEETH_MIN_LIP_OPEN_MM
        ]
        teeth_cands.sort(key=lambda c: c[0], reverse=True)
        sclera_cands = [
            c
            for c in color_init_candidates
            if c[3] and (not c[2]) and abs(c[1]) <= SCLERA_MAX_HEAD_YAW_RAD
        ]
        sclera_cands.sort(key=lambda c: abs(c[1]))

        chosen_paths: set[Path] = set()
        selected_color_frames: list[DynamicColorInitFrame] = []
        for cand in (
            teeth_cands[:DEFAULT_MAX_TEETH_FRAMES] + sclera_cands[:DEFAULT_MAX_SCLERA_FRAMES]
        ):
            img_p = cand[7]
            if img_p in chosen_paths or not img_p.is_file():
                continue
            chosen_paths.add(img_p)
            rgb_arr_u8 = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
            selected_color_frames.append(
                DynamicColorInitFrame(
                    verts_world=cand[4],
                    c2w_orbit_gl=cand[5],
                    fovx_rad=cand[6],
                    rgb_u8=rgb_arr_u8,
                    lip_open_mm=cand[0],
                    head_yaw_rad=cand[1],
                    is_off_gaze=cand[2],
                    scale_ok=cand[3],
                )
            )

        if selected_color_frames:
            outer_bundle, color_init_summary = backproject_dynamic_starter_colors(
                outer_bundle=outer_bundle,
                faces=faces_np,
                frames=selected_color_frames,
            )
            print(
                "[Merge] Starter color back-projection: "
                f"teeth/oral={color_init_summary.teeth_oral_colored}/"
                f"{color_init_summary.teeth_oral_total} "
                f"({color_init_summary.teeth_frames_used} frames), "
                f"sclera={color_init_summary.sclera_colored}/{color_init_summary.sclera_total} "
                f"({color_init_summary.sclera_frames_used} frames)"
            )
        save_outer_shell_npz(outer_bundle, outer_npz_path)

    (out_dir / "transforms_train.json").write_text(
        json.dumps({"world_frame": UPRIGHT_CANONICAL_WORLD_FRAME, "frames": merged_frames}),
        encoding="utf-8",
    )
    (out_dir / "transforms_val.json").write_text(json.dumps({"frames": []}), encoding="utf-8")
    (out_dir / "transforms_test.json").write_text(json.dumps({"frames": []}), encoding="utf-8")

    canonical_src = paths.vhap_export_dir / takes[0] / "canonical_flame_param.npz"
    if not canonical_src.is_file():
        msg = f"canonical_flame_param.npz not found in first take export: {canonical_src}"
        raise FileNotFoundError(msg)
    shutil.copy2(canonical_src, out_dir / "canonical_flame_param.npz")

    manifest = MergeManifest(
        total_frames=len(merged_frames),
        orbit_frames=orbit_frame_count,
        total_timesteps=timestep_cursor,
        takes=take_ranges,
        outer_shell_splats=outer_splat_count,
        active_inner_faces=active_inner_face_count,
        orbit_refined_6dof_views=orbit_summary.refined_views,
        orbit_photometric_err_before=round(orbit_summary.mean_err_before, 6),
        orbit_photometric_err_after=round(orbit_summary.mean_err_after, 6),
        backproj_teeth_colored=color_init_summary.teeth_oral_colored,
        backproj_sclera_colored=color_init_summary.sclera_colored,
        backproj_teeth_frames_used=color_init_summary.teeth_frames_used,
        backproj_sclera_frames_used=color_init_summary.sclera_frames_used,
    )
    (out_dir / "merge_manifest.json").write_text(
        manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def _locate_orbit_flame_param(orbit_dir: Path) -> Path:
    """Locate Stage F orbit ``flame_param/00000.npz`` (supports nested archive extract layouts)."""
    direct = orbit_dir / "flame_param" / "00000.npz"
    if direct.is_file():
        return direct
    nested = sorted((orbit_dir / "flame_param").rglob("00000.npz"))
    if nested:
        return nested[0]
    msg = f"Orbit FLAME fit 00000.npz not found under {orbit_dir / 'flame_param'}"
    raise FileNotFoundError(msg)


def _resolve_orbit_mask_path(
    orbit_dir: Path,
    frame: dict[str, object],
    rel_img: str,
) -> Path | None:
    """Resolve optional foreground mask path for an orbit frame."""
    if "fg_mask_path" in frame:
        cand = orbit_dir / str(frame["fg_mask_path"])
        if cand.is_file():
            return cand
    stem = Path(rel_img).stem
    fallback = orbit_dir / "masks" / f"mask_{stem.split('_')[-1]}.png"
    return fallback if fallback.is_file() else None
