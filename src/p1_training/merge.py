"""Merge 210 static orbit views (Stage F) and VHAP-tracked dynamic takes into one GV dataset.

Upgrades over raw DynamicNerf merging:
1. Subpixel principal-point recentering of COLMAP orbit images/masks so centered GaussianAvatars
   pinhole rasterization aligns 0.00px with Stage-E ``avatar_360.ply``.
2. Precomputed P0 360-degree outer-shell staging (``outer_shell.npz``) for in-training CUDA
   co-rasterization and unified single-file ``gv_avatar.bin`` export.
3. Skull-neutral cranial Umeyama alignment immune to frame-0 jaw opening or facial expressions.
4. Per-take foreground facial skin white-balance & exposure harmonization to match orbit lighting.
5. Gaze-deconflicted 2D spatial supervision metadata (``roi_meta``): masks out ``orbit``'s
   down-right eyeball aperture and any off-gaze dynamic frames while focusing dynamic supervision
   strictly inside the inner dynamic face (zero folded-arm sweater leakage).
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
from p1_training.enums import (
    JPEG_SAVE_QUALITY,
    OUTER_SHELL_ARCHIVE_NAME,
    WHITE_BG_VALUE,
    FlameTopologyConst,
)
from p1_training.outer_shell import (
    PROCEDURAL_TEETH_START_VID,
    InnerFaceAnatomy,
    build_outer_shell_bundle,
    derive_inner_face_anatomy,
    evaluate_inner_face_weight,
    save_outer_shell_npz,
)
from p1_training.schemas import MergeManifest, P1PipelinePaths, TakeTimestepRange

UPRIGHT_WORLD_FRAME = "upright_flame"
UPRIGHT_CANONICAL_WORLD_FRAME = "upright_canonical_flame"
UPRIGHT_WORLD_FLIP: NDArray[np.float64] = np.diag([1.0, -1.0, -1.0, 1.0])

SKIN_GAIN_MIN: float = 0.86
SKIN_GAIN_MAX: float = 1.16
EYE_CUTOUT_HALF_WIDTH_M: float = 0.0135
EYE_CUTOUT_HALF_HEIGHT_M: float = 0.0074
MAX_FRONTAL_EYE_POSE_RAD: float = 0.14
MAX_IRIS_GAZE_DRIFT_RATIO: float = 0.13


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
    """Resolve the exact 4x4 rigid transform from raw COLMAP world to upright canonical FLAME world.

    Args:
        orbit_dir: Stage A-F orbit dataset directory.

    Returns:
        4x4 rigid transformation matrix ``T_rawcol_to_upcan``.
    """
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
                mu_s = lm_raw.mean(axis=0)
                mu_d = lm_can_up.mean(axis=0)
                u_mat, _, vt_mat = np.linalg.svd((lm_raw - mu_s).T @ (lm_can_up - mu_d))
                rot = vt_mat.T @ u_mat.T
                if float(np.linalg.det(rot)) < 0.0:
                    vt_mat[-1, :] *= -1.0
                    rot = vt_mat.T @ u_mat.T
                trans = mu_d - rot @ mu_s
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
    """Shift an image calibrated at ``(cx, cy)`` so its principal point sits at ``(W/2, H/2)``.

    In PIL's inverse affine mapping ``src_x = dst_x + a, src_y = dst_y + b``, setting
    ``a = cx - W/2`` and ``b = cy - H/2`` moves a feature at ``(cx + dx, cy + dy)`` to
    ``(W/2 + dx, H/2 + dy)``, matching ``GaussianAvatars``'s centered projection matrix.
    """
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
    c2w_cv = opengl_c2w.copy()
    c2w_cv[:3, 1:3] *= -1.0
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
        & (vert_w_in > 0.78)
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
    root_joint_j0 = (j_reg_np.astype(np.float64) @ v_template_np.astype(np.float64))[0]

    def _eval_verts(
        shape: NDArray[np.float32],
        expr: NDArray[np.float32],
        rot: NDArray[np.float32],
        neck: NDArray[np.float32],
        jaw: NDArray[np.float32],
        eyes: NDArray[np.float32],
        trans: NDArray[np.float32],
        static_off: NDArray[np.float32] | None = None,
    ) -> NDArray[np.float64]:
        def _t(arr: NDArray[np.float32]) -> torch.Tensor:
            return torch.from_numpy(np.asarray(arr, dtype=np.float32)).to(device)[None]

        s_off_t: torch.Tensor | None = None
        if static_off is not None:
            s_arr = np.asarray(static_off, dtype=np.float32)
            if s_arr.ndim == 2:
                s_arr = s_arr[None]
            if s_arr.shape[1] < len(v_template_np):
                pad = np.zeros(
                    (1, len(v_template_np) - s_arr.shape[1], 3),
                    dtype=np.float32,
                )
                s_arr = np.concatenate([s_arr, pad], axis=1)
            s_off_t = torch.from_numpy(s_arr).to(device)

        with torch.no_grad():
            res = flame_head(
                _t(shape),
                _t(expr),
                _t(rot),
                _t(neck),
                _t(jaw),
                _t(eyes),
                _t(trans),
                zero_centered_at_root_node=False,
                return_landmarks=False,
                return_verts_cano=False,
                static_offset=s_off_t,
            )
        verts_tensor = res[0] if isinstance(res, (tuple, list)) else res
        return cast(
            NDArray[np.float64],
            verts_tensor[0].detach().cpu().numpy().astype(np.float64),
        )

    orbit_fp_path = _locate_orbit_flame_param(paths.orbit_dir)
    orbit_fp = np.load(orbit_fp_path)
    shape_orbit = np.asarray(orbit_fp["shape"], dtype=np.float32).reshape(-1)
    static_offset_orbit = np.asarray(orbit_fp["static_offset"], dtype=np.float32)
    t_orbit0 = np.asarray(orbit_fp["translation"][0], dtype=np.float32)
    zero_3 = np.zeros(3, dtype=np.float32)
    zero_6 = np.zeros(6, dtype=np.float32)
    zero_expr = np.zeros(int(FlameTopologyConst.NUM_EXPR_PARAMS), dtype=np.float32)

    # Enforce strictly zero canonical rotations/expression at timestep 0 (orbit)
    np.savez(
        out_dir / "flame_param" / "00000.npz",
        translation=t_orbit0[None],
        rotation=zero_3[None],
        neck_pose=zero_3[None],
        jaw_pose=zero_3[None],
        eyes_pose=zero_6[None],
        shape=shape_orbit,
        expr=zero_expr[None],
        static_offset=static_offset_orbit,
    )

    n_shape = int(FlameTopologyConst.NUM_SHAPE_PARAMS)
    s_off_padded = np.zeros_like(v_template_np)
    raw_soff = static_offset_orbit[0] if static_offset_orbit.ndim == 3 else static_offset_orbit
    s_off_padded[: len(raw_soff)] = raw_soff[: len(v_template_np)]
    v_shaped_orbit = (
        v_template_np
        + np.einsum("l,vkl->vk", shape_orbit[:n_shape], shapedirs_np[:, :, :n_shape])
        + s_off_padded
    ).astype(np.float32)

    verts_orbit = _eval_verts(
        shape_orbit,
        zero_expr,
        zero_3,
        zero_3,
        zero_3,
        zero_6,
        t_orbit0,
        static_off=s_off_padded,
    )
    verts_orbit_skull_no_off = _eval_verts(
        shape_orbit,
        zero_expr,
        zero_3,
        zero_3,
        zero_3,
        zero_6,
        t_orbit0,
        static_off=None,
    )

    anatomy = derive_inner_face_anatomy(
        v_neutral_world=verts_orbit,
        v_shaped=v_shaped_orbit.astype(np.float64),
        j_regressor=j_reg_np.astype(np.float64),
        lbs_weights=lbs_np.astype(np.float64),
        neutral_translation=t_orbit0.astype(np.float64),
    )
    vert_w_in = evaluate_inner_face_weight(verts_orbit, anatomy)
    skin_vert_mask = _select_skin_vertex_mask(verts_orbit, anatomy, vert_w_in)
    cranial_mask = (np.arange(len(v_template_np)) < PROCEDURAL_TEETH_START_VID) & (
        lbs_np[:, 2] < 0.15
    )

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
        )
        save_outer_shell_npz(outer_bundle, outer_npz_path)
        outer_splat_count = int(len(outer_bundle.outer_pos_up))
        active_inner_face_count = int(len(outer_bundle.active_face_indices))
    elif outer_npz_path.exists():
        outer_npz_path.unlink()

    inner_vert_idx = np.where(vert_w_in > 0.10)[0]
    seam_vert_idx = np.where(vert_w_in > 0.02)[0]
    eye_brow_idx = np.where(
        (vert_w_in > 0.50)
        & (verts_orbit[:, 1] > float(anatomy.eye_mid[1]) - 0.020)
        & (verts_orbit[:, 1] < float(anatomy.eye_mid[1]) + 0.036)
        & (np.abs(verts_orbit[:, 0] - float(anatomy.eye_mid[0])) < 0.058)
    )[0]
    mouth_vert_idx = np.where(
        (np.arange(len(v_template_np)) >= PROCEDURAL_TEETH_START_VID)
        | (
            (vert_w_in > 0.50)
            & (verts_orbit[:, 1] < float(anatomy.eye_mid[1]) - 0.040)
            & (verts_orbit[:, 1] > anatomy.chin_bottom_y + 0.015)
            & (np.abs(verts_orbit[:, 0] - float(anatomy.eye_mid[0])) < 0.038)
        )
    )[0]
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

    for idx, frame in enumerate(orbit_raw_frames):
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

        out_img_name = f"orbit_{idx:04d}.jpg"
        composited.save(out_dir / "images" / out_img_name, quality=JPEG_SAVE_QUALITY)

        raw_c2w = np.asarray(frame["transform_matrix"], dtype=np.float64)
        if orbit_world_frame == UPRIGHT_CANONICAL_WORLD_FRAME:
            canon_c2w = raw_c2w
        elif orbit_world_frame == UPRIGHT_WORLD_FRAME:
            canon_c2w = t_col_to_upcan @ (UPRIGHT_WORLD_FLIP @ raw_c2w)
        else:
            canon_c2w = t_col_to_upcan @ raw_c2w

        width_i, height_i = composited.size
        fovx_i = float(cast(float, frame.get("camera_angle_x", shared_orbit_fovx)))

        cam_pos = canon_c2w[:3, 3]
        if cam_pos[2] > 0.30 and abs(cam_pos[0]) < 0.22:
            skin_sample = _sample_projected_skin_rgb(
                composited, verts_orbit, skin_vert_mask, canon_c2w, fovx_i
            )
            if skin_sample is not None:
                orbit_skin_samples.append(skin_sample)

        # Build gaze-deconflicted spatial ROI metadata for this orbit view
        roi_meta: dict[str, object] = {"is_orbit": True}
        eye_cutouts: list[list[float]] = []
        if cam_pos[2] > 0.04:
            eye_pts = np.vstack([anatomy.left_eye_center, anatomy.right_eye_center])
            eu, ev, ez, fx_i = project_points_centered(
                eye_pts, canon_c2w, fovx_i, width_i, height_i
            )
            for k in range(2):
                if ez[k] > 0.12:
                    ru = fx_i * EYE_CUTOUT_HALF_WIDTH_M / float(ez[k])
                    rv = fx_i * EYE_CUTOUT_HALF_HEIGHT_M / float(ez[k])
                    box_e = [
                        round(float(eu[k]), 2),
                        round(float(ev[k]), 2),
                        round(ru, 2),
                        round(rv, 2),
                    ]
                    eye_cutouts.append(box_e)
        if eye_cutouts:
            roi_meta["eye_cutouts"] = eye_cutouts
        if cam_pos[2] > 0.14 and len(seam_vert_idx) > 0:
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

    # First pass over takes: align pose, measure skin tone & baseline straight-gaze iris ratio
    take_prepared: list[
        tuple[
            str,
            Path,
            list[dict[str, object]],
            float,
            NDArray[np.float64],
            NDArray[np.float64],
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

        # Select calmest, lowest-expression frame for rigid skull Umeyama alignment
        best_score = float("inf")
        best_fp_idx = 0
        for f_idx, frame in enumerate(take_frames):
            fp_cand = np.load(take_export_dir / str(frame["flame_param_path"]))
            score = (
                float(np.linalg.norm(fp_cand["jaw_pose"]))
                + 0.12 * float(np.linalg.norm(fp_cand["expr"]))
                + 0.35 * float(np.linalg.norm(fp_cand["neck_pose"]))
            )
            if score < best_score:
                best_score = score
                best_fp_idx = f_idx

        fp_ref = np.load(take_export_dir / str(take_frames[best_fp_idx]["flame_param_path"]))
        verts_take_skull = _eval_verts(
            np.asarray(fp_ref["shape"], dtype=np.float32).reshape(-1),
            zero_expr,
            np.asarray(fp_ref["rotation"][0], dtype=np.float32),
            np.asarray(fp_ref["neck_pose"][0], dtype=np.float32),
            zero_3,
            zero_6,
            np.asarray(fp_ref["translation"][0], dtype=np.float32),
            static_off=None,
        )
        scale, rot_align, trans_align = compute_umeyama_similarity(
            verts_take_skull[cranial_mask],
            verts_orbit_skull_no_off[cranial_mask],
        )

        # Sample facial skin RGB across up to 8 frames of this take
        take_skin_samples: list[NDArray[np.float64]] = []
        sample_step = max(1, len(take_frames) // 8)
        for s_idx in range(0, len(take_frames), sample_step):
            sf = take_frames[s_idx]
            sfp = np.load(take_export_dir / str(sf["flame_param_path"]))
            s_rot, s_trans, s_c2w = transform_flame_pose_to_orbit(
                rot_vec=np.asarray(sfp["rotation"][0], dtype=np.float64),
                trans_vec=np.asarray(sfp["translation"][0], dtype=np.float64),
                c2w_mat=np.asarray(sf["transform_matrix"], dtype=np.float64),
                scale=scale,
                rot_align=rot_align,
                trans_align=trans_align,
                root_joint_j0=root_joint_j0,
            )
            s_verts = _eval_verts(
                shape_orbit,
                np.asarray(sfp["expr"][0], dtype=np.float32),
                s_rot,
                np.asarray(sfp["neck_pose"][0], dtype=np.float32),
                np.asarray(sfp["jaw_pose"][0], dtype=np.float32),
                np.asarray(sfp["eyes_pose"][0], dtype=np.float32),
                s_trans,
                static_off=s_off_padded,
            )
            s_img = Image.open(take_export_dir / str(sf["file_path"])).convert("RGB")
            default_fov = take_doc.get("camera_angle_x", 0.5)
            s_fovx = float(cast(float, sf.get("camera_angle_x", default_fov)))
            sk = _sample_projected_skin_rgb(s_img, s_verts, skin_vert_mask, s_c2w, s_fovx)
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
        for frame in take_frames:
            fp_f = np.load(take_export_dir / str(frame["flame_param_path"]))
            f_rot, f_trans, f_c2w = transform_flame_pose_to_orbit(
                rot_vec=np.asarray(fp_f["rotation"][0], dtype=np.float64),
                trans_vec=np.asarray(fp_f["translation"][0], dtype=np.float64),
                c2w_mat=np.asarray(frame["transform_matrix"], dtype=np.float64),
                scale=scale,
                rot_align=rot_align,
                trans_align=trans_align,
                root_joint_j0=root_joint_j0,
            )
            f_verts = _eval_verts(
                shape_orbit,
                np.asarray(fp_f["expr"][0], dtype=np.float32),
                f_rot,
                np.asarray(fp_f["neck_pose"][0], dtype=np.float32),
                np.asarray(fp_f["jaw_pose"][0], dtype=np.float32),
                np.asarray(fp_f["eyes_pose"][0], dtype=np.float32),
                f_trans,
                static_off=s_off_padded,
            )
            img_arr = np.asarray(
                Image.open(take_export_dir / str(frame["file_path"])).convert("RGB"),
                dtype=np.uint8,
            )
            h_f, w_f = img_arr.shape[:2]
            default_fov_f = take_doc.get("camera_angle_x", 0.5)
            fovx_f = float(cast(float, frame.get("camera_angle_x", default_fov_f)))
            le_c = f_verts[le_mask].mean(axis=0)
            re_c = f_verts[re_mask].mean(axis=0)
            eu, ev, ez, fx_f = project_points_centered(
                np.vstack([le_c, re_c]), f_c2w, fovx_f, w_f, h_f
            )
            ratios_lr: list[float] = []
            for k in range(2):
                if ez[k] > 0.15:
                    ru = fx_f * EYE_CUTOUT_HALF_WIDTH_M / float(ez[k])
                    rv = fx_f * EYE_CUTOUT_HALF_HEIGHT_M / float(ez[k])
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
                scale,
                rot_align,
                trans_align,
                skin_gain,
                take_iris_ratios,
            )
        )

    baseline_iris_ratio = (
        float(np.median(all_frontal_iris_ratios)) if all_frontal_iris_ratios else 0.0
    )

    for (
        take,
        take_export_dir,
        take_frames,
        scale,
        rot_align,
        trans_align,
        skin_gain,
        take_iris_ratios,
    ) in take_prepared:
        start_ts = timestep_cursor
        for f_idx, frame in enumerate(take_frames):
            fp = np.load(take_export_dir / str(frame["flame_param_path"]))
            c2w = np.asarray(frame["transform_matrix"], dtype=np.float64)
            new_rot, new_trans, new_c2w = transform_flame_pose_to_orbit(
                rot_vec=np.asarray(fp["rotation"][0], dtype=np.float64),
                trans_vec=np.asarray(fp["translation"][0], dtype=np.float64),
                c2w_mat=c2w,
                scale=scale,
                rot_align=rot_align,
                trans_align=trans_align,
                root_joint_j0=root_joint_j0,
            )
            neck_f = np.asarray(fp["neck_pose"], dtype=np.float32)
            jaw_f = np.asarray(fp["jaw_pose"], dtype=np.float32)
            eyes_f = np.asarray(fp["eyes_pose"], dtype=np.float32)
            expr_f = np.asarray(fp["expr"], dtype=np.float32)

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
            harmonized = composite_over_white(img_src, dyn_mask_src, fg_rgb_gain=skin_gain)
            out_img_name = f"dyn_{timestep_cursor:05d}.jpg"
            harmonized.save(out_dir / "images" / out_img_name, quality=JPEG_SAVE_QUALITY)

            w_d, h_d = harmonized.size
            fovx_d = float(cast(float, frame["camera_angle_x"]))
            posed_verts = _eval_verts(
                shape_orbit,
                expr_f[0],
                new_rot,
                neck_f[0],
                jaw_f[0],
                eyes_f[0],
                new_trans,
                static_off=s_off_padded,
            )

            iu, iv, iz, fx_d = project_points_centered(
                posed_verts[inner_vert_idx], new_c2w, fovx_d, w_d, h_d
            )
            valid_in = iz > 0.10
            roi_meta_dyn: dict[str, object] = {"is_orbit": False}
            if np.any(valid_in):
                iu_v, iv_v = iu[valid_in], iv[valid_in]
                cx_e = 0.5 * (float(np.min(iu_v)) + float(np.max(iu_v)))
                cy_e = 0.5 * (float(np.min(iv_v)) + float(np.max(iv_v)))
                rx_e = max(24.0, 0.52 * (float(np.max(iu_v)) - float(np.min(iu_v))) + 10.0)
                ry_e = max(28.0, 0.52 * (float(np.max(iv_v)) - float(np.min(iv_v))) + 10.0)
                roi_meta_dyn["inner_ellipse"] = [
                    round(cx_e, 2),
                    round(cy_e, 2),
                    round(rx_e, 2),
                    round(ry_e, 2),
                ]
                fbox_d = _bbox_from_2d(iu_v, iv_v, w_d, h_d, pad_px=14)
                if fbox_d is not None:
                    roi_meta_dyn["face_box"] = fbox_d

            if len(mouth_vert_idx) > 0:
                mu, mv, mz, _ = project_points_centered(
                    posed_verts[mouth_vert_idx], new_c2w, fovx_d, w_d, h_d
                )
                mbox = _bbox_from_2d(mu[mz > 0.10], mv[mz > 0.10], w_d, h_d, pad_px=18)
                if mbox is not None:
                    roi_meta_dyn["mouth_box"] = mbox

            if len(eye_brow_idx) > 0:
                ebu, ebv, ebz, _ = project_points_centered(
                    posed_verts[eye_brow_idx], new_c2w, fovx_d, w_d, h_d
                )
                ebox = _bbox_from_2d(ebu[ebz > 0.10], ebv[ebz > 0.10], w_d, h_d, pad_px=16)
                if ebox is not None:
                    roi_meta_dyn["eyes_box"] = ebox

            # Zero out eye aperture supervision on off-gaze dynamic frames (e.g. reading prompts)
            eye_l_norm = float(np.linalg.norm(eyes_f[0, :3]))
            eye_r_norm = float(np.linalg.norm(eyes_f[0, 3:6]))
            iris_r = take_iris_ratios[f_idx]
            is_off_gaze = max(eye_l_norm, eye_r_norm) > MAX_FRONTAL_EYE_POSE_RAD or (
                all_frontal_iris_ratios
                and iris_r is not None
                and abs(iris_r - baseline_iris_ratio) > MAX_IRIS_GAZE_DRIFT_RATIO
            )
            if is_off_gaze:
                le_c = posed_verts[le_mask].mean(axis=0)
                re_c = posed_verts[re_mask].mean(axis=0)
                eu, ev, ez, _ = project_points_centered(
                    np.vstack([le_c, re_c]), new_c2w, fovx_d, w_d, h_d
                )
                dyn_cutouts: list[list[float]] = []
                for k in range(2):
                    if ez[k] > 0.15:
                        ru = fx_d * EYE_CUTOUT_HALF_WIDTH_M / float(ez[k])
                        rv = fx_d * EYE_CUTOUT_HALF_HEIGHT_M / float(ez[k])
                        cut_box = [
                            round(float(eu[k]), 2),
                            round(float(ev[k]), 2),
                            round(ru, 2),
                            round(rv, 2),
                        ]
                        dyn_cutouts.append(cut_box)
                if dyn_cutouts:
                    roi_meta_dyn["eye_cutouts"] = dyn_cutouts
                    roi_meta_dyn.pop("eyes_box", None)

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
            new_frame["transform_matrix"] = new_c2w.tolist()
            new_frame["roi_meta"] = roi_meta_dyn
            if dyn_mask_src is not None:
                dyn_mask_name = f"dyn_{timestep_cursor:05d}.png"
                shutil.copy2(dyn_mask_src, out_dir / "fg_masks" / dyn_mask_name)
                new_frame["fg_mask_path"] = f"fg_masks/{dyn_mask_name}"
            merged_frames.append(new_frame)
            timestep_cursor += 1

        take_ranges.append(
            TakeTimestepRange(
                take_name=take,
                start_timestep=start_ts,
                end_timestep=timestep_cursor - 1,
                alignment_scale=round(scale, 6),
                alignment_translation=[round(float(v), 6) for v in trans_align.tolist()],
                skin_rgb_gain=[round(float(g), 5) for g in skin_gain.tolist()],
            )
        )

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
