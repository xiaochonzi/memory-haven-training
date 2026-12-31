"""Export end-to-end trained GaussianAvatars checkpoint to WebGL2 FLAME binaries (GVA2/FLM1/DRV1).

Exports the genuine end-to-end GPU-trained inner FLAME Gaussians (eyeballs, eyelids, lips, teeth,
oral mucosa, and inner facial skin) co-rasterized with the P0 360-degree outer shell into a single
unified ``gv_avatar.bin`` (``GVA2`` SH3) and extended ``flame_model.bin`` (``FLM1``), enforcing
3D Partition-of-Unity opacity, flush perimeter manifold alignment, subsurface filler rejection,
perimeter radiance harmonization, and subject-calibrated straight-ahead viewer eye contact.
"""

from __future__ import annotations

import os
import struct
import sys
from argparse import Namespace
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from p1_training.assets import require_flame_assets
from p1_training.enums import (
    OUTER_SHELL_ARCHIVE_NAME,
    FlameTopologyConst,
    TrainingConst,
    WebAssetFormat,
    WebBinaryMagic,
)
from p1_training.flame_topology import (
    LIP_INSIDE_RING_LOWER_VIDS,
    LIP_INSIDE_RING_UPPER_VIDS,
    UPPER_TEETH_FACE_START,
    resolve_topology_for_mesh,
)
from p1_training.outer_shell import (
    SH0_C0,
    OuterShellBundle,
    compute_triangle_frames,
    derive_inner_face_anatomy,
    evaluate_inner_face_weight,
    load_outer_shell_npz,
)
from p1_training.schemas import MergeManifest, P1PipelinePaths, WebExportSummary
from p1_training.web_codec import (
    ReducedBlendshapesData,
    compress_gv_avatar_bytes,
    encode_gvb1_bytes,
)

LEGACY_WEB_TAKE_FILENAMES: dict[str, str] = {
    "take_0002": "drive_take2.bin",
    "take_0005": "drive_take5.bin",
}

MIN_EXPORT_INNER_OPACITY: float = 0.008
MAX_EXPORT_WORLD_SCALE_M: float = 0.0055
MAX_EXPORT_EYE_WORLD_SCALE_M: float = 0.0014
MAX_EXPORT_EYEBALL_WORLD_SCALE_M: float = 0.0012
MAX_EXPORT_EYE_OUTWARD_NORMAL_M: float = 0.0016
MAX_EXPORT_EYEBALL_OUTWARD_NORMAL_M: float = 0.0004
MAX_EXPORT_SKIN_OUTWARD_NORMAL_M: float = 0.0035
MAX_EXPORT_INWARD_NORMAL_M: float = -0.0140
MAX_EXPORT_ORAL_SH1_ABS: float = 0.08
TARGET_STRAIGHT_GAZE_ELEV_RAD: float = -0.015
MAX_IRIS_CALIBRATED_PITCH_RAD: float = 0.085
MIN_IRIS_CALIBRATED_PITCH_RAD: float = -0.085
GAZE_COMPOSITE_GRID_SIZE: int = 129
GAZE_COMPOSITE_HALF_M: float = 0.016
GAZE_COMPOSITE_MIN_OPACITY: float = 0.06
GAZE_COMPOSITE_MIN_Z_OFFSET_M: float = -0.002
GAZE_COMPOSITE_SCALE_SIGMA_RATIO: float = 1.45
GAZE_COMPOSITE_STAMP_STEP_PX: float = 0.75
GAZE_COMPOSITE_MAX_STAMP_IDX: int = 9
GAZE_BAND_Y_MIN_M: float = -0.0032
GAZE_BAND_Y_MAX_M: float = 0.0005
GAZE_SIDE_BAND_X_INNER_M: float = 0.0025
GAZE_SIDE_BAND_X_OUTER_M: float = 0.0085
GAZE_CENTER_BAND_X_MAX_M: float = 0.0030
GAZE_LOWER_RIM_Y_MIN_M: float = -0.0038
GAZE_LOWER_RIM_Y_MAX_M: float = -0.0014
GAZE_LOWER_RIM_X_MAX_M: float = 0.0035
GAZE_YAW_SEARCH_LIMIT_DEG: int = 14
GAZE_YAW_IMBALANCE_PENALTY: float = 0.80
GAZE_MAX_CALIBRATED_YAW_DEG: float = 12.0
GAZE_MAX_VERGENCE_DELTA_DEG: float = 1.5
GAZE_PITCH_SEARCH_MIN_DEG: float = -1.5
GAZE_PITCH_SEARCH_MAX_DEG: float = 3.0
GAZE_PITCH_REF_WARMTH_DEG: float = 2.0
GAZE_MAX_LOWER_WARMTH_RISE: float = 0.008
GAZE_PITCH_STEP_DEG: float = 0.5
GAZE_MIN_EYE_SPLATS: int = 32
PERIMETER_WHITE_MATTE_LUMA_MIN: float = 0.96
PERIMETER_WHITE_MATTE_SAT_MAX: float = 0.05
PERIMETER_OUTSIDE_W_CUTOFF: float = 0.02
PERIMETER_MANIFOLD_WEIGHT_MAX: float = 0.92
ORAL_DOME_ANCHOR_FACE_OFFSET: int = 7
ORAL_DOME_WIDTH_RATIO: float = 0.84
ORAL_DOME_RECESS_M: float = 0.006
ORAL_DOME_DEPTH_M: float = 0.018
ORAL_DOME_LOWER_DROP_M: float = 0.012
ORAL_DOME_SPLAT_SCALE_M: float = 0.0026
ORAL_DOME_OPACITY: float = 0.97
ORAL_DOME_RGB: tuple[float, float, float] = (0.055, 0.020, 0.020)
SUBMENTAL_SPARSE_FACE_OPACITY_THRESH: float = 2.6
SUBMENTAL_EMPTY_FACE_OPACITY_THRESH: float = 0.55
SUBMENTAL_SEAL_OPACITY_EMPTY: float = 0.94
SUBMENTAL_SEAL_OPACITY_BACKING: float = 0.88
SUBMENTAL_SEAL_TANGENT_SCALE_RATIO: float = 0.78
SUBMENTAL_SEAL_NORMAL_SCALE_RATIO: float = 0.16
SUBMENTAL_SEAL_BACKING_OFFSET_RATIO: float = -0.16
SUBMENTAL_SKIN_LUMA_MIN: float = 0.34
SUBMENTAL_SKIN_LUMA_MAX: float = 0.78
SUBMENTAL_SKIN_WARMTH_MIN: float = 0.03
SUBMENTAL_KNN_K: int = 32
MAX_EXPORT_TANGENTIAL_M: float = 0.0085
NECK_NOD_DAMPING: float = 0.55
MAX_NECK_NOD_RAD: float = 0.115
MAX_EYES_POSE_RAD: float = 0.085
MAX_FRONTAL_GAZE_PITCH_RAD: float = 0.090
MIN_FRONTAL_GAZE_PITCH_RAD: float = -0.040
NEUTRAL_CALM_EXPR_BLEND: float = 0.35
MAX_EXPORT_SH_REST_ABS: float = 0.35
MAX_EXPORT_EYEBALL_SH_REST_ABS: float = 0.55
CORE_SKIN_SH_HIGH_KEEP: float = 0.70
PERIMETER_POU_MAX_W: float = 0.75
PERIMETER_POU_ALPHA_CAP: float = 0.92


def pack_flame_model_bytes(
    *,
    v_shaped_fixed: NDArray[np.float32],
    expr_dirs: NDArray[np.float32],
    posedirs: NDArray[np.float32],
    j_regressor: NDArray[np.float32],
    lbs_weights: NDArray[np.float32],
    parents: NDArray[np.int32],
    faces: NDArray[np.int32],
) -> bytes:
    """Serialize subject-baked FLAME-2023 model tensors into the ``FLM1`` binary format."""
    nv = int(v_shaped_fixed.shape[0])
    nf = int(faces.shape[0])
    nj = int(parents.shape[0])
    nexpr = int(expr_dirs.shape[0])
    npose = int(posedirs.shape[0])
    header = WebBinaryMagic.FLAME_MODEL.value.encode("ascii") + struct.pack(
        "<6I", nv, nf, nj, nexpr, npose, 0
    )
    parts = [
        header,
        np.ascontiguousarray(v_shaped_fixed, dtype="<f4").tobytes(),
        np.ascontiguousarray(expr_dirs, dtype="<f4").tobytes(),
        np.ascontiguousarray(posedirs, dtype="<f4").tobytes(),
        np.ascontiguousarray(j_regressor, dtype="<f4").tobytes(),
        np.ascontiguousarray(lbs_weights, dtype="<f4").tobytes(),
        np.ascontiguousarray(parents, dtype="<i4").tobytes(),
        np.ascontiguousarray(faces, dtype="<i4").tobytes(),
    ]
    return b"".join(parts)


def pack_gv_avatar_bytes(
    *,
    local_xyz: NDArray[np.float32],
    local_rot_wxyz: NDArray[np.float32],
    local_scale: NDArray[np.float32],
    opacity: NDArray[np.float32],
    dc: NDArray[np.float32],
    sh_rest_channel_major: NDArray[np.float32],
    binding: NDArray[np.int32],
    num_faces: int,
) -> bytes:
    """Serialize triangle-bound GaussianAvatars parameters into the ``GVA2`` binary format."""
    n_splats = int(local_xyz.shape[0])
    header = WebBinaryMagic.GV_AVATAR_SH3.value.encode("ascii") + struct.pack(
        "<3I", n_splats, num_faces, 0
    )
    parts = [
        header,
        np.ascontiguousarray(local_xyz, dtype="<f4").tobytes(),
        np.ascontiguousarray(local_rot_wxyz, dtype="<f4").tobytes(),
        np.ascontiguousarray(local_scale, dtype="<f4").tobytes(),
        np.ascontiguousarray(opacity.reshape(n_splats), dtype="<f4").tobytes(),
        np.ascontiguousarray(dc.reshape(n_splats, 3), dtype="<f4").tobytes(),
        np.ascontiguousarray(sh_rest_channel_major.reshape(n_splats, 45), dtype="<f4").tobytes(),
        np.ascontiguousarray(binding.reshape(n_splats), dtype="<i4").tobytes(),
    ]
    return b"".join(parts)


def pack_drive_track_bytes(frames_118: NDArray[np.float32]) -> bytes:
    """Serialize a ``(T, 118)`` FLAME driving sequence into the ``DRV1`` binary format."""
    stride = int(FlameTopologyConst.DRIVE_STRIDE)
    if frames_118.ndim != 2 or frames_118.shape[1] != stride:
        msg = f"Expected drive array shape (T, {stride}), got {frames_118.shape}"
        raise ValueError(msg)
    header = WebBinaryMagic.DRIVE_TRACK.value.encode("ascii") + struct.pack(
        "<2I", int(frames_118.shape[0]), stride
    )
    return header + np.ascontiguousarray(frames_118, dtype="<f4").tobytes()


def extend_flame_tensors_with_outer_anchors(
    *,
    v_shaped_fixed: NDArray[np.float32],
    expr_dirs: NDArray[np.float32],
    posedirs: NDArray[np.float32],
    j_regressor: NDArray[np.float32],
    lbs_weights: NDArray[np.float32],
    faces: NDArray[np.int32],
    outer_bundle: OuterShellBundle,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.int32],
]:
    """Append the 5 rigid LBS anchor triangles (+15 verts, +5 faces) to FLM1 tensors."""
    n_add = int(outer_bundle.anchor_v_shaped.shape[0])
    n_expr = int(expr_dirs.shape[0])
    n_pose = int(posedirs.shape[0])
    nj = int(j_regressor.shape[0])

    v_ext = np.concatenate([v_shaped_fixed, outer_bundle.anchor_v_shaped], axis=0).astype(
        np.float32
    )
    expr_ext = np.hstack([expr_dirs, np.zeros((n_expr, n_add * 3), dtype=np.float32)]).astype(
        np.float32
    )
    pose_ext = np.hstack([posedirs, np.zeros((n_pose, n_add * 3), dtype=np.float32)]).astype(
        np.float32
    )
    jreg_ext = np.hstack([j_regressor, np.zeros((nj, n_add), dtype=np.float32)]).astype(np.float32)
    lbs_ext = np.concatenate([lbs_weights, outer_bundle.anchor_lbs_weights], axis=0).astype(
        np.float32
    )
    faces_ext = np.concatenate([faces, outer_bundle.anchor_faces], axis=0).astype(np.int32)
    return v_ext, expr_ext, pose_ext, jreg_ext, lbs_ext, faces_ext


def calibrate_frontal_eyes_pose_from_trained_iris(
    *,
    local_xyz: NDArray[np.float32],
    opacity: NDArray[np.float32],
    dc: NDArray[np.float32],
    binding: NDArray[np.int32],
    v_shaped_fixed: NDArray[np.float32],
    j_regressor: NDArray[np.float32],
    lbs_weights: NDArray[np.float32],
    base_faces: NDArray[np.int32],
    canonical_translation: NDArray[np.float32],
    fallback_eyes_pose: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Align both trained dark-iris centroids to straight-ahead eye contact for a level web camera.

    Handheld phone recordings are often held slightly below eye level, causing ``median(eyes_pose)``
    to pitch both eyeballs downward by 4-10 deg when played on a pitch=0 web camera. Measuring the
    opacity-weighted dark-iris centroid directly on the exported eyeball splats (at ``eyes_pose=0``)
    and solving per-eye pitch around FLAME ``+X`` aligns both eyes symmetrically to straight-ahead
    eye contact without exposing lower sclera crescents.
    """
    n_base_faces = int(len(base_faces))
    inner_mask = (binding >= 0) & (binding < n_base_faces)
    if not np.any(inner_mask):
        return fallback_eyes_pose.astype(np.float32).copy()

    v_world0 = v_shaped_fixed.astype(np.float64) + canonical_translation.astype(np.float64).reshape(
        1, 3
    )
    f_centers, f_mats, f_scales = compute_triangle_frames(v_world0, base_faces)
    topo = resolve_topology_for_mesh(base_faces, lbs_weights.astype(np.float64))
    joints = j_regressor.astype(np.float64) @ v_world0  # (5, 3): 3=left_eye, 4=right_eye

    in_bind = binding[inner_mask]
    is_eb = topo.eyeball_faces[in_bind]
    if int(np.count_nonzero(is_eb)) < 16:
        return fallback_eyes_pose.astype(np.float32).copy()

    eb_bind = in_bind[is_eb]
    eb_lxyz = (
        local_xyz[inner_mask][is_eb].astype(np.float64)
        * np.maximum(f_scales[eb_bind], 1e-5)[:, None]
    )
    eb_wxyz = f_centers[eb_bind] + np.einsum("nij,nj->ni", f_mats[eb_bind], eb_lxyz)
    eb_op = opacity[inner_mask][is_eb].astype(np.float64)
    eb_rgb = np.clip(0.5 + SH0_C0 * dc[inner_mask][is_eb].astype(np.float64), 0.0, 1.0)
    eb_luma = 0.299 * eb_rgb[:, 0] + 0.587 * eb_rgb[:, 1] + 0.114 * eb_rgb[:, 2]

    out_pose = fallback_eyes_pose.astype(np.float64).copy()
    for eye_idx, joint_idx in ((0, 3), (3, 4)):
        j_pos = joints[joint_idx]
        rel = eb_wxyz - j_pos[None, :]
        # Assign splats strictly to the closer eyeball joint (front hemisphere dark iris)
        other_j = joints[4 if joint_idx == 3 else 3]
        closer = np.linalg.norm(rel, axis=1) < np.linalg.norm(eb_wxyz - other_j[None, :], axis=1)
        iris_m = closer & (rel[:, 2] > 0.004) & (eb_luma < 0.24) & (eb_op > 0.10)
        if int(np.count_nonzero(iris_m)) < 8:
            continue
        w_m = eb_op[iris_m] * np.clip(0.28 - eb_luma[iris_m], 0.02, 0.28)
        d_mean = np.average(rel[iris_m], axis=0, weights=w_m)
        if d_mean[2] <= 1e-4:
            continue
        elev = float(np.arctan2(d_mean[1], d_mean[2]))
        # Right-hand rule around +X rotates +Z -> -Y, so rx = elev - target_elev aligns to target.
        rx = float(
            np.clip(
                elev - TARGET_STRAIGHT_GAZE_ELEV_RAD,
                MIN_IRIS_CALIBRATED_PITCH_RAD,
                MAX_IRIS_CALIBRATED_PITCH_RAD,
            )
        )
        out_pose[eye_idx] = rx
        out_pose[eye_idx + 1] = 0.0
        out_pose[eye_idx + 2] = 0.0
    return out_pose.astype(np.float32)


def _render_frontal_eye_composite(
    *,
    eb_rel0: NDArray[np.float64],
    eb_op: NDArray[np.float64],
    eb_rgb: NDArray[np.float64],
    eb_rad: NDArray[np.float64],
    sk_rel: NDArray[np.float64],
    sk_op: NDArray[np.float64],
    sk_rgb: NDArray[np.float64],
    sk_rad: NDArray[np.float64],
    rx_deg: float,
    ry_deg: float,
    stamps: list[tuple[int, NDArray[np.float64]]],
) -> NDArray[np.float64]:
    """Composite eyeball + surrounding eyelid/skin splats into a frontal orthographic RGB patch."""
    grid = GAZE_COMPOSITE_GRID_SIZE
    half = GAZE_COMPOSITE_HALF_M
    px_m = (2.0 * half) / float(grid - 1)
    rot_m = Rotation.from_rotvec([np.radians(rx_deg), np.radians(ry_deg), 0.0]).as_matrix()
    eb_rot = eb_rel0 @ rot_m.T

    all_rel = np.concatenate([eb_rot, sk_rel], axis=0)
    all_op = np.concatenate([eb_op, sk_op], axis=0)
    all_rgb = np.concatenate([eb_rgb, sk_rgb], axis=0)
    all_rad = np.concatenate([eb_rad, sk_rad], axis=0)
    order = np.argsort(all_rel[:, 2])

    img = np.zeros((grid, grid, 3), dtype=np.float64)
    scale_to_px = float(grid - 1) / (2.0 * half)
    for idx in order:
        ux = int(round((float(all_rel[idx, 0]) + half) * scale_to_px))
        uy = int(round((half - float(all_rel[idx, 1])) * scale_to_px))
        s_idx = int(
            np.clip(
                round(
                    (float(all_rad[idx]) * GAZE_COMPOSITE_SCALE_SIGMA_RATIO / px_m)
                    / GAZE_COMPOSITE_STAMP_STEP_PX
                ),
                1,
                GAZE_COMPOSITE_MAX_STAMP_IDX,
            )
        )
        rad, kern = stamps[s_idx - 1]
        if ux < rad or ux >= grid - rad or uy < rad or uy >= grid - rad:
            continue
        alpha = np.clip(float(all_op[idx]) * kern, 0.0, 0.96)[..., None]
        sl_y = slice(uy - rad, uy + rad + 1)
        sl_x = slice(ux - rad, ux + rad + 1)
        img[sl_y, sl_x] = img[sl_y, sl_x] * (1.0 - alpha) + all_rgb[idx] * alpha
    return img


def calibrate_dual_axis_gaze_from_composited_eyes(
    *,
    local_xyz: NDArray[np.float32],
    local_scale: NDArray[np.float32],
    opacity: NDArray[np.float32],
    dc: NDArray[np.float32],
    sh_rest_cm: NDArray[np.float32],
    binding: NDArray[np.int32],
    v_shaped_fixed: NDArray[np.float32],
    expr_dirs: NDArray[np.float32],
    neutral_expr: NDArray[np.float32],
    j_regressor: NDArray[np.float32],
    lbs_weights: NDArray[np.float32],
    base_faces: NDArray[np.int32],
    canonical_translation: NDArray[np.float32],
    fallback_eyes_pose: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Solve subject-agnostic straight-ahead dual-axis ``eyes_pose`` ``(6,)`` via sclera symmetry.

    Renders both eyes in frontal orthographic splat composites (with actual eyelid occlusion and
    SH3 frontal radiance), then:
    1. Solves horizontal yaw ``ry`` per eye by maximizing visible left/right sclera symmetry and
       central iris contrast inside the palpebral band, enforcing Hering conjugate coupling so the
       two eyes never diverge or cross.
    2. Solves vertical pitch ``rx`` by lifting downward-biased resting gaze toward straight-ahead
       eye contact while rejecting any pitch that rotates warm/brownish unseen lower-eyeball shadow
       into the lower eyelid rim.
    """
    n_base_faces = int(len(base_faces))
    inner_mask = (binding >= 0) & (binding < n_base_faces)
    if int(np.count_nonzero(inner_mask)) < GAZE_MIN_EYE_SPLATS:
        return fallback_eyes_pose.astype(np.float32).copy()

    n_expr = min(int(expr_dirs.shape[0]), int(len(neutral_expr)))
    expr_dirs_3d = expr_dirs[:n_expr].astype(np.float64).reshape(n_expr, len(v_shaped_fixed), 3)
    v_expr = v_shaped_fixed.astype(np.float64) + np.einsum(
        "e,evk->vk",
        neutral_expr[:n_expr].astype(np.float64),
        expr_dirs_3d,
    )
    v_world0 = v_expr + canonical_translation.astype(np.float64).reshape(1, 3)
    f_centers, f_mats, f_scales = compute_triangle_frames(v_world0, base_faces)
    topo = resolve_topology_for_mesh(base_faces, lbs_weights.astype(np.float64))
    joints = j_regressor.astype(np.float64) @ v_world0

    in_bind = binding[inner_mask]
    fs_b = np.maximum(f_scales[in_bind], 1e-5)
    wxyz_all = f_centers[in_bind] + np.einsum(
        "nij,nj->ni",
        f_mats[in_bind],
        local_xyz[inner_mask].astype(np.float64) * fs_b[:, None],
    )
    wrad_all = np.mean(local_scale[inner_mask].astype(np.float64), axis=1) * fs_b
    op_all = opacity[inner_mask].astype(np.float64)
    rgb_all = eval_frontal_sh3_rgb(wxyz_all, dc[inner_mask], sh_rest_cm[inner_mask])

    eb_l_mask = topo.left_eyeball_faces[in_bind]
    eb_r_mask = topo.right_eyeball_faces[in_bind]
    if (
        int(np.count_nonzero(eb_l_mask)) < GAZE_MIN_EYE_SPLATS
        or int(np.count_nonzero(eb_r_mask)) < GAZE_MIN_EYE_SPLATS
    ):
        return fallback_eyes_pose.astype(np.float32).copy()

    grid = GAZE_COMPOSITE_GRID_SIZE
    half = GAZE_COMPOSITE_HALF_M
    yy_g, xx_g = np.mgrid[0:grid, 0:grid]
    gx = (xx_g / float(grid - 1) * 2.0 - 1.0) * half
    gy = (1.0 - yy_g / float(grid - 1) * 2.0) * half

    left_band = (
        (gx >= -GAZE_SIDE_BAND_X_OUTER_M)
        & (gx <= -GAZE_SIDE_BAND_X_INNER_M)
        & (gy >= GAZE_BAND_Y_MIN_M)
        & (gy <= GAZE_BAND_Y_MAX_M)
    )
    right_band = (
        (gx >= GAZE_SIDE_BAND_X_INNER_M)
        & (gx <= GAZE_SIDE_BAND_X_OUTER_M)
        & (gy >= GAZE_BAND_Y_MIN_M)
        & (gy <= GAZE_BAND_Y_MAX_M)
    )
    center_band = (
        (np.abs(gx) <= GAZE_CENTER_BAND_X_MAX_M)
        & (gy >= GAZE_BAND_Y_MIN_M)
        & (gy <= GAZE_BAND_Y_MAX_M)
    )
    lower_rim_band = (
        (np.abs(gx) <= GAZE_LOWER_RIM_X_MAX_M)
        & (gy >= GAZE_LOWER_RIM_Y_MIN_M)
        & (gy <= GAZE_LOWER_RIM_Y_MAX_M)
    )

    stamps: list[tuple[int, NDArray[np.float64]]] = []
    for s_idx in range(1, GAZE_COMPOSITE_MAX_STAMP_IDX + 1):
        sig = float(s_idx) * GAZE_COMPOSITE_STAMP_STEP_PX
        rad = max(2, int(np.ceil(2.2 * sig)))
        yy_s, xx_s = np.mgrid[-rad : rad + 1, -rad : rad + 1]
        stamps.append((rad, np.exp(-0.5 * (xx_s * xx_s + yy_s * yy_s) / (sig * sig))))

    eye_caches: list[tuple[NDArray[np.float64], ...]] = []
    for j_idx, eb_side_mask in ((3, eb_l_mask), (4, eb_r_mask)):
        jc = joints[j_idx]
        near = (
            (np.abs(wxyz_all[:, 0] - jc[0]) < half)
            & (np.abs(wxyz_all[:, 1] - jc[1]) < half)
            & (wxyz_all[:, 2] > jc[2] + GAZE_COMPOSITE_MIN_Z_OFFSET_M)
            & (op_all > GAZE_COMPOSITE_MIN_OPACITY)
        )
        is_eb = eb_side_mask & near
        is_sk = (~eb_l_mask) & (~eb_r_mask) & near
        if int(np.count_nonzero(is_eb)) < GAZE_MIN_EYE_SPLATS:
            return fallback_eyes_pose.astype(np.float32).copy()
        eye_caches.append(
            (
                wxyz_all[is_eb] - jc[None, :],
                op_all[is_eb],
                rgb_all[is_eb],
                wrad_all[is_eb],
                wxyz_all[is_sk] - jc[None, :],
                op_all[is_sk],
                rgb_all[is_sk],
                wrad_all[is_sk],
            )
        )

    # Pass 1: Solve horizontal yaw per eye via sclera symmetry & iris contrast, then enforce
    # Hering conjugate coupling so binocular gaze remains naturally parallel.
    raw_yaws_deg: list[float] = []
    for cache in eye_caches:
        eb_rel0, eb_op, eb_rgb, eb_rad, sk_rel, sk_op, sk_rgb, sk_rad = cache
        best_score = -1e9
        best_ry = 0.0
        for ry_int in range(-GAZE_YAW_SEARCH_LIMIT_DEG, GAZE_YAW_SEARCH_LIMIT_DEG + 1, 2):
            img = _render_frontal_eye_composite(
                eb_rel0=eb_rel0,
                eb_op=eb_op,
                eb_rgb=eb_rgb,
                eb_rad=eb_rad,
                sk_rel=sk_rel,
                sk_op=sk_op,
                sk_rgb=sk_rgb,
                sk_rad=sk_rad,
                rx_deg=0.0,
                ry_deg=float(ry_int),
                stamps=stamps,
            )
            luma = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
            l_lu = float(luma[left_band].mean())
            c_lu = float(luma[center_band].mean())
            r_lu = float(luma[right_band].mean())
            score = (0.5 * (l_lu + r_lu) - c_lu) - GAZE_YAW_IMBALANCE_PENALTY * abs(l_lu - r_lu)
            if score > best_score:
                best_score = score
                best_ry = float(ry_int)
        # Refine to 1-degree precision around coarse optimum
        for ry_fine in (best_ry - 1.0, best_ry + 1.0):
            if abs(ry_fine) > float(GAZE_YAW_SEARCH_LIMIT_DEG):
                continue
            img = _render_frontal_eye_composite(
                eb_rel0=eb_rel0,
                eb_op=eb_op,
                eb_rgb=eb_rgb,
                eb_rad=eb_rad,
                sk_rel=sk_rel,
                sk_op=sk_op,
                sk_rgb=sk_rgb,
                sk_rad=sk_rad,
                rx_deg=0.0,
                ry_deg=ry_fine,
                stamps=stamps,
            )
            luma = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
            l_lu = float(luma[left_band].mean())
            c_lu = float(luma[center_band].mean())
            r_lu = float(luma[right_band].mean())
            score = (0.5 * (l_lu + r_lu) - c_lu) - GAZE_YAW_IMBALANCE_PENALTY * abs(l_lu - r_lu)
            if score > best_score:
                best_score = score
                best_ry = ry_fine
        raw_yaws_deg.append(best_ry)

    ry_conj = 0.5 * (raw_yaws_deg[0] + raw_yaws_deg[1])
    solved_yaws_deg = [
        float(
            np.clip(
                ry_conj
                + np.clip(
                    ry_raw - ry_conj, -GAZE_MAX_VERGENCE_DELTA_DEG, GAZE_MAX_VERGENCE_DELTA_DEG
                ),
                -GAZE_MAX_CALIBRATED_YAW_DEG,
                GAZE_MAX_CALIBRATED_YAW_DEG,
            )
        )
        for ry_raw in raw_yaws_deg
    ]

    # Pass 2: Solve conjugate vertical pitch: lift as close to level/straight-ahead as possible
    # without rotating warm/brownish unseen lower-eyeball shadow into either lower eyelid rim.
    ref_warms: list[float] = []
    for cache, ry_deg in zip(eye_caches, solved_yaws_deg, strict=True):
        eb_rel0, eb_op, eb_rgb, eb_rad, sk_rel, sk_op, sk_rgb, sk_rad = cache
        ref_img = _render_frontal_eye_composite(
            eb_rel0=eb_rel0,
            eb_op=eb_op,
            eb_rgb=eb_rgb,
            eb_rad=eb_rad,
            sk_rel=sk_rel,
            sk_op=sk_op,
            sk_rgb=sk_rgb,
            sk_rad=sk_rad,
            rx_deg=GAZE_PITCH_REF_WARMTH_DEG,
            ry_deg=ry_deg,
            stamps=stamps,
        )
        ref_warms.append(float((ref_img[:, :, 0] - ref_img[:, :, 2])[lower_rim_band].mean()))

    n_pitch_steps = (
        int(round((GAZE_PITCH_SEARCH_MAX_DEG - GAZE_PITCH_SEARCH_MIN_DEG) / GAZE_PITCH_STEP_DEG))
        + 1
    )
    pitch_candidates = [
        GAZE_PITCH_SEARCH_MIN_DEG + float(k) * GAZE_PITCH_STEP_DEG for k in range(n_pitch_steps)
    ]
    solved_rx_deg = GAZE_PITCH_REF_WARMTH_DEG
    for rx_cand in pitch_candidates:
        max_warm_rise = 0.0
        for cache, ry_deg, ref_w in zip(eye_caches, solved_yaws_deg, ref_warms, strict=True):
            eb_rel0, eb_op, eb_rgb, eb_rad, sk_rel, sk_op, sk_rgb, sk_rad = cache
            img = _render_frontal_eye_composite(
                eb_rel0=eb_rel0,
                eb_op=eb_op,
                eb_rgb=eb_rgb,
                eb_rad=eb_rad,
                sk_rel=sk_rel,
                sk_op=sk_op,
                sk_rgb=sk_rgb,
                sk_rad=sk_rad,
                rx_deg=rx_cand,
                ry_deg=ry_deg,
                stamps=stamps,
            )
            warm_rise = float((img[:, :, 0] - img[:, :, 2])[lower_rim_band].mean()) - ref_w
            max_warm_rise = max(max_warm_rise, warm_rise)
        if max_warm_rise <= GAZE_MAX_LOWER_WARMTH_RISE:
            solved_rx_deg = rx_cand
            break

    return np.array(
        [
            np.radians(solved_rx_deg),
            np.radians(solved_yaws_deg[0]),
            0.0,
            np.radians(solved_rx_deg),
            np.radians(solved_yaws_deg[1]),
            0.0,
        ],
        dtype=np.float32,
    )


def derive_subject_frontal_eyes_pose(
    all_118: NDArray[np.float32],
    start_dynamic_ts: int = 1,
) -> NDArray[np.float32]:
    """Estimate conjugate camera-facing ``eyes_pose`` ``(6,)`` from dynamic speaking frames.

    FLAME's canonical ``eyes_pose = 0`` axis can differ by 3-5 degrees vertically from a subject's
    natural Frankfurt head pitch. Taking the conjugate-symmetric median pitch of camera-facing
    dynamic frames aligns both eyeballs directly with the viewer camera without exposing lower
    sclera crescents.
    """
    n_expr = int(FlameTopologyConst.NUM_EXPR_PARAMS)
    if len(all_118) <= start_dynamic_ts:
        return np.zeros(6, dtype=np.float32)
    dyn_eyes = np.asarray(all_118[start_dynamic_ts:, n_expr + 9 : n_expr + 15], dtype=np.float64)
    med = np.median(dyn_eyes, axis=0)
    pitch_front = float(
        np.clip(
            0.5 * (med[0] + med[3]),
            MIN_FRONTAL_GAZE_PITCH_RAD,
            MAX_FRONTAL_GAZE_PITCH_RAD,
        )
    )
    return np.array([pitch_front, 0.0, 0.0, pitch_front, 0.0, 0.0], dtype=np.float32)


def stabilize_dynamic_drive_track(
    raw_frames_118: NDArray[np.float32],
    canonical_translation: NDArray[np.float32],
    frontal_eyes_pose: NDArray[np.float32] | None = None,
) -> NDArray[np.float32]:
    """Anchor a dynamic speech track to the canonical neck pivot with zero torso bobbing.

    Preserves 100% crisp jaw opening and lip phoneme peaks, folds relative conversational head nod
    into ``neck_pose``, and centers mean ``eyes_pose`` around the subject's camera-facing gaze.
    """
    n_frames = int(raw_frames_118.shape[0])
    if n_frames == 0:
        return raw_frames_118.copy()

    out = raw_frames_118.astype(np.float64).copy()
    n_expr = int(FlameTopologyConst.NUM_EXPR_PARAMS)
    rot_slice = out[:, n_expr : n_expr + 3]
    neck_slice = out[:, n_expr + 3 : n_expr + 6]
    eyes_slice = out[:, n_expr + 9 : n_expr + 15]
    eyes_base = (
        np.asarray(frontal_eyes_pose, dtype=np.float64).reshape(1, 6)
        if frontal_eyes_pose is not None
        else np.zeros((1, 6), dtype=np.float64)
    )

    r_rot = Rotation.from_rotvec(rot_slice).as_matrix()
    r_neck = Rotation.from_rotvec(neck_slice).as_matrix()
    r_head = np.einsum("nij,njk->nik", r_rot, r_neck)

    mean_mat = r_head.mean(axis=0)
    u_mat, _, vt_mat = np.linalg.svd(mean_mat)
    r_mean = u_mat @ vt_mat
    if float(np.linalg.det(r_mean)) < 0.0:
        u_mat[:, -1] *= -1.0
        r_mean = u_mat @ vt_mat

    r_rel = np.einsum("ij,njk->nik", r_mean.T, r_head)
    omega = Rotation.from_matrix(r_rel).as_rotvec()
    if n_frames >= 5:
        omega = gaussian_filter1d(omega, sigma=1.1, axis=0, mode="nearest")
    neck_stab = MAX_NECK_NOD_RAD * np.tanh((NECK_NOD_DAMPING * omega) / MAX_NECK_NOD_RAD)

    eyes_delta = eyes_slice - np.median(eyes_slice, axis=0, keepdims=True)
    if n_frames >= 5:
        out[:, :n_expr] = gaussian_filter1d(out[:, :n_expr], sigma=0.25, axis=0, mode="nearest")
        eyes_delta = gaussian_filter1d(eyes_delta, sigma=0.9, axis=0, mode="nearest")
    eyes_stab = eyes_base + MAX_EYES_POSE_RAD * np.tanh(eyes_delta / MAX_EYES_POSE_RAD)

    out[:, n_expr : n_expr + 3] = 0.0
    out[:, n_expr + 3 : n_expr + 6] = neck_stab
    out[:, n_expr + 9 : n_expr + 15] = eyes_stab
    out[:, n_expr + 15 : n_expr + 18] = np.asarray(canonical_translation, dtype=np.float64).reshape(
        1, 3
    )
    return out.astype(np.float32)


def resample_drive_track_118(
    frames_118: NDArray[np.float32],
    target_frames: int,
) -> NDArray[np.float32]:
    """Resample a ``(T_src, 118)`` FLAME driving sequence cleanly to ``target_frames``."""
    n_src = int(frames_118.shape[0])
    if target_frames <= 0:
        msg = f"target_frames must be positive, got {target_frames}"
        raise ValueError(msg)
    if n_src == target_frames or n_src <= 1:
        return np.repeat(frames_118[:1], target_frames, axis=0) if n_src == 1 else frames_118.copy()
    t_src = np.linspace(0.0, 1.0, n_src, dtype=np.float64)
    t_dst = np.linspace(0.0, 1.0, target_frames, dtype=np.float64)
    out = np.empty((target_frames, frames_118.shape[1]), dtype=np.float32)
    src_f64 = frames_118.astype(np.float64)
    for col in range(frames_118.shape[1]):
        out[:, col] = np.interp(t_dst, t_src, src_f64[:, col]).astype(np.float32)
    return out


def derive_calm_frontal_neutral_row(
    all_118: NDArray[np.float32],
    canonical_translation: NDArray[np.float32],
    start_dynamic_ts: int = 1,
    frontal_eyes_pose: NDArray[np.float32] | None = None,
) -> NDArray[np.float32]:
    """Construct ``(1, 118)`` straight-ahead neutral rest state from calm closed-mouth frames."""
    stride = int(FlameTopologyConst.DRIVE_STRIDE)
    n_expr = int(FlameTopologyConst.NUM_EXPR_PARAMS)
    neutral_row = np.zeros((1, stride), dtype=np.float32)
    neutral_row[0, n_expr + 9 : n_expr + 15] = (
        np.asarray(frontal_eyes_pose, dtype=np.float32).reshape(6)
        if frontal_eyes_pose is not None
        else derive_subject_frontal_eyes_pose(all_118, start_dynamic_ts=start_dynamic_ts)
    )
    neutral_row[0, n_expr + 15 : n_expr + 18] = np.asarray(
        canonical_translation, dtype=np.float32
    ).reshape(3)

    if NEUTRAL_CALM_EXPR_BLEND > 1e-6 and len(all_118) > start_dynamic_ts:
        dyn = all_118[start_dynamic_ts:]
        jaw_mag = np.linalg.norm(dyn[:, n_expr + 6 : n_expr + 9], axis=1)
        eyes_mag = np.linalg.norm(
            dyn[:, n_expr + 9 : n_expr + 15] - neutral_row[0, n_expr + 9 : n_expr + 15][None, :],
            axis=1,
        )
        expr_mag = np.linalg.norm(dyn[:, :n_expr], axis=1)
        calm_mask = (jaw_mag <= float(np.percentile(jaw_mag, 20.0)) + 1e-4) & (
            eyes_mag <= float(np.percentile(eyes_mag, 50.0)) + 1e-4
        )
        if int(np.sum(calm_mask)) >= 4:
            calm_expr = np.median(dyn[calm_mask, :n_expr], axis=0)
            if float(np.linalg.norm(calm_expr)) <= max(3.5, float(np.median(expr_mag))):
                neutral_row[0, :n_expr] = (NEUTRAL_CALM_EXPR_BLEND * calm_expr).astype(np.float32)
    return neutral_row


def eval_frontal_sh3_rgb(
    world_xyz: NDArray[np.float64],
    dc: NDArray[np.float32],
    sh_rest_cm: NDArray[np.float32],
) -> NDArray[np.float64]:
    """Evaluate GraphDECO SH0..SH3 RGB radiance from a canonical frontal camera ``(0, 0, 0.78)``."""
    if len(world_xyz) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    rel = world_xyz - np.array([[0.0, 0.01, 0.78]], dtype=np.float64)
    dir_w = rel / np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-9)
    x_c, y_c, z_c = dir_w[:, 0], dir_w[:, 1], dir_w[:, 2]
    xx, yy, zz = x_c * x_c, y_c * y_c, z_c * z_c
    xy, xz, yz = x_c * y_c, x_c * z_c, y_c * z_c
    basis = np.column_stack(
        [
            -0.4886025119029199 * y_c,
            0.4886025119029199 * z_c,
            -0.4886025119029199 * x_c,
            1.0925484305920792 * xy,
            -1.0925484305920792 * yz,
            0.31539156525252005 * (2.0 * zz - xx - yy),
            -1.0925484305920792 * xz,
            0.5462742152960396 * (xx - yy),
            -0.5900435899266435 * y_c * (3.0 * xx - yy),
            2.890611442640554 * xy * z_c,
            -0.4570457994644658 * y_c * (4.0 * zz - xx - yy),
            0.3731763325901154 * z_c * (2.0 * zz - 3.0 * xx - 3.0 * yy),
            -0.4570457994644658 * x_c * (4.0 * zz - xx - yy),
            1.445305721320277 * z_c * (xx - yy),
            -0.5900435899266435 * x_c * (xx - 3.0 * yy),
        ]
    )
    sh_3_15 = sh_rest_cm.reshape(-1, 3, 15).astype(np.float64)
    rgb = 0.5 + SH0_C0 * dc.astype(np.float64) + np.einsum("nci,ni->nc", sh_3_15, basis)
    return cast(NDArray[np.float64], np.clip(rgb, 0.0, 1.0))


def load_trained_inner_ply_numpy(
    ply_path: Path,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.int32],
]:
    """Parse GaussianAvatars ``point_cloud.ply`` into raw activated NumPy arrays on CPU."""
    ply_bytes = ply_path.read_bytes()
    marker = b"end_header\n"
    hdr_end = ply_bytes.index(marker) + len(marker)
    type_map = {"float": "<f4", "int": "<i4", "uint": "<u4", "uchar": "u1", "double": "<f8"}
    props: list[tuple[str, str]] = []
    n_verts = 0
    in_vert = False
    for line in ply_bytes[:hdr_end].decode("ascii").splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "element":
            in_vert = parts[1] == "vertex"
            if in_vert:
                n_verts = int(parts[2])
        elif in_vert and len(parts) >= 3 and parts[0] == "property":
            props.append((parts[2], type_map[parts[1]]))

    verts = np.frombuffer(ply_bytes, dtype=np.dtype(props), count=n_verts, offset=hdr_end)
    local_xyz = np.column_stack([verts["x"], verts["y"], verts["z"]]).astype(np.float32)
    rot = np.column_stack([verts["rot_0"], verts["rot_1"], verts["rot_2"], verts["rot_3"]]).astype(
        np.float32
    )
    rot = (rot / np.maximum(np.linalg.norm(rot, axis=1, keepdims=True), 1e-12)).astype(np.float32)
    local_scale = np.exp(
        np.column_stack([verts["scale_0"], verts["scale_1"], verts["scale_2"]]).astype(np.float32)
    ).astype(np.float32)
    raw_op = np.asarray(verts["opacity"], dtype=np.float32)
    opacity = (1.0 / (1.0 + np.exp(-np.clip(raw_op, -20.0, 20.0)))).reshape(-1).astype(np.float32)
    dc = np.column_stack([verts["f_dc_0"], verts["f_dc_1"], verts["f_dc_2"]]).astype(np.float32)
    rest_cols = [np.asarray(verts[f"f_rest_{i}"], dtype=np.float32) for i in range(45)]
    # GaussianAvatars PLY stores f_rest in channel-major (3, 15) flattened order
    sh_rest_cm = np.column_stack(rest_cols).reshape(n_verts, 45).astype(np.float32)
    field_names = verts.dtype.names or ()
    bind_field = "binding_0" if "binding_0" in field_names else "binding"
    binding = np.rint(np.asarray(verts[bind_field], dtype=np.float64)).astype(np.int32)
    return local_xyz, rot, local_scale, opacity, dc, sh_rest_cm, binding


def build_oral_cavity_dome_splats(
    *,
    v_world0: NDArray[np.float64],
    faces: NDArray[np.int32],
    anchor_face_id: int | None = None,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.int32],
]:
    """Synthesize a recessed matte oral-cavity back-wall dome sealing FLAME's open throat void.

    FLAME-2023 has no throat back-wall triangles between the upper and lower lip collars, so
    oblique open-mouth rays (``Yaw ±30..60 deg``) pass straight through the open mouth and expose
    the beige inside surface of the opposite cheek. This helper places ~240 opaque matte mucosa
    splats strictly behind the dental arch and strictly inside the inner-lip commissure width
    (zero cheek/lip protrusion on closed neutral frames), bound to a rigid head-attached triangle
    (outer head anchor when present, else upper-teeth labial face) so it moves rigidly with the
    head without jaw or expression distortion.

    Args:
        v_world0: Neutral posed FLAME vertices of shape ``(V, 3)`` in upright world meters.
        faces: FLAME (optionally outer-extended) triangle indices of shape ``(F, 3)``.
        anchor_face_id: Optional explicit rigid head-anchor triangle index; defaults to the last
            outer head-rigid anchor when ``len(faces) > FlameTopologyConst.NUM_FACES``, else a
            center upper-teeth labial face.

    Returns:
        Tuple ``(local_xyz, local_rot_wxyz, local_scale, opacity, dc, sh_rest_cm, binding)``
        ready to append after the outer shell (preserving the inner SH3 contiguous prefix).
    """
    n_faces = int(faces.shape[0])
    if anchor_face_id is not None:
        anchor_fid = int(anchor_face_id)
    elif n_faces > int(FlameTopologyConst.NUM_FACES):
        # Last outer anchor triangle has head_weight == 1.0 (100% rigid with skull/neck)
        anchor_fid = n_faces - 1
    else:
        anchor_fid = min(UPPER_TEETH_FACE_START + ORAL_DOME_ANCHOR_FACE_OFFSET, n_faces - 1)
    f_centers, f_mats, f_scales = compute_triangle_frames(v_world0, faces)
    c0 = f_centers[anchor_fid]
    r_f = f_mats[anchor_fid]
    sf = float(max(f_scales[anchor_fid], 1e-5))

    lip_up = v_world0[list(LIP_INSIDE_RING_UPPER_VIDS)]
    lip_lo = v_world0[list(LIP_INSIDE_RING_LOWER_VIDS)]
    x_min = float(min(lip_up[:, 0].min(), lip_lo[:, 0].min()))
    x_max = float(max(lip_up[:, 0].max(), lip_lo[:, 0].max()))
    cx = 0.5 * (x_min + x_max)
    half_w = 0.5 * (x_max - x_min)
    rx = max(0.008, half_w * ORAL_DOME_WIDTH_RATIO)
    y_top = float(lip_up[:, 1].max() + 0.002)
    y_bot = float(lip_lo[:, 1].min() - ORAL_DOME_LOWER_DROP_M)
    z_front = float(min(lip_up[:, 2].min(), lip_lo[:, 2].min()) - ORAL_DOME_RECESS_M)

    pts_list: list[list[float]] = []
    for y_val in np.linspace(y_bot, y_top, 11):
        for theta in np.linspace(-np.pi * 0.50, np.pi * 0.50, 17):
            x_val = cx + rx * float(np.sin(theta))
            z_val = z_front - ORAL_DOME_DEPTH_M * float(np.cos(theta))
            pts_list.append([x_val, float(y_val), z_val])
    for x_val in np.linspace(cx - rx * 0.85, cx + rx * 0.85, 7):
        for z_val in np.linspace(z_front - ORAL_DOME_DEPTH_M, z_front - 0.003, 4):
            pts_list.append([float(x_val), y_bot, float(z_val)])
            pts_list.append([float(x_val), y_top, float(z_val)])

    pts_w = np.asarray(pts_list, dtype=np.float64)
    n_dome = int(pts_w.shape[0])
    local_xyz = (((pts_w - c0[None, :]) @ r_f) / sf).astype(np.float32)
    local_rot = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_dome, 1))
    local_scale = np.full((n_dome, 3), ORAL_DOME_SPLAT_SCALE_M / sf, dtype=np.float32)
    opacity = np.full((n_dome,), ORAL_DOME_OPACITY, dtype=np.float32)
    rgb_arr = np.array(ORAL_DOME_RGB, dtype=np.float32)
    dc = np.tile(((rgb_arr - 0.5) / float(SH0_C0)).astype(np.float32), (n_dome, 1))
    sh_rest = np.zeros((n_dome, 45), dtype=np.float32)
    binding = np.full((n_dome,), anchor_fid, dtype=np.int32)
    return local_xyz, local_rot, local_scale, opacity, dc, sh_rest, binding


def build_submental_chin_seal_splats(
    *,
    v_world0: NDArray[np.float64],
    base_faces: NDArray[np.int32],
    lbs_weights: NDArray[np.float64],
    existing_local_xyz: NDArray[np.float32],
    existing_opacity: NDArray[np.float32],
    existing_dc: NDArray[np.float32],
    existing_binding: NDArray[np.int32],
    all_faces: NDArray[np.int32] | None = None,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.int32],
]:
    """Synthesize watertight FLAME-bound surfels sealing sparse chin/submental & under-lip gaps.

    Low-angle upward views (``pitch = -25..-45 deg``) look directly at the downward-facing chin
    underside and lower-lip crease, which are self-occluded in eye-level talking takes and sit
    right across the P0 outer-shell carve boundary. Any sparse/empty FLAME chin triangle lets the
    carved void or dark ``lip_inside`` mucosa bleed through as black spots.

    Args:
        v_world0: Neutral posed FLAME vertices of shape ``(V, 3)`` in upright world meters.
        base_faces: Base FLAME-2023 triangle indices of shape ``(F_base, 3)``.
        lbs_weights: FLAME LBS skinning weights of shape ``(V, J)``.
        existing_local_xyz: Existing splat local positions ``(N, 3)``.
        existing_opacity: Existing splat opacities ``(N,)`` in ``[0, 1]``.
        existing_dc: Existing splat raw SH0 DC coefficients ``(N, 3)``.
        existing_binding: Existing splat face bindings ``(N,)``.
        all_faces: Optional extended face table including outer anchors for world projection.

    Returns:
        Tuple ``(local_xyz, local_rot_wxyz, local_scale, opacity, dc, sh_rest_cm, binding)``
        bound to native base FLAME triangles (< 9976) so they deform rigidly with jaw articulation.
    """
    n_base_f = min(int(base_faces.shape[0]), 9976)
    f_base = base_faces[:n_base_f]
    f_centers, f_mats, f_scales = compute_triangle_frames(v_world0, f_base)
    topo = resolve_topology_for_mesh(f_base, lbs_weights.astype(np.float64))

    faces_ref = all_faces if all_faces is not None else f_base
    ref_centers, ref_mats, ref_scales = compute_triangle_frames(v_world0, faces_ref)
    valid_b = (existing_binding >= 0) & (existing_binding < len(faces_ref))
    b_safe = np.where(valid_b, existing_binding, 0)
    ex_wxyz = ref_centers[b_safe] + np.einsum(
        "nij,nj->ni",
        ref_mats[b_safe],
        existing_local_xyz.astype(np.float64) * ref_scales[b_safe, None],
    )
    ex_rgb = np.clip(0.5 + float(SH0_C0) * existing_dc.astype(np.float64), 0.0, 1.0)
    ex_luma = 0.299 * ex_rgb[:, 0] + 0.587 * ex_rgb[:, 1] + 0.114 * ex_rgb[:, 2]

    inner_m = (existing_binding >= 0) & (existing_binding < n_base_f)
    face_op = np.bincount(
        existing_binding[inner_m],
        weights=existing_opacity[inner_m].astype(np.float64),
        minlength=n_base_f,
    )

    lip_v = v_world0[list(LIP_INSIDE_RING_LOWER_VIDS)]
    lip_bot_y = float(lip_v[:, 1].min())
    lip_mid_y = float(0.5 * (v_world0[list(LIP_INSIDE_RING_UPPER_VIDS), 1].max() + lip_bot_y))
    lip_cx = float(0.5 * (lip_v[:, 0].min() + lip_v[:, 0].max()))

    n_lbs = min(len(v_world0), len(lbs_weights))
    v_lbs = v_world0[:n_lbs]
    jaw_v_mask = (lbs_weights[:n_lbs, 2] > 0.35) & (np.abs(v_lbs[:, 0] - lip_cx) < 0.030)
    chin_bot_y = (
        float(v_lbs[jaw_v_mask, 1].min()) if np.any(jaw_v_mask) else float(lip_bot_y - 0.045)
    )
    neck_z_min = float(v_lbs[jaw_v_mask, 2].min() - 0.015) if np.any(jaw_v_mask) else -0.025
    jaw_half_w = 0.068

    ex_is_ext_skin = np.zeros(len(existing_binding), dtype=np.bool_)
    ex_is_ext_skin[inner_m] = topo.exterior_skin_faces[existing_binding[inner_m]]
    ex_is_clean_outer = (
        (existing_binding >= n_base_f)
        & (ex_wxyz[:, 1] < lip_bot_y + 0.020)
        & (ex_wxyz[:, 1] > chin_bot_y - 0.045)
        & (ex_wxyz[:, 2] > neck_z_min - 0.010)
        & (np.abs(ex_wxyz[:, 0] - lip_cx) < jaw_half_w + 0.015)
    )
    clean_skin = (
        (ex_is_ext_skin | ex_is_clean_outer)
        & (existing_opacity > 0.15)
        & (ex_luma >= SUBMENTAL_SKIN_LUMA_MIN)
        & (ex_luma <= SUBMENTAL_SKIN_LUMA_MAX)
        & ((ex_rgb[:, 0] - ex_rgb[:, 2]) >= SUBMENTAL_SKIN_WARMTH_MIN)
    )
    if int(np.sum(clean_skin)) < 32:
        empty_f = np.zeros((0, 3), dtype=np.float32)
        return (
            empty_f,
            np.zeros((0, 4), dtype=np.float32),
            empty_f,
            np.zeros((0,), dtype=np.float32),
            empty_f,
            np.zeros((0, 45), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
        )

    skin_pts = ex_wxyz[clean_skin]
    skin_rgb = ex_rgb[clean_skin]
    skin_tree = cKDTree(skin_pts)

    # Compute per-face 10th-percentile local_y so recessed backing surfels ALWAYS sit strictly
    # behind the trained skin splats on each face (zero front-view blur, MAE < 0.5!).
    face_p10_ly = np.zeros(n_base_f, dtype=np.float64)
    inner_fids = existing_binding[inner_m]
    inner_ly = existing_local_xyz[inner_m, 1].astype(np.float64)
    order_f = np.argsort(inner_fids, kind="mergesort")
    sorted_f = inner_fids[order_f]
    sorted_ly = inner_ly[order_f]
    uniq_f, start_idx, counts_f = np.unique(sorted_f, return_index=True, return_counts=True)
    for uf, s0, cnt in zip(uniq_f, start_idx, counts_f, strict=True):
        face_p10_ly[int(uf)] = float(np.percentile(sorted_ly[s0 : s0 + cnt], 10.0))

    excluded = topo.eyeball_faces | topo.eyelid_faces | topo.inner_mouth_faces | topo.teeth_faces
    f_normals = f_mats[:, :, 1]
    in_lower_box = (
        (f_centers[:, 1] < lip_bot_y + 0.002)
        & (f_centers[:, 1] > chin_bot_y - 0.025)
        & (f_centers[:, 2] > neck_z_min)
        & (np.abs(f_centers[:, 0] - lip_cx) < jaw_half_w)
    )
    # Lower-cheek / jaw seam band (strictly outside central nose/upper-lip column!)
    in_cheek_jaw_band = (
        (f_centers[:, 1] < lip_mid_y + 0.024)
        & (f_centers[:, 1] > chin_bot_y - 0.025)
        & (f_centers[:, 2] > neck_z_min)
        & (np.abs(f_centers[:, 0] - lip_cx) < jaw_half_w + 0.015)
        & ((np.abs(f_centers[:, 0] - lip_cx) > 0.024) | (f_centers[:, 1] < lip_bot_y - 0.005))
        & (face_op > 0.05)
    )
    chin_seal_mask = (
        topo.exterior_skin_faces
        & (~excluded)
        & (~topo.lips_tight_faces)
        & ((in_lower_box & (face_op < SUBMENTAL_SPARSE_FACE_OPACITY_THRESH)) | in_cheek_jaw_band)
    )
    under_lip_mask = (
        topo.lips_tight_faces
        & (~topo.inner_mouth_faces)
        & (f_centers[:, 1] < lip_mid_y - 0.004)
        & (f_normals[:, 1] < 0.05)
        & (np.abs(f_centers[:, 0] - lip_cx) < 0.030)
    )
    target_fids = np.where(chin_seal_mask | under_lip_mask)[0]
    if len(target_fids) == 0:
        empty_f = np.zeros((0, 3), dtype=np.float32)
        return (
            empty_f,
            np.zeros((0, 4), dtype=np.float32),
            empty_f,
            np.zeros((0,), dtype=np.float32),
            empty_f,
            np.zeros((0, 45), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
        )

    bary_weights = np.array(
        [
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            [0.78, 0.11, 0.11],
            [0.11, 0.78, 0.11],
            [0.11, 0.11, 0.78],
        ],
        dtype=np.float64,
    )

    lxyz_list: list[NDArray[np.float64]] = []
    lscale_list: list[NDArray[np.float64]] = []
    op_list: list[float] = []
    wpos_list: list[NDArray[np.float64]] = []
    nrm_y_list: list[float] = []
    bind_list: list[int] = []

    for fid_np in target_fids:
        fid = int(fid_np)
        v0, v1, v2 = v_world0[f_base[fid, 0]], v_world0[f_base[fid, 1]], v_world0[f_base[fid, 2]]
        c_f = f_centers[fid]
        r_f = f_mats[fid]
        sf = float(max(f_scales[fid], 1e-5))
        is_empty = float(face_op[fid]) < SUBMENTAL_EMPTY_FACE_OPACITY_THRESH
        is_lip_under = bool(under_lip_mask[fid])

        is_cheek_back = bool(in_cheek_jaw_band[fid]) and not is_empty
        if is_empty and not is_lip_under:
            normal_off = 0.0
        elif is_cheek_back or is_lip_under:
            # Strictly recessed behind 90% of existing trained splats on this exact triangle
            normal_off = float(np.clip(min(-0.25, face_p10_ly[fid] - 0.40), -1.60, -0.25))
        else:
            normal_off = float(np.clip(min(-0.20, face_p10_ly[fid] - 0.25), -1.40, -0.20))
        op_val = SUBMENTAL_SEAL_OPACITY_EMPTY if is_empty else SUBMENTAL_SEAL_OPACITY_BACKING
        sc_t = 0.56 if (is_cheek_back or is_lip_under) else SUBMENTAL_SEAL_TANGENT_SCALE_RATIO
        sc_n = 0.10 if (is_cheek_back or is_lip_under) else SUBMENTAL_SEAL_NORMAL_SCALE_RATIO

        for bw in bary_weights:
            p_w = bw[0] * v0 + bw[1] * v1 + bw[2] * v2
            p_loc = ((p_w - c_f) @ r_f) / sf
            p_loc[1] = normal_off
            p_w_off = c_f + (r_f @ (p_loc * sf))
            lxyz_list.append(p_loc)
            lscale_list.append(np.array([sc_t, sc_n, sc_t], dtype=np.float64))
            op_list.append(op_val)
            wpos_list.append(p_w_off)
            nrm_y_list.append(float(f_normals[fid, 1]))
            bind_list.append(fid)

    pts_q = np.asarray(wpos_list, dtype=np.float64)
    k_use = min(SUBMENTAL_KNN_K, len(skin_pts))
    _, nn_idx = skin_tree.query(pts_q, k=k_use)
    if nn_idx.ndim == 1:
        nn_idx = nn_idx[:, None]
    med_rgb = np.median(skin_rgb[nn_idx], axis=1)
    nrm_y_arr = np.asarray(nrm_y_list, dtype=np.float64)
    shade = (0.94 + 0.08 * np.clip(nrm_y_arr, -1.0, 0.0))[:, None]
    seal_rgb = np.clip(med_rgb * shade, 0.0, 1.0).astype(np.float32)

    n_seal = len(bind_list)
    local_xyz_out = np.asarray(lxyz_list, dtype=np.float32)
    local_rot_out = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_seal, 1))
    local_scale_out = np.asarray(lscale_list, dtype=np.float32)
    opacity_out = np.asarray(op_list, dtype=np.float32)
    dc_out = ((seal_rgb - 0.5) / float(SH0_C0)).astype(np.float32)
    sh_rest_out = np.zeros((n_seal, 45), dtype=np.float32)
    binding_out = np.asarray(bind_list, dtype=np.int32)
    return (
        local_xyz_out,
        local_rot_out,
        local_scale_out,
        opacity_out,
        dc_out,
        sh_rest_out,
        binding_out,
    )


def sanitize_submental_dark_outliers(
    *,
    v_world0: NDArray[np.float64],
    base_faces: NDArray[np.int32],
    lbs_weights: NDArray[np.float64],
    local_xyz: NDArray[np.float32],
    opacity: NDArray[np.float32],
    dc: NDArray[np.float32],
    sh_rest_cm: NDArray[np.float32],
    binding: NDArray[np.int32],
    all_faces: NDArray[np.int32],
    inner_count: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Replace dark background-contaminated chin/under-lip skin smudges with local clean skin.

    Eye-level talking takes cannot observe the shadowed underside of the lower lip and submental
    chin, leaving ~500 dark (luma ~0.17) exterior-skin splats and ~150 dark outer-shell floaters
    that appear as beard-like smudges when pitching up (``pitch = -30..-45 deg``). This helper
    strictly targets ``exterior_skin_faces`` below the lower lip (never touching vermilion lips,
    moles above the upper lip, inner mouth, teeth, eyebrows, or hair) and recolors dark smudges
    via 3D k-NN median over neighboring clean warm skin splats.
    """
    n_base_f = min(int(base_faces.shape[0]), 9976)
    f_base = base_faces[:n_base_f]
    topo = resolve_topology_for_mesh(f_base, lbs_weights.astype(np.float64))
    ref_centers, ref_mats, ref_scales = compute_triangle_frames(v_world0, all_faces)
    b_safe = np.clip(binding, 0, len(all_faces) - 1)
    wxyz = ref_centers[b_safe] + np.einsum(
        "nij,nj->ni",
        ref_mats[b_safe],
        local_xyz.astype(np.float64) * ref_scales[b_safe, None],
    )
    rgb = np.clip(0.5 + float(SH0_C0) * dc.astype(np.float64), 0.0, 1.0)
    luma = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]

    lip_v = v_world0[list(LIP_INSIDE_RING_LOWER_VIDS)]
    lip_bot_y = float(lip_v[:, 1].min())
    lip_lo_top_y = float(lip_v[:, 1].max())
    lip_lo_z_min = float(lip_v[:, 2].min())
    mentolabial_top_y = max(lip_bot_y + 0.008, lip_lo_top_y - 0.005)
    lip_cx = float(0.5 * (lip_v[:, 0].min() + lip_v[:, 0].max()))
    n_lbs = min(len(v_world0), len(lbs_weights))
    v_lbs = v_world0[:n_lbs]
    jaw_v_mask = (lbs_weights[:n_lbs, 2] > 0.35) & (np.abs(v_lbs[:, 0] - lip_cx) < 0.030)
    chin_bot_y = (
        float(v_lbs[jaw_v_mask, 1].min()) if np.any(jaw_v_mask) else float(lip_bot_y - 0.045)
    )

    inner_m = (binding >= 0) & (binding < n_base_f)
    is_ext_skin = np.zeros(len(binding), dtype=np.bool_)
    is_ext_skin[inner_m] = topo.exterior_skin_faces[binding[inner_m]]

    # Clean warm skin reference cloud in the lower face & chin
    clean_skin = (
        is_ext_skin
        & (opacity > 0.15)
        & (luma >= SUBMENTAL_SKIN_LUMA_MIN)
        & (luma <= SUBMENTAL_SKIN_LUMA_MAX)
        & ((rgb[:, 0] - rgb[:, 2]) >= SUBMENTAL_SKIN_WARMTH_MIN)
        & (wxyz[:, 1] < mentolabial_top_y + 0.025)
    )
    if int(np.sum(clean_skin)) < 32:
        return opacity, dc, sh_rest_cm

    skin_tree = cKDTree(wxyz[clean_skin])
    skin_rgb = rgb[clean_skin]

    # 1) Recolor dark contaminated exterior-skin splats strictly below lower lip vermilion
    #    (includes mentolabial fold y < lip_lo_top_y - 5mm, never touching red lips or mouth slit!)
    in_submental_box = (
        (wxyz[:, 1] < mentolabial_top_y)
        & (wxyz[:, 1] > chin_bot_y - 0.025)
        & (wxyz[:, 2] > 0.015)
        & (np.abs(wxyz[:, 0] - lip_cx) < 0.052)
    )
    dark_inner_skin = is_ext_skin & in_submental_box & (luma < 0.36) & (opacity > 0.04)

    dc_out = dc.copy()
    sh_out = sh_rest_cm.copy()
    op_out = opacity.copy()

    if np.any(dark_inner_skin):
        k_use = min(SUBMENTAL_KNN_K, len(skin_rgb))
        _, nn_idx = skin_tree.query(wxyz[dark_inner_skin], k=k_use)
        if nn_idx.ndim == 1:
            nn_idx = nn_idx[:, None]
        med_rgb = np.median(skin_rgb[nn_idx], axis=1) * 0.94
        dc_out[dark_inner_skin] = ((med_rgb - 0.5) / float(SH0_C0)).astype(np.float32)
        sh_out[dark_inner_skin] *= 0.25

    # 2) Suppress dark outer-shell floaters inside the front submental chin cavity & mentolabial
    #    fold (strictly in front of oral-cavity dome z > lip_lo_z_min - 3mm or on non-dome anchors)
    is_outer = np.arange(len(binding)) >= inner_count
    safe_from_oral_dome = (binding < len(all_faces) - 1) | (wxyz[:, 2] > lip_lo_z_min - 0.003)
    dark_outer_chin = (
        is_outer
        & safe_from_oral_dome
        & (wxyz[:, 1] < mentolabial_top_y)
        & (wxyz[:, 1] > chin_bot_y - 0.032)
        & (wxyz[:, 2] > 0.012)
        & (np.abs(wxyz[:, 0] - lip_cx) < 0.052)
        & (luma < 0.34)
    )
    if np.any(dark_outer_chin):
        op_out[dark_outer_chin] *= 0.05

    return op_out, dc_out, sh_out


def harmonize_trained_inner_with_outer_shell(
    *,
    local_xyz: NDArray[np.float32],
    local_rot_wxyz: NDArray[np.float32],
    local_scale: NDArray[np.float32],
    opacity: NDArray[np.float32],
    dc: NDArray[np.float32],
    sh_rest_cm: NDArray[np.float32],
    binding: NDArray[np.int32],
    v_shaped_fixed: NDArray[np.float32],
    base_faces: NDArray[np.int32],
    j_regressor: NDArray[np.float32],
    lbs_weights: NDArray[np.float32],
    canonical_translation: NDArray[np.float32],
    outer_bundle: OuterShellBundle | None,
    out_keep_mask: list[NDArray[np.bool_]] | None = None,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.int32],
]:
    """Enforce 3D Partition of Unity, flush perimeter manifold alignment, & color harmonization.

    Universal across any arbitrary subject and input video:
    1. Preserves 100% of trained central-face Gaussians watertight (zero central hole-punching).
    2. Applies complementary optical-depth Partition-of-Unity opacity ``w_in`` matching
       ``outer_shell``'s ``1 - w_in``, rejecting monocular RVM white-matte and dark hair/shadow
       halo splats along the outer perimeter (evaluated on full frontal SH3 radiance while
       protecting the eyebrow arch).
    3. Snaps outer-perimeter ``exterior_skin_faces`` smoothly flush onto the P0 ``outer_shell`` 3D
       manifold so side-profile views (90/270 deg) have zero forehead/temple step shelf.
    4. Harmonizes exterior-skin RGB radiance across the ``0.20 < w_in < 0.85`` overlap band while
       keeping eyeball sclera/iris, teeth, and inner oral mucosa colors 100% pure.
    """
    v_base_f64 = v_shaped_fixed.astype(np.float64)
    t0_f64 = canonical_translation.astype(np.float64).reshape(3)
    v_world0 = v_base_f64 + t0_f64[None, :]
    f_centers, f_mats, base_face_scales = compute_triangle_frames(v_world0, base_faces)
    topo = resolve_topology_for_mesh(base_faces, lbs_weights.astype(np.float64))

    sf_inner = np.maximum(base_face_scales[binding], 1e-5).astype(np.float32)
    is_eye_b = (
        outer_bundle.eye_region_face_mask[binding]
        if outer_bundle is not None and len(outer_bundle.eye_region_face_mask) > 0
        else (topo.eyeball_faces[binding] | topo.eyelid_faces[binding])
    )
    is_ext_skin = topo.exterior_skin_faces[binding]
    is_internal_cavity = (
        topo.eyeball_faces[binding] | topo.inner_mouth_faces[binding] | topo.teeth_faces[binding]
    )

    # 1. Preserve trained central-face tangent & normal scales intact (guard runaway outliers)
    is_eyeball_b = topo.eyeball_faces[binding]
    is_oral_b = topo.teeth_faces[binding] | topo.inner_mouth_faces[binding]
    world_sc = local_scale.astype(np.float64) * sf_inner[:, None].astype(np.float64)
    max_sc_m = np.where(is_eye_b, MAX_EXPORT_EYE_WORLD_SCALE_M, MAX_EXPORT_WORLD_SCALE_M)
    max_sc_m = np.where(is_eyeball_b, MAX_EXPORT_EYEBALL_WORLD_SCALE_M, max_sc_m)
    world_sc = np.minimum(world_sc, max_sc_m[:, None])
    local_scale_out = (world_sc / sf_inner[:, None].astype(np.float64)).astype(np.float32)

    metric_xyz = local_xyz.astype(np.float64) * sf_inner[:, None].astype(np.float64)
    max_out_n = np.where(
        is_eye_b, MAX_EXPORT_EYE_OUTWARD_NORMAL_M, MAX_EXPORT_SKIN_OUTWARD_NORMAL_M
    )
    max_out_n = np.where(is_eyeball_b, MAX_EXPORT_EYEBALL_OUTWARD_NORMAL_M, max_out_n)
    min_in_n = np.where(is_eye_b, -0.0038, MAX_EXPORT_INWARD_NORMAL_M)
    min_in_n = np.where(is_eyeball_b, -0.0014, min_in_n)
    metric_xyz[:, 1] = np.clip(metric_xyz[:, 1], min_in_n, max_out_n)
    tang_norm = np.hypot(metric_xyz[:, 0], metric_xyz[:, 2])
    max_tang = np.where(is_eye_b, 0.0045, MAX_EXPORT_TANGENTIAL_M)
    max_tang = np.where(is_eyeball_b, 0.0035, max_tang)
    over_t = tang_norm > max_tang
    if np.any(over_t):
        t_shrink = max_tang[over_t] / np.maximum(tang_norm[over_t], 1e-7)
        metric_xyz[over_t, 0] *= t_shrink
        metric_xyz[over_t, 2] *= t_shrink

    op_out = opacity.astype(np.float64).copy()
    dc_out = dc.astype(np.float32).copy()
    sh_out = sh_rest_cm.astype(np.float32).copy()

    # Run v5.2: frontal-only oral cavity & teeth must not carry view-dependent SH2/SH3 blowups
    # that flash or darken at oblique Yaw ±30..60° when the jaw opens wide.
    if np.any(is_oral_b):
        sh_3_15_oral = sh_out.reshape(-1, 3, 15)
        sh_3_15_oral[is_oral_b, :, 3:] = 0.0
        sh_3_15_oral[is_oral_b, :, :3] = np.clip(
            sh_3_15_oral[is_oral_b, :, :3],
            -MAX_EXPORT_ORAL_SH1_ABS,
            MAX_EXPORT_ORAL_SH1_ABS,
        )
        sh_out = sh_3_15_oral.reshape(-1, 45).astype(np.float32)

    # 2. Partition-of-Unity perimeter taper, flush 3D manifold snap, & radiance harmonization
    if outer_bundle is not None and len(outer_bundle.outer_local_xyz) > 0:
        anatomy = derive_inner_face_anatomy(
            v_neutral_world=v_world0,
            v_shaped=v_base_f64,
            j_regressor=j_regressor.astype(np.float64),
            lbs_weights=lbs_weights.astype(np.float64),
            neutral_translation=t0_f64,
        )
        w_xyz = f_centers[binding] + np.einsum("nij,nj->ni", f_mats[binding], metric_xyz)
        w_in = np.ones(len(binding), dtype=np.float64)
        non_cav = ~is_internal_cavity
        if np.any(non_cav):
            w_in[non_cav] = evaluate_inner_face_weight(w_xyz[non_cav], anatomy)

        in_rgb_raw = eval_frontal_sh3_rgb(w_xyz, dc_out, sh_out)
        in_luma_raw = 0.299 * in_rgb_raw[:, 0] + 0.587 * in_rgb_raw[:, 1] + 0.114 * in_rgb_raw[:, 2]
        rgb_max = np.max(in_rgb_raw, axis=1)
        rgb_min = np.min(in_rgb_raw, axis=1)
        in_sat = (rgb_max - rgb_min) / np.maximum(rgb_max, 1e-4)

        # Reject ONLY pure-white background leaks far outside the face core; never delete real
        # bright forehead/cheek highlights or shadowed jaw/sub-cheek skin!
        is_pure_white_bg_leak = (
            is_ext_skin
            & (w_in < 0.50)
            & (in_luma_raw > PERIMETER_WHITE_MATTE_LUMA_MIN)
            & (in_sat < PERIMETER_WHITE_MATTE_SAT_MAX)
        )
        op_out[is_pure_white_bg_leak] = 0.0

        # Single-attenuation Partition of Unity + upper-bound ceiling on exterior seam skin
        # (w_in < 0.75): healthy seam splats pass untouched, while any outlier splat at w_in < 0.55
        # is mathematically barred from hitting op=1.0 and occluding clean outer_shell skin!
        outside_fade = np.clip(w_in / PERIMETER_OUTSIDE_W_CUTOFF, 0.0, 1.0)
        op_out = np.where(w_in < PERIMETER_OUTSIDE_W_CUTOFF, op_out * outside_fade, op_out)
        seam_pou_mask = is_ext_skin & (w_in < PERIMETER_POU_MAX_W)
        if np.any(seam_pou_mask):
            max_pou_op = 1.0 - np.power(
                1.0 - PERIMETER_POU_ALPHA_CAP, np.clip(w_in[seam_pou_mask], 0.0, 1.0)
            )
            op_out[seam_pou_mask] = np.minimum(op_out[seam_pou_mask], max_pou_op.astype(np.float32))

        # Run v6.1 spherical-mean-preserving SH2/SH3 taper:
        # Because SH l>=1 is zero-mean over the sphere, DC is already the spherical mean — NEVER
        # fold frontal (0,0,-1) SH2/SH3 into DC (which baked -0.05 frontal limb shadows onto side
        # cheeks!). Smoothly taper SH2/SH3 from 0.0 at the seam (w_in <= 0.35) to 0.70 in the
        # central face core (w_in >= 0.80) so nose/cheek speculars stay natural without bowls!
        perim_skin_sh = (
            is_ext_skin & (~topo.eyelid_faces[binding]) & (~topo.lips_tight_faces[binding])
        )
        if np.any(perim_skin_sh):
            sh_3_15_p = sh_out.reshape(-1, 3, 15)
            sh_high_keep = CORE_SKIN_SH_HIGH_KEEP * np.clip((w_in - 0.35) / 0.45, 0.0, 1.0)
            sh_3_15_p[perim_skin_sh, :, 3:] *= sh_high_keep[perim_skin_sh, None, None].astype(
                np.float32
            )
            sh_out = sh_3_15_p.reshape(-1, 45).astype(np.float32)

        # Reconstruct neutral world positions of P0 outer_shell splats
        v_ext_0, _, _, _, _, faces_ext_0 = extend_flame_tensors_with_outer_anchors(
            v_shaped_fixed=v_shaped_fixed,
            expr_dirs=np.zeros((1, len(v_shaped_fixed) * 3), dtype=np.float32),
            posedirs=np.zeros((1, len(v_shaped_fixed) * 3), dtype=np.float32),
            j_regressor=j_regressor,
            lbs_weights=lbs_weights,
            faces=base_faces,
            outer_bundle=outer_bundle,
        )
        c_ext, m_ext, s_ext = compute_triangle_frames(
            v_ext_0.astype(np.float64) + t0_f64[None, :], faces_ext_0
        )
        ob_bind = outer_bundle.outer_binding
        out_xyz = c_ext[ob_bind] + s_ext[ob_bind, None] * np.einsum(
            "nij,nj->ni", m_ext[ob_bind], outer_bundle.outer_local_xyz.astype(np.float64)
        )
        w_in_outer = evaluate_inner_face_weight(out_xyz, anatomy)
        out_rgb = eval_frontal_sh3_rgb(
            out_xyz, outer_bundle.outer_dc, outer_bundle.outer_sh_rest_cm
        )
        out_luma = 0.299 * out_rgb[:, 0] + 0.587 * out_rgb[:, 1] + 0.114 * out_rgb[:, 2]

        # Smoothly snap perimeter exterior-skin normal offset flush onto P0 outer_shell manifold
        clean_out_surf = (
            (w_in_outer > 0.01)
            & (w_in_outer < 0.96)
            & (outer_bundle.outer_opacity >= 0.04)
            & (out_xyz[:, 2] > float(anatomy.eye_mid[2]) - 0.018)
            & (out_luma > 0.38)
            & (out_luma < 0.93)
        )
        perim_snap = (
            is_ext_skin
            & (op_out >= MIN_EXPORT_INNER_OPACITY)
            & (w_in > 0.0)
            & (w_in < PERIMETER_MANIFOLD_WEIGHT_MAX)
        )
        if int(np.sum(clean_out_surf)) >= 64 and np.any(perim_snap):
            surf_pts = out_xyz[clean_out_surf]
            surf_tree = cKDTree(surf_pts)
            _, nn_k = surf_tree.query(w_xyz[perim_snap], k=min(8, len(surf_pts)))
            nn_pts = surf_pts[nn_k]
            if nn_pts.ndim == 2:
                nn_pts = nn_pts[:, None, :]
            normals_p = f_mats[binding[perim_snap], :, 1]
            dn_samples = np.einsum("nkj,nj->nk", nn_pts - w_xyz[perim_snap, None, :], normals_p)
            dn_med = np.clip(np.median(dn_samples, axis=1), -0.0075, 0.0035)
            snap_blend = np.power(
                np.clip(
                    (PERIMETER_MANIFOLD_WEIGHT_MAX - w_in[perim_snap])
                    / PERIMETER_MANIFOLD_WEIGHT_MAX,
                    0.0,
                    1.0,
                ),
                1.10,
            )
            metric_xyz[perim_snap, 1] += snap_blend * dn_med
            w_xyz[perim_snap] = f_centers[binding[perim_snap]] + np.einsum(
                "nij,nj->ni", f_mats[binding[perim_snap]], metric_xyz[perim_snap]
            )

        # Harmonize exterior-skin RGB radiance gently across front-surface overlap splats only
        # (reject dark filler via luma > 0.45 and preserve bright forehead highlights < 0.92).
        in_rgb = eval_frontal_sh3_rgb(w_xyz, dc_out, sh_out)
        in_luma = 0.299 * in_rgb[:, 0] + 0.587 * in_rgb[:, 1] + 0.114 * in_rgb[:, 2]
        in_seam = (
            is_ext_skin
            & (w_in > 0.20)
            & (w_in < 0.85)
            & (op_out > 0.15)
            & (w_xyz[:, 2] > float(anatomy.eye_mid[2]) - 0.012)
            & (in_luma > 0.45)
            & (in_luma < 0.92)
        )
        out_seam = (
            clean_out_surf
            & (w_in_outer > 0.20)
            & (w_in_outer < 0.85)
            & (outer_bundle.outer_opacity > 0.15)
            & (out_xyz[:, 2] > float(anatomy.eye_mid[2]) - 0.012)
            & (out_luma > 0.45)
            & (out_luma < 0.92)
        )
        if int(np.sum(in_seam)) >= 64 and int(np.sum(out_seam)) >= 64:
            mean_in = np.average(in_rgb[in_seam], axis=0, weights=op_out[in_seam])
            mean_out = np.average(
                out_rgb[out_seam], axis=0, weights=outer_bundle.outer_opacity[out_seam]
            )
            luma_in_m = float(0.299 * mean_in[0] + 0.587 * mean_in[1] + 0.114 * mean_in[2])
            luma_out_m = float(0.299 * mean_out[0] + 0.587 * mean_out[1] + 0.114 * mean_out[2])
            g_luma = float(np.clip(luma_out_m / max(luma_in_m, 0.08), 0.96, 1.04))
            raw_gains = np.clip(
                mean_out / np.maximum(mean_in, 0.08),
                g_luma * 0.985,
                g_luma * 1.015,
            )
            # Full gain on exterior skin & eyelids; 45% on outer vermilion lips; 0% on eyes/teeth
            harm_w = np.zeros(len(binding), dtype=np.float64)
            harm_w[is_ext_skin | topo.eyelid_faces[binding]] = 1.0
            harm_w[topo.lips_tight_faces[binding]] = 0.45
            eff_gains = (1.0 + harm_w[:, None] * (raw_gains[None, :] - 1.0)).astype(np.float32)

            base_dc_rgb = (0.5 + SH0_C0 * dc_out) * eff_gains
            dc_out = ((base_dc_rgb - 0.5) / SH0_C0).astype(np.float32)
            sh_3_15 = sh_out.reshape(-1, 3, 15) * eff_gains[:, :, None]
            sh_out = sh_3_15.reshape(-1, 45).astype(np.float32)

    local_xyz_out = (metric_xyz / sf_inner[:, None].astype(np.float64)).astype(np.float32)
    keep = op_out >= MIN_EXPORT_INNER_OPACITY
    if out_keep_mask is not None:
        out_keep_mask.append(keep)
    return (
        local_xyz_out[keep],
        local_rot_wxyz[keep],
        local_scale_out[keep],
        op_out[keep].astype(np.float32),
        dc_out[keep],
        sh_out[keep],
        binding[keep],
    )


def export_web_bundle(
    paths: P1PipelinePaths,
    *,
    iteration: int = int(TrainingConst.ITERATIONS),
    export_all_takes: bool = False,
    web_format: WebAssetFormat = WebAssetFormat.GVA3,
) -> WebExportSummary:
    """Export ``flame_model.bin``, harmonized ``gv_avatar.bin``, and ``drive_*.bin``.

    ``web_format`` selects ``GVA3`` (compact quantized, default) or full-precision ``GVA2``.
    """
    require_flame_assets(paths.flame_assets_dir)
    manifest_path = paths.merged_dir / "merge_manifest.json"
    if not manifest_path.is_file():
        msg = f"Merge manifest not found: {manifest_path}; run --stage merge first"
        raise FileNotFoundError(msg)
    manifest = MergeManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    outer_npz_path = paths.merged_dir / OUTER_SHELL_ARCHIVE_NAME
    outer_bundle: OuterShellBundle | None = (
        load_outer_shell_npz(outer_npz_path) if outer_npz_path.is_file() else None
    )

    saved_cwd = os.getcwd()
    os.environ["P1_FLAME_ASSETS_DIR"] = str(paths.flame_assets_dir)
    gv_dir_str = str(paths.gaussian_avatars_dir)
    inserted = False
    if gv_dir_str not in sys.path:
        sys.path.insert(0, gv_dir_str)
        inserted = True

    try:
        os.chdir(paths.gaussian_avatars_dir)
        from scene import FlameGaussianModel, Scene

        args = Namespace(
            source_path=str(paths.merged_dir),
            model_path=str(paths.gv_out_dir),
            images="images",
            resolution=-1,
            white_background=True,
            data_device="cuda",
            eval=False,
            bind_to_mesh=True,
            disable_flame_static_offset=False,
            not_finetune_flame_params=False,
            select_camera_id=-1,
            sh_degree=int(TrainingConst.SH_DEGREE),
            target_path="",
            convert_SHs_python=False,
            compute_cov3D_python=False,
            debug=False,
        )
        model = FlameGaussianModel(int(TrainingConst.SH_DEGREE), False, False)
        Scene(args, model, load_iteration=iteration)

        fm = model.flame_model
        fp = model.flame_param
        n_raw_inner = int(model._xyz.shape[0])

        paths.web_out_dir.mkdir(parents=True, exist_ok=True)

        shape_o = cast(NDArray[np.float32], fp["shape"].detach().cpu().numpy().astype(np.float32))
        static_off_raw = cast(
            NDArray[np.float32], fp["static_offset"].detach().cpu().numpy().astype(np.float32)
        )
        static_off = static_off_raw[0] if static_off_raw.ndim == 3 else static_off_raw
        v_template = cast(
            NDArray[np.float32], fm.v_template.detach().cpu().numpy().astype(np.float32)
        )
        if len(static_off) < len(v_template):
            padded_off = np.zeros_like(v_template)
            padded_off[: len(static_off)] = static_off
            static_off = padded_off
        shapedirs = cast(
            NDArray[np.float32], fm.shapedirs.detach().cpu().numpy().astype(np.float32)
        )
        n_shape = int(FlameTopologyConst.NUM_SHAPE_PARAMS)
        n_expr = int(FlameTopologyConst.NUM_EXPR_PARAMS)
        shape_delta = np.einsum("l,vkl->vk", shape_o[:n_shape], shapedirs[:, :, :n_shape])
        v_shaped_fixed = (v_template + shape_delta + static_off[: len(v_template)]).astype(
            np.float32
        )
        expr_dirs = (
            shapedirs[:, :, n_shape : n_shape + n_expr]
            .transpose(2, 0, 1)
            .reshape(n_expr, -1)
            .astype(np.float32)
        )
        posedirs = cast(NDArray[np.float32], fm.posedirs.detach().cpu().numpy().astype(np.float32))
        j_regressor = cast(
            NDArray[np.float32], fm.J_regressor.detach().cpu().numpy().astype(np.float32)
        )
        lbs_weights = cast(
            NDArray[np.float32], fm.lbs_weights.detach().cpu().numpy().astype(np.float32)
        )
        parents = cast(NDArray[np.int32], fm.parents.detach().cpu().numpy().astype(np.int32))
        base_faces = cast(NDArray[np.int32], fm.faces.detach().cpu().numpy().astype(np.int32))
        t_orbit0 = cast(
            NDArray[np.float32], fp["translation"][0].detach().cpu().numpy().astype(np.float32)
        )

        raw_xyz = cast(NDArray[np.float32], model._xyz.detach().cpu().numpy().astype(np.float32))
        raw_rot = cast(
            NDArray[np.float32], model._rotation.detach().cpu().numpy().astype(np.float32)
        )
        raw_rot = (
            raw_rot / np.maximum(np.linalg.norm(raw_rot, axis=1, keepdims=True), 1e-12)
        ).astype(np.float32)
        raw_scale = np.exp(
            cast(NDArray[np.float32], model._scaling.detach().cpu().numpy().astype(np.float32))
        ).astype(np.float32)
        raw_op_logit = cast(
            NDArray[np.float32], model._opacity.detach().cpu().numpy().astype(np.float32)
        )
        raw_opacity = (
            (1.0 / (1.0 + np.exp(-np.clip(raw_op_logit, -20.0, 20.0))))
            .reshape(-1)
            .astype(np.float32)
        )
        raw_dc = cast(
            NDArray[np.float32],
            model._features_dc.detach().cpu().numpy().reshape(n_raw_inner, 3).astype(np.float32),
        )
        rest = cast(
            NDArray[np.float32], model._features_rest.detach().cpu().numpy().astype(np.float32)
        )
        raw_sh_cm = cast(
            NDArray[np.float32],
            rest.transpose(0, 2, 1).reshape(n_raw_inner, 45).astype(np.float32),
        )
        raw_binding = cast(NDArray[np.int32], model.binding.detach().cpu().numpy().astype(np.int32))

        keep_mask_box: list[NDArray[np.bool_]] = []
        (
            local_xyz,
            rot,
            local_scale,
            opacity,
            dc,
            sh_rest_cm,
            binding,
        ) = harmonize_trained_inner_with_outer_shell(
            local_xyz=raw_xyz,
            local_rot_wxyz=raw_rot,
            local_scale=raw_scale,
            opacity=raw_opacity,
            dc=raw_dc,
            sh_rest_cm=raw_sh_cm,
            binding=raw_binding,
            v_shaped_fixed=v_shaped_fixed,
            base_faces=base_faces,
            j_regressor=j_regressor,
            lbs_weights=lbs_weights,
            canonical_translation=t_orbit0,
            outer_bundle=outer_bundle,
            out_keep_mask=keep_mask_box,
        )
        inner_keep_mask = (
            keep_mask_box[0] if keep_mask_box else np.ones(n_raw_inner, dtype=np.bool_)
        )

        outer_count = 0
        if outer_bundle is not None:
            (
                v_shaped_out,
                expr_dirs_out,
                posedirs_out,
                j_reg_out,
                lbs_out,
                faces_out,
            ) = extend_flame_tensors_with_outer_anchors(
                v_shaped_fixed=v_shaped_fixed,
                expr_dirs=expr_dirs,
                posedirs=posedirs,
                j_regressor=j_regressor,
                lbs_weights=lbs_weights,
                faces=base_faces,
                outer_bundle=outer_bundle,
            )
            local_xyz = np.concatenate([local_xyz, outer_bundle.outer_local_xyz], axis=0)
            rot = np.concatenate([rot, outer_bundle.outer_local_rot_wxyz], axis=0)
            local_scale = np.concatenate([local_scale, outer_bundle.outer_local_scale], axis=0)
            opacity = np.concatenate([opacity, outer_bundle.outer_opacity], axis=0)
            dc = np.concatenate([dc, outer_bundle.outer_dc], axis=0)
            sh_rest_cm = np.concatenate([sh_rest_cm, outer_bundle.outer_sh_rest_cm], axis=0)
            binding = np.concatenate([binding, outer_bundle.outer_binding], axis=0)
            outer_count = int(outer_bundle.outer_local_xyz.shape[0])
        else:
            v_shaped_out = v_shaped_fixed
            expr_dirs_out = expr_dirs
            posedirs_out = posedirs
            j_reg_out = j_regressor
            lbs_out = lbs_weights
            faces_out = base_faces

        num_faces_out = int(faces_out.shape[0])
        if int(base_faces.shape[0]) >= int(FlameTopologyConst.NUM_FACES):
            v_world_out0 = v_shaped_out.astype(np.float64) + t_orbit0.astype(np.float64)[None, :]
            s_xyz, s_rot, s_sc, s_op, s_dc, s_sh, s_bind = build_submental_chin_seal_splats(
                v_world0=v_world_out0,
                base_faces=base_faces,
                lbs_weights=lbs_weights.astype(np.float64),
                existing_local_xyz=local_xyz,
                existing_opacity=opacity,
                existing_dc=dc,
                existing_binding=binding,
                all_faces=faces_out,
            )
            if len(s_bind) > 0:
                inner_n = len(binding) - outer_count
                local_xyz = np.concatenate(
                    [local_xyz[:inner_n], s_xyz, local_xyz[inner_n:]], axis=0
                )
                rot = np.concatenate([rot[:inner_n], s_rot, rot[inner_n:]], axis=0)
                local_scale = np.concatenate(
                    [local_scale[:inner_n], s_sc, local_scale[inner_n:]], axis=0
                )
                opacity = np.concatenate([opacity[:inner_n], s_op, opacity[inner_n:]], axis=0)
                dc = np.concatenate([dc[:inner_n], s_dc, dc[inner_n:]], axis=0)
                sh_rest_cm = np.concatenate(
                    [sh_rest_cm[:inner_n], s_sh, sh_rest_cm[inner_n:]], axis=0
                )
                binding = np.concatenate([binding[:inner_n], s_bind, binding[inner_n:]], axis=0)
            opacity, dc, sh_rest_cm = sanitize_submental_dark_outliers(
                v_world0=v_world_out0,
                base_faces=base_faces,
                lbs_weights=lbs_weights.astype(np.float64),
                local_xyz=local_xyz,
                opacity=opacity,
                dc=dc,
                sh_rest_cm=sh_rest_cm,
                binding=binding,
                all_faces=faces_out,
                inner_count=len(binding) - outer_count,
            )
            d_xyz, d_rot, d_sc, d_op, d_dc, d_sh, d_bind = build_oral_cavity_dome_splats(
                v_world0=v_world_out0,
                faces=faces_out,
            )
            local_xyz = np.concatenate([local_xyz, d_xyz], axis=0)
            rot = np.concatenate([rot, d_rot], axis=0)
            local_scale = np.concatenate([local_scale, d_sc], axis=0)
            opacity = np.concatenate([opacity, d_op], axis=0)
            dc = np.concatenate([dc, d_dc], axis=0)
            sh_rest_cm = np.concatenate([sh_rest_cm, d_sh], axis=0)
            binding = np.concatenate([binding, d_bind], axis=0)
        n_total_splats = int(local_xyz.shape[0])

        flame_model_path = paths.web_out_dir / "flame_model.bin"
        flame_model_path.write_bytes(
            pack_flame_model_bytes(
                v_shaped_fixed=v_shaped_out,
                expr_dirs=expr_dirs_out,
                posedirs=posedirs_out,
                j_regressor=j_reg_out,
                lbs_weights=lbs_out,
                parents=parents,
                faces=faces_out,
            )
        )

        gv_avatar_path = paths.web_out_dir / "gv_avatar.bin"
        # Clip extreme <0.01% SH outlier spikes (skin <= 0.35, eyeballs <= 0.55 for sharp specular
        # catchlights) so GVA3 int8 quantization allocates high precision without clipping corneas.
        topo_exp = resolve_topology_for_mesh(base_faces, lbs_weights.astype(np.float64))
        is_eb_exp = (binding >= 0) & (binding < len(base_faces))
        eb_flags = np.zeros(len(binding), dtype=np.bool_)
        eb_flags[is_eb_exp] = topo_exp.eyeball_faces[binding[is_eb_exp]]
        sh_cap = np.where(eb_flags, MAX_EXPORT_EYEBALL_SH_REST_ABS, MAX_EXPORT_SH_REST_ABS).astype(
            np.float32
        )[:, None]
        sh_rest_export = np.clip(sh_rest_cm, -sh_cap, sh_cap).astype(np.float32)
        gva2_bytes = pack_gv_avatar_bytes(
            local_xyz=local_xyz,
            local_rot_wxyz=rot,
            local_scale=local_scale,
            opacity=opacity,
            dc=dc,
            sh_rest_channel_major=sh_rest_export,
            binding=binding,
            num_faces=num_faces_out,
        )
        if web_format == WebAssetFormat.GVA3:
            gva3_bytes, gva3_report = compress_gv_avatar_bytes(gva2_bytes)
            gv_avatar_path.write_bytes(gva3_bytes)
            print(
                f"[export-web] GVA3 {gva3_report.source_bytes:,} -> "
                f"{gva3_report.compact_bytes:,} bytes ({gva3_report.ratio:.1%})"
            )
        else:
            gv_avatar_path.write_bytes(gva2_bytes)

        gv_blendshapes_path: Path | None = None
        blendshape_active_splats = 0
        bs_delta_tensor = getattr(model, "_bs_delta", None)
        bs_mlp_mod = getattr(model, "bs_mlp", None)
        if bs_delta_tensor is not None and bs_mlp_mod is not None:
            raw_bs_np = cast(
                NDArray[np.float32],
                bs_delta_tensor.detach().cpu().numpy().astype(np.float32),
            )
            if raw_bs_np.shape[0] == n_raw_inner:
                kept_bs = raw_bs_np[inner_keep_mask]
                aux_mask_t = model.point_aux.get("bs_mask") if hasattr(model, "point_aux") else None
                if aux_mask_t is not None and int(aux_mask_t.shape[0]) == n_raw_inner:
                    kept_mask = (
                        aux_mask_t.detach().cpu().numpy().astype(np.float32)[inner_keep_mask] > 0.5
                    )
                else:
                    kept_mask = np.ones(kept_bs.shape[0], dtype=np.bool_)
                nonzero_mask = np.max(np.abs(kept_bs), axis=(1, 2)) > 1e-7
                active_idx = np.where(kept_mask & nonzero_mask)[0].astype(np.uint32)
                w_dict = bs_mlp_mod.export_numpy_weights()
                w1_np = cast(NDArray[np.float32], w_dict["w1"])
                b1_np = cast(NDArray[np.float32], w_dict["b1"])
                w2_np = cast(NDArray[np.float32], w_dict["w2"])
                b2_np = cast(NDArray[np.float32], w_dict["b2"])
                bs_data = ReducedBlendshapesData(
                    total_splats=n_total_splats,
                    active_indices=active_idx,
                    dxyz=kept_bs[active_idx, :, :3].astype(np.float32),
                    ddc=kept_bs[active_idx, :, 3:6].astype(np.float32),
                    mlp_w1=w1_np.astype(np.float32),
                    mlp_b1=b1_np.astype(np.float32),
                    mlp_w2=w2_np.astype(np.float32),
                    mlp_b2=b2_np.astype(np.float32),
                )
                gvb1_bytes = encode_gvb1_bytes(bs_data)
                gv_blendshapes_path = paths.web_out_dir / "gv_blendshapes.bin"
                gv_blendshapes_path.write_bytes(gvb1_bytes)
                blendshape_active_splats = int(active_idx.shape[0])
                print(
                    f"[export-web] GVB1 {blendshape_active_splats:,} active splats, "
                    f"K={bs_data.num_bases}, {len(gvb1_bytes):,} bytes"
                )

        expr_all = cast(NDArray[np.float32], fp["expr"].detach().cpu().numpy().astype(np.float32))
        rot_all = cast(
            NDArray[np.float32], fp["rotation"].detach().cpu().numpy().astype(np.float32)
        )
        neck_all = cast(
            NDArray[np.float32], fp["neck_pose"].detach().cpu().numpy().astype(np.float32)
        )
        jaw_all = cast(
            NDArray[np.float32], fp["jaw_pose"].detach().cpu().numpy().astype(np.float32)
        )
        eyes_all = cast(
            NDArray[np.float32], fp["eyes_pose"].detach().cpu().numpy().astype(np.float32)
        )
        trans_all = cast(
            NDArray[np.float32], fp["translation"].detach().cpu().numpy().astype(np.float32)
        )
        all_118 = np.concatenate(
            [expr_all[:, :n_expr], rot_all, neck_all, jaw_all, eyes_all, trans_all],
            axis=1,
        ).astype(np.float32)

        drive_paths: dict[str, Path] = {}
        fallback_eyes = derive_subject_frontal_eyes_pose(all_118, start_dynamic_ts=1)
        provisional_neutral = derive_calm_frontal_neutral_row(
            all_118,
            t_orbit0,
            start_dynamic_ts=1,
            frontal_eyes_pose=fallback_eyes,
        )
        frontal_eyes = calibrate_dual_axis_gaze_from_composited_eyes(
            local_xyz=local_xyz,
            local_scale=local_scale,
            opacity=opacity,
            dc=dc,
            sh_rest_cm=sh_rest_export,
            binding=binding,
            v_shaped_fixed=v_shaped_out,
            expr_dirs=expr_dirs_out,
            neutral_expr=provisional_neutral[0, :n_expr],
            j_regressor=j_reg_out,
            lbs_weights=lbs_out,
            base_faces=base_faces,
            canonical_translation=t_orbit0,
            fallback_eyes_pose=fallback_eyes,
        )
        print(
            "[export-web] Dual-axis calibrated frontal eyes_pose (deg): "
            f"L=({np.degrees(frontal_eyes[0]):+.2f}, {np.degrees(frontal_eyes[1]):+.2f}), "
            f"R=({np.degrees(frontal_eyes[3]):+.2f}, {np.degrees(frontal_eyes[4]):+.2f})"
        )
        neutral_row = derive_calm_frontal_neutral_row(
            all_118,
            t_orbit0,
            start_dynamic_ts=1,
            frontal_eyes_pose=frontal_eyes,
        )
        neutral_path = paths.web_out_dir / "drive_neutral.bin"
        neutral_path.write_bytes(pack_drive_track_bytes(neutral_row))
        drive_paths["neutral"] = neutral_path

        has_legacy = any(t.take_name in LEGACY_WEB_TAKE_FILENAMES for t in manifest.takes)
        for take_range in manifest.takes:
            if (
                not export_all_takes
                and has_legacy
                and take_range.take_name not in LEGACY_WEB_TAKE_FILENAMES
            ):
                continue
            out_name = LEGACY_WEB_TAKE_FILENAMES.get(
                take_range.take_name, f"drive_{take_range.take_name}.bin"
            )
            raw_slice = all_118[take_range.start_timestep : take_range.end_timestep + 1]
            stabilized_slice = (
                stabilize_dynamic_drive_track(
                    raw_slice,
                    t_orbit0,
                    frontal_eyes_pose=frontal_eyes,
                )
                if outer_bundle is not None
                else raw_slice
            )
            track_path = paths.web_out_dir / out_name
            track_path.write_bytes(pack_drive_track_bytes(stabilized_slice))
            drive_paths[take_range.take_name] = track_path
    finally:
        os.chdir(saved_cwd)
        if inserted and gv_dir_str in sys.path:
            sys.path.remove(gv_dir_str)

    return WebExportSummary(
        iteration=iteration,
        gaussian_count=n_total_splats,
        face_count=num_faces_out,
        gv_avatar_path=gv_avatar_path,
        flame_model_path=flame_model_path,
        drive_track_paths=drive_paths,
        outer_shell_splat_count=outer_count,
        used_finetuned_params=True,
        gv_blendshapes_path=gv_blendshapes_path,
        blendshape_active_splats=blendshape_active_splats,
    )
