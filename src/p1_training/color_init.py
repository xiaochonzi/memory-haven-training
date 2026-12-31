"""Multi-frame dynamic observation back-projection color initialization for starter Gaussians.

Replaces flat anatomical constant RGB priors on unanchored ``teeth_labial_faces``,
``inner_mouth_faces``, and uncovered anterior ``sclera_faces`` starter seeds with trimmed-median
real subject RGB pixels sampled from aligned wide-open-mouth and straight-gaze dynamic video
frames, accelerating oral/dental convergence without polluting static skin or outer-shell seams.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import cast

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from p1_training.flame_topology import (
    LIP_INSIDE_RING_LOWER_VIDS,
    LIP_INSIDE_RING_UPPER_VIDS,
)
from p1_training.outer_shell import (
    SH0_C0,
    OuterShellBundle,
    compute_triangle_frames,
)

OPENGL_TO_OPENCV_CAM: NDArray[np.float64] = np.diag([1.0, -1.0, -1.0, 1.0])

DEFAULT_MAX_TEETH_FRAMES: int = 24
DEFAULT_MAX_SCLERA_FRAMES: int = 16
DEFAULT_MIN_VALID_SAMPLES: int = 3
TEETH_MIN_LIP_OPEN_MM: float = 3.0
TEETH_MAX_HEAD_YAW_RAD: float = 0.22
SCLERA_MAX_HEAD_YAW_RAD: float = 0.18
MIN_FRONT_FACING_COS_ORAL: float = 0.10
MIN_FRONT_FACING_COS_SCLERA: float = 0.15
WHITE_MATTE_LUMA_CUTOFF: float = 0.94
WHITE_MATTE_SAT_CUTOFF: float = 0.06
TEETH_LUMA_MIN: float = 0.25
TEETH_LUMA_MAX: float = 0.88
ORAL_LUMA_MIN: float = 0.03
ORAL_LUMA_MAX: float = 0.55
SCLERA_LUMA_MIN: float = 0.35
SCLERA_LUMA_MAX: float = 0.92
SCLERA_SAT_MAX: float = 0.28
LIP_APERTURE_PAD_PX: float = 2.0
TRIM_FRACTION: float = 0.15


@dataclass(frozen=True, slots=True)
class DynamicColorInitFrame:
    """One aligned, harmonized dynamic frame available for starter color back-projection."""

    verts_world: NDArray[np.float64]
    c2w_orbit_gl: NDArray[np.float64]
    fovx_rad: float
    rgb_u8: NDArray[np.uint8]
    lip_open_mm: float
    head_yaw_rad: float
    is_off_gaze: bool
    scale_ok: bool


class StarterColorInitSummary(BaseModel):
    """Diagnostics for multi-frame starter Gaussian color back-projection."""

    teeth_oral_colored: int = Field(
        default=0,
        ge=0,
        description="Count of unanchored teeth/oral starter Gaussians updated from video pixels.",
    )
    teeth_oral_total: int = Field(
        default=0,
        ge=0,
        description="Total unanchored teeth/oral starter Gaussians eligible for back-projection.",
    )
    sclera_colored: int = Field(
        default=0,
        ge=0,
        description="Count of unanchored sclera starter Gaussians updated from video pixels.",
    )
    sclera_total: int = Field(
        default=0,
        ge=0,
        description="Total unanchored sclera starter Gaussians eligible for back-projection.",
    )
    teeth_frames_used: int = Field(
        default=0,
        ge=0,
        description="Count of open-mouth frontal dynamic frames used for teeth/oral sampling.",
    )
    sclera_frames_used: int = Field(
        default=0,
        ge=0,
        description="Count of straight-gaze low-yaw dynamic frames used for sclera sampling.",
    )


def _project_centered(
    points_world: NDArray[np.float64],
    c2w_gl: NDArray[np.float64],
    fovx_rad: float,
    width: int,
    height: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Project upright world 3D points into centered pinhole pixel coordinates."""
    c2w_cv = c2w_gl @ OPENGL_TO_OPENCV_CAM
    w2c = np.linalg.inv(c2w_cv)
    pcam = (points_world @ w2c[:3, :3].T) + w2c[:3, 3]
    fx = 0.5 * float(width) / math.tan(0.5 * float(fovx_rad))
    z_safe = np.maximum(pcam[:, 2], 1e-4)
    u_px = fx * (pcam[:, 0] / z_safe) + 0.5 * float(width)
    v_px = fx * (pcam[:, 1] / z_safe) + 0.5 * float(height)
    return u_px, v_px, pcam[:, 2]


def _bilinear_sample_rgb(
    rgb_u8: NDArray[np.uint8],
    u_px: NDArray[np.float64],
    v_px: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Sample bilinearly interpolated RGB in ``[0, 1]`` at float pixel coordinates ``(u, v)``."""
    height, width = rgb_u8.shape[:2]
    u_c = np.clip(u_px, 0.0, float(width - 1) - 1e-6)
    v_c = np.clip(v_px, 0.0, float(height - 1) - 1e-6)
    x0 = np.floor(u_c).astype(np.int32)
    y0 = np.floor(v_c).astype(np.int32)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = (u_c - x0)[:, None]
    wy = (v_c - y0)[:, None]

    c00 = rgb_u8[y0, x0, :3].astype(np.float64)
    c10 = rgb_u8[y0, x1, :3].astype(np.float64)
    c01 = rgb_u8[y1, x0, :3].astype(np.float64)
    c11 = rgb_u8[y1, x1, :3].astype(np.float64)
    top = c00 * (1.0 - wx) + c10 * wx
    bot = c01 * (1.0 - wx) + c11 * wx
    return (top * (1.0 - wy) + bot * wy) / 255.0


def _rgb_luma_and_sat(rgb: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute Rec.601 luma and HSV saturation in ``[0, 1]`` for ``(N, 3)`` RGB arrays."""
    luma = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    c_max = np.max(rgb, axis=1)
    c_min = np.min(rgb, axis=1)
    sat = (c_max - c_min) / np.maximum(c_max, 1e-4)
    return luma, sat


def _trimmed_median_rgb(samples: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute luma-trimmed median RGB across ``(K, 3)`` multi-frame color observations."""
    n_s = int(samples.shape[0])
    if n_s >= 5:
        luma = 0.299 * samples[:, 0] + 0.587 * samples[:, 1] + 0.114 * samples[:, 2]
        order = np.argsort(luma)
        trim = max(1, int(math.floor(n_s * TRIM_FRACTION)))
        if n_s - 2 * trim >= 1:
            samples = samples[order[trim : n_s - trim]]
    return np.asarray(np.median(samples, axis=0), dtype=np.float64)


def _clamp_rgb_luma(
    rgb: NDArray[np.float64], luma_min: float, luma_max: float
) -> NDArray[np.float64]:
    """Scale RGB proportionally when its luma falls outside ``[luma_min, luma_max]``."""
    luma = float(0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])
    if luma < 1e-5:
        return np.full((3,), luma_min, dtype=np.float64)
    if luma < luma_min:
        return cast(NDArray[np.float64], np.clip(rgb * (luma_min / luma), 0.0, 1.0))
    if luma > luma_max:
        return cast(NDArray[np.float64], np.clip(rgb * (luma_max / luma), 0.0, 1.0))
    return cast(NDArray[np.float64], np.clip(rgb, 0.0, 1.0))


def backproject_dynamic_starter_colors(
    *,
    outer_bundle: OuterShellBundle,
    faces: NDArray[np.int32],
    frames: Sequence[DynamicColorInitFrame],
    max_teeth_frames: int = DEFAULT_MAX_TEETH_FRAMES,
    max_sclera_frames: int = DEFAULT_MAX_SCLERA_FRAMES,
    min_valid_samples: int = DEFAULT_MIN_VALID_SAMPLES,
) -> tuple[OuterShellBundle, StarterColorInitSummary]:
    """Back-project aligned dynamic video RGB onto unanchored teeth, oral, and sclera starters.

    Args:
        outer_bundle: Prebuilt ``OuterShellBundle`` containing inner starter Gaussians.
        faces: Base FLAME-2023 + teeth triangle indices of shape ``(F, 3)``.
        frames: Sequence of aligned, white-balance harmonized dynamic frames.
        max_teeth_frames: Upper bound on widest-open-mouth frames sampled for teeth/oral seeds.
        max_sclera_frames: Upper bound on straight-gaze frames sampled for sclera seeds.
        min_valid_samples: Minimum multi-frame observations required before overriding a seed prior.

    Returns:
        Tuple ``(updated_bundle, summary)`` with updated ``inner_dc`` on valid starter seeds.
    """
    n_inner = int(outer_bundle.inner_local_xyz.shape[0])
    if n_inner == 0 or len(frames) == 0:
        return outer_bundle, StarterColorInitSummary()

    n_faces = int(faces.shape[0])
    bind = outer_bundle.inner_binding
    valid_b = (bind >= 0) & (bind < n_faces)
    if outer_bundle.inner_anchor_weight.shape[0] == n_inner:
        unanchored = valid_b & (outer_bundle.inner_anchor_weight <= 0.0)
    else:
        unanchored = valid_b

    has_teeth = outer_bundle.teeth_face_mask.shape[0] == n_faces
    has_oral = outer_bundle.oral_cavity_face_mask.shape[0] == n_faces
    has_eye = outer_bundle.eyeball_face_mask.shape[0] == n_faces

    b_safe = np.where(valid_b, bind, 0)
    is_teeth_seed = unanchored & (outer_bundle.teeth_face_mask[b_safe] if has_teeth else False)
    is_oral_seed = unanchored & (outer_bundle.oral_cavity_face_mask[b_safe] if has_oral else False)
    is_teeth_or_oral = is_teeth_seed | is_oral_seed
    is_sclera_seed = unanchored & (outer_bundle.eyeball_face_mask[b_safe] if has_eye else False)

    teeth_oral_idx = np.where(is_teeth_or_oral)[0]
    sclera_idx = np.where(is_sclera_seed)[0]

    new_dc = outer_bundle.inner_dc.copy()
    local_xyz = outer_bundle.inner_local_xyz.astype(np.float64)

    # 1. Select widest-open-mouth low-yaw frames for teeth & oral cavity back-projection
    teeth_candidates = [
        fr
        for fr in frames
        if fr.scale_ok
        and abs(fr.head_yaw_rad) <= TEETH_MAX_HEAD_YAW_RAD
        and fr.lip_open_mm >= TEETH_MIN_LIP_OPEN_MM
    ]
    teeth_candidates.sort(key=lambda fr: fr.lip_open_mm, reverse=True)
    selected_teeth_frames = teeth_candidates[: max(0, int(max_teeth_frames))]

    teeth_oral_colored = 0
    if len(teeth_oral_idx) > 0 and len(selected_teeth_frames) > 0:
        per_seed_samples: list[list[NDArray[np.float64]]] = [[] for _ in range(len(teeth_oral_idx))]
        sel_bind = bind[teeth_oral_idx]
        sel_lxyz = local_xyz[teeth_oral_idx]
        has_lip_verts = max(*LIP_INSIDE_RING_UPPER_VIDS, *LIP_INSIDE_RING_LOWER_VIDS) < int(
            selected_teeth_frames[0].verts_world.shape[0]
        )

        for fr in selected_teeth_frames:
            h_img, w_img = fr.rgb_u8.shape[:2]
            if h_img < 4 or w_img < 4:
                continue
            f_centers, f_orients, f_scales = compute_triangle_frames(fr.verts_world, faces)
            pts_w = f_centers[sel_bind] + np.einsum(
                "nij,nj->ni",
                f_orients[sel_bind],
                sel_lxyz * f_scales[sel_bind, None],
            )
            normals_w = f_orients[sel_bind, :, 1]
            cam_pos = fr.c2w_orbit_gl[:3, 3]
            view_dir = cam_pos[None, :] - pts_w
            view_dir = view_dir / np.maximum(np.linalg.norm(view_dir, axis=1, keepdims=True), 1e-8)
            front_ok = np.sum(normals_w * view_dir, axis=1) > MIN_FRONT_FACING_COS_ORAL

            u_px, v_px, z_cam = _project_centered(pts_w, fr.c2w_orbit_gl, fr.fovx_rad, w_img, h_img)
            in_bounds = (
                front_ok
                & (z_cam > 0.12)
                & (u_px >= 1.0)
                & (u_px <= float(w_img - 2))
                & (v_px >= 1.0)
                & (v_px <= float(h_img - 2))
            )

            if has_lip_verts and np.any(in_bounds):
                up_u, up_v, up_z = _project_centered(
                    fr.verts_world[list(LIP_INSIDE_RING_UPPER_VIDS)],
                    fr.c2w_orbit_gl,
                    fr.fovx_rad,
                    w_img,
                    h_img,
                )
                lo_u, lo_v, lo_z = _project_centered(
                    fr.verts_world[list(LIP_INSIDE_RING_LOWER_VIDS)],
                    fr.c2w_orbit_gl,
                    fr.fovx_rad,
                    w_img,
                    h_img,
                )
                if np.any(up_z > 0.12) and np.any(lo_z > 0.12):
                    u_min = min(float(up_u.min()), float(lo_u.min())) - LIP_APERTURE_PAD_PX
                    u_max = max(float(up_u.max()), float(lo_u.max())) + LIP_APERTURE_PAD_PX
                    v_top = min(float(up_v.min()), float(lo_v.min())) - LIP_APERTURE_PAD_PX
                    v_bot = max(float(up_v.max()), float(lo_v.max())) + LIP_APERTURE_PAD_PX
                    in_bounds = (
                        in_bounds
                        & (u_px >= u_min)
                        & (u_px <= u_max)
                        & (v_px >= v_top)
                        & (v_px <= v_bot)
                    )

            hit_local = np.where(in_bounds)[0]
            if len(hit_local) == 0:
                continue
            rgb_s = _bilinear_sample_rgb(fr.rgb_u8, u_px[hit_local], v_px[hit_local])
            luma_s, sat_s = _rgb_luma_and_sat(rgb_s)
            not_white_matte = ~(
                (luma_s > WHITE_MATTE_LUMA_CUTOFF) & (sat_s < WHITE_MATTE_SAT_CUTOFF)
            )
            for idx_pos, k_idx in enumerate(hit_local.tolist()):
                if bool(not_white_matte[idx_pos]):
                    per_seed_samples[k_idx].append(rgb_s[idx_pos])

        for local_i, global_i in enumerate(teeth_oral_idx.tolist()):
            obs = per_seed_samples[local_i]
            if len(obs) < min_valid_samples:
                continue
            med_rgb = _trimmed_median_rgb(np.vstack(obs))
            if bool(is_teeth_seed[global_i]):
                clamped = _clamp_rgb_luma(med_rgb, TEETH_LUMA_MIN, TEETH_LUMA_MAX)
            else:
                clamped = _clamp_rgb_luma(med_rgb, ORAL_LUMA_MIN, ORAL_LUMA_MAX)
            new_dc[global_i] = ((clamped - 0.5) / float(SH0_C0)).astype(np.float32)
            teeth_oral_colored += 1

    # 2. Select straight-gaze low-yaw frames for uncovered anterior sclera back-projection
    sclera_candidates = [
        fr
        for fr in frames
        if fr.scale_ok and (not fr.is_off_gaze) and abs(fr.head_yaw_rad) <= SCLERA_MAX_HEAD_YAW_RAD
    ]
    sclera_candidates.sort(key=lambda fr: abs(fr.head_yaw_rad))
    selected_sclera_frames = sclera_candidates[: max(0, int(max_sclera_frames))]

    sclera_colored = 0
    if len(sclera_idx) > 0 and len(selected_sclera_frames) > 0:
        sclera_samples: list[list[NDArray[np.float64]]] = [[] for _ in range(len(sclera_idx))]
        sel_bind_s = bind[sclera_idx]
        sel_lxyz_s = local_xyz[sclera_idx]

        for fr in selected_sclera_frames:
            h_img, w_img = fr.rgb_u8.shape[:2]
            if h_img < 4 or w_img < 4:
                continue
            f_centers, f_orients, f_scales = compute_triangle_frames(fr.verts_world, faces)
            pts_w = f_centers[sel_bind_s] + np.einsum(
                "nij,nj->ni",
                f_orients[sel_bind_s],
                sel_lxyz_s * f_scales[sel_bind_s, None],
            )
            normals_w = f_orients[sel_bind_s, :, 1]
            cam_pos = fr.c2w_orbit_gl[:3, 3]
            view_dir = cam_pos[None, :] - pts_w
            view_dir = view_dir / np.maximum(np.linalg.norm(view_dir, axis=1, keepdims=True), 1e-8)
            front_ok = np.sum(normals_w * view_dir, axis=1) > MIN_FRONT_FACING_COS_SCLERA

            u_px, v_px, z_cam = _project_centered(pts_w, fr.c2w_orbit_gl, fr.fovx_rad, w_img, h_img)
            in_bounds = (
                front_ok
                & (z_cam > 0.12)
                & (u_px >= 1.0)
                & (u_px <= float(w_img - 2))
                & (v_px >= 1.0)
                & (v_px <= float(h_img - 2))
            )
            hit_local = np.where(in_bounds)[0]
            if len(hit_local) == 0:
                continue
            rgb_s = _bilinear_sample_rgb(fr.rgb_u8, u_px[hit_local], v_px[hit_local])
            luma_s, sat_s = _rgb_luma_and_sat(rgb_s)
            is_clean_sclera = (
                (luma_s >= SCLERA_LUMA_MIN)
                & (luma_s <= SCLERA_LUMA_MAX)
                & (sat_s <= SCLERA_SAT_MAX)
            )
            for idx_pos, k_idx in enumerate(hit_local.tolist()):
                if bool(is_clean_sclera[idx_pos]):
                    sclera_samples[k_idx].append(rgb_s[idx_pos])

        for local_i, global_i in enumerate(sclera_idx.tolist()):
            obs = sclera_samples[local_i]
            if len(obs) < min_valid_samples:
                continue
            med_rgb = _trimmed_median_rgb(np.vstack(obs))
            clamped = _clamp_rgb_luma(med_rgb, SCLERA_LUMA_MIN, SCLERA_LUMA_MAX)
            new_dc[global_i] = ((clamped - 0.5) / float(SH0_C0)).astype(np.float32)
            sclera_colored += 1

    updated = replace(outer_bundle, inner_dc=new_dc)
    summary = StarterColorInitSummary(
        teeth_oral_colored=teeth_oral_colored,
        teeth_oral_total=int(len(teeth_oral_idx)),
        sclera_colored=sclera_colored,
        sclera_total=int(len(sclera_idx)),
        teeth_frames_used=len(selected_teeth_frames),
        sclera_frames_used=len(selected_sclera_frames),
    )
    return updated, summary
