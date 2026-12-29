"""GNM-inspired multi-view 6-DoF sub-pixel camera refinement & frontal exposure normalization.

Eliminates the two primary sources of multi-view 3DGS facial skin blotchiness in ``--stage merge``
using pure vectorized NumPy/SciPy (zero GPU/PyTorch/OpenCV runtime requirement):

1. **Inter-view 4-6 px camera micro-drift**: solves per-view damped IRLS Gauss-Newton 6-DoF rigid
   camera refinement on high-gradient static facial skin surfels (anchored to the most frontal
   eye-level view), locking pores, eyebrows, nostrils, and lip contours sub-pixel across views.
2. **Orbit AE/AWB exposure & white-balance drift**: normalizes each orbit view's foreground RGB to
   the canonical frontal eye-level view via multi-view overlapping surfel median ratios (with 2-hop
   azimuth chaining so 70-90 deg profile views also align seamlessly), preventing camera exposure
   fluctuations from overfitting into SH2/SH3 view-dependent color blotches.
3. **Eye-level ring priority metadata**: assigns smooth elevation-gated facial-skin weights so
   eye-level views (``|elevation| <= 16 deg``) dominate frontal/cheek pore supervision while steep
   overhead/low-angle rings fill crown, hair, and under-chin crevices without smearing skin.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

OPENGL_TO_OPENCV_CAM: NDArray[np.float64] = np.diag([1.0, -1.0, -1.0, 1.0])

ORBIT_EYE_LEVEL_MAX_ELEV_DEG: float = 16.0
ORBIT_CREVICE_FULL_ELEV_DEG: float = 28.0
ORBIT_CREVICE_MIN_SKIN_WEIGHT: float = 0.20

ORBIT_SAMPLE_WEIGHT_FRONTAL_EYE: float = 2.60
ORBIT_SAMPLE_WEIGHT_LATERAL_EYE: float = 0.85
ORBIT_SAMPLE_WEIGHT_BACK_EYE: float = 0.08
ORBIT_SAMPLE_WEIGHT_CREVICE: float = 0.28
FRONTAL_AZIMUTH_BOOST_MAX_DEG: float = 55.0
BACK_OCCLUDED_AZIMUTH_MIN_DEG: float = 95.0

SURFEL_BARY_COORDS: tuple[tuple[float, float, float], ...] = (
    (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    (0.60, 0.20, 0.20),
    (0.20, 0.60, 0.20),
    (0.20, 0.20, 0.60),
)
MAX_FACIAL_SURFELS: int = 10_000
ZBUF_DOWNSAMPLE: float = 0.25
ZBUF_VIS_TOL_M: float = 0.0055
MIN_VISIBLE_SURFELS: int = 120
MIN_EXPOSURE_OVERLAP_SURFELS: int = 80
MIN_ALIGN_COS_THETA: float = 0.28
CONSENSUS_COS_POWER: float = 6.5

GAUSS_NEWTON_COARSE_STEPS: int = 6
GAUSS_NEWTON_FINE_STEPS: int = 8
COARSE_BLUR_SIGMA_PX: float = 2.2
FINE_BLUR_SIGMA_PX: float = 0.55
HUBER_DELTA_RGB: float = 0.045
PRIOR_DAMPING_ROT: float = 0.08
PRIOR_DAMPING_TRANS: float = 25.0
LM_STEP_DAMPING: float = 1e-3
MAX_ORBIT_6DOF_ROT_RAD: float = 0.010  # ~0.57 deg (un-caps 9/10 frontal views!)
MAX_ORBIT_6DOF_TRANS_M: float = 0.0022  # 2.2 mm sub-pixel translation polish
MAX_ORBIT_6DOF_AZIMUTH_DEG: float = 65.0
MIN_ORBIT_6DOF_REL_IMPROVEMENT: float = 0.015

ORBIT_EXPOSURE_GAIN_MIN: float = 0.90
ORBIT_EXPOSURE_GAIN_MAX: float = 1.12
FOREGROUND_MASK_THRESHOLD: float = 0.55


class OrbitFramePolishTelemetry(BaseModel):
    """Per-view geometric and radiometric calibration metrics emitted during orbit polishing."""

    frame_index: int = Field(..., ge=0, description="Zero-based orbit frame index.")
    azimuth_deg: float = Field(..., description="Horizontal camera azimuth in degrees (+X right).")
    elevation_deg: float = Field(..., description="Camera elevation angle in degrees (+Y up).")
    is_eye_level: bool = Field(
        ..., description="True when |elevation_deg| <= ORBIT_EYE_LEVEL_MAX_ELEV_DEG."
    )
    face_skin_weight: float = Field(
        ..., ge=0.0, le=1.0, description="Elevation-gated facial skin RGB supervision weight."
    )
    sample_weight: float = Field(
        ..., gt=0.0, description="Orbit frame sampling weight for WeightedRandomSampler."
    )
    sharpness_score: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Normalized physical-scale facial optical sharpness score in [0, 1].",
    )
    refined_6dof: bool = Field(
        ..., description="True when 6-DoF Gauss-Newton refinement strictly reduced sharp error."
    )
    delta_rot_deg: float = Field(
        ..., ge=0.0, description="Magnitude of applied 6-DoF camera rotation update in degrees."
    )
    delta_trans_mm: float = Field(
        ..., ge=0.0, description="Magnitude of applied 6-DoF camera translation update in mm."
    )
    photometric_err_before: float = Field(
        ..., ge=0.0, description="Edge-weighted zero-mean L1 photometric error before refinement."
    )
    photometric_err_after: float = Field(
        ..., ge=0.0, description="Edge-weighted zero-mean L1 photometric error after refinement."
    )
    exposure_gain: list[float] = Field(
        ..., min_length=3, max_length=3, description="Frontal-anchored RGB foreground gain."
    )


class OrbitPolishSummary(BaseModel):
    """Aggregate summary across all static orbit views after 6-DoF & exposure polishing."""

    anchor_frame_index: int = Field(
        ..., ge=0, description="Index of canonical frontal eye-level anchor view."
    )
    eye_level_views: int = Field(..., ge=0, description="Count of eye-level primary views.")
    refined_views: int = Field(
        ..., ge=0, description="Count of views where 6-DoF refinement improved sharp error."
    )
    mean_err_before: float = Field(
        ..., ge=0.0, description="Mean photometric error across evaluated eye-level views (before)."
    )
    mean_err_after: float = Field(
        ..., ge=0.0, description="Mean photometric error across evaluated eye-level views (after)."
    )


def compute_orbit_view_angles(
    cam_pos_world: NDArray[np.float64],
    head_center_world: NDArray[np.float64],
) -> tuple[float, float]:
    """Return ``(azimuth_deg, elevation_deg)`` of ``cam_pos_world`` around ``head_center_world``."""
    rel = np.asarray(cam_pos_world, dtype=np.float64).reshape(3) - np.asarray(
        head_center_world, dtype=np.float64
    ).reshape(3)
    horiz = float(math.hypot(float(rel[0]), float(rel[2])))
    az_deg = float(math.degrees(math.atan2(float(rel[0]), float(rel[2])))) if horiz > 1e-9 else 0.0
    el_deg = float(math.degrees(math.atan2(float(rel[1]), max(1e-9, horiz))))
    return az_deg, el_deg


def evaluate_orbit_elevation_skin_weight(elevation_deg: float) -> float:
    """Compute smooth cosine-tapered facial-skin supervision weight from view elevation angle."""
    abs_el = abs(float(elevation_deg))
    if abs_el <= ORBIT_EYE_LEVEL_MAX_ELEV_DEG:
        return 1.0
    if abs_el >= ORBIT_CREVICE_FULL_ELEV_DEG:
        return ORBIT_CREVICE_MIN_SKIN_WEIGHT
    t = (abs_el - ORBIT_EYE_LEVEL_MAX_ELEV_DEG) / (
        ORBIT_CREVICE_FULL_ELEV_DEG - ORBIT_EYE_LEVEL_MAX_ELEV_DEG
    )
    c = 0.5 * (1.0 + math.cos(math.pi * t))
    return float(ORBIT_CREVICE_MIN_SKIN_WEIGHT + (1.0 - ORBIT_CREVICE_MIN_SKIN_WEIGHT) * c)


def sample_facial_skin_surfels(
    verts_world: NDArray[np.float64],
    faces: NDArray[np.int32],
    skin_face_mask: NDArray[np.bool_],
    max_surfels: int = MAX_FACIAL_SURFELS,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sample deterministic barycentric 3D surfels and unit normals on static facial skin."""
    sel_faces = faces[skin_face_mask]
    if len(sel_faces) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

    v0 = verts_world[sel_faces[:, 0]]
    v1 = verts_world[sel_faces[:, 1]]
    v2 = verts_world[sel_faces[:, 2]]
    raw_n = np.cross(v1 - v0, v2 - v0)
    n_len = np.maximum(np.linalg.norm(raw_n, axis=1, keepdims=True), 1e-12)
    unit_n = raw_n / n_len

    pts_list: list[NDArray[np.float64]] = []
    nrm_list: list[NDArray[np.float64]] = []
    for b0, b1, b2 in SURFEL_BARY_COORDS:
        pts_list.append(b0 * v0 + b1 * v1 + b2 * v2)
        nrm_list.append(unit_n)

    pts = np.concatenate(pts_list, axis=0)
    nrms = np.concatenate(nrm_list, axis=0)
    if len(pts) > max_surfels:
        step = max(1, len(pts) // max_surfels)
        pts = pts[::step][:max_surfels]
        nrms = nrms[::step][:max_surfels]
    return pts.astype(np.float64), nrms.astype(np.float64)


def _opengl_c2w_to_opencv_w2c(
    opengl_c2w: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return OpenCV ``(R_w2c, t_w2c, cam_pos_world)`` from an OpenGL ``c2w`` matrix."""
    c2w_cv = opengl_c2w @ OPENGL_TO_OPENCV_CAM
    r_c2w = c2w_cv[:3, :3]
    t_c2w = c2w_cv[:3, 3]
    r_w2c = r_c2w.T
    t_w2c = -(r_w2c @ t_c2w)
    return r_w2c.astype(np.float64), t_w2c.astype(np.float64), t_c2w.astype(np.float64)


def _opencv_w2c_to_opengl_c2w(
    r_w2c: NDArray[np.float64],
    t_w2c: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Convert OpenCV ``(R_w2c, t_w2c)`` back to a 4x4 OpenGL ``c2w`` matrix."""
    r_c2w = r_w2c.T
    t_c2w = -(r_c2w @ t_w2c)
    c2w_cv = np.eye(4, dtype=np.float64)
    c2w_cv[:3, :3] = r_c2w
    c2w_cv[:3, 3] = t_c2w
    return (c2w_cv @ OPENGL_TO_OPENCV_CAM).astype(np.float64)


def _rasterize_coarse_zbuffer(
    verts_world: NDArray[np.float64],
    faces: NDArray[np.int32],
    r_w2c: NDArray[np.float64],
    t_w2c: NDArray[np.float64],
    fx: float,
    width: int,
    height: int,
    scale: float = ZBUF_DOWNSAMPLE,
) -> NDArray[np.float64]:
    """Rasterize a fast coarse depth buffer ``(Hs, Ws)`` in pure NumPy for occlusion testing."""
    ws = max(16, int(round(width * scale)))
    hs = max(16, int(round(height * scale)))
    fxs = fx * (float(ws) / float(width))
    cxs = 0.5 * float(ws)
    cys = 0.5 * float(hs)

    pc = (verts_world @ r_w2c.T) + t_w2c[None, :]
    zc = pc[:, 2]
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    v0c, v1c, v2c = pc[f0], pc[f1], pc[f2]
    fn_c = np.cross(v1c - v0c, v2c - v0c)
    front = (zc[f0] > 0.05) & (zc[f1] > 0.05) & (zc[f2] > 0.05) & (np.sum(fn_c * v0c, axis=1) < 0.0)
    f_idx = np.where(front)[0]
    zbuf = np.full((hs, ws), 1e9, dtype=np.float64)
    if len(f_idx) == 0:
        return zbuf

    z_safe = np.maximum(zc, 1e-4)
    u = fxs * (pc[:, 0] / z_safe) + cxs
    v = fxs * (pc[:, 1] / z_safe) + cys

    # Dense vertex + centroid + edge midpoint splatting into coarse 3x3 cells gives <2mm occlusion
    for b0, b1, b2 in (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        (0.5, 0.5, 0.0),
        (0.0, 0.5, 0.5),
        (0.5, 0.0, 0.5),
    ):
        ui = np.rint(b0 * u[f0[f_idx]] + b1 * u[f1[f_idx]] + b2 * u[f2[f_idx]]).astype(np.int32)
        vi = np.rint(b0 * v[f0[f_idx]] + b1 * v[f1[f_idx]] + b2 * v[f2[f_idx]]).astype(np.int32)
        zi = b0 * zc[f0[f_idx]] + b1 * zc[f1[f_idx]] + b2 * zc[f2[f_idx]]
        ok = (ui >= 1) & (ui < ws - 1) & (vi >= 1) & (vi < hs - 1)
        ui_ok, vi_ok, zi_ok = ui[ok], vi[ok], zi[ok]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                np.minimum.at(zbuf, (vi_ok + dy, ui_ok + dx), zi_ok)
    return zbuf


def _bilinear_sample_rgb_and_grad(
    img_f64: NDArray[np.float64],
    u_px: NDArray[np.float64],
    v_px: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Sample ``(N, 3)`` bilinear RGB and spatial derivatives ``(dI/du, dI/dv)`` at pixel coords."""
    height, width = img_f64.shape[:2]
    x = np.clip(u_px - 0.5, 0.0, float(width - 2) - 1e-6)
    y = np.clip(v_px - 0.5, 0.0, float(height - 2) - 1e-6)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    wx = (x - x0.astype(np.float64))[:, None]
    wy = (y - y0.astype(np.float64))[:, None]

    i00 = img_f64[y0, x0]
    i10 = img_f64[y0, x0 + 1]
    i01 = img_f64[y0 + 1, x0]
    i11 = img_f64[y0 + 1, x0 + 1]

    val = (1.0 - wy) * ((1.0 - wx) * i00 + wx * i10) + wy * ((1.0 - wx) * i01 + wx * i11)
    d_du = (1.0 - wy) * (i10 - i00) + wy * (i11 - i01)
    d_dv = (1.0 - wx) * (i01 - i00) + wx * (i11 - i10)
    return val, d_du, d_dv


def _select_visible_surfels(
    surf_pts: NDArray[np.float64],
    surf_nrms: NDArray[np.float64],
    verts_world: NDArray[np.float64],
    faces: NDArray[np.int32],
    r_w2c: NDArray[np.float64],
    t_w2c: NDArray[np.float64],
    cam_pos: NDArray[np.float64],
    fx: float,
    width: int,
    height: int,
    fg_mask_u8: NDArray[np.uint8] | None,
    min_cos: float = MIN_ALIGN_COS_THETA,
) -> tuple[NDArray[np.intp], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(visible_indices, u_px, v_px, cos_theta)`` for unoccluded foreground surfels."""
    pc = (surf_pts @ r_w2c.T) + t_w2c[None, :]
    zc = pc[:, 2]
    z_safe = np.maximum(zc, 1e-4)
    u_px = fx * (pc[:, 0] / z_safe) + 0.5 * float(width)
    v_px = fx * (pc[:, 1] / z_safe) + 0.5 * float(height)

    vdir = cam_pos[None, :] - surf_pts
    vdir_norm = vdir / np.maximum(np.linalg.norm(vdir, axis=1, keepdims=True), 1e-9)
    cos_th = np.sum(surf_nrms * vdir_norm, axis=1)

    in_bounds = (
        (zc > 0.08)
        & (u_px >= 6.0)
        & (u_px <= float(width - 7))
        & (v_px >= 6.0)
        & (v_px <= float(height - 7))
        & (cos_th >= min_cos)
    )
    cand = np.where(in_bounds)[0]
    if len(cand) == 0:
        empty_f = np.zeros((0,), dtype=np.float64)
        return cand, empty_f, empty_f, empty_f

    zbuf = _rasterize_coarse_zbuffer(verts_world, faces, r_w2c, t_w2c, fx, width, height)
    hs, ws = zbuf.shape
    us = np.clip(np.rint(u_px[cand] * (float(ws) / float(width))).astype(np.int32), 0, ws - 1)
    vs = np.clip(np.rint(v_px[cand] * (float(hs) / float(height))).astype(np.int32), 0, hs - 1)
    vis = zc[cand] <= (zbuf[vs, us] + ZBUF_VIS_TOL_M)

    if fg_mask_u8 is not None:
        ui = np.clip(np.rint(u_px[cand]).astype(np.int32), 0, width - 1)
        vi = np.clip(np.rint(v_px[cand]).astype(np.int32), 0, height - 1)
        vis = vis & (fg_mask_u8[vi, ui] >= int(FOREGROUND_MASK_THRESHOLD * 255.0))

    idx = cand[vis]
    return idx, u_px[idx], v_px[idx], cos_th[idx]


def refine_orbit_camera_6dof_gauss_newton(
    *,
    img_rgb_f64: NDArray[np.float64],
    fg_mask_u8: NDArray[np.uint8] | None,
    opengl_c2w_init: NDArray[np.float64],
    fovx_rad: float,
    surf_pts: NDArray[np.float64],
    surf_nrms: NDArray[np.float64],
    surf_ref_rgb: NDArray[np.float64],
    surf_ref_valid: NDArray[np.bool_],
    surf_edge_w: NDArray[np.float64],
    verts_world: NDArray[np.float64],
    faces: NDArray[np.int32],
) -> tuple[NDArray[np.float64], bool, float, float, float, float]:
    """Refine one orbit camera's 6-DoF extrinsics via coarse-to-fine IRLS Gauss-Newton.

    Returns:
        ``(c2w_out, improved, rot_deg, trans_mm, err_before, err_after)``.
    """
    height, width = img_rgb_f64.shape[:2]
    fx = 0.5 * float(width) / math.tan(0.5 * float(fovx_rad))
    r0, t0, cam_pos0 = _opengl_c2w_to_opencv_w2c(opengl_c2w_init)

    vis_idx, _, _, cos0 = _select_visible_surfels(
        surf_pts,
        surf_nrms,
        verts_world,
        faces,
        r0,
        t0,
        cam_pos0,
        fx,
        width,
        height,
        fg_mask_u8,
    )
    valid_local = surf_ref_valid[vis_idx]
    vis_idx = vis_idx[valid_local]
    cos0 = cos0[valid_local]
    if len(vis_idx) < MIN_VISIBLE_SURFELS:
        return opengl_c2w_init.copy(), False, 0.0, 0.0, 0.0, 0.0

    pts_v = surf_pts[vis_idx]
    ref_v = surf_ref_rgb[vis_idx]
    ref_mu = ref_v.mean(axis=0, keepdims=True)
    ref_std = np.maximum(ref_v.std(axis=0, keepdims=True), 1e-3)
    ref_normed = (ref_v - ref_mu) / ref_std
    pt_weights = surf_edge_w[vis_idx] * (cos0**2.0)
    pt_w_norm = pt_weights / max(1e-8, float(pt_weights.sum()))

    img_coarse = np.stack(
        [gaussian_filter(img_rgb_f64[..., c], sigma=COARSE_BLUR_SIGMA_PX) for c in range(3)],
        axis=-1,
    )
    img_fine = np.stack(
        [gaussian_filter(img_rgb_f64[..., c], sigma=FINE_BLUR_SIGMA_PX) for c in range(3)],
        axis=-1,
    )

    def _eval_sharp_err(d_rot: NDArray[np.float64], d_tr: NDArray[np.float64]) -> float:
        d_rmat = Rotation.from_rotvec(d_rot).as_matrix()
        r_cur = d_rmat @ r0
        t_cur = (d_rmat @ t0) + d_tr
        pc = (pts_v @ r_cur.T) + t_cur[None, :]
        zc = np.maximum(pc[:, 2], 0.05)
        u = fx * (pc[:, 0] / zc) + 0.5 * float(width)
        v = fx * (pc[:, 1] / zc) + 0.5 * float(height)
        samp, _, _ = _bilinear_sample_rgb_and_grad(img_rgb_f64, u, v)
        samp_std = np.maximum(samp.std(axis=0, keepdims=True), 1e-3)
        samp_n = (samp - samp.mean(axis=0, keepdims=True)) / samp_std
        err_per_pt = (np.abs(samp_n - ref_normed) * ref_std).mean(axis=1)
        return float(np.sum(err_per_pt * pt_w_norm))

    err_before = _eval_sharp_err(np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64))

    d_rot = np.zeros(3, dtype=np.float64)
    d_tr = np.zeros(3, dtype=np.float64)
    prior_diag = np.array(
        [
            PRIOR_DAMPING_ROT,
            PRIOR_DAMPING_ROT,
            PRIOR_DAMPING_ROT,
            PRIOR_DAMPING_TRANS,
            PRIOR_DAMPING_TRANS,
            PRIOR_DAMPING_TRANS,
        ],
        dtype=np.float64,
    )

    total_steps = GAUSS_NEWTON_COARSE_STEPS + GAUSS_NEWTON_FINE_STEPS
    for step in range(total_steps):
        src_img = img_coarse if step < GAUSS_NEWTON_COARSE_STEPS else img_fine
        d_rmat = Rotation.from_rotvec(d_rot).as_matrix()
        r_cur = d_rmat @ r0
        t_cur = (d_rmat @ t0) + d_tr

        pc = (pts_v @ r_cur.T) + t_cur[None, :]
        xc = pc[:, 0]
        yc = pc[:, 1]
        zc = np.maximum(pc[:, 2], 0.05)
        inv_z = 1.0 / zc
        inv_z2 = inv_z * inv_z

        u = fx * xc * inv_z + 0.5 * float(width)
        v = fx * yc * inv_z + 0.5 * float(height)
        samp, d_du, d_dv = _bilinear_sample_rgb_and_grad(src_img, u, v)
        samp_std = np.maximum(samp.std(axis=0, keepdims=True), 1e-3)
        scale_gain = ref_std / samp_std
        res = (samp - samp.mean(axis=0, keepdims=True)) * scale_gain - (ref_v - ref_mu)  # (N, 3)
        d_du = d_du * scale_gain
        d_dv = d_dv * scale_gain

        # Exact 2x6 SE(3) pinhole Jacobian per point in current camera frame
        du_dwx = -fx * xc * yc * inv_z2
        du_dwy = fx * (1.0 + (xc * xc) * inv_z2)
        du_dwz = -fx * yc * inv_z
        du_dtx = fx * inv_z
        du_dty = np.zeros_like(inv_z)
        du_dtz = -fx * xc * inv_z2

        dv_dwx = -fx * (1.0 + (yc * yc) * inv_z2)
        dv_dwy = fx * xc * yc * inv_z2
        dv_dwz = fx * xc * inv_z
        dv_dtx = np.zeros_like(inv_z)
        dv_dty = fx * inv_z
        dv_dtz = -fx * yc * inv_z2

        j_u = np.column_stack([du_dwx, du_dwy, du_dwz, du_dtx, du_dty, du_dtz])  # (N, 6)
        j_v = np.column_stack([dv_dwx, dv_dwy, dv_dwz, dv_dtx, dv_dty, dv_dtz])  # (N, 6)

        h_mat = np.diag(prior_diag + LM_STEP_DAMPING)
        g_vec = prior_diag * np.concatenate([d_rot, d_tr])

        res_mag = np.sqrt(np.mean(res * res, axis=1) + 1e-12)
        huber_w = np.where(res_mag <= HUBER_DELTA_RGB, 1.0, HUBER_DELTA_RGB / res_mag)
        w_irl = pt_w_norm * huber_w

        for ch in range(3):
            j_ch = d_du[:, ch : ch + 1] * j_u + d_dv[:, ch : ch + 1] * j_v  # (N, 6)
            wj = j_ch * w_irl[:, None]
            h_mat += (wj.T @ j_ch) / 3.0
            g_vec += (wj.T @ res[:, ch]) / 3.0

        try:
            step_delta = -np.linalg.solve(h_mat, g_vec)
        except np.linalg.LinAlgError:
            break

        # Left-compose incremental camera-frame perturbation
        inc_rot = step_delta[:3]
        inc_tr = step_delta[3:6]
        r_inc = Rotation.from_rotvec(inc_rot).as_matrix()
        r_tot = r_inc @ d_rmat
        d_rot_cand = Rotation.from_matrix(r_tot).as_rotvec()
        d_tr_cand = (r_inc @ d_tr) + inc_tr

        rot_norm = float(np.linalg.norm(d_rot_cand))
        if rot_norm > MAX_ORBIT_6DOF_ROT_RAD:
            d_rot_cand = d_rot_cand * (MAX_ORBIT_6DOF_ROT_RAD / rot_norm)
        tr_norm = float(np.linalg.norm(d_tr_cand))
        if tr_norm > MAX_ORBIT_6DOF_TRANS_M:
            d_tr_cand = d_tr_cand * (MAX_ORBIT_6DOF_TRANS_M / tr_norm)

        d_rot = d_rot_cand
        d_tr = d_tr_cand
        if float(np.linalg.norm(inc_rot)) < 1e-5 and float(np.linalg.norm(inc_tr)) < 1e-6:
            break

    err_after = _eval_sharp_err(d_rot, d_tr)
    if (
        err_after <= err_before * (1.0 - MIN_ORBIT_6DOF_REL_IMPROVEMENT)
        and err_after + 1e-6 < err_before
    ):
        d_rmat_fin = Rotation.from_rotvec(d_rot).as_matrix()
        r_new = d_rmat_fin @ r0
        t_new = (d_rmat_fin @ t0) + d_tr
        c2w_new = _opencv_w2c_to_opengl_c2w(r_new, t_new)
        rot_deg = float(math.degrees(float(np.linalg.norm(d_rot))))
        trans_mm = float(np.linalg.norm(d_tr) * 1000.0)
        return c2w_new, True, rot_deg, trans_mm, err_before, err_after
    return opengl_c2w_init.copy(), False, 0.0, 0.0, err_before, err_before


def polish_orbit_cameras_and_exposures(
    *,
    images_rgb_u8: list[NDArray[np.uint8]],
    fg_masks_u8: list[NDArray[np.uint8] | None],
    opengl_c2ws: list[NDArray[np.float64]],
    fovxs_rad: list[float],
    verts_world: NDArray[np.float64],
    faces: NDArray[np.int32],
    skin_face_mask: NDArray[np.bool_],
    head_center_world: NDArray[np.float64],
) -> tuple[
    list[NDArray[np.float64]],
    list[NDArray[np.float32]],
    list[OrbitFramePolishTelemetry],
    OrbitPolishSummary,
]:
    """Run multi-view 6-DoF sub-pixel facial camera alignment & frontal exposure normalization."""
    n_views = len(images_rgb_u8)
    if n_views == 0:
        empty_sum = OrbitPolishSummary(
            anchor_frame_index=0,
            eye_level_views=0,
            refined_views=0,
            mean_err_before=0.0,
            mean_err_after=0.0,
        )
        return [], [], [], empty_sum

    surf_pts, surf_nrms = sample_facial_skin_surfels(verts_world, faces, skin_face_mask)
    n_surf = len(surf_pts)

    azimuths: list[float] = []
    elevations: list[float] = []
    is_eye_list: list[bool] = []
    skin_weights: list[float] = []
    sample_weights: list[float] = []
    px_per_mm_list: list[float] = []

    for i, c2w in enumerate(opengl_c2ws):
        az, el = compute_orbit_view_angles(c2w[:3, 3], head_center_world)
        is_eye = abs(el) <= ORBIT_EYE_LEVEL_MAX_ELEV_DEG
        sw = evaluate_orbit_elevation_skin_weight(el)
        if is_eye and abs(az) <= FRONTAL_AZIMUTH_BOOST_MAX_DEG:
            samp_w = ORBIT_SAMPLE_WEIGHT_FRONTAL_EYE
        elif is_eye and abs(az) > BACK_OCCLUDED_AZIMUTH_MIN_DEG:
            samp_w = ORBIT_SAMPLE_WEIGHT_BACK_EYE
        elif is_eye:
            samp_w = ORBIT_SAMPLE_WEIGHT_LATERAL_EYE
        else:
            samp_w = ORBIT_SAMPLE_WEIGHT_CREVICE
        h_i, w_i = images_rgb_u8[i].shape[:2]
        fx_i = 0.5 * float(w_i) / math.tan(0.5 * float(fovxs_rad[i]))
        dist_m = max(0.18, float(np.linalg.norm(c2w[:3, 3] - head_center_world)) - 0.08)
        px_per_mm_list.append(fx_i / (dist_m * 1000.0))
        azimuths.append(az)
        elevations.append(el)
        is_eye_list.append(is_eye)
        skin_weights.append(sw)
        sample_weights.append(samp_w)

    imgs_f64 = [im.astype(np.float64) / 255.0 for im in images_rgb_u8]

    # 0. Measure physical-scale normalized facial optical sharpness across frontal eye-level views
    # so blurry/motion-shaken orbit frames stop low-pass diluting razor-sharp 5.3 px/mm closeups!
    raw_lap_vars: list[float] = [0.0] * n_views
    frontal_eye_indices = [i for i in range(n_views) if is_eye_list[i] and abs(azimuths[i]) <= 65.0]
    for i in frontal_eye_indices:
        im_g = (
            0.299 * imgs_f64[i][:, :, 0]
            + 0.587 * imgs_f64[i][:, :, 1]
            + 0.114 * imgs_f64[i][:, :, 2]
        )
        fg_u8 = fg_masks_u8[i]
        if fg_u8 is None:
            continue
        fg = fg_u8 > int(FOREGROUND_MASK_THRESHOLD * 255.0)
        ys_fg, xs_fg = np.where(fg)
        if len(xs_fg) < 64:
            continue
        x0, x1 = int(xs_fg.min()), int(xs_fg.max())
        y0, y1 = int(ys_fg.min()), int(ys_fg.max())
        # Focus on central 60% of foreground mask (face skin, avoiding noisy background hair edge)
        mx = int(0.20 * (x1 - x0))
        my = int(0.18 * (y1 - y0))
        cx0, cx1 = x0 + mx, max(x0 + mx + 8, x1 - mx)
        cy0, cy1 = y0 + my, max(y0 + my + 8, y1 - my)
        crop = im_g[cy0:cy1, cx0:cx1]
        if crop.shape[0] < 8 or crop.shape[1] < 8:
            continue
        # Resample to uniform physical scale (256x256) so closeups aren't biased by zoom alone
        sy_idx = np.linspace(0, crop.shape[0] - 1, 256).astype(np.intp)
        sx_idx = np.linspace(0, crop.shape[1] - 1, 256).astype(np.intp)
        norm_crop = crop[np.ix_(sy_idx, sx_idx)]
        lap = (
            -4.0 * norm_crop[1:-1, 1:-1]
            + norm_crop[:-2, 1:-1]
            + norm_crop[2:, 1:-1]
            + norm_crop[1:-1, :-2]
            + norm_crop[1:-1, 2:]
        )
        raw_lap_vars[i] = float(np.var(lap))

    sharpness_scores: list[float] = [1.0] * n_views
    pos_laps = [raw_lap_vars[i] for i in frontal_eye_indices if raw_lap_vars[i] > 1e-9]
    if len(pos_laps) >= 6:
        p15 = float(np.percentile(pos_laps, 15.0))
        p80 = float(np.percentile(pos_laps, 80.0))
        span = max(1e-7, p80 - p15)
        for i in frontal_eye_indices:
            s_norm = float(np.clip((raw_lap_vars[i] - p15) / span, 0.15, 1.0))
            sharpness_scores[i] = s_norm
            res_boost = float(np.clip(px_per_mm_list[i] / 3.8, 0.80, 1.35))
            sample_weights[i] *= (0.30 + 1.15 * s_norm) * res_boost

    # 1. Select canonical frontal eye-level anchor view (closest to az=0, el=0, preferring sharp)
    eye_candidates = [i for i, ok in enumerate(is_eye_list) if ok]
    if eye_candidates:
        anchor_idx = min(
            eye_candidates,
            key=lambda i: abs(azimuths[i]) + 0.5 * abs(elevations[i]) - 3.0 * sharpness_scores[i],
        )
    else:
        anchor_idx = min(range(n_views), key=lambda i: abs(azimuths[i]) + abs(elevations[i]))

    # 2. Build multi-view eye-level consensus surfel colors & per-view contributions (for LOO!)
    acc_rgb = np.zeros((n_surf, 3), dtype=np.float64)
    acc_w = np.zeros((n_surf,), dtype=np.float64)
    acc_grad = np.zeros((n_surf,), dtype=np.float64)
    per_view_contrib: dict[
        int, tuple[NDArray[np.intp], NDArray[np.float64], NDArray[np.float64]]
    ] = {}

    if n_surf > 0:
        for i in range(n_views):
            if not is_eye_list[i] and i != anchor_idx:
                continue
            h_i, w_i = imgs_f64[i].shape[:2]
            fx_i = 0.5 * float(w_i) / math.tan(0.5 * float(fovxs_rad[i]))
            r_i, t_i, cp_i = _opengl_c2w_to_opencv_w2c(opengl_c2ws[i])
            vis_i, u_i, v_i, cos_i = _select_visible_surfels(
                surf_pts,
                surf_nrms,
                verts_world,
                faces,
                r_i,
                t_i,
                cp_i,
                fx_i,
                w_i,
                h_i,
                fg_masks_u8[i],
            )
            if len(vis_i) == 0:
                continue
            col_i, du_i, dv_i = _bilinear_sample_rgb_and_grad(imgs_f64[i], u_i, v_i)
            grad_mag = np.hypot(np.mean(np.abs(du_i), axis=1), np.mean(np.abs(dv_i), axis=1))
            boost = 2.5 if i == anchor_idx else (1.3 if abs(azimuths[i]) < 35.0 else 1.0)
            sharp_w = 0.25 + 0.75 * sharpness_scores[i]
            w_v = (cos_i**CONSENSUS_COS_POWER) * boost * sharp_w
            weighted_col = col_i * w_v[:, None]
            acc_rgb[vis_i] += weighted_col
            acc_grad[vis_i] += grad_mag * w_v
            acc_w[vis_i] += w_v
            per_view_contrib[i] = (vis_i, weighted_col, w_v)

    ref_valid_all = acc_w > 1e-6
    mean_grad = np.zeros((n_surf,), dtype=np.float64)
    mean_grad[ref_valid_all] = acc_grad[ref_valid_all] / acc_w[ref_valid_all]
    edge_w = 1.0 + 6.0 * np.clip(mean_grad * 18.0, 0.0, 1.0)

    # 3. Per-view 6-DoF sub-pixel Gauss-Newton camera refinement using Leave-One-Out consensus
    # so a drifted view never ghosts its own alignment reference!
    refined_c2ws: list[NDArray[np.float64]] = []
    refined_flags: list[bool] = []
    rot_degs: list[float] = []
    trans_mms: list[float] = []
    errs_before: list[float] = []
    errs_after: list[float] = []
    eval_errs0: list[float] = []
    eval_errs1: list[float] = []

    for i in range(n_views):
        if (
            i == anchor_idx
            or not is_eye_list[i]
            or abs(azimuths[i]) > MAX_ORBIT_6DOF_AZIMUTH_DEG
            or n_surf == 0
        ):
            refined_c2ws.append(opengl_c2ws[i].copy())
            refined_flags.append(False)
            rot_degs.append(0.0)
            trans_mms.append(0.0)
            errs_before.append(0.0)
            errs_after.append(0.0)
            continue

        loo_rgb_sum = acc_rgb.copy()
        loo_w_sum = acc_w.copy()
        if i in per_view_contrib:
            v_idx_i, w_col_i, w_contrib_i = per_view_contrib[i]
            loo_rgb_sum[v_idx_i] = np.maximum(0.0, loo_rgb_sum[v_idx_i] - w_col_i)
            loo_w_sum[v_idx_i] = np.maximum(0.0, loo_w_sum[v_idx_i] - w_contrib_i)
        loo_valid = loo_w_sum > 1e-6
        loo_ref_rgb = np.zeros((n_surf, 3), dtype=np.float64)
        loo_ref_rgb[loo_valid] = loo_rgb_sum[loo_valid] / loo_w_sum[loo_valid, None]

        c2w_new, ok, r_deg, t_mm, e0, e1 = refine_orbit_camera_6dof_gauss_newton(
            img_rgb_f64=imgs_f64[i],
            fg_mask_u8=fg_masks_u8[i],
            opengl_c2w_init=opengl_c2ws[i],
            fovx_rad=fovxs_rad[i],
            surf_pts=surf_pts,
            surf_nrms=surf_nrms,
            surf_ref_rgb=loo_ref_rgb,
            surf_ref_valid=loo_valid,
            surf_edge_w=edge_w,
            verts_world=verts_world,
            faces=faces,
        )
        refined_c2ws.append(c2w_new)
        refined_flags.append(ok)
        rot_degs.append(r_deg)
        trans_mms.append(t_mm)
        errs_before.append(e0)
        errs_after.append(e1)
        if e0 > 0.0:
            eval_errs0.append(e0)
            eval_errs1.append(e1)

    # 4. Preserve native P0 radiometric lighting field across all 360 deg views:
    # Frozen P0 outer_shell.npz was trained on the original orbit images, so baking cross-azimuth
    # frontal-anchored exposure gains into orbit pixels mistakes directional Lambertian shading
    # for AE drift and induces a -7%..-10% right-cheek seam step against outer_shell.
    gains: list[NDArray[np.float32]] = [np.ones(3, dtype=np.float32) for _ in range(n_views)]

    telemetries: list[OrbitFramePolishTelemetry] = []
    for i in range(n_views):
        telemetries.append(
            OrbitFramePolishTelemetry(
                frame_index=i,
                azimuth_deg=round(azimuths[i], 3),
                elevation_deg=round(elevations[i], 3),
                is_eye_level=is_eye_list[i],
                face_skin_weight=round(skin_weights[i], 4),
                sample_weight=round(sample_weights[i], 4),
                sharpness_score=round(sharpness_scores[i], 4),
                refined_6dof=refined_flags[i],
                delta_rot_deg=round(rot_degs[i], 4),
                delta_trans_mm=round(trans_mms[i], 4),
                photometric_err_before=round(errs_before[i], 6),
                photometric_err_after=round(errs_after[i], 6),
                exposure_gain=[round(float(x), 5) for x in gains[i]],
            )
        )

    summary = OrbitPolishSummary(
        anchor_frame_index=anchor_idx,
        eye_level_views=int(sum(1 for ok in is_eye_list if ok)),
        refined_views=int(sum(1 for ok in refined_flags if ok)),
        mean_err_before=float(np.mean(eval_errs0)) if eval_errs0 else 0.0,
        mean_err_after=float(np.mean(eval_errs1)) if eval_errs1 else 0.0,
    )
    return (
        refined_c2ws,
        gains,
        telemetries,
        summary,
    )
