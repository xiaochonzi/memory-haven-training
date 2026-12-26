"""Export trained GaussianAvatars checkpoint to WebGL2 FLAME binary assets (GVA2 / FLM1 / DRV1).

When ``outer_shell.npz`` is present under ``paths.merged_dir``, exports a SINGLE unified 360-degree
photorealistic ``gv_avatar.bin`` (``GVA2``) and extended ``flame_model.bin`` (``FLM1``) fusing the
co-rasterized inner dynamic FLAME Gaussians with the P0 360-degree hair/bun/ears/sweater outer
shell, plus neck-pivot-stabilized ``drive_*.bin`` (``DRV1``) tracks with zero torso bobbing.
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
from scipy.spatial.transform import Rotation

from p1_training.assets import require_flame_assets
from p1_training.enums import (
    OUTER_SHELL_ARCHIVE_NAME,
    FlameTopologyConst,
    TrainingConst,
    WebBinaryMagic,
)
from p1_training.outer_shell import (
    PROCEDURAL_TEETH_START_VID,
    SH0_C0,
    OuterShellBundle,
    compute_triangle_frames,
    load_outer_shell_npz,
    smooth_step_cos,
)
from p1_training.schemas import MergeManifest, P1PipelinePaths, WebExportSummary

LEGACY_WEB_TAKE_FILENAMES: dict[str, str] = {
    "take_0002": "drive_take2.bin",
    "take_0005": "drive_take5.bin",
}

MIN_EXPORT_INNER_OPACITY: float = 0.008
MAX_EXPORT_WORLD_SCALE_M: float = 0.0024
MAX_EXPORT_EYE_WORLD_SCALE_M: float = 0.0018
MAX_EXPORT_EYE_OUTWARD_NORMAL_M: float = 0.0009
MAX_EXPORT_SKIN_OUTWARD_NORMAL_M: float = 0.0012
MAX_EXPORT_INWARD_NORMAL_M: float = -0.0110
MAX_EXPORT_TANGENTIAL_M: float = 0.0075
NECK_NOD_DAMPING: float = 0.55
MAX_NECK_NOD_RAD: float = 0.115
MAX_EYES_POSE_RAD: float = 0.10

PALPEBRAL_SLIT_Y_OFFSET_M: float = -0.0012
PALPEBRAL_SLIT_Z_OFFSET_M: float = 0.0115
PALPEBRAL_SLIT_HALF_WIDTH_M: float = 0.0092
PALPEBRAL_SLIT_HALF_HEIGHT_M: float = 0.0031
PALPEBRAL_SLIT_HALF_DEPTH_M: float = 0.0085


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


def stabilize_dynamic_drive_track(
    raw_frames_118: NDArray[np.float32],
    canonical_translation: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Anchor a dynamic speech track to the canonical neck pivot with zero torso bobbing.

    Folds relative conversational head orientation ``R_mean^T @ (R_rot(t) @ R_neck(t))`` cleanly
    into ``neck_pose`` while locking ``rotation = [0, 0, 0]`` and ``translation = t_orbit0``, and
    applies light temporal de-jittering preserving crisp bilabial and jaw peaks.
    """
    n_frames = int(raw_frames_118.shape[0])
    if n_frames == 0:
        return raw_frames_118.copy()

    out = raw_frames_118.astype(np.float64).copy()
    n_expr = int(FlameTopologyConst.NUM_EXPR_PARAMS)
    rot_slice = out[:, n_expr : n_expr + 3]
    neck_slice = out[:, n_expr + 3 : n_expr + 6]
    eyes_slice = out[:, n_expr + 9 : n_expr + 15]

    r_rot = Rotation.from_rotvec(rot_slice).as_matrix()
    r_neck = Rotation.from_rotvec(neck_slice).as_matrix()
    r_head = np.einsum("nij,njk->nik", r_rot, r_neck)

    # Geodesic chordal mean orientation on SO(3) via SVD projection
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

    if n_frames >= 5:
        out[:, :n_expr] = gaussian_filter1d(out[:, :n_expr], sigma=0.45, axis=0, mode="nearest")
        eyes_smooth = gaussian_filter1d(eyes_slice, sigma=1.0, axis=0, mode="nearest")
    else:
        eyes_smooth = eyes_slice
    eyes_stab = MAX_EYES_POSE_RAD * np.tanh(eyes_smooth / MAX_EYES_POSE_RAD)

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


def evaluate_wet_palpebral_aperture_weight(
    positions_world: NDArray[np.float64],
    left_eye_world: NDArray[np.float64],
    right_eye_world: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate smooth C1 3D wet palpebral eye-opening weights strictly inside lash lines."""
    weights_lr: list[NDArray[np.float64]] = []
    for ec in (left_eye_world, right_eye_world):
        cx = float(ec[0])
        cy = float(ec[1]) + PALPEBRAL_SLIT_Y_OFFSET_M
        cz = float(ec[2]) + PALPEBRAL_SLIT_Z_OFFSET_M
        dx = np.abs(positions_world[:, 0] - cx) / PALPEBRAL_SLIT_HALF_WIDTH_M
        dy = np.abs(positions_world[:, 1] - cy) / PALPEBRAL_SLIT_HALF_HEIGHT_M
        dz = np.abs(positions_world[:, 2] - cz) / PALPEBRAL_SLIT_HALF_DEPTH_M
        r_almond = np.power(np.power(dx, 2.3) + np.power(dy, 2.3), 1.0 / 2.3)
        w_xy = 1.0 - smooth_step_cos((r_almond - 0.76) / 0.28)
        w_z = 1.0 - smooth_step_cos((dz - 0.85) / 0.30)
        weights_lr.append(np.clip(w_xy * w_z, 0.0, 1.0))
    w_le, w_re = weights_lr[0], weights_lr[1]
    return np.maximum(w_le, w_re), w_le, w_re


def fuse_trained_apertures_with_p0_skin(
    *,
    trained_local_xyz: NDArray[np.float32],
    trained_local_rot_wxyz: NDArray[np.float32],
    trained_local_scale: NDArray[np.float32],
    trained_opacity: NDArray[np.float32],
    trained_dc: NDArray[np.float32],
    trained_sh_rest_cm: NDArray[np.float32],
    trained_binding: NDArray[np.int32],
    outer_bundle: OuterShellBundle,
    v_neutral_world: NDArray[np.float64],
    base_faces: NDArray[np.int32],
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.int32],
]:
    """Fuse trained wet-eye & teeth aperture Gaussians with pore-sharp FLAME-bound P0 skin.

    Preserves 100% of P0's razor-sharp 900px skin pores, eyebrows, eyelashes, double-eyelid
    creases, philtrum mole, outer lip vermilion creases, and chin across all 360-degree views
    (eliminating multi-view lighting-disagreement skin blotches), while seamlessly inserting the
    Colab-trained centered forward-looking wet iris/sclera inside the palpebral slits and shaded
    warm-enamel teeth inside the oral cavity.
    """
    if len(outer_bundle.inner_local_xyz) == 0:
        return (
            trained_local_xyz,
            trained_local_rot_wxyz,
            trained_local_scale,
            trained_opacity,
            trained_dc,
            trained_sh_rest_cm,
            trained_binding,
        )

    fc, fo, fs = compute_triangle_frames(v_neutral_world, base_faces)
    is_teeth_face: NDArray[np.bool_] = np.asarray(
        (base_faces >= PROCEDURAL_TEETH_START_VID).any(axis=1), dtype=np.bool_
    )

    t_sf = np.maximum(fs[trained_binding], 1e-6)
    t_pos = fc[trained_binding] + np.einsum(
        "nij,nj->ni", fo[trained_binding], trained_local_xyz.astype(np.float64) * t_sf[:, None]
    )
    b_bind = outer_bundle.inner_binding
    b_sf = np.maximum(fs[b_bind], 1e-6)
    b_pos = fc[b_bind] + np.einsum(
        "nij,nj->ni", fo[b_bind], outer_bundle.inner_local_xyz.astype(np.float64) * b_sf[:, None]
    )

    le_w = outer_bundle.left_eye_world.astype(np.float64)
    re_w = outer_bundle.right_eye_world.astype(np.float64)
    w_eye_t, w_le_t, w_re_t = evaluate_wet_palpebral_aperture_weight(t_pos, le_w, re_w)
    w_eye_b, _, _ = evaluate_wet_palpebral_aperture_weight(b_pos, le_w, re_w)

    # 1. Harmonize trained wet-eye exposure gently against P0 periorbital brightness per eye
    t_dc_adj = trained_dc.copy()
    t_rgb = np.clip(0.5 + SH0_C0 * trained_dc.astype(np.float64), 0.0, 1.0)
    b_rgb = np.clip(0.5 + SH0_C0 * outer_bundle.inner_dc.astype(np.float64), 0.0, 1.0)
    for ec, w_single in ((le_w, w_le_t), (re_w, w_re_t)):
        ring_t = (
            (np.abs(t_pos[:, 0] - ec[0]) < 0.013)
            & (np.abs(t_pos[:, 1] - ec[1]) < 0.0065)
            & (w_single < 0.35)
            & (trained_opacity > 0.05)
        )
        ring_b = (
            (np.abs(b_pos[:, 0] - ec[0]) < 0.013)
            & (np.abs(b_pos[:, 1] - ec[1]) < 0.0065)
            & (outer_bundle.inner_opacity > 0.05)
        )
        sel_eye = w_single > 0.01
        if int(np.sum(ring_t)) >= 20 and int(np.sum(ring_b)) >= 20 and np.any(sel_eye):
            med_t = np.maximum(np.median(t_rgb[ring_t], axis=0), 0.12)
            med_b = np.median(b_rgb[ring_b], axis=0)
            gain = np.clip(med_b / med_t, 0.92, 1.16)
            # Preserve deep dark pupil/iris core while lifting sclera & canthus shadow to match P0
            luma_s = (
                0.299 * t_rgb[sel_eye, 0] + 0.587 * t_rgb[sel_eye, 1] + 0.114 * t_rgb[sel_eye, 2]
            )
            sclera_blend = smooth_step_cos((luma_s - 0.14) / 0.18)[:, None]
            eff_gain = 1.0 + sclera_blend * (gain[None, :] - 1.0)
            rgb_new = np.clip(t_rgb[sel_eye] * eff_gain, 0.0, 1.0)
            t_dc_adj[sel_eye] = ((rgb_new - 0.5) / SH0_C0).astype(np.float32)

    # 2. Extract trained wet-eye splats with tight cornea normal & scale clamp
    t_is_teeth = is_teeth_face[trained_binding]
    eye_keep_w = np.where(~t_is_teeth, w_eye_t, 0.0)
    raw_op_t = np.clip(trained_opacity.astype(np.float64), 0.0, 0.999999)
    eff_op_eye = np.where(eye_keep_w <= 1e-4, 0.0, 1.0 - np.power(1.0 - raw_op_t, eye_keep_w))
    keep_t_eye = eff_op_eye >= MIN_EXPORT_INNER_OPACITY

    eye_xyz = trained_local_xyz[keep_t_eye].copy()
    eye_sf = t_sf[keep_t_eye].astype(np.float32)
    eye_m_xyz = eye_xyz * eye_sf[:, None]
    eye_m_xyz[:, 1] = np.clip(eye_m_xyz[:, 1], -0.0030, MAX_EXPORT_EYE_OUTWARD_NORMAL_M)
    eye_xyz = (eye_m_xyz / eye_sf[:, None]).astype(np.float32)
    eye_sc = np.minimum(
        trained_local_scale[keep_t_eye],
        (MAX_EXPORT_EYE_WORLD_SCALE_M / eye_sf)[:, None],
    ).astype(np.float32)

    # 3. Extract trained teeth splats with natural upper-lip ambient-occlusion shading
    trained_teeth_mask = t_is_teeth & (trained_opacity >= MIN_EXPORT_INNER_OPACITY)
    has_trained_teeth = int(np.sum(trained_teeth_mask)) >= 64

    parts_xyz: list[NDArray[np.float32]] = [eye_xyz]
    parts_rot: list[NDArray[np.float32]] = [trained_local_rot_wxyz[keep_t_eye]]
    parts_sc: list[NDArray[np.float32]] = [eye_sc]
    parts_op: list[NDArray[np.float32]] = [eff_op_eye[keep_t_eye].astype(np.float32)]
    parts_dc: list[NDArray[np.float32]] = [t_dc_adj[keep_t_eye]]
    parts_rest: list[NDArray[np.float32]] = [trained_sh_rest_cm[keep_t_eye]]
    parts_bind: list[NDArray[np.int32]] = [trained_binding[keep_t_eye]]

    if has_trained_teeth:
        tt_xyz = trained_local_xyz[trained_teeth_mask].copy()
        tt_sf = t_sf[trained_teeth_mask].astype(np.float32)
        tt_m = tt_xyz * tt_sf[:, None]
        tt_m[:, 1] = np.clip(tt_m[:, 1], -0.0016, 0.0007)
        tt_xyz = (tt_m / tt_sf[:, None]).astype(np.float32)
        tt_sc = np.minimum(
            trained_local_scale[trained_teeth_mask],
            (0.00145 / tt_sf)[:, None],
        ).astype(np.float32)
        tt_pos = t_pos[trained_teeth_mask]
        eye_mid_x = 0.5 * (le_w[0] + re_w[0])
        lat_ao = np.clip(1.0 - 0.30 * (np.abs(tt_pos[:, 0] - eye_mid_x) / 0.022), 0.64, 1.0)
        z_front_t = float(np.percentile(tt_pos[:, 2], 90.0))
        depth_ao = np.clip(
            1.0 - 0.32 * np.maximum(0.0, z_front_t - tt_pos[:, 2]) / 0.015, 0.60, 1.0
        )
        tt_rgb = np.clip(t_rgb[trained_teeth_mask], 0.0, 0.82) * (lat_ao * depth_ao)[:, None]
        tt_dc = ((tt_rgb - 0.5) / SH0_C0).astype(np.float32)
        parts_xyz.append(tt_xyz)
        parts_rot.append(trained_local_rot_wxyz[trained_teeth_mask])
        parts_sc.append(tt_sc)
        parts_op.append(trained_opacity[trained_teeth_mask])
        parts_dc.append(tt_dc)
        parts_rest.append(np.zeros((int(np.sum(trained_teeth_mask)), 45), dtype=np.float32))
        parts_bind.append(trained_binding[trained_teeth_mask])

    # 4. Keep 100% of FLAME-bound P0 skin, outer lips, eyebrows, eyelids & oral wall outside wet eye
    b_is_teeth = is_teeth_face[b_bind]
    p0_keep_w = 1.0 - w_eye_b
    if has_trained_teeth:
        p0_keep_w = np.where(b_is_teeth, 0.0, p0_keep_w)
    raw_op_b = np.clip(outer_bundle.inner_opacity.astype(np.float64), 0.0, 0.999999)
    eff_op_b = np.where(p0_keep_w <= 1e-4, 0.0, 1.0 - np.power(1.0 - raw_op_b, p0_keep_w))
    keep_b = eff_op_b >= MIN_EXPORT_INNER_OPACITY

    parts_xyz.append(outer_bundle.inner_local_xyz[keep_b])
    parts_rot.append(outer_bundle.inner_local_rot_wxyz[keep_b])
    parts_sc.append(outer_bundle.inner_local_scale[keep_b])
    parts_op.append(eff_op_b[keep_b].astype(np.float32))
    parts_dc.append(outer_bundle.inner_dc[keep_b])
    parts_rest.append(outer_bundle.inner_sh_rest_cm[keep_b])
    parts_bind.append(b_bind[keep_b])

    return (
        np.concatenate(parts_xyz, axis=0).astype(np.float32),
        np.concatenate(parts_rot, axis=0).astype(np.float32),
        np.concatenate(parts_sc, axis=0).astype(np.float32),
        np.concatenate(parts_op, axis=0).astype(np.float32),
        np.concatenate(parts_dc, axis=0).astype(np.float32),
        np.concatenate(parts_rest, axis=0).astype(np.float32),
        np.concatenate(parts_bind, axis=0).astype(np.int32),
    )


def export_web_bundle(
    paths: P1PipelinePaths,
    *,
    iteration: int = int(TrainingConst.ITERATIONS),
    export_all_takes: bool = False,
) -> WebExportSummary:
    """Export ``flame_model.bin``, unified ``gv_avatar.bin``, and stabilized ``drive_*.bin``."""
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
        static_off = cast(
            NDArray[np.float32], fp["static_offset"][0].detach().cpu().numpy().astype(np.float32)
        )
        v_template = cast(
            NDArray[np.float32], fm.v_template.detach().cpu().numpy().astype(np.float32)
        )
        shapedirs = cast(
            NDArray[np.float32], fm.shapedirs.detach().cpu().numpy().astype(np.float32)
        )
        n_shape = int(FlameTopologyConst.NUM_SHAPE_PARAMS)
        n_expr = int(FlameTopologyConst.NUM_EXPR_PARAMS)
        shape_delta = np.einsum("l,vkl->vk", shape_o[:n_shape], shapedirs[:, :, :n_shape])
        v_shaped_fixed = (v_template + shape_delta + static_off).astype(np.float32)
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

        # 1. Extract & sanitize inner trained FLAME Gaussians
        local_xyz = cast(NDArray[np.float32], model._xyz.detach().cpu().numpy().astype(np.float32))
        rot = cast(NDArray[np.float32], model._rotation.detach().cpu().numpy().astype(np.float32))
        rot = (rot / np.maximum(np.linalg.norm(rot, axis=1, keepdims=True), 1e-12)).astype(
            np.float32
        )
        local_scale = np.exp(
            cast(NDArray[np.float32], model._scaling.detach().cpu().numpy().astype(np.float32))
        ).astype(np.float32)
        raw_op = cast(NDArray[np.float32], model._opacity.detach().cpu().numpy().astype(np.float32))
        opacity = (
            (1.0 / (1.0 + np.exp(-np.clip(raw_op, -20.0, 20.0)))).reshape(-1).astype(np.float32)
        )
        dc = cast(
            NDArray[np.float32],
            model._features_dc.detach().cpu().numpy().reshape(n_raw_inner, 3).astype(np.float32),
        )
        rest = cast(
            NDArray[np.float32], model._features_rest.detach().cpu().numpy().astype(np.float32)
        )
        sh_rest_cm = cast(
            NDArray[np.float32],
            rest.transpose(0, 2, 1).reshape(n_raw_inner, 45).astype(np.float32),
        )
        binding = cast(NDArray[np.int32], model.binding.detach().cpu().numpy().astype(np.int32))

        _, _, base_face_scales = compute_triangle_frames(
            v_shaped_fixed.astype(np.float64) + t_orbit0.astype(np.float64)[None, :],
            base_faces,
        )
        sf_inner = np.maximum(base_face_scales[binding], 1e-5).astype(np.float32)
        is_eye_b = (
            outer_bundle.eye_region_face_mask[binding]
            if outer_bundle is not None and len(outer_bundle.eye_region_face_mask) > 0
            else np.zeros(len(binding), dtype=np.bool_)
        )
        max_sc_m = np.where(
            is_eye_b, MAX_EXPORT_EYE_WORLD_SCALE_M, MAX_EXPORT_WORLD_SCALE_M
        ).astype(np.float32)
        local_scale = np.minimum(local_scale, max_sc_m[:, None] / sf_inner[:, None]).astype(
            np.float32
        )

        metric_xyz = local_xyz * sf_inner[:, None]
        max_out_n = np.where(
            is_eye_b, MAX_EXPORT_EYE_OUTWARD_NORMAL_M, MAX_EXPORT_SKIN_OUTWARD_NORMAL_M
        ).astype(np.float32)
        min_in_n = np.where(is_eye_b, -0.0040, MAX_EXPORT_INWARD_NORMAL_M).astype(np.float32)
        metric_xyz[:, 1] = np.clip(metric_xyz[:, 1], min_in_n, max_out_n)
        tang_norm = np.hypot(metric_xyz[:, 0], metric_xyz[:, 2])
        max_tang = np.where(is_eye_b, 0.0040, MAX_EXPORT_TANGENTIAL_M).astype(np.float32)
        over_t = tang_norm > max_tang
        if np.any(over_t):
            t_shrink = max_tang[over_t] / np.maximum(tang_norm[over_t], 1e-7)
            metric_xyz[over_t, 0] *= t_shrink
            metric_xyz[over_t, 2] *= t_shrink
        local_xyz = (metric_xyz / sf_inner[:, None]).astype(np.float32)

        keep_inner = opacity >= MIN_EXPORT_INNER_OPACITY
        local_xyz = local_xyz[keep_inner]
        rot = rot[keep_inner]
        local_scale = local_scale[keep_inner]
        opacity = opacity[keep_inner]
        dc = dc[keep_inner]
        sh_rest_cm = sh_rest_cm[keep_inner]
        binding = binding[keep_inner]

        # 2. Fuse aperture-trained inner splats with FLAME-bound P0 skin + P0 360 outer shell
        outer_count = 0
        if outer_bundle is not None:
            (
                local_xyz,
                rot,
                local_scale,
                opacity,
                dc,
                sh_rest_cm,
                binding,
            ) = fuse_trained_apertures_with_p0_skin(
                trained_local_xyz=local_xyz,
                trained_local_rot_wxyz=rot,
                trained_local_scale=local_scale,
                trained_opacity=opacity,
                trained_dc=dc,
                trained_sh_rest_cm=sh_rest_cm,
                trained_binding=binding,
                outer_bundle=outer_bundle,
                v_neutral_world=(
                    v_shaped_fixed.astype(np.float64) + t_orbit0.astype(np.float64)[None, :]
                ),
                base_faces=base_faces,
            )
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
        gv_avatar_path.write_bytes(
            pack_gv_avatar_bytes(
                local_xyz=local_xyz,
                local_rot_wxyz=rot,
                local_scale=local_scale,
                opacity=opacity,
                dc=dc,
                sh_rest_channel_major=sh_rest_cm,
                binding=binding,
                num_faces=num_faces_out,
            )
        )

        # 3. Export canonical neutral & neck-pivot-stabilized dynamic DRV1 tracks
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
        neutral_row = np.zeros((1, int(FlameTopologyConst.DRIVE_STRIDE)), dtype=np.float32)
        neutral_row[0, n_expr + 15 : n_expr + 18] = t_orbit0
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
                stabilize_dynamic_drive_track(raw_slice, t_orbit0)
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
    )
