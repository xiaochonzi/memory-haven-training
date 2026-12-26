"""Stage C: Masked High-Sensitivity SIFT, Viewing-Cone Matching, Unconstrained BA."""

from __future__ import annotations

import json
import math
import shutil
import sqlite3
import struct
import subprocess
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from p1_training.orbit.coordinate_transforms import (
    colmap_qvec_to_rotmat,
    compute_orbit_yaw_pitch_deg,
    rotmat_to_colmap_qvec,
    umeyama_similarity_alignment,
)
from p1_training.orbit.enums import CameraModelType, OrbitRingType, PoseValidationStatus
from p1_training.orbit.schemas import StageASelectorSummary, StageCColmapBaSummary
from p1_training.orbit.stage_a_selector import (
    LANDMARK_COUNT,
    HeadRigAnchorsDocument,
    _compile_and_run_vision_swift,
)

MAX_ALLOWED_REPROJ_ERROR_PX: float = 0.48
SIFT_MAX_IMAGE_SIZE: int = 1920
SIFT_FIRST_OCTAVE: int = -1
SIFT_PEAK_THRESHOLD: float = 0.002
SIFT_MAX_NUM_FEATURES: int = 16384
FILTER_MAX_REPROJ_ERROR_PX: float = 1.8
FILTER_MIN_TRI_ANGLE_DEG: float = 2.0
PASS1_TRI_MAX_REPROJ_ERROR_PX: float = 15.0
PASS1_MIN_TRACK_LEN: int = 3
PASS1_MIN_TRI_ANGLE_DEG: float = 3.5
PASS2_TRI_MAX_REPROJ_ERROR_PX: float = 4.0
LANDMARK_TRIANGULATE_MAX_YAW_DEG: float = 22.0
LANDMARK_EVAL_MAX_YAW_DEG: float = 25.0
SIFT_CROSS_RING_MIN_EYE_VIEWS: int = 4
SIFT_CROSS_RING_MAX_EYE_ERR_PX: float = 1.0
MAX_MATCH_VIEW_ANGLE_DEG: float = 52.0
BRIDGE_CANDIDATE_VIEW_ANGLE_DEG: float = 45.0
BRIDGE_MIN_EYE_EDGES: int = 5
BRIDGE_TARGET_EYE_EDGES: int = 5
BRIDGE_STRONG_LINK_MIN_INLIERS: int = 20
SAME_RING_SEAM_MAX_VIEW_ANGLE_DEG: float = 20.0
BRIDGE_SIFT_MAX_RATIO: float = 0.84
BRIDGE_MIN_INLIERS: int = 10
MIN_OBS_FOR_FREE_BA: int = 30
VOCAB_TREE_NUM_IMAGES: int = 50
COLMAP_PAIR_ID_STRIDE: int = 2147483647
SEQUENTIAL_MATCH_OVERLAP: int = 12
SEQUENTIAL_LOOP_PERIOD: int = 5
SEQUENTIAL_LOOP_NUM_IMAGES: int = 60
BA_MAX_NUM_ITERATIONS: int = 200
MIN_RING_REFS_FOR_TRANSFER: int = 8
SE3_TRIM_MAX_ROT_DEG: float = 8.0
MAX_RING_ROT_RESIDUAL_DEG: float = 8.0
MAX_RING_TRANS_RESIDUAL_MM: float = 70.0


class FrameFaceRoiEntry(BaseModel):
    """Per-frame 2D facial ROI & 58-landmark schema exported to face_rois.json."""

    ring_type: OrbitRingType = Field(..., description="Orbit ring type")
    yaw_deg: float = Field(..., description="Azimuth yaw angle in [0, 360)")
    pitch_deg: float = Field(..., description="Elevation pitch angle in [-90, 90]")
    face_bbox_xyxy: list[float] = Field(
        ..., min_length=4, max_length=4, description="Face bounding box [x1, y1, x2, y2]"
    )
    landmarks_2d: list[list[float]] = Field(
        ..., min_length=LANDMARK_COUNT, max_length=LANDMARK_COUNT, description="58x2 2D landmarks"
    )


def parse_colmap_points3d_stats(points3d_txt: Path) -> tuple[int, float]:
    """Return (point_count, mean_reprojection_error_px) from COLMAP points3D.txt."""
    errors: list[float] = []
    for line in points3d_txt.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 8:
            errors.append(float(parts[7]))
    return len(errors), (float(np.mean(errors)) if errors else 0.0)


def read_colmap_images_txt(
    images_txt: Path,
) -> dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]]:
    """Parse COLMAP images.txt into {image_name: (image_id, R_w2c, center_world, camera_id)}."""
    out: dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]] = {}
    for line in images_txt.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or not s.endswith(".png"):
            continue
        parts = s.split()
        img_id = int(parts[0])
        qw, qx, qy, qz = (float(x) for x in parts[1:5])
        tvec = np.array([float(x) for x in parts[5:8]], dtype=np.float64)
        cam_id = parts[8]
        name = parts[9]
        rot = colmap_qvec_to_rotmat(qw, qx, qy, qz)
        center_w = -rot.T @ tvec
        out[name] = (img_id, rot, center_w, cam_id)
    return out


def transform_colmap_points3d_txt(
    src_points3d_txt: Path,
    dst_points3d_txt: Path,
    scale_align: float,
    rot_align: NDArray[np.float64],
    t_align: NDArray[np.float64],
) -> tuple[int, float]:
    """Analytically transform COLMAP points3D.txt via X' = s * R_align @ X + t_align.

    Preserves all 3D point IDs, RGB colors, reprojection errors, and image track lists without
    re-running point_triangulator after Umeyama alignment.

    Args:
        src_points3d_txt: Input COLMAP points3D.txt path.
        dst_points3d_txt: Output aligned COLMAP points3D.txt path.
        scale_align: Umeyama similarity scale factor.
        rot_align: Umeyama 3x3 proper rotation matrix.
        t_align: Umeyama 3-vector translation offset.

    Returns:
        Tuple of (transformed_point_count, mean_reprojection_error_px).
    """
    out_lines: list[str] = []
    errors: list[float] = []
    for raw_line in src_points3d_txt.read_text(encoding="utf-8").splitlines():
        s = raw_line.strip()
        if not s:
            continue
        if s.startswith("#"):
            out_lines.append(raw_line)
            continue
        parts = s.split()
        if len(parts) < 8:
            continue
        xyz = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
        xyz_aligned = scale_align * (rot_align @ xyz) + t_align
        parts[1] = f"{float(xyz_aligned[0]):.8f}"
        parts[2] = f"{float(xyz_aligned[1]):.8f}"
        parts[3] = f"{float(xyz_aligned[2]):.8f}"
        errors.append(float(parts[7]))
        out_lines.append(" ".join(parts))
    dst_points3d_txt.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return len(errors), (float(np.mean(errors)) if errors else 0.0)


def _pair_id_to_image_ids(pair_id: int) -> tuple[int, int]:
    """Decode a canonical COLMAP SQLite pair_id into ordered (image_id1, image_id2)."""
    id2 = int(pair_id % COLMAP_PAIR_ID_STRIDE)
    id1 = int((pair_id - id2) // COLMAP_PAIR_ID_STRIDE)
    return id1, id2


def _image_ids_to_pair_id(id1: int, id2: int) -> int:
    """Encode two image IDs into COLMAP's canonical SQLite pair_id."""
    lo, hi = (id1, id2) if id1 < id2 else (id2, id1)
    return lo * COLMAP_PAIR_ID_STRIDE + hi


def _frame_id_from_image_name(name: str) -> int:
    """Parse zero-based integer frame index from image filename like frame_000123.png."""
    return int(Path(name).stem.split("_")[-1])


def _load_stage_a_ring_metadata(
    dataset_dir: Path,
) -> tuple[dict[int, OrbitRingType], dict[int, float], dict[int, float]]:
    """Load per-frame ring_type, yaw_deg, and pitch_deg from stage_a_summary.json if present."""
    ring_by_fid: dict[int, OrbitRingType] = {}
    yaw_by_fid: dict[int, float] = {}
    pitch_by_fid: dict[int, float] = {}
    stage_a_path = dataset_dir / "stage_a_summary.json"
    if stage_a_path.is_file():
        sa_doc = StageASelectorSummary.model_validate_json(stage_a_path.read_text(encoding="utf-8"))
        for kf in sa_doc.keyframes:
            ring_by_fid[kf.frame_id] = kf.ring_type
            yaw_by_fid[kf.frame_id] = kf.yaw_deg
            pitch_by_fid[kf.frame_id] = kf.pitch_deg
    return ring_by_fid, yaw_by_fid, pitch_by_fid


def _build_ring_by_name(
    image_names: Iterable[str],
    ring_by_fid: dict[int, OrbitRingType],
    eye_level_frame_count: int,
) -> dict[str, OrbitRingType]:
    """Resolve OrbitRingType per image filename using Stage A metadata with frame-count fallback."""
    out: dict[str, OrbitRingType] = {}
    for name in image_names:
        fid = _frame_id_from_image_name(name)
        if fid in ring_by_fid:
            out[name] = ring_by_fid[fid]
        else:
            out[name] = (
                OrbitRingType.EYE_LEVEL if fid < eye_level_frame_count else OrbitRingType.OVERHEAD
            )
    return out


def _compute_pose_step_medians(
    init_cams: dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]],
    final_cams: dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]],
) -> tuple[float, float]:
    """Compute median translation (mm) and rotation (deg) deviations relative to initial priors."""
    dts_mm: list[float] = []
    drs_deg: list[float] = []
    for name, (_, rot_final, center_final, _) in final_cams.items():
        if name not in init_cams:
            continue
        _, rot_0, center_0, _ = init_cams[name]
        dts_mm.append(float(np.linalg.norm(center_final - center_0) * 1000.0))
        drs_deg.append(
            math.degrees(
                math.acos(max(-1.0, min(1.0, float((np.trace(rot_0.T @ rot_final) - 1.0) * 0.5))))
            )
        )
    med_dt = float(np.median(dts_mm)) if dts_mm else 0.0
    med_dr = float(np.median(drs_deg)) if drs_deg else 0.0
    return med_dt, med_dr


def _write_colmap_images_txt_poses(
    src_images_txt: Path,
    dst_images_txt: Path,
    poses_by_name: dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]],
    clear_obs_names: set[str] | None = None,
    dropped_pt_ids: set[int] | None = None,
) -> None:
    """Rewrite images.txt extrinsics from poses_by_name while keeping or clearing 2D tracks."""
    out_lines: list[str] = []
    raw_lines = src_images_txt.read_text(encoding="utf-8").splitlines()
    idx = 0
    while idx < len(raw_lines):
        line = raw_lines[idx].strip()
        if not line:
            idx += 1
            continue
        if line.startswith("#"):
            out_lines.append(raw_lines[idx])
            idx += 1
            continue
        parts = line.split()
        name = parts[9]
        if name in poses_by_name:
            img_id, rot_wc, center_w, cam_id = poses_by_name[name]
            tvec = -rot_wc @ center_w
            qvec = rotmat_to_colmap_qvec(rot_wc)
            q_str = " ".join(f"{float(v):.8f}" for v in qvec)
            t_str = " ".join(f"{float(v):.8f}" for v in tvec)
            out_lines.append(f"{img_id} {q_str} {t_str} {cam_id} {name}")
        else:
            out_lines.append(raw_lines[idx])

        pts2d_line = raw_lines[idx + 1] if idx + 1 < len(raw_lines) else ""
        pts_tokens = pts2d_line.split()
        clear_all = clear_obs_names is not None and name in clear_obs_names
        if pts_tokens and (clear_all or (dropped_pt_ids is not None and len(dropped_pt_ids) > 0)):
            updated_tokens: list[str] = []
            for tok_idx in range(0, len(pts_tokens) - 2, 3):
                pt_id_str = pts_tokens[tok_idx + 2]
                if clear_all or (dropped_pt_ids is not None and int(pt_id_str) in dropped_pt_ids):
                    pt_id_str = "-1"
                updated_tokens.extend((pts_tokens[tok_idx], pts_tokens[tok_idx + 1], pt_id_str))
            pts2d_line = " ".join(updated_tokens)
        out_lines.append(pts2d_line)
        idx += 2

    dst_images_txt.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def _rewrite_colmap_images_txt_with_umeyama(
    src_images_txt: Path,
    dst_images_txt: Path,
    init_cams: dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]],
    ba_cams: dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]],
    scale_align: float,
    rot_align: NDArray[np.float64],
    t_align: NDArray[np.float64],
) -> tuple[float, float]:
    """Transform COLMAP images.txt extrinsics analytically via Umeyama and keep 2D track lines."""
    aligned_cams: dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]] = {}
    for name, (img_id, rot_ba, center_ba, cam_id) in ba_cams.items():
        center_aligned = scale_align * (rot_align @ center_ba) + t_align
        rot_aligned = rot_ba @ rot_align.T
        aligned_cams[name] = (img_id, rot_aligned, center_aligned, cam_id)

    _write_colmap_images_txt_poses(
        src_images_txt=src_images_txt,
        dst_images_txt=dst_images_txt,
        poses_by_name=aligned_cams,
    )
    return _compute_pose_step_medians(init_cams=init_cams, final_cams=aligned_cams)


def _triangulate_huber_landmarks(
    obs_by_pt: list[list[tuple[NDArray[np.float64], NDArray[np.float64], float]]],
) -> NDArray[np.float64]:
    """Triangulate 3D landmarks with 3-step IRLS Huber reweighting over multi-view DLT."""
    n_pts = len(obs_by_pt)
    pts3d = np.zeros((n_pts, 3), dtype=np.float64)
    huber_delta_px = 2.0

    for j, obs_list in enumerate(obs_by_pt):
        if len(obs_list) < 2:
            continue
        weights = [max(w, 1e-6) for _, _, w in obs_list]
        x_curr = np.zeros(3, dtype=np.float64)
        for it in range(3):
            a_rows: list[NDArray[np.float64]] = []
            for (p_mat, uv, _), w_val in zip(obs_list, weights, strict=True):
                sw = math.sqrt(w_val)
                a_rows.append(sw * (float(uv[0]) * p_mat[2] - p_mat[0]))
                a_rows.append(sw * (float(uv[1]) * p_mat[2] - p_mat[1]))
            _, _, vt = np.linalg.svd(np.asarray(a_rows, dtype=np.float64), full_matrices=False)
            xh = vt[-1]
            x_curr = xh[:3] / (xh[3] if abs(float(xh[3])) > 1e-9 else 1e-9)
            if it < 2:
                new_weights: list[float] = []
                for p_mat, uv, base_w in obs_list:
                    proj = p_mat @ np.append(x_curr, 1.0)
                    z_p = float(proj[2]) if abs(float(proj[2])) > 1e-6 else 1e-6
                    res = math.hypot(float(proj[0] / z_p - uv[0]), float(proj[1] / z_p - uv[1]))
                    huber_scale = 1.0 if res <= huber_delta_px else (huber_delta_px / res)
                    new_weights.append(max(base_w * huber_scale, 1e-6))
                weights = new_weights
        pts3d[j] = x_curr
    return pts3d


def compute_cross_ring_sift_reproj_median(
    sparse_zero_dir: Path,
    ring_by_fid: dict[int, OrbitRingType],
    ba_cams: dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> dict[OrbitRingType, float]:
    """Triangulate clean EYE_LEVEL-only SIFT tracks and measure cross-ring reprojection error.

    Args:
        sparse_zero_dir: Aligned COLMAP sparse/0 directory with images.txt and points3D.txt.
        ring_by_fid: Mapping from frame_id to OrbitRingType.
        ba_cams: Camera poses keyed by image filename.
        fx: Horizontal focal length in pixels.
        fy: Vertical focal length in pixels.
        cx: Principal point X coordinate in pixels.
        cy: Principal point Y coordinate in pixels.

    Returns:
        Median cross-ring 2D reprojection error (px) for OVERHEAD_ORBIT and LOW_ANGLE_ORBIT.
    """
    images_txt = sparse_zero_dir / "images.txt"
    points3d_txt = sparse_zero_dir / "points3D.txt"
    if not images_txt.is_file() or not points3d_txt.is_file():
        return {OrbitRingType.OVERHEAD: 0.0, OrbitRingType.LOW_ANGLE: 0.0}

    k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    tracks: dict[int, list[tuple[str, OrbitRingType, float, float]]] = {}
    for raw_line in points3d_txt.read_text(encoding="utf-8").splitlines():
        s = raw_line.strip()
        if s and not s.startswith("#"):
            tracks[int(s.split()[0])] = []
    if not tracks:
        return {OrbitRingType.OVERHEAD: 0.0, OrbitRingType.LOW_ANGLE: 0.0}

    img_lines = [
        line.strip()
        for line in images_txt.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    for idx in range(0, len(img_lines) - 1, 2):
        hdr = img_lines[idx].split()
        if len(hdr) < 10:
            continue
        name = hdr[9]
        if name not in ba_cams:
            continue
        fid = int(name.split("_")[1].split(".")[0])
        ring_t = ring_by_fid.get(fid, OrbitRingType.EYE_LEVEL)
        pts2d = img_lines[idx + 1].split()
        for k in range(0, len(pts2d) - 2, 3):
            pid = int(pts2d[k + 2])
            if pid in tracks:
                tracks[pid].append((name, ring_t, float(pts2d[k]), float(pts2d[k + 1])))

    proj_mats: dict[str, tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]] = {}
    for name, (_, rot, center_w, _) in ba_cams.items():
        tvec = -rot @ center_w
        proj_mats[name] = (k_mat @ np.hstack([rot, tvec[:, None]]), rot, tvec)

    errs_by_ring: dict[OrbitRingType, list[float]] = {
        OrbitRingType.OVERHEAD: [],
        OrbitRingType.LOW_ANGLE: [],
    }
    for tr_obs in tracks.values():
        eye_obs = [obs for obs in tr_obs if obs[1] == OrbitRingType.EYE_LEVEL]
        if len(eye_obs) < SIFT_CROSS_RING_MIN_EYE_VIEWS:
            continue
        target_obs = [obs for obs in tr_obs if obs[1] != OrbitRingType.EYE_LEVEL]
        if not target_obs:
            continue

        a_rows: list[NDArray[np.float64]] = []
        for name, _, u_obs, v_obs in eye_obs:
            p_mat = proj_mats[name][0]
            a_rows.append(u_obs * p_mat[2] - p_mat[0])
            a_rows.append(v_obs * p_mat[2] - p_mat[1])
        _, _, vt = np.linalg.svd(np.asarray(a_rows, dtype=np.float64), full_matrices=False)
        xh = vt[-1]
        if abs(float(xh[3])) < 1e-9:
            continue
        pt_3d = xh[:3] / float(xh[3])

        eye_errs: list[float] = []
        for name, _, u_obs, v_obs in eye_obs:
            _, rot, tvec = proj_mats[name]
            pc = rot @ pt_3d + tvec
            if abs(float(pc[2])) < 1e-4:
                continue
            eye_errs.append(
                math.hypot(
                    fx * float(pc[0] / pc[2]) + cx - u_obs, fy * float(pc[1] / pc[2]) + cy - v_obs
                )
            )
        if not eye_errs or float(np.median(eye_errs)) >= SIFT_CROSS_RING_MAX_EYE_ERR_PX:
            continue

        for name, ring_t, u_obs, v_obs in target_obs:
            _, rot, tvec = proj_mats[name]
            pc = rot @ pt_3d + tvec
            if float(pc[2]) <= 1e-4:
                continue
            err_px = math.hypot(
                fx * float(pc[0] / pc[2]) + cx - u_obs,
                fy * float(pc[1] / pc[2]) + cy - v_obs,
            )
            if ring_t in errs_by_ring:
                errs_by_ring[ring_t].append(err_px)

    return {
        ring_t: float(np.median(vals)) if vals else 0.0 for ring_t, vals in errs_by_ring.items()
    }


def _compute_optical_axes_by_db_id(
    conn: sqlite3.Connection,
    init_cams: dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]],
) -> tuple[dict[int, str], dict[int, NDArray[np.float64]]]:
    """Build SQLite image_id -> image_name and unit optical axis mappings from init_cams."""
    id_to_name: dict[int, str] = {}
    id_to_axis: dict[int, NDArray[np.float64]] = {}
    for img_id, name in conn.execute("SELECT image_id, name FROM images").fetchall():
        img_id_i = int(img_id)
        name_s = str(name)
        id_to_name[img_id_i] = name_s
        if name_s in init_cams:
            axis = np.asarray(init_cams[name_s][1][2, :], dtype=np.float64)
            norm = float(np.linalg.norm(axis))
            id_to_axis[img_id_i] = axis / norm if norm > 1e-12 else axis
    return id_to_name, id_to_axis


def _view_angle_deg(axis_a: NDArray[np.float64], axis_b: NDArray[np.float64]) -> float:
    """Return angular separation in degrees between two unit camera optical axes."""
    cos_theta = max(-1.0, min(1.0, float(np.dot(axis_a, axis_b))))
    return math.degrees(math.acos(cos_theta))


def prune_cross_head_matches_by_view_cone(
    db_path: Path,
    init_cams: dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]],
    max_view_angle_deg: float = MAX_MATCH_VIEW_ANGLE_DEG,
) -> int:
    """Remove COLMAP matches & two-view geometries between opposite/cross-head views.

    Prevents global SIFT/vocab-tree/exhaustive matchers from falsely linking symmetric sides
    (e.g. left vs right profile or back vs side) past the viewing cone threshold.

    Args:
        db_path: Path to COLMAP SQLite database.db.
        init_cams: Prior extrinsics mapping image_name -> (img_id, rot_wc, center_w, cam_id).
        max_view_angle_deg: Maximum allowed angle between optical axes in degrees.

    Returns:
        Number of pair IDs deleted across two_view_geometries and matches.
    """
    conn = sqlite3.connect(str(db_path))
    try:
        _, id_to_axis = _compute_optical_axes_by_db_id(conn=conn, init_cams=init_cams)
        all_pair_ids: set[int] = {
            int(row[0])
            for row in conn.execute("SELECT pair_id FROM two_view_geometries").fetchall()
        }
        all_pair_ids.update(
            int(row[0]) for row in conn.execute("SELECT pair_id FROM matches").fetchall()
        )
        bad_pair_ids: list[int] = []
        for pair_id in all_pair_ids:
            id1, id2 = _pair_id_to_image_ids(pair_id)
            ax1 = id_to_axis.get(id1)
            ax2 = id_to_axis.get(id2)
            if ax1 is None or ax2 is None:
                continue
            if _view_angle_deg(ax1, ax2) > max_view_angle_deg:
                bad_pair_ids.append(pair_id)

        if bad_pair_ids:
            params = [(pid,) for pid in bad_pair_ids]
            conn.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", params)
            conn.executemany("DELETE FROM matches WHERE pair_id = ?", params)
            conn.commit()
        return len(bad_pair_ids)
    finally:
        conn.close()


def build_cross_ring_bridge_pairs(
    db_path: Path,
    init_cams: dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]],
    ring_by_name: dict[str, OrbitRingType],
    candidate_view_angle_deg: float = BRIDGE_CANDIDATE_VIEW_ANGLE_DEG,
    min_eye_edges: int = BRIDGE_MIN_EYE_EDGES,
    target_eye_edges: int = BRIDGE_TARGET_EYE_EDGES,
    strong_link_min_inliers: int = BRIDGE_STRONG_LINK_MIN_INLIERS,
    seam_max_view_angle_deg: float = SAME_RING_SEAM_MAX_VIEW_ANGLE_DEG,
    sequential_overlap: int = SEQUENTIAL_MATCH_OVERLAP,
) -> list[tuple[str, str]]:
    """Select missing cross-ring bridge and non-EYE_LEVEL loop-seam image pairs.

    Any non-EYE_LEVEL frame with fewer than min_eye_edges strong verified links
    (>= strong_link_min_inliers) to EYE_LEVEL frames receives up to target_eye_edges closest
    unverified EYE_LEVEL candidates inside the viewing cone. Also closes wrap-around seam gaps
    between non-EYE_LEVEL frames in the same ring separated by > sequential_overlap frames.

    Args:
        db_path: Path to COLMAP SQLite database.db.
        init_cams: Prior extrinsics mapping image_name -> (img_id, rot_wc, center_w, cam_id).
        ring_by_name: Mapping image_name -> OrbitRingType.
        candidate_view_angle_deg: Max optical-axis separation for bridge candidates.
        min_eye_edges: Minimum strong EYE_LEVEL link count before bridging triggers.
        target_eye_edges: Maximum number of missing nearest EYE_LEVEL candidates per frame.
        strong_link_min_inliers: Verified inlier threshold to count an EYE_LEVEL link as strong.
        seam_max_view_angle_deg: Max viewing-cone angle for same-ring loop-seam closure pairs.
        sequential_overlap: Minimum frame-index gap to qualify as a non-sequential seam pair.

    Returns:
        Sorted deduplicated list of (image_name_a, image_name_b) bridge and seam pairs.
    """
    conn = sqlite3.connect(str(db_path))
    try:
        id_to_name, id_to_axis = _compute_optical_axes_by_db_id(conn=conn, init_cams=init_cams)
        eye_ids = [
            img_id
            for img_id, name in id_to_name.items()
            if ring_by_name.get(name) == OrbitRingType.EYE_LEVEL and img_id in id_to_axis
        ]
        target_ids = [
            img_id
            for img_id, name in id_to_name.items()
            if ring_by_name.get(name, OrbitRingType.OVERHEAD) != OrbitRingType.EYE_LEVEL
            and img_id in id_to_axis
        ]
        eye_id_set = set(eye_ids)
        target_id_set = set(target_ids)

        eye_edge_counts: dict[int, int] = {tid: 0 for tid in target_ids}
        verified_pairs: set[int] = set()
        for row in conn.execute("SELECT pair_id, rows FROM two_view_geometries WHERE rows > 0"):
            pair_id = int(row[0])
            inliers = int(row[1])
            verified_pairs.add(pair_id)
            if inliers < strong_link_min_inliers:
                continue
            id1, id2 = _pair_id_to_image_ids(pair_id)
            if id1 in target_id_set and id2 in eye_id_set:
                eye_edge_counts[id1] += 1
            elif id2 in target_id_set and id1 in eye_id_set:
                eye_edge_counts[id2] += 1

        bridge_pairs: set[tuple[str, str]] = set()
        for tid in target_ids:
            if eye_edge_counts[tid] >= min_eye_edges:
                continue
            ax_tgt = id_to_axis[tid]
            candidates: list[tuple[float, int]] = []
            for eid in eye_ids:
                pid = _image_ids_to_pair_id(tid, eid)
                if pid in verified_pairs:
                    continue
                ang = _view_angle_deg(ax_tgt, id_to_axis[eid])
                if ang <= candidate_view_angle_deg:
                    candidates.append((ang, eid))
            candidates.sort(key=lambda item: item[0])
            name_tgt = id_to_name[tid]
            for _, eid in candidates[:target_eye_edges]:
                name_eye = id_to_name[eid]
                pair = (name_tgt, name_eye) if name_tgt < name_eye else (name_eye, name_tgt)
                bridge_pairs.add(pair)

        # Close same-ring 360-wrap / yaw-gap seams on non-EYE_LEVEL orbits
        for ring_t in (OrbitRingType.OVERHEAD, OrbitRingType.LOW_ANGLE):
            ring_ids = sorted(
                [img_id for img_id in target_ids if ring_by_name.get(id_to_name[img_id]) == ring_t],
                key=lambda img_id: _frame_id_from_image_name(id_to_name[img_id]),
            )
            for idx_a, ida in enumerate(ring_ids):
                fid_a = _frame_id_from_image_name(id_to_name[ida])
                ax_a = id_to_axis[ida]
                for idb in ring_ids[idx_a + 1 :]:
                    fid_b = _frame_id_from_image_name(id_to_name[idb])
                    if abs(fid_a - fid_b) <= sequential_overlap:
                        continue
                    pid = _image_ids_to_pair_id(ida, idb)
                    if pid in verified_pairs:
                        continue
                    if _view_angle_deg(ax_a, id_to_axis[idb]) <= seam_max_view_angle_deg:
                        na, nb = id_to_name[ida], id_to_name[idb]
                        bridge_pairs.add((na, nb) if na < nb else (nb, na))

        return sorted(bridge_pairs)
    finally:
        conn.close()


def clear_pair_match_records(db_path: Path, pairs: list[tuple[str, str]]) -> int:
    """Delete pre-existing empty/unverified match rows so matches_importer re-evaluates pairs.

    COLMAP matches_importer skips any pair_id that already appears in matches or
    two_view_geometries (including rows=0 failures left by vocab_tree_matcher).

    Args:
        db_path: Path to COLMAP SQLite database.db.
        pairs: List of (image_name_a, image_name_b) pairs to clear before importing.

    Returns:
        Number of pair IDs cleared from SQLite tables.
    """
    if not pairs:
        return 0
    conn = sqlite3.connect(str(db_path))
    try:
        name_to_id = {
            str(name): int(img_id)
            for img_id, name in conn.execute("SELECT image_id, name FROM images").fetchall()
        }
        pair_ids: list[tuple[int]] = []
        for name_a, name_b in pairs:
            ida = name_to_id.get(name_a)
            idb = name_to_id.get(name_b)
            if ida is not None and idb is not None:
                pair_ids.append((_image_ids_to_pair_id(ida, idb),))
        if pair_ids:
            conn.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", pair_ids)
            conn.executemany("DELETE FROM matches WHERE pair_id = ?", pair_ids)
            conn.commit()
        return len(pair_ids)
    finally:
        conn.close()


def sanitize_underconstrained_colmap_model(
    src_txt_dir: Path,
    dst_txt_dir: Path,
    reset_cams: dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]],
    min_obs: int = MIN_OBS_FOR_FREE_BA,
    force_reset_names: set[str] | None = None,
) -> set[str]:
    """Reset under-constrained or forced cameras and strip their tracks before BA.

    Featureless views with < min_obs 3D observations (or cameras flagged by same-ring SE(3)
    outlier detection) have poorly conditioned or slipped solutions in unconstrained LM BA.
    Keeping them registered with zero 3D observations preserves registration completeness
    without corrupting consensus BA poses or 3D points.

    Args:
        src_txt_dir: Input COLMAP TXT directory (cameras.txt, images.txt, points3D.txt).
        dst_txt_dir: Output sanitized COLMAP TXT directory.
        reset_cams: Safe fallback extrinsics to assign to sanitized cameras.
        min_obs: Minimum valid 3D observations required to freely optimize a camera in BA.
        force_reset_names: Optional set of camera names to sanitize regardless of obs count.

    Returns:
        Set of image names identified as under-constrained or force-reset and sanitized.
    """
    dst_txt_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_txt_dir / "cameras.txt", dst_txt_dir / "cameras.txt")

    forced = force_reset_names or set()
    raw_image_lines = (src_txt_dir / "images.txt").read_text(encoding="utf-8").splitlines()
    parsed_imgs: list[tuple[int, str, list[int]]] = []
    bad_img_ids: set[int] = set()
    bad_names: set[str] = set()
    idx = 0
    while idx < len(raw_image_lines):
        line = raw_image_lines[idx].strip()
        if not line or line.startswith("#"):
            idx += 1
            continue
        parts = line.split()
        img_id = int(parts[0])
        name = parts[9]
        pts2d_tokens = raw_image_lines[idx + 1].split() if idx + 1 < len(raw_image_lines) else []
        pt_ids = [int(pts2d_tokens[tok_i]) for tok_i in range(2, len(pts2d_tokens), 3)]
        parsed_imgs.append((img_id, name, pt_ids))
        obs_count = sum(1 for pid in pt_ids if pid != -1)
        if obs_count < min_obs or name in forced:
            bad_img_ids.add(img_id)
            bad_names.add(name)
        idx += 2

    parsed_pts: list[tuple[int, str, list[str], list[tuple[str, str]]]] = []
    for raw_line in (src_txt_dir / "points3D.txt").read_text(encoding="utf-8").splitlines():
        s = raw_line.strip()
        if not s:
            continue
        if s.startswith("#"):
            parsed_pts.append((-1, raw_line, [], []))
            continue
        parts = s.split()
        if len(parts) < 8:
            continue
        pt_id = int(parts[0])
        trk_pairs = [
            (parts[trk_idx], parts[trk_idx + 1]) for trk_idx in range(8, len(parts) - 1, 2)
        ]
        parsed_pts.append((pt_id, "", parts[:8], trk_pairs))

    dropped_pt_ids: set[int] = set()
    out_pts_lines: list[str] = []
    while True:
        dropped_pt_ids = set()
        kept_pts_lines: list[str] = []
        for pt_id, comment_raw, head_tokens, trk_pairs in parsed_pts:
            if pt_id < 0:
                kept_pts_lines.append(comment_raw)
                continue
            kept_track: list[str] = []
            for pid_str, p2d_str in trk_pairs:
                if int(pid_str) not in bad_img_ids:
                    kept_track.extend((pid_str, p2d_str))
            if len(kept_track) < 4:  # fewer than 2 remaining 2D observations (2 tokens per obs)
                dropped_pt_ids.add(pt_id)
                continue
            kept_pts_lines.append(" ".join([*head_tokens, *kept_track]))

        added_cascade = False
        for img_id, name, pt_ids in parsed_imgs:
            if img_id in bad_img_ids:
                continue
            surviving_obs = sum(1 for pid in pt_ids if pid != -1 and pid not in dropped_pt_ids)
            if surviving_obs < min_obs:
                bad_img_ids.add(img_id)
                bad_names.add(name)
                added_cascade = True
        if not added_cascade:
            out_pts_lines = kept_pts_lines
            break

    (dst_txt_dir / "points3D.txt").write_text("\n".join(out_pts_lines) + "\n", encoding="utf-8")

    sanitized_poses = {name: reset_cams[name] for name in bad_names if name in reset_cams}
    _write_colmap_images_txt_poses(
        src_images_txt=src_txt_dir / "images.txt",
        dst_images_txt=dst_txt_dir / "images.txt",
        poses_by_name=sanitized_poses,
        clear_obs_names=bad_names,
        dropped_pt_ids=dropped_pt_ids,
    )
    return bad_names


def _rotation_angle_deg(rot_a: NDArray[np.float64], rot_b: NDArray[np.float64]) -> float:
    """Return geodesic rotation angle in degrees between two 3x3 rotation matrices."""
    rel = rot_a @ rot_b.T
    cos_val = float(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


def _solve_rigid_se3_kabsch(
    init_cams: dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]],
    ref_cams: dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]],
    names: list[str],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Solve single-pass rigid SE(3) aligning init_cams to ref_cams via SVD + median shift."""
    rot_sum = np.zeros((3, 3), dtype=np.float64)
    for name in names:
        rot_ref = ref_cams[name][1]
        rot_init = init_cams[name][1]
        rot_sum += rot_ref.T @ rot_init
    u_mat, _, vt_mat = np.linalg.svd(rot_sum)
    sign = 1.0 if float(np.linalg.det(u_mat @ vt_mat)) >= 0.0 else -1.0
    rot_ring = u_mat @ np.diag([1.0, 1.0, sign]) @ vt_mat
    t_deltas = np.array(
        [ref_cams[name][2] - rot_ring @ init_cams[name][2] for name in names],
        dtype=np.float64,
    )
    t_ring = np.median(t_deltas, axis=0)
    return rot_ring, t_ring


def _fit_same_ring_rigid_se3(
    init_cams: dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]],
    ref_cams: dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]],
    ref_names: list[str],
    trim_max_rot_deg: float = SE3_TRIM_MAX_ROT_DEG,
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Fit rigid SE(3) mapping init_cams -> ref_cams using 2-round trimmed Kabsch."""
    common_names = [name for name in ref_names if name in init_cams and name in ref_cams]
    if len(common_names) < MIN_RING_REFS_FOR_TRANSFER:
        return None
    rot_ring, t_ring = _solve_rigid_se3_kabsch(
        init_cams=init_cams,
        ref_cams=ref_cams,
        names=common_names,
    )
    inliers = [
        name
        for name in common_names
        if _rotation_angle_deg(ref_cams[name][1], init_cams[name][1] @ rot_ring.T)
        <= trim_max_rot_deg
    ]
    if len(inliers) >= MIN_RING_REFS_FOR_TRANSFER:
        rot_ring, t_ring = _solve_rigid_se3_kabsch(
            init_cams=init_cams,
            ref_cams=ref_cams,
            names=inliers,
        )
    return rot_ring, t_ring


def detect_same_ring_pose_outliers(
    init_cams: dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]],
    cand_cams: dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]],
    ring_by_name: dict[str, OrbitRingType],
    exclude_names: set[str] | None = None,
    max_rot_res_deg: float = MAX_RING_ROT_RESIDUAL_DEG,
    max_trans_res_mm: float = MAX_RING_TRANS_RESIDUAL_MM,
) -> set[str]:
    """Identify cameras that slipped relative to their same-ring rigid SE(3) consensus.

    Textures on smooth back hair can let an isolated cluster slide along an orbit arc during
    unconstrained BA while still keeping >= MIN_OBS_FOR_FREE_BA 2D-3D tracks. Fitting a 2-round
    trimmed rigid SE(3) per OrbitRingType isolates slipped frames from the rigid ring consensus.

    Args:
        init_cams: Initial ARKit prior extrinsics.
        cand_cams: Candidate BA extrinsics to check for same-ring pose outliers.
        ring_by_name: Mapping image_name -> OrbitRingType.
        exclude_names: Camera names already excluded (e.g. under-constrained cameras).
        max_rot_res_deg: Maximum allowed rotation residual from same-ring SE(3) fit in degrees.
        max_trans_res_mm: Maximum allowed translation residual from same-ring SE(3) fit in mm.

    Returns:
        Set of camera filenames exceeding either rotation or translation consistency gates.
    """
    excluded = exclude_names or set()
    outliers: set[str] = set()
    for ring_t in sorted(set(ring_by_name.values()), key=lambda r: r.value):
        ring_names = [
            name
            for name, r_val in ring_by_name.items()
            if r_val == ring_t and name not in excluded and name in init_cams and name in cand_cams
        ]
        fit = _fit_same_ring_rigid_se3(
            init_cams=init_cams,
            ref_cams=cand_cams,
            ref_names=ring_names,
        )
        if fit is None:
            continue
        rot_ring, t_ring = fit
        for name in ring_names:
            _, rot_0, c_0, _ = init_cams[name]
            _, rot_c, c_c, _ = cand_cams[name]
            c_pred = rot_ring @ c_0 + t_ring
            rot_pred = rot_0 @ rot_ring.T
            dt_mm = float(np.linalg.norm(c_c - c_pred) * 1000.0)
            dr_deg = _rotation_angle_deg(rot_c, rot_pred)
            if dr_deg > max_rot_res_deg or dt_mm > max_trans_res_mm:
                outliers.add(name)
    return outliers


def apply_same_ring_transfer_and_rewrite_images_txt(
    src_images_txt: Path,
    dst_images_txt: Path,
    init_cams: dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]],
    ref_cams: dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]],
    target_names: set[str],
    ring_by_name: dict[str, OrbitRingType],
    exclude_names: set[str] | None = None,
) -> int:
    """Transfer under-constrained cameras via rigid SE(3) fitted on constrained same-ring peers.

    Cross-take shifts between ARKit rings are nearly rigid within a single ring. Fitting (R_ring,
    t_ring) from init_cams to well-constrained ref_cams of the same ring places weak frames at
    their exact metric pose without rank-deficient BA drift.

    Args:
        src_images_txt: Input COLMAP images.txt file.
        dst_images_txt: Destination COLMAP images.txt file (may equal src_images_txt).
        init_cams: Initial ARKit prior extrinsics.
        ref_cams: Target-space extrinsics containing well-constrained peers.
        target_names: Camera filenames to overwrite with transferred poses.
        ring_by_name: Mapping image_name -> OrbitRingType.
        exclude_names: Optional extra camera names excluded from fitting references.

    Returns:
        Count of target cameras updated by same-ring rigid transfer.
    """
    if not target_names:
        return 0

    current_cams = read_colmap_images_txt(src_images_txt)
    excluded = target_names | (exclude_names or set())
    updated_poses: dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]] = {}

    target_rings = {
        ring_by_name[name] for name in target_names if name in ring_by_name and name in init_cams
    }
    for ring_t in target_rings:
        ref_names = [
            name
            for name, r_val in ring_by_name.items()
            if r_val == ring_t and name not in excluded and name in init_cams and name in ref_cams
        ]
        fit = _fit_same_ring_rigid_se3(
            init_cams=init_cams,
            ref_cams=ref_cams,
            ref_names=ref_names,
        )
        if fit is None:
            continue
        rot_ring, t_ring = fit

        for name in target_names:
            if ring_by_name.get(name) != ring_t:
                continue
            if name not in init_cams or name not in current_cams:
                continue
            img_id, _, _, cam_id = current_cams[name]
            _, rot_0, center_0, _ = init_cams[name]
            center_new = rot_ring @ center_0 + t_ring
            rot_new = rot_0 @ rot_ring.T
            updated_poses[name] = (img_id, rot_new, center_new, cam_id)

    if updated_poses:
        _write_colmap_images_txt_poses(
            src_images_txt=src_images_txt,
            dst_images_txt=dst_images_txt,
            poses_by_name=updated_poses,
        )
    return len(updated_poses)


def build_and_write_face_rois(
    dataset_dir: Path,
    sparse_zero_dir: Path,
    eye_level_frame_count: int,
) -> dict[str, float]:
    """Triangulate 58 3D facial landmarks from EYE_LEVEL BA poses and write face_rois.json.

    Also computes per-ring 58-landmark 3D->2D reprojection median errors to verify cross-ring
    geometric alignment.

    Args:
        dataset_dir: Dataset root directory.
        sparse_zero_dir: Final aligned COLMAP sparse/0 directory.
        eye_level_frame_count: Fallback EYE_LEVEL frame count if stage_a_summary.json is absent.

    Returns:
        Dictionary mapping metric names to per-ring median reprojection error in pixels.
    """
    cam_line = next(
        line.strip()
        for line in (sparse_zero_dir / "cameras.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    )
    cp = cam_line.split()
    width_px, height_px = int(cp[2]), int(cp[3])
    fx, fy, cx, cy = float(cp[4]), float(cp[5]), float(cp[6]), float(cp[7])
    k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    ba_cams = read_colmap_images_txt(sparse_zero_dir / "images.txt")

    ring_by_fid, yaw_by_fid, pitch_by_fid = _load_stage_a_ring_metadata(dataset_dir)

    # Load Vision detections from Stage A cache or run directly on frontal images
    detected_58: dict[int, NDArray[np.float64]] = {}
    detected_bbox: dict[int, tuple[float, float, float, float]] = {}
    anchors_path = dataset_dir / "head_rig_anchors.json"
    if anchors_path.is_file():
        anchors = HeadRigAnchorsDocument.model_validate_json(
            anchors_path.read_text(encoding="utf-8")
        )
        for fid_str, det in anchors.detections.items():
            fid_i = int(fid_str)
            arr = np.asarray(det.landmarks_58, dtype=np.float64)
            if arr.shape == (LANDMARK_COUNT, 2):
                detected_58[fid_i] = arr
            detected_bbox[fid_i] = (
                float(det.face_bbox_xyxy[0]),
                float(det.face_bbox_xyxy[1]),
                float(det.face_bbox_xyxy[2]),
                float(det.face_bbox_xyxy[3]),
            )

    def _frame_ring_yaw_pitch(
        fid: int, center_w: NDArray[np.float64]
    ) -> tuple[OrbitRingType, float, float]:
        if fid in ring_by_fid:
            return ring_by_fid[fid], yaw_by_fid[fid], pitch_by_fid[fid]
        c_arkit = center_w * np.array([1.0, -1.0, -1.0], dtype=np.float64)
        yw, pt = compute_orbit_yaw_pitch_deg(c_arkit)
        ring = (
            OrbitRingType.EYE_LEVEL
            if fid < eye_level_frame_count
            else (
                OrbitRingType.OVERHEAD
                if fid < int(1.6 * eye_level_frame_count)
                else OrbitRingType.LOW_ANGLE
            )
        )
        return ring, yw, pt

    if len(detected_58) < 4:
        probe_imgs: dict[int, Path] = {}
        for name, (_, _, center_w, _) in ba_cams.items():
            fid = int(name.split("_")[1].split(".")[0])
            _, yw, _ = _frame_ring_yaw_pitch(fid, center_w)
            if min(yw, 360.0 - yw) <= 60.0:
                p = dataset_dir / "images" / name
                if p.is_file():
                    probe_imgs[fid] = p
        analyses = _compile_and_run_vision_swift(probe_imgs, None)
        for fid, res in analyses.items():
            if res.landmarks_58 is not None:
                detected_58[fid] = res.landmarks_58
            if res.face_bbox_xyxy is not None:
                detected_bbox[fid] = res.face_bbox_xyxy

    # Triangulate 58 landmarks from frontal/oblique EYE_LEVEL BA views
    eye_tri_fids: list[int] = []
    for name in sorted(ba_cams):
        fid = int(name.split("_")[1].split(".")[0])
        if fid not in detected_58:
            continue
        ring_t, yw, _ = _frame_ring_yaw_pitch(fid, ba_cams[name][2])
        is_eye_front = (
            ring_t == OrbitRingType.EYE_LEVEL
            and min(yw, 360.0 - yw) <= LANDMARK_TRIANGULATE_MAX_YAW_DEG
        )
        if is_eye_front:
            eye_tri_fids.append(fid)
    if len(eye_tri_fids) < 3:
        eye_tri_fids = [
            int(name.split("_")[1].split(".")[0])
            for name in sorted(ba_cams)
            if int(name.split("_")[1].split(".")[0]) in detected_58
        ]

    obs_58: list[list[tuple[NDArray[np.float64], NDArray[np.float64], float]]] = [
        [] for _ in range(LANDMARK_COUNT)
    ]
    for fid in eye_tri_fids:
        img_name = f"frame_{fid:06d}.png"
        _, rot, center_w, _ = ba_cams[img_name]
        tvec = -rot @ center_w
        p_mat = k_mat @ np.hstack([rot, tvec[:, None]])
        _, yw, _ = _frame_ring_yaw_pitch(fid, center_w)
        yaw_dist = min(yw, 360.0 - yw)
        w_view = 1.0 / (1.0 + (yaw_dist / 22.0) ** 2)
        for j in range(LANDMARK_COUNT):
            obs_58[j].append((p_mat, detected_58[fid][j], w_view))

    landmarks_3d = _triangulate_huber_landmarks(obs_58)

    # Evaluate per-ring cross-ring 58-landmark 3D->2D reprojection median errors
    per_ring_errs: dict[OrbitRingType, list[float]] = {
        OrbitRingType.EYE_LEVEL: [],
        OrbitRingType.OVERHEAD: [],
        OrbitRingType.LOW_ANGLE: [],
    }

    face_rois_payload: dict[str, object] = {
        "landmarks_3d_colmap": [[float(c) for c in pt] for pt in landmarks_3d],
    }

    for name in sorted(ba_cams):
        fid = int(name.split("_")[1].split(".")[0])
        _, rot, center_w, _ = ba_cams[name]
        tvec = -rot @ center_w
        ring_t, yw, pt = _frame_ring_yaw_pitch(fid, center_w)

        pc = (rot @ landmarks_3d.T).T + tvec
        z_safe = np.where(np.abs(pc[:, 2]) > 1e-4, pc[:, 2], 1e-4)
        uv_proj = np.column_stack([fx * pc[:, 0] / z_safe + cx, fy * pc[:, 1] / z_safe + cy])

        if fid in detected_58 and min(yw, 360.0 - yw) <= LANDMARK_EVAL_MAX_YAW_DEG:
            med_e = float(np.median(np.linalg.norm(uv_proj - detected_58[fid], axis=1)))
            per_ring_errs[ring_t].append(med_e)

        # Build tightly fitted, bounds-clamped face_bbox_xyxy
        u_min, v_min = float(np.min(uv_proj[:, 0])), float(np.min(uv_proj[:, 1]))
        u_max, v_max = float(np.max(uv_proj[:, 0])), float(np.max(uv_proj[:, 1]))
        lm_w = max(20.0, u_max - u_min)
        lm_h = max(20.0, v_max - v_min)
        est_bbox = [
            u_min - 0.30 * lm_w,
            v_min - 0.42 * lm_h,
            u_max + 0.30 * lm_w,
            v_max + 0.40 * lm_h,
        ]
        if fid in detected_bbox:
            db = detected_bbox[fid]
            bbox = [
                min(est_bbox[0], db[0]),
                min(est_bbox[1], db[1]),
                max(est_bbox[2], db[2]),
                max(est_bbox[3], db[3]),
            ]
        else:
            bbox = est_bbox
        bbox_clamped = [
            float(np.clip(bbox[0], 0.0, float(width_px - 1))),
            float(np.clip(bbox[1], 0.0, float(height_px - 1))),
            float(np.clip(bbox[2], 0.0, float(width_px - 1))),
            float(np.clip(bbox[3], 0.0, float(height_px - 1))),
        ]

        entry = FrameFaceRoiEntry(
            ring_type=ring_t,
            yaw_deg=yw,
            pitch_deg=pt,
            face_bbox_xyxy=bbox_clamped,
            landmarks_2d=[[float(u), float(v)] for u, v in uv_proj],
        )
        face_rois_payload[name] = entry.model_dump()

    (dataset_dir / "face_rois.json").write_text(
        json.dumps(face_rois_payload, indent=2) + "\n", encoding="utf-8"
    )

    sift_cross_ring_errs = compute_cross_ring_sift_reproj_median(
        sparse_zero_dir=sparse_zero_dir,
        ring_by_fid=ring_by_fid,
        ba_cams=ba_cams,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
    )

    metrics = {
        "eye_level_landmark_median_px": (
            float(np.median(per_ring_errs[OrbitRingType.EYE_LEVEL]))
            if per_ring_errs[OrbitRingType.EYE_LEVEL]
            else 0.0
        ),
        "overhead_landmark_median_px": (
            float(np.median(per_ring_errs[OrbitRingType.OVERHEAD]))
            if per_ring_errs[OrbitRingType.OVERHEAD]
            else 0.0
        ),
        "low_angle_landmark_median_px": (
            float(np.median(per_ring_errs[OrbitRingType.LOW_ANGLE]))
            if per_ring_errs[OrbitRingType.LOW_ANGLE]
            else 0.0
        ),
        "overhead_sift_cross_ring_median_px": sift_cross_ring_errs[OrbitRingType.OVERHEAD],
        "low_angle_sift_cross_ring_median_px": sift_cross_ring_errs[OrbitRingType.LOW_ANGLE],
    }
    (dataset_dir / "face_rois_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


def _run_colmap_model_converter(
    colmap_bin: Path,
    input_path: Path,
    output_path: Path,
    output_type: str,
) -> None:
    """Convert a COLMAP sparse model between BIN and TXT formats."""
    output_path.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            str(colmap_bin),
            "model_converter",
            "--input_path",
            str(input_path),
            "--output_path",
            str(output_path),
            "--output_type",
            output_type,
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def _run_colmap_point_triangulator(
    colmap_bin: Path,
    db_path: Path,
    image_path: Path,
    input_path: Path,
    output_path: Path,
    max_reproj_error_px: float,
) -> None:
    """Run COLMAP point_triangulator cleanly on fixed input camera poses."""
    subprocess.run(
        [
            str(colmap_bin),
            "point_triangulator",
            "--database_path",
            str(db_path),
            "--image_path",
            str(image_path),
            "--input_path",
            str(input_path),
            "--output_path",
            str(output_path),
            "--clear_points",
            "1",
            "--Mapper.tri_ignore_two_view_tracks",
            "0",
            "--Mapper.filter_max_reproj_error",
            str(max_reproj_error_px),
            "--Mapper.tri_complete_max_reproj_error",
            str(max_reproj_error_px),
            "--Mapper.tri_merge_max_reproj_error",
            str(max_reproj_error_px),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def _run_colmap_point_filtering(
    colmap_bin: Path,
    input_path: Path,
    output_path: Path,
    min_track_len: int,
    max_reproj_error_px: float,
    min_tri_angle_deg: float,
) -> None:
    """Run COLMAP point_filtering with track length, reprojection error, and tri angle gates."""
    subprocess.run(
        [
            str(colmap_bin),
            "point_filtering",
            "--input_path",
            str(input_path),
            "--output_path",
            str(output_path),
            "--min_track_len",
            str(min_track_len),
            "--max_reproj_error",
            str(max_reproj_error_px),
            "--min_tri_angle",
            str(min_tri_angle_deg),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def _run_colmap_bundle_adjuster(
    colmap_bin: Path,
    input_path: Path,
    output_path: Path,
) -> None:
    """Run unconstrained Ceres Global BA with fixed calibrated single-camera intrinsics."""
    subprocess.run(
        [
            str(colmap_bin),
            "bundle_adjuster",
            "--input_path",
            str(input_path),
            "--output_path",
            str(output_path),
            "--BundleAdjustment.refine_focal_length",
            "0",
            "--BundleAdjustment.refine_principal_point",
            "0",
            "--BundleAdjustment.refine_extra_params",
            "0",
            "--BundleAdjustmentCeres.max_num_iterations",
            str(BA_MAX_NUM_ITERATIONS),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def _build_colmap_database_and_init_cams(
    dataset_dir: Path,
    db_path: Path,
    sparse_init: Path,
    colmap_bin: Path,
    vocab_tree_path: Path,
    eye_level_frame_count: int,
) -> tuple[
    dict[str, tuple[int, NDArray[np.float64], NDArray[np.float64], str]],
    dict[str, OrbitRingType],
    int,
]:
    """Run Steps C1-C3: masked SIFT extraction, sparse_init ID sync, and view-cone matching."""
    if db_path.exists():
        db_path.unlink()

    # Step C1: Masked high-sensitivity SIFT extraction with shared single PINHOLE camera
    subprocess.run(
        [
            str(colmap_bin),
            "feature_extractor",
            "--database_path",
            str(db_path),
            "--image_path",
            str(dataset_dir / "images"),
            "--ImageReader.mask_path",
            str(dataset_dir / "colmap_masks"),
            "--ImageReader.camera_model",
            CameraModelType.PINHOLE.value,
            "--ImageReader.single_camera",
            "1",
            "--FeatureExtraction.use_gpu",
            "0",
            "--FeatureExtraction.max_image_size",
            str(SIFT_MAX_IMAGE_SIZE),
            "--SiftExtraction.first_octave",
            str(SIFT_FIRST_OCTAVE),
            "--SiftExtraction.peak_threshold",
            str(SIFT_PEAK_THRESHOLD),
            "--SiftExtraction.max_num_features",
            str(SIFT_MAX_NUM_FEATURES),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    # Step C2: Synchronize sparse_init/{cameras.txt, images.txt} with database.db image IDs
    cam_line = next(
        line.strip()
        for line in (sparse_init / "cameras.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    )
    cam_parts = cam_line.split()
    cam_w, cam_h = int(cam_parts[2]), int(cam_parts[3])
    fx, fy, cx, cy = (
        float(cam_parts[4]),
        float(cam_parts[5]),
        float(cam_parts[6]),
        float(cam_parts[7]),
    )
    params_blob = struct.pack("<4d", fx, fy, cx, cy)

    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "UPDATE cameras SET width = ?, height = ?, params = ?, prior_focal_length = 1",
        (cam_w, cam_h, params_blob),
    )
    conn.commit()
    db_images = {
        str(name): int(img_id)
        for img_id, name in conn.execute("SELECT image_id, name FROM images").fetchall()
    }
    conn.close()

    src_img_lines = [
        line.strip()
        for line in (sparse_init / "images.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#") and line.strip().endswith(".png")
    ]
    n_input_frames = len(src_img_lines)
    synced_img_lines = ["# Image list with two lines of data per image:"]
    for line in src_img_lines:
        parts = line.split()
        name = parts[9]
        db_id = db_images[name]
        q_t = " ".join(parts[1:8])
        synced_img_lines.append(f"{db_id} {q_t} 1 {name}")
        synced_img_lines.append("")
    (sparse_init / "images.txt").write_text("\n".join(synced_img_lines) + "\n", encoding="utf-8")
    (sparse_init / "points3D.txt").write_text("# 3D point list\n", encoding="utf-8")

    # Step C3: Viewing-Cone Head-Locked Matching (Sequential + VocabTree + Targeted Bridge)
    init_cams = read_colmap_images_txt(sparse_init / "images.txt")
    ring_by_fid, _, _ = _load_stage_a_ring_metadata(dataset_dir)
    ring_by_name = _build_ring_by_name(
        init_cams.keys(),
        ring_by_fid=ring_by_fid,
        eye_level_frame_count=eye_level_frame_count,
    )
    subprocess.run(
        [
            str(colmap_bin),
            "sequential_matcher",
            "--database_path",
            str(db_path),
            "--FeatureMatching.use_gpu",
            "0",
            "--SequentialMatching.overlap",
            str(SEQUENTIAL_MATCH_OVERLAP),
            "--SequentialMatching.loop_detection",
            "1",
            "--SequentialMatching.loop_detection_period",
            str(SEQUENTIAL_LOOP_PERIOD),
            "--SequentialMatching.loop_detection_num_images",
            str(SEQUENTIAL_LOOP_NUM_IMAGES),
            "--SequentialMatching.vocab_tree_path",
            str(vocab_tree_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            str(colmap_bin),
            "vocab_tree_matcher",
            "--database_path",
            str(db_path),
            "--FeatureMatching.use_gpu",
            "0",
            "--VocabTreeMatching.num_images",
            str(VOCAB_TREE_NUM_IMAGES),
            "--VocabTreeMatching.vocab_tree_path",
            str(vocab_tree_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    prune_cross_head_matches_by_view_cone(
        db_path=db_path,
        init_cams=init_cams,
        max_view_angle_deg=MAX_MATCH_VIEW_ANGLE_DEG,
    )
    bridge_pairs = build_cross_ring_bridge_pairs(
        db_path=db_path,
        init_cams=init_cams,
        ring_by_name=ring_by_name,
    )
    if bridge_pairs:
        clear_pair_match_records(db_path=db_path, pairs=bridge_pairs)
        bridge_pairs_path = dataset_dir / "bridge_pairs.txt"
        bridge_pairs_path.write_text(
            "\n".join(f"{name_a} {name_b}" for name_a, name_b in bridge_pairs) + "\n",
            encoding="utf-8",
        )
        try:
            subprocess.run(
                [
                    str(colmap_bin),
                    "matches_importer",
                    "--database_path",
                    str(db_path),
                    "--match_list_path",
                    str(bridge_pairs_path),
                    "--match_type",
                    "pairs",
                    "--FeatureMatching.use_gpu",
                    "0",
                    "--FeatureMatching.guided_matching",
                    "1",
                    "--SiftMatching.max_ratio",
                    str(BRIDGE_SIFT_MAX_RATIO),
                    "--TwoViewGeometry.min_num_inliers",
                    str(BRIDGE_MIN_INLIERS),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        finally:
            bridge_pairs_path.unlink(missing_ok=True)
        prune_cross_head_matches_by_view_cone(
            db_path=db_path,
            init_cams=init_cams,
            max_view_angle_deg=MAX_MATCH_VIEW_ANGLE_DEG,
        )
    return init_cams, ring_by_name, n_input_frames


def run_stage_c_colmap_ba(
    dataset_dir: Path,
    colmap_bin: Path,
    vocab_tree_path: Path,
    eye_level_frame_count: int = 120,
    warp_face_images_after_ba: bool = False,
    reuse_existing_database: bool = False,
) -> StageCColmapBaSummary:
    """Execute Stage C: Masked High-Sensitivity SIFT, Matching, Unconstrained BA & Umeyama.

    Strictly forbids 2D image warping, ARKit clamp constraints, and post-Umeyama re-triangulation.
    Transforms BOTH camera extrinsics and 3D points analytically under 7-DoF Umeyama alignment
    from EYE_LEVEL COLMAP cameras onto centered ARKit EYE_LEVEL coordinates.

    Args:
        dataset_dir: Dataset directory prepared by Stage A & Stage B.
        colmap_bin: Path to native COLMAP 4.2.1 binary.
        vocab_tree_path: Path to vocab_tree_faiss_flickr100K_words256K.bin.
        eye_level_frame_count: Number of frames in EYE_LEVEL_ORBIT used as metric gauge reference.
        warp_face_images_after_ba: Retained for signature compatibility; 2D warping is disabled.
        reuse_existing_database: Reuse prebuilt database.db + sparse_init and re-run Steps C4-C7.

    Returns:
        StageCColmapBaSummary with point counts, sub-pixel reprojection error, and Umeyama metrics.
    """
    _ = warp_face_images_after_ba
    if not colmap_bin.is_file():
        msg = f"COLMAP binary not found at {colmap_bin}"
        raise FileNotFoundError(msg)
    if not vocab_tree_path.is_file():
        msg = f"Vocabulary tree not found at {vocab_tree_path}"
        raise FileNotFoundError(msg)

    db_path = dataset_dir / "database.db"
    sparse_init = dataset_dir / "sparse_init"
    sparse_tri = dataset_dir / "sparse_tri"
    sparse_tri_txt = dataset_dir / "sparse_tri_txt"
    sparse_preflt_pass1 = dataset_dir / "sparse_preflt_pass1"
    sparse_preflt_pass1_txt = dataset_dir / "sparse_preflt_pass1_txt"
    sparse_preflt_pass1_san = dataset_dir / "sparse_preflt_pass1_san"
    sparse_preflt_pass1_bin = dataset_dir / "sparse_preflt_pass1_bin"
    sparse_ba1 = dataset_dir / "sparse_ba"
    sparse_ba1_txt = dataset_dir / "sparse_ba1_txt"
    sparse_ba1_warm = dataset_dir / "sparse_ba1_warm"
    sparse_tri_pass2 = dataset_dir / "sparse_tri_pass2"
    sparse_filtered = dataset_dir / "sparse_filtered"
    sparse_filtered_txt = dataset_dir / "sparse_filtered_txt"
    sparse_filtered_san = dataset_dir / "sparse_filtered_san"
    sparse_filtered_bin = dataset_dir / "sparse_filtered_bin"
    sparse_ba_final = dataset_dir / "sparse_final_bin"
    sparse_aligned_txt = dataset_dir / "sparse_aligned_txt"
    sparse_zero = dataset_dir / "sparse/0"
    for d in (
        sparse_tri,
        sparse_tri_txt,
        sparse_preflt_pass1,
        sparse_preflt_pass1_txt,
        sparse_preflt_pass1_san,
        sparse_preflt_pass1_bin,
        sparse_ba1,
        sparse_ba1_txt,
        sparse_ba1_warm,
        sparse_tri_pass2,
        sparse_filtered,
        sparse_filtered_txt,
        sparse_filtered_san,
        sparse_filtered_bin,
        sparse_ba_final,
        sparse_aligned_txt,
        sparse_zero,
    ):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    can_reuse_db = (
        reuse_existing_database
        and db_path.is_file()
        and (sparse_init / "cameras.txt").is_file()
        and (sparse_init / "images.txt").is_file()
    )
    if can_reuse_db:
        init_cams = read_colmap_images_txt(sparse_init / "images.txt")
        ring_by_fid, _, _ = _load_stage_a_ring_metadata(dataset_dir)
        ring_by_name = _build_ring_by_name(
            init_cams.keys(),
            ring_by_fid=ring_by_fid,
            eye_level_frame_count=eye_level_frame_count,
        )
        n_input_frames = len(init_cams)
    else:
        init_cams, ring_by_name, n_input_frames = _build_colmap_database_and_init_cams(
            dataset_dir=dataset_dir,
            db_path=db_path,
            sparse_init=sparse_init,
            colmap_bin=colmap_bin,
            vocab_tree_path=vocab_tree_path,
            eye_level_frame_count=eye_level_frame_count,
        )

    # Step C4: Pass 1 Point Triangulation + Rank-Deficient Sanitization + Unconstrained BA1
    _run_colmap_point_triangulator(
        colmap_bin=colmap_bin,
        db_path=db_path,
        image_path=dataset_dir / "images",
        input_path=sparse_init,
        output_path=sparse_tri,
        max_reproj_error_px=PASS1_TRI_MAX_REPROJ_ERROR_PX,
    )
    _run_colmap_model_converter(
        colmap_bin=colmap_bin,
        input_path=sparse_tri,
        output_path=sparse_tri_txt,
        output_type="TXT",
    )
    pts_before, err_before = parse_colmap_points3d_stats(sparse_tri_txt / "points3D.txt")

    _run_colmap_point_filtering(
        colmap_bin=colmap_bin,
        input_path=sparse_tri,
        output_path=sparse_preflt_pass1,
        min_track_len=PASS1_MIN_TRACK_LEN,
        max_reproj_error_px=PASS1_TRI_MAX_REPROJ_ERROR_PX,
        min_tri_angle_deg=PASS1_MIN_TRI_ANGLE_DEG,
    )
    _run_colmap_model_converter(
        colmap_bin=colmap_bin,
        input_path=sparse_preflt_pass1,
        output_path=sparse_preflt_pass1_txt,
        output_type="TXT",
    )
    bad_pass1_names = sanitize_underconstrained_colmap_model(
        src_txt_dir=sparse_preflt_pass1_txt,
        dst_txt_dir=sparse_preflt_pass1_san,
        reset_cams=init_cams,
        min_obs=MIN_OBS_FOR_FREE_BA,
    )
    _run_colmap_model_converter(
        colmap_bin=colmap_bin,
        input_path=sparse_preflt_pass1_san,
        output_path=sparse_preflt_pass1_bin,
        output_type="BIN",
    )
    _run_colmap_bundle_adjuster(
        colmap_bin=colmap_bin,
        input_path=sparse_preflt_pass1_bin,
        output_path=sparse_ba1,
    )

    # Step C5: Warm-Start Same-Ring Cameras -> Pass 2 Dense Triangulation -> Filter -> Final BA
    _run_colmap_model_converter(
        colmap_bin=colmap_bin,
        input_path=sparse_ba1,
        output_path=sparse_ba1_txt,
        output_type="TXT",
    )
    ba1_cams = read_colmap_images_txt(sparse_ba1_txt / "images.txt")
    outlier_ba1_names = detect_same_ring_pose_outliers(
        init_cams=init_cams,
        cand_cams=ba1_cams,
        ring_by_name=ring_by_name,
        exclude_names=bad_pass1_names,
    )
    warm_target_names = bad_pass1_names | outlier_ba1_names
    if warm_target_names:
        apply_same_ring_transfer_and_rewrite_images_txt(
            src_images_txt=sparse_ba1_txt / "images.txt",
            dst_images_txt=sparse_ba1_txt / "images.txt",
            init_cams=init_cams,
            ref_cams=ba1_cams,
            target_names=warm_target_names,
            ring_by_name=ring_by_name,
        )
    warm_cams = read_colmap_images_txt(sparse_ba1_txt / "images.txt")
    _run_colmap_model_converter(
        colmap_bin=colmap_bin,
        input_path=sparse_ba1_txt,
        output_path=sparse_ba1_warm,
        output_type="BIN",
    )
    _run_colmap_point_triangulator(
        colmap_bin=colmap_bin,
        db_path=db_path,
        image_path=dataset_dir / "images",
        input_path=sparse_ba1_warm,
        output_path=sparse_tri_pass2,
        max_reproj_error_px=PASS2_TRI_MAX_REPROJ_ERROR_PX,
    )
    _run_colmap_point_filtering(
        colmap_bin=colmap_bin,
        input_path=sparse_tri_pass2,
        output_path=sparse_filtered,
        min_track_len=2,
        max_reproj_error_px=FILTER_MAX_REPROJ_ERROR_PX,
        min_tri_angle_deg=FILTER_MIN_TRI_ANGLE_DEG,
    )
    _run_colmap_model_converter(
        colmap_bin=colmap_bin,
        input_path=sparse_filtered,
        output_path=sparse_filtered_txt,
        output_type="TXT",
    )
    bad_pass2_names = sanitize_underconstrained_colmap_model(
        src_txt_dir=sparse_filtered_txt,
        dst_txt_dir=sparse_filtered_san,
        reset_cams=warm_cams,
        min_obs=MIN_OBS_FOR_FREE_BA,
    )
    _run_colmap_model_converter(
        colmap_bin=colmap_bin,
        input_path=sparse_filtered_san,
        output_path=sparse_filtered_bin,
        output_type="BIN",
    )
    _run_colmap_bundle_adjuster(
        colmap_bin=colmap_bin,
        input_path=sparse_filtered_bin,
        output_path=sparse_ba_final,
    )
    _run_colmap_model_converter(
        colmap_bin=colmap_bin,
        input_path=sparse_ba_final,
        output_path=sparse_aligned_txt,
        output_type="TXT",
    )

    # Step C6: Analytical 7-DoF Umeyama Alignment + Final Same-Ring Transfer for Weak Views
    ba_cams = read_colmap_images_txt(sparse_aligned_txt / "images.txt")
    for _ in range(2):
        outlier_ba2_names = detect_same_ring_pose_outliers(
            init_cams=init_cams,
            cand_cams=ba_cams,
            ring_by_name=ring_by_name,
            exclude_names=bad_pass2_names,
        )
        if not outlier_ba2_names:
            break
        for tmp_dir in (
            sparse_filtered_san,
            sparse_filtered_bin,
            sparse_ba_final,
            sparse_aligned_txt,
        ):
            shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(parents=True, exist_ok=True)
        bad_pass2_names = sanitize_underconstrained_colmap_model(
            src_txt_dir=sparse_filtered_txt,
            dst_txt_dir=sparse_filtered_san,
            reset_cams=warm_cams,
            min_obs=MIN_OBS_FOR_FREE_BA,
            force_reset_names=bad_pass2_names | outlier_ba2_names,
        )
        _run_colmap_model_converter(
            colmap_bin=colmap_bin,
            input_path=sparse_filtered_san,
            output_path=sparse_filtered_bin,
            output_type="BIN",
        )
        _run_colmap_bundle_adjuster(
            colmap_bin=colmap_bin,
            input_path=sparse_filtered_bin,
            output_path=sparse_ba_final,
        )
        _run_colmap_model_converter(
            colmap_bin=colmap_bin,
            input_path=sparse_ba_final,
            output_path=sparse_aligned_txt,
            output_type="TXT",
        )
        ba_cams = read_colmap_images_txt(sparse_aligned_txt / "images.txt")

    eye_names = [
        f"frame_{i:06d}.png"
        for i in range(eye_level_frame_count)
        if f"frame_{i:06d}.png" in ba_cams
        and f"frame_{i:06d}.png" in init_cams
        and f"frame_{i:06d}.png" not in bad_pass2_names
    ]
    if len(eye_names) < 4:
        eye_names = [
            n for n in sorted(ba_cams.keys()) if n in init_cams and n not in bad_pass2_names
        ]
    if len(eye_names) < 4:
        eye_names = [n for n in sorted(ba_cams.keys()) if n in init_cams]

    src_pts = np.array([ba_cams[n][2] for n in eye_names], dtype=np.float64)
    dst_pts = np.array([init_cams[n][2] for n in eye_names], dtype=np.float64)
    scale_align, rot_align, t_align = umeyama_similarity_alignment(src_pts, dst_pts)

    for bin_file in sparse_zero.glob("*.bin"):
        bin_file.unlink()
    (sparse_zero / "cameras.txt").write_text(
        (sparse_aligned_txt / "cameras.txt").read_text(encoding="utf-8"), encoding="utf-8"
    )
    med_dt_mm, med_dr_deg = _rewrite_colmap_images_txt_with_umeyama(
        src_images_txt=sparse_aligned_txt / "images.txt",
        dst_images_txt=sparse_zero / "images.txt",
        init_cams=init_cams,
        ba_cams=ba_cams,
        scale_align=scale_align,
        rot_align=rot_align,
        t_align=t_align,
    )
    if bad_pass2_names:
        zero_cams = read_colmap_images_txt(sparse_zero / "images.txt")
        apply_same_ring_transfer_and_rewrite_images_txt(
            src_images_txt=sparse_zero / "images.txt",
            dst_images_txt=sparse_zero / "images.txt",
            init_cams=init_cams,
            ref_cams=zero_cams,
            target_names=bad_pass2_names,
            ring_by_name=ring_by_name,
        )
        final_zero_cams = read_colmap_images_txt(sparse_zero / "images.txt")
        med_dt_mm, med_dr_deg = _compute_pose_step_medians(
            init_cams=init_cams, final_cams=final_zero_cams
        )

    pts_after, err_after = transform_colmap_points3d_txt(
        src_points3d_txt=sparse_aligned_txt / "points3D.txt",
        dst_points3d_txt=sparse_zero / "points3D.txt",
        scale_align=scale_align,
        rot_align=rot_align,
        t_align=t_align,
    )
    # Write synchronized COLMAP binary files in sparse/0 alongside TXT files
    _run_colmap_model_converter(
        colmap_bin=colmap_bin,
        input_path=sparse_zero,
        output_path=sparse_zero,
        output_type="BIN",
    )

    # Step C7: Triangulate 58 3D facial landmarks & write face_rois.json + cross-ring gate metrics
    build_and_write_face_rois(
        dataset_dir=dataset_dir,
        sparse_zero_dir=sparse_zero,
        eye_level_frame_count=eye_level_frame_count,
    )

    status = (
        PoseValidationStatus.VALIDATED
        if err_after <= MAX_ALLOWED_REPROJ_ERROR_PX
        and len(ba_cams) >= max(1, int(0.98 * n_input_frames))
        else PoseValidationStatus.FALLBACK_TO_PRIOR
    )

    summary = StageCColmapBaSummary(
        dataset_dir=str(dataset_dir),
        camera_model=CameraModelType.PINHOLE,
        registered_frames=len(ba_cams),
        total_input_frames=n_input_frames,
        loop_detection_enabled=True,
        triangulated_points_before_ba=pts_before,
        triangulated_points_after_ba=pts_after,
        mean_reprojection_error_before_px=err_before,
        mean_reprojection_error_after_px=err_after,
        umeyama_scale_factor=scale_align,
        median_camera_translation_step_mm=med_dt_mm,
        median_camera_rotation_step_deg=med_dr_deg,
        validation_status=status,
    )
    (dataset_dir / "stage_c_summary.json").write_text(
        summary.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return summary
