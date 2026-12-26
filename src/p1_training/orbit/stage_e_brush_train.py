"""Stage E: OOOBrush 3DGS Training, 207-View Visual Hull Pruning & Single-File PLY Export."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from p1_training.orbit.coordinate_transforms import colmap_qvec_to_rotmat
from p1_training.orbit.enums import OrbitRingType
from p1_training.orbit.schemas import BrushTrainingConfig, StageEBrushTrainSummary

SH_C0_COEFF: float = 0.28209479177387814
NECK_Z_OFFSET_ARKIT_M: float = -0.085
FACE_CORE_RADIUS_M: float = 0.140
FACE_CORE_Z_MIN_M: float = -0.020
FACE_CORE_MIN_VH_RATIO: float = 0.70
BACK_HAIR_MIN_VH_RATIO: float = 0.72
LOWER_BUST_MIN_VH_RATIO: float = 0.70
UPPER_BUST_MIN_VH_RATIO: float = 0.88
HEAD_OUTER_ALL_VH_RATIO: float = 0.84
TORSO_SCALE_LIMIT_M: float = 0.0040
BUST_BOTTOM_BACK_M: float = -0.210
BUST_BOTTOM_FRONT_M: float = -0.225
BUST_BOTTOM_FADE_BAND_M: float = 0.010
BUST_BACK_Z_MIN_M: float = -0.275
BUST_RADIAL_TORSO_MAX_M: float = 0.242
BACK_SPECK_Z_MAX_M: float = -0.115
OUTLIER_VOXEL_SIZE_M: float = 0.015
OUTLIER_MIN_NBR_COUNT: int = 19
MIN_EXPORT_ALPHA: float = 0.015
FRONTAL_NECK_TAN_LIMIT: float = 0.35
NECK_SURFACE_SCALE_M: float = 0.0030
NECK_SURFACE_OPACITY: float = 0.88


def parse_binary_ply(ply_path: Path) -> tuple[str, list[str], NDArray[np.float32]]:
    """Parse binary_little_endian 3DGS PLY file into (header_str, property_names, vertex_array)."""
    raw_bytes = ply_path.read_bytes()
    marker = b"end_header\n"
    if marker not in raw_bytes:
        marker = b"end_header\r\n"
    end_idx = raw_bytes.index(marker) + len(marker)
    header_str = raw_bytes[:end_idx].decode("utf-8", errors="strict")
    props = [
        line.strip().split()[-1]
        for line in header_str.splitlines()
        if line.strip().startswith("property float")
    ]
    n_props = len(props)
    if n_props == 0:
        msg = f"No float properties found in PLY header of {ply_path}"
        raise ValueError(msg)
    verts = np.frombuffer(raw_bytes, dtype="<f4", offset=end_idx).reshape(-1, n_props).copy()
    return header_str, props, verts


def write_binary_ply(output_path: Path, header_str: str, verts: NDArray[np.float32]) -> None:
    """Write a filtered (M, P) float32 vertex array back to a binary_little_endian PLY file."""
    out_lines: list[str] = []
    replaced = False
    for line in header_str.splitlines():
        if not replaced and line.strip().startswith("element vertex "):
            out_lines.append(f"element vertex {len(verts)}")
            replaced = True
        else:
            out_lines.append(line)
    new_header = "\n".join(out_lines) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(
        new_header.encode("utf-8") + np.ascontiguousarray(verts, dtype="<f4").tobytes()
    )


def _load_colmap_cameras_e(
    cameras_txt: Path,
) -> dict[int, tuple[int, int, float, float, float, float]]:
    """Parse COLMAP camera intrinsics keyed by camera_id."""
    cameras: dict[int, tuple[int, int, float, float, float, float]] = {}
    for line in cameras_txt.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        p = s.split()
        cam_id = int(p[0])
        model = p[1]
        w, h = int(p[2]), int(p[3])
        if model in ("PINHOLE", "OPENCV"):
            fx, fy, cx, cy = float(p[4]), float(p[5]), float(p[6]), float(p[7])
        elif model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            f = float(p[4])
            fx, fy, cx, cy = f, f, float(p[5]), float(p[6])
        else:
            msg = f"Unsupported COLMAP camera model '{model}' in {cameras_txt}"
            raise ValueError(msg)
        cameras[cam_id] = (w, h, fx, fy, cx, cy)
    return cameras


def _load_eye_level_and_head_center(
    dataset_dir: Path,
    xyz_arkit: NDArray[np.float64],
) -> tuple[
    set[str],
    NDArray[np.float64],
    bool,
    NDArray[np.float64],
    NDArray[np.float64],
    float,
]:
    """Load EYE_LEVEL_ORBIT names, dynamic ARKit head center, and anatomical (ex, ez, yaw_rad)."""
    eye_names: set[str] = set()
    landmarks_col: list[list[float]] = []

    roi_path = dataset_dir / "face_rois.json"
    if roi_path.is_file():
        raw_obj: object = json.loads(roi_path.read_text(encoding="utf-8"))
        if isinstance(raw_obj, dict):
            lms_obj = raw_obj.get("landmarks_3d_colmap")
            if isinstance(lms_obj, list):
                for pt in lms_obj:
                    if (
                        isinstance(pt, list)
                        and len(pt) == 3
                        and all(isinstance(v, (int, float)) for v in pt)
                    ):
                        landmarks_col.append([float(pt[0]), float(pt[1]), float(pt[2])])

            nested = raw_obj.get("frames")
            items = (
                list(nested.items())
                if isinstance(nested, dict)
                else [
                    (k, v) for k, v in raw_obj.items() if isinstance(k, str) and k.endswith(".png")
                ]
            )
            for fname, entry in items:
                if (
                    isinstance(fname, str)
                    and isinstance(entry, dict)
                    and entry.get("ring_type") == OrbitRingType.EYE_LEVEL.value
                ):
                    eye_names.add(fname)

    if not eye_names:
        summary_path = dataset_dir / "stage_a_summary.json"
        if summary_path.is_file():
            sum_obj: object = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(sum_obj, dict):
                kf_obj = sum_obj.get("keyframes")
                if isinstance(kf_obj, list):
                    for item in kf_obj:
                        if not isinstance(item, dict):
                            continue
                        ring = item.get("ring_type")
                        name = item.get("image_name")
                        if ring == OrbitRingType.EYE_LEVEL.value and isinstance(name, str):
                            eye_names.add(name)

    ex = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    yaw_offset_rad = 0.0

    has_landmarks = len(landmarks_col) > 0
    if landmarks_col:
        lm_col_arr = np.asarray(landmarks_col, dtype=np.float64)
        lm_up = lm_col_arr * np.array([1.0, -1.0, -1.0], dtype=np.float64)
        center_arkit = lm_up.mean(axis=0)
        if len(lm_up) >= 30:
            left_eye = lm_up[12:18].mean(axis=0)
            right_eye = lm_up[18:24].mean(axis=0)
            nose_tip = lm_up[24:30].mean(axis=0)
            eye_mid = 0.5 * (left_eye + right_eye)
            v_lr = right_eye - left_eye
            horiz_norm = float(np.hypot(v_lr[0], v_lr[2]))
            if horiz_norm > 1e-6:
                ex = np.array([v_lr[0] / horiz_norm, 0.0, v_lr[2] / horiz_norm], dtype=np.float64)
                ez = np.array([-ex[2], 0.0, ex[0]], dtype=np.float64)
                if float(np.dot(ez, nose_tip - eye_mid)) < 0.0:
                    ex = -ex
                    ez = -ez
                yaw_offset_rad = float(math.atan2(ez[0], ez[2]))
    elif len(xyz_arkit) > 0:
        center_arkit = np.median(xyz_arkit, axis=0)
    else:
        center_arkit = np.zeros(3, dtype=np.float64)
    return eye_names, center_arkit, has_landmarks, ex, ez, yaw_offset_rad


def _compute_multiview_visual_hull(
    dataset_dir: Path,
    xyz_col: NDArray[np.float64],
    eye_names: set[str],
    center_arkit: NDArray[np.float64],
    ex: NDArray[np.float64] | None = None,
    ez: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute (vh5_eye, vh3_all, vh3_side) silhouette consensus ratios per splat."""
    n_pts = len(xyz_col)
    sparse_zero = dataset_dir / "sparse/0"
    cameras = _load_colmap_cameras_e(sparse_zero / "cameras.txt")
    axis_x = ex if ex is not None else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    axis_z = ez if ez is not None else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    vis_eye = np.zeros(n_pts, dtype=np.int32)
    in5_eye = np.zeros(n_pts, dtype=np.int32)
    vis_all = np.zeros(n_pts, dtype=np.int32)
    in3_all = np.zeros(n_pts, dtype=np.int32)
    vis_side = np.zeros(n_pts, dtype=np.int32)
    in3_side = np.zeros(n_pts, dtype=np.int32)

    kernel_5 = np.ones((5, 5), dtype=np.uint8)
    kernel_3 = np.ones((3, 3), dtype=np.uint8)
    mask_cache_5: dict[Path, NDArray[np.bool_]] = {}
    mask_cache_3: dict[Path, NDArray[np.bool_]] = {}
    arkit_sign = np.array([1.0, -1.0, -1.0], dtype=np.float64)

    for line in (sparse_zero / "images.txt").read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or not s.endswith(".png"):
            continue
        p = s.split()
        img_name = p[9]
        cam_id = int(p[8])
        if cam_id not in cameras:
            continue
        width_px, height_px, fx, fy, cx, cy = cameras[cam_id]

        stem_suffix = Path(img_name).stem.removeprefix("frame_")
        mask_file = dataset_dir / f"masks/mask_{stem_suffix}.png"
        if not mask_file.is_file():
            continue

        if mask_file not in mask_cache_5:
            msk_raw = np.asarray(Image.open(mask_file).convert("L"), dtype=np.uint8)
            fg = (msk_raw > 127).astype(np.uint8)
            mask_cache_5[mask_file] = cv2.dilate(fg, kernel_5, iterations=1) > 0
            mask_cache_3[mask_file] = cv2.dilate(fg, kernel_3, iterations=1) > 0

        qw, qx, qy, qz = (float(x) for x in p[1:5])
        tvec = np.array([float(x) for x in p[5:8]], dtype=np.float64)
        rot = colmap_qvec_to_rotmat(qw, qx, qy, qz)
        cam_rel = ((-rot.T @ tvec) * arkit_sign) - center_arkit
        cam_dx = float(np.dot(cam_rel, axis_x))
        cam_dz = float(np.dot(cam_rel, axis_z))
        is_side_cam = abs(cam_dx) > 1.3 * abs(cam_dz)

        pc = (xyz_col @ rot.T) + tvec
        u = np.rint(fx * pc[:, 0] / np.maximum(pc[:, 2], 1e-4) + cx).astype(np.int32)
        v = np.rint(fy * pc[:, 1] / np.maximum(pc[:, 2], 1e-4) + cy).astype(np.int32)
        valid = (pc[:, 2] > 0.15) & (u >= 0) & (u < width_px) & (v >= 0) & (v < height_px)
        v_ids = np.where(valid)[0]
        if len(v_ids) == 0:
            continue

        in_3 = mask_cache_3[mask_file][v[v_ids], u[v_ids]].astype(np.int32)
        vis_all[v_ids] += 1
        in3_all[v_ids] += in_3

        if not eye_names or img_name in eye_names:
            in_5 = mask_cache_5[mask_file][v[v_ids], u[v_ids]].astype(np.int32)
            vis_eye[v_ids] += 1
            in5_eye[v_ids] += in_5
            if is_side_cam:
                vis_side[v_ids] += 1
                in3_side[v_ids] += in_3

    vh5_eye = np.where(vis_eye > 0, in5_eye / np.maximum(vis_eye, 1), 1.0)
    vh3_all = np.where(vis_all > 0, in3_all / np.maximum(vis_all, 1), 1.0)
    vh3_side = np.where(vis_side > 0, in3_side / np.maximum(vis_side, 1), 1.0)
    return vh5_eye, vh3_all, vh3_side


def _restore_and_seal_anterior_neck(
    dataset_dir: Path,
    eye_names: set[str],
    center_arkit: NDArray[np.float64],
    ex: NDArray[np.float64],
    ez: NDArray[np.float64],
    idx: dict[str, int],
    kept_verts: NDArray[np.float32],
    dx_k: NDArray[np.float64],
    dy_k: NDArray[np.float64],
    dz_k: NDArray[np.float64],
    alpha_k: NDArray[np.float64],
    dc_rgb_k: NDArray[np.float64],
) -> None:
    """Restore anterior neck skin color from frontal EYE_LEVEL views and seal submental gaps."""
    sparse_zero = dataset_dir / "sparse/0"
    cameras = _load_colmap_cameras_e(sparse_zero / "cameras.txt")
    arkit_sign = np.array([1.0, -1.0, -1.0], dtype=np.float64)

    front_cams: list[
        tuple[
            int,
            int,
            float,
            float,
            float,
            float,
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ]
    ] = []
    for line in (sparse_zero / "images.txt").read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or not s.endswith(".png"):
            continue
        p = s.split()
        img_name = p[9]
        if eye_names and img_name not in eye_names:
            continue
        cam_id = int(p[8])
        if cam_id not in cameras:
            continue
        w_px, h_px, fx, fy, cx, cy = cameras[cam_id]
        qw, qx, qy, qz = (float(x) for x in p[1:5])
        tvec = np.array([float(x) for x in p[5:8]], dtype=np.float64)
        rot = colmap_qvec_to_rotmat(qw, qx, qy, qz)
        cam_rel = ((-rot.T @ tvec) * arkit_sign) - center_arkit
        cam_dx = float(np.dot(cam_rel, ex))
        cam_dz = float(np.dot(cam_rel, ez))
        if cam_dz > 0.0 and abs(cam_dx) <= FRONTAL_NECK_TAN_LIMIT * cam_dz:
            img_file = dataset_dir / "images" / img_name
            if img_file.is_file():
                img_rgb = np.asarray(Image.open(img_file).convert("RGB"), dtype=np.float64) / 255.0
                front_cams.append((w_px, h_px, fx, fy, cx, cy, rot, tvec, img_rgb))

    if not front_cams:
        return

    neck_mask = (np.abs(dx_k) < 0.048) & (dy_k >= -0.142) & (dy_k <= -0.072) & (dz_k > -0.105)
    neck_ids = np.where(neck_mask)[0]
    if len(neck_ids) == 0:
        return

    xyz_col_neck = np.column_stack(
        [
            kept_verts[neck_ids, idx["x"]],
            kept_verts[neck_ids, idx["y"]],
            kept_verts[neck_ids, idx["z"]],
        ]
    ).astype(np.float64)

    stack_rgb: list[NDArray[np.float64]] = []
    for w_px, h_px, fx, fy, cx, cy, rot, tvec, img_rgb in front_cams:
        pc = (xyz_col_neck @ rot.T) + tvec
        u = np.clip(
            np.rint(fx * pc[:, 0] / np.maximum(pc[:, 2], 1e-4) + cx).astype(np.int32),
            0,
            w_px - 1,
        )
        v = np.clip(
            np.rint(fy * pc[:, 1] / np.maximum(pc[:, 2], 1e-4) + cy).astype(np.int32),
            0,
            h_px - 1,
        )
        stack_rgb.append(img_rgb[v, u])

    gt_front = np.median(np.stack(stack_rgb, axis=0), axis=0)
    is_gt_skin = (
        (gt_front[:, 0] > gt_front[:, 1])
        & (gt_front[:, 1] >= gt_front[:, 2])
        & ((gt_front[:, 0] - gt_front[:, 2]) >= 0.12)
        & (gt_front[:, 0] < 0.78)
    )

    f_rest_cols = [idx[f"f_rest_{j}"] for j in range(9) if f"f_rest_{j}" in idx]
    has_scales = "scale_0" in idx and "scale_1" in idx and "scale_2" in idx

    # 1. Remove translucent pale collar-bleed air-floaters hanging in front of shaded submental neck
    pale_floater_local = np.where(
        (np.abs(dx_k[neck_ids]) < 0.035)
        & (dy_k[neck_ids] >= -0.105)
        & (dy_k[neck_ids] <= -0.076)
        & (dz_k[neck_ids] > -0.042)
        & (alpha_k[neck_ids] < 0.25)
        & (dc_rgb_k[neck_ids].mean(axis=1) > 0.44)
    )[0]
    if len(pale_floater_local) > 0:
        floater_global = neck_ids[pale_floater_local]
        kept_verts[floater_global, idx["opacity"]] = np.float32(-10.0)
        alpha_k[floater_global] = 1e-4

    # 2. Harmonize existing exposed neck skin splats corrupted by side-collar bleed (diff > 0.16)
    color_diff = np.linalg.norm(dc_rgb_k[neck_ids] - gt_front, axis=1)
    skin_local = np.where(
        is_gt_skin
        & (np.abs(dx_k[neck_ids]) < 0.038)
        & (dy_k[neck_ids] >= -0.135)
        & (dy_k[neck_ids] <= -0.082)
        & (color_diff > 0.16)
    )[0]
    if len(skin_local) > 0:
        skin_global = neck_ids[skin_local]
        blended_rgb = 0.80 * gt_front[skin_local] + 0.20 * dc_rgb_k[skin_global]
        dc_new = ((blended_rgb - 0.5) / SH_C0_COEFF).astype(np.float32)
        kept_verts[skin_global, idx["f_dc_0"]] = dc_new[:, 0]
        kept_verts[skin_global, idx["f_dc_1"]] = dc_new[:, 1]
        kept_verts[skin_global, idx["f_dc_2"]] = dc_new[:, 2]
        for col_id in f_rest_cols:
            kept_verts[skin_global, col_id] *= np.float32(0.25)

    # 3. Gently relax 2.8mm scale clamp on sparse anterior neck surface splats at their true 3D pos
    surf_local = np.where(
        is_gt_skin
        & (np.abs(dx_k[neck_ids]) < 0.035)
        & (dy_k[neck_ids] >= -0.135)
        & (dy_k[neck_ids] <= -0.086)
        & (dz_k[neck_ids] >= -0.088)
        & (dz_k[neck_ids] <= -0.042)
        & (alpha_k[neck_ids] >= 0.25)
    )[0]
    if len(surf_local) > 0 and has_scales:
        surf_global = neck_ids[surf_local]
        max_neck_sc_log = float(np.log(0.0038))
        for sc_name in ("scale_0", "scale_1", "scale_2"):
            sc_col = idx[sc_name]
            kept_verts[surf_global, sc_col] = np.minimum(
                kept_verts[surf_global, sc_col] + np.float32(0.28),
                np.float32(max_neck_sc_log),
            )
        min_op_logit = float(np.log(0.78 / (1.0 - 0.78)))
        kept_verts[surf_global, idx["opacity"]] = np.maximum(
            kept_verts[surf_global, idx["opacity"]],
            np.float32(min_op_logit),
        )


def _canonicalize_ply_vertices(
    dataset_dir: Path,
    kept_verts: NDArray[np.float32],
    idx: dict[str, int],
    dx_k: NDArray[np.float64],
    dy_k: NDArray[np.float64],
    dz_k: NDArray[np.float64],
    center_arkit: NDArray[np.float64],
    ex: NDArray[np.float64],
    ez: NDArray[np.float64],
    yaw_offset_rad: float,
) -> None:
    """Transform kept PLY vertices into canonical anatomical coordinates facing Yaw = 0 deg."""
    if len(kept_verts) == 0:
        return

    center_y_arkit = float(center_arkit[1])
    # Canonical upright coordinates: X = dx, Y = dy + center_y, Z = dz - NECK_Z_OFFSET_ARKIT_M
    kept_verts[:, idx["x"]] = dx_k.astype(np.float32)
    kept_verts[:, idx["y"]] = (-(dy_k + center_y_arkit)).astype(np.float32)
    kept_verts[:, idx["z"]] = (-(dz_k - NECK_Z_OFFSET_ARKIT_M)).astype(np.float32)

    roi_path = dataset_dir / "face_rois.json"
    if roi_path.is_file():
        raw_obj: object = json.loads(roi_path.read_text(encoding="utf-8"))
        if isinstance(raw_obj, dict) and "landmarks_3d_colmap" in raw_obj:
            lm_col = np.asarray(raw_obj["landmarks_3d_colmap"], dtype=np.float64)
            if lm_col.ndim == 2 and lm_col.shape[1] == 3:
                lm_up = lm_col * np.array([1.0, -1.0, -1.0], dtype=np.float64)
                rel_lm = lm_up - center_arkit[None, :]
                lm_col_canon = np.column_stack(
                    [
                        rel_lm @ ex,
                        -lm_up[:, 1],
                        -((rel_lm @ ez) - NECK_Z_OFFSET_ARKIT_M),
                    ]
                )
                raw_obj["landmarks_3d_canonical_colmap"] = [
                    [float(row[0]), float(row[1]), float(row[2])] for row in lm_col_canon
                ]
                roi_path.write_text(json.dumps(raw_obj, indent=2) + "\n", encoding="utf-8")

    if abs(yaw_offset_rad) < 1e-6:
        return

    ca = math.cos(yaw_offset_rad)
    sa = math.sin(yaw_offset_rad)
    cw = math.cos(0.5 * yaw_offset_rad)
    sy = math.sin(0.5 * yaw_offset_rad)

    if all(k in idx for k in ("rot_0", "rot_1", "rot_2", "rot_3")):
        qw = kept_verts[:, idx["rot_0"]].astype(np.float64)
        qx = kept_verts[:, idx["rot_1"]].astype(np.float64)
        qy = kept_verts[:, idx["rot_2"]].astype(np.float64)
        qz = kept_verts[:, idx["rot_3"]].astype(np.float64)
        kept_verts[:, idx["rot_0"]] = (cw * qw - sy * qy).astype(np.float32)
        kept_verts[:, idx["rot_1"]] = (cw * qx + sy * qz).astype(np.float32)
        kept_verts[:, idx["rot_2"]] = (cw * qy + sy * qw).astype(np.float32)
        kept_verts[:, idx["rot_3"]] = (cw * qz - sy * qx).astype(np.float32)

    for ch in range(3):
        c1_key = f"f_rest_{ch * 3 + 1}"
        c2_key = f"f_rest_{ch * 3 + 2}"
        if c1_key in idx and c2_key in idx:
            c1 = kept_verts[:, idx[c1_key]].astype(np.float64)
            c2 = kept_verts[:, idx[c2_key]].astype(np.float64)
            kept_verts[:, idx[c1_key]] = (c1 * ca + c2 * sa).astype(np.float32)
            kept_verts[:, idx[c2_key]] = (c2 * ca - c1 * sa).astype(np.float32)


def _prune_sparse_lower_outliers(
    keep_mask: NDArray[np.bool_],
    dx: NDArray[np.float64],
    dy: NDArray[np.float64],
    dz: NDArray[np.float64],
    rad_torso: NDArray[np.float64],
) -> NDArray[np.bool_]:
    """Remove isolated floating clumps in the outer lower bust using 3x3x3 voxel density."""
    kept_idx = np.where(keep_mask)[0]
    if len(kept_idx) == 0:
        return keep_mask

    coords = np.column_stack([dx[kept_idx], dy[kept_idx], dz[kept_idx]])
    vox = np.floor(coords / OUTLIER_VOXEL_SIZE_M).astype(np.int64)
    stride = 2000
    offset = 1000
    keys = (
        (vox[:, 0] + offset) * stride * stride
        + (vox[:, 1] + offset) * stride
        + (vox[:, 2] + offset)
    )
    uniq_keys, counts = np.unique(keys, return_counts=True)

    nbr_counts = np.zeros(len(kept_idx), dtype=np.int64)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            for oz in (-1, 0, 1):
                shifted = (
                    (vox[:, 0] + ox + offset) * stride * stride
                    + (vox[:, 1] + oy + offset) * stride
                    + (vox[:, 2] + oz + offset)
                )
                pos = np.searchsorted(uniq_keys, shifted)
                in_bounds = np.minimum(pos, len(uniq_keys) - 1)
                matched = uniq_keys[in_bounds] == shifted
                nbr_counts += np.where(matched, counts[in_bounds], 0)

    is_lower_outer = (dy[kept_idx] < -0.145) & (
        (rad_torso[kept_idx] > 0.175) | (dz[kept_idx] < -0.180)
    )
    isolated = is_lower_outer & (nbr_counts < OUTLIER_MIN_NBR_COUNT)
    updated = keep_mask.copy()
    updated[kept_idx[isolated]] = False
    return updated


def prune_ply_with_visual_hull_and_bust_crop(
    raw_ply_path: Path,
    final_ply_path: Path,
    dataset_dir: Path,
    vhull_min_ratio: float = 0.85,
) -> tuple[int, int, list[float], list[float]]:
    """Filter exterior air floaters, back-hair curtain wisps, and lower torso skirts cleanly.

    Uses EYE_LEVEL 5x5 Visual Hull for foreground boundaries, ALL-view 3x3 Visual Hull on outer
    head edges to clear side/back wall contamination, strict sub-4mm torso scale ceiling,
    canonical 3D anatomical head frame alignment, and multi-view anterior neck restoration.

    Args:
        raw_ply_path: Input raw PLY exported by CUDA trainer or brush_app.
        final_ply_path: Output standard single-file PLY path.
        dataset_dir: Dataset directory with sparse/0/{cameras.txt, images.txt, points3D.txt}.
        vhull_min_ratio: Minimum fraction of visible EYE_LEVEL views inside 5x5 dilated mask.

    Returns:
        Tuple of (raw_count, final_count, aabb_min_m, aabb_max_m).
    """
    header_str, props, verts = parse_binary_ply(raw_ply_path)
    raw_count = len(verts)
    idx = {name: pos for pos, name in enumerate(props)}

    xyz_col = np.column_stack([verts[:, idx["x"]], verts[:, idx["y"]], verts[:, idx["z"]]]).astype(
        np.float64
    )
    # In COLMAP world, +Y_up = -Y_colmap and +Z_front = -Z_colmap
    xyz_arkit = xyz_col * np.array([1.0, -1.0, -1.0], dtype=np.float64)
    eye_names, center_arkit, has_landmarks, ex, ez, yaw_offset_rad = (
        _load_eye_level_and_head_center(dataset_dir, xyz_arkit)
    )
    rel_arkit = xyz_arkit - center_arkit[None, :]
    dx = rel_arkit @ ex
    dy = rel_arkit[:, 1]
    dz = rel_arkit @ ez
    rad_torso = np.hypot(dx, dz - NECK_Z_OFFSET_ARKIT_M)
    rad_face_3d = np.sqrt(dx * dx + dy * dy + dz * dz)

    raw_opac = verts[:, idx["opacity"]].astype(np.float64)
    alpha_opac = 1.0 / (1.0 + np.exp(-np.clip(raw_opac, -20.0, 20.0)))

    if "scale_0" in idx and "scale_1" in idx and "scale_2" in idx:
        scales = np.exp(
            np.clip(
                verts[:, [idx["scale_0"], idx["scale_1"], idx["scale_2"]]].astype(np.float64),
                -20.0,
                20.0,
            )
        )
        s_max = scales.max(axis=1)
    else:
        s_max = np.zeros(raw_count, dtype=np.float64)

    dc_rgb = np.clip(
        0.5
        + SH_C0_COEFF * verts[:, [idx["f_dc_0"], idx["f_dc_1"], idx["f_dc_2"]]].astype(np.float64),
        0.0,
        1.0,
    )
    rgb_max = dc_rgb.max(axis=1)
    rgb_min = dc_rgb.min(axis=1)
    sat = np.where(rgb_max > 1e-4, (rgb_max - rgb_min) / np.maximum(rgb_max, 1e-4), 0.0)

    vh5_eye, vh3_all, _ = _compute_multiview_visual_hull(
        dataset_dir=dataset_dir,
        xyz_col=xyz_col,
        eye_names=eye_names,
        center_arkit=center_arkit,
        ex=ex,
        ez=ez,
    )

    if not has_landmarks:
        radial_fallback = np.hypot(dx, dz)
        keep_simple: NDArray[np.bool_] = (
            (vh5_eye >= vhull_min_ratio)
            & (radial_fallback <= 0.45)
            & (dy >= -0.45)
            & (dy <= 0.32)
            & (dz >= -0.32)
            & (dz <= 0.32)
            & (alpha_opac >= 0.008)
        )
        kept_verts = verts[keep_simple].copy()
        write_binary_ply(final_ply_path, header_str, kept_verts)
        final_xyz = np.column_stack(
            [kept_verts[:, idx["x"]], kept_verts[:, idx["y"]], kept_verts[:, idx["z"]]]
        ).astype(np.float64)
        aabb_min = (
            [float(v) for v in final_xyz.min(axis=0)] if len(final_xyz) > 0 else [0.0, 0.0, 0.0]
        )
        aabb_max = (
            [float(v) for v in final_xyz.max(axis=0)] if len(final_xyz) > 0 else [0.0, 0.0, 0.0]
        )
        return raw_count, len(kept_verts), aabb_min, aabb_max

    is_weird_neon = (
        ((dc_rgb[:, 1] > dc_rgb[:, 0] * 1.15) | (dc_rgb[:, 2] > dc_rgb[:, 0] * 1.15))
        & (sat > 0.50)
        & (rgb_max > 0.30)
    )

    face_core = (rad_face_3d < FACE_CORE_RADIUS_M) & (dz > FACE_CORE_Z_MIN_M)
    in_back_hair = (dz < -0.080) & (dy >= -0.080) & (dy <= 0.080)
    upper_vh_thresh = max(vhull_min_ratio, UPPER_BUST_MIN_VH_RATIO)
    keep_vh: NDArray[np.bool_] = np.where(
        face_core,
        vh5_eye >= FACE_CORE_MIN_VH_RATIO,
        np.where(
            dy < -0.180,
            vh5_eye >= LOWER_BUST_MIN_VH_RATIO,
            np.where(in_back_hair, vh5_eye >= BACK_HAIR_MIN_VH_RATIO, vh5_eye >= upper_vh_thresh),
        ),
    )
    keep_vh &= np.where(
        (dy > -0.155) & (~face_core) & (~in_back_hair),
        vh3_all >= HEAD_OUTER_ALL_VH_RATIO,
        True,
    )
    # Clear detached matte wisps floating above outer shoulder curve without carving dense hair
    keep_vh &= ~((rad_torso > 0.195) & (dy > -0.165) & (vh3_all < 0.96))

    # Universal silhouette-margin halo filter (clothing-color-agnostic)
    outer_back_halo = (
        (dz < -0.180) & (dy >= -0.150) & (dy <= 0.080) & (alpha_opac < 0.30) & (vh5_eye < 0.94)
    )
    keep_vh &= ~outer_back_halo

    keep_torso = (~((dy < -0.135) & (s_max > TORSO_SCALE_LIMIT_M))) & (
        ~((dy < -0.120) & is_weird_neon)
    )

    t_z = np.clip((dz - (-0.100)) / 0.120, 0.0, 1.0)
    bot_floor = BUST_BOTTOM_BACK_M + t_z * (BUST_BOTTOM_FRONT_M - BUST_BOTTOM_BACK_M)
    rad_limit = np.where(dy < -0.100, BUST_RADIAL_TORSO_MAX_M, 0.280)
    keep_env: NDArray[np.bool_] = (
        (alpha_opac >= MIN_EXPORT_ALPHA)
        & (dy >= bot_floor)
        & (dy <= 0.280)
        & (dz >= BUST_BACK_Z_MIN_M)
        & (dz <= 0.230)
        & (rad_torso <= rad_limit)
    )

    keep = _prune_sparse_lower_outliers(keep_vh & keep_torso & keep_env, dx, dy, dz, rad_torso)
    kept_verts = verts[keep].copy()
    dx_k = dx[keep].copy()
    dy_k = dy[keep].copy()
    dz_k = dz[keep].copy()
    alpha_k = alpha_opac[keep].copy()
    dc_rgb_k = dc_rgb[keep].copy()
    bot_floor_k = bot_floor[keep].copy()

    # Universal multi-view anterior neck color restoration & submental gap infill
    _restore_and_seal_anterior_neck(
        dataset_dir=dataset_dir,
        eye_names=eye_names,
        center_arkit=center_arkit,
        ex=ex,
        ez=ez,
        idx=idx,
        kept_verts=kept_verts,
        dx_k=dx_k,
        dy_k=dy_k,
        dz_k=dz_k,
        alpha_k=alpha_k,
        dc_rgb_k=dc_rgb_k,
    )

    # Gently seal bottom bust rim for any clothing color without blurring front shoulder hair
    if "scale_0" in idx and "scale_1" in idx and "scale_2" in idx and len(kept_verts) > 0:
        bot_rim_seal = dy_k < (bot_floor_k + 0.020)
        side_back_seal = (dx_k < -0.130) & (dy_k < -0.155) & (dz_k < -0.060)
        seal_mask = bot_rim_seal | side_back_seal
        if np.any(seal_mask):
            max_seal_log = float(np.log(TORSO_SCALE_LIMIT_M))
            for sc_name in ("scale_0", "scale_1", "scale_2"):
                sc_idx = idx[sc_name]
                kept_verts[seal_mask, sc_idx] = np.minimum(
                    kept_verts[seal_mask, sc_idx] + 0.25,
                    max_seal_log,
                ).astype(np.float32)

    # Smooth 1.0cm bottom edge cubic opacity taper for clean silhouette fade
    if len(kept_verts) > 0:
        fade = np.clip((dy_k - bot_floor_k) / BUST_BOTTOM_FADE_BAND_M, 0.0, 1.0)
        taper_mask = fade < 1.0
        if np.any(taper_mask):
            smooth_fade = fade * fade * (3.0 - 2.0 * fade)
            eff_opac = np.clip(alpha_k[taper_mask] * smooth_fade[taper_mask], 1e-4, 0.9995)
            kept_verts[taper_mask, idx["opacity"]] = np.log(eff_opac / (1.0 - eff_opac)).astype(
                np.float32
            )

    # Canonicalize 3D positions, quaternions, and SH1 coefficients to face Yaw = 0 deg
    _canonicalize_ply_vertices(
        dataset_dir=dataset_dir,
        kept_verts=kept_verts,
        idx=idx,
        dx_k=dx_k,
        dy_k=dy_k,
        dz_k=dz_k,
        center_arkit=center_arkit,
        ex=ex,
        ez=ez,
        yaw_offset_rad=yaw_offset_rad,
    )

    write_binary_ply(final_ply_path, header_str, kept_verts)

    final_xyz = np.column_stack(
        [kept_verts[:, idx["x"]], kept_verts[:, idx["y"]], kept_verts[:, idx["z"]]]
    ).astype(np.float64)
    aabb_min = [float(v) for v in final_xyz.min(axis=0)] if len(final_xyz) > 0 else [0.0, 0.0, 0.0]
    aabb_max = [float(v) for v in final_xyz.max(axis=0)] if len(final_xyz) > 0 else [0.0, 0.0, 0.0]
    return raw_count, len(kept_verts), aabb_min, aabb_max


def run_stage_e_brush_train(
    dataset_dir: Path,
    output_dir: Path,
    final_web_ply_path: Path,
    brush_bin: Path,
    config: BrushTrainingConfig | None = None,
) -> StageEBrushTrainSummary:
    """Execute Stage E: Local OOOBrush static 360-degree 3DGS training & Visual-Hull pruning."""
    if config is None:
        config = BrushTrainingConfig()
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_ply_name = "raw_avatar_360.ply"
    raw_ply_path = output_dir / raw_ply_name
    if raw_ply_path.exists():
        raw_ply_path.unlink()

    if not brush_bin.is_file():
        msg = f"OOOBrush binary not found at {brush_bin}"
        raise FileNotFoundError(msg)
    cmd = [
        str(brush_bin.resolve()),
        str(dataset_dir.resolve()),
        "--total-train-iters",
        str(config.total_train_iters),
        "--refine-every",
        str(config.refine_every),
        "--growth-stop-iter",
        str(config.growth_stop_iter),
        "--growth-grad-threshold",
        str(config.growth_grad_threshold),
        "--growth-select-fraction",
        str(config.growth_select_fraction),
        "--max-splats",
        str(config.max_splats),
        "--max-resolution",
        str(config.max_resolution),
        "--alpha-mode",
        config.alpha_mode.value,
        "--match-alpha-weight",
        str(config.match_alpha_weight),
        "--sh-degree",
        str(int(config.sh_degree)),
        "--export-every",
        str(config.total_train_iters),
        "--export-path",
        str(output_dir.resolve()),
        "--export-name",
        raw_ply_name,
    ]
    subprocess.run(cmd, check=True)

    if not raw_ply_path.is_file():
        alt_path = output_dir / f"{raw_ply_name}.ply"
        if alt_path.is_file():
            raw_ply_path = alt_path
        else:
            msg = f"OOOBrush did not produce expected PLY at {raw_ply_path}"
            raise FileNotFoundError(msg)

    raw_cnt, final_cnt, aabb_min, aabb_max = prune_ply_with_visual_hull_and_bust_crop(
        raw_ply_path=raw_ply_path,
        final_ply_path=final_web_ply_path,
        dataset_dir=dataset_dir,
    )

    summary = StageEBrushTrainSummary(
        raw_ply_path=str(raw_ply_path),
        final_ply_path=str(final_web_ply_path),
        raw_splat_count=raw_cnt,
        final_splat_count=final_cnt,
        floaters_removed_count=max(0, raw_cnt - final_cnt),
        aabb_min_m=aabb_min,
        aabb_max_m=aabb_max,
        training_config=config,
    )
    (dataset_dir / "stage_e_summary.json").write_text(
        summary.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return summary
