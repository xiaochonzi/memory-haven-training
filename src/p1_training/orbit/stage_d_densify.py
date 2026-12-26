"""Stage D: Empty-Gap Visual Hull Carving & Color-Consistent Dark-Hair Crown/Back-Head Seeding."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy.ndimage import binary_erosion, generate_binary_structure
from scipy.spatial import cKDTree

from p1_training.orbit.coordinate_transforms import colmap_qvec_to_rotmat
from p1_training.orbit.schemas import StageDDensifySummary

PRIME_X: int = 73856093
PRIME_Y: int = 19349663
PRIME_Z: int = 83492791
DEFAULT_VOXEL_SIZE_M: float = 0.0025
VOXEL_GRID_STEP_M: float = 0.0030
MIN_GAP_DISTANCE_M: float = 0.0050
DEFAULT_VISUAL_HULL_MIN_RATIO: float = 0.94
MAX_COLOR_STD: float = 0.045
DARK_HAIR_MAX_LUMA: float = 0.45
SILHOUETTE_MASK_THRESHOLD: int = 127
HAIR_ALPHA_MIN: int = 210
MIN_HULL_VISIBLE_VIEWS: int = 15
MIN_COLOR_CONSISTENCY_VIEWS: int = 6
CAMERA_VIEW_COS_THRESHOLD: float = 0.25
COARSE_VIEW_STRIDE: int = 4
COARSE_HULL_RELAX_RATIO: float = 0.80
EDGE_QUOTA_RATIO: float = 0.40
LANDMARK_COUNT: int = 58
COLMAP_MAC_BIN: Path = (
    Path(__file__).resolve().parents[3]
    / "third_party/ooosplat/engines/macos/arm64/colmap/bin/colmap"
)


@dataclass(slots=True)
class HairVolumeBounds:
    """3D bounding volume and frontal-face exclusion limits in COLMAP world coordinates."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float
    head_center: NDArray[np.float64]
    brow_y_colmap: float
    face_back_z_colmap: float


def compute_spatial_voxel_hashes(
    points_xyz: NDArray[np.float64],
    voxel_size_m: float = DEFAULT_VOXEL_SIZE_M,
) -> NDArray[np.int64]:
    """Compute large-prime spatial voxel hash keys for an (N, 3) array of 3D points.

    Implements H(i, j, k) = (i * 73856093) ^ (j * 19349663) ^ (k * 83492791).

    Args:
        points_xyz: Array of 3D coordinates with shape (N, 3).
        voxel_size_m: Voxel grid size in meters (default 2.5mm = 0.0025m).

    Returns:
        1D int64 array of spatial hash keys of length N.
    """
    ix = np.floor(points_xyz[:, 0] / voxel_size_m).astype(np.int64)
    iy = np.floor(points_xyz[:, 1] / voxel_size_m).astype(np.int64)
    iz = np.floor(points_xyz[:, 2] / voxel_size_m).astype(np.int64)
    return (ix * PRIME_X) ^ (iy * PRIME_Y) ^ (iz * PRIME_Z)


def interpolate_metric_depth_from_sfm(
    u_px: NDArray[np.float64],
    v_px: NDArray[np.float64],
    z_m: NDArray[np.float64],
    width_px: int,
    height_px: int,
    scale_down: int = 8,
) -> NDArray[np.float32]:
    """Interpolate a sparse metric depth field using crisp inverse-distance cKDTree weights.

    Strictly avoids any coarse 31x31 Gaussian blur kernel.

    Args:
        u_px: Projected horizontal pixel coordinates of visible SfM points.
        v_px: Projected vertical pixel coordinates of visible SfM points.
        z_m: Positive camera-space depths of visible SfM points in meters.
        width_px: Full image width in pixels.
        height_px: Full image height in pixels.
        scale_down: Grid subsampling factor before crisp bilinear upscaling.

    Returns:
        (height_px, width_px) float32 metric depth array in meters.
    """
    if len(u_px) == 0:
        return np.zeros((height_px, width_px), dtype=np.float32)

    gw = max(4, width_px // max(1, scale_down))
    gh = max(4, height_px // max(1, scale_down))
    gx = np.linspace(0.0, float(width_px - 1), gw, dtype=np.float64)
    gy = np.linspace(0.0, float(height_px - 1), gh, dtype=np.float64)
    grid_u, grid_v = np.meshgrid(gx, gy)
    queries = np.column_stack([grid_u.ravel(), grid_v.ravel()])

    tree = cKDTree(np.column_stack([u_px, v_px]))
    k_nn = min(4, len(u_px))
    dists, idxs = tree.query(queries, k=k_nn)
    if k_nn == 1:
        depth_grid = z_m[idxs].reshape(gh, gw)
    else:
        weights = 1.0 / np.maximum(dists, 1e-3)
        z_vals = z_m[idxs]
        depth_grid = (np.sum(weights * z_vals, axis=1) / np.sum(weights, axis=1)).reshape(gh, gw)

    full_depth = cv2.resize(
        depth_grid.astype(np.float32), (width_px, height_px), interpolation=cv2.INTER_LINEAR
    )
    return np.asarray(full_depth, dtype=np.float32)


def sample_sobel_binned_pixels(
    rgb: NDArray[np.uint8],
    mask_u8: NDArray[np.uint8],
    quota_per_view: int = 900,
    edge_quota_ratio: float = EDGE_QUOTA_RATIO,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray[np.int32], NDArray[np.int32], int, int]:
    """Sample foreground pixels using 40% high-gradient edge + 60% smooth interior split.

    Args:
        rgb: Full-frame RGB image (H, W, 3).
        mask_u8: Foreground binary mask (H, W).
        quota_per_view: Total pixel samples requested for this view.
        edge_quota_ratio: Fraction allocated to high-gradient edges (default 0.40).
        rng: Optional NumPy random generator for deterministic sampling.

    Returns:
        Tuple of (sampled_u, sampled_v, n_edge_sampled, n_interior_sampled).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    eroded = cv2.erode(
        (mask_u8 > 180).astype(np.uint8), np.ones((9, 9), dtype=np.uint8), iterations=1
    )
    ys, xs = np.where(eroded > 0)
    if len(xs) == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), 0, 0

    gray_f = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)[ys, xs]

    thresh = max(float(np.percentile(grad_mag, 65.0)), 1e-3)
    edge_idx = np.where(grad_mag >= thresh)[0]
    interior_idx = np.where(grad_mag < thresh)[0]

    n_edge_target = min(len(edge_idx), int(round(quota_per_view * edge_quota_ratio)))
    n_int_target = min(len(interior_idx), quota_per_view - n_edge_target)

    chosen_parts: list[NDArray[np.int64]] = []
    if n_edge_target > 0:
        weights = np.power(np.maximum(grad_mag[edge_idx], 1e-3), 1.5).astype(np.float64)
        weights /= weights.sum()
        chosen_parts.append(rng.choice(edge_idx, size=n_edge_target, replace=False, p=weights))
    if n_int_target > 0:
        chosen_parts.append(rng.choice(interior_idx, size=n_int_target, replace=False))

    if not chosen_parts:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), 0, 0
    all_chosen = np.concatenate(chosen_parts)
    return (
        xs[all_chosen].astype(np.int32),
        ys[all_chosen].astype(np.int32),
        n_edge_target,
        n_int_target,
    )


def _derive_hair_volume_bounds(
    dataset_dir: Path,
    base_xyz: NDArray[np.float64],
) -> HairVolumeBounds:
    """Derive crown/back-head voxel volume bounds and frontal-face exclusion from landmarks."""
    face_rois_path = dataset_dir / "face_rois.json"
    if face_rois_path.is_file():
        doc_raw: object = json.loads(face_rois_path.read_text(encoding="utf-8"))
        if isinstance(doc_raw, dict) and "landmarks_3d_colmap" in doc_raw:
            lm_raw = doc_raw["landmarks_3d_colmap"]
            lm_col = np.asarray(lm_raw, dtype=np.float64)
            if lm_col.shape == (LANDMARK_COUNT, 3):
                brow_y = float(np.mean(lm_col[0:12, 1]))
                eye_mid = np.mean(lm_col[12:24], axis=0)
                mouth_y = float(np.mean(lm_col[38:52, 1]))
                head_center = np.array(
                    [float(eye_mid[0]), float(eye_mid[1]) - 0.015, float(eye_mid[2]) + 0.085],
                    dtype=np.float64,
                )
                return HairVolumeBounds(
                    x_min=float(head_center[0]) - 0.145,
                    x_max=float(head_center[0]) + 0.145,
                    y_min=float(eye_mid[1]) - 0.165,
                    y_max=float(mouth_y) + 0.045,
                    z_min=float(eye_mid[2]) - 0.035,
                    z_max=float(eye_mid[2]) + 0.220,
                    head_center=head_center,
                    brow_y_colmap=brow_y - 0.008,
                    face_back_z_colmap=float(eye_mid[2]) + 0.055,
                )

    # Geometric fallback for synthetic test scenes lacking face_rois.json
    p5 = np.percentile(base_xyz, 5.0, axis=0)
    p95 = np.percentile(base_xyz, 95.0, axis=0)
    center = 0.5 * (p5 + p95)
    return HairVolumeBounds(
        x_min=float(p5[0]) - 0.05,
        x_max=float(p95[0]) + 0.05,
        y_min=float(p5[1]) - 0.06,
        y_max=float(p95[1]) + 0.02,
        z_min=float(p5[2]) - 0.02,
        z_max=float(p95[2]) + 0.06,
        head_center=center,
        brow_y_colmap=float(p5[1]) + 0.30 * float(p95[1] - p5[1]),
        face_back_z_colmap=float(center[2]),
    )


def _evaluate_hull_on_subset(
    pts_xyz: NDArray[np.float64],
    subset_indices: list[int],
    cameras_list: list[tuple[str, NDArray[np.float64], NDArray[np.float64]]],
    masks_dir: Path,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width_px: int,
    height_px: int,
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Accumulate visible-view and inside-silhouette counts over a subset of cameras."""
    vis_cnt = np.zeros(len(pts_xyz), dtype=np.int32)
    in_cnt = np.zeros(len(pts_xyz), dtype=np.int32)
    for cam_idx in subset_indices:
        img_name, rot_w2c, t_w2c = cameras_list[cam_idx]
        fid = int(img_name.split("_")[1].split(".")[0])
        pc = (pts_xyz @ rot_w2c.T) + t_w2c
        z_safe = np.maximum(pc[:, 2], 1e-4)
        u = np.rint(fx * pc[:, 0] / z_safe + cx).astype(np.int32)
        v = np.rint(fy * pc[:, 1] / z_safe + cy).astype(np.int32)
        valid = (pc[:, 2] > 0.15) & (u >= 0) & (u < width_px) & (v >= 0) & (v < height_px)
        if not np.any(valid):
            continue
        msk_u8 = np.asarray(
            Image.open(masks_dir / f"mask_{fid:06d}.png").convert("L"),
            dtype=np.uint8,
        )
        v_ids = np.where(valid)[0]
        inside = msk_u8[v[v_ids], u[v_ids]] > SILHOUETTE_MASK_THRESHOLD
        vis_cnt[v_ids] += 1
        in_cnt[v_ids[inside]] += 1
    return vis_cnt, in_cnt


def _sync_sparse_bin_from_txt(sparse_zero: Path) -> None:
    """Keep sparse/0 binary model synchronized with points3D.txt when COLMAP exists."""
    for bin_f in sparse_zero.glob("*.bin"):
        bin_f.unlink()
    if COLMAP_MAC_BIN.is_file():
        res = subprocess.run(
            [
                str(COLMAP_MAC_BIN),
                "model_converter",
                "--input_path",
                str(sparse_zero),
                "--output_path",
                str(sparse_zero),
                "--output_type",
                "BIN",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            return
        for bin_f in sparse_zero.glob("*.bin"):
            bin_f.unlink()


def run_stage_d_densify(
    dataset_dir: Path,
    voxel_size_m: float = DEFAULT_VOXEL_SIZE_M,
    visual_hull_min_ratio: float = DEFAULT_VISUAL_HULL_MIN_RATIO,
    min_gap_m: float = MIN_GAP_DISTANCE_M,
    max_color_std: float = MAX_COLOR_STD,
) -> StageDDensifySummary:
    """Execute Stage D: Gap-gated Visual Hull & color-consistent dark-hair seeding.

    Strictly preserves 100% of COLMAP points3D, removes all 31x31 blurred depth maps,
    and ONLY seeds genuinely empty (>= 5mm NN distance) dark-hair crown/back-head voxels
    passing >= 0.94 Visual Hull and multi-view color consistency (std(RGB) < 0.045).

    Args:
        dataset_dir: Dataset directory containing calibrated sparse/0 from Stage C.
        voxel_size_m: Output deduplication voxel grid size in meters (default 2.5mm).
        visual_hull_min_ratio: Minimum fraction of views where a voxel projects inside mask.
        min_gap_m: Minimum 3D Euclidean nearest-neighbor distance from base COLMAP points (5mm).
        max_color_std: Maximum per-channel RGB standard deviation in [0, 1] (0.045).

    Returns:
        StageDDensifySummary with base and verified supplemental point counts.
    """
    sparse_zero = dataset_dir / "sparse/0"
    cameras_txt = sparse_zero / "cameras.txt"
    images_txt = sparse_zero / "images.txt"
    points3d_txt = sparse_zero / "points3D.txt"

    cam_line = next(
        line.strip()
        for line in cameras_txt.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    )
    cam_parts = cam_line.split()
    width_px, height_px = int(cam_parts[2]), int(cam_parts[3])
    fx, fy, cx, cy = (
        float(cam_parts[4]),
        float(cam_parts[5]),
        float(cam_parts[6]),
        float(cam_parts[7]),
    )

    # 1. Load existing calibrated COLMAP 3D points (ignoring prior supplemental lines)
    raw_pt_lines = [
        line.strip()
        for line in points3d_txt.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    stage_c_json = dataset_dir / "stage_c_summary.json"
    if stage_c_json.is_file():
        c_doc = json.loads(stage_c_json.read_text(encoding="utf-8"))
        base_limit = int(c_doc.get("triangulated_points_after_ba", len(raw_pt_lines)))
        raw_pt_lines = raw_pt_lines[:base_limit]

    base_pt_lines: list[str] = []
    base_xyz_list: list[list[float]] = []
    max_pid = 0
    for s in raw_pt_lines:
        p = s.split()
        pid = int(p[0])
        max_pid = max(max_pid, pid)
        base_pt_lines.append(s)
        base_xyz_list.append([float(p[1]), float(p[2]), float(p[3])])

    base_xyz = (
        np.asarray(base_xyz_list, dtype=np.float64)
        if base_xyz_list
        else np.zeros((0, 3), dtype=np.float64)
    )
    occupied_voxels: set[int] = (
        set(compute_spatial_voxel_hashes(base_xyz, voxel_size_m).tolist())
        if len(base_xyz) > 0
        else set()
    )

    # 2. Load all calibrated cameras sorted stably
    cameras_list: list[tuple[str, NDArray[np.float64], NDArray[np.float64]]] = []
    for line in images_txt.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or not s.endswith(".png"):
            continue
        p = s.split()
        qw, qx, qy, qz = (float(x) for x in p[1:5])
        tvec = np.array([float(x) for x in p[5:8]], dtype=np.float64)
        rot = colmap_qvec_to_rotmat(qw, qx, qy, qz)
        cameras_list.append((p[9], rot, tvec))
    cameras_list.sort(key=lambda item: item[0])

    supp_edge_count = 0
    supp_int_count = 0
    supp_lines: list[str] = []

    if len(base_xyz) >= 4 and len(cameras_list) >= 3:
        bounds = _derive_hair_volume_bounds(dataset_dir, base_xyz)
        step_m = max(voxel_size_m, VOXEL_GRID_STEP_M)
        xs = np.arange(bounds.x_min, bounds.x_max + 0.5 * step_m, step_m, dtype=np.float64)
        ys = np.arange(bounds.y_min, bounds.y_max + 0.5 * step_m, step_m, dtype=np.float64)
        zs = np.arange(bounds.z_min, bounds.z_max + 0.5 * step_m, step_m, dtype=np.float64)
        nx, ny, nz = len(xs), len(ys), len(zs)
        gx_arr, gy_arr, gz_arr = np.meshgrid(
            np.arange(nx, dtype=np.int32),
            np.arange(ny, dtype=np.int32),
            np.arange(nz, dtype=np.int32),
            indexing="ij",
        )
        grid_xyz = np.column_stack(
            [
                xs[gx_arr.ravel()],
                ys[gy_arr.ravel()],
                zs[gz_arr.ravel()],
            ]
        )
        g_ijk = np.column_stack([gx_arr.ravel(), gy_arr.ravel(), gz_arr.ravel()])

        # Strictly exclude frontal face skin/eyes/nose/mouth (keep crown above brow & back head)
        in_frontal_face = (grid_xyz[:, 1] > bounds.brow_y_colmap) & (
            grid_xyz[:, 2] < bounds.face_back_z_colmap
        )
        roi_indices = np.where(~in_frontal_face)[0]
        roi_pts = grid_xyz[roi_indices]

        # 3. Two-pass Visual Hull verification over masks/
        masks_dir = dataset_dir / "masks"
        coarse_ids = list(range(0, len(cameras_list), COARSE_VIEW_STRIDE))
        fine_ids = [i for i in range(len(cameras_list)) if i not in set(coarse_ids)]
        min_hull_views = min(MIN_HULL_VISIBLE_VIEWS, max(3, int(0.6 * len(cameras_list))))

        vis_c, in_c = _evaluate_hull_on_subset(
            roi_pts, coarse_ids, cameras_list, masks_dir, fx, fy, cx, cy, width_px, height_px
        )
        coarse_pass = (vis_c >= max(2, min_hull_views // COARSE_VIEW_STRIDE)) & (
            (in_c / np.maximum(vis_c, 1)) >= COARSE_HULL_RELAX_RATIO
        )
        surv_roi_idx = np.where(coarse_pass)[0]

        inside_grid = np.zeros((nx, ny, nz), dtype=bool)
        if len(surv_roi_idx) > 0:
            surv_pts = roi_pts[surv_roi_idx]
            vis_f, in_f = _evaluate_hull_on_subset(
                surv_pts, fine_ids, cameras_list, masks_dir, fx, fy, cx, cy, width_px, height_px
            )
            tot_vis = vis_c[surv_roi_idx] + vis_f
            tot_in = in_c[surv_roi_idx] + in_f
            hull_ratio = tot_in / np.maximum(tot_vis, 1)
            hull_pass = (tot_vis >= min_hull_views) & (hull_ratio >= visual_hull_min_ratio)
            final_grid_ijk = g_ijk[roi_indices[surv_roi_idx[hull_pass]]]
            inside_grid[final_grid_ijk[:, 0], final_grid_ijk[:, 1], final_grid_ijk[:, 2]] = True

        # Extract outer 2-voxel Visual Hull surface shell (reject solid skull core)
        struct6 = generate_binary_structure(3, 1)
        deep_1 = binary_erosion(inside_grid, structure=struct6, iterations=1, border_value=0)
        deep_2 = binary_erosion(inside_grid, structure=struct6, iterations=2, border_value=0)
        layer1_grid = inside_grid & (~deep_1)
        shell_grid = inside_grid & (~deep_2)

        si, sj, sk = np.where(shell_grid)
        if len(si) > 0:
            shell_pts = np.column_stack([xs[si], ys[sj], zs[sk]])
            shell_is_outer = layer1_grid[si, sj, sk]

            # 4. Empty-gap filter (>= 5mm Euclidean distance from any COLMAP point)
            base_tree = cKDTree(base_xyz)
            nn_dists, _ = base_tree.query(shell_pts, workers=-1)
            empty_gap_mask = nn_dists >= min_gap_m
            cand_pts = shell_pts[empty_gap_mask]
            cand_is_outer = shell_is_outer[empty_gap_mask]

            if len(cand_pts) > 0:
                # 5. Multi-view outward hemisphere color consistency & dark-hair filter
                normals = cand_pts - bounds.head_center[None, :]
                norms_len = np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)
                outward_normals = normals / norms_len

                sum_rgb = np.zeros((len(cand_pts), 3), dtype=np.float64)
                sum_sq_rgb = np.zeros((len(cand_pts), 3), dtype=np.float64)
                color_cnt = np.zeros(len(cand_pts), dtype=np.int32)

                for img_name, rot_w2c, t_w2c in cameras_list:
                    cam_center = -(rot_w2c.T @ t_w2c)
                    view_vecs = cam_center[None, :] - cand_pts
                    v_lens = np.maximum(np.linalg.norm(view_vecs, axis=1, keepdims=True), 1e-6)
                    cos_inc = np.sum((view_vecs / v_lens) * outward_normals, axis=1)
                    facing = cos_inc >= CAMERA_VIEW_COS_THRESHOLD
                    if not np.any(facing):
                        continue

                    f_idx = np.where(facing)[0]
                    pc = (cand_pts[f_idx] @ rot_w2c.T) + t_w2c
                    z_safe = np.maximum(pc[:, 2], 1e-4)
                    u = np.rint(fx * pc[:, 0] / z_safe + cx).astype(np.int32)
                    v = np.rint(fy * pc[:, 1] / z_safe + cy).astype(np.int32)
                    valid = (
                        (pc[:, 2] > 0.15) & (u >= 0) & (u < width_px) & (v >= 0) & (v < height_px)
                    )
                    if not np.any(valid):
                        continue

                    rgba = np.asarray(
                        Image.open(dataset_dir / "images" / img_name).convert("RGBA"),
                        dtype=np.uint8,
                    )
                    v_local = f_idx[valid]
                    u_v = u[valid]
                    v_v = v[valid]
                    alpha_ok = rgba[v_v, u_v, 3] >= HAIR_ALPHA_MIN
                    if not np.any(alpha_ok):
                        continue

                    hit_idx = v_local[alpha_ok]
                    rgb_f = rgba[v_v[alpha_ok], u_v[alpha_ok], :3].astype(np.float64) / 255.0
                    sum_rgb[hit_idx] += rgb_f
                    sum_sq_rgb[hit_idx] += rgb_f * rgb_f
                    color_cnt[hit_idx] += 1

                min_c_views = min(MIN_COLOR_CONSISTENCY_VIEWS, max(2, len(cameras_list) // 3))
                enough_views = color_cnt >= min_c_views
                mean_rgb = np.zeros_like(sum_rgb)
                mean_rgb[enough_views] = sum_rgb[enough_views] / color_cnt[enough_views, None]
                var_rgb = np.zeros_like(sum_rgb)
                var_rgb[enough_views] = np.maximum(
                    0.0,
                    sum_sq_rgb[enough_views] / color_cnt[enough_views, None]
                    - mean_rgb[enough_views] ** 2,
                )
                max_std = np.max(np.sqrt(var_rgb), axis=1)
                luma = 0.299 * mean_rgb[:, 0] + 0.587 * mean_rgb[:, 1] + 0.114 * mean_rgb[:, 2]

                verified = enough_views & (max_std < max_color_std) & (luma <= DARK_HAIR_MAX_LUMA)
                ver_pts = cand_pts[verified]
                ver_rgb = np.rint(np.clip(mean_rgb[verified], 0.0, 1.0) * 255.0).astype(np.uint8)
                ver_outer = cand_is_outer[verified]

                if len(ver_pts) > 0:
                    hashes = compute_spatial_voxel_hashes(ver_pts, voxel_size_m)
                    seen_new: set[int] = set()
                    keep_ids: list[int] = []
                    for idx_v, h_val in enumerate(hashes.tolist()):
                        if h_val not in occupied_voxels and h_val not in seen_new:
                            seen_new.add(h_val)
                            keep_ids.append(idx_v)

                    kept_xyz = ver_pts[keep_ids]
                    kept_rgb = ver_rgb[keep_ids]
                    kept_outer = ver_outer[keep_ids]

                    supp_edge_count = int(kept_outer.sum())
                    supp_int_count = int((~kept_outer).sum())
                    for i in range(len(kept_xyz)):
                        pid = max_pid + 1 + i
                        xv, yv, zv = kept_xyz[i]
                        rv, gv, bv = int(kept_rgb[i, 0]), int(kept_rgb[i, 1]), int(kept_rgb[i, 2])
                        supp_lines.append(
                            f"{pid} {xv:.6f} {yv:.6f} {zv:.6f} {rv} {gv} {bv} 0.450000"
                        )

    header = ["# 3D point list with one line of data per point:"]
    all_out_lines = header + base_pt_lines + supp_lines
    points3d_txt.write_text("\n".join(all_out_lines) + "\n", encoding="utf-8")
    _sync_sparse_bin_from_txt(sparse_zero)

    final_count = len(base_pt_lines) + len(supp_lines)
    summary = StageDDensifySummary(
        dataset_dir=str(dataset_dir),
        colmap_base_points=len(base_pt_lines),
        supplemental_edge_points=supp_edge_count,
        supplemental_interior_points=supp_int_count,
        voxel_size_mm=voxel_size_m * 1000.0,
        visual_hull_min_ratio=visual_hull_min_ratio,
        final_seed_points=final_count,
    )
    (dataset_dir / "stage_d_summary.json").write_text(
        summary.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return summary
