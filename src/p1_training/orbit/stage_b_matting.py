"""Stage B: Portrait Matting (RVM + Vision Hull), Wall Decontamination & Confidence Masks."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from p1_training.orbit.coordinate_transforms import colmap_qvec_to_rotmat
from p1_training.orbit.enums import MattingBackendType, OrbitRingType
from p1_training.orbit.schemas import StageASelectorSummary, StageBMattingSummary
from p1_training.orbit.stage_a_selector import HeadRigAnchorsDocument

ALPHA_EXTERIOR_THRESHOLD: float = 0.02
ALPHA_SOLID_THRESHOLD: float = 0.96
DECONTAM_ALPHA_FLOOR: float = 0.22
WALL_BLUR_SIGMA_PX: float = 45.0
VISION_DILATE_PX: int = 31
CONF_EXTERIOR_DILATE_PX: int = 15
OVERHEAD_CONF_FEATHER_PX: int = 40
LOW_ANGLE_CONF_FEATHER_PX: int = 35
COLMAP_MASK_ALPHA_THRESHOLD: int = 24
MIN_SILHOUETTE_RATIO: float = 0.001
MAX_EXPOSURE_GAIN_DELTA: float = 0.025


def guided_filter_alpha(
    guide_rgb: NDArray[np.uint8],
    raw_mask_u8: NDArray[np.uint8],
    radius: int = 10,
    eps: float = 1e-3,
) -> NDArray[np.uint8]:
    """Perform edge-preserving Fast Guided Filter matting over an initial binary mask.

    Args:
        guide_rgb: Portrait RGB uint8 image of shape (H, W, 3).
        raw_mask_u8: Raw Apple Vision foreground mask uint8 array of shape (H, W).
        radius: Box filter window radius in pixels.
        eps: Regularization epsilon controlling edge preservation sharpness.

    Returns:
        Refined soft alpha matte uint8 array of shape (H, W) with clean background zeros.
    """
    h_px, w_px = raw_mask_u8.shape[:2]
    guide = cv2.cvtColor(guide_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    p_mask = raw_mask_u8.astype(np.float32) / 255.0

    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_i = cv2.boxFilter(guide, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(p_mask, cv2.CV_32F, ksize)
    mean_ip = cv2.boxFilter(guide * p_mask, cv2.CV_32F, ksize)
    cov_ip = mean_ip - mean_i * mean_p

    mean_ii = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize)
    var_i = mean_ii - mean_i * mean_i

    a_coef = np.asarray(cov_ip / (var_i + float(eps)), dtype=np.float32)
    b_coef = np.asarray(mean_p - a_coef * mean_i, dtype=np.float32)

    mean_a = cv2.boxFilter(a_coef, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b_coef, cv2.CV_32F, ksize)

    q_alpha = np.clip(mean_a * guide + mean_b, 0.0, 1.0)
    hard_outer = cv2.dilate(
        (raw_mask_u8 > 24).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, radius // 2 * 2 + 1),) * 2),
    )
    q_alpha[hard_outer == 0] = 0.0
    q_alpha[q_alpha < 0.03] = 0.0
    q_alpha[q_alpha > 0.985] = 1.0
    return (q_alpha.reshape(h_px, w_px) * 255.0).round().clip(0, 255).astype(np.uint8)


def decontaminate_foreground_rgb(
    rgb_u8: NDArray[np.uint8],
    alpha_f: NDArray[np.float32],
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Eliminate background wall color bleed along semi-transparent hair and silhouette edges.

    Estimates spatially varying local wall color B_wall from exterior pixels (alpha < 0.02),
    solves F = clip((I - (1 - alpha) * B_wall) / max(alpha, 0.22), 0, 1) on boundary pixels
    (0.02 < alpha < 0.96), zeroes RGB where alpha == 0, and returns uint8 (rgb, alpha).

    Args:
        rgb_u8: Original portrait RGB uint8 array of shape (H, W, 3).
        alpha_f: Continuous alpha matte float32 array in [0, 1] of shape (H, W).

    Returns:
        Tuple of (decontaminated_rgb_u8, clean_alpha_u8).
    """
    rgb_f = rgb_u8.astype(np.float32) / 255.0
    ext_mask = alpha_f < ALPHA_EXTERIOR_THRESHOLD

    if int(np.count_nonzero(ext_mask)) >= 16:
        ext_f = ext_mask.astype(np.float32)
        num = cv2.GaussianBlur(rgb_f * ext_f[..., None], (0, 0), sigmaX=WALL_BLUR_SIGMA_PX)
        den = cv2.GaussianBlur(ext_f, (0, 0), sigmaX=WALL_BLUR_SIGMA_PX)
        fallback_wall = np.median(rgb_f[ext_mask], axis=0).astype(np.float32)
        b_wall = np.where(
            den[..., None] > 1e-4,
            num / np.maximum(den[..., None], 1e-4),
            fallback_wall[None, None, :],
        )
    else:
        border_px = np.concatenate(
            [rgb_f[0, :, :], rgb_f[-1, :, :], rgb_f[:, 0, :], rgb_f[:, -1, :]], axis=0
        )
        fallback_wall = np.median(border_px, axis=0).astype(np.float32)
        b_wall = np.broadcast_to(fallback_wall[None, None, :], rgb_f.shape).copy()

    boundary = (alpha_f > ALPHA_EXTERIOR_THRESHOLD) & (alpha_f < ALPHA_SOLID_THRESHOLD)
    alpha_safe = np.maximum(alpha_f[..., None], DECONTAM_ALPHA_FLOOR)
    solved = np.clip((rgb_f - (1.0 - alpha_f[..., None]) * b_wall) / alpha_safe, 0.0, 1.0)
    fgr_f = np.where(boundary[..., None], solved, rgb_f)

    alpha_clean_f = np.where(alpha_f <= ALPHA_EXTERIOR_THRESHOLD, 0.0, np.clip(alpha_f, 0.0, 1.0))
    alpha_u8 = (alpha_clean_f * 255.0).round().clip(0, 255).astype(np.uint8)
    rgb_clean_u8 = (fgr_f * 255.0).round().clip(0, 255).astype(np.uint8)
    rgb_clean_u8[alpha_u8 == 0] = 0
    return rgb_clean_u8, alpha_u8


def fuse_rvm_with_vision_hull(
    rvm_alpha_f: NDArray[np.float32],
    vision_raw_mask_u8: NDArray[np.uint8],
) -> NDArray[np.float32]:
    """Suppress distant background artifacts outside the dilated Apple Vision person hull."""
    vis_bin = (vision_raw_mask_u8 > 16).astype(np.uint8)
    if int(np.count_nonzero(vis_bin)) < 16:
        return rvm_alpha_f
    ksize = max(5, VISION_DILATE_PX)
    vis_dil = cv2.dilate(vis_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize)))
    masked = np.where(vis_dil > 0, rvm_alpha_f, np.float32(0.0)).astype(np.float32)

    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats((masked > 0.1).astype(np.uint8))
    if n_lbl > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        keep = cv2.dilate(
            (lbl == largest).astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
        )
        masked = np.where(keep > 0, masked, np.float32(0.0)).astype(np.float32)
    return masked


def _load_pose_map_for_masking(
    dataset_dir: Path,
) -> tuple[
    tuple[float, float, float, float] | None,
    dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]],
    HeadRigAnchorsDocument | None,
]:
    """Load sparse_init camera intrinsics/poses and head_rig_anchors.json if present."""
    cams_txt = dataset_dir / "sparse_init/cameras.txt"
    imgs_txt = dataset_dir / "sparse_init/images.txt"
    anchors_p = dataset_dir / "head_rig_anchors.json"

    k_params: tuple[float, float, float, float] | None = None
    poses: dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
    anchors: HeadRigAnchorsDocument | None = None

    if cams_txt.is_file():
        for line in cams_txt.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                parts = s.split()
                k_params = (float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7]))
                break

    if imgs_txt.is_file():
        for line in imgs_txt.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or not s.endswith(".png"):
                continue
            parts = s.split()
            fid = int(parts[9].split("_")[1].split(".")[0])
            rot = colmap_qvec_to_rotmat(
                float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            )
            tvec = np.array([float(parts[5]), float(parts[6]), float(parts[7])], dtype=np.float64)
            poses[fid] = (rot, tvec)

    if anchors_p.is_file():
        anchors = HeadRigAnchorsDocument.model_validate_json(anchors_p.read_text(encoding="utf-8"))

    return k_params, poses, anchors


def _project_point_y(
    pt3d: NDArray[np.float64],
    rot: NDArray[np.float64],
    tvec: NDArray[np.float64],
    fy: float,
    cy: float,
    height_px: int,
) -> float:
    """Project a 3D COLMAP world point into image row pixel coordinate y."""
    pc = rot @ pt3d + tvec
    z_val = float(pc[2]) if abs(float(pc[2])) > 1e-4 else 1e-4
    v = fy * float(pc[1]) / z_val + cy
    return float(np.clip(v, 0.0, float(height_px - 1)))


def compute_ring_head_cut_rows(
    ring_type: OrbitRingType,
    alpha_u8: NDArray[np.uint8],
    k_params: tuple[float, float, float, float] | None,
    pose: tuple[NDArray[np.float64], NDArray[np.float64]] | None,
    anchors: HeadRigAnchorsDocument | None,
) -> tuple[float, float, float, float]:
    """Compute (brow_crown_y, chin_y, neck_cut_conf_y, jaw_neck_cut_colmap_y) for one frame.

    Projects calibrated 3D anatomical anchors from EYE_LEVEL head geometry across ALL 0..360 deg
    yaws, with silhouette-based fallback when sparse_init anchors are absent (e.g. unit tests).

    Args:
        ring_type: Orbit ring identifier.
        alpha_u8: Full-silhouette uint8 alpha mask of shape (H, W).
        k_params: Optional (fx, fy, cx, cy) pinhole parameters.
        pose: Optional (R_w2c, t_w2c) in centered COLMAP coordinates.
        anchors: Optional Stage A HeadRigAnchorsDocument.

    Returns:
        Tuple of (brow_crown_y, chin_y, neck_cut_conf_y, jaw_neck_cut_colmap_y).
    """
    h_px = alpha_u8.shape[0]
    ys = np.where(alpha_u8 >= COLMAP_MASK_ALPHA_THRESHOLD)[0]
    vmin = float(np.min(ys)) if len(ys) > 0 else 0.25 * float(h_px)
    vmax = float(np.max(ys)) if len(ys) > 0 else 0.99 * float(h_px)
    span = max(20.0, vmax - vmin)

    if k_params is not None and pose is not None and anchors is not None:
        _, fy, _, cy = k_params
        rot, tvec = pose
        chin_3d = np.asarray(anchors.chin_3d_init, dtype=np.float64)
        lm3d = np.asarray(anchors.landmarks_3d_init, dtype=np.float64)
        # Keep brow_crown_y ~10mm above eyebrows so 40px cosine feather stops above eyes
        brow_anchor = np.mean(lm3d[0:12], axis=0) - np.array([0.0, 0.010, 0.0], dtype=np.float64)
        brow_y = _project_point_y(brow_anchor, rot, tvec, fy, cy, h_px)
        chin_y = _project_point_y(chin_3d, rot, tvec, fy, cy, h_px)

        if ring_type == OrbitRingType.OVERHEAD:
            # Strict head-only COLMAP cut at jawline/chin above sweater collar across 0..360 yaws
            jaw_colmap_3d = chin_3d + np.array([0.0, -0.002, 0.016], dtype=np.float64)
            neck_conf_3d = chin_3d + np.array([0.0, 0.010, 0.018], dtype=np.float64)
            jaw_cut_colmap_y = _project_point_y(jaw_colmap_3d, rot, tvec, fy, cy, h_px)
            neck_cut_conf_y = _project_point_y(neck_conf_3d, rot, tvec, fy, cy, h_px)
        else:
            # Tight chin/jaw COLMAP mask on low angle; full submental neck-to-collar band in conf
            jaw_colmap_3d = chin_3d + np.array([0.0, 0.006, 0.012], dtype=np.float64)
            neck_conf_3d = chin_3d + np.array([0.0, 0.036, 0.042], dtype=np.float64)
            jaw_cut_colmap_y = max(
                chin_y + 4.0, _project_point_y(jaw_colmap_3d, rot, tvec, fy, cy, h_px)
            )
            neck_cut_conf_y = max(
                chin_y + 45.0, _project_point_y(neck_conf_3d, rot, tvec, fy, cy, h_px)
            )

        return brow_y, chin_y, neck_cut_conf_y, jaw_cut_colmap_y

    # Geometric silhouette fallback for synthetic/offline tests
    brow_y = vmin + 0.25 * span
    chin_y = vmin + 0.50 * span
    jaw_y = vmin + (0.52 * span if ring_type == OrbitRingType.OVERHEAD else 0.58 * span)
    return brow_y, chin_y, jaw_y + 15.0, jaw_y


def build_colmap_mask(
    ring_type: OrbitRingType,
    alpha_u8: NDArray[np.uint8],
    jaw_neck_cut_y: float,
) -> NDArray[np.uint8]:
    """Generate COLMAP SIFT mask (full portrait for EYE_LEVEL, rigid head-only for aux rings)."""
    mask = ((alpha_u8 >= COLMAP_MASK_ALPHA_THRESHOLD).astype(np.uint8)) * 255
    if ring_type != OrbitRingType.EYE_LEVEL:
        cut_row = int(np.clip(round(jaw_neck_cut_y), 1, mask.shape[0]))
        mask[cut_row:, :] = 0
    return mask


def build_confidence_mask(
    ring_type: OrbitRingType,
    alpha_u8: NDArray[np.uint8],
    brow_crown_y: float,
    chin_y: float,
    neck_cut_y: float,
) -> NDArray[np.uint8]:
    """Generate 3-state confidence mask (0..255) governing RGB and Alpha loss per ring.

    * EYE_LEVEL_ORBIT: 255 everywhere (canonical face, hair, neck, sweater).
    * OVERHEAD_ORBIT: 255 on crown/upper hair (y <= brow_crown_y, 40px cosine feather) AND
      exterior background (outside 15px-dilated full portrait mask), 0 elsewhere.
    * LOW_ANGLE_ORBIT: 255 on under-chin/submental jaw (chin_y <= y <= neck_cut_y, 35px cosine
      feather) AND exterior background (outside 15px-dilated full portrait mask), 0 elsewhere.
    """
    h_px, w_px = alpha_u8.shape[:2]
    if ring_type == OrbitRingType.EYE_LEVEL:
        return np.full((h_px, w_px), 255, dtype=np.uint8)

    sil = (alpha_u8 > 8).astype(np.uint8)
    ksize = 2 * CONF_EXTERIOR_DILATE_PX + 1
    dilated = cv2.dilate(sil, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize)))
    exterior = (dilated == 0).astype(np.float32)

    yy = np.arange(h_px, dtype=np.float32)[:, None]
    if ring_type == OrbitRingType.OVERHEAD:
        feather = float(OVERHEAD_CONF_FEATHER_PX)
        t_crown = np.clip((yy - float(brow_crown_y)) / feather, 0.0, 1.0)
        region_w = 0.5 * (1.0 + np.cos(np.pi * t_crown))
        region_2d = np.broadcast_to(region_w, (h_px, w_px))
    else:
        feather = float(LOW_ANGLE_CONF_FEATHER_PX)
        # Smooth ramp in below lips (~chin_y - 18 -> chin_y + 17) and out above sweater
        in_start = float(chin_y) - 0.5 * feather
        t_in = np.clip((yy - in_start) / feather, 0.0, 1.0)
        w_in = 0.5 * (1.0 - np.cos(np.pi * t_in))
        out_start = float(neck_cut_y) - feather
        t_out = np.clip((yy - out_start) / feather, 0.0, 1.0)
        w_out = 0.5 * (1.0 + np.cos(np.pi * t_out))
        region_w = np.minimum(w_in, w_out)
        region_2d = np.broadcast_to(region_w, (h_px, w_px))

    conf_f = np.clip(np.maximum(region_2d, exterior), 0.0, 1.0)
    return np.asarray((conf_f * 255.0).round().clip(0, 255), dtype=np.uint8)


def _compute_within_ring_exposure_diff(
    lumas: list[float],
    ring_types: list[OrbitRingType],
) -> float:
    """Compute mean adjacent foreground luma absolute difference within each orbit ring."""
    diffs: list[float] = []
    for idx in range(1, len(lumas)):
        if ring_types[idx] == ring_types[idx - 1]:
            diffs.append(abs(lumas[idx] - lumas[idx - 1]))
    return float(np.mean(diffs)) if diffs else 0.0


def run_stage_b_matting(
    dataset_dir: Path,
    stage_a_summary: StageASelectorSummary,
) -> StageBMattingSummary:
    """Execute Stage B: Local Guided-Filter Matting, Wall Decontamination & Confidence Masks."""
    images_dir = dataset_dir / "images"
    raw_masks_dir = dataset_dir / "raw_masks"
    masks_dir = dataset_dir / "masks"
    colmap_masks_dir = dataset_dir / "colmap_masks"
    conf_masks_dir = dataset_dir / "confidence_masks"
    for d in (masks_dir, colmap_masks_dir, conf_masks_dir):
        d.mkdir(parents=True, exist_ok=True)

    keyframes = stage_a_summary.keyframes
    backend_used = MattingBackendType.APPLE_VISION_GUIDED
    k_params, poses_map, anchors_doc = _load_pose_map_for_masking(dataset_dir)

    raw_lumas: list[float] = []
    ring_types: list[OrbitRingType] = []
    decontam_frames: list[tuple[int, OrbitRingType, NDArray[np.uint8], NDArray[np.uint8]]] = []

    for kf in keyframes:
        fid = kf.frame_id
        img_path = images_dir / kf.image_name
        raw_mask_path = raw_masks_dir / f"mask_{fid:06d}.png"
        rgb_u8 = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        raw_mask_u8 = (
            np.asarray(Image.open(raw_mask_path).convert("L"), dtype=np.uint8)
            if raw_mask_path.is_file()
            else np.full(rgb_u8.shape[:2], 255, dtype=np.uint8)
        )

        alpha_u8_gf = guided_filter_alpha(rgb_u8, raw_mask_u8, radius=10, eps=1e-3)
        alpha_f = alpha_u8_gf.astype(np.float32) / 255.0

        fgr_u8, alpha_u8 = decontaminate_foreground_rgb(rgb_u8, alpha_f)
        fg_mask = alpha_u8 > 128
        fg_gray = np.asarray(cv2.cvtColor(fgr_u8, cv2.COLOR_RGB2GRAY), dtype=np.uint8)
        fg_luma = float(np.mean(fg_gray[fg_mask])) if int(np.count_nonzero(fg_mask)) > 16 else 128.0
        raw_lumas.append(fg_luma)
        ring_types.append(kf.ring_type)
        decontam_frames.append((fid, kf.ring_type, fgr_u8, alpha_u8))

    # Gentle per-ring exposure smoothing (clamped within +/-2.5% to preserve true skin tone)
    ring_target_luma: dict[OrbitRingType, float] = {}
    for ring in (OrbitRingType.EYE_LEVEL, OrbitRingType.OVERHEAD, OrbitRingType.LOW_ANGLE):
        vals = [lu for lu, rt in zip(raw_lumas, ring_types, strict=True) if rt == ring]
        if vals:
            ring_target_luma[ring] = float(np.median(vals))
    canonical_luma = ring_target_luma.get(
        OrbitRingType.EYE_LEVEL, float(np.median(raw_lumas)) if raw_lumas else 128.0
    )

    exp_before = _compute_within_ring_exposure_diff(raw_lumas, ring_types)
    after_lumas: list[float] = []
    cov_ratios: list[float] = []

    for idx, (fid, ring_type, fgr_u8, alpha_u8) in enumerate(decontam_frames):
        raw_lu = max(raw_lumas[idx], 1.0)
        gain = float(
            np.clip(
                canonical_luma / raw_lu,
                1.0 - MAX_EXPOSURE_GAIN_DELTA,
                1.0 + MAX_EXPOSURE_GAIN_DELTA,
            )
        )
        fg_adj = np.clip(fgr_u8.astype(np.float32) * gain, 0.0, 255.0).round().astype(np.uint8)
        fg_adj[alpha_u8 == 0] = 0

        rgba = np.dstack([fg_adj, alpha_u8])
        Image.fromarray(rgba, mode="RGBA").save(
            images_dir / f"frame_{fid:06d}.png", compress_level=1
        )
        Image.fromarray(alpha_u8, mode="L").save(
            masks_dir / f"mask_{fid:06d}.png", compress_level=1
        )

        brow_y, chin_y, neck_conf_y, jaw_colmap_y = compute_ring_head_cut_rows(
            ring_type=ring_type,
            alpha_u8=alpha_u8,
            k_params=k_params,
            pose=poses_map.get(fid),
            anchors=anchors_doc,
        )
        colmap_mask = build_colmap_mask(ring_type, alpha_u8, jaw_colmap_y)
        Image.fromarray(colmap_mask, mode="L").save(
            colmap_masks_dir / f"frame_{fid:06d}.png.png", compress_level=1
        )

        conf_mask = build_confidence_mask(
            ring_type=ring_type,
            alpha_u8=alpha_u8,
            brow_crown_y=brow_y,
            chin_y=chin_y,
            neck_cut_y=neck_conf_y,
        )
        Image.fromarray(conf_mask, mode="L").save(
            conf_masks_dir / f"conf_{fid:06d}.png", compress_level=1
        )

        fg_mask = alpha_u8 > 128
        after_gray = np.asarray(cv2.cvtColor(fg_adj, cv2.COLOR_RGB2GRAY), dtype=np.uint8)
        after_luma = (
            float(np.mean(after_gray[fg_mask])) if int(np.count_nonzero(fg_mask)) > 16 else raw_lu
        )
        after_lumas.append(after_luma)
        cov_ratios.append(float(np.mean(alpha_u8 > 24)))

    exp_after = _compute_within_ring_exposure_diff(after_lumas, ring_types)
    summary = StageBMattingSummary(
        dataset_dir=str(dataset_dir),
        backend_used=backend_used,
        processed_frames=len(keyframes),
        guided_filter_radius=10,
        mean_foreground_coverage_ratio=float(np.mean(cov_ratios)) if cov_ratios else 0.0,
        within_ring_exposure_diff_before=exp_before,
        within_ring_exposure_diff_after=exp_after,
    )
    (dataset_dir / "stage_b_summary.json").write_text(
        summary.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return summary
