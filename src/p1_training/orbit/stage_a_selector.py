"""Stage A: 3-Ring Dense Sector Selection, Blink Rejection, Rigid Ring Init & 35-deg Presets."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pydantic import BaseModel, Field
from scipy.spatial.transform import Rotation

from p1_training.orbit.coordinate_transforms import (
    arkit_sensor_c2w_to_portrait_arkit_c2w,
    compute_angular_speed_rad_s,
    compute_orbit_yaw_pitch_deg,
    convert_sensor_intrinsics_to_portrait,
    intrinsics_to_matrix,
    parse_arkit_c2w_matrix,
    portrait_arkit_c2w_to_colmap_w2c,
    rotmat_to_colmap_qvec,
    triangulate_gaze_center,
    umeyama_similarity_alignment,
)
from p1_training.orbit.enums import FacialLandmarkRegion, OrbitRingType, TakeIdentifier
from p1_training.orbit.schemas import (
    PinholeIntrinsics,
    RawFrameJsonlRecord,
    ReferencePresetView,
    SelectedKeyframe,
    StageASelectorSummary,
)

# Variable-density azimuthal binning:
# - EYE_LEVEL: 64 bins x 2.5 deg in frontal/oblique [-80, +80) + 56 bins in back [80, 280) = 120
# - OVERHEAD: 54 uniform sectors (~48 populated across ~309 deg arc)
# - LOW_ANGLE: 48 uniform sectors (~44 populated across ~341 deg arc)
EYE_FRONT_HALF_ARC_DEG: float = 80.0
EYE_FRONT_BINS: int = 64
EYE_BACK_BINS: int = 56
EYE_TOTAL_SECTORS: int = EYE_FRONT_BINS + EYE_BACK_BINS
OVERHEAD_SECTORS: int = 54
OVERHEAD_TARGET_MAX: int = 48
LOW_ANGLE_SECTORS: int = 48
LOW_ANGLE_TARGET_MAX: int = 44

SECTORS_PER_RING: int = EYE_TOTAL_SECTORS
SECTOR_WIDTH_DEG: float = 360.0 / float(SECTORS_PER_RING)
MAX_ANGULAR_SPEED_RAD_S: float = 1.45
ANGULAR_SPEED_PENALTY_GAIN: float = 0.35
BLINK_EAR_THRESHOLD: float = 0.210
FRONTAL_CANDIDATE_MAX_YAW_DEG: float = 75.0
CANDIDATES_PER_FRONTAL_SECTOR: int = 4
CANDIDATE_MIN_FRAME_GAP: int = 3
SEAM_ANCHOR_YAW_DEG: float = 180.0

RING_TAKE_MAPPING: tuple[tuple[TakeIdentifier, OrbitRingType], ...] = (
    (TakeIdentifier.TAKE_0001, OrbitRingType.EYE_LEVEL),
    (TakeIdentifier.TAKE_0002, OrbitRingType.OVERHEAD),
    (TakeIdentifier.TAKE_0003, OrbitRingType.LOW_ANGLE),
)

LANDMARK_REGION_ORDER: tuple[FacialLandmarkRegion, ...] = (
    FacialLandmarkRegion.LEFT_EYEBROW,
    FacialLandmarkRegion.RIGHT_EYEBROW,
    FacialLandmarkRegion.LEFT_EYE,
    FacialLandmarkRegion.RIGHT_EYE,
    FacialLandmarkRegion.NOSE_CREST,
    FacialLandmarkRegion.NOSE,
    FacialLandmarkRegion.OUTER_LIPS,
    FacialLandmarkRegion.INNER_LIPS,
)

VISION_EXTRA_FACE_CONTOUR_KEY: str = "faceContour"
VISION_EXTRA_BBOX_KEY: str = "bbox"
VISION_CHIN_CONTOUR_INDEX: int = 8
LANDMARK_COUNT: int = 58
MIN_PNP_SOLVE_FRAMES: int = 3
PNP_REPROJ_ERROR_PX: float = 10.0


@dataclass(slots=True)
class CandidateFrameMeta:
    """Candidate video frame metadata before and during sector selection."""

    take_id: TakeIdentifier
    ring_type: OrbitRingType
    source_frame_index: int
    sector_index: int
    yaw_deg: float
    pitch_deg: float
    angular_speed_rad_s: float
    c2w_portrait_centered: NDArray[np.float64]
    intrinsics_portrait: PinholeIntrinsics


@dataclass(slots=True)
class VisionFrameAnalysis:
    """Per-frame Apple Vision facial detection bundle."""

    ear: float
    landmarks_58: NDArray[np.float64] | None
    chin_2d: tuple[float, float] | None
    face_bbox_xyxy: tuple[float, float, float, float] | None


class VisionFrameCacheRecord(BaseModel):
    """Serializable per-frame Vision detection cached for Stages B and C."""

    frame_id: int = Field(..., ge=0, description="Dataset frame index")
    ear: float = Field(..., ge=0.0, description="Average Eye Aspect Ratio")
    face_bbox_xyxy: list[float] = Field(..., min_length=4, max_length=4, description="Bbox xyxy")
    chin_2d: list[float] | None = Field(default=None, description="2D chin point [u, v]")
    landmarks_58: list[list[float]] = Field(..., description="58x2 2D facial landmarks")


class HeadRigAnchorsDocument(BaseModel):
    """Sidecar 3D head anchors and frontal Vision detections written by Stage A."""

    landmarks_3d_init: list[list[float]] = Field(..., description="58x3 initial COLMAP points")
    chin_3d_init: list[float] = Field(..., min_length=3, max_length=3, description="3D chin pt")
    brow_3d_init: list[float] = Field(..., min_length=3, max_length=3, description="3D brow pt")
    detections: dict[str, VisionFrameCacheRecord] = Field(
        default_factory=dict, description="Cached Vision detections keyed by str(frame_id)"
    )


def compute_covisible_sharpness_score(rgb_portrait: NDArray[np.uint8]) -> float:
    """Compute contrast-normalized foreground Laplacian and Sobel gradient sharpness score.

    Weights the upper head/portrait region more heavily than the lower sweater so crisp
    facial features and hair strands dominate frame ranking while remaining monotonic across
    arbitrary test images.

    Args:
        rgb_portrait: Full-frame 1080x1920 portrait RGB uint8 array.

    Returns:
        Positive float sharpness score.
    """
    h_px, w_px = rgb_portrait.shape[:2]
    y0, y1 = int(0.12 * h_px), int(0.88 * h_px)
    x0, x1 = int(0.18 * w_px), int(0.82 * w_px)
    roi_gray = cv2.cvtColor(rgb_portrait[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    thumb = cv2.resize(
        roi_gray,
        (max(16, roi_gray.shape[1] // 2), max(16, roi_gray.shape[0] // 2)),
        interpolation=cv2.INTER_AREA,
    )
    thumb_f = thumb.astype(np.float64)
    mean_luma = max(float(np.mean(thumb_f)), 12.0)
    lap = np.asarray(cv2.Laplacian(thumb_f, cv2.CV_64F, ksize=3), dtype=np.float64)
    gx = np.asarray(cv2.Sobel(thumb_f, cv2.CV_64F, 1, 0, ksize=3), dtype=np.float64)
    gy = np.asarray(cv2.Sobel(thumb_f, cv2.CV_64F, 0, 1, ksize=3), dtype=np.float64)

    th = thumb_f.shape[0]
    head_cut = max(4, int(0.68 * th))
    weights = np.ones((th, 1), dtype=np.float64)
    weights[:head_cut, :] = 1.4
    weights[head_cut:, :] = 0.4
    w_norm = weights / float(np.mean(weights))

    lap_energy = float(np.mean((lap * lap) * w_norm))
    grad_energy = float(np.mean((gx * gx + gy * gy) * w_norm))
    return float((0.65 * lap_energy + 0.35 * grad_energy) / (mean_luma * 0.04))


def select_seamless_360_window(
    yaws_deg: Sequence[float],
) -> tuple[int, int]:
    """Find a contiguous 360-deg window that keeps the frontal face arc [-60, +60] seamless.

    Args:
        yaws_deg: Sequence of per-frame yaw angles in [0, 360).

    Returns:
        Inclusive frame index bounds (start_idx, end_idx).
    """
    n_frames = len(yaws_deg)
    if n_frames <= 2:
        return 0, max(0, n_frames - 1)
    unwrapped = np.rad2deg(np.unwrap(np.deg2rad(np.asarray(yaws_deg, dtype=np.float64))))
    total_span = float(abs(unwrapped[-1] - unwrapped[0]))
    if total_span <= 368.0:
        return 0, n_frames - 1

    best_pair = (0, n_frames - 1)
    best_seam_dist_from_front = -1.0
    for i in range(n_frames):
        target_unwrapped = (
            unwrapped[i] + 360.0 if unwrapped[-1] >= unwrapped[0] else unwrapped[i] - 360.0
        )
        j_candidates = np.where(
            (unwrapped >= target_unwrapped)
            if unwrapped[-1] >= unwrapped[0]
            else (unwrapped <= target_unwrapped)
        )[0]
        if len(j_candidates) == 0:
            continue
        j = int(j_candidates[0])
        seam_yaw = float(yaws_deg[i]) % 360.0
        dist_from_front = min(seam_yaw, 360.0 - seam_yaw)
        if dist_from_front > best_seam_dist_from_front:
            best_seam_dist_from_front = dist_from_front
            best_pair = (i, min(n_frames - 1, j + 2))
    return best_pair


def compute_eye_aspect_ratio(
    left_eye_pts: NDArray[np.float64],
    right_eye_pts: NDArray[np.float64],
) -> float:
    """Compute average Eye Aspect Ratio (EAR) from Apple Vision 2D eye contour points."""

    def _single_ear(pts: NDArray[np.float64]) -> float:
        if pts.shape[0] < 4:
            return 0.30
        width = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
        height = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
        return height / max(width, 1e-4)

    return 0.5 * (_single_ear(left_eye_pts) + _single_ear(right_eye_pts))


def assign_ring_sector(ring_type: OrbitRingType, yaw_deg: float) -> int:
    """Map an azimuth angle in [0, 360) to a ring-specific sector index.

    EYE_LEVEL uses 2.5-deg spacing across the frontal/oblique [-80, +80) arc (64 sectors)
    and ~3.57-deg spacing across [80, 280) (56 sectors) for 120 total sectors.
    OVERHEAD uses 54 uniform sectors (~48 populated); LOW_ANGLE uses 48 uniform sectors (~44).

    Args:
        ring_type: Orbit ring identifier.
        yaw_deg: Azimuth angle in [0, 360).

    Returns:
        Non-negative integer sector index within the ring.
    """
    yaw_norm = yaw_deg % 360.0
    if ring_type == OrbitRingType.EYE_LEVEL:
        rel_front = (yaw_norm + EYE_FRONT_HALF_ARC_DEG) % 360.0
        front_span = 2.0 * EYE_FRONT_HALF_ARC_DEG
        if rel_front < front_span:
            front_step = front_span / float(EYE_FRONT_BINS)
            return min(EYE_FRONT_BINS - 1, int(rel_front // front_step))
        rel_back = (yaw_norm - EYE_FRONT_HALF_ARC_DEG) % 360.0
        back_span = 360.0 - front_span
        back_step = back_span / float(EYE_BACK_BINS)
        return min(EYE_TOTAL_SECTORS - 1, EYE_FRONT_BINS + int(rel_back // back_step))
    if ring_type == OrbitRingType.OVERHEAD:
        step = 360.0 / float(OVERHEAD_SECTORS)
        return min(OVERHEAD_SECTORS - 1, int(yaw_norm // step))
    step = 360.0 / float(LOW_ANGLE_SECTORS)
    return min(LOW_ANGLE_SECTORS - 1, int(yaw_norm // step))


def _compile_and_run_vision_swift(
    image_paths: dict[int, Path],
    raw_mask_paths: dict[int, Path] | None = None,
) -> dict[int, VisionFrameAnalysis]:
    """Compile and invoke macOS Apple Vision helper for segmentation, 58 landmarks, and chin."""
    swift_source = r"""
import Foundation
import Vision
import AppKit
import CoreImage

let args = CommandLine.arguments
let segReq = VNGeneratePersonSegmentationRequest()
segReq.qualityLevel = .accurate
segReq.outputPixelFormat = kCVPixelFormatType_OneComponent8
let ciCtx = CIContext()

var idx = 1
while idx + 2 < args.count {
    let key = args[idx]
    let inPath = args[idx + 1]
    let outMaskPath = args[idx + 2]
    idx += 3
    guard let nsImg = NSImage(contentsOfFile: inPath),
          let cgImg = nsImg.cgImage(
              forProposedRect: nil, context: nil, hints: nil
          ) else { continue }
    let w = Double(cgImg.width)
    let h = Double(cgImg.height)
    let faceReq = VNDetectFaceLandmarksRequest()
    let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
    if outMaskPath == "-" {
        try? handler.perform([faceReq])
    } else {
        try? handler.perform([segReq, faceReq])
        if let obs = segReq.results?.first {
            let maskCI = CIImage(cvPixelBuffer: obs.pixelBuffer)
            let sx = CGFloat(cgImg.width) / maskCI.extent.width
            let sy = CGFloat(cgImg.height) / maskCI.extent.height
            let scaled = maskCI.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
            let cropRect = CGRect(x: 0, y: 0, width: cgImg.width, height: cgImg.height)
            if let outCG = ciCtx.createCGImage(scaled, from: cropRect) {
                let rep = NSBitmapImageRep(cgImage: outCG)
                if let png = rep.representation(using: .png, properties: [:]) {
                    try? png.write(to: URL(fileURLWithPath: outMaskPath))
                }
            }
        }
    }

    guard let face = faceReq.results?.first, let lm = face.landmarks else { continue }
    func regionPts(_ region: VNFaceLandmarkRegion2D?) -> [[Double]]? {
        guard let r = region, r.pointCount > 0 else { return nil }
        let pts = r.pointsInImage(imageSize: CGSize(width: w, height: h))
        var out: [[Double]] = []
        for p in pts {
            out.append([Double(p.x), h - Double(p.y)])
        }
        return out
    }
    var rec: [String: Any] = ["id": Int(key) ?? -1]
    rec["bbox"] = [
        Double(face.boundingBox.minX) * w,
        (1.0 - Double(face.boundingBox.maxY)) * h,
        Double(face.boundingBox.maxX) * w,
        (1.0 - Double(face.boundingBox.minY)) * h,
    ]
    if let le = regionPts(lm.leftEye) { rec["leftEye"] = le }
    if let re = regionPts(lm.rightEye) { rec["rightEye"] = re }
    if let leb = regionPts(lm.leftEyebrow) { rec["leftEyebrow"] = leb }
    if let reb = regionPts(lm.rightEyebrow) { rec["rightEyebrow"] = reb }
    if let nose = regionPts(lm.nose) { rec["nose"] = nose }
    if let nc = regionPts(lm.noseCrest) { rec["noseCrest"] = nc }
    if let ol = regionPts(lm.outerLips) { rec["outerLips"] = ol }
    if let il = regionPts(lm.innerLips) { rec["innerLips"] = il }
    if let fc = regionPts(lm.faceContour) { rec["faceContour"] = fc }
    if let data = try? JSONSerialization.data(withJSONObject: rec),
       let s = String(data: data, encoding: .utf8) {
        print(s)
    }
}
"""
    results: dict[int, VisionFrameAnalysis] = {}
    if not image_paths:
        return results
    region_keys = [r.value for r in LANDMARK_REGION_ORDER]

    with tempfile.TemporaryDirectory() as tmp_dir:
        swift_file = Path(tmp_dir) / "vision_helper.swift"
        bin_file = Path(tmp_dir) / "vision_helper"
        swift_file.write_text(swift_source, encoding="utf-8")
        subprocess.run(["/usr/bin/swiftc", "-O", str(swift_file), "-o", str(bin_file)], check=True)

        sorted_fids = sorted(image_paths)
        batch_size = 90
        for start in range(0, len(sorted_fids), batch_size):
            cmd = [str(bin_file)]
            for fid in sorted_fids[start : start + batch_size]:
                mask_arg = (
                    str(raw_mask_paths[fid].resolve())
                    if raw_mask_paths is not None and fid in raw_mask_paths
                    else "-"
                )
                cmd.extend([str(fid), str(image_paths[fid].resolve()), mask_arg])
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            for line in proc.stdout.splitlines():
                if not line.strip():
                    continue
                payload_raw: object = json.loads(line)
                if not isinstance(payload_raw, dict):
                    continue
                payload: dict[str, object] = payload_raw
                fid_val = int(str(payload["id"]))

                ear_val = 0.30
                le_raw = payload.get(FacialLandmarkRegion.LEFT_EYE.value)
                re_raw = payload.get(FacialLandmarkRegion.RIGHT_EYE.value)
                if isinstance(le_raw, list) and isinstance(re_raw, list):
                    le_arr = np.asarray(le_raw, dtype=np.float64)
                    re_arr = np.asarray(re_raw, dtype=np.float64)
                    ear_val = compute_eye_aspect_ratio(le_arr, re_arr)

                lm_arr: NDArray[np.float64] | None = None
                if all(isinstance(payload.get(k), list) for k in region_keys):
                    pts_list: list[list[float]] = []
                    for k in region_keys:
                        reg = payload[k]
                        if isinstance(reg, list):
                            pts_list.extend(reg)
                    arr_58 = np.asarray(pts_list, dtype=np.float64)
                    if arr_58.shape == (LANDMARK_COUNT, 2):
                        lm_arr = arr_58

                chin_pt: tuple[float, float] | None = None
                fc_raw = payload.get(VISION_EXTRA_FACE_CONTOUR_KEY)
                if isinstance(fc_raw, list) and len(fc_raw) > VISION_CHIN_CONTOUR_INDEX:
                    c_pair = fc_raw[VISION_CHIN_CONTOUR_INDEX]
                    if isinstance(c_pair, list) and len(c_pair) == 2:
                        chin_pt = (float(c_pair[0]), float(c_pair[1]))

                bbox_tuple: tuple[float, float, float, float] | None = None
                bb_raw = payload.get(VISION_EXTRA_BBOX_KEY)
                if isinstance(bb_raw, list) and len(bb_raw) == 4:
                    bbox_tuple = (
                        float(bb_raw[0]),
                        float(bb_raw[1]),
                        float(bb_raw[2]),
                        float(bb_raw[3]),
                    )

                results[fid_val] = VisionFrameAnalysis(
                    ear=ear_val,
                    landmarks_58=lm_arr,
                    chin_2d=chin_pt,
                    face_bbox_xyxy=bbox_tuple,
                )
    return results


def run_apple_vision_segmentation_and_landmarks(
    image_paths: dict[int, Path],
    raw_mask_paths: dict[int, Path] | None = None,
) -> tuple[dict[int, NDArray[np.float64]], dict[int, float]]:
    """Run compiled macOS Swift Apple Vision person segmentation (.accurate) and 58 landmarks.

    Args:
        image_paths: Mapping from frame_id to full-frame 1080x1920 portrait PNG path.
        raw_mask_paths: Optional mapping from frame_id to output raw person segmentation mask path.

    Returns:
        Tuple of (landmarks_58_map, ear_map).
    """
    analyses = _compile_and_run_vision_swift(image_paths, raw_mask_paths)
    landmarks_58: dict[int, NDArray[np.float64]] = {}
    ear_scores: dict[int, float] = {}
    for fid, rec in analyses.items():
        ear_scores[fid] = rec.ear
        if rec.landmarks_58 is not None:
            landmarks_58[fid] = rec.landmarks_58
    return landmarks_58, ear_scores


def triangulate_3d_points_dlt(
    observations: Sequence[Sequence[tuple[NDArray[np.float64], NDArray[np.float64], float]]],
) -> NDArray[np.float64]:
    """Triangulate M 3D points via weighted normalized Direct Linear Transform.

    Args:
        observations: Outer length M; each inner entry is (P [3x4], uv [2], weight).

    Returns:
        Array of shape (M, 3) in COLMAP world coordinates.
    """
    pts3d = np.zeros((len(observations), 3), dtype=np.float64)
    for idx, obs_list in enumerate(observations):
        if len(obs_list) < 2:
            continue
        rows: list[NDArray[np.float64]] = []
        for p_mat, uv, w in obs_list:
            sqrt_w = float(np.sqrt(max(w, 1e-6)))
            rows.append(sqrt_w * (float(uv[0]) * p_mat[2] - p_mat[0]))
            rows.append(sqrt_w * (float(uv[1]) * p_mat[2] - p_mat[1]))
        a_mat = np.asarray(rows, dtype=np.float64)
        _, _, vt = np.linalg.svd(a_mat, full_matrices=False)
        x_h = vt[-1]
        pts3d[idx] = x_h[:3] / (x_h[3] if abs(float(x_h[3])) > 1e-9 else 1e-9)
    return pts3d


def align_auxiliary_rings_rigid_pose_only(
    c2w_portrait_map: dict[int, NDArray[np.float64]],
    k_map: dict[int, NDArray[np.float64]],
    ring_map: dict[int, OrbitRingType],
    yaw_map: dict[int, float],
    landmarks_58: dict[int, NDArray[np.float64]],
    chin_2d_map: dict[int, tuple[float, float]],
) -> tuple[dict[int, NDArray[np.float64]], HeadRigAnchorsDocument | None, float, int]:
    """Compute rigid 6-DoF ring-level alignment for OVERHEAD and LOW_ANGLE with zero 2D warping.

    Uses EYE_LEVEL_ORBIT frontal detections to triangulate initial 3D landmarks, then aligns
    each auxiliary ring's ARKit camera trajectory rigidly via solvePnPRansac with
    ExtrinsicGuess (preserving continuous within-ring ARKit motion and leaving images untouched).

    Args:
        c2w_portrait_map: Initial centered portrait ARKit c2w matrices per frame_id.
        k_map: 3x3 portrait intrinsic matrices per frame_id.
        ring_map: OrbitRingType per frame_id.
        yaw_map: Azimuth yaw angle in [0, 360) per frame_id.
        landmarks_58: Detected 58 2D facial landmarks per frame_id.
        chin_2d_map: Detected 2D chin coordinates per frame_id.

    Returns:
        Tuple of (aligned_c2w_portrait_map, anchors_doc, eye_median_reproj_px, frontal_cnt).
    """
    d_flip = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)
    w2c_init: dict[int, NDArray[np.float64]] = {
        fid: np.asarray(np.linalg.inv(c2w_portrait_map[fid] @ d_flip), dtype=np.float64)
        for fid in c2w_portrait_map
    }

    frontal_fids = [
        fid
        for fid in sorted(c2w_portrait_map)
        if fid in landmarks_58 and min(yaw_map[fid], 360.0 - yaw_map[fid]) <= 40.0
    ]
    eye_frontal = [
        fid
        for fid in frontal_fids
        if ring_map[fid] == OrbitRingType.EYE_LEVEL
        and min(yaw_map[fid], 360.0 - yaw_map[fid]) <= 32.0
    ]
    if len(eye_frontal) < 3:
        eye_frontal = [fid for fid in frontal_fids if ring_map[fid] == OrbitRingType.EYE_LEVEL]
    if len(eye_frontal) < 3:
        eye_frontal = frontal_fids
    if len(eye_frontal) < 2:
        return c2w_portrait_map, None, 0.0, len(frontal_fids)

    obs_58: list[list[tuple[NDArray[np.float64], NDArray[np.float64], float]]] = [
        [] for _ in range(LANDMARK_COUNT)
    ]
    obs_chin: list[tuple[NDArray[np.float64], NDArray[np.float64], float]] = []
    for fid in eye_frontal:
        r_mat = w2c_init[fid][:3, :3]
        t_vec = w2c_init[fid][:3, 3]
        p_mat = k_map[fid] @ np.hstack([r_mat, t_vec[:, None]])
        yaw_dist = min(yaw_map[fid], 360.0 - yaw_map[fid])
        weight = 1.0 / (1.0 + (yaw_dist / 25.0) ** 2)
        for j in range(LANDMARK_COUNT):
            obs_58[j].append((p_mat, landmarks_58[fid][j], weight))
        if fid in chin_2d_map:
            obs_chin.append((p_mat, np.asarray(chin_2d_map[fid], dtype=np.float64), weight))

    pts3d_face = triangulate_3d_points_dlt(obs_58)
    # In ARKit centered coordinates (+Y is up), add +5mm Y so brow anchor sits cleanly above brows
    brow_3d = np.mean(pts3d_face[0:12], axis=0) + np.array([0.0, 0.005, 0.0], dtype=np.float64)
    if len(obs_chin) >= 2:
        chin_3d = triangulate_3d_points_dlt([obs_chin])[0]
    else:
        subnasale = np.mean(pts3d_face[30:38], axis=0)
        mouth_center = np.mean(pts3d_face[38:58], axis=0)
        chin_3d = mouth_center + 1.35 * (mouth_center - subnasale)

    errs_eye: list[float] = []
    for fid in eye_frontal:
        pc = (w2c_init[fid][:3, :3] @ pts3d_face.T).T + w2c_init[fid][:3, 3]
        up = k_map[fid][0, 0] * pc[:, 0] / pc[:, 2] + k_map[fid][0, 2]
        vp = k_map[fid][1, 1] * pc[:, 1] / pc[:, 2] + k_map[fid][1, 2]
        errs_eye.append(
            float(np.median(np.hypot(up - landmarks_58[fid][:, 0], vp - landmarks_58[fid][:, 1])))
        )
    med_eye_err = float(np.median(errs_eye)) if errs_eye else 0.0

    # Rigid 6-DoF ring-level alignment per auxiliary ring (NO per-frame warping, NO 2D remap)
    w2c_aligned = {fid: w2c_init[fid].copy() for fid in w2c_init}
    for target_ring in (OrbitRingType.OVERHEAD, OrbitRingType.LOW_ANGLE):
        ring_fids = [
            fid
            for fid in sorted(c2w_portrait_map)
            if ring_map[fid] == target_ring
            and fid in landmarks_58
            and min(yaw_map[fid], 360.0 - yaw_map[fid]) <= 45.0
        ]
        deltas_r: list[NDArray[np.float64]] = []
        deltas_t: list[NDArray[np.float64]] = []
        for fid in ring_fids:
            r_init = w2c_init[fid][:3, :3]
            t_init = w2c_init[fid][:3, 3]
            rvec_init, _ = cv2.Rodrigues(r_init)
            tvec_init = t_init.reshape(3, 1).copy()
            ok, rvec, tvec, _ = cv2.solvePnPRansac(
                pts3d_face,
                landmarks_58[fid],
                k_map[fid],
                None,
                rvec=rvec_init,
                tvec=tvec_init,
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE,
                reprojectionError=PNP_REPROJ_ERROR_PX,
            )
            if not ok:
                continue
            r_pnp_raw, _ = cv2.Rodrigues(rvec)
            r_pnp = np.asarray(r_pnp_raw, dtype=np.float64)
            t_vec_pnp = np.asarray(tvec, dtype=np.float64).reshape(3)
            c_head = -r_pnp.T @ t_vec_pnp
            c_ark = -r_init.T @ t_init
            r_delta = np.asarray(r_pnp.T @ r_init, dtype=np.float64)
            t_delta = np.asarray(c_head - r_delta @ c_ark, dtype=np.float64)
            deltas_r.append(r_delta)
            deltas_t.append(t_delta)

        if len(deltas_r) >= MIN_PNP_SOLVE_FRAMES:
            quats = np.asarray([Rotation.from_matrix(r_m).as_quat() for r_m in deltas_r])
            for k in range(len(quats)):
                if float(np.dot(quats[k], quats[0])) < 0.0:
                    quats[k] = -quats[k]
            q_mean = quats.mean(axis=0)
            q_mean /= max(float(np.linalg.norm(q_mean)), 1e-12)
            r_rigid = Rotation.from_quat(q_mean).as_matrix()
            t_rigid = np.median(np.asarray(deltas_t, dtype=np.float64), axis=0)
        elif len(ring_fids) >= MIN_PNP_SOLVE_FRAMES:
            ring_obs: list[list[tuple[NDArray[np.float64], NDArray[np.float64], float]]] = [
                [] for _ in range(LANDMARK_COUNT)
            ]
            for fid in ring_fids:
                p_mat = k_map[fid] @ np.hstack([w2c_init[fid][:3, :3], w2c_init[fid][:3, 3:4]])
                for j in range(LANDMARK_COUNT):
                    ring_obs[j].append((p_mat, landmarks_58[fid][j], 1.0))
            pts3d_ring = triangulate_3d_points_dlt(ring_obs)
            _, r_rigid, _ = umeyama_similarity_alignment(pts3d_ring, pts3d_face)
            t_rigid = pts3d_face.mean(axis=0) - r_rigid @ pts3d_ring.mean(axis=0)
        else:
            continue

        for fid in sorted(w2c_init):
            if ring_map[fid] != target_ring:
                continue
            r_c2w_new = r_rigid @ w2c_init[fid][:3, :3].T
            c_old = -w2c_init[fid][:3, :3].T @ w2c_init[fid][:3, 3]
            c_new = r_rigid @ c_old + t_rigid
            w2c_new = np.eye(4, dtype=np.float64)
            w2c_new[:3, :3] = r_c2w_new.T
            w2c_new[:3, 3] = -r_c2w_new.T @ c_new
            w2c_aligned[fid] = w2c_new

    aligned_c2w_portrait: dict[int, NDArray[np.float64]] = {
        fid: np.linalg.inv(w2c_aligned[fid]) @ d_flip for fid in w2c_aligned
    }
    flip_yz = np.array([1.0, -1.0, -1.0], dtype=np.float64)
    pts3d_colmap = pts3d_face * flip_yz[None, :]
    chin_colmap = chin_3d * flip_yz
    brow_colmap = brow_3d * flip_yz
    anchors_doc = HeadRigAnchorsDocument(
        landmarks_3d_init=[[float(v) for v in pt] for pt in pts3d_colmap],
        chin_3d_init=[float(v) for v in chin_colmap],
        brow_3d_init=[float(v) for v in brow_colmap],
        detections={},
    )
    return aligned_c2w_portrait, anchors_doc, med_eye_err, len(frontal_fids)


def _select_ring_frames_blink_free(
    take_id: TakeIdentifier,
    ring_type: OrbitRingType,
    video_path: Path,
    all_yaws: Sequence[float],
    all_ang_speeds: Sequence[float],
    w_start: int,
    w_end: int,
) -> tuple[list[tuple[int, float, float, int, NDArray[np.uint8]]], int]:
    """Decode ring video once, rank sector candidates, and reject frontal blinks first."""
    sector_candidates: dict[int, list[tuple[float, float, int, NDArray[np.uint8]]]] = {}
    cap = cv2.VideoCapture(str(video_path))
    frame_idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        if w_start <= frame_idx <= w_end and all_ang_speeds[frame_idx] <= MAX_ANGULAR_SPEED_RAD_S:
            rgb_raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb_portrait = (
                np.ascontiguousarray(np.rot90(rgb_raw, k=-1), dtype=np.uint8)
                if rgb_raw.shape[1] > rgb_raw.shape[0]
                else np.ascontiguousarray(rgb_raw, dtype=np.uint8)
            )
            sharp = compute_covisible_sharpness_score(rgb_portrait)
            score = sharp / (1.0 + ANGULAR_SPEED_PENALTY_GAIN * all_ang_speeds[frame_idx])
            sec_id = assign_ring_sector(ring_type, all_yaws[frame_idx])
            yaw_abs = min(all_yaws[frame_idx], 360.0 - all_yaws[frame_idx])
            is_frontal = yaw_abs <= FRONTAL_CANDIDATE_MAX_YAW_DEG
            max_keep = CANDIDATES_PER_FRONTAL_SECTOR if is_frontal else 2
            cand_list = sector_candidates.setdefault(sec_id, [])
            cand_list.append((score, sharp, frame_idx, rgb_portrait))
            if len(cand_list) > max_keep:
                cand_list.sort(key=lambda item: item[0], reverse=True)
                kept = [cand_list[0]]
                for cand in cand_list[1:]:
                    if all(abs(cand[2] - prev[2]) >= CANDIDATE_MIN_FRAME_GAP for prev in kept):
                        kept.append(cand)
                        if len(kept) >= max_keep:
                            break
                sector_candidates[sec_id] = kept
        frame_idx += 1
    cap.release()

    # Pre-check EAR on frontal sector candidates BEFORE finalizing winners
    frontal_check_paths: dict[int, Path] = {}
    blink_rejected = 0
    cand_lookup: dict[int, tuple[int, tuple[float, float, int, NDArray[np.uint8]]]] = {}
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        probe_id = 0
        for sec_id in sorted(sector_candidates):
            cands = sorted(sector_candidates[sec_id], key=lambda item: item[0], reverse=True)
            best_fidx = cands[0][2]
            best_yaw = min(all_yaws[best_fidx], 360.0 - all_yaws[best_fidx])
            if best_yaw <= FRONTAL_CANDIDATE_MAX_YAW_DEG:
                for cand in cands:
                    p = tmp_path / f"{take_id.value}_{probe_id:04d}.png"
                    Image.fromarray(cand[3]).save(p, compress_level=1)
                    frontal_check_paths[probe_id] = p
                    cand_lookup[probe_id] = (sec_id, cand)
                    probe_id += 1
        ear_by_fidx: dict[int, float] = {}
        if frontal_check_paths:
            analyses = _compile_and_run_vision_swift(frontal_check_paths, None)
            for pid, analysis in analyses.items():
                _, cand = cand_lookup[pid]
                ear_by_fidx[cand[2]] = analysis.ear

    ring_selected: list[tuple[int, float, float, int, NDArray[np.uint8]]] = []
    for sec_id in sorted(sector_candidates):
        cands = sorted(sector_candidates[sec_id], key=lambda item: item[0], reverse=True)
        chosen: tuple[float, float, int, NDArray[np.uint8]] | None = None
        for idx_c, cand in enumerate(cands):
            ear_val = ear_by_fidx.get(cand[2], 0.30)
            if ear_val >= BLINK_EAR_THRESHOLD:
                chosen = cand
                if idx_c > 0:
                    blink_rejected += idx_c
                break
        if chosen is None:
            chosen = max(cands, key=lambda item: ear_by_fidx.get(item[2], 0.30))
        score, sharp, fidx, rgb_p = chosen
        ring_selected.append((sec_id, score, sharp, fidx, rgb_p))

    target_max: int | None = None
    if ring_type == OrbitRingType.OVERHEAD:
        target_max = OVERHEAD_TARGET_MAX
    elif ring_type == OrbitRingType.LOW_ANGLE:
        target_max = LOW_ANGLE_TARGET_MAX
    if target_max is not None and len(ring_selected) > target_max:
        # Keep evenly spaced sectors around the ring while favoring highest score
        keep_indices = np.linspace(0, len(ring_selected) - 1, target_max, dtype=int)
        ring_selected = [ring_selected[int(i)] for i in keep_indices]

    # Order from just past 180 deg back-of-head so sequential_matcher crosses 0 deg front smoothly
    ring_selected.sort(key=lambda item: (all_yaws[item[3]] - SEAM_ANCHOR_YAW_DEG) % 360.0)
    return ring_selected, blink_rejected


def run_stage_a_selector(
    samples_orbit_dir: Path,
    dataset_dir: Path,
    web_public_dir: Path,
    apply_face_pose_refinement: bool = False,
) -> StageASelectorSummary:
    """Execute Stage A: 3-Ring Dense Sector Selection, Blink Rejection & 35-deg Telephoto Presets.

    NEVER performs any 2D pixel warping (cv2.remap). Strictly preserves 1080x1920 raw pinhole
    camera geometry (`face_pose_refinement_applied = False` always).

    Args:
        samples_orbit_dir: Path to samples/appearance_orbit directory.
        dataset_dir: Target dataset directory where images/, raw_masks/, sparse_init/ are written.
        web_public_dir: Path to avatar-360-web/public for exporting preset reference images.
        apply_face_pose_refinement: Compatibility arg only; 2D warping is strictly disabled.

    Returns:
        StageASelectorSummary containing per-ring counts, gaze centers, and calibrated keyframes.
    """
    _ = apply_face_pose_refinement
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    (dataset_dir / "images").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "raw_masks").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "sparse_init").mkdir(parents=True, exist_ok=True)
    ref_views_dir = web_public_dir / "ref-views"
    ref_views_dir.mkdir(parents=True, exist_ok=True)

    # 1. Solve per-ring gaze intersection center in ARKit world space
    ring_gaze_centers: dict[TakeIdentifier, NDArray[np.float64]] = {}
    ring_raw_records: dict[TakeIdentifier, list[RawFrameJsonlRecord]] = {}
    for take_id, _ in RING_TAKE_MAPPING:
        frames_jsonl = samples_orbit_dir / "takes" / take_id.value / "frames.jsonl"
        rows = [
            RawFrameJsonlRecord.model_validate_json(line)
            for line in frames_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        ring_raw_records[take_id] = rows
        c2w_list = [parse_arkit_c2w_matrix(r.camera_to_world) for r in rows]
        ring_gaze_centers[take_id] = triangulate_gaze_center(c2w_list)

    ref_center = ring_gaze_centers[TakeIdentifier.TAKE_0001]
    ring_offsets_m: dict[str, list[float]] = {
        ring_type.value: [float(v) for v in (ref_center - ring_gaze_centers[take_id])]
        for take_id, ring_type in RING_TAKE_MAPPING
    }

    selected_meta: list[CandidateFrameMeta] = []
    selected_rgb: list[NDArray[np.uint8]] = []
    blink_rejected_total = 0

    # 2. Per-ring seamless 360 window + blink-free dense sector selection
    for take_id, ring_type in RING_TAKE_MAPPING:
        rows = ring_raw_records[take_id]
        subj_center = ring_gaze_centers[take_id]

        all_yaws: list[float] = []
        all_pitches: list[float] = []
        all_c2w_portrait: list[NDArray[np.float64]] = []
        all_ang_speeds: list[float] = []
        all_intrinsics: list[PinholeIntrinsics] = []

        prev_c2w: NDArray[np.float64] | None = None
        prev_t = 0.0
        for row in rows:
            c2w_sensor = parse_arkit_c2w_matrix(row.camera_to_world)
            c2w_p = arkit_sensor_c2w_to_portrait_arkit_c2w(c2w_sensor, subj_center)
            t_sec = row.relative_seconds
            dt = max(1e-3, t_sec - prev_t) if prev_c2w is not None else 0.0333
            ang_speed = compute_angular_speed_rad_s(prev_c2w, c2w_p, dt)
            prev_c2w = c2w_p
            prev_t = t_sec

            yaw_deg, pitch_deg = compute_orbit_yaw_pitch_deg(c2w_p[:3, 3])
            intri_p = convert_sensor_intrinsics_to_portrait(row.intrinsics)

            all_yaws.append(yaw_deg)
            all_pitches.append(pitch_deg)
            all_c2w_portrait.append(c2w_p)
            all_ang_speeds.append(ang_speed)
            all_intrinsics.append(intri_p)

        w_start, w_end = select_seamless_360_window(all_yaws)
        ring_selected, ring_blinks = _select_ring_frames_blink_free(
            take_id=take_id,
            ring_type=ring_type,
            video_path=samples_orbit_dir / "takes" / take_id.value / "video.mp4",
            all_yaws=all_yaws,
            all_ang_speeds=all_ang_speeds,
            w_start=w_start,
            w_end=w_end,
        )
        blink_rejected_total += ring_blinks

        for sec_id, _, _, s_idx, rgb_p in ring_selected:
            selected_meta.append(
                CandidateFrameMeta(
                    take_id=take_id,
                    ring_type=ring_type,
                    source_frame_index=s_idx,
                    sector_index=sec_id,
                    yaw_deg=all_yaws[s_idx],
                    pitch_deg=all_pitches[s_idx],
                    angular_speed_rad_s=all_ang_speeds[s_idx],
                    c2w_portrait_centered=all_c2w_portrait[s_idx],
                    intrinsics_portrait=all_intrinsics[s_idx],
                )
            )
            selected_rgb.append(rgb_p)

    # 3. Save unmodified full-frame RGB images and run Vision segmentation + facial detections
    img_paths: dict[int, Path] = {}
    raw_mask_paths: dict[int, Path] = {}
    sharpness_map: dict[int, float] = {}
    for fid, rgb_p in enumerate(selected_rgb):
        img_p = dataset_dir / "images" / f"frame_{fid:06d}.png"
        msk_p = dataset_dir / "raw_masks" / f"mask_{fid:06d}.png"
        Image.fromarray(rgb_p).save(img_p, compress_level=1)
        img_paths[fid] = img_p
        raw_mask_paths[fid] = msk_p
        sharpness_map[fid] = compute_covisible_sharpness_score(rgb_p)

    analyses = _compile_and_run_vision_swift(img_paths, raw_mask_paths)
    landmarks_58: dict[int, NDArray[np.float64]] = {}
    chin_2d_map: dict[int, tuple[float, float]] = {}
    ear_map: dict[int, float] = {}
    for fid, rec in analyses.items():
        ear_map[fid] = rec.ear
        if rec.ear < BLINK_EAR_THRESHOLD:
            blink_rejected_total += 1
        if rec.landmarks_58 is not None:
            landmarks_58[fid] = rec.landmarks_58
        if rec.chin_2d is not None:
            chin_2d_map[fid] = rec.chin_2d

    # 4. Rigid ring-level 6-DoF pose initialization ONLY (zero 2D warping!)
    c2w_init_map = {
        fid: selected_meta[fid].c2w_portrait_centered for fid in range(len(selected_meta))
    }
    k_map = {
        fid: intrinsics_to_matrix(selected_meta[fid].intrinsics_portrait)
        for fid in range(len(selected_meta))
    }
    ring_map = {fid: selected_meta[fid].ring_type for fid in range(len(selected_meta))}
    yaw_map = {fid: selected_meta[fid].yaw_deg for fid in range(len(selected_meta))}

    c2w_refined_map, anchors_doc, eye_err_px, frontal_cnt = align_auxiliary_rings_rigid_pose_only(
        c2w_portrait_map=c2w_init_map,
        k_map=k_map,
        ring_map=ring_map,
        yaw_map=yaw_map,
        landmarks_58=landmarks_58,
        chin_2d_map=chin_2d_map,
    )
    if anchors_doc is not None:
        cached_dets: dict[str, VisionFrameCacheRecord] = {}
        for fid, rec in analyses.items():
            if rec.landmarks_58 is not None and rec.face_bbox_xyxy is not None:
                cached_dets[str(fid)] = VisionFrameCacheRecord(
                    frame_id=fid,
                    ear=rec.ear,
                    face_bbox_xyxy=[float(v) for v in rec.face_bbox_xyxy],
                    chin_2d=[float(rec.chin_2d[0]), float(rec.chin_2d[1])]
                    if rec.chin_2d is not None
                    else None,
                    landmarks_58=[[float(x), float(y)] for x, y in rec.landmarks_58],
                )
        anchors_doc.detections = cached_dets
        (dataset_dir / "head_rig_anchors.json").write_text(
            anchors_doc.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )

    # 5. Use median EYE_LEVEL intrinsics and write COLMAP sparse_init/{cameras,images,points3D}.txt
    eye_intris = [
        m.intrinsics_portrait for m in selected_meta if m.ring_type == OrbitRingType.EYE_LEVEL
    ] or [m.intrinsics_portrait for m in selected_meta]
    med_fx = float(np.median([i.fx for i in eye_intris]))
    med_fy = float(np.median([i.fy for i in eye_intris]))
    med_cx = float(np.median([i.cx for i in eye_intris]))
    med_cy = float(np.median([i.cy for i in eye_intris]))
    med_intri = PinholeIntrinsics(
        width_px=eye_intris[0].width_px,
        height_px=eye_intris[0].height_px,
        fx=med_fx,
        fy=med_fy,
        cx=med_cx,
        cy=med_cy,
    )
    cam_txt = (
        "# Camera list with one line of data per camera:\n"
        f"1 PINHOLE {med_intri.width_px} {med_intri.height_px} "
        f"{med_intri.fx:.6f} {med_intri.fy:.6f} {med_intri.cx:.6f} {med_intri.cy:.6f}\n"
    )
    (dataset_dir / "sparse_init/cameras.txt").write_text(cam_txt, encoding="utf-8")

    keyframes_out: list[SelectedKeyframe] = []
    img_lines = ["# Image list with two lines of data per image:"]
    for fid, meta in enumerate(selected_meta):
        c2w_ref = c2w_refined_map[fid]
        r_w2c, t_w2c = portrait_arkit_c2w_to_colmap_w2c(c2w_ref)
        qvec = rotmat_to_colmap_qvec(r_w2c)
        ear_val = ear_map.get(fid, 0.30)
        is_blink = ear_val < BLINK_EAR_THRESHOLD
        sharp_val = sharpness_map[fid]
        sel_score = (sharp_val / (1.0 + ANGULAR_SPEED_PENALTY_GAIN * meta.angular_speed_rad_s)) * (
            0.2 if is_blink else 1.0
        )
        img_name = f"frame_{fid:06d}.png"
        q_str = " ".join(f"{float(v):.8f}" for v in qvec)
        t_str = " ".join(f"{float(v):.8f}" for v in t_w2c)
        img_lines.append(f"{fid + 1} {q_str} {t_str} 1 {img_name}")
        img_lines.append("")

        keyframes_out.append(
            SelectedKeyframe(
                frame_id=fid,
                image_name=img_name,
                take_id=meta.take_id,
                ring_type=meta.ring_type,
                source_frame_index=meta.source_frame_index,
                sector_index=meta.sector_index,
                yaw_deg=meta.yaw_deg,
                pitch_deg=meta.pitch_deg,
                angular_speed_rad_s=meta.angular_speed_rad_s,
                sharpness_score=sharp_val,
                eye_aspect_ratio=ear_val,
                is_blinking=is_blink,
                selection_score=sel_score,
                intrinsics_portrait=med_intri,
                c2w_arkit_centered=[float(v) for v in c2w_ref.ravel(order="C")],
                qvec_colmap_w2c=[float(v) for v in qvec],
                tvec_colmap_w2c=[float(v) for v in t_w2c],
            )
        )

    (dataset_dir / "sparse_init/images.txt").write_text(
        "\n".join(img_lines) + "\n", encoding="utf-8"
    )
    (dataset_dir / "sparse_init/points3D.txt").write_text("# 3D point list\n", encoding="utf-8")

    # 6. Export 8 preset reference views matched to 35-deg vertical FOV portrait telephoto distances
    preset_specs: tuple[tuple[str, str, OrbitRingType, float, float, float], ...] = (
        ("front_closeup", "正脸特写 0°", OrbitRingType.EYE_LEVEL, 0.0, 2.0, 0.76),
        ("front_halfbody", "正脸半身 0°", OrbitRingType.EYE_LEVEL, 0.0, 2.0, 1.08),
        ("front_left_45", "左前 45°", OrbitRingType.EYE_LEVEL, 45.0, 2.0, 1.08),
        ("left_90", "左侧 90°", OrbitRingType.EYE_LEVEL, 90.0, 2.0, 1.10),
        ("back_180", "后脑发丝 180°", OrbitRingType.EYE_LEVEL, 180.0, 0.0, 1.10),
        ("right_270", "右侧 270°", OrbitRingType.EYE_LEVEL, 270.0, 2.0, 1.10),
        ("overhead_front", "俯视发旋 +22°", OrbitRingType.OVERHEAD, 0.0, 22.0, 1.06),
        ("low_angle_front", "仰视下颌 -12°", OrbitRingType.LOW_ANGLE, 0.0, -12.0, 1.00),
    )
    preset_views_out: list[ReferencePresetView] = []
    for pid, label, target_ring, target_yaw, target_pitch, dist_m in preset_specs:
        ring_kfs = [k for k in keyframes_out if k.ring_type == target_ring]
        best_kf = min(
            ring_kfs,
            key=lambda k: abs((k.yaw_deg - target_yaw + 180.0) % 360.0 - 180.0),
        )
        ref_filename = f"{pid}.jpg"
        ref_dst = ref_views_dir / ref_filename
        im_src = Image.open(img_paths[best_kf.frame_id]).convert("RGB")
        im_src.resize((540, 960), Image.Resampling.LANCZOS).save(ref_dst, quality=92)
        preset_views_out.append(
            ReferencePresetView(
                preset_id=pid,
                label=label,
                yaw_deg=best_kf.yaw_deg,
                pitch_deg=target_pitch,
                distance_m=dist_m,
                reference_image_url=f"/ref-views/{ref_filename}",
                source_frame_id=best_kf.frame_id,
            )
        )

    per_ring_counts = {
        ring_type.value: len([k for k in keyframes_out if k.ring_type == ring_type])
        for _, ring_type in RING_TAKE_MAPPING
    }
    summary = StageASelectorSummary(
        dataset_dir=str(dataset_dir),
        total_selected_frames=len(keyframes_out),
        per_ring_counts=per_ring_counts,
        reference_gaze_center_arkit_m=[float(v) for v in ref_center],
        ring_center_offsets_m=ring_offsets_m,
        blink_rejected_count=blink_rejected_total,
        frontal_58_landmark_frames=frontal_cnt,
        face_pose_refinement_applied=False,
        face_58_reproj_error_before_median_px=eye_err_px,
        face_58_reproj_error_after_median_px=eye_err_px,
        keyframes=keyframes_out,
        preset_views=preset_views_out,
    )
    (dataset_dir / "stage_a_summary.json").write_text(
        summary.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return summary
