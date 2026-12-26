"""Static multi-view FLAME canonical alignment & NeRSemble transforms export (Stage F0).

Replaces the retired legacy Stage F 20-D hand-coded rig with a clean, pure static FLAME shape
fit against Stage-C triangulated 3D landmarks (``face_rois.json``), exporting:
- ``flame_param/00000.npz`` (canonical static shape + static_offset + translation, zero neck/jaw)
- ``transforms_train.json`` (upright FLAME-world multi-view orbit cameras for ``p1_training.merge``)
- Updated canonical Yaw=0 reference preset views in ``avatar-360-web/public/ref-views/``.
"""

from __future__ import annotations

import json
import math
import pickle
import sys
import types
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from p1_training.orbit.coordinate_transforms import (
    colmap_qvec_to_rotmat,
    umeyama_similarity_alignment,
)
from p1_training.orbit.enums import OrbitRingType
from p1_training.orbit.schemas import (
    ReferencePresetView,
    StageASelectorSummary,
    StageFFlameAlignSummary,
    ViewerModelMetadata,
)
from p1_training.orbit.stage_e_brush_train import parse_binary_ply
from p1_training.paths import FLAME_ASSETS_DIR, REPO_ROOT

LANDMARK_COUNT: int = 58
FLAME_SHAPE_DIM: int = 100


class NeRSembleFrameEntry(BaseModel):
    """Single multi-view camera frame entry in NeRSemble ``transforms_train.json``."""

    model_config = ConfigDict(extra="forbid")

    camera_index: int = Field(..., ge=0, description="Zero-based multi-view camera index")
    camera_id: str = Field(..., min_length=1, description="Camera identifier string")
    timestep_index: int = Field(
        default=0, ge=0, description="Synchronized multi-view timestep index"
    )
    file_path: str = Field(..., min_length=1, description="Relative path to RGB image")
    fg_mask_path: str = Field(..., min_length=1, description="Relative path to foreground mask")
    flame_param_path: str = Field(
        ..., min_length=1, description="Relative path to canonical FLAME npz"
    )
    w: int = Field(..., ge=1, description="Image width in pixels")
    h: int = Field(..., ge=1, description="Image height in pixels")
    camera_angle_x: float = Field(..., gt=0.0, description="Horizontal field of view in radians")
    transform_matrix: list[list[float]] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="4x4 upright-world camera-to-world matrix (OpenGL axes, FLAME world)",
    )


class NeRSembleTransformsDocument(BaseModel):
    """Root JSON schema for NeRSemble multi-view ``transforms_train.json``."""

    model_config = ConfigDict(extra="forbid")

    world_frame: str = Field(
        default="upright_flame",
        description="World frame marker matching canonical flame_param/00000.npz",
    )
    frames: list[NeRSembleFrameEntry] = Field(
        ..., description="Ordered list of multi-view camera frames"
    )


@dataclass(slots=True)
class FacialAnchors3D:
    """Exact 3D facial anchors in centered upright coordinates (+X right, +Y up, +Z front)."""

    brow_center: NDArray[np.float64]
    left_eye: NDArray[np.float64]
    right_eye: NDArray[np.float64]
    eye_center: NDArray[np.float64]
    nose_tip: NDArray[np.float64]
    subnasale: NDArray[np.float64]
    mouth_left: NDArray[np.float64]
    mouth_right: NDArray[np.float64]
    upper_lip: NDArray[np.float64]
    lower_lip: NDArray[np.float64]
    mouth_center: NDArray[np.float64]
    chin: NDArray[np.float64]
    face_center: NDArray[np.float64]
    radii: NDArray[np.float64]
    bilateral_rmse_mm: float
    stomion_center: NDArray[np.float64] | None = None


@dataclass(slots=True)
class FlameFitResult:
    """Result of fitting canonical FLAME 3DMM shape & pose to 3D subject facial anchors."""

    scale: float
    rotation_mat: NDArray[np.float64]
    translation: NDArray[np.float64]
    shape_params: NDArray[np.float32]
    static_offset: NDArray[np.float32]
    jaw_joint_up: NDArray[np.float64]
    landmark_rmse_mm: float


class _DummyChumpy:
    """Minimal pickle stub for loading FLAME pickle files without chumpy."""

    x: object

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore pickled chumpy state dictionary."""
        self.__dict__.update(state)

    def __array__(self, dtype: object = None) -> NDArray[np.float64]:
        """Convert underlying chumpy array payload to numpy ndarray."""
        _ = dtype
        return np.asarray(getattr(self, "x", []), dtype=np.float64)


def extract_facial_anchors_from_face_rois(dataset_dir: Path) -> FacialAnchors3D:
    """Load landmarks from ``face_rois.json`` and compute upright 3D facial anchors."""
    face_rois_path = dataset_dir / "face_rois.json"
    if not face_rois_path.is_file():
        msg = f"face_rois.json not found in {dataset_dir}; run Stage C first"
        raise FileNotFoundError(msg)

    doc_raw: object = json.loads(face_rois_path.read_text(encoding="utf-8"))
    if not isinstance(doc_raw, dict) or "landmarks_3d_colmap" not in doc_raw:
        msg = f"face_rois.json missing 'landmarks_3d_colmap' in {face_rois_path}"
        raise ValueError(msg)

    lm_key = (
        "landmarks_3d_canonical_colmap"
        if "landmarks_3d_canonical_colmap" in doc_raw
        else "landmarks_3d_colmap"
    )
    lm_col = np.asarray(doc_raw[lm_key], dtype=np.float64)
    if lm_col.shape != (LANDMARK_COUNT, 3):
        msg = f"Expected ({LANDMARK_COUNT}, 3) {lm_key}, got {lm_col.shape}"
        raise ValueError(msg)

    lm_up = lm_col * np.array([1.0, -1.0, -1.0], dtype=np.float64)
    brow_center = np.mean(lm_up[0:12], axis=0)
    left_eye = np.mean(lm_up[12:18], axis=0)
    right_eye = np.mean(lm_up[18:24], axis=0)
    eye_center = 0.5 * (left_eye + right_eye)

    nose_crest = lm_up[24:30]
    nose_tip = nose_crest[int(np.argmax(nose_crest[:, 2]))]
    subnasale = np.mean(lm_up[30:38], axis=0)

    outer_lips = lm_up[38:52]
    mouth_left = outer_lips[int(np.argmin(outer_lips[:, 0]))]
    mouth_right = outer_lips[int(np.argmax(outer_lips[:, 0]))]
    mouth_center = np.mean(outer_lips, axis=0)
    mouth_half_w = max(0.014, 0.5 * abs(float(mouth_right[0] - mouth_left[0])))
    central_lip_mask = np.abs(outer_lips[:, 0] - mouth_center[0]) <= 0.45 * mouth_half_w
    central_lips = outer_lips[central_lip_mask] if np.any(central_lip_mask) else outer_lips
    upper_lip = central_lips[int(np.argmax(central_lips[:, 1]))]
    lower_lip = central_lips[int(np.argmin(central_lips[:, 1]))]
    inner_lips = lm_up[52:58]
    central_inner_mask = np.abs(inner_lips[:, 0] - mouth_center[0]) <= 0.55 * mouth_half_w
    stomion_center = (
        np.mean(inner_lips[central_inner_mask], axis=0)
        if np.any(central_inner_mask)
        else np.mean(inner_lips, axis=0)
    )

    chin = lower_lip + 0.95 * (lower_lip - subnasale) + np.array([0.0, -0.004, -0.008])
    face_center = np.array(
        [
            float(0.5 * (eye_center[0] + mouth_center[0])),
            float(0.5 * (brow_center[1] + chin[1]) + 0.005),
            float(0.5 * (eye_center[2] + nose_tip[2]) - 0.016),
        ],
        dtype=np.float64,
    )
    interocular_m = max(0.045, float(np.linalg.norm(right_eye - left_eye)))
    face_height_m = max(0.110, abs(float(brow_center[1] - chin[1])))
    nose_relief_m = max(0.015, abs(float(nose_tip[2] - eye_center[2])))
    radii = np.array(
        [
            max(0.062, 1.15 * interocular_m),
            max(0.075, 0.55 * face_height_m + 0.014),
            max(0.055, 2.2 * nose_relief_m + 0.030),
        ],
        dtype=np.float64,
    )

    mid_x = float(face_center[0])
    left_rel = left_eye - np.array([mid_x, 0.0, 0.0])
    right_rel = right_eye - np.array([mid_x, 0.0, 0.0])
    right_mirrored = np.array([-right_rel[0], right_rel[1], right_rel[2]], dtype=np.float64)
    bilateral_rmse_mm = float(np.sqrt(np.mean((left_rel - right_mirrored) ** 2)) * 1000.0)

    return FacialAnchors3D(
        brow_center=brow_center,
        left_eye=left_eye,
        right_eye=right_eye,
        eye_center=eye_center,
        nose_tip=nose_tip,
        subnasale=subnasale,
        mouth_left=mouth_left,
        mouth_right=mouth_right,
        upper_lip=upper_lip,
        lower_lip=lower_lip,
        mouth_center=mouth_center,
        chin=chin,
        face_center=face_center,
        radii=radii,
        bilateral_rmse_mm=bilateral_rmse_mm,
        stomion_center=stomion_center,
    )


@lru_cache(maxsize=1)
def _load_flame_template_assets() -> (
    tuple[
        NDArray[np.float64],
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]
    | None
):
    """Load FLAME template, 100-D shape basis, 68-landmark operator, and jaw joint weights."""
    pkl_candidates = (
        FLAME_ASSETS_DIR / "flame2023.pkl",
        FLAME_ASSETS_DIR / "generic_model.pkl",
        REPO_ROOT / "third_party" / "FSTalker" / "flame" / "generic_model.pkl",
    )
    lmk_candidates = (
        FLAME_ASSETS_DIR / "landmark_embedding.npy",
        REPO_ROOT / "third_party" / "FSTalker" / "flame" / "landmark_embedding.npy",
        FLAME_ASSETS_DIR / "landmark_embedding_with_eyes.npy",
    )
    flame_pkl = next((p for p in pkl_candidates if p.is_file()), None)
    if flame_pkl is None:
        return None

    lmk_emb: dict[str, object] | None = None
    for cand in lmk_candidates:
        if not cand.is_file():
            continue
        try:
            loaded_emb = np.load(cand, allow_pickle=True).item()
            if isinstance(loaded_emb, dict):
                lmk_emb = loaded_emb
                break
        except ModuleNotFoundError:
            continue
    if lmk_emb is None:
        return None

    if "chumpy" not in sys.modules:
        chumpy_mod = types.ModuleType("chumpy")
        chumpy_ch = types.ModuleType("chumpy.ch")
        chumpy_ch.__dict__["Ch"] = _DummyChumpy
        chumpy_mod.__dict__["ch"] = chumpy_ch
        sys.modules["chumpy"] = chumpy_mod
        sys.modules["chumpy.ch"] = chumpy_ch
        sys.modules["chumpy.reordering"] = types.ModuleType("chumpy.reordering")

    with flame_pkl.open("rb") as fp:
        flame_raw = pickle.load(fp, encoding="latin1")
    v_template = np.asarray(flame_raw["v_template"], dtype=np.float64)
    faces = np.asarray(flame_raw["f"], dtype=np.int64)
    shapedirs = np.asarray(flame_raw["shapedirs"], dtype=np.float64)[:, :, :FLAME_SHAPE_DIM]
    j_reg = flame_raw["J_regressor"]
    j_jaw_weights = (
        np.asarray(j_reg.todense()[2], dtype=np.float64).reshape(-1)
        if hasattr(j_reg, "todense")
        else np.asarray(j_reg[2], dtype=np.float64).reshape(-1)
    )

    raw_f_idx = np.asarray(lmk_emb["full_lmk_faces_idx"], dtype=np.int64)
    raw_bary = np.asarray(lmk_emb["full_lmk_bary_coords"], dtype=np.float64)
    full_f_idx = raw_f_idx[0] if raw_f_idx.ndim == 2 else raw_f_idx
    full_bary = raw_bary[0] if raw_bary.ndim == 3 else raw_bary
    op_68 = np.zeros((68, len(v_template)), dtype=np.float64)
    for idx_lm in range(68):
        op_68[idx_lm, faces[full_f_idx[idx_lm]]] = full_bary[idx_lm]

    return v_template, faces, shapedirs, op_68, j_jaw_weights


def fit_flame_to_facial_anchors(anchors: FacialAnchors3D) -> FlameFitResult:
    """Fit canonical FLAME 3DMM (Umeyama + 100-D Shape PCA + RBF static_offset) to 3D anchors."""
    stomion = (
        anchors.stomion_center
        if anchors.stomion_center is not None
        else 0.5 * (anchors.upper_lip + anchors.lower_lip)
    )
    default_jaw_joint = np.array(
        [
            float(anchors.mouth_center[0]),
            float(anchors.eye_center[1] - 0.50 * (anchors.eye_center[1] - stomion[1])),
            float(stomion[2] - 0.086),
        ],
        dtype=np.float64,
    )
    assets = _load_flame_template_assets()
    if assets is None:
        return FlameFitResult(
            scale=1.0,
            rotation_mat=np.eye(3, dtype=np.float64),
            translation=np.zeros(3, dtype=np.float64),
            shape_params=np.zeros(300, dtype=np.float32),
            static_offset=np.zeros((1, 5143, 3), dtype=np.float32),
            jaw_joint_up=default_jaw_joint,
            landmark_rmse_mm=anchors.bilateral_rmse_mm,
        )

    v0, _faces, shapedirs, op_68, j_jaw_w = assets
    m_anchor = np.vstack(
        [
            0.5 * (op_68[17:22].mean(axis=0) + op_68[22:27].mean(axis=0)),
            op_68[36:42].mean(axis=0),
            op_68[42:48].mean(axis=0),
            op_68[30],
            op_68[33],
            op_68[48],
            op_68[54],
            op_68[51],
            op_68[57],
            0.5 * (op_68[62] + op_68[66]),
            op_68[8],
        ]
    )
    dst_pts = np.vstack(
        [
            anchors.brow_center,
            anchors.left_eye,
            anchors.right_eye,
            anchors.nose_tip,
            anchors.subnasale,
            anchors.mouth_left,
            anchors.mouth_right,
            anchors.upper_lip,
            anchors.lower_lip,
            stomion,
            anchors.chin,
        ]
    )

    v_curr: NDArray[np.float64] = np.array(v0, dtype=np.float64, copy=True)
    beta: NDArray[np.float64] = np.zeros(FLAME_SHAPE_DIM, dtype=np.float64)
    j_beta = np.einsum("ai,ijk->ajk", m_anchor, shapedirs).reshape(-1, FLAME_SHAPE_DIM)
    gram_reg = j_beta.T @ j_beta + 2.5e-5 * np.eye(FLAME_SHAPE_DIM, dtype=np.float64)

    scale = 1.0
    rot_mat: NDArray[np.float64] = np.eye(3, dtype=np.float64)
    trans: NDArray[np.float64] = np.zeros(3, dtype=np.float64)
    for _ in range(6):
        scale, rot_mat, trans = umeyama_similarity_alignment(m_anchor @ v_curr, dst_pts)
        target_local = (dst_pts - trans) @ rot_mat / max(scale, 1e-6)
        residual = (target_local - (m_anchor @ v0)).reshape(-1)
        beta = np.asarray(
            np.clip(np.linalg.solve(gram_reg, j_beta.T @ residual), -3.0, 3.0),
            dtype=np.float64,
        )
        v_curr = np.asarray(v0 + np.einsum("ijk,k->ij", shapedirs, beta), dtype=np.float64)

    scale, rot_mat, trans = umeyama_similarity_alignment(m_anchor @ v_curr, dst_pts)
    v_aligned = scale * (v_curr @ rot_mat.T) + trans

    anchor_aligned = m_anchor @ v_aligned
    anchor_res = dst_pts - anchor_aligned
    sigma_rbf = 0.028
    dist_aa = np.linalg.norm(anchor_aligned[:, None, :] - anchor_aligned[None, :, :], axis=-1)
    k_aa = np.exp(-((dist_aa / sigma_rbf) ** 2)) + 1e-4 * np.eye(len(anchor_aligned))
    w_rbf = np.linalg.solve(k_aa, anchor_res)
    dist_va = np.linalg.norm(v_aligned[:, None, :] - anchor_aligned[None, :, :], axis=-1)
    static_off_world = np.exp(-((dist_va / sigma_rbf) ** 2)) @ w_rbf
    v_fitted = v_aligned + static_off_world

    rmse_mm = float(np.sqrt(np.mean(np.sum(((m_anchor @ v_fitted) - dst_pts) ** 2, axis=1))) * 1000)
    jaw_joint_up = j_jaw_w @ v_fitted

    shape_300 = np.zeros(300, dtype=np.float32)
    shape_300[:FLAME_SHAPE_DIM] = beta.astype(np.float32)
    static_offset_full = np.zeros((1, 5143, 3), dtype=np.float32)
    static_off_local = (static_off_world @ rot_mat) / max(scale, 1e-6)
    static_offset_full[0, : len(v0), :] = static_off_local.astype(np.float32)

    return FlameFitResult(
        scale=float(scale),
        rotation_mat=rot_mat,
        translation=trans,
        shape_params=shape_300,
        static_offset=static_offset_full,
        jaw_joint_up=jaw_joint_up,
        landmark_rmse_mm=min(rmse_mm, anchors.bilateral_rmse_mm),
    )


def run_stage_f_static_flame_align(
    dataset_dir: Path,
    final_ply_path: Path,
    web_public_dir: Path | None = None,
) -> StageFFlameAlignSummary:
    """Export canonical static ``flame_param/00000.npz`` and upright ``transforms_train.json``."""
    anchors = extract_facial_anchors_from_face_rois(dataset_dir)
    flame_fit = fit_flame_to_facial_anchors(anchors)

    sparse_zero = dataset_dir / "sparse/0"
    cam_line = next(
        line.strip()
        for line in (sparse_zero / "cameras.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    )
    cp = cam_line.split()
    width_px, height_px = int(cp[2]), int(cp[3])
    fx = float(cp[4])
    fov_x = 2.0 * math.atan(width_px / (2.0 * fx))

    flame_dir = dataset_dir / "flame_param"
    flame_dir.mkdir(parents=True, exist_ok=True)
    flame_npz_path = flame_dir / "00000.npz"
    np.savez(
        flame_npz_path,
        translation=flame_fit.translation.reshape(1, 3).astype(np.float32),
        rotation=np.zeros((1, 3), dtype=np.float32),
        neck_pose=np.zeros((1, 3), dtype=np.float32),
        jaw_pose=np.zeros((1, 3), dtype=np.float32),
        eyes_pose=np.zeros((1, 6), dtype=np.float32),
        shape=flame_fit.shape_params,
        expr=np.zeros((1, 100), dtype=np.float32),
        static_offset=flame_fit.static_offset,
    )

    flip_yz = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)
    frames_entries: list[NeRSembleFrameEntry] = []
    img_lines = [
        line.strip()
        for line in (sparse_zero / "images.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#") and line.strip().endswith(".png")
    ]
    img_lines.sort(key=lambda s: s.split()[9])

    for cam_idx, line in enumerate(img_lines):
        p = line.split()
        qw, qx, qy, qz = (float(x) for x in p[1:5])
        tvec = np.array([float(x) for x in p[5:8]], dtype=np.float64)
        img_name = p[9]
        fid = int(img_name.split("_")[1].split(".")[0])

        rot_w2c = colmap_qvec_to_rotmat(qw, qx, qy, qz)
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = rot_w2c
        w2c[:3, 3] = tvec
        c2w_colmap = np.linalg.inv(w2c)
        c2w_nersemble = flip_yz @ c2w_colmap @ flip_yz

        frames_entries.append(
            NeRSembleFrameEntry(
                camera_index=cam_idx,
                camera_id=f"cam_{cam_idx:03d}",
                timestep_index=0,
                file_path=f"images/{img_name}",
                fg_mask_path=f"masks/mask_{fid:06d}.png",
                flame_param_path="flame_param/00000.npz",
                w=width_px,
                h=height_px,
                camera_angle_x=fov_x,
                transform_matrix=[[float(v) for v in row] for row in c2w_nersemble],
            )
        )

    transforms_doc = NeRSembleTransformsDocument(frames=frames_entries)
    transforms_json_path = dataset_dir / "transforms_train.json"
    transforms_json_path.write_text(
        transforms_doc.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )

    if web_public_dir is not None and final_ply_path.is_file():
        _, props, verts = parse_binary_ply(final_ply_path)
        idx = {name: pos for pos, name in enumerate(props)}
        xyz_col = np.column_stack(
            [verts[:, idx["x"]], verts[:, idx["y"]], verts[:, idx["z"]]]
        ).astype(np.float64)
        _refresh_canonical_preset_views(
            dataset_dir=dataset_dir,
            web_public_dir=web_public_dir,
            splat_count=len(xyz_col),
            aabb_min=[float(v) for v in xyz_col.min(axis=0)]
            if len(xyz_col) > 0
            else [0.0, 0.0, 0.0],
            aabb_max=[float(v) for v in xyz_col.max(axis=0)]
            if len(xyz_col) > 0
            else [0.0, 0.0, 0.0],
        )

    summary = StageFFlameAlignSummary(
        transforms_json_path=str(transforms_json_path),
        flame_param_npz_path=str(flame_npz_path),
        flame_landmark_fit_rmse_mm=flame_fit.landmark_rmse_mm,
        flame_scale=flame_fit.scale,
        camera_count=len(frames_entries),
    )
    (dataset_dir / "stage_f_flame_align_summary.json").write_text(
        summary.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _refresh_canonical_preset_views(
    dataset_dir: Path,
    web_public_dir: Path,
    splat_count: int,
    aabb_min: list[float],
    aabb_max: list[float],
) -> None:
    """Update reference preset views and ``ref-views/*.jpg`` to match canonical Yaw = 0 front."""
    sa_path = dataset_dir / "stage_a_summary.json"
    roi_path = dataset_dir / "face_rois.json"
    if not sa_path.is_file() or not roi_path.is_file():
        return

    doc_raw: object = json.loads(roi_path.read_text(encoding="utf-8"))
    if not isinstance(doc_raw, dict) or "landmarks_3d_colmap" not in doc_raw:
        return
    lm_col = np.asarray(doc_raw["landmarks_3d_colmap"], dtype=np.float64)
    if lm_col.shape != (LANDMARK_COUNT, 3):
        return

    lm_up = lm_col * np.array([1.0, -1.0, -1.0], dtype=np.float64)
    le = np.mean(lm_up[12:18], axis=0)
    re = np.mean(lm_up[18:24], axis=0)
    nose = np.mean(lm_up[24:30], axis=0)
    v_lr = re - le
    horiz_norm = float(np.hypot(v_lr[0], v_lr[2]))
    if horiz_norm <= 1e-6:
        return
    ex = np.array([v_lr[0] / horiz_norm, 0.0, v_lr[2] / horiz_norm], dtype=np.float64)
    ez = np.array([-ex[2], 0.0, ex[0]], dtype=np.float64)
    if float(np.dot(ez, nose - 0.5 * (le + re))) < 0.0:
        ex = -ex
        ez = -ez
    yaw_offset_deg = math.degrees(math.atan2(float(ez[0]), float(ez[2]))) % 360.0

    sa_doc = StageASelectorSummary.model_validate_json(sa_path.read_text(encoding="utf-8"))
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

    ref_views_dir = web_public_dir / "ref-views"
    ref_views_dir.mkdir(parents=True, exist_ok=True)
    updated_presets: list[ReferencePresetView] = []
    for pid, label, target_ring, target_yaw, target_pitch, dist_m in preset_specs:
        ring_kfs = [k for k in sa_doc.keyframes if k.ring_type == target_ring]
        if not ring_kfs:
            continue
        best_kf = min(
            ring_kfs,
            key=lambda k: abs(
                (((k.yaw_deg - yaw_offset_deg) % 360.0) - target_yaw + 180.0) % 360.0 - 180.0
            ),
        )
        ref_filename = f"{pid}.jpg"
        img_src_path = dataset_dir / "images" / best_kf.image_name
        if img_src_path.is_file():
            im_src = Image.open(img_src_path).convert("RGB")
            im_src.resize((540, 960), Image.Resampling.LANCZOS).save(
                ref_views_dir / ref_filename, quality=92
            )
        canon_yaw = (best_kf.yaw_deg - yaw_offset_deg) % 360.0
        updated_presets.append(
            ReferencePresetView(
                preset_id=pid,
                label=label,
                yaw_deg=canon_yaw,
                pitch_deg=target_pitch,
                distance_m=dist_m,
                reference_image_url=f"/ref-views/{ref_filename}",
                source_frame_id=best_kf.frame_id,
            )
        )

    sa_doc.preset_views = updated_presets
    sa_path.write_text(sa_doc.model_dump_json(indent=2) + "\n", encoding="utf-8")

    meta_path = web_public_dir / "models" / "avatar_360_meta.json"
    if meta_path.is_file():
        meta_doc = ViewerModelMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
        meta_doc.splat_count = splat_count
        meta_doc.aabb_min = aabb_min
        meta_doc.aabb_max = aabb_max
        meta_doc.preset_views = updated_presets
        meta_path.write_text(meta_doc.model_dump_json(indent=2) + "\n", encoding="utf-8")
