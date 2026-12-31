"""P0 360-degree outer shell parsing, FLAME-2023 surface snapping, and topological warm-start.

Converts Stage-E canonicalized P0 3DGS (``avatar_360.ply``) from COLMAP coordinates into the
upright canonical FLAME world frame, snaps ``FLAME-2023`` ``static_offset`` onto the sub-millimeter
P0 skin surface (keeping both eyeballs strictly rigid spheres and propagating lip offsets to the
dental arch), estimates P0's initial 3D eyeball gaze ``orbit_eyes_pose``, and partitions the cloud
using universal ``FlameSemanticTopology`` masks:
1. ``outer_*`` Gaussians bound to 5 rigid LBS neck-to-head anchor triangles (purging buried
   subsurface Brush skull filler splats while preserving exact Partition-of-Unity along the outer
   perimeter seam), and
2. ``inner_*`` topologically part-consistent warm-start Gaussians (cornea/iris/sclera strictly on
   ``eyeball_faces``, eyelids/skin/outer-lips strictly on ``exterior_skin_faces``, plus soft
   end-to-end learnable starter seeds on ``teeth_labial_faces``, ``inner_mouth_faces``, and
   newly exposed sclera faces).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from p1_training.enums import FlameTopologyConst, OuterShellConst
from p1_training.flame_topology import (
    LEFT_IRIS_CENTER_RING_VIDS,
    LIP_OUTSIDE_RING_LOWER_VIDS,
    LIP_OUTSIDE_RING_UPPER_VIDS,
    RIGHT_IRIS_CENTER_RING_VIDS,
    resolve_topology_for_mesh,
    solve_eyeball_rotation_rotvec,
)

# Exact SH1..SH3 basis parity under COLMAP (x, y, z) -> Upright (x, -y, -z) coordinate flip.
COLMAP_TO_UPRIGHT_SH_PARITY: NDArray[np.float32] = np.array(
    [
        -1.0,
        -1.0,
        1.0,
        -1.0,
        1.0,
        1.0,
        -1.0,
        1.0,
        -1.0,
        1.0,
        -1.0,
        -1.0,
        1.0,
        -1.0,
        1.0,
    ],
    dtype=np.float32,
)

ANCHOR_NECK_WEIGHT_BANDS: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0)
ANCHOR_EDGE_LENGTH_M: float = 0.010
OUTER_SEAM_OPACITY_GAMMA: float = 1.0
MIN_OUTER_EFFECTIVE_OPACITY: float = 0.008
MIN_ACTIVE_FACE_VERTEX_WEIGHT: float = 0.012
EYEBALL_LBS_THRESHOLD: float = 0.40
EYE_REGION_RADIUS_M: float = 0.023
PROCEDURAL_TEETH_START_VID: int = 5023

SH0_C0: float = 0.28209479177387814
SUBGRID_BARY_OFFSETS: tuple[tuple[float, float], ...] = (
    (-0.18, -0.14),
    (0.18, -0.14),
    (-0.18, 0.14),
    (0.18, 0.14),
)
TEETH_SUBGRID_BARY_OFFSETS: tuple[tuple[float, float], ...] = (
    (-0.22, -0.18),
    (0.00, -0.18),
    (0.22, -0.18),
    (-0.22, 0.00),
    (0.00, 0.00),
    (0.22, 0.00),
    (-0.22, 0.18),
    (0.00, 0.18),
    (0.22, 0.18),
)
TEETH_STARTER_WORLD_SCALE_M: float = 0.00068
TEETH_STARTER_OPACITY: float = 0.240
MUCOSA_STARTER_WORLD_SCALE_M: float = 0.00110
MUCOSA_STARTER_OPACITY: float = 0.220
SCLERA_STARTER_WORLD_SCALE_M: float = 0.00085
SCLERA_STARTER_OPACITY: float = 0.300
FALLBACK_SEED_WORLD_SCALE_M: float = 0.00090
FALLBACK_SEED_OPACITY: float = 0.008
FALLBACK_SKIN_SEED_OPACITY: float = 0.001

# Run v6.1 GNM-parity single-source skin: keep 1.0 appearance anchoring on the seam perimeter
# (w_perim <= 0.78) while smoothly tapering to 0.095 in the central face core (w_perim >= 0.90) so
# pores, brows, nostrils, and nose-tip gloss break past P0 Brush's 51.7%-sharpness ceiling!
INNER_FACE_ELLIPSE_FADE_M: float = 0.034
INNER_FACE_CHIN_FADE_M: float = 0.016
CHIN_CUT_BELOW_JAW_M: float = 0.004
CHIN_Y_CUT_EXTRA_M: float = 0.004
ANCHOR_WEIGHT_SKIN: float = 1.0
ANCHOR_WEIGHT_CORE_SKIN: float = 0.095
ANCHOR_CORE_W_START: float = 0.78
ANCHOR_CORE_W_END: float = 0.90
ANCHOR_WEIGHT_EYELID: float = 0.25
ANCHOR_WEIGHT_LIP_PARTING: float = 0.15
ANCHOR_WEIGHT_EYEBALL: float = 0.0
SCLERA_STARTER_Y_LIMIT_M: float = 0.0055
ORAL_INTERIOR_DARKEN_DEPTH_M: float = 0.014
ORAL_INTERIOR_DARKEN_RGB: tuple[float, float, float] = (0.05, 0.025, 0.025)
FACE_CORE_W_START: float = 0.60
FACE_CORE_W_WIDTH: float = 0.35
SURFACE_MIN_OPACITY: float = 0.20
SURFACE_MIN_SPLATS_PER_FACE: int = 4
SURFACE_PERCENTILE: float = 65.0
SURFACE_SMOOTH_ITERS: int = 2
SURFACE_OFFSET_MIN_M: float = -0.008
SURFACE_OFFSET_MAX_M: float = 0.0025


@dataclass(frozen=True, slots=True)
class UprightGaussianCloud:
    """Standard 3DGS attributes converted into the upright canonical FLAME world frame."""

    positions_up: NDArray[np.float32]
    quats_up_wxyz: NDArray[np.float32]
    scales_up: NDArray[np.float32]
    opacities: NDArray[np.float32]
    dc: NDArray[np.float32]
    sh_rest_cm: NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class InnerFaceAnatomy:
    """Subject-specific 3D anatomical anchors derived from neutral posed FLAME vertices."""

    left_eye_center: NDArray[np.float64]
    right_eye_center: NDArray[np.float64]
    eye_mid: NDArray[np.float64]
    interocular_m: float
    nose_tip_z: float
    chin_bottom_y: float
    neck_pivot_world: NDArray[np.float64]
    face_center: NDArray[np.float64]
    radii: NDArray[np.float64]
    z_cut: float
    y_cut: float


@dataclass(frozen=True, slots=True)
class OuterShellBundle:
    """Complete precomputed P0 outer shell + topological inner warm-start rig for GVA2."""

    outer_pos_up: NDArray[np.float32]
    outer_quat_up_wxyz: NDArray[np.float32]
    outer_scale_up: NDArray[np.float32]
    outer_opacity: NDArray[np.float32]
    outer_dc: NDArray[np.float32]
    outer_sh_rest_cm: NDArray[np.float32]
    outer_head_weight: NDArray[np.float32]
    outer_local_xyz: NDArray[np.float32]
    outer_local_rot_wxyz: NDArray[np.float32]
    outer_local_scale: NDArray[np.float32]
    outer_binding: NDArray[np.int32]
    anchor_v_shaped: NDArray[np.float32]
    anchor_lbs_weights: NDArray[np.float32]
    anchor_faces: NDArray[np.int32]
    active_face_indices: NDArray[np.int32]
    vertex_inner_weights: NDArray[np.float32]
    neck_pivot_world: NDArray[np.float32]
    left_eye_world: NDArray[np.float32]
    right_eye_world: NDArray[np.float32]
    inner_local_xyz: NDArray[np.float32]
    inner_local_rot_wxyz: NDArray[np.float32]
    inner_local_scale: NDArray[np.float32]
    inner_opacity: NDArray[np.float32]
    inner_dc: NDArray[np.float32]
    inner_sh_rest_cm: NDArray[np.float32]
    inner_binding: NDArray[np.int32]
    eye_region_face_mask: NDArray[np.bool_]
    aperture_face_mask: NDArray[np.bool_] = field(
        default_factory=lambda: np.zeros((0,), dtype=np.bool_)
    )
    orbit_eyes_pose: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros((6,), dtype=np.float32)
    )
    inner_anchor_weight: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros((0,), dtype=np.float32)
    )
    learnable_face_mask: NDArray[np.bool_] = field(
        default_factory=lambda: np.zeros((0,), dtype=np.bool_)
    )
    face_surface_h: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros((0,), dtype=np.float32)
    )
    oral_cavity_face_mask: NDArray[np.bool_] = field(
        default_factory=lambda: np.zeros((0,), dtype=np.bool_)
    )
    eyeball_face_mask: NDArray[np.bool_] = field(
        default_factory=lambda: np.zeros((0,), dtype=np.bool_)
    )
    eyelid_face_mask: NDArray[np.bool_] = field(
        default_factory=lambda: np.zeros((0,), dtype=np.bool_)
    )
    teeth_face_mask: NDArray[np.bool_] = field(
        default_factory=lambda: np.zeros((0,), dtype=np.bool_)
    )
    lips_tight_face_mask: NDArray[np.bool_] = field(
        default_factory=lambda: np.zeros((0,), dtype=np.bool_)
    )
    inner_surfel_weight: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros((0,), dtype=np.float32)
    )
    face_w_in: NDArray[np.float32] = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    dynamic_blend_face_mask: NDArray[np.bool_] = field(
        default_factory=lambda: np.zeros((0,), dtype=np.bool_)
    )


def smooth_step_cos(t: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate C1 cosine smoothstep ``0.5 - 0.5 * cos(pi * clip(t, 0, 1))``."""
    clamped = np.clip(t, 0.0, 1.0)
    return cast(NDArray[np.float64], 0.5 - 0.5 * np.cos(np.pi * clamped))


def rotmats_from_quats_wxyz(quats_wxyz: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert ``(N, 4)`` unit quaternions in ``(w, x, y, z)`` order to ``(N, 3, 3)`` matrices."""
    norms = np.linalg.norm(quats_wxyz, axis=1, keepdims=True)
    q = quats_wxyz / np.maximum(norms, 1e-12)
    qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz

    mats = np.empty((len(q), 3, 3), dtype=np.float64)
    mats[:, 0, 0] = 1.0 - 2.0 * (yy + zz)
    mats[:, 0, 1] = 2.0 * (xy - wz)
    mats[:, 0, 2] = 2.0 * (xz + wy)
    mats[:, 1, 0] = 2.0 * (xy + wz)
    mats[:, 1, 1] = 1.0 - 2.0 * (xx + zz)
    mats[:, 1, 2] = 2.0 * (yz - wx)
    mats[:, 2, 0] = 2.0 * (xz - wy)
    mats[:, 2, 1] = 2.0 * (yz + wx)
    mats[:, 2, 2] = 1.0 - 2.0 * (xx + yy)
    return mats


def quats_wxyz_from_rotmats(rotmats: NDArray[np.float64]) -> NDArray[np.float32]:
    """Convert ``(N, 3, 3)`` proper rotation matrices to ``(N, 4)`` unit ``(w, x, y, z)`` quats."""
    if len(rotmats) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    quats_xyzw = Rotation.from_matrix(rotmats).as_quat()
    quats_wxyz = np.column_stack(
        [quats_xyzw[:, 3], quats_xyzw[:, 0], quats_xyzw[:, 1], quats_xyzw[:, 2]]
    )
    neg = quats_wxyz[:, 0] < 0.0
    quats_wxyz[neg] *= -1.0
    norms = np.linalg.norm(quats_wxyz, axis=1, keepdims=True)
    return cast(
        NDArray[np.float32],
        (quats_wxyz / np.maximum(norms, 1e-12)).astype(np.float32),
    )


def compute_triangle_frames(
    verts: NDArray[np.float64],
    faces: NDArray[np.int32],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute triangle centers ``(F, 3)``, frame matrices ``(F, 3, 3)``, and scales ``(F,)``."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    centers = (v0 + v1 + v2) / 3.0

    e1 = v1 - v0
    s0 = np.linalg.norm(e1, axis=1)
    a0 = e1 / np.maximum(s0[:, None], 1e-12)

    e2 = v2 - v0
    c1 = np.cross(a0, e2)
    c1_len = np.linalg.norm(c1, axis=1, keepdims=True)
    a1 = c1 / np.maximum(c1_len, 1e-12)

    c2 = -np.cross(a1, a0)
    c2_len = np.linalg.norm(c2, axis=1, keepdims=True)
    a2 = c2 / np.maximum(c2_len, 1e-12)

    orient = np.stack([a0, a1, a2], axis=-1)
    s1 = np.abs(np.sum(a2 * e2, axis=1))
    scales = 0.5 * (s0 + s1)
    return centers, orient, scales


def compute_mesh_vertex_normals(
    verts: NDArray[np.float64],
    faces: NDArray[np.int32],
) -> NDArray[np.float64]:
    """Compute area-weighted outward unit vertex normals of shape ``(V, 3)``."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, faces[:, 0], face_normals)
    np.add.at(vn, faces[:, 1], face_normals)
    np.add.at(vn, faces[:, 2], face_normals)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return cast(NDArray[np.float64], vn / np.maximum(norms, 1e-12))


def parse_p0_ply_to_upright(ply_path: Path) -> UprightGaussianCloud:
    """Parse a binary_little_endian 3DGS PLY from COLMAP coords into upright FLAME world coords."""
    if not ply_path.is_file():
        msg = f"P0 outer shell PLY not found: {ply_path}"
        raise FileNotFoundError(msg)

    raw_bytes = ply_path.read_bytes()
    marker = b"end_header\n"
    if marker not in raw_bytes[:16384]:
        marker = b"end_header\r\n"
    if marker not in raw_bytes[:16384]:
        msg = f"Invalid PLY header in {ply_path}: missing end_header"
        raise ValueError(msg)

    header_end = raw_bytes.index(marker) + len(marker)
    header_lines = raw_bytes[:header_end].decode("utf-8", errors="strict").splitlines()

    vertex_count = 0
    prop_names: list[str] = []
    for raw_line in header_lines:
        line = raw_line.strip()
        if line.startswith("element vertex "):
            vertex_count = int(line.split()[2])
        elif line.startswith("property float "):
            prop_names.append(line.split()[2])

    prop_count = len(prop_names)
    if vertex_count <= 0 or prop_count < 14:
        msg = f"Unsupported 3DGS PLY {ply_path}: vertices={vertex_count}, props={prop_count}"
        raise ValueError(msg)

    prop_idx: dict[str, int] = {name: i for i, name in enumerate(prop_names)}
    required = (
        "x",
        "y",
        "z",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    )
    missing = [name for name in required if name not in prop_idx]
    if missing:
        msg = f"PLY {ply_path} missing required 3DGS properties: {missing}"
        raise ValueError(msg)

    arr = np.frombuffer(
        raw_bytes,
        dtype="<f4",
        count=vertex_count * prop_count,
        offset=header_end,
    ).reshape(vertex_count, prop_count)

    pos_up = np.column_stack(
        [
            arr[:, prop_idx["x"]],
            -arr[:, prop_idx["y"]],
            -arr[:, prop_idx["z"]],
        ]
    ).astype(np.float32)

    q_raw = np.column_stack(
        [
            arr[:, prop_idx["rot_0"]],
            arr[:, prop_idx["rot_1"]],
            -arr[:, prop_idx["rot_2"]],
            -arr[:, prop_idx["rot_3"]],
        ]
    ).astype(np.float64)
    q_norm = np.linalg.norm(q_raw, axis=1, keepdims=True)
    q_up = (q_raw / np.maximum(q_norm, 1e-12)).astype(np.float32)
    neg_w = q_up[:, 0] < 0.0
    q_up[neg_w] *= -1.0

    raw_scales = np.column_stack(
        [
            arr[:, prop_idx["scale_0"]],
            arr[:, prop_idx["scale_1"]],
            arr[:, prop_idx["scale_2"]],
        ]
    ).astype(np.float64)
    scales_up = np.exp(np.clip(raw_scales, -15.0, 10.0)).astype(np.float32)

    raw_op = np.clip(arr[:, prop_idx["opacity"]].astype(np.float64), -20.0, 20.0)
    opacities = (1.0 / (1.0 + np.exp(-raw_op))).astype(np.float32)

    dc = np.column_stack(
        [
            arr[:, prop_idx["f_dc_0"]],
            arr[:, prop_idx["f_dc_1"]],
            arr[:, prop_idx["f_dc_2"]],
        ]
    ).astype(np.float32)

    f_rest_count = 0
    while f"f_rest_{f_rest_count}" in prop_idx:
        f_rest_count += 1

    sh_rest_3_15 = np.zeros((vertex_count, 3, 15), dtype=np.float32)
    if f_rest_count >= 9:
        per_ch = min(15, f_rest_count // 3)
        stride = f_rest_count // 3
        for ch in range(3):
            cols = [prop_idx[f"f_rest_{ch * stride + k}"] for k in range(per_ch)]
            sh_rest_3_15[:, ch, :per_ch] = (
                arr[:, cols].astype(np.float32) * COLMAP_TO_UPRIGHT_SH_PARITY[None, :per_ch]
            )

    return UprightGaussianCloud(
        positions_up=pos_up,
        quats_up_wxyz=q_up,
        scales_up=scales_up,
        opacities=opacities,
        dc=dc,
        sh_rest_cm=sh_rest_3_15.reshape(vertex_count, 45),
    )


def derive_inner_face_anatomy(
    *,
    v_neutral_world: NDArray[np.float64],
    v_shaped: NDArray[np.float64],
    j_regressor: NDArray[np.float64],
    lbs_weights: NDArray[np.float64],
    neutral_translation: NDArray[np.float64],
) -> InnerFaceAnatomy:
    """Derive subject-specific 3D inner-face super-ellipsoid bounds and neck pivot from FLAME."""
    joints = j_regressor @ v_shaped
    neck_pivot_world = joints[1] + neutral_translation

    left_mask = lbs_weights[:, 3] > 0.5
    right_mask = lbs_weights[:, 4] > 0.5
    le_pts = v_neutral_world[left_mask]
    re_pts = v_neutral_world[right_mask]
    left_eye = np.array(
        [le_pts[:, 0].mean(), le_pts[:, 1].mean(), le_pts[:, 2].max() - 0.0015],
        dtype=np.float64,
    )
    right_eye = np.array(
        [re_pts[:, 0].mean(), re_pts[:, 1].mean(), re_pts[:, 2].max() - 0.0015],
        dtype=np.float64,
    )
    eye_mid = 0.5 * (left_eye + right_eye)
    interoc = max(0.052, float(np.linalg.norm(right_eye - left_eye)))

    central_nose = (
        (np.abs(v_neutral_world[:, 0] - eye_mid[0]) < 0.025)
        & (v_neutral_world[:, 1] > eye_mid[1] - 0.055)
        & (v_neutral_world[:, 1] < eye_mid[1] + 0.010)
    )
    nose_tip_z = (
        float(v_neutral_world[central_nose, 2].max())
        if np.any(central_nose)
        else float(eye_mid[2] + 0.032)
    )

    chin_cand = (
        (lbs_weights[:, 2] > 0.35)
        & (np.abs(v_neutral_world[:, 0] - eye_mid[0]) < 0.025)
        & (v_neutral_world[:, 2] > eye_mid[2] - 0.015)
    )
    chin_bottom_y = (
        float(v_neutral_world[chin_cand, 1].min())
        if np.any(chin_cand)
        else float(eye_mid[1] - 0.115)
    )

    brow_top_y = float(eye_mid[1] + 0.62 * interoc)
    chin_cut_y = chin_bottom_y - CHIN_CUT_BELOW_JAW_M
    face_center = np.array(
        [
            eye_mid[0],
            0.5 * (brow_top_y + chin_cut_y),
            0.5 * (eye_mid[2] + nose_tip_z) - 0.014,
        ],
        dtype=np.float64,
    )
    radii = np.array(
        [
            0.90 * interoc,
            0.5 * (brow_top_y - chin_cut_y) + 0.002,
            2.15 * abs(nose_tip_z - float(eye_mid[2])) + 0.026,
        ],
        dtype=np.float64,
    )
    return InnerFaceAnatomy(
        left_eye_center=left_eye,
        right_eye_center=right_eye,
        eye_mid=eye_mid,
        interocular_m=interoc,
        nose_tip_z=nose_tip_z,
        chin_bottom_y=chin_bottom_y,
        neck_pivot_world=neck_pivot_world,
        face_center=face_center,
        radii=radii,
        z_cut=float(eye_mid[2] - 0.030),
        y_cut=chin_cut_y - CHIN_Y_CUT_EXTRA_M,
    )


def evaluate_inner_face_weight(
    points_up: NDArray[np.float64],
    anatomy: InnerFaceAnatomy,
) -> NDArray[np.float64]:
    """Evaluate smooth C1 super-ellipsoid inner-face weight ``w_in in [0, 1]`` at 3D points."""
    rel = np.abs((points_up - anatomy.face_center[None, :]) / anatomy.radii[None, :])
    super_norm = np.power(
        np.power(rel[:, 0], 2.4) + np.power(rel[:, 1], 2.4) + np.power(rel[:, 2], 2.2),
        1.0 / 2.4,
    )
    mean_r = float(anatomy.radii.mean())
    edist = (super_norm - 1.0) * mean_r
    w_ell = 1.0 - smooth_step_cos((edist + 0.004) / INNER_FACE_ELLIPSE_FADE_M)
    w_z = smooth_step_cos((points_up[:, 2] - (anatomy.z_cut - 0.008)) / 0.014)
    w_y = smooth_step_cos((points_up[:, 1] - (anatomy.y_cut - 0.005)) / INNER_FACE_CHIN_FADE_M)
    return (w_ell * w_z * w_y).astype(np.float64)


def refine_flame_static_offset_to_p0_surface(
    *,
    p0_ply_path: Path,
    v_shaped_base: NDArray[np.float32],
    static_offset_init: NDArray[np.float32],
    faces: NDArray[np.int32],
    j_regressor: NDArray[np.float32],
    lbs_weights: NDArray[np.float32],
    neutral_translation: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Snap FLAME-2023 ``static_offset`` onto ``avatar_360.ply``'s outer skin surface (<1 mm).

    Enforces strictly rigid spherical eyeballs (replacing any non-spherical ``static_offset``
    distortion on ``left_eyeball`` / ``right_eyeball`` with pure rigid eyeball translation) and
    propagates the mean lip displacement rigidly to procedural teeth ``5023..5142``.
    """
    cloud = parse_p0_ply_to_upright(p0_ply_path)
    n_total = len(v_shaped_base)
    n_base = min(PROCEDURAL_TEETH_START_VID, n_total)
    t0 = np.asarray(neutral_translation, dtype=np.float64).reshape(3)
    v_cur = np.asarray(v_shaped_base, dtype=np.float64).copy()

    s_init_2d = (
        np.asarray(static_offset_init[0], dtype=np.float64).copy()
        if static_offset_init.ndim == 3
        else np.asarray(static_offset_init, dtype=np.float64).copy()
    )
    s_full = np.zeros((n_total, 3), dtype=np.float64)
    n_copy_s = min(n_total, len(s_init_2d))
    s_full[:n_copy_s] = s_init_2d[:n_copy_s]

    # Enforce rigid spherical eyeballs so J_3/J_4 eyes_pose rotations have 0.00mm radial wobble
    for j_col in (3, 4):
        eb_mask = np.asarray(lbs_weights[:n_base, j_col] > 0.5, dtype=np.bool_)
        if int(np.sum(eb_mask)) >= 8:
            eb_mean_off = s_full[:n_base][eb_mask].mean(axis=0, keepdims=True)
            eb_corr = eb_mean_off - s_full[:n_base][eb_mask]
            v_cur[:n_base][eb_mask] += eb_corr
            s_full[:n_base][eb_mask] = eb_mean_off

    v_world = v_cur[:n_base] + t0[None, :]
    anat = derive_inner_face_anatomy(
        v_neutral_world=v_cur + t0[None, :],
        v_shaped=v_cur,
        j_regressor=np.asarray(j_regressor, dtype=np.float64),
        lbs_weights=np.asarray(lbs_weights, dtype=np.float64),
        neutral_translation=t0,
    )
    em = anat.eye_mid

    p0_rgb = np.clip(0.5 + SH0_C0 * cloud.dc.astype(np.float64), 0.0, 1.0)
    p0_luma = 0.299 * p0_rgb[:, 0] + 0.587 * p0_rgb[:, 1] + 0.114 * p0_rgb[:, 2]
    p0_mask = (
        (cloud.opacities >= 0.08)
        & (cloud.scales_up.max(axis=1) <= 0.0075)
        & (cloud.positions_up[:, 2] > em[2] - 0.035)
        & ((cloud.positions_up[:, 1] <= em[1] + 0.038) | (p0_luma > 0.35))
    )
    if int(np.sum(p0_mask)) < 128:
        return v_cur.astype(np.float32), s_full[None, :, :].astype(np.float32)

    p0_pts = cloud.positions_up[p0_mask].astype(np.float64)
    tree_xy = cKDTree(p0_pts[:, :2])
    tree_3d = cKDTree(p0_pts)

    faces_base = faces[(faces < n_base).all(axis=1)]
    vn = compute_mesh_vertex_normals(v_world, faces_base)

    rows = np.concatenate(
        [
            faces_base[:, 0],
            faces_base[:, 1],
            faces_base[:, 2],
            faces_base[:, 1],
            faces_base[:, 2],
            faces_base[:, 0],
        ]
    )
    cols = np.concatenate(
        [
            faces_base[:, 1],
            faces_base[:, 2],
            faces_base[:, 0],
            faces_base[:, 0],
            faces_base[:, 1],
            faces_base[:, 2],
        ]
    )
    adj = sparse.coo_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(n_base, n_base),
    ).tocsr()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).reshape(-1)
    l_rw = sparse.eye(n_base, format="csr") - sparse.diags(1.0 / np.maximum(deg, 1.0)) @ adj
    l_sym = sparse.diags(deg) - adj
    reg_mat = 0.85 * (l_rw.T @ l_rw) + 0.03 * l_sym

    eye_w = np.asarray(lbs_weights[:n_base, 3] + lbs_weights[:n_base, 4], dtype=np.float64)
    d_le = np.linalg.norm(v_world - anat.left_eye_center[None, :], axis=1)
    d_re = np.linalg.norm(v_world - anat.right_eye_center[None, :], axis=1)

    w_pin = np.zeros(n_base, dtype=np.float64)
    w_pin[eye_w >= 0.12] = 120.0
    w_pin[(v_world[:, 2] < em[2] - 0.038) | (v_world[:, 1] < anat.chin_bottom_y - 0.018)] = 20.0

    in_oral_bag = (
        (np.abs(v_world[:, 0] - em[0]) < 0.032)
        & (v_world[:, 1] > em[1] - 0.095)
        & (v_world[:, 1] < em[1] - 0.050)
        & (v_world[:, 2] < em[2] + 0.013)
    )
    base_skin = (
        (w_pin == 0.0)
        & (~in_oral_bag)
        & (d_le > 0.013)
        & (d_re > 0.013)
        & (v_world[:, 1] < em[1] + 0.056)
        & (v_world[:, 1] > anat.chin_bottom_y - 0.004)
        & (np.abs(v_world[:, 0] - em[0]) < 0.068)
        & (v_world[:, 2] > em[2] - 0.028)
    )

    w_data = np.zeros(n_base, dtype=np.float64)
    d_target = np.zeros((n_base, 3), dtype=np.float64)

    front_idx = np.where(base_skin & (vn[:, 2] > 0.42))[0]
    nb_xy_list = tree_xy.query_ball_point(v_world[front_idx, :2], r=0.0026)
    for k_i, vid in enumerate(front_idx):
        nb = nb_xy_list[k_i]
        if len(nb) >= 5:
            dz = float(np.percentile(p0_pts[nb, 2], 82.0)) - float(v_world[vid, 2])
            if abs(dz) < 0.025:
                d_target[vid, 2] = dz
                w_data[vid] = 4.0

    lat_idx = np.where(
        base_skin & (vn[:, 2] <= 0.42) & (vn[:, 2] > 0.14) & (np.abs(v_world[:, 0] - em[0]) > 0.026)
    )[0]
    nb_3d_list = tree_3d.query_ball_point(v_world[lat_idx], r=0.018)
    for k_i, vid in enumerate(lat_idx):
        nb3 = nb_3d_list[k_i]
        if len(nb3) < 6:
            continue
        diff = p0_pts[nb3] - v_world[vid]
        n_i = vn[vid]
        t_along = diff @ n_i
        r_perp = np.linalg.norm(diff - t_along[:, None] * n_i[None, :], axis=1)
        tube = (r_perp <= 0.0036) & (t_along >= -0.015) & (t_along <= 0.015)
        if int(np.sum(tube)) >= 5:
            t_star = float(np.percentile(t_along[tube], 82.0))
            d_target[vid] = t_star * n_i
            w_data[vid] = 2.8

    lhs = (sparse.diags(w_data + w_pin) + reg_mat).tocsc()
    rhs = w_data[:, None] * d_target
    delta = np.asarray(spsolve(lhs, rhs), dtype=np.float64)
    delta[eye_w >= 0.5] = 0.0

    v_cur[:n_base] += delta
    s_full[:n_base] += delta

    # Propagate mean lip static_offset rigidly onto procedural teeth 5023..5142
    if n_total > PROCEDURAL_TEETH_START_VID and n_base >= PROCEDURAL_TEETH_START_VID:
        lip_vids = [*LIP_OUTSIDE_RING_UPPER_VIDS, *LIP_OUTSIDE_RING_LOWER_VIDS]
        lip_mean_off = s_full[lip_vids].mean(axis=0, keepdims=True)
        teeth_delta = lip_mean_off - s_full[PROCEDURAL_TEETH_START_VID:n_total]
        v_cur[PROCEDURAL_TEETH_START_VID:n_total] += teeth_delta
        s_full[PROCEDURAL_TEETH_START_VID:n_total] = lip_mean_off

    return v_cur.astype(np.float32), s_full[None, :, :].astype(np.float32)


def estimate_p0_orbit_eyes_pose(
    *,
    p0_ply_path: Path,
    v_shaped: NDArray[np.float32],
    j_regressor: NDArray[np.float32],
    lbs_weights: NDArray[np.float32],
    neutral_translation: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Estimate initial 6-DOF FLAME ``eyes_pose`` ``(left_3, right_3)`` of P0 ``avatar_360.ply``."""
    if len(v_shaped) < PROCEDURAL_TEETH_START_VID:
        return np.zeros(6, dtype=np.float32)

    cloud = parse_p0_ply_to_upright(p0_ply_path)
    v_s = np.asarray(v_shaped, dtype=np.float64)
    t0 = np.asarray(neutral_translation, dtype=np.float64).reshape(3)
    v_world = v_s + t0[None, :]
    joints = (np.asarray(j_regressor, dtype=np.float64) @ v_s) + t0[None, :]

    rgb = np.clip(0.5 + SH0_C0 * cloud.dc.astype(np.float64), 0.0, 1.0)
    luma = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    pos = cloud.positions_up.astype(np.float64)

    rotvecs: list[NDArray[np.float32]] = []
    for j_idx, iris_vids in (
        (3, LEFT_IRIS_CENTER_RING_VIDS),
        (4, RIGHT_IRIS_CENTER_RING_VIDS),
    ):
        eb_mask = lbs_weights[:, j_idx] > 0.5
        if not np.any(eb_mask):
            rotvecs.append(np.zeros(3, dtype=np.float32))
            continue
        j_c = joints[j_idx]
        d_can = v_world[list(iris_vids)].mean(axis=0) - j_c
        near_cornea = (
            (np.abs(pos[:, 0] - j_c[0]) < 0.0085)
            & (np.abs(pos[:, 1] - j_c[1]) < 0.0048)
            & (pos[:, 2] > j_c[2] + 0.0055)
            & (cloud.opacities >= 0.20)
        )
        if int(np.sum(near_cornea)) < 24:
            rotvecs.append(np.zeros(3, dtype=np.float32))
            continue
        l_near = luma[near_cornea]
        dark = near_cornea & (luma <= float(np.percentile(l_near, 28.0)) + 1e-6)
        if int(np.sum(dark)) < 8:
            rotvecs.append(np.zeros(3, dtype=np.float32))
            continue
        iris_c = np.median(pos[dark], axis=0)
        d_obs = iris_c - j_c
        rotvecs.append(solve_eyeball_rotation_rotvec(d_can, d_obs, max_angle_rad=0.35))

    # Conjugate gaze coupling across left and right eyeballs
    mean_rv = 0.5 * (rotvecs[0] + rotvecs[1])
    rv_l = (0.70 * rotvecs[0] + 0.30 * mean_rv).astype(np.float32)
    rv_r = (0.70 * rotvecs[1] + 0.30 * mean_rv).astype(np.float32)
    return np.concatenate([rv_l, rv_r], axis=0).astype(np.float32)


def detect_p0_lip_stomion_curve(
    *,
    positions_up: NDArray[np.float64],
    dc: NDArray[np.float32],
    opacities: NDArray[np.float32],
    v_neutral: NDArray[np.float64],
    lbs_weights: NDArray[np.float64],
    anatomy: InnerFaceAnatomy,
) -> NDArray[np.float64]:
    """Fit smooth quadratic lip-parting curve ``y_stom(x) = c0 + c1*(x-x0) + c2*(x-x0)^2``."""
    x0 = float(anatomy.eye_mid[0])
    n_base = min(PROCEDURAL_TEETH_START_VID, len(v_neutral))
    vw = v_neutral[:n_base]
    jw = lbs_weights[:n_base, 2]

    front_lip_v = (
        (np.abs(vw[:, 0] - x0) < 0.014)
        & (vw[:, 1] > anatomy.chin_bottom_y + 0.028)
        & (vw[:, 1] < float(anatomy.eye_mid[1]) - 0.048)
        & (vw[:, 2] > anatomy.nose_tip_z - 0.016)
    )
    up_v = front_lip_v & (jw <= 0.25)
    lo_v = front_lip_v & (jw >= 0.70)
    if np.any(up_v) and np.any(lo_v):
        y_fallback = 0.5 * (float(np.min(vw[up_v, 1])) + float(np.max(vw[lo_v, 1])))
    else:
        y_fallback = float(anatomy.eye_mid[1]) - 0.0655

    rgb = np.clip(0.5 + SH0_C0 * dc.astype(np.float64), 0.0, 1.0)
    luma = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    lip_win = (
        (np.abs(positions_up[:, 0] - x0) <= 0.019)
        & (positions_up[:, 1] >= y_fallback - 0.0085)
        & (positions_up[:, 1] <= y_fallback + 0.0085)
        & (positions_up[:, 2] >= anatomy.nose_tip_z - 0.021)
        & (opacities >= 0.05)
    )
    if int(np.sum(lip_win)) < 120:
        return np.array([y_fallback, 0.0, 3.5], dtype=np.float64)

    xs_bin: list[float] = []
    ys_bin: list[float] = []
    for xc in np.linspace(-0.016, 0.016, 9):
        col = lip_win & (np.abs((positions_up[:, 0] - x0) - xc) <= 0.0028)
        if int(np.sum(col)) < 16:
            continue
        col_y = positions_up[col, 1]
        col_l = luma[col]
        dark_cut = float(np.percentile(col_l, 15.0))
        dark_pts = col_y[col_l <= dark_cut + 1e-6]
        if len(dark_pts) >= 2:
            xs_bin.append(float(xc))
            ys_bin.append(float(np.median(dark_pts)))

    if len(xs_bin) < 4:
        return np.array([y_fallback, 0.0, 3.5], dtype=np.float64)

    x_arr = np.asarray(xs_bin, dtype=np.float64)
    y_arr = np.asarray(ys_bin, dtype=np.float64)
    poly = np.polyfit(x_arr, y_arr, deg=2)
    c2 = float(np.clip(poly[0], -4.0, 14.0))
    c1 = float(np.clip(poly[1], -0.18, 0.18))
    c0 = float(np.clip(poly[2], y_fallback - 0.005, y_fallback + 0.005))
    return np.array([c0, c1, c2], dtype=np.float64)


def evaluate_stomion_y(
    x_coord: NDArray[np.float64],
    eye_mid_x: float,
    stomion_coeffs: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate quadratic lip-parting height ``y_stom(x)`` at world ``x_coord``."""
    dx = np.clip(x_coord - eye_mid_x, -0.025, 0.025)
    return cast(
        NDArray[np.float64],
        stomion_coeffs[0] + stomion_coeffs[1] * dx + stomion_coeffs[2] * (dx * dx),
    )


def estimate_local_p0_surface_offset(
    *,
    nearest_fid: NDArray[np.int64],
    normal_offsets: NDArray[np.float64],
    opacities: NDArray[np.float64],
    faces: NDArray[np.int32],
    num_vertices: int,
    exclude_face_mask: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Estimate per-face signed offset (m) of the outermost opaque P0 skin layer from FLAME.

    For every FLAME face, takes a high percentile of the normal offsets of opaque P0 splats bound
    to it (the visible skin layer, ignoring buried filler), then smooths the field over the mesh
    (face -> vertex -> face averaging). Faces without support, and eyeball/mouth/teeth faces, fall
    back to ``0`` (the FLAME surface itself).

    Args:
        nearest_fid: Per-splat nearest FLAME face index.
        normal_offsets: Per-splat signed offset along that face normal (m, + = outward).
        opacities: Per-splat activated opacity.
        faces: ``(F, 3)`` FLAME faces.
        num_vertices: FLAME vertex count.
        exclude_face_mask: ``(F,)`` faces forced to offset 0.

    Returns:
        ``(F,)`` clipped surface offsets in meters.
    """
    n_faces = int(faces.shape[0])
    surf: NDArray[np.float64] = np.zeros(n_faces, dtype=np.float64)
    support: NDArray[np.float64] = np.zeros(n_faces, dtype=np.float64)
    opaque = (
        (opacities >= SURFACE_MIN_OPACITY)
        & (normal_offsets >= SURFACE_OFFSET_MIN_M)
        & (normal_offsets <= SURFACE_OFFSET_MAX_M)
    )
    fids = nearest_fid[opaque]
    offs = normal_offsets[opaque]
    order = np.argsort(fids, kind="stable")
    fids_sorted = fids[order]
    offs_sorted = offs[order]
    uniq, starts, counts = np.unique(fids_sorted, return_index=True, return_counts=True)
    for fid, st, cnt in zip(uniq.tolist(), starts.tolist(), counts.tolist(), strict=True):
        if cnt >= SURFACE_MIN_SPLATS_PER_FACE:
            surf[fid] = float(np.percentile(offs_sorted[st : st + cnt], SURFACE_PERCENTILE))
            support[fid] = 1.0
    surf[exclude_face_mask] = 0.0
    support[exclude_face_mask] = 0.0

    for _ in range(SURFACE_SMOOTH_ITERS):
        v_sum = np.zeros(num_vertices, dtype=np.float64)
        v_cnt = np.zeros(num_vertices, dtype=np.float64)
        for k in range(3):
            np.add.at(v_sum, faces[:, k], surf * support)
            np.add.at(v_cnt, faces[:, k], support)
        v_h = v_sum / np.maximum(v_cnt, 1e-9)
        v_has = v_cnt > 0
        f_has = v_has[faces].any(axis=1)
        f_h = (v_h[faces] * v_has[faces]).sum(axis=1) / np.maximum(v_has[faces].sum(axis=1), 1)
        surf = np.asarray(np.where(f_has & ~exclude_face_mask, f_h, 0.0), dtype=np.float64)
        support = np.asarray(np.where(f_has & ~exclude_face_mask, 1.0, 0.0), dtype=np.float64)
    return np.clip(surf, SURFACE_OFFSET_MIN_M, SURFACE_OFFSET_MAX_M)


def build_outer_shell_bundle(
    *,
    p0_ply_path: Path,
    v_shaped: NDArray[np.float32],
    faces: NDArray[np.int32],
    j_regressor: NDArray[np.float32],
    lbs_weights: NDArray[np.float32],
    neutral_translation: NDArray[np.float32],
    posed_v_neutral: NDArray[np.float32] | None = None,
    orbit_eyes_pose: NDArray[np.float32] | None = None,
) -> OuterShellBundle:
    """Build P0 outer shell rig, topological P0 inner warm-start + learnable seeds, & GVA2 rig."""
    cloud = parse_p0_ply_to_upright(p0_ply_path)
    v_shaped_f64 = np.asarray(v_shaped, dtype=np.float64)
    t0_f64 = np.asarray(neutral_translation, dtype=np.float64).reshape(3)
    v_neutral = (
        np.asarray(posed_v_neutral, dtype=np.float64)
        if posed_v_neutral is not None
        else (v_shaped_f64 + t0_f64[None, :])
    )
    eyes_pose_0 = (
        np.asarray(orbit_eyes_pose, dtype=np.float32).reshape(6)
        if orbit_eyes_pose is not None
        else np.zeros(6, dtype=np.float32)
    )
    j_reg_f64 = np.asarray(j_regressor, dtype=np.float64)
    lbs_f64 = np.asarray(lbs_weights, dtype=np.float64)

    anatomy = derive_inner_face_anatomy(
        v_neutral_world=v_neutral,
        v_shaped=v_shaped_f64,
        j_regressor=j_reg_f64,
        lbs_weights=lbs_f64,
        neutral_translation=t0_f64,
    )
    topo = resolve_topology_for_mesh(faces, lbs_f64)

    # 1. Classify active inner dynamic FLAME triangles and topological masks
    vert_w_in = evaluate_inner_face_weight(v_neutral, anatomy)
    face_max_w = vert_w_in[faces].max(axis=1)
    active_face_mask = (
        (face_max_w >= MIN_ACTIVE_FACE_VERTEX_WEIGHT)
        | topo.eyeball_faces
        | topo.inner_mouth_faces
        | topo.teeth_faces
    )
    active_face_indices = np.where(active_face_mask)[0].astype(np.int32)

    f_centers, f_orients, f_scales = compute_triangle_frames(v_neutral, faces)
    d_face_le = np.linalg.norm(f_centers - anatomy.left_eye_center[None, :], axis=1)
    d_face_re = np.linalg.norm(f_centers - anatomy.right_eye_center[None, :], axis=1)
    eye_region_face_mask = (
        (d_face_le <= EYE_REGION_RADIUS_M)
        | (d_face_re <= EYE_REGION_RADIUS_M)
        | topo.eyeball_faces
        | topo.eyelid_faces
    ).astype(np.bool_)
    aperture_face_mask = (active_face_mask & topo.aperture_faces).astype(np.bool_)

    # 2. Topological Partition-of-Unity between inner dynamic surface and rigid outer head
    jaw_face_w = lbs_f64[faces, 2].mean(axis=1)
    front_skin_cand = (
        (face_max_w >= MIN_ACTIVE_FACE_VERTEX_WEIGHT)
        & topo.exterior_skin_faces
        & (f_orients[:, 2, 1] >= -0.15)
    )
    pos_f64 = cloud.positions_up.astype(np.float64)
    stomion_coeffs = detect_p0_lip_stomion_curve(
        positions_up=pos_f64,
        dc=cloud.dc,
        opacities=cloud.opacities,
        v_neutral=v_neutral,
        lbs_weights=lbs_f64,
        anatomy=anatomy,
    )
    y_stom_all = evaluate_stomion_y(pos_f64[:, 0], float(anatomy.eye_mid[0]), stomion_coeffs)
    y_stom_faces = evaluate_stomion_y(f_centers[:, 0], float(anatomy.eye_mid[0]), stomion_coeffs)

    in_central_oral_x = np.abs(f_centers[:, 0] - anatomy.eye_mid[0]) < 0.017
    is_central_bridge = in_central_oral_x & (jaw_face_w > 0.28) & (jaw_face_w < 0.68)
    is_inverted_lip = (np.abs(f_centers[:, 0] - anatomy.eye_mid[0]) < 0.022) & (
        ((jaw_face_w < 0.50) & (f_centers[:, 1] < y_stom_faces - 0.0003))
        | ((jaw_face_w >= 0.50) & (f_centers[:, 1] > y_stom_faces + 0.0003))
    )
    valid_skin_cand = front_skin_cand & (~is_central_bridge) & (~is_inverted_lip)
    front_skin_fids = (
        np.where(valid_skin_cand)[0].astype(np.int32)
        if np.any(valid_skin_cand)
        else (
            np.where(front_skin_cand)[0].astype(np.int32)
            if np.any(front_skin_cand)
            else active_face_indices
        )
    )

    skin_tree = cKDTree(f_centers[front_skin_fids])
    dist_skin, nn_local = skin_tree.query(pos_f64)
    nearest_fid = front_skin_fids[nn_local].copy()

    # Enforce strict upper-lip vs lower-lip jaw triangle separation across y_stom(x)
    upper_lip_cand = np.where(
        valid_skin_cand
        & (jaw_face_w <= 0.30)
        & (f_centers[:, 2] > anatomy.nose_tip_z - 0.022)
        & (np.abs(f_centers[:, 0] - anatomy.eye_mid[0]) < 0.019)
        & (f_centers[:, 1] >= y_stom_faces - 0.0003)
    )[0].astype(np.int32)
    lower_lip_cand = np.where(
        valid_skin_cand
        & (jaw_face_w >= 0.66)
        & (f_centers[:, 2] > anatomy.nose_tip_z - 0.025)
        & (np.abs(f_centers[:, 0] - anatomy.eye_mid[0]) < 0.019)
        & (f_centers[:, 1] <= y_stom_faces + 0.0003)
    )[0].astype(np.int32)

    lip_parting_zone = (
        (np.abs(pos_f64[:, 0] - anatomy.eye_mid[0]) < 0.0165)
        & (pos_f64[:, 1] > y_stom_all - 0.0160)
        & (pos_f64[:, 1] < y_stom_all + 0.0115)
        & (pos_f64[:, 2] > anatomy.nose_tip_z - 0.025)
    )
    if len(upper_lip_cand) > 0 and len(lower_lip_cand) > 0 and np.any(lip_parting_zone):
        up_mask = lip_parting_zone & (pos_f64[:, 1] >= y_stom_all)
        lo_mask = lip_parting_zone & (pos_f64[:, 1] < y_stom_all)
        if np.any(up_mask):
            _, nn_up = cKDTree(f_centers[upper_lip_cand]).query(pos_f64[up_mask])
            nearest_fid[up_mask] = upper_lip_cand[nn_up]
        if np.any(lo_mask):
            _, nn_lo = cKDTree(f_centers[lower_lip_cand]).query(pos_f64[lo_mask])
            nearest_fid[lo_mask] = lower_lip_cand[nn_lo]

    # Topological Eyeball vs Eyelid binding: P0 splats sitting on the exposed open eyeball cornea/
    # sclera (closer to posed front eyeball triangles than to surrounding eyelid skin!) bind
    # directly to FLAME eyeball joints (J_3, J_4) instead of forming an immobile eyelid curtain!
    front_eyeball_fids = np.where(topo.eyeball_faces & (f_orients[:, 2, 1] >= 0.12))[0].astype(
        np.int32
    )
    if len(front_eyeball_fids) > 0:
        d_p_le = np.linalg.norm(pos_f64 - anatomy.left_eye_center[None, :], axis=1)
        d_p_re = np.linalg.norm(pos_f64 - anatomy.right_eye_center[None, :], axis=1)
        near_eye_pts = (d_p_le < 0.0155) | (d_p_re < 0.0155)
        if np.any(near_eye_pts):
            eb_tree = cKDTree(f_centers[front_eyeball_fids])
            dist_eb, nn_eb = eb_tree.query(pos_f64[near_eye_pts])
            eye_idx_all = np.where(near_eye_pts)[0]
            choose_eb = dist_eb < dist_skin[near_eye_pts]
            if np.any(choose_eb):
                nearest_fid[eye_idx_all[choose_eb]] = front_eyeball_fids[nn_eb[choose_eb]]

    rel_all = pos_f64 - f_centers[nearest_fid]
    lxyz_m_all = np.einsum("nji,nj->ni", f_orients[nearest_fid], rel_all)
    noff_m_all = lxyz_m_all[:, 1]
    toff_m_all = np.hypot(lxyz_m_all[:, 0], lxyz_m_all[:, 2])

    # Discard deep interior Brush subsurface skull filler splats (noff < -3.6mm inside the face)
    # from BOTH inner_* and outer_*: outer_shell weight depends strictly on perimeter (1 - w_perim)
    # so buried dark filler splats inside the skull/chin/mouth never revive in outer_shell!
    w_perim = evaluate_inner_face_weight(pos_f64, anatomy)
    tang_limit = np.where(lip_parting_zone, 0.0085, 0.0055)
    inward_floor = np.where(
        lip_parting_zone | topo.eyeball_faces[nearest_fid],
        -0.0046,
        -0.0024,
    )
    surface_h = estimate_local_p0_surface_offset(
        nearest_fid=nearest_fid,
        normal_offsets=noff_m_all,
        opacities=cloud.opacities.astype(np.float64),
        faces=faces,
        num_vertices=len(v_neutral),
        exclude_face_mask=topo.eyeball_faces | topo.inner_mouth_faces | topo.teeth_faces,
    )
    # Depth is measured against the *local P0 skin surface* (not the FLAME surface): FLAME cheeks
    # and jaw sides often bulge several mm past the real skin, which previously classified visible
    # cheek splats as buried filler and dropped them (visible seam line along the cheek/jaw).
    w_depth = smooth_step_cos((noff_m_all - surface_h[nearest_fid] - inward_floor) / 0.0014)
    w_tang = 1.0 - smooth_step_cos((toff_m_all - tang_limit) / 0.0022)

    p0_w_in = np.clip(w_perim * w_depth * w_tang, 0.0, 1.0)
    # Run v4 coverage-preserving Partition of Unity: whatever weight a P0 splat does not hand to the
    # inner FLAME layer stays on the rigid outer shell, so total coverage across the seam equals P0:
    #   * splats beyond the FLAME surface tangentially (w_tang < 1) remain outer;
    #   * splats "behind" the FLAME surface near the perimeter (FLAME cheeks often bulge past the
    #     real cheek) remain outer instead of vanishing;
    #   * only in the central face core (mouth/eyes, exposed when the jaw opens) is buried Brush
    #     subsurface filler (w_depth < 1) dropped from both layers, exactly as before.
    core_w = smooth_step_cos((w_perim - FACE_CORE_W_START) / FACE_CORE_W_WIDTH)
    # Run v5.2: gate w_tang out inside the face core (core_w -> 1) so P0 splats behind the
    # excluded lip-slit / eye-socket bridge never resurrect in outer_shell with p0_w_out = 1.0!
    # Bit-for-bit identical on the perimeter (w_perim <= FACE_CORE_W_START where core_w == 0).
    eff_w_tang = w_tang + core_w * (1.0 - w_tang)
    deep_share = w_perim * eff_w_tang * (1.0 - w_depth)
    p0_w_out = np.clip(1.0 - w_perim * eff_w_tang + deep_share * (1.0 - core_w), 0.0, 1.0)
    raw_alpha = np.clip(cloud.opacities.astype(np.float64), 0.0, 0.999999)

    eff_alpha_out = np.where(
        p0_w_out <= 1e-5,
        0.0,
        1.0 - np.power(1.0 - raw_alpha, np.power(p0_w_out, OUTER_SEAM_OPACITY_GAMMA)),
    )
    eff_alpha_in = np.where(
        p0_w_in <= 1e-5,
        0.0,
        1.0 - np.power(1.0 - raw_alpha, np.power(p0_w_in, OUTER_SEAM_OPACITY_GAMMA)),
    )

    keep_out = eff_alpha_out >= MIN_OUTER_EFFECTIVE_OPACITY
    kept_pos = cloud.positions_up[keep_out]
    kept_pos_f64 = pos_f64[keep_out]
    kept_quat = cloud.quats_up_wxyz[keep_out]
    kept_scale = cloud.scales_up[keep_out]
    kept_opacity = eff_alpha_out[keep_out].astype(np.float32)
    kept_dc = cloud.dc[keep_out].copy()
    kept_sh_rest = cloud.sh_rest_cm[keep_out].copy()

    # Darken strictly deep interior-skull Brush filler splats behind the open-backed FLAME
    # inner_mouth cavity (>14mm inward from exterior FLAME & |x| < 36mm so right/left cheek skin
    # is NEVER touched!) so oblique Yaw ±30..60° rays entering an open mouth hit dark shadow.
    buried_oral_skull = (
        (dist_skin[keep_out] > ORAL_INTERIOR_DARKEN_DEPTH_M)
        & (noff_m_all[keep_out] < -ORAL_INTERIOR_DARKEN_DEPTH_M)
        & (np.abs(kept_pos_f64[:, 0] - anatomy.eye_mid[0]) < 0.036)
        & (kept_pos_f64[:, 1] > anatomy.chin_bottom_y + 0.016)
        & (kept_pos_f64[:, 1] < anatomy.eye_mid[1] - 0.042)
        & (kept_pos_f64[:, 2] > anatomy.eye_mid[2] - 0.055)
        & (kept_pos_f64[:, 2] < anatomy.eye_mid[2] + 0.005)
    )
    if np.any(buried_oral_skull):
        dark_rgb = np.array(ORAL_INTERIOR_DARKEN_RGB, dtype=np.float32)
        dark_dc = ((dark_rgb - 0.5) / np.float32(SH0_C0)).astype(np.float32)
        kept_dc[buried_oral_skull] = dark_dc[None, :]
        kept_sh_rest[buried_oral_skull] = 0.0

    # 3. Smooth chin-to-collar neck skinning weight w_H in [0, 1] (stationary sweater = 0, head = 1)
    neck_piv = anatomy.neck_pivot_world
    r_neck_xz = np.hypot(kept_pos_f64[:, 0] - neck_piv[0], (kept_pos_f64[:, 2] - 0.005) * 0.85)
    y_top = anatomy.chin_bottom_y + 0.008
    y_bot = anatomy.chin_bottom_y - 0.044
    collar_suppression = np.where(
        kept_pos_f64[:, 1] < y_top,
        1.0 - smooth_step_cos((r_neck_xz - 0.068) / 0.022),
        1.0,
    )
    y_head_ramp = smooth_step_cos((kept_pos_f64[:, 1] - y_bot) / max(0.020, y_top - y_bot))
    head_weight = np.where(
        kept_pos_f64[:, 1] >= y_top,
        1.0,
        y_head_ramp * collar_suppression,
    ).astype(np.float32)

    # 4. Construct 5 rigid anchor triangles (+15 vertices, +5 faces) around FLAME neck joint J_1
    base_nv = int(FlameTopologyConst.NUM_VERTS)
    base_nf = int(FlameTopologyConst.NUM_FACES)
    n_bands = int(OuterShellConst.NUM_RIGID_ANCHOR_FACES)
    nj = int(FlameTopologyConst.NUM_JOINTS)

    anchor_origin_shaped = neck_piv - t0_f64
    anchor_v_shaped = np.zeros((n_bands * 3, 3), dtype=np.float32)
    anchor_lbs = np.zeros((n_bands * 3, nj), dtype=np.float32)
    anchor_faces = np.zeros((n_bands, 3), dtype=np.int32)

    for b_idx, w1 in enumerate(ANCHOR_NECK_WEIGHT_BANDS):
        v_base = b_idx * 3
        p_b = anchor_origin_shaped.copy()
        anchor_v_shaped[v_base + 0] = p_b.astype(np.float32)
        anchor_v_shaped[v_base + 1] = (p_b + np.array([ANCHOR_EDGE_LENGTH_M, 0.0, 0.0])).astype(
            np.float32
        )
        anchor_v_shaped[v_base + 2] = (p_b + np.array([0.0, ANCHOR_EDGE_LENGTH_M, 0.0])).astype(
            np.float32
        )
        anchor_lbs[v_base : v_base + 3, 0] = np.float32(1.0 - w1)
        anchor_lbs[v_base : v_base + 3, 1] = np.float32(w1)
        anchor_faces[b_idx] = np.array(
            [base_nv + v_base, base_nv + v_base + 1, base_nv + v_base + 2],
            dtype=np.int32,
        )

    # 5. Biject outer P0 splats onto their assigned rigid LBS anchor triangle
    anchor_verts_world = anchor_v_shaped.astype(np.float64) + t0_f64[None, :]
    local_anchor_faces = np.arange(n_bands * 3, dtype=np.int32).reshape(n_bands, 3)
    a_centers, a_orients, a_scales = compute_triangle_frames(anchor_verts_world, local_anchor_faces)

    band_ids = np.clip(np.rint(head_weight * float(n_bands - 1)).astype(np.int32), 0, n_bands - 1)
    outer_binding = (base_nf + band_ids).astype(np.int32)

    c_sel = a_centers[band_ids]
    m_sel = a_orients[band_ids]
    s_sel = a_scales[band_ids]

    rel_pos = kept_pos_f64 - c_sel
    outer_local_xyz = (np.einsum("nji,nj->ni", m_sel, rel_pos) / s_sel[:, None]).astype(np.float32)

    r_up = rotmats_from_quats_wxyz(kept_quat.astype(np.float64))
    r_local = np.einsum("nji,njk->nik", m_sel, r_up)
    outer_local_rot_wxyz = quats_wxyz_from_rotmats(r_local)
    outer_local_scale = (kept_scale.astype(np.float64) / s_sel[:, None]).astype(np.float32)

    # 6. Biject topological P0 inner splats + soft end-to-end learnable oral/teeth/sclera starters
    keep_in = eff_alpha_in >= MIN_OUTER_EFFECTIVE_OPACITY
    in_bind_p0 = nearest_fid[keep_in].astype(np.int32)
    sf_in = np.maximum(f_scales[in_bind_p0], 1e-6)
    in_local_xyz_p0 = (lxyz_m_all[keep_in] / sf_in[:, None]).astype(np.float32)
    r_in_up = rotmats_from_quats_wxyz(cloud.quats_up_wxyz[keep_in].astype(np.float64))
    r_in_loc = np.einsum("nji,njk->nik", f_orients[in_bind_p0], r_in_up)
    in_local_rot_p0 = quats_wxyz_from_rotmats(r_in_loc)
    in_local_scale_p0 = (cloud.scales_up[keep_in].astype(np.float64) / sf_in[:, None]).astype(
        np.float32
    )
    in_opacity_p0 = eff_alpha_in[keep_in].astype(np.float32)
    in_dc_p0 = cloud.dc[keep_in].copy()
    in_sh_rest_p0 = cloud.sh_rest_cm[keep_in].copy()

    # Run v6.0 orthogonal anchoring:
    # 1) surfel_p0 (geometry): stays 1.0 across ALL static exterior skin so surfels stay flat and
    #    glued to local P0 surface_h (zero cheek/jaw step!).
    # 2) anchor_p0 (appearance): stays 1.0 on the seam perimeter (w_perim <= 0.72) for zero seam,
    #    and smoothly tapers to 0.06 in the central face core (w_perim >= 0.88) so 1080p eye-level
    #    orbit views reconstruct GNM-level pores, brow hairs, nostrils, and nose-tip specular!
    #    Eyelids stay gently anchored (0.25) to prevent monocular video crust.
    w_perim_in = w_perim[keep_in]
    core_taper = smooth_step_cos(
        (w_perim_in - ANCHOR_CORE_W_START) / max(1e-5, ANCHOR_CORE_W_END - ANCHOR_CORE_W_START)
    )
    anchor_p0 = (
        ANCHOR_WEIGHT_SKIN + (ANCHOR_WEIGHT_CORE_SKIN - ANCHOR_WEIGHT_SKIN) * core_taper
    ).astype(np.float32)
    anchor_p0[topo.eyelid_faces[in_bind_p0]] = ANCHOR_WEIGHT_EYELID
    anchor_p0[lip_parting_zone[keep_in]] = ANCHOR_WEIGHT_LIP_PARTING
    anchor_p0[topo.eyeball_faces[in_bind_p0]] = ANCHOR_WEIGHT_EYEBALL
    anchor_list: list[NDArray[np.float32]] = [anchor_p0]

    surfel_p0 = np.full(int(np.count_nonzero(keep_in)), ANCHOR_WEIGHT_SKIN, dtype=np.float32)
    surfel_p0[topo.eyelid_faces[in_bind_p0]] = ANCHOR_WEIGHT_EYELID
    surfel_p0[lip_parting_zone[keep_in]] = ANCHOR_WEIGHT_LIP_PARTING
    surfel_p0[topo.eyeball_faces[in_bind_p0]] = ANCHOR_WEIGHT_EYEBALL
    surfel_list: list[NDArray[np.float32]] = [surfel_p0]

    seed_xyz_list: list[NDArray[np.float32]] = [in_local_xyz_p0]
    seed_rot_list: list[NDArray[np.float32]] = [in_local_rot_p0]
    seed_scale_list: list[NDArray[np.float32]] = [in_local_scale_p0]
    seed_op_list: list[NDArray[np.float32]] = [in_opacity_p0]
    seed_dc_list: list[NDArray[np.float32]] = [in_dc_p0]
    seed_rest_list: list[NDArray[np.float32]] = [in_sh_rest_p0]
    seed_bind_list: list[NDArray[np.int32]] = [in_bind_p0]

    def _append_subgrid_starters(
        target_fids: NDArray[np.int32],
        world_scale_m: float,
        opacity_val: float,
        rgb_tone: NDArray[np.float32],
        offsets: tuple[tuple[float, float], ...] = SUBGRID_BARY_OFFSETS,
    ) -> None:
        if len(target_fids) == 0:
            return
        n_f = len(target_fids)
        sf_f = np.maximum(f_scales[target_fids], 1e-5).astype(np.float32)
        dc_val = ((rgb_tone.reshape(1, 3) - 0.5) / np.float32(SH0_C0)).astype(np.float32)
        sc_local = np.repeat((np.float32(world_scale_m) / sf_f)[:, None], 3, axis=1).astype(
            np.float32
        )
        for ox, oz in offsets:
            bary = np.broadcast_to(np.array([ox, 0.0, oz], dtype=np.float32), (n_f, 3)).copy()
            rot_id = np.broadcast_to(
                np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_f, 4)
            ).copy()
            seed_xyz_list.append(bary)
            seed_rot_list.append(rot_id)
            seed_scale_list.append(sc_local.copy())
            seed_op_list.append(np.full(n_f, opacity_val, dtype=np.float32))
            seed_dc_list.append(np.broadcast_to(dc_val, (n_f, 3)).copy())
            seed_rest_list.append(np.zeros((n_f, 45), dtype=np.float32))
            seed_bind_list.append(target_fids.copy())
            anchor_list.append(np.zeros(n_f, dtype=np.float32))
            surfel_list.append(np.zeros(n_f, dtype=np.float32))

    # Fine 3x3 learnable starters on labial upper & lower teeth (resolves individual incisors!)
    labial_teeth_fids = np.where(topo.teeth_labial_faces & active_face_mask)[0].astype(np.int32)
    _append_subgrid_starters(
        labial_teeth_fids,
        world_scale_m=TEETH_STARTER_WORLD_SCALE_M,
        opacity_val=TEETH_STARTER_OPACITY,
        rgb_tone=np.array([0.66, 0.60, 0.54], dtype=np.float32),
        offsets=TEETH_SUBGRID_BARY_OFFSETS,
    )

    # Soft learnable starters on inner-lip & oral cavity mucosa
    mucosa_fids = np.where(topo.inner_mouth_faces & active_face_mask)[0].astype(np.int32)
    _append_subgrid_starters(
        mucosa_fids,
        world_scale_m=MUCOSA_STARTER_WORLD_SCALE_M,
        opacity_val=MUCOSA_STARTER_OPACITY,
        rgb_tone=np.array([0.26, 0.13, 0.13], dtype=np.float32),
    )

    # Soft learnable sclera starters on anterior sclera triangles occluded by eyelids in P0 orbit
    bind_counts = np.bincount(in_bind_p0, minlength=len(faces))
    p0_eb_mask = topo.sclera_faces[in_bind_p0]
    if int(np.sum(p0_eb_mask)) >= 8:
        p0_eb_rgb = np.clip(0.5 + SH0_C0 * in_dc_p0[p0_eb_mask].astype(np.float64), 0.0, 1.0)
        p0_eb_luma = 0.299 * p0_eb_rgb[:, 0] + 0.587 * p0_eb_rgb[:, 1] + 0.114 * p0_eb_rgb[:, 2]
        bright_s = p0_eb_luma >= float(np.percentile(p0_eb_luma, 60.0))
        sclera_tone = (
            np.clip(np.median(p0_eb_rgb[bright_s], axis=0), 0.45, 0.72).astype(np.float32)
            if np.any(bright_s)
            else np.array([0.62, 0.58, 0.56], dtype=np.float32)
        )
    else:
        sclera_tone = np.array([0.62, 0.58, 0.56], dtype=np.float32)

    # Restrict sclera starters strictly to anterior palpebral faces (|dy| <= 5.5mm) so unseen
    # deep superior/inferior sclera does not spawn pure-white blobs that poke through eyelids!
    sclera_in_palpebral = (
        np.abs(f_centers[:, 1] - anatomy.left_eye_center[1]) <= SCLERA_STARTER_Y_LIMIT_M
    ) | (np.abs(f_centers[:, 1] - anatomy.right_eye_center[1]) <= SCLERA_STARTER_Y_LIMIT_M)
    uncovered_sclera_fids = np.where(
        topo.sclera_faces & (f_orients[:, 2, 1] >= 0.12) & sclera_in_palpebral & (bind_counts < 2)
    )[0].astype(np.int32)
    _append_subgrid_starters(
        uncovered_sclera_fids,
        world_scale_m=SCLERA_STARTER_WORLD_SCALE_M,
        opacity_val=SCLERA_STARTER_OPACITY,
        rgb_tone=sclera_tone,
    )

    covered_faces = np.unique(np.concatenate(seed_bind_list, axis=0))
    uncovered_fids = np.setdiff1d(active_face_indices, covered_faces, assume_unique=False).astype(
        np.int32
    )
    if len(uncovered_fids) > 0:
        n_u = len(uncovered_fids)
        sf_u = np.maximum(f_scales[uncovered_fids], 1e-5).astype(np.float32)
        oral_dc = (
            (np.array([0.22, 0.12, 0.12], dtype=np.float32) - 0.5) / np.float32(SH0_C0)
        ).reshape(1, 3)
        p0_skin_m = topo.exterior_skin_faces[in_bind_p0]
        if int(np.sum(p0_skin_m)) >= 8:
            skin_dc = np.median(in_dc_p0[p0_skin_m], axis=0).astype(np.float32).reshape(1, 3)
        else:
            skin_dc = (
                (np.array([0.66, 0.52, 0.44], dtype=np.float32) - 0.5) / np.float32(SH0_C0)
            ).reshape(1, 3)
        is_u_skin = topo.exterior_skin_faces[uncovered_fids]
        u_dc = np.where(is_u_skin[:, None], skin_dc, oral_dc).astype(np.float32)
        u_op = np.where(is_u_skin, FALLBACK_SKIN_SEED_OPACITY, FALLBACK_SEED_OPACITY).astype(
            np.float32
        )
        u_anchor = np.where(is_u_skin, ANCHOR_WEIGHT_SKIN, 0.0).astype(np.float32)
        u_anchor[topo.eyelid_faces[uncovered_fids]] = ANCHOR_WEIGHT_EYELID
        seed_xyz_list.append(np.zeros((n_u, 3), dtype=np.float32))
        seed_rot_list.append(
            np.broadcast_to(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_u, 4)).copy()
        )
        seed_scale_list.append(
            np.repeat((FALLBACK_SEED_WORLD_SCALE_M / sf_u)[:, None], 3, axis=1).astype(np.float32)
        )
        seed_op_list.append(u_op)
        seed_dc_list.append(u_dc)
        seed_rest_list.append(np.zeros((n_u, 45), dtype=np.float32))
        seed_bind_list.append(uncovered_fids)
        anchor_list.append(u_anchor)
        surfel_list.append(u_anchor.copy())

    learnable_face_mask = (
        topo.eyeball_faces | topo.inner_mouth_faces | topo.teeth_faces | topo.aperture_faces
    ).astype(np.bool_)
    oral_cavity_face_mask = (topo.inner_mouth_faces | topo.teeth_faces).astype(np.bool_)
    face_w_in_arr = vert_w_in[faces].mean(axis=1).astype(np.float32)
    brow_y_max = float(anatomy.eye_mid[1] + 0.35 * anatomy.interocular_m)
    chin_y_min = float(anatomy.chin_bottom_y + 0.006)
    core_dyn_skin = (
        topo.exterior_skin_faces
        & (face_w_in_arr >= 0.80)
        & (f_centers[:, 1] <= brow_y_max)
        & (f_centers[:, 1] >= chin_y_min)
        & (f_centers[:, 2] > float(anatomy.eye_mid[2]) - 0.015)
    )
    dynamic_blend_face_mask = (
        (
            topo.eyelid_faces
            | topo.lips_tight_faces
            | topo.inner_mouth_faces
            | topo.teeth_faces
            | core_dyn_skin
        )
        & (~topo.eyeball_faces)
        & (topo.inner_mouth_faces | topo.teeth_faces | (face_w_in_arr >= 0.78))
    ).astype(np.bool_)

    return OuterShellBundle(
        outer_pos_up=kept_pos,
        outer_quat_up_wxyz=kept_quat,
        outer_scale_up=kept_scale,
        outer_opacity=kept_opacity,
        outer_dc=kept_dc,
        outer_sh_rest_cm=kept_sh_rest,
        outer_head_weight=head_weight,
        outer_local_xyz=outer_local_xyz,
        outer_local_rot_wxyz=outer_local_rot_wxyz,
        outer_local_scale=outer_local_scale,
        outer_binding=outer_binding,
        anchor_v_shaped=anchor_v_shaped,
        anchor_lbs_weights=anchor_lbs,
        anchor_faces=anchor_faces,
        active_face_indices=active_face_indices,
        vertex_inner_weights=vert_w_in.astype(np.float32),
        neck_pivot_world=neck_piv.astype(np.float32),
        left_eye_world=anatomy.left_eye_center.astype(np.float32),
        right_eye_world=anatomy.right_eye_center.astype(np.float32),
        inner_local_xyz=np.concatenate(seed_xyz_list, axis=0).astype(np.float32),
        inner_local_rot_wxyz=np.concatenate(seed_rot_list, axis=0).astype(np.float32),
        inner_local_scale=np.concatenate(seed_scale_list, axis=0).astype(np.float32),
        inner_opacity=np.concatenate(seed_op_list, axis=0).astype(np.float32),
        inner_dc=np.concatenate(seed_dc_list, axis=0).astype(np.float32),
        inner_sh_rest_cm=np.concatenate(seed_rest_list, axis=0).astype(np.float32),
        inner_binding=np.concatenate(seed_bind_list, axis=0).astype(np.int32),
        eye_region_face_mask=eye_region_face_mask,
        aperture_face_mask=aperture_face_mask,
        orbit_eyes_pose=eyes_pose_0,
        inner_anchor_weight=np.concatenate(anchor_list, axis=0).astype(np.float32),
        learnable_face_mask=learnable_face_mask,
        face_surface_h=surface_h.astype(np.float32),
        oral_cavity_face_mask=oral_cavity_face_mask,
        eyeball_face_mask=topo.eyeball_faces.astype(np.bool_),
        eyelid_face_mask=topo.eyelid_faces.astype(np.bool_),
        teeth_face_mask=topo.teeth_faces.astype(np.bool_),
        lips_tight_face_mask=topo.lips_tight_faces.astype(np.bool_),
        inner_surfel_weight=np.concatenate(surfel_list, axis=0).astype(np.float32),
        face_w_in=face_w_in_arr,
        dynamic_blend_face_mask=dynamic_blend_face_mask,
    )


def save_outer_shell_npz(bundle: OuterShellBundle, output_path: Path) -> None:
    """Serialize an ``OuterShellBundle`` to NumPy ``.npz`` archive."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        outer_pos_up=bundle.outer_pos_up,
        outer_quat_up_wxyz=bundle.outer_quat_up_wxyz,
        outer_scale_up=bundle.outer_scale_up,
        outer_opacity=bundle.outer_opacity,
        outer_dc=bundle.outer_dc,
        outer_sh_rest_cm=bundle.outer_sh_rest_cm,
        outer_head_weight=bundle.outer_head_weight,
        outer_local_xyz=bundle.outer_local_xyz,
        outer_local_rot_wxyz=bundle.outer_local_rot_wxyz,
        outer_local_scale=bundle.outer_local_scale,
        outer_binding=bundle.outer_binding,
        anchor_v_shaped=bundle.anchor_v_shaped,
        anchor_lbs_weights=bundle.anchor_lbs_weights,
        anchor_faces=bundle.anchor_faces,
        active_face_indices=bundle.active_face_indices,
        vertex_inner_weights=bundle.vertex_inner_weights,
        neck_pivot_world=bundle.neck_pivot_world,
        left_eye_world=bundle.left_eye_world,
        right_eye_world=bundle.right_eye_world,
        inner_local_xyz=bundle.inner_local_xyz,
        inner_local_rot_wxyz=bundle.inner_local_rot_wxyz,
        inner_local_scale=bundle.inner_local_scale,
        inner_opacity=bundle.inner_opacity,
        inner_dc=bundle.inner_dc,
        inner_sh_rest_cm=bundle.inner_sh_rest_cm,
        inner_binding=bundle.inner_binding,
        eye_region_face_mask=bundle.eye_region_face_mask,
        aperture_face_mask=bundle.aperture_face_mask,
        orbit_eyes_pose=bundle.orbit_eyes_pose,
        inner_anchor_weight=bundle.inner_anchor_weight,
        learnable_face_mask=bundle.learnable_face_mask,
        face_surface_h=bundle.face_surface_h,
        oral_cavity_face_mask=bundle.oral_cavity_face_mask,
        eyeball_face_mask=bundle.eyeball_face_mask,
        eyelid_face_mask=bundle.eyelid_face_mask,
        teeth_face_mask=bundle.teeth_face_mask,
        lips_tight_face_mask=bundle.lips_tight_face_mask,
        inner_surfel_weight=bundle.inner_surfel_weight,
        face_w_in=bundle.face_w_in,
        dynamic_blend_face_mask=bundle.dynamic_blend_face_mask,
    )


def load_outer_shell_npz(npz_path: Path) -> OuterShellBundle:
    """Load an ``OuterShellBundle`` from ``outer_shell.npz``."""
    with np.load(npz_path) as data:
        base_nf = int(FlameTopologyConst.NUM_FACES)
        has_inner = "inner_local_xyz" in data
        return OuterShellBundle(
            outer_pos_up=np.asarray(data["outer_pos_up"], dtype=np.float32),
            outer_quat_up_wxyz=np.asarray(data["outer_quat_up_wxyz"], dtype=np.float32),
            outer_scale_up=np.asarray(data["outer_scale_up"], dtype=np.float32),
            outer_opacity=np.asarray(data["outer_opacity"], dtype=np.float32),
            outer_dc=np.asarray(data["outer_dc"], dtype=np.float32),
            outer_sh_rest_cm=np.asarray(data["outer_sh_rest_cm"], dtype=np.float32),
            outer_head_weight=np.asarray(data["outer_head_weight"], dtype=np.float32),
            outer_local_xyz=np.asarray(data["outer_local_xyz"], dtype=np.float32),
            outer_local_rot_wxyz=np.asarray(data["outer_local_rot_wxyz"], dtype=np.float32),
            outer_local_scale=np.asarray(data["outer_local_scale"], dtype=np.float32),
            outer_binding=np.asarray(data["outer_binding"], dtype=np.int32),
            anchor_v_shaped=np.asarray(data["anchor_v_shaped"], dtype=np.float32),
            anchor_lbs_weights=np.asarray(data["anchor_lbs_weights"], dtype=np.float32),
            anchor_faces=np.asarray(data["anchor_faces"], dtype=np.int32),
            active_face_indices=np.asarray(data["active_face_indices"], dtype=np.int32),
            vertex_inner_weights=np.asarray(data["vertex_inner_weights"], dtype=np.float32),
            neck_pivot_world=np.asarray(data["neck_pivot_world"], dtype=np.float32),
            left_eye_world=np.asarray(data["left_eye_world"], dtype=np.float32),
            right_eye_world=np.asarray(data["right_eye_world"], dtype=np.float32),
            inner_local_xyz=(
                np.asarray(data["inner_local_xyz"], dtype=np.float32)
                if has_inner
                else np.zeros((0, 3), dtype=np.float32)
            ),
            inner_local_rot_wxyz=(
                np.asarray(data["inner_local_rot_wxyz"], dtype=np.float32)
                if has_inner
                else np.zeros((0, 4), dtype=np.float32)
            ),
            inner_local_scale=(
                np.asarray(data["inner_local_scale"], dtype=np.float32)
                if has_inner
                else np.zeros((0, 3), dtype=np.float32)
            ),
            inner_opacity=(
                np.asarray(data["inner_opacity"], dtype=np.float32)
                if has_inner
                else np.zeros((0,), dtype=np.float32)
            ),
            inner_dc=(
                np.asarray(data["inner_dc"], dtype=np.float32)
                if has_inner
                else np.zeros((0, 3), dtype=np.float32)
            ),
            inner_sh_rest_cm=(
                np.asarray(data["inner_sh_rest_cm"], dtype=np.float32)
                if has_inner
                else np.zeros((0, 45), dtype=np.float32)
            ),
            inner_binding=(
                np.asarray(data["inner_binding"], dtype=np.int32)
                if has_inner
                else np.zeros((0,), dtype=np.int32)
            ),
            eye_region_face_mask=(
                np.asarray(data["eye_region_face_mask"], dtype=np.bool_)
                if "eye_region_face_mask" in data
                else np.zeros((base_nf,), dtype=np.bool_)
            ),
            aperture_face_mask=(
                np.asarray(data["aperture_face_mask"], dtype=np.bool_)
                if "aperture_face_mask" in data
                else np.zeros((base_nf,), dtype=np.bool_)
            ),
            orbit_eyes_pose=(
                np.asarray(data["orbit_eyes_pose"], dtype=np.float32)
                if "orbit_eyes_pose" in data
                else np.zeros((6,), dtype=np.float32)
            ),
            inner_anchor_weight=(
                np.asarray(data["inner_anchor_weight"], dtype=np.float32)
                if "inner_anchor_weight" in data
                else np.zeros((0,), dtype=np.float32)
            ),
            learnable_face_mask=(
                np.asarray(data["learnable_face_mask"], dtype=np.bool_)
                if "learnable_face_mask" in data
                else np.zeros((0,), dtype=np.bool_)
            ),
            face_surface_h=(
                np.asarray(data["face_surface_h"], dtype=np.float32)
                if "face_surface_h" in data
                else np.zeros((base_nf,), dtype=np.float32)
            ),
            oral_cavity_face_mask=(
                np.asarray(data["oral_cavity_face_mask"], dtype=np.bool_)
                if "oral_cavity_face_mask" in data
                else np.zeros((base_nf,), dtype=np.bool_)
            ),
            eyeball_face_mask=(
                np.asarray(data["eyeball_face_mask"], dtype=np.bool_)
                if "eyeball_face_mask" in data
                else np.zeros((base_nf,), dtype=np.bool_)
            ),
            eyelid_face_mask=(
                np.asarray(data["eyelid_face_mask"], dtype=np.bool_)
                if "eyelid_face_mask" in data
                else np.zeros((base_nf,), dtype=np.bool_)
            ),
            teeth_face_mask=(
                np.asarray(data["teeth_face_mask"], dtype=np.bool_)
                if "teeth_face_mask" in data
                else np.zeros((base_nf,), dtype=np.bool_)
            ),
            lips_tight_face_mask=(
                np.asarray(data["lips_tight_face_mask"], dtype=np.bool_)
                if "lips_tight_face_mask" in data
                else np.zeros((base_nf,), dtype=np.bool_)
            ),
            inner_surfel_weight=(
                np.asarray(data["inner_surfel_weight"], dtype=np.float32)
                if "inner_surfel_weight" in data
                else np.zeros((0,), dtype=np.float32)
            ),
            face_w_in=(
                np.asarray(data["face_w_in"], dtype=np.float32)
                if "face_w_in" in data
                else np.zeros((base_nf,), dtype=np.float32)
            ),
            dynamic_blend_face_mask=(
                np.asarray(data["dynamic_blend_face_mask"], dtype=np.bool_)
                if "dynamic_blend_face_mask" in data
                else np.zeros((base_nf,), dtype=np.bool_)
            ),
        )
