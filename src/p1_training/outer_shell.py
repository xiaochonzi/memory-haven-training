"""P0 360-degree outer shell parsing, inner-face anatomical masking, and rigid FLAME binding.

Converts the Stage-E canonicalized P0 3DGS model (``avatar_360.ply``) from COLMAP coordinates
into the upright canonical FLAME world frame, partitions the head/bust across a smooth 3D
rounded-rectangle super-ellipsoid inner-face seam, constructs 5 rigid LBS anchor triangles
spanning neck-to-head skinning weights, and bijects every kept outer Gaussian into triangle-local
``GVA2`` coordinates so the entire 360-degree avatar renders as a single unified ``gv_avatar.bin``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from p1_training.enums import FlameTopologyConst, OuterShellConst

# Exact SH1..SH3 basis parity under COLMAP (x, y, z) -> Upright (x, -y, -z) coordinate flip.
# Matches both GraphDECO CUDA forward.cu and avatar-360-web GaussianSplatCanvas.tsx GVA2 shader.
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
OUTER_SEAM_OPACITY_GAMMA: float = 0.82
MIN_OUTER_EFFECTIVE_OPACITY: float = 0.008
MIN_ACTIVE_FACE_VERTEX_WEIGHT: float = 0.012
EYEBALL_LBS_THRESHOLD: float = 0.40
PROCEDURAL_TEETH_START_VID: int = 5023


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
    """Complete precomputed P0 outer shell rig for CUDA co-rasterization and GVA2 export."""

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
    """Compute triangle centers ``(F, 3)``, frame matrices ``(F, 3, 3)``, and scales ``(F,)``.

    Mirrors ``GaussianAvatars`` ``compute_face_orientation`` and Web ``computeFaceFrames`` 1:1.

    Args:
        verts: Vertex coordinates of shape ``(V, 3)``.
        faces: Triangle vertex indices of shape ``(F, 3)``.

    Returns:
        Tuple ``(centers, orient_mats, scales)`` where columns of ``orient_mats`` are
        ``(a0, a1, a2)`` with ``det == +1``.
    """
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


def parse_p0_ply_to_upright(ply_path: Path) -> UprightGaussianCloud:
    """Parse a binary_little_endian 3DGS PLY from COLMAP coords into upright FLAME world coords.

    Args:
        ply_path: Path to Stage-E canonicalized ``avatar_360.ply``.

    Returns:
        ``UprightGaussianCloud`` with upright positions, ``(w,x,y,z)`` rotations, linear scales,
        sigmoid opacities, raw DC coefficients, and 45-float channel-major SH1..SH3 coefficients.

    Raises:
        FileNotFoundError: If ``ply_path`` does not exist.
        ValueError: If PLY header is malformed or required 3DGS float properties are missing.
    """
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
    """Derive subject-specific 3D inner-face super-ellipsoid bounds and neck pivot from FLAME.

    Args:
        v_neutral_world: Neutral posed FLAME vertices ``(5143, 3)`` in upright world coordinates.
        v_shaped: Unposed shape+offset FLAME vertices ``(5143, 3)``.
        j_regressor: FLAME joint regressor ``(5, 5143)``.
        lbs_weights: FLAME LBS weights ``(5143, 5)``.
        neutral_translation: Neutral FLAME global translation ``(3,)``.

    Returns:
        ``InnerFaceAnatomy`` defining the smooth rounded-rectangle dynamic inner-face region.
    """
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

    brow_top_y = float(eye_mid[1] + 0.50 * interoc)
    chin_cut_y = chin_bottom_y - 0.005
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
            0.96 * interoc,
            0.5 * (brow_top_y - chin_cut_y) + 0.003,
            2.15 * abs(nose_tip_z - float(eye_mid[2])) + 0.028,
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
        z_cut=float(eye_mid[2] - 0.021),
        y_cut=chin_cut_y - 0.008,
    )


def evaluate_inner_face_weight(
    points_up: NDArray[np.float64],
    anatomy: InnerFaceAnatomy,
) -> NDArray[np.float64]:
    """Evaluate smooth C1 super-ellipsoid inner-face weight ``w_in in [0, 1]`` at 3D points.

    Covers eyebrows (including outer tails), eyes, nose, cheeks, lips, and chin with ``w_in = 1``,
    transitions smoothly over a ~16mm cosine band across forehead, temples, and submental jaw,
    and reaches ``0`` across hairline, hair bun, ears, back of head, neck, and sweater.
    """
    rel = np.abs((points_up - anatomy.face_center[None, :]) / anatomy.radii[None, :])
    super_norm = np.power(
        np.power(rel[:, 0], 2.8) + np.power(rel[:, 1], 2.8) + np.power(rel[:, 2], 2.2),
        1.0 / 2.8,
    )
    mean_r = float(anatomy.radii.mean())
    edist = (super_norm - 1.0) * mean_r
    w_ell = 1.0 - smooth_step_cos((edist + 0.004) / 0.017)
    w_z = smooth_step_cos((points_up[:, 2] - (anatomy.z_cut - 0.008)) / 0.014)
    w_y = smooth_step_cos((points_up[:, 1] - (anatomy.y_cut - 0.005)) / 0.012)
    return (w_ell * w_z * w_y).astype(np.float64)


def build_outer_shell_bundle(
    *,
    p0_ply_path: Path,
    v_shaped: NDArray[np.float32],
    faces: NDArray[np.int32],
    j_regressor: NDArray[np.float32],
    lbs_weights: NDArray[np.float32],
    neutral_translation: NDArray[np.float32],
) -> OuterShellBundle:
    """Build the unified P0 outer shell rig, active inner FLAME triangle list, and GVA2 bijection.

    Args:
        p0_ply_path: Stage-E canonicalized ``avatar_360.ply``.
        v_shaped: Subject-baked rest FLAME vertices ``(5143, 3)`` (template + shape + offset).
        faces: FLAME triangle indices ``(10144, 3)``.
        j_regressor: FLAME joint regressor ``(5, 5143)``.
        lbs_weights: FLAME LBS skinning weights ``(5143, 5)``.
        neutral_translation: Canonical orbit FLAME translation ``(3,)``.

    Returns:
        ``OuterShellBundle`` ready to serialize to ``outer_shell.npz``.
    """
    cloud = parse_p0_ply_to_upright(p0_ply_path)
    v_shaped_f64 = np.asarray(v_shaped, dtype=np.float64)
    t0_f64 = np.asarray(neutral_translation, dtype=np.float64).reshape(3)
    v_neutral = v_shaped_f64 + t0_f64[None, :]
    j_reg_f64 = np.asarray(j_regressor, dtype=np.float64)
    lbs_f64 = np.asarray(lbs_weights, dtype=np.float64)

    anatomy = derive_inner_face_anatomy(
        v_neutral_world=v_neutral,
        v_shaped=v_shaped_f64,
        j_regressor=j_reg_f64,
        lbs_weights=lbs_f64,
        neutral_translation=t0_f64,
    )

    # 1. Classify active inner dynamic FLAME triangles (inner face + seam + eyes + teeth)
    vert_w_in = evaluate_inner_face_weight(v_neutral, anatomy)
    face_max_w = vert_w_in[faces].max(axis=1)
    is_teeth_face = (faces >= PROCEDURAL_TEETH_START_VID).any(axis=1)
    eye_vert_w = lbs_f64[:, 3] + lbs_f64[:, 4]
    is_eye_face = eye_vert_w[faces].mean(axis=1) > EYEBALL_LBS_THRESHOLD
    active_face_mask = (face_max_w >= MIN_ACTIVE_FACE_VERTEX_WEIGHT) | is_teeth_face | is_eye_face
    active_face_indices = np.where(active_face_mask)[0].astype(np.int32)

    # 2. Filter P0 outer splats by complementary outer weight w_out = 1 - w_in
    pos_f64 = cloud.positions_up.astype(np.float64)
    p0_w_in = evaluate_inner_face_weight(pos_f64, anatomy)
    p0_w_out = 1.0 - p0_w_in
    raw_alpha = np.clip(cloud.opacities.astype(np.float64), 0.0, 0.999999)
    eff_alpha = np.where(
        p0_w_out <= 1e-5,
        0.0,
        1.0 - np.power(1.0 - raw_alpha, np.power(p0_w_out, OUTER_SEAM_OPACITY_GAMMA)),
    )
    keep = eff_alpha >= MIN_OUTER_EFFECTIVE_OPACITY

    kept_pos = cloud.positions_up[keep]
    kept_pos_f64 = pos_f64[keep]
    kept_quat = cloud.quats_up_wxyz[keep]
    kept_scale = cloud.scales_up[keep]
    kept_opacity = eff_alpha[keep].astype(np.float32)
    kept_dc = cloud.dc[keep]
    kept_sh_rest = cloud.sh_rest_cm[keep]

    # 3. Compute smooth neck-to-head weight w_H in [0, 1] (stationary collar = 0, rigid head = 1)
    neck_piv = anatomy.neck_pivot_world
    r_neck_xz = np.hypot(kept_pos_f64[:, 0] - neck_piv[0], (kept_pos_f64[:, 2] - 0.005) * 0.85)
    y_top = neck_piv[1] + 0.024
    y_bot = neck_piv[1] - 0.038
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

    # 4. Construct 5 rigid anchor triangles (+15 vertices, +5 faces) in v_shaped space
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

    # 5. Invert kept outer splats into exact local GVA2 coordinates on their assigned anchor face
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
    )


def save_outer_shell_npz(bundle: OuterShellBundle, output_path: Path) -> None:
    """Serialize an ``OuterShellBundle`` to compressed/uncompressed NumPy ``.npz`` archive."""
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
    )


def load_outer_shell_npz(npz_path: Path) -> OuterShellBundle:
    """Load an ``OuterShellBundle`` from ``outer_shell.npz``."""
    with np.load(npz_path) as data:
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
        )
