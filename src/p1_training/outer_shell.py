"""P0 360-degree outer shell parsing, FLAME-2023 surface snapping, and P0 inner warm-start.

Converts the Stage-E canonicalized P0 3DGS model (``avatar_360.ply``) from COLMAP coordinates
into the upright canonical FLAME world frame, snaps ``FLAME-2023`` ``static_offset`` to the
sub-millimeter P0 facial skin surface via sparse biharmonic displacement-Laplacian optimization,
partitions the 3DGS cloud with exact Partition-of-Unity opacity across a shell-aware inner-face
seam into:
1. ``outer_*`` Gaussians bound to 5 rigid LBS neck-to-head anchor triangles, and
2. ``inner_*`` warm-start Gaussians (plus procedural teeth & oral-cavity seeds) bound to active
   inner FLAME-2023 triangles so Iteration 0 is 100% seamless and razor-sharp.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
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
OUTER_SEAM_OPACITY_GAMMA: float = 1.0
MIN_OUTER_EFFECTIVE_OPACITY: float = 0.008
MIN_ACTIVE_FACE_VERTEX_WEIGHT: float = 0.012
EYEBALL_LBS_THRESHOLD: float = 0.40
EYE_REGION_RADIUS_M: float = 0.023
PROCEDURAL_TEETH_START_VID: int = 5023

SH0_C0: float = 0.28209479177387814
TEETH_SEED_BARY_OFFSETS: tuple[tuple[float, float], ...] = (
    (-0.20, -0.14),
    (0.20, -0.14),
    (-0.20, 0.14),
    (0.20, 0.14),
)
TEETH_SEED_WORLD_SCALE_M: float = 0.00175
TEETH_SEED_OPACITY: float = 0.920
ORAL_WALL_SEED_WORLD_SCALE_M: float = 0.00250
ORAL_WALL_SEED_OPACITY: float = 0.960
FALLBACK_SEED_WORLD_SCALE_M: float = 0.00090
FALLBACK_SEED_OPACITY: float = 0.006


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
    """Complete precomputed P0 outer shell + P0 inner warm-start rig for co-rasterization & GVA2."""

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
    """Compute triangle centers ``(F, 3)``, frame matrices ``(F, 3, 3)``, and scales ``(F,)``.

    Mirrors ``GaussianAvatars`` ``compute_face_orientation`` and Web ``computeFaceFrames`` 1:1.
    Column 1 (``a1``) of ``orient_mats`` is the outward unit triangle normal.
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
    """Derive subject-specific 3D inner-face super-ellipsoid bounds and neck pivot from FLAME.

    Tightened vertically just above the eyebrows (``eye_mid_y + 0.34 * interoc``) and laterally
    at the malar-cheek border (``0.85 * interoc``) so 100% of the static forehead, temples, hair,
    ears, and outer jaw stay crisp Stage-E P0 ``avatar_360.ply``.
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

    brow_top_y = float(eye_mid[1] + 0.34 * interoc)
    chin_cut_y = chin_bottom_y - 0.004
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
            0.85 * interoc,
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
        z_cut=float(eye_mid[2] - 0.020),
        y_cut=chin_cut_y - 0.007,
    )


def evaluate_inner_face_weight(
    points_up: NDArray[np.float64],
    anatomy: InnerFaceAnatomy,
) -> NDArray[np.float64]:
    """Evaluate smooth C1 super-ellipsoid inner-face weight ``w_in in [0, 1]`` at 3D points."""
    rel = np.abs((points_up - anatomy.face_center[None, :]) / anatomy.radii[None, :])
    super_norm = np.power(
        np.power(rel[:, 0], 2.8) + np.power(rel[:, 1], 2.8) + np.power(rel[:, 2], 2.2),
        1.0 / 2.8,
    )
    mean_r = float(anatomy.radii.mean())
    edist = (super_norm - 1.0) * mean_r
    w_ell = 1.0 - smooth_step_cos((edist + 0.004) / 0.015)
    w_z = smooth_step_cos((points_up[:, 2] - (anatomy.z_cut - 0.008)) / 0.014)
    w_y = smooth_step_cos((points_up[:, 1] - (anatomy.y_cut - 0.005)) / 0.012)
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

    Eliminates legacy FLAME-2020 -> FLAME-2023 shape-basis offsets (+7 mm forehead, +4 mm lower
    lip/chin, -5 mm lateral cheeks) via sparse biharmonic displacement-Laplacian optimization
    while rigidly pinning both eyeball spheres and posterior cranial/neck boundaries.

    Args:
        p0_ply_path: Stage-E canonicalized ``avatar_360.ply``.
        v_shaped_base: Rest FLAME vertices ``(5143, 3)`` including ``static_offset_init``.
        static_offset_init: Initial ``static_offset`` array ``(1, V_s, 3)`` or ``(V_s, 3)``.
        faces: FLAME triangle indices ``(10144, 3)``.
        j_regressor: FLAME joint regressor ``(5, 5143)``.
        lbs_weights: FLAME LBS weights ``(5143, 5)``.
        neutral_translation: Canonical orbit FLAME translation ``(3,)``.

    Returns:
        Tuple ``(v_shaped_refined, static_offset_refined_1_5023_3)`` where ``v_shaped_refined``
        has shape ``(5143, 3)`` and ``static_offset_refined`` preserves ``(1, 5023, 3)`` layout.
    """
    cloud = parse_p0_ply_to_upright(p0_ply_path)
    n_total = len(v_shaped_base)
    n_base = min(PROCEDURAL_TEETH_START_VID, n_total)
    t0 = np.asarray(neutral_translation, dtype=np.float64).reshape(3)
    v_cur = np.asarray(v_shaped_base, dtype=np.float64).copy()
    v_world = v_cur[:n_base] + t0[None, :]

    anat = derive_inner_face_anatomy(
        v_neutral_world=v_cur + t0[None, :],
        v_shaped=v_cur,
        j_regressor=np.asarray(j_regressor, dtype=np.float64),
        lbs_weights=np.asarray(lbs_weights, dtype=np.float64),
        neutral_translation=t0,
    )
    em = anat.eye_mid

    p0_mask = (
        (cloud.opacities >= 0.08)
        & (cloud.scales_up.max(axis=1) <= 0.0075)
        & (cloud.positions_up[:, 2] > em[2] - 0.025)
    )
    if int(np.sum(p0_mask)) < 128:
        s_raw = (
            static_offset_init if static_offset_init.ndim == 3 else static_offset_init[None, :, :]
        )
        return v_shaped_base.copy(), s_raw.astype(np.float32)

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
    w_pin[eye_w >= 0.12] = 80.0
    w_pin[(v_world[:, 2] < em[2] - 0.032) | (v_world[:, 1] < anat.chin_bottom_y - 0.018)] = 20.0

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
        & (v_world[:, 1] < em[1] + 0.043)
        & (v_world[:, 1] > anat.chin_bottom_y - 0.004)
        & (np.abs(v_world[:, 0] - em[0]) < 0.068)
        & (v_world[:, 2] > em[2] - 0.018)
    )

    w_data = np.zeros(n_base, dtype=np.float64)
    d_target = np.zeros((n_base, 3), dtype=np.float64)

    # Central frontal skin/lips/chin: exact 2.5D Z-heightfield snap
    front_idx = np.where(base_skin & (vn[:, 2] > 0.42))[0]
    nb_xy_list = tree_xy.query_ball_point(v_world[front_idx, :2], r=0.0026)
    for k_i, vid in enumerate(front_idx):
        nb = nb_xy_list[k_i]
        if len(nb) >= 5:
            dz = float(np.percentile(p0_pts[nb, 2], 82.0)) - float(v_world[vid, 2])
            if abs(dz) < 0.025:
                d_target[vid, 2] = dz
                w_data[vid] = 4.0

    # Lateral cheeks/jawline: 3D outward normal-ray tube snap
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

    v_cur[:n_base] += delta
    s_init_2d = (
        np.asarray(static_offset_init[0], dtype=np.float64).copy()
        if static_offset_init.ndim == 3
        else np.asarray(static_offset_init, dtype=np.float64).copy()
    )
    n_soff = min(n_base, len(s_init_2d))
    s_init_2d[:n_soff] += delta[:n_soff]
    s_refined = s_init_2d[None, :, :].astype(np.float32)
    return v_cur.astype(np.float32), s_refined


def detect_p0_lip_stomion_curve(
    *,
    positions_up: NDArray[np.float64],
    dc: NDArray[np.float32],
    opacities: NDArray[np.float32],
    v_neutral: NDArray[np.float64],
    lbs_weights: NDArray[np.float64],
    anatomy: InnerFaceAnatomy,
) -> NDArray[np.float64]:
    """Fit smooth quadratic lip-parting curve ``y_stom(x) = c0 + c1*(x-x0) + c2*(x-x0)^2``.

    Detects the dark closed-lip contact line directly from P0 splat luminance so upper-lip and
    lower-lip P0 splats bind strictly to upper-jaw vs lower-jaw FLAME triangles without cross-jaw
    tearing when the mouth opens. Falls back cleanly to the FLAME outer-lip jaw-LBS boundary on
    sparse or synthetic test point clouds.
    """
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


def build_outer_shell_bundle(
    *,
    p0_ply_path: Path,
    v_shaped: NDArray[np.float32],
    faces: NDArray[np.int32],
    j_regressor: NDArray[np.float32],
    lbs_weights: NDArray[np.float32],
    neutral_translation: NDArray[np.float32],
) -> OuterShellBundle:
    """Build P0 outer shell rig, P0 inner warm-start splats + oral seeds, and GVA2 bijection."""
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

    # 1. Classify active inner dynamic FLAME triangles and eye-region clamp mask
    vert_w_in = evaluate_inner_face_weight(v_neutral, anatomy)
    face_max_w = vert_w_in[faces].max(axis=1)
    is_teeth_face = (faces >= PROCEDURAL_TEETH_START_VID).any(axis=1)
    eye_vert_w = lbs_f64[:, 3] + lbs_f64[:, 4]
    is_eye_face = eye_vert_w[faces].mean(axis=1) > EYEBALL_LBS_THRESHOLD
    active_face_mask = (face_max_w >= MIN_ACTIVE_FACE_VERTEX_WEIGHT) | is_teeth_face | is_eye_face
    active_face_indices = np.where(active_face_mask)[0].astype(np.int32)

    f_centers, f_orients, f_scales = compute_triangle_frames(v_neutral, faces)
    d_face_le = np.linalg.norm(f_centers - anatomy.left_eye_center[None, :], axis=1)
    d_face_re = np.linalg.norm(f_centers - anatomy.right_eye_center[None, :], axis=1)
    eye_region_face_mask = (
        (d_face_le <= EYE_REGION_RADIUS_M)
        | (d_face_re <= EYE_REGION_RADIUS_M)
        | (eye_vert_w[faces].mean(axis=1) > 0.20)
    ).astype(np.bool_)

    # 2. Shell-aware Partition-of-Unity split between inner dynamic surface and rigid outer head
    #    Exclude eyeball triangles (is_eye_face) from general skin/eyelid binding so all 7,800+
    #    P0 eyelid, eyelash, caruncle, and tear-trough splats bind to eyelid skin (~is_eye_face)!
    jaw_face_w = lbs_f64[faces, 2].mean(axis=1)
    front_skin_cand = (
        (face_max_w >= MIN_ACTIVE_FACE_VERTEX_WEIGHT) & (~is_eye_face) & (~is_teeth_face)
    )
    outward_cand = front_skin_cand & (f_orients[:, 2, 1] >= 0.08)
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

    # Exclude central stomion-bridging triangles AND inner mouth-bag triangles that fold across
    # y_stom(x) (e.g. upper-bag jaw_w < 0.50 dipping below y_stom behind the lower lip, which
    # otherwise steals lower-lip P0 splats and leaves stalactites hanging in open-mouth speech!)
    in_central_oral_x = np.abs(f_centers[:, 0] - anatomy.eye_mid[0]) < 0.017
    is_central_bridge = in_central_oral_x & (jaw_face_w > 0.25) & (jaw_face_w < 0.70)
    is_inverted_mouth_bag = (np.abs(f_centers[:, 0] - anatomy.eye_mid[0]) < 0.022) & (
        ((jaw_face_w < 0.50) & (f_centers[:, 1] < y_stom_faces - 0.0004))
        | ((jaw_face_w >= 0.50) & (f_centers[:, 1] > y_stom_faces + 0.0004))
    )
    valid_skin_cand = outward_cand & (~is_central_bridge) & (~is_inverted_mouth_bag)
    front_skin_fids = (
        np.where(valid_skin_cand)[0].astype(np.int32)
        if np.any(valid_skin_cand)
        else (
            np.where(outward_cand)[0].astype(np.int32)
            if np.any(outward_cand)
            else active_face_indices
        )
    )

    ftree = cKDTree(f_centers[front_skin_fids])
    _, nn_local = ftree.query(pos_f64)
    nearest_skin_fid = front_skin_fids[nn_local]

    # Enforce strict upper-lip vs lower-lip jaw triangle consistency across central y_stom(x)
    upper_lip_cand = np.where(
        valid_skin_cand
        & (jaw_face_w <= 0.28)
        & (f_centers[:, 2] > anatomy.nose_tip_z - 0.020)
        & (np.abs(f_centers[:, 0] - anatomy.eye_mid[0]) < 0.018)
        & (f_centers[:, 1] >= y_stom_faces - 0.0004)
    )[0].astype(np.int32)
    lower_lip_cand = np.where(
        valid_skin_cand
        & (jaw_face_w >= 0.68)
        & (f_centers[:, 2] > anatomy.nose_tip_z - 0.024)
        & (np.abs(f_centers[:, 0] - anatomy.eye_mid[0]) < 0.018)
        & (f_centers[:, 1] <= y_stom_faces + 0.0004)
    )[0].astype(np.int32)

    lip_parting_zone = (
        (np.abs(pos_f64[:, 0] - anatomy.eye_mid[0]) < 0.0155)
        & (pos_f64[:, 1] > y_stom_all - 0.0160)
        & (pos_f64[:, 1] < y_stom_all + 0.0110)
        & (pos_f64[:, 2] > anatomy.nose_tip_z - 0.024)
    )
    if len(upper_lip_cand) > 0 and len(lower_lip_cand) > 0 and np.any(lip_parting_zone):
        up_mask = lip_parting_zone & (pos_f64[:, 1] >= y_stom_all)
        lo_mask = lip_parting_zone & (pos_f64[:, 1] < y_stom_all)
        if np.any(up_mask):
            _, nn_up = cKDTree(f_centers[upper_lip_cand]).query(pos_f64[up_mask])
            nearest_skin_fid[up_mask] = upper_lip_cand[nn_up]
        if np.any(lo_mask):
            _, nn_lo = cKDTree(f_centers[lower_lip_cand]).query(pos_f64[lo_mask])
            nearest_skin_fid[lo_mask] = lower_lip_cand[nn_lo]

    rel_all = pos_f64 - f_centers[nearest_skin_fid]
    lxyz_m_all = np.einsum("nji,nj->ni", f_orients[nearest_skin_fid], rel_all)
    noff_m_all = lxyz_m_all[:, 1]
    toff_m_all = np.hypot(lxyz_m_all[:, 0], lxyz_m_all[:, 2])

    in_mouth_zone = (
        (np.abs(pos_f64[:, 0] - anatomy.eye_mid[0]) < 0.032)
        & (pos_f64[:, 1] < anatomy.eye_mid[1] - 0.038)
        & (pos_f64[:, 1] > anatomy.chin_bottom_y + 0.012)
    )
    depth_floor = np.where(in_mouth_zone, -0.010, -0.0052)
    tang_limit = np.where(lip_parting_zone, 0.0095, 0.0055)
    w_depth = smooth_step_cos((noff_m_all - (depth_floor - 0.003)) / 0.0035)
    w_tang = 1.0 - smooth_step_cos((toff_m_all - tang_limit) / 0.0025)

    p0_w_in = np.clip(evaluate_inner_face_weight(pos_f64, anatomy) * w_depth * w_tang, 0.0, 1.0)
    # Discard internal Brush subsurface filler splats trapped deep inside the closed oral cavity
    # (z in [nose_tip_z - 38mm, nose_tip_z - 20mm] behind the lips) so they never freeze in
    # outer_shell (bind=10148) and appear as floating threads when the mouth opens!
    is_oral_subsurface_filler = (
        (np.abs(pos_f64[:, 0] - anatomy.eye_mid[0]) < 0.024)
        & (pos_f64[:, 1] > y_stom_all - 0.014)
        & (pos_f64[:, 1] < y_stom_all + 0.014)
        & (pos_f64[:, 2] > anatomy.nose_tip_z - 0.042)
        & (noff_m_all < -0.0042)
    )
    p0_w_in = np.where(is_oral_subsurface_filler, 0.0, p0_w_in)
    p0_w_out = np.where(is_oral_subsurface_filler, 0.0, 1.0 - p0_w_in)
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
    kept_dc = cloud.dc[keep_out]
    kept_sh_rest = cloud.sh_rest_cm[keep_out]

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

    # 6. Biject inner P0 splats onto active inner FLAME triangles + seed teeth & oral wall
    keep_in = eff_alpha_in >= MIN_OUTER_EFFECTIVE_OPACITY
    in_bind_p0 = nearest_skin_fid[keep_in].astype(np.int32)
    sf_in = np.maximum(f_scales[in_bind_p0], 1e-6)
    in_local_xyz_p0 = (lxyz_m_all[keep_in] / sf_in[:, None]).astype(np.float32)
    r_in_up = rotmats_from_quats_wxyz(cloud.quats_up_wxyz[keep_in].astype(np.float64))
    r_in_loc = np.einsum("nji,njk->nik", f_orients[in_bind_p0], r_in_up)
    in_local_rot_p0 = quats_wxyz_from_rotmats(r_in_loc)

    scales_in_world = cloud.scales_up[keep_in].astype(np.float64).copy()
    in_dc_p0 = cloud.dc[keep_in].copy()
    in_sh_rest_p0 = cloud.sh_rest_cm[keep_in].copy()
    pos_in_f64 = pos_f64[keep_in]
    y_stom_in = y_stom_all[keep_in]
    rgb_in = np.clip(0.5 + SH0_C0 * in_dc_p0.astype(np.float64), 0.0, 1.0)
    luma_in = 0.299 * rgb_in[:, 0] + 0.587 * rgb_in[:, 1] + 0.114 * rgb_in[:, 2]

    # De-bake closed-lip stomion & commissure AO crevices so lip opening / pursing (/o.u/) never
    # stretches baked black corner shadows into dark streaks or crumbs
    dx_mouth = np.abs(pos_in_f64[:, 0] - anatomy.eye_mid[0])
    dy_mouth = np.abs(pos_in_f64[:, 1] - y_stom_in)
    verm_ref = (
        (dx_mouth < 0.012)
        & (pos_in_f64[:, 1] < y_stom_in - 0.0015)
        & (pos_in_f64[:, 1] > y_stom_in - 0.0055)
        & (pos_in_f64[:, 2] > anatomy.nose_tip_z - 0.020)
        & (luma_in > 0.34)
    )
    peri_ref = (
        (dx_mouth >= 0.018)
        & (dx_mouth <= 0.027)
        & (dy_mouth < 0.008)
        & (pos_in_f64[:, 2] > anatomy.nose_tip_z - 0.026)
        & (luma_in > 0.42)
    )
    verm_rgb = (
        np.median(rgb_in[verm_ref], axis=0)
        if int(np.sum(verm_ref)) >= 12
        else np.array([0.62, 0.39, 0.36], dtype=np.float64)
    )
    peri_rgb = (
        np.median(rgb_in[peri_ref], axis=0)
        if int(np.sum(peri_ref)) >= 12
        else np.array([0.74, 0.59, 0.49], dtype=np.float64)
    )

    is_commissure_ao = (
        (dx_mouth >= 0.011)
        & (dx_mouth < 0.026)
        & (dy_mouth < 0.0045)
        & (pos_in_f64[:, 2] > anatomy.nose_tip_z - 0.027)
        & (luma_in < 0.34)
    )
    is_central_stomion_ao = (
        (dx_mouth < 0.011)
        & (dy_mouth < 0.0016)
        & (pos_in_f64[:, 2] > anatomy.nose_tip_z - 0.022)
        & (luma_in < 0.24)
    )
    ao_crevice = is_commissure_ao | is_central_stomion_ao
    if np.any(ao_crevice):
        scales_in_world[ao_crevice] = np.minimum(scales_in_world[ao_crevice], 0.00075)
        t_lat = smooth_step_cos((dx_mouth[ao_crevice] - 0.011) / 0.011)[:, None]
        target_tone = ((1.0 - t_lat) * verm_rgb[None, :] + t_lat * peri_rgb[None, :]) * 0.80
        lift_w = np.where(is_commissure_ao[ao_crevice], 0.82, 0.72)[:, None]
        lifted_rgb = (1.0 - lift_w) * rgb_in[ao_crevice] + lift_w * target_tone
        in_dc_p0[ao_crevice] = ((lifted_rgb - 0.5) / SH0_C0).astype(np.float32)
        in_sh_rest_p0[ao_crevice] *= 0.25

    # Trim micro-jagged contact crumbs along the +/-0.75mm central stomion parting plane
    central_seam_crumb = (
        (dx_mouth < 0.0125) & (dy_mouth < 0.00080) & (pos_in_f64[:, 2] > anatomy.nose_tip_z - 0.022)
    )
    if np.any(central_seam_crumb):
        scales_in_world[central_seam_crumb] = np.minimum(
            scales_in_world[central_seam_crumb], 0.00072
        )

    in_local_scale_p0 = (scales_in_world / sf_in[:, None]).astype(np.float32)
    in_opacity_p0 = eff_alpha_in[keep_in].astype(np.float32)

    seed_xyz_list: list[NDArray[np.float32]] = [in_local_xyz_p0]
    seed_rot_list: list[NDArray[np.float32]] = [in_local_rot_p0]
    seed_scale_list: list[NDArray[np.float32]] = [in_local_scale_p0]
    seed_op_list: list[NDArray[np.float32]] = [in_opacity_p0]
    seed_dc_list: list[NDArray[np.float32]] = [in_dc_p0]
    seed_rest_list: list[NDArray[np.float32]] = [in_sh_rest_p0]
    seed_bind_list: list[NDArray[np.int32]] = [in_bind_p0]

    # Select ONLY forward-facing labial enamel triangles (normal_z > 0.55), excluding edge-on
    # interdental side-wall triangles that would otherwise appear as thin vertical needles!
    front_teeth_fids = np.where(is_teeth_face & active_face_mask & (f_orients[:, 2, 1] > 0.55))[
        0
    ].astype(np.int32)
    if len(front_teeth_fids) > 0:
        n_t = len(front_teeth_fids)
        sf_t = np.maximum(f_scales[front_teeth_fids], 1e-5).astype(np.float32)
        tc = f_centers[front_teeth_fids]
        is_lower_tooth = jaw_face_w[front_teeth_fids] >= 0.5
        lat_shade = np.clip(1.0 - 0.44 * (np.abs(tc[:, 0] - anatomy.eye_mid[0]) / 0.019), 0.42, 1.0)
        z_max_t = float(np.max(tc[:, 2]))
        depth_shade = np.clip(1.0 - 0.40 * ((z_max_t - tc[:, 2]) / 0.013), 0.45, 1.0)
        jaw_shade = np.where(is_lower_tooth, 0.34, 1.0)
        ao = (lat_shade * depth_shade * jaw_shade).astype(np.float32)[:, None]
        base_enamel = np.array([[0.70, 0.63, 0.57]], dtype=np.float32) * ao
        teeth_dc = ((base_enamel - 0.5) / np.float32(SH0_C0)).astype(np.float32)
        # Shift upper teeth +3.2mm upward in world Y so incisal edge tucks anatomically behind
        # the upper lip at rest and reveals ~2mm warm enamel during speech
        up_lift_world = np.where(is_lower_tooth, 0.0010, 0.0032)
        lift_vec = np.column_stack([np.zeros(n_t), up_lift_world, np.zeros(n_t)])
        lift_local = (
            np.einsum("nji,nj->ni", f_orients[front_teeth_fids], lift_vec) / sf_t[:, None]
        ).astype(np.float32)
        thin_enamel_sc = np.column_stack(
            [
                TEETH_SEED_WORLD_SCALE_M / sf_t,
                0.00035 / sf_t,
                TEETH_SEED_WORLD_SCALE_M / sf_t,
            ]
        ).astype(np.float32)
        for ox, oz in TEETH_SEED_BARY_OFFSETS:
            base_bary = np.broadcast_to(np.array([ox, 0.0, oz], dtype=np.float32), (n_t, 3))
            t_xyz = (base_bary + lift_local).astype(np.float32)
            t_rot = np.broadcast_to(
                np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_t, 4)
            ).copy()
            t_sc = thin_enamel_sc.copy()
            t_op = np.full(n_t, TEETH_SEED_OPACITY, dtype=np.float32)
            t_rest = np.zeros((n_t, 45), dtype=np.float32)
            seed_xyz_list.append(t_xyz)
            seed_rot_list.append(t_rot)
            seed_scale_list.append(t_sc)
            seed_op_list.append(t_op)
            seed_dc_list.append(teeth_dc.copy())
            seed_rest_list.append(t_rest)
            seed_bind_list.append(front_teeth_fids.copy())

        # Rigid dark oral-cavity backing 4.2mm behind ONLY central anterior teeth (|x| < 13mm)
        ant_mask = np.abs(tc[:, 0] - anatomy.eye_mid[0]) < 0.013
        ant_teeth_fids = front_teeth_fids[ant_mask]
        if len(ant_teeth_fids) > 0:
            n_at = len(ant_teeth_fids)
            sf_at = np.maximum(f_scales[ant_teeth_fids], 1e-5).astype(np.float32)
            oral_back_dc = (
                (np.array([0.14, 0.065, 0.070], dtype=np.float32) - 0.5) / np.float32(SH0_C0)
            ).reshape(1, 3)
            back_n = (-0.0042 / sf_at).astype(np.float32)
            for ox, oz in TEETH_SEED_BARY_OFFSETS:
                ow_xyz = np.column_stack(
                    [
                        np.full(n_at, ox, dtype=np.float32),
                        back_n,
                        np.full(n_at, oz, dtype=np.float32),
                    ]
                ).astype(np.float32)
                ow_rot = np.broadcast_to(
                    np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_at, 4)
                ).copy()
                ow_sc = np.repeat(
                    (ORAL_WALL_SEED_WORLD_SCALE_M / sf_at)[:, None], 3, axis=1
                ).astype(np.float32)
                ow_op = np.full(n_at, ORAL_WALL_SEED_OPACITY, dtype=np.float32)
                ow_dc = np.broadcast_to(oral_back_dc, (n_at, 3)).copy()
                ow_rest = np.zeros((n_at, 45), dtype=np.float32)
                seed_xyz_list.append(ow_xyz)
                seed_rot_list.append(ow_rot)
                seed_scale_list.append(ow_sc)
                seed_op_list.append(ow_op)
                seed_dc_list.append(ow_dc)
                seed_rest_list.append(ow_rest)
                seed_bind_list.append(ant_teeth_fids.copy())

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
        seed_xyz_list.append(np.zeros((n_u, 3), dtype=np.float32))
        seed_rot_list.append(
            np.broadcast_to(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_u, 4)).copy()
        )
        seed_scale_list.append(
            np.repeat((FALLBACK_SEED_WORLD_SCALE_M / sf_u)[:, None], 3, axis=1).astype(np.float32)
        )
        seed_op_list.append(np.full(n_u, FALLBACK_SEED_OPACITY, dtype=np.float32))
        seed_dc_list.append(np.broadcast_to(oral_dc, (n_u, 3)).copy())
        seed_rest_list.append(np.zeros((n_u, 45), dtype=np.float32))
        seed_bind_list.append(uncovered_fids)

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
        )
