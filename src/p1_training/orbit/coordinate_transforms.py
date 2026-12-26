"""Right-handed coordinate transformations between ARKit, Portrait Pixel, COLMAP, and Viewer."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from p1_training.orbit.schemas import PinholeIntrinsics

# Landscape sensor -> Portrait COLMAP/OpenCV camera axis rotation:
# +X_colmap (right in portrait) = +Y_arkit_sensor
# +Y_colmap (down in portrait)  = +X_arkit_sensor
# +Z_colmap (forward)           = -Z_arkit_sensor
# det(R_COLMAP_TO_ARKIT_SENSOR) = 0 - 1*(0 - 1) + 0 = +1.0 (strictly proper right-handed rotation!)
R_COLMAP_TO_ARKIT_SENSOR: NDArray[np.float64] = np.array(
    [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)

# Landscape sensor -> Portrait ARKit camera (+X right, +Y up, -Z forward):
# +X_portrait_arkit = +Y_arkit_sensor
# +Y_portrait_arkit = -X_arkit_sensor
# +Z_portrait_arkit = +Z_arkit_sensor
# det(R_PORTRAIT_ARKIT_TO_SENSOR) = +1.0
R_PORTRAIT_ARKIT_TO_SENSOR: NDArray[np.float64] = np.array(
    [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Canonical 180-deg rotation around X-axis mapping ARKit World (+X right, +Y up, +Z out of face)
# to COLMAP World (+X right, +Y down, +Z from front camera toward subject):
# det(R_ARKIT_WORLD_TO_COLMAP_WORLD) = 1 * (-1) * (-1) = +1.0
R_ARKIT_WORLD_TO_COLMAP_WORLD: NDArray[np.float64] = np.diag([1.0, -1.0, -1.0]).astype(np.float64)


def parse_arkit_c2w_matrix(raw_values: Sequence[float]) -> NDArray[np.float64]:
    """Parse 16-float column-major ARKit camera_to_world array into a 4x4 matrix.

    Args:
        raw_values: Sequence of 16 floats from frames.jsonl camera_to_world.

    Returns:
        4x4 float64 homogeneous transformation matrix in ARKit world space.

    Raises:
        ValueError: If raw_values does not contain 16 finite numbers.
    """
    if len(raw_values) != 16:
        msg = f"Expected 16 floats for camera_to_world, got {len(raw_values)}"
        raise ValueError(msg)
    arr = np.asarray(raw_values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        msg = "Non-finite values in camera_to_world matrix"
        raise ValueError(msg)
    c2w = arr.reshape(4, 4, order="F")
    # Fallback if stored in row-major order in synthetic tests
    if np.linalg.norm(c2w[:3, 3]) < 1e-7 and np.linalg.norm(c2w[3, :3]) > 1e-5:
        c2w = c2w.T.copy()
    c2w[3, :] = [0.0, 0.0, 0.0, 1.0]
    return c2w


def convert_sensor_intrinsics_to_portrait(
    raw_intrinsics: Sequence[float],
    sensor_width_px: int = 1920,
    sensor_height_px: int = 1080,
) -> PinholeIntrinsics:
    """Convert landscape sensor intrinsics to 90-deg CW rotated portrait pinhole intrinsics.

    Under 90-degree clockwise rotation (u_p = (H_s - 1) - v_s, v_p = u_s):
        fx_p = fy_s, fy_p = fx_s, cx_p = (H_s - 1) - cy_s, cy_p = cx_s.

    Args:
        raw_intrinsics: 9-float row-major 3x3 intrinsic matrix from frames.jsonl.
        sensor_width_px: Unrotated landscape sensor width (default 1920).
        sensor_height_px: Unrotated landscape sensor height (default 1080).

    Returns:
        PinholeIntrinsics for the upright portrait (1080x1920) image.
    """
    if len(raw_intrinsics) != 9:
        msg = f"Expected 9 floats for intrinsics, got {len(raw_intrinsics)}"
        raise ValueError(msg)
    k_s = np.asarray(raw_intrinsics, dtype=np.float64).reshape(3, 3)
    # Handle column-major intrinsics if encountered
    if abs(k_s[0, 2]) < 1e-3 and abs(k_s[2, 0]) > 10.0:
        k_s = k_s.T
    fx_s = float(k_s[0, 0])
    fy_s = float(k_s[1, 1])
    cx_s = float(k_s[0, 2])
    cy_s = float(k_s[1, 2])
    return PinholeIntrinsics(
        width_px=sensor_height_px,
        height_px=sensor_width_px,
        fx=fy_s,
        fy=fx_s,
        cx=float(sensor_height_px - 1) - cy_s,
        cy=cx_s,
    )


def intrinsics_to_matrix(intrinsics: PinholeIntrinsics) -> NDArray[np.float64]:
    """Convert PinholeIntrinsics to a 3x3 float64 camera matrix K."""
    return np.array(
        [
            [intrinsics.fx, 0.0, intrinsics.cx],
            [0.0, intrinsics.fy, intrinsics.cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def arkit_sensor_c2w_to_portrait_arkit_c2w(
    c2w_sensor: NDArray[np.float64],
    subject_center_arkit: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Convert raw landscape sensor ARKit c2w to upright portrait ARKit c2w (+X right, +Y up).

    Args:
        c2w_sensor: 4x4 sensor-to-world matrix in ARKit world coordinates.
        subject_center_arkit: Optional 3D gaze center to subtract so subject sits at origin (0,0,0).

    Returns:
        4x4 portrait ARKit camera-to-world matrix.
    """
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = c2w_sensor[:3, :3] @ R_PORTRAIT_ARKIT_TO_SENSOR
    out[:3, 3] = c2w_sensor[:3, 3].copy()
    if subject_center_arkit is not None:
        out[:3, 3] -= subject_center_arkit
    return out


def portrait_arkit_c2w_to_colmap_w2c(
    c2w_portrait_arkit: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convert centered portrait ARKit c2w to COLMAP world-to-camera (R_w2c, t_w2c).

    In COLMAP world: X_colmap = diag(1, -1, -1) @ X_arkit_centered.
    In COLMAP camera: +X right, +Y down, +Z forward = Portrait ARKit @ diag(1, -1, -1).

    Args:
        c2w_portrait_arkit: 4x4 portrait ARKit camera-to-world matrix.

    Returns:
        Tuple of (R_w2c [3x3], t_w2c [3]) in COLMAP world-to-camera coordinates.
    """
    d_flip = R_ARKIT_WORLD_TO_COLMAP_WORLD
    r_c2w_colmap = d_flip @ c2w_portrait_arkit[:3, :3] @ d_flip
    c_colmap = d_flip @ c2w_portrait_arkit[:3, 3]
    r_w2c = r_c2w_colmap.T
    t_w2c = -r_w2c @ c_colmap
    return r_w2c, t_w2c


def arkit_sensor_c2w_to_colmap_w2c(
    c2w_sensor: NDArray[np.float64],
    subject_center_arkit: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Direct conversion from raw landscape ARKit c2w to COLMAP world-to-camera (R_w2c, t_w2c)."""
    c2w_portrait = arkit_sensor_c2w_to_portrait_arkit_c2w(c2w_sensor, subject_center_arkit)
    return portrait_arkit_c2w_to_colmap_w2c(c2w_portrait)


def rotmat_to_colmap_qvec(rot: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert a 3x3 orthogonal rotation matrix to a unit COLMAP quaternion (qw, qx, qy, qz)."""
    trace = float(rot[0, 0] + rot[1, 1] + rot[2, 2])
    idx = int(np.argmax([trace, rot[0, 0], rot[1, 1], rot[2, 2]]))
    if idx == 0:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + trace))
        q = [
            0.25 * s,
            (rot[2, 1] - rot[1, 2]) / s,
            (rot[0, 2] - rot[2, 0]) / s,
            (rot[1, 0] - rot[0, 1]) / s,
        ]
    elif idx == 1:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]))
        q = [
            (rot[2, 1] - rot[1, 2]) / s,
            0.25 * s,
            (rot[0, 1] + rot[1, 0]) / s,
            (rot[0, 2] + rot[2, 0]) / s,
        ]
    elif idx == 2:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]))
        q = [
            (rot[0, 2] - rot[2, 0]) / s,
            (rot[0, 1] + rot[1, 0]) / s,
            0.25 * s,
            (rot[1, 2] + rot[2, 1]) / s,
        ]
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]))
        q = [
            (rot[1, 0] - rot[0, 1]) / s,
            (rot[0, 2] + rot[2, 0]) / s,
            (rot[1, 2] + rot[2, 1]) / s,
            0.25 * s,
        ]
    qvec = np.asarray(q, dtype=np.float64)
    qvec /= max(float(np.linalg.norm(qvec)), 1e-12)
    return -qvec if qvec[0] < 0.0 else qvec


def colmap_qvec_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> NDArray[np.float64]:
    """Convert unit COLMAP quaternion (qw, qx, qy, qz) to a 3x3 rotation matrix."""
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n > 1e-12:
        qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz), 2.0 * (qx * qz + qw * qy)],
            [2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)],
            [2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def triangulate_gaze_center(c2w_matrices: Sequence[NDArray[np.float64]]) -> NDArray[np.float64]:
    """Solve the least-squares 3D intersection point of all camera forward optical rays.

    Args:
        c2w_matrices: Sequence of 4x4 ARKit camera-to-world matrices (where -Z is optical forward).

    Returns:
        3D gaze center coordinate (x, y, z) in ARKit world space.
    """
    if len(c2w_matrices) < 2:
        msg = "At least 2 camera poses are required to triangulate gaze center"
        raise ValueError(msg)
    a_mat = np.zeros((3, 3), dtype=np.float64)
    b_vec = np.zeros(3, dtype=np.float64)
    for c2w in c2w_matrices:
        origin = c2w[:3, 3]
        forward = -c2w[:3, 2]
        norm = float(np.linalg.norm(forward))
        if norm < 1e-8:
            continue
        d_unit = forward / norm
        proj = np.eye(3, dtype=np.float64) - np.outer(d_unit, d_unit)
        a_mat += proj
        b_vec += proj @ origin
    solved: NDArray[np.float64] = np.asarray(np.linalg.solve(a_mat, b_vec), dtype=np.float64)
    return solved


def compute_orbit_yaw_pitch_deg(
    camera_position_centered: NDArray[np.float64],
) -> tuple[float, float]:
    """Compute spherical orbit yaw [0, 360) and elevation pitch [-90, 90] in degrees.

    In centered ARKit coordinates (+X right, +Y up, +Z front):
        yaw = 0 deg is directly in front (+Z), 90 deg is +X (viewer's right / subject's left).
        pitch < 0 when looking from above or below depending on convention; here we define
        camera elevation pitch = atan2(y, sqrt(x^2 + z^2)) in degrees, or optical pitch.

    Args:
        camera_position_centered: Camera position relative to subject gaze center in ARKit world.

    Returns:
        Tuple of (yaw_deg in [0, 360), elevation_deg in [-90, 90]).
    """
    x, y, z = (
        float(camera_position_centered[0]),
        float(camera_position_centered[1]),
        float(camera_position_centered[2]),
    )
    yaw_deg = math.degrees(math.atan2(x, z)) % 360.0
    horiz_dist = math.hypot(x, z)
    elevation_deg = math.degrees(math.atan2(y, max(horiz_dist, 1e-6)))
    return yaw_deg, elevation_deg


def compute_angular_speed_rad_s(
    prev_c2w: NDArray[np.float64] | None,
    curr_c2w: NDArray[np.float64],
    dt_seconds: float,
) -> float:
    """Compute instantaneous rotational angular speed between consecutive frames in rad/s."""
    if prev_c2w is None or dt_seconds <= 1e-6:
        return 0.0
    r_rel = prev_c2w[:3, :3].T @ curr_c2w[:3, :3]
    cos_theta = max(-1.0, min(1.0, float((np.trace(r_rel) - 1.0) * 0.5)))
    return float(math.acos(cos_theta) / dt_seconds)


def umeyama_similarity_alignment(
    src_points: NDArray[np.float64],
    dst_points: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """Compute 7-DoF Umeyama similarity transform (scale, R, t) mapping src_points -> dst_points.

    Satisfies: dst_i approx scale * (R @ src_i) + t.

    Args:
        src_points: Source 3D points of shape (N, 3).
        dst_points: Target 3D points of shape (N, 3).

    Returns:
        Tuple of (scale, R [3x3], t [3]).
    """
    if src_points.shape != dst_points.shape or src_points.ndim != 2 or src_points.shape[1] != 3:
        msg = (
            f"Invalid point shapes for Umeyama alignment: {src_points.shape} vs {dst_points.shape}"
        )
        raise ValueError(msg)
    n_pts = src_points.shape[0]
    mu_s = src_points.mean(axis=0)
    mu_d = dst_points.mean(axis=0)
    s_centered = src_points - mu_s
    d_centered = dst_points - mu_d
    cov = (d_centered.T @ s_centered) / float(n_pts)
    u_mat, d_vals, vt_mat = np.linalg.svd(cov)
    s_mat = np.eye(3, dtype=np.float64)
    if np.linalg.det(u_mat @ vt_mat) < 0.0:
        s_mat[2, 2] = -1.0
    rot = u_mat @ s_mat @ vt_mat
    var_s = float(np.mean(np.sum(s_centered * s_centered, axis=1)))
    scale = float(np.sum(d_vals * np.diag(s_mat)) / max(var_s, 1e-12))
    trans: NDArray[np.float64] = mu_d - scale * (rot @ mu_s)
    return scale, rot, trans
