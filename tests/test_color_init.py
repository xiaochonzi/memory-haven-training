"""Unit tests for multi-frame dynamic observation back-projection starter color init."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from p1_training.color_init import (
    DynamicColorInitFrame,
    backproject_dynamic_starter_colors,
)
from p1_training.outer_shell import SH0_C0, OuterShellBundle


def _make_synthetic_bundle() -> tuple[OuterShellBundle, NDArray[np.int32], NDArray[np.float64]]:
    """Create a tiny 4-triangle mesh + OuterShellBundle covering teeth, oral, sclera, and skin."""
    # Vertices oriented so face normals (e1 x e2) point along +Z toward camera at (0, 0, +0.5)
    verts = np.array(
        [
            # Face 0: teeth triangle at (-0.02, -0.02, 0.0)
            [-0.03, -0.03, 0.0],
            [-0.01, -0.03, 0.0],
            [-0.02, -0.01, 0.0],
            # Face 1: oral cavity triangle at (0.02, -0.02, 0.0)
            [0.01, -0.03, 0.0],
            [0.03, -0.03, 0.0],
            [0.02, -0.01, 0.0],
            # Face 2: sclera triangle at (0.0, 0.03, 0.0)
            [-0.01, 0.02, 0.0],
            [0.01, 0.02, 0.0],
            [0.00, 0.04, 0.0],
            # Face 3: anchored skin triangle at (0.0, 0.0, 0.0)
            [-0.01, -0.005, 0.0],
            [0.01, -0.005, 0.0],
            [0.00, 0.01, 0.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [3, 4, 5],
            [6, 7, 8],
            [9, 10, 11],
        ],
        dtype=np.int32,
    )
    n_inner = 4
    init_rgb = np.array(
        [
            [0.50, 0.50, 0.50],  # teeth prior
            [0.50, 0.50, 0.50],  # oral prior
            [0.50, 0.50, 0.50],  # sclera prior
            [0.65, 0.50, 0.42],  # anchored skin
        ],
        dtype=np.float32,
    )
    init_dc = ((init_rgb - 0.5) / np.float32(SH0_C0)).astype(np.float32)

    bundle = OuterShellBundle(
        outer_pos_up=np.zeros((0, 3), dtype=np.float32),
        outer_quat_up_wxyz=np.zeros((0, 4), dtype=np.float32),
        outer_scale_up=np.zeros((0, 3), dtype=np.float32),
        outer_opacity=np.zeros((0,), dtype=np.float32),
        outer_dc=np.zeros((0, 3), dtype=np.float32),
        outer_sh_rest_cm=np.zeros((0, 45), dtype=np.float32),
        outer_head_weight=np.zeros((0,), dtype=np.float32),
        outer_local_xyz=np.zeros((0, 3), dtype=np.float32),
        outer_local_rot_wxyz=np.zeros((0, 4), dtype=np.float32),
        outer_local_scale=np.zeros((0, 3), dtype=np.float32),
        outer_binding=np.zeros((0,), dtype=np.int32),
        anchor_v_shaped=np.zeros((15, 3), dtype=np.float32),
        anchor_lbs_weights=np.zeros((15, 5), dtype=np.float32),
        anchor_faces=np.zeros((5, 3), dtype=np.int32),
        active_face_indices=np.array([0, 1, 2, 3], dtype=np.int32),
        vertex_inner_weights=np.ones((len(verts),), dtype=np.float32),
        neck_pivot_world=np.zeros((3,), dtype=np.float32),
        left_eye_world=np.array([-0.03, 0.03, 0.0], dtype=np.float32),
        right_eye_world=np.array([0.03, 0.03, 0.0], dtype=np.float32),
        inner_local_xyz=np.zeros((n_inner, 3), dtype=np.float32),
        inner_local_rot_wxyz=np.tile(
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_inner, 1)
        ),
        inner_local_scale=np.full((n_inner, 3), 0.1, dtype=np.float32),
        inner_opacity=np.full((n_inner,), 0.3, dtype=np.float32),
        inner_dc=init_dc,
        inner_sh_rest_cm=np.zeros((n_inner, 45), dtype=np.float32),
        inner_binding=np.array([0, 1, 2, 3], dtype=np.int32),
        eye_region_face_mask=np.array([False, False, True, False], dtype=np.bool_),
        inner_anchor_weight=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        teeth_face_mask=np.array([True, False, False, False], dtype=np.bool_),
        oral_cavity_face_mask=np.array([False, True, False, False], dtype=np.bool_),
        eyeball_face_mask=np.array([False, False, True, False], dtype=np.bool_),
    )
    return bundle, faces, verts


def _frontal_c2w_gl(z_cam: float = 0.50) -> NDArray[np.float64]:
    """Return an OpenGL c2w looking along -Z from ``(0, 0, z_cam)`` toward the origin."""
    c2w = np.eye(4, dtype=np.float64)
    c2w[2, 3] = z_cam
    return c2w


def _make_colored_image(
    teeth_rgb: tuple[int, int, int],
    oral_rgb: tuple[int, int, int],
    sclera_rgb: tuple[int, int, int],
    size: int = 128,
) -> NDArray[np.uint8]:
    """Paint distinct quadrants matching projected face centers (OpenCV: +x right, +y down)."""
    img = np.full((size, size, 3), 255, dtype=np.uint8)
    half = size // 2
    # Teeth at (-x, -y) -> u < half, v > half
    img[half:, :half] = teeth_rgb
    # Oral at (+x, -y) -> u > half, v > half
    img[half:, half:] = oral_rgb
    # Sclera at (0, +y) -> v < half
    img[:half, :] = sclera_rgb
    return img


def test_backproject_teeth_oral_and_sclera_trimmed_median() -> None:
    """Valid multi-frame samples recover real RGB while rejecting outliers and white matte."""
    bundle, faces, verts = _make_synthetic_bundle()
    c2w = _frontal_c2w_gl()

    frames: list[DynamicColorInitFrame] = []
    # 5 clean frames with consistent teeth, oral, and sclera colors
    for i in range(5):
        frames.append(
            DynamicColorInitFrame(
                verts_world=verts,
                c2w_orbit_gl=c2w,
                fovx_rad=0.60,
                rgb_u8=_make_colored_image((200, 190, 170), (90, 40, 40), (195, 190, 185)),
                lip_open_mm=8.0 + float(i),
                head_yaw_rad=0.02,
                is_off_gaze=False,
                scale_ok=True,
            )
        )
    # 1 bright outlier frame (pure white matte for teeth/oral, super-saturated for sclera)
    frames.append(
        DynamicColorInitFrame(
            verts_world=verts,
            c2w_orbit_gl=c2w,
            fovx_rad=0.60,
            rgb_u8=_make_colored_image((254, 254, 254), (255, 255, 255), (255, 20, 20)),
            lip_open_mm=15.0,
            head_yaw_rad=0.01,
            is_off_gaze=False,
            scale_ok=True,
        )
    )

    updated, summary = backproject_dynamic_starter_colors(
        outer_bundle=bundle,
        faces=faces,
        frames=frames,
    )
    assert summary.teeth_oral_total == 2
    assert summary.teeth_oral_colored == 2
    assert summary.sclera_total == 1
    assert summary.sclera_colored == 1
    assert summary.teeth_frames_used == 6
    assert summary.sclera_frames_used == 6

    rgb_out = 0.5 + SH0_C0 * updated.inner_dc
    np.testing.assert_allclose(rgb_out[0], np.array([200, 190, 170]) / 255.0, atol=0.02)
    np.testing.assert_allclose(rgb_out[1], np.array([90, 40, 40]) / 255.0, atol=0.02)
    np.testing.assert_allclose(rgb_out[2], np.array([195, 190, 185]) / 255.0, atol=0.02)
    # Anchored skin seed (index 3) must remain untouched
    np.testing.assert_array_equal(updated.inner_dc[3], bundle.inner_dc[3])


def test_backproject_falls_back_when_insufficient_samples() -> None:
    """Seeds with fewer than min_valid_samples keep their original anatomical prior DC."""
    bundle, faces, verts = _make_synthetic_bundle()
    c2w = _frontal_c2w_gl()
    # Only 2 valid frames (< default 3) plus 1 off-gaze / high-yaw frame that should be ignored
    frames = [
        DynamicColorInitFrame(
            verts_world=verts,
            c2w_orbit_gl=c2w,
            fovx_rad=0.60,
            rgb_u8=_make_colored_image((200, 190, 170), (90, 40, 40), (195, 190, 185)),
            lip_open_mm=9.0,
            head_yaw_rad=0.01,
            is_off_gaze=False,
            scale_ok=True,
        ),
        DynamicColorInitFrame(
            verts_world=verts,
            c2w_orbit_gl=c2w,
            fovx_rad=0.60,
            rgb_u8=_make_colored_image((200, 190, 170), (90, 40, 40), (195, 190, 185)),
            lip_open_mm=9.5,
            head_yaw_rad=0.02,
            is_off_gaze=False,
            scale_ok=True,
        ),
        DynamicColorInitFrame(
            verts_world=verts,
            c2w_orbit_gl=c2w,
            fovx_rad=0.60,
            rgb_u8=_make_colored_image((200, 190, 170), (90, 40, 40), (195, 190, 185)),
            lip_open_mm=10.0,
            head_yaw_rad=0.45,  # exceeds yaw threshold
            is_off_gaze=True,
            scale_ok=True,
        ),
    ]
    updated, summary = backproject_dynamic_starter_colors(
        outer_bundle=bundle,
        faces=faces,
        frames=frames,
        min_valid_samples=3,
    )
    assert summary.teeth_oral_colored == 0
    assert summary.sclera_colored == 0
    np.testing.assert_array_equal(updated.inner_dc, bundle.inner_dc)
