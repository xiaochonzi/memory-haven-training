"""Unit tests for P0 360-degree outer shell bijection, SH1..SH3 parity, and FLM1 extension."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from p1_training.enums import FlameTopologyConst, OuterShellConst
from p1_training.export_web import extend_flame_tensors_with_outer_anchors
from p1_training.outer_shell import (
    COLMAP_TO_UPRIGHT_SH_PARITY,
    build_outer_shell_bundle,
    compute_triangle_frames,
    load_outer_shell_npz,
    rotmats_from_quats_wxyz,
    save_outer_shell_npz,
)


def _write_synthetic_p0_ply(path: Path, count: int = 32) -> None:
    """Write a minimal valid binary_little_endian 3DGS PLY with SH1 f_rest_0..8."""
    rng = np.random.default_rng(77)
    props = [
        "x",
        "y",
        "z",
        "nx",
        "ny",
        "nz",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
        *(f"f_rest_{k}" for k in range(9)),
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    ]
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {count}\n"
        + "\n".join(f"property float {p}" for p in props)
        + "\nend_header\n"
    )
    arr = np.zeros((count, len(props)), dtype=np.float32)
    # Place half splats on outer hair/sweater (z = -0.12, y = 0.15) so w_in == 0 -> w_out == 1
    arr[:, 0] = rng.uniform(-0.12, 0.12, size=count).astype(np.float32)
    arr[:, 1] = np.linspace(-0.20, 0.25, count, dtype=np.float32)
    arr[:, 2] = np.linspace(0.08, 0.16, count, dtype=np.float32)  # COLMAP +Z -> Upright -Z (back)
    arr[:, 6:9] = rng.normal(scale=0.3, size=(count, 3)).astype(np.float32)
    arr[:, 9:18] = rng.normal(scale=0.1, size=(count, 9)).astype(np.float32)
    arr[:, 18] = 3.0  # high opacity
    arr[:, 19:22] = np.log(np.full((count, 3), 0.0025, dtype=np.float32))
    q = rng.normal(size=(count, 4)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    arr[:, 22:26] = q
    path.write_bytes(header.encode("utf-8") + arr.tobytes())


def test_outer_shell_triangle_bijection_recovers_exact_world_splats(tmp_path: Path) -> None:
    """Forward triangle reconstruction on extended FLAME mesh must match upright P0 splats 1:1."""
    ply_path = tmp_path / "synthetic_p0.ply"
    _write_synthetic_p0_ply(ply_path, count=40)

    nv = int(FlameTopologyConst.NUM_VERTS)
    nf = int(FlameTopologyConst.NUM_FACES)
    nj = int(FlameTopologyConst.NUM_JOINTS)
    nexpr = int(FlameTopologyConst.NUM_EXPR_PARAMS)
    npose = int(FlameTopologyConst.NUM_POSE_BASIS)

    rng = np.random.default_rng(11)
    v_shaped = rng.uniform(-0.06, 0.06, size=(nv, 3)).astype(np.float32)
    faces = np.column_stack(
        [
            np.arange(nf) % nv,
            (np.arange(nf) + 1) % nv,
            (np.arange(nf) + 2) % nv,
        ]
    ).astype(np.int32)
    j_reg = np.zeros((nj, nv), dtype=np.float32)
    j_reg[:, :10] = 0.1
    lbs = np.zeros((nv, nj), dtype=np.float32)
    lbs[:, 1] = 1.0
    lbs[100:120, 1] = 0.0
    lbs[100:120, 3] = 1.0  # left eye
    lbs[120:140, 1] = 0.0
    lbs[120:140, 4] = 1.0  # right eye
    lbs[200:300, 1] = 0.2
    lbs[200:300, 2] = 0.8  # jaw
    t0 = np.array([0.001, 0.015, 0.038], dtype=np.float32)

    bundle = build_outer_shell_bundle(
        p0_ply_path=ply_path,
        v_shaped=v_shaped,
        faces=faces,
        j_regressor=j_reg,
        lbs_weights=lbs,
        neutral_translation=t0,
    )
    npz_path = tmp_path / "outer_shell.npz"
    save_outer_shell_npz(bundle, npz_path)
    reloaded = load_outer_shell_npz(npz_path)

    v_ext, expr_ext, pose_ext, jreg_ext, lbs_ext, faces_ext = (
        extend_flame_tensors_with_outer_anchors(
            v_shaped_fixed=v_shaped,
            expr_dirs=np.zeros((nexpr, nv * 3), dtype=np.float32),
            posedirs=np.zeros((npose, nv * 3), dtype=np.float32),
            j_regressor=j_reg,
            lbs_weights=lbs,
            faces=faces,
            outer_bundle=reloaded,
        )
    )
    assert v_ext.shape == (int(OuterShellConst.EXTENDED_NUM_VERTS), 3)
    assert faces_ext.shape == (int(OuterShellConst.EXTENDED_NUM_FACES), 3)
    assert expr_ext.shape == (nexpr, int(OuterShellConst.EXTENDED_NUM_VERTS) * 3)
    assert pose_ext.shape == (npose, int(OuterShellConst.EXTENDED_NUM_VERTS) * 3)
    assert jreg_ext.shape == (nj, int(OuterShellConst.EXTENDED_NUM_VERTS))
    assert lbs_ext.shape == (int(OuterShellConst.EXTENDED_NUM_VERTS), nj)

    # Reconstruct world coordinates using exact Web applyFlameFrame formula at neutral pose
    verts_world = v_ext.astype(np.float64) + t0.astype(np.float64)[None, :]
    centers, orients, scales = compute_triangle_frames(verts_world, faces_ext)

    f_idx = reloaded.outer_binding
    recon_pos = (
        np.einsum("nij,nj->ni", orients[f_idx], reloaded.outer_local_xyz.astype(np.float64))
        * scales[f_idx, None]
        + centers[f_idx]
    )
    recon_scale = reloaded.outer_local_scale.astype(np.float64) * scales[f_idx, None]
    r_local = rotmats_from_quats_wxyz(reloaded.outer_local_rot_wxyz.astype(np.float64))
    r_world_recon = np.einsum("nij,njk->nik", orients[f_idx], r_local)
    r_world_orig = rotmats_from_quats_wxyz(reloaded.outer_quat_up_wxyz.astype(np.float64))

    np.testing.assert_allclose(recon_pos, reloaded.outer_pos_up, atol=1e-6)
    np.testing.assert_allclose(recon_scale, reloaded.outer_scale_up, atol=1e-6)
    np.testing.assert_allclose(r_world_recon, r_world_orig, atol=1e-5)

    # Every active inner FLAME triangle must be covered by >= 1 warm-start / seed Gaussian
    covered = np.unique(reloaded.inner_binding)
    assert np.all(np.isin(reloaded.active_face_indices, covered))
    assert reloaded.eye_region_face_mask.shape == (nf,)


def test_colmap_to_upright_sh_parity_matches_shader_polynomials() -> None:
    """Verify all 15 SH1..SH3 basis polynomials match under (x_c, y_c, z_c) = (x, -y, -z)."""

    def eval_sh15(x: float, y: float, z: float) -> NDArray[np.float64]:
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        return np.array(
            [
                -0.4886025119029199 * y,
                0.4886025119029199 * z,
                -0.4886025119029199 * x,
                1.0925484305920792 * xy,
                -1.0925484305920792 * yz,
                0.31539156525252005 * (2.0 * zz - xx - yy),
                -1.0925484305920792 * xz,
                0.5462742152960396 * (xx - yy),
                -0.5900435899266435 * y * (3.0 * xx - yy),
                2.890611442640554 * xy * z,
                -0.4570457994644658 * y * (4.0 * zz - xx - yy),
                0.3731763325901154 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
                -0.4570457994644658 * x * (4.0 * zz - xx - yy),
                1.445305721320277 * z * (xx - yy),
                -0.5900435899266435 * x * (xx - 3.0 * yy),
            ],
            dtype=np.float64,
        )

    vec = np.array([0.37, -0.61, 0.70], dtype=np.float64)
    vec /= np.linalg.norm(vec)
    k_colmap = eval_sh15(float(vec[0]), float(-vec[1]), float(-vec[2]))
    k_upright = eval_sh15(float(vec[0]), float(vec[1]), float(vec[2]))
    np.testing.assert_allclose(
        k_colmap, k_upright * COLMAP_TO_UPRIGHT_SH_PARITY.astype(np.float64), atol=1e-12
    )
