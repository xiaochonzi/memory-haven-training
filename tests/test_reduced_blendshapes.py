"""Pure-NumPy unit tests for Reduced Gaussian Blendshapes masks, codec, and neutral invariant."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from p1_training.enums import FlameTopologyConst, Gvb1Const
from p1_training.outer_shell import (
    OuterShellBundle,
    load_outer_shell_npz,
    save_outer_shell_npz,
)
from p1_training.train_gv import (
    MAX_EFFECTIVE_BATCH_LR_SCALE,
    compute_effective_batch_lr_scale,
)
from p1_training.web_codec import (
    ReducedBlendshapesData,
    decode_gvb1_bytes,
    encode_gvb1_bytes,
    expected_gvb1_size,
)


def _eval_mlp_numpy(data: ReducedBlendshapesData, cond: NDArray[np.float32]) -> NDArray[np.float32]:
    """Evaluate ``tanh(net(cond) - net(0))`` in NumPy, matching ReducedBlendshapeMLP & WebGL2."""

    def _raw(x: NDArray[np.float32]) -> NDArray[np.float32]:
        h_pre = np.asarray(data.mlp_w1 @ x + data.mlp_b1, dtype=np.float32)
        h = np.asarray(h_pre / (1.0 + np.exp(-h_pre)), dtype=np.float32)
        return np.asarray(data.mlp_w2 @ h + data.mlp_b2, dtype=np.float32)

    zeros = np.zeros_like(cond, dtype=np.float32)
    return np.asarray(np.tanh(_raw(cond) - _raw(zeros)), dtype=np.float32)


def test_reduced_blendshape_mlp_neutral_zero_invariant() -> None:
    """Zero expression + zero jaw must yield exact zero weights even with nonzero biases."""
    rng = np.random.default_rng(7)
    k = int(Gvb1Const.DEFAULT_NUM_BASES)
    c = int(Gvb1Const.COND_DIM)
    h = int(Gvb1Const.HIDDEN_DIM)
    bs = ReducedBlendshapesData(
        total_splats=100,
        active_indices=np.array([2, 5, 9], dtype=np.uint32),
        dxyz=rng.normal(scale=0.02, size=(3, k, 3)).astype(np.float32),
        ddc=rng.normal(scale=0.1, size=(3, k, 3)).astype(np.float32),
        mlp_w1=rng.normal(scale=0.2, size=(h, c)).astype(np.float32),
        mlp_b1=rng.normal(scale=0.5, size=(h,)).astype(np.float32),
        mlp_w2=rng.normal(scale=0.2, size=(k, h)).astype(np.float32),
        mlp_b2=rng.normal(scale=0.5, size=(k,)).astype(np.float32),
    )
    w_neutral = _eval_mlp_numpy(bs, np.zeros((c,), dtype=np.float32))
    np.testing.assert_allclose(w_neutral, np.zeros((k,), dtype=np.float32), atol=1e-7)

    cond_active = rng.normal(scale=1.0, size=(c,)).astype(np.float32)
    w_active = _eval_mlp_numpy(bs, cond_active)
    assert np.all(np.abs(w_active) <= 1.0)
    assert float(np.linalg.norm(w_active)) > 1e-4


def test_gvb1_empty_active_splats_round_trip() -> None:
    """Encoding zero active blendshape splats must still produce valid 4-byte-aligned GVB1."""
    k = int(Gvb1Const.DEFAULT_NUM_BASES)
    c = int(Gvb1Const.COND_DIM)
    h = int(Gvb1Const.HIDDEN_DIM)
    bs = ReducedBlendshapesData(
        total_splats=500,
        active_indices=np.zeros((0,), dtype=np.uint32),
        dxyz=np.zeros((0, k, 3), dtype=np.float32),
        ddc=np.zeros((0, k, 3), dtype=np.float32),
        mlp_w1=np.zeros((h, c), dtype=np.float32),
        mlp_b1=np.zeros((h,), dtype=np.float32),
        mlp_w2=np.zeros((k, h), dtype=np.float32),
        mlp_b2=np.zeros((k,), dtype=np.float32),
    )
    raw = encode_gvb1_bytes(bs)
    assert len(raw) == expected_gvb1_size(0, k, c, h)
    assert len(raw) % 4 == 0
    decoded = decode_gvb1_bytes(raw)
    assert decoded.total_splats == 500
    assert decoded.n_active == 0
    assert decoded.num_bases == k


def test_outer_shell_dynamic_blend_face_mask_persistence_and_compat(tmp_path: Path) -> None:
    """Verify dynamic_blend_face_mask persists in outer_shell.npz and defaults on legacy files."""
    nf = int(FlameTopologyConst.NUM_FACES)
    dyn_mask = np.zeros((nf,), dtype=np.bool_)
    dyn_mask[:256] = True

    bundle = OuterShellBundle(
        outer_pos_up=np.zeros((1, 3), dtype=np.float32),
        outer_quat_up_wxyz=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        outer_scale_up=np.full((1, 3), 0.01, dtype=np.float32),
        outer_opacity=np.array([0.8], dtype=np.float32),
        outer_dc=np.zeros((1, 3), dtype=np.float32),
        outer_sh_rest_cm=np.zeros((1, 45), dtype=np.float32),
        outer_head_weight=np.array([1.0], dtype=np.float32),
        outer_local_xyz=np.zeros((1, 3), dtype=np.float32),
        outer_local_rot_wxyz=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        outer_local_scale=np.full((1, 3), 0.1, dtype=np.float32),
        outer_binding=np.array([nf], dtype=np.int32),
        anchor_v_shaped=np.zeros((15, 3), dtype=np.float32),
        anchor_lbs_weights=np.zeros((15, 5), dtype=np.float32),
        anchor_faces=np.zeros((5, 3), dtype=np.int32),
        active_face_indices=np.arange(10, dtype=np.int32),
        vertex_inner_weights=np.zeros((int(FlameTopologyConst.NUM_VERTS),), dtype=np.float32),
        neck_pivot_world=np.zeros((3,), dtype=np.float32),
        left_eye_world=np.zeros((3,), dtype=np.float32),
        right_eye_world=np.zeros((3,), dtype=np.float32),
        inner_local_xyz=np.zeros((2, 3), dtype=np.float32),
        inner_local_rot_wxyz=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (2, 1)),
        inner_local_scale=np.full((2, 3), 0.1, dtype=np.float32),
        inner_opacity=np.full((2,), 0.5, dtype=np.float32),
        inner_dc=np.zeros((2, 3), dtype=np.float32),
        inner_sh_rest_cm=np.zeros((2, 45), dtype=np.float32),
        inner_binding=np.array([0, 1], dtype=np.int32),
        eye_region_face_mask=np.zeros((nf,), dtype=np.bool_),
        dynamic_blend_face_mask=dyn_mask,
    )
    npz_path = tmp_path / "outer_shell.npz"
    save_outer_shell_npz(bundle, npz_path)
    loaded = load_outer_shell_npz(npz_path)
    np.testing.assert_array_equal(loaded.dynamic_blend_face_mask, dyn_mask)

    # Simulate a legacy outer_shell.npz without dynamic_blend_face_mask
    legacy_path = tmp_path / "outer_shell_legacy.npz"
    with np.load(npz_path) as data:
        kept_arrays = {key: data[key] for key in data.files if key != "dynamic_blend_face_mask"}
    np.savez(legacy_path, **kept_arrays)
    legacy_loaded = load_outer_shell_npz(legacy_path)
    assert legacy_loaded.dynamic_blend_face_mask.shape == (nf,)
    assert not np.any(legacy_loaded.dynamic_blend_face_mask)


def test_effective_batch_lr_scale_monotonic_and_bounded() -> None:
    """Verify batched orbit LR multiplier scales gently with sqrt(B_eff) and respects cap."""
    s1 = compute_effective_batch_lr_scale(1)
    s2 = compute_effective_batch_lr_scale(2)
    s4 = compute_effective_batch_lr_scale(4)
    s8 = compute_effective_batch_lr_scale(8)
    assert s1 == 1.0
    assert 1.20 < s2 < 1.28
    assert s2 < s4 <= MAX_EFFECTIVE_BATCH_LR_SCALE
    assert s8 == MAX_EFFECTIVE_BATCH_LR_SCALE


def test_outer_shell_source_locks_dynamic_blend_mask_to_mouth_only() -> None:
    """Guard against re-introducing static exterior_skin faces into dynamic_blend_face_mask."""
    src_path = Path(__file__).resolve().parents[1] / "src" / "p1_training" / "outer_shell.py"
    src = src_path.read_text(encoding="utf-8")
    assert "core_dyn_skin" not in src
    assert "topo.lips_tight_faces | topo.inner_mouth_faces | topo.teeth_faces" in src
