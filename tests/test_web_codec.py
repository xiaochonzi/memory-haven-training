"""Unit tests for the compact GVA3 and GVB1 quantized Gaussian avatar codecs."""

from __future__ import annotations

import numpy as np

from p1_training.enums import Gvb1Const
from p1_training.export_web import pack_gv_avatar_bytes
from p1_training.web_codec import (
    ReducedBlendshapesData,
    compress_gv_avatar_bytes,
    decode_gv_avatar_bytes,
    decode_gvb1_bytes,
    encode_gvb1_bytes,
    expected_gva2_size,
    expected_gva3_size,
    expected_gvb1_size,
)


def _random_gva2(n: int, seed: int = 0) -> bytes:
    """Build a synthetic GVA2 payload with realistic attribute ranges."""
    rng = np.random.default_rng(seed)
    rot = rng.normal(size=(n, 4)).astype(np.float32)
    rot /= np.linalg.norm(rot, axis=1, keepdims=True)
    return pack_gv_avatar_bytes(
        local_xyz=rng.normal(scale=3.0, size=(n, 3)).astype(np.float32),
        local_rot_wxyz=rot,
        local_scale=np.exp(rng.uniform(-5.5, 1.2, size=(n, 3))).astype(np.float32),
        opacity=rng.uniform(0.0, 1.0, size=n).astype(np.float32),
        dc=rng.uniform(-2.3, 5.9, size=(n, 3)).astype(np.float32),
        sh_rest_channel_major=rng.normal(scale=0.05, size=(n, 45)).astype(np.float32),
        binding=rng.integers(0, 10149, size=n).astype(np.int32),
        num_faces=10149,
    )


def test_gva3_round_trip_errors_and_size() -> None:
    """GVA3 must be ~3x smaller with bounded per-attribute quantization error."""
    n = 2_001
    src = _random_gva2(n)
    assert len(src) == expected_gva2_size(n)
    compact, report = compress_gv_avatar_bytes(src)
    assert compact[:4] == b"GVA3"
    assert len(compact) == expected_gva3_size(n)
    assert report.ratio < 0.34
    assert report.max_rot_abs_err < 1e-3
    assert report.max_scale_rel_err < 3e-3
    assert report.max_opacity_abs_err <= 0.5 / 255 + 1e-6
    assert report.max_dc_abs_err < 3e-3
    assert report.max_sh_abs_err < 2e-3

    ref = decode_gv_avatar_bytes(src)
    back = decode_gv_avatar_bytes(compact)
    np.testing.assert_array_equal(back.local_xyz, ref.local_xyz)
    np.testing.assert_array_equal(back.binding, ref.binding)
    assert back.num_faces == ref.num_faces


def test_gva3_prune_and_idempotent_recompress() -> None:
    """Opacity pruning drops splats; re-compressing GVA3 is stable."""
    src = _random_gva2(500, seed=3)
    compact, report = compress_gv_avatar_bytes(src, min_opacity=0.25)
    assert report.pruned_count > 0
    assert report.splat_count == 500 - report.pruned_count
    again, report2 = compress_gv_avatar_bytes(compact)
    assert report2.splat_count == report.splat_count
    assert report2.max_sh_abs_err < 2e-3
    assert len(again) == len(compact)


def test_gvb1_round_trip_errors_and_budget() -> None:
    """GVB1 must round-trip with bounded int8 quantization error and stay < 2 MB for 40k x 6."""
    rng = np.random.default_rng(11)
    m = 40_000
    k = int(Gvb1Const.DEFAULT_NUM_BASES)
    c = int(Gvb1Const.COND_DIM)
    h = int(Gvb1Const.HIDDEN_DIM)
    src = ReducedBlendshapesData(
        total_splats=250_000,
        active_indices=np.sort(rng.choice(250_000, size=m, replace=False)).astype(np.uint32),
        dxyz=rng.uniform(-0.25, 0.25, size=(m, k, 3)).astype(np.float32),
        ddc=rng.uniform(-0.80, 0.80, size=(m, k, 3)).astype(np.float32),
        mlp_w1=rng.normal(scale=0.1, size=(h, c)).astype(np.float32),
        mlp_b1=rng.normal(scale=0.05, size=(h,)).astype(np.float32),
        mlp_w2=rng.normal(scale=0.05, size=(k, h)).astype(np.float32),
        mlp_b2=np.zeros((k,), dtype=np.float32),
    )
    raw = encode_gvb1_bytes(src)
    assert raw[:4] == b"GVB1"
    assert len(raw) == expected_gvb1_size(m, k, c, h)
    assert len(raw) % 4 == 0
    assert len(raw) < 2 * 1024 * 1024

    back = decode_gvb1_bytes(raw)
    assert back.total_splats == src.total_splats
    assert back.n_active == m
    assert back.num_bases == k
    np.testing.assert_array_equal(back.active_indices, src.active_indices)
    np.testing.assert_allclose(back.mlp_w1, src.mlp_w1, atol=0.0)
    np.testing.assert_allclose(back.mlp_b1, src.mlp_b1, atol=0.0)
    np.testing.assert_allclose(back.mlp_w2, src.mlp_w2, atol=0.0)
    np.testing.assert_allclose(back.mlp_b2, src.mlp_b2, atol=0.0)
    assert float(np.abs(back.dxyz - src.dxyz).max()) < 0.25 / 127.0 + 1e-4
    assert float(np.abs(back.ddc - src.ddc).max()) < 0.80 / 127.0 + 1e-4
