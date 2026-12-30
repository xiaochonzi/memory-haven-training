"""Unit tests for per-region anatomical health audit in ``p1_training.qa``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from p1_training.export_web import build_oral_cavity_dome_splats
from p1_training.flame_topology import LIP_INSIDE_RING_LOWER_VIDS, LIP_INSIDE_RING_UPPER_VIDS
from p1_training.qa import (
    AnatomicalRegion,
    _parse_flm1,
    compute_anatomical_region_stats,
    pose_flame_vertices,
    splat_world_positions,
)
from p1_training.web_codec import GaussianAvatarArrays, decode_gv_avatar_bytes

LIVE_WEB_FLAME_DIR = Path(__file__).resolve().parents[2] / "avatar-360-web" / "public" / "flame"


@pytest.mark.skipif(
    not (LIVE_WEB_FLAME_DIR / "gv_avatar.bin").is_file(),
    reason="Live web flame assets not present",
)
def test_oral_cavity_dome_stays_strictly_inside_mouth_commissures() -> None:
    """Generated oral back-wall dome stays strictly recessed behind lips & inside mouth width."""
    rig = _parse_flm1((LIVE_WEB_FLAME_DIR / "flame_model.bin").read_bytes())
    drive_raw = (LIVE_WEB_FLAME_DIR / "drive_neutral.bin").read_bytes()
    drive = np.frombuffer(drive_raw, dtype="<f4", count=118, offset=12).astype(np.float64)
    verts = pose_flame_vertices(rig, drive)

    d_xyz, d_rot, d_sc, d_op, d_dc, d_sh, d_bind = build_oral_cavity_dome_splats(
        v_world0=verts,
        faces=rig.faces,
    )
    assert len(d_xyz) >= 150
    assert int(d_bind[0]) == int(rig.faces.shape[0]) - 1
    dome_av = GaussianAvatarArrays(
        num_faces=int(rig.faces.shape[0]),
        local_xyz=d_xyz,
        local_rot_wxyz=d_rot,
        local_scale=d_sc,
        opacity=d_op,
        dc=d_dc,
        sh_rest_channel_major=d_sh,
        binding=d_bind,
    )
    pts = splat_world_positions(verts, rig.faces, dome_av)
    lip_up = verts[list(LIP_INSIDE_RING_UPPER_VIDS)]
    lip_lo = verts[list(LIP_INSIDE_RING_LOWER_VIDS)]
    # Strictly narrower than inner-lip corners (no cheek poke-through) & strictly behind lips
    assert float(pts[:, 0].min()) > float(min(lip_up[:, 0].min(), lip_lo[:, 0].min())) + 0.003
    assert float(pts[:, 0].max()) < float(max(lip_up[:, 0].max(), lip_lo[:, 0].max())) - 0.003
    assert float(pts[:, 2].max()) < float(min(lip_up[:, 2].min(), lip_lo[:, 2].min())) - 0.003


@pytest.mark.skipif(
    not (LIVE_WEB_FLAME_DIR / "gv_avatar.bin").is_file(),
    reason="Live web flame assets not present",
)
def test_anatomical_region_stats_on_live_avatar() -> None:
    """Every FLAME anatomical region on the deployed web avatar has bounded scale & coverage."""
    rig = _parse_flm1((LIVE_WEB_FLAME_DIR / "flame_model.bin").read_bytes())
    avatar = decode_gv_avatar_bytes((LIVE_WEB_FLAME_DIR / "gv_avatar.bin").read_bytes())
    drive_raw = (LIVE_WEB_FLAME_DIR / "drive_neutral.bin").read_bytes()
    drive = np.frombuffer(drive_raw, dtype="<f4", count=118, offset=12).astype(np.float64)
    verts = pose_flame_vertices(rig, drive)

    stats = compute_anatomical_region_stats(verts, rig.faces, avatar)
    by_region = {item.region: item for item in stats}
    assert set(by_region) == set(AnatomicalRegion)

    assert by_region[AnatomicalRegion.TEETH].splat_count >= 500
    assert by_region[AnatomicalRegion.LIPS_TIGHT].splat_count >= 1000
    assert by_region[AnatomicalRegion.EYEBALLS].splat_count >= 500
    assert by_region[AnatomicalRegion.EYELIDS].splat_count >= 500
    assert by_region[AnatomicalRegion.EXTERIOR_SKIN].splat_count >= 50_000
    assert by_region[AnatomicalRegion.OUTER_SHELL].splat_count >= 100_000

    # Anatomical metric safety invariants (sub-millimeter to 2.5mm median scales)
    assert by_region[AnatomicalRegion.TEETH].world_scale_p95_mm <= 1.2
    assert by_region[AnatomicalRegion.EYEBALLS].world_scale_p95_mm <= 0.8
    assert by_region[AnatomicalRegion.EXTERIOR_SKIN].world_scale_p50_mm <= 1.5
