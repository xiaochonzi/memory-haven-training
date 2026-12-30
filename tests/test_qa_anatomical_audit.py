"""Unit tests for per-region anatomical health audit in ``p1_training.qa``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from p1_training.qa import (
    AnatomicalRegion,
    _parse_flm1,
    compute_anatomical_region_stats,
    pose_flame_vertices,
)
from p1_training.web_codec import decode_gv_avatar_bytes

LIVE_WEB_FLAME_DIR = Path(__file__).resolve().parents[2] / "avatar-360-web" / "public" / "flame"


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
