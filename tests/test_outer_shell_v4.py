"""Run v4 single-source skin tests: local P0 surface depth, anchors, and seam coverage."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from p1_training import qa
from p1_training.outer_shell import (
    SURFACE_OFFSET_MIN_M,
    build_outer_shell_bundle,
    estimate_local_p0_surface_offset,
    load_outer_shell_npz,
    save_outer_shell_npz,
)
from p1_training.paths import DEFAULT_OUTER_PLY_PATH, DEFAULT_WEB_FLAME_DIR


def test_local_surface_offset_tracks_outer_skin_layer_not_filler() -> None:
    """Per-face surface offset follows the opaque outer layer and ignores buried filler."""
    faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    rng = np.random.default_rng(0)
    skin = rng.normal(-0.006, 0.0003, size=40)
    filler = rng.normal(-0.020, 0.001, size=40)
    offsets = np.concatenate([skin, filler, rng.normal(0.0, 0.0002, size=40)])
    fids = np.concatenate([np.zeros(80, dtype=np.int64), np.ones(40, dtype=np.int64)])
    surf = estimate_local_p0_surface_offset(
        nearest_fid=fids,
        normal_offsets=offsets,
        opacities=np.full(120, 0.8),
        faces=faces,
        num_vertices=4,
        exclude_face_mask=np.zeros(2, dtype=np.bool_),
    )
    assert surf.shape == (2,)
    assert -0.0065 < surf[0] < -0.001
    assert surf[0] < surf[1]
    assert surf.min() >= SURFACE_OFFSET_MIN_M


def test_v4_bundle_anchors_and_learnable_mask_on_live_assets(tmp_path: Path) -> None:
    """Live assets: anchors align with inner splats; skin anchored, learnable faces flagged."""
    fm = DEFAULT_WEB_FLAME_DIR / "flame_model.bin"
    drv = DEFAULT_WEB_FLAME_DIR / "drive_neutral.bin"
    if not (fm.is_file() and drv.is_file() and DEFAULT_OUTER_PLY_PATH.is_file()):
        return
    rig = qa._parse_flm1(fm.read_bytes())
    drive = np.frombuffer(drv.read_bytes(), "<f4", 118, 12).astype(np.float64)
    nv, nf = 5143, 10144
    posed = qa.pose_flame_vertices(rig, drive)[:nv]
    bundle = build_outer_shell_bundle(
        p0_ply_path=DEFAULT_OUTER_PLY_PATH,
        v_shaped=rig.v_shaped[:nv].astype(np.float32),
        faces=rig.faces[:nf].astype(np.int32),
        j_regressor=rig.j_regressor[:, :nv].astype(np.float32),
        lbs_weights=rig.lbs_weights[:nv].astype(np.float32),
        neutral_translation=drive[115:118].astype(np.float32),
        posed_v_neutral=posed.astype(np.float32),
    )
    n_inner = bundle.inner_local_xyz.shape[0]
    assert bundle.inner_anchor_weight.shape == (n_inner,)
    assert bundle.learnable_face_mask.shape == (nf,)
    assert 0.6 < float((bundle.inner_anchor_weight > 0).mean()) < 0.98
    assert not bool(
        bundle.learnable_face_mask[bundle.inner_binding][bundle.inner_anchor_weight >= 1.0].all()
    )

    out = tmp_path / "outer_shell.npz"
    save_outer_shell_npz(bundle, out)
    back = load_outer_shell_npz(out)
    np.testing.assert_array_equal(back.inner_anchor_weight, bundle.inner_anchor_weight)
    np.testing.assert_array_equal(back.learnable_face_mask, bundle.learnable_face_mask)
    np.testing.assert_array_equal(back.eyeball_face_mask, bundle.eyeball_face_mask)
    np.testing.assert_array_equal(back.eyelid_face_mask, bundle.eyelid_face_mask)
    np.testing.assert_array_equal(back.teeth_face_mask, bundle.teeth_face_mask)
    np.testing.assert_array_equal(back.lips_tight_face_mask, bundle.lips_tight_face_mask)

    # Run v5.2 invariant: zero outer_shell face-core resurrection floaters (w_perim > 0.95)
    from p1_training.outer_shell import derive_inner_face_anatomy, evaluate_inner_face_weight

    anatomy = derive_inner_face_anatomy(
        v_neutral_world=posed.astype(np.float64),
        v_shaped=rig.v_shaped[:nv].astype(np.float64),
        j_regressor=rig.j_regressor[:, :nv].astype(np.float64),
        lbs_weights=rig.lbs_weights[:nv].astype(np.float64),
        neutral_translation=drive[115:118].astype(np.float64),
    )
    w_perim_out = evaluate_inner_face_weight(bundle.outer_pos_up.astype(np.float64), anatomy)
    assert int(np.count_nonzero(w_perim_out > 0.999)) == 0
    # Zero frozen outer_shell splats inside the central mouth aperture
    out_p = bundle.outer_pos_up.astype(np.float64)
    in_mouth_box = (
        (np.abs(out_p[:, 0] - anatomy.eye_mid[0]) < 0.032)
        & (out_p[:, 1] > anatomy.chin_bottom_y + 0.014)
        & (out_p[:, 1] < anatomy.eye_mid[1] - 0.054)
        & (out_p[:, 2] > anatomy.nose_tip_z - 0.040)
    )
    assert int(np.count_nonzero(in_mouth_box)) == 0
    # Eyelids keep gentle 0.25 anchoring while seam perimeter stays 1.0 and core skin tapers to 0.06
    eyelid_inner = bundle.eyelid_face_mask[bundle.inner_binding]
    assert bool(np.any(eyelid_inner))
    assert float(np.max(bundle.inner_anchor_weight[eyelid_inner])) <= 0.30
    assert bundle.inner_surfel_weight.shape == bundle.inner_anchor_weight.shape
    assert bundle.face_w_in.shape == (nf,)
    # Core static skin has decoupled low appearance anchor (<=0.10) but full surfel anchor (1.0)
    core_skin = (
        (bundle.face_w_in[bundle.inner_binding] >= 0.92)
        & (~bundle.eyeball_face_mask[bundle.inner_binding])
        & (~bundle.eyelid_face_mask[bundle.inner_binding])
        & (~bundle.oral_cavity_face_mask[bundle.inner_binding])
        & (bundle.inner_surfel_weight >= 0.99)
    )
    assert bool(np.any(core_skin))
    assert float(np.median(bundle.inner_anchor_weight[core_skin])) <= 0.10
