"""Automatic visual QA gate for exported web avatars (``p1-train --stage qa``).

Re-poses every exported Gaussian on the neutral FLAME mesh, projects them onto a frontal
orthographic canvas, and measures the two defects users actually see on the face:

1. **Seam brightness jump** between face-bound (inner FLAME) splats and the 360 outer shell.
2. **Seam coverage dip**: accumulated opacity along the inner/outer boundary versus the face
   interior (low coverage lets the background bleed through as a visible line).

Diagnostic PNGs (layer ownership, per-layer color, coverage, boundary overlay) are written next to
``qa_report.json`` so regressions are visible without opening the browser.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pydantic import BaseModel, Field
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
    gaussian_filter,
    maximum_filter,
)

from p1_training.enums import FlameTopologyConst
from p1_training.export_web import eval_frontal_sh3_rgb
from p1_training.flame_topology import load_flame_semantic_topology
from p1_training.outer_shell import parse_p0_ply_to_upright
from p1_training.web_codec import GaussianAvatarArrays, decode_gv_avatar_bytes

QA_CANVAS_PX: int = 900
QA_HALF_EXTENT_M: float = 0.135
QA_VERTICAL_OFFSET_M: float = 0.02
QA_FRONT_DEPTH_WINDOW_M: float = 0.0080
QA_ZBUF_DILATE_PX: int = 5
QA_FRONT_Z_MIN_OFFSET_M: float = 0.045
QA_BLUR_SIGMA_PX: float = 2.5
QA_MIN_COVERAGE: float = 0.02
QA_SEAM_RING_PX: int = 8
QA_SEAM_BAND_PX: int = 3
QA_INTERIOR_ERODE_PX: int = 20
QA_LAYER_MIN_WEIGHT: float = 0.05
LUMA_WEIGHTS: NDArray[np.float64] = np.array([0.299, 0.587, 0.114], dtype=np.float64)

MAX_SEAM_LUMA_DIFF: float = 0.03
MIN_SEAM_COVERAGE_RATIO: float = 0.80
MAX_INNER_LUMA_DRIFT: float = 0.04


class AnatomicalRegion(str, Enum):
    """Canonical FLAME + outer-shell anatomical partition audited by ``qa.py``."""

    TEETH = "teeth"
    LIPS_TIGHT = "lips_tight"
    INNER_MOUTH = "inner_mouth"
    EYEBALLS = "eyeballs"
    IRIS = "iris"
    EYELIDS = "eyelids"
    EXTERIOR_SKIN = "exterior_skin"
    OUTER_SHELL = "outer_shell"


class AnatomicalRegionStats(BaseModel):
    """Per-region Gaussian geometry and opacity health telemetry (in millimeters)."""

    region: AnatomicalRegion = Field(..., description="Anatomical region identifier.")
    splat_count: int = Field(..., ge=0, description="Number of Gaussians bound to this region.")
    world_scale_p50_mm: float = Field(
        ..., ge=0.0, description="Median max-axis world Gaussian scale in millimeters."
    )
    world_scale_p95_mm: float = Field(
        ..., ge=0.0, description="95th-percentile max-axis world Gaussian scale in millimeters."
    )
    opacity_p50: float = Field(..., ge=0.0, le=1.0, description="Median splat opacity in [0, 1].")
    local_offset_p95_mm: float = Field(
        ..., ge=0.0, description="95th-percentile world offset from parent triangle center in mm."
    )


class AvatarQaReport(BaseModel):
    """Quantitative seam metrics and gate verdict of an exported web avatar."""

    gaussian_count: int = Field(..., ge=0, description="Total exported Gaussians.")
    inner_count: int = Field(..., ge=0, description="Gaussians bound to FLAME face triangles.")
    outer_count: int = Field(..., ge=0, description="Gaussians bound to rigid outer anchors.")
    seam_inner_luma: float = Field(..., description="Mean SH0 luma on the inner side of the seam.")
    seam_outer_luma: float = Field(..., description="Mean SH0 luma on the outer side of the seam.")
    seam_luma_diff: float = Field(..., ge=0.0, description="Absolute seam luma jump.")
    seam_coverage_p50: float = Field(..., ge=0.0, description="Median opacity sum on the seam.")
    interior_coverage_p50: float = Field(
        ..., ge=0.0, description="Median opacity sum in the face interior."
    )
    seam_coverage_ratio: float = Field(
        ..., ge=0.0, description="seam_coverage_p50 / interior_coverage_p50."
    )
    max_seam_luma_diff: float = Field(..., description="Gate threshold for seam_luma_diff.")
    min_seam_coverage_ratio: float = Field(
        ..., description="Gate threshold for seam_coverage_ratio."
    )
    reference_inner_luma: float | None = Field(
        default=None, description="Face-interior luma of the original P0 orbit 3DGS (reference)."
    )
    trained_inner_luma: float | None = Field(
        default=None, description="Face-interior luma of the exported face-bound splats."
    )
    inner_luma_drift: float | None = Field(
        default=None, description="trained_inner_luma - reference_inner_luma (color drift)."
    )
    max_inner_luma_drift: float = Field(..., description="Gate threshold for |inner_luma_drift|.")
    region_stats: list[AnatomicalRegionStats] = Field(
        default_factory=list,
        description="Per-region anatomical splat count, scale, opacity, and offset telemetry.",
    )
    passed: bool = Field(..., description="True when every gate threshold is satisfied.")
    output_dir: Path = Field(..., description="Directory with qa_report.json and diagnostic PNGs.")


@dataclass(frozen=True, slots=True)
class _FlameRig:
    """Minimal FLM1 tensors needed to pose the neutral mesh."""

    v_shaped: NDArray[np.float64]
    expr_dirs: NDArray[np.float64]
    posedirs: NDArray[np.float64]
    j_regressor: NDArray[np.float64]
    lbs_weights: NDArray[np.float64]
    parents: NDArray[np.int32]
    faces: NDArray[np.int32]


def _rodrigues(rotvec: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert an axis-angle vector to a 3x3 rotation matrix."""
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = rotvec / theta
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.asarray(
        np.eye(3) + np.sin(theta) * kx + (1.0 - np.cos(theta)) * (kx @ kx), dtype=np.float64
    )


def _parse_flm1(buf: bytes) -> _FlameRig:
    """Parse ``flame_model.bin`` (FLM1) into float64 arrays."""
    nv, nf, nj, nexpr, npose, _ = struct.unpack("<6I", buf[4:28])
    off = 28

    def f32(count: int) -> NDArray[np.float64]:
        nonlocal off
        arr = np.frombuffer(buf, dtype="<f4", count=count, offset=off).astype(np.float64)
        off += count * 4
        return arr

    v_shaped = f32(nv * 3).reshape(nv, 3)
    expr_dirs = f32(nexpr * nv * 3).reshape(nexpr, nv, 3)
    posedirs = f32(npose * nv * 3).reshape(npose, nv * 3)
    j_reg = f32(nj * nv).reshape(nj, nv)
    lbs = f32(nv * nj).reshape(nv, nj)
    parents = np.frombuffer(buf, dtype="<i4", count=nj, offset=off).astype(np.int32)
    off += nj * 4
    faces = np.frombuffer(buf, dtype="<i4", count=nf * 3, offset=off).astype(np.int32)
    return _FlameRig(v_shaped, expr_dirs, posedirs, j_reg, lbs, parents, faces.reshape(nf, 3))


def pose_flame_vertices(rig: _FlameRig, drive_118: NDArray[np.float64]) -> NDArray[np.float64]:
    """Run FLAME LBS forward for one ``DRV1`` frame (matches ``flameAvatar.ts``)."""
    stride = int(FlameTopologyConst.DRIVE_STRIDE)
    if drive_118.shape != (stride,):
        msg = f"Expected drive frame of shape ({stride},), got {drive_118.shape}"
        raise ValueError(msg)
    nv = rig.v_shaped.shape[0]
    nj = rig.parents.shape[0]
    verts = rig.v_shaped + np.tensordot(drive_118[:100], rig.expr_dirs, axes=1)
    joints = rig.j_regressor @ verts
    pose = np.concatenate([drive_118[100:109], drive_118[109:115]]).reshape(5, 3)
    rots = np.stack([_rodrigues(p) for p in pose])
    pose_feat = (rots[1:] - np.eye(3)).reshape(-1)
    verts = verts + (pose_feat @ rig.posedirs).reshape(nv, 3)
    chain = np.zeros((nj, 4, 4), dtype=np.float64)
    for j in range(nj):
        local = np.eye(4, dtype=np.float64)
        local[:3, :3] = rots[j]
        parent = int(rig.parents[j])
        local[:3, 3] = joints[j] - (joints[parent] if parent >= 0 else 0.0)
        chain[j] = local if parent < 0 else chain[parent] @ local
    rel = chain.copy()
    for j in range(nj):
        rel[j, :3, 3] = chain[j, :3, 3] - chain[j, :3, :3] @ joints[j]
    blend = np.einsum("vj,jab->vab", rig.lbs_weights, rel)
    posed = np.einsum("vab,vb->va", blend[:, :3, :3], verts) + blend[:, :3, 3]
    return np.asarray(posed + drive_118[115:118], dtype=np.float64)


def splat_world_positions(
    verts: NDArray[np.float64], faces: NDArray[np.int32], avatar: GaussianAvatarArrays
) -> NDArray[np.float64]:
    """Map triangle-local splat centers to world space (GaussianAvatars face frames)."""
    tri = verts[faces]
    center = tri.mean(axis=1)
    a0 = tri[:, 1] - tri[:, 0]
    a0_len = np.linalg.norm(a0, axis=1)
    a0 = a0 / np.maximum(a0_len, 1e-12)[:, None]
    e2 = tri[:, 2] - tri[:, 0]
    a1 = np.cross(a0, e2)
    a1 = a1 / np.maximum(np.linalg.norm(a1, axis=1), 1e-12)[:, None]
    a2 = -np.cross(a1, a0)
    a2 = a2 / np.maximum(np.linalg.norm(a2, axis=1), 1e-12)[:, None]
    frames = np.stack([a0, a1, a2], axis=2)
    face_scale = 0.5 * (a0_len + np.abs(np.einsum("fi,fi->f", a2, e2)))
    b = avatar.binding
    local = avatar.local_xyz.astype(np.float64)
    return np.asarray(
        np.einsum("nij,nj->ni", frames[b], local) * face_scale[b, None] + center[b],
        dtype=np.float64,
    )


def compute_anatomical_region_stats(
    verts: NDArray[np.float64],
    faces: NDArray[np.int32],
    avatar: GaussianAvatarArrays,
) -> list[AnatomicalRegionStats]:
    """Compute per-region splat geometry health metrics across FLAME regions and outer shell.

    Args:
        verts: Neutral posed FLAME vertices of shape ``(V, 3)`` in meters.
        faces: FLAME triangle indices of shape ``(F, 3)``.
        avatar: Decoded GVA Gaussian arrays.

    Returns:
        Ordered list of :class:`AnatomicalRegionStats` covering every :class:`AnatomicalRegion`.
    """
    tri = verts[faces]
    a0 = tri[:, 1] - tri[:, 0]
    a0_len = np.linalg.norm(a0, axis=1)
    a0_u = a0 / np.maximum(a0_len, 1e-12)[:, None]
    e2 = tri[:, 2] - tri[:, 0]
    a1 = np.cross(a0_u, e2)
    a1_u = a1 / np.maximum(np.linalg.norm(a1, axis=1), 1e-12)[:, None]
    a2_u = -np.cross(a1_u, a0_u)
    a2_u = a2_u / np.maximum(np.linalg.norm(a2_u, axis=1), 1e-12)[:, None]
    face_scale = 0.5 * (a0_len + np.abs(np.einsum("fi,fi->f", a2_u, e2)))

    binding = avatar.binding
    n_inner_faces = int(FlameTopologyConst.NUM_FACES)
    is_outer = binding >= n_inner_faces
    safe_b = np.clip(binding, 0, len(face_scale) - 1)
    sf_b = face_scale[safe_b]

    max_local_scale = np.max(avatar.local_scale.astype(np.float64), axis=1)
    world_scale_mm = max_local_scale * sf_b * 1000.0
    local_offset_mm = np.linalg.norm(avatar.local_xyz.astype(np.float64), axis=1) * sf_b * 1000.0
    op = avatar.opacity.astype(np.float64)

    topo = load_flame_semantic_topology()
    in_b = np.clip(binding, 0, n_inner_faces - 1)
    inner = ~is_outer
    region_masks: tuple[tuple[AnatomicalRegion, NDArray[np.bool_]], ...] = (
        (AnatomicalRegion.TEETH, inner & topo.teeth_faces[in_b]),
        (AnatomicalRegion.LIPS_TIGHT, inner & topo.lips_tight_faces[in_b]),
        (AnatomicalRegion.INNER_MOUTH, inner & topo.inner_mouth_faces[in_b]),
        (AnatomicalRegion.EYEBALLS, inner & topo.eyeball_faces[in_b]),
        (AnatomicalRegion.IRIS, inner & topo.iris_faces[in_b]),
        (AnatomicalRegion.EYELIDS, inner & topo.eyelid_faces[in_b]),
        (AnatomicalRegion.EXTERIOR_SKIN, inner & topo.exterior_skin_faces[in_b]),
        (AnatomicalRegion.OUTER_SHELL, is_outer),
    )

    stats: list[AnatomicalRegionStats] = []
    for region, mask in region_masks:
        cnt = int(np.count_nonzero(mask))
        if cnt == 0:
            stats.append(
                AnatomicalRegionStats(
                    region=region,
                    splat_count=0,
                    world_scale_p50_mm=0.0,
                    world_scale_p95_mm=0.0,
                    opacity_p50=0.0,
                    local_offset_p95_mm=0.0,
                )
            )
            continue
        stats.append(
            AnatomicalRegionStats(
                region=region,
                splat_count=cnt,
                world_scale_p50_mm=round(float(np.percentile(world_scale_mm[mask], 50)), 4),
                world_scale_p95_mm=round(float(np.percentile(world_scale_mm[mask], 95)), 4),
                opacity_p50=round(float(np.percentile(op[mask], 50)), 4),
                local_offset_p95_mm=round(float(np.percentile(local_offset_mm[mask], 95)), 4),
            )
        )
    return stats


def _save_png(path: Path, rgb: NDArray[np.float64]) -> None:
    """Save a float RGB array in [0, 1] as PNG."""
    Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)).save(path)


def run_avatar_qa(
    web_dir: Path,
    output_dir: Path,
    *,
    reference_ply: Path | None = None,
    max_seam_luma_diff: float = MAX_SEAM_LUMA_DIFF,
    min_seam_coverage_ratio: float = MIN_SEAM_COVERAGE_RATIO,
    max_inner_luma_drift: float = MAX_INNER_LUMA_DRIFT,
) -> AvatarQaReport:
    """Measure seam brightness/coverage (and P0 color drift) of ``web_dir`` assets.

    Colors are evaluated with full SH0..SH3 from a canonical frontal camera so the metrics match
    what the browser shows. When ``reference_ply`` (Stage-E ``avatar_360.ply``) is given, the
    face-interior luma of the exported face-bound splats is compared against the original orbit
    reconstruction to detect appearance drift caused by dynamic-video supervision.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rig = _parse_flm1((web_dir / "flame_model.bin").read_bytes())
    avatar = decode_gv_avatar_bytes((web_dir / "gv_avatar.bin").read_bytes())
    drive_raw = (web_dir / "drive_neutral.bin").read_bytes()
    drive = np.frombuffer(drive_raw, dtype="<f4", count=118, offset=12).astype(np.float64)

    verts = pose_flame_vertices(rig, drive)
    pos = splat_world_positions(verts, rig.faces, avatar)
    outer = avatar.binding >= int(FlameTopologyConst.NUM_FACES)
    rgb = eval_frontal_sh3_rgb(pos, avatar.dc, avatar.sh_rest_channel_major)
    op = avatar.opacity.astype(np.float64)

    res = QA_CANVAS_PX
    face_center = verts[rig.faces[: int(FlameTopologyConst.NUM_FACES)]].mean(axis=(0, 1))
    x_lo = face_center[0] - QA_HALF_EXTENT_M
    x_hi = face_center[0] + QA_HALF_EXTENT_M
    y_lo = face_center[1] - QA_VERTICAL_OFFSET_M - QA_HALF_EXTENT_M
    y_hi = face_center[1] - QA_VERTICAL_OFFSET_M + QA_HALF_EXTENT_M
    front_all = pos[:, 2] >= (float(face_center[2]) - QA_FRONT_Z_MIN_OFFSET_M)

    def accumulate(
        mask: NDArray[np.bool_],
        positions: NDArray[np.float64] = pos,
        colors: NDArray[np.float64] = rgb,
        alphas: NDArray[np.float64] = op,
        shared_z_map: NDArray[np.float64] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        ok_c = (
            (positions[:, 0] >= x_lo)
            & (positions[:, 0] < x_hi)
            & (positions[:, 1] >= y_lo)
            & (positions[:, 1] < y_hi)
            & (positions[:, 2] >= (float(face_center[2]) - QA_FRONT_Z_MIN_OFFSET_M))
        )
        uu = ((positions[:, 0] - face_center[0]) / QA_HALF_EXTENT_M * 0.5 + 0.5) * res
        vv = (
            0.5
            - (positions[:, 1] - (face_center[1] - QA_VERTICAL_OFFSET_M)) / QA_HALF_EXTENT_M * 0.5
        ) * res
        px = vv.astype(np.int64).clip(0, res - 1) * res + uu.astype(np.int64).clip(0, res - 1)
        sel0 = ok_c & mask
        if shared_z_map is not None:
            zz_dilated = shared_z_map
        else:
            zz = np.full(res * res, -np.inf)
            np.maximum.at(zz, px[sel0], positions[sel0, 2])
            zz_dilated = maximum_filter(zz.reshape(res, res), size=QA_ZBUF_DILATE_PX).reshape(-1)
        sel = sel0 & (positions[:, 2] > zz_dilated[px] - QA_FRONT_DEPTH_WINDOW_M)
        w = np.zeros(res * res)
        acc = np.zeros((res * res, 3))
        np.add.at(w, px[sel], alphas[sel])
        np.add.at(acc, px[sel], colors[sel] * alphas[sel, None])
        w_img = gaussian_filter(w.reshape(res, res), QA_BLUR_SIGMA_PX)
        c_img = np.stack(
            [gaussian_filter(acc[:, k].reshape(res, res), QA_BLUR_SIGMA_PX) for k in range(3)],
            axis=-1,
        )
        return w_img, c_img, zz_dilated

    _, _, shared_z = accumulate(front_all)
    w_in, c_in, _ = accumulate(front_all & ~outer, shared_z_map=shared_z)
    w_out, c_out, _ = accumulate(front_all & outer, shared_z_map=shared_z)
    w_all = w_in + w_out
    col_in = c_in / np.maximum(w_in, 1e-6)[..., None]
    col_out = c_out / np.maximum(w_out, 1e-6)[..., None]

    inner_mask = binary_fill_holes(w_in > 0.5 * w_out)
    ring_in = inner_mask & ~binary_erosion(inner_mask, iterations=QA_SEAM_RING_PX)
    ring_out = (
        binary_dilation(inner_mask, iterations=QA_SEAM_RING_PX) & ~inner_mask & (w_all > 0.02)
    )
    band = binary_dilation(inner_mask, iterations=QA_SEAM_BAND_PX) & ~binary_erosion(
        inner_mask, iterations=QA_SEAM_BAND_PX
    )
    interior = binary_erosion(inner_mask, iterations=QA_INTERIOR_ERODE_PX)

    sel_in = ring_in & (w_in > QA_LAYER_MIN_WEIGHT)
    sel_out = ring_out & (w_out > QA_LAYER_MIN_WEIGHT)
    luma_in = float(col_in[sel_in].mean(axis=0) @ LUMA_WEIGHTS) if sel_in.any() else 0.0
    luma_out = float(col_out[sel_out].mean(axis=0) @ LUMA_WEIGHTS) if sel_out.any() else 0.0
    seam_cov = float(np.percentile(w_all[band], 50)) if band.any() else 0.0
    interior_cov = float(np.percentile(w_all[interior], 50)) if interior.any() else 0.0
    cov_ratio = seam_cov / interior_cov if interior_cov > 0 else 0.0
    luma_diff = abs(luma_in - luma_out) if sel_in.any() and sel_out.any() else 0.0

    ref_luma: float | None = None
    trained_luma: float | None = None
    drift: float | None = None
    if reference_ply is not None and reference_ply.is_file() and interior.any():
        cloud = parse_p0_ply_to_upright(reference_ply)
        p0_pos = cloud.positions_up.astype(np.float64)
        p0_rgb = eval_frontal_sh3_rgb(p0_pos, cloud.dc, cloud.sh_rest_cm)
        w_ref, c_ref, _ = accumulate(
            np.ones(len(p0_pos), dtype=np.bool_),
            positions=p0_pos,
            colors=p0_rgb,
            alphas=cloud.opacities.astype(np.float64),
        )
        col_ref = c_ref / np.maximum(w_ref, 1e-6)[..., None]
        both = interior & (w_ref > QA_LAYER_MIN_WEIGHT) & (w_in > QA_LAYER_MIN_WEIGHT)
        if both.any():
            ref_luma = float(col_ref[both].mean(axis=0) @ LUMA_WEIGHTS)
            trained_luma = float(col_in[both].mean(axis=0) @ LUMA_WEIGHTS)
            drift = trained_luma - ref_luma
            d_img = np.zeros((res, res, 3))
            d_luma = (col_in - col_ref) @ LUMA_WEIGHTS
            d_img[..., 0] = np.where(both, np.clip(d_luma * 4.0, 0.0, 1.0), 0.0)
            d_img[..., 2] = np.where(both, np.clip(-d_luma * 4.0, 0.0, 1.0), 0.0)
            _save_png(output_dir / "qa_06_inner_vs_p0_luma_drift_red_brighter.png", d_img)

    visible = (w_all > QA_MIN_COVERAGE)[..., None]
    own = np.zeros((res, res, 3))
    share = w_in / np.maximum(w_all, 1e-6)
    own[..., 0] = share
    own[..., 2] = 1.0 - share
    _save_png(output_dir / "qa_01_layer_ownership_red_inner_blue_outer.png", own * visible)
    _save_png(output_dir / "qa_02_inner_color.png", col_in * (w_in > QA_MIN_COVERAGE)[..., None])
    _save_png(output_dir / "qa_03_outer_color.png", col_out * (w_out > QA_MIN_COVERAGE)[..., None])
    cov_norm = w_all / max(float(np.percentile(w_all[w_all > QA_MIN_COVERAGE], 95)), 1e-6)
    _save_png(output_dir / "qa_04_coverage.png", np.repeat(cov_norm[..., None], 3, axis=2))
    composite = (c_in + c_out) / np.maximum(w_all, 1e-6)[..., None] * visible
    seam_overlay = np.zeros_like(composite)
    seam_overlay[..., 1] = band
    _save_png(output_dir / "qa_05_composite_seam_green.png", composite * 0.85 + seam_overlay)

    region_stats = compute_anatomical_region_stats(verts, rig.faces, avatar)
    report = AvatarQaReport(
        gaussian_count=avatar.count,
        inner_count=int(np.count_nonzero(~outer)),
        outer_count=int(np.count_nonzero(outer)),
        seam_inner_luma=luma_in,
        seam_outer_luma=luma_out,
        seam_luma_diff=luma_diff,
        seam_coverage_p50=seam_cov,
        interior_coverage_p50=interior_cov,
        seam_coverage_ratio=cov_ratio,
        max_seam_luma_diff=max_seam_luma_diff,
        min_seam_coverage_ratio=min_seam_coverage_ratio,
        reference_inner_luma=ref_luma,
        trained_inner_luma=trained_luma,
        inner_luma_drift=drift,
        max_inner_luma_drift=max_inner_luma_drift,
        region_stats=region_stats,
        passed=bool(
            luma_diff <= max_seam_luma_diff
            and cov_ratio >= min_seam_coverage_ratio
            and (drift is None or abs(drift) <= max_inner_luma_drift)
        ),
        output_dir=output_dir,
    )
    (output_dir / "qa_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report
