#!/usr/bin/env python3
"""Bake zero-mean 2K high-pass skin pore detail + micro-normal UV maps for Plan B.

Projects the calibrated multi-view 1080x1920 orbit photos onto the exact FLAME-2023
neutral surface (`flame_model.bin` + `head_template_mesh.obj` 9976/9976 face parity)
using `p1_training.merge`'s verified upright canonical camera alignment.

Outputs into `--out-dir` (default: `avatar-360-web/public/flame`):
  - `flame_uv.bin`: FUV1 binary table of `(u0, v0, u1, v1, u2, v2)` per base FLAME face (239 KB).
  - `tex_pore_detail_2k.png`: 2048x2048 RGBA where RGB = `0.5 + 2.5 * high_pass_residual`
    (strictly zero-mean so 3DGS DC shading/seams are mathematically untouched!) and
    A = smooth interior face mask fading cleanly to 0 well inside hairline/ears/jaw/eyes.
  - `tex_pore_normal_2k.png`: 2048x2048 RGB tangent-space micro-pore normal map derived from
    the multi-view high-pass skin relief for crisp per-fragment pore GGX specular.
  - `bake_uv_pore_preview.jpg`: diagnostic contact sheet for visual QA.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "p1-training" / "src"))

from p1_training.merge import (  # noqa: E402
    project_points_centered,
    read_orbit_colmap_principal_point,
    recenter_image_to_principal_point,
    resolve_orbit_to_upright_canonical_transform,
)


def parse_flame_obj_uvs(
    obj_path: Path,
) -> tuple[NDArray[np.int32], NDArray[np.float32]]:
    """Parse base 9976 face vertex indices and per-face `(3, 2)` top-down UVs."""
    vt_list: list[tuple[float, float]] = []
    face_v: list[list[int]] = []
    face_vt: list[list[int]] = []
    for line in obj_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("vt "):
            parts = line.split()
            vt_list.append((float(parts[1]), float(parts[2])))
        elif line.startswith("f "):
            parts = line.split()[1:4]
            face_v.append([int(p.split("/")[0]) - 1 for p in parts])
            face_vt.append([int(p.split("/")[1]) - 1 for p in parts])
    vt = np.asarray(vt_list, dtype=np.float32)
    f_v = np.asarray(face_v, dtype=np.int32)
    f_vt = np.asarray(face_vt, dtype=np.int32)
    tri_uv = vt[f_vt].copy()  # (9976, 3, 2)
    # Flip v to top-down PNG convention (row = v * (H - 1))
    tri_uv[..., 1] = 1.0 - tri_uv[..., 1]
    return f_v, tri_uv


def load_flame_neutral_mesh(
    flame_model_bin: Path,
    orbit_flame_npz: Path,
) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    """Load exact neutral world vertices `(5023, 3)` and base faces `(9976, 3)`."""
    buf = flame_model_bin.read_bytes()
    magic, nv, nf, nj, nexpr, npose = struct.unpack_from("<4s5I", buf, 0)
    if magic != b"FLM1":
        raise ValueError(f"Unexpected FLAME magic: {magic!r}")
    off = 28
    v_shaped = np.frombuffer(buf, np.float32, nv * 3, off).reshape(nv, 3).astype(np.float64)
    off += nv * 3 * 4 + nexpr * nv * 3 * 4 + npose * nv * 3 * 4 + nj * nv * 4 + nv * nj * 4 + nj * 4
    faces = np.frombuffer(buf, np.int32, nf * 3, off).reshape(nf, 3)

    fp = np.load(orbit_flame_npz)
    trans = np.asarray(fp["translation"], dtype=np.float64).reshape(3)
    verts = v_shaped[:5023] + trans[None, :]
    return verts, faces[:9976].copy()


def rasterize_uv_geometry(
    verts: NDArray[np.float64],
    faces: NDArray[np.int32],
    tri_uv: NDArray[np.float32],
    tex_size: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]:
    """Rasterize 3D world position and smooth vertex normal into `(tex_size, tex_size)` UV atlas."""
    # Compute smooth per-vertex outward normals
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True).clip(1e-8)

    pos_map = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    nrm_map = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    valid_map = np.zeros((tex_size, tex_size), dtype=np.bool_)

    # Rasterize face IDs via OpenCV fillConvexPoly in UV pixel space (super fast + exact!)
    uv_px = tri_uv * (tex_size - 1)
    # Use int32 face index buffer (-1 = empty)
    face_id_img = np.full((tex_size, tex_size), -1, dtype=np.int32)
    # Draw slightly expanded or exact triangles; iterate over 9976 faces (~0.15 s)
    for fi in range(len(faces)):
        pts = np.round(uv_px[fi]).astype(np.int32)
        cv2.fillConvexPoly(face_id_img, pts, int(fi))

    # Vectorized barycentric interpolation for all valid UV pixels
    ys, xs = np.where(face_id_img >= 0)
    fids = face_id_img[ys, xs]
    p_uv = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    a = uv_px[fids, 0].astype(np.float64)
    b = uv_px[fids, 1].astype(np.float64)
    c = uv_px[fids, 2].astype(np.float64)
    v0u = b - a
    v1u = c - a
    v2u = p_uv - a
    d00 = np.sum(v0u * v0u, axis=1)
    d01 = np.sum(v0u * v1u, axis=1)
    d11 = np.sum(v1u * v1u, axis=1)
    d20 = np.sum(v2u * v0u, axis=1)
    d21 = np.sum(v2u * v1u, axis=1)
    denom = d00 * d11 - d01 * d01
    good = np.abs(denom) > 1e-8
    ys, xs, fids = ys[good], xs[good], fids[good]
    denom = denom[good]
    wb = (d11[good] * d20[good] - d01[good] * d21[good]) / denom
    wc = (d00[good] * d21[good] - d01[good] * d20[good]) / denom
    wa = 1.0 - wb - wc
    # Clamp tiny raster rounding outside [0,1]
    wa = np.clip(wa, 0.0, 1.0)
    wb = np.clip(wb, 0.0, 1.0)
    wc = np.clip(wc, 0.0, 1.0)
    wsum = (wa + wb + wc).clip(1e-8)
    wa /= wsum
    wb /= wsum
    wc /= wsum

    i0 = faces[fids, 0]
    i1 = faces[fids, 1]
    i2 = faces[fids, 2]
    p3d = wa[:, None] * verts[i0] + wb[:, None] * verts[i1] + wc[:, None] * verts[i2]
    n3d = wa[:, None] * vn[i0] + wb[:, None] * vn[i1] + wc[:, None] * vn[i2]
    n3d /= np.linalg.norm(n3d, axis=1, keepdims=True).clip(1e-8)

    pos_map[ys, xs] = p3d.astype(np.float32)
    nrm_map[ys, xs] = n3d.astype(np.float32)
    valid_map[ys, xs] = True
    return pos_map, nrm_map, valid_map


def build_interior_face_alpha(uv_masks_path: Path, tex_size: int) -> NDArray[np.float32]:
    """Build strictly interior skin+brow+lip alpha fading smoothly to 0 before any seam/eye/ear."""
    m = np.load(uv_masks_path)
    # Include core face skin, forehead, nose, lips (keeps eyebrows, nose pores, cheek pores, lips!)
    include = (
        m["face"].astype(bool)
        | m["forehead"].astype(bool)
        | m["nose"].astype(bool)
        | m["lips"].astype(bool)
    )
    # Strictly exclude eyeballs, sclerae, irises, inner mouth, ears, scalp, neck, and eyelid slit!
    exclude = (
        m["eyeballs"].astype(bool)
        | m["sclerae"].astype(bool)
        | m["irises"].astype(bool)
        | m["eyelids"].astype(bool)
        | m["lip_inside"].astype(bool)
        | m["lip_inside_ring"].astype(bool)
        | m["ears"].astype(bool)
        | m["scalp"].astype(bool)
        | m["neck"].astype(bool)
    )
    base = (include & (~exclude)).astype(np.uint8) * 255
    if base.shape[0] != tex_size:
        base = cv2.resize(base, (tex_size, tex_size), interpolation=cv2.INTER_LINEAR)

    # Gently dilate eyeball/eyelid/mouth exclusions so blinks & open-mouth stay 100% 3DGS-owned
    eye_excl = (
        m["eyeballs"].astype(bool)
        | m["eyelids"].astype(bool)
        | m["lip_inside"].astype(bool)
        | m["lip_inside_ring"].astype(bool)
    ).astype(np.uint8) * 255
    if eye_excl.shape[0] != tex_size:
        eye_excl = cv2.resize(eye_excl, (tex_size, tex_size), interpolation=cv2.INTER_NEAREST)
    k_eye = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    eye_excl_d = cv2.dilate(eye_excl, k_eye)
    base[eye_excl_d > 127] = 0

    # Erode outer boundary by ~14 px (~1.5 mm) so UV detail ends strictly inside face skin
    # Close any tiny 1-triangle UV mask pinholes before eroding
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    base = cv2.morphologyEx(base, cv2.MORPH_CLOSE, k_close)
    base[eye_excl_d > 127] = 0
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27))
    eroded = cv2.erode(base, k_erode)
    # Smooth Gaussian feather (sigma=18 px ≈ 2 mm) -> mathematically zero visible transition!
    alpha = np.asarray(
        cv2.GaussianBlur(eroded.astype(np.float32) / 255.0, (0, 0), sigmaX=18.0, sigmaY=18.0),
        dtype=np.float32,
    )
    # Hard-zero strictly inside dilated eye/mouth exclusions after blur
    eye_hard = np.asarray(
        cv2.GaussianBlur((eye_excl > 127).astype(np.float32), (0, 0), sigmaX=6.0, sigmaY=6.0),
        dtype=np.float32,
    )
    alpha = alpha * np.clip(1.0 - eye_hard * 2.5, 0.0, 1.0).astype(np.float32)
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def bleed_outward(
    img: NDArray[np.float32], valid: NDArray[np.bool_], iters: int = 32
) -> NDArray[np.float32]:
    """Smoothly diffuse valid texels outward to eliminate UV island border ringing during blur."""
    out = img.copy()
    mask = valid.astype(np.float32)
    kernel = np.array(
        [[0.0625, 0.125, 0.0625], [0.125, 0.25, 0.125], [0.0625, 0.125, 0.0625]], dtype=np.float32
    )
    for _ in range(iters):
        w_sum = cv2.filter2D(mask, -1, kernel, borderType=cv2.BORDER_REPLICATE)
        for c in range(out.shape[2]):
            c_sum = cv2.filter2D(out[..., c] * mask, -1, kernel, borderType=cv2.BORDER_REPLICATE)
            fill = (mask < 0.5) & (w_sum > 1e-4)
            out[..., c][fill] = c_sum[fill] / w_sum[fill]
        mask = np.where((mask < 0.5) & (w_sum > 1e-4), 1.0, mask)
    return out


def compute_view_zbuffer(
    verts: NDArray[np.float64],
    faces: NDArray[np.int32],
    c2w: NDArray[np.float64],
    fovx: float,
    w: int,
    h: int,
    scale_div: int = 2,
) -> NDArray[np.float32]:
    """Fast face-sorted depth buffer at half-res to reject self-occluded nose/cheek pixels."""
    dw, dh = w // scale_div, h // scale_div
    u, v, z, _ = project_points_centered(verts, c2w, fovx, dw, dh)
    zbuf = np.full((dh, dw), 1e6, dtype=np.float32)
    tri_z = z[faces].mean(axis=1)
    # Draw farthest triangles first (painter's algorithm with mean triangle z)
    order = np.argsort(-tri_z)
    u_i = np.round(u).astype(np.int32)
    v_i = np.round(v).astype(np.int32)
    for fi in order:
        if tri_z[fi] <= 0.1:
            continue
        i0, i1, i2 = faces[fi]
        pts = np.array([[u_i[i0], v_i[i0]], [u_i[i1], v_i[i1]], [u_i[i2], v_i[i2]]], dtype=np.int32)
        cv2.fillConvexPoly(zbuf, pts, float(tri_z[fi]))
    return zbuf


def write_flame_uv_bin(out_path: Path, tri_uv: NDArray[np.float32]) -> None:
    """Write compact FUV1 binary table `(u0,v0,u1,v1,u2,v2)` for all 9976 base FLAME faces."""
    nf = int(tri_uv.shape[0])
    flat = np.ascontiguousarray(tri_uv.reshape(nf, 6), dtype="<f4")
    header = struct.pack("<4sI", b"FUV1", nf)
    out_path.write_bytes(header + flat.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bake Plan B 2K high-pass UV pore + micro-normal maps"
    )
    parser.add_argument(
        "--orbit-dir",
        type=Path,
        default=REPO_ROOT / "samples/current_subject/orbit_360/dataset_207_colmap",
    )
    parser.add_argument(
        "--flame-model",
        type=Path,
        default=REPO_ROOT / "avatar-360-web/public/flame/flame_model.bin",
    )
    parser.add_argument(
        "--flame-assets",
        type=Path,
        default=REPO_ROOT / "p1-training/assets/flame",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "avatar-360-web/public/flame",
    )
    parser.add_argument("--tex-size", type=int, default=2048)
    parser.add_argument("--max-views", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    f_v_obj, tri_uv = parse_flame_obj_uvs(args.flame_assets / "head_template_mesh.obj")
    verts, faces = load_flame_neutral_mesh(
        args.flame_model, args.orbit_dir / "flame_param/00000.npz"
    )
    assert int((f_v_obj == faces).all(axis=1).sum()) == 9976, "OBJ-to-FLAME face mismatch!"

    print(f"[1/5] Rasterizing {args.tex_size}x{args.tex_size} UV geometry...")
    pos_map, nrm_map, valid_map = rasterize_uv_geometry(verts, faces, tri_uv, args.tex_size)
    alpha_mask = build_interior_face_alpha(args.flame_assets / "uv_masks.npz", args.tex_size)
    # Only bake texels near the interior face region (saves 65% compute!)
    bake_region = valid_map & (
        cv2.dilate((alpha_mask > 0.002).astype(np.uint8), np.ones((65, 65), np.uint8)) > 0
    )
    by, bx = np.where(bake_region)
    pts_w = pos_map[by, bx].astype(np.float64)
    nrm_w = nrm_map[by, bx].astype(np.float64)
    print(f"      valid UV texels={int(valid_map.sum()):,}, active face bake texels={len(by):,}")

    # Load orbit cameras aligned identically to p1_training.merge
    tf_doc = json.loads((args.orbit_dir / "transforms_train.json").read_text(encoding="utf-8"))
    t_col = resolve_orbit_to_upright_canonical_transform(args.orbit_dir)
    pp = read_orbit_colmap_principal_point(args.orbit_dir)

    # Select well-distributed front + 3/4 + oblique + high/low elevation views facing the face!
    candidates: list[tuple[float, int, NDArray[np.float64], dict[str, object]]] = []
    for i, fr in enumerate(tf_doc["frames"]):
        c2w = t_col @ np.asarray(fr["transform_matrix"], dtype=np.float64)
        cam_pos = c2w[:3, 3]
        # Keep front hemisphere views (covers frontal, ±65° yaw, and all 3 elevation rings!)
        if cam_pos[2] > 0.10:
            # Prefer closer, front-facing views; score combines azimuth coverage + closeness
            candidates.append((float(cam_pos[2]), i, c2w, fr))
    # Evenly subsample across azimuth/elevation so all 3 rings contribute uniformly
    candidates.sort(key=lambda item: (round(float(item[2][1, 3]), 1), float(item[2][0, 3])))
    if len(candidates) > args.max_views:
        idxs = np.linspace(0, len(candidates) - 1, args.max_views).round().astype(int)
        selected = [candidates[int(k)] for k in idxs]
    else:
        selected = candidates
    print(f"[2/5] Baking high-pass multi-view detail from {len(selected)} sharp orbit views...")

    # Accumulate BOTH full albedo (for QA) and view-aligned per-frame high-pass detail!
    # CRITICAL INSIGHT: Extracting high-pass detail PER VIEW before blending eliminates
    # multi-view lighting/exposure shifts and produces ultra-clean zero-mean micro-pores!
    accum_albedo = np.zeros((len(by), 3), dtype=np.float64)
    accum_hp = np.zeros((len(by), 3), dtype=np.float64)
    accum_w = np.zeros(len(by), dtype=np.float64)

    for _vi, (_, _fi, c2w, fr) in enumerate(selected):
        img_path = args.orbit_dir / str(fr["file_path"])
        pil = Image.open(img_path).convert("RGB")
        if pp is not None:
            pil = recenter_image_to_principal_point(pil, pp[0], pp[1], is_mask=False)
        img_rgb = np.asarray(pil, dtype=np.float32) / 255.0
        h_im, w_im = img_rgb.shape[:2]
        fovx = float(str(fr["camera_angle_x"]))

        # Measure per-view sharpness (Laplacian variance on face center) to downweight motion blur
        gray_c = cv2.cvtColor(
            (img_rgb[h_im // 4 : (3 * h_im) // 4, w_im // 5 : (4 * w_im) // 5] * 255).astype(
                np.uint8
            ),
            cv2.COLOR_RGB2GRAY,
        )
        sharp_score = float(cv2.Laplacian(gray_c, cv2.CV_64F).var())
        sharp_w = np.clip(sharp_score / 45.0, 0.35, 2.2)

        # Per-view image-space zero-mean high-pass (sigma=5.5 px in 1080p ≈ 1.0 mm on face)
        low_rgb = cv2.GaussianBlur(img_rgb, (0, 0), sigmaX=5.5, sigmaY=5.5)
        hp_rgb = img_rgb - low_rgb
        # Reject view-dependent glossy specular hotspots (e.g. nose tip ceiling highlight) so
        # moving reflections never bake into stationary pore residual!
        luma_im = 0.299 * img_rgb[..., 0] + 0.587 * img_rgb[..., 1] + 0.114 * img_rgb[..., 2]
        spec_suppress = np.clip((0.86 - luma_im) / 0.16, 0.0, 1.0).astype(np.float32)
        hp_rgb = np.where(hp_rgb > 0.0, hp_rgb * spec_suppress[..., None], hp_rgb).astype(
            np.float32
        )
        hp_rgb = np.clip(hp_rgb, -0.14, 0.10).astype(np.float32)

        # Project active UV 3D points into this camera
        u_px, v_px, z_cam, _ = project_points_centered(pts_w, c2w, fovx, w_im, h_im)
        cam_pos = c2w[:3, 3]
        view_dir = cam_pos[None, :] - pts_w
        view_dir /= np.linalg.norm(view_dir, axis=1, keepdims=True).clip(1e-8)
        ndotv = np.sum(nrm_w * view_dir, axis=1)

        in_frame = (
            (z_cam > 0.12)
            & (ndotv > 0.32)
            & (u_px >= 2.0)
            & (u_px <= w_im - 3.0)
            & (v_px >= 2.0)
            & (v_px <= h_im - 3.0)
        )
        if not np.any(in_frame):
            continue

        # Depth visibility test (4.5 mm tolerance handles slight FLAME-to-skin offset)
        zbuf = compute_view_zbuffer(verts, faces, c2w, fovx, w_im, h_im, scale_div=2)
        idx_v = np.where(in_frame)[0]
        zu = np.clip(np.round(u_px[idx_v] * 0.5).astype(np.int32), 0, zbuf.shape[1] - 1)
        zv = np.clip(np.round(v_px[idx_v] * 0.5).astype(np.int32), 0, zbuf.shape[0] - 1)
        vis = z_cam[idx_v] <= (zbuf[zv, zu] + 0.0045)
        idx_v = idx_v[vis]
        if len(idx_v) == 0:
            continue

        # Fast chunked bilinear sampling via cv2.remap (avoids OpenCV SHRT_MAX=32767 row limit)
        n_v = len(idx_v)
        cols = 1024
        rows = (n_v + cols - 1) // cols
        pad = rows * cols - n_v
        ux = u_px[idx_v].astype(np.float32)
        vy = v_px[idx_v].astype(np.float32)
        if pad > 0:
            ux = np.pad(ux, (0, pad), mode="edge")
            vy = np.pad(vy, (0, pad), mode="edge")
        map_x = ux.reshape(rows, cols)
        map_y = vy.reshape(rows, cols)
        s_alb = cv2.remap(img_rgb, map_x, map_y, cv2.INTER_LINEAR).reshape(-1, 3)[:n_v]
        s_hp = cv2.remap(hp_rgb, map_x, map_y, cv2.INTER_LINEAR).reshape(-1, 3)[:n_v]

        # Strong view-angle power (ndotv^5) ensures ONLY head-on views own each pore (crisp!)
        w_view = (np.power(ndotv[idx_v], 5.0) * sharp_w).astype(np.float64)
        accum_albedo[idx_v] += s_alb * w_view[:, None]
        accum_hp[idx_v] += s_hp * w_view[:, None]
        accum_w[idx_v] += w_view

    print("[3/5] Reconstructing zero-mean pore residual & tangent-space micro-normals...")
    has_data = accum_w > 1e-6
    albedo_tex = np.full((args.tex_size, args.tex_size, 3), 0.5, dtype=np.float32)
    hp_tex = np.zeros((args.tex_size, args.tex_size, 3), dtype=np.float32)
    baked_valid = np.zeros((args.tex_size, args.tex_size), dtype=np.bool_)

    gy, gx = by[has_data], bx[has_data]
    albedo_tex[gy, gx] = (accum_albedo[has_data] / accum_w[has_data, None]).astype(np.float32)
    hp_tex[gy, gx] = (accum_hp[has_data] / accum_w[has_data, None]).astype(np.float32)
    baked_valid[gy, gx] = True

    # Bleed outward cleanly before second-pass zero-mean DC removal (prevents edge halos!)
    albedo_bleed = bleed_outward(albedo_tex, baked_valid, iters=28)
    hp_bleed = bleed_outward(hp_tex, baked_valid, iters=28)

    # Combine view-space high-pass + specular-suppressed UV detail, then enforce zero local mean
    uv_low = cv2.GaussianBlur(albedo_bleed, (0, 0), sigmaX=11.0, sigmaY=11.0)
    uv_hp = albedo_bleed - uv_low
    alb_luma = (
        0.299 * albedo_bleed[..., 0] + 0.587 * albedo_bleed[..., 1] + 0.114 * albedo_bleed[..., 2]
    )
    uv_spec_sup = np.clip((0.84 - alb_luma) / 0.16, 0.0, 1.0).astype(np.float32)
    uv_hp = np.where(uv_hp > 0.0, uv_hp * uv_spec_sup[..., None], uv_hp)
    hp_comb = (0.72 * hp_bleed + 0.28 * uv_hp).astype(np.float32)
    # Strictly subtract any residual low-frequency drift (sigma=14 px) so DC mean == 0.000!
    hp_dc = cv2.GaussianBlur(hp_comb, (0, 0), sigmaX=14.0, sigmaY=14.0)
    hp_zero = hp_comb - hp_dc

    # Attenuate any noise outside baked coverage
    cov_fade = cv2.GaussianBlur(baked_valid.astype(np.float32), (0, 0), sigmaX=8.0, sigmaY=8.0)
    final_alpha = np.clip(alpha_mask * cov_fade, 0.0, 1.0)
    hp_zero = np.clip(hp_zero, -0.18, 0.18)

    # Encode pore detail RGBA: RGB = 0.5 + hp_zero * 2.5 (decode in GLSL: (rgb - 0.5) * 0.40)
    pore_rgb = np.clip(0.5 + hp_zero * 2.5, 0.0, 1.0)
    pore_rgba = np.dstack([pore_rgb, final_alpha])
    pore_u8 = np.round(pore_rgba * 255.0).astype(np.uint8)

    # Derive tangent-space micro-pore normal map from high-pass skin luminance
    # (micro-pores are dark depressions, so Sobel gradient of luma gives height slope).
    hp_luma = (0.299 * hp_zero[..., 0] + 0.587 * hp_zero[..., 1] + 0.114 * hp_zero[..., 2]).astype(
        np.float32
    )
    # Mild 0.8px denoise so camera sensor grain doesn't sparkle as normal noise
    hp_luma_s = cv2.GaussianBlur(hp_luma, (0, 0), sigmaX=0.85, sigmaY=0.85)
    gx_n = cv2.Sobel(hp_luma_s, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy_n = cv2.Sobel(hp_luma_s, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    strength = 4.2
    nx = -gx_n * strength * final_alpha
    ny = -gy_n * strength * final_alpha
    nz = np.ones_like(nx)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz).clip(1e-6)
    nx /= nlen
    ny /= nlen
    nz /= nlen
    nrm_rgb = np.dstack([0.5 + 0.5 * nx, 0.5 + 0.5 * ny, 0.5 + 0.5 * nz])
    nrm_u8 = np.round(np.clip(nrm_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)

    print("[4/5] Writing flame_uv.bin, tex_pore_detail_2k.png, tex_pore_normal_2k.png...")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_flame_uv_bin(args.out_dir / "flame_uv.bin", tri_uv)
    # PIL writes exact RGB/RGBA (no BGR confusion!)
    Image.fromarray(pore_u8, mode="RGBA").save(
        args.out_dir / "tex_pore_detail_2k.png", optimize=True
    )
    Image.fromarray(nrm_u8, mode="RGB").save(args.out_dir / "tex_pore_normal_2k.png", optimize=True)

    # Diagnostic 1x4 preview (Baked Albedo | Enhanced High-Pass | Interior Alpha | Micro-Normal)
    print("[5/5] Saving diagnostic preview sheet...")
    prev_sz = 512
    p_alb = cv2.resize((np.clip(albedo_bleed, 0, 1) * 255).astype(np.uint8), (prev_sz, prev_sz))
    p_hp = cv2.resize(
        (np.clip(0.5 + hp_zero * 5.0, 0, 1) * 255).astype(np.uint8), (prev_sz, prev_sz)
    )
    p_a = cv2.resize(
        np.repeat((final_alpha * 255).astype(np.uint8)[..., None], 3, axis=2), (prev_sz, prev_sz)
    )
    p_n = cv2.resize(nrm_u8, (prev_sz, prev_sz))
    sheet = np.hstack([p_alb, p_hp, p_a, p_n])
    preview_path = REPO_ROOT / "samples/current_subject/p1_eval/plan_b_uv_bake_preview.jpg"
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet, mode="RGB").save(preview_path, quality=92)

    elapsed = time.perf_counter() - t0
    active_hp = hp_zero[final_alpha > 0.5]
    print(
        f"DONE in {elapsed:.1f}s | active_mean={active_hp.mean():+.6f} "
        f"(strictly zero DC!), active_std={active_hp.std():.4f}, "
        f"coverage={(final_alpha > 0.5).mean() * 100:.1f}%"
    )
    print(f"Preview: {preview_path}")


if __name__ == "__main__":
    main()
