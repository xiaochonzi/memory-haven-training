"""Merge 210 static orbit views (Stage F) and VHAP-tracked dynamic takes into one GV dataset.

Output matches GaussianAvatars' ``DynamicNerf`` loader (triggered by ``canonical_flame_param.npz``):
- timestep 0 = static 210-view orbit; ``shape`` / ``static_offset`` come from the orbit fit.
- timesteps 1..N = dynamic frames from each take, aligned to the orbit world via per-take Umeyama
  similarity transform with FLAME root-joint pivot compensation ``(sR-I)@J0 + s(R@t) + t_align``.
- All images are composited over pure white (``255``) matching GV's ``--white_background`` loss.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy.spatial.transform import Rotation

from p1_training.assets import require_flame_assets
from p1_training.enums import JPEG_SAVE_QUALITY, WHITE_BG_VALUE, FlameTopologyConst
from p1_training.schemas import MergeManifest, P1PipelinePaths, TakeTimestepRange

UPRIGHT_WORLD_FRAME = "upright_flame"
UPRIGHT_CANONICAL_WORLD_FRAME = "upright_canonical_flame"
UPRIGHT_WORLD_FLIP: NDArray[np.float64] = np.diag([1.0, -1.0, -1.0, 1.0])


def convert_orbit_c2w_to_upright_world(
    transform_matrix: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Convert Stage-F orbit ``c2w`` (COLMAP world, OpenGL camera axes) to upright FLAME world.

    Stage F fitted FLAME ``00000.npz`` in upright coords (``+X`` right, ``+Y`` up, ``+Z`` front)
    while orbit cameras kept the COLMAP world frame (``+Y`` down, ``+Z`` back), making orbit views
    appear inverted above the FLAME head. Left-multiplying by ``diag(1,-1,-1,1)`` re-expresses all
    orbit cameras in the upright world used by FLAME and VHAP.
    Args:
        transform_matrix: 4x4 camera-to-world matrix as stored in transforms_train.json.

    Returns:
        Converted 4x4 camera-to-world matrix in the upright FLAME world.
    """
    mat = np.asarray(transform_matrix, dtype=np.float64)
    if mat.shape != (4, 4):
        msg = f"Expected 4x4 camera transform matrix, got {mat.shape}"
        raise ValueError(msg)
    return UPRIGHT_WORLD_FLIP @ mat


def resolve_orbit_to_upright_canonical_transform(orbit_dir: Path) -> NDArray[np.float64]:
    """Resolve the exact 4x4 rigid transform from raw COLMAP world to upright canonical FLAME world.

    Stage E canonicalizes ``avatar_360.ply`` and writes ``landmarks_3d_canonical_colmap`` into
    ``face_rois.json`` (applying both Yaw=0 rotation and neck centering), and Stage F fits
    ``flame_param/00000.npz`` in that upright canonical frame. When ``face_rois.json`` provides both
    ``landmarks_3d_colmap`` and ``landmarks_3d_canonical_colmap``, this solves the exact rigid
    Procrustes transform ``T`` mapping raw COLMAP world to upright canonical FLAME world; otherwise
    it falls back to ``UPRIGHT_WORLD_FLIP``.

    Args:
        orbit_dir: Stage A-F orbit dataset directory.

    Returns:
        4x4 rigid transformation matrix ``T_rawcol_to_upcan``.
    """
    roi_path = orbit_dir / "face_rois.json"
    if roi_path.is_file():
        doc = json.loads(roi_path.read_text(encoding="utf-8"))
        if (
            isinstance(doc, dict)
            and "landmarks_3d_colmap" in doc
            and "landmarks_3d_canonical_colmap" in doc
        ):
            lm_raw = np.asarray(doc["landmarks_3d_colmap"], dtype=np.float64)
            lm_can_col = np.asarray(doc["landmarks_3d_canonical_colmap"], dtype=np.float64)
            if lm_raw.shape == lm_can_col.shape and lm_raw.ndim == 2 and len(lm_raw) >= 3:
                lm_can_up = lm_can_col * np.array([1.0, -1.0, -1.0], dtype=np.float64)
                mu_s = lm_raw.mean(axis=0)
                mu_d = lm_can_up.mean(axis=0)
                u_mat, _, vt_mat = np.linalg.svd((lm_raw - mu_s).T @ (lm_can_up - mu_d))
                rot = vt_mat.T @ u_mat.T
                if float(np.linalg.det(rot)) < 0.0:
                    vt_mat[-1, :] *= -1.0
                    rot = vt_mat.T @ u_mat.T
                trans = mu_d - rot @ mu_s
                mat = np.eye(4, dtype=np.float64)
                mat[:3, :3] = rot
                mat[:3, 3] = trans
                return mat
    return UPRIGHT_WORLD_FLIP.copy()


def compute_umeyama_similarity(
    src_points: NDArray[np.float64],
    dst_points: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """Compute least-squares similarity ``(scale, R, t)`` mapping ``src_points`` to ``dst_points``.

    Args:
        src_points: Source 3D points of shape ``(N, 3)``.
        dst_points: Target 3D points of shape ``(N, 3)`` in correspondence with ``src_points``.

    Returns:
        Tuple ``(scale, rotation_matrix_3x3, translation_3)`` minimizing
        ``||scale * (src @ R.T) + t - dst||_2``.

    Raises:
        ValueError: If point arrays do not share shape ``(N, 3)`` with ``N >= 3``.
    """
    if src_points.shape != dst_points.shape or src_points.ndim != 2 or src_points.shape[1] != 3:
        msg = f"Expected matching (N, 3) arrays, got {src_points.shape} vs {dst_points.shape}"
        raise ValueError(msg)
    if len(src_points) < 3:
        msg = f"At least 3 points required for Umeyama alignment, got {len(src_points)}"
        raise ValueError(msg)

    mu_s = src_points.mean(axis=0)
    mu_d = dst_points.mean(axis=0)
    centered_s = src_points - mu_s
    centered_d = dst_points - mu_d

    cov = (centered_s.T @ centered_d) / float(len(src_points))
    u_mat, singular_vals, vt_mat = np.linalg.svd(cov)
    rot_mat = vt_mat.T @ u_mat.T
    if float(np.linalg.det(rot_mat)) < 0.0:
        vt_mat[-1, :] *= -1.0
        rot_mat = vt_mat.T @ u_mat.T

    var_s = float((centered_s * centered_s).sum() / float(len(src_points)))
    if var_s <= 1e-12:
        msg = "Degenerate source point cloud with zero variance"
        raise ValueError(msg)

    scale = float(singular_vals.sum() / var_s)
    trans = mu_d - scale * (rot_mat @ mu_s)
    return scale, rot_mat.astype(np.float64), trans.astype(np.float64)


def transform_flame_pose_to_orbit(
    *,
    rot_vec: NDArray[np.float64],
    trans_vec: NDArray[np.float64],
    c2w_mat: NDArray[np.float64],
    scale: float,
    rot_align: NDArray[np.float64],
    trans_align: NDArray[np.float64],
    root_joint_j0: NDArray[np.float64],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float64]]:
    """Transform one dynamic frame's FLAME global pose and camera c2w into the orbit world frame.

    Applies ``(sR - I) @ J0 + s(R @ t) + t_align`` to account for FLAME's root-joint pivot ``J0``.

    Args:
        rot_vec: Axis-angle global rotation ``(3,)`` in VHAP world.
        trans_vec: Global translation ``(3,)`` in VHAP world.
        c2w_mat: Camera-to-world matrix ``(4, 4)`` in VHAP world.
        scale: Umeyama similarity scale factor.
        rot_align: Umeyama rotation matrix ``(3, 3)``.
        trans_align: Umeyama translation ``(3,)``.
        root_joint_j0: FLAME root joint 3D coordinate ``(3,)`` at template rest pose.

    Returns:
        Tuple ``(new_rot_vec_f32, new_trans_vec_f32, new_c2w_4x4_f64)``.
    """
    composed_rot = rot_align @ Rotation.from_rotvec(rot_vec).as_matrix()
    new_rot = Rotation.from_matrix(composed_rot).as_rotvec().astype(np.float32)
    new_trans = (
        (scale * rot_align - np.eye(3, dtype=np.float64)) @ root_joint_j0
        + scale * (rot_align @ trans_vec)
        + trans_align
    ).astype(np.float32)

    new_c2w = np.eye(4, dtype=np.float64)
    new_c2w[:3, :3] = rot_align @ c2w_mat[:3, :3]
    new_c2w[:3, 3] = scale * (rot_align @ c2w_mat[:3, 3]) + trans_align
    return new_rot, new_trans, new_c2w


def composite_over_white(image: Image.Image, mask_path: Path | None = None) -> Image.Image:
    """Composite an RGBA or RGB+mask image cleanly over pure white background.

    Args:
        image: Input PIL image (RGBA or RGB).
        mask_path: Optional grayscale foreground mask image path when ``image`` is RGB.

    Returns:
        RGB PIL image composited onto ``(255, 255, 255)``.
    """
    if image.mode == "RGBA":
        rgba = np.asarray(image, dtype=np.float32)
        alpha = rgba[..., 3:4] / WHITE_BG_VALUE
        rgb = rgba[..., :3] * alpha + WHITE_BG_VALUE * (1.0 - alpha)
        return Image.fromarray(np.clip(rgb, 0.0, WHITE_BG_VALUE).astype(np.uint8), mode="RGB")

    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    if mask_path is not None and mask_path.is_file():
        mask_img = Image.open(mask_path).convert("L")
        if mask_img.size != image.size:
            mask_img = mask_img.resize(image.size, Image.Resampling.BILINEAR)
        alpha = np.asarray(mask_img, dtype=np.float32)[..., None] / WHITE_BG_VALUE
        rgb = rgb * alpha + WHITE_BG_VALUE * (1.0 - alpha)
    return Image.fromarray(np.clip(rgb, 0.0, WHITE_BG_VALUE).astype(np.uint8), mode="RGB")


def merge_orbit_and_dynamic_takes(
    paths: P1PipelinePaths,
    takes: list[str],
    orbit_transforms_filename: str = "transforms_train.json",
) -> MergeManifest:
    """Build the merged GaussianAvatars ``DynamicNerf`` dataset under ``paths.merged_dir``.

    Args:
        paths: Resolved pipeline paths (uses ``orbit_dir``, ``vhap_export_dir``, ``merged_dir``).
        takes: Ordered list of dynamic take names already exported under ``paths.vhap_export_dir``.
        orbit_transforms_filename: Orbit transforms JSON filename inside ``paths.orbit_dir``.

    Returns:
        ``MergeManifest`` written to ``paths.merged_dir / "merge_manifest.json"``.

    Raises:
        FileNotFoundError: If orbit assets, FLAME-2023 assets, or any take export is missing.
        ValueError: If ``takes`` is empty.
    """
    if not takes:
        msg = "At least one dynamic take is required for merging"
        raise ValueError(msg)
    require_flame_assets(paths.flame_assets_dir)

    import torch

    from vhap.model.flame import FlameHead

    out_dir = paths.merged_dir
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "fg_masks").mkdir(parents=True, exist_ok=True)
    (out_dir / "flame_param").mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    flame_head = (
        FlameHead(
            int(FlameTopologyConst.NUM_SHAPE_PARAMS),
            int(FlameTopologyConst.NUM_EXPR_PARAMS),
            add_teeth=True,
        )
        .to(device)
        .eval()
    )
    root_joint_j0 = cast(
        NDArray[np.float64],
        (flame_head.J_regressor @ flame_head.v_template)[0]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float64),
    )

    def _eval_verts(
        shape: NDArray[np.float32],
        expr: NDArray[np.float32],
        rot: NDArray[np.float32],
        neck: NDArray[np.float32],
        jaw: NDArray[np.float32],
        eyes: NDArray[np.float32],
        trans: NDArray[np.float32],
    ) -> NDArray[np.float64]:
        def _t(arr: NDArray[np.float32]) -> torch.Tensor:
            return torch.from_numpy(np.asarray(arr, dtype=np.float32)).to(device)[None]

        with torch.no_grad():
            res = flame_head(
                _t(shape),
                _t(expr),
                _t(rot),
                _t(neck),
                _t(jaw),
                _t(eyes),
                _t(trans),
                zero_centered_at_root_node=False,
                return_landmarks=False,
                return_verts_cano=False,
            )
        verts_tensor = res[0] if isinstance(res, (tuple, list)) else res
        return cast(
            NDArray[np.float64],
            verts_tensor[0].detach().cpu().numpy().astype(np.float64),
        )

    orbit_fp_path = _locate_orbit_flame_param(paths.orbit_dir)
    orbit_fp = np.load(orbit_fp_path)
    shape_orbit = np.asarray(orbit_fp["shape"], dtype=np.float32)
    static_offset_orbit = np.asarray(orbit_fp["static_offset"], dtype=np.float32)
    np.savez(
        out_dir / "flame_param" / "00000.npz",
        **{k: orbit_fp[k] for k in orbit_fp.files},
    )
    verts_orbit = _eval_verts(
        shape_orbit,
        np.asarray(orbit_fp["expr"][0], dtype=np.float32),
        np.asarray(orbit_fp["rotation"][0], dtype=np.float32),
        np.asarray(orbit_fp["neck_pose"][0], dtype=np.float32),
        np.asarray(orbit_fp["jaw_pose"][0], dtype=np.float32),
        np.asarray(orbit_fp["eyes_pose"][0], dtype=np.float32),
        np.asarray(orbit_fp["translation"][0], dtype=np.float32),
    )

    orbit_tf_path = paths.orbit_dir / orbit_transforms_filename
    if not orbit_tf_path.is_file():
        msg = f"Orbit transforms file not found: {orbit_tf_path}"
        raise FileNotFoundError(msg)
    orbit_doc = json.loads(orbit_tf_path.read_text(encoding="utf-8"))
    orbit_raw_frames: list[dict[str, object]] = list(orbit_doc["frames"])
    orbit_world_frame = str(orbit_doc.get("world_frame", "colmap_legacy"))
    t_col_to_upcan = resolve_orbit_to_upright_canonical_transform(paths.orbit_dir)

    merged_frames: list[dict[str, object]] = []
    for idx, frame in enumerate(orbit_raw_frames):
        rel_img = str(frame["file_path"])
        img_path = paths.orbit_dir / rel_img
        mask_path = _resolve_orbit_mask_path(paths.orbit_dir, frame, rel_img)
        src_pil = Image.open(img_path)
        composited = composite_over_white(src_pil, mask_path)
        out_img_name = f"orbit_{idx:04d}.jpg"
        composited.save(out_dir / "images" / out_img_name, quality=JPEG_SAVE_QUALITY)

        new_frame = dict(frame)
        new_frame["file_path"] = f"images/{out_img_name}"
        new_frame["flame_param_path"] = "flame_param/00000.npz"
        new_frame["timestep_index"] = 0
        raw_c2w = np.asarray(frame["transform_matrix"], dtype=np.float64)
        if orbit_world_frame == UPRIGHT_CANONICAL_WORLD_FRAME:
            canon_c2w = raw_c2w
        elif orbit_world_frame == UPRIGHT_WORLD_FRAME:
            canon_c2w = t_col_to_upcan @ (UPRIGHT_WORLD_FLIP @ raw_c2w)
        else:
            canon_c2w = t_col_to_upcan @ raw_c2w
        new_frame["transform_matrix"] = canon_c2w.tolist()

        out_mask_name = f"orbit_{idx:04d}.png"
        if mask_path is not None and mask_path.is_file():
            shutil.copy2(mask_path, out_dir / "fg_masks" / out_mask_name)
            new_frame["fg_mask_path"] = f"fg_masks/{out_mask_name}"
        elif src_pil.mode == "RGBA":
            src_pil.getchannel("A").save(out_dir / "fg_masks" / out_mask_name)
            new_frame["fg_mask_path"] = f"fg_masks/{out_mask_name}"
        else:
            new_frame.pop("fg_mask_path", None)
        merged_frames.append(new_frame)

    orbit_frame_count = len(merged_frames)
    timestep_cursor = 1
    take_ranges: list[TakeTimestepRange] = []

    for take in takes:
        take_export_dir = paths.vhap_export_dir / take
        transforms_path = take_export_dir / "transforms.json"
        if not transforms_path.is_file():
            msg = f"VHAP export transforms.json missing for {take}: {transforms_path}"
            raise FileNotFoundError(msg)
        take_doc = json.loads(transforms_path.read_text(encoding="utf-8"))
        take_frames: list[dict[str, object]] = list(take_doc["frames"])
        if not take_frames:
            continue

        fp0 = np.load(take_export_dir / "flame_param" / "00000.npz")
        verts_take0 = _eval_verts(
            np.asarray(fp0["shape"], dtype=np.float32),
            np.asarray(fp0["expr"][0], dtype=np.float32),
            np.asarray(fp0["rotation"][0], dtype=np.float32),
            np.asarray(fp0["neck_pose"][0], dtype=np.float32),
            np.asarray(fp0["jaw_pose"][0], dtype=np.float32),
            np.asarray(fp0["eyes_pose"][0], dtype=np.float32),
            np.asarray(fp0["translation"][0], dtype=np.float32),
        )
        scale, rot_align, trans_align = compute_umeyama_similarity(verts_take0, verts_orbit)

        start_ts = timestep_cursor
        for frame in take_frames:
            fp = np.load(take_export_dir / str(frame["flame_param_path"]))
            c2w = np.asarray(frame["transform_matrix"], dtype=np.float64)
            new_rot, new_trans, new_c2w = transform_flame_pose_to_orbit(
                rot_vec=np.asarray(fp["rotation"][0], dtype=np.float64),
                trans_vec=np.asarray(fp["translation"][0], dtype=np.float64),
                c2w_mat=c2w,
                scale=scale,
                rot_align=rot_align,
                trans_align=trans_align,
                root_joint_j0=root_joint_j0,
            )
            np.savez(
                out_dir / "flame_param" / f"{timestep_cursor:05d}.npz",
                translation=new_trans[None],
                rotation=new_rot[None],
                neck_pose=np.asarray(fp["neck_pose"], dtype=np.float32),
                jaw_pose=np.asarray(fp["jaw_pose"], dtype=np.float32),
                eyes_pose=np.asarray(fp["eyes_pose"], dtype=np.float32),
                shape=shape_orbit,
                expr=np.asarray(fp["expr"], dtype=np.float32),
                static_offset=static_offset_orbit,
            )

            img_src = Image.open(take_export_dir / str(frame["file_path"])).convert("RGB")
            out_img_name = f"dyn_{timestep_cursor:05d}.jpg"
            img_src.save(out_dir / "images" / out_img_name, quality=JPEG_SAVE_QUALITY)

            copied_keys = (
                "camera_index",
                "camera_id",
                "w",
                "h",
                "camera_angle_x",
                "fl_x",
                "fl_y",
                "cx",
                "cy",
            )
            new_frame = {k: frame[k] for k in copied_keys if k in frame}
            new_frame["file_path"] = f"images/{out_img_name}"
            new_frame["flame_param_path"] = f"flame_param/{timestep_cursor:05d}.npz"
            new_frame["timestep_index"] = timestep_cursor
            new_frame["transform_matrix"] = new_c2w.tolist()
            if "fg_mask_path" in frame:
                dyn_mask_src = take_export_dir / str(frame["fg_mask_path"])
                if dyn_mask_src.is_file():
                    dyn_mask_name = f"dyn_{timestep_cursor:05d}.png"
                    shutil.copy2(dyn_mask_src, out_dir / "fg_masks" / dyn_mask_name)
                    new_frame["fg_mask_path"] = f"fg_masks/{dyn_mask_name}"
            merged_frames.append(new_frame)
            timestep_cursor += 1

        take_ranges.append(
            TakeTimestepRange(
                take_name=take,
                start_timestep=start_ts,
                end_timestep=timestep_cursor - 1,
                alignment_scale=round(scale, 6),
                alignment_translation=[round(float(v), 6) for v in trans_align.tolist()],
            )
        )

    (out_dir / "transforms_train.json").write_text(
        json.dumps({"world_frame": UPRIGHT_CANONICAL_WORLD_FRAME, "frames": merged_frames}),
        encoding="utf-8",
    )
    (out_dir / "transforms_val.json").write_text(json.dumps({"frames": []}), encoding="utf-8")
    (out_dir / "transforms_test.json").write_text(json.dumps({"frames": []}), encoding="utf-8")

    canonical_src = paths.vhap_export_dir / takes[0] / "canonical_flame_param.npz"
    if not canonical_src.is_file():
        msg = f"canonical_flame_param.npz not found in first take export: {canonical_src}"
        raise FileNotFoundError(msg)
    shutil.copy2(canonical_src, out_dir / "canonical_flame_param.npz")

    manifest = MergeManifest(
        total_frames=len(merged_frames),
        orbit_frames=orbit_frame_count,
        total_timesteps=timestep_cursor,
        takes=take_ranges,
    )
    (out_dir / "merge_manifest.json").write_text(
        manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def _locate_orbit_flame_param(orbit_dir: Path) -> Path:
    """Locate Stage F orbit ``flame_param/00000.npz`` (supports nested archive extract layouts)."""
    direct = orbit_dir / "flame_param" / "00000.npz"
    if direct.is_file():
        return direct
    nested = sorted((orbit_dir / "flame_param").rglob("00000.npz"))
    if nested:
        return nested[0]
    msg = f"Orbit FLAME fit 00000.npz not found under {orbit_dir / 'flame_param'}"
    raise FileNotFoundError(msg)


def _resolve_orbit_mask_path(
    orbit_dir: Path,
    frame: dict[str, object],
    rel_img: str,
) -> Path | None:
    """Resolve optional foreground mask path for an orbit frame."""
    if "fg_mask_path" in frame:
        cand = orbit_dir / str(frame["fg_mask_path"])
        if cand.is_file():
            return cand
    stem = Path(rel_img).stem
    fallback = orbit_dir / "masks" / f"mask_{stem.split('_')[-1]}.png"
    return fallback if fallback.is_file() else None
