"""Coarse-to-fine monocular FLAME tracking with 70-point pupil gaze & articulation gate.

Works reliably on ANY arbitrary input video:
1. EXIF/rotation-normalized upright frame extraction + RVM foreground alpha matting.
2. Subpixel 2D iris/pupil centroid augmentation (68 STAR -> 70 landmarks matching FLAME pupils
   ``68`` right eye and ``69`` left eye, gated by Eye-Aspect-Ratio blink confidence).
3. Two-stage coarse-to-fine VHAP optimization:
   - Stage 1: Per-frame 70-point ``lmk_sequential_tracking`` with speech-articulation inner-lip
     (``4.5x``), outer-lip (``2.5x``), and pupil-gaze (``6.0x``) priority weights.
   - Stage 2: 540p dense photometric ``rgb_sequential_tracking`` + ``rgb_global_tracking`` refining
     vermilion lip boundaries, oral aperture, eyelid height, and ``static_offset``.
4. Automatic kinematic articulation verification gate (``verify_tracked_sequence_articulation``)
   validating 3D FLAME lip opening dynamic range and Pearson correlation against 2D inner-lip
   landmarks before 3DGS training is allowed to proceed.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from p1_training.alpha import generate_alpha_maps
from p1_training.assets import require_flame_assets
from p1_training.enums import (
    PHOTOMETRIC_SCALE_FACTOR,
    PYTORCH_CUDA_ALLOC_CONF_VALUE,
    FlameTopologyConst,
    TrackingConst,
)
from p1_training.flame_topology import LIP_INSIDE_RING_LOWER_VIDS, LIP_INSIDE_RING_UPPER_VIDS
from p1_training.schemas import P1PipelinePaths, SequenceArticulationReport, TrackingConfig

RIGHT_EYE_CONTOUR_IDX: tuple[int, ...] = (36, 37, 38, 39, 40, 41)
LEFT_EYE_CONTOUR_IDX: tuple[int, ...] = (42, 43, 44, 45, 46, 47)
EAR_BLINK_FLOOR: float = 0.14
EAR_FULL_OPEN: float = 0.21
MIN_DYNAMIC_2D_OPEN_RANGE: float = 0.045
MIN_TRACKED_3D_OPEN_RANGE_MM: float = 5.5
MIN_TRACKED_2D_3D_CORR: float = 0.55


def extract_video_frames(video_path: Path, images_dir: Path, fps: int) -> int:
    """Extract auto-oriented upright frames from ``video_path`` at ``fps`` into ``images_dir``."""
    if not video_path.is_file():
        msg = f"Input video not found: {video_path}"
        raise FileNotFoundError(msg)
    images_dir.mkdir(parents=True, exist_ok=True)
    existing = list(images_dir.glob("*.jpg"))
    if existing:
        return len(existing)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vf",
            f"fps={fps}",
            "-q:v",
            "2",
            "-start_number",
            "0",
            str(images_dir / "%06d.jpg"),
        ],
        check=True,
    )
    return len(list(images_dir.glob("*.jpg")))


def _detect_single_eye_pupil(
    rgb_u8: NDArray[np.uint8],
    eye_pts6: NDArray[np.float64],
) -> tuple[float, float, float]:
    """Detect subpixel dark iris/pupil centroid ``(u, v, conf)`` inside a 6-point eye polygon."""
    if np.any(eye_pts6 < 0.0):
        return -1.0, -1.0, 0.0

    w_eye = float(np.linalg.norm(eye_pts6[3] - eye_pts6[0]))
    if w_eye < 6.0:
        return -1.0, -1.0, 0.0
    h_eye = 0.5 * (
        float(np.linalg.norm(eye_pts6[1] - eye_pts6[5]))
        + float(np.linalg.norm(eye_pts6[2] - eye_pts6[4]))
    )
    ear = h_eye / w_eye
    conf = float(np.clip((ear - EAR_BLINK_FLOOR) / (EAR_FULL_OPEN - EAR_BLINK_FLOOR), 0.0, 1.0))
    geom_cx = float(np.mean(eye_pts6[:, 0]))
    geom_cy = float(np.mean(eye_pts6[:, 1]))
    if conf <= 0.02:
        return geom_cx, geom_cy, 0.0

    img_h, img_w = rgb_u8.shape[:2]
    x0 = max(0, int(math.floor(float(np.min(eye_pts6[:, 0])))) - 2)
    y0 = max(0, int(math.floor(float(np.min(eye_pts6[:, 1])))) - 2)
    x1 = min(img_w, int(math.ceil(float(np.max(eye_pts6[:, 0])))) + 3)
    y1 = min(img_h, int(math.ceil(float(np.max(eye_pts6[:, 1])))) + 3)
    if x1 - x0 < 6 or y1 - y0 < 4:
        return geom_cx, geom_cy, 0.0

    # Shift upper eyelid points (indices 1, 2) downward by 16% of h_eye to exclude dark eyelashes
    poly_local = eye_pts6.copy()
    poly_local[:, 0] -= float(x0)
    poly_local[:, 1] -= float(y0)
    poly_local[1, 1] += 0.16 * h_eye
    poly_local[2, 1] += 0.16 * h_eye

    mask_pil = Image.new("L", (x1 - x0, y1 - y0), 0)
    ImageDraw.Draw(mask_pil).polygon(
        [(float(px), float(py)) for px, py in poly_local],
        fill=255,
    )
    mask_arr = np.asarray(mask_pil, dtype=np.uint8) > 127
    if int(np.sum(mask_arr)) < 9:
        return geom_cx, geom_cy, 0.0

    crop = rgb_u8[y0:y1, x0:x1].astype(np.float64)
    luma = 0.299 * crop[..., 0] + 0.587 * crop[..., 1] + 0.114 * crop[..., 2]
    vals = luma[mask_arr]
    # Reject bright specular catchlight pixels above 85th percentile
    p85 = float(np.percentile(vals, 85.0))
    non_glare = mask_arr & (luma <= p85 + 1e-6)
    ng_vals = luma[non_glare] if int(np.sum(non_glare)) >= 8 else vals
    p38 = float(np.percentile(ng_vals, 38.0))
    p50 = float(np.percentile(ng_vals, 50.0))

    dark_mask = mask_arr & (luma <= p38 + 1e-6)
    ys_loc, xs_loc = np.where(dark_mask)
    if len(xs_loc) < 4:
        return geom_cx, geom_cy, 0.25 * conf

    weights = np.maximum(p50 - luma[ys_loc, xs_loc] + 4.0, 1.0)
    w_sum = float(np.sum(weights))
    pu = float(x0) + float(np.sum(xs_loc.astype(np.float64) * weights) / w_sum)
    pv = float(y0) + float(np.sum(ys_loc.astype(np.float64) * weights) / w_sum)

    # Bound pupil offset within physiological palpebral excursion
    pu = float(np.clip(pu, geom_cx - 0.34 * w_eye, geom_cx + 0.34 * w_eye))
    pv = float(np.clip(pv, geom_cy - 0.40 * max(h_eye, 2.0), geom_cy + 0.42 * max(h_eye, 2.0)))
    return pu, pv, conf


def detect_2d_pupil_landmarks(
    rgb_u8: NDArray[np.uint8],
    lmk68: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Detect FLAME pupil landmarks 68 (right eye 36..41) and 69 (left eye 42..47)."""
    pts = np.asarray(lmk68, dtype=np.float64)
    if len(pts) < 68 or np.any(pts[:68, :2] == -1.0):
        return np.array([[-1.0, -1.0, 0.0], [-1.0, -1.0, 0.0]], dtype=np.float32)

    ru, rv, rc = _detect_single_eye_pupil(rgb_u8, pts[list(RIGHT_EYE_CONTOUR_IDX), :2])
    lu, lv, lc = _detect_single_eye_pupil(rgb_u8, pts[list(LEFT_EYE_CONTOUR_IDX), :2])
    return np.array([[ru, rv, rc], [lu, lv, lc]], dtype=np.float32)


def _resolve_star_landmark_npz(sequence_dir: Path) -> Path | None:
    """Locate ``landmark2d/STAR.npz`` (monocular VHAP) or ``landmark2d/STAR/0.npz``."""
    for cand in (
        sequence_dir / "landmark2d" / "STAR.npz",
        sequence_dir / "landmark2d" / "STAR" / "0.npz",
    ):
        if cand.is_file():
            return cand
    return None


def augment_star_landmarks_with_pupils(sequence_dir: Path) -> int:
    """Augment STAR landmark archive in ``sequence_dir`` from 68 to 70 landmarks."""
    star_npz = _resolve_star_landmark_npz(sequence_dir)
    images_dir = sequence_dir / "images"
    if star_npz is None or not images_dir.is_dir():
        return 0

    with np.load(star_npz) as data:
        lmk_all = np.asarray(data["face_landmark_2d"], dtype=np.float32)
        extra: dict[str, NDArray[np.generic]] = {
            k: np.asarray(data[k]) for k in data.files if k != "face_landmark_2d"
        }

    img_files = sorted(images_dir.glob("*.jpg"))
    n_frames = len(lmk_all)
    if len(img_files) != n_frames or n_frames == 0:
        return 0

    is_normalized = bool(float(np.max(lmk_all[:, :68, :2])) <= 2.0)
    out70 = np.zeros((n_frames, 70, 3), dtype=np.float32)
    out70[:, :68, :] = lmk_all[:, :68, :]
    valid_count = 0
    for idx, img_path in enumerate(img_files):
        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        img_h, img_w = rgb.shape[:2]
        lmk68_px = out70[idx, :68, :].copy()
        if is_normalized:
            lmk68_px[:, 0] = np.where(lmk68_px[:, 0] >= 0.0, lmk68_px[:, 0] * float(img_w), -1.0)
            lmk68_px[:, 1] = np.where(lmk68_px[:, 1] >= 0.0, lmk68_px[:, 1] * float(img_h), -1.0)
        pupils = detect_2d_pupil_landmarks(rgb, lmk68_px)
        if is_normalized and np.all(pupils[:, :2] >= 0.0):
            pupils[:, 0] /= float(img_w)
            pupils[:, 1] /= float(img_h)
        out70[idx, 68:70, :] = pupils
        if float(pupils[:, 2].mean()) > 0.25:
            valid_count += 1

    payload: dict[str, NDArray[np.generic]] = {"face_landmark_2d": out70, **extra}
    np.savez(star_npz, **payload)  # type: ignore[arg-type]
    return valid_count


def _select_latest_tracked_npz(run_dir: Path) -> Path:
    """Return the final saved ``tracked_flame_params_*.npz`` inside a VHAP timestamped folder."""
    candidates = sorted(
        run_dir.glob("tracked_flame_params*.npz"),
        key=lambda p: (
            int(p.stem.split("_")[-1]) if p.stem.split("_")[-1].isdigit() else -1,
            p.name,
        ),
    )
    if not candidates:
        msg = f"No tracked_flame_params*.npz found in {run_dir}"
        raise FileNotFoundError(msg)
    return candidates[-1]


def verify_tracked_sequence_articulation(
    take_name: str,
    paths: P1PipelinePaths,
    out_run_dir: Path,
) -> SequenceArticulationReport:
    """Validate 3D FLAME speech lip articulation & pupil gaze coverage against 2D landmarks."""
    npz_path = _select_latest_tracked_npz(out_run_dir)
    star_npz = _resolve_star_landmark_npz(paths.vhap_data_dir / take_name)

    with np.load(npz_path) as tracked:
        jaw_arr = np.asarray(tracked["jaw_pose"], dtype=np.float32)
        expr_arr = np.asarray(tracked["expr"], dtype=np.float32)
        shape_arr = np.asarray(tracked["shape"], dtype=np.float32).reshape(-1)
        soff_arr = (
            np.asarray(tracked["static_offset"], dtype=np.float32)
            if "static_offset" in tracked
            else None
        )

    n_frames = int(len(jaw_arr))
    lmk_open_norm = np.zeros(n_frames, dtype=np.float64)
    pupil_valid_ratio = 0.0
    if star_npz is not None and star_npz.is_file():
        with np.load(star_npz) as lmk_data:
            lmk_all = np.asarray(lmk_data["face_landmark_2d"], dtype=np.float64)
        n_cmp = min(n_frames, len(lmk_all))
        eye_span = np.maximum(
            np.linalg.norm(lmk_all[:n_cmp, 45, :2] - lmk_all[:n_cmp, 36, :2], axis=1),
            1e-4,
        )
        up_in = lmk_all[:n_cmp, [61, 62, 63], 1].mean(axis=1)
        lo_in = lmk_all[:n_cmp, [67, 66, 65], 1].mean(axis=1)
        valid_2d = (lmk_all[:n_cmp, 62, 0] >= 0.0) & (lmk_all[:n_cmp, 66, 0] >= 0.0)
        lmk_open_norm[:n_cmp] = np.where(valid_2d, np.maximum(lo_in - up_in, 0.0) / eye_span, 0.0)
        if lmk_all.shape[1] >= 70:
            pupil_valid_ratio = float(np.mean(lmk_all[:n_cmp, 68:70, 2].mean(axis=1) > 0.25))

    # Evaluate true 3D FLAME inner-lip vertical opening in millimeters when torch is present
    open_3d_mm: NDArray[np.float64]
    try:
        import torch

        from vhap.model.flame import FlameHead

        os.environ["P1_FLAME_ASSETS_DIR"] = str(paths.flame_assets_dir)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        fh = (
            FlameHead(
                int(FlameTopologyConst.NUM_SHAPE_PARAMS),
                int(FlameTopologyConst.NUM_EXPR_PARAMS),
                add_teeth=True,
            )
            .to(dev)
            .eval()
        )
        n_shape = int(FlameTopologyConst.NUM_SHAPE_PARAMS)
        n_expr = int(FlameTopologyConst.NUM_EXPR_PARAMS)
        zeros_3 = torch.zeros((n_frames, 3), dtype=torch.float32, device=dev)
        zeros_6 = torch.zeros((n_frames, 6), dtype=torch.float32, device=dev)
        soff_t: torch.Tensor | None = None
        if soff_arr is not None:
            nv = int(fh.v_template.shape[0])
            s_pad = np.zeros((1, nv, 3), dtype=np.float32)
            s_src = soff_arr[0] if soff_arr.ndim == 3 else soff_arr
            n_copy = min(nv, len(s_src))
            s_pad[0, :n_copy] = s_src[:n_copy]
            soff_t = torch.from_numpy(s_pad).to(dev)
        with torch.no_grad():
            verts = fh(
                torch.from_numpy(shape_arr[:n_shape]).to(dev)[None, :].expand(n_frames, -1),
                torch.from_numpy(expr_arr[:, :n_expr]).to(dev),
                zeros_3,
                zeros_3,
                torch.from_numpy(jaw_arr).to(dev),
                zeros_6,
                zeros_3,
                zero_centered_at_root_node=False,
                return_landmarks=False,
                return_verts_cano=False,
                static_offset=soff_t,
            )
        verts_np = cast(NDArray[np.float64], verts.detach().cpu().numpy().astype(np.float64))
        up_3d = verts_np[:, list(LIP_INSIDE_RING_UPPER_VIDS)[4:11], 1].mean(axis=1)
        lo_3d = verts_np[:, list(LIP_INSIDE_RING_LOWER_VIDS)[4:11], 1].mean(axis=1)
        open_3d_mm = np.maximum(up_3d - lo_3d, 0.0) * 1000.0
    except ImportError:
        # Lightweight CPU unit-test fallback (approx 110 mm lever arm at incisors)
        open_3d_mm = np.maximum(jaw_arr[:, 0].astype(np.float64), 0.0) * 110.0

    r_2d = float(np.percentile(lmk_open_norm, 95.0) - np.percentile(lmk_open_norm, 5.0))
    r_3d = float(np.percentile(open_3d_mm, 95.0) - np.percentile(open_3d_mm, 5.0))
    max_3d = float(np.max(open_3d_mm)) if len(open_3d_mm) > 0 else 0.0
    max_jaw = float(np.max(jaw_arr[:, 0])) if len(jaw_arr) > 0 else 0.0

    if np.std(lmk_open_norm) > 1e-5 and np.std(open_3d_mm) > 1e-5:
        corr = float(np.corrcoef(lmk_open_norm, open_3d_mm)[0, 1])
    else:
        corr = 1.0

    report = SequenceArticulationReport(
        take_name=take_name,
        num_frames=n_frames,
        lmk2d_open_range_norm=round(r_2d, 5),
        flame3d_open_max_mm=round(max_3d, 3),
        flame3d_open_range_mm=round(r_3d, 3),
        jaw_pose_max_rad=round(max_jaw, 5),
        lip_open_correlation=round(float(np.clip(corr, -1.0, 1.0)), 4),
        pupil_valid_ratio=round(pupil_valid_ratio, 4),
    )
    (out_run_dir / "articulation_report.json").write_text(
        report.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[TrackGate] {take_name}: max_open={report.flame3d_open_max_mm:.1f}mm, "
        f"p95_p05={report.flame3d_open_range_mm:.1f}mm, max_jaw={report.jaw_pose_max_rad:.4f}rad, "
        f"corr_2d_3d={report.lip_open_correlation:.3f}, pupil_valid={report.pupil_valid_ratio:.2%}"
    )

    if r_2d >= MIN_DYNAMIC_2D_OPEN_RANGE and (
        r_3d < MIN_TRACKED_3D_OPEN_RANGE_MM or corr < MIN_TRACKED_2D_3D_CORR
    ):
        msg = (
            f"Kinematic tracking quality gate failed for {take_name}: "
            f"2D mouth dynamic range={r_2d:.4f}, but tracked 3D lip range={r_3d:.2f}mm "
            f"(min {MIN_TRACKED_3D_OPEN_RANGE_MM}mm) and corr={corr:.3f} "
            f"(min {MIN_TRACKED_2D_3D_CORR}). Refusing to train 3DGS on frozen-mouth tracks."
        )
        raise RuntimeError(msg)

    return report


def run_vhap_tracking(
    take_name: str,
    paths: P1PipelinePaths,
    config: TrackingConfig | None = None,
) -> Path:
    """Extract frames, run RVM alpha, run coarse-to-fine VHAP tracking, and verify kinematics."""
    cfg = config or TrackingConfig()
    require_flame_assets(paths.flame_assets_dir)

    video_path = paths.face_dynamic_dir / "takes" / take_name / "video.mp4"
    images_dir = paths.vhap_data_dir / take_name / "images"
    extract_video_frames(video_path, images_dir, fps=cfg.fps)
    generate_alpha_maps(images_dir)

    out_dir = paths.vhap_out_dir / take_name
    out_dir.mkdir(parents=True, exist_ok=True)
    completed_runs = sorted(
        p for p in out_dir.iterdir() if p.is_dir() and list(p.glob("tracked_flame_params*.npz"))
    )
    if completed_runs:
        latest = completed_runs[-1]
        verify_tracked_sequence_articulation(take_name, paths, latest)
        return latest

    cmd = [
        sys.executable,
        "-m",
        "p1_training.vhap_track",
        "--data.root_folder",
        str(paths.vhap_data_dir),
        "--data.sequence",
        take_name,
        "--exp.output_folder",
        str(out_dir),
        "--data.landmark_detector_njobs",
        str(cfg.landmark_njobs),
        "--pipeline.lmk_sequential_tracking.num_steps",
        str(int(TrackingConst.LMK_SEQUENTIAL_STEPS)),
    ]
    if cfg.photometric:
        cmd.extend(
            [
                "--data.scale_factor",
                str(PHOTOMETRIC_SCALE_FACTOR),
                "--data.use_alpha_map",
                "--model.tex_resolution",
                str(int(TrackingConst.PHOTOMETRIC_TEX_RES)),
                "--pipeline.rgb_init_texture.num_steps",
                str(int(TrackingConst.PHOTOMETRIC_INIT_STEPS)),
                "--pipeline.rgb_init_all.num_steps",
                str(int(TrackingConst.PHOTOMETRIC_INIT_STEPS)),
                "--pipeline.rgb_init_offset.num_steps",
                str(int(TrackingConst.PHOTOMETRIC_INIT_STEPS)),
                "--pipeline.rgb_sequential_tracking.num_steps",
                str(int(TrackingConst.PHOTOMETRIC_SEQ_STEPS)),
                "--pipeline.rgb_global_tracking.num_epochs",
                str(int(TrackingConst.PHOTOMETRIC_GLOBAL_EPOCHS)),
            ]
        )
    else:
        cmd.append("--exp.no-photometric")

    subprocess.run(cmd, check=True, env=_build_subproc_env(paths))

    subdirs = sorted(p for p in out_dir.iterdir() if p.is_dir())
    if not subdirs:
        msg = f"VHAP produced no timestamped output directory under {out_dir}"
        raise FileNotFoundError(msg)
    latest_run = subdirs[-1]
    verify_tracked_sequence_articulation(take_name, paths, latest_run)
    return latest_run


def export_vhap_as_nerf(take_name: str, paths: P1PipelinePaths) -> Path:
    """Export the latest VHAP tracking result of ``take_name`` as a NeRF-style dataset."""
    require_flame_assets(paths.flame_assets_dir)
    out_dir = paths.vhap_out_dir / take_name
    if not out_dir.is_dir():
        msg = f"VHAP tracking output directory not found: {out_dir}"
        raise FileNotFoundError(msg)
    subdirs = sorted(p for p in out_dir.iterdir() if p.is_dir())
    if not subdirs:
        msg = f"No tracked run found for {take_name} under {out_dir}; run --stage track first"
        raise FileNotFoundError(msg)

    src_dir = subdirs[-1]
    tgt_dir = paths.vhap_export_dir / take_name
    subprocess.run(
        [
            sys.executable,
            "-m",
            "vhap.export_as_nerf_dataset",
            "--src-folder",
            str(src_dir),
            "--tgt-folder",
            str(tgt_dir),
            "--scale-factor",
            "1.0",
            "--background-color",
            "white",
            "--no-create-mask-from-mesh",
        ],
        check=True,
        env=_build_subproc_env(paths),
    )
    return tgt_dir


def _build_subproc_env(paths: P1PipelinePaths) -> dict[str, str]:
    """Build subprocess environment with ``src/`` on PYTHONPATH and CUDA allocator settings."""
    env = dict(os.environ)
    src_root = str(paths.project_root / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_root}{os.pathsep}{existing}" if existing else src_root
    env["P1_FLAME_ASSETS_DIR"] = str(paths.flame_assets_dir)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", PYTORCH_CUDA_ALLOC_CONF_VALUE)
    env["MPLBACKEND"] = "Agg"
    return env


def run_save_only_tracker_cli() -> None:
    """Execute coarse-to-fine 70-point pupil+articulation VHAP ``GlobalTracker`` without OOM."""
    import torch
    import tyro

    from vhap.config.base import BaseTrackingConfig, import_module
    from vhap.model.tracker import GlobalTracker
    from vhap.util.mesh import normalize_image_points

    cfg = tyro.cli(BaseTrackingConfig)
    # Disable heavy periodic matplotlib/.obj media dumps during tracking (saves ~15-20% wall time)
    if hasattr(cfg, "log") and hasattr(cfg.log, "interval_media"):
        cfg.log.interval_media = 10_000_000
    tracker = GlobalTracker(cfg)

    # Augment STAR 68 landmarks with subpixel open-eye 2D pupils (68=right, 69=left) & reload
    n_pupil_frames = augment_star_landmarks_with_pupils(Path(tracker.dataset.sequence_path))
    if n_pupil_frames > 0:
        tracker.dataset = import_module(cfg.data._target)(
            cfg=cfg.data,
            img_to_tensor=True,
        )
        # Cache STAR npz in RAM once per sequence (avoids reopening/unzipping on every __getitem__)
        orig_getitem = tracker.dataset.getitem_single_image
        lmk_cache: dict[str, NDArray[np.float32]] = {}

        def _getitem_with_per_point_pupil_conf(idx_i: int) -> Any:
            item = orig_getitem(idx_i)
            if "lmk2d" in item and int(item["lmk2d"].shape[0]) >= 70:
                t_idx = int(tracker.dataset.items[idx_i]["timestep_index"])
                lmk_path = str(tracker.dataset.get_property_path("landmark2d/STAR", idx_i))
                all_lmk = lmk_cache.get(lmk_path)
                if all_lmk is None:
                    with np.load(lmk_path) as lmk_npz:
                        all_lmk = np.asarray(lmk_npz["face_landmark_2d"], dtype=np.float32)
                    lmk_cache[lmk_path] = all_lmk
                raw_lmk = all_lmk[t_idx]
                if raw_lmk.shape[0] >= 70 and np.all(raw_lmk[:68, :2] >= 0.0):
                    p_conf = np.clip(raw_lmk[68:70, 2], 0.0, 1.0)
                    if isinstance(item["lmk2d"], torch.Tensor):
                        item["lmk2d"][68:70, 2] = torch.from_numpy(p_conf).to(item["lmk2d"])
                    else:
                        item["lmk2d"][68:70, 2] = p_conf
            return item

        tracker.dataset.getitem_single_image = _getitem_with_per_point_pupil_conf
        print(
            f"[VHAP-70] Augmented {cfg.data.sequence} with 2D pupil gaze landmarks "
            f"({n_pupil_frames}/{tracker.n_timesteps} open-eye frames)"
        )

    def _articulation_and_pupil_lmk_energy(
        sample: Any,
        pred_lmks: Any,
        disable_jawline_landmarks: bool = False,
    ) -> tuple[Any, dict[str, Any]]:
        img_size = sample["rgb"].shape[-2:]
        lmk2d = sample["lmk2d"].clone().to(pred_lmks)
        n_pts = min(int(lmk2d.shape[1]), int(pred_lmks.shape[1]))
        pts2d, confidence = lmk2d[:, :n_pts, :2], lmk2d[:, :n_pts, 2].clone()
        pts2d[:, :, 0], pts2d[:, :, 1] = normalize_image_points(
            pts2d[:, :, 0], pts2d[:, :, 1], img_size
        )

        k_mat = sample["intrinsic"].to(tracker.device)
        rt_mat = sample["extrinsic"].to(tracker.device)
        pred_ndc = tracker.render.world_to_ndc(
            pred_lmks[:, :n_pts], rt_mat, k_mat, img_size, flip_y=True
        )
        pred_2d = pred_ndc[:, :, :2]

        # Speech articulation & gaze priority weights:
        # nose (27..35): 6x anchor; outer lips (48..59): 2.5x; inner lips (60..67): 4.5x;
        # open-eye pupils (68..69): 6.0x * EAR_confidence
        confidence[:, 27:36] *= 6.0
        confidence[:, 36:48] *= 2.0
        confidence[:, 48:60] *= 2.5
        confidence[:, 60:68] *= 4.5
        if n_pts >= 70:
            confidence[:, 68:70] *= 6.0

        start_idx = (
            17
            if (not tracker.cfg.w.always_enable_jawline_landmarks and disable_jawline_landmarks)
            else 0
        )
        diff = pts2d[:, start_idx:n_pts] - pred_2d[:, start_idx:n_pts]
        conf_sel = confidence[:, start_idx:n_pts]
        lmk_loss = (torch.norm(diff, dim=2, p=1) * conf_sel).mean()
        return lmk_loss, {"gt_lmk2d": pts2d, "pred_lmk2d": pred_2d}

    def _save_only_evaluate(make_visualization: bool = True, epoch: int = 0) -> None:
        del make_visualization
        tracker.save_result(epoch=epoch)

    orig_optimize_stage = tracker.optimize_stage

    def _coarse_to_fine_optimize_stage(
        stage: Any,
        sample: Any = None,
        dataloader: Any = None,
        lr_scale: float = 1.0,
    ) -> None:
        if stage == "rgb_sequential_tracking" and sample is not None:
            # Stage 1: Fast 70-point landmark sequential step captures large jaw/lip/gaze jumps
            orig_optimize_stage("lmk_sequential_tracking", sample=sample, lr_scale=lr_scale)
            # Stage 2: Dense 540p photometric step refines vermilion lip & eyelid boundaries
            if int(tracker.cfg.pipeline.rgb_sequential_tracking.num_steps) > 0:
                orig_optimize_stage("rgb_sequential_tracking", sample=sample, lr_scale=lr_scale)
            return
        orig_optimize_stage(stage, sample=sample, dataloader=dataloader, lr_scale=lr_scale)

    tracker.compute_lmk_energy = _articulation_and_pupil_lmk_energy
    tracker.evaluate = _save_only_evaluate
    tracker.optimize_stage = _coarse_to_fine_optimize_stage
    tracker.optimize()
    final_epochs = (
        int(tracker.cfg.pipeline.rgb_global_tracking.num_epochs)
        if tracker.cfg.exp.photometric
        else int(tracker.cfg.pipeline.lmk_global_tracking.num_epochs)
    )
    tracker.save_result(epoch=final_epochs)


if __name__ == "__main__":
    run_save_only_tracker_cli()
