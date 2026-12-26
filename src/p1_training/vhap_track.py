"""Monocular FLAME tracking using vendored ``src/vhap`` and RobustVideoMatting alpha maps.

Can also be invoked directly via ``python -m p1_training.vhap_track`` as a drop-in replacement
for ``vhap.track`` that patches ``GlobalTracker.evaluate`` to only save ``tracked_flame_params``
(skipping the 1080p nvdiffrast visualization render that OOMs on 22GB GPUs).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from p1_training.alpha import generate_alpha_maps
from p1_training.assets import require_flame_assets
from p1_training.enums import (
    PHOTOMETRIC_SCALE_FACTOR,
    PYTORCH_CUDA_ALLOC_CONF_VALUE,
    TrackingConst,
)
from p1_training.schemas import P1PipelinePaths, TrackingConfig


def extract_video_frames(video_path: Path, images_dir: Path, fps: int) -> int:
    """Extract frames from ``video_path`` at ``fps`` into ``images_dir/%06d.jpg``.

    Args:
        video_path: Input video file path (e.g. ``take_0001/video.mp4``).
        images_dir: Output frame directory.
        fps: Target frame sampling rate.

    Returns:
        Number of extracted ``.jpg`` frame files.

    Raises:
        FileNotFoundError: If ``video_path`` does not exist.
        subprocess.CalledProcessError: If ``ffmpeg`` fails.
    """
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


def run_vhap_tracking(
    take_name: str,
    paths: P1PipelinePaths,
    config: TrackingConfig | None = None,
) -> Path:
    """Extract frames, run RVM alpha matting, and execute VHAP FLAME tracking for one take.

    Args:
        take_name: Dynamic take identifier (e.g. ``"take_0001"``).
        paths: Resolved pipeline paths.
        config: Optional tracking configuration overrides.

    Returns:
        Newest timestamped VHAP output directory containing ``tracked_flame_params_*.npz``.

    Raises:
        FileNotFoundError: If FLAME assets, input video, or tracker output directory is missing.
    """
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
        return completed_runs[-1]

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
                "0",
                "--pipeline.rgb_sequential_tracking.num_steps",
                "0",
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
    return subdirs[-1]


def export_vhap_as_nerf(take_name: str, paths: P1PipelinePaths) -> Path:
    """Export the latest VHAP tracking result of ``take_name`` as a NeRF-style dataset.

    Args:
        take_name: Dynamic take identifier.
        paths: Resolved pipeline paths.

    Returns:
        Path to exported ``vhap_export/<take_name>`` directory.

    Raises:
        FileNotFoundError: If FLAME assets or VHAP tracking output for ``take_name`` is missing.
    """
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
    # Colab exports an ipykernel-only backend that matplotlib rejects in plain subprocesses.
    env["MPLBACKEND"] = "Agg"
    return env


def run_save_only_tracker_cli() -> None:
    """Execute vendored VHAP ``GlobalTracker`` with save-only ``evaluate`` to prevent 1080p OOM."""
    from typing import Any

    import tyro

    from vhap.config.base import BaseTrackingConfig
    from vhap.model.tracker import GlobalTracker

    cfg = tyro.cli(BaseTrackingConfig)
    tracker = GlobalTracker(cfg)

    def _save_only_evaluate(make_visualization: bool = True, epoch: int = 0) -> None:
        del make_visualization
        tracker.save_result(epoch=epoch)

    orig_optimize_stage = tracker.optimize_stage

    def _patched_optimize_stage(
        stage: Any,
        sample: Any = None,
        dataloader: Any = None,
        lr_scale: float = 1.0,
    ) -> None:
        # When rgb_sequential_tracking is set to 0 steps for speed, run fast 2D-landmark
        # sequential tracking so per-frame jaw/lip speech articulation is accurately initialized.
        if (
            stage == "rgb_sequential_tracking"
            and int(tracker.cfg.pipeline.rgb_sequential_tracking.num_steps) == 0
        ):
            orig_optimize_stage("lmk_sequential_tracking", sample=sample, lr_scale=lr_scale)
            return
        orig_optimize_stage(stage, sample=sample, dataloader=dataloader, lr_scale=lr_scale)

    tracker.evaluate = _save_only_evaluate
    tracker.optimize_stage = _patched_optimize_stage
    tracker.optimize()
    final_epochs = (
        int(tracker.cfg.pipeline.rgb_global_tracking.num_epochs)
        if tracker.cfg.exp.photometric
        else int(tracker.cfg.pipeline.lmk_global_tracking.num_epochs)
    )
    tracker.save_result(epoch=final_epochs)


if __name__ == "__main__":
    run_save_only_tracker_cli()
