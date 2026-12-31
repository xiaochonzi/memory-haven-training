"""GaussianAvatars training driver calling vendored ``src/gaussian_avatars/train.py``."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

from p1_training.assets import require_flame_assets
from p1_training.enums import PYTORCH_CUDA_ALLOC_CONF_VALUE
from p1_training.schemas import P1PipelinePaths, TrainingConfig

ORBIT_BATCH_FRACTION: float = 0.56
MAX_EFFECTIVE_BATCH_LR_SCALE: float = 1.30
BASE_POSITION_LR_INIT: float = 0.00014
BASE_FEATURE_LR: float = 0.0020
BASE_OPACITY_LR: float = 0.015
BASE_SCALING_LR: float = 0.0045
BASE_ROTATION_LR: float = 0.0008


def compute_effective_batch_lr_scale(orbit_batch_size: int) -> float:
    """Compute gentle ``sqrt(B_eff)`` learning-rate multiplier for batched orbit steps.

    With 56% orbit sampling probability, ``orbit_batch_size=B`` increases the expected images per
    iteration to ``B_eff = 1 + 0.56 * (B - 1)``. Scaling base LRs by ``min(1.30, sqrt(B_eff))``
    preserves convergence quality when reducing total steps proportionally (e.g. 20k @ B=2/4).
    """
    if orbit_batch_size <= 1:
        return 1.0
    b_eff = 1.0 + ORBIT_BATCH_FRACTION * float(orbit_batch_size - 1)
    return min(MAX_EFFECTIVE_BATCH_LR_SCALE, math.sqrt(b_eff))


def verify_gaussian_avatars_patches(gaussian_avatars_dir: Path) -> None:
    """Verify the two required compatibility patches exist in vendored ``src/gaussian_avatars``.

    1. ``gaussian_renderer/__init__.py`` unpacks ``_r_out[0], _r_out[1]`` so both 2-tuple standard
       and 4-tuple LAM prebuilt ``diff_gaussian_rasterization`` wheels work.
    2. ``scene/dataset_readers.py`` sets ``readDynamicNerfInfo(..., extension=".jpg")``.

    Args:
        gaussian_avatars_dir: Vendored GaussianAvatars directory under ``src/gaussian_avatars``.

    Raises:
        RuntimeError: If either patch is missing.
    """
    renderer_path = gaussian_avatars_dir / "gaussian_renderer" / "__init__.py"
    renderer_src = renderer_path.read_text(encoding="utf-8")
    if "_r_out = rasterizer(" not in renderer_src:
        msg = f"Missing rasterizer 4-tuple unpack patch in {renderer_path}"
        raise RuntimeError(msg)

    readers_path = gaussian_avatars_dir / "scene" / "dataset_readers.py"
    readers_src = readers_path.read_text(encoding="utf-8")
    if 'extension=".jpg"' not in readers_src:
        msg = f"Missing .jpg extension patch in {readers_path}"
        raise RuntimeError(msg)


def run_gaussian_avatars_training(
    paths: P1PipelinePaths,
    config: TrainingConfig | None = None,
) -> Path:
    """Train FLAME-triangle-bound 3DGS on ``paths.merged_dir`` using vendored GaussianAvatars.

    Args:
        paths: Resolved pipeline paths.
        config: Optional training hyperparameters (defaults match Colab run3: full-frame ``-r 1``,
            50,000 iterations, white background, save every 10,000).

    Returns:
        Path to ``paths.gv_out_dir / "point_cloud" / f"iteration_{cfg.iterations}"``.

    Raises:
        FileNotFoundError: If FLAME assets or merged dataset is missing.
        RuntimeError: If patches are missing or ``train.py`` exits non-zero.
    """
    cfg = config or TrainingConfig()
    require_flame_assets(paths.flame_assets_dir)
    verify_gaussian_avatars_patches(paths.gaussian_avatars_dir)

    if not (paths.merged_dir / "transforms_train.json").is_file():
        msg = f"Merged dataset not found at {paths.merged_dir}; run --stage merge first"
        raise FileNotFoundError(msg)

    paths.gv_out_dir.mkdir(parents=True, exist_ok=True)
    densify_from = min(600, max(300, cfg.iterations // 30))
    densify_until = max(densify_from + 1000, int(cfg.iterations * 0.72))
    densify_interval = 300 if cfg.iterations <= 22_000 else 400
    opacity_reset = max(3000, min(6000, cfg.iterations // 3))
    lr_scale = compute_effective_batch_lr_scale(cfg.orbit_batch_size)
    cmd = [
        sys.executable,
        "train.py",
        "-s",
        str(paths.merged_dir),
        "-m",
        str(paths.gv_out_dir),
        "--bind_to_mesh",
        "--iterations",
        str(cfg.iterations),
        "--position_lr_init",
        f"{BASE_POSITION_LR_INIT * lr_scale:.7f}",
        "--position_lr_final",
        "0.0000016",
        "--position_lr_max_steps",
        str(cfg.iterations),
        "--feature_lr",
        f"{BASE_FEATURE_LR * lr_scale:.6f}",
        "--opacity_lr",
        f"{BASE_OPACITY_LR * lr_scale:.6f}",
        "--scaling_lr",
        f"{BASE_SCALING_LR * lr_scale:.6f}",
        "--rotation_lr",
        f"{BASE_ROTATION_LR * lr_scale:.6f}",
        "--percent_dense",
        "0.00025",
        "--densify_from_iter",
        str(densify_from),
        "--densify_until_iter",
        str(densify_until),
        "--densification_interval",
        str(densify_interval),
        "--opacity_reset_interval",
        str(opacity_reset),
        "--densify_grad_threshold",
        "0.00013",
        "--metric_scale",
        "--threshold_scale",
        "0.0026",
        "--metric_xyz",
        "--threshold_xyz",
        "0.0040",
        "--interval",
        str(cfg.save_interval),
        "-r",
        str(cfg.resolution_scale),
        "--sh_degree",
        str(cfg.sh_degree),
        "--orbit_batch_size",
        str(cfg.orbit_batch_size),
        "--num_blendshape_bases",
        str(cfg.num_blendshape_bases),
    ]
    if cfg.enable_reduced_blendshapes:
        cmd.append("--enable_reduced_blendshapes")
    if cfg.white_background:
        cmd.append("--white_background")

    env = dict(os.environ)
    env["P1_FLAME_ASSETS_DIR"] = str(paths.flame_assets_dir)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", PYTORCH_CUDA_ALLOC_CONF_VALUE)

    result = subprocess.run(cmd, cwd=paths.gaussian_avatars_dir, env=env, check=False)
    if result.returncode != 0:
        msg = f"GaussianAvatars train.py failed with exit code {result.returncode}"
        raise RuntimeError(msg)

    ckpt_dir = paths.gv_out_dir / "point_cloud" / f"iteration_{cfg.iterations}"
    if not (ckpt_dir / "point_cloud.ply").is_file():
        msg = f"Training exited 0 but expected checkpoint missing: {ckpt_dir / 'point_cloud.ply'}"
        raise FileNotFoundError(msg)
    return ckpt_dir
