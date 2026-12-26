"""Foreground alpha matting via RobustVideoMatting (``PeterL1n/RobustVideoMatting``)."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from tqdm import tqdm

from p1_training.enums import RVM_DOWNSAMPLE_RATIO, TrackingConst


def generate_alpha_maps(
    images_dir: Path,
    *,
    downsample_ratio: float = RVM_DOWNSAMPLE_RATIO,
    warmup_frames: int = int(TrackingConst.RVM_WARMUP_FRAMES),
) -> int:
    """Run RobustVideoMatting (ResNet50) on ``images_dir/*.jpg`` and save ``alpha_maps/*.jpg``.

    Args:
        images_dir: Directory containing extracted video frames ``000000.jpg`` ...
        downsample_ratio: RVM internal downsample ratio (0.5 matches Colab run).
        warmup_frames: Number of recurrent warmup passes on the first frame.

    Returns:
        Number of alpha matte images written.

    Raises:
        FileNotFoundError: If ``images_dir`` has no ``*.jpg`` frames.
    """
    import torch

    files = sorted(images_dir.glob("*.jpg"))
    if not files:
        msg = f"No .jpg frames found in {images_dir}"
        raise FileNotFoundError(msg)

    out_dir = images_dir.parent / "alpha_maps"
    out_dir.mkdir(parents=True, exist_ok=True)
    existing_alphas = list(out_dir.glob("*.jpg"))
    if len(existing_alphas) == len(files):
        return len(existing_alphas)

    hub_load = cast(object, torch.hub.load)
    _ = hub_load
    model = torch.hub.load(  # type: ignore[no-untyped-call]
        "PeterL1n/RobustVideoMatting",
        "resnet50",
        trust_repo=True,
    ).cuda()
    rec: list[object] = [None, None, None, None]
    remaining_warmup = warmup_frames

    for fp in tqdm(files, desc=f"rvm {images_dir.parent.name}"):
        rgb_np = np.asarray(Image.open(fp).convert("RGB"), dtype=np.uint8)
        rgb = torch.from_numpy(rgb_np).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255.0
        with torch.no_grad():
            while remaining_warmup > 0:
                _, _, *rec = model(rgb, *rec, downsample_ratio)
                remaining_warmup -= 1
            _, pha, *rec = model(rgb, *rec, downsample_ratio)
        alpha_arr = cast(NDArray[np.uint8], (pha[0, 0] * 255.0).cpu().numpy()).astype(np.uint8)
        Image.fromarray(alpha_arr).save(out_dir / f"{fp.stem}.jpg")

    return len(files)
