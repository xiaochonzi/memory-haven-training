#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import math
import os
import random
import sys
import uuid
from argparse import ArgumentParser, Namespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer import (
    OuterShellCoRasterState,
    SequenceLightingAdapter,
    network_gui,
    render,
    render_batch,
)
from lpipsPyTorch import LPIPS, lpips
from mesh_renderer import NVDiffRenderer
from scene import CameraDataset, FlameGaussianModel, GaussianModel, Scene
from utils.general_utils import safe_state
from utils.image_utils import error_map, psnr
from utils.loss_utils import l1_loss, ssim, ssim_map

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

ORBIT_SAMPLE_PROBABILITY = 0.56
# Run v6.0 surgical eye-socket split: ORBIT_IRIS_HALF_HEIGHT_M=4.6mm stays strictly inside the
# corneal fissure (never touching upper eyelids!), so 0.04 stops drifting orbit irises from
# smearing straight-gaze catchlights while multi-view orbit keeps 100% ownership of eyelid skin!
ORBIT_IRIS_SOFT_FLOOR = 0.04
# Run v5/v6 pure-3DGS: strict 0.0 RGB supervision from low-res dynamic video onto static skin!
# Dynamic frames supervise ONLY dynamic eye/mouth/oral/teeth ROIs + grown silhouette alpha.
DYNAMIC_SKIN_BASE_WEIGHT = 0.0
MAX_INNER_SPLATS = 200_000
# Run v6.1 GNM-parity: dedicated strong seam anchor vs light core anchor + balanced SH2/SH3
LAMBDA_ANCHOR_DC = 0.12
LAMBDA_ANCHOR_REST = 0.05
LAMBDA_ANCHOR_OPACITY = 0.08
LAMBDA_SEAM_ANCHOR_DC = 0.65
LAMBDA_SEAM_ANCHOR_REST = 0.25
LAMBDA_SEAM_ANCHOR_OPACITY = 0.45
LAMBDA_SKIN_SH_HIGH = 0.45
LAMBDA_CORE_SKIN_SH_HIGH = 0.38
LAMBDA_ORAL_SH_HIGH = 1.60
LAMBDA_ORAL_SH_LOW = 0.55
LAMBDA_LIP_EYELID_SH_HIGH = 0.45
LAMBDA_EYEBALL_SH_HIGH = 0.08
LAMBDA_SURFEL_FLAT = 0.22
LAMBDA_SURFEL_NORMAL = 0.03
LAMBDA_OPACITY_BIN = 0.0
OPACITY_BIN_START_ITER = 6_000
SURFEL_SKIN_MAX_THICKNESS_M = 0.00032
SURFEL_SKIN_OFFSET_TOL_M = 0.00075
LAMBDA_ORBIT_EDGE = 0.22
LAMBDA_ORBIT_LPIPS = 0.08
ORBIT_LPIPS_START_ITER = 3_000
ORBIT_LPIPS_EVERY_N = 2
ORBIT_LPIPS_CROP_PX = 256
BS_WARMUP_ITER = 2_000
LAMBDA_BS_DXYZ = 0.015
LAMBDA_BS_DDC = 0.025
LAMBDA_BS_MLP = 1e-4
METRIC_CLAMP_INTERVAL = 10
LOG_SYNC_INTERVAL = 50
LAMBDA_DYN_MOUTH_EDGE = 0.06
LAMBDA_DYN_EYE_EDGE = 0.00
LAMBDA_ALPHA = 0.40
ALPHA_DYN_ELLIPSE_GROW = 1.25
_COORD_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_SOBEL_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _preload_orbit_cameras_to_gpu(orbit_cams) -> bool:
    if not orbit_cams or not torch.cuda.is_available():
        return False
    total_vram = torch.cuda.get_device_properties(0).total_memory
    if total_vram < 12 * (1024**3):
        return False
    loaded_bytes = 0
    for cam in orbit_cams:
        target_wh = (int(cam.image_width), int(cam.image_height))
        img = Image.open(cam.image_path).convert("RGB")
        if img.size != target_wh:
            img = img.resize(target_wh, Image.Resampling.BILINEAR)
        rgb_t = (
            torch.from_numpy(np.asarray(img, dtype=np.uint8))
            .permute(2, 0, 1)
            .contiguous()
            .cuda(non_blocking=True)
        )
        cam._cached_rgb_u8 = rgb_t
        loaded_bytes += int(rgb_t.numel())
        mask_path = getattr(cam, "mask_path", None)
        if mask_path is not None and os.path.isfile(mask_path):
            m_img = Image.open(mask_path).convert("L")
            if m_img.size != target_wh:
                m_img = m_img.resize(target_wh, Image.Resampling.BILINEAR)
            m_t = (
                torch.from_numpy(np.asarray(m_img, dtype=np.uint8))
                .unsqueeze(0)
                .contiguous()
                .cuda(non_blocking=True)
            )
            cam._cached_mask_u8 = m_t
            loaded_bytes += int(m_t.numel())
        else:
            cam._cached_mask_u8 = None
        # Pre-cache spatial weight_map & alpha_weight as uint8 on GPU (zero per-iter pow/cos!)
        h_c, w_c = int(cam.image_height), int(cam.image_width)
        w_map = _build_spatial_weight_map(cam, h_c, w_c)
        w_u8 = (w_map.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        cam._cached_weight_u8 = w_u8
        loaded_bytes += int(w_u8.numel())
        if cam._cached_mask_u8 is not None:
            a_map = _build_alpha_weight_map(cam, h_c, w_c)
            a_u8 = (a_map.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
            cam._cached_alpha_w_u8 = a_u8
            loaded_bytes += int(a_u8.numel())
        else:
            cam._cached_alpha_w_u8 = None
    print(
        f"[VRAMCache] Preloaded {len(orbit_cams)} orbit views + masks + weight maps into GPU VRAM "
        f"({loaded_bytes / (1024**2):.1f} MiB)"
    )
    return True


def _preload_dynamic_weight_maps_to_gpu(
    dynamic_cams,
) -> dict[int, tuple[torch.Tensor, torch.Tensor | None]]:
    """Cache quarter-res spatial + alpha weight maps in main-process GPU dict (~650 MiB)."""
    cache: dict[int, tuple[torch.Tensor, torch.Tensor | None]] = {}
    if not dynamic_cams or not torch.cuda.is_available():
        return cache
    total_vram = torch.cuda.get_device_properties(0).total_memory
    if total_vram < 14 * (1024**3):
        return cache
    loaded_bytes = 0
    for cam in dynamic_cams:
        ts_key = int(getattr(cam, "timestep", -1))
        if ts_key <= 0:
            continue
        h_q = max(64, int(cam.image_height) // 4)
        w_q = max(64, int(cam.image_width) // 4)
        w_u8 = (_build_spatial_weight_map(cam, h_q, w_q).clamp(0.0, 1.0) * 255.0).round().to(
            torch.uint8
        )
        loaded_bytes += int(w_u8.numel())
        a_u8: torch.Tensor | None = None
        if getattr(cam, "mask_path", None) is not None:
            a_u8 = (_build_alpha_weight_map(cam, h_q, w_q).clamp(0.0, 1.0) * 255.0).round().to(
                torch.uint8
            )
            loaded_bytes += int(a_u8.numel())
        cache[ts_key] = (w_u8, a_u8)
    print(
        f"[VRAMCache] Preloaded {len(cache)} dynamic quarter-res weight maps into GPU VRAM "
        f"({loaded_bytes / (1024**2):.1f} MiB)"
    )
    return cache


def _get_pixel_grid(height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    key = (height, width)
    cached = _COORD_CACHE.get(key)
    if cached is not None:
        return cached
    ys = torch.arange(height, dtype=torch.float32, device="cuda").view(1, height, 1)
    xs = torch.arange(width, dtype=torch.float32, device="cuda").view(1, 1, width)
    _COORD_CACHE[key] = (xs, ys)
    return xs, ys


def _scale_box(box, sx: float, sy: float, width: int, height: int):
    x0 = max(0, min(width - 1, int(round(box[0] * sx))))
    y0 = max(0, min(height - 1, int(round(box[1] * sy))))
    x1 = max(x0 + 1, min(width, int(round(box[2] * sx))))
    y1 = max(y0 + 1, min(height, int(round(box[3] * sy))))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    return x0, y0, x1, y1


def _smooth_ellipse_mask(
    xs: torch.Tensor,
    ys: torch.Tensor,
    cx_s: float,
    cy_s: float,
    rx_s: float,
    ry_s: float,
    power: float = 2.4,
    inner_r: float = 0.85,
    fade_w: float = 0.25,
) -> torch.Tensor:
    dx = ((xs - cx_s).abs() / max(4.0, rx_s)).pow(power)
    dy = ((ys - cy_s).abs() / max(3.0, ry_s)).pow(power)
    r_norm = (dx + dy).clamp_min(1e-12).pow(1.0 / power)
    t_fade = ((r_norm - inner_r) / fade_w).clamp(0.0, 1.0)
    return 0.5 * (1.0 + torch.cos(math.pi * t_fade))


def _build_spatial_weight_map(viewpoint_cam, height: int, width: int) -> torch.Tensor:
    roi_meta = getattr(viewpoint_cam, "roi_meta", None)
    if not isinstance(roi_meta, dict):
        return torch.ones((1, height, width), dtype=torch.float32, device="cuda")

    sx = float(width) / max(1.0, float(getattr(viewpoint_cam, "orig_width", width)))
    sy = float(height) / max(1.0, float(getattr(viewpoint_cam, "orig_height", height)))
    xs, ys = _get_pixel_grid(height, width)
    is_orbit = bool(roi_meta.get("is_orbit", False))
    weight = torch.ones((1, height, width), dtype=torch.float32, device="cuda")

    if is_orbit:
        orbit_face_skin_w = float(roi_meta.get("orbit_face_skin_weight", 1.0))
        raw_fbox = roi_meta.get("face_box")
        if (
            orbit_face_skin_w < 0.999
            and isinstance(raw_fbox, list)
            and len(raw_fbox) == 4
        ):
            cx_f = 0.5 * (float(raw_fbox[0]) + float(raw_fbox[2])) * sx
            cy_f = 0.5 * (float(raw_fbox[1]) + float(raw_fbox[3])) * sy
            rx_f = max(8.0, 0.42 * (float(raw_fbox[2]) - float(raw_fbox[0])) * sx)
            ry_f = max(8.0, 0.44 * (float(raw_fbox[3]) - float(raw_fbox[1])) * sy)
            face_env = _smooth_ellipse_mask(
                xs, ys, cx_f, cy_f, rx_f, ry_f, power=2.4, inner_r=0.72, fade_w=0.35
            )
            # Steep overhead/low-angle rings keep 1.0 on hair crown & under-chin while letting
            # eye-level views dominate central cheek/forehead pore supervision.
            weight = weight * (1.0 - (1.0 - orbit_face_skin_w) * face_env)

        softboxes = roi_meta.get("orbit_iris_softboxes")
        if isinstance(softboxes, list):
            for item in softboxes:
                if not isinstance(item, list) or len(item) != 4:
                    continue
                eu = float(item[0]) * sx
                ev = float(item[1]) * sy
                ru = max(3.0, float(item[2]) * sx)
                rv = max(2.5, float(item[3]) * sy)
                de = torch.sqrt(((xs - eu) / ru).pow(2) + ((ys - ev) / rv).pow(2) + 1e-12)
                t_eye = ((de - 0.70) / 0.38).clamp(0.0, 1.0)
                soft_w = ORBIT_IRIS_SOFT_FLOOR + (1.0 - ORBIT_IRIS_SOFT_FLOOR) * (
                    0.5 * (1.0 - torch.cos(math.pi * t_eye))
                )
                weight = weight * soft_w
    else:
        if "inner_ellipse" in roi_meta:
            cx_e, cy_e, rx_e, ry_e = roi_meta["inner_ellipse"]
            outer_env = _smooth_ellipse_mask(
                xs,
                ys,
                float(cx_e) * sx,
                float(cy_e) * sy,
                float(rx_e) * sx,
                float(ry_e) * sy,
                power=2.6,
                inner_r=0.88,
                fade_w=0.24,
            )
            focus = torch.full_like(outer_env, DYNAMIC_SKIN_BASE_WEIGHT)
            mouth_ell = roi_meta.get("mouth_ellipse")
            if isinstance(mouth_ell, list) and len(mouth_ell) == 4:
                m_mask = _smooth_ellipse_mask(
                    xs,
                    ys,
                    float(mouth_ell[0]) * sx,
                    float(mouth_ell[1]) * sy,
                    float(mouth_ell[2]) * sx,
                    float(mouth_ell[3]) * sy,
                    power=2.2,
                    inner_r=0.76,
                    fade_w=0.24,
                )
                focus = torch.maximum(focus, m_mask)
            eye_focus = roi_meta.get("eye_focus_ellipses")
            if isinstance(eye_focus, list):
                for item in eye_focus:
                    if not isinstance(item, list) or len(item) != 4:
                        continue
                    e_mask = _smooth_ellipse_mask(
                        xs,
                        ys,
                        float(item[0]) * sx,
                        float(item[1]) * sy,
                        float(item[2]) * sx,
                        float(item[3]) * sy,
                        power=2.0,
                        inner_r=0.78,
                        fade_w=0.30,
                    )
                    focus = torch.maximum(focus, e_mask)
            weight = outer_env * focus

    cutouts = roi_meta.get("eye_cutouts")
    if isinstance(cutouts, list):
        for item in cutouts:
            if not isinstance(item, list) or len(item) != 4:
                continue
            eu = float(item[0]) * sx
            ev = float(item[1]) * sy
            ru = max(4.0, float(item[2]) * sx)
            rv = max(3.0, float(item[3]) * sy)
            de = torch.sqrt(((xs - eu) / ru).pow(2) + ((ys - ev) / rv).pow(2) + 1e-12)
            t_eye = ((de - 0.78) / 0.32).clamp(0.0, 1.0)
            cut_w = 0.5 * (1.0 - torch.cos(math.pi * t_eye))
            weight = weight * cut_w

    return weight


def _build_alpha_weight_map(viewpoint_cam, height: int, width: int) -> torch.Tensor:
    """Coverage-supervision weight: whole frame for orbit views, grown face ellipse for video.

    Unlike the RGB weight map this never zeroes the eye region or the face perimeter, so the
    rendered opacity is pushed to match the matte exactly across the inner/outer seam.
    """
    roi_meta = getattr(viewpoint_cam, "roi_meta", None)
    ones = torch.ones((1, height, width), dtype=torch.float32, device="cuda")
    if not isinstance(roi_meta, dict) or bool(roi_meta.get("is_orbit", False)):
        return ones
    ell = roi_meta.get("inner_ellipse")
    if not (isinstance(ell, list) and len(ell) == 4):
        return ones
    sx = float(width) / max(1.0, float(getattr(viewpoint_cam, "orig_width", width)))
    sy = float(height) / max(1.0, float(getattr(viewpoint_cam, "orig_height", height)))
    xs, ys = _get_pixel_grid(height, width)
    return _smooth_ellipse_mask(
        xs,
        ys,
        float(ell[0]) * sx,
        float(ell[1]) * sy,
        float(ell[2]) * sx * ALPHA_DYN_ELLIPSE_GROW,
        float(ell[3]) * sy * ALPHA_DYN_ELLIPSE_GROW,
        power=2.4,
        inner_r=0.90,
        fade_w=0.20,
    )


def _get_sobel_kernels(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cached = _SOBEL_CACHE.get(device)
    if cached is not None:
        return cached
    kx = (
        torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device)
        .div_(8.0)
        .view(1, 1, 3, 3)
        .repeat(3, 1, 1, 1)
    )
    ky = (
        torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=device)
        .div_(8.0)
        .view(1, 1, 3, 3)
        .repeat(3, 1, 1, 1)
    )
    klap = (
        torch.tensor([[-1.0, -1.0, -1.0], [-1.0, 8.0, -1.0], [-1.0, -1.0, -1.0]], device=device)
        .div_(8.0)
        .view(1, 1, 3, 3)
        .repeat(3, 1, 1, 1)
    )
    _SOBEL_CACHE[device] = (kx, ky, klap)
    return kx, ky, klap


def _patch_sobel_grad_loss(
    pred_masked: torch.Tensor,
    gt_img: torch.Tensor,
    box_tuple,
    weight_map: torch.Tensor | None = None,
    multiscale: bool = False,
) -> torch.Tensor:
    """Multi-scale Sobel + Laplacian high-frequency loss for GNM-level pores, brows, & nostrils."""
    x0, y0, x1, y1 = box_tuple
    p_pred = pred_masked[:, y0:y1, x0:x1].unsqueeze(0)
    p_gt = gt_img[:, y0:y1, x0:x1].unsqueeze(0)
    kx, ky, klap = _get_sobel_kernels(pred_masked.device)
    gx_p = F.conv2d(p_pred, kx, padding=1, groups=3)
    gy_p = F.conv2d(p_pred, ky, padding=1, groups=3)
    gx_g = F.conv2d(p_gt, kx, padding=1, groups=3)
    gy_g = F.conv2d(p_gt, ky, padding=1, groups=3)
    diff = (gx_p - gx_g).abs() + (gy_p - gy_g).abs()
    if multiscale:
        lap_p = F.conv2d(p_pred, klap, padding=1, groups=3)
        lap_g = F.conv2d(p_gt, klap, padding=1, groups=3)
        diff = diff + 0.55 * (lap_p - lap_g).abs()
    if weight_map is not None:
        w_patch = (weight_map[:, y0:y1, x0:x1] > 0.85).to(diff.dtype).unsqueeze(0)
        denom = (w_patch.sum() * 3.0).clamp_min(16.0)
        loss_fine = (diff * w_patch).sum() / denom
    else:
        w_patch = None
        loss_fine = diff.mean()
    if multiscale and p_pred.shape[-2] >= 32 and p_pred.shape[-1] >= 32:
        p_pred_h = F.avg_pool2d(p_pred, kernel_size=2, stride=2)
        p_gt_h = F.avg_pool2d(p_gt, kernel_size=2, stride=2)
        diff_h = (
            (F.conv2d(p_pred_h, kx, padding=1, groups=3) - F.conv2d(p_gt_h, kx, padding=1, groups=3)).abs()
            + (F.conv2d(p_pred_h, ky, padding=1, groups=3) - F.conv2d(p_gt_h, ky, padding=1, groups=3)).abs()
        )
        if w_patch is not None:
            w_h = (F.avg_pool2d(w_patch, kernel_size=2, stride=2) > 0.85).to(diff_h.dtype)
            denom_h = (w_h.sum() * 3.0).clamp_min(16.0)
            loss_coarse = (diff_h * w_h).sum() / denom_h
        else:
            loss_coarse = diff_h.mean()
        return loss_fine + 0.50 * loss_coarse
    return loss_fine


def _patch_l1_ssim_loss(
    pred_masked: torch.Tensor,
    gt_img: torch.Tensor,
    box_tuple,
    lambda_dssim: float,
    abs_err_map: torch.Tensor | None = None,
    full_ssim_map: torch.Tensor | None = None,
) -> torch.Tensor:
    x0, y0, x1, y1 = box_tuple
    if abs_err_map is not None and full_ssim_map is not None:
        l1_val = abs_err_map[:, y0:y1, x0:x1].mean()
        ssim_val = full_ssim_map[:, y0:y1, x0:x1].mean()
        return (1.0 - lambda_dssim) * l1_val + lambda_dssim * (1.0 - ssim_val)
    p_pred = pred_masked[:, y0:y1, x0:x1]
    p_gt = gt_img[:, y0:y1, x0:x1]
    return (1.0 - lambda_dssim) * l1_loss(p_pred, p_gt) + lambda_dssim * (1.0 - ssim(p_pred, p_gt))


def training(
    dataset,
    opt,
    pipe,
    testing_iterations,
    saving_iterations,
    checkpoint_iterations,
    checkpoint,
    debug_from,
):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    if dataset.bind_to_mesh:
        gaussians = FlameGaussianModel(
            dataset.sh_degree,
            dataset.disable_flame_static_offset,
            dataset.not_finetune_flame_params,
            enable_reduced_blendshapes=bool(getattr(opt, "enable_reduced_blendshapes", False)),
            num_blendshape_bases=int(getattr(opt, "num_blendshape_bases", 6)),
        )
        mesh_renderer = NVDiffRenderer()
    else:
        gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    outer_shell = None
    outer_npz = os.path.join(dataset.source_path, "outer_shell.npz")
    if dataset.bind_to_mesh and os.path.isfile(outer_npz):
        outer_shell = OuterShellCoRasterState(outer_npz, gaussians)
        print(
            f"[OuterShell] Loaded {outer_shell.pos_up.shape[0]} P0 outer Gaussians "
            f"({outer_shell.head_pos_up.shape[0]} head-bound) for in-training co-rasterization"
        )
        gaussians.apply_metric_safety_clamps()

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    all_train_cams = scene.train_cameras[1.0]
    orbit_cams = [c for c in all_train_cams if getattr(c, "timestep", None) == 0]
    dynamic_cams = [c for c in all_train_cams if getattr(c, "timestep", 0) != 0]

    max_take_idx = 0
    for cam_item in all_train_cams:
        rm = getattr(cam_item, "roi_meta", None)
        if isinstance(rm, dict) and rm.get("take_index") is not None:
            max_take_idx = max(max_take_idx, int(rm["take_index"]))

    lighting_adapter = None
    lighting_optimizer = None
    if max_take_idx >= 1:
        lighting_adapter = SequenceLightingAdapter(max_take_idx + 1).cuda()
        lighting_optimizer = torch.optim.Adam(lighting_adapter.parameters(), lr=1.5e-3)
        print(
            f"[LightingAdapter] Enabled differentiable per-take color & 3D-normal shading "
            f"adapter across {max_take_idx} dynamic sequences"
        )

    use_balanced_sampling = len(orbit_cams) > 0 and len(dynamic_cams) > 0
    orbit_vram_cached = False
    if use_balanced_sampling:
        dyn_weights = [
            max(
                0.2,
                float(getattr(c, "roi_meta", {}).get("sample_weight", 1.0))
                if isinstance(getattr(c, "roi_meta", None), dict)
                else 1.0,
            )
            for c in dynamic_cams
        ]
        dyn_sampler = WeightedRandomSampler(
            weights=torch.as_tensor(dyn_weights, dtype=torch.double),
            num_samples=len(dynamic_cams),
            replacement=True,
        )
        orbit_weights = [
            max(
                0.2,
                float(getattr(c, "roi_meta", {}).get("sample_weight", 1.0))
                if isinstance(getattr(c, "roi_meta", None), dict)
                else 1.0,
            )
            for c in orbit_cams
        ]
        orbit_sampler = WeightedRandomSampler(
            weights=torch.as_tensor(orbit_weights, dtype=torch.double),
            num_samples=len(orbit_cams),
            replacement=True,
        )
        print(
            f"[Sampler] Balanced + kinematic importance sampling enabled: {len(orbit_cams)} orbit "
            f"views ({int(ORBIT_SAMPLE_PROBABILITY * 100)}%, weight [{min(orbit_weights):.2f}, "
            f"{max(orbit_weights):.2f}]) + {len(dynamic_cams)} dynamic frames "
            f"(weight range [{min(dyn_weights):.2f}, {max(dyn_weights):.2f}])"
        )
        orbit_vram_cached = _preload_orbit_cameras_to_gpu(orbit_cams)
        dyn_weight_cache = _preload_dynamic_weight_maps_to_gpu(dynamic_cams)
        orbit_res_buckets: dict[tuple[int, int], tuple[list, list[float]]] = {}
        for _oc, _ow in zip(orbit_cams, orbit_weights):
            _rk = (int(_oc.image_width), int(_oc.image_height))
            if _rk not in orbit_res_buckets:
                orbit_res_buckets[_rk] = ([], [])
            orbit_res_buckets[_rk][0].append(_oc)
            orbit_res_buckets[_rk][1].append(_ow)
        orbit_bucket_keys = list(orbit_res_buckets.keys())
        orbit_bucket_probs = [sum(orbit_res_buckets[k][1]) for k in orbit_bucket_keys]
        orbit_batch_size = max(1, int(getattr(opt, "orbit_batch_size", 1)))
        if orbit_batch_size > 1 and orbit_vram_cached:
            print(
                f"[BatchOrbit] Enabled batch-parallel orbit rasterization "
                f"(batch_size={orbit_batch_size}, buckets={len(orbit_bucket_keys)})"
            )
        if orbit_vram_cached:
            loader_orbit = None
            iter_orbit = None
        else:
            loader_orbit = DataLoader(
                CameraDataset(orbit_cams),
                batch_size=None,
                sampler=orbit_sampler,
                num_workers=4,
                pin_memory=True,
                persistent_workers=True,
            )
            iter_orbit = iter(loader_orbit)
        loader_dynamic = DataLoader(
            CameraDataset(dynamic_cams),
            batch_size=None,
            sampler=dyn_sampler,
            num_workers=6,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=4,
        )
        iter_dynamic = iter(loader_dynamic)
        loader_camera_train = None
        iter_camera_train = None
    else:
        loader_camera_train = DataLoader(
            scene.getTrainCameras(),
            batch_size=None,
            shuffle=True,
            num_workers=8,
            pin_memory=True,
            persistent_workers=True,
        )
        iter_camera_train = iter(loader_camera_train)
        loader_orbit = None
        loader_dynamic = None
        iter_orbit = None
        iter_dynamic = None
        dyn_weight_cache = {}
        orbit_res_buckets = {}
        orbit_bucket_keys = []
        orbit_bucket_probs = []
        orbit_batch_size = 1

    # Instantiate frozen VGG-LPIPS ONCE for sharp eye-level orbit pore/brow perceptual loss
    lpips_criterion = None
    if LAMBDA_ORBIT_LPIPS > 0.0:
        try:
            lpips_criterion = LPIPS(net_type="vgg", version="0.1").cuda().eval()
            for _p in lpips_criterion.parameters():
                _p.requires_grad_(False)
            print("[Train] Initialized cached frozen VGG-LPIPS for sharp eye-level orbit face crops")
        except Exception as _exc:
            print(f"[Train] Warning: VGG-LPIPS unavailable ({_exc}); continuing without LPIPS")
            lpips_criterion = None

    import json as _json
    import time as _time

    ema_loss_for_log = 0.0
    train_wall_t0 = _time.perf_counter()
    lpips_amp_dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    eff_bs_warmup_iter = min(BS_WARMUP_ITER, max(800, int(opt.iterations * 0.08)))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):
        if network_gui.conn is None and (iteration == first_iter or iteration % 500 == 0):
            network_gui.try_connect()
        while network_gui.conn is not None:
            try:
                net_image = None
                custom_cam, msg = network_gui.receive()
                if custom_cam is not None:
                    if gaussians.binding is not None:
                        gaussians.select_mesh_by_timestep(
                            custom_cam.timestep, msg["use_original_mesh"]
                        )
                    if msg["show_splatting"]:
                        net_image = render(
                            custom_cam,
                            gaussians,
                            pipe,
                            background,
                            msg["scaling_modifier"],
                            outer_shell=outer_shell,
                        )["render"]
                    if gaussians.binding is not None and msg["show_mesh"]:
                        out_dict = mesh_renderer.render_from_camera(
                            gaussians.verts, gaussians.faces, custom_cam
                        )
                        rgba_mesh = out_dict["rgba"].squeeze(0).permute(2, 0, 1)
                        rgb_mesh = rgba_mesh[:3, :, :]
                        alpha_mesh = rgba_mesh[3:, :, :]
                        mesh_opacity = msg["mesh_opacity"]
                        if net_image is None:
                            net_image = rgb_mesh
                        else:
                            net_image = rgb_mesh * alpha_mesh * mesh_opacity + net_image * (
                                alpha_mesh * (1 - mesh_opacity) + (1 - alpha_mesh)
                            )
                    net_dict = {
                        "num_timesteps": gaussians.num_timesteps,
                        "num_points": gaussians._xyz.shape[0],
                    }
                    network_gui.send(net_image, net_dict)
                if msg["do_training"] and (
                    (iteration < int(opt.iterations)) or not msg["keep_alive"]
                ):
                    break
            except Exception:
                network_gui.conn = None

        iter_start.record()

        gaussians.update_learning_rate(iteration)
        if hasattr(gaussians, "set_blendshapes_frozen") and getattr(
            gaussians, "enable_reduced_blendshapes", False
        ):
            gaussians.set_blendshapes_frozen(iteration <= eff_bs_warmup_iter)

        if iteration % 1000 == 0 and not getattr(gaussians, "is_warm_started", False):
            gaussians.oneupSHdegree()

        is_batched_orbit = False
        batch_cams = []
        if use_balanced_sampling:
            if random.random() < ORBIT_SAMPLE_PROBABILITY:
                if (
                    orbit_vram_cached
                    and orbit_batch_size > 1
                    and len(orbit_bucket_keys) > 0
                ):
                    b_key = random.choices(orbit_bucket_keys, weights=orbit_bucket_probs, k=1)[0]
                    b_cams_pool, b_weights_pool = orbit_res_buckets[b_key]
                    if len(b_cams_pool) >= orbit_batch_size:
                        batch_cams = random.choices(
                            b_cams_pool, weights=b_weights_pool, k=orbit_batch_size
                        )
                        viewpoint_cam = batch_cams[0]
                        is_batched_orbit = True
                    else:
                        viewpoint_cam = random.choices(orbit_cams, weights=orbit_weights, k=1)[0]
                elif orbit_vram_cached:
                    viewpoint_cam = random.choices(orbit_cams, weights=orbit_weights, k=1)[0]
                else:
                    try:
                        viewpoint_cam = next(iter_orbit)
                    except StopIteration:
                        iter_orbit = iter(loader_orbit)
                        viewpoint_cam = next(iter_orbit)
            else:
                try:
                    viewpoint_cam = next(iter_dynamic)
                except StopIteration:
                    iter_dynamic = iter(loader_dynamic)
                    viewpoint_cam = next(iter_dynamic)
        else:
            try:
                viewpoint_cam = next(iter_camera_train)
            except StopIteration:
                iter_camera_train = iter(loader_camera_train)
                viewpoint_cam = next(iter_camera_train)

        if gaussians.binding is not None:
            gaussians.select_mesh_by_timestep(viewpoint_cam.timestep)

        if (iteration - 1) == debug_from:
            pipe.debug = True

        losses = {}
        vis_filter_for_stats = None
        if is_batched_orbit:
            bsz = len(batch_cams)
            all_have_masks = all(getattr(c, "_cached_mask_u8", None) is not None for c in batch_cams)
            bg_batch = (
                torch.rand((bsz, 3), dtype=torch.float32, device="cuda")
                if all_have_masks
                else background.unsqueeze(0).expand(bsz, 3).contiguous()
            )
            render_pkg = render_batch(
                batch_cams,
                gaussians,
                pipe,
                bg_batch,
                outer_shell=outer_shell,
            )
            images_b = render_pkg["render"]
            alphas_b = render_pkg.get("alpha")
            viewspace_point_tensor = render_pkg["viewspace_points"]
            visibility_filter = render_pkg["visibility_filter"]
            vis_filter_for_stats = render_pkg.get("visibility_filter_batch", visibility_filter)
            radii = render_pkg["radii"]

            gt_b = torch.stack([c._cached_rgb_u8 for c in batch_cams], dim=0).float().div_(255.0)
            w_b = torch.stack([c._cached_weight_u8 for c in batch_cams], dim=0).float().div_(255.0)
            img_h, img_w = int(images_b.shape[2]), int(images_b.shape[3])

            if all_have_masks:
                alpha_m_b = (
                    torch.stack([c._cached_mask_u8 for c in batch_cams], dim=0).float().div_(255.0)
                )
                fg_premult_b = (gt_b - (1.0 - alpha_m_b)).clamp(0.0, 1.0)
                gt_b = fg_premult_b + bg_batch[:, :, None, None] * (1.0 - alpha_m_b)
                if alphas_b is not None:
                    aw_b = (
                        torch.stack([c._cached_alpha_w_u8 for c in batch_cams], dim=0)
                        .float()
                        .div_(255.0)
                    )
                    alpha_w_sum = aw_b.sum().clamp_min(64.0)
                    losses["alpha"] = (
                        ((alphas_b - alpha_m_b).abs() * aw_b).sum() / alpha_w_sum * LAMBDA_ALPHA
                    )

            pred_masked_b = images_b * w_b + gt_b.detach() * (1.0 - w_b)
            abs_err_masked_b = (images_b - gt_b).abs() * w_b
            w_rgb_sum = (w_b.sum() * 3.0).clamp_min(192.0)
            losses["l1"] = abs_err_masked_b.sum() / w_rgb_sum * (1.0 - opt.lambda_dssim)
            full_ssim_b = ssim_map(pred_masked_b, gt_b)
            losses["ssim"] = (1.0 - full_ssim_b.mean()) * opt.lambda_dssim

            roi_terms = []
            edge_terms = []
            lpips_crops_p = []
            lpips_crops_g = []
            lpips_sharps = []
            for bi, cam_i in enumerate(batch_cams):
                roi_meta_i = getattr(cam_i, "roi_meta", None)
                if not isinstance(roi_meta_i, dict):
                    continue
                sx = float(img_w) / max(1.0, float(getattr(cam_i, "orig_width", img_w)))
                sy = float(img_h) / max(1.0, float(getattr(cam_i, "orig_height", img_h)))
                is_eye_orbit = bool(roi_meta_i.get("is_orbit", False)) and bool(
                    roi_meta_i.get("is_eye_level", True)
                )
                orbit_sharp = float(roi_meta_i.get("orbit_sharpness_score", 1.0) or 1.0)
                orbit_az_abs = abs(float(roi_meta_i.get("orbit_azimuth_deg", 0.0) or 0.0))
                roi_acc_i = None
                edge_acc_i = None
                roi_w_tot_i = 0.0
                for key, w_roi in (("face_box", 1.5), ("mouth_box", 2.2), ("eyes_box", 2.2)):
                    raw_box = roi_meta_i.get(key)
                    if isinstance(raw_box, list) and len(raw_box) == 4:
                        scaled_box = _scale_box(raw_box, sx, sy, img_w, img_h)
                        if scaled_box is not None:
                            term = (
                                _patch_l1_ssim_loss(
                                    pred_masked_b[bi],
                                    gt_b[bi],
                                    scaled_box,
                                    opt.lambda_dssim,
                                    abs_err_map=abs_err_masked_b[bi],
                                    full_ssim_map=full_ssim_b[bi],
                                )
                                * w_roi
                            )
                            roi_acc_i = term if roi_acc_i is None else (roi_acc_i + term)
                            if is_eye_orbit and orbit_sharp >= 0.30:
                                e_term = (
                                    _patch_sobel_grad_loss(
                                        pred_masked_b[bi],
                                        gt_b[bi],
                                        scaled_box,
                                        weight_map=w_b[bi],
                                        multiscale=True,
                                    )
                                    * w_roi
                                    * orbit_sharp
                                )
                                edge_acc_i = e_term if edge_acc_i is None else (edge_acc_i + e_term)
                                if (
                                    key == "face_box"
                                    and lpips_criterion is not None
                                    and iteration >= ORBIT_LPIPS_START_ITER
                                    and (iteration % ORBIT_LPIPS_EVERY_N == 0)
                                    and orbit_az_abs <= 80.0
                                    and orbit_sharp >= 0.35
                                    and len(lpips_crops_p) < 2
                                ):
                                    bx0, by0, bx1, by1 = scaled_box
                                    cw = min(ORBIT_LPIPS_CROP_PX, bx1 - bx0)
                                    ch = min(ORBIT_LPIPS_CROP_PX, by1 - by0)
                                    if cw >= 64 and ch >= 64:
                                        rx0 = bx0 + (
                                            random.randint(0, max(0, (bx1 - bx0) - cw))
                                            if (bx1 - bx0) > cw
                                            else 0
                                        )
                                        ry0 = by0 + (
                                            random.randint(0, max(0, (by1 - by0) - ch))
                                            if (by1 - by0) > ch
                                            else 0
                                        )
                                        w_crop = (
                                            w_b[bi, :, ry0 : ry0 + ch, rx0 : rx0 + cw] > 0.85
                                        ).to(pred_masked_b.dtype)
                                        p_crop = (
                                            pred_masked_b[bi, :, ry0 : ry0 + ch, rx0 : rx0 + cw]
                                            * w_crop
                                            + gt_b[bi, :, ry0 : ry0 + ch, rx0 : rx0 + cw].detach()
                                            * (1.0 - w_crop)
                                        )
                                        g_crop = gt_b[bi, :, ry0 : ry0 + ch, rx0 : rx0 + cw]
                                        lpips_crops_p.append(p_crop)
                                        lpips_crops_g.append(g_crop)
                                        lpips_sharps.append(orbit_sharp)
                            roi_w_tot_i += w_roi
                if roi_acc_i is not None and roi_w_tot_i > 0.0:
                    roi_terms.append(roi_acc_i / max(1.0, roi_w_tot_i * 0.5))
                if edge_acc_i is not None and roi_w_tot_i > 0.0:
                    edge_terms.append(
                        (edge_acc_i / max(1.0, roi_w_tot_i)) * LAMBDA_ORBIT_EDGE
                    )
            if roi_terms:
                losses["roi"] = torch.stack(roi_terms).mean()
            if edge_terms:
                losses["edge"] = torch.stack(edge_terms).mean()
            if lpips_crops_p:
                # Batch equal-sized crops into ONE VGG-LPIPS forward pass under native bf16/fp16
                same_crop_hw = all(c.shape == lpips_crops_p[0].shape for c in lpips_crops_p)
                if same_crop_hw and len(lpips_crops_p) > 1:
                    p_cat = torch.stack(lpips_crops_p, dim=0)
                    g_cat = torch.stack(lpips_crops_g, dim=0)
                    w_vec = torch.tensor(
                        lpips_sharps, dtype=torch.float32, device=p_cat.device
                    )
                    with torch.amp.autocast("cuda", dtype=lpips_amp_dtype):
                        lp_raw = lpips_criterion(p_cat, g_cat)
                    if lp_raw.numel() == len(lpips_crops_p):
                        losses["lpips"] = (
                            lp_raw.reshape(-1).float() * w_vec
                        ).mean() * LAMBDA_ORBIT_LPIPS
                    else:
                        losses["lpips"] = (
                            lp_raw.mean().float() * w_vec.mean() * LAMBDA_ORBIT_LPIPS
                        )
                else:
                    lp_terms = []
                    for p_c, g_c, sh_w in zip(lpips_crops_p, lpips_crops_g, lpips_sharps):
                        with torch.amp.autocast("cuda", dtype=lpips_amp_dtype):
                            lp_v = lpips_criterion(p_c.unsqueeze(0), g_c.unsqueeze(0)).mean()
                        lp_terms.append(lp_v.float() * LAMBDA_ORBIT_LPIPS * sh_w)
                    losses["lpips"] = torch.stack(lp_terms).mean()
            roi_meta = None
        else:
            cached_rgb_u8 = getattr(viewpoint_cam, "_cached_rgb_u8", None)
            cached_mask_u8 = getattr(viewpoint_cam, "_cached_mask_u8", None)
            has_fg_mask = (
                cached_mask_u8 is not None
                or getattr(viewpoint_cam, "gt_alpha_mask", None) is not None
            )
            bg_iter = (
                torch.rand(3, dtype=torch.float32, device="cuda") if has_fg_mask else background
            )
            render_pkg = render(
                viewpoint_cam,
                gaussians,
                pipe,
                bg_iter,
                outer_shell=outer_shell,
                lighting_adapter=lighting_adapter,
            )
            image = render_pkg["render"]
            viewspace_point_tensor = render_pkg["viewspace_points"]
            visibility_filter = render_pkg["visibility_filter"]
            vis_filter_for_stats = visibility_filter
            radii = render_pkg["radii"]

            if cached_rgb_u8 is not None:
                gt_image = cached_rgb_u8.float().div_(255.0)
            else:
                gt_image = viewpoint_cam.original_image.cuda(non_blocking=True)
            img_h, img_w = int(image.shape[1]), int(image.shape[2])
            cached_w_u8 = getattr(viewpoint_cam, "_cached_weight_u8", None)
            dyn_cached_pair = dyn_weight_cache.get(int(getattr(viewpoint_cam, "timestep", -1)))
            cached_wq_u8 = dyn_cached_pair[0] if dyn_cached_pair is not None else None
            if (
                cached_w_u8 is not None
                and cached_w_u8.shape[1] == img_h
                and cached_w_u8.shape[2] == img_w
            ):
                weight_map = cached_w_u8.float().div_(255.0)
            elif cached_wq_u8 is not None:
                weight_map = F.interpolate(
                    cached_wq_u8.unsqueeze(0).float().div_(255.0),
                    size=(img_h, img_w),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
            else:
                weight_map = _build_spatial_weight_map(viewpoint_cam, img_h, img_w)

            if has_fg_mask:
                if cached_mask_u8 is not None:
                    alpha_m = cached_mask_u8.float().div_(255.0)
                else:
                    alpha_m = viewpoint_cam.gt_alpha_mask.cuda(non_blocking=True)
                fg_premult = (gt_image - (1.0 - alpha_m)).clamp(0.0, 1.0)
                gt_image = fg_premult + bg_iter[:, None, None] * (1.0 - alpha_m)
                if render_pkg.get("alpha") is not None:
                    cached_aw_u8 = getattr(viewpoint_cam, "_cached_alpha_w_u8", None)
                    cached_awq_u8 = dyn_cached_pair[1] if dyn_cached_pair is not None else None
                    if (
                        cached_aw_u8 is not None
                        and cached_aw_u8.shape[1] == img_h
                        and cached_aw_u8.shape[2] == img_w
                    ):
                        alpha_weight = cached_aw_u8.float().div_(255.0)
                    elif cached_awq_u8 is not None:
                        alpha_weight = F.interpolate(
                            cached_awq_u8.unsqueeze(0).float().div_(255.0),
                            size=(img_h, img_w),
                            mode="bilinear",
                            align_corners=False,
                        ).squeeze(0)
                    else:
                        alpha_weight = _build_alpha_weight_map(viewpoint_cam, img_h, img_w)
                    alpha_w_sum = alpha_weight.sum().clamp_min(64.0)
                    losses["alpha"] = (
                        ((render_pkg["alpha"] - alpha_m).abs() * alpha_weight).sum()
                        / alpha_w_sum
                        * LAMBDA_ALPHA
                    )

            pred_masked = image * weight_map + gt_image.detach() * (1.0 - weight_map)
            abs_err_raw = (image - gt_image).abs()
            abs_err_masked = abs_err_raw * weight_map
            w_rgb_sum = (weight_map.sum() * 3.0).clamp_min(192.0)
            losses["l1"] = abs_err_masked.sum() / w_rgb_sum * (1.0 - opt.lambda_dssim)
            full_ssim_map = ssim_map(pred_masked, gt_image)
            losses["ssim"] = (1.0 - full_ssim_map.mean()) * opt.lambda_dssim

            roi_meta = getattr(viewpoint_cam, "roi_meta", None)
            if isinstance(roi_meta, dict):
                sx = float(img_w) / max(1.0, float(getattr(viewpoint_cam, "orig_width", img_w)))
                sy = float(img_h) / max(1.0, float(getattr(viewpoint_cam, "orig_height", img_h)))
                is_eye_orbit = bool(roi_meta.get("is_orbit", False)) and bool(
                    roi_meta.get("is_eye_level", True)
                )
                orbit_sharp = float(roi_meta.get("orbit_sharpness_score", 1.0) or 1.0)
                orbit_az_abs = abs(float(roi_meta.get("orbit_azimuth_deg", 0.0) or 0.0))
                roi_accum = None
                edge_accum = None
                roi_weight_total = 0.0
                for key, w_roi in (("face_box", 1.5), ("mouth_box", 2.2), ("eyes_box", 2.2)):
                    raw_box = roi_meta.get(key)
                    if isinstance(raw_box, list) and len(raw_box) == 4:
                        scaled_box = _scale_box(raw_box, sx, sy, img_w, img_h)
                        if scaled_box is not None:
                            term = (
                                _patch_l1_ssim_loss(
                                    pred_masked,
                                    gt_image,
                                    scaled_box,
                                    opt.lambda_dssim,
                                    abs_err_map=abs_err_masked,
                                    full_ssim_map=full_ssim_map,
                                )
                                * w_roi
                            )
                            roi_accum = term if roi_accum is None else (roi_accum + term)
                            if is_eye_orbit and orbit_sharp >= 0.30:
                                e_term = (
                                    _patch_sobel_grad_loss(
                                        pred_masked,
                                        gt_image,
                                        scaled_box,
                                        weight_map=weight_map,
                                        multiscale=True,
                                    )
                                    * w_roi
                                    * orbit_sharp
                                )
                                edge_accum = e_term if edge_accum is None else (edge_accum + e_term)
                                # Native-res random 256x256 VGG-LPIPS crop on sharp frontal eye-level
                                # views (eyelids/irises strictly masked to GT where weight_map <= 0.85)
                                if (
                                    key == "face_box"
                                    and lpips_criterion is not None
                                    and iteration >= ORBIT_LPIPS_START_ITER
                                    and (iteration % ORBIT_LPIPS_EVERY_N == 0)
                                    and orbit_az_abs <= 80.0
                                    and orbit_sharp >= 0.35
                                ):
                                    bx0, by0, bx1, by1 = scaled_box
                                    cw = min(ORBIT_LPIPS_CROP_PX, bx1 - bx0)
                                    ch = min(ORBIT_LPIPS_CROP_PX, by1 - by0)
                                    if cw >= 64 and ch >= 64:
                                        rx0 = bx0 + (
                                            random.randint(0, max(0, (bx1 - bx0) - cw))
                                            if (bx1 - bx0) > cw
                                            else 0
                                        )
                                        ry0 = by0 + (
                                            random.randint(0, max(0, (by1 - by0) - ch))
                                            if (by1 - by0) > ch
                                            else 0
                                        )
                                        w_crop = (
                                            weight_map[:, ry0 : ry0 + ch, rx0 : rx0 + cw] > 0.85
                                        ).to(pred_masked.dtype)
                                        p_crop = (
                                            pred_masked[:, ry0 : ry0 + ch, rx0 : rx0 + cw] * w_crop
                                            + gt_image[:, ry0 : ry0 + ch, rx0 : rx0 + cw].detach()
                                            * (1.0 - w_crop)
                                        ).unsqueeze(0)
                                        g_crop = gt_image[
                                            :, ry0 : ry0 + ch, rx0 : rx0 + cw
                                        ].unsqueeze(0)
                                        with torch.amp.autocast("cuda", dtype=lpips_amp_dtype):
                                            lpips_val = lpips_criterion(p_crop, g_crop).mean()
                                        losses["lpips"] = (
                                            lpips_val.float() * LAMBDA_ORBIT_LPIPS * orbit_sharp
                                        )
                            elif (
                                key == "mouth_box"
                                and float(roi_meta.get("lip_open_mm", 0.0) or 0.0) > 3.0
                            ):
                                m_edge = _patch_sobel_grad_loss(
                                    pred_masked, gt_image, scaled_box, weight_map=weight_map
                                )
                                losses["mouth_edge"] = m_edge * LAMBDA_DYN_MOUTH_EDGE
                            elif key == "eyes_box" and LAMBDA_DYN_EYE_EDGE > 0.0:
                                e_edge = _patch_sobel_grad_loss(pred_masked, gt_image, scaled_box)
                                losses["eye_edge"] = e_edge * LAMBDA_DYN_EYE_EDGE
                            roi_weight_total += w_roi
                if roi_accum is not None and roi_weight_total > 0.0:
                    losses["roi"] = roi_accum / max(1.0, roi_weight_total * 0.5)
                if edge_accum is not None and roi_weight_total > 0.0:
                    losses["edge"] = (
                        edge_accum / max(1.0, roi_weight_total)
                    ) * LAMBDA_ORBIT_EDGE

        if gaussians.binding is not None:
            # Run v6.2 branchless visibility masking (zero boolean-indexing CPU-GPU syncs!)
            vis_f = visibility_filter.to(gaussians._xyz.dtype)
            vis_denom = vis_f.sum().clamp_min(1.0)
            if opt.metric_xyz:
                xyz_norm = (gaussians._xyz * gaussians.face_scaling[gaussians.binding]).norm(dim=1)
            else:
                xyz_norm = gaussians._xyz.norm(dim=1)
            losses["xyz"] = (
                (F.relu(xyz_norm - opt.threshold_xyz) * vis_f).sum() / vis_denom * opt.lambda_xyz
            )

            if opt.lambda_scale != 0:
                if opt.metric_scale:
                    sc_pen = F.relu(gaussians.get_scaling - opt.threshold_scale).norm(dim=1)
                else:
                    sc_pen = F.relu(torch.exp(gaussians._scaling) - opt.threshold_scale).norm(dim=1)
                losses["scale"] = (sc_pen * vis_f).sum() / vis_denom * opt.lambda_scale

            if opt.lambda_dynamic_offset != 0:
                losses["dy_off"] = (
                    gaussians.compute_dynamic_offset_loss() * opt.lambda_dynamic_offset
                )

            if opt.lambda_dynamic_offset_std != 0:
                losses["dynamic_offset_std"] = (
                    gaussians.flame_param["dynamic_offset"].std(dim=0).mean()
                    * opt.lambda_dynamic_offset_std
                )

            if opt.lambda_laplacian != 0:
                losses["lap"] = gaussians.compute_laplacian_loss() * opt.lambda_laplacian

            if gaussians.flame_param is not None and "eyes_pose" in gaussians.flame_param:
                ep_ts = gaussians.flame_param["eyes_pose"][[viewpoint_cam.timestep]]
                losses["gaze_conj"] = 2e-3 * (ep_ts[:, :3] - ep_ts[:, 3:6]).pow(2).mean()

        if lighting_adapter is not None and isinstance(roi_meta, dict):
            t_seq_i = int(roi_meta.get("take_index", 0) or 0)
            if t_seq_i >= 1:
                losses["light_reg"] = lighting_adapter.regularization_loss(t_seq_i)

        if (
            int(getattr(viewpoint_cam, "timestep", 0)) > 0
            and hasattr(gaussians, "compute_blendshape_reg_loss")
        ):
            bs_reg = gaussians.compute_blendshape_reg_loss(
                LAMBDA_BS_DXYZ, LAMBDA_BS_DDC, LAMBDA_BS_MLP
            )
            if bs_reg is not None:
                losses["bs_reg"] = bs_reg

        aux = getattr(gaussians, "point_aux", None)
        if aux and "anchor_w" in aux and aux["anchor_w"].shape[0] == gaussians._xyz.shape[0]:
            a_w = aux["anchor_w"]
            s_w = aux["surfel_w"] if "surfel_w" in aux else a_w
            a_sum = a_w.sum().clamp_min(1.0)
            s_sum = s_w.sum().clamp_min(1.0)
            d_dc = (gaussians._features_dc - aux["anchor_dc"]).abs().mean(dim=(1, 2))
            d_rest = (gaussians._features_rest - aux["anchor_rest"]).abs().mean(dim=(1, 2))
            d_op = (gaussians.get_opacity.squeeze(1) - aux["anchor_op"]).abs()
            # Match P0 outer_shell SH1 parity strictly on the seam perimeter (a_w -> 1), while
            # letting the central face core (s_w * (1 - a_w)) keep gentle SH2/SH3 specular gloss!
            if gaussians._features_rest.shape[1] > 3:
                d_sh_high = gaussians._features_rest[:, 3:, :].pow(2).mean(dim=(1, 2))
                d_sh_low = gaussians._features_rest[:, :3, :].pow(2).mean(dim=(1, 2))
            else:
                d_sh_high = torch.zeros_like(d_dc)
                d_sh_low = torch.zeros_like(d_dc)
            perim_mask = a_w >= 0.50
            perim_w = a_w * perim_mask.to(a_w.dtype)
            perim_sum = perim_w.sum().clamp_min(1.0)
            core_a = a_w * (~perim_mask).to(a_w.dtype)
            core_a_sum = core_a.sum().clamp_min(1.0)
            core_skin_w = (s_w * (1.0 - a_w)).clamp_min(0.0)
            core_sum = core_skin_w.sum().clamp_min(1.0)
            seam_anchor_loss = (
                LAMBDA_SEAM_ANCHOR_DC * (perim_w * d_dc).sum()
                + LAMBDA_SEAM_ANCHOR_REST * (perim_w * d_rest).sum()
                + LAMBDA_SEAM_ANCHOR_OPACITY * (perim_w * d_op).sum()
                + LAMBDA_SKIN_SH_HIGH * (perim_w * d_sh_high).sum()
            ) / perim_sum
            core_anchor_loss = (
                LAMBDA_ANCHOR_DC * (core_a * d_dc).sum()
                + LAMBDA_ANCHOR_REST * (core_a * d_rest).sum()
                + LAMBDA_ANCHOR_OPACITY * (core_a * d_op).sum()
            ) / core_a_sum
            losses["anchor"] = (
                seam_anchor_loss
                + core_anchor_loss
                + LAMBDA_CORE_SKIN_SH_HIGH * (core_skin_w * d_sh_high).sum() / core_sum
            )

            if gaussians.binding is not None and gaussians._features_rest.shape[1] > 3:
                sh_reg = torch.zeros((), dtype=d_sh_high.dtype, device=d_sh_high.device)
                oral_m = getattr(gaussians, "oral_cavity_face_mask", None)
                teeth_m = getattr(gaussians, "teeth_face_mask", None)
                if (oral_m is not None and oral_m.numel() > 0) or (
                    teeth_m is not None and teeth_m.numel() > 0
                ):
                    is_ot = torch.zeros_like(d_sh_high, dtype=torch.bool)
                    if oral_m is not None and oral_m.numel() > 0:
                        is_ot = is_ot | oral_m[gaussians.binding]
                    if teeth_m is not None and teeth_m.numel() > 0:
                        is_ot = is_ot | teeth_m[gaussians.binding]
                    is_o = is_ot.to(d_sh_high.dtype)
                    o_den = is_o.sum().clamp_min(1.0)
                    sh_reg = (
                        sh_reg
                        + LAMBDA_ORAL_SH_HIGH * (d_sh_high * is_o).sum() / o_den
                        + LAMBDA_ORAL_SH_LOW * (d_sh_low * is_o).sum() / o_den
                    )
                lip_m = getattr(gaussians, "lips_tight_face_mask", None)
                lid_m = getattr(gaussians, "eyelid_face_mask", None)
                if (lip_m is not None and lip_m.numel() > 0) or (
                    lid_m is not None and lid_m.numel() > 0
                ):
                    is_ll = torch.zeros_like(d_sh_high, dtype=torch.bool)
                    if lip_m is not None and lip_m.numel() > 0:
                        is_ll = is_ll | lip_m[gaussians.binding]
                    if lid_m is not None and lid_m.numel() > 0:
                        is_ll = is_ll | lid_m[gaussians.binding]
                    ll_f = is_ll.to(d_sh_high.dtype)
                    sh_reg = (
                        sh_reg
                        + LAMBDA_LIP_EYELID_SH_HIGH * (d_sh_high * ll_f).sum() / ll_f.sum().clamp_min(1.0)
                    )
                eb_m = getattr(gaussians, "eyeball_face_mask", None)
                if eb_m is not None and eb_m.numel() > 0:
                    eb_f = eb_m[gaussians.binding].to(d_sh_high.dtype)
                    sh_reg = (
                        sh_reg
                        + LAMBDA_EYEBALL_SH_HIGH * (d_sh_high * eb_f).sum() / eb_f.sum().clamp_min(1.0)
                    )
                losses["frontal_sh"] = sh_reg

            # Flat-surfel skin manifold + normal alignment regularization stays 1.0 (s_w) across
            # ALL static skin (branchless, zero CPU-GPU syncs!)
            if gaussians.binding is not None and gaussians.face_scaling is not None:
                sc_all = gaussians.get_scaling
                min_ws, min_ax = sc_all.min(dim=1)
                sf_b = gaussians.face_scaling[gaussians.binding].squeeze(-1)
                surf_h_all = getattr(gaussians, "face_surface_h", None)
                if surf_h_all is not None and surf_h_all.numel() == len(gaussians.flame_model.faces):
                    surf_h_b = surf_h_all[gaussians.binding]
                else:
                    surf_h_b = torch.zeros_like(sf_b)
                normal_off_m = (gaussians._xyz[:, 1] * sf_b - surf_h_b).abs()
                surfel_pen = F.relu(min_ws - SURFEL_SKIN_MAX_THICKNESS_M) + F.relu(
                    normal_off_m - SURFEL_SKIN_OFFSET_TOL_M
                )
                # Align shortest local axis of skin surfels with local triangle normal +Y=(0,1,0)
                q_n = F.normalize(gaussians._rotation, dim=1)
                qw, qx, qy, qz = q_n[:, 0], q_n[:, 1], q_n[:, 2], q_n[:, 3]
                r_y_cols = torch.stack(
                    (2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)),
                    dim=1,
                )
                min_axis_y = r_y_cols.gather(1, min_ax.unsqueeze(1)).squeeze(1).abs()
                normal_align_pen = 1.0 - min_axis_y
                losses["surfel"] = (
                    (s_w * (LAMBDA_SURFEL_FLAT * surfel_pen + LAMBDA_SURFEL_NORMAL * normal_align_pen)).sum()
                    / s_sum
                )
                # Plan A (Run v6.5): push core static skin from translucent 0.15 watercolor soup
                # toward crisp opaque micro-surfels (strictly excludes seam perimeter where
                # Partition-of-Unity requires smooth fractional opacity!).
                if iteration >= OPACITY_BIN_START_ITER and LAMBDA_OPACITY_BIN > 0.0:
                    op_val = gaussians.get_opacity.squeeze(-1)
                    losses["op_bin"] = (
                        LAMBDA_OPACITY_BIN
                        * (core_skin_w * (op_val * (1.0 - op_val))).sum()
                        / core_sum
                    )

        losses["total"] = sum([v for _, v in losses.items()])
        losses["total"].backward()

        # Lock canonical orbit timestep 0 skull/jaw/expression so outer-shell seam stays rigid,
        # while allowing eyes_pose[0] (3D eyeball rotation J_3, J_4) to optimize freely!
        if gaussians.binding is not None and gaussians.flame_param is not None:
            for _param_key in (
                "rotation",
                "neck_pose",
                "jaw_pose",
                "translation",
                "expr",
            ):
                _grad = gaussians.flame_param[_param_key].grad
                if _grad is not None and _grad.shape[0] > 0:
                    _grad[0].zero_()

        iter_end.record()

        with torch.no_grad():
            should_log = (
                iteration % LOG_SYNC_INTERVAL == 0
                or iteration == opt.iterations
                or iteration in testing_iterations
            )
            if should_log:
                tot_val = float(losses["total"].item())
                ema_loss_for_log = (
                    tot_val if ema_loss_for_log == 0.0 else (0.4 * tot_val + 0.6 * ema_loss_for_log)
                )
                postfix = {"Loss": f"{ema_loss_for_log:.{7}f}"}
                if "roi" in losses:
                    postfix["roi"] = f"{losses['roi'].item():.{5}f}"
                if "scale" in losses:
                    postfix["scale"] = f"{losses['scale'].item():.{6}f}"
                if "anchor" in losses:
                    postfix["anchor"] = f"{losses['anchor'].item():.{5}f}"
                if "alpha" in losses:
                    postfix["alpha"] = f"{losses['alpha'].item():.{5}f}"
                postfix["pts"] = str(int(gaussians._xyz.shape[0]))
                progress_bar.set_postfix(postfix)
                step_delta = (
                    (opt.iterations - progress_bar.n)
                    if iteration == opt.iterations
                    else min(LOG_SYNC_INTERVAL, opt.iterations - progress_bar.n)
                )
                if step_delta > 0:
                    progress_bar.update(step_delta)
                if iteration == opt.iterations:
                    progress_bar.close()

                training_report(
                    tb_writer,
                    iteration,
                    losses,
                    iter_start.elapsed_time(iter_end),
                    testing_iterations,
                    scene,
                    render,
                    (pipe, background),
                )
            if iteration in saving_iterations:
                if hasattr(gaussians, "apply_metric_safety_clamps"):
                    gaussians.apply_metric_safety_clamps()
                print(f"[ITER {iteration}] Saving Gaussians ({gaussians._xyz.shape[0]} inner pts)")
                scene.save(iteration)

            if iteration < opt.densify_until_iter:
                gaussians.max_radii2D = torch.where(
                    visibility_filter,
                    torch.maximum(gaussians.max_radii2D, radii),
                    gaussians.max_radii2D,
                )
                gaussians.add_densification_stats(
                    viewspace_point_tensor,
                    vis_filter_for_stats if vis_filter_for_stats is not None else visibility_filter,
                )

                if (
                    iteration > opt.densify_from_iter
                    and iteration % opt.densification_interval == 0
                ):
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    eff_grad_thresh = (
                        opt.densify_grad_threshold * 2.5
                        if gaussians._xyz.shape[0] >= MAX_INNER_SPLATS
                        else opt.densify_grad_threshold
                    )
                    gaussians.densify_and_prune(
                        eff_grad_thresh, 0.005, scene.cameras_extent, size_threshold
                    )
                    if hasattr(gaussians, "apply_metric_safety_clamps"):
                        gaussians.apply_metric_safety_clamps()

                if not getattr(gaussians, "is_warm_started", False) and (
                    iteration % opt.opacity_reset_interval == 0
                    or (dataset.white_background and iteration == opt.densify_from_iter)
                ):
                    gaussians.reset_opacity()

            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
                bs_opt = getattr(gaussians, "bs_optimizer", None)
                if (
                    bs_opt is not None
                    and int(getattr(viewpoint_cam, "timestep", 0)) > 0
                    and iteration > eff_bs_warmup_iter
                ):
                    bs_opt.step()
                    bs_opt.zero_grad(set_to_none=True)
                if lighting_optimizer is not None:
                    lighting_optimizer.step()
                    lighting_optimizer.zero_grad(set_to_none=True)
                if (
                    hasattr(gaussians, "apply_metric_safety_clamps")
                    and (iteration % METRIC_CLAMP_INTERVAL == 0 or iteration == opt.iterations - 1)
                ):
                    gaussians.apply_metric_safety_clamps()

            if iteration in checkpoint_iterations:
                print(f"[ITER {iteration}] Saving Checkpoint")
                torch.save(
                    (gaussians.capture(), iteration),
                    scene.model_path + "/chkpnt" + str(iteration) + ".pth",
                )

    wall_s = _time.perf_counter() - train_wall_t0
    peak_mib = (
        float(torch.cuda.max_memory_allocated()) / (1024**2) if torch.cuda.is_available() else 0.0
    )
    bench = {
        "iterations": int(opt.iterations),
        "wall_seconds": round(wall_s, 2),
        "avg_it_per_sec": round(float(opt.iterations) / max(1e-3, wall_s), 2),
        "peak_vram_mib": round(peak_mib, 1),
        "final_inner_splats": int(gaussians._xyz.shape[0]),
    }
    print(
        f"[Benchmark] 3DGS train finished: {bench['wall_seconds']}s "
        f"({bench['avg_it_per_sec']} it/s), peak VRAM={bench['peak_vram_mib']} MiB, "
        f"inner_splats={bench['final_inner_splats']:,}"
    )
    try:
        with open(os.path.join(scene.model_path, "training_benchmark.json"), "w") as bf:
            _json.dump(bench, bf, indent=2)
    except Exception:
        pass


def prepare_output_and_logger(args):
    if not args.model_path:
        if os.getenv("OAR_JOB_ID"):
            unique_str = os.getenv("OAR_JOB_ID")
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])

    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), "w") as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer


def training_report(
    tb_writer,
    iteration,
    losses,
    elapsed,
    testing_iterations,
    scene: Scene,
    renderFunc,
    renderArgs,
):
    if tb_writer:
        tb_writer.add_scalar("train_loss_patches/l1_loss", losses["l1"].item(), iteration)
        tb_writer.add_scalar("train_loss_patches/ssim_loss", losses["ssim"].item(), iteration)
        if "roi" in losses:
            tb_writer.add_scalar("train_loss_patches/roi_loss", losses["roi"].item(), iteration)
        if "xyz" in losses:
            tb_writer.add_scalar("train_loss_patches/xyz_loss", losses["xyz"].item(), iteration)
        if "scale" in losses:
            tb_writer.add_scalar(
                "train_loss_patches/scale_loss", losses["scale"].item(), iteration
            )
        tb_writer.add_scalar("train_loss_patches/total_loss", losses["total"].item(), iteration)
        tb_writer.add_scalar("iter_time", elapsed, iteration)

    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = (
            {"name": "val", "cameras": scene.getValCameras()},
            {"name": "test", "cameras": scene.getTestCameras()},
        )
        for config in validation_configs:
            if config["cameras"] and len(config["cameras"]) > 0:
                print(f"[ITER {iteration}] Evaluating {config['name']}")
                l1_test = 0.0
                psnr_test = 0.0
                ssim_test = 0.0
                lpips_test = 0.0
                image_cache = []
                gt_image_cache = []
                for idx, viewpoint in tqdm(
                    enumerate(
                        DataLoader(config["cameras"], shuffle=False, batch_size=None, num_workers=4)
                    ),
                    total=len(config["cameras"]),
                ):
                    if scene.gaussians.num_timesteps > 1:
                        scene.gaussians.select_mesh_by_timestep(viewpoint.timestep)
                    image = torch.clamp(
                        renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0
                    )
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                    ssim_test += ssim(image, gt_image).mean().double()
                    image_cache.append(image)
                    gt_image_cache.append(gt_image)
                    if idx == len(config["cameras"]) - 1 or len(image_cache) == 16:
                        batch_img = torch.stack(image_cache, dim=0)
                        batch_gt_img = torch.stack(gt_image_cache, dim=0)
                        lpips_test += lpips(batch_img, batch_gt_img).sum().double()
                        image_cache = []
                        gt_image_cache = []
                psnr_test /= len(config["cameras"])
                l1_test /= len(config["cameras"])
                lpips_test /= len(config["cameras"])
                ssim_test /= len(config["cameras"])
                print(
                    f"[ITER {iteration}] Evaluating {config['name']}: "
                    f"L1 {l1_test:.4f} PSNR {psnr_test:.4f} SSIM {ssim_test:.4f} LPIPS {lpips_test:.4f}"
                )
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6009)
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument(
        "--interval",
        type=int,
        default=60_000,
        help="A shared iteration interval for test and saving results and checkpoints.",
    )
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    args = parser.parse_args(sys.argv[1:])
    if args.interval > op.iterations:
        args.interval = op.iterations // 5
    if len(args.test_iterations) == 0:
        args.test_iterations.extend(list(range(args.interval, args.iterations + 1, args.interval)))
    if len(args.save_iterations) == 0:
        args.save_iterations.extend(list(range(args.interval, args.iterations + 1, args.interval)))
    if len(args.checkpoint_iterations) == 0:
        args.checkpoint_iterations.extend(
            list(range(args.interval, args.iterations + 1, args.interval))
        )

    print("Optimizing " + args.model_path)
    safe_state(args.quiet)
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(
        lp.extract(args),
        op.extract(args),
        pp.extract(args),
        args.test_iterations,
        args.save_iterations,
        args.checkpoint_iterations,
        args.start_checkpoint,
        args.debug_from,
    )
    print("\nTraining complete.")
