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

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp

def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()

def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

_WINDOW_CACHE: dict[tuple[int, int, torch.device, torch.dtype], torch.Tensor] = {}
_SEP_WINDOW_CACHE: dict[
    tuple[int, int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]
] = {}


def _get_separable_windows(
    window_size: int, channel: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (window_size, channel, device, dtype)
    cached = _SEP_WINDOW_CACHE.get(key)
    if cached is not None:
        return cached
    w1d = gaussian(window_size, 1.5).to(device=device, dtype=dtype)
    w_h = w1d.view(1, 1, 1, window_size).expand(channel, 1, 1, window_size).contiguous()
    w_v = w1d.view(1, 1, window_size, 1).expand(channel, 1, window_size, 1).contiguous()
    _SEP_WINDOW_CACHE[key] = (w_h, w_v)
    return w_h, w_v


def ssim_map(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Compute exact per-pixel SSIM map via batched separable 1D Gaussian convolutions.

    Mathematically equivalent to the 2D ``11x11`` Gaussian kernel (``G_2D = g_1D @ g_1D.T``)
    while reducing MACs by 5.5x and kernel launches from 5 to 2.
    """
    squeeze_batch = img1.ndim == 3
    if squeeze_batch:
        x1 = img1.unsqueeze(0)
        x2 = img2.unsqueeze(0)
    else:
        x1 = img1
        x2 = img2
    batch = x1.shape[0]
    channel = x1.shape[1]
    pad = window_size // 2
    w_h, w_v = _get_separable_windows(window_size, channel, x1.device, x1.dtype)

    stacked = torch.cat((x1, x2, x1 * x1, x2 * x2, x1 * x2), dim=0)
    blurred = F.conv2d(stacked, w_h, padding=(0, pad), groups=channel)
    blurred = F.conv2d(blurred, w_v, padding=(pad, 0), groups=channel)
    mu1, mu2, m11, m22, m12 = blurred.split(batch, dim=0)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = m11 - mu1_sq
    sigma2_sq = m22 - mu2_sq
    sigma12 = m12 - mu1_mu2

    c1 = 0.01**2
    c2 = 0.03**2
    out = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return out.squeeze(0) if squeeze_batch else out


def ssim(img1, img2, window_size=11, size_average=True):
    out = ssim_map(img1, img2, window_size=window_size)
    if size_average:
        return out.mean()
    if out.ndim == 3:
        return out.mean()
    return out.mean(1).mean(1).mean(1)


def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_out = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_out.mean()
    else:
        return ssim_out.mean(1).mean(1).mean(1)

