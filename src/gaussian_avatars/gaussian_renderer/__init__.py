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
from typing import Optional, Union
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
try:
    from gsplat import rasterization as _gsplat_rasterization
except ImportError:
    _gsplat_rasterization = None
from roma import quat_product, quat_wxyz_to_xyzw, quat_xyzw_to_wxyz, rotmat_to_unitquat
from scene import GaussianModel, FlameGaussianModel
from flame_model.lbs import batch_rodrigues
from utils.sh_utils import eval_sh


class SequenceLightingAdapter(nn.Module):
    """Differentiable per-take ISP color & 3D-normal directional shading adapter.

    Absorbs cross-capture camera white-balance/exposure shifts and room directional lighting
    differences on dynamic video sequences (``take_index >= 1``) so canonical 3D Gaussians learn
    high-frequency teeth, oral mucosa, and eyeball detail without growing skin shadow blotches.
    """

    def __init__(self, num_sequences: int):
        super().__init__()
        n_seq = max(2, int(num_sequences))
        self.delta_color = nn.Parameter(torch.zeros((n_seq, 3, 3), dtype=torch.float32))
        self.color_bias = nn.Parameter(torch.zeros((n_seq, 3), dtype=torch.float32))
        self.normal_light = nn.Parameter(torch.zeros((n_seq, 3), dtype=torch.float32))

    def forward_splat_colors(
        self,
        raw_rgb: torch.Tensor,
        splat_normals: torch.Tensor,
        take_index: int,
    ) -> torch.Tensor:
        if take_index <= 0 or take_index >= int(self.delta_color.shape[0]):
            return raw_rgb
        dc = 0.12 * torch.tanh(self.delta_color[take_index])
        cb = 0.05 * torch.tanh(self.color_bias[take_index])
        nl = 0.12 * torch.tanh(self.normal_light[take_index])
        mat = torch.eye(3, device=raw_rgb.device, dtype=raw_rgb.dtype) + dc
        shade = (1.0 + (splat_normals @ nl)).clamp(0.86, 1.14).unsqueeze(1)
        return ((raw_rgb @ mat.T) * shade + cb.unsqueeze(0)).clamp_min(0.0)

    def forward_image(
        self,
        image_chw: torch.Tensor,
        take_index: int,
    ) -> torch.Tensor:
        """Fast 2D image-space per-take ISP affine color + bias adapter (keeps CUDA SH kernel!)."""
        if take_index <= 0 or take_index >= int(self.delta_color.shape[0]):
            return image_chw
        dc = 0.12 * torch.tanh(self.delta_color[take_index])
        cb = 0.05 * torch.tanh(self.color_bias[take_index])
        mat = torch.eye(3, device=image_chw.device, dtype=image_chw.dtype) + dc
        out = torch.einsum("ij,jhw->ihw", mat, image_chw) + cb[:, None, None]
        return out.clamp_min(0.0)

    def regularization_loss(self, take_index: int) -> torch.Tensor:
        if take_index <= 0 or take_index >= int(self.delta_color.shape[0]):
            return self.delta_color.new_zeros(())
        return 5e-2 * (
            self.delta_color[take_index].pow(2).mean()
            + self.color_bias[take_index].pow(2).mean()
            + self.normal_light[take_index].pow(2).mean()
        )


class OuterShellCoRasterState:
    """Frozen P0 360-degree outer-shell Gaussians on GPU for in-training seam co-rasterization."""

    def __init__(self, npz_path: str, gaussians: FlameGaussianModel):
        with np.load(npz_path) as data:
            pos_up = np.asarray(data["outer_pos_up"], dtype=np.float32)
            quat_up = np.asarray(data["outer_quat_up_wxyz"], dtype=np.float32)
            scale_up = np.asarray(data["outer_scale_up"], dtype=np.float32)
            opacity = np.asarray(data["outer_opacity"], dtype=np.float32).reshape(-1, 1)
            dc = np.asarray(data["outer_dc"], dtype=np.float32)[:, None, :]
            sh_rest = (
                np.asarray(data["outer_sh_rest_cm"], dtype=np.float32)
                .reshape(-1, 3, 15)
                .transpose(0, 2, 1)
            )
            head_w = np.asarray(data["outer_head_weight"], dtype=np.float32)

        self.pos_up = torch.from_numpy(pos_up).cuda()
        self.quat_up = torch.nn.functional.normalize(torch.from_numpy(quat_up).cuda(), dim=1)
        self.scale_up = torch.from_numpy(scale_up).cuda()
        self.opacity = torch.from_numpy(opacity).cuda()
        self.shs = torch.from_numpy(np.concatenate([dc, sh_rest], axis=1)).contiguous().cuda()

        head_mask = torch.from_numpy(head_w >= 0.45).cuda()
        self.head_pos_up = self.pos_up[head_mask]
        self.head_quat_up = self.quat_up[head_mask]
        self.head_scale_up = self.scale_up[head_mask]
        self.head_opacity = self.opacity[head_mask]
        self.head_shs = self.shs[head_mask]

        with torch.no_grad():
            fm = gaussians.flame_model
            fp = gaussians.flame_param
            n_shape = gaussians.n_shape
            v_shaped = (
                fm.v_template
                + torch.einsum("l,vkl->vk", fp["shape"][:n_shape], fm.shapedirs[:, :, :n_shape])
                + fp["static_offset"][0]
            )
            joints = fm.J_regressor @ v_shaped
            self.j0 = joints[0].detach().clone()
            self.j1 = joints[1].detach().clone()
            self.t0 = fp["translation"][0].detach().clone()

    def get_posed_outer(self, gaussians: FlameGaussianModel, timestep: int):
        """Return ``(xyz, opacity, scale, rot_wxyz, shs)`` of frozen outer splats for ``timestep``."""
        if timestep == 0:
            return self.pos_up, self.opacity, self.scale_up, self.quat_up, self.shs

        with torch.no_grad():
            fp = gaussians.flame_param
            rot_t = fp["rotation"][[timestep]]
            neck_t = fp["neck_pose"][[timestep]]
            trans_t = fp["translation"][timestep]
            r0 = batch_rodrigues(rot_t)[0]
            r1 = batch_rodrigues(neck_t)[0]
            r_head = r0 @ r1
            pivot0 = self.j1 + self.t0
            rel = self.head_pos_up - pivot0[None, :]
            new_pivot = self.j0 + (r0 @ (self.j1 - self.j0)) + trans_t
            posed_xyz = (rel @ r_head.T) + new_pivot[None, :]

            q_head_xyzw = rotmat_to_unitquat(r_head[None, :, :])[0]
            qw, qx, qy, qz = q_head_xyzw[3], q_head_xyzw[0], q_head_xyzw[1], q_head_xyzw[2]
            hq = self.head_quat_up
            hw, hx, hy, hz = hq[:, 0], hq[:, 1], hq[:, 2], hq[:, 3]
            posed_quat = torch.stack(
                (
                    qw * hw - qx * hx - qy * hy - qz * hz,
                    qw * hx + qx * hw + qy * hz - qz * hy,
                    qw * hy - qx * hz + qy * hw + qz * hx,
                    qw * hz + qx * hy - qy * hx + qz * hw,
                ),
                dim=1,
            )
        return posed_xyz, self.head_opacity, self.head_scale_up, posed_quat, self.head_shs


def _reduce_gsplat_radii(raw_radii: torch.Tensor, *, packed: bool = False) -> torch.Tensor:
    """Normalize gsplat ``meta['radii']`` across v1.4/v1.5+ and packed/unpacked layouts.

    - Unpacked (``packed=False``): v1.4 returns ``(C, N)``, v1.5+ returns ``(C, N, 2)``.
    - Packed (``packed=True``): v1.4 returns ``(nnz,)``, v1.5+ returns ``(nnz, 2)``.
    """
    is_2d_axes = (raw_radii.ndim == 2) if packed else (raw_radii.ndim == 3)
    if is_2d_axes:
        vis = raw_radii.amin(dim=-1) > 0
        return torch.where(vis, raw_radii.amax(dim=-1), torch.zeros_like(raw_radii[..., 0]))
    return raw_radii


def _unpack_packed_radii(
    raw_radii: torch.Tensor,
    camera_ids: torch.Tensor,
    gaussian_ids: torch.Tensor,
    num_cams: int,
    n_inner: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scatter packed gsplat radii into dense ``(C, n_inner)`` & ``(n_inner,)`` plus ``(nnz,)`` vis."""
    scalar_r = _reduce_gsplat_radii(raw_radii, packed=True).to(dtype=torch.float32)
    packed_vis = scalar_r > 0
    inner_m = (gaussian_ids < n_inner) & packed_vis
    radii_batch = scalar_r.new_zeros((num_cams, n_inner))
    if inner_m.any():
        c_idx = camera_ids[inner_m].to(dtype=torch.long)
        g_idx = gaussian_ids[inner_m].to(dtype=torch.long)
        radii_batch[c_idx, g_idx] = scalar_r[inner_m]
    radii_max = radii_batch.amax(dim=0)
    return radii_batch, radii_max, packed_vis


def render(
    viewpoint_camera,
    pc: Union[GaussianModel, FlameGaussianModel],
    pipe,
    bg_color: torch.Tensor,
    scaling_modifier=1.0,
    override_color=None,
    outer_shell: Optional[OuterShellCoRasterState] = None,
    lighting_adapter: Optional[SequenceLightingAdapter] = None,
):
    """Render trainable inner FLAME Gaussians (optionally co-rasterized with frozen P0 outer shell)."""
    inner_xyz = pc.get_xyz
    n_inner = int(inner_xyz.shape[0])
    inner_opacity = pc.get_opacity

    use_outer = (
        outer_shell is not None
        and override_color is None
        and not pipe.compute_cov3D_python
        and getattr(viewpoint_camera, "timestep", None) is not None
    )

    if use_outer:
        o_xyz, o_opac, o_scales, o_rots, o_shs = outer_shell.get_posed_outer(
            pc, int(viewpoint_camera.timestep)
        )
        means3D = torch.cat([inner_xyz, o_xyz], dim=0)
        opacity = torch.cat([inner_opacity, o_opac], dim=0)
        scales = torch.cat([pc.get_scaling, o_scales], dim=0)
        rotations = torch.cat([pc.get_rotation, o_rots], dim=0)
        cov3D_precomp = None
    else:
        means3D = inner_xyz
        opacity = inner_opacity
        scales = None
        rotations = None
        cov3D_precomp = None
        if pipe.compute_cov3D_python:
            cov3D_precomp = pc.get_covariance(scaling_modifier)
        else:
            scales = pc.get_scaling
            rotations = pc.get_rotation

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    roi_meta = getattr(viewpoint_camera, "roi_meta", None)
    take_index = (
        int(roi_meta.get("take_index", 0))
        if isinstance(roi_meta, dict) and roi_meta.get("take_index") is not None
        else 0
    )
    use_lighting_adapter = (
        lighting_adapter is not None and take_index >= 1 and override_color is None
    )

    if (
        _gsplat_rasterization is not None
        and override_color is None
        and not pipe.compute_cov3D_python
        and not pipe.convert_SHs_python
        and scaling_modifier == 1.0
        and not pipe.debug
    ):
        W = int(viewpoint_camera.image_width)
        H = int(viewpoint_camera.image_height)
        g_cache = getattr(viewpoint_camera, "_gsplat_cam_cache", None)
        if g_cache is None:
            w2c = viewpoint_camera.world_view_transform.transpose(0, 1).cuda().unsqueeze(0)
            fx = 0.5 * W / tanfovx
            fy = 0.5 * H / tanfovy
            K = torch.tensor(
                [[[fx, 0.0, W * 0.5], [0.0, fy, H * 0.5], [0.0, 0.0, 1.0]]],
                device="cuda",
                dtype=torch.float32,
            )
            g_cache = (w2c, K)
            viewpoint_camera._gsplat_cam_cache = g_cache
        w2c, K = g_cache

        all_features = (
            torch.cat([pc.get_features, o_shs], dim=0) if use_outer else pc.get_features
        )
        colors, alphas, meta = _gsplat_rasterization(
            means=means3D,
            quats=rotations,
            scales=scales,
            opacities=opacity.squeeze(-1),
            colors=all_features,
            viewmats=w2c,
            Ks=K,
            width=W,
            height=H,
            sh_degree=pc.active_sh_degree,
            backgrounds=None,
            packed=True,
            absgrad=False,
            eps2d=0.3,
        )
        rendered_alpha = alphas[0].permute(2, 0, 1)
        rendered_image = (
            colors[0].permute(2, 0, 1) + (1.0 - rendered_alpha) * bg_color[:, None, None]
        )
        means2d = meta["means2d"]
        if means2d.requires_grad:
            means2d.retain_grad()
        means2d._ndc_scale = (W * 0.5, H * 0.5)
        if use_lighting_adapter and lighting_adapter is not None:
            rendered_image = lighting_adapter.forward_image(rendered_image, take_index)
        _, radii_inner, packed_vis = _unpack_packed_radii(
            meta["radii"], meta["camera_ids"], meta["gaussian_ids"], 1, n_inner
        )
        means2d._packed_gaussian_ids = meta["gaussian_ids"]
        means2d._packed_vis = packed_vis
        means2d._packed_batch_size = 1
        return {
            "render": rendered_image,
            "alpha": rendered_alpha,
            "viewspace_points": means2d,
            "visibility_filter": radii_inner > 0,
            "radii": radii_inner,
        }

    screenspace_points = (
        torch.zeros_like(means3D, dtype=means3D.dtype, requires_grad=True, device="cuda") + 0
    )
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform.cuda(),
        projmatrix=viewpoint_camera.full_proj_transform.cuda(),
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center.cuda(),
        prefiltered=False,
        debug=pipe.debug,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    shs = None
    colors_precomp = None
    if override_color is None:
        all_features = (
            torch.cat([pc.get_features, o_shs], dim=0) if use_outer else pc.get_features
        )
        if pipe.convert_SHs_python:
            shs_view = all_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1) ** 2)
            dir_pp = means3D - viewpoint_camera.camera_center.cuda().repeat(
                all_features.shape[0], 1
            )
            dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True).clamp_min(1e-8)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            # Always keep fused CUDA SH kernel active (even on dynamic takes with lighting_adapter!)
            # instead of running eager Python eval_sh over 520k splats on 44% of iterations!
            shs = all_features
    else:
        colors_precomp = override_color

    _r_out = rasterizer(
        means3D=means3D,
        means2D=screenspace_points,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
    )
    rendered_image, radii_all = _r_out[0], _r_out[1]
    rendered_alpha = _r_out[3] if isinstance(_r_out, tuple) and len(_r_out) >= 4 else None
    if use_lighting_adapter and lighting_adapter is not None:
        rendered_image = lighting_adapter.forward_image(rendered_image, take_index)
    radii_inner = radii_all[:n_inner]

    return {
        "render": rendered_image,
        "alpha": rendered_alpha,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii_inner > 0,
        "radii": radii_inner,
    }


def render_batch(
    viewpoint_cameras: list,
    pc: Union[GaussianModel, FlameGaussianModel],
    pipe,
    bg_colors: torch.Tensor,
    outer_shell: Optional[OuterShellCoRasterState] = None,
):
    """Batch-parallel multi-camera rasterization for static orbit views sharing ``timestep == 0``.

    When ``gsplat`` is installed and all cameras share the same ``(W, H)`` and ``timestep == 0``,
    evaluates Gaussian activations and outer-shell concatenation ONCE and rasterizes all ``B``
    views in a single ``gsplat.rasterization`` kernel call. Gracefully falls back to sequential
    ``render(...)`` stacking otherwise.
    """
    bsz = len(viewpoint_cameras)
    if bsz == 0:
        raise ValueError("render_batch requires at least one camera")

    first_cam = viewpoint_cameras[0]
    W = int(first_cam.image_width)
    H = int(first_cam.image_height)
    same_res = all(
        int(c.image_width) == W and int(c.image_height) == H for c in viewpoint_cameras
    )
    all_orbit_ts0 = all(int(getattr(c, "timestep", -1)) == 0 for c in viewpoint_cameras)

    if (
        _gsplat_rasterization is not None
        and same_res
        and all_orbit_ts0
        and not pipe.compute_cov3D_python
        and not pipe.convert_SHs_python
        and not pipe.debug
    ):
        inner_xyz = pc.get_xyz
        n_inner = int(inner_xyz.shape[0])
        inner_opacity = pc.get_opacity
        use_outer = outer_shell is not None
        if use_outer and outer_shell is not None:
            o_xyz, o_opac, o_scales, o_rots, o_shs = outer_shell.get_posed_outer(pc, 0)
            means3D = torch.cat([inner_xyz, o_xyz], dim=0)
            opacity = torch.cat([inner_opacity, o_opac], dim=0)
            scales = torch.cat([pc.get_scaling, o_scales], dim=0)
            rotations = torch.cat([pc.get_rotation, o_rots], dim=0)
            all_features = torch.cat([pc.get_features, o_shs], dim=0)
        else:
            means3D = inner_xyz
            opacity = inner_opacity
            scales = pc.get_scaling
            rotations = pc.get_rotation
            all_features = pc.get_features

        w2c_list = []
        k_list = []
        for cam in viewpoint_cameras:
            g_cache = getattr(cam, "_gsplat_cam_cache", None)
            if g_cache is None:
                tanfovx = math.tan(cam.FoVx * 0.5)
                tanfovy = math.tan(cam.FoVy * 0.5)
                w2c = cam.world_view_transform.transpose(0, 1).cuda().unsqueeze(0)
                fx = 0.5 * W / tanfovx
                fy = 0.5 * H / tanfovy
                K = torch.tensor(
                    [[[fx, 0.0, W * 0.5], [0.0, fy, H * 0.5], [0.0, 0.0, 1.0]]],
                    device="cuda",
                    dtype=torch.float32,
                )
                g_cache = (w2c, K)
                cam._gsplat_cam_cache = g_cache
            w2c_list.append(g_cache[0])
            k_list.append(g_cache[1])

        viewmats = torch.cat(w2c_list, dim=0)
        Ks = torch.cat(k_list, dim=0)
        colors, alphas, meta = _gsplat_rasterization(
            means=means3D,
            quats=rotations,
            scales=scales,
            opacities=opacity.squeeze(-1),
            colors=all_features,
            viewmats=viewmats,
            Ks=Ks,
            width=W,
            height=H,
            sh_degree=pc.active_sh_degree,
            backgrounds=None,
            packed=True,
            absgrad=False,
            eps2d=0.3,
        )
        rendered_alphas = alphas.permute(0, 3, 1, 2)
        rendered_images = (
            colors.permute(0, 3, 1, 2)
            + (1.0 - rendered_alphas) * bg_colors[:, :, None, None]
        )
        means2d = meta["means2d"]
        if means2d.requires_grad:
            means2d.retain_grad()
        means2d._ndc_scale = (W * 0.5, H * 0.5)
        radii_batch, radii_max, packed_vis = _unpack_packed_radii(
            meta["radii"], meta["camera_ids"], meta["gaussian_ids"], bsz, n_inner
        )
        means2d._packed_gaussian_ids = meta["gaussian_ids"]
        means2d._packed_vis = packed_vis
        means2d._packed_batch_size = bsz
        return {
            "render": rendered_images,
            "alpha": rendered_alphas,
            "viewspace_points": means2d,
            "visibility_filter": radii_max > 0,
            "visibility_filter_batch": radii_batch > 0,
            "radii": radii_max,
        }

    # Fallback: sequential single-view render + stack
    renders = []
    alphas_list = []
    vis_list = []
    radii_list = []
    last_vs = None
    for idx, cam in enumerate(viewpoint_cameras):
        pkg = render(cam, pc, pipe, bg_colors[idx], outer_shell=outer_shell)
        renders.append(pkg["render"])
        if pkg.get("alpha") is not None:
            alphas_list.append(pkg["alpha"])
        vis_list.append(pkg["visibility_filter"])
        radii_list.append(pkg["radii"])
        last_vs = pkg["viewspace_points"]
    radii_stack = torch.stack(radii_list, dim=0)
    vis_stack = torch.stack(vis_list, dim=0)
    return {
        "render": torch.stack(renders, dim=0),
        "alpha": torch.stack(alphas_list, dim=0) if len(alphas_list) == bsz else None,
        "viewspace_points": last_vs,
        "visibility_filter": vis_stack.any(dim=0),
        "visibility_filter_batch": vis_stack,
        "radii": radii_stack.amax(dim=0).to(dtype=torch.float32),
    }
