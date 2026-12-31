# 
# Toyota Motor Europe NV/SA and its affiliated companies retain all intellectual 
# property and proprietary rights in and to this software and related documentation. 
# Any commercial use, reproduction, disclosure or distribution of this software and 
# related documentation without an express license agreement from Toyota Motor Europe NV/SA 
# is strictly prohibited.
#

from pathlib import Path
import numpy as np
import torch
from torch import nn
# from vht.model.flame import FlameHead
from flame_model.flame import FlameHead

from .gaussian_model import GaussianModel
from .reduced_blendshapes import (
    BS_DEFAULT_K,
    BS_MAX_DDC,
    BS_MAX_WORLD_DXYZ_M,
    ReducedBlendshapeMLP,
    build_blendshape_cond,
)
from utils.graphics_utils import compute_face_orientation
# from pytorch3d.transforms import matrix_to_quaternion
from roma import rotmat_to_unitquat, quat_xyzw_to_wxyz

# Run v6.1 GNM-parity densification caps: keep 4.5x skin budget in core face for pores/brows/nose,
# lock seam-perimeter exterior skin to 1.15x so cheek seams never build opaque walls, keep silky
# eye-skin guardrail (1.25), and restore lips_tight (6.5) so lower-lip/mentolabial stays dense!
DENSIFY_GROWTH_SKIN = 4.5
DENSIFY_GROWTH_SEAM_SKIN = 1.15
DENSIFY_GROWTH_EYE_SKIN = 1.25
DENSIFY_GROWTH_LIPS = 6.5
DENSIFY_GROWTH_LEARNABLE = 7.5
DENSIFY_MIN_CAP_SKIN = 4.0
DENSIFY_MIN_CAP_SEAM_SKIN = 1.0
DENSIFY_MIN_CAP_LIPS = 6.0
DENSIFY_MIN_CAP_LEARNABLE = 10.0


class FlameGaussianModel(GaussianModel):
    def __init__(
        self,
        sh_degree: int,
        disable_flame_static_offset=False,
        not_finetune_flame_params=False,
        n_shape=300,
        n_expr=100,
        enable_reduced_blendshapes=False,
        num_blendshape_bases=BS_DEFAULT_K,
    ):
        super().__init__(sh_degree)

        self.disable_flame_static_offset = disable_flame_static_offset
        self.not_finetune_flame_params = not_finetune_flame_params
        self.n_shape = n_shape
        self.n_expr = n_expr
        self.enable_reduced_blendshapes = bool(enable_reduced_blendshapes)
        self.num_blendshape_bases = int(num_blendshape_bases)

        self.flame_model = FlameHead(
            n_shape, 
            n_expr,
            add_teeth=True,
        ).cuda()
        self.flame_param = None
        self.flame_param_orig = None
        self.is_warm_started = False
        self.eye_region_face_mask = None
        self.oral_cavity_face_mask = None
        self.eyeball_face_mask = None
        self.eyelid_face_mask = None
        self.teeth_face_mask = None
        self.lips_tight_face_mask = None
        self.dynamic_blend_face_mask = None
        self.face_surface_h = None
        self.face_w_in = None
        self.bs_mlp = (
            ReducedBlendshapeMLP(num_bases=self.num_blendshape_bases).cuda()
            if self.enable_reduced_blendshapes
            else None
        )
        self.bs_optimizer = None
        self._bs_active_idx = None
        self._active_bs_weights = None
        self._bs_frozen = False

        # binding is initialized once the mesh topology is known
        if self.binding is None:
            self.binding = torch.arange(len(self.flame_model.faces)).cuda()
            self.binding_counter = torch.ones(len(self.flame_model.faces), dtype=torch.int32).cuda()

    def set_active_faces(self, active_face_indices, eye_region_face_mask=None):
        total_faces = len(self.flame_model.faces)
        active_t = torch.as_tensor(active_face_indices, dtype=torch.long, device="cuda")
        self.binding = active_t
        self.binding_counter = torch.zeros(total_faces, dtype=torch.int32, device="cuda")
        self.binding_counter[active_t] = 1
        if eye_region_face_mask is not None:
            self.eye_region_face_mask = torch.as_tensor(
                eye_region_face_mask, dtype=torch.bool, device="cuda"
            )

    def warm_start_from_outer_shell_npz(self, npz_path: str, spatial_lr_scale: float):
        self.spatial_lr_scale = spatial_lr_scale
        total_faces = len(self.flame_model.faces)
        with np.load(npz_path) as data:
            inner_xyz = np.asarray(data["inner_local_xyz"], dtype=np.float32)
            inner_rot = np.asarray(data["inner_local_rot_wxyz"], dtype=np.float32)
            inner_scale = np.asarray(data["inner_local_scale"], dtype=np.float32)
            inner_opacity = np.asarray(data["inner_opacity"], dtype=np.float32)
            inner_dc = np.asarray(data["inner_dc"], dtype=np.float32)
            inner_rest_cm = np.asarray(data["inner_sh_rest_cm"], dtype=np.float32)
            inner_bind = np.asarray(data["inner_binding"], dtype=np.int64)
            if "eye_region_face_mask" in data:
                self.eye_region_face_mask = torch.from_numpy(
                    np.asarray(data["eye_region_face_mask"], dtype=np.bool_)
                ).to(dtype=torch.bool, device="cuda")
            inner_anchor_w = (
                np.asarray(data["inner_anchor_weight"], dtype=np.float32)
                if "inner_anchor_weight" in data
                else None
            )
            inner_surfel_w = (
                np.asarray(data["inner_surfel_weight"], dtype=np.float32)
                if "inner_surfel_weight" in data
                else None
            )
            learnable_faces = (
                np.asarray(data["learnable_face_mask"], dtype=np.bool_)
                if "learnable_face_mask" in data
                else None
            )
            if "oral_cavity_face_mask" in data:
                self.oral_cavity_face_mask = torch.from_numpy(
                    np.asarray(data["oral_cavity_face_mask"], dtype=np.bool_)
                ).to(dtype=torch.bool, device="cuda")
            for mask_attr in (
                "eyeball_face_mask",
                "eyelid_face_mask",
                "teeth_face_mask",
                "lips_tight_face_mask",
            ):
                if mask_attr in data:
                    arr = np.asarray(data[mask_attr], dtype=np.bool_)
                    if arr.size == total_faces:
                        setattr(
                            self,
                            mask_attr,
                            torch.from_numpy(arr).to(dtype=torch.bool, device="cuda"),
                        )
            if "face_surface_h" in data:
                self.face_surface_h = torch.from_numpy(
                    np.asarray(data["face_surface_h"], dtype=np.float32)
                ).to(dtype=torch.float32, device="cuda")
            if "face_w_in" in data:
                arr_w = np.asarray(data["face_w_in"], dtype=np.float32)
                if arr_w.size == total_faces:
                    self.face_w_in = torch.from_numpy(arr_w).to(dtype=torch.float32, device="cuda")
            if "dynamic_blend_face_mask" in data:
                arr_dyn = np.asarray(data["dynamic_blend_face_mask"], dtype=np.bool_)
                if arr_dyn.size == total_faces:
                    self.dynamic_blend_face_mask = torch.from_numpy(arr_dyn).to(
                        dtype=torch.bool, device="cuda"
                    )

        n_pts = int(inner_xyz.shape[0])
        binding_t = torch.from_numpy(inner_bind).to(dtype=torch.long, device="cuda")
        self.binding = binding_t
        self.binding_counter = torch.bincount(binding_t, minlength=total_faces).to(
            dtype=torch.int32, device="cuda"
        )

        dc_t = torch.from_numpy(inner_dc).float().cuda().unsqueeze(1).contiguous()
        n_sh_rest = (self.max_sh_degree + 1) ** 2 - 1
        rest_3_15 = inner_rest_cm.reshape(n_pts, 3, 15).transpose(0, 2, 1)
        rest_full = np.zeros((n_pts, n_sh_rest, 3), dtype=np.float32)
        copy_k = min(n_sh_rest, 15)
        rest_full[:, :copy_k, :] = rest_3_15[:, :copy_k, :]

        scales_t = torch.log(torch.from_numpy(inner_scale).float().cuda().clamp_min(1e-6))
        rots_t = torch.nn.functional.normalize(
            torch.from_numpy(inner_rot).float().cuda(), dim=1
        )
        op_clamped = (
            torch.from_numpy(inner_opacity).float().cuda().unsqueeze(1).clamp(1e-4, 0.9999)
        )
        # Run v6.4 anatomical oral/teeth ownership: boost unanchored teeth & oral mucosa starter
        # opacity so real 3D dental-arch splats immediately capture open-mouth gradients instead of
        # being occluded/hijacked by stretched outer-lip splats.
        if inner_anchor_w is not None and inner_anchor_w.shape[0] == n_pts:
            unanchored = torch.from_numpy(inner_anchor_w <= 0.0).to(device="cuda")
            if self.teeth_face_mask is not None and self.teeth_face_mask.numel() == total_faces:
                is_t_seed = unanchored & self.teeth_face_mask[binding_t]
                op_clamped = torch.where(
                    is_t_seed.unsqueeze(1), torch.clamp_min(op_clamped, 0.58), op_clamped
                )
            if (
                self.oral_cavity_face_mask is not None
                and self.oral_cavity_face_mask.numel() == total_faces
            ):
                is_o_seed = unanchored & self.oral_cavity_face_mask[binding_t]
                op_clamped = torch.where(
                    is_o_seed.unsqueeze(1), torch.clamp_min(op_clamped, 0.50), op_clamped
                )
        op_raw = self.inverse_opacity_activation(op_clamped)

        self._xyz = nn.Parameter(torch.from_numpy(inner_xyz).float().cuda().requires_grad_(True))
        self._features_dc = nn.Parameter(dc_t.requires_grad_(True))
        self._features_rest = nn.Parameter(
            torch.from_numpy(rest_full).float().cuda().contiguous().requires_grad_(True)
        )
        self._scaling = nn.Parameter(scales_t.requires_grad_(True))
        self._rotation = nn.Parameter(rots_t.requires_grad_(True))
        self._opacity = nn.Parameter(op_raw.requires_grad_(True))
        self.max_radii2D = torch.zeros((n_pts,), device="cuda")
        self.active_sh_degree = self.max_sh_degree
        self.is_warm_started = True

        # Run v4 single-source skin: remember P0 appearance of anchored splats (kept in sync through
        # densify/prune by GaussianModel.point_aux) and cap per-face densification so face skin is
        # refined rather than re-grown from low-resolution video.
        self.point_aux = {}
        if inner_anchor_w is not None and inner_anchor_w.shape[0] == n_pts:
            surfel_arr = (
                inner_surfel_w
                if inner_surfel_w is not None and inner_surfel_w.shape[0] == n_pts
                else inner_anchor_w
            )
            self.point_aux = {
                "anchor_w": torch.from_numpy(inner_anchor_w).float().cuda(),
                "surfel_w": torch.from_numpy(surfel_arr).float().cuda(),
                "anchor_dc": self._features_dc.detach().clone(),
                "anchor_rest": self._features_rest.detach().clone(),
                "anchor_op": op_clamped.squeeze(1).detach().clone(),
            }
        if self.enable_reduced_blendshapes:
            self._bs_delta = nn.Parameter(
                torch.zeros((n_pts, self.num_blendshape_bases, 6), dtype=torch.float32, device="cuda")
                .requires_grad_(True)
            )
            # Enforce surgical mouth-only mask (lips_tight | oral_cavity | teeth) even when loading
            # cached outer_shell.npz archives whose older dynamic_blend_face_mask included skin!
            mouth_only_m = torch.zeros((total_faces,), dtype=torch.bool, device="cuda")
            for _attr in ("lips_tight_face_mask", "oral_cavity_face_mask", "teeth_face_mask"):
                _m = getattr(self, _attr, None)
                if _m is not None and _m.numel() == total_faces:
                    mouth_only_m = mouth_only_m | _m
            if self.eyeball_face_mask is not None and self.eyeball_face_mask.numel() == total_faces:
                mouth_only_m = mouth_only_m & (~self.eyeball_face_mask)
            if (
                self.dynamic_blend_face_mask is not None
                and self.dynamic_blend_face_mask.numel() == total_faces
                and mouth_only_m.any()
            ):
                eff_dyn_mask = self.dynamic_blend_face_mask & mouth_only_m
            elif mouth_only_m.any():
                eff_dyn_mask = mouth_only_m
            elif (
                self.dynamic_blend_face_mask is not None
                and self.dynamic_blend_face_mask.numel() == total_faces
            ):
                eff_dyn_mask = self.dynamic_blend_face_mask
            else:
                eff_dyn_mask = torch.zeros((total_faces,), dtype=torch.bool, device="cuda")
            self.dynamic_blend_face_mask = eff_dyn_mask
            bs_mask_t = eff_dyn_mask[binding_t].to(dtype=torch.float32)
            self.point_aux["bs_mask"] = bs_mask_t
            self._refresh_bs_active_idx()
            active_bs_cnt = int(self._bs_active_idx.numel()) if self._bs_active_idx is not None else 0
            print(
                f"[Blendshapes] Enabled mouth-only ReducedBlendshapeMLP (K={self.num_blendshape_bases}) "
                f"on {active_bs_cnt:,}/{n_pts:,} lip/oral/teeth splats"
            )
        counts = self.binding_counter.float()
        growth = torch.full_like(counts, DENSIFY_GROWTH_SKIN)
        min_cap = torch.full_like(counts, DENSIFY_MIN_CAP_SKIN)
        if self.face_w_in is not None and self.face_w_in.numel() == total_faces:
            seam_skin = self.face_w_in < 0.78
            growth[seam_skin] = DENSIFY_GROWTH_SEAM_SKIN
            min_cap[seam_skin] = DENSIFY_MIN_CAP_SEAM_SKIN
        if self.eye_region_face_mask is not None and self.eye_region_face_mask.numel() == total_faces:
            growth[self.eye_region_face_mask] = DENSIFY_GROWTH_EYE_SKIN
        if learnable_faces is not None and learnable_faces.shape[0] == total_faces:
            learn_t = torch.from_numpy(learnable_faces).to(device="cuda")
            growth[learn_t] = DENSIFY_GROWTH_LEARNABLE
            min_cap[learn_t] = DENSIFY_MIN_CAP_LEARNABLE
        if self.lips_tight_face_mask is not None and self.lips_tight_face_mask.numel() == total_faces:
            growth[self.lips_tight_face_mask] = DENSIFY_GROWTH_LIPS
            min_cap[self.lips_tight_face_mask] = DENSIFY_MIN_CAP_LIPS
        self.face_densify_cap = torch.maximum(torch.ceil(counts * growth), min_cap).to(torch.int32)

        self.select_mesh_by_timestep(0)
        print(
            f"[OuterShell] Warm-started {n_pts} inner FLAME Gaussians from P0 + oral seeds "
            f"(SH degree {self.active_sh_degree}); anchored="
            f"{int((self.point_aux['anchor_w'] > 0).sum()) if self.point_aux else 0}"
        )

    def apply_metric_safety_clamps(
        self,
        min_world_scale=0.00010,
        max_skin_world_scale=0.0022,
        max_core_skin_world_scale=0.00125,
        max_eye_world_scale=0.0011,
        max_eyeball_world_scale=0.00065,
        max_lips_world_scale=0.00095,
        max_teeth_world_scale=0.0010,
        max_oral_world_scale=0.0014,
        max_anisotropy=10.0,
        max_eyeball_outward_normal=0.00035,
        max_eye_outward_normal=0.0015,
        max_skin_outward_rel=0.0012,
        max_lips_outward_rel=0.0008,
        max_teeth_outward_normal=0.0006,
        max_oral_outward_normal=0.0005,
        min_eyeball_inward_normal=-0.0012,
        min_eye_inward_normal=-0.0020,
        min_skin_inward_rel=-0.0022,
        min_lips_inward_rel=-0.0010,
        min_teeth_inward_normal=-0.0008,
        min_oral_inward_normal=-0.0015,
        max_eyeball_tangential=0.0032,
        max_eye_tangential=0.0040,
        max_lips_tangential=0.0012,
        max_teeth_tangential=0.0014,
        max_oral_tangential=0.0020,
        max_core_skin_tangential=0.0038,
        max_seam_skin_tangential=0.0025,
    ):
        if self.binding is None or self._scaling.numel() == 0:
            return
        if self.face_scaling is None:
            self.select_mesh_by_timestep(0)
        with torch.no_grad():
            sf_col = self.face_scaling[self.binding].reshape(-1, 1).clamp_min(1e-5)
            n_pts = self.binding.shape[0]
            zeros_b = torch.zeros((n_pts,), dtype=torch.bool, device=sf_col.device)
            is_eye = (
                self.eye_region_face_mask[self.binding]
                if self.eye_region_face_mask is not None and self.eye_region_face_mask.numel() > 0
                else zeros_b
            )
            is_eyeball = (
                self.eyeball_face_mask[self.binding]
                if self.eyeball_face_mask is not None and self.eyeball_face_mask.numel() > 0
                else zeros_b
            )
            is_oral = (
                self.oral_cavity_face_mask[self.binding]
                if self.oral_cavity_face_mask is not None and self.oral_cavity_face_mask.numel() > 0
                else zeros_b
            )
            is_teeth = (
                self.teeth_face_mask[self.binding]
                if self.teeth_face_mask is not None and self.teeth_face_mask.numel() > 0
                else zeros_b
            )
            is_lips = (
                self.lips_tight_face_mask[self.binding]
                if self.lips_tight_face_mask is not None and self.lips_tight_face_mask.numel() > 0
                else zeros_b
            )

            is_core_skin = (
                self.face_w_in[self.binding] >= 0.85
                if self.face_w_in is not None and self.face_w_in.numel() > 0
                else zeros_b
            )
            max_ws = torch.where(is_core_skin, max_core_skin_world_scale, max_skin_world_scale)
            max_ws = torch.where(is_lips, max_lips_world_scale, max_ws)
            max_ws = torch.where(is_eye, max_eye_world_scale, max_ws)
            max_ws = torch.where(is_eyeball, max_eyeball_world_scale, max_ws)
            max_ws = torch.where(is_oral, max_oral_world_scale, max_ws)
            max_ws = torch.where(is_teeth, max_teeth_world_scale, max_ws).unsqueeze(1)
            min_log_s = torch.log(min_world_scale / sf_col)
            max_log_s = torch.log(max_ws / sf_col)
            self._scaling.data.clamp_(min=min_log_s, max=max_log_s)
            max_axis = self._scaling.data.max(dim=1, keepdim=True).values
            self._scaling.data.clamp_min_(max_axis - float(np.log(max_anisotropy)))

            metric_xyz = self._xyz.data * sf_col
            if self.face_surface_h is not None and self.face_surface_h.numel() == len(
                self.flame_model.faces
            ):
                surf_h_b = self.face_surface_h[self.binding]
            else:
                surf_h_b = torch.zeros((n_pts,), dtype=metric_xyz.dtype, device=sf_col.device)

            # Run v5.2 split anatomical bounds:
            # - Skin stays flush with local P0 surface_h (zero cheek/jaw step!).
            # - Eyeballs stay strictly <= +0.35mm outward so white sclera never pokes through lids.
            # - Teeth & inner_mouth stay tightly locked to the curved 3D dental arch so monocular
            #   frontal video never scatters depth floaters that shear at oblique Yaw ±30..60°.
            max_out_n = surf_h_b + max_skin_outward_rel
            max_out_n = torch.where(is_lips, surf_h_b + max_lips_outward_rel, max_out_n)
            max_out_n = torch.where(is_eye, torch.full_like(surf_h_b, max_eye_outward_normal), max_out_n)
            max_out_n = torch.where(is_eyeball, torch.full_like(surf_h_b, max_eyeball_outward_normal), max_out_n)
            max_out_n = torch.where(is_oral, torch.full_like(surf_h_b, max_oral_outward_normal), max_out_n)
            max_out_n = torch.where(is_teeth, torch.full_like(surf_h_b, max_teeth_outward_normal), max_out_n)

            min_in_n = surf_h_b + min_skin_inward_rel
            min_in_n = torch.where(is_lips, surf_h_b + min_lips_inward_rel, min_in_n)
            min_in_n = torch.where(is_eye, torch.full_like(surf_h_b, min_eye_inward_normal), min_in_n)
            min_in_n = torch.where(is_eyeball, torch.full_like(surf_h_b, min_eyeball_inward_normal), min_in_n)
            min_in_n = torch.where(is_oral, torch.full_like(surf_h_b, min_oral_inward_normal), min_in_n)
            min_in_n = torch.where(is_teeth, torch.full_like(surf_h_b, min_teeth_inward_normal), min_in_n)

            metric_xyz[:, 1] = torch.minimum(
                torch.maximum(metric_xyz[:, 1], min_in_n), max_out_n
            )

            tang = torch.hypot(metric_xyz[:, 0], metric_xyz[:, 2]).clamp_min(1e-8)
            max_tang = torch.where(is_core_skin, max_core_skin_tangential, max_seam_skin_tangential)
            max_tang = torch.where(is_lips, max_lips_tangential, max_tang)
            max_tang = torch.where(is_eye, max_eye_tangential, max_tang)
            max_tang = torch.where(is_eyeball, max_eyeball_tangential, max_tang)
            max_tang = torch.where(is_oral, max_oral_tangential, max_tang)
            max_tang = torch.where(is_teeth, max_teeth_tangential, max_tang)
            t_scale = torch.clamp_max(max_tang / tang, 1.0)
            metric_xyz[:, 0].mul_(t_scale)
            metric_xyz[:, 2].mul_(t_scale)

            self._xyz.data.copy_(metric_xyz / sf_col)

            # Run v6.2 branchless Partition-of-Unity opacity ceiling (zero CPU-GPU syncs!)
            if self.face_w_in is not None and self.face_w_in.numel() > 0:
                w_bind = self.face_w_in[self.binding]
                is_seam_ext = (w_bind < 0.75) & (~is_eye) & (~is_eyeball) & (~is_oral) & (~is_teeth)
                max_pou_op = (1.0 - torch.pow(1.0 - 0.92, w_bind.clamp(0.02, 1.0))).clamp(
                    1e-4, 0.999
                )
                max_pou_raw = self.inverse_opacity_activation(max_pou_op).unsqueeze(1)
                self._opacity.data.copy_(
                    torch.where(
                        is_seam_ext.unsqueeze(1),
                        torch.minimum(self._opacity.data, max_pou_raw),
                        self._opacity.data,
                    )
                )

    def load_meshes(self, train_meshes, test_meshes, tgt_train_meshes, tgt_test_meshes):
        if self.flame_param is None:
            meshes = {**train_meshes, **test_meshes}
            tgt_meshes = {**tgt_train_meshes, **tgt_test_meshes}
            pose_meshes = meshes if len(tgt_meshes) == 0 else tgt_meshes
            
            self.num_timesteps = max(pose_meshes) + 1  # required by viewers
            num_verts = self.flame_model.v_template.shape[0]

            if not self.disable_flame_static_offset:
                raw_so = torch.from_numpy(meshes[0]['static_offset']).float()
                if raw_so.ndim == 2:
                    raw_so = raw_so.unsqueeze(0)
                if raw_so.shape[1] < num_verts:
                    static_offset = torch.nn.functional.pad(
                        raw_so, (0, 0, 0, num_verts - raw_so.shape[1])
                    )
                else:
                    static_offset = raw_so[:, :num_verts, :]
            else:
                static_offset = torch.zeros([1, num_verts, 3])

            T = self.num_timesteps

            self.flame_param = {
                'shape': torch.from_numpy(meshes[0]['shape']),
                'expr': torch.zeros([T, meshes[0]['expr'].shape[1]]),
                'rotation': torch.zeros([T, 3]),
                'neck_pose': torch.zeros([T, 3]),
                'jaw_pose': torch.zeros([T, 3]),
                'eyes_pose': torch.zeros([T, 6]),
                'translation': torch.zeros([T, 3]),
                'static_offset': static_offset,
                'dynamic_offset': torch.zeros([T, num_verts, 3]),
            }

            for i, mesh in pose_meshes.items():
                self.flame_param['expr'][i] = torch.from_numpy(mesh['expr'])
                self.flame_param['rotation'][i] = torch.from_numpy(mesh['rotation'])
                self.flame_param['neck_pose'][i] = torch.from_numpy(mesh['neck_pose'])
                self.flame_param['jaw_pose'][i] = torch.from_numpy(mesh['jaw_pose'])
                self.flame_param['eyes_pose'][i] = torch.from_numpy(mesh['eyes_pose'])
                self.flame_param['translation'][i] = torch.from_numpy(mesh['translation'])
                # self.flame_param['dynamic_offset'][i] = torch.from_numpy(mesh['dynamic_offset'])
            
            for k, v in self.flame_param.items():
                self.flame_param[k] = v.float().cuda()
            
            self.flame_param_orig = {k: v.clone() for k, v in self.flame_param.items()}
        else:
            # NOTE: not sure when this happens
            import ipdb; ipdb.set_trace()
            pass
    
    def update_mesh_by_param_dict(self, flame_param):
        if 'shape' in flame_param:
            shape = flame_param['shape']
        else:
            shape = self.flame_param['shape']

        if 'static_offset' in flame_param:
            static_offset = flame_param['static_offset']
        else:
            static_offset = self.flame_param['static_offset']

        verts, verts_cano = self.flame_model(
            shape[None, ...],
            flame_param['expr'].cuda(),
            flame_param['rotation'].cuda(),
            flame_param['neck'].cuda(),
            flame_param['jaw'].cuda(),
            flame_param['eyes'].cuda(),
            flame_param['translation'].cuda(),
            zero_centered_at_root_node=False,
            return_landmarks=False,
            return_verts_cano=True,
            static_offset=static_offset,
        )
        self.update_mesh_properties(verts, verts_cano)

    def _refresh_bs_active_idx(self):
        bs_mask = self.point_aux.get("bs_mask") if hasattr(self, "point_aux") else None
        if bs_mask is None or bs_mask.numel() == 0:
            self._bs_active_idx = None
            return
        self._bs_active_idx = torch.nonzero(bs_mask > 0.5, as_tuple=False).squeeze(-1)

    def set_blendshapes_frozen(self, frozen: bool):
        self._bs_frozen = bool(frozen)
        if self._bs_delta is not None:
            self._bs_delta.requires_grad_(not self._bs_frozen)
        if self.bs_mlp is not None:
            for p in self.bs_mlp.parameters():
                p.requires_grad_(not self._bs_frozen)

    @property
    def get_xyz(self):
        if self.binding is None:
            return self._xyz
        if self.face_center is None:
            self.select_mesh_by_timestep(0)
        local_xyz = self._xyz
        if (
            self._active_bs_weights is not None
            and self._bs_delta is not None
            and not self._bs_frozen
        ):
            idx = self._bs_active_idx
            if idx is not None and idx.numel() > 0:
                d_sub = torch.einsum("k,nkd->nd", self._active_bs_weights, self._bs_delta[idx, :, :3])
                sf_sub = self.face_scaling[self.binding[idx]].clamp_min(1e-5)
                d_sub = (d_sub * sf_sub).clamp(-BS_MAX_WORLD_DXYZ_M, BS_MAX_WORLD_DXYZ_M) / sf_sub
                local_xyz = local_xyz.index_add(0, idx, d_sub)
            elif idx is None:
                d_local = torch.einsum("k,nkd->nd", self._active_bs_weights, self._bs_delta[:, :, :3])
                sf = self.face_scaling[self.binding].clamp_min(1e-5)
                d_local = (d_local * sf).clamp(-BS_MAX_WORLD_DXYZ_M, BS_MAX_WORLD_DXYZ_M) / sf
                local_xyz = local_xyz + d_local
        xyz = torch.bmm(self.face_orien_mat[self.binding], local_xyz[..., None]).squeeze(-1)
        return xyz * self.face_scaling[self.binding] + self.face_center[self.binding]

    @property
    def get_features(self):
        features_dc = self._features_dc
        if (
            self._active_bs_weights is not None
            and self._bs_delta is not None
            and not self._bs_frozen
        ):
            idx = self._bs_active_idx
            if idx is not None and idx.numel() > 0:
                d_sub = torch.einsum("k,nkd->nd", self._active_bs_weights, self._bs_delta[idx, :, 3:6])
                d_sub = d_sub.clamp(-BS_MAX_DDC, BS_MAX_DDC)
                features_dc = features_dc.index_add(0, idx, d_sub.unsqueeze(1))
            elif idx is None:
                d_dc = torch.einsum("k,nkd->nd", self._active_bs_weights, self._bs_delta[:, :, 3:6])
                d_dc = d_dc.clamp(-BS_MAX_DDC, BS_MAX_DDC)
                features_dc = features_dc + d_dc.unsqueeze(1)
        return torch.cat((features_dc, self._features_rest), dim=1)

    def compute_blendshape_reg_loss(self, lambda_dxyz: float, lambda_ddc: float, lambda_mlp: float):
        if (
            not self.enable_reduced_blendshapes
            or self._bs_delta is None
            or self.bs_mlp is None
            or self._bs_frozen
        ):
            return None
        idx = self._bs_active_idx
        if idx is not None:
            if idx.numel() == 0:
                mlp_l2 = sum(p.pow(2).mean() for p in self.bs_mlp.parameters())
                return lambda_mlp * mlp_l2
            sub = self._bs_delta[idx]
            dxyz_l2 = sub[:, :, :3].pow(2).mean()
            ddc_l2 = sub[:, :, 3:6].pow(2).mean()
        else:
            dxyz_l2 = self._bs_delta[:, :, :3].pow(2).mean()
            ddc_l2 = self._bs_delta[:, :, 3:6].pow(2).mean()
        mlp_l2 = sum(p.pow(2).mean() for p in self.bs_mlp.parameters())
        return lambda_dxyz * dxyz_l2 + lambda_ddc * ddc_l2 + lambda_mlp * mlp_l2

    def select_mesh_by_timestep(self, timestep, original=False):
        self.timestep = timestep
        flame_param = self.flame_param_orig if original and self.flame_param_orig != None else self.flame_param

        verts, verts_cano = self.flame_model(
            flame_param['shape'][None, ...],
            flame_param['expr'][[timestep]],
            flame_param['rotation'][[timestep]],
            flame_param['neck_pose'][[timestep]],
            flame_param['jaw_pose'][[timestep]],
            flame_param['eyes_pose'][[timestep]],
            flame_param['translation'][[timestep]],
            zero_centered_at_root_node=False,
            return_landmarks=False,
            return_verts_cano=True,
            static_offset=flame_param['static_offset'],
            dynamic_offset=flame_param['dynamic_offset'][[timestep]],
        )
        self.update_mesh_properties(verts, verts_cano)
        if (
            self.enable_reduced_blendshapes
            and self.bs_mlp is not None
            and self._bs_delta is not None
            and int(timestep) > 0
        ):
            cond = build_blendshape_cond(
                flame_param["expr"][timestep], flame_param["jaw_pose"][timestep]
            )
            self._active_bs_weights = self.bs_mlp(cond)
        else:
            self._active_bs_weights = None
    
    def update_mesh_properties(self, verts, verts_cano):
        faces = self.flame_model.faces
        triangles = verts[:, faces]

        # position
        self.face_center = triangles.mean(dim=-2).squeeze(0)

        # orientation and scale
        self.face_orien_mat, self.face_scaling = compute_face_orientation(verts.squeeze(0), faces.squeeze(0), return_scale=True)
        # self.face_orien_quat = matrix_to_quaternion(self.face_orien_mat)  # pytorch3d (WXYZ)
        self.face_orien_quat = quat_xyzw_to_wxyz(rotmat_to_unitquat(self.face_orien_mat))  # roma

        # for mesh rendering
        self.verts = verts
        self.faces = faces

        # for mesh regularization
        self.verts_cano = verts_cano
    
    def compute_dynamic_offset_loss(self):
        # loss_dynamic = (self.flame_param['dynamic_offset'][[self.timestep]] - self.flame_param_orig['dynamic_offset'][[self.timestep]]).norm(dim=-1)
        loss_dynamic = self.flame_param['dynamic_offset'][[self.timestep]].norm(dim=-1)
        return loss_dynamic.mean()
    
    def compute_laplacian_loss(self):
        # offset = self.flame_param['static_offset'] + self.flame_param['dynamic_offset'][[self.timestep]]
        offset = self.flame_param['dynamic_offset'][[self.timestep]]
        verts_wo_offset = (self.verts_cano - offset).detach()
        verts_w_offset = verts_wo_offset + offset

        L = self.flame_model.laplacian_matrix[None, ...].detach()  # (1, V, V)
        lap_wo = L.bmm(verts_wo_offset).detach()
        lap_w = L.bmm(verts_w_offset)
        diff = (lap_wo - lap_w) ** 2
        diff = diff.sum(dim=-1, keepdim=True)
        return diff.mean()
    
    def training_setup(self, training_args):
        super().training_setup(training_args)

        if self.enable_reduced_blendshapes:
            if self._bs_delta is None:
                n_pts = int(self._xyz.shape[0])
                self._bs_delta = nn.Parameter(
                    torch.zeros(
                        (n_pts, self.num_blendshape_bases, 6),
                        dtype=torch.float32,
                        device=self._xyz.device,
                    ).requires_grad_(True)
                )
            if "bs_mask" not in self.point_aux:
                self.point_aux["bs_mask"] = torch.ones(
                    (int(self._xyz.shape[0]),), dtype=torch.float32, device=self._xyz.device
                )
            self._refresh_bs_active_idx()
            if self.bs_mlp is None:
                self.bs_mlp = ReducedBlendshapeMLP(num_bases=self.num_blendshape_bases).to(
                    self._xyz.device
                )
            bs_delta_lr = float(getattr(training_args, "bs_delta_lr", 5e-4))
            bs_mlp_lr = float(getattr(training_args, "bs_mlp_lr", 1e-3))
            # Dedicated optimizer stepped strictly on dynamic frames (saves 56% Adam traffic on orbit steps)
            self.bs_optimizer = torch.optim.Adam(
                [
                    {"params": [self._bs_delta], "lr": bs_delta_lr, "name": "bs_delta"},
                    {"params": list(self.bs_mlp.parameters()), "lr": bs_mlp_lr, "name": "bs_mlp"},
                ],
                lr=0.0,
                eps=1e-15,
            )
            if hasattr(self, "_attr_lr_base"):
                self._attr_lr_base["bs_delta"] = bs_delta_lr
                self._attr_lr_base["bs_mlp"] = bs_mlp_lr

        if self.not_finetune_flame_params:
            return

        # # shape
        # self.flame_param['shape'].requires_grad = True
        # param_shape = {'params': [self.flame_param['shape']], 'lr': 1e-5, "name": "shape"}
        # self.optimizer.add_param_group(param_shape)

        # pose
        self.flame_param['rotation'].requires_grad = True
        self.flame_param['neck_pose'].requires_grad = True
        self.flame_param['jaw_pose'].requires_grad = True
        self.flame_param['eyes_pose'].requires_grad = True
        params = [
            self.flame_param['rotation'],
            self.flame_param['neck_pose'],
            self.flame_param['jaw_pose'],
            self.flame_param['eyes_pose'],
        ]
        param_pose = {'params': params, 'lr': training_args.flame_pose_lr, "name": "pose"}
        self.optimizer.add_param_group(param_pose)

        # translation
        self.flame_param['translation'].requires_grad = True
        param_trans = {'params': [self.flame_param['translation']], 'lr': training_args.flame_trans_lr, "name": "trans"}
        self.optimizer.add_param_group(param_trans)
        
        # expression
        self.flame_param['expr'].requires_grad = True
        param_expr = {'params': [self.flame_param['expr']], 'lr': training_args.flame_expr_lr, "name": "expr"}
        self.optimizer.add_param_group(param_expr)

        # # static_offset
        # self.flame_param['static_offset'].requires_grad = True
        # param_static_offset = {'params': [self.flame_param['static_offset']], 'lr': 1e-6, "name": "static_offset"}
        # self.optimizer.add_param_group(param_static_offset)

        # # dynamic_offset
        # self.flame_param['dynamic_offset'].requires_grad = True
        # param_dynamic_offset = {'params': [self.flame_param['dynamic_offset']], 'lr': 1.6e-6, "name": "dynamic_offset"}
        # self.optimizer.add_param_group(param_dynamic_offset)

    def save_ply(self, path):
        super().save_ply(path)

        npz_path = Path(path).parent / "flame_param.npz"
        flame_param = {k: v.cpu().numpy() for k, v in self.flame_param.items()}
        np.savez(str(npz_path), **flame_param)
        if self.enable_reduced_blendshapes and self._bs_delta is not None and self.bs_mlp is not None:
            bs_path = Path(path).parent / "reduced_blendshapes.pt"
            bs_mask = self.point_aux.get("bs_mask")
            bs_payload = {
                "num_bases": int(self.num_blendshape_bases),
                "bs_delta": self._bs_delta.detach().cpu(),
                "bs_mask": (
                    bs_mask.detach().cpu()
                    if bs_mask is not None
                    else torch.ones((int(self._bs_delta.shape[0]),), dtype=torch.float32)
                ),
                "mlp_state_dict": {k: v.detach().cpu() for k, v in self.bs_mlp.state_dict().items()},
            }
            torch.save(bs_payload, str(bs_path))

    def load_ply(self, path, **kwargs):
        super().load_ply(path)

        bs_path = Path(path).parent / "reduced_blendshapes.pt"
        if bs_path.is_file():
            bs_payload = torch.load(str(bs_path), map_location="cpu", weights_only=False)
            k_bases = int(bs_payload.get("num_bases", BS_DEFAULT_K))
            self.num_blendshape_bases = k_bases
            self.enable_reduced_blendshapes = True
            dev = self._xyz.device
            self.bs_mlp = ReducedBlendshapeMLP(num_bases=k_bases).to(dev)
            self.bs_mlp.load_state_dict(bs_payload["mlp_state_dict"])
            self._bs_delta = nn.Parameter(
                bs_payload["bs_delta"].to(dtype=torch.float32, device=dev).requires_grad_(True)
            )
            self.point_aux["bs_mask"] = bs_payload["bs_mask"].to(dtype=torch.float32, device=dev)
            self._refresh_bs_active_idx()

        if not kwargs['has_target']:
            # When there is no target motion specified, use the finetuned FLAME parameters.
            # This operation overwrites the FLAME parameters loaded from the dataset.
            npz_path = Path(path).parent / "flame_param.npz"
            flame_param = np.load(str(npz_path))
            flame_param = {k: torch.from_numpy(v).cuda() for k, v in flame_param.items()}

            self.flame_param = flame_param
            self.num_timesteps = self.flame_param['expr'].shape[0]  # required by viewers
        
        if 'motion_path' in kwargs and kwargs['motion_path'] is not None:
            # When there is a motion sequence specified, load only dynamic parameters.
            motion_path = Path(kwargs['motion_path'])
            flame_param = np.load(str(motion_path))
            flame_param = {k: torch.from_numpy(v).cuda() for k, v in flame_param.items() if v.dtype == np.float32}

            self.flame_param = {
                # keep the static parameters
                'shape': self.flame_param['shape'],
                'static_offset': self.flame_param['static_offset'],
                # update the dynamic parameters
                'translation': flame_param['translation'],
                'rotation': flame_param['rotation'],
                'neck_pose': flame_param['neck_pose'],
                'jaw_pose': flame_param['jaw_pose'],
                'eyes_pose': flame_param['eyes_pose'],
                'expr': flame_param['expr'],
                'dynamic_offset': flame_param['dynamic_offset'],
            }
            self.num_timesteps = self.flame_param['expr'].shape[0]  # required by viewers
        
        if 'disable_fid' in kwargs and len(kwargs['disable_fid']) > 0:
            mask = (self.binding[:, None] != kwargs['disable_fid'][None, :]).all(-1)

            self.binding = self.binding[mask]
            self._xyz = self._xyz[mask]
            self._features_dc = self._features_dc[mask]
            self._features_rest = self._features_rest[mask]
            self._scaling = self._scaling[mask]
            self._rotation = self._rotation[mask]
            self._opacity = self._opacity[mask]
            if self._bs_delta is not None:
                self._bs_delta = self._bs_delta[mask]
            if "bs_mask" in self.point_aux:
                self.point_aux["bs_mask"] = self.point_aux["bs_mask"][mask]
