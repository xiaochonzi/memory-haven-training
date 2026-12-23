"""Export trained GaussianAvatars checkpoint to WebGL2 FLAME binary assets (GVA1 / FLM1 / DRV1).

All three artifact families are exported from the SAME trained checkpoint so that:
- ``flame_model.bin`` (FLM1) bakes THAT subject's ``shape`` (300) + ``static_offset`` (5143x3).
- ``gv_avatar.bin`` (GVA2) holds triangle-bound local Gaussians + full SH0..SH3 + face ``binding``.
- ``drive_*.bin`` (DRV1) holds per-frame 118-D **post-training finetuned** FLAME pose/expression
  vectors from ``g.flame_param`` (matching Colab's export logic).

Binary layout is kept 1:1 in sync with ``avatar-360-web/src/utils/flameAvatar.ts``.
"""

from __future__ import annotations

import os
import struct
import sys
from argparse import Namespace
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from p1_training.assets import require_flame_assets
from p1_training.enums import FlameTopologyConst, TrainingConst, WebBinaryMagic
from p1_training.schemas import MergeManifest, P1PipelinePaths, WebExportSummary

LEGACY_WEB_TAKE_FILENAMES: dict[str, str] = {
    "take_0002": "drive_take2.bin",
    "take_0005": "drive_take5.bin",
}


def pack_flame_model_bytes(
    *,
    v_shaped_fixed: NDArray[np.float32],
    expr_dirs: NDArray[np.float32],
    posedirs: NDArray[np.float32],
    j_regressor: NDArray[np.float32],
    lbs_weights: NDArray[np.float32],
    parents: NDArray[np.int32],
    faces: NDArray[np.int32],
) -> bytes:
    """Serialize subject-baked FLAME-2023 model tensors into the ``FLM1`` binary format.

    Args:
        v_shaped_fixed: Rest vertices with shape + static_offset baked, shape ``(nv, 3)``.
        expr_dirs: Expression blendshape directions, shape ``(nexpr, nv * 3)``.
        posedirs: Pose blendshape directions, shape ``(npose, nv * 3)``.
        j_regressor: Joint regressor matrix, shape ``(nj, nv)``.
        lbs_weights: LBS skinning weights, shape ``(nv, nj)``.
        parents: Joint parent indices, shape ``(nj,)``.
        faces: Triangle vertex indices, shape ``(nf, 3)``.

    Returns:
        Raw bytes starting with ``b"FLM1"``.
    """
    nv = int(v_shaped_fixed.shape[0])
    nf = int(faces.shape[0])
    nj = int(parents.shape[0])
    nexpr = int(expr_dirs.shape[0])
    npose = int(posedirs.shape[0])
    header = WebBinaryMagic.FLAME_MODEL.value.encode("ascii") + struct.pack(
        "<6I", nv, nf, nj, nexpr, npose, 0
    )
    parts = [
        header,
        np.ascontiguousarray(v_shaped_fixed, dtype="<f4").tobytes(),
        np.ascontiguousarray(expr_dirs, dtype="<f4").tobytes(),
        np.ascontiguousarray(posedirs, dtype="<f4").tobytes(),
        np.ascontiguousarray(j_regressor, dtype="<f4").tobytes(),
        np.ascontiguousarray(lbs_weights, dtype="<f4").tobytes(),
        np.ascontiguousarray(parents, dtype="<i4").tobytes(),
        np.ascontiguousarray(faces, dtype="<i4").tobytes(),
    ]
    return b"".join(parts)


def pack_gv_avatar_bytes(
    *,
    local_xyz: NDArray[np.float32],
    local_rot_wxyz: NDArray[np.float32],
    local_scale: NDArray[np.float32],
    opacity: NDArray[np.float32],
    dc: NDArray[np.float32],
    sh_rest_channel_major: NDArray[np.float32],
    binding: NDArray[np.int32],
    num_faces: int,
) -> bytes:
    """Serialize triangle-bound GaussianAvatars parameters into the ``GVA2`` binary format.

    Args:
        local_xyz: Local Gaussian centers ``(N, 3)``.
        local_rot_wxyz: Unit local quaternions ``(N, 4)`` in ``(w, x, y, z)`` order.
        local_scale: Exp-activated local scales ``(N, 3)``.
        opacity: Sigmoid-activated opacities ``(N,)``.
        dc: Raw SH0 DC coefficients ``(N, 3)``.
        sh_rest_channel_major: Channel-major SH1..SH3 coefficients ``(N, 45)``
            laid out as ``[R k0..k14, G k0..k14, B k0..k14]``.
        binding: Bound FLAME triangle indices ``(N,)``.
        num_faces: Total FLAME triangle count.

    Returns:
        Raw bytes starting with ``b"GVA2"``.
    """
    n_splats = int(local_xyz.shape[0])
    header = WebBinaryMagic.GV_AVATAR_SH3.value.encode("ascii") + struct.pack(
        "<3I", n_splats, num_faces, 0
    )
    parts = [
        header,
        np.ascontiguousarray(local_xyz, dtype="<f4").tobytes(),
        np.ascontiguousarray(local_rot_wxyz, dtype="<f4").tobytes(),
        np.ascontiguousarray(local_scale, dtype="<f4").tobytes(),
        np.ascontiguousarray(opacity.reshape(n_splats), dtype="<f4").tobytes(),
        np.ascontiguousarray(dc.reshape(n_splats, 3), dtype="<f4").tobytes(),
        np.ascontiguousarray(sh_rest_channel_major.reshape(n_splats, 45), dtype="<f4").tobytes(),
        np.ascontiguousarray(binding.reshape(n_splats), dtype="<i4").tobytes(),
    ]
    return b"".join(parts)


def pack_drive_track_bytes(frames_118: NDArray[np.float32]) -> bytes:
    """Serialize a ``(T, 118)`` FLAME driving sequence into the ``DRV1`` binary format.

    Column layout per frame: ``expr(100), rotation(3), neck(3), jaw(3), eyes(6), translation(3)``.

    Args:
        frames_118: Float32 array of shape ``(T, 118)``.

    Returns:
        Raw bytes starting with ``b"DRV1"``.

    Raises:
        ValueError: If ``frames_118`` does not have shape ``(T, 118)``.
    """
    stride = int(FlameTopologyConst.DRIVE_STRIDE)
    if frames_118.ndim != 2 or frames_118.shape[1] != stride:
        msg = f"Expected drive array shape (T, {stride}), got {frames_118.shape}"
        raise ValueError(msg)
    header = WebBinaryMagic.DRIVE_TRACK.value.encode("ascii") + struct.pack(
        "<2I", int(frames_118.shape[0]), stride
    )
    return header + np.ascontiguousarray(frames_118, dtype="<f4").tobytes()


def export_web_bundle(
    paths: P1PipelinePaths,
    *,
    iteration: int = int(TrainingConst.ITERATIONS),
    export_all_takes: bool = False,
) -> WebExportSummary:
    """Export ``flame_model.bin``, ``gv_avatar.bin``, and finetuned ``drive_*.bin`` for WebGL2.

    Args:
        paths: Resolved pipeline paths.
        iteration: GaussianAvatars checkpoint iteration to load.
        export_all_takes: When True, export DRV1 files for every take in ``merge_manifest.json``;
            when False, export ``neutral`` plus ``take_0002``/``take_0005`` (or all available takes
            if neither legacy take name is present, supporting arbitrary new subjects).

    Returns:
        ``WebExportSummary`` detailing exported paths and Gaussian counts.

    Raises:
        FileNotFoundError: If FLAME assets, checkpoint, or ``merge_manifest.json`` is missing.
    """
    require_flame_assets(paths.flame_assets_dir)
    manifest_path = paths.merged_dir / "merge_manifest.json"
    if not manifest_path.is_file():
        msg = f"Merge manifest not found: {manifest_path}; run --stage merge first"
        raise FileNotFoundError(msg)
    manifest = MergeManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    saved_cwd = os.getcwd()
    os.environ["P1_FLAME_ASSETS_DIR"] = str(paths.flame_assets_dir)
    gv_dir_str = str(paths.gaussian_avatars_dir)
    inserted = False
    if gv_dir_str not in sys.path:
        sys.path.insert(0, gv_dir_str)
        inserted = True

    try:
        os.chdir(paths.gaussian_avatars_dir)
        from scene import FlameGaussianModel, Scene

        args = Namespace(
            source_path=str(paths.merged_dir),
            model_path=str(paths.gv_out_dir),
            images="images",
            resolution=-1,
            white_background=True,
            data_device="cuda",
            eval=False,
            bind_to_mesh=True,
            disable_flame_static_offset=False,
            not_finetune_flame_params=False,
            select_camera_id=-1,
            sh_degree=int(TrainingConst.SH_DEGREE),
            target_path="",
            convert_SHs_python=False,
            compute_cov3D_python=False,
            debug=False,
        )
        model = FlameGaussianModel(int(TrainingConst.SH_DEGREE), False, False)
        Scene(args, model, load_iteration=iteration)

        fm = model.flame_model
        fp = model.flame_param
        n_splats = int(model._xyz.shape[0])
        num_faces = int(fm.faces.shape[0])

        paths.web_out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Export subject-baked flame_model.bin (FLM1)
        shape_o = cast(NDArray[np.float32], fp["shape"].detach().cpu().numpy().astype(np.float32))
        static_off = cast(
            NDArray[np.float32], fp["static_offset"][0].detach().cpu().numpy().astype(np.float32)
        )
        v_template = cast(
            NDArray[np.float32], fm.v_template.detach().cpu().numpy().astype(np.float32)
        )
        shapedirs = cast(
            NDArray[np.float32], fm.shapedirs.detach().cpu().numpy().astype(np.float32)
        )
        n_shape = int(FlameTopologyConst.NUM_SHAPE_PARAMS)
        n_expr = int(FlameTopologyConst.NUM_EXPR_PARAMS)
        v_shaped_fixed = (
            v_template + np.einsum("l,vkl->vk", shape_o, shapedirs[:, :, :n_shape]) + static_off
        ).astype(np.float32)
        expr_dirs = (
            shapedirs[:, :, n_shape : n_shape + n_expr]
            .transpose(2, 0, 1)
            .reshape(n_expr, -1)
            .astype(np.float32)
        )
        flame_bytes = pack_flame_model_bytes(
            v_shaped_fixed=v_shaped_fixed,
            expr_dirs=expr_dirs,
            posedirs=cast(
                NDArray[np.float32], fm.posedirs.detach().cpu().numpy().astype(np.float32)
            ),
            j_regressor=cast(
                NDArray[np.float32], fm.J_regressor.detach().cpu().numpy().astype(np.float32)
            ),
            lbs_weights=cast(
                NDArray[np.float32], fm.lbs_weights.detach().cpu().numpy().astype(np.float32)
            ),
            parents=cast(NDArray[np.int32], fm.parents.detach().cpu().numpy().astype(np.int32)),
            faces=cast(NDArray[np.int32], fm.faces.detach().cpu().numpy().astype(np.int32)),
        )
        flame_model_path = paths.web_out_dir / "flame_model.bin"
        flame_model_path.write_bytes(flame_bytes)

        # 2. Export gv_avatar.bin (GVA1)
        local_xyz = cast(NDArray[np.float32], model._xyz.detach().cpu().numpy().astype(np.float32))
        rot = cast(NDArray[np.float32], model._rotation.detach().cpu().numpy().astype(np.float32))
        rot = (rot / np.linalg.norm(rot, axis=1, keepdims=True)).astype(np.float32)
        local_scale = np.exp(
            cast(NDArray[np.float32], model._scaling.detach().cpu().numpy().astype(np.float32))
        ).astype(np.float32)
        raw_op = cast(NDArray[np.float32], model._opacity.detach().cpu().numpy().astype(np.float32))
        opacity = (1.0 / (1.0 + np.exp(-raw_op))).reshape(-1).astype(np.float32)
        dc = cast(
            NDArray[np.float32],
            model._features_dc.detach().cpu().numpy().astype(np.float32).reshape(n_splats, 3),
        )
        rest = cast(
            NDArray[np.float32], model._features_rest.detach().cpu().numpy().astype(np.float32)
        )
        sh_rest_cm = rest.transpose(0, 2, 1).reshape(n_splats, 45)
        binding = cast(NDArray[np.int32], model.binding.detach().cpu().numpy().astype(np.int32))
        gv_avatar_path = paths.web_out_dir / "gv_avatar.bin"
        gv_avatar_path.write_bytes(
            pack_gv_avatar_bytes(
                local_xyz=local_xyz,
                local_rot_wxyz=rot,
                local_scale=local_scale,
                opacity=opacity,
                dc=dc,
                sh_rest_channel_major=sh_rest_cm.astype(np.float32),
                binding=binding,
                num_faces=num_faces,
            )
        )

        # 3. Export finetuned DRV1 drive tracks from g.flame_param
        expr_all = cast(NDArray[np.float32], fp["expr"].detach().cpu().numpy().astype(np.float32))
        rot_all = cast(
            NDArray[np.float32], fp["rotation"].detach().cpu().numpy().astype(np.float32)
        )
        neck_all = cast(
            NDArray[np.float32], fp["neck_pose"].detach().cpu().numpy().astype(np.float32)
        )
        jaw_all = cast(
            NDArray[np.float32], fp["jaw_pose"].detach().cpu().numpy().astype(np.float32)
        )
        eyes_all = cast(
            NDArray[np.float32], fp["eyes_pose"].detach().cpu().numpy().astype(np.float32)
        )
        trans_all = cast(
            NDArray[np.float32], fp["translation"].detach().cpu().numpy().astype(np.float32)
        )
        all_118 = np.concatenate(
            [expr_all[:, :n_expr], rot_all, neck_all, jaw_all, eyes_all, trans_all],
            axis=1,
        ).astype(np.float32)

        drive_paths: dict[str, Path] = {}
        neutral_row = all_118[0:1].copy()
        # Orbit-frame expr/jaw/eyes are unconstrained during finetuning and drift off-neutral.
        neutral_row[:, :n_expr] = 0.0
        neutral_row[:, n_expr + 6 : n_expr + 15] = 0.0
        neutral_path = paths.web_out_dir / "drive_neutral.bin"
        neutral_path.write_bytes(pack_drive_track_bytes(neutral_row))
        drive_paths["neutral"] = neutral_path

        has_legacy = any(t.take_name in LEGACY_WEB_TAKE_FILENAMES for t in manifest.takes)
        for take_range in manifest.takes:
            if (
                not export_all_takes
                and has_legacy
                and take_range.take_name not in LEGACY_WEB_TAKE_FILENAMES
            ):
                continue
            out_name = LEGACY_WEB_TAKE_FILENAMES.get(
                take_range.take_name, f"drive_{take_range.take_name}.bin"
            )
            slice_118 = all_118[take_range.start_timestep : take_range.end_timestep + 1]
            track_path = paths.web_out_dir / out_name
            track_path.write_bytes(pack_drive_track_bytes(slice_118))
            drive_paths[take_range.take_name] = track_path
    finally:
        os.chdir(saved_cwd)
        if inserted and gv_dir_str in sys.path:
            sys.path.remove(gv_dir_str)

    return WebExportSummary(
        iteration=iteration,
        gaussian_count=n_splats,
        face_count=num_faces,
        gv_avatar_path=gv_avatar_path,
        flame_model_path=flame_model_path,
        drive_track_paths=drive_paths,
        used_finetuned_params=True,
    )
