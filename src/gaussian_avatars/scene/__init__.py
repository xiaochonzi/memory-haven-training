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

import os
from copy import deepcopy
import random
import json
from typing import Union, List
import numpy as np
import torch
from utils.system_utils import searchForMaxIteration
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.cameras import Camera
from scene.gaussian_model import GaussianModel
from scene.flame_gaussian_model import FlameGaussianModel
from arguments import ModelParams
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON
from utils.general_utils import PILtoTorch
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True


class CameraDataset(torch.utils.data.Dataset):
    def __init__(self, cameras: List[Camera]):
        self.cameras = cameras

    def __len__(self):
        return len(self.cameras)

    def __getitem__(self, idx):
        if isinstance(idx, int):
            # ---- from readCamerasFromTransforms() ----
            camera = deepcopy(self.cameras[idx])

            if camera.image is None:
                image = Image.open(camera.image_path)
            else:
                image = camera.image

            target_wh = (camera.image_width, camera.image_height)
            if image.mode == "RGB":
                if image.size != target_wh:
                    image = image.resize(target_wh, Image.Resampling.BILINEAR)
                rgb_u8 = np.asarray(image, dtype=np.uint8)
                camera.original_image = (
                    torch.from_numpy(rgb_u8).permute(2, 0, 1).float().div_(255.0)
                )
            else:
                im_data = np.array(image.convert("RGBA"))
                norm_data = im_data / 255.0
                arr = norm_data[:, :, :3] * norm_data[:, :, 3:4] + camera.bg * (
                    1 - norm_data[:, :, 3:4]
                )
                pil_rgb = Image.fromarray(np.array(arr * 255.0, dtype=np.uint8), "RGB")
                camera.original_image = PILtoTorch(pil_rgb, target_wh)[:3, ...].clamp(0.0, 1.0)

            if getattr(camera, "mask_path", None) is not None and os.path.isfile(camera.mask_path):
                mask_pil = Image.open(camera.mask_path).convert("L")
                if mask_pil.size != target_wh:
                    mask_pil = mask_pil.resize(target_wh, Image.Resampling.BILINEAR)
                mask_u8 = np.asarray(mask_pil, dtype=np.uint8)
                camera.gt_alpha_mask = (
                    torch.from_numpy(mask_u8).unsqueeze(0).float().div_(255.0)
                )
            return camera
        elif isinstance(idx, slice):
            return CameraDataset(self.cameras[idx])
        else:
            raise TypeError("Invalid argument type")

class Scene:

    gaussians : GaussianModel

    def __init__(self, args : ModelParams, gaussians : Union[GaussianModel, FlameGaussianModel], load_iteration=None, shuffle=True, resolution_scales=[1.0]):
        """b
        :param path: Path to colmap scene main folder.
        """
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians

        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        # load dataset
        assert os.path.exists(args.source_path), "Source path does not exist: {}".format(args.source_path)
        if os.path.exists(os.path.join(args.source_path, "sparse")):
            scene_info = sceneLoadTypeCallbacks["Colmap"](args.source_path, args.images, args.eval)
        elif os.path.exists(os.path.join(args.source_path, "canonical_flame_param.npz")):
            print("Found FLAME parameter, assuming dynamic NeRF data set!")
            scene_info = sceneLoadTypeCallbacks["DynamicNerf"](args.source_path, args.white_background, args.eval, target_path=args.target_path)
        elif os.path.exists(os.path.join(args.source_path, "transforms_train.json")):
            print("Found transforms_train.json file, assuming Blender data set!")
            scene_info = sceneLoadTypeCallbacks["Blender"](args.source_path, args.white_background, args.eval)
        else:
            assert False, "Could not recognize scene type!"

        # process cameras
        self.train_cameras = {}
        self.val_cameras = {}
        self.test_cameras = {}
        
        if not self.loaded_iter:
            if gaussians.binding == None:
                with open(scene_info.ply_path, 'rb') as src_file, open(os.path.join(self.model_path, "input.ply") , 'wb') as dest_file:
                    dest_file.write(src_file.read())
            json_cams = []
            camlist = []
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)
            if scene_info.val_cameras:
                camlist.extend(scene_info.val_cameras)
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)

        if shuffle:
            random.shuffle(scene_info.train_cameras)  # Multi-res consistent random shuffling
            random.shuffle(scene_info.val_cameras)  # Multi-res consistent random shuffling
            random.shuffle(scene_info.test_cameras)  # Multi-res consistent random shuffling

        self.cameras_extent = scene_info.nerf_normalization["radius"]

        for resolution_scale in resolution_scales:
            print("Loading Training Cameras")
            self.train_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.train_cameras, resolution_scale, args)
            print("Loading Validation Cameras")
            self.val_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.val_cameras, resolution_scale, args)
            print("Loading Test Cameras")
            self.test_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.test_cameras, resolution_scale, args)
        
        # process meshes
        warm_start_npz = None
        if gaussians.binding != None:
            self.gaussians.load_meshes(scene_info.train_meshes, scene_info.test_meshes, 
                                       scene_info.tgt_train_meshes, scene_info.tgt_test_meshes)
            outer_npz = os.path.join(args.source_path, "outer_shell.npz")
            if not self.loaded_iter and os.path.isfile(outer_npz) and hasattr(self.gaussians, "set_active_faces"):
                with np.load(outer_npz) as outer_data:
                    eye_mask = outer_data["eye_region_face_mask"] if "eye_region_face_mask" in outer_data else None
                    if "inner_local_xyz" in outer_data and len(outer_data["inner_local_xyz"]) > 0:
                        warm_start_npz = outer_npz
                    elif "active_face_indices" in outer_data:
                        active_idx = outer_data["active_face_indices"]
                        print(f"[OuterShell] Restricting trainable FLAME faces to {len(active_idx)} inner-face triangles")
                        self.gaussians.set_active_faces(active_idx, eye_region_face_mask=eye_mask)
        
        # create gaussians
        if self.loaded_iter:
            self.gaussians.load_ply(
                os.path.join(self.model_path,
                            "point_cloud",
                            "iteration_" + str(self.loaded_iter),
                            "point_cloud.ply"),
                has_target=args.target_path != "",
            )
            outer_npz = os.path.join(args.source_path, "outer_shell.npz")
            if os.path.isfile(outer_npz) and hasattr(self.gaussians, "eye_region_face_mask"):
                with np.load(outer_npz) as outer_data:
                    if "eye_region_face_mask" in outer_data:
                        self.gaussians.eye_region_face_mask = torch.from_numpy(
                            np.asarray(outer_data["eye_region_face_mask"], dtype=np.bool_)
                        ).to(dtype=torch.bool, device="cuda")
        elif warm_start_npz is not None and hasattr(self.gaussians, "warm_start_from_outer_shell_npz"):
            self.gaussians.warm_start_from_outer_shell_npz(warm_start_npz, self.cameras_extent)
        else:
            self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent)

    def save(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))

    def getTrainCameras(self, scale=1.0):
        return CameraDataset(self.train_cameras[scale])
    
    def getValCameras(self, scale=1.0):
        return CameraDataset(self.val_cameras[scale])

    def getTestCameras(self, scale=1.0):
        return CameraDataset(self.test_cameras[scale])