# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.


from Utils import *
import itertools
import yaml
from loguru import logger

from learning.training.predict_score import *
from learning.training.predict_pose_refine import *


class FoundationPose:
    def __init__(self, model_pts, model_normals, symmetry_tfs=None, mesh=None, scorer: ScorePredictor = None, refiner: PoseRefinePredictor = None, glctx=None, debug=0, debug_dir='/home/bowen/debug/novel_pose_debug/', device="cuda:0"):
        self.gt_pose = None
        self.ignore_normal_flip = True
        self.debug = debug
        self.debug_dir = debug_dir
        self.device = device
        os.makedirs(debug_dir, exist_ok=True)

        self.reset_object(model_pts, model_normals,
                          symmetry_tfs=symmetry_tfs, mesh=mesh)
        self.make_rotation_grid(min_n_views=40, inplane_step=40)

        if glctx is not None:
            self.glctx = glctx
        elif self.device != "cpu" and torch.cuda.is_available():
            self.glctx = dr.RasterizeCudaContext(device=torch.device(self.device))
        else:
            self.glctx = None  # CPU mode doesn't support RasterizeCudaContext

        if scorer is not None:
            self.scorer = scorer
        else:
            self.scorer = ScorePredictor(device=self.device)

        if refiner is not None:
            self.refiner = refiner
        else:
            self.refiner = PoseRefinePredictor(device=self.device)

        self.pose_last = None   # Used for tracking; per the centered mesh

        # Move everything to the specified device
        self.to_device(self.device)

    def reset_object(self, model_pts, model_normals, symmetry_tfs=None, mesh=None):
        max_xyz = mesh.vertices.max(axis=0)
        min_xyz = mesh.vertices.min(axis=0)
        self.model_center = (min_xyz + max_xyz) / 2
        if mesh is not None:
            self.mesh_ori = mesh.copy()
            mesh = mesh.copy()
            mesh.vertices = mesh.vertices - self.model_center.reshape(1, 3)
        # model_pts = mesh.vertices
        self.diameter = compute_mesh_diameter(
            model_pts=mesh.vertices, n_sample=10000)
        self.vox_size = max(self.diameter / 20.0, 0.003)
        logging.info(
            f'self.diameter:{self.diameter}, vox_size:{self.vox_size}')
        self.mesh_path = None
        self.mesh = mesh
        # if self.mesh is not None:
        #     self.mesh_path = f'/tmp/{uuid.uuid4()}.obj'
        #     self.mesh.export(self.mesh_path)
        self.mesh_tensors = make_mesh_tensors(self.mesh, device=self.device)

        if symmetry_tfs is None:
            self.symmetry_tfs = torch.eye(4).float().to(self.device)[None]
        else:
            self.symmetry_tfs = torch.as_tensor(
                symmetry_tfs, device=self.device, dtype=torch.float)

        logging.info("reset done")

    def get_tf_to_centered_mesh(self):
        tf_to_center = torch.eye(4, dtype=torch.float, device=self.device)
        tf_to_center[:3, 3] = - \
            torch.as_tensor(self.model_center,
                            device=self.device, dtype=torch.float)
        return tf_to_center

    def to_device(self, s='cuda:0'):
        for k in self.__dict__:
            self.__dict__[k] = self.__dict__[k]
            if torch.is_tensor(self.__dict__[k]) or isinstance(self.__dict__[k], nn.Module):
                logging.info(f"Moving {k} to device {s}")
                self.__dict__[k] = self.__dict__[k].to(s)
        for k in self.mesh_tensors:
            logging.info(f"Moving {k} to device {s}")
            self.mesh_tensors[k] = self.mesh_tensors[k].to(s)
        if self.refiner is not None:
            self.refiner.model.to(s)
        if self.scorer is not None:
            self.scorer.model.to(s)
        if self.glctx is not None and s != "cpu" and torch.cuda.is_available():
            self.glctx = dr.RasterizeCudaContext(s)

    def make_rotation_grid(self, min_n_views=40, inplane_step=60):
        cam_in_obs = sample_views_icosphere(n_views=min_n_views)
        logging.info(f'cam_in_obs:{cam_in_obs.shape}')
        rot_grid = []
        for i in range(len(cam_in_obs)):
            for inplane_rot in np.deg2rad(np.arange(0, 360, inplane_step)):
                cam_in_ob = cam_in_obs[i]
                R_inplane = euler_matrix(0, 0, inplane_rot)
                cam_in_ob = cam_in_ob @ R_inplane
                ob_in_cam = np.linalg.inv(cam_in_ob)
                rot_grid.append(ob_in_cam)

        rot_grid = np.asarray(rot_grid)
        logging.info(f"rot_grid:{rot_grid.shape}")
        rot_grid = mycpp.cluster_poses(
            35, 99999, rot_grid, self.symmetry_tfs.data.cpu().numpy())
        self.rot_grid = np.asarray(rot_grid)
        # logging.info(f"after cluster, rot_grid:{rot_grid.shape}")
        # self.rot_grid = torch.as_tensor(
        #     rot_grid, device='cuda', dtype=torch.float)
        logging.info(f"self.rot_grid: {self.rot_grid.shape}")

    def generate_random_pose_hypo(self, center):
        '''
        @scene_pts: torch tensor (N,3)
        '''
        ob_in_cams = self.rot_grid.copy()
        ob_in_cams[:, :3, 3] = center.reshape(1, 3)
        return ob_in_cams

    def guess_translation(self, depth, mask, K):
        vs, us = np.where(mask > 0)
        if len(us) == 0:
            logging.info(f'mask is all zero')
            return np.zeros((3))
        uc = (us.min() + us.max()) / 2.0
        vc = (vs.min() + vs.max()) / 2.0
        valid = mask.astype(bool) & (depth > 0)
        if not valid.any():
            logging.info(f"valid is empty")
            return np.zeros((3))

        zc = np.median(depth[valid])
        center = (np.linalg.inv(K) @
                  np.asarray([uc, vc, 1]).reshape(3, 1)) * zc

        return center.reshape(3)

    def register(self, K, rgb, depth, ob_mask, ob_id=None, glctx=None, iteration=1, id_str=None, init_pose=None):
        '''Copmute pose from given pts to self.pcd
        @pts: (N,3) np array, downsampled scene points
        '''
        set_seed(0)

        if self.glctx is None:
            if glctx is None:
                if self.device != "cpu" and torch.cuda.is_available():
                    self.glctx = dr.RasterizeCudaContext()
                else:
                    raise RuntimeError("RasterizeCudaContext requires CUDA, but device is CPU")
            else:
                self.glctx = glctx

        if isinstance(depth, torch.Tensor):
            depth = depth.cpu().numpy()

        normal_map = None
        valid = (depth > MIN_VALID_DEPTH) & (
            depth < MAX_VALID_DEPTH) & (ob_mask > 0)
        center = self.guess_translation(depth=depth, mask=ob_mask, K=K)
        if valid.sum() < 100:
            logger.warning(
                f'num of valid depth too small ({valid.sum()}), return None')
            pose = np.eye(4)
            pose[:3, 3] = center
            return None

        self.H, self.W = depth.shape[:2]
        self.K = K
        self.ob_id = ob_id
        self.ob_mask = ob_mask

        poses = self.generate_random_pose_hypo(center)

        # if init_pose is not None:
        #     init_pose = init_pose.reshape(
        #         1, 4, 4)
        #     # init_pose[:, :3, 3] = center.reshape(1, 3)
        #     init_pose = init_pose @ np.linalg.inv(
        #         self.get_tf_to_centered_mesh().cpu().numpy())
        #     poses = init_pose
        # poses = np.concatenate((poses, init_pose), axis=0)

        xyz_map = depth2xyzmap(depth, K)
        poses, vis, _ = self.refiner.predict(mesh=self.mesh, mesh_tensors=self.mesh_tensors, rgb=rgb, depth=depth, K=K, ob_in_cams=poses,
                                             normal_map=normal_map, xyz_map=xyz_map, glctx=self.glctx, mesh_diameter=self.diameter, iteration=iteration, get_vis=self.debug > 2)
        if vis is not None and self.debug > 2:
            os.makedirs(f'{self.debug_dir}/refiner_score', exist_ok=True)
            imageio.imwrite(
                f'{self.debug_dir}/refiner_score/{id_str}_vis_refiner.png', vis)

        scores, vis = self.scorer.predict(mesh=self.mesh, rgb=rgb, depth=depth, K=K, ob_in_cams=poses.data.cpu().numpy(
        ), normal_map=normal_map, mesh_tensors=self.mesh_tensors, glctx=self.glctx, mesh_diameter=self.diameter, get_vis=self.debug > 2)
        if vis is not None and self.debug > 2:
            os.makedirs(f'{self.debug_dir}/refiner_score', exist_ok=True)
            imageio.imwrite(
                f'{self.debug_dir}/refiner_score/{id_str}_vis_score.png', vis)

        ids = torch.as_tensor(scores).argsort(descending=True)
        logging.info(f'sort ids:{ids}')
        scores = scores[ids]
        poses = poses[ids]

        logging.info(f'sorted scores:{scores}')

        best_pose = poses[0] @ self.get_tf_to_centered_mesh()
        self.pose_last = poses[0]
        self.best_id = ids[0]

        self.poses = poses
        self.scores = scores

        return best_pose.data.cpu().numpy()

    def compute_add_err_to_gt_pose(self, poses):
        '''
        @poses: wrt. the centered mesh
        '''
        return -torch.ones(len(poses), device=self.device, dtype=torch.float)

    def track_one(self, rgb, depth, K, iteration=1, extra={}, mask=None, id_str=None):
        if self.pose_last is None:
            logger.error("Please init pose by register first")
            return None
        if isinstance(depth, np.ndarray):
            depth = torch.as_tensor(
                depth, device=self.device, dtype=torch.float)

        xyz_map = depth2xyzmap_batch(depth[None], torch.as_tensor(
            K, dtype=torch.float, device=self.device)[None], zfar=np.inf)[0]

        pose, vis, is_valid_update = self.refiner.predict(mesh=self.mesh, mesh_tensors=self.mesh_tensors, rgb=rgb, depth=depth, K=K, ob_in_cams=self.pose_last.reshape(
            1, 4, 4).data.cpu().numpy(), normal_map=None, xyz_map=xyz_map, mesh_diameter=self.diameter, glctx=self.glctx, iteration=iteration, get_vis=self.debug > 2)
        logging.info("pose done")
        if self.debug > 2:
            extra['vis'] = vis
        self.pose_last = pose
        return (pose @ self.get_tf_to_centered_mesh()).data.cpu().numpy().reshape(4, 4)
