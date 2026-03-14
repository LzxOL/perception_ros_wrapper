# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.


from estimater import *
from datareader import *
from depth_processor import DepthProcessor
import argparse
import json

import time

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    code_dir = os.path.dirname(os.path.realpath(__file__))
    parser.add_argument('--mesh_file', "-m", type=str,
                        default=f'{code_dir}/demo_data/mustard0/mesh/textured_simple.obj')
    parser.add_argument('--root_path', "-r", type=str,
                        default=f'{code_dir}/demo_data/mustard0')
    parser.add_argument('--est_refine_iter', type=int, default=5)
    parser.add_argument('--track_refine_iter', type=int, default=2)
    parser.add_argument("--cam", "-c", default="/home/lintao.guo/workspace/test_dataset/data/6D/benchmark/calibs/Gemini336_cam_K.txt",
                        help="Path to camera information")
    parser.add_argument('--debug', type=int, default=2)
    parser.add_argument('--output_dir', "-o", type=str,
                        default=f'{code_dir}/debug')
    parser.add_argument('--device', type=str, default="cuda:0",
                        help="Device to use for computation (e.g., cuda:0, cuda:3, cpu)")
    args = parser.parse_args()

    device = args.device
    torch.cuda.set_device(device)
    set_logging_format()
    set_seed(0)

    cam_id = "hand_eye"
    zmin = CAM_VALID_DEPTH_RANGE[cam_id]["min"]
    zmax = CAM_VALID_DEPTH_RANGE[cam_id]["max"]

    mesh = trimesh.load(args.mesh_file, force="mesh")
    # mesh.apply_scale(0.001)

    debug = args.debug
    output_dir = args.output_dir
    os.makedirs(os.path.join(output_dir, "track_vis"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "ob_in_cam"), exist_ok=True)

    # original foundationpose code, which will change the coordinate system
    # to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
    # bbox = np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3)

    # keep original coordinate system
    to_origin = np.eye(4)
    max_xyz = mesh.vertices.max(axis=0)
    min_xyz = mesh.vertices.min(axis=0)
    origin = (min_xyz + max_xyz) / 2
    to_origin[:3, 3] = -origin
    extents = max_xyz - min_xyz
    bbox = np.stack([-extents / 2, extents / 2], axis=0)

    scorer = ScorePredictor(device=device)
    refiner = PoseRefinePredictor(device=device)
    # initialize DepthProcessor from yaml
    depth_processor = DepthProcessor()
    glctx = dr.RasterizeCudaContext(device=torch.device(device))
    est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                         scorer=scorer, refiner=refiner, debug_dir=output_dir, debug=debug, glctx=glctx, device=device)
    logging.info("estimator initialization done")

    reader = YcbineoatReader(
        video_dir=args.root_path, cam_file=args.cam, shorter_side=None, zfar=np.inf)

    total = 0
    track_total = 0
    reg_total = 0

    total_objects = 2
    for obj_id in range(total_objects):
        if total_objects == 1:
            obj_id = None
        for i in range(len(reader.color_files)):
            print(f"Processing {reader.id_strs[i]}")
            color = reader.get_color(i)
            depth = reader.get_depth(i)
            mask = reader.get_mask(i, obj_id=obj_id)
            if mask is None:
                print(f"{reader.id_strs[i]} mask is None")
                continue
            mask = mask.astype(bool)
            save_name = f"{reader.id_strs[i]}_{obj_id:06d}" if obj_id is not None else reader.id_strs[i]
            init_pose = reader.get_init_pose(i)

            if debug >= 2:
                os.makedirs(f'{output_dir}/depth_vis', exist_ok=True)
                depth_vis = masked_depth_to_vis(
                    depth, mask, zmin=zmin, zmax=zmax, inverse=True)
                cv2.imwrite(
                    f'{output_dir}/depth_vis/{save_name}.png', depth_vis)

            start = time.time()
            depth = depth_processor.process(depth, mask, cam_id=cam_id)
            if depth is None:
                print(f"Invalid depth after processing: {reader.id_strs[i]}")
                continue
            if debug >= 2:
                os.makedirs(f"{output_dir}/masked_depth/", exist_ok=True)
                masked_depth_vis = masked_depth_to_vis(
                    depth, mask, zmin=zmin, zmax=zmax, inverse=True)
                cv2.imwrite(
                    f"{output_dir}/masked_depth/{save_name}.png", masked_depth_vis)

                processed_depth_folder = os.path.join(
                    output_dir, "processed_depth")
                os.makedirs(processed_depth_folder, exist_ok=True)
                cv2.imwrite(os.path.join(processed_depth_folder,
                            f"{save_name}.png"), (depth.cpu().numpy() * 1000).astype(np.uint16))

            if i == 0:
                pose = est.register(K=reader.K, rgb=color, depth=depth,
                                    ob_mask=mask, iteration=args.est_refine_iter, id_str=save_name, init_pose=init_pose)
                reg_end = time.time()
                reg_total += (reg_end - start)
                print(
                    f"Time consumed: {reg_end - start:.5f}")

            else:
                pose = est.track_one(rgb=color, depth=depth, K=reader.K,
                                     iteration=args.track_refine_iter, mask=mask, id_str=save_name)
                track_end = time.time()
                track_total += (track_end - start)
                print(
                    f"Time consumed: {track_end - start:.5f}")

            os.makedirs(f'{output_dir}/poses', exist_ok=True)
            detections = {"pose": pose.reshape(4, 4).tolist()}
            with open(f'{output_dir}/poses/{save_name}.json', "w") as f:
                json.dump(detections, f, indent=4)

            if debug >= 1:
                center_pose = pose @ np.linalg.inv(to_origin)
                vis = draw_posed_3d_box(
                    reader.K, img=color, ob_in_cam=center_pose, bbox=bbox)
                vis = draw_xyz_axis(vis, ob_in_cam=center_pose, scale=0.1,
                                    K=reader.K, thickness=3, transparency=0, is_input_rgb=True)

            if debug >= 2:
                os.makedirs(f'{output_dir}/track_vis', exist_ok=True)
                imageio.imwrite(
                    f'{output_dir}/track_vis/{save_name}.png', vis)
        print(
            f"Average time consumed: {0 if len(reader.color_files) == 0 else (reg_total + track_total) / len(reader.color_files):.5f}")
        print(
            f"Average track: {0 if len(reader.color_files) <= 1 else track_total / (len(reader.color_files) - 1)}")
