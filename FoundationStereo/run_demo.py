# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.


import os
import sys
import glob
import argparse
from tqdm import tqdm
import warnings
from loguru import logger

# Import the StereoDepth from the separate module
from depth_estimation import StereoDepthEstimator
from fs_utils import *

warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=DeprecationWarning)
warnings.simplefilter(action='ignore', category=UserWarning)


if __name__ == "__main__":
    code_dir = os.path.dirname(os.path.realpath(__file__))
    parser = argparse.ArgumentParser(description="FoundationStereo Processing")

    parser.add_argument('--device', default='cuda:0', type=str,
                        help='Device to use for inference')

    # Input options
    parser.add_argument('--left_dir', "-l", default='assets/left_ir', type=str,
                        help='Directory containing left images or path to specific left image')
    parser.add_argument('--right_dir', "-r", default='assets/right_ir', type=str,
                        help='Directory containing right images or path to specific right image')
    parser.add_argument('--left_pattern', default='*.png', type=str,
                        help='Glob pattern for left images when directory is provided')
    parser.add_argument('--right_pattern', default='*.png', type=str,
                        help='Glob pattern for right images when directory is provided')
    parser.add_argument('--pair_mode', default='name', type=str, choices=['name', 'index'],
                        help="How to pair left/right images: 'name' (matching filenames) or 'index' (sorted order)")
    parser.add_argument('--left_replace', default='left', type=str,
                        help='String to replace in left filenames for matching')
    parser.add_argument('--right_replace', default='right', type=str,
                        help='String to replace in right filenames for matching')

    # Camera parameters
    parser.add_argument('--cam_K', default='assets/K_ir.txt', required=True,
                        type=str, help='Camera intrinsic matrix and baseline file')
    parser.add_argument('--extrinsic_file', default=None, required=False,
                        type=str, help='Extrinsic parameters file for third camera transformation')
    parser.add_argument('--third_cam_K', default=None, required=False, type=str,
                        help='Third camera intrinsic matrix file')

    # Output options
    parser.add_argument('--debug', default=0, type=int,
                        help='Debug level: 0=off, 1=save depth result, 2=save point cloud, 3=save left/right image')
    parser.add_argument('--out_dir', "-o", default=f'{code_dir}/output/', type=str,
                        help='Output directory for results')

    args = parser.parse_args()

    estimator = StereoDepthEstimator(
        device=args.device, debug=args.debug, debug_dir=args.out_dir)

    # Get image pairs
    if os.path.isdir(args.left_dir) and os.path.isdir(args.right_dir):
        left_images = sorted(
            glob.glob(os.path.join(args.left_dir, args.left_pattern)))
        right_images = sorted(
            glob.glob(os.path.join(args.right_dir, args.right_pattern)))

        if args.pair_mode == 'index':
            max_frames = min(len(left_images), len(right_images))
            left_images = left_images[:max_frames]
            right_images = right_images[:max_frames]
            print(
                f"Found {len(left_images)} left and {len(right_images)} right images, processing {max_frames} frames")
            image_pairs = list(zip(left_images, right_images))
        else:
            left_basenames = [os.path.basename(f) for f in left_images]
            right_basenames = [os.path.basename(f) for f in right_images]

            if args.left_replace and args.right_replace:
                left_keys = [f.replace(args.left_replace, '')
                             for f in left_basenames]
                right_keys = [f.replace(args.right_replace, '')
                              for f in right_basenames]
            else:
                left_keys = left_basenames
                right_keys = right_basenames

            image_pairs = []
            for i, left_key in enumerate(left_keys):
                if left_key in right_keys:
                    j = right_keys.index(left_key)
                    image_pairs.append((left_images[i], right_images[j]))

            if len(image_pairs) == 0:
                logger.warning(
                    "No matching image pairs found! Falling back to index-based pairing.")
                image_pairs = list(zip(left_images, right_images))
    else:
        image_pairs = [(args.left_dir, args.right_dir)]

    logger.info(f"Found {len(image_pairs)} image pairs to process")

    # Load camera parameters
    camera_matrix = load_camera_params_from_file(args.cam_K)

    # Load extrinsic parameters if needed
    rotation_matrix = None
    translation_vector = None
    third_camera_matrix = None

    if args.extrinsic_file is not None:
        rotation_matrix, translation_vector = load_extrinsic_params_from_file(
            args.extrinsic_file)
    if args.third_cam_K is not None:
        third_camera_matrix = load_camera_params_from_file(args.third_cam_K)

    total_time = 0

    # Process each pair
    for left_file, right_file in tqdm(image_pairs, total=len(image_pairs)):
        try:
            # Load images
            left_img, right_img = load_images_from_files(left_file, right_file)

            # Get base name
            base_name = os.path.splitext(os.path.basename(left_file))[0]
            start_time = time.time()
            # Process stereo pair
            depth_vis, depth = estimator.generate_depth(
                left_img, right_img, camera_matrix,
                rotation_matrix, translation_vector, third_camera_matrix,
                id_str=base_name
            )
            end_time = time.time()
            total_time += end_time - start_time
            logger.info(f"Time taken: {end_time - start_time} seconds")
        except Exception as e:
            logger.exception(
                f"Failed to process pair {left_file}, {right_file}: {str(e)}")
            continue

    logger.info("Processing complete!")
    logger.info(
        f"Total time taken: {total_time} seconds, {total_time/len(image_pairs):.4f} seconds per image")
