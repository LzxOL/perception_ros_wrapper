#!/bin/bash

CUDA_VISIBLE_DEVICES=0 \
python run_demo.py \
 -l /shared/user/lintao.guo/datasets/aurora/motion_capture/left_ir -r /shared/user/lintao.guo/datasets/aurora/motion_capture/right_ir \
 --cam_K /shared/user/lintao.guo/datasets/aurora/motion_capture/K.txt \
 --out_dir /shared/user/lintao.guo/datasets/aurora/motion_capture/results/fs_third_cam \
 --transform_to_third_cam \
 --extrinsic_file /shared/user/lintao.guo/datasets/aurora/motion_capture/d2c.txt \
 --third_cam_K /shared/user/lintao.guo/datasets/aurora/motion_capture/K_rgb.txt \
 --device cuda:0