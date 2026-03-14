#! /bin/bash
export XFORMERS_DISABLED=1 

WIDTH=640
HEIGHT=480
VALID_ITERS=32
MODEL_SIZE=vit_l
MODEL_NAME=model

CUDA_VISIBLE_DEVICES=1 python scripts/make_onnx.py \
--ckpt_dir ./weights/${MODEL_SIZE}/${MODEL_NAME}.pth \
--save_path ./weights/${MODEL_SIZE}/${MODEL_NAME}_val${VALID_ITERS}_${WIDTH}x${HEIGHT}.onnx \
--height ${HEIGHT} \
--width ${WIDTH} \
--valid_iters ${VALID_ITERS}

CUDA_VISIBLE_DEVICES=1 /usr/src/tensorrt/bin/trtexec \
--onnx=./weights/${MODEL_SIZE}/${MODEL_NAME}_val${VALID_ITERS}_${WIDTH}x${HEIGHT}.onnx \
--saveEngine=./weights/${MODEL_SIZE}/${MODEL_NAME}_val${VALID_ITERS}_${WIDTH}x${HEIGHT}.engine \
--fp16 \
--verbose