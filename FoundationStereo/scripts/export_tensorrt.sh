#!/bin/bash

# Get TensorRT version
TRT_VERSION=$(dpkg -l | grep -i tensorrt | awk '{print $3}' | head -1 | cut -d'-' -f1)

MODEL_TYPE="vit_s"
MODEL_NAME="model_val32_w640_h480"
# Export with version in filename
/usr/src/tensorrt/bin/trtexec \
    --onnx=./weights/${MODEL_TYPE}/${MODEL_NAME}.onnx \
    --verbose \
    --saveEngine=./weights/${MODEL_TYPE}/${MODEL_NAME}_trt${TRT_VERSION}.engine \
    --fp16 
