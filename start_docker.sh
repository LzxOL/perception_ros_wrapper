docker run --gpus all -u root --name perception -it \
    --net host \
    --ipc host\
    -v /home/:/home/ \
    -v /media/tatum/462F64608572D8E2/projects:/media/tatum/462F64608572D8E2/projects \
    -e NVIDIA_VISIBLE_DEVICES=all \
    -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    harbor.corenetic.ai/cv/aurora_detection_pytorch2.4.0-cuda12.1:v5.2.2 \
    /bin/bash
