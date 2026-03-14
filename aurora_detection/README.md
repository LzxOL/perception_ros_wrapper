# AuroraDetection

Detection All-in-One:

- 2D detection, segmentation, tracking
>
> - Yolo: closed-set detection
> - GroudingDINO/Florence2: open-vocabulary detection using natural language

- 6D pose estimation and tracking

## Getting started

### Setup ENV

#### x86

```
# pull docker image
docker pull harbor.corenetic.ai/cv/aurora_detection_pytorch2.4.0-cuda12.1:v5.3.1

# start container
docker run --gpus all -u root --name ** -it \
    --net host \
    --ipc host\
    -v /data:/data \
    -v /shared/user/:/shared/user \
    -v /home/**/workspace:/home/**/workspace \
    -e NVIDIA_VISIBLE_DEVICES=all \
    -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    harbor.corenetic.ai/cv/aurora_detection_pytorch2.4.0-cuda12.1:v5.3.1 \
    /bin/bash
```

#### ARM (Nvidia Jetson AGX)

Follow [AGX 感知环境部署](https://hwu746vby10.feishu.cn/wiki/E2ZUwxd3jisUtfkzVOBcxfJwnOg)

### Setup code and extensions

```
git clone --recurse-submodules git@gitlab.corenetic.ai:learning/aurora/aurora_detection.git
git checkout dev
git submodule update --init --recursive
```

以下命令需在 docker 内运行

```
## If it's the first time you launch the container, you need to build extensions.
## it might take a while.
sh build_all.sh
```

### Setup models

```bash
scp -r <your_username>@10.3.0.34:/shared/user/lintao.guo/models/bioexp_detection/models aurora_detection/bioexp_detection/
scp -r <your_username>@10.3.0.34:/shared/user/lintao.guo/models/foundationpose/weights aurora_detection/foundationpose/
```

## How to run

### Configuration Structure (`config/config.yaml`)

**Pose Configuration:**

```yaml
pose:
  register_refine_iter: 2  #pose registration refine iteration
  track_refine_iter: 2 #pose tracking refine itertiion
  validate_pose_iou_thresholds: #pose min iou for validation 
    default: 0.1
  dot_product_threshold_with_desired_direction: #pose min dot product with specified desired direction
    pipette_shaft: 0.3
    default: 0.0
  needs_depth_based_rgb_preprocess: ["pipette", "pipette_stand", "50ml_centrifuge_tube_no_cap", "cup", "spoon_head"] #selected categories to do rgb image processing based on depth range(mask out thoes fall out of depth range) 
  depth_based_rgb_preprocess_valid_depth_range: #choose vaule based on deployment scenarios
    min: 0.1
    max: 0.65
```

**Apriltag Configuration**

```yaml
apriltag:
  tag_families: "tag25h9 tag36h11" #supported tag families
  tag_size: 0.02 # default tag size in meter
```

**2D Detection Configuration**

参考 [2D 检测配置文件](https://gitlab.corenetic.ai/learning/aurora/bioexp_detection/-/blob/dev/config/config.yaml?ref_type=heads)  
**⚠️ Important** 检测模块支持不同场景的 closed-set detection(YOLO)，也支持 open-vocabulary detection(GroundingDINO), 详情见  [2D 检测 README.md](https://gitlab.corenetic.ai/learning/aurora/bioexp_detection/-/blob/dev/README.md?ref_type=heads)**

### 初始化 aurora_detector

```python
aurora_perception = AuroraDetection(debug=2, debug_dir="./debug")
```

- debug=0: debug off
- debug=1: save input and final 2d detection and 6d pose results
- debug=2: save all  

### Run pose detection

```python
## 6D pose estimation
pose_vis, pose_res = aurora_perception.estimate_pose(
                obj_id=2, color=color, depth=depth, K=K, cam_id="hand_eye", mode="detect", validate_pose=False, sort_by="score", preprocess_depth=True) 
```

#### 参数说明

输入:  

- obj_id: 物体 ID(int) 或者类别名(str)；物体映射表参考 [2D 检测映射表](https://gitlab.corenetic.ai/learning/aurora/bioexp_detection/-/blob/dev/docs/detection_class_mapping.md?ref_type=heads) 或者参考 [获取检测模型 ID 映射表](#获取检测模型-id-映射表)
- color: 通道顺序 bgr
- depth: 深度图像，需与 color 尺寸相同
- K： 相机内参
- cam_id: "hand_eye" or "head_eye"
- mode: "detect" or "track"
- validate_pose： 是否校验 pose_res 有效性
- sort_by: one of ["score", "center", "tracking_id"]，
  - 当 sort_by=“score”, 按分数从高到低排序
  - 当 sort_by="tracking_id", 按 tracking_id 由小到大排序
  - 当 sort_by="center", 按 bbox 中心点到图片中心距离由近到远排序

>注意：使用 botsort/bytetrack 作为追踪时，返回结果默认按照 tracking_id 排序

- preprocess_depth: 是否对 depth 做预处理

>建议：使用 FoundationStereo 时关闭，其他情况打开；默认打开

输出:  

- pose_vis: pose 可视化图像
- pose_res: 4x4 pose matrix; 如果结果为空返回 None

### Run 2D detection

#### YOLO Detection (Closed-Set)

```python
## YOLO 2D detection - 使用预定义类别
# 使用类别 ID
det_vis, det_res = aurora_perception.detect(img=color, obj_ids=[2], mode="detect", sort_by="score")

# 使用类别名称
det_vis, det_res = aurora_perception.detect(img=color, obj_ids=["pipette", "plastic_box"], mode="detect", sort_by="score")

# 检测所有预定义类别
det_vis, det_res = aurora_perception.detect(img=color, obj_ids=None, mode="detect", sort_by="score")
```

#### GroundingDINO Detection (Open-Vocabulary)

```python
## GroundingDINO 2D detection - 使用自然语言描述
# 检测任意物体类别
det_vis, det_res = aurora_perception.detect(img=color, obj_ids=["test tube", "biological sample", "laboratory equipment"], mode="detect", sort_by="score")

# 更具体的描述
det_vis, det_res = aurora_perception.detect(img=color, obj_ids=["red plastic container", "metal spatula", "glass beaker"], mode="detect", sort_by="score")
```

#### 参数说明

输入:  

- **obj_ids**:
  - **YOLO**: list[int] or list[str] 类型；物体 ID 映射表参考 [2D 检测 README.md](https://gitlab.corenetic.ai/learning/aurora/bioexp_detection/-/blob/dev/README.md?ref_type=heads#run-prediction)或者参考 [获取检测模型 ID 映射表](#获取检测模型-id-映射表)
  - **GroundingDINO**: list[str] 类型，支持任意自然语言描述的物体类别
- color: 通道顺序 bgr
- mode: "detect" or "track"
- sort_by: one of ["score", "center", "tracking_id"]，
  - 当 sort_by="score", 按分数从高到低排序
  - 当 sort_by="tracking_id", 按 tracking_id 由小到大排序
  - 当 sort_by="center", 按 bbox 中心点到图片中心距离由近到远排序

>注意：使用 botsort/bytetrack 作为追踪时，返回结果默认按照 tracking_id 排序  
>注意：GroundingDINO 目前仅支持 SAM2 追踪方法

输出:  

- det_vis: detection 可视化图像
- det_res: List[Dict] 结构，长度为检测到的物体数量; 如果检测结果为空，返回 [];

det_res 示例：

```python
[
    {
        'label': 'plastic_box',
        'score': 0.985, 
        'bbox': [x1, y1, x2, y2],
        'tracking_id': int, 从 1 开始,
        'image_shape': (480, 640), 
        'polygon': [np.array([[x1, y1],[x2, y2] ...]), np.array([])],
    } ,
    {
        ...
    } 
]
```

可以通过以下方式完成 polygon 和 binary mask 互相转换

```python
# 由 binary mask 转换为 polygons
polygons = mask_to_polygon(mask)
# 由 polygons 转换为 binary_mask
binary_mask = polygon_to_mask(polygons)
```

### Run tracking on customized bbox - SAM2 only

#### Init/Reset tracking objects (单个视频流调用一次)
>
> 注意：只需在初始化 tracking objects 时传入相应的 bboxes，后续视频流会自动追踪该物体

#### Start tracking（初始化目标物 bboxes 后，只需调用以下接口持续 tracking）

```
det_vis, det_res = aurora_perception.track_customized_bboxes(img, input_bboxes=bboxes)
```

其中，

- bboxes 为 Nx4 np.ndarray
获取后续追踪结果

```python
det_vis, det_res = aurora_perception.track_customized_bboxes(img)
```

### Run apriltag detection

```python
tag_vis,tag_dets = aurora_perception.detect_apriltag(img, K=K, tag_size=None)
```

#### 参数说明

输入：

- img: bgr 图像
- K: 相机内参
- tag_size: apriltag 尺寸,单位为 m；如果为 None，则使用 config.yaml 默认值

输出：

- tag_vis: 检测结果可视化
- tag_dets: List[Dict]
示例：

```python
[{
   'id': 'tag25h9_0', 
   'center': array([428.53477779, 320.8648473 ]), 
   'pose': array([[ 0.99838565,  0.04270647, -0.03744651, -0.12778982],
       [-0.01242969,  0.80758226,  0.58962394, -0.02551586],
       [ 0.0554219 , -0.58820663,  0.80680938,  0.40764001]])
}]
```

### 获取检测模型 ID 映射表

```python
id_mappings = aurora_perception.get_detection_id_mappings()
```

## 运行 demo

```bash
CUDA_VISIBLE_DEVICES=0 python run_detection.py
```

## ROS2

参考 [机器人通信异常分析和解决](https://hwu746vby10.feishu.cn/wiki/E8wdwnNrwi14nMkkT3VcM4v8n4e) 3.2 章节修改 cyclonedds.xml

## 其他

- [How to add new CAD model?](./docs/how_to_add_new_CAD_model.md)
