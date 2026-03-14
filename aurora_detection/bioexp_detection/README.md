# General 2D Detection/Segmentation/Tracking

检测方法：
- **YOLO**: 高速封闭集检测（固定类别）
- **GroundingDINO**: 开放词汇检测（文本提示驱动）
- **Florence2**: 开放词汇检测（文本提示驱动）

分割方法：
- **SAM2**
- **NanoSAM**

追踪方法：
- **botsort**
- **bytetrack**
- **SAM2**

## Getting started
### Docker Env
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
### Setup code and extensions

```
git clone git@gitlab.corenetic.ai:robot/percpetion/bioexp_detection.git
cd bioexp_detection
git checkout dev
```
以下命令需在 docker 内运行
```
## If it's the first time you launch the container, you need to build extensions.
## it might take a while.
sh build_all.sh
```
### Setup models

#### YOLO/GroundingDINO/Florence 模型
- 拷贝模型文件，地址：10.3.0.34：/shared/user/lintao.guo/models/bioexp_detection/models/* 并放置在 ./models/ 下  

#### SAM2 模型
- 首次使用时自动下载对应大小的模型
> **注意**: 模型文件较大，首次下载可能需要一些时间，请确保网络连接稳定

支持的模型类型：
- **SAM2**: `tiny`, `small`, `base`, `large`
- **GroundingDINO**: `swint`, `swinb`
- **Florence2**: `Florence2-large`, `Florence2-base`

## 文件结构说明
```
bioexp_detection/
├── assets/              # 实例图片
├── config/              # 配置文件  
├── models/              # 检测/分割模型
├── grounding_dino/      # GroundingDINO 源码
├── sam2/                # SAM2 分割、tracking
├── nanosam/             # NanoSAM 分割
├── common_utils.py      # 通用工具函数
└── bioexp_detector.py   # 主检测器类
```


## How to run

### 初始化 Detector
```python
detector = BioExpDetector(device="cuda:0")
```

> **Note**: 
- 系统同时支持 Aurora/Lyra/Titan 检测，需在配置文件中指定相应的模型路径
- GroundingDINO 检测方法无需预训练模型即可检测任意物体
- 首次使用时会自动下载所需的 SAM2 和 GroundingDINO 模型文件

#### 配置文件结构示例：

```yaml
## detection
det_method: "yolo"  ## ["yolo", "groundingdino", "florence2"]
yolo:
  # path relative to bioexp_detection root directory
  model_path: "models/bio_det_3.5.pt"  ## for bioexp
  # model_path: "models/titan_det_3.0.pt"  ## for titan
  iou: 0.6
  imgsz: 640
  conf: 0.5
  half: false

groundingdino:
  model_type: "swint"  ## ["swint", "swinb"]
  box_threshold: 0.35
  text_threshold: 0.25

florence2:
  model_path: "models/florence2" ## prefered to use local model path, or ["microsoft/Florence-2-large", "microsoft/Florence-2-base"] from huggingface
  max_new_tokens: 1024
  early_stopping: false
  do_sample: false
  num_beams: 3

## segmentation and tracking
seg_method: "sam2"  ## ["sam2", "nanosam"] 
tracking_method: "sam2"  ## ["botsort", "bytetrack", "sam2"]
# 注意：GroundingDINO 不支持 botsort/bytetrack，会自动切换到 sam2

seg_method: "sam2"  ## ["sam2", "nanosam"]
tracking_method: "sam2"  ## ["botsort", "bytetrack", "sam2"]

sam2:
  model_type: "large"  ## ["tiny", "small", "base_plus", "large"]
  tracking_prompt: "box"  ## ["box", "mask"]

nanosam:
  image_encoder_path: "models/resnet18_small_image_encoder_fp16.engine"
  mask_decoder_path: "models/mobile_sam_mask_decoder_fp16.engine"
  max_batch_size: 16
  image_encoder_size: 1024
  orig_image_encoder_size: 1024

botsort_tracker_config_path: "config/botsort.yaml"
bytetrack_tracker_config_path: "config/bytetrack.yaml"



```
> ***精度优先时建议使用 sam2 tracker， 追踪效果最优；性能优先时建议使用 botsort/bytetrack 时延低*** 

参数设置:  
tracking_method 可选 ["sam2", "botsort", "bytesort"] 其中之一  
tracking_prompt 可选 ["box", "mask"] 其中之一，并且只有当 tracking_method="sam2" 时生效

更详细的,   
- 当 tracking_method="sam2" 时，使用 sam2 tracker; 此时可以设置 tracking_prompt="mask" or "box", 与原始 sam2 prompt 使用方法一致    
- 当 tracking_method="botsort" 或 “bytesort” 时，对应使用 botsort tracker、bytesort tracker

### Run prediction

#### 统一检测接口
系统支持两种检测方法，使用相同的 API 接口：

##### YOLO 检测（封闭集）
物体 ID 映射表参考 [ID Mappings](./docs/detection_class_mapping.md)    
```python
# 使用类别 ID（整数）
results = detector(img, classes=[3], sort_by="score")

# 检测所有类别
results = detector(img, classes=None, sort_by="score")

# 使用类别名称（字符串）- 自动转换为 ID
results = detector(img, classes=["pipette", "spoon"], sort_by="score")
```

##### GroundingDINO/Florence2 检测（开放词汇）
```python
# 使用自然语言类别名称
results = detector(img, classes=["pipette", "test tube", "biological sample"], sort_by="score")
```

#### 参数说明
- **classes**: 
  - YOLO: 类别 ID 列表（整数）或类别名称（字符串）
  - GroundingDINO: 类别名称列表（字符串），支持任意自然语言描述
- **sort_by**: 支持 ["score", "center", "tracking_id"]
  - "score": 按分数从高到低排序  
  - "tracking_id": 按 tracking_id 由小到大排序
  - "center": 按 bbox 中心点到图片中心距离由近到远排序

results: List[Dict]，长度为检测到的物体数量  
e.g.  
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
binary_mask = polygon_to_mask(polygons, image_shape[:2])
```
#### 注意：当使用检测模型时，内部逻辑会自动调用 SAM 生成 masks；当使用分割模型时，返回结果为当前模型推理结果

### Run tracking

#### 统一追踪接口
追踪功能支持两种检测方法，使用相同的 API：

##### YOLO 追踪
```python
# 追踪特定类别（整数 ID）
results = detector.track(img, classes=[3])

# 追踪特定类别（字符串名称）
results = detector.track(img, classes=["pipette"])

# 追踪所有检测到的物体
results = detector.track(img, classes=None)
```

##### GroundingDINO 追踪
```python
# 追踪自然语言描述的物体
results = detector.track(img, classes=["pipette", "test tube"])
```

#### 重要说明
- **GroundingDINO/Florence2**: 仅支持 SAM2 追踪，botsort/bytetrack 会自动切换到 SAM2
- **YOLO**: 支持所有追踪方法（SAM2, botsort, bytetrack）

#### 注意：如切换场景或目标物体发生变化时，需清空 tracking objects
```python
detector.reset_tracking()
```

### Run sam2 tracking - 自定义 bbox
#### Init/Reset tracking objects (单个视频流调用一次)
> 注意：只需在初始化 tracking objects 时传入相应的 bboxes，后续视频流会自动追踪该物体
```
results = detector.track_customized_bboxes(img, input_bboxes=bboxes, classes=classes)
 ```
其中：  
- bboxes 为 Nx4 np.ndarray
- classes 为类别 ID，可以是 None 或者长度为 1 或 N 的 list
- results 同上
> ***如果 classes is None, 则设置类别 ID 为 0（只影响可视化效果，不影响追踪性能）***   

#### Start tracking（初始化目标物 bboxes 后，只需调用以下接口持续 tracking）
```
results = detector.track_customized_bboxes(img)
```
## 检测方法对比

### YOLO vs GroundingDINO/Florence2

| 特性 | YOLO | GroundingDINO/Florence2 |
|------|------|---------------|
| **检测类型** | 封闭集（固定类别） | 开放词汇（任意类别） |
| **速度** | 快速 (~10-50ms) | 较慢 (~100-500ms) |
| **灵活性** | 限制于训练类别 | 支持任意自然语言描述 |
| **训练需求** | 需要针对新类别重新训练 | 无需训练即可检测新类别 |
| **内存使用** | 较低 | 较高 |
| **追踪支持** | 支持所有追踪方法 | 仅支持 SAM2 追踪 |

### 使用建议

#### 选择 YOLO 的场景：
- 已知固定的检测类别
- 对检测速度要求较高
- 资源受限的环境

#### 选择 GroundingDINO/Florence2 的场景：
- 需要检测新的、未预定义的物体
- 实验性或研究性应用
- 需要灵活的自然语言描述
- 对检测准确性要求高于速度

### 性能优化建议

#### YOLO 优化：
```yaml
# 启用半精度推理加速
yolo:
  half: true
  
# 调整输入尺寸平衡速度和精度
yolo:
  imgsz: 416  # 更快但精度稍低
  # imgsz: 640  # 默认，平衡速度和精度
  # imgsz: 832  # 更慢但精度更高
```

#### GroundingDINO 优化：
```yaml
# 调整阈值平衡检测数量和准确性
groundingdino:
  box_threshold: 0.25   # 降低以检测更多物体
  text_threshold: 0.20  # 降低以提高召回率
```

#### Florence2 优化:
```yaml
# 调整 num_beams
florence2:
  num_beams: 4 #提高召回率

```


## Visualization
```python
vis = detector.vis_res(results, img)
```
其中：
- results 为 List[Dict] 结构，与上述定义相同
- img 为 np.array

## 常见问题 (FAQ)

### Q1: 如何选择检测方法？
- **已知物体类别** → 选择 YOLO + botsort/bytetrack/SAM2（速度快，精度高）
- **未知或新物体** → 选择 GroundingDINO/Florence2 + SAM2（灵活性强）


### Q2: GroundingDINO/Florence2 检测速度慢怎么办？
尝试以下优化方法：
```python
# 提高阈值以减少计算量
groundingdino:
  box_threshold: 0.4   # 提高阈值
  text_threshold: 0.3  # 提高阈值

florence2:
  num_beams: 1 #较少 beam searching 耗时
  
# 使用更小的模型
groundingdino:
  model_type: "swint"  # 而不是 "swinb"

florence2:
  model_type: "microsoft/Florence-2-base" 
```

### Q4: 模型文件下载失败怎么办？
1. 检查网络连接是否稳定
2. 手动下载模型文件到 `models/` 目录
3. 检查模型文件路径配置是否正确

### Q5: 检测不到物体怎么办？
```python
# 1. 调整检测阈值
groundingdino:
  box_threshold: 0.25   # 默认 0.35
  text_threshold: 0.20  # 默认 0.25
florence2：
 num_beams: 4 #提高召回率

# 2. 优化类别描述
classes = ["red pipette"]  # 更具体的描述
classes = ["laboratory pipette"]  # 添加上下文信息
classes = ["pipette on table"]  # 尝试不同描述
```

更多技术细节请咨询 lintao.guo@corenetic.ai 