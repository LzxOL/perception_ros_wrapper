# FoundationStereo Depth Estimation - Usage Guide

FoundationStereo 立体视觉深度估计使用指南

## Getting Started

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

### Setup Code and Environment

```bash
git clone git@gitlab.corenetic.ai:learning/6dpose/FoundationStereo.git
cd FoundationStereo
git checkout dev
```

### Setup Models

拷贝模型文件:

```
scp -r <your_username>@10.3.0.34:/shared/user/lintao.guo/models/foundationstereo/weights .
```

可用模型, 在 ./config/stereo_config.yaml 中进行配置:

- `vit_l`: 基于 ViT-Large 的最佳性能模型，适用于通用场景
- `vit_s`: 基于 ViT-Small 的轻量化模型，推理速度更快

## 文件结构说明

```
FoundationStereo/
├── assets/                    # 示例图片和相机参数
├── config/                    # 配置文件
├── weights/                   # 预训练模型
├── core/                      # 核心算法实现
├── depth_estimation.py        # 深度估计主类
├── fs_utils.py               # 工具函数
├── run_demo.py               # 批量处理脚本
```

## Quick Start Demo

### Demo 1: Running with Assets Images (Python Script)

最快速的测试方式，使用项目自带的示例图像:

```bash
# 使用默认配置运行 IR 图像示例
python run_demo.py \
    --left_dir assets/left_ir \
    --right_dir assets/right_ir \
    --cam_K assets/K_ir.txt \
    --out_dir ./output \
    --debug 1

# 查看输出结果
ls output/
# 输出: left_ir_depth.png, left_ir_depth.npy, left_ir.ply (点云文件)
```

### Demo 2: 第三视角变换示例 (Python Script)

使用深度到彩色相机的变换参数:

```bash
python run_demo.py \
    --left_dir assets/left_ir \
    --right_dir assets/right_ir \
    --cam_K assets/K_ir.txt \
    --extrinsic_file assets/d2c.txt \
    --third_cam_K assets/K_rgb.txt \
    --out_dir ./output \
    --debug 1

```

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--left_dir` | 左图像目录或单个文件路径 | `../assets/left_ir` |
| `--right_dir` | 右图像目录或单个文件路径 | `../assets/right_ir` |
| `--left_pattern` | 左图像文件匹配模式 | `*.ppg` |
| `--right_pattern` | 右图像文件匹配模式 | `*.ppg` |
| `--pair_mode` | 图像配对方式: `name`/`index` | `name` |
| `--cam_K` | 相机内参文件路径 | `../assets/K.txt` |
| `--extrinsic_file` | 外参文件路径 (可选) | `../assets/extrinsic.txt` |
| `--third_cam_K` | 第三视角相机内参文件路径 (可选) | `../assets/K_third.txt` |
| `--debug` | debug 选项， 0（关闭），1（保留最终结果），2（保留全部结果）| 默认 0  |
| `--out_dir` | 输出目录 | `../output/` |

### 预期输出文件

运行 demo 后，在 `output/` 目录中会生成:

| 文件 | 说明 |
|------|------|
| `demo_ir_depth.png` | 深度图可视化 (彩色编码) |
| `demo_ir_depth.npy` | 原始深度数据 (numpy数组, 单位: 米) |
| `demo_ir.ply` | 3D点云文件 (可用 MeshLab/CloudCompare 查看) |
| `demo_ir_left.png` | 左图像预处理结果 (debug≥2) |
| `demo_ir_right.png` | 右图像预处理结果 (debug≥2) |

## 相机参数文件格式说明

### 1. 相机内参文件 (`cam_K` / `third_cam_K`)

内参矩阵文件包含相机的焦距和光心位置，格式为单行 9 个数值，表示 3x3 内参矩阵的**行优先展开**:

**文件格式:**

```
fx 0 cx 0 fy cy 0 0 1
```

**参数说明:**

- `fx`, `fy`: 焦距 (单位: 像素)
- `cx`, `cy`: 主点坐标/图像中心 (单位: 像素)
- 其余为固定值

**矩阵表示:**

```
K = | fx  0  cx |
    | 0  fy  cy |
    | 0   0   1 |
```

**示例文件 (`assets/K_ir.txt`):**

```
375.342041 0.0 316.700012 0.0 375.342041 238.500000 0.0 0.0 1.0
```

对应矩阵:

```
K = | 375.342  0.0      316.700 |
    | 0.0      375.342  238.500 |
    | 0.0      0.0      1.0     |
```

### 2. 外参文件 (`extrinsic_file`)

外参文件描述从源相机到目标相机的坐标变换，包含**旋转矩阵**和**平移向量**:

**文件格式:**

```
r11 r12 r13 r21 r22 r23 r31 r32 r33
tx ty tz
```

**参数说明:**

- **第一行**: 3x3 旋转矩阵 R 的 9 个元素 (行优先展开)
- **第二行**: 平移向量 T 的 3 个元素 [tx, ty, tz] (单位: 毫米 mm)

**矩阵表示:**

```
R = | r11  r12  r13 |
    | r21  r22  r23 |
    | r31  r32  r33 |

T = | tx |
    | ty |
    | tz |
```

**示例文件 (`assets/d2c.txt` - Depth to Color 变换):**

```
0.999924 -0.012271 -0.001382 0.012270 0.999924 -0.000724 0.001391 0.000707 0.999999
-13.616171 -0.230272 -1.507903
```

对应矩阵:

```
R = | 0.999924  -0.012271  -0.001382 |
    | 0.012270   0.999924  -0.000724 |
    | 0.001391   0.000707   0.999999 |

T = [-13.616, -0.230, -1.508]^T  (单位: mm)
```

### 3. 文件组织示例

**典型的双目立体视觉系统:**

```
assets/
├── K_ir.txt              # 左右 IR 相机的内参 (双目系统共用)
├── left_ir/              # 左相机图像
│   └── left_ir.png
└── right_ir/             # 右相机图像
    └── right_ir.png
```

**带第三视角变换的系统 (如 RealSense D435i):**

```
assets/
├── K_ir.txt              # IR 立体相机内参
├── K_rgb.txt             # RGB 相机内参
├── d2c.txt               # Depth to Color 外参 (IR → RGB)
├── left_ir/              # 左 IR 图像
├── right_ir/             # 右 IR 图像
└── rgb/                  # RGB 图像 (用于对齐)
```

## How to Run

### 初始化 StereoDepthEstimator

```python
from depth_estimation import StereoDepthEstimator

# 创建深度估计器实例
estimator = StereoDepthEstimator(device="cuda:0", debug=0, debug_dir="./output")
```

> **注意**: 确保模型文件路径正确配置在 `config/stereo_config.yaml` 中

#### 配置文件结构示例 (`config/stereo_config.yaml`)

模型配置-支持 pytorch 和 tensorRT 模型(根据模型后缀自动适配)

```yaml
# .pth 默认使用 pytorch 推理
ckpt_dir: "weights/vit_l/model.pth"
# .engine 默认使用 tensorRT 推理，此时需要保证 engine 对应的 input shape 与 inference shape 保持一致
ckpt_dir: "weights/vit_l/model.engine"
```

推理配置

```yaml
# Inference settings
height: 480                  # inference height (divisible by 32)
width: 640                   # inference width (divisible by 32)
valid_iters: 32              # Number of inference iterations
hiera: false                 # Use hierarchical inference
baseline: 0.05               # Baseline in meters
```

#### 简单调用示例

```python
import cv2
import numpy as np
from depth_estimation import StereoDepthEstimator
from fs_utils import load_camera_params_from_file, load_images_from_files

# 初始化估计器
estimator = StereoDepthEstimator(device="cuda:0")

# 加载图像
left_img, right_img = load_images_from_files("left.png", "right.png")

# 加载相机参数
camera_matrix = load_camera_params_from_file("assets/K.txt")

# 生成深度图
depth_vis, depth = estimator.generate_depth(
    left_img, right_img, camera_matrix,
    id_str="sample"
)

print("Depth estimation completed!")
```

#### 返回结果结构

depth_vis: 归一化后的深度可视化  
depth: 深度估计值，单位 m

### 高级功能

#### 1. 第三视角变换

如需将深度转换到第三个相机视角:

```python
from fs_utils import load_extrinsic_params_from_file

# 加载外参， online mode 由下游传入
rotation_matrix, translation_vector = load_extrinsic_params_from_file("extrinsic.txt")
third_camera_matrix = load_camera_params_from_file("third_cam_K.txt")

# 生成深度并变换到第三视角
depth_vis, depth = estimator.generate_depth(
    left_img, right_img, 
    camera_matrix,
    rotation_matrix=rotation_matrix,
    translation_vector=translation_vector,
    third_camera_matrix=third_camera_matrix,
    id_str="transformed"
)
```

#### 2. 性能优化

对于高分辨率图像或实时应用:

```python
# 创建配置针对性能优化的估计器
estimator = StereoDepthEstimator(device="cuda:0")

# 修改配置以提升速度 - 仅适用于 pytorch 推理
estimator.config.scale = 0.5        # 缩放图像以提升速度
estimator.config.valid_iters = 16   # 减少迭代次数
estimator.config.hiera = True       # 对高分辨率图像启用分层推理

# 使用轻量化模型
# 在配置文件中设置: ckpt_dir: "weights/vit_s/model.pth"
```

### 调试和可视化

#### 启用调试模式

```python
# 启用调试，保存中间结果
estimator = StereoDepthEstimator(
    device="cuda:0", 
    debug=1,  # 调试级别: 0=关闭, 1=只保存深度结果, 2=保存左、右相机输入原图, 3=额外保存点云
    debug_dir="./debug_output"
)
```

调试模式会保存:

- 输入图像预处理结果
- 视差图
- 深度图（原始和可视化）
- 点云文件（PLY格式）

## 常见问题和注意事项

### 图像要求

- **图像校正**: 输入的左右图像必须经过**校正和去畸变**处理，确保极线水平对齐
- **左右顺序**: 不要交换左右图像，左图像应该来自左侧相机
- **图像格式**: 推荐使用无损压缩的PNG格式
- **图像类型**: 优选RGB彩色图像，但也支持单色或红外图像

更多技术细节请咨询 <lintao.guo@corenetic.ai>
