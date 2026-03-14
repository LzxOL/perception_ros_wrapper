# AprilTag 校准系统使用说明

## 概述

这是一个基于 AprilTag 的设备-板子变换矩阵校准系统，用于机器人操作中的精准定位。该系统能够从相机图像中检测 AprilTag 标记，并计算设备相对于参考板子的变换矩阵。

## 依赖项

### 核心依赖
- OpenCV (cv2)
- NumPy
- PyYAML
- loguru (日志)
- tqdm (进度条)

### 本地依赖
- ApriltagDetector (本地模块)
- 工具模块 (utils.py, metrics.py)

## 安装和配置

### 1. 相机配置
编辑 `apriltag/config/camera_K.yaml` 文件：

```yaml
head:
  K: [fx, 0, cx, 0, fy, cy, 0, 0, 1]
  distortion: [k1, k2, p1, p2, k3]

left_hand:
  K: [fx, 0, cx, 0, fy, cy, 0, 0, 1]
  distortion: [k1, k2, p1, p2, k3]

right_hand:
  K: [fx, 0, cx, 0, fy, cy, 0, 0, 1]
  distortion: [k1, k2, p1, p2, k3]
```

### 2. 检测器配置
编辑 `apriltag/config/detector_config.yaml`：

```yaml
tag_families: "tag25h9 tag36h11"
default_tag_size: 0.03
nthreads: 4
quad_decimate: 1.5
quad_sigma: 0.1
refine_edges: true
refine_decode: true
refine_pose: true
quad_contours: true
```

## 使用方法

### 基本语法

```bash
cd apriltag/
python calibration.py [参数]
```

### 主要参数

| 参数 | 缩写 | 默认值 | 说明 |
|------|------|--------|------|
| `--input_path` | `-i` | `./assets` | 输入数据路径 |
| `--extension` | `-ext` | `.png` | 图片文件扩展名 |
| `--camera` | `-cam` | `left_hand` | 相机选择 (head/left_hand/right_hand) |
| `--pipeline` | `-p` | `calibrate` | 流程 (0=校准, 1=验证) |
| `--tag_size` | | `0.03` | AprilTag 物理尺寸 (米) |
| `--output_path` | `-o` | `./outputs` | 输出路径 |

### 工作流程

#### 1. 数据准备

准备包含 AprilTag 的图像数据：

- **板子标记**: ID 为 `tag25h9_0`
- **设备标记**: 系列为 `tag36h11` (如 `tag36h11_0`, `tag36h11_1` 等)

图像应同时包含板子和设备标记，以便计算相对变换。

#### 2. 校准阶段 (Calibration)

```bash
# 基本校准
python calibration.py -i ./data/calibration_images -cam left_hand -p 0

# 完整参数示例
python calibration.py \
  --input_path ./data/calibration_images \
  --extension .jpg \
  --camera right_hand \
  --pipeline 0 \
  --tag_size 0.025 \
  --output_path ./outputs/calibration
```

**校准输出:**
- `results/tf_raw.json`: 所有原始变换测量值
- `results/tf.json`: 平均变换矩阵 (4x4)
- 可视化图像保存在输出目录

#### 3. 验证阶段 (Validation)

```bash
# 使用校准后的变换进行验证
python calibration.py -i ./data/validation_images -cam left_hand -p 1

# 完整参数示例
python calibration.py \
  --input_path ./data/validation_images \
  --camera left_hand \
  --pipeline 1 \
  --tag_size 0.03 \
  --output_path ./outputs/validation
```

**验证输出:**
- 位置误差统计 (毫米)
- 旋转误差统计 (度)
- 可视化图像 (包含预测位置)

## API 使用

### 函数接口

#### `calibrate(detector, img, K, tag_size, tf, save_path=None)`

**参数:**
- `detector`: AprilTag检测器实例
- `img`: 输入图像 (numpy array)
- `K`: 相机内参矩阵 (3x3)
- `tag_size`: AprilTag 物理尺寸 (米)
- `tf`: 变换字典 (用于存储结果)
- `save_path`: 可视化保存路径 (可选)

**返回值:**
- 更新后的变换字典

**异常:**
- `AssertionError`: 检测不足或未找到必要标记
- `ValueError`: 检测到多个相同类型的标记

#### `validate(detector, img, K, tag_size, tf, save_path=None)`

**参数:**
- `detector`: AprilTag检测器实例
- `img`: 输入图像
- `K`: 相机内参矩阵
- `tag_size`: AprilTag 物理尺寸
- `tf`: 平均变换字典 (平坦格式)
- `save_path`: 可视化保存路径 (可选)

**返回值:**
- `(predicted_pose, validation_result)` 元组
  - `predicted_pose`: 预测的板子姿态 (4x4矩阵)
  - `validation_result`: 包含验证指标的字典

## 输出文件格式

### tf_raw.json (原始变换数据)
```json
{
  "tag36h11_0": [
    [1.0, 0.0, 0.0, 0.1, 0.0, 1.0, 0.0, 0.2, 0.0, 0.0, 1.0, 0.3, 0.0, 0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0, 0.12, 0.0, 1.0, 0.0, 0.18, 0.0, 0.0, 1.0, 0.32, 0.0, 0.0, 0.0, 1.0]
  ]
}
```

### tf.json (平均变换矩阵)
```json
{
  "tag36h11_0": [
    [1.0, 0.0, 0.0, 0.11, 0.0, 1.0, 0.0, 0.19, 0.0, 0.0, 1.0, 0.31, 0.0, 0.0, 0.0, 1.0]
  ]
}
```

## 评估指标

### 校准指标
- **测量次数**: 每个设备的变换测量数量
- **标准差**: 变换矩阵元素的变化程度
- **成功率**: 成功处理的图像比例

### 验证指标
- **位置误差**: 预测位置与实际位置的欧几里得距离 (毫米)
- **旋转误差**: 预测姿态与实际姿态的角度差异 (度)
- **成功率**: 成功验证的图像比例

## 故障排除

### 常见问题

1. **"Not enough detections for calibration"**
   - 确保图像中至少有板子和设备标记
   - 检查标记是否清晰可见

2. **"Plate marker not found"**
   - 确认板子标记 ID 为 `tag25h9_0`
   - 检查标记是否在视野内

3. **"Device marker not found"**
   - 确认设备标记属于 `tag36h11` 系列
   - 检查标记是否清晰

4. **验证时位置误差很大**
   - 检查校准数据质量
   - 确认相机参数正确
   - 考虑环境光照和遮挡

## 最佳实践

### 数据采集
1. **多角度覆盖**: 从不同角度拍摄校准数据
2. **光照均匀**: 避免极端光照条件
3. **标记清晰**: 确保 AprilTag 清晰可见，无遮挡
4. **距离适中**: 保持合适的拍摄距离

### 参数配置
1. **相机标定**: 使用准确的相机内参
2. **标记尺寸**: 精确测量物理标记尺寸
3. **检测参数**: 根据场景调整检测器参数

### 性能优化
1. **批量处理**: 一次处理多个图像
2. **并行处理**: 利用多线程加速检测
3. **结果缓存**: 保存中间结果避免重复计算

## 示例工作流

```bash
# 1. 校准阶段
python calibration.py -i ./calib_data -cam left_hand -p 0 -o ./outputs/calib

# 2. 检查校准结果
cat results/tf.json

# 3. 验证阶段
python calibration.py -i ./val_data -cam left_hand -p 1 -o ./outputs/val

# 4. 查看验证统计
# (控制台输出会显示详细的误差统计)
```
