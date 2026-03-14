# Apriltag Detection

## Building

    cd /path/to/apriltag
    mkdir build
    cd build
    cmake .. -DCMAKE_BUILD_TYPE=Release
    make -j4

If you want to install the library and important binaries to your system directories, you can then type

    sudo make install


## How to run
### Detector Configurations
```yaml
# AprilTag Detector Configuration
tag_families: "tag25h9 tag36h11"
default_tag_size: 0.03 # default tag size if None is passed in detection
nthreads: 4
quad_decimate: 1.0
quad_sigma: 0.1
refine_edges: true
refine_decode: true
refine_pose: true
quad_contours: true
```

### 初始化 detector
```python
apriltag_detector = ApriltagDetector()
```
运行检测
```python
# img: np.ndarray (opencv imread BGR color)
# K: np.ndarray, 3x3 camera intrinsic params
# tag_size: physical size in meter, default 0.02
vis, tag_dets = apriltag_detector.detect(img, K=K, tag_size=tag_size)
```
- vis 为结果可视化
- tag_dtes 为 List[dict] 类型, 示例：
```python
[{
   'id': 'tag25h9_0', 
   'center': array([428.53477779, 320.8648473 ]), 
   'pose': array([[ 0.99838565,  0.04270647, -0.03744651, -0.12778982],
       [-0.01242969,  0.80758226,  0.58962394, -0.02551586],
       [ 0.0554219 , -0.58820663,  0.80680938,  0.40764001]])
}]
```
