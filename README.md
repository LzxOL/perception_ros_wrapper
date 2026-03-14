# Perception ROS Wrapper

## 项目依赖关系

### aurora_detection

- 该模块用于实现2D检测/分割/6D位姿估计功能。

详情功能介绍参考 [aurora_detection README.md](https://gitlab.corenetic.ai/learning/aurora/aurora_detection/-/blob/dev/README.md?ref_type=heads)
该Repo将其作为git submodule引入，进而封装成ROS2 Service方便其他模块调用。

#### 注意（必须去做）

1. 初始化git submodule：

    ```bash
    git submodule update --init --recursive
    ```

2. 参考 [Aurora Detection Getting Started](https://gitlab.corenetic.ai/learning/aurora/aurora_detection#getting-started) 和 配置镜像、模型和其他依赖

3. Docker 启动命令不要用 zsh，而是参考本项目中 `start_docker.sh` 中的命令。
4. 在Docker内配置CycloneDDS文件（重要）
    - 在Docker内运行以下命令，创建CycloneDDS配置文件：

    ```bash
    touch /root/cyclonedds.xml
    ```

5. 修改配置文件中内容如下：(192.168.11.2 替换为你自己本机的IP地址)

    ```xml
        <?xml version="1.0" encoding="UTF-8" ?>
        <CycloneDDS xmlns="https://cdds.io/config" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="https://cdds.io/config https://raw.githubusercontent.com/eclipse-cyclonedds/cyclonedds/master/etc/cyclonedds.xsd">
            <Domain Id="any">
                <General>
                    <Interfaces>
                        <NetworkInterface address="192.168.11.2" autodetermine="false" priority="default" multicast="default" />
                    </Interfaces>
                    <AllowMulticast>spdp</AllowMulticast>
                    <MaxMessageSize>65500B</MaxMessageSize>
                </General>
                <Discovery>
                    <EnableTopicDiscoveryEndpoints>true</EnableTopicDiscoveryEndpoints>
                </Discovery>
                <Internal>
                    <Watermarks>
                        <WhcHigh>500kB</WhcHigh>
                    </Watermarks>
                    <SocketReceiveBufferSize min="16MB"/>
                </Internal>
            </Domain>
        </CycloneDDS>
    ```

6. 在Docker内查看~/.bashrc文件，确保有以下内容：

    ```bash
    source /opt/ros/humble/setup.bash
    source /home/sillyman/Project/xarm_ws/install/setup.bash
    export ROS_DOMAIN_ID=12
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    export CYCLONEDDS_URI=/root/cyclonedds.xml
    ```

   注意：
    - `source /home/sillyman/Project/xarm_ws/install/setup.bash` 是你自己的ROS2工作空间路径，确保路径正确。
    - ROS_DOMAIN_ID 是你自己的 ROS2 域 ID，确保与其他 ROS2 节点一致。

### FoundationStereo

该模块提供基于双目的深度预估功能.

```bash
#下载模型
scp -r <your_username>@10.3.0.34:/shared/user/lintao.guo/models/foundationstereo/weights FoundationStereo/
```

### robot_interface

- 该模块用ROS2 自定义接口实现服务端与客户端的通信。
- 需放到你自己的ROS2工作空间中，编译后才能使用。

## 使用

**注意：首先按照aurora_detection中所述，配置好docker环境，下面的命令需在docker内运行。**

1. 安装依赖

    ```bash
    pip install -r requirements.txt
    ```

2. 安装ROS2(docker 内已安装)
    - 如果你还没有安装ROS2，请参考 [ROS2 安装指南](https://docs.ros.org/en/foxy/Installation.html)。
    - docker 内运行ros2 的bug，在持续收集测试，一些解决方法会在后面Troubleshooting中说明。
3. 在ROS2的工作空间编译ROS2包：robot_interface；  
   下面路径仅供参考。

    ```bash
    mkdir -p /home/sillyman/Project/xarm_ws/src
    cd /home/sillyman/Project/xarm_ws/src
    git clone https://gitlab.corenetic.ai/robot/robot_common/robot_interface.git
    cd /home/sillyman/Project/xarm_ws
    colcon build --packages-select robot_interface
    source install/setup.bash
    ```

   或者将下面的命令永久添加到你的.bashrc中  
   `source /home/sillyman/Project/xarm_ws/install/setup.bash`
4. 检查 ROS2 消息包是否安装成功

   ```bash
    ros2 interface show robot_interface/srv/SegObject
   ```

   如果显示了消息包的内容，说明安装成功。
5. 配置（**一定要根据自己使用情况修改相机配置文件**）
    - **方式 A（手动）**：修改 `configs/camera.yaml` 中各相机的 `*_file` 与话题；并确保 `camera_intrinsic_files/` 下存在同名 JSON。也可继续用原脚本生成 JSON：

      ```bash
      # 内参
      python wrapper_utils/get_intrinsic_params.py --topic-name <camera_info_topic> --camera-name <name>
      # D2C（ir_to_rgb_file）
      python wrapper_utils/get_d2c_params.py --source-frame <depth_frame> --target-frame <color_frame> --camera-name <name>
      ```
    - **方式 B（脚本自动生成+回填）**：运行脚本生成 JSON 并自动更新 `configs/camera.yaml`：

      ```bash
      bash wrapper_utils/generate_camera_jsons.sh -r <robot_name>
      # 例：bash wrapper_utils/generate_camera_jsons.sh -r mt024
      ```

    - 注意：运行前请确认 `ROS_DOMAIN_ID` 与相机/TF 发布端一致。
    - 注意：如需 `pose_estimation_tracking_fs` / `get_depth_fs`，需在 `configs/camera.yaml` 配置左右 IR 的内参与话题。
6. 话题校验（可选）

   按 `configs/camera.yaml` 校验（仅检查 `enabled: true` 的相机）相关 ROS 话题是否存在：

   ```bash
   python wrapper_utils/validate_camera_topics.py
   ```

7. 运行感知节点的服务

   ```bash
   python run_node.py
   ```

8. 使用示例请参考 `test_tracking.py`

## 相机参数获取

### 内参获取

注意，在使用下面文件时候，请确保对应相机ROS2节点已正确启动。
在wrapper_utils/get_intrinsic_params.py，可以通过该函数获取相机内参。使用前请修改 `topic_name` 参数为你需要获取内存相机的话题，修改
`camera_name` 参数为你需要保存相机传感器的名称。

```bash
python wrapper_utils/get_intrinsic_params.py
```

### ir_to_rgb_file 获取（FS中D2C参数）

在wrapper_utils/get_d2c_params.py，可以通过该函数获取深度中心到RGB中心的D2C参数。使用前请修改 `source_frame`
为深度的光学中心TF名称，`target_frame`为RGB的光学中心TF名称，`camera_name`为你需要保存相机传感器的名称。

```bash
python wrapper_utils/get_d2c_params.py
```

## 服务说明

注意，在使用下面服务一定要确认相机使用正确配置的启动脚本启动，camera.yaml中的topic名称与实际相机话题一致。

### pose_estimation_tracking

- **服务说明**: 获取物体的6D位姿估计结果。
- **服务名称**: `pose_estimation_tracking`
- **服务类型**: `robot_interface/srv/TrackObject`
- **请求参数**:
  - `camera`: 相机名称，类型为字符串。head_eye/left_hand_eye/right_hand_eye
  - `object_name`: 物体名称，类型为字符串。是aurora_detection中约定的物体类别名。
  - `init_tracking`:
      是否初始化跟踪，类型为布尔值。若为True，则会使用aurora_detection中detect模式，否则使用track模式。详情参考 [aurora_detection README.md](https://gitlab.corenetic.ai/learning/aurora/aurora_detection/-/blob/dev/README.md?ref_type=heads#run-prediction)
  - `sort_method`: 排序方法，类型为字符串。可选值为 "score", "center", "tracking_id"。参考如上。
    - 当 sort_method=“score”, 按置信分数从高到低排序
    - 当 sort_method="center", 按 bbox 中心点到图片中心距离由近到远排序
- **响应参数**:
  - success: 布尔值，表示服务回复的检测结果是否成功。
  - pose： `geometry_msgs/Pose`, ros2 消息类型，表示物体的6D位姿估计结果。
  - message: 字符串，表示服务回复的额外信息。

### pose_estimation_tracking_3d

所有都同上，除了返回值只是6d的translation结果。

### pose_estimation_tracking_fs

- **服务说明**: 获取物体的6D位姿估计结果，其实深度不使用相机深度，而是使用左右IR相机的深度图进行计算。
- **服务名称**: `pose_estimation_tracking_fs`
- **服务类型**: `robot_interface/srv/TrackObject`
- **请求参数**:
  - `camera`: 相机名称，类型为字符串。head_eye/left_hand_eye/right_hand_eye
  - `object_name`: 物体名称，类型为字符串。是aurora_detection中约定的物体类别名。
  - `init_tracking`:
      是否初始化跟踪，类型为布尔值。若为True，则会使用aurora_detection中detect模式，否则使用track模式。详情参考 [aurora_detection README.md](https://gitlab.corenetic.ai/learning/aurora/aurora_detection/-/blob/dev/README.md?ref_type=heads#run-prediction)
  - `sort_method`: 排序方法，类型为字符串。可选值为 "score", "center", "tracking_id"。参考如上。
    - 当 sort_method=“score”, 按置信分数从高到低排序
    - 当 sort_method="center", 按 bbox 中心点到图片中心距离由近到远排序
- **响应参数**:
  - success: 布尔值，表示服务回复的检测结果是否成功。
  - pose： `geometry_msgs/Pose`, ros2 消息类型，表示物体的6D位姿估计结果。
  - message: 字符串，表示服务回复的额外信息。

### seg_tracking

- **服务说明**: 获取物体的2D分割结果。
- **服务名称**: `seg_tracking`
- **服务类型**: `robot_interface/srv/SegObject`
- **请求参数**:
  - `camera`: 相机名称，类型为字符串。head_eye/left_hand_eye/right_hand_eye
  - `object_name`: 物体名称，类型为字符串。是aurora_detection中约定的物体类别名。
  - `init_tracking`:
      是否初始化跟踪，类型为布尔值。若为True，则会使用aurora_detection中detect模式，否则使用track模式。详情参考 [aurora_detection README.md](https://gitlab.corenetic.ai/learning/aurora/aurora_detection/-/blob/dev/README.md?ref_type=heads#run-prediction)
  - `sort_method`: 排序方法，类型为字符串。可选值为 "score", "center", "tracking_id"。参考如上。
    - 当 sort_method=“score”, 按置信分数从高到低排序
    - 当 sort_method="center", 按 bbox 中心点到图片中心距离由近到远排序
- **响应参数**:
  - success: 布尔值，表示服务回复的检测结果是否成功。
  - objects: list[robot_interface/msg/DetectedObject], ros2
      消息类型，表示物体的2D分割结果。DetectedObject消息类型见robot_interface/msg/DetectedObject.msg。
  - message: 字符串，表示服务回复的额外信息。
- **可以通过 wrapper_utils.py 中的 `segmentation_to_mask` 函数还原分割结果，可以参考test_tracking中 SegDemo**。

### bbox_seg_tracking

- **服务说明**: 获取物体自定义边界框内的分割结果。
- **服务名称**: `bbox_seg_tracking`
- **服务类型**: `robot_interface/srv/BBoxSegObject`
- **请求参数**:
  - `camera`: 相机名称，类型为字符串。head_eye/left_hand_eye/right_hand_eye
  - `bbox`: float64[4]，表示自定义边界框的左上角和右下角坐标，格式为 [x1, y1, x2, y2]。如果为空列表，则跟踪之前的边界框中分割的特征。
  - `init_tracking`:bool， 暂时未使用。
- **响应参数**:
  - success: 布尔值，表示服务回复的检测结果是否成功。
  - mask_image： `sensor_msgs/Image`, ros2 消息类型，表示物体的2D分割结果。
  - message: 字符串，表示服务回复的额外信息。

### get_depth_fs

- **服务说明**: 根据相机左右IR图像，使用FoundationStereos算法获取深度图。
- **服务名称**: `get_depth_fs`
- **服务类型**: `robot_interface/srv/GetDepth`
- **请求参数**:
  - `camera`: 相机名称，类型为字符串。head_eye/left_hand_eye/right_hand_eye
- **响应参数**:
  - success: 布尔值，表示服务回复的检测结果是否成功。
  - depth_image： `sensor_msgs/Image`, ros2 消息类型，表示深度图。
  - message: 字符串，表示服务回复的额外信息。

### get_apriltag_pose

- **服务说明**: 获取apriltag 检测结果。
- **服务名称**: `get_apriltag_pose`
- **服务类型**: `robot_interface/srv/GetApriltagPose`
- **请求参数**:
  - `camera`: 相机名称，类型为字符串。head_eye/left_hand_eye/right_hand_eye
- **响应参数**:
  - success: 布尔值，表示服务回复的检测结果是否成功。
  - objects: list[robot_interface/msg/ApriltagObject], ros2
      消息类型，表示 apriltag 检测结果。 ApriltagObject消息类型见robot_interface/msg/ApriltagObject.msg。
  - message: 字符串，表示服务回复的额外信息。

## Troubleshooting

1. 如果遇到下面错误：

    ```
    ImportError: /opt/conda/bin/../lib/libstdc++.so.6: version `GLIBCXX_3.4.30' not found (required by /opt/ros/humble/local/lib/python3.10/dist-packages/rclpy/_rclpy_pybind11.cpython-310-x86_64-linux-gnu.so) The C extension '/opt/ros/humble/local/lib/python3.10/dist-packages/rclpy/_rclpy_pybind11.cpython-310-x86_64-linux-gnu.so' failed to be imported while being present on the system. Please refer to 'https://docs.ros.org/en/{distro}/Guides/Installation-Troubleshooting.html#import-failing-even-with-library-present-on-the-system' for possible solutions
    ```

- 解决方法：在Docker内运行以下命令：

  ```bash
  cp /usr/lib/x86_64-linux-gnu/libtiff.so.5 /opt/conda/lib/ 
  cp /usr/lib/x86_64-linux-gnu/libstdc++.so.6 /opt/conda/lib/
  ```
