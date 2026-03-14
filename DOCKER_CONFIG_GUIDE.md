# Docker 环境配置完整指南

## 前置准备

### 1. 初始化 Git Submodule

```bash
cd /media/tatum/462F64608572D8E2/projects/coral_toolbopox/perception_ros_wrapper
git submodule update --init --recursive
```

### 2. 获取 Docker 镜像

**方式 A：从 Harbor 拉取（需要权限）**

```bash
# 登录 Harbor（需要有权限的账户）
docker login harbor.corenetic.ai

# 拉取镜像
docker pull harbor.corenetic.ai/cv/aurora_detection_pytorch2.4.0-cuda12.1:v5.2.2
```

**方式 B：从远程服务器导入（推荐，如果没有权限）**

```bash
# 使用自动化脚本
./import_image_from_remote.sh

# 或手动执行（见 DOCKER_SETUP.md）
```

## 步骤 1：启动 Docker 容器

```bash
# 如果容器已存在，先删除
docker rm -f perception

# 启动容器（使用 start_docker.sh 中的命令）
./start_docker.sh
```

或者直接运行：

```bash
docker run --gpus all -u root --name perception -it \
    --net host \
    --ipc host\
    -v /home/:/home/ \
    -v /media/tatum/462F64608572D8E2/projects:/media/tatum/462F64608572D8E2/projects \
    -e NVIDIA_VISIBLE_DEVICES=all \
    -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    harbor.corenetic.ai/cv/aurora_detection_pytorch2.4.0-cuda12.1:v5.2.2 \
    /bin/bash
```

## 步骤 2：在 Docker 容器内配置 CycloneDDS（重要）

进入容器后（会自动进入，如果没有进入可以使用 `docker exec -it perception /bin/bash`），执行以下命令：

### 2.1 创建 CycloneDDS 配置文件

```bash
touch /root/cyclonedds.xml
```

### 2.2 编辑配置文件

```bash
# 使用 nano 或 vim 编辑器
nano /root/cyclonedds.xml
```

**重要：将 `192.168.11.2` 替换为你本机的实际 IP 地址！**

将以下内容写入文件：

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

**查找本机 IP 地址的方法：**

```bash
# 在 Docker 容器外（主机上）运行
ip addr show | grep "inet " | grep -v 127.0.0.1
# 或者
hostname -I
```

## 步骤 3：配置 ~/.bashrc 环境变量

在 Docker 容器内编辑 `~/.bashrc`：

```bash
nano ~/.bashrc
```

**在文件末尾添加以下内容（需要根据实际情况修改）：**

```bash
source /opt/ros/humble/setup.bash
source /home/tatum/workspace/install/setup.bash  # 修改为你的 ROS2 工作空间路径
export ROS_DOMAIN_ID=12  # 修改为你的 ROS2 域 ID
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=/root/cyclonedds.xml
```

**重要说明：**

1. **ROS2 工作空间路径**：
   - 示例中是 `/home/sillyman/Project/xarm_ws/install/setup.bash`
   - 你需要修改为**你自己的 ROS2 工作空间路径**
   - 如果还没有创建工作空间，参考步骤 4

2. **ROS_DOMAIN_ID**：
   - 示例中是 `12`
   - 需要修改为**你的 ROS2 域 ID**，确保与其他 ROS2 节点一致

3. **使配置生效**：
   ```bash
   source ~/.bashrc
   ```

## 步骤 4：构建扩展（首次运行需要）

如果是第一次启动容器，需要构建扩展：

```bash
cd /media/tatum/462F64608572D8E2/projects/coral_toolbopox/perception_ros_wrapper/aurora_detection
sh build_all.sh
```

这个过程可能需要一些时间。

## 步骤 5：安装依赖和配置 ROS2 工作空间

### 5.1 安装 Python 依赖

```bash
cd /media/tatum/462F64608572D8E2/projects/coral_toolbopox/perception_ros_wrapper
pip install -r requirements.txt
```

### 5.2 创建 ROS2 工作空间并编译 robot_interface

```bash
# 创建工作空间（根据你的实际情况修改路径）
mkdir -p /home/tatum/workspace/src
cd /home/tatum/workspace/src

# 克隆 robot_interface 包
git clone https://gitlab.corenetic.ai/robot/robot_common/robot_interface.git

# 编译
cd /home/tatum/workspace
colcon build --packages-select robot_interface

# source 工作空间
source install/setup.bash
```

**注意：** 编译完成后，记得将 `source` 命令添加到 `~/.bashrc`（步骤 3）。

### 5.3 验证 ROS2 消息包安装成功

```bash
ros2 interface show robot_interface/srv/SegObject
```

如果显示了消息包的内容，说明安装成功。

## 步骤 6：配置相机参数

### 方式 A：手动配置

修改 `configs/camera.yaml` 文件，确保：
- 各相机的 `*_file` 路径正确
- 话题名称与实际 ROS2 topics 一致
- `camera_intrinsic_files/` 目录下存在对应的 JSON 文件

### 方式 B：使用脚本自动生成（推荐）

```bash
# 确保 ROS_DOMAIN_ID 与相机/TF 发布端一致
bash wrapper_utils/generate_camera_jsons.sh -r mt024
```

**注意：** 运行前请确认 `ROS_DOMAIN_ID` 与相机/TF 发布端一致。

### 验证相机话题（可选）

```bash
python wrapper_utils/validate_camera_topics.py
```

## 步骤 7：下载模型文件（如果需要）

```bash
# FoundationStereo 模型
scp -r <your_username>@10.3.0.34:/shared/user/lintao.guo/models/foundationstereo/weights FoundationStereo/

# aurora_detection 模型
scp -r <your_username>@10.3.0.34:/shared/user/lintao.guo/models/bioexp_detection/models aurora_detection/bioexp_detection/
scp -r <your_username>@10.3.0.34:/shared/user/lintao.guo/models/foundationpose/weights aurora_detection/foundationpose/
```

## 步骤 8：解决可能的错误

如果遇到 GLIBCXX 错误，在 Docker 容器内运行：

```bash
cp /usr/lib/x86_64-linux-gnu/libtiff.so.5 /opt/conda/lib/ 
cp /usr/lib/x86_64-linux-gnu/libstdc++.so.6 /opt/conda/lib/
```

## 步骤 9：运行感知服务

完成以上配置后，就可以运行感知服务了：

```bash
cd /media/tatum/462F64608572D8E2/projects/coral_toolbopox/perception_ros_wrapper
python run_node.py
```

## 快速检查清单

- [ ] Git submodule 已初始化
- [ ] Docker 镜像已获取（本地存在或已导入）
- [ ] Docker 容器已启动
- [ ] CycloneDDS 配置文件已创建并配置（IP 地址已修改）
- [ ] ~/.bashrc 已配置（ROS2 路径、DOMAIN_ID 已修改）
- [ ] 扩展已构建（首次运行）
- [ ] Python 依赖已安装
- [ ] ROS2 工作空间已创建并编译
- [ ] robot_interface 包已编译
- [ ] 相机参数已配置
- [ ] 模型文件已下载（如果需要）

## 常用命令

```bash
# 进入已运行的容器
docker exec -it perception /bin/bash

# 停止容器
docker stop perception

# 删除容器
docker rm -f perception

# 查看容器状态
docker ps -a | grep perception

# 查看容器日志
docker logs perception
```


