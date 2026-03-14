# Docker 镜像设置说明

## 问题
如果遇到 `unauthorized` 错误，说明当前账户没有访问 Harbor 仓库的权限。

## 解决方案

### 方案 1：使用有权限的账户登录（推荐）

```bash
# 使用有权限的账户登录 Harbor
docker login harbor.corenetic.ai
# 输入用户名和密码

# 然后运行启动脚本
./start_docker.sh
```

### 方案 2：从远程服务器导入镜像（推荐，如果无法获取权限）

**方式 A：使用自动化脚本（推荐）**

```bash
# 运行导入脚本，按照提示操作
./import_image_from_remote.sh
```

脚本会引导你完成以下步骤：
1. 在远程服务器上导出镜像
2. 复制到本地
3. 加载到 Docker
4. 清理临时文件

**方式 B：手动执行**

```bash
# 1. 在远程服务器上导出镜像（需要手动执行）
ssh monte@192.168.23.176
docker save harbor.corenetic.ai/cv/aurora_detection_pytorch2.4.0-cuda12.1:v5.2.2 -o /tmp/aurora_detection_v5.2.2.tar
exit

# 2. 复制到本地
scp monte@192.168.23.176:/tmp/aurora_detection_v5.2.2.tar /tmp/

# 3. 在本地加载镜像
docker load -i /tmp/aurora_detection_v5.2.2.tar

# 4. 验证镜像是否加载成功
docker images | grep aurora_detection

# 5. 运行启动脚本
./start_docker.sh
```

### 方案 3：使用辅助脚本

运行辅助脚本尝试自动拉取镜像：

```bash
./setup_docker.sh
```

这个脚本会：
- 提示登录 Harbor（如果需要）
- 尝试拉取 v5.3.1 和 v5.2.2 两个版本
- 自动更新 start_docker.sh 中的镜像版本

## 镜像版本说明

- **v5.2.2**: 原始版本（start_docker.sh 默认使用）
- **v5.3.1**: 推荐版本（aurora_detection README 中推荐）

如果 v5.3.1 无法拉取，可以继续使用 v5.2.2。

