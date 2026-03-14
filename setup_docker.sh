#!/bin/bash
# Docker 镜像设置脚本

set -e

IMAGE_NAME="harbor.corenetic.ai/cv/aurora_detection_pytorch2.4.0-cuda12.1"
VERSIONS=("v5.3.1" "v5.2.2")

echo "=========================================="
echo "Docker 镜像设置助手"
echo "=========================================="
echo ""

# 检查是否已登录 Harbor
if ! docker info | grep -q "Username"; then
    echo "需要登录 Harbor 仓库..."
    echo "请输入 Harbor 的用户名和密码（需要有 cv/aurora_detection 仓库访问权限）"
    docker login harbor.corenetic.ai
fi

# 尝试拉取镜像
echo ""
echo "正在尝试拉取镜像..."
SUCCESS=false

for version in "${VERSIONS[@]}"; do
    echo "尝试拉取版本: ${version}..."
    if docker pull "${IMAGE_NAME}:${version}" 2>/dev/null; then
        echo "✓ 成功拉取镜像: ${IMAGE_NAME}:${version}"
        SUCCESS=true
        
        # 更新 start_docker.sh 中的版本号
        sed -i "s|${IMAGE_NAME}:v[0-9.]*|${IMAGE_NAME}:${version}|g" start_docker.sh
        echo "✓ 已更新 start_docker.sh 中的镜像版本为 ${version}"
        break
    else
        echo "✗ 无法拉取版本 ${version}，尝试下一个版本..."
    fi
done

if [ "$SUCCESS" = false ]; then
    echo ""
    echo "=========================================="
    echo "错误：无法拉取任何版本的镜像"
    echo "=========================================="
    echo ""
    echo "可能的原因："
    echo "1. 当前账户没有访问权限"
    echo "2. 网络连接问题"
    echo ""
    echo "解决方案："
    echo "1. 使用有权限的账户登录："
    echo "   docker login harbor.corenetic.ai"
    echo ""
    echo "2. 或者从远程服务器导入镜像："
    echo "   # 在远程服务器上："
    echo "   docker save ${IMAGE_NAME}:v5.2.2 -o /tmp/aurora.tar"
    echo "   # 在本地："
    echo "   scp monte@192.168.23.176:/tmp/aurora.tar /tmp/"
    echo "   docker load -i /tmp/aurora.tar"
    echo ""
    exit 1
fi

echo ""
echo "=========================================="
echo "镜像拉取成功！"
echo "现在可以运行 ./start_docker.sh 启动容器"
echo "=========================================="


