#!/bin/bash
# 从远程服务器导入 Docker 镜像的脚本

set -e

REMOTE_HOST="monte@192.168.23.176"
IMAGE_NAME="harbor.corenetic.ai/cv/aurora_detection_pytorch2.4.0-cuda12.1:v5.3.1"
TEMP_FILE="/tmp/aurora_detection_v5.3.1.tar"

echo "=========================================="
echo "从远程服务器导入 Docker 镜像"
echo "=========================================="
echo ""

# 检查镜像是否已存在
if docker images | grep -q "aurora_detection_pytorch2.4.0-cuda12.1.*v5.3.1"; then
    echo "✓ 镜像已存在于本地，无需导入"
    docker images | grep "aurora_detection_pytorch2.4.0-cuda12.1"
    exit 0
fi

echo "步骤 1: 在远程服务器上导出镜像..."
echo "请手动执行以下命令："
echo ""
echo "  ssh ${REMOTE_HOST}"
echo "  docker save ${IMAGE_NAME} -o ${TEMP_FILE}"
echo "  exit"
echo ""
read -p "按 Enter 继续（确保已在远程服务器上完成导出）..."

echo ""
echo "步骤 2: 从远程服务器复制镜像文件到本地..."
if [ -f "${TEMP_FILE}" ]; then
    echo "警告: ${TEMP_FILE} 已存在，将被覆盖"
    read -p "继续？(y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

scp "${REMOTE_HOST}:${TEMP_FILE}" "${TEMP_FILE}"

if [ ! -f "${TEMP_FILE}" ]; then
    echo "错误: 镜像文件复制失败"
    exit 1
fi

echo "✓ 镜像文件已复制到 ${TEMP_FILE}"
echo ""

echo "步骤 3: 加载镜像到本地 Docker..."
docker load -i "${TEMP_FILE}"

echo ""
echo "步骤 4: 验证镜像是否加载成功..."
if docker images | grep -q "aurora_detection_pytorch2.4.0-cuda12.1.*v5.3.1"; then
    echo "✓ 镜像加载成功！"
    docker images | grep "aurora_detection_pytorch2.4.0-cuda12.1"
    
    echo ""
    echo "步骤 5: 清理临时文件..."
    rm -f "${TEMP_FILE}"
    echo "✓ 临时文件已清理"
    
    echo ""
    echo "=========================================="
    echo "完成！现在可以运行 ./start_docker.sh 启动容器"
    echo "=========================================="
else
    echo "错误: 镜像加载失败"
    exit 1
fi

