
#!/bin/bash

# Aurora Detection Build Script
# Builds and installs all components: FoundationPose, SAM2, GroundingDINO, AprilTag

set -e  # Exit on any error

echo "🚀 Aurora Detection - Complete Build & Setup"
echo "=============================================="
echo "📁 Building from: $(pwd)"
echo "🕐 Started at: $(date)"
echo ""

## setup foundationpose
echo "🔧 [1/4] Setting up FoundationPose..."
echo "-----------------------------------"
DIR=$(pwd)
echo "📍 Building FoundationPose C++ components..."
cd $DIR/foundationpose/mycpp/ && mkdir -p build && cd build && cmake .. && make -j11
if [ $? -eq 0 ]; then
    echo "✅ FoundationPose C++ build completed successfully"
else
    echo "❌ FoundationPose C++ build failed"
    exit 1
fi

## setup bioexp_detection (SAM2 + GroundingDINO)
echo ""
echo "🔬 [2/4] Setting up BioExp Detection (SAM2 + GroundingDINO)..."
echo "------------------------------------------------------------"

echo "📦 Installing SAM2..."
cd ${DIR}/bioexp_detection
echo "📍 Current directory: $(pwd)"
python -m pip install -e .
if [ $? -eq 0 ]; then
    echo "✅ SAM2 installation completed successfully"
else
    echo "❌ SAM2 installation failed"
    exit 1
fi

echo ""
echo "📦 Installing GroundingDINO..."
cd ${DIR}/bioexp_detection/grounding_dino
echo "📍 Current directory: $(pwd)"
python -m pip install -e .
if [ $? -eq 0 ]; then
    echo "✅ GroundingDINO installation completed successfully"
else
    echo "❌ GroundingDINO installation failed"
    exit 1
fi

## setup apriltag
echo ""
echo "🏷️  [3/4] Setting up AprilTag..."
echo "--------------------------------"
echo "📍 Building AprilTag C++ components..."
cd ${DIR}/apriltag
mkdir -p build && cd build && cmake .. .. -DCMAKE_BUILD_TYPE=Release && make -j11
if [ $? -eq 0 ]; then
    echo "✅ AprilTag build completed successfully"
else
    echo "❌ AprilTag build failed"
    exit 1
fi

echo ""
echo "🎉 [4/4] Build Summary"
echo "====================="
echo "✅ FoundationPose C++ components built"
echo "✅ SAM2 installed from: ${DIR}/bioexp_detection"
echo "✅ GroundingDINO installed from: ${DIR}/bioexp_detection/grounding_dino"
echo "✅ AprilTag C++ components built"
echo ""
echo "🕐 Completed at: $(date)"
echo "🚀 Aurora Detection is ready to use!"
echo "=============================================="
