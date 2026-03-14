#!/bin/bash

# Setup script for BioExp Detection: SAM2 + GroundingDINO

set -e  # Exit on any error

echo "🚀 Setting up BioExp Detection (SAM2 + GroundingDINO)..."
echo "=================================================="

# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Setup SAM2
echo ""
echo "📦 Installing SAM2..."
echo "--------------------"
cd "${SCRIPT_DIR}"
echo "Current directory: $(pwd)"
python -m pip install -e .
if [ $? -eq 0 ]; then
    echo "✅ SAM2 installation completed successfully"
else
    echo "❌ SAM2 installation failed"
    exit 1
fi

# Setup GroundingDINO
echo ""
echo "📦 Installing GroundingDINO..."
echo "------------------------------"
cd "${SCRIPT_DIR}/grounding_dino"
echo "Current directory: $(pwd)"
python -m pip install -e .
if [ $? -eq 0 ]; then
    echo "✅ GroundingDINO installation completed successfully"
else
    echo "❌ GroundingDINO installation failed"
    exit 1
fi

echo ""
echo "🎉 All installations completed successfully!"
echo "============================================="
echo "✅ SAM2 installed from: ${SCRIPT_DIR}"
echo "✅ GroundingDINO installed from: ${SCRIPT_DIR}/grounding_dino"
echo ""
echo "You can now use both SAM2 and GroundingDINO in your bioexp_detection package."
