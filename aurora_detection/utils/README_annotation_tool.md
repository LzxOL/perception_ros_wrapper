# Modified Annotation Tool for New Dataset Format

## Overview
This is a modified version of the BOP annotation tool that has been adapted to work with a simplified dataset format. The tool allows you to visualize RGB-D scenes and manually adjust 6D object poses.

## Dataset Format
The tool now supports a simplified dataset format where all files are in a single directory:

```
t6/
├── 20250724-094624-813799_rgb.png          # RGB image
├── 20250724-094624-813799_depth.png        # Depth image (16-bit PNG)
├── 20250724-094624-813799_pose.txt         # 4x4 transformation matrix (optional)
├── mt01_2_left_intrinsic_result_*.json     # Camera intrinsic parameters
├── obj.ply                                 # 3D model file
└── models_info.json                        # Model metadata
```

## Key Changes from Original Tool

1. **Simplified Data Structure**: No longer requires BOP's complex scene/split hierarchy
2. **Direct File Loading**: Automatically finds RGB, depth, intrinsic, and model files
3. **New Pose Format**: Saves/loads poses as 4x4 transformation matrices in text files
4. **Single Scene Support**: Focuses on one scene at a time (navigation buttons removed)
5. **Auto-loading**: Automatically loads existing pose annotations if available

## Usage

### Starting the Tool
```bash
conda activate bop_benchmark
python annotation_tool.py
```

### Basic Workflow

1. **Load Scene**: The tool automatically loads the RGB-D scene and creates a point cloud
2. **Add Object**: 
   - Select a model from "Available meshes" list
   - Click "Add Mesh" to place it in the scene
3. **Adjust Pose**: Use keyboard controls to move/rotate the object:
   - **Translation**: `H`/`L` (X-axis), `J`/`K` (Y-axis), `I`/`,` (Z-axis)
   - **Rotation**: Hold `Shift` + same keys for rotation
   - **Fine/Coarse Control**: Hold `Ctrl` for larger movements
4. **Refine Position**: Click "Refine position" to use ICP alignment
5. **Save**: Click "Save pose annotation" to save the current pose

### Keyboard Controls

**Translation (without Shift):**
- `H` / `L`: Move left/right (X-axis)
- `J` / `K`: Move forward/backward (Y-axis)  
- `I` / `,`: Move up/down (Z-axis)

**Rotation (with Shift held):**
- `Shift + H` / `Shift + L`: Rotate around Y-axis
- `Shift + J` / `Shift + K`: Rotate around Z-axis
- `Shift + I` / `Shift + ,`: Rotate around X-axis

**Modifiers:**
- `Ctrl`: Increase movement/rotation step size
- `R`: Quick refine position using ICP

### Output Format

The tool saves pose annotations as `{base_filename}_pose.txt` with a 4x4 transformation matrix:
```
9.358278512954711914e-01 3.275685310363769531e-01 -1.300968080759048462e-01 -6.585396826267242432e-02
-1.128187328577041626e-01 6.280908584594726562e-01 7.699180841445922852e-01 3.754091635346412659e-02
3.339135348796844482e-01 -7.058333158493041992e-01 6.247407793998718262e-01 3.643240630626678467e-01
0.000000000000000000e+00 0.000000000000000000e+00 0.000000000000000000e+00 1.000000000000000000e+00
```

This matrix represents the transformation from the object's local coordinate system to the camera coordinate system.

## Configuration

To use with a different dataset, modify the `dataset_path` in the `p` dictionary at the top of `annotation_tool.py`:

```python
p = {
    "dataset_path": "/path/to/your/dataset",
    "start_scene_num": 0,
    "start_image_num": 0,
}
```

## Notes

- The tool automatically scales models from millimeters to meters if needed
- Depth images are expected to be in millimeters (scale factor 1000.0)
- The point cloud visualization helps align the 3D model with the real scene
- ICP refinement can help with precise alignment but requires a good initial position 