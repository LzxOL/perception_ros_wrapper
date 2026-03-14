import numpy as np
BAD_DEPTH = 99
BAD_COLOR = 0

MIN_VALID_DEPTH = 0.1
MAX_VALID_DEPTH = 1.2

CAM_VALID_DEPTH_RANGE = {
    "hand_eye": {"min": 0.1, "max": 0.75},
    "head_eye": {"min": 0.1, "max": 1.2}
}


MAX_TRACKING_ROTATION_DEGREE_DELTA = 20
MAX_TRACKING_TRANSLATION_DELTA = 0.05

glcam_in_cvcam = np.array([[1, 0, 0, 0],
                          [0, -1, 0, 0],
                          [0, 0, -1, 0],
                          [0, 0, 0, 1]]).astype(float)

COLOR_MAP = np.array([[0, 0, 0],  # Ignore
                      [128, 0, 0],  # Background
                      [0, 128, 0],  # Wall
                      [128, 128, 0],  # Floor
                      [0, 0, 128],  # Ceiling
                      [128, 0, 128],  # Table
                      [0, 128, 128],  # Chair
                      [128, 128, 128],  # Window
                      [64, 0, 0],  # Door
                      [192, 0, 0],  # Monitor
                      [64, 128, 0],     # 11th
                      [192, 0, 128],
                      [64, 128, 128],
                      [192, 128, 128],
                      [0, 64, 0],
                      [128, 64, 0],
                      [0, 192, 0],
                      [128, 192, 0],
                      ])
