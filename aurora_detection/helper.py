import platform
import os
import sys
from datetime import datetime
from typing import Optional
from loguru import logger
import cv2
# Global variable to track current log file
_current_log_file = None


def setup_logging(debug_dir: str, verbose: bool = False) -> str:
    """Setup logging configuration.

    Args:
        verbose: Enable verbose logging
        debug_dir: Base debug directory
    Returns:
        Path to log file
    """
    global _current_log_file
    os.makedirs(debug_dir, exist_ok=True)
    log_file = os.path.join(debug_dir, "session.log")

    level = "DEBUG" if verbose else "INFO"
    logger.remove()  # Remove default handler

    # Console logging with colors
    logger.add(
        sys.stderr,
        level=level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        colorize=True
    )

    # File logging if specified
    if log_file and log_file != _current_log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        logger.add(
            log_file,
            level=level,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            rotation="10 MB",
            retention="30 days",
            compression="zip"
        )
        _current_log_file = log_file
        logger.info(f"Logging to file: {log_file}")
    return log_file


def get_logging_folder(base_dir: str) -> str:
    """Get current datetime folder path.

    Args:
        base_dir: Base directory for debug files

    Returns:
        Path to datetime folder (YYYYMMDD format)
    """
    date_str = datetime.now().strftime("%Y%m%d")
    folder_path = os.path.join(base_dir, date_str)
    os.makedirs(folder_path, exist_ok=True)
    return folder_path


def is_jetson_platform():
    """
    Determine if the current platform is a Jetson device (ARM architecture)
    Returns:
        bool: True if running on Jetson platform, False otherwise
    """
    # Method 1: Check CPU architecture
    machine = platform.machine()
    is_arm = machine.startswith('aarch64') or machine.startswith('arm')

    # Method 2: Check for Jetson-specific files
    tegra_release = os.path.exists('/etc/nv_tegra_release')

    # Method 3: Check for Jetson-specific hardware info
    jetson_info = False
    try:
        with open('/proc/cpuinfo', 'r') as f:
            cpuinfo = f.read()
            jetson_info = 'tegra' in cpuinfo.lower() or 'nvidia' in cpuinfo.lower()
    except:
        pass

    # Combine methods for more reliable detection
    return is_arm and (tegra_release or jetson_info)


def save_color_and_depth(rgb, det_vis, depth, id_str, save_folder):
    if rgb is not None:
        cv2.imwrite(os.path.join(save_folder,
                                 f"{id_str}_rgb.png"), rgb)
    if det_vis is not None:
        cv2.imwrite(os.path.join(save_folder,
                                 f"{id_str}_det.jpg"), det_vis)
    if depth is not None:
        cv2.imwrite(os.path.join(save_folder,
                                 f"{id_str}_depth.png"), depth)
