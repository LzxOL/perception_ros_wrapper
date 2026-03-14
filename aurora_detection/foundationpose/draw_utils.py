import torch
import numpy as np
import cv2
from loguru import logger


def depth_to_vis(depth, zmin=None, zmax=None, mode='rgb', inverse=True):
    if isinstance(depth, torch.Tensor):
        depth = depth.cpu().numpy()

    if zmin is None:
        zmin = depth.min()
    if zmax is None:
        zmax = depth.max()

    invalid = (depth <= zmin) | (depth >= zmax)
    vis = (depth - zmin) / (zmax - zmin + 1e-8)
    vis[invalid] = 0
    if inverse:
        vis = 1 - vis

    if mode == 'gray':
        vis = (vis * 255).clip(0, 255).astype(np.uint8)
    elif mode == 'rgb':
        vis = cv2.applyColorMap(
            (vis * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    else:
        raise RuntimeError

    return vis


def masked_depth_to_vis(depth, mask, zmin=None, zmax=None, mode='rgb', inverse=True):
    if isinstance(depth, torch.Tensor):
        depth = depth.cpu().numpy()

    if zmin is None:
        zmin = depth[mask].min()
    if zmax is None:
        zmax = depth[mask].max()

    invalid = (depth <= zmin) | (depth >= zmax) | (~mask)
    vis = (depth - zmin) / (zmax - zmin + 1e-8)
    vis[invalid] = 0
    if inverse:
        vis = 1 - vis

    if mode == 'gray':
        vis = (vis * 255).clip(0, 255).astype(np.uint8)
    elif mode == 'rgb':
        vis = cv2.applyColorMap(
            (vis * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    else:
        raise RuntimeError

    return vis


def to_homo(pts):
    '''
    @pts: (N,3 or 2) will homogeneliaze the last dimension
    '''
    assert len(pts.shape) == 2, f'pts.shape: {pts.shape}'
    homo = np.concatenate((pts, np.ones((pts.shape[0], 1))), axis=-1)
    return homo


def to_homo_torch(pts):
    '''
    @pts: shape can be (...,N,3 or 2) or (N,3) will homogeneliaze the last dimension
    '''
    ones = torch.ones((*pts.shape[:-1], 1),
                      dtype=torch.float, device=pts.device)
    homo = torch.cat((pts, ones), dim=-1)
    return homo


def cv_draw_text(img, text, uv_top_left, color=(255, 255, 255), fontScale=0.5, thickness=1, fontFace=cv2.FONT_HERSHEY_SIMPLEX, outline_color=None, line_spacing=1.5):
    H, W = img.shape[:2]
    uv_top_left = np.array(uv_top_left, dtype=float)
    assert uv_top_left.shape == (2,)

    for line in text.splitlines():
        (w, h), _ = cv2.getTextSize(text=line, fontFace=fontFace,
                                    fontScale=fontScale, thickness=thickness,)
        uv_bottom_left_i = uv_top_left + [0, h]

        # Ensure inside image
        while uv_bottom_left_i[0] < 0:
            uv_bottom_left_i[0] += 1
        while uv_bottom_left_i[0] + w >= W:
            uv_bottom_left_i[0] -= 1
        while uv_bottom_left_i[1] >= H:
            uv_bottom_left_i[1] -= 1
        while uv_bottom_left_i[1] - h < 0:
            uv_bottom_left_i[1] += 1

        org = tuple(uv_bottom_left_i.astype(int))

        if outline_color is not None:
            cv2.putText(img, text=line, org=org, fontFace=fontFace, fontScale=fontScale,
                        color=outline_color, thickness=thickness, lineType=cv2.LINE_AA,)
        cv2.putText(img, text=line, org=org, fontFace=fontFace, fontScale=fontScale,
                    color=color, thickness=thickness, lineType=cv2.LINE_AA,)
        uv_top_left[1] = uv_bottom_left_i[1] - h + h * line_spacing
    return img


def draw_xyz_axis(color, ob_in_cam, scale=0.1, K=np.eye(3), thickness=3, transparency=0, is_input_rgb=False):
    '''
    @color: input/output in BGR
    '''
    if is_input_rgb:
        color = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
    xx = np.array([1, 0, 0, 1]).astype(float)
    yy = np.array([0, 1, 0, 1]).astype(float)
    zz = np.array([0, 0, 1, 1]).astype(float)
    xx[:3] = xx[:3] * scale
    yy[:3] = yy[:3] * scale
    zz[:3] = zz[:3] * scale
    origin = tuple(project_3d_to_2d(np.array([0, 0, 0, 1]), K, ob_in_cam))
    xx = tuple(project_3d_to_2d(xx, K, ob_in_cam))
    yy = tuple(project_3d_to_2d(yy, K, ob_in_cam))
    zz = tuple(project_3d_to_2d(zz, K, ob_in_cam))
    line_type = cv2.LINE_AA
    arrow_len = 0
    tmp = color.copy()
    tmp1 = tmp.copy()
    tmp1 = cv2.arrowedLine(tmp1, origin, xx, color=(
        0, 0, 255), thickness=thickness, line_type=line_type, tipLength=arrow_len)
    mask = np.linalg.norm(tmp1 - tmp, axis=-1) > 0
    tmp[mask] = tmp[mask] * transparency + tmp1[mask] * (1 - transparency)
    tmp1 = tmp.copy()
    tmp1 = cv2.arrowedLine(tmp1, origin, yy, color=(
        0, 255, 0), thickness=thickness, line_type=line_type, tipLength=arrow_len)
    mask = np.linalg.norm(tmp1 - tmp, axis=-1) > 0
    tmp[mask] = tmp[mask] * transparency + tmp1[mask] * (1 - transparency)
    tmp1 = tmp.copy()
    tmp1 = cv2.arrowedLine(tmp1, origin, zz, color=(
        255, 0, 0), thickness=thickness, line_type=line_type, tipLength=arrow_len)
    mask = np.linalg.norm(tmp1 - tmp, axis=-1) > 0
    tmp[mask] = tmp[mask] * transparency + tmp1[mask] * (1 - transparency)
    tmp = tmp.astype(np.uint8)
    if is_input_rgb:
        tmp = cv2.cvtColor(tmp, cv2.COLOR_BGR2RGB)
    return tmp


def project_3d_to_2d(pt, K, ob_in_cam):
    pt = pt.reshape(4, 1)
    projected = K @ ((ob_in_cam @ pt)[:3, :])
    projected = projected.reshape(-1)
    projected = projected / projected[2]
    return projected.reshape(-1)[:2].round().astype(int)


def get_projected_mask(vertices: np.ndarray, K: np.ndarray, ob_in_cam: np.ndarray, shape: tuple) -> np.ndarray:
    """
    Compute the  contours of projected 3D vertices.

    Args:
        vertices (np.ndarray): 3D vertices of CAD model (N,3)
        K (np.ndarray): Camera intrinsic matrix (3,3)
        ob_in_cam (np.ndarray): Object to camera transform (4,4)    
        shape (tuple): (H,W)

    Returns:
        binary mask of projected vertices (H,W)
    """
    # Convert to homogeneous coordinates
    pts_homo = to_homo(vertices)  # (N,4)
    
    # Transform to camera space
    pts_cam = (ob_in_cam @ pts_homo.T).T  # (N,4)
    pts_cam = pts_cam[:, :3]  # (N,3)
    
    # Project to 2D
    pts_2d_homo = K @ pts_cam.T  # (3,N)
    pts_2d = pts_2d_homo[:2] / pts_2d_homo[2]  # (2,N)
    pts_2d = pts_2d.T  # (N,2)
    
    # For each projected 2D point, include its 4-connected integer neighbors (up, down, left, right)
    pts_2d_int = np.floor(pts_2d).astype(int)
    neighbors = [
        np.stack([pts_2d_int[:, 0], pts_2d_int[:, 1]], axis=1),  # left_top
        np.stack([pts_2d_int[:, 0], pts_2d_int[:, 1] + 1], axis=1),  # left_bottom
        np.stack([pts_2d_int[:, 0]+1, pts_2d_int[:, 1]], axis=1),  # right_top
        np.stack([pts_2d_int[:, 0]+1, pts_2d_int[:, 1] + 1], axis=1),  # right_bottom
    ]
    pts_2d = np.vstack(neighbors)
    # Clip coordinates to image bounds
    pts_2d[:, 0] = np.clip(pts_2d[:, 0], 0, shape[1] - 1)
    pts_2d[:, 1] = np.clip(pts_2d[:, 1], 0, shape[0] - 1)

    # Get projected mask
    projected_mask = np.zeros(shape, dtype=np.uint8)
    projected_mask[pts_2d[:, 1], pts_2d[:, 0]] = 1
    
    return projected_mask.astype(bool)


def projection2d_from_3d_box(K, ob_in_cam, bbox):
    min_xyz = bbox.min(axis=0)
    xmin, ymin, zmin = min_xyz
    max_xyz = bbox.max(axis=0)
    xmax, ymax, zmax = max_xyz
    min_x_2d, min_y_2d, max_x_2d, max_y_2d = np.inf, np.inf, -np.inf, -np.inf
    for x in [xmin, xmax]:
        for y in [ymin, ymax]:
            for z in [zmin, zmax]:
                pt = np.array([x, y, z, 1], dtype=np.float32)
                x_2d, y_2d = project_3d_to_2d(pt, K, ob_in_cam)
                min_x_2d = min(min_x_2d, x_2d)
                max_x_2d = max(max_x_2d, x_2d)
                min_y_2d = min(min_y_2d, y_2d)
                max_y_2d = max(max_y_2d, y_2d)
    return [min_x_2d, min_y_2d, max_x_2d, max_y_2d]


def iou(box1, box2):
    min_x = max(box1[0], box2[0])
    min_y = max(box1[1], box2[1])
    max_x = min(box1[2], box2[2])
    max_y = min(box1[3], box2[3])
    inter = max(0, max_x - min_x) * max(0, max_y - min_y)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter / (area1 + area2 - inter)


def draw_posed_3d_box(K, img, ob_in_cam, bbox, line_color=(0, 255, 0), linewidth=2):
    '''Revised from 6pack dataset/inference_dataset_nocs.py::projection
    @bbox: (2,3) min/max
    @line_color: RGB
    '''
    img = img.copy()
    min_xyz = bbox.min(axis=0)
    xmin, ymin, zmin = min_xyz
    max_xyz = bbox.max(axis=0)
    xmax, ymax, zmax = max_xyz

    def draw_line3d(start, end, img):
        pts = np.stack((start, end), axis=0).reshape(-1, 3)
        pts = (ob_in_cam @ to_homo(pts).T).T[:, :3]  # (2,3)
        projected = (K @ pts.T).T
        uv = np.round(projected[:, :2] / projected[:,
                      2].reshape(-1, 1)).astype(int)  # (2,2)
        img = cv2.line(img, uv[0].tolist(), uv[1].tolist(
        ), color=line_color, thickness=linewidth, lineType=cv2.LINE_AA)
        return img

    for y in [ymin, ymax]:
        for z in [zmin, zmax]:
            start = np.array([xmin, y, z])
            end = start + np.array([xmax - xmin, 0, 0])
            img = draw_line3d(start, end, img)

    for x in [xmin, xmax]:
        for z in [zmin, zmax]:
            start = np.array([x, ymin, z])
            end = start + np.array([0, ymax - ymin, 0])
            img = draw_line3d(start, end, img)

    for x in [xmin, xmax]:
        for y in [ymin, ymax]:
            start = np.array([x, y, zmin])
            end = start + np.array([0, 0, zmax - zmin])
            img = draw_line3d(start, end, img)

    return img
