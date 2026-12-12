import numpy as np


def depth_to_pointcloud(depth, K, T_world_cam=None) -> tuple[np.ndarray, np.ndarray]:
    """深度图向量化反投影为点云，可选经外参变换到世界坐标系。"""
    depth = np.asarray(depth, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    H, W = depth.shape

    valid_mask = np.isfinite(depth) & (depth > 0.0)
    vs, us = np.nonzero(valid_mask)
    if vs.size == 0:
        return np.empty((0, 3), dtype=np.float64), valid_mask

    z = depth[vs, us]
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    x = (us.astype(np.float64) - cx) * z / fx
    y = (vs.astype(np.float64) - cy) * z / fy
    pts = np.stack([x, y, z], axis=-1)

    if T_world_cam is not None:
        T = np.asarray(T_world_cam, dtype=np.float64)
        pts = pts @ T[:3, :3].T + T[:3, 3]
    return pts, valid_mask


def project_points(points_world, K, T_cam_world, image_size) -> tuple[np.ndarray, np.ndarray]:
    """世界系 3D 点变换到相机系并按针孔模型投影到图像平面。"""
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(T_cam_world, dtype=np.float64)
    H, W = image_size

    n = pts.shape[0]
    if n == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty((0,), dtype=bool)

    pts_cam = pts @ T[:3, :3].T + T[:3, 3]
    z = pts_cam[:, 2]
    front = z > 0.0
    safe_z = np.where(front, z, 1.0)

    u = np.where(front, K[0, 0] * (pts_cam[:, 0] / safe_z) + K[0, 2], np.nan)
    v = np.where(front, K[1, 1] * (pts_cam[:, 1] / safe_z) + K[1, 2], np.nan)
    uv = np.stack([u, v], axis=-1)

    in_view = front & (u >= 0.0) & (u < W) & (v >= 0.0) & (v < H)
    return uv, in_view


if __name__ == "__main__":
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    depth = np.ones((4, 6)) * 1.5
    pts, mask = depth_to_pointcloud(depth, K)
    uv, in_view = project_points(pts, K, np.eye(4), (4, 6))
    print(pts.shape, in_view.all())
