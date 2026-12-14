import numpy as np


def voxel_downsample(points, voxel_size, origin=None, features=None):
    """体素降采样：每个非空体素输出其中点（和特征）的均值，按体素索引字典序排列。"""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    size = np.broadcast_to(np.asarray(voxel_size, dtype=float), (3,))
    o = np.zeros(3) if origin is None else np.asarray(origin, dtype=float)
    feats = None if features is None else np.asarray(features, dtype=float)

    keys = np.floor((points - o) / size).astype(np.int64)                 # (N, 3)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1).astype(np.intp)                                   # 体素编号已按字典序排好
    K = len(counts)

    def group_mean(x):
        sums = np.zeros((K, x.shape[1]))
        np.add.at(sums, inv, x)
        return sums / counts[:, None]

    out = group_mean(points)
    return out if feats is None else (out, group_mean(feats))


if __name__ == "__main__":
    pts = np.array([[0.1, 0.1, 0.1], [0.4, 0.2, 0.0], [-0.1, 0.0, 0.0], [1.2, 0.0, 0.0]])
    print(voxel_downsample(pts, 0.5))
