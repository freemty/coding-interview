import numpy as np


def pca(X, n_components):
    """主成分分析。

    X: (N, D)，N >= 2；1 <= n_components <= min(N, D)。
    返回 (components, explained_variance, X_proj)：
      components (n_components, D)，每行是单位长度的主成分方向，绝对值最大的分量为正；
      explained_variance (n_components,)，样本协方差（分母 N-1）的特征值，降序；
      X_proj (N, n_components)，中心化后的 X 在主成分上的投影。
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError(f"X 的形状应为 (N, D) 且 N >= 2，实际为 {X.shape}")
    n, d = X.shape
    if not 1 <= n_components <= min(n, d):
        raise ValueError(f"n_components 应在 [1, {min(n, d)}] 内，实际为 {n_components}")
    Xc = X - X.mean(axis=0)
    # Xc = U S Vt，Vt 的行是协方差矩阵的特征向量，特征值为 S^2 / (N-1)，S 已降序
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    comps = vt[:n_components]
    pivot = np.argmax(np.abs(comps), axis=1)   # 并列时取下标最小的分量
    signs = np.where(comps[np.arange(n_components), pivot] < 0, -1.0, 1.0)
    comps = comps * signs[:, None]
    explained = s[:n_components] ** 2 / (n - 1)
    return comps, explained, Xc @ comps.T


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3)) @ np.diag([3.0, 1.0, 0.2])
    comps, var, proj = pca(X, 2)
    print("主成分:\n", comps.round(3))
    print("方差:", var.round(3), "投影形状:", proj.shape)
