import numpy as np
import pytest

from solution import pca


def _data(n, d, seed):
    """各方向方差差别明显的数据，保证特征值互不相同。"""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    scales = np.linspace(3.0, 0.3, d)
    return rng.normal(size=(n, d)) * scales @ q.T + rng.normal(size=d) * 5


def ref_pca(X, n_components):
    """协方差矩阵特征分解的参考实现。"""
    Xc = X - X.mean(axis=0)
    cov = Xc.T @ Xc / (len(X) - 1)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    comps = vecs[:, :n_components].T
    pivot = np.argmax(np.abs(comps), axis=1)
    comps = comps * np.sign(comps[np.arange(n_components), pivot])[:, None]
    return comps, vals[:n_components], Xc @ comps.T, vals


@pytest.mark.parametrize("n,d,k", [(60, 5, 3), (40, 8, 8), (10, 15, 5)])
def test_matches_covariance_eigh(n, d, k):
    """与协方差矩阵特征分解的参考实现一致（含 N < D 的情形）"""
    X = _data(n, d, seed=n + d)
    X_before = X.copy()
    comps, var, proj = pca(X, k)
    ref_c, ref_v, ref_p, _ = ref_pca(X, k)
    assert comps.shape == (k, d) and var.shape == (k,) and proj.shape == (n, k)
    np.testing.assert_allclose(comps, ref_c, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(var, ref_v, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(proj, ref_p, rtol=1e-7, atol=1e-7)
    np.testing.assert_array_equal(X, X_before)  # 不修改输入


def test_orthonormal_descending_uncorrelated():
    """主成分两两正交且为单位向量，方差非负降序，投影各列的样本方差等于对应方差且互不相关"""
    X = _data(80, 6, seed=1)
    comps, var, proj = pca(X, 4)
    np.testing.assert_allclose(comps @ comps.T, np.eye(4), atol=1e-10)
    assert np.all(var >= 0) and np.all(np.diff(var) <= 0)
    cov_proj = np.cov(proj, rowvar=False)
    np.testing.assert_allclose(cov_proj, np.diag(var), atol=1e-9)


def test_reconstruction_error():
    """保留全部主成分时可以无损重建；保留 k 个时重建误差等于 (N-1) 乘以舍弃的特征值之和"""
    X = _data(50, 6, seed=2)
    mean = X.mean(axis=0)
    comps, _, proj = pca(X, 6)
    np.testing.assert_allclose(proj @ comps + mean, X, atol=1e-10)
    _, _, _, all_vals = ref_pca(X, 6)
    for k in (1, 3, 5):
        comps, _, proj = pca(X, k)
        err = np.sum((X - mean - proj @ comps) ** 2)
        np.testing.assert_allclose(err, (len(X) - 1) * all_vals[k:].sum(), rtol=1e-9)


def test_sign_convention_and_centering():
    """每个主成分绝对值最大的分量为正；平移数据不改变结果；数据取反时主成分不变、投影取反"""
    X = _data(40, 5, seed=3)
    comps, var, proj = pca(X, 3)
    pivot = np.argmax(np.abs(comps), axis=1)
    assert np.all(comps[np.arange(3), pivot] > 0)
    c2, v2, p2 = pca(X + 100.0, 3)
    np.testing.assert_allclose(c2, comps, atol=1e-8)
    np.testing.assert_allclose(v2, var, rtol=1e-9)
    np.testing.assert_allclose(p2, proj, atol=1e-7)
    c3, v3, p3 = pca(-X, 3)
    np.testing.assert_allclose(c3, comps, atol=1e-8)
    np.testing.assert_allclose(v3, var, rtol=1e-9)
    np.testing.assert_allclose(p3, -proj, atol=1e-7)


def test_invalid_n_components():
    """n_components 不在 [1, min(N, D)] 内时抛出 ValueError"""
    X = _data(10, 4, seed=4)
    for k in (0, 5):
        with pytest.raises(ValueError):
            pca(X, k)
