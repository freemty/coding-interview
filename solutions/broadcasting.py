import torch


def pairwise_distances(x, y):
    """两两欧氏距离矩阵。

    x: (..., N, D)；y: (..., M, D)，两者的批量维形状相同。
    返回 (..., N, M)，第 (i, j) 个元素为 ||x_i - y_j||_2。
    """
    # ||x - y||^2 = ||x||^2 + ||y||^2 - 2 x·y，不构造 (..., N, M, D) 的差值张量
    x_sq = (x * x).sum(dim=-1, keepdim=True)    # (..., N, 1)
    y_sq = (y * y).sum(dim=-1).unsqueeze(-2)    # (..., 1, M)
    cross = x @ y.transpose(-1, -2)             # (..., N, M)
    # 浮点抵消可能使平方距离略小于 0，开方前截断到 0
    return (x_sq + y_sq - 2 * cross).clamp_min(0).sqrt()


def cosine_similarity_matrix(x, y, eps=1e-8):
    """两两 cosine similarity 矩阵。

    x: (..., N, D)；y: (..., M, D)，两者的批量维形状相同。
    返回 (..., N, M)，第 (i, j) 个元素为 x_i · y_j / (max(||x_i||, eps) · max(||y_j||, eps))。
    """
    x_unit = x / x.norm(dim=-1, keepdim=True).clamp_min(eps)
    y_unit = y / y.norm(dim=-1, keepdim=True).clamp_min(eps)
    return x_unit @ y_unit.transpose(-1, -2)


if __name__ == "__main__":
    torch.manual_seed(0)
    x, y = torch.randn(4, 3), torch.randn(5, 3)
    d = pairwise_distances(x, y)
    print("距离矩阵最大误差:", (d - torch.cdist(x, y)).abs().max().item())
    s = cosine_similarity_matrix(x, y)
    ref = torch.nn.functional.cosine_similarity(x[:, None, :], y[None, :, :], dim=-1)
    print("cosine similarity 最大误差:", (s - ref).abs().max().item())
