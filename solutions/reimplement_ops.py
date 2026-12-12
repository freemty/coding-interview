import torch


def repeat_interleave(x, repeats, dim=None):
    """与 torch.repeat_interleave 相同：沿 dim 把第 i 个切片连续重复 repeats[i] 次。

    x: 任意形状。repeats: int，或长度等于 x.shape[dim] 的一维 int64 张量（元素可以为 0）。
    dim 为 None 时先把 x 展平成一维。
    """
    if dim is None:
        x, dim = x.reshape(-1), 0
    n = x.shape[dim]
    if not torch.is_tensor(repeats):
        repeats = torch.full((n,), repeats, dtype=torch.long, device=x.device)
    max_repeat = int(repeats.max()) if n > 0 else 0
    # keep[i, j] = j < repeats[i]；按行优先顺序取出 True 位置的行号，正好是每个下标重复 repeats[i] 次
    keep = torch.arange(max_repeat, device=x.device) < repeats.unsqueeze(-1)   # (n, max_repeat)
    rows = torch.arange(n, device=x.device).unsqueeze(-1).expand_as(keep)
    return x.index_select(dim, rows[keep])


def topk(x, k, dim=-1, largest=True):
    """与 torch.topk(sorted=True) 相同，返回 (values, indices)。

    沿 dim 取最大（largest=False 时最小）的 k 个元素，按从大到小（从小到大）排列；
    取值相同的元素中下标小的排在前面。values、indices 的形状为 x 把 dim 维长度换成 k。
    """
    xt = x.movedim(dim, -1)
    n = xt.shape[-1]
    key = xt if largest else -xt
    pos = torch.arange(n, device=x.device)
    # ahead[..., i, j] 表示元素 j 排在元素 i 之前：取值更大，或取值相同而下标更小
    ki, kj = key.unsqueeze(-1), key.unsqueeze(-2)
    ahead = (kj > ki) | ((kj == ki) & (pos < pos.unsqueeze(-1)))
    rank = ahead.sum(dim=-1)                                     # 每个元素的名次，是 0..n-1 的一个排列
    order = torch.empty_like(rank).scatter_(-1, rank, pos.expand_as(rank))  # order[r] = 名次为 r 的元素下标
    indices = order[..., :k]
    values = xt.gather(-1, indices)
    return values.movedim(-1, dim), indices.movedim(-1, dim)


def cumsum(x, dim):
    """与 torch.cumsum 相同：out[..., i, ...] = x[..., 0, ...] + ... + x[..., i, ...]（沿 dim）。

    浮点输入保持 dtype，整数和布尔输入返回 int64。
    """
    xt = x.movedim(dim, -1)
    n = xt.shape[-1]
    # lower[i, j] = (j <= i)：第 i 个输出累加第 0 到第 i 个输入
    lower = torch.ones(n, n, dtype=torch.bool, device=x.device).tril()
    if xt.is_floating_point() or xt.is_complex():
        out = (xt.unsqueeze(-2) * lower).sum(dim=-1)
    else:
        out = (xt.to(torch.long).unsqueeze(-2) * lower).sum(dim=-1)
    return out.movedim(-1, dim)


if __name__ == "__main__":
    x = torch.tensor([[1, 2], [3, 4]])
    print(repeat_interleave(x, torch.tensor([1, 2]), dim=0))
    v = torch.tensor([[0.3, 0.9, 0.1, 0.9], [2.0, -1.0, 5.0, 0.0]])
    print(topk(v, 2))
    print(cumsum(torch.arange(1, 6), 0))
