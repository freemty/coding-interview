import torch
import torch.nn as nn


def _normalize(x, num_groups, weight, bias, eps):
    N, C = x.shape[:2]
    # 每个样本的每一组拉成一行，组内通道和全部空间位置一起统计
    xg = x.reshape(N, num_groups, -1)
    mu = xg.mean(dim=-1, keepdim=True)
    var = xg.var(dim=-1, unbiased=False, keepdim=True)
    x_hat = ((xg - mu) * torch.rsqrt(var + eps)).reshape(x.shape)
    affine_shape = (1, C) + (1,) * (x.dim() - 2)
    return x_hat * weight.view(affine_shape) + bias.view(affine_shape)


class GroupNorm(nn.Module):
    def __init__(self, num_groups, num_channels, eps=1e-5):
        super().__init__()
        if num_channels % num_groups != 0:
            raise ValueError(f"通道数 {num_channels} 不能被组数 {num_groups} 整除")
        self.num_groups = num_groups
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        return _normalize(x, self.num_groups, self.weight, self.bias, self.eps)


class InstanceNorm(nn.Module):
    def __init__(self, num_channels, eps=1e-5):
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        # InstanceNorm 是每组只含一个通道的 GroupNorm
        return _normalize(x, self.num_channels, self.weight, self.bias, self.eps)


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2, 6, 4, 4, dtype=torch.float64)
    gn = GroupNorm(3, 6).double()
    y = gn(x)
    print("GroupNorm 每组均值:", y.reshape(2, 3, -1).mean(-1)[0].tolist())
    inorm = InstanceNorm(6).double()
    y_in = inorm(x)
    print("InstanceNorm 每个通道方差:", y_in.reshape(2, 6, -1).var(-1, unbiased=False)[0].tolist())
