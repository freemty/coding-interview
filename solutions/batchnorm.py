import torch
import torch.nn as nn


class BatchNorm2d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x):
        """x: (N, C, H, W)。返回同形状的张量。"""
        dims = (0, 2, 3)
        if self.training:
            # 每个通道在 batch、高、宽三个维度上统计均值和有偏方差
            mean = x.mean(dim=dims)
            var = x.var(dim=dims, unbiased=False)
            m = x.numel() // x.shape[1]
            # running variance 使用无偏方差
            unbiased = var.detach() * (m / (m - 1)) if m > 1 else var.detach()
            self.running_mean.mul_(1 - self.momentum).add_(self.momentum * mean.detach())
            self.running_var.mul_(1 - self.momentum).add_(self.momentum * unbiased)
        else:
            mean, var = self.running_mean, self.running_var
        x_hat = (x - mean.view(1, -1, 1, 1)) * torch.rsqrt(var.view(1, -1, 1, 1) + self.eps)
        return x_hat * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


if __name__ == "__main__":
    torch.manual_seed(0)
    bn = BatchNorm2d(3)
    for _ in range(3):
        y = bn(torch.randn(4, 3, 5, 5) * 2 + 1)
        print("训练模式输出每个通道的均值:", y.mean(dim=(0, 2, 3)).tolist())
    print("running_mean:", bn.running_mean.tolist())
    print("running_var:", bn.running_var.tolist())
    bn.eval()
    print("推理模式输出形状:", tuple(bn(torch.randn(2, 3, 5, 5)).shape))
