import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # 不减均值，只除以最后一维的均方根；eps 加在根号内部
        rrms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rrms * self.weight


if __name__ == "__main__":
    torch.manual_seed(0)
    norm = RMSNorm(8).double()
    x = torch.randn(2, 3, 8, dtype=torch.float64)
    y = norm(x)
    print("输出形状:", tuple(y.shape))
    print("每行均方根（weight 为初始值全 1 时接近 1）:", y.pow(2).mean(-1).sqrt()[0].tolist())
    print("参数:", [(n, tuple(p.shape)) for n, p in norm.named_parameters()])
