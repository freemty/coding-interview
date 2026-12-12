import math

import torch
import torch.nn as nn


def linear(x, weight, bias=None):
    # 矩阵乘法作用在最后一维上，前导维原样保留
    out = x @ weight.t()
    if bias is not None:
        out = out + bias
    return out


class Linear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        bound = 1.0 / math.sqrt(in_features)
        self.weight = nn.Parameter(torch.empty(out_features, in_features).uniform_(-bound, bound))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features).uniform_(-bound, bound))
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        return linear(x, self.weight, self.bias)


if __name__ == "__main__":
    torch.manual_seed(0)
    layer = Linear(4, 5)
    x = torch.randn(2, 3, 4)
    y = layer(x)
    print("输出形状:", tuple(y.shape))
    print("weight 形状:", tuple(layer.weight.shape), "bias 形状:", tuple(layer.bias.shape))
