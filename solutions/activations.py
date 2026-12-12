import math

import torch

GELU_K = math.sqrt(2.0 / math.pi)
GELU_C = 0.044715


def relu(x):
    return x * (x > 0)


def gelu(x):
    return 0.5 * x * (1 + torch.tanh(GELU_K * (x + GELU_C * x**3)))


def silu(x):
    return x / (1 + torch.exp(-x))


def softmax(x, dim=-1):
    # 先减去该维度的最大值，指数的自变量不超过 0，不会溢出
    e = torch.exp(x - x.amax(dim=dim, keepdim=True))
    return e / e.sum(dim=dim, keepdim=True)


if __name__ == "__main__":
    x = torch.tensor([[-2.0, 0.0, 1.0, 1000.0]])
    for name, fn in [("relu", relu), ("gelu", gelu), ("silu", silu), ("softmax", softmax)]:
        print(f"{name}: {fn(x)}")
