import torch
import torch.nn as nn


def dropout(x, p=0.5, training=True):
    if not training or p == 0:
        return x
    if p >= 1:
        return x * 0
    mask = torch.rand_like(x) >= p
    return x * mask / (1.0 - p)


class Dropout(nn.Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x):
        return dropout(x, self.p, self.training)


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.ones(2, 8)
    y = dropout(x, p=0.25, training=True)
    print("训练输出:\n", y)
    m = Dropout(0.25).eval()
    print("推理输出与输入相等:", torch.equal(m(x), x))
