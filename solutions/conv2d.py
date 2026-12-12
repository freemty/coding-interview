import torch
import torch.nn.functional as F


def _pair(v):
    return tuple(v) if isinstance(v, (tuple, list)) else (v, v)


def conv2d(x, weight, bias=None, stride=1, padding=0, dilation=1):
    stride, padding, dilation = _pair(stride), _pair(padding), _pair(dilation)
    N, C_in, H, W = x.shape
    C_out, _, kH, kW = weight.shape
    H_out = (H + 2 * padding[0] - dilation[0] * (kH - 1) - 1) // stride[0] + 1
    W_out = (W + 2 * padding[1] - dilation[1] * (kW - 1) - 1) // stride[1] + 1
    # im2col：每一列是一个感受野展开成的 C_in * kH * kW 维向量
    cols = F.unfold(x, (kH, kW), dilation=dilation, padding=padding, stride=stride)  # (N, C_in*kH*kW, L)
    out = weight.reshape(C_out, -1) @ cols  # (N, C_out, L)
    if bias is not None:
        out = out + bias.view(1, -1, 1)
    return out.view(N, C_out, H_out, W_out)


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2, 3, 7, 7, dtype=torch.float64)
    w = torch.randn(4, 3, 3, 3, dtype=torch.float64)
    b = torch.randn(4, dtype=torch.float64)
    y = conv2d(x, w, b, stride=2, padding=1, dilation=1)
    print("输出形状:", tuple(y.shape))
