import torch


def windows_unfold(x, window, stride=1):
    """沿最后一维切出滑动窗口，用 Tensor.unfold 实现。

    x: (..., L)。返回 (..., n, window)，n = (L - window) // stride + 1，
    第 i 个窗口为 x[..., i * stride : i * stride + window]。
    """
    return x.unfold(-1, window, stride)


def windows_as_strided(x, window, stride=1):
    """与 windows_unfold 输出相同，用 torch.as_strided 实现，返回与 x 共享存储的视图。

    x: (..., L)，可以是非连续张量。返回 (..., n, window)。
    """
    n = (x.shape[-1] - window) // stride + 1
    step = x.stride(-1)
    size = (*x.shape[:-1], n, window)
    # 相邻窗口的起点相隔 stride 个元素，窗口内相邻元素相隔 1 个元素，都按 x 最后一维的步长换算成存储偏移
    strides = (*x.stride()[:-1], stride * step, step)
    return torch.as_strided(x, size, strides, x.storage_offset())


def conv1d_unfold(x, weight, bias=None, stride=1):
    """用滑动窗口实现一维卷积（无 padding、无 dilation、groups=1）。

    x: (B, C_in, L)；weight: (C_out, C_in, K)；bias: 可选，(C_out,)。
    返回 (B, C_out, L_out)，L_out = (L - K) // stride + 1。
    """
    patches = windows_unfold(x, weight.shape[-1], stride)        # (B, C_in, L_out, K)
    out = torch.einsum("bclk,ock->bol", patches, weight)          # (B, C_out, L_out)
    if bias is not None:
        out = out + bias[:, None]
    return out


if __name__ == "__main__":
    x = torch.arange(10.0)
    print(windows_unfold(x, 4, 2))
    print(windows_as_strided(x, 4, 2))
    torch.manual_seed(0)
    xb, w, b = torch.randn(2, 3, 12), torch.randn(5, 3, 4), torch.randn(5)
    ref = torch.nn.functional.conv1d(xb, w, b, stride=2)
    print("conv1d 最大误差:", (conv1d_unfold(xb, w, b, stride=2) - ref).abs().max().item())
