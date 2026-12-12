import torch
import torch.nn.functional as F


def _pair(v):
    return tuple(v) if isinstance(v, (tuple, list)) else (v, v)


def _out_size(H, W, k, s, p):
    return (H + 2 * p[0] - k[0]) // s[0] + 1, (W + 2 * p[1] - k[1]) // s[1] + 1


def max_pool2d(x, kernel_size, stride=None, padding=0, return_indices=False):
    k = _pair(kernel_size)
    s = k if stride is None else _pair(stride)
    p = _pair(padding)
    N, C, H, W = x.shape
    H_out, W_out = _out_size(H, W, k, s, p)
    # 用 -inf 填充，保证填充位置永远不会成为最大值
    xp = F.pad(x, (p[1], p[1], p[0], p[0]), value=float("-inf"))
    cols = F.unfold(xp.reshape(N * C, 1, *xp.shape[2:]), k, stride=s)  # (N*C, kH*kW, L)
    out, local = cols.max(dim=1)  # 窗口内的最大值及其在窗口内的位置
    out = out.view(N, C, H_out, W_out)
    if not return_indices:
        return out
    # 对 0..H*W-1 的位置编号做同样的展开，按窗口内位置取出最大值在原图上的展平下标
    pos = torch.arange(H * W, dtype=torch.float64, device=x.device).view(1, 1, H, W)
    pos = F.pad(pos, (p[1], p[1], p[0], p[0]), value=-1.0)
    pos_cols = F.unfold(pos, k, stride=s)  # (1, kH*kW, L)
    indices = pos_cols.expand(N * C, -1, -1).gather(1, local.unsqueeze(1)).squeeze(1).long()
    return out, indices.view(N, C, H_out, W_out)


def avg_pool2d(x, kernel_size, stride=None, padding=0):
    k = _pair(kernel_size)
    s = k if stride is None else _pair(stride)
    p = _pair(padding)
    N, C, H, W = x.shape
    H_out, W_out = _out_size(H, W, k, s, p)
    # 零填充，除数固定为 kH*kW（count_include_pad=True）
    cols = F.unfold(x.reshape(N * C, 1, H, W), k, padding=p, stride=s)
    return cols.mean(dim=1).view(N, C, H_out, W_out)


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(1, 1, 4, 4, dtype=torch.float64)
    out, idx = max_pool2d(x, 2, return_indices=True)
    print("输入:\n", x[0, 0])
    print("MaxPool 输出:\n", out[0, 0])
    print("argmax 下标:\n", idx[0, 0])
    print("AvgPool 输出:\n", avg_pool2d(x, 2)[0, 0])
