import torch
import torch.nn.functional as F


def conv_out_size(n, kernel_size, stride=1, padding=0, dilation=1):
    return (n + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1


def conv_transpose_out_size(n, kernel_size, stride=1, padding=0, output_padding=0, dilation=1):
    return (n - 1) * stride - 2 * padding + dilation * (kernel_size - 1) + output_padding + 1


def conv_transpose2d(x, weight, bias=None, stride=1, padding=0, output_padding=0):
    B, C_in, H, W = x.shape
    _, C_out, k, _ = weight.shape
    H_out = conv_transpose_out_size(H, k, stride, padding, output_padding)
    W_out = conv_transpose_out_size(W, k, stride, padding, output_padding)
    # 每个输入像素乘以整个卷积核，得到 C_out * k * k 的小块，共 H * W 个小块
    cols = weight.reshape(C_in, C_out * k * k).T @ x.reshape(B, C_in, H * W)
    # fold 按步长摆放小块并在重叠处相加，padding 裁掉四周
    y = F.fold(cols, (H_out, W_out), kernel_size=k, stride=stride, padding=padding)
    if bias is not None:
        y = y + bias.view(1, -1, 1, 1)
    return y


def depthwise_conv2d(x, weight, bias=None, stride=1, padding=0):
    return F.conv2d(x, weight, bias, stride=stride, padding=padding, groups=x.shape[1])


def pointwise_conv2d(x, weight, bias=None):
    y = torch.einsum("oc,bchw->bohw", weight[:, :, 0, 0], x)
    if bias is not None:
        y = y + bias.view(1, -1, 1, 1)
    return y


if __name__ == "__main__":
    torch.manual_seed(0)
    print("conv_out_size(32, 3, 2, 1) =", conv_out_size(32, 3, 2, 1))
    print("conv_transpose_out_size(16, 3, 2, 1, 1) =", conv_transpose_out_size(16, 3, 2, 1, 1))
    x = torch.randn(2, 4, 8, 8)
    w = torch.randn(4, 6, 3, 3)
    y = conv_transpose2d(x, w, stride=2, padding=1, output_padding=1)
    ref = F.conv_transpose2d(x, w, stride=2, padding=1, output_padding=1)
    print("转置卷积输出形状:", tuple(y.shape), "最大误差:", (y - ref).abs().max().item())
    print("depthwise 输出形状:", tuple(depthwise_conv2d(x, torch.randn(8, 1, 3, 3), padding=1).shape))
    print("1x1 卷积输出形状:", tuple(pointwise_conv2d(x, torch.randn(5, 4, 1, 1)).shape))
