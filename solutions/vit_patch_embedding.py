import torch
import torch.nn as nn
import torch.nn.functional as F


def patchify(images, patch_size):
    B, C, H, W = images.shape
    p = patch_size
    x = images.reshape(B, C, H // p, p, W // p, p)  # (B, C, 行, patch 内行, 列, patch 内列)
    x = x.permute(0, 2, 4, 1, 3, 5)  # (B, 行, 列, C, patch 内行, patch 内列)
    return x.reshape(B, (H // p) * (W // p), C * p * p)


def _grid(img_size, patch_size):
    H, W = (img_size, img_size) if isinstance(img_size, int) else tuple(img_size)
    if H % patch_size or W % patch_size:
        raise ValueError(f"图像尺寸 {(H, W)} 不能被 patch 大小 {patch_size} 整除")
    return (H, W), (H // patch_size, W // patch_size)


def _check_input(x, img_size):
    if tuple(x.shape[-2:]) != img_size:
        raise ValueError(f"输入尺寸 {tuple(x.shape[-2:])} 与 img_size {img_size} 不符")


class PatchEmbedConv(nn.Module):
    def __init__(self, img_size, patch_size, in_chans=3, embed_dim=768):
        super().__init__()
        self.img_size, self.grid_size = _grid(img_size, patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        _check_input(x, self.img_size)
        return self.proj(x).flatten(2).transpose(1, 2)  # (B, D, 行, 列) -> (B, N, D)


class PatchEmbedLinear(nn.Module):
    def __init__(self, img_size, patch_size, in_chans=3, embed_dim=768):
        super().__init__()
        self.img_size, self.grid_size = _grid(img_size, patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.patch_size = patch_size
        self.proj = nn.Linear(in_chans * patch_size * patch_size, embed_dim)

    def forward(self, x):
        _check_input(x, self.img_size)
        return self.proj(patchify(x, self.patch_size))


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2, 3, 32, 48)
    conv = PatchEmbedConv((32, 48), patch_size=8, in_chans=3, embed_dim=64)
    lin = PatchEmbedLinear((32, 48), patch_size=8, in_chans=3, embed_dim=64)
    with torch.no_grad():
        lin.proj.weight.copy_(conv.proj.weight.reshape(64, -1))
        lin.proj.bias.copy_(conv.proj.bias)
    print("输出形状:", conv(x).shape, "patch 数:", conv.num_patches)
    print("两种实现最大误差:", (conv(x) - lin(x)).abs().max().item())
