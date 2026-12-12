用两种方法实现 Vision Transformer（ViT）的 patch embedding：stride 等于 patch 大小的 `nn.Conv2d`，以及 reshape 加 `nn.Linear`。

ViT 把形状为 $(C, H, W)$ 的图像切成互不重叠的 $p\times p$ 小块（patch），其中 $C$ 是通道数，$H$、$W$ 是图像的高和宽，$p$ 是 patch 边长。图像沿高度方向有 $H/p$ 行 patch，沿宽度方向有 $W/p$ 列 patch，共 $N = (H/p)(W/p)$ 个。每个 patch 展平成长度为 $Cp^2$ 的向量，再经过同一个线性映射得到长度为 $D$ 的嵌入向量，$D$ 是嵌入维度。一批图像的输出形状为 $(B, N, D)$，$B$ 是批大小。

顺序约定如下：

- patch 编号按行优先，第 $r$ 行第 $c$ 列的 patch 编号为 $n = r\cdot (W/p) + c$。
- patch 内的特征按（通道、patch 内行、patch 内列）的顺序展平。

## 接口

```python
def patchify(images, patch_size) -> torch.Tensor
# images: (B, C, H, W)；返回 (B, N, C * p * p)

class PatchEmbedConv(nn.Module):
    def __init__(self, img_size, patch_size, in_chans=3, embed_dim=768): ...
    # 属性：self.proj: nn.Conv2d(in_chans, embed_dim, ...)
    #       self.grid_size = (H // p, W // p)，self.num_patches = N
    def forward(self, x) -> torch.Tensor: ...   # (B, C, H, W) -> (B, N, D)

class PatchEmbedLinear(nn.Module):
    def __init__(self, img_size, patch_size, in_chans=3, embed_dim=768): ...
    # 属性：self.proj = nn.Linear(in_chans * patch_size * patch_size, embed_dim)
    #       self.grid_size、self.num_patches 同上
    def forward(self, x) -> torch.Tensor: ...   # (B, C, H, W) -> (B, N, D)
```

`img_size` 可以是整数（正方形图像）或 `(H, W)` 元组。

## 要求

- `patchify` 符合上面两个顺序约定，支持非正方形图像，函数体不含 `for`、`while` 和推导式。
- `PatchEmbedConv.proj` 的卷积核大小和 stride 都等于 patch 大小，padding 为 0。`grid_size` 和 `num_patches` 正确。
- `PatchEmbedConv` 的输出等于 `F.conv2d(x, weight, bias, stride=p)` 后把空间维展平、再与通道维交换的结果。
- 把卷积权重 `reshape(D, -1)` 后复制给 `PatchEmbedLinear.proj.weight`、偏置原样复制，两者的输出一致。
- `img_size` 不能被 patch 大小整除时，构造函数抛出 `ValueError`。`forward` 收到的图像尺寸与 `img_size` 不同时抛出 `ValueError`。
