用 PyTorch 张量运算实现词嵌入层（Embedding）。

嵌入表 `weight` 的形状为 $(V, D)$，其中 $V$ 是词表大小，$D$ 是嵌入维度。输入 `indices` 是任意形状的 int64 张量，每个元素是一个 token 的编号。对每个编号取出嵌入表的对应行：

$$
y[\dots, :] = W[\,\mathrm{indices}[\dots],\ :\,]
$$

其中 $W$ 是嵌入表。输出形状为 `indices.shape + (D,)`。

`Embedding` 模块的 `padding_idx` 指定一个填充编号，取 `None` 时没有填充编号。

## 接口

```python
def embedding(indices, weight) -> torch.Tensor
# indices: 任意形状的 int64 张量；weight: (V, D)
# 返回形状为 indices.shape + (D,) 的张量

class Embedding(torch.nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx=None): ...
    # self.weight: nn.Parameter，形状 (num_embeddings, embedding_dim)
    def forward(self, indices) -> torch.Tensor: ...
    # 返回形状为 indices.shape + (embedding_dim,) 的张量
```

## 要求

- 输出与 `F.embedding` 一致，`indices` 可以是一维、二维或三维。
- `Embedding` 模块的 `weight` 是形状为 $(V, D)$ 的 `nn.Parameter`，用标准正态分布初始化，`padding_idx` 对应行初始化为 0。
- 不调用 `F.embedding`、`nn.Embedding`、`F.embedding_bag` 等内置嵌入函数。
