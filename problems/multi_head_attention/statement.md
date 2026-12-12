用 `nn.Module` 实现多头注意力（multi-head attention），并实现拆分 head 和合并 head 的两个函数。输入布局为 $(B, T, E)$，其中 $B$ 是 batch 大小，$T$ 是序列长度，$E$ 是 `embed_dim`。

三个线性层把输入投影成查询、键和值，每个投影的输出维度都是 $E$。$E$ 维按顺序切成 $H$ 段，每段长 $D_h = E/H$，第 $h$ 段属于第 $h$ 个 head。每个 head 独立计算 scaled dot-product attention：

$$
\mathrm{head}_h = \mathrm{softmax}\Big(\frac{Q_h K_h^\top}{\sqrt{D_h}}\Big) V_h
$$

$H$ 个 head 的输出按顺序拼回 $E$ 维，再经过输出投影 `out_proj`。

## 接口

```python
def split_heads(x, num_heads) -> torch.Tensor   # (B, T, E) -> (B, H, T, Dh)
def merge_heads(x) -> torch.Tensor              # (B, H, T, Dh) -> (B, T, H * Dh)

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, bias=True): ...
    # 属性 q_proj、k_proj、v_proj、out_proj：nn.Linear(embed_dim, embed_dim, bias=bias)
    def forward(self, query, key, value, key_padding_mask=None, is_causal=False) -> torch.Tensor
    # query: (B, L, E)；key、value: (B, S, E)；key_padding_mask: (B, S) bool；返回 (B, L, E)
```

## 要求

- 四个投影层的名称和形状与接口一致，`bias` 参数生效，模块没有其他参数。
- `split_heads(x, H)` 的输出满足 `out[b, h, t] == x[b, t, h*Dh:(h+1)*Dh]`。
- `merge_heads` 是 `split_heads` 的逆操作。输入是 transpose 得到的不连续张量时也正确。
- 单测把 `q_proj`、`k_proj`、`v_proj` 的权重按顺序拼成 `nn.MultiheadAttention(batch_first=True)` 的 `in_proj_weight`，要求输出一致。$H=1$ 和 `bias=False` 也在测试范围内。
- 支持查询长度 $L$ 与键长度 $S$ 不同的交叉注意力。
- `key_padding_mask` 中 True 表示该位置是 padding，约定与 `nn.MultiheadAttention` 相同。padding 位置的内容不影响输出。
- `is_causal=True` 时第 $i$ 个查询只能注意第 $0$ 到第 $i$ 个键，结果与带上三角 mask 的 `nn.MultiheadAttention` 一致，改动未来 token 不影响过去位置的输出。
