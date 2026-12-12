手写 scaled dot-product attention，并实现构造 causal mask 和 padding mask 的两个函数。实现里不能调用 `F.scaled_dot_product_attention`。

查询 $Q$ 的形状为 $(\dots, L, d)$，键 $K$ 的形状为 $(\dots, S, d)$，值 $V$ 的形状为 $(\dots, S, d_v)$。其中 $L$ 是查询的个数，$S$ 是键和值的个数，$d$ 是查询和键的特征维度，$d_v$ 是值的特征维度。注意力的计算为

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\Big(\frac{QK^\top}{\sqrt{d}} + M\Big)\,V
$$

softmax 沿最后一维（键的维度）计算。$M$ 是可广播到 $(\dots, L, S)$ 的 mask，允许注意的位置取 0，禁止注意的位置取 $-\infty$。

bool mask 的约定与 `F.scaled_dot_product_attention` 相同：True 表示允许注意，False 表示禁止注意。浮点 mask 直接加到分数上。

## 接口

```python
def causal_mask(L, S, device=None) -> torch.Tensor           # (L, S) bool
def padding_mask(lengths, max_len) -> torch.Tensor           # lengths: (B,) -> (B, 1, 1, max_len) bool
def scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=False, scale=None)
    -> tuple[torch.Tensor, torch.Tensor]                      # out: (..., L, d_v)，weights: (..., L, S)
```

## 要求

- `causal_mask(L, S)` 返回含对角线的下三角 bool 矩阵，第 $i$ 个查询只能注意第 $0$ 到第 $i$ 个键。
- `padding_mask(lengths, max_len)` 返回形状 $(B, 1, 1, \text{max\_len})$ 的 bool 张量，第 $b$ 个序列的前 `lengths[b]` 个位置为 True，其余为 False。
- `scale` 为 `None` 时缩放系数取 $1/\sqrt{d}$，否则使用给定值。
- `attn_mask` 可以是 bool 张量或浮点张量。`is_causal=True` 时叠加 causal mask，可以与 `attn_mask` 同时使用。
- `out` 与 `F.scaled_dot_product_attention` 一致，$L$ 与 $S$ 可以不同，$d_v$ 可以不同于 $d$。
- `weights` 是 softmax 之后的注意力权重，每行之和为 1，被 mask 的位置严格等于 0。
- 改动未来位置或 padding 位置的键和值，不影响对应查询的输出。
- 有效位置的分数都约为 $-10^{10}$ 时，被 mask 的位置权重仍为 0。mask 值必须是 $-\infty$。
- 每个查询至少有一个可注意的键，单测不涉及整行都被 mask 的情况。
- 源码中 `__main__` 以外的部分不调用、不导入内置的 `scaled_dot_product_attention`。
