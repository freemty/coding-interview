实现因果 sliding window attention。

窗口大小记为 $w$。查询位置 $i$ 只能注意满足

$$
i - w < j \le i
$$

的键位置 $j$，即包含自身在内最近的 $w$ 个位置。注意力为

$$
\mathrm{out} = \mathrm{softmax}\!\Big(\frac{QK^\top}{\sqrt{d}} + M\Big)V
$$

其中 $Q$、$K$、$V$ 的形状都是 $(B, H, T, d)$，$B$ 是批大小，$H$ 是头数，$T$ 是序列长度，$d$ 是每个头的维度。$M$ 在允许注意的位置取 0，在其余位置取 $-\infty$。

## 接口

```python
def sliding_window_mask(seq_len: int, window: int, device=None) -> torch.Tensor
# 返回 (seq_len, seq_len) 的布尔张量，True 表示允许注意

def sliding_window_attention(q, k, v, window: int) -> torch.Tensor
# q, k, v: (B, H, T, d)；返回 (B, H, T, d)
```

## 要求

- `sliding_window_mask` 与按 $i-w<j\le i$ 逐元素判断的结果一致，`dtype` 为 `torch.bool`。
- `sliding_window_mask` 用 `torch.triu` 和 `torch.tril` 构造（函数形式或张量方法均可），函数体不含 `for`、`while` 和推导式。
- `sliding_window_attention` 与 `F.scaled_dot_product_attention` 使用同一 mask 时的输出一致。
- 窗口不小于序列长度时，结果等于因果注意力（`is_causal=True`）。
- 窗口为 1 时输出等于 $V$。
- 修改位置 0 的键和值，不影响位置 $w$ 及之后的输出，但改变位置 0 到 $w-1$ 的输出。
