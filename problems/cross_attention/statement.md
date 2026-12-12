实现 encoder-decoder Transformer 中 decoder 使用的多头 cross-attention 模块。

查询由 decoder 的隐藏状态投影得到，键和值由 encoder 的输出（下文称 memory）投影得到。记 decoder 输入为 $x\in\mathbb{R}^{B\times T_q\times d}$，memory 为 $m\in\mathbb{R}^{B\times T_k\times d_{kv}}$，其中 $B$ 是批大小，$T_q$ 是目标序列长度，$T_k$ 是源序列长度，$d$ 是 decoder 的模型维度，$d_{kv}$ 是 memory 的维度。投影为

$$
Q = xW_Q^\top + b_Q,\qquad K = mW_K^\top + b_K,\qquad V = mW_V^\top + b_V
$$

其中 $W_Q$ 的形状为 $(d, d)$，$W_K$ 和 $W_V$ 的形状为 $(d, d_{kv})$。三者的输出按头数 $n$ 拆成 $n$ 个头，每个头的维度为 $d/n$。每个头计算

$$
\mathrm{head}_i = \mathrm{softmax}\!\Big(\frac{Q_iK_i^\top}{\sqrt{d/n}} + M\Big)V_i
$$

其中 $M$ 在源序列的填充位置取 $-\infty$，其余位置取 0。所有头的输出拼接后经过输出投影 $W_O$（形状 $(d,d)$，带偏置）得到结果。cross-attention 不使用因果 mask。

## 接口

```python
class CrossAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_kv: int | None = None, bias: bool = True): ...
    # 属性：self.q_proj = nn.Linear(d_model, d_model)
    #       self.k_proj = nn.Linear(d_kv, d_model)
    #       self.v_proj = nn.Linear(d_kv, d_model)
    #       self.out_proj = nn.Linear(d_model, d_model)
    def forward(self, x, memory, memory_key_padding_mask=None) -> torch.Tensor: ...
```

- `x`：decoder 隐藏状态，形状 `(B, T_q, d_model)`。
- `memory`：encoder 输出，形状 `(B, T_k, d_kv)`。`d_kv` 为 `None` 时取 `d_model`。
- `memory_key_padding_mask`：形状 `(B, T_k)` 的布尔张量，`True` 表示该源位置是填充。语义与 `nn.MultiheadAttention` 的 `key_padding_mask` 相同。
- 返回形状 `(B, T_q, d_model)`。

## 要求

- 四个投影的形状符合接口。
- 把权重复制到 `nn.MultiheadAttention(d_model, n_heads, kdim=d_kv, vdim=d_kv, batch_first=True)` 后，两者输出一致。测试覆盖 $d_{kv}=d$、$d_{kv}\neq d$ 以及 $T_q\neq T_k$ 的情况。
- 带 padding mask 时与 `nn.MultiheadAttention` 一致，修改被屏蔽的源位置不影响输出。
- 修改源序列最后一个位置会改变 decoder 第一个位置的输出。
- 打乱源序列（连同 padding mask）的顺序不改变输出。
- 只修改 decoder 第 $i$ 个位置的输入时，只有输出的第 $i$ 行发生变化。
