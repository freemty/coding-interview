实现两种不含可学习参数的位置编码：原始 Transformer 的正弦位置编码，以及 ALiBi（attention with linear biases）。

正弦位置编码是形状 $(\text{max\_len}, d)$ 的矩阵，$d$ 为偶数。第 $i$ 对维度（第 $2i$ 维和第 $2i+1$ 维）使用频率 $\omega_i$：

$$
\omega_i = \text{base}^{-2i/d},\qquad
PE_{pos,\,2i} = \sin(pos\cdot\omega_i),\qquad
PE_{pos,\,2i+1} = \cos(pos\cdot\omega_i)
$$

`base` 默认为 10000。

ALiBi 不给输入加位置编码。它在每个 head 的注意力分数上加一个与距离成正比的负偏置。在 causal 注意力中，第 $i$ 个查询对第 $j \le i$ 个键的分数为

$$
\text{score}_{h,i,j} = \frac{q_i\cdot k_j}{\sqrt{D_h}} - m_h\,(i - j)
$$

其中 $D_h$ 是每个 head 的维度，$m_h$ 是第 $h$ 个 head 的斜率。$j > i$ 的位置被 causal mask 屏蔽。

head 数 $n$ 是 2 的幂时，斜率为 $m_h = 2^{-8(h+1)/n}$，$h = 0, \dots, n-1$，即首项和公比都等于 $2^{-8/n}$ 的几何级数。$n$ 不是 2 的幂时，按原论文代码处理。设 $c$ 是不超过 $n$ 的最大 2 的幂，前 $c$ 个斜率等于 $c$ 个 head 时的斜率。然后取 $2c$ 个 head 时的斜率中下标为偶数的项，按顺序取前 $n - c$ 个补在后面。

## 接口

```python
def sinusoidal_position_encoding(max_len, d_model, base=10000.0) -> torch.Tensor  # (max_len, d_model)
def alibi_slopes(n_heads) -> torch.Tensor                                         # (n_heads,) float32
def alibi_bias(slopes, seq_len) -> torch.Tensor                                   # slopes: (H,) -> (H, seq_len, seq_len)
def alibi_attention(q, k, v, slopes) -> torch.Tensor                              # q、k、v: (B, H, L, Dh) -> (B, H, L, Dh)
```

## 要求

- `sinusoidal_position_encoding` 与公式逐项一致，`base` 参数生效，位置 0 的编码为 $[0, 1, 0, 1, \dots]$。
- 固定偏移 $k$ 时，对所有 $pos$，每一对满足

$$
\begin{pmatrix} PE_{pos+k,\,2i} \\ PE_{pos+k,\,2i+1} \end{pmatrix}
=
\begin{pmatrix} \cos k\omega_i & \sin k\omega_i \\ -\sin k\omega_i & \cos k\omega_i \end{pmatrix}
\begin{pmatrix} PE_{pos,\,2i} \\ PE_{pos,\,2i+1} \end{pmatrix}
$$

- 由位置 1 的编码反推出的各对频率等于 $\text{base}^{-2i/d}$，相邻两对频率之比为 $\text{base}^{-2/d}$。
- `alibi_slopes` 对 4、8 个 head 返回几何级数，对 6、12 个 head 按原论文代码补齐。
- `alibi_bias` 返回 float32 张量，$j \le i$ 时取 $-m_h(i-j)$，$j > i$ 时取 $-\infty$。它可以直接作为浮点 `attn_mask` 传给 `F.scaled_dot_product_attention`。
- 长度 15 的偏置矩阵沿对角线截取的任意 $6\times 6$ 子块，等于长度 6 的偏置矩阵。
- `alibi_attention` 计算带 ALiBi 偏置的 causal 注意力，与 `F.scaled_dot_product_attention(q, k, v, attn_mask=alibi_bias(slopes, L))` 一致。改动未来位置的键和值不影响过去位置的输出。
