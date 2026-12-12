用 `nn.Module` 实现 grouped-query attention（GQA）。它包含 multi-query attention（MQA）和普通多头注意力两个特例。

查询有 $H$ 个 head，键和值只有 $H_{kv}$ 个 head，$H_{kv}$ 整除 $H$。记 $n_{rep} = H/H_{kv}$。每 $n_{rep}$ 个连续的查询 head 组成一组，共用同一个 KV head：第 $h$ 个查询 head 使用第 $\lfloor h / n_{rep} \rfloor$ 个 KV head。$H_{kv}=1$ 时称为 MQA，所有查询 head 共用一组键和值。$H_{kv}=H$ 时退化为普通多头注意力。

每个 head 的维度为 $D_h = d/H$。投影结果的最后一维按顺序切成若干段，每段长 $D_h$，第 $h$ 段属于第 $h$ 个 head。每个查询 head 与对应的 KV head 计算 scaled dot-product attention，缩放系数为 $1/\sqrt{D_h}$。$H$ 个 head 的输出按顺序拼接后经过输出投影 `o_proj`。

`repeat_kv` 把形状 $(B, H_{kv}, T, D_h)$ 的键或值在 head 维上扩展成 $(B, H_{kv} n_{rep}, T, D_h)$，使第 $h$ 个 head 等于输入的第 $\lfloor h / n_{rep} \rfloor$ 个 head。

## 接口

```python
def repeat_kv(x, n_rep) -> torch.Tensor     # (B, H_kv, T, Dh) -> (B, H_kv * n_rep, T, Dh)

class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads): ...
    # 属性 head_dim = d_model // n_heads
    #      q_proj: nn.Linear(d_model, n_heads * head_dim, bias=False)
    #      k_proj、v_proj: nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
    #      o_proj: nn.Linear(n_heads * head_dim, d_model, bias=False)
    #      n_heads、n_kv_heads 保存为同名属性
    def forward(self, x, is_causal=True) -> torch.Tensor   # (B, T, d_model) -> (B, T, d_model)
```

## 要求

- 四个投影层的形状与接口一致，都不带 bias，模块没有其他参数。
- `n_heads` 不能被 `n_kv_heads` 整除时，构造函数抛出 `AssertionError`。
- `repeat_kv(x, n_rep)` 的输出与 `torch.repeat_interleave(x, n_rep, dim=1)` 一致。
- 输出与 `F.scaled_dot_product_attention(q, k, v, is_causal=..., enable_gqa=True)` 加上输出投影的结果一致，causal 和非 causal 都要正确。
- `n_kv_heads=1` 时，结果与把单个 KV head 扩展到所有查询 head 的计算一致。
- `n_kv_heads == n_heads` 时，结果与带上三角 mask 的 `nn.MultiheadAttention(bias=False)` 一致。
- `is_causal=True` 时，改动第 $t$ 个及之后的 token 不影响第 $t$ 个之前位置的输出。
