用 `nn.Module` 实现 GPT-2 结构的 decoder block。一个 block 包含带 causal mask 的多头自注意力和前馈网络两个子层，采用 Pre-LN 残差结构，即 LayerNorm 放在子层的输入端，残差路径上不经过 LayerNorm：

$$
\begin{aligned}
h &= x + \mathrm{Attn}\big(\mathrm{LN}_1(x)\big)\\
y &= h + \mathrm{MLP}\big(\mathrm{LN}_2(h)\big)
\end{aligned}
$$

前馈网络把 $d$ 维升到 $d_{ff}$ 维（默认 $d_{ff}=4d$），经过 tanh 近似的 GELU，再降回 $d$ 维：

$$
\mathrm{MLP}(x) = W_2\,\mathrm{GELU}_{\tanh}(W_1 x + b_1) + b_2
$$

注意力子层中，$q$、$k$、$v$ 由 $d \to 3d$ 的线性层 `c_attn` 一次算出，输出的前 $d$ 维是 $q$，中间 $d$ 维是 $k$，最后 $d$ 维是 $v$。每个 head 计算带 causal mask 的 scaled dot-product attention，合并 head 后经过输出投影 `c_proj`。head 的划分与多头注意力相同：$d$ 维按顺序切成 $H$ 段，第 $h$ 段属于第 $h$ 个 head。

## 接口

```python
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads): ...
    # 属性 c_attn: nn.Linear(d_model, 3 * d_model)；c_proj: nn.Linear(d_model, d_model)
    def forward(self, x) -> torch.Tensor          # (B, T, d_model) -> (B, T, d_model)

class MLP(nn.Module):
    def __init__(self, d_model, d_ff): ...
    # 属性 c_fc: nn.Linear(d_model, d_ff)；c_proj: nn.Linear(d_ff, d_model)
    def forward(self, x) -> torch.Tensor          # (..., d_model) -> (..., d_model)

class GPTBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff=None): ...
    # 属性 ln_1、ln_2: nn.LayerNorm(d_model)；attn: CausalSelfAttention；mlp: MLP
    def forward(self, x) -> torch.Tensor          # (B, T, d_model) -> (B, T, d_model)
```

## 要求

- 子模块的名称和形状与接口一致，`d_ff` 为 `None` 时取 `4 * d_model`。
- 单测把权重拷贝到 `nn.TransformerEncoderLayer(norm_first=True, dropout=0.0, activation=tanh 近似的 GELU)`，并传入 causal mask，要求输出一致。`c_attn` 的权重对应它的 `in_proj_weight`。
- `MLP` 的输出等于 `c_proj(F.gelu(c_fc(x), approximate="tanh"))`。
- 两个子层的 `c_proj` 的权重和偏置全部置 0 时，block 的输出严格等于输入。
- 改动第 $t$ 个及之后的 token，不影响第 $t$ 个之前位置的输出。
