用 `nn.Module` 实现 Qwen3-MoE 的一个 decoder block。结构以 Hugging Face transformers 的 `Qwen3MoeDecoderLayer` 为准。

输入 $x$ 的形状为 $(B, T, d)$，$B$ 是批大小，$T$ 是序列长度，$d$ 是 `hidden_size`。block 由注意力和 MoE 前馈网络两个子层组成。每个子层的输入先经过 RMSNorm，子层输出再加回残差路径：

$$
\begin{aligned}
h &= x + \mathrm{Attn}\big(\mathrm{RMSNorm}_1(x)\big)\\
y &= h + \mathrm{MoE}\big(\mathrm{RMSNorm}_2(h)\big)
\end{aligned}
$$

其中 $\mathrm{RMSNorm}_1$ 是 `input_layernorm`，$\mathrm{RMSNorm}_2$ 是 `post_attention_layernorm`，$h$ 是注意力子层之后的残差流，$y$ 是 block 的输出。

**RMSNorm。** 沿最后一维归一化。设最后一维长度为 $n$，可学习权重 $w$ 的形状为 $(n,)$，初始化为全 1，$\epsilon$ 是 `eps`：

$$
\mathrm{RMSNorm}(u) = w \odot \frac{u}{\sqrt{\frac{1}{n}\sum_{i=1}^{n} u_i^2 + \epsilon}}
$$

**注意力。** 查询有 `num_heads` 个 head，键和值有 `num_kv_heads` 个 head，每个 head 的维度为 `head_dim`。`head_dim` 是独立的参数，`num_heads * head_dim` 可以不等于 `hidden_size`。注意力子层按以下顺序计算：

1. `q_proj`、`k_proj`、`v_proj` 把输入投影到 `num_heads * head_dim`、`num_kv_heads * head_dim`、`num_kv_heads * head_dim` 维。投影结果的最后一维按顺序切成若干段，每段长 `head_dim`，第 $j$ 段属于第 $j$ 个 head。
2. 查询的每个 head 各自经过 `q_norm`，键的每个 head 各自经过 `k_norm`。这两个 RMSNorm 都在长度为 `head_dim` 的向量上归一化，权重形状为 `(head_dim,)`，由所有 head 共用。值不做归一化。
3. 对归一化后的查询和键施加 RoPE（旋转位置编码），配对方式为前后两半配对。设 $D$ 为 `head_dim`，第 $i$ 对由第 $i$ 维和第 $i + D/2$ 维组成，$i = 0, \dots, D/2 - 1$。位置 $m$ 上的第 $i$ 对 $(a, b)$ 旋转角度 $m\theta_i$，其中 $\theta_i = \text{rope\_theta}^{-2i/D}$：

$$
a' = a\cos m\theta_i - b\sin m\theta_i,\qquad b' = b\cos m\theta_i + a\sin m\theta_i
$$

4. 计算带 causal mask 的 grouped-query attention。记 $n_{rep}$ 为 `num_heads // num_kv_heads`，第 $j$ 个查询 head 使用第 $\lfloor j / n_{rep} \rfloor$ 个键值 head。注意力分数的缩放系数为 $1/\sqrt{D}$，$D$ 是 `head_dim`。位置 $t$ 的查询只与位置 $0, \dots, t$ 的键计算注意力。
5. 所有查询 head 的输出按顺序拼接，经过 `o_proj` 投影回 `hidden_size` 维。

位置 $m$ 取自 `position_ids`，它的形状为 $(B, T)$，第 $b$ 行第 $t$ 列是第 $b$ 个序列第 $t$ 个 token 的位置。`position_ids` 为 `None` 时，每个序列的位置取 $0, 1, \dots, T-1$。

**MoE 前馈网络。** 把输入展平成 $N = B \cdot T$ 个 token，展平顺序与 `reshape(B * T, d)` 相同。MoE 层包含一个不带偏置的线性路由器 `gate` 和 $E$ 个专家，$E$ 是 `num_experts`（Qwen2-MoE 另有一个 shared expert，本题的结构不含它）。每个 token 的计算如下：

1. 路由器输出路由 logits $z \in \mathbb{R}^{E}$，对全部 $E$ 个 logit 做 softmax，得到路由概率 $p$。
2. 取概率最大的 $k$ 个专家 $e_1, \dots, e_k$，$k$ 是 `top_k`。组合权重 $w_j$ 等于 $p_{e_j}$。
3. `norm_topk_prob=True` 时，组合权重再除以 $\sum_{l=1}^{k} p_{e_l}$，使 $k$ 个权重之和为 1。`norm_topk_prob=False` 时保留原值。
4. token 的输出为 $\sum_{j=1}^{k} w_j\,\mathrm{Expert}_{e_j}(u)$，$u$ 是这个 token 的输入向量。

每个专家是不带偏置的 SwiGLU 前馈网络，$\sigma$ 是 sigmoid，$\odot$ 是逐元素乘法：

$$
\mathrm{Expert}(u) = W_{\text{down}}\Big(\mathrm{SiLU}(W_{\text{gate}}\,u)\odot W_{\text{up}}\,u\Big),\qquad \mathrm{SiLU}(s) = s\,\sigma(s)
$$

$W_{\text{gate}}$、$W_{\text{up}}$、$W_{\text{down}}$ 分别是专家的 `gate_proj`、`up_proj`、`down_proj` 的权重。MoE 层不设 capacity，不丢弃 token。

`Qwen3MoeSparseMoeBlock` 和 `Qwen3MoeDecoderLayer` 都返回两个张量。第一个是输出，形状为 $(B, T, d)$。第二个是 softmax 之前的路由 logits，形状为 $(B \cdot T, E)$，行的顺序与上面的展平顺序相同。

## 接口

```python
class Qwen3MoeRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6): ...
    # 属性 weight: nn.Parameter，形状 (dim,)，初始化为全 1
    def forward(self, x) -> torch.Tensor          # (..., dim) -> (..., dim)

class Qwen3MoeMLP(nn.Module):                     # 单个专家
    def __init__(self, hidden_size, intermediate_size): ...
    # 属性 gate_proj、up_proj: nn.Linear(hidden_size, intermediate_size, bias=False)
    #      down_proj: nn.Linear(intermediate_size, hidden_size, bias=False)
    def forward(self, x) -> torch.Tensor          # (..., hidden_size) -> (..., hidden_size)

class Qwen3MoeSparseMoeBlock(nn.Module):
    def __init__(self, hidden_size, moe_intermediate_size, num_experts, top_k, norm_topk_prob=True): ...
    # 属性 gate: nn.Linear(hidden_size, num_experts, bias=False)
    #      experts: nn.ModuleList，含 num_experts 个 Qwen3MoeMLP(hidden_size, moe_intermediate_size)
    def forward(self, x) -> tuple[torch.Tensor, torch.Tensor]
    # x: (B, T, hidden_size)；返回输出 (B, T, hidden_size) 和路由 logits (B * T, num_experts)

class Qwen3MoeAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, num_kv_heads, head_dim,
                 rope_theta=1000000.0, rms_norm_eps=1e-6): ...
    # 属性 q_proj: nn.Linear(hidden_size, num_heads * head_dim, bias=False)
    #      k_proj、v_proj: nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
    #      o_proj: nn.Linear(num_heads * head_dim, hidden_size, bias=False)
    #      q_norm、k_norm: Qwen3MoeRMSNorm(head_dim, eps=rms_norm_eps)
    def forward(self, x, position_ids=None) -> torch.Tensor
    # x: (B, T, hidden_size)；position_ids: LongTensor (B, T) 或 None；返回 (B, T, hidden_size)

class Qwen3MoeDecoderLayer(nn.Module):
    def __init__(self, hidden_size, num_attention_heads, num_key_value_heads, head_dim,
                 moe_intermediate_size, num_experts, num_experts_per_tok,
                 norm_topk_prob=True, rms_norm_eps=1e-6, rope_theta=1000000.0): ...
    # 属性 input_layernorm、post_attention_layernorm: Qwen3MoeRMSNorm(hidden_size, eps=rms_norm_eps)
    #      self_attn: Qwen3MoeAttention(hidden_size, num_attention_heads, num_key_value_heads,
    #                                   head_dim, rope_theta, rms_norm_eps)
    #      mlp: Qwen3MoeSparseMoeBlock(hidden_size, moe_intermediate_size, num_experts,
    #                                  num_experts_per_tok, norm_topk_prob)
    def forward(self, x, position_ids=None) -> tuple[torch.Tensor, torch.Tensor]
    # 返回输出 (B, T, hidden_size) 和 mlp 的路由 logits (B * T, num_experts)
```

单测用关键字参数调用各构造函数。

## 要求

- 子模块的名称、类型和权重形状与接口一致，所有线性层都不带 bias。`Qwen3MoeDecoderLayer` 的参数名集合恰好是接口列出的这些权重，没有其他参数。所有 RMSNorm 的权重初始化为全 1。
- `Qwen3MoeRMSNorm` 与 `nn.RMSNorm(dim, eps=eps)` 的输出一致，输入可以有任意多个前导维度。$\epsilon$ 加在均方值上，再开平方根。
- `Qwen3MoeMLP` 的输出等于 `down_proj(F.silu(gate_proj(x)) * up_proj(x))`。
- `Qwen3MoeSparseMoeBlock` 的输出和路由 logits 与逐 token 计算的参考实现一致。单测覆盖 `top_k` 与 `norm_topk_prob` 的四种组合：(2, True)、(2, False)、(1, False)、(3, True)。
- 每个专家只计算路由到它的 token。单测在每个专家模块上注册 forward hook，统计它收到的输入行数之和，要求等于选中该专家的 token 数，所有专家的行数之和等于 $N \cdot k$。改动没有被任何 token 选中的专家的权重，输出不变。
- `Qwen3MoeAttention` 的输出与参考实现一致，`num_heads`、`num_kv_heads` 取 (4, 2)、(4, 1)、(4, 4)，`head_dim=12`，`hidden_size=32`。`position_ids` 省略和显式给出两种情况都要正确，显式给出的位置可以不从 0 开始、可以不连续，两个序列的位置可以不同。
- `rope_theta` 的默认值为 1000000，`rms_norm_eps` 的默认值为 1e-6。
- `q_proj` 的权重乘以 5、`k_proj` 的权重乘以 0.5 之后，注意力输出不变（容差 rtol=1e-3、atol=1e-4）。`v_proj` 的权重乘以 3 之后，注意力输出变为原来的 3 倍。
- 所有位置编号同时加上同一个常数，block 的输出和路由 logits 不变。`position_ids=None` 的结果等于传入 $0, \dots, T-1$ 的结果。位置编号的间隔从 1 改为 3 之后，除第一个位置以外的输出发生变化。
- `Qwen3MoeDecoderLayer` 的输出和路由 logits 与参考实现一致，`num_attention_heads`、`num_key_value_heads`、`norm_topk_prob` 取 (4, 2, True)、(4, 4, False)、(4, 1, True)。
- 改动第 $t$ 个及之后的 token，不影响第 $t$ 个之前位置的输出和路由 logits。
- `o_proj` 和所有专家的 `down_proj` 的权重置零时，block 的输出严格等于输入。
- 单测在 float32 下进行，默认容差为 rtol=1e-4、atol=1e-5。
