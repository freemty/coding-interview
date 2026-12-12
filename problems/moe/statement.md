实现一个稀疏 Mixture of Experts（MoE）前馈层，包括 top-k 路由、负载均衡辅助 loss、capacity 和 token 丢弃。

MoE 层包含一个不带偏置的线性路由器和 $E$ 个专家。每个专家是 `Linear(d_model, d_hidden)`、GELU、`Linear(d_hidden, d_model)` 组成的前馈网络。输入展平成 $N$ 个 token，$N$ 等于批大小乘以序列长度，每个 token 选择 $k$ 个专家。

**路由。** 路由器输出的 logit 经 softmax 得到路由概率 $p\in\mathbb{R}^{N\times E}$。每个 token 取概率最大的 $k$ 个专家 $e_{t,1},\dots,e_{t,k}$（按概率降序），组合权重为

$$
w_{t,j} = \frac{p_{t,e_{t,j}}}{\sum_{l=1}^{k} p_{t,e_{t,l}}}
$$

**负载均衡辅助 loss。** 采用 Switch Transformer 的定义：

$$
L_{\mathrm{aux}} = E\sum_{i=1}^{E} f_i\,P_i
$$

其中 $f_i$ 是全部 $N\cdot k$ 次专家分配中分给专家 $i$ 的比例（由离散选择得到），$P_i = \frac{1}{N}\sum_t p_{t,i}$ 是专家 $i$ 的平均路由概率。

**capacity 和丢弃。** 每个专家最多接收

$$
C = \Big\lceil \frac{k\cdot N\cdot \mathrm{capacity\_factor}}{E} \Big\rceil
$$

次分配。分配的优先级先按选择序号、再按 token 序号：所有 token 的第 1 选择按 token 顺序排在最前，之后是所有 token 的第 2 选择，依此类推。一次分配在其专家队列中的位置（从 0 开始）等于按这一顺序排在它之前、且分给同一专家的分配数。位置小于 $C$ 的分配保留，其余丢弃。

**输出。** token $t$ 的输出为 $\sum_j w_{t,j}\,\mathrm{Expert}_{e_{t,j}}(x_t)$，求和只包含保留的分配，组合权重不因丢弃而重新归一化。所有分配都被丢弃的 token 输出全零。`capacity_factor` 为 `None` 时不丢弃任何分配。

## 接口

```python
def top_k_routing(router_logits, k) -> tuple[Tensor, Tensor, Tensor]
# router_logits: (N, E)；返回 probs (N, E)、weights (N, k)、indices (N, k, int64)

def load_balancing_loss(probs, indices, num_experts) -> Tensor  # 标量

def compute_capacity(num_tokens, num_experts, k, capacity_factor) -> int

def expert_positions(indices, num_experts, capacity) -> tuple[Tensor, Tensor]
# indices: (N, k)；返回 positions (N, k, int64) 和 keep (N, k, bool)

class MoELayer(nn.Module):
    def __init__(self, d_model, d_hidden, num_experts, k=2, capacity_factor=None): ...
    # 属性：self.router = nn.Linear(d_model, num_experts, bias=False)
    #       self.experts: nn.ModuleList，含 num_experts 个专家
    def forward(self, x) -> tuple[Tensor, Tensor]
    # x: (B, T, d_model)；返回输出 (B, T, d_model) 和标量辅助 loss
```

## 要求

- `top_k_routing`：`probs` 是完整 softmax，`indices` 是概率最大的 $k$ 个专家（按概率降序），`weights` 每行和为 1，且等于只在选中的 $k$ 个 logit 上做 softmax 的结果。
- `load_balancing_loss`：数值等于上面的公式，均匀路由时为 1，集中路由时大于 1。
- `compute_capacity`：按上面的公式向上取整。
- `expert_positions`：位置和保留标记符合上述优先级，每个专家保留的分配数不超过 capacity。
- `MoELayer` 不设 capacity 时，输出等于逐 token 计算的专家输出加权和（$k=1$ 和 $k=2$）。
- `MoELayer` 设 capacity 时，输出与逐 token 计算、跳过被丢弃分配的结果一致。所有 token 都选同一专家且 $k=1$ 时，只有前 $C$ 个 token 的输出非零。
- 按专家分组计算：一次前向中，每个分到 token 的专家只被调用一次，输入行数等于它保留的分配数。
- 返回的辅助 loss 是标量，等于 `load_balancing_loss` 作用于本次路由的结果。
