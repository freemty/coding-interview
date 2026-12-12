import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    """单个专家前馈网络，已经给出，不需要修改。"""

    def __init__(self, d_model, d_hidden):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_model)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


def top_k_routing(router_logits, k):
    probs = router_logits.softmax(dim=-1)
    top_p, indices = probs.topk(k, dim=-1)
    weights = top_p / top_p.sum(dim=-1, keepdim=True)
    return probs, weights, indices


def load_balancing_loss(probs, indices, num_experts):
    N, k = indices.shape
    counts = torch.bincount(indices.reshape(-1), minlength=num_experts).to(probs.dtype)
    f = counts / (N * k)  # 分配比例
    P = probs.mean(dim=0)  # 平均路由概率
    return num_experts * (f * P).sum()


def compute_capacity(num_tokens, num_experts, k, capacity_factor):
    return math.ceil(k * num_tokens * capacity_factor / num_experts)


def expert_positions(indices, num_experts, capacity):
    N, k = indices.shape
    # 先按选择序号、再按 token 序号排队：转置成 (k, N) 后展平
    onehot = F.one_hot(indices.t().reshape(-1), num_experts)  # (k*N, E)
    pos_all = onehot.cumsum(dim=0) - 1  # 每个专家队列中的累计位置
    positions = (pos_all * onehot).sum(dim=-1).view(k, N).t().contiguous()
    keep = positions < capacity
    return positions, keep


class MoELayer(nn.Module):
    def __init__(self, d_model, d_hidden, num_experts, k=2, capacity_factor=None):
        super().__init__()
        self.num_experts = num_experts
        self.k = k
        self.capacity_factor = capacity_factor
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([Expert(d_model, d_hidden) for _ in range(num_experts)])

    def forward(self, x):
        B, T, D = x.shape
        xf = x.reshape(-1, D)
        N, E, k = xf.shape[0], self.num_experts, self.k

        probs, weights, indices = top_k_routing(self.router(xf), k)
        aux = load_balancing_loss(probs, indices, E)

        if self.capacity_factor is None:
            keep = torch.ones_like(indices, dtype=torch.bool)
        else:
            cap = compute_capacity(N, E, k, self.capacity_factor)
            _, keep = expert_positions(indices, E, cap)

        flat_expert = indices.reshape(-1)  # (N*k,)
        flat_weight = weights.reshape(-1)
        flat_token = torch.arange(N, device=x.device).repeat_interleave(k)
        kept = keep.reshape(-1).nonzero(as_tuple=True)[0]

        # 按专家编号排序，使同一专家的分配连续排列
        order = flat_expert[kept].argsort(stable=True)
        kept = kept[order]
        counts = torch.bincount(flat_expert[kept], minlength=E).tolist()
        tokens = flat_token[kept]
        x_grouped = xf[tokens]  # gather

        out = torch.zeros_like(xf)
        y_chunks = []
        for e, chunk in enumerate(x_grouped.split(counts)):
            if chunk.shape[0] > 0:
                y_chunks.append(self.experts[e](chunk))
        if y_chunks:
            y = torch.cat(y_chunks) * flat_weight[kept].unsqueeze(-1)
            out = out.index_add(0, tokens, y)  # scatter-add
        return out.view(B, T, D), aux


if __name__ == "__main__":
    torch.manual_seed(0)
    moe = MoELayer(d_model=16, d_hidden=32, num_experts=4, k=2, capacity_factor=1.25)
    y, aux = moe(torch.randn(2, 8, 16))
    print("输出形状:", y.shape, "辅助 loss:", aux.item())
