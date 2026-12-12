import torch
import torch.nn as nn
import torch.nn.functional as F


class Qwen3MoeRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(dtype)


def rope_cos_sin(head_dim, position_ids, base=1000000.0):
    """position_ids: (B, T) -> cos、sin，形状都是 (B, T, head_dim)。前后两半重复同一组角度。"""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=position_ids.device) / head_dim))
    freqs = position_ids[..., None].float() * inv_freq  # (B, T, head_dim // 2)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x, cos, sin):
    """x: (B, H, T, Dh)，cos、sin: (B, T, Dh)。"""
    cos, sin = cos[:, None].to(x.dtype), sin[:, None].to(x.dtype)
    return x * cos + rotate_half(x) * sin


class Qwen3MoeAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, num_kv_heads, head_dim, rope_theta=1000000.0, rms_norm_eps=1e-6):
        super().__init__()
        assert num_heads % num_kv_heads == 0
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.q_norm = Qwen3MoeRMSNorm(head_dim, rms_norm_eps)
        self.k_norm = Qwen3MoeRMSNorm(head_dim, rms_norm_eps)

    def forward(self, x, position_ids=None):
        B, T, _ = x.shape
        if position_ids is None:
            position_ids = torch.arange(T, device=x.device).expand(B, T)
        # 先按 head 拆分，在每个 head 的 head_dim 上做 RMSNorm，再转成 (B, H, T, Dh)
        q = self.q_norm(self.q_proj(x).view(B, T, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = rope_cos_sin(self.head_dim, position_ids, self.rope_theta)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        n_rep = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(n_rep, dim=1)
        v = v.repeat_interleave(n_rep, dim=1)
        scores = q @ k.transpose(-2, -1) * self.head_dim**-0.5
        future = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
        scores = scores.masked_fill(future, float("-inf"))
        attn = scores.float().softmax(dim=-1).to(q.dtype)
        out = (attn @ v).transpose(1, 2).reshape(B, T, self.num_heads * self.head_dim)
        return self.o_proj(out)


class Qwen3MoeMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3MoeSparseMoeBlock(nn.Module):
    def __init__(self, hidden_size, moe_intermediate_size, num_experts, top_k, norm_topk_prob=True):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm_topk_prob = norm_topk_prob
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = nn.ModuleList(Qwen3MoeMLP(hidden_size, moe_intermediate_size) for _ in range(num_experts))

    def forward(self, x):
        B, T, H = x.shape
        h = x.reshape(-1, H)  # (N, H)
        router_logits = self.gate(h)  # (N, E)
        probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        weights, idx = torch.topk(probs, self.top_k, dim=-1)  # (N, k)
        if self.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        weights = weights.to(h.dtype)
        out = torch.zeros_like(h)
        for e in range(self.num_experts):
            tok, slot = torch.where(idx == e)
            if tok.numel() == 0:
                continue
            y = self.experts[e](h[tok]) * weights[tok, slot, None]
            out = out.index_add(0, tok, y)
        return out.view(B, T, H), router_logits


class Qwen3MoeDecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        moe_intermediate_size,
        num_experts,
        num_experts_per_tok,
        norm_topk_prob=True,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
    ):
        super().__init__()
        self.input_layernorm = Qwen3MoeRMSNorm(hidden_size, rms_norm_eps)
        self.self_attn = Qwen3MoeAttention(
            hidden_size, num_attention_heads, num_key_value_heads, head_dim, rope_theta, rms_norm_eps
        )
        self.post_attention_layernorm = Qwen3MoeRMSNorm(hidden_size, rms_norm_eps)
        self.mlp = Qwen3MoeSparseMoeBlock(
            hidden_size, moe_intermediate_size, num_experts, num_experts_per_tok, norm_topk_prob
        )

    def forward(self, x, position_ids=None):
        h = x + self.self_attn(self.input_layernorm(x), position_ids)
        moe_out, router_logits = self.mlp(self.post_attention_layernorm(h))
        return h + moe_out, router_logits


if __name__ == "__main__":
    torch.manual_seed(0)
    layer = Qwen3MoeDecoderLayer(64, 4, 2, 32, 32, 8, 2)
    x = torch.randn(2, 10, 64)
    y, logits = layer(x)
    print(y.shape, logits.shape)
