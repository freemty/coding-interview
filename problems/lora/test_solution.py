import copy

import torch
import torch.nn as nn

from solution import LoRALinear, apply_lora


def _make(d_in=24, d_out=16, r=4, alpha=8.0, seed=0):
    torch.manual_seed(seed)
    base = nn.Linear(d_in, d_out).double()
    w0, b0 = base.weight.detach().clone(), base.bias.detach().clone()
    return LoRALinear(base, r, alpha), w0, b0


def _randomize(lora, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        lora.lora_A.copy_(torch.randn(lora.lora_A.shape, generator=g, dtype=torch.float64))
        lora.lora_B.copy_(torch.randn(lora.lora_B.shape, generator=g, dtype=torch.float64))


def test_init_and_freeze():
    """B 初始化为零、A 非零，初始输出与原线性层一致，原权重和偏置被冻结"""
    lora, w0, b0 = _make()
    assert lora.lora_A.shape == (4, 24) and lora.lora_B.shape == (16, 4)
    assert torch.count_nonzero(lora.lora_B) == 0
    assert torch.count_nonzero(lora.lora_A) > 0
    assert lora.lora_A.requires_grad and lora.lora_B.requires_grad
    assert not lora.base.weight.requires_grad and not lora.base.bias.requires_grad
    assert abs(lora.scaling - 2.0) < 1e-12 and lora.merged is False
    x = torch.randn(3, 24, dtype=torch.float64)
    torch.testing.assert_close(lora(x), x @ w0.T + b0)


def test_forward_formula():
    """随机设置 A、B 后输出等于 x W0^T + b + (alpha / r) x A^T B^T，支持任意前导维度"""
    lora, w0, b0 = _make()
    _randomize(lora)
    x = torch.randn(2, 5, 24, dtype=torch.float64)
    A, B = lora.lora_A.detach(), lora.lora_B.detach()
    ref = x @ w0.T + b0 + 2.0 * (x @ A.T @ B.T)
    torch.testing.assert_close(lora(x), ref)
    torch.testing.assert_close(lora.delta_weight(), 2.0 * B @ A)


def test_merge_and_unmerge():
    """merge 后权重为 W0 + scaling * B A 且输出不变，unmerge 恢复 W0，重复调用不改变结果"""
    lora, w0, _ = _make()
    _randomize(lora)
    x = torch.randn(4, 24, dtype=torch.float64)
    y = lora(x).detach()
    delta = 2.0 * lora.lora_B.detach() @ lora.lora_A.detach()
    lora.merge()
    assert lora.merged is True
    torch.testing.assert_close(lora.base.weight.detach(), w0 + delta)
    torch.testing.assert_close(lora(x), y)
    lora.merge()
    torch.testing.assert_close(lora.base.weight.detach(), w0 + delta)
    torch.testing.assert_close(lora(x), y)
    lora.unmerge()
    assert lora.merged is False
    torch.testing.assert_close(lora.base.weight.detach(), w0)
    lora.unmerge()
    torch.testing.assert_close(lora.base.weight.detach(), w0)
    torch.testing.assert_close(lora(x), y)


class _Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        return self.mlp(self.norm(self.q_proj(x) + self.k_proj(x) + self.v_proj(x)))


def test_apply_lora():
    """apply_lora 只替换指定名字的线性层，可训练参数只剩 LoRA 参数且数量为 r(d_in + d_out) 之和"""
    torch.manual_seed(3)
    model = nn.ModuleDict({"layers": nn.ModuleList([_Block(12), _Block(12)])})
    ref = copy.deepcopy(model)
    out = apply_lora(model, ["q_proj", "v_proj"], r=2, alpha=4.0)
    assert out is model
    for blk in model["layers"]:
        assert isinstance(blk.q_proj, LoRALinear) and isinstance(blk.v_proj, LoRALinear)
        assert isinstance(blk.k_proj, nn.Linear) and not isinstance(blk.k_proj, LoRALinear)
        assert not any(isinstance(m, LoRALinear) for m in blk.mlp.modules())
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(("lora_A" in n) or ("lora_B" in n) for n in trainable)
    assert sum(p.numel() for p in trainable.values()) == 4 * 2 * (12 + 12)
    x = torch.randn(3, 12)
    for blk, rblk in zip(model["layers"], ref["layers"]):
        torch.testing.assert_close(blk(x), rblk(x))
