import math

import pytest
import torch

from solution import MoELayer, compute_capacity, expert_positions, load_balancing_loss, top_k_routing


def _ref_positions(indices, E, cap):
    N, k = indices.shape
    fill = [0] * E
    pos = torch.zeros(N, k, dtype=torch.long)
    for j in range(k):
        for t in range(N):
            e = int(indices[t, j])
            pos[t, j] = fill[e]
            fill[e] += 1
    return pos, pos < cap


def _ref_moe(moe, x, k, capacity_factor):
    xf = x.reshape(-1, x.shape[-1])
    N, E = xf.shape[0], len(moe.experts)
    probs = moe.router(xf).softmax(-1)
    top_p, idx = probs.topk(k, dim=-1)
    w = top_p / top_p.sum(-1, keepdim=True)
    if capacity_factor is None:
        keep = torch.ones(N, k, dtype=torch.bool)
    else:
        _, keep = _ref_positions(idx, E, math.ceil(k * N * capacity_factor / E))
    out = torch.zeros_like(xf)
    for t in range(N):
        for j in range(k):
            if keep[t, j]:
                out[t] += w[t, j] * moe.experts[int(idx[t, j])](xf[t : t + 1])[0]
    return out.view_as(x), keep


def test_top_k_routing():
    """top-k 选择概率最大的专家，组合权重和为 1，且等于只在选中 logit 上做 softmax"""
    torch.manual_seed(0)
    logits = torch.randn(10, 6, dtype=torch.float64)
    probs, w, idx = top_k_routing(logits, 2)
    torch.testing.assert_close(probs, logits.softmax(-1))
    assert idx.shape == (10, 2) and idx.dtype == torch.long
    assert torch.equal(idx, logits.topk(2, dim=-1).indices)
    torch.testing.assert_close(w.sum(-1), torch.ones(10, dtype=torch.float64))
    torch.testing.assert_close(w, logits.gather(-1, idx).softmax(-1))


def test_load_balancing_loss():
    """辅助 loss 等于 E * sum f_i P_i，均匀路由为 1，集中路由更大"""
    E = 4
    probs = torch.full((8, E), 1.0 / E, dtype=torch.float64)
    idx = torch.arange(8).remainder(E).view(8, 1)
    torch.testing.assert_close(load_balancing_loss(probs, idx, E), torch.tensor(1.0, dtype=torch.float64))

    torch.manual_seed(1)
    probs = torch.randn(12, E, dtype=torch.float64).softmax(-1)
    idx = probs.topk(2, dim=-1).indices
    f = torch.bincount(idx.flatten(), minlength=E).double() / (12 * 2)
    loss = load_balancing_loss(probs, idx, E)
    torch.testing.assert_close(loss, E * (f * probs.mean(0)).sum())

    skew = torch.zeros(8, E, dtype=torch.float64)
    skew[:, 0] = 0.9
    skew[:, 1:] = 0.1 / 3
    assert load_balancing_loss(skew, torch.zeros(8, 1, dtype=torch.long), E) > 3.0


@pytest.mark.parametrize("N, E, k, cf, expected", [(16, 4, 1, 1.0, 4), (16, 4, 2, 1.25, 10), (10, 3, 2, 1.0, 7), (7, 8, 1, 2.0, 2)])
def test_compute_capacity(N, E, k, cf, expected):
    """capacity 等于 ceil(k * N * capacity_factor / E)"""
    assert compute_capacity(N, E, k, cf) == expected


def test_expert_positions_priority():
    """专家内排队位置先按选择序号、再按 token 序号，超出 capacity 的分配被丢弃"""
    idx = torch.tensor([[0, 1], [0, 2], [0, 1], [1, 0]])
    pos, keep = expert_positions(idx, 3, 2)
    assert torch.equal(pos, torch.tensor([[0, 1], [1, 0], [2, 2], [0, 3]]))
    assert torch.equal(keep, torch.tensor([[True, True], [True, True], [False, False], [True, False]]))

    torch.manual_seed(2)
    idx = torch.randint(0, 5, (30, 2))
    pos, keep = expert_positions(idx, 5, 7)
    ref_pos, ref_keep = _ref_positions(idx, 5, 7)
    assert torch.equal(pos, ref_pos) and torch.equal(keep, ref_keep)
    kept_per_expert = torch.bincount(idx[keep], minlength=5)
    assert kept_per_expert.max() <= 7


@pytest.mark.parametrize("k", [1, 2])
def test_forward_no_capacity_matches_dense(k):
    """不设 capacity 时输出等于逐 token 计算的专家输出加权和"""
    torch.manual_seed(3)
    moe = MoELayer(8, 16, num_experts=4, k=k).double()
    x = torch.randn(2, 6, 8, dtype=torch.float64)
    y, _ = moe(x)
    ref, _ = _ref_moe(moe, x, k, None)
    torch.testing.assert_close(y, ref)


def test_forward_with_capacity_drops_tokens():
    """设 capacity 时被丢弃的分配不计入输出，与逐 token 参考实现一致"""
    torch.manual_seed(4)
    moe = MoELayer(8, 16, num_experts=4, k=2, capacity_factor=0.75).double()
    x = torch.randn(3, 8, 8, dtype=torch.float64)
    y, _ = moe(x)
    ref, keep = _ref_moe(moe, x, 2, 0.75)
    assert not keep.all(), "该用例应当发生丢弃"
    torch.testing.assert_close(y, ref)


def test_all_tokens_same_expert():
    """所有 token 都选专家 0 且 k=1 时，只有前 capacity 个 token 输出非零"""
    torch.manual_seed(5)
    moe = MoELayer(8, 16, num_experts=4, k=1, capacity_factor=1.0).double()
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.weight[0, 0] = 50.0
    x = torch.randn(1, 16, 8, dtype=torch.float64)
    x[..., 0] = x[..., 0].abs() + 1.0
    y, _ = moe(x)
    y = y.view(16, 8)
    cap = 4
    assert (y[:cap].abs().sum(-1) > 0).all()
    torch.testing.assert_close(y[cap:], torch.zeros(16 - cap, 8, dtype=torch.float64))
    torch.testing.assert_close(y[:cap], moe.experts[0](x.view(16, 8)[:cap]))


def test_each_expert_called_once_with_grouped_tokens():
    """每个专家在一次前向中只调用一次，输入行数等于它保留的分配数"""
    torch.manual_seed(6)
    moe = MoELayer(8, 16, num_experts=4, k=2, capacity_factor=1.0)
    x = torch.randn(2, 12, 8)
    calls = {e: [] for e in range(4)}
    for e, ex in enumerate(moe.experts):
        ex.register_forward_hook(lambda m, inp, out, e=e: calls[e].append(inp[0].shape[0]))
    moe(x)
    with torch.no_grad():
        _, _, idx = top_k_routing(moe.router(x.view(-1, 8)), 2)
    _, keep = _ref_positions(idx, 4, compute_capacity(24, 4, 2, 1.0))
    expected = torch.bincount(idx[keep], minlength=4).tolist()
    for e in range(4):
        rows = [r for r in calls[e] if r > 0]
        if expected[e] > 0:
            assert rows == [expected[e]], f"专家 {e} 的调用记录 {calls[e]}，期望一次 {expected[e]} 行"
        else:
            assert rows == []


def test_aux_loss_matches_routing():
    """返回的辅助 loss 是标量，等于本次路由结果上的负载均衡 loss"""
    torch.manual_seed(7)
    moe = MoELayer(8, 16, num_experts=4, k=2, capacity_factor=1.5).double()
    x = torch.randn(2, 10, 8, dtype=torch.float64)
    _, aux = moe(x)
    with torch.no_grad():
        probs, _, idx = top_k_routing(moe.router(x.view(-1, 8)), 2)
    torch.testing.assert_close(aux, load_balancing_loss(probs, idx, 4))
    assert aux.dim() == 0
