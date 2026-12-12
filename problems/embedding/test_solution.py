import ast
import inspect

import pytest
import torch
import torch.nn.functional as F

import solution
from solution import Embedding, embedding


def _data(idx_shape, V=12, D=5, seed=0, dtype=torch.float64):
    torch.manual_seed(seed)
    weight = torch.randn(V, D, dtype=dtype)
    indices = torch.randint(0, V, idx_shape)
    return indices, weight


@pytest.mark.parametrize("idx_shape", [(7,), (3, 4), (2, 3, 5)])
def test_forward_matches_f_embedding(idx_shape):
    """查表结果与 F.embedding 一致（一维、二维、三维索引）"""
    indices, weight = _data(idx_shape, dtype=torch.float32)
    out = embedding(indices, weight)
    assert out.shape == idx_shape + (weight.shape[1],)
    torch.testing.assert_close(out, F.embedding(indices, weight))


def test_module():
    """Embedding 模块：weight 是 (V, D) 参数，padding 行初始化为 0，输出与 F.embedding 一致"""
    torch.manual_seed(3)
    m = Embedding(20, 8, padding_idx=0)
    assert isinstance(m, torch.nn.Module)
    assert isinstance(m.weight, torch.nn.Parameter) and m.weight.shape == (20, 8)
    assert torch.equal(m.weight[0].detach(), torch.zeros(8))
    assert m.weight[1:].detach().std() > 0.5
    indices = torch.tensor([[0, 3, 3, 19], [5, 0, 7, 3]])
    torch.testing.assert_close(m(indices), F.embedding(indices, m.weight, padding_idx=0))


def test_no_builtin_embedding():
    """不调用 F.embedding、nn.Embedding、F.embedding_bag 等内置嵌入函数"""
    tree = ast.parse(inspect.getsource(solution))
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            names |= {a.name for a in n.names}
    banned = {"embedding", "Embedding", "embedding_bag", "EmbeddingBag"}
    assert not names & banned, f"调用了内置嵌入函数: {names & banned}"
