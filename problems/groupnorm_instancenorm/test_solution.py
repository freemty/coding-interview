import ast
import inspect

import pytest
import torch
import torch.nn as nn

import solution
from solution import GroupNorm, InstanceNorm

BUILTIN_NORM_MODULES = {
    "torch.nn.modules.normalization",
    "torch.nn.modules.batchnorm",
    "torch.nn.modules.instancenorm",
}


def _make(shape, dtype=torch.float64, seed=0):
    torch.manual_seed(seed)
    C = shape[1]
    x = torch.randn(*shape, dtype=dtype) * 3 + 1
    w = torch.randn(C, dtype=dtype)
    b = torch.randn(C, dtype=dtype)
    return x, w, b


def _load(modules, w, b, dtype):
    """把各模块转为 dtype，并把 weight、bias 都设为 w、b。"""
    out = []
    for m in modules:
        m = m.to(dtype)
        with torch.no_grad():
            m.weight.copy_(w)
            m.bias.copy_(b)
        out.append(m)
    return out


@pytest.mark.parametrize("make", [lambda: GroupNorm(3, 6), lambda: InstanceNorm(6)], ids=["GroupNorm", "InstanceNorm"])
def test_parameters(make):
    """GroupNorm 和 InstanceNorm 是 nn.Module，参数为 weight（初始全 1）和 bias（初始全 0），形状都是 (num_channels,)"""
    m = make()
    assert isinstance(m, nn.Module)
    params = dict(m.named_parameters())
    assert set(params) == {"weight", "bias"}, f"参数应为 weight 和 bias，实际为 {sorted(params)}"
    for name, init in [("weight", torch.ones(6)), ("bias", torch.zeros(6))]:
        p = params[name]
        assert isinstance(p, nn.Parameter) and p.requires_grad
        assert p.shape == (6,) and p.dtype == torch.float32
        torch.testing.assert_close(p.detach(), init, msg=f"{name} 初始值不对")


def test_groups_must_divide_channels():
    """通道数不能被组数整除时，GroupNorm 在构造时抛出 ValueError"""
    with pytest.raises(ValueError):
        GroupNorm(4, 6)


@pytest.mark.parametrize(
    "shape,groups",
    [((2, 6, 4, 4), 3), ((3, 8, 5), 4), ((2, 4, 3, 3), 1), ((2, 4, 3, 3), 4), ((2, 6, 2, 3, 2), 2), ((4, 6), 3)],
)
def test_groupnorm_forward_matches_nn_groupnorm(shape, groups):
    """复制相同 weight、bias 后 GroupNorm 输出与 nn.GroupNorm 一致（0 到 3 个空间维，组数取 1、C 和中间值）"""
    x, w, b = _make(shape, torch.float32)
    C = shape[1]
    mine, ref = _load([GroupNorm(groups, C, eps=1e-5), nn.GroupNorm(groups, C, eps=1e-5)], w, b, torch.float32)
    out = mine(x)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, ref(x), rtol=1e-4, atol=1e-5)


def test_eps_inside_sqrt():
    """eps 加在方差上、位于根号内部，默认值为 1e-5；eps 取 0.5 和取默认值时输出与 nn.GroupNorm、nn.InstanceNorm2d 一致"""
    x, w, b = _make((2, 6, 3, 3), seed=4)
    mine, ref = _load([GroupNorm(3, 6, eps=0.5), nn.GroupNorm(3, 6, eps=0.5)], w, b, torch.float64)
    torch.testing.assert_close(mine(x), ref(x))
    x_small = x * 1e-3
    mine_d, ref_d = _load([GroupNorm(3, 6), nn.GroupNorm(3, 6, eps=1e-5)], w, b, torch.float64)
    torch.testing.assert_close(mine_d(x_small), ref_d(x_small))
    mine_i, ref_i = _load([InstanceNorm(6), nn.InstanceNorm2d(6, eps=1e-5, affine=True)], w, b, torch.float64)
    torch.testing.assert_close(mine_i(x_small), ref_i(x_small))


@pytest.mark.parametrize(
    "shape,ref_cls",
    [((3, 4, 7), nn.InstanceNorm1d), ((2, 3, 5, 4), nn.InstanceNorm2d), ((2, 3, 3, 4, 2), nn.InstanceNorm3d)],
    ids=["1d", "2d", "3d"],
)
def test_instancenorm_matches_nn_instancenorm(shape, ref_cls):
    """复制相同 weight、bias 后 InstanceNorm 输出与 nn.InstanceNorm1d、2d、3d（affine=True）一致"""
    x, w, b = _make(shape, torch.float32, seed=3)
    C = shape[1]
    mine, ref = _load([InstanceNorm(C, eps=1e-5), ref_cls(C, eps=1e-5, affine=True)], w, b, torch.float32)
    out = mine(x)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, ref(x), rtol=1e-4, atol=1e-5)


def test_no_builtin_norm():
    """不调用 group_norm、instance_norm、batch_norm、layer_norm 的内置函数，不使用对应的 nn 模块，也不继承内置归一化模块"""
    tree = ast.parse(inspect.getsource(solution))
    defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} - defined
    names |= {a.name.split(".")[-1] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    banned = {
        "group_norm", "native_group_norm", "GroupNorm",
        "instance_norm", "InstanceNorm1d", "InstanceNorm2d", "InstanceNorm3d",
        "batch_norm", "native_batch_norm", "BatchNorm1d", "BatchNorm2d", "BatchNorm3d",
        "layer_norm", "native_layer_norm", "LayerNorm",
    }
    assert not names & banned, f"调用了内置实现：{sorted(names & banned)}"
    for cls in (GroupNorm, InstanceNorm):
        inherited = [k.__qualname__ for k in cls.__mro__ if k.__module__ in BUILTIN_NORM_MODULES]
        assert not inherited, f"{cls.__name__} 继承了内置归一化模块：{inherited}"
