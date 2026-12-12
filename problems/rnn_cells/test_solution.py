import contextlib

import pytest
import torch
import torch.nn as nn

from solution import gru_cell, lstm_cell, lstm_forward, rnn_cell

B, I, H, T = 3, 5, 7, 6
BANNED = ("rnn_tanh_cell", "rnn_relu_cell", "lstm_cell", "gru_cell", "lstm", "gru", "rnn_tanh", "rnn_relu")


@contextlib.contextmanager
def no_builtin_rnn():
    """调用用户代码期间，内置循环单元的底层实现一律报错。"""

    def banned(*args, **kwargs):
        raise AssertionError("不能调用内置的循环单元实现")

    with pytest.MonkeyPatch.context() as mp:
        for mod in (torch, torch._VF):
            for name in BANNED:
                mp.setattr(mod, name, banned, raising=False)
        yield


def _params(m, suffix=""):
    return tuple(getattr(m, f"{n}{suffix}") for n in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"))


def _states(seed):
    torch.manual_seed(seed)
    x = torch.randn(B, I, dtype=torch.float64)
    h = torch.randn(B, H, dtype=torch.float64)
    c = torch.randn(B, H, dtype=torch.float64)
    return x, h, c


@pytest.mark.parametrize("nonlinearity", ["tanh", "relu"])
def test_rnn_cell_matches_nn(nonlinearity):
    """rnn_cell 与 nn.RNNCell 一致（tanh 和 relu 两种非线性）"""
    torch.manual_seed(1)
    ref = nn.RNNCell(I, H, nonlinearity=nonlinearity).double()
    x, h, _ = _states(1)
    expected = ref(x, h)
    with no_builtin_rnn():
        got = rnn_cell(x, h, *_params(ref), nonlinearity=nonlinearity)
    torch.testing.assert_close(got, expected)


def test_lstm_cell_matches_nn():
    """lstm_cell 与 nn.LSTMCell 一致，返回新的 (h, c)"""
    torch.manual_seed(2)
    ref = nn.LSTMCell(I, H).double()
    x, h, c = _states(2)
    eh, ec = ref(x, (h, c))
    with no_builtin_rnn():
        gh, gc = lstm_cell(x, (h, c), *_params(ref))
    torch.testing.assert_close(gh, eh)
    torch.testing.assert_close(gc, ec)


def test_gru_cell_matches_nn():
    """gru_cell 与 nn.GRUCell 一致（重置门只乘在隐状态部分，含偏置）"""
    torch.manual_seed(3)
    ref = nn.GRUCell(I, H).double()
    x, h, _ = _states(3)
    ref.bias_hh.data.add_(torch.randn(3 * H, dtype=torch.float64))
    expected = ref(x, h)
    with no_builtin_rnn():
        got = gru_cell(x, h, *_params(ref))
    torch.testing.assert_close(got, expected)


def test_lstm_forward_matches_stepwise_lstmcell():
    """lstm_forward 每一步输出、最终状态与逐步调用 nn.LSTMCell 一致"""
    torch.manual_seed(4)
    ref = nn.LSTMCell(I, H).double()
    xs = torch.randn(T, B, I, dtype=torch.float64)
    _, h0, c0 = _states(4)
    h, c, steps = h0, c0, []
    for t in range(T):
        h, c = ref(xs[t], (h, c))
        steps.append(h)
    with no_builtin_rnn():
        out, (hT, cT) = lstm_forward(xs, (h0, c0), *_params(ref))
    assert out.shape == (T, B, H)
    torch.testing.assert_close(out, torch.stack(steps))
    torch.testing.assert_close(hT, h)
    torch.testing.assert_close(cT, c)


def test_lstm_forward_matches_nn_lstm():
    """lstm_forward 的整段输出、最终状态与单层 nn.LSTM 一致"""
    torch.manual_seed(5)
    ref = nn.LSTM(I, H, num_layers=1).double()
    xs = torch.randn(T, B, I, dtype=torch.float64)
    _, h0, c0 = _states(5)
    e_out, (e_h, e_c) = ref(xs, (h0[None], c0[None]))
    with no_builtin_rnn():
        out, (hT, cT) = lstm_forward(xs, (h0, c0), *_params(ref, "_l0"))
    torch.testing.assert_close(out, e_out)
    torch.testing.assert_close(hT, e_h[0])
    torch.testing.assert_close(cT, e_c[0])
