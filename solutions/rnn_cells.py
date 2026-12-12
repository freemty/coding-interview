import torch


def rnn_cell(x, h, w_ih, w_hh, b_ih, b_hh, nonlinearity="tanh"):
    pre = x @ w_ih.T + b_ih + h @ w_hh.T + b_hh
    if nonlinearity == "tanh":
        return torch.tanh(pre)
    if nonlinearity == "relu":
        return torch.relu(pre)
    raise ValueError(f"未知的非线性函数 {nonlinearity}")


def lstm_cell(x, state, w_ih, w_hh, b_ih, b_hh):
    h, c = state
    z = x @ w_ih.T + b_ih + h @ w_hh.T + b_hh
    zi, zf, zg, zo = z.chunk(4, dim=-1)
    i, f, g, o = torch.sigmoid(zi), torch.sigmoid(zf), torch.tanh(zg), torch.sigmoid(zo)
    c_new = f * c + i * g
    h_new = o * torch.tanh(c_new)
    return h_new, c_new


def gru_cell(x, h, w_ih, w_hh, b_ih, b_hh):
    a_r, a_z, a_n = (x @ w_ih.T + b_ih).chunk(3, dim=-1)
    b_r, b_z, b_n = (h @ w_hh.T + b_hh).chunk(3, dim=-1)
    r = torch.sigmoid(a_r + b_r)
    z = torch.sigmoid(a_z + b_z)
    n = torch.tanh(a_n + r * b_n)
    return (1 - z) * n + z * h


def lstm_forward(xs, state, w_ih, w_hh, b_ih, b_hh):
    h, c = state
    outputs = []
    for t in range(xs.shape[0]):
        h, c = lstm_cell(xs[t], (h, c), w_ih, w_hh, b_ih, b_hh)
        outputs.append(h)
    return torch.stack(outputs), (h, c)


if __name__ == "__main__":
    torch.manual_seed(0)
    cell = torch.nn.LSTMCell(8, 16)
    xs = torch.randn(5, 4, 8)
    h0, c0 = torch.zeros(4, 16), torch.zeros(4, 16)
    params = (cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh)
    out, (hT, cT) = lstm_forward(xs, (h0, c0), *params)
    h, c = h0, c0
    for t in range(xs.shape[0]):
        h, c = cell(xs[t], (h, c))
    print("输出形状:", tuple(out.shape))
    print("与 nn.LSTMCell 逐步展开的最大误差:", (hT - h).abs().max().item(), (cT - c).abs().max().item())
