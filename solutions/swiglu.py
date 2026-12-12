import torch
import torch.nn as nn
import torch.nn.functional as F


def swiglu_hidden_dim(d_model, multiple_of=256, ffn_dim_multiplier=None):
    hidden = int(2 * 4 * d_model / 3)
    if ffn_dim_multiplier is not None:
        hidden = int(ffn_dim_multiplier * hidden)
    return multiple_of * ((hidden + multiple_of - 1) // multiple_of)


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model, hidden_dim=None, multiple_of=256, bias=False):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = swiglu_hidden_dim(d_model, multiple_of)
        self.w1 = nn.Linear(d_model, hidden_dim, bias=bias)  # 门控投影
        self.w3 = nn.Linear(d_model, hidden_dim, bias=bias)  # 上投影
        self.w2 = nn.Linear(hidden_dim, d_model, bias=bias)  # 下投影

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


if __name__ == "__main__":
    torch.manual_seed(0)
    print("LLaMA-7B 隐藏维度:", swiglu_hidden_dim(4096))
    ffn = SwiGLUFFN(48, multiple_of=1)
    print("隐藏维度:", ffn.w1.out_features)
    print("参数量:", sum(p.numel() for p in ffn.parameters()), "标准前馈网络参数量:", 2 * 48 * 4 * 48)
    print("输出形状:", ffn(torch.randn(2, 5, 48)).shape)
