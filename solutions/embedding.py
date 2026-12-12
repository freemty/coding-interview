import torch
import torch.nn as nn


def embedding(indices, weight):
    return weight[indices]


class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx=None):
        super().__init__()
        self.padding_idx = padding_idx
        weight = torch.randn(num_embeddings, embedding_dim)
        if padding_idx is not None:
            weight[padding_idx] = 0
        self.weight = nn.Parameter(weight)

    def forward(self, indices):
        return embedding(indices, self.weight)


if __name__ == "__main__":
    torch.manual_seed(0)
    m = Embedding(10, 4, padding_idx=0)
    indices = torch.tensor([[1, 2, 1], [0, 9, 1]])
    y = m(indices)
    print("输出形状:", tuple(y.shape))
