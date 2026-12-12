import torch
import torch.nn.functional as F


def _similarity_logits(a, b, temperature):
    a = a / a.norm(dim=-1, keepdim=True)
    b = b / b.norm(dim=-1, keepdim=True)
    return a @ b.T / temperature


def info_nce(query, key, temperature=0.07):
    """query、key: (N, D)。第 i 个 query 的正样本是第 i 个 key，其余 N-1 个 key 是负样本。

    temperature 可以是 float，也可以是 0 维张量。返回标量（对 N 个 query 取平均）。
    """
    logits = _similarity_logits(query, key, temperature)
    labels = torch.arange(query.shape[0], device=query.device)
    return F.cross_entropy(logits, labels)


def clip_loss(image_features, text_features, temperature=0.07):
    """image_features、text_features: (N, D)，第 i 张图和第 i 段文本配对。返回标量。"""
    logits = _similarity_logits(image_features, text_features, temperature)
    labels = torch.arange(logits.shape[0], device=logits.device)
    loss_i2t = F.cross_entropy(logits, labels)    # 按行：每张图在 N 段文本里找配对
    loss_t2i = F.cross_entropy(logits.T, labels)  # 按列：每段文本在 N 张图里找配对
    return (loss_i2t + loss_t2i) / 2


if __name__ == "__main__":
    torch.manual_seed(0)
    img = torch.randn(4, 16)
    txt = img + 0.3 * torch.randn(4, 16)
    print("InfoNCE 图到文本:", info_nce(img, txt).item())
    print("InfoNCE 文本到图:", info_nce(txt, img).item())
    print("CLIP 对称 loss :", clip_loss(img, txt).item())
    same = torch.ones(4, 16)
    print("全部相同时等于 log N:", clip_loss(same, same).item(), torch.log(torch.tensor(4.0)).item())
