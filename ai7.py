# Exp 7: Vision Transformer (ViT) vs CNN baseline
import random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def seed(s=0):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.set_num_threads(2)


d = load_digits()
X = torch.tensor(d.images / 16., dtype=torch.float32).unsqueeze(1)
y = torch.tensor(d.target)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)


class ViT(nn.Module):
    def __init__(s, img=8, patch=2, dim=48, depth=3, heads=4, nc=10):
        super().__init__()
        n = (img // patch) ** 2
        s.p = patch
        s.proj = nn.Linear(patch * patch, dim)
        s.cls = nn.Parameter(torch.zeros(1, 1, dim))
        s.pos = nn.Parameter(torch.randn(1, n + 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, 0.1, batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, depth)
        s.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, nc))

    def forward(s, x):
        B = x.size(0)
        p = x.unfold(2, s.p, s.p).unfold(3, s.p, s.p).reshape(B, -1, s.p * s.p)  # patchify
        z = torch.cat([s.cls.expand(B, -1, -1), s.proj(p)], 1) + s.pos
        return s.head(s.enc(z)[:, 0])


class CNN(nn.Module):
    def __init__(s):
        super().__init__()
        s.n = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10))

    def forward(s, x):
        return s.n(x)


def run(m, ep=40):
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2)
    for e in range(ep):
        m.train()
        perm = torch.randperm(len(Xtr))
        for k in range(0, len(perm), 64):
            b = perm[k:k + 64]
            opt.zero_grad()
            F.cross_entropy(m(Xtr[b]), ytr[b]).backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        return ((m(Xte).argmax(1) == yte).float().mean().item(),
                sum(p.numel() for p in m.parameters()))


print(f"{'Model':<8}{'Test acc':>10}{'Params':>10}")
for n, m in [('CNN', CNN()), ('ViT', ViT())]:
    seed(0)
    a, p = run(m)
    print(f"{n:<8}{a:>10.3f}{p:>10}")