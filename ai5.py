# Exp 5: Transformer encoder from first principles (self-attention, multi-head, positional encoding)
import math, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F


def seed(s=0):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.set_num_threads(2)


seed(0)


def sinusoidal_pe(L, d):
    pe = torch.zeros(L, d)
    pos = torch.arange(L).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def attention(Q, K, V, mask=None):
    sc = Q @ K.transpose(-2, -1) / math.sqrt(Q.size(-1))
    if mask is not None:
        sc = sc.masked_fill(mask == 0, -1e9)
    w = F.softmax(sc, -1)
    return w @ V, w


class MHA(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.h, s.dk = h, d // h
        s.Wq, s.Wk, s.Wv, s.Wo = [nn.Linear(d, d) for _ in range(4)]

    def forward(s, x, mask=None):
        B, L, D = x.shape
        sp = lambda t: t.view(B, L, s.h, s.dk).transpose(1, 2)
        o, w = attention(sp(s.Wq(x)), sp(s.Wk(x)), sp(s.Wv(x)), mask)
        s.last_w = w
        return s.Wo(o.transpose(1, 2).reshape(B, L, D))


class EncoderBlock(nn.Module):
    def __init__(s, d, h, ff):
        super().__init__()
        s.mha = MHA(d, h)
        s.n1 = nn.LayerNorm(d)
        s.n2 = nn.LayerNorm(d)
        s.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Linear(ff, d))

    def forward(s, x, mask=None):
        x = s.n1(x + s.mha(x, mask))
        return s.n2(x + s.ff(x))


class Encoder(nn.Module):
    def __init__(s, V, d=32, h=4, ff=64, n=2, L=16, nc=2):
        super().__init__()
        s.emb = nn.Embedding(V, d)
        s.register_buffer('pe', sinusoidal_pe(L, d))
        s.blocks = nn.ModuleList([EncoderBlock(d, h, ff) for _ in range(n)])
        s.cls = nn.Linear(d, nc)
        s.d = d

    def forward(s, x):
        z = s.emb(x) * math.sqrt(s.d) + s.pe[:x.size(1)]
        for b in s.blocks:
            z = b(z)
        return s.cls(z.mean(1))


# ---------- 1) Verification against PyTorch's reference implementation ----------
d, h = 32, 4
mine = MHA(d, h)
ref = nn.MultiheadAttention(d, h, batch_first=True)
with torch.no_grad():
    Wqkv = torch.cat([mine.Wq.weight, mine.Wk.weight, mine.Wv.weight])
    bqkv = torch.cat([mine.Wq.bias, mine.Wk.bias, mine.Wv.bias])
    ref.in_proj_weight.copy_(Wqkv)
    ref.in_proj_bias.copy_(bqkv)
    ref.out_proj.weight.copy_(mine.Wo.weight)
    ref.out_proj.bias.copy_(mine.Wo.bias)
    x = torch.randn(2, 10, d)
    a = mine(x)
    b, _ = ref(x, x, x)
    print("Max |mine - torch.nn.MultiheadAttention| =", f"{(a - b).abs().max().item():.2e}")


# ---------- 2) Toy task needing attention: does the FIRST token appear again later? ----------
V, L = 10, 16


def batch(n):
    x = torch.randint(0, V, (n, L))
    y = torch.zeros(n, dtype=torch.long)
    for i in range(n):
        if torch.rand(1) < 0.5:
            x[i, int(torch.randint(1, L, (1,)))] = int(x[i, 0])
            y[i] = 1
        else:
            m = x[i, 1:] == x[i, 0]
            x[i, 1:][m] = (x[i, 0] + 1) % V
    return x, y


Xtr, ytr = batch(4000)
Xte, yte = batch(1000)
model = Encoder(V, L=L)
opt = torch.optim.Adam(model.parameters(), 2e-3)

for ep in range(30):
    perm = torch.randperm(4000)
    for k in range(0, 4000, 64):
        b = perm[k:k + 64]
        opt.zero_grad()
        F.cross_entropy(model(Xtr[b]), ytr[b]).backward()
        opt.step()
    if ep % 10 == 9:
        with torch.no_grad():
            print(f"epoch {ep+1:2d} test acc = {(model(Xte).argmax(1) == yte).float().mean():.3f}")

print("Positional encoding shape:", tuple(sinusoidal_pe(16, 32).shape),
      "| params:", sum(p.numel() for p in model.parameters()))