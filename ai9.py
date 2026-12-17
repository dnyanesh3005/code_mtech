# Exp 9: Conditional GAN + evaluation with FID and Inception Score
# (computed with a digit classifier's features)
import random

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg
from sklearn.datasets import load_digits


def seed(s=0):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


seed(0)

d = load_digits()
X = torch.tensor(d.data / 16.0, dtype=torch.float32)
y = torch.tensor(d.target)

Z = 16

# Generator
G = nn.Sequential(
    nn.Linear(Z + 10, 128),
    nn.ReLU(),
    nn.Linear(128, 256),
    nn.ReLU(),
    nn.Linear(256, 64),
    nn.Sigmoid(),
)

# Discriminator
D = nn.Sequential(
    nn.Linear(64 + 10, 256),
    nn.LeakyReLU(0.2),
    nn.Linear(256, 128),
    nn.LeakyReLU(0.2),
    nn.Linear(128, 1),
)

oh = lambda t: F.one_hot(t, 10).float()

og = torch.optim.Adam(G.parameters(), 2e-3, betas=(0.5, 0.999))
od = torch.optim.Adam(D.parameters(), 1e-3, betas=(0.5, 0.999))
bce = nn.BCEWithLogitsLoss()

# ---- Train the conditional GAN ----
for ep in range(400):
    perm = torch.randperm(len(X))

    for k in range(0, len(perm), 128):
        i = perm[k : k + 128]
        xr, yr = X[i], y[i]
        B = len(i)
        z = torch.randn(B, Z)
        xf = G(torch.cat([z, oh(yr)], 1))

        # Discriminator step
        od.zero_grad()
        ld = bce(D(torch.cat([xr, oh(yr)], 1)), torch.ones(B, 1) * 0.9) + bce(
            D(torch.cat([xf.detach(), oh(yr)], 1)), torch.zeros(B, 1)
        )
        ld.backward()
        od.step()

        # Generator step
        og.zero_grad()
        lg = bce(D(torch.cat([xf, oh(yr)], 1)), torch.ones(B, 1))
        lg.backward()
        og.step()

    if ep % 100 == 99:
        print(f"epoch {ep + 1:3d}: D loss={ld.item():.3f} G loss={lg.item():.3f}")


# ---- Feature extractor / classifier (stand-in for Inception network) ----
C = nn.Sequential(nn.Linear(64, 64), nn.ReLU())
head = nn.Linear(64, 10)
oc = torch.optim.Adam(list(C.parameters()) + list(head.parameters()), 3e-3)

for e in range(200):
    oc.zero_grad()
    F.cross_entropy(head(C(X)), y).backward()
    oc.step()


# ---- Metrics ----
def fid(a, b):
    m1, m2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    e = 1e-6 * np.eye(len(s1))
    cs = linalg.sqrtm((s1 + e) @ (s2 + e)).real

    return float(((m1 - m2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs))


def inception_score(p):
    py = p.mean(0, keepdims=True)

    return float(
        np.exp((p * (np.log(p + 1e-12) - np.log(py + 1e-12))).sum(1).mean())
    )


# ---- Evaluation ----
with torch.no_grad():
    yy = torch.randint(0, 10, (1797,))
    fake = G(torch.cat([torch.randn(1797, Z), oh(yy)], 1))
    noise = torch.rand(1797, 64)

    pr = torch.randperm(1797)
    ref = X[pr[:900]]
    held = X[pr[900:]]
    fk = fake[:897]
    nz = noise[:897]

    for name, S in [
        ("Real held-out digits", held),
        ("GAN samples", fk),
        ("Random noise", nz),
    ]:
        f = C(S).numpy()
        fid_val = fid(C(ref).numpy(), f)
        is_val = inception_score(F.softmax(head(C(S)), 1).numpy())

        print(f"{name:<26} FID={fid_val:9.3f} IS={is_val:.3f}")

    acc = (head(C(fake)).argmax(1) == yy).float().mean().item() * 100
    print(
        f"Class-consistency: classifier recognises the requested digit "
        f"in {acc:.1f}% of GAN samples"
    )


# ---- Visualization ----
with torch.no_grad():
    im = (
        G(
            torch.cat(
                [
                    torch.randn(100, Z),
                    oh(torch.arange(10).repeat_interleave(10)),
                ],
                1,
            )
        )
        .view(10, 10, 8, 8)
        .permute(0, 2, 1, 3)
        .reshape(80, 80)
    )

plt.figure(figsize=(4, 4))
plt.imshow(im, cmap="gray")
plt.axis("off")
plt.title("cGAN samples (rows = digits 0-9)")
plt.tight_layout()
plt.savefig("figs/e09.png", dpi=120)