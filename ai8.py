
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib
import random
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf 

from sklearn.datasets import load_digits

def seed(s=0):
    random.seed(s)
    np.random.seed(s)
    tf.keras.utils.set_random_seed(s)


seed(0)

# Load handwritten digits dataset
d = load_digits()
X = torch.tensor(d.data / 16., dtype=torch.float32)
y = d.target


# Variational Autoencoder
class VAE(nn.Module):

    def __init__(self, z=2):
        super().__init__()

        # Encoder
        self.e = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU()
        )

        # Mean and log variance
        self.mu = nn.Linear(128, z)
        self.lv = nn.Linear(128, z)

        # Decoder
        self.d = nn.Sequential(
            nn.Linear(z, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.Sigmoid()
        )

    def forward(self, x):

        h = self.e(x)

        mu = self.mu(h)
        lv = self.lv(h)

        # Reparameterization trick
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)

        return self.d(z), mu, lv


# Loss function
def loss_fn(r, x, mu, lv, beta=1.0):

    rec = F.binary_cross_entropy(
        r, x, reduction='sum'
    )

    kl = -0.5 * torch.sum(
        1 + lv - mu**2 - lv.exp()
    )

    return (
        (rec + beta * kl) / x.size(0),
        rec / x.size(0),
        kl / x.size(0)
    )


# Model training
m = VAE()
opt = torch.optim.Adam(m.parameters(), 2e-3)

for ep in range(120):

    perm = torch.randperm(len(X))

    for k in range(0, len(perm), 64):

        b = X[perm[k:k+64]]

        r, mu, lv = m(b)

        l, _, _ = loss_fn(r, b, mu, lv)

        opt.zero_grad()
        l.backward()
        opt.step()

    if ep % 30 == 29:

        with torch.no_grad():

            r, mu, lv = m(X)

            l, rec, kl = loss_fn(r, X, mu, lv)

            print(
                f"epoch {ep+1:3d}: "
                f"ELBO loss={l:.2f} "
                f"recon={rec:.2f} KL={kl:.2f}"
            )


# Reconstruction MSE
with torch.no_grad():

    r, mu, lv = m(X)

    print(
        f"Reconstruction MSE = "
        f"{F.mse_loss(m.d(mu), X).item():.4f}"
    )


# Visualization
fig, ax = plt.subplots(1, 3, figsize=(13, 4))

# Latent space
s = ax[0].scatter(
    mu[:, 0], mu[:, 1],
    c=y, cmap='tab10', s=6
)

plt.colorbar(s, ax=ax[0])
ax[0].set_title('2-D latent space (colour = digit)')


# Generated digits
g = np.linspace(-2.5, 2.5, 12)
canvas = np.zeros((8*12, 8*12))

with torch.no_grad():

    for i, a in enumerate(g[::-1]):

        for j, b in enumerate(g):

            canvas[
                i*8:(i+1)*8,
                j*8:(j+1)*8
            ] = m.d(
                torch.tensor([[b, a]], dtype=torch.float32)
            ).view(8, 8).numpy()

ax[1].imshow(canvas, cmap='gray')
ax[1].set_title('Generated digits: latent grid')
ax[1].axis('off')


# Original vs reconstruction
original = np.hstack([
    X[i].view(8, 8).numpy()
    for i in range(10)
])

reconstructed = np.hstack([
    m.d(mu[i:i+1]).detach().view(8, 8).numpy()
    for i in range(10)
])

ax[2].imshow(
    np.vstack([original, reconstructed]),
    cmap='gray'
)

ax[2].set_title('Original (top) vs reconstruction')
ax[2].axis('off')

plt.tight_layout()
plt.savefig('figs/e08.png', dpi=120)
