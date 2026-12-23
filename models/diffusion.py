import math

import torch
from torch import nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, t_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.time = nn.Linear(t_dim, c_out)
        self.norm2 = nn.GroupNorm(8, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, t):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(t)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """Small U-Net (28 -> 14 -> 7) that predicts the noise added to an image."""

    def __init__(self, c=64):
        super().__init__()
        self.c = c
        t = c * 4
        self.time_mlp = nn.Sequential(nn.Linear(c, t), nn.SiLU(), nn.Linear(t, t))
        self.inp = nn.Conv2d(1, c, 3, padding=1)
        self.down1 = ResBlock(c, c, t)
        self.pool1 = nn.Conv2d(c, c, 4, 2, 1)
        self.down2 = ResBlock(c, c * 2, t)
        self.pool2 = nn.Conv2d(c * 2, c * 2, 4, 2, 1)
        self.mid1 = ResBlock(c * 2, c * 2, t)
        self.mid2 = ResBlock(c * 2, c * 2, t)
        self.up2 = nn.ConvTranspose2d(c * 2, c * 2, 4, 2, 1)
        self.dec2 = ResBlock(c * 4, c, t)
        self.up1 = nn.ConvTranspose2d(c, c, 4, 2, 1)
        self.dec1 = ResBlock(c * 2, c, t)
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(),
                                 nn.Conv2d(c, 1, 3, padding=1))

    def embed(self, t):
        half = self.c // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t[:, None].float() * freqs
        return self.time_mlp(torch.cat([args.sin(), args.cos()], dim=1))

    def forward(self, x, t):
        t = self.embed(t)
        x = self.inp(x)
        s1 = self.down1(x, t)
        s2 = self.down2(self.pool1(s1), t)
        h = self.mid2(self.mid1(self.pool2(s2), t), t)
        h = self.dec2(torch.cat([self.up2(h), s2], dim=1), t)
        h = self.dec1(torch.cat([self.up1(h), s1], dim=1), t)
        return self.out(h)


class Diffusion:
    """DDPM with a linear noise schedule."""

    def __init__(self, T=1000, device="cpu"):
        self.T = T
        self.beta = torch.linspace(1e-4, 0.02, T, device=device)
        self.alpha = 1 - self.beta
        self.abar = torch.cumprod(self.alpha, dim=0)
        self.device = device

    def add_noise(self, x0, t, noise):
        a = self.abar[t][:, None, None, None]
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def loss(self, model, x0):
        t = torch.randint(0, self.T, (x0.size(0),), device=x0.device)
        noise = torch.randn_like(x0)
        return F.mse_loss(model(self.add_noise(x0, t, noise), t), noise)

    @torch.no_grad()
    def sample(self, model, n):
        x = torch.randn(n, 1, 28, 28, device=self.device)
        for i in reversed(range(self.T)):
            t = torch.full((n,), i, device=self.device, dtype=torch.long)
            eps = model(x, t)
            a, ab = self.alpha[i], self.abar[i]
            x = (x - self.beta[i] / (1 - ab).sqrt() * eps) / a.sqrt()
            if i > 0:
                x = x + self.beta[i].sqrt() * torch.randn_like(x)
        return x.clamp(-1, 1)
