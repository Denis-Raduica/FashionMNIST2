import torch
from torch import nn
import torch.nn.functional as F

from models.diffusion import ResBlock


class Attn(nn.Module):
    """Self-attention over the pixels of a feature map."""

    def __init__(self, c, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(8, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.proj = nn.Conv2d(c, c, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w) \
                      .permute(1, 0, 2, 4, 3)
        out = F.scaled_dot_product_attention(q, k, v)            # b, heads, hw, d
        out = out.permute(0, 1, 3, 2).reshape(b, c, h, w)
        return x + self.proj(out)


class AttnUNet(nn.Module):
    """Class-conditional U-Net for 64x64 images (64 -> 32 -> 16 -> 8), attention at 16 and 8."""

    def __init__(self, c=64, n_classes=10, in_ch=3):
        super().__init__()
        self.c = c
        t = c * 4
        self.time_mlp = nn.Sequential(nn.Linear(c, t), nn.SiLU(), nn.Linear(t, t))
        self.cls = nn.Embedding(n_classes + 1, t)  # last index = "no class"
        self.inp = nn.Conv2d(in_ch, c, 3, padding=1)
        self.d0 = ResBlock(c, c, t)
        self.p0 = nn.Conv2d(c, c, 4, 2, 1)
        self.d1 = ResBlock(c, c * 2, t)
        self.p1 = nn.Conv2d(c * 2, c * 2, 4, 2, 1)
        self.d2, self.a2 = ResBlock(c * 2, c * 4, t), Attn(c * 4)
        self.p2 = nn.Conv2d(c * 4, c * 4, 4, 2, 1)
        self.m1, self.ma, self.m2 = ResBlock(c * 4, c * 4, t), Attn(c * 4), ResBlock(c * 4, c * 4, t)
        self.u2 = nn.ConvTranspose2d(c * 4, c * 4, 4, 2, 1)
        self.e2, self.ea2 = ResBlock(c * 8, c * 4, t), Attn(c * 4)
        self.u1 = nn.ConvTranspose2d(c * 4, c * 2, 4, 2, 1)
        self.e1 = ResBlock(c * 4, c * 2, t)
        self.u0 = nn.ConvTranspose2d(c * 2, c, 4, 2, 1)
        self.e0 = ResBlock(c * 2, c, t)
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, in_ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def embed(self, t):
        import math
        half = self.c // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t[:, None].float() * freqs
        return self.time_mlp(torch.cat([args.sin(), args.cos()], dim=1))

    def forward(self, x, t, y):
        e = self.embed(t) + self.cls(y)
        s0 = self.d0(self.inp(x), e)
        s1 = self.d1(self.p0(s0), e)
        s2 = self.a2(self.d2(self.p1(s1), e))
        h = self.m2(self.ma(self.m1(self.p2(s2), e)), e)
        h = self.ea2(self.e2(torch.cat([self.u2(h), s2], 1), e))
        h = self.e1(torch.cat([self.u1(h), s1], 1), e)
        h = self.e0(torch.cat([self.u0(h), s0], 1), e)
        return self.out(h)
