import math

import torch
import torch.nn.functional as F


class CondDDIM:
    """Class-conditional diffusion: cosine noise schedule, classifier-free guidance,
    fast deterministic DDIM sampling and RePaint-style inpainting."""

    def __init__(self, n_classes, size=64, ch=3, T=1000, device="cpu"):
        self.null, self.size, self.ch, self.T, self.device = n_classes, size, ch, T, device
        s = 0.008
        steps = torch.arange(T + 1, dtype=torch.float64)
        f = torch.cos((steps / T + s) / (1 + s) * math.pi / 2) ** 2
        ab = f / f[0]
        beta = (1 - ab[1:] / ab[:-1]).clamp(max=0.999)
        self.abar = torch.cumprod(1 - beta, 0).float().to(device)  # index t = 0..T-1

    def _ab(self, t):
        return self.abar[t] if t >= 0 else torch.ones((), device=self.device)

    def add_noise(self, x0, t, noise):
        a = self.abar[t].view(-1, 1, 1, 1)
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def loss(self, model, x0, y, p_uncond=0.1):
        y = torch.where(torch.rand(len(y), device=y.device) < p_uncond,
                        torch.full_like(y, self.null), y)
        t = torch.randint(0, self.T, (len(x0),), device=x0.device)
        noise = torch.randn_like(x0)
        pred = model(self.add_noise(x0, t, noise), t, y)
        return F.mse_loss(pred.float(), noise)

    def predict(self, model, x, t, y, w):
        if w == 1.0:
            return model(x, t, y)
        both = model(torch.cat([x, x]), torch.cat([t, t]),
                     torch.cat([y, torch.full_like(y, self.null)]))
        cond, uncond = both.chunk(2)
        return uncond + w * (cond - uncond)

    def timesteps(self, steps):
        ts = torch.linspace(self.T - 1, 0, steps).round().long().tolist()
        return list(dict.fromkeys(ts))

    def _step(self, model, x, t, t_prev, y, w):
        tt = torch.full((x.size(0),), t, device=x.device, dtype=torch.long)
        eps = self.predict(model, x, tt, y, w)
        ab, abp = self._ab(t), self._ab(t_prev)
        x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
        eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
        return abp.sqrt() * x0 + (1 - abp).sqrt() * eps

    @torch.no_grad()
    def sample(self, model, y, w=3.0, steps=50, progress=None):
        x = torch.randn(len(y), self.ch, self.size, self.size, device=self.device)
        ts = self.timesteps(steps)
        for k, t in enumerate(ts):
            t_prev = ts[k + 1] if k + 1 < len(ts) else -1
            x = self._step(model, x, t, t_prev, y, w)
            if progress:
                progress((k + 1) / len(ts))
        return x.clamp(-1, 1)

    @torch.no_grad()
    def inpaint(self, model, x0, mask, y, w=3.0, steps=50, resample=3, progress=None):
        """mask: 1 = keep the known pixel, 0 = regenerate."""
        x = torch.randn_like(x0)
        ts = self.timesteps(steps)
        for k, t in enumerate(ts):
            t_prev = ts[k + 1] if k + 1 < len(ts) else -1
            for r in range(resample):
                x_new = self._step(model, x, t, t_prev, y, w)
                if t_prev >= 0:
                    abp = self._ab(t_prev)
                    known = abp.sqrt() * x0 + (1 - abp).sqrt() * torch.randn_like(x0)
                else:
                    known = x0
                x_prev = mask * known + (1 - mask) * x_new
                if t_prev >= 0 and r < resample - 1:  # jump back to step t and redo it
                    ratio = self._ab(t) / self._ab(t_prev)
                    x = ratio.sqrt() * x_prev + (1 - ratio).sqrt() * torch.randn_like(x_prev)
            x = x_prev
            if progress:
                progress((k + 1) / len(ts))
        return x.clamp(-1, 1)
