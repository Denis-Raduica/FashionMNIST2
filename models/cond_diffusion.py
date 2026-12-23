import torch
from torch import nn
import torch.nn.functional as F

from models.diffusion import Diffusion, UNet

NULL = 10  # label index meaning "no class" (used for classifier-free guidance)


class CondUNet(UNet):
    """The same U-Net, with a class embedding added to the time embedding."""

    def __init__(self, c=64, n_classes=10):
        super().__init__(c)
        self.cls = nn.Embedding(n_classes + 1, c * 4)

    def forward(self, x, t, y):
        t = self.embed(t) + self.cls(y)
        x = self.inp(x)
        s1 = self.down1(x, t)
        s2 = self.down2(self.pool1(s1), t)
        h = self.mid2(self.mid1(self.pool2(s2), t), t)
        h = self.dec2(torch.cat([self.up2(h), s2], dim=1), t)
        h = self.dec1(torch.cat([self.up1(h), s1], dim=1), t)
        return self.out(h)


class CondDiffusion(Diffusion):
    def loss(self, model, x0, y, p_uncond=0.1):
        # Randomly hide the label so the model also learns the unconditional case
        y = torch.where(torch.rand(len(y), device=y.device) < p_uncond,
                        torch.full_like(y, NULL), y)
        t = torch.randint(0, self.T, (x0.size(0),), device=x0.device)
        noise = torch.randn_like(x0)
        return F.mse_loss(model(self.add_noise(x0, t, noise), t, y), noise)

    def predict(self, model, x, t, y, w):
        """Noise prediction with classifier-free guidance of strength w."""
        if w == 1.0:
            return model(x, t, y)
        both = model(torch.cat([x, x]), torch.cat([t, t]),
                     torch.cat([y, torch.full_like(y, NULL)]))
        cond, uncond = both.chunk(2)
        return uncond + w * (cond - uncond)

    def _step(self, model, x, i, y, w):
        t = torch.full((x.size(0),), i, device=x.device, dtype=torch.long)
        eps = self.predict(model, x, t, y, w)
        a, ab = self.alpha[i], self.abar[i]
        mean = (x - self.beta[i] / (1 - ab).sqrt() * eps) / a.sqrt()
        return mean + self.beta[i].sqrt() * torch.randn_like(x) if i > 0 else mean

    @torch.no_grad()
    def sample(self, model, y, w=3.0, progress=None):
        x = torch.randn(len(y), 1, 28, 28, device=self.device)
        for i in reversed(range(self.T)):
            x = self._step(model, x, i, y, w)
            if progress:
                progress((self.T - i) / self.T)
        return x.clamp(-1, 1)

    @torch.no_grad()
    def inpaint(self, model, x0, mask, y, w=3.0, resample=3, progress=None):
        """mask: 1 = keep known pixel, 0 = regenerate."""
        x = torch.randn_like(x0)
        for i in reversed(range(self.T)):
            for r in range(resample):
                x_new = self._step(model, x, i, y, w)
                if i > 0:
                    t_prev = torch.full((x0.size(0),), i - 1, device=x0.device,
                                        dtype=torch.long)
                    known = self.add_noise(x0, t_prev, torch.randn_like(x0))
                else:
                    known = x0
                x = mask * known + (1 - mask) * x_new
                if i > 0 and r < resample - 1:  # re-noise one step and redo it
                    x = self.alpha[i].sqrt() * x + self.beta[i].sqrt() * torch.randn_like(x)
            if progress:
                progress((self.T - i) / self.T)
        return x.clamp(-1, 1)
