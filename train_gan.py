import argparse
import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torchvision.utils import save_image

from data import get_loader
from models.gan import Discriminator, Generator


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--z-dim", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    out = Path("outputs/gan")
    out.mkdir(parents=True, exist_ok=True)

    loader = get_loader(args.batch_size)
    G = Generator(args.z_dim).to(device)
    D = Discriminator().to(device)
    opt_g = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    fixed_z = torch.randn(64, args.z_dim, 1, 1, device=device)
    history, train_time = [], 0.0

    for epoch in range(1, args.epochs + 1):
        G.train()
        start = time.perf_counter()
        totals = torch.zeros(4, device=device)
        for real, _ in loader:
            real = real.to(device, non_blocking=True)
            ones = torch.ones(real.size(0), device=device)
            zeros = torch.zeros(real.size(0), device=device)
            z = torch.randn(real.size(0), args.z_dim, 1, 1, device=device)
            fake = G(z)

            # Discriminator step (fake is detached so G gets no gradient)
            real_logits, fake_logits = D(real), D(fake.detach())
            loss_d = bce(real_logits, ones) + bce(fake_logits, zeros)
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()

            # Generator step (non-saturating loss)
            loss_g = bce(D(fake), ones)
            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()

            totals += torch.stack([
                loss_d, loss_g,
                torch.sigmoid(real_logits).mean(),
                torch.sigmoid(fake_logits).mean()]).detach()

        loss_d, loss_g, d_real, d_fake = (totals / len(loader)).tolist()
        train_time += time.perf_counter() - start
        history.append(dict(epoch=epoch, loss_d=loss_d, loss_g=loss_g,
                            d_real=d_real, d_fake=d_fake, train_seconds=train_time))
        print(f"epoch {epoch:3d} | D {loss_d:.3f} | G {loss_g:.3f} | "
              f"D(x) {d_real:.2f} | D(G(z)) {d_fake:.2f} | {train_time:.0f}s")

        G.eval()
        with torch.no_grad():
            save_image(G(fixed_z), out / f"samples_{epoch:03d}.png",
                       nrow=8, normalize=True, value_range=(-1, 1))

        with open(out / "log.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=history[0].keys())
            w.writeheader()
            w.writerows(history)

        plt.figure(figsize=(8, 4))
        for key, label in (("loss_d", "Discriminator"), ("loss_g", "Generator")):
            plt.plot([h["epoch"] for h in history], [h[key] for h in history], label=label)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out / "losses.png", dpi=150)
        plt.close()

        torch.save({"G": G.state_dict(), "D": D.state_dict(),
                    "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
                    "epoch": epoch, "args": vars(args)}, out / "checkpoint.pt")


if __name__ == "__main__":
    main()
