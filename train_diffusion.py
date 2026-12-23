import argparse
import copy
import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torchvision.utils import save_image

from data import get_loader
from models.diffusion import Diffusion, UNet


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--sample-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="outputs/diffusion", help="output folder")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    loader = get_loader(args.batch_size)
    model = UNet().to(device)
    ema = copy.deepcopy(model).eval()  # averaged weights, used for sampling
    opt = torch.optim.Adam(model.parameters(), lr=2e-4)
    diffusion = Diffusion(device=device)
    history, train_time, step = [], 0.0, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        start = time.perf_counter()
        total = torch.zeros((), device=device)
        for x, _ in loader:
            loss = diffusion.loss(model, x.to(device, non_blocking=True))
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            decay = min(0.999, step / (step + 10))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - decay)
            total += loss.detach()

        mean_loss = (total / len(loader)).item()
        train_time += time.perf_counter() - start
        print(f"epoch {epoch:3d} | loss {mean_loss:.4f} | {train_time:.0f}s")
        history.append(dict(epoch=epoch, loss=mean_loss, train_seconds=train_time))

        torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                    "opt": opt.state_dict(), "epoch": epoch,
                    "args": vars(args)}, out / "checkpoint.pt")
        with open(out / "log.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=history[0].keys())
            w.writeheader()
            w.writerows(history)

        plt.figure(figsize=(8, 4))
        plt.plot([h["epoch"] for h in history], [h["loss"] for h in history])
        plt.xlabel("Epoch")
        plt.ylabel("Noise prediction MSE")
        plt.tight_layout()
        plt.savefig(out / "loss.png", dpi=150)
        plt.close()

        if epoch % args.sample_every == 0 or epoch == args.epochs:
            # Fixed sampling seed; training RNG state is restored afterwards
            with torch.random.fork_rng(devices=[0] if device == "cuda" else []):
                torch.manual_seed(1234)
                start = time.perf_counter()
                imgs = diffusion.sample(ema, 64)
                if device == "cuda":
                    torch.cuda.synchronize()
                print(f"  sampled 64 images in {time.perf_counter() - start:.1f}s")
            save_image(imgs, out / f"samples_{epoch:03d}.png",
                       nrow=8, normalize=True, value_range=(-1, 1))


if __name__ == "__main__":
    main()
