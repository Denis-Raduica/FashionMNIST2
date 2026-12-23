import argparse
import copy
import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.utils import save_image

from models.ddim import CondDDIM
from models.unet_rgb import AttnUNet


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/fpi_64.npz")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--width", type=int, default=64, help="base channels (96 = bigger, slower)")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--sample-every", type=int, default=10)
    p.add_argument("--guidance", type=float, default=3.0)
    p.add_argument("--minutes", type=float, default=0, help="stop after this many minutes (0 = no limit)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    out = Path("outputs/fpi")
    out.mkdir(parents=True, exist_ok=True)

    d = np.load(args.data)
    classes = [str(c) for c in d["classes"]]
    images = torch.from_numpy(d["images"]).permute(0, 3, 1, 2).contiguous().to(device)  # uint8
    labels = torch.from_numpy(d["labels"]).to(device)
    n, size = len(images), images.shape[-1]
    print(f"{n} images, {len(classes)} classes: {classes}")

    model = AttnUNet(args.width, len(classes)).to(device)
    print(f"U-Net parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    diffusion = CondDDIM(len(classes), size=size, device=device)
    history, train_time, step, epoch0 = [], 0.0, 0, 0

    ck_path = out / "checkpoint.pt"
    if args.resume and ck_path.exists():
        ck = torch.load(ck_path, map_location=device)
        assert ck["classes"] == classes, "checkpoint was trained on different classes"
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        history, train_time, step, epoch0 = ck["history"], ck["train_time"], ck["step"], ck["epoch"]
        print(f"Resumed from epoch {epoch0}")

    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)
    wall_start = time.perf_counter()

    for epoch in range(epoch0 + 1, args.epochs + 1):
        model.train()
        start = time.perf_counter()
        perm = torch.randperm(n, device=device)
        total, batches = torch.zeros((), device=device), 0
        for i in range(0, n - args.batch_size + 1, args.batch_size):
            idx = perm[i:i + args.batch_size]
            x = images[idx].float().div(127.5).sub(1)
            flip = torch.rand(len(x), device=device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(3), x)
            for g in opt.param_groups:
                g["lr"] = args.lr * min(1.0, (step + 1) / 500)  # warm-up
            with amp:
                loss = diffusion.loss(model, x, labels[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            decay = min(0.9995, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - decay)
            total += loss.detach()
            batches += 1

        if device == "cuda":
            torch.cuda.synchronize()
        sec = time.perf_counter() - start
        train_time += sec
        mean_loss = (total / batches).item()
        remaining = (args.epochs - epoch) * sec / 60
        print(f"epoch {epoch:3d}/{args.epochs} | loss {mean_loss:.4f} | {sec:.0f}s "
              f"| total {train_time / 60:.1f} min | about {remaining:.0f} min left")
        history.append(dict(epoch=epoch, loss=mean_loss, train_seconds=train_time))

        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "epoch": epoch, "step": step, "history": history, "train_time": train_time,
                    "classes": classes, "args": vars(args)}, ck_path)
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

        stop = args.minutes and (time.perf_counter() - wall_start) / 60 >= args.minutes
        if epoch % args.sample_every == 0 or epoch == args.epochs or stop:
            y = torch.arange(len(classes), device=device).repeat_interleave(8)  # one row per class
            with torch.random.fork_rng(devices=[0] if device == "cuda" else []):
                torch.manual_seed(1234)
                imgs = diffusion.sample(ema, y, w=args.guidance, steps=50)
            save_image(imgs, out / f"samples_{epoch:03d}.png", nrow=8,
                       normalize=True, value_range=(-1, 1))
        if stop:
            print(f"Time limit reached after epoch {epoch}. Continue with --resume.")
            break


if __name__ == "__main__":
    main()
