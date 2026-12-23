import argparse
import csv
from pathlib import Path

import torch
from torchvision.utils import save_image

from evaluate import load_data
from models.diffusion import Diffusion, UNet


def make_mask(kind, n):
    """1 = known pixel, 0 = pixel to regenerate."""
    m = torch.ones(n, 1, 28, 28)
    if kind == "center":
        m[:, :, 8:20, 8:20] = 0
    elif kind == "bottom":
        m[:, :, 14:, :] = 0
    else:  # right
        m[:, :, :, 14:] = 0
    return m


@torch.no_grad()
def inpaint(diffusion, model, x0, mask, resample):
    x = torch.randn_like(x0)
    for i in reversed(range(diffusion.T)):
        for r in range(resample):
            t = torch.full((x0.size(0),), i, device=x0.device, dtype=torch.long)
            eps = model(x, t)
            beta, a, ab = diffusion.beta[i], diffusion.alpha[i], diffusion.abar[i]
            x_new = (x - beta / (1 - ab).sqrt() * eps) / a.sqrt()
            if i > 0:
                # Unknown region: normal reverse step. Known region: noised original.
                x_new = x_new + beta.sqrt() * torch.randn_like(x)
                known = diffusion.add_noise(x0, t - 1, torch.randn_like(x0))
            else:
                known = x0
            x = mask * known + (1 - mask) * x_new
            if i > 0 and r < resample - 1:
                # Add one step of noise back and redo it, to blend the two regions
                x = a.sqrt() * x + beta.sqrt() * torch.randn_like(x)
    return x.clamp(-1, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=64, help="test images")
    p.add_argument("--resample", type=int, default=5, help="1 = no resampling")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    out = Path(f"outputs/inpaint_r{args.resample}")
    out.mkdir(parents=True, exist_ok=True)

    ck = torch.load("outputs/diffusion/checkpoint.pt", map_location=device)
    model = UNet().to(device).eval()
    model.load_state_dict(ck["ema"])
    diffusion = Diffusion(device=device)

    test = load_data(False)
    idx = torch.randperm(len(test))[:args.n].tolist()
    x0 = torch.stack([test[i][0] for i in idx]).to(device)
    rows = []
    for kind in ("center", "bottom", "right"):
        mask = make_mask(kind, len(x0)).to(device)
        result = inpaint(diffusion, model, x0, mask, args.resample)
        hole = 1 - mask

        def mse(img):  # error inside the masked region, pixels on a [0, 1] scale
            return ((((img - x0) / 2) ** 2 * hole).sum() / hole.sum()).item()

        black = x0 * mask - hole
        row = {"mask": kind, "n": len(x0), "resample": args.resample,
               "mse_inpainted": round(mse(result), 4),
               "mse_black_fill": round(mse(black), 4)}
        rows.append(row)
        print(row)

        # Rows of the grid: original, masked (hole shown gray), inpainted
        k = min(8, len(x0))
        grid = torch.cat([x0[:k], (x0 * mask)[:k], result[:k]])
        save_image(grid, out / f"{kind}.png", nrow=k, normalize=True,
                   value_range=(-1, 1), pad_value=1)

    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
