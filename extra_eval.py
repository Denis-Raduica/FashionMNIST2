"""Extra evaluation, variety within each class, and diffusion after 5 vs. 30 epochs

  python train_diffusion.py --epochs 5 --out outputs/diffusion_e5     # once, about 4 minutes
  python extra_eval.py                                                # 2,000 images per model
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from evaluate import CLASSES, describe, frechet, generate, load_data, train_classifier
from models.diffusion import Diffusion, UNet
from models.gan import Generator


def mean_pairwise(x):
    """Mean distance between all pairs of rows of x."""
    n = len(x)
    return (torch.cdist(x, x).sum() / (n * (n - 1))).item()


def diversity(feats, pixels, preds, cap=200, min_count=20, seed=0):
    """Per class (as labelled by the classifier): mean pairwise distance in
    feature space and in pixel space. NaN when a class has too few images."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for c in range(10):
        idx = (preds == c).nonzero().flatten()
        if len(idx) < min_count:
            out.append((float("nan"), float("nan")))
            continue
        idx = idx[torch.randperm(len(idx), generator=g)[:cap]]
        out.append((mean_pairwise(feats[idx].double()), mean_pairwise(pixels[idx].double())))
    return out


def last_train_seconds(folder):
    path = Path(folder) / "log.csv"
    if not path.exists():
        return ""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return round(float(rows[-1]["train_seconds"]), 1) if rows else ""


def nanmean(values):
    values = torch.tensor(values, dtype=torch.float64)
    return values[~values.isnan()].mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=2000, help="images per model")
    p.add_argument("--batch-size", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    Path("outputs/eval").mkdir(parents=True, exist_ok=True)
    out = Path("outputs/extra")
    out.mkdir(parents=True, exist_ok=True)
    clf = train_classifier(device, Path("outputs/eval/classifier.pt"))

    # Real reference: all test images, grouped by the classifier's labels
    test = load_data(False)
    real = torch.stack([x for x, _ in test])
    real_feats, real_preds = describe(clf, real, device)
    real_div = diversity(real_feats, real.flatten(1), real_preds)

    train = load_data(True)
    ref = torch.stack([train[i][0] for i in torch.randperm(len(train))[:args.n].tolist()])

    ck = torch.load("outputs/gan/checkpoint.pt", map_location=device)
    z_dim = ck["args"]["z_dim"]
    G = Generator(z_dim).to(device).eval()
    G.load_state_dict(ck["G"])
    samplers = {"GAN": (lambda k: G(torch.randn(k, z_dim, 1, 1, device=device)), "outputs/gan")}
    diffusion = Diffusion(device=device)
    for name, folder in (("Diffusion, 30 epochs", "outputs/diffusion"),
                         ("Diffusion, 5 epochs", "outputs/diffusion_e5")):
        path = Path(folder) / "checkpoint.pt"
        if not path.exists():
            print(f"Skipping {name}: {path} not found")
            continue
        net = UNet().to(device).eval()
        net.load_state_dict(torch.load(path, map_location=device)["ema"])
        samplers[name] = ((lambda k, net=net: diffusion.sample(net, k)), folder)

    sets = {"Real (train)": (ref, 0.0, "")}
    for name, (fn, folder) in samplers.items():
        print(f"Generating {args.n} images with {name}...")
        images, seconds = generate(fn, args.n, args.batch_size, device)
        sets[name] = (images, seconds, last_train_seconds(folder))

    rows, per_class = [], {}
    for name, (images, seconds, train_s) in sets.items():
        feats, preds = describe(clf, images, device)
        div = diversity(feats, images.flatten(1), preds)
        feat_ratio = [g[0] / r[0] for g, r in zip(div, real_div)]
        pix_ratio = [g[1] / r[1] for g, r in zip(div, real_div)]
        per_class[name] = feat_ratio
        row = {"set": name, "n": len(images), "train_seconds": train_s,
               "sampling_seconds": round(seconds, 1),
               "feature_fid": round(frechet(real_feats, feats), 3),
               "variety_ratio_features": round(nanmean(feat_ratio), 3),
               "variety_ratio_pixels": round(nanmean(pix_ratio), 3),
               "classes_checked": sum(r == r for r in feat_ratio)}
        row.update({f"ratio_{c}": round(r, 3) for c, r in zip(CLASSES, feat_ratio)})
        rows.append(row)
        print({k: row[k] for k in list(row)[:8]})

    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    names = [n for n in per_class if n != "Real (train)"]
    pos = torch.arange(10)
    width = 0.8 / max(len(names), 1)
    plt.figure(figsize=(10, 4))
    for i, name in enumerate(names):
        plt.bar((pos + (i - (len(names) - 1) / 2) * width).tolist(), per_class[name], width, label=name)
    plt.axhline(1.0, color="gray", linestyle="--", linewidth=1)
    plt.xticks(pos.tolist(), CLASSES, rotation=30)
    plt.ylabel("Within-class variety, relative to real images")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "variety.png", dpi=150)


if __name__ == "__main__":
    main()
