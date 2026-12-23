import argparse
import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.diffusion import Diffusion, UNet
from models.gan import Generator

CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU())
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        return self.head(self.features(x))


def load_data(train):
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize((0.5,), (0.5,))])
    return datasets.FashionMNIST("data", train=train, download=True, transform=tf)


def train_classifier(device, path):
    clf = Classifier().to(device)
    if path.exists():
        clf.load_state_dict(torch.load(path, map_location=device))
        return clf.eval()
    loader = DataLoader(load_data(True), batch_size=128, shuffle=True)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    for epoch in range(5):
        for x, y in loader:
            loss = F.cross_entropy(clf(x.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"classifier epoch {epoch + 1}/5 done")
    torch.save(clf.state_dict(), path)
    return clf.eval()


@torch.no_grad()
def describe(clf, images, device):
    feats, preds = [], []
    for x in images.split(256):
        f = clf.features(x.to(device))
        feats.append(f.double().cpu())
        preds.append(clf.head(f).argmax(1).cpu())
    return torch.cat(feats), torch.cat(preds)


def frechet(a, b):
    """Frechet distance between Gaussians fitted to two feature sets."""
    mu_a, mu_b = a.mean(0), b.mean(0)
    cov_a, cov_b = torch.cov(a.T), torch.cov(b.T)
    vals, vecs = torch.linalg.eigh(cov_a)
    root_a = vecs @ torch.diag(vals.clamp(min=0).sqrt()) @ vecs.T
    cross = torch.linalg.eigvalsh(root_a @ cov_b @ root_a).clamp(min=0).sqrt().sum()
    return ((mu_a - mu_b).pow(2).sum() + cov_a.trace() + cov_b.trace() - 2 * cross).item()


@torch.no_grad()
def generate(sample_batch, n, batch, device):
    out, done, start = [], 0, time.perf_counter()
    while done < n:
        k = min(batch, n - done)
        out.append(sample_batch(k).cpu())
        done += k
        print(f"  {done}/{n}", end="\r")
    if device == "cuda":
        torch.cuda.synchronize()
    return torch.cat(out), time.perf_counter() - start


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10000, help="images per model")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    out = Path("outputs/eval")
    out.mkdir(parents=True, exist_ok=True)
    clf = train_classifier(device, out / "classifier.pt")

    test = load_data(False)
    real = torch.stack([x for x, _ in test])
    labels = torch.tensor([y for _, y in test])
    real_feats, real_preds = describe(clf, real, device)
    print(f"classifier test accuracy: {(real_preds == labels).float().mean().item():.3f}")

    ck = torch.load("outputs/gan/checkpoint.pt", map_location=device)
    z_dim = ck["args"]["z_dim"]
    G = Generator(z_dim).to(device).eval()
    G.load_state_dict(ck["G"])

    ck = torch.load("outputs/diffusion/checkpoint.pt", map_location=device)
    unet = UNet().to(device).eval()
    unet.load_state_dict(ck["ema"])
    diffusion = Diffusion(device=device)

    samplers = {
        "GAN": lambda k: G(torch.randn(k, z_dim, 1, 1, device=device)),
        "Diffusion": lambda k: diffusion.sample(unet, k),
    }
    # Reference: real training images scored the same way (best achievable level)
    train = load_data(True)
    ref = torch.stack([train[i][0] for i in torch.randperm(len(train))[:args.n].tolist()])
    sets = {"Real (train)": (ref, 0.0)}
    for name, fn in samplers.items():
        print(f"Generating with {name}...")
        sets[name] = generate(fn, args.n, args.batch_size, device)

    rows, dists = [], {}
    for name, (images, seconds) in sets.items():
        feats, preds = describe(clf, images, device)
        share = torch.bincount(preds, minlength=10).float() / len(preds)
        dists[name] = share
        row = {"set": name, "n": len(images),
               "feature_fid": round(frechet(real_feats, feats), 3),
               "classes_present": int((share > 0.01).sum()),
               "tv_from_uniform": round(0.5 * (share - 0.1).abs().sum().item(), 4),
               "sampling_seconds": round(seconds, 2)}
        row.update({c: round(s.item(), 4) for c, s in zip(CLASSES, share)})
        rows.append(row)
        print({k: row[k] for k in list(row)[:6]})

    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    pos = torch.arange(10)
    plt.figure(figsize=(10, 4))
    for i, (name, share) in enumerate(dists.items()):
        plt.bar((pos + (i - 1) * 0.27).tolist(), share.tolist(), 0.27, label=name)
    plt.axhline(0.1, color="gray", linestyle="--", linewidth=1)
    plt.xticks(pos.tolist(), CLASSES, rotation=30)
    plt.ylabel("Share of images")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "class_distribution.png", dpi=150)


if __name__ == "__main__":
    main()
