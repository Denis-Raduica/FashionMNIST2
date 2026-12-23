"""Prepare 64x64 colour product images (Fashion Product Images, small) for training.

  python prepare_fpi.py --list                  
  python prepare_fpi.py                         
  python prepare_fpi.py --categories Tshirts "Casual Shoes" Watches ...
Then look at outputs/fpi/preview.png before training.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

HF_NAME = "ashraq/fashion-product-images-small"
DEFAULT = ["Tshirts", "Shirts", "Dresses", "Jeans", "Jackets",
           "Casual Shoes", "Sports Shoes", "Heels", "Handbags", "Watches"]


def square(img, size):
    """Pad to a square on white (the dataset's background), then resize."""
    img = img.convert("RGB")
    s = max(img.size)
    canvas = Image.new("RGB", (s, s), (255, 255, 255))
    canvas.paste(img, ((s - img.width) // 2, (s - img.height) // 2))
    return canvas.resize((size, size), Image.LANCZOS)


def build(types, get_image, categories, per_class, seed, size):
    rng = np.random.default_rng(seed)
    counts = Counter(types)
    missing = [c for c in categories if counts[c] == 0]
    if missing:
        raise SystemExit(f"Categories not found: {missing}. Run with --list to see valid names.")
    images, labels = [], []
    for label, cat in enumerate(categories):
        idx = [i for i, t in enumerate(types) if t == cat]
        idx = rng.permutation(idx)[:per_class]
        print(f"{cat}: using {len(idx)} of {counts[cat]}")
        for i in idx:
            images.append(np.array(square(get_image(int(i)), size)))
            labels.append(label)
    return np.stack(images).astype(np.uint8), np.array(labels, dtype=np.int64)


def preview(images, labels, n_classes, path, per_row=12):
    size = images.shape[1]
    sheet = Image.new("RGB", (per_row * size, n_classes * size), "white")
    for c in range(n_classes):
        for j, i in enumerate(np.flatnonzero(labels == c)[:per_row]):
            sheet.paste(Image.fromarray(images[i]), (j * size, c * size))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.resize((sheet.width * 2, sheet.height * 2), Image.NEAREST).save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list", action="store_true")
    p.add_argument("--categories", nargs="+", default=DEFAULT)
    p.add_argument("--per-class", type=int, default=2500)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/fpi_64.npz")
    args = p.parse_args()

    from datasets import load_dataset
    ds = load_dataset(HF_NAME, split="train")
    types = ds["articleType"]  # reads one column only, without decoding images
    if args.list:
        for name, n in Counter(types).most_common(40):
            print(f"{n:6d}  {name}")
        return

    images, labels = build(types, lambda i: ds[i]["image"], args.categories,
                           args.per_class, args.seed, args.size)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, images=images, labels=labels, classes=np.array(args.categories))
    preview(images, labels, len(args.categories), Path("outputs/fpi/preview.png"))
    print(f"Saved {len(images)} images to {out} and a preview to outputs/fpi/preview.png")


if __name__ == "__main__":
    main()
