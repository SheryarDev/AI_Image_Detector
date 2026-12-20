"""Robustness tests: accuracy under JPEG compression, blur and noise.

Each corruption is applied to the original 32x32 image BEFORE resizing /
normalisation, the same way it would happen to a real image in the wild.
Re-compressing and blurring is also what destroys watermarks, so a detector
that survives this is a strong result.

Defaults to the validation set; the test set needs --final (run once).

Example:
    python -m src.robustness --data-root /path/to/CIFAKE \
        --model cnn=configs/baseline_cnn.yaml:checkpoints/baseline_cnn/best.pt \
        --model resnet=configs/resnet18_stage2.yaml:checkpoints/r18_s2/best.pt --final
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader
from torchvision import transforms

from src.dataset import CifakeDataset, get_transforms
from src.evaluate import collect_predictions, compute_metrics, load_model
from src.train import get_device

# corruption family -> strengths (blur = Gaussian radius in px, noise = std on 0-255 scale)
CORRUPTIONS = {
    "jpeg": [90, 70, 50, 30],  # JPEG quality, lower = stronger
    "blur": [0.5, 1.0, 1.5],
    "noise": [5, 10, 20],
}


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    """Re-encode as JPEG at the given quality."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def blur(img: Image.Image, radius: float) -> Image.Image:
    """Gaussian blur with the given radius."""
    return img.filter(ImageFilter.GaussianBlur(radius))


class GaussianNoise:
    """Add Gaussian noise (std on the 0-255 scale). Seeded, so results are reproducible."""

    def __init__(self, std: float, seed: int = 42):
        self.std = std
        self.rng = np.random.default_rng(seed)

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.asarray(img, dtype=np.float32)
        arr = arr + self.rng.normal(0, self.std, arr.shape)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def make_corruption(kind: str, strength, seed: int = 42):
    """Return a PIL -> PIL function for one corruption setting."""
    if kind == "jpeg":
        return lambda im: jpeg(im, strength)
    if kind == "blur":
        return lambda im: blur(im, strength)
    if kind == "noise":
        return GaussianNoise(strength, seed)
    raise ValueError(f"Unknown corruption: {kind}")


def make_loader(root, splits, split, cfg, corruption=None, num_workers=0):
    """Loader for a split with an optional corruption applied before the model transform."""
    base = get_transforms(cfg["image_size"], train=False, imagenet=cfg["model"] == "resnet18")
    steps = ([transforms.Lambda(corruption)] if corruption else []) + list(base.transforms)
    ds = CifakeDataset(root, splits, split, transforms.Compose(steps))
    # shuffle=False keeps the noise sequence identical for every model
    return DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=num_workers)


def plot_results(results, path, split):
    """One panel per corruption family, one line per model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {"jpeg": "JPEG quality (lower = stronger)", "blur": "Blur radius", "noise": "Noise std"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, (kind, strengths) in zip(axes, CORRUPTIONS.items()):
        for name, accs in results.items():
            ax.plot(strengths, [accs[f"{kind}_{s}"] for s in strengths], marker="o", label=name)
        ax.axhline(0.85, color="gray", ls="--", lw=1)  # target: >85% at JPEG 70
        ax.set_xlabel(labels[kind])
        if kind == "jpeg":
            ax.invert_xaxis()
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"Accuracy ({split})")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--model", action="append", required=True,
                        help="name=config.yaml:checkpoint.pt (repeat for several models)")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--splits", default="data/splits.csv")
    parser.add_argument("--final", action="store_true", help="use the TEST set (run once)")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    split = "test" if args.final else "val"
    device = get_device()
    results = {}
    for spec in args.model:
        name, rest = spec.split("=", 1)
        cfg_path, ckpt = rest.split(":", 1)
        cfg = yaml.safe_load(open(cfg_path))
        model = load_model(cfg, ckpt, device)

        def accuracy(corruption):
            loader = make_loader(args.data_root, args.splits, split, cfg, corruption, args.num_workers)
            y, p = collect_predictions(model, loader, device)
            return compute_metrics(y, p)["accuracy"]

        accs = {"clean": accuracy(None)}
        for kind, strengths in CORRUPTIONS.items():
            for s in strengths:
                accs[f"{kind}_{s}"] = accuracy(make_corruption(kind, s, cfg["seed"]))
        results[name] = accs
        print(name, {k: round(v, 4) for k, v in accs.items()})

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"robustness_{split}.json").write_text(json.dumps(results, indent=2))
    plot_results(results, out_dir / f"robustness_{split}.png", split)
    print(f"saved to {out_dir}/robustness_{split}.json and .png")


if __name__ == "__main__":
    main()
