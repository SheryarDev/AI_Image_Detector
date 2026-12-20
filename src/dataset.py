"""Data loading for CIFAKE.

Expected folder layout under the data root:
    train/REAL, train/FAKE, test/REAL, test/FAKE

The stratified train/validation split is created once (seed 42) and saved to
data/splits.csv so every model uses exactly the same split. Test images are
never part of the validation split.

CSV columns: path (relative to root), label (REAL=0, FAKE=1), split (train/val/test).
"""

import csv
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CLASSES = ("REAL", "FAKE")  # label index = position (REAL=0, FAKE=1)
IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _list_images(root: Path, subset: str, cls: str):
    """Sorted relative paths of all images in root/subset/cls."""
    folder = root / subset / cls
    if not folder.is_dir():
        raise FileNotFoundError(
            f"Folder not found: {folder}\n"
            "--data-root must point to the CIFAKE folder that contains train/ and test/.\n"
            "Get the data with: python data/download_data.py  (then use --data-root data/CIFAKE)"
        )
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    return [str(p.relative_to(root)) for p in files]


def make_splits(root, out_csv="data/splits.csv", val_fraction=0.1, seed=42):
    """Create the stratified 90/10 train/val split plus the test list; save as CSV.

    Stratified: the val fraction is taken separately from each class, so
    classes stay balanced. Deterministic for a given seed.
    """
    root = Path(root)
    rng = random.Random(seed)
    rows = []
    for label, cls in enumerate(CLASSES):
        paths = _list_images(root, "train", cls)
        rng.shuffle(paths)
        n_val = int(len(paths) * val_fraction)
        rows += [(p, label, "val") for p in paths[:n_val]]
        rows += [(p, label, "train") for p in paths[n_val:]]
        rows += [(p, label, "test") for p in _list_images(root, "test", cls)]
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "split"])
        writer.writerows(rows)
    return out_csv


def get_transforms(image_size=32, train=False, imagenet=False):
    """Image transforms.

    image_size=32 for the baseline CNN (no resize). For ResNet pass
    image_size=128 and imagenet=True (ImageNet normalisation). Augmentation
    (random crop + horizontal flip) is applied only when train=True.
    """
    steps = []
    if image_size != 32:
        steps.append(transforms.Resize(image_size))
    if train:
        steps += [
            transforms.RandomResizedCrop(image_size, scale=(0.9, 1.0)),
            transforms.RandomHorizontalFlip(),
        ]
    steps.append(transforms.ToTensor())
    if imagenet:
        steps.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return transforms.Compose(steps)


class CifakeDataset(Dataset):
    """Images of one split (train/val/test) as listed in splits.csv."""

    def __init__(self, root, splits_csv, split, transform=None):
        self.root = Path(root)
        self.transform = transform
        with open(splits_csv, newline="") as f:
            self.items = [(r["path"], int(r["label"]))
                          for r in csv.DictReader(f) if r["split"] == split]
        if not self.items:
            raise ValueError(f"No images for split '{split}' in {splits_csv}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        img = Image.open(self.root / path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        # float label shape (1,) to match the model's single logit / BCE loss
        return img, torch.tensor([float(label)])


def get_loaders(root, splits_csv="data/splits.csv", batch_size=128,
                image_size=32, imagenet=False, num_workers=2, seed=42):
    """Return (train_loader, val_loader, test_loader).

    Creates splits.csv if it does not exist yet.
    """
    if not Path(splits_csv).exists():
        make_splits(root, splits_csv, seed=seed)
    gen = torch.Generator().manual_seed(seed)  # reproducible shuffling
    loaders = []
    for split in ("train", "val", "test"):
        train = split == "train"
        ds = CifakeDataset(root, splits_csv, split,
                           get_transforms(image_size, train=train, imagenet=imagenet))
        loaders.append(DataLoader(ds, batch_size=batch_size, shuffle=train,
                                  num_workers=num_workers, generator=gen if train else None))
    return tuple(loaders)


if __name__ == "__main__":
    # Usage: python -m src.dataset <path to CIFAKE root>
    import sys
    csv_path = make_splits(sys.argv[1])
    print("wrote", csv_path)
