"""Download the CIFAKE dataset from Kaggle and link it as data/CIFAKE.

Needs a Kaggle account. Credentials: either ~/.kaggle/kaggle.json or the
KAGGLE_USERNAME and KAGGLE_KEY environment variables (kagglehub reads both).

Usage:
    python data/download_data.py

Afterwards use  --data-root data/CIFAKE  with the scripts in src/.
The raw data is git-ignored (only splits.csv and this script are tracked).
"""

import sys
from pathlib import Path

DATASET = "birdy654/cifake-real-and-ai-generated-synthetic-images"
EXPECTED = {  # folder -> number of images
    "train/REAL": 50_000, "train/FAKE": 50_000,
    "test/REAL": 10_000, "test/FAKE": 10_000,
}


def find_root(path: Path) -> Path:
    """Locate the folder that contains train/ and test/ (may be nested)."""
    for candidate in [path, *path.rglob("*")]:
        if (candidate / "train" / "REAL").is_dir() and (candidate / "test" / "FAKE").is_dir():
            return candidate
    raise FileNotFoundError(f"No train/ and test/ folders found under {path}")


def check_layout(root: Path) -> bool:
    """Print image counts per folder; return True if they match the expected sizes."""
    ok = True
    for folder, expected in EXPECTED.items():
        n = sum(1 for p in (root / folder).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        flag = "ok" if n == expected else f"EXPECTED {expected}"
        print(f"  {folder:11s} {n:6d}  {flag}")
        ok &= n == expected
    return ok


def main():
    try:
        import kagglehub
    except ImportError:
        sys.exit("kagglehub missing. Run: pip install kagglehub")

    print(f"Downloading {DATASET} (about 100 MB) ...")
    root = find_root(Path(kagglehub.dataset_download(DATASET)))
    print("Downloaded to", root)

    link = Path(__file__).parent / "CIFAKE"
    if link.is_symlink() or link.exists():
        print(f"{link} already exists, leaving it as is")
    else:
        link.symlink_to(root, target_is_directory=True)
        print(f"Linked {link} -> {root}")

    print("Checking layout:")
    if not check_layout(root):
        print("Warning: counts differ from the expected CIFAKE sizes.")


if __name__ == "__main__":
    main()
