"""Evaluation: accuracy, precision, recall, F1, ROC-AUC, confusion matrix.

Defaults to the VALIDATION set. The test set may only be used for the final
evaluation and needs the explicit --final flag (run it once, no tuning after).

Example:
    python -m src.evaluate --config configs/baseline_cnn.yaml \
        --checkpoint checkpoints/baseline_cnn/best.pt --data-root /path/to/CIFAKE

Conventions: label REAL=0, FAKE=1. FAKE is the positive class, so
precision = how often a FAKE flag is correct, recall = how many fakes we catch.
Confusion matrix layout: [[TN, FP], [FN, TP]] (rows = actual REAL, FAKE;
columns = predicted REAL, FAKE). FP = real photo wrongly called fake.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from src.dataset import get_loaders
from src.models import build_model
from src.train import get_device


@torch.no_grad()
def collect_predictions(model, loader, device):
    """Run the model over a loader. Returns (y_true, prob_fake) as numpy arrays."""
    model.eval()
    ys, probs = [], []
    for x, y in loader:
        logits = model(x.to(device))
        probs.append(torch.sigmoid(logits).cpu().numpy().ravel())
        ys.append(y.numpy().ravel())
    return np.concatenate(ys).astype(int), np.concatenate(probs)


def compute_metrics(y_true, prob_fake, threshold=0.5):
    """All metrics for FAKE (positive class) at the given decision threshold."""
    y_pred = (prob_fake > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, prob_fake)) if len(set(y_true)) == 2 else None,
        "false_alarm_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,  # real called fake
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def plot_confusion(cm, path, title):
    """Save the confusion matrix as a PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["REAL", "FAKE"])
    ax.set_yticks([0, 1], ["REAL", "FAKE"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i][j], ha="center", va="center",
                    color="white" if cm[i][j] > np.max(cm) / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def load_model(cfg, checkpoint, device):
    """Rebuild the model from a config and load trained weights."""
    model = build_model(cfg["model"], pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    return model.to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--splits", default="data/splits.csv")
    parser.add_argument("--final", action="store_true",
                        help="evaluate on the TEST set (final evaluation only, run once)")
    parser.add_argument("--run-name", default=None, help="prefix for output files (default: config name)")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    split = "test" if args.final else "val"
    run_name = args.run_name or Path(args.config).stem
    device = get_device()

    _, val_loader, test_loader = get_loaders(
        args.data_root, args.splits, batch_size=cfg["batch_size"],
        image_size=cfg["image_size"], imagenet=cfg["model"] == "resnet18",
        num_workers=args.num_workers, seed=cfg["seed"],
    )
    loader = test_loader if args.final else val_loader

    model = load_model(cfg, args.checkpoint, device)
    y_true, prob_fake = collect_predictions(model, loader, device)
    metrics = {"run": run_name, "split": split, **compute_metrics(y_true, prob_fake)}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{run_name}_{split}.json").write_text(json.dumps(metrics, indent=2))
    plot_confusion(metrics["confusion_matrix"], out_dir / f"{run_name}_{split}_confusion.png",
                   f"{run_name} ({split})")

    print(json.dumps({k: v for k, v in metrics.items() if k != "confusion_matrix"}, indent=2))
    print("confusion matrix [[TN, FP], [FN, TP]]:", metrics["confusion_matrix"])


if __name__ == "__main__":
    main()
