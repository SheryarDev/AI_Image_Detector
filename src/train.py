"""Training script for the baseline CNN and ResNet-18 (both stages).

Examples:
    # baseline CNN
    python -m src.train --config configs/baseline_cnn.yaml --data-root /path/to/CIFAKE

    # sanity check: should reach ~100% train accuracy on 100 images
    python -m src.train --config configs/baseline_cnn.yaml --data-root ... --subset 100 --epochs 30

    # ResNet-18: stage 1 (head only), then stage 2 starting from stage 1 weights
    python -m src.train --config configs/resnet18_stage1.yaml --data-root ... --run-name r18_s1
    python -m src.train --config configs/resnet18_stage2.yaml --data-root ... --run-name r18_s2 \
        --init checkpoints/r18_s1/best.pt

Decisions use the validation set only. The test set is never touched here.
Model selection / early stopping: lowest validation loss.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset

from src.dataset import get_loaders
from src.models import build_model, count_parameters, set_resnet_stage, trainable_parameters


def set_seed(seed: int) -> None:
    """Fix all random sources for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Prefer CUDA, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """One pass over loader. Trains if optimizer is given, else evaluates.

    Returns (mean loss, accuracy). Prediction rule: sigmoid(logit) > 0.5 -> FAKE,
    i.e. logit > 0.
    """
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += ((logits > 0).float() == y).sum().item()
            n += x.size(0)
    return total_loss / n, correct / n


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML config in configs/")
    parser.add_argument("--data-root", required=True, help="CIFAKE root (contains train/ and test/)")
    parser.add_argument("--splits", default="data/splits.csv")
    parser.add_argument("--run-name", default=None, help="name of the output folder (default: config name)")
    parser.add_argument("--init", default=None, help="checkpoint to start from (e.g. ResNet stage 1 best.pt)")
    parser.add_argument("--subset", type=int, default=None, help="train on only N images (sanity check)")
    parser.add_argument("--epochs", type=int, default=None, help="override max epochs from config")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--wandb", action="store_true", help="log the run to Weights & Biases")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    run_name = args.run_name or Path(args.config).stem
    out_dir = Path("checkpoints") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(cfg["seed"])
    device = get_device()
    is_resnet = cfg["model"] == "resnet18"

    # ---- data (same saved split for every model)
    train_loader, val_loader, _ = get_loaders(
        args.data_root, args.splits, batch_size=cfg["batch_size"],
        image_size=cfg["image_size"], imagenet=is_resnet,
        num_workers=args.num_workers, seed=cfg["seed"],
    )
    if args.subset:
        # random sample (splits.csv is ordered by class, so the first N rows would be one class)
        idx = random.Random(cfg["seed"]).sample(range(len(train_loader.dataset)), args.subset)
        sub = Subset(train_loader.dataset, idx)
        train_loader = DataLoader(sub, batch_size=cfg["batch_size"], shuffle=True)
        val_loader = train_loader  # sanity check: can the model memorise?

    # ---- model
    model = build_model(cfg["model"], pretrained=is_resnet)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu"))
    if is_resnet:
        set_resnet_stage(model, cfg["stage"])
    model.to(device)

    # ---- optimisation
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(trainable_parameters(model), lr=cfg["lr"])
    max_epochs = args.epochs or cfg.get("max_epochs") or cfg["epochs"]
    scheduler = None
    if cfg.get("scheduler") == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    patience = cfg.get("early_stopping_patience")  # None = no early stopping
    if args.subset:
        patience = None  # sanity check must run all epochs

    if args.wandb:
        import wandb
        wandb.init(project="real-vs-ai", name=run_name, config={**cfg, "subset": args.subset})

    print(f"device={device} params={count_parameters(model):,} "
          f"trainable={sum(p.numel() for p in trainable_parameters(model)):,}")

    # ---- training loop
    history, best_val, bad_epochs = [], float("inf"), 0
    for epoch in range(1, max_epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, loss_fn, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, loss_fn, device)
        if scheduler:
            scheduler.step()
        row = dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc)
        history.append(row)
        print(f"epoch {epoch:3d} | train {tr_loss:.4f} / {tr_acc:.4f} | val {va_loss:.4f} / {va_acc:.4f}")
        if args.wandb:
            wandb.log(row)

        if va_loss < best_val:  # save best model by validation loss
            best_val, bad_epochs = va_loss, 0
            torch.save(model.state_dict(), out_dir / "best.pt")
        else:
            bad_epochs += 1
            if patience and bad_epochs >= patience:
                print(f"early stopping: no val loss improvement for {patience} epochs")
                break

    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    print(f"best val loss {best_val:.4f}; saved to {out_dir}/best.pt")
    if args.wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
