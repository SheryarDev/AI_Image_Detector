# Real or AI-generated? Image Detector

MSc Deep Learning course project, TH Bingen.
Binary image classification (REAL / FAKE) on CIFAKE using a simple CNN baseline and a fine-tuned ResNet-18, plus robustness tests and Grad-CAM.

## Structure
- `configs/` hyperparameters (YAML)
- `data/` download script and `splits.csv` only (no raw data in Git)
- `src/` dataset, models, training, evaluation, robustness
- `notebooks/` exploration and result plots
- `results/` metrics, plots, heatmaps
- `docs/` model card, results, training logs

## Reproduce
Seed 42 everywhere. Run all commands from the repo root. Labels: REAL = 0, FAKE = 1.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**1. Data** (needs a Kaggle account, about 100 MB; links the data as `data/CIFAKE`)
```bash
python data/download_data.py
python -m src.dataset data/CIFAKE        # writes data/splits.csv (90/10 train/val, stratified)
```

**2. Baseline CNN**
```bash
# sanity check: should reach about 100% accuracy on 100 images
python -m src.train --config configs/baseline_cnn.yaml --data-root data/CIFAKE --subset 100 --epochs 30
# full training (add --wandb to log to Weights & Biases)
python -m src.train --config configs/baseline_cnn.yaml --data-root data/CIFAKE --wandb
python -m src.evaluate --config configs/baseline_cnn.yaml --checkpoint checkpoints/baseline_cnn/best.pt --data-root data/CIFAKE
```

**3. ResNet-18** (stage 1: head only, stage 2: all layers from stage 1 weights)
```bash
python -m src.train --config configs/resnet18_stage1.yaml --data-root data/CIFAKE --run-name r18_s1 --wandb
python -m src.train --config configs/resnet18_stage2.yaml --data-root data/CIFAKE --run-name r18_s2 \
    --init checkpoints/r18_s1/best.pt --wandb
python -m src.evaluate --config configs/resnet18_stage2.yaml --checkpoint checkpoints/r18_s2/best.pt --data-root data/CIFAKE
```

**4. Final test and robustness** (test set: run once, after all tuning is finished)
```bash
python -m src.evaluate --config configs/baseline_cnn.yaml --checkpoint checkpoints/baseline_cnn/best.pt --data-root data/CIFAKE --final
python -m src.evaluate --config configs/resnet18_stage2.yaml --checkpoint checkpoints/r18_s2/best.pt --data-root data/CIFAKE --final
python -m src.robustness --data-root data/CIFAKE --final \
    --model cnn=configs/baseline_cnn.yaml:checkpoints/baseline_cnn/best.pt \
    --model resnet=configs/resnet18_stage2.yaml:checkpoints/r18_s2/best.pt
```

Outputs: checkpoints in `checkpoints/` (git-ignored), metrics and plots in `results/`.
Grad-CAM heatmaps: not implemented yet.

## Documentation checklist
Models, all hyperparameters, data properties, training process, metrics.
