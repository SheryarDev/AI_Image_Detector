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
```bash
pip install -r requirements.txt
```
Per-step commands: TODO (fill in as scripts are written).

## Documentation checklist
Models, all hyperparameters, data properties, training process, metrics.
