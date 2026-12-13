# Reproducibility Package — Casting Defect Classification (CNN–ViT Fusion Revision v12)

GitHub Repository: https://github.com/yashkumarkhairnar-byte/casting-defect-cnn-vit-benchmark  
Checkpoints: Key Protocol O Seed-42 weights (< 95 MiB) are published directly in `checkpoints/protocol_o/`; `checkpoints/SHA256SUMS.txt` indexes all 128 files (11.46 GiB across all seeds and protocols).

## 1. Environment Setup
Tested on Windows 11 with Python 3.14 / PyTorch 2.11.0+cu128 (`NVIDIA GeForce RTX 3050 Laptop GPU`, 4 GB VRAM).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. Quick Verification: Rebuild All Manuscript Tables & Figures From Predictions (No GPU Needed)
```powershell
python scripts\reproduce_tables.py
```
Outputs `results/summary_metrics.csv`, `results/per_seed_metrics.csv`, `results/mcnemar_summary.csv`, `results/paper_tables.json`, `results/paper_tables.md`, and Figures 3–10 & 13–16 directly from `predictions/`.

## 3. Full End-to-End Pipeline (Datasets Required)
1. Download the Dabhi Casting Product Image Dataset (`https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product`) and HSS-IAD (`Casting_class1–3`, Wang et al., IEEE ICME 2025, `arXiv:2504.12689`).
2. Verify split integrity (zero duplicate path/hash/cluster overlap): `python scripts\test_splits.py`.
3. Train models per `configs/*.yaml` (`train_eval.py`, `train_classical_hog.py`) across seeds `42–46` (note micro-batch `16 x 2` gradient accumulation for `cnn_vit` and `vgg16` on 4 GB VRAM).
4. Run latency/robustness (`eval_robustness_latency.py`), calibration/ECE (`eval_calibration_ece.py`), saliency & Adebayo sanity check (`phase7_saliency.py`), and `scripts\reproduce_tables.py`.
