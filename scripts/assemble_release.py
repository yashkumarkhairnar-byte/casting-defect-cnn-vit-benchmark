"""Phase 10: Assemble complete reproducibility package under final/release/, compute checkpoint SHA-256 checksums, and verify clean table reproduction."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

REV_DIR = Path(__file__).resolve().parent.parent
REL_DIR = REV_DIR / "final" / "release"
CKPT_ROOT = REV_DIR / "checkpoints"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_tree_clean(src: Path, dst: Path, exclude_names: set[str] | None = None) -> int:
    if dst.exists():
        shutil.rmtree(dst)
    cnt = 0
    for p in src.rglob("*"):
        if "__pycache__" in p.parts or p.suffix == ".pyc" or (exclude_names and p.name in exclude_names):
            continue
        rel = p.relative_to(src)
        target = dst / rel
        if p.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)
            cnt += 1
    return cnt


def write_configs(cfg_dir: Path) -> None:
    cfg_dir.mkdir(parents=True, exist_ok=True)
    shared = (
        "optimizer: AdamW\n"
        "lr: 1.0e-4\n"
        "weight_decay: 1.0e-5\n"
        "betas: [0.9, 0.999]\n"
        "scheduler: CosineAnnealingLR\n"
        "T_max: 15\n"
        "max_epochs: 15\n"
        "early_stopping_patience: 5\n"
        "early_stopping_metric: clean_val_accuracy\n"
        "precision: fp32\n"
        "effective_batch_size: 32\n"
        "microbatch_overrides:\n"
        "  cnn_vit: {batch_size: 16, grad_accum: 2}\n"
        "  vgg16: {batch_size: 16, grad_accum: 2}\n"
        "seeds: [42, 43, 44, 45, 46]\n"
        "image_size: [224, 224]\n"
        "hog_image_size: [128, 128]\n"
        "train_augmentations: [rotate_deg_15, hflip_p0.5, jitter_0.2, gaussian_blur_k3, random_erase_p0.1]\n"
    )
    (cfg_dir / "protocol_o.yaml").write_text(
        "protocol: protocol_o\n"
        "manifest: splits/protocol_o.csv\n"
        "description: Official 715 test folder; group-aware stratified 85/15 train/val split of 6,633 train folder (cos8 >= 0.996 proxy clusters)\n"
        "counts: {train: 5637, val: 996, test: 715}\n"
        "models: [custom_cnn, resnet18, vgg16, efficientnet_b0, resnet50_last, resnet50_matched, ablation_a, ablation_b, cnn_vit, deit_small, svm_hog, rf_hog]\n"
        + shared,
        encoding="utf-8",
    )
    (cfg_dir / "protocol_f.yaml").write_text(
        "protocol: protocol_f\n"
        "manifest: splits/protocol_f.csv\n"
        "description: Filtered official test excluding 111 near-duplicate items (cos8 >= 0.996 + exact SHA-256)\n"
        "counts: {excluded_near_dup: 111, test_clean: 604}\n",
        encoding="utf-8",
    )
    (cfg_dir / "protocol_g.yaml").write_text(
        "protocol: protocol_g\n"
        "manifest: splits/protocol_g.csv\n"
        "description: Cluster-grouped 70/15/15 stratified re-split over all 7,348 images (cos8 >= 0.996 proxy clusters)\n"
        "counts: {train: 5142, val: 1103, test: 1103}\n"
        "models: [custom_cnn, resnet50_matched, ablation_a, ablation_b, cnn_vit, deit_small, svm_hog, rf_hog]\n"
        + shared,
        encoding="utf-8",
    )
    (cfg_dir / "hss_iad.yaml").write_text(
        "protocol_zeroshot: hss_iad_zeroshot\n"
        "protocol_supervised: hss_iad_supervised\n"
        "manifest_zeroshot: splits/hss_iad_zeroshot.csv\n"
        "manifest_supervised: splits/hss_iad_casting_supervised.csv\n"
        "source: HSS-IAD Casting_class1-3 (Wang et al., IEEE ICME 2025, arXiv:2504.12689)\n"
        "supervised_counts: {train: 1309, val: 437, test: 437, test_defective: 19, test_acceptable: 418}\n"
        "models_supervised: [custom_cnn, resnet50_matched, ablation_a, ablation_b, cnn_vit, deit_small, svm_hog, rf_hog]\n"
        + shared,
        encoding="utf-8",
    )


PUBLISHED_SEED42_CKPTS = [
    "resnet50_matched_seed42.pth",
    "ablation_a_seed42.pth",
    "ablation_b_seed42.pth",
    "cnn_vit_seed42.pth",
    "deit_small_seed42.pth",
    "resnet18_seed42.pth",
    "resnet50_last_seed42.pth",
    "efficientnet_b0_seed42.pth",
    "rf_hog_seed42.pkl",
]


def build_checkpoints_manifest(ckpt_dir_out: Path) -> int:
    ckpt_dir_out.mkdir(parents=True, exist_ok=True)
    pub_out = ckpt_dir_out / "protocol_o"
    if pub_out.exists():
        shutil.rmtree(pub_out)
    pub_out.mkdir(parents=True, exist_ok=True)
    for fname in PUBLISHED_SEED42_CKPTS:
        src = CKPT_ROOT / "protocol_o" / fname
        if src.exists():
            shutil.copy2(src, pub_out / fname)

    lines = ["# SHA-256 Checksums for Trained Model Checkpoints (128 Total Artifacts)\n"]
    lines.append("# Format: <sha256>  <size_bytes>  <relative_path>\n")
    entries = []
    for f in sorted(CKPT_ROOT.rglob("*")):
        if f.is_file():
            rel = f.relative_to(CKPT_ROOT).as_posix()
            digest = sha256_file(f)
            sz = f.stat().st_size
            lines.append(f"{digest}  {sz:12d}  checkpoints/{rel}\n")
            entries.append((rel, sz, digest))
    (ckpt_dir_out / "SHA256SUMS.txt").write_text("".join(lines), encoding="utf-8")

    readme = (
        "# Model Checkpoints Archive (Direct Seed-42 Weights + SHA-256 Registry)\n\n"
        "The nine Protocol O Seed-42 checkpoints under 100 MiB are hosted directly in `checkpoints/protocol_o/` on GitHub "
        "(`resnet50_matched_seed42.pth`, `ablation_a_seed42.pth`, `ablation_b_seed42.pth`, `cnn_vit_seed42.pth`, "
        "`deit_small_seed42.pth`, `resnet18_seed42.pth`, `resnet50_last_seed42.pth`, `efficientnet_b0_seed42.pth`, and "
        "`rf_hog_seed42.pkl`) for immediate verification and inference.\n\n"
        f"Across all protocols and five seeds, the complete archive comprises {len(entries)} binary files totaling "
        f"{sum(e[1] for e in entries) / (1024**3):.2f} GiB. Files exceeding GitHub's 100 MiB object limit (`vgg16_seed42.pth` "
        "at 512.21 MiB, `svm_hog_seed42.pkl` at 200.41 MiB, `custom_cnn_seed42.pth` at 196.37 MiB) and the remaining seeds/protocols "
        "are SHA-256 indexed in [`SHA256SUMS.txt`](SHA256SUMS.txt) and available from the corresponding author upon request.\n\n"
        "- GitHub Repository: https://github.com/yashkumarkhairnar-byte/casting-defect-cnn-vit-benchmark\n"
    )
    (ckpt_dir_out / "README.md").write_text(readme, encoding="utf-8")
    return len(entries)


def write_readme_and_license() -> None:
    readme = (
        "# Reproducibility Package — Casting Defect Classification (CNN–ViT Fusion Revision v12)\n\n"
        "GitHub Repository: https://github.com/yashkumarkhairnar-byte/casting-defect-cnn-vit-benchmark  \n"
        "Checkpoints: Key Protocol O Seed-42 weights (< 95 MiB) are published directly in `checkpoints/protocol_o/`; "
        "`checkpoints/SHA256SUMS.txt` indexes all 128 files (11.46 GiB across all seeds and protocols).\n\n"
        "## 1. Environment Setup\n"
        "Tested on Windows 11 with Python 3.14 / PyTorch 2.11.0+cu128 (`NVIDIA GeForce RTX 3050 Laptop GPU`, 4 GB VRAM).\n\n"
        "```powershell\n"
        "python -m venv .venv\n"
        ".\\.venv\\Scripts\\Activate.ps1\n"
        "pip install -r requirements.txt\n"
        "```\n\n"
        "## 2. Quick Verification: Rebuild All Manuscript Tables & Figures From Predictions (No GPU Needed)\n"
        "```powershell\n"
        "python scripts\\reproduce_tables.py\n"
        "```\n"
        "Outputs `results/summary_metrics.csv`, `results/per_seed_metrics.csv`, `results/mcnemar_summary.csv`, "
        "`results/paper_tables.json`, `results/paper_tables.md`, and Figures 3–10 & 13–16 directly from `predictions/`.\n\n"
        "## 3. Full End-to-End Pipeline (Datasets Required)\n"
        "1. Download the Dabhi Casting Product Image Dataset (`https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product`) "
        "and HSS-IAD (`Casting_class1–3`, Wang et al., IEEE ICME 2025, `arXiv:2504.12689`).\n"
        "2. Verify split integrity (zero duplicate path/hash/cluster overlap): `python scripts\\test_splits.py`.\n"
        "3. Train models per `configs/*.yaml` (`train_eval.py`, `train_classical_hog.py`) across seeds `42–46` "
        "(note micro-batch `16 x 2` gradient accumulation for `cnn_vit` and `vgg16` on 4 GB VRAM).\n"
        "4. Run latency/robustness (`eval_robustness_latency.py`), calibration/ECE (`eval_calibration_ece.py`), "
        "saliency & Adebayo sanity check (`phase7_saliency.py`), and `scripts\\reproduce_tables.py`.\n"
    )
    (REL_DIR / "README.md").write_text(readme, encoding="utf-8")

    lic = (
        "MIT License\n\n"
        "Copyright (c) 2026 Manuscript Authors\n\n"
        "Permission is hereby granted, free of charge, to any person obtaining a copy of the source scripts, "
        "split manifests, configuration files, and evaluation outputs in this reproducibility repository to use, "
        "copy, modify, merge, publish, and distribute them subject to attribution.\n\n"
        "Third-Party Dataset Notice:\n"
        "- Dabhi Casting Product Image Dataset is distributed under Creative Commons CC BY-NC-ND 4.0 and is not "
        "redistributed here.\n"
        "- HSS-IAD Casting_class1-3 images are sourced from Wang et al. (IEEE ICME 2025, arXiv:2504.12689); "
        "users must verify upstream repository terms before redistribution.\n"
    )
    (REL_DIR / "LICENSE").write_text(lic, encoding="utf-8")


    git_ignore_lines = [
        ".venv/", "__pycache__/", "*.pyc", "*.pth", "*.pt", "*.joblib", "*.pkl",
        "!checkpoints/protocol_o/",
    ] + [f"!checkpoints/protocol_o/{fn}" for fn in PUBLISHED_SEED42_CKPTS] + [
        "results/hog_features_128.npz", "results/phase1_similarity_features.npz",
        "external_data/", "*.tmp", "",
    ]
    (REL_DIR / ".gitignore").write_text("\n".join(git_ignore_lines), encoding="utf-8")


def main() -> None:
    REL_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REV_DIR / "recon" / "pip_freeze.txt", REL_DIR / "requirements.txt")
    copy_tree_clean(REV_DIR / "scripts", REL_DIR / "scripts")
    copy_tree_clean(REV_DIR / "analysis", REL_DIR / "analysis")
    copy_tree_clean(REV_DIR / "splits", REL_DIR / "splits")
    copy_tree_clean(REV_DIR / "predictions", REL_DIR / "predictions")
    copy_tree_clean(REV_DIR / "results", REL_DIR / "results", exclude_names={"hog_features_128.npz", "phase1_similarity_features.npz"})
    copy_tree_clean(REV_DIR / "figures", REL_DIR / "figures")
    write_configs(REL_DIR / "configs")
    write_readme_and_license()
    n_ckpts = build_checkpoints_manifest(REL_DIR / "checkpoints")
    print(f"Assembled release package at {REL_DIR} with {n_ckpts} hashed checkpoints.")

    # Clean-state verification of reproduce_tables.py inside final/release/
    orig_tables = json.loads((REV_DIR / "results" / "paper_tables.json").read_text(encoding="utf-8"))
    for stale in ["paper_tables.json", "paper_tables.md", "summary_metrics.csv", "per_seed_metrics.csv", "mcnemar_summary.csv"]:
        p = REL_DIR / "results" / stale
        if p.exists():
            p.unlink()
    for fig in (REL_DIR / "figures").glob("fig*.png"):
        if any(fig.name.startswith(f"fig{k}_") for k in [3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15, 16]):
            fig.unlink()

    res = subprocess.run(
        [sys.executable, "-u", str(REL_DIR / "scripts" / "reproduce_tables.py")],
        cwd=str(REL_DIR),
        capture_output=True,
        text=True,
    )
    print(res.stdout)
    if res.returncode != 0:
        print(res.stderr)
        sys.exit(res.returncode)

    repro_tables = json.loads((REL_DIR / "results" / "paper_tables.json").read_text(encoding="utf-8"))
    assert repro_tables == orig_tables, "Mismatch between reproduced tables inside release/ and master results!"
    print("VERIFIED: Clean-state execution of release/scripts/reproduce_tables.py reproduced exact identical tables!")


if __name__ == "__main__":
    main()
