"""Unified, seeded, resumable training and evaluation harness (Phases 2 & 4).

Usage:
  python train_eval.py --protocol protocol_o --models custom_cnn resnet18 ... --seeds 42 43 44 45 46
"""
import argparse
import csv
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from models import (
    MODEL_SPECS,
    audit_updated_params,
    build_model,
    snapshot_initial_params,
    verify_optimizer_coverage,
)

ARCHIVE_ROOT = Path(r"D:\College\Research paper (Y-)\CASTING\ml model\archive")
REV_DIR = Path(r"D:\College\Research paper (Y-)\CASTING\revision_v12")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Micro-batch sizes to stay strictly inside 4 GB dedicated VRAM with effective batch = 32
DEFAULT_BATCH_SIZES = {
    "custom_cnn": 32,
    "resnet18": 32,
    "efficientnet_b0": 32,
    "resnet50_last": 32,
    "resnet50_matched": 32,
    "ablation_a": 32,
    "ablation_b": 32,
    "vgg16": 16,      # bs=32 peaks at 3831 MB; bs=16 accum=2 avoids WDDM VRAM thrashing
    "cnn_vit": 16,    # bs=32 hits 3912 MB / 4096 MB and swaps to host RAM; bs=16 accum=2 keeps effective batch=32
    "cnn_vit_nope": 16,
    "deit_small": 32,
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ManifestDataset(Dataset):
    def __init__(self, rows: List[Dict], data_root: Path, transform):
        self.rows = rows
        self.data_root = data_root
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        p = self.data_root / r["rel_path"]
        img = Image.open(p).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(r["label"]), r["image_id"], r["rel_path"], r["group_id"]


def load_manifest(csv_path: Path):
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_sub = {"train": [], "val": [], "test": []}
    for r in rows:
        sub = r["subset"]
        if sub in by_sub:
            by_sub[sub].append(r)
    return by_sub


def get_transforms():
    train_tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.GaussianBlur(kernel_size=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.1),
    ])
    eval_tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tfm, eval_tfm


def evaluate_loader(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y, *_ in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            out = model(x)
            loss = criterion(out, y)
            loss_sum += loss.item() * x.size(0)
            preds = out.argmax(dim=1)
            correct += preds.eq(y).sum().item()
            total += x.size(0)
    return loss_sum / total, 100.0 * correct / total


def predict_loader(model, loader, device):
    model.eval()
    records = []
    with torch.no_grad():
        for x, y, ids, paths, gids in loader:
            x = x.to(device, non_blocking=True)
            logits = model(x)
            probs = F.softmax(logits, dim=1).cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()
            y_np = y.numpy()
            for i in range(len(ids)):
                records.append({
                    "image_id": ids[i],
                    "path": paths[i],
                    "group_id": gids[i],
                    "true_label": int(y_np[i]),
                    "pred_label": int(preds[i]),
                    "prob_acceptable": float(probs[i, 0]),
                    "prob_defective": float(probs[i, 1]),
                })
    return records


def train_one_run(
    protocol_name: str,
    model_name: str,
    seed: int,
    data_root: Path,
    manifest_path: Path,
    epochs: int = 15,
    patience: int = 5,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
    effective_batch: int = 32,
    micro_batch: int = None,
    force: bool = False,
):
    run_meta_path = REV_DIR / "results" / "runs" / protocol_name / f"{model_name}_seed{seed}.json"
    pred_csv_path = REV_DIR / "predictions" / protocol_name / model_name / f"seed{seed}.csv"
    ckpt_path = REV_DIR / "checkpoints" / protocol_name / f"{model_name}_seed{seed}.pth"
    audit_path = REV_DIR / "results" / f"param_audit_{protocol_name}_{model_name}_seed{seed}.json"

    if not force and run_meta_path.exists() and pred_csv_path.exists() and ckpt_path.exists():
        meta = json.loads(run_meta_path.read_text())
        if meta.get("done") is True:
            print(f"[SKIP] {protocol_name} | {model_name} | seed={seed} (already done)", flush=True)
            return meta

    for p in [run_meta_path, pred_csv_path, ckpt_path, audit_path]:
        p.parent.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if micro_batch is None:
        micro_batch = DEFAULT_BATCH_SIZES.get(model_name, 32)
    assert effective_batch % micro_batch == 0
    accum_steps = effective_batch // micro_batch

    splits = load_manifest(manifest_path)
    train_tfm, eval_tfm = get_transforms()
    train_ds = ManifestDataset(splits["train"], data_root, train_tfm)
    val_ds = ManifestDataset(splits["val"], data_root, eval_tfm)
    test_ds = ManifestDataset(splits["test"], data_root, eval_tfm)

    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=micro_batch, shuffle=True, num_workers=0,
        pin_memory=(device.type == "cuda"), generator=gen
    )
    val_loader = DataLoader(
        val_ds, batch_size=64, shuffle=False, num_workers=0,
        pin_memory=(device.type == "cuda")
    )
    test_loader = DataLoader(
        test_ds, batch_size=64, shuffle=False, num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    torch.cuda.empty_cache()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    model = build_model(model_name, pretrained=True).to(device)
    init_snap = snapshot_initial_params(model)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    total_params, trainable_params = verify_optimizer_coverage(model, optimizer)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    print(
        f"\n[RUN] {protocol_name} | {model_name} | seed={seed} | bs={micro_batch}x{accum_steps}={effective_batch} | "
        f"total={total_params:,} | trainable={trainable_params:,} | train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}",
        flush=True,
    )

    best_val_acc = -1.0
    best_epoch = -1
    patience_counter = 0
    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": [], "epoch_sec": []}
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad()
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0

        for step, (x, y, *_) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            out = model(x)
            raw_loss = criterion(out, y)
            loss_scaled = raw_loss / accum_steps
            loss_scaled.backward()

            if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):
                optimizer.step()
                optimizer.zero_grad()

            tr_loss_sum += raw_loss.item() * x.size(0)
            tr_correct += out.argmax(dim=1).eq(y).sum().item()
            tr_total += x.size(0)

        scheduler.step()
        train_loss = tr_loss_sum / tr_total
        train_acc = 100.0 * tr_correct / tr_total
        val_loss, val_acc = evaluate_loader(model, val_loader, criterion, device)
        ep_sec = time.perf_counter() - ep_t0

        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_loss, 6))
        history["train_acc"].append(round(train_acc, 4))
        history["val_loss"].append(round(val_loss, 6))
        history["val_acc"].append(round(val_acc, 4))
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))
        history["epoch_sec"].append(round(ep_sec, 2))

        mark = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), ckpt_path)
            mark = " <- BEST"
        else:
            patience_counter += 1

        print(
            f"  Ep {epoch:02d}/{epochs} ({ep_sec:.1f}s) | tr_loss={train_loss:.4f} tr_acc={train_acc:.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.2f}%{mark}",
            flush=True,
        )

        if patience_counter >= patience:
            print(f"  [EARLY STOP] epoch {epoch} (best={best_epoch}, val_acc={best_val_acc:.2f}%)", flush=True)
            break

    wall_sec = time.perf_counter() - t_start
    peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if device.type == "cuda" else 0.0

    # Parameter audit on best checkpoint (and end-of-training state)
    audit_end = audit_updated_params(model, init_snap)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
    audit_best = audit_updated_params(model, init_snap)

    # Evaluate on test set
    records = predict_loader(model, test_loader, device)
    with open(pred_csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["image_id", "path", "group_id", "true_label", "pred_label", "prob_acceptable", "prob_defective"],
        )
        w.writeheader()
        w.writerows(records)

    test_acc = 100.0 * sum(r["true_label"] == r["pred_label"] for r in records) / len(records)
    n_fn = sum(r["true_label"] == 1 and r["pred_label"] == 0 for r in records)
    n_fp = sum(r["true_label"] == 0 and r["pred_label"] == 1 for r in records)
    ckpt_size_mib = os.path.getsize(ckpt_path) / (1024 ** 2)

    audit_obj = {
        "protocol": protocol_name,
        "model": model_name,
        "seed": seed,
        "scope": MODEL_SPECS[model_name]["scope"],
        "best_epoch": best_epoch,
        "audit_best_checkpoint": audit_best,
        "audit_final_epoch": audit_end,
    }
    audit_path.write_text(json.dumps(audit_obj, indent=2))

    # Write model-level canonical audit JSON for seed 42
    if seed == 42 and protocol_name == "protocol_o":
        (REV_DIR / "results" / f"param_audit_{model_name}.json").write_text(json.dumps(audit_obj, indent=2))

    meta = {
        "done": True,
        "protocol": protocol_name,
        "model": model_name,
        "seed": seed,
        "config": {
            "lr": lr,
            "weight_decay": weight_decay,
            "epochs_max": epochs,
            "patience": patience,
            "effective_batch": effective_batch,
            "micro_batch": micro_batch,
            "accum_steps": accum_steps,
            "precision": "fp32",
            "scheduler": f"CosineAnnealingLR(T_max={epochs})",
            "data_root": str(data_root),
            "manifest_path": str(manifest_path),
        },
        "counts": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "total_params": total_params,
        "trainable_params": trainable_params,
        "updated_params_best": audit_best["updated_params"],
        "ckpt_size_mib": round(ckpt_size_mib, 4),
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 4),
        "test_acc": round(test_acc, 4),
        "test_fp": n_fp,
        "test_fn": n_fn,
        "wall_sec": round(wall_sec, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "history": history,
    }
    run_meta_path.write_text(json.dumps(meta, indent=2))
    print(
        f"  [DONE] test_acc={test_acc:.2f}% (FP={n_fp}, FN={n_fn}) | updated={audit_best['updated_params']:,}/{trainable_params:,} | "
        f"time={wall_sec:.1f}s | ckpt={ckpt_size_mib:.2f} MiB",
        flush=True,
    )
    del model, optimizer
    torch.cuda.empty_cache()
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True, help="e.g. protocol_o, protocol_g, hss_iad_casting")
    ap.add_argument("--manifest", required=True, help="Path to manifest CSV")
    ap.add_argument("--data-root", default=str(ARCHIVE_ROOT))
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--micro-batch", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    for model_name in args.models:
        for seed in args.seeds:
            train_one_run(
                protocol_name=args.protocol,
                model_name=model_name,
                seed=seed,
                data_root=Path(args.data_root),
                manifest_path=Path(args.manifest),
                epochs=args.epochs,
                patience=args.patience,
                micro_batch=args.micro_batch,
                force=args.force,
            )


if __name__ == "__main__":
    main()
