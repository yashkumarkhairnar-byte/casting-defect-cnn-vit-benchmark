"""Phase 5: Second dataset (HSS-IAD Casting_class1..3) independence audit, zero-shot transfer, and supervised evaluation."""
import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models, transforms

from models import build_model
from train_eval import ManifestDataset, get_transforms, train_one_run

ARCHIVE_ROOT = Path(r"D:\College\Research paper (Y-)\CASTING\ml model\archive")
REV_DIR = Path(r"D:\College\Research paper (Y-)\CASTING\revision_v12")
HSS_ROOT = REV_DIR / "external_data" / "HSS-IAD_Casting"
HSS_CSV = REV_DIR / "splits" / "hss_iad_casting_images.csv"
DABHI_CSV = REV_DIR / "splits" / "all_images.csv"
DABHI_NPZ = REV_DIR / "results" / "phase1_similarity_features.npz"
MANIFEST_SUP = REV_DIR / "splits" / "hss_iad_casting_supervised.csv"
OUT_AUDIT = REV_DIR / "results" / "phase5_hss_iad_audit.json"


def audit_independence_and_make_split():
    with open(HSS_CSV, encoding="utf-8") as f:
        hss_rows = list(csv.DictReader(f))
    with open(DABHI_CSV, encoding="utf-8") as f:
        dabhi_rows = list(csv.DictReader(f))

    dabhi_shas = {r["sha256"] for r in dabhi_rows}
    hss_shas = {r["sha256"] for r in hss_rows}
    exact_overlap = len(dabhi_shas & hss_shas)

    # Extract ResNet-50 embeddings for HSS-IAD and compare against Dabhi embeddings
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    r = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    backbone = nn.Sequential(*list(r.children())[:-1]).to(device).eval()
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    N = len(hss_rows)
    emb = np.zeros((N, 2048), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, N, 64):
            e = min(N, s + 64)
            imgs = torch.stack([tfm(Image.open(HSS_ROOT / hss_rows[i]["rel_path"]).convert("RGB")) for i in range(s, e)]).to(device)
            f = F.normalize(backbone(imgs).flatten(1), dim=1)
            emb[s:e] = f.cpu().numpy()

    dabhi_emb = np.load(DABHI_NPZ)["emb1"].astype(np.float32)
    sim_cross = emb @ dabhi_emb.T
    nn_cross = sim_cross.max(axis=1)

    # Also check within HSS-IAD for exact/near duplicates
    sim_self = emb @ emb.T
    np.fill_diagonal(sim_self, -1.0)
    nn_self = sim_self.max(axis=1)

    # Build stratified 60/20/20 split across all 2,183 images stratified by (part_family, label)
    rng = np.random.default_rng(42)
    buckets = defaultdict(list)
    for i, row in enumerate(hss_rows):
        buckets[(row["part_family"], int(row["label"]))].append(i)

    subsets = [""] * N
    for key, idxs in sorted(buckets.items()):
        idxs = np.array(idxs)
        rng.shuffle(idxs)
        n = len(idxs)
        n_test = max(1, int(round(0.20 * n)))
        n_val = max(1, int(round(0.20 * n)))
        n_train = n - n_test - n_val
        for j in idxs[:n_train]:
            subsets[j] = "train"
        for j in idxs[n_train:n_train + n_val]:
            subsets[j] = "val"
        for j in idxs[n_train + n_val:]:
            subsets[j] = "test"

    with open(MANIFEST_SUP, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["image_id", "rel_path", "part_family", "orig_split", "label_name", "label", "sha256", "group_id", "subset"],
        )
        w.writeheader()
        for row, sub in zip(hss_rows, subsets):
            w.writerow({
                "image_id": row["image_id"],
                "rel_path": row["rel_path"],
                "part_family": row["part_family"],
                "orig_split": row["orig_split"],
                "label_name": row["label_name"],
                "label": row["label"],
                "sha256": row["sha256"],
                "group_id": row["image_id"],
                "subset": sub,
            })

    split_counts = dict(Counter((s, r["label_name"]) for r, s in zip(hss_rows, subsets)))
    audit = {
        "total_images": N,
        "exact_sha256_overlap_with_dabhi": exact_overlap,
        "cross_dataset_resnet50_cos_max": round(float(nn_cross.max()), 4),
        "cross_dataset_resnet50_cos_p95": round(float(np.quantile(nn_cross, 0.95)), 4),
        "cross_dataset_resnet50_cos_median": round(float(np.median(nn_cross)), 4),
        "within_hss_nn_cos_max": round(float(nn_self.max()), 4),
        "within_hss_nn_cos_p95": round(float(np.quantile(nn_self, 0.95)), 4),
        "supervised_split_counts": {f"{k[0]}_{k[1]}": v for k, v in split_counts.items()},
    }
    OUT_AUDIT.write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


def run_zeroshot(models_list, seeds):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(HSS_CSV, encoding="utf-8") as f:
        # Official test split of HSS-IAD Casting_class1..3 (69 normal + 91 defective = 160 images)
        test_rows = [
            {**r, "group_id": r["part_family"]}
            for r in csv.DictReader(f)
            if r["orig_split"] == "test"
        ]
    _, eval_tfm = get_transforms()
    loader = DataLoader(ManifestDataset(test_rows, HSS_ROOT, eval_tfm), batch_size=64, shuffle=False, num_workers=0)

    for m in models_list:
        for s in seeds:
            ckpt = REV_DIR / "checkpoints" / "protocol_o" / f"{m}_seed{s}.pth"
            if not ckpt.exists():
                continue
            out_csv = REV_DIR / "predictions" / "hss_iad_zeroshot" / m / f"seed{s}.csv"
            if out_csv.exists():
                continue
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            model = build_model(m, pretrained=False)
            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
            model.to(device).eval()
            rows_out = []
            with torch.no_grad():
                for x, y, ids, paths, gids in loader:
                    logits = model(x.to(device))
                    probs = F.softmax(logits, dim=1).cpu().numpy()
                    preds = logits.argmax(dim=1).cpu().numpy()
                    for i in range(len(ids)):
                        rows_out.append([ids[i], paths[i], gids[i], int(y[i]), int(preds[i]), float(probs[i, 0]), float(probs[i, 1])])
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["image_id", "path", "group_id", "true_label", "pred_label", "prob_acceptable", "prob_defective"])
                w.writerows(rows_out)
            del model
            torch.cuda.empty_cache()
            acc = 100.0 * sum(r[3] == r[4] for r in rows_out) / len(rows_out)
            print(f"[ZERO-SHOT HSS-IAD] {m} seed={s}: acc={acc:.2f}% (n={len(rows_out)})", flush=True)


def run_supervised(models_list, seeds):
    for m in models_list:
        for s in seeds:
            train_one_run(
                protocol_name="hss_iad_supervised",
                model_name=m,
                seed=s,
                data_root=HSS_ROOT,
                manifest_path=MANIFEST_SUP,
                epochs=15,
                patience=5,
            )


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--zeroshot", action="store_true")
    ap.add_argument("--supervised", action="store_true")
    ap.add_argument("--models", nargs="+", default=["custom_cnn", "resnet50_matched", "ablation_a", "ablation_b", "cnn_vit", "deit_small"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    args = ap.parse_args()
    if args.audit:
        audit_independence_and_make_split()
    if args.zeroshot:
        run_zeroshot(args.models, args.seeds)
    if args.supervised:
        run_supervised(args.models, args.seeds)
