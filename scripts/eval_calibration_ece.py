"""Phase 4 (P2): Compute Expected Calibration Error (ECE) and validation-selected selective prediction."""
import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models import build_model
from train_eval import ManifestDataset, get_transforms, load_manifest

ARCHIVE_ROOT = Path(r"D:\College\Research paper (Y-)\CASTING\ml model\archive")
REV_DIR = Path(r"D:\College\Research paper (Y-)\CASTING\revision_v12")


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> Dict:
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accuracies = (preds == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bin_stats = []
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        if b == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc_b = float(accuracies[mask].mean())
            conf_b = float(confidences[mask].mean())
            gap = abs(acc_b - conf_b)
            ece += (cnt / n) * gap
            mce = max(mce, gap)
        else:
            acc_b, conf_b, gap = None, None, 0.0
        bin_stats.append({"bin": [float(lo), float(hi)], "count": cnt, "acc": acc_b, "conf": conf_b})
    # Negative log likelihood / Brier
    p_true = probs[np.arange(n), y_true]
    nll = float(-np.mean(np.log(np.clip(p_true, 1e-12, 1.0))))
    one_hot = np.eye(2)[y_true]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    return {"ece": round(float(ece), 6), "mce": round(float(mce), 6), "nll": round(nll, 6), "brier": round(brier, 6), "bins": bin_stats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="protocol_o")
    ap.add_argument("--manifest", default=str(REV_DIR / "splits" / "protocol_o.csv"))
    ap.add_argument("--data-root", default=str(ARCHIVE_ROOT))
    ap.add_argument("--models", nargs="+", default=["custom_cnn", "resnet50_last", "resnet50_matched", "ablation_a", "ablation_b", "cnn_vit", "deit_small"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_manifest(Path(args.manifest))
    _, eval_tfm = get_transforms()
    val_loader = DataLoader(ManifestDataset(splits["val"], Path(args.data_root), eval_tfm), batch_size=64, shuffle=False, num_workers=0)

    target_coverages = [1.0, 0.99, 0.98, 0.95, 0.90]
    all_runs = []

    for m in args.models:
        for s in args.seeds:
            ckpt = REV_DIR / "checkpoints" / args.protocol / f"{m}_seed{s}.pth"
            pred_csv = REV_DIR / "predictions" / args.protocol / m / f"seed{s}.csv"
            if not ckpt.exists() or not pred_csv.exists():
                continue
            model = build_model(m, pretrained=False)
            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
            model.to(device).eval()

            val_y, val_probs = [], []
            with torch.no_grad():
                for x, y, *_ in val_loader:
                    p = F.softmax(model(x.to(device)), dim=1).cpu().numpy()
                    val_probs.append(p)
                    val_y.append(y.numpy())
            val_probs = np.vstack(val_probs)
            val_y = np.concatenate(val_y)
            val_conf = val_probs.max(axis=1)
            val_ece = compute_ece(val_y, val_probs)

            df_te = pd.read_csv(pred_csv)
            te_y = df_te["true_label"].to_numpy(dtype=int)
            te_probs = df_te[["prob_acceptable", "prob_defective"]].to_numpy(dtype=float)
            te_conf = te_probs.max(axis=1)
            te_preds = df_te["pred_label"].to_numpy(dtype=int)
            te_ece = compute_ece(te_y, te_probs)

            # Select confidence threshold ONLY on val quantiles to achieve target coverage on val
            selective = []
            for cov_target in target_coverages:
                if cov_target >= 1.0:
                    tau = 0.0
                else:
                    tau = float(np.quantile(val_conf, 1.0 - cov_target))
                mask = te_conf >= tau
                n_kept = int(mask.sum())
                cov_te = n_kept / len(te_y)
                if n_kept > 0:
                    acc_kept = 100.0 * float((te_preds[mask] == te_y[mask]).mean())
                    fn_kept = int(np.sum((te_y[mask] == 1) & (te_preds[mask] == 0)))
                    fp_kept = int(np.sum((te_y[mask] == 0) & (te_preds[mask] == 1)))
                else:
                    acc_kept, fn_kept, fp_kept = 100.0, 0, 0
                selective.append({
                    "val_target_coverage": cov_target,
                    "val_threshold": round(tau, 6),
                    "test_coverage": round(cov_te, 4),
                    "test_kept": n_kept,
                    "test_rejected": int(len(te_y) - n_kept),
                    "test_acc_kept": round(acc_kept, 4),
                    "test_fp_kept": fp_kept,
                    "test_fn_kept": fn_kept,
                })

            all_runs.append({
                "protocol": args.protocol,
                "model": m,
                "seed": s,
                "val_calibration": val_ece,
                "test_calibration": te_ece,
                "selective_prediction": selective,
            })
            del model
            torch.cuda.empty_cache()

    out_path = REV_DIR / "results" / f"calibration_selective_{args.protocol}.json"
    out_path.write_text(json.dumps(all_runs, indent=2), encoding="utf-8")
    print(f"Saved {len(all_runs)} calibration/selective entries to {out_path}")


if __name__ == "__main__":
    main()
