"""Phase 7: Vanilla input-gradient saliency maps (Figures 11 & 12) + Adebayo sanity check."""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt

from models import build_model

ARCHIVE_ROOT = Path(r"D:\College\Research paper (Y-)\CASTING\ml model\archive")
REV_DIR = Path(r"D:\College\Research paper (Y-)\CASTING\revision_v12")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def input_gradient_saliency(model: nn.Module, img_tensor: torch.Tensor, target_class: int = None) -> np.ndarray:
    """Unsigned max-across-channels vanilla input-gradient saliency normalized to [0, 1]."""
    model.eval()
    x = img_tensor.clone().detach().requires_grad_(True)
    logits = model(x)
    if target_class is None:
        target_class = int(logits.argmax(dim=1).item())
    model.zero_grad()
    logits[0, target_class].backward()
    sal = x.grad.detach().abs().max(dim=1)[0].squeeze().cpu().numpy()
    smin, smax = float(sal.min()), float(sal.max())
    if smax > smin:
        sal = (sal - smin) / (smax - smin)
    else:
        sal = np.zeros_like(sal)
    return sal


def denormalize(img_tensor: torch.Tensor) -> np.ndarray:
    arr = img_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    arr = IMAGENET_STD * arr + IMAGENET_MEAN
    return np.clip(arr, 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="protocol_o")
    ap.add_argument("--model", default="cnn_vit")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = REV_DIR / "checkpoints" / args.protocol / f"{args.model}_seed{args.seed}.pth"
    pred_csv = REV_DIR / "predictions" / args.protocol / args.model / f"seed{args.seed}.csv"
    fig_dir = REV_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(args.model, pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
    model.to(device).eval()

    eval_tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN.tolist(), IMAGENET_STD.tolist()),
    ])

    with open(pred_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["true_label"] = int(r["true_label"])
        r["pred_label"] = int(r["pred_label"])
        r["prob_defective"] = float(r["prob_defective"])
        r["prob_acceptable"] = float(r["prob_acceptable"])
        r["conf"] = r["prob_defective"] if r["pred_label"] == 1 else r["prob_acceptable"]

    # Compute saliency for ALL test images (715 takes ~15-20s on RTX 3050)
    sal_def, sal_ok = [], []
    all_sals = {}
    for r in rows:
        im = Image.open(ARCHIVE_ROOT / r["path"]).convert("RGB")
        t = eval_tfm(im).unsqueeze(0).to(device)
        sal = input_gradient_saliency(model, t, target_class=r["pred_label"])
        all_sals[r["image_id"]] = (sal, t.cpu())
        if r["pred_label"] == 1:
            sal_def.append(sal)
        else:
            sal_ok.append(sal)

    rng = random.Random(42)
    tps = [r for r in rows if r["true_label"] == 1 and r["pred_label"] == 1]
    tns = [r for r in rows if r["true_label"] == 0 and r["pred_label"] == 0]
    fps = [r for r in rows if r["true_label"] == 0 and r["pred_label"] == 1]
    fns = [r for r in rows if r["true_label"] == 1 and r["pred_label"] == 0]

    rng.shuffle(tps)
    rng.shuffle(tns)
    rng.shuffle(fps)
    rng.shuffle(fns)

    sel_tp = tps[:4]
    sel_tn = tns[:4]
    sel_err = (fps[:4] + fns[:4])

    # Figure 11: Stratified examples (4 TP, 4 TN, plus all/up to 8 misclassified) in 4-col grid for >=8pt printed text
    panels = [("TP: Def→Def", r) for r in sel_tp] + [("TN: OK→OK", r) for r in sel_tn]
    for r in sel_err:
        tag = "FP: OK→Def" if r["true_label"] == 0 else "FN: Def→OK"
        panels.append((tag, r))

    ncols = 4
    nrows = (len(panels) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(9.2, 2.55 * nrows + 0.5))
    axes = np.atleast_2d(axes)
    for idx in range(nrows * ncols):
        ax = axes[idx // ncols, idx % ncols]
        if idx >= len(panels):
            ax.axis("off")
            continue
        tag, r = panels[idx]
        sal, t_cpu = all_sals[r["image_id"]]
        img_np = denormalize(t_cpu)
        ax.imshow(img_np)
        ax.imshow(sal, cmap="jet", alpha=0.5, interpolation="bilinear")
        ax.axis("off")
        color = "#1b5e20" if r["true_label"] == r["pred_label"] else "#b71c1c"
        ax.set_title(
            f"{tag} ({r['conf']:.1%})\n{Path(r['path']).name}",
            fontsize=11.8, fontweight="bold", color=color, pad=6,
        )
    fig.suptitle(
        f"Exploratory Vanilla Input-Gradient Saliency ({args.model.upper()}, {args.protocol}, seed={args.seed})\n"
        f"Stratified sample (4 TP, 4 TN) + all misclassified ({len(fps)} FP, {len(fns)} FN)",
        fontsize=13.2, fontweight="bold", y=0.985,
    )
    fig.subplots_adjust(top=0.87, bottom=0.02, left=0.02, right=0.98, hspace=0.34, wspace=0.08)
    fig.savefig(fig_dir / "fig11_saliency_examples.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 12: Class-averaged maps across ALL test images (both predicted classes) + 4 Def + 4 OK examples
    avg_def = np.mean(sal_def, axis=0) if sal_def else np.zeros((224, 224))
    avg_ok = np.mean(sal_ok, axis=0) if sal_ok else np.zeros((224, 224))

    fig = plt.figure(figsize=(9.0, 7.2))
    gs = fig.add_gridspec(3, 4, hspace=0.32, wspace=0.14)

    ax1 = fig.add_subplot(gs[0, :2])
    im1 = ax1.imshow(avg_def, cmap="hot", interpolation="bilinear")
    ax1.set_title(f"Mean Saliency — Defective (n = {len(sal_def)})", fontsize=12.4, fontweight="bold", pad=6)
    ax1.axis("off")
    cb1 = plt.colorbar(im1, ax=ax1, fraction=0.046)
    cb1.ax.tick_params(labelsize=11.5)

    ax2 = fig.add_subplot(gs[0, 2:])
    im2 = ax2.imshow(avg_ok, cmap="hot", interpolation="bilinear")
    ax2.set_title(f"Mean Saliency — Acceptable (n = {len(sal_ok)})", fontsize=12.4, fontweight="bold", pad=6)
    ax2.axis("off")
    cb2 = plt.colorbar(im2, ax=ax2, fraction=0.046)
    cb2.ax.tick_params(labelsize=11.5)

    # Row 2: 4 random Defective images; Row 3: 4 random Acceptable images
    all_def = [r for r in rows if r["true_label"] == 1]
    all_ok = [r for r in rows if r["true_label"] == 0]
    rng.shuffle(all_def)
    rng.shuffle(all_ok)
    grid_rows = all_def[:4] + all_ok[:4]
    for idx, r in enumerate(grid_rows):
        ax = fig.add_subplot(gs[1 + idx // 4, idx % 4])
        sal, t_cpu = all_sals[r["image_id"]]
        ax.imshow(denormalize(t_cpu))
        ax.imshow(sal, cmap="jet", alpha=0.5, interpolation="bilinear")
        ax.axis("off")
        lbl_t = "Def" if r["true_label"] == 1 else "OK"
        lbl_p = "Def" if r["pred_label"] == 1 else "OK"
        color = "#1b5e20" if r["true_label"] == r["pred_label"] else "#b71c1c"
        ax.set_title(f"T:{lbl_t} | P:{lbl_p} ({r['conf']:.1%})", fontsize=11.6, fontweight="bold", color=color, pad=5)

    fig.suptitle(
        f"Class-Averaged Input-Gradient Saliency Across All {len(rows)} Test Images ({args.model.upper()}, seed={args.seed})\n"
        f"Exploratory unsigned input-gradient magnitude (qualitative visualization only)",
        fontsize=13.2, fontweight="bold", y=0.985,
    )
    fig.subplots_adjust(top=0.87, bottom=0.02, left=0.02, right=0.96)
    fig.savefig(fig_dir / "fig12_saliency_class_avg.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Adebayo et al. (2018) cascading randomization sanity check on 50 stratified random images (25 def, 25 ok)
    sample_50 = all_def[:25] + all_ok[:25]
    # 1. Head-only randomization
    torch.manual_seed(998)
    model_head = build_model(args.model, pretrained=False)
    model_head.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
    for m in model_head.classifier.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    model_head.to(device).eval()

    # 2. Full model randomization
    torch.manual_seed(999)
    model_full = build_model(args.model, pretrained=False).to(device).eval()

    head_spearman, head_ssim = [], []
    full_spearman, full_ssim = [], []
    for r in sample_50:
        sal_orig, t_cpu = all_sals[r["image_id"]]
        t = t_cpu.to(device)
        sal_h = input_gradient_saliency(model_head, t, target_class=r["pred_label"])
        sal_f = input_gradient_saliency(model_full, t, target_class=r["pred_label"])
        head_spearman.append(float(spearmanr(sal_orig.ravel(), sal_h.ravel()).statistic))
        full_spearman.append(float(spearmanr(sal_orig.ravel(), sal_f.ravel()).statistic))
        head_ssim.append(float(ssim(sal_orig, sal_h, data_range=1.0)))
        full_ssim.append(float(ssim(sal_orig, sal_f, data_range=1.0)))

    summary = {
        "protocol": args.protocol,
        "model": args.model,
        "seed": args.seed,
        "n_test_total": len(rows),
        "n_pred_defective": len(sal_def),
        "n_pred_acceptable": len(sal_ok),
        "n_fp": len(fps),
        "n_fn": len(fns),
        "fig11_selected_ids": [r["image_id"] for _, r in panels],
        "fig12_sample_ids": [r["image_id"] for r in grid_rows],
        "adebayo_sanity_check_n50": {
            "head_randomized_spearman_mean": round(float(np.mean(head_spearman)), 4),
            "head_randomized_spearman_sd": round(float(np.std(head_spearman, ddof=1)), 4),
            "head_randomized_ssim_mean": round(float(np.mean(head_ssim)), 4),
            "full_randomized_spearman_mean": round(float(np.mean(full_spearman)), 4),
            "full_randomized_spearman_sd": round(float(np.std(full_spearman, ddof=1)), 4),
            "full_randomized_ssim_mean": round(float(np.mean(full_ssim)), 4),
        },
    }
    (REV_DIR / "results" / "saliency_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
