"""Phase 3: Legacy audit of the original saved .pth checkpoints on the 715 unique test images."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from scipy.stats import binomtest

ARCHIVE_ROOT = Path(r"D:\College\Research paper (Y-)\CASTING\ml model\archive")
LEGACY_CKPT_DIR = Path(r"D:\College\Research paper (Y-)\CASTING\ml model\checkpoints")
LEGACY_CSV = Path(r"D:\College\Research paper (Y-)\CASTING\ml model\results\metrics_comparison.csv")
REV_DIR = Path(r"D:\College\Research paper (Y-)\CASTING\revision_v12")
ALL_CSV = REV_DIR / "splits" / "all_images.csv"
OUT_PRED_DIR = REV_DIR / "predictions" / "legacy"
OUT_SUMMARY = REV_DIR / "results" / "legacy_audit_summary.json"


class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 28 * 28, 512),
            nn.ReLU(), nn.Dropout(0.5), nn.Linear(512, 2)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class LegacyCNNViTFusion(nn.Module):
    def __init__(self, num_classes=2, d_model=512, nhead=8, num_layers=4):
        super().__init__()
        resnet = models.resnet50(weights=None)
        self.backbone = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3,
        )
        self.channel_reduce = nn.Conv2d(1024, d_model, 1)
        self.pos_embed = nn.Parameter(torch.zeros(1, 196, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=2048,
            dropout=0.1, activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        f = self.channel_reduce(self.backbone(x))
        f = f.flatten(2).transpose(1, 2) + self.pos_embed
        f = self.transformer(f).mean(dim=1)
        return self.classifier(f)


def build_legacy_model(name: str):
    if name == "custom_cnn":
        return CustomCNN()
    if name == "resnet18":
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(512, 2)
        return m
    if name == "vgg16":
        m = models.vgg16(weights=None)
        m.classifier[6] = nn.Linear(4096, 2)
        return m
    if name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(1280, 2)
        return m
    if name == "resnet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Linear(2048, 2)
        return m
    if name == "cnn_vit":
        return LegacyCNNViTFusion()
    raise ValueError(name)


class TestDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        img = Image.open(ARCHIVE_ROOT / r["rel_path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(r["label"]), r["image_id"], r["rel_path"]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(ALL_CSV, encoding="utf-8") as f:
        test_rows = [r for r in csv.DictReader(f) if r["folder"] == "test"]
    assert len(test_rows) == 715

    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    loader = DataLoader(TestDataset(test_rows, tfm), batch_size=64, shuffle=False, num_workers=0)

    # Read previously reported halved counts
    reported = {}
    with open(LEGACY_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            reported[row["Model"]] = {
                "TP_halved": int(row["TP"]) // 2,
                "TN_halved": int(row["TN"]) // 2,
                "FP_halved": int(row["FP"]) // 2,
                "FN_halved": int(row["FN"]) // 2,
                "Accuracy_reported": float(row["Accuracy"]),
            }

    OUT_PRED_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    preds_by_model = {}

    for name in ["custom_cnn", "cnn_vit", "resnet18", "vgg16", "resnet50", "efficientnet_b0"]:
        ckpt = LEGACY_CKPT_DIR / f"best_{name}.pth"
        model = build_legacy_model(name)
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(sd, strict=True)
        model.to(device).eval()

        all_ids, all_paths, all_y, all_pred, all_p0, all_p1 = [], [], [], [], [], []
        with torch.no_grad():
            for x, y, ids, paths in loader:
                logits = model(x.to(device))
                probs = F.softmax(logits, dim=1).cpu().numpy()
                preds = logits.argmax(dim=1).cpu().numpy()
                all_ids.extend(ids)
                all_paths.extend(paths)
                all_y.extend(y.numpy().tolist())
                all_pred.extend(preds.tolist())
                all_p0.extend(probs[:, 0].tolist())
                all_p1.extend(probs[:, 1].tolist())

        out_csv = OUT_PRED_DIR / f"{name}.csv"
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "path", "true_label", "pred_label", "prob_acceptable", "prob_defective"])
            for row_vals in zip(all_ids, all_paths, all_y, all_pred, all_p0, all_p1):
                w.writerow(row_vals)

        y_arr = np.array(all_y)
        p_arr = np.array(all_pred)
        p1_arr = np.array(all_p1)
        tn, fp, fn, tp = confusion_matrix(y_arr, p_arr).ravel()
        rep = reported[name]
        matches_halved = (int(tp) == rep["TP_halved"] and int(tn) == rep["TN_halved"]
                          and int(fp) == rep["FP_halved"] and int(fn) == rep["FN_halved"])
        results[name] = {
            "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
            "Accuracy": round(100.0 * accuracy_score(y_arr, p_arr), 4),
            "Precision": round(100.0 * precision_score(y_arr, p_arr), 4),
            "Recall": round(100.0 * recall_score(y_arr, p_arr), 4),
            "Specificity": round(100.0 * tn / (tn + fp), 4),
            "F1": round(100.0 * f1_score(y_arr, p_arr), 4),
            "ROC_AUC": round(float(roc_auc_score(y_arr, p1_arr)), 6),
            "reported_halved": rep,
            "exact_match_with_reported_halved": matches_halved,
        }
        preds_by_model[name] = (y_arr, p_arr)
        del model
        torch.cuda.empty_cache()

    # Paired exact McNemar: cnn_vit vs resnet50
    y_ref, p_vit = preds_by_model["cnn_vit"]
    _, p_r50 = preds_by_model["resnet50"]
    c_vit = (p_vit == y_ref)
    c_r50 = (p_r50 == y_ref)
    b = int(np.sum(c_vit & ~c_r50))   # CNN-ViT right, ResNet50 wrong
    c = int(np.sum(~c_vit & c_r50))   # CNN-ViT wrong, ResNet50 right
    n11 = int(np.sum(c_vit & c_r50))
    n00 = int(np.sum(~c_vit & ~c_r50))
    p_exact = float(binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
    chi2_cc = float((abs(b - c) - 1) ** 2 / (b + c)) if (b + c) > 0 else 0.0

    summary = {
        "n_test_unique": 715,
        "models": results,
        "mcnemar_cnn_vit_vs_resnet50": {
            "both_correct": n11,
            "cnn_vit_correct_resnet50_wrong_b": b,
            "cnn_vit_wrong_resnet50_correct_c": c,
            "both_wrong": n00,
            "chi2_continuity_corrected": round(chi2_cc, 6),
            "p_value_exact_two_sided": p_exact,
        },
    }
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
