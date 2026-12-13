"""Phase 8 & 10 Single-Source-of-Truth generator for ALL publication tables (JSON/CSV/MD) and Figures 3-10, 13-16."""
import csv
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score, confusion_matrix

REV_DIR = Path(__file__).resolve().parent.parent
ARCHIVE_ROOT = Path(r"D:\College\Research paper (Y-)\CASTING\ml model\archive")
RESULTS_DIR = REV_DIR / "results"
PRED_DIR = REV_DIR / "predictions"
FIG_DIR = REV_DIR / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

DISPLAY_NAMES = {
    "resnet50_matched": "ResNet-50 (Matched)",
    "ablation_a": "Ablation A (L3+GAP)",
    "deit_small": "DeiT-Small",
    "ablation_b": "Ablation B (L3+1x1)",
    "cnn_vit": "CNN-ViT Fusion",
    "resnet18": "ResNet-18",
    "resnet50_last": "ResNet-50 (L4 only)",
    "custom_cnn": "Custom 3-Layer CNN",
    "svm_hog": "SVM-HOG",
    "vgg16": "VGG-16",
    "efficientnet_b0": "EfficientNet-B0",
    "rf_hog": "RF-HOG",
}

MODEL_TYPES = {
    "resnet50_matched": "CNN (Full FT)",
    "ablation_a": "CNN Ablation (No ViT)",
    "deit_small": "ViT (Standalone)",
    "ablation_b": "CNN Ablation (+1x1)",
    "cnn_vit": "CNN + Transformer",
    "resnet18": "CNN (Last-stage FT)",
    "resnet50_last": "CNN (Last-stage FT)",
    "custom_cnn": "CNN (From Scratch)",
    "svm_hog": "Classical (HOG+RBF)",
    "vgg16": "CNN (Classifier FT)",
    "efficientnet_b0": "CNN (Last-stage FT)",
    "rf_hog": "Classical (HOG+RF)",
}

PALETTE = {
    "resnet50_matched": "#1f77b4",
    "ablation_a": "#2ca02c",
    "deit_small": "#9467bd",
    "ablation_b": "#17becf",
    "cnn_vit": "#d62728",
    "resnet18": "#ff7f0e",
    "resnet50_last": "#8c564b",
    "custom_cnn": "#e377c2",
    "svm_hog": "#7f7f7f",
    "vgg16": "#bcbd22",
    "efficientnet_b0": "#393b79",
    "rf_hog": "#636363",
}


def load_run_jsons(protocol: str) -> Dict[str, List[Dict]]:
    out = {}
    d = RESULTS_DIR / "runs" / protocol
    if not d.exists():
        return out
    for p in sorted(d.glob("*.json")):
        j = json.loads(p.read_text(encoding="utf-8"))
        out.setdefault(j["model"], []).append(j)
    return out


def fmt_ms(mean_v: float, sd_v: float, n_seeds: int, dec: int = 2) -> str:
    if n_seeds <= 1:
        return f"{mean_v:.{dec}f}"
    return f"{mean_v:.{dec}f} ± {sd_v:.{dec}f}"


def wilson_upper_pct(k: float, n: int, z: float = 1.959963984540054) -> float:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return 100.0 * min(1.0, center + half)


def generate_all(rev_dir: Path = REV_DIR):
    global REV_DIR, RESULTS_DIR, PRED_DIR, FIG_DIR
    REV_DIR = rev_dir
    RESULTS_DIR = rev_dir / "results"
    PRED_DIR = rev_dir / "predictions"
    FIG_DIR = rev_dir / "figures"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    sum_df = pd.read_csv(RESULTS_DIR / "summary_metrics.csv")
    seed_df = pd.read_csv(RESULTS_DIR / "per_seed_metrics.csv")
    mc_df = pd.read_csv(RESULTS_DIR / "mcnemar_summary.csv")
    lat_gpu = json.loads((RESULTS_DIR / "latency_protocol_o.json").read_text(encoding="utf-8"))
    runs_o = load_run_jsons("protocol_o")
    runs_g = load_run_jsons("protocol_g")
    leak_rows = json.loads((RESULTS_DIR / "neighbor_leakage_breakdown.json").read_text(encoding="utf-8"))
    leak_map = {r["model"]: r for r in leak_rows}
    rob_dir = RESULTS_DIR / "robustness" / "protocol_o"
    cal_path = RESULTS_DIR / "calibration_selective_protocol_o.json"
    cal_data = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else []
    p1_rep = json.loads((RESULTS_DIR / "phase1_clustering_report.json").read_text(encoding="utf-8"))

    # Parameter & size lookup per model
    param_info = {}
    for m, rlist in runs_o.items():
        r0 = sorted(rlist, key=lambda x: x["seed"])[0]
        if m in {"svm_hog", "rf_hog"}:
            sizes = [x["ckpt_size_mib"] for x in rlist]
            param_info[m] = {
                "total_m": "N/A",
                "trainable_m": "N/A",
                "updated_m": "N/A",
                "total_exact": None,
                "trainable_exact": None,
                "updated_exact": None,
                "size_mib": float(np.mean(sizes)),
                "lat_fwd_med": None,
                "lat_fwd_iqr": None,
                "lat_e2e_med": float(r0["latency_cpu"]["median_ms"]),
                "lat_e2e_iqr": float(r0["latency_cpu"]["iqr_ms"]),
                "lat_device": "CPU (incl. HOG)",
            }
        else:
            audit_p = RESULTS_DIR / f"param_audit_{m}.json"
            aud = json.loads(audit_p.read_text(encoding="utf-8")) if audit_p.exists() else {}
            tot = int(r0["total_params"])
            trn = int(r0["trainable_params"])
            upd = int(r0["updated_params_best"])
            lg = lat_gpu.get(m, {})
            param_info[m] = {
                "total_m": f"{tot / 1e6:.2f}",
                "trainable_m": f"{trn / 1e6:.2f}",
                "updated_m": f"{upd / 1e6:.2f}",
                "total_exact": tot,
                "trainable_exact": trn,
                "updated_exact": upd,
                "size_mib": float(r0["ckpt_size_mib"]),
                "lat_fwd_med": float(lg["forward_only"]["median_ms"]),
                "lat_fwd_iqr": float(lg["forward_only"]["iqr_ms"]),
                "lat_e2e_med": float(lg["end_to_end"]["median_ms"]),
                "lat_e2e_iqr": float(lg["end_to_end"]["iqr_ms"]),
                "lat_device": "GPU",
            }

    # Consistent ordering of Protocol O models: Accuracy desc, F1 desc, ROC-AUC desc, model name asc
    po_df = sum_df[sum_df["protocol"] == "protocol_o"].sort_values(
        ["accuracy_mean", "f1_mean", "roc_auc_mean", "model"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    pf_df = sum_df[sum_df["protocol"] == "protocol_f"].set_index("model")
    pg_df = sum_df[sum_df["protocol"] == "protocol_g"].sort_values(
        ["accuracy_mean", "f1_mean", "roc_auc_mean", "model"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    hss_sup = sum_df[sum_df["protocol"] == "hss_iad_supervised"].sort_values(
        ["accuracy_mean", "f1_mean", "roc_auc_mean", "model"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    hss_zs = sum_df[sum_df["protocol"] == "hss_iad_zeroshot"].sort_values(
        ["accuracy_mean", "f1_mean", "roc_auc_mean", "model"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)

    # =========================================================================
    # TABLES 1..12 (exact arrays matching final docx tables)
    # =========================================================================
    tables_exact = {}

    # Table 1: Top Models & Ablations (Protocol O, n=715, sorted consistently)
    t1_hdr = ["Model", "Accuracy (%)", "Precision (%)", "Recall (%)", "Specificity (%)", "F1-Score (%)", "ROC-AUC"]
    t1_rows = [t1_hdr]
    top_models_order = po_df["model"].tolist()[:8]  # top 8 including all ResNet/ViT/Custom CNN baselines
    for _, row in po_df[po_df["model"].isin(top_models_order)].iterrows():
        n = int(row["n_seeds"])
        t1_rows.append([
            DISPLAY_NAMES[row["model"]],
            fmt_ms(row["accuracy_mean"], row["accuracy_sd"], n),
            fmt_ms(row["precision_mean"], row["precision_sd"], n),
            fmt_ms(row["recall_mean"], row["recall_sd"], n),
            fmt_ms(row["specificity_mean"], row["specificity_sd"], n),
            fmt_ms(row["f1_mean"], row["f1_sd"], n),
            fmt_ms(row["roc_auc_mean"], row["roc_auc_sd"], n, dec=4),
        ])
    tables_exact["table_1"] = t1_rows

    # Table 2: Complete 12-row Protocol O Performance & Computational Characteristics
    t2_hdr = ["Model", "Type", "Accuracy (%)", "Precision (%)", "Recall (%)", "F1-Score (%)", "Latency Med (IQR) ms", "Trainable / Updated (M)", "Size (MiB)"]
    t2_rows = [t2_hdr]
    for _, row in po_df.iterrows():
        m = row["model"]
        n = int(row["n_seeds"])
        pi = param_info[m]
        if pi["lat_fwd_med"] is not None:
            lat_str = f"{pi['lat_fwd_med']:.2f} ({pi['lat_fwd_iqr']:.2f}) fwd / {pi['lat_e2e_med']:.2f} e2e"
        else:
            lat_str = f"{pi['lat_e2e_med']:.2f} ({pi['lat_e2e_iqr']:.2f}) CPU*"
        trn_str = "HOG+SVM" if m == "svm_hog" else ("HOG+RF" if m == "rf_hog" else f"{pi['trainable_m']} / {pi['updated_m']} ({pi['total_m']} tot)")
        t2_rows.append([
            DISPLAY_NAMES[m],
            MODEL_TYPES[m],
            fmt_ms(row["accuracy_mean"], row["accuracy_sd"], n),
            fmt_ms(row["precision_mean"], row["precision_sd"], n),
            fmt_ms(row["recall_mean"], row["recall_sd"], n),
            fmt_ms(row["f1_mean"], row["f1_sd"], n),
            lat_str,
            trn_str,
            f"{pi['size_mib']:.2f}",
        ])
    tables_exact["table_2"] = t2_rows

    # Table 3: Protocol O Multi-seed Error Counts, t-CI, Seed-42 Wilson CI, and Protocol F vs Leaked
    t3_hdr = ["Model", "Errors Mean ± SD (n=715)", "FP Mean / FN Mean", "95% t-CI Acc (%)", "Seed-42 Wilson 95% CI (%)", "Protocol F Clean (n=604)", "With Neighbor (n=111)"]
    t3_rows = [t3_hdr]
    for _, row in po_df.iterrows():
        m = row["model"]
        n = int(row["n_seeds"])
        f_r = pf_df.loc[m]
        lk = leak_map[m]
        err_str = f"{row['errors_mean']:.1f} ± {row['errors_sd']:.1f}" if n > 1 else f"{int(row['errors_mean'])}"
        tci_str = f"{row['accuracy_tci_low']:.2f}–{min(100.0, row['accuracy_tci_high']):.2f}" if n > 1 else "N/A (determ.)"
        wci_str = f"{row['seed0_wilson_low']:.2f}–{row['seed0_wilson_high']:.2f}"
        t3_rows.append([
            DISPLAY_NAMES[m],
            err_str,
            f"{row['FP_mean']:.1f} / {row['FN_mean']:.1f}",
            tci_str,
            wci_str,
            fmt_ms(f_r["accuracy_mean"], f_r["accuracy_sd"], n),
            fmt_ms(lk["with_neighbor_acc_mean"], lk["with_neighbor_acc_sd"], lk["n_seeds"]),
        ])
    tables_exact["table_3"] = t3_rows

    # Table 4: Exploratory Paired Exact McNemar Tests across Comparison Family (Protocol O)
    t4_hdr = ["Comparison (M1 vs M2)", "ΔAcc Mean (pp)", "95% t-CI ΔAcc", "Mean b / c (M1+ / M2+)", "Median Exact p", "Min–Max Exact p", "Median (Min) Holm p"]
    t4_rows = [t4_hdr]
    mc_o = mc_df[mc_df["protocol"] == "protocol_o"]
    for _, row in mc_o.iterrows():
        pair_lbl = f"{DISPLAY_NAMES[row['model1']]} vs {DISPLAY_NAMES[row['model2']]}"
        t4_rows.append([
            pair_lbl,
            f"{row['mean_acc_diff_pp']:+.3f}",
            f"[{row['tci_acc_diff_low']:+.3f}, {row['tci_acc_diff_high']:+.3f}]",
            f"{row['mean_b']:.1f} / {row['mean_c']:.1f}",
            f"{row['median_p_exact']:.4f}",
            f"{row['min_p_exact']:.4f}–{row['max_p_exact']:.4f}",
            f"{row['median_p_holm']:.4f} ({row['min_p_holm']:.4f})",
        ])
    tables_exact["table_4"] = t4_rows

    # Table 5: Measured Single-Image Throughput vs Illustrative Line-Rate Budgets (Replaces uninformative 15-60s conveyor budget)
    t5_hdr = ["Model", "Hardware Mode", "Forward Med (ms)", "End-to-End Med (ms)", "End-to-End Throughput (img/s)", "Illustrative 20 Parts/s (50 ms) Status", "Illustrative 50 Parts/s (20 ms) Status"]
    t5_rows = [t5_hdr]
    for m in ["resnet50_matched", "ablation_a", "ablation_b", "cnn_vit", "deit_small", "resnet18", "custom_cnn", "vgg16", "efficientnet_b0", "svm_hog", "rf_hog"]:
        pi = param_info[m]
        e2e = pi["lat_e2e_med"]
        fwd = f"{pi['lat_fwd_med']:.2f}" if pi["lat_fwd_med"] is not None else "N/A (CPU)"
        thr = 1000.0 / e2e
        t5_rows.append([
            DISPLAY_NAMES[m],
            pi["lat_device"],
            fwd,
            f"{e2e:.2f}",
            f"{thr:.1f}",
            "Within budget" if e2e <= 50.0 else "Exceeds budget",
            "Within budget" if e2e <= 20.0 else "Exceeds budget",
        ])
    tables_exact["table_5"] = t5_rows

    # Table 6: Footprint, Analytical INT8 Size, and Measured Host-GPU Status
    t6_hdr = ["Model", "FP32 Checkpoint (MiB)", "Analytical INT8 Est. (MiB)*", "Laptop RTX 3050 E2E (ms)", "Embedded Edge (Jetson / Mobile)"]
    t6_rows = [t6_hdr]
    for _, row in po_df.iterrows():
        m = row["model"]
        pi = param_info[m]
        sz = pi["size_mib"]
        int8_est = f"~{sz / 4.0:.2f}*" if m not in {"svm_hog", "rf_hog"} else "N/A (non-NN)"
        t6_rows.append([
            DISPLAY_NAMES[m],
            f"{sz:.2f}",
            int8_est,
            f"{pi['lat_e2e_med']:.2f} ({pi['lat_device']})",
            "Not tested empirically",
        ])
    tables_exact["table_6"] = t6_rows

    # Table 7: Confusion Counts Matrix on Protocol O (n=715 per seed; 5-seed sum = 3,575)
    t7_hdr = ["Model", "5-Seed TP / FN / TN / FP", "Seed-42 TP / FN / TN / FP", "False Alarm Rate (%)", "Missed Defect Rate (%)"]
    t7_rows = [t7_hdr]
    for m in ["resnet50_matched", "ablation_a", "deit_small", "ablation_b", "cnn_vit", "custom_cnn", "resnet18", "resnet50_last", "vgg16", "efficientnet_b0"]:
        sub = seed_df[(seed_df["protocol"] == "protocol_o") & (seed_df["model"] == m)].sort_values("seed")
        s42 = sub.iloc[0]
        tp5, fn5, tn5, fp5 = int(sub["TP"].sum()), int(sub["FN"].sum()), int(sub["TN"].sum()), int(sub["FP"].sum())
        fpr = 100.0 * fp5 / max(1, fp5 + tn5)
        fnr = 100.0 * fn5 / max(1, fn5 + tp5)
        t7_rows.append([
            DISPLAY_NAMES[m],
            f"{tp5} / {fn5} / {tn5} / {fp5}",
            f"{int(s42['TP'])} / {int(s42['FN'])} / {int(s42['TN'])} / {int(s42['FP'])}",
            f"{fpr:.2f}",
            f"{fnr:.2f}",
        ])
    tables_exact["table_7"] = t7_rows

    # Table 8: Shortened Quality-Control Summary (Measured Metrics + Illustrative Targets)
    cnn_vit_o = po_df[po_df["model"] == "cnn_vit"].iloc[0]
    res_m_o = po_df[po_df["model"] == "resnet50_matched"].iloc[0]
    abl_a_o = po_df[po_df["model"] == "ablation_a"].iloc[0]
    fn_w_Bounds = [
        wilson_upper_pct(float(r["FN_mean"]), 453)
        for r in (res_m_o, abl_a_o, cnn_vit_o)
    ]
    fn_ci_lo, fn_ci_hi = min(fn_w_Bounds), max(fn_w_Bounds)
    t8_rows = [
        ["Metric", "CNN-ViT Fusion (5-Seed)", "Matched ResNet-50 / Abl. A", "Illustrative Target", "Assessment"],
        ["Producer's Risk (FP Rate)", f"{100.0 - cnn_vit_o['specificity_mean']:.2f}% ({cnn_vit_o['FP_mean']:.1f}/262)", f"{100.0 - res_m_o['specificity_mean']:.2f}% / {100.0 - abl_a_o['specificity_mean']:.2f}%", "< 2.0%", "Met in offline test"],
        ["Consumer's Risk (FN Rate)", f"{100.0 - cnn_vit_o['recall_mean']:.2f}% ({cnn_vit_o['FN_mean']:.1f}/453)", f"{100.0 - res_m_o['recall_mean']:.2f}% / {100.0 - abl_a_o['recall_mean']:.2f}%", "< 1.0%", f"Not demonstrated (95% CI up to {fn_ci_lo:.2f}%–{fn_ci_hi:.2f}%)"],
        ["Precision / Recall", f"{cnn_vit_o['precision_mean']:.2f}% / {cnn_vit_o['recall_mean']:.2f}%", f"{res_m_o['precision_mean']:.2f}% / {res_m_o['recall_mean']:.2f}%", "> 98% / > 95%", "Met in offline test"],
        ["Measured E2E Latency (RTX 3050)", f"{param_info['cnn_vit']['lat_e2e_med']:.2f} ms (IQR {param_info['cnn_vit']['lat_e2e_iqr']:.2f})", f"{param_info['resnet50_matched']['lat_e2e_med']:.2f} / {param_info['ablation_a']['lat_e2e_med']:.2f} ms", "< 50 ms", "Met on host GPU; edge untested"],
        ["Checkpoint Footprint", f"{param_info['cnn_vit']['size_mib']:.2f} MiB", f"{param_info['resnet50_matched']['size_mib']:.2f} / {param_info['ablation_a']['size_mib']:.2f} MiB", "Target RAM", "Edge RAM untested"],
    ]
    tables_exact["table_8"] = t8_rows

    # Table 9: Verified Literature Comparison (R2.C.9 — verified against Diep 2025 PDF & Sundaram/Zeid PMC10058274)
    t9_rows = [
        ["Study", "Method", "Accuracy (%)", "Precision (%)", "Recall (%)", "Explainability", "Protocol / Deployment Notes"],
        ["Diep (2025) [8]", "HiDraNet", "99.82 (mean)", "99.83", "99.78", "None", "Dabhi 300x300; custom hierarchical CNN"],
        ["Sundaram & Zeid (2023) [46]", "Smart Quality Inspection CNN", "99.86", "99.62", "100.00", "None", "Dabhi dataset; shop-floor GUI prototype"],
        ["Gupta et al. (2023) [47]", "ResNet-50 Ensemble", "98.18", "99.89", "—", "None", "Dabhi 512x512 variant; as reported in [8, 47]"],
        ["Sambandam et al. (2023) [48]", "MobileNetV2", "98.17", "—", "—", "None", "4-class impeller task [8, 48]; not binary head-to-head"],
        ["This Work (Matched ResNet-50)", "ResNet-50 (conv1–L4, 5 seeds)", f"{res_m_o['accuracy_mean']:.2f} ± {res_m_o['accuracy_sd']:.2f}", f"{res_m_o['precision_mean']:.2f}", f"{res_m_o['recall_mean']:.2f}", "Exploratory only", "Protocols O/F/G + HSS-IAD; not field-validated"],
        ["This Work (Ablation A)", "ResNet-50 L3+GAP+MLP (5 seeds)", f"{abl_a_o['accuracy_mean']:.2f} ± {abl_a_o['accuracy_sd']:.2f}", f"{abl_a_o['precision_mean']:.2f}", f"{abl_a_o['recall_mean']:.2f}", "Exploratory only", "8.81 M params, 33.8 MiB; matches full fusion"],
        ["This Work (CNN-ViT Fusion)", "ResNet-50 L3 + 4L ViT (5 seeds)", f"{cnn_vit_o['accuracy_mean']:.2f} ± {cnn_vit_o['accuracy_sd']:.2f}", f"{cnn_vit_o['precision_mean']:.2f}", f"{cnn_vit_o['recall_mean']:.2f}", "Input-grad saliency", "Measured RTX 3050 latency; edge untested"],
    ]
    tables_exact["table_9"] = t9_rows

    # Table 10 (New): Fine-Tuning Scope & Programmatic Trainable-vs-Updated Parameter Audit (R3.4, R3.5, R2.C.12)
    t10_hdr = ["Model", "Adaptation Scope", "Micro-batch x Accum", "Total Params", "Trainable (requires_grad)", "Updated in Optimizer (best ckpt)", "Size (MiB)"]
    t10_rows = [t10_hdr]
    for _, row in po_df.iterrows():
        m = row["model"]
        if m in {"svm_hog", "rf_hog"}:
            continue
        pi = param_info[m]
        r0 = sorted(runs_o[m], key=lambda x: x["seed"])[0]
        from models import MODEL_SPECS
        t10_rows.append([
            DISPLAY_NAMES[m],
            MODEL_SPECS[m]["scope"],
            f"{r0['config']['micro_batch']} x {r0['config']['accum_steps']}",
            f"{pi['total_exact']:,}",
            f"{pi['trainable_exact']:,}",
            f"{pi['updated_exact']:,}",
            f"{pi['size_mib']:.2f}",
        ])
    tables_exact["table_10"] = t10_rows

    # Table 11 (New): Generalization Across Protocol O, Protocol F, and Cluster-Grouped Protocol G
    t11_hdr = ["Model", "Protocol O (n=715)", "Protocol F Clean (n=604)", "Protocol G Grouped (n=1,103)", "Protocol G F1 (%)", "Protocol G Errors Mean ± SD"]
    t11_rows = [t11_hdr]
    po_idx = po_df.set_index("model")
    for _, gr in pg_df.iterrows():
        m = gr["model"]
        n = int(gr["n_seeds"])
        pr = po_idx.loc[m]
        fr = pf_df.loc[m]
        t11_rows.append([
            DISPLAY_NAMES[m],
            fmt_ms(pr["accuracy_mean"], pr["accuracy_sd"], int(pr["n_seeds"])),
            fmt_ms(fr["accuracy_mean"], fr["accuracy_sd"], int(fr["n_seeds"])),
            fmt_ms(gr["accuracy_mean"], gr["accuracy_sd"], n),
            fmt_ms(gr["f1_mean"], gr["f1_sd"], n),
            f"{gr['errors_mean']:.1f} ± {gr['errors_sd']:.1f}" if n > 1 else f"{int(gr['errors_mean'])}",
        ])
    tables_exact["table_11"] = t11_rows

    # Table 12 (New): Second Independent Dataset HSS-IAD (Casting_class1-3) Zero-Shot (10 Deep) & Supervised Results
    t12_hdr = ["Model", "Zero-Shot Acc (%) (n=160)", "Zero-Shot ROC-AUC", "Supervised Acc (%) (n=437)", "Supervised Recall (%)", "Supervised F1 (%)", "Supervised ROC-AUC"]
    t12_rows = [t12_hdr]
    hz_idx = hss_zs.set_index("model")
    hs_seen = set()
    for _, sr in hss_sup.iterrows():
        m = sr["model"]
        hs_seen.add(m)
        n = int(sr["n_seeds"])
        if m in hz_idx.index:
            zr = hz_idx.loc[m]
            zs_acc = fmt_ms(zr["accuracy_mean"], zr["accuracy_sd"], int(zr["n_seeds"]))
            zs_auc = fmt_ms(zr["roc_auc_mean"], zr["roc_auc_sd"], int(zr["n_seeds"]), dec=3)
        else:
            zs_acc, zs_auc = "N/A", "N/A"
        t12_rows.append([
            DISPLAY_NAMES[m],
            zs_acc,
            zs_auc,
            fmt_ms(sr["accuracy_mean"], sr["accuracy_sd"], n),
            fmt_ms(sr["recall_mean"], sr["recall_sd"], n),
            fmt_ms(sr["f1_mean"], sr["f1_sd"], n),
            fmt_ms(sr["roc_auc_mean"], sr["roc_auc_sd"], n, dec=4),
        ])
    for _, zr in hss_zs.iterrows():
        m = zr["model"]
        if m in hs_seen:
            continue
        t12_rows.append([
            DISPLAY_NAMES[m],
            fmt_ms(zr["accuracy_mean"], zr["accuracy_sd"], int(zr["n_seeds"])),
            fmt_ms(zr["roc_auc_mean"], zr["roc_auc_sd"], int(zr["n_seeds"]), dec=3),
            "Not tuned",
            "Not tuned",
            "Not tuned",
            "Not tuned",
        ])
    tables_exact["table_12"] = t12_rows

    # Table 13 (New): Exploratory Paired Exact McNemar Tests on Protocol G & Supervised HSS-IAD
    t13_hdr = ["Protocol", "Comparison (M1 vs M2)", "ΔAcc Mean (pp)", "95% t-CI ΔAcc", "Mean b / c (M1+ / M2+)", "Median Exact p", "Min–Max Exact p", "Median (Min) Holm p [Sig/5]"]
    t13_rows = [t13_hdr]
    for proto_key, proto_lbl in [("protocol_g", "Protocol G (n=1,103)"), ("hss_iad_supervised", "HSS-IAD Sup. (n=437)")]:
        sub_mc = mc_df[mc_df["protocol"] == proto_key]
        for _, row in sub_mc.iterrows():
            pair_lbl = f"{DISPLAY_NAMES[row['model1']]} vs {DISPLAY_NAMES[row['model2']]}"
            sig_cnt = int(row["seeds_holm_sig_0_05"])
            n_s = int(row["n_seeds"])
            t13_rows.append([
                proto_lbl,
                pair_lbl,
                f"{row['mean_acc_diff_pp']:+.3f}",
                f"[{row['tci_acc_diff_low']:+.3f}, {row['tci_acc_diff_high']:+.3f}]",
                f"{row['mean_b']:.1f} / {row['mean_c']:.1f}",
                f"{row['median_p_exact']:.4f}",
                f"{row['min_p_exact']:.4f}–{row['max_p_exact']:.4f}",
                f"{row['median_p_holm']:.4f} ({row['min_p_holm']:.4f}) [{sig_cnt}/{n_s}]",
            ])
    tables_exact["table_13"] = t13_rows

    # Save tables JSON + Markdown
    out_tables = {
        "tables_exact": tables_exact,
        "summary_stats": {
            "protocol_o_n_models": int(len(po_df)),
            "protocol_g_n_models": int(len(pg_df)),
            "hss_sup_n_models": int(len(hss_sup)),
        },
        "calibration": cal_data,
        "clustering_report": p1_rep,
    }
    (RESULTS_DIR / "paper_tables.json").write_text(json.dumps(out_tables, indent=2), encoding="utf-8")

    md_lines = []
    for k, rows in tables_exact.items():
        md_lines.append(f"## {k}")
        md_lines.append("| " + " | ".join(rows[0]) + " |")
        md_lines.append("|" + "|".join(["---"] * len(rows[0])) + "|")
        for r in rows[1:]:
            md_lines.append("| " + " | ".join(str(x) for x in r) + " |")
        md_lines.append("")
    (RESULTS_DIR / "paper_tables.md").write_text("\n".join(md_lines), encoding="utf-8")

    # =========================================================================
    # FIGURES 3..10, 13..16
    # =========================================================================

    # Figure 3: Training & Validation Loss/Accuracy Curves across 5 seeds (Protocol O)
    # Canvas width 8.8 in -> 0.71x at 6.27 in (11.5pt -> 8.2pt printed, 13pt -> 9.2pt)
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.2))
    curve_models = ["cnn_vit", "ablation_a", "deit_small", "resnet50_matched", "custom_cnn"]
    epochs_grid = np.arange(1, 16)
    for m in curve_models:
        rlist = runs_o[m]
        for key, ax, ylab in [
            ("train_acc", axes[0, 0], "Training Accuracy (%)"),
            ("val_acc", axes[0, 1], "Validation Accuracy (%)"),
            ("train_loss", axes[1, 0], "Training Loss"),
            ("val_loss", axes[1, 1], "Validation Loss"),
        ]:
            mat = np.full((len(rlist), 15), np.nan)
            for si, r in enumerate(rlist):
                vals = r["history"][key]
                mat[si, :len(vals)] = vals
            valid = np.sum(~np.isnan(mat), axis=0) >= 1
            mean_v = np.nanmean(mat[:, valid], axis=0)
            sd_v = np.nanstd(mat[:, valid], axis=0, ddof=1)
            sd_v = np.nan_to_num(sd_v, 0.0)
            xs = epochs_grid[valid]
            ax.plot(xs, mean_v, label=DISPLAY_NAMES[m], color=PALETTE[m], linewidth=2)
            ax.fill_between(xs, mean_v - sd_v, mean_v + sd_v, color=PALETTE[m], alpha=0.14)
            ax.set_xlabel("Epoch", fontsize=11.8)
            ax.set_ylabel(ylab, fontsize=11.8)
            ax.tick_params(axis="both", labelsize=11.4)
            ax.grid(alpha=0.25)
    axes[0, 0].set_title("Training Accuracy (5-Seed Mean ± SD)", fontsize=12.2)
    axes[0, 1].set_title("Group-Split Validation Accuracy (Mean ± SD)", fontsize=12.2)
    axes[1, 0].set_title("Training Cross-Entropy Loss (Mean ± SD)", fontsize=12.2)
    axes[1, 1].set_title("Group-Split Validation Loss (Mean ± SD)", fontsize=12.2)
    axes[0, 1].set_ylim(82, 100.3)
    axes[0, 0].set_ylim(70, 100.5)
    axes[0, 1].legend(loc="lower right", fontsize=11.0, frameon=True)
    fig.suptitle("Training and Validation Convergence Under Cluster-Grouped Protocol O", fontsize=13.4, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(FIG_DIR / "fig3_training_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Protocol O Overall Accuracy Bar + Per-Seed Scatter
    # Canvas width 8.8 in -> 0.71x at 6.27 in (11.4-12pt -> ~8.1-8.5pt printed)
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    models_ord = po_df["model"].tolist()
    x = np.arange(len(models_ord))
    means = po_df["accuracy_mean"].to_numpy()
    sds = po_df["accuracy_sd"].to_numpy()
    colors = [PALETTE[m] for m in models_ord]
    bars = ax.bar(x, means, yerr=sds, capsize=4, color=colors, alpha=0.82, edgecolor="black", linewidth=0.6)
    for i, m in enumerate(models_ord):
        pts = seed_df[(seed_df["protocol"] == "protocol_o") & (seed_df["model"] == m)]["accuracy"].to_numpy()
        jitter = np.linspace(-0.14, 0.14, len(pts)) if len(pts) > 1 else np.array([0.0])
        lbl = "Individual Seeds (42–46)" if i == 0 else None
        ax.scatter(np.full_like(pts, i, dtype=float) + jitter, pts, color="black", s=24, zorder=5, label=lbl)
        y_top = max(float(means[i] + sds[i]), float(np.max(pts)))
        ax.text(i, y_top + 0.18, f"{means[i]:.2f}", ha="center", va="bottom", fontsize=11.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY_NAMES[m] for m in models_ord], rotation=28, ha="right", fontsize=11.6)
    ax.tick_params(axis="y", labelsize=11.6)
    ax.set_ylim(95.0, 101.0)
    ax.set_ylabel("Test Accuracy (%) [n = 715]", fontsize=12.2)
    ax.set_title("Protocol O Test Accuracy Across All 12 Models (5 Seeds ± SD)", fontsize=13.2, fontweight="bold")
    ax.legend(loc="lower left", fontsize=11.5, frameon=True)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_model_accuracy_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 5: Comparative Performance Heatmap
    # Canvas width 8.0 in -> 0.78x at 6.27 in (11-12.8pt -> ~8.6-10pt printed)
    hm_cols = ["accuracy_mean", "precision_mean", "recall_mean", "specificity_mean", "f1_mean", "roc_auc_mean"]
    hm_data = po_df[hm_cols].copy()
    hm_data["roc_auc_mean"] = hm_data["roc_auc_mean"] * 100.0
    hm_data.columns = ["Accuracy", "Precision", "Recall", "Specificity", "F1-Score", "ROC-AUC (×100)"]
    hm_data.index = [DISPLAY_NAMES[m] for m in po_df["model"]]
    fig, ax = plt.subplots(figsize=(8.0, 5.6))
    sns.heatmap(hm_data, annot=True, fmt=".2f", cmap="YlGnBu", vmin=95.5, vmax=100.0, linewidths=0.5,
                annot_kws={"size": 11.2, "weight": "bold"}, ax=ax, cbar_kws={"label": "Score (%)"})
    ax.tick_params(axis="both", labelsize=11.2)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=18, ha="right", fontsize=11.2)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=11.2)
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=11.0)
    cbar.set_label("Score (%)", fontsize=11.5)
    ax.set_title("Protocol O Mean Performance Heatmap Across All Models (5 Seeds)", fontsize=12.8, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5_metrics_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figures 6 & 7: ROC & Precision-Recall Curves (Seed 42 predictions across representative models)
    # Canvas width 6.5 in inserted at 5.5 in -> 0.85x scale (10-12pt -> ~8.5-10pt printed)
    curve_set = ["resnet50_matched", "ablation_a", "cnn_vit", "deit_small", "resnet18", "custom_cnn", "vgg16", "efficientnet_b0", "svm_hog"]
    fig_roc, ax_roc = plt.subplots(figsize=(6.5, 5.3))
    fig_pr, ax_pr = plt.subplots(figsize=(6.5, 5.3))
    for m in curve_set:
        df_s = pd.read_csv(PRED_DIR / "protocol_o" / m / "seed42.csv")
        y = df_s["true_label"].to_numpy()
        p1 = df_s["prob_defective"].to_numpy()
        fpr, tpr, _ = roc_curve(y, p1)
        roc_a = auc(fpr, tpr)
        prec_c, rec_c, _ = precision_recall_curve(y, p1)
        ap_v = average_precision_score(y, p1)
        ax_roc.plot(fpr, tpr, lw=1.9, color=PALETTE[m], label=f"{DISPLAY_NAMES[m]} (AUC={roc_a:.4f})")
        ax_pr.plot(rec_c, prec_c, lw=1.9, color=PALETTE[m], label=f"{DISPLAY_NAMES[m]} (AP={ap_v:.4f})")
    ax_roc.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax_roc.set_xlim(-0.005, 0.08)
    ax_roc.set_ylim(0.90, 1.005)
    ax_roc.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=11.0)
    ax_roc.set_ylabel("True Positive Rate (Recall)", fontsize=11.0)
    ax_roc.tick_params(axis="both", labelsize=10.5)
    ax_roc.set_title("Protocol O ROC Curves (Zoomed Region, Seed 42)", fontsize=11.8, fontweight="bold")
    ax_roc.legend(loc="lower right", fontsize=9.8, frameon=True)
    ax_roc.grid(alpha=0.25)
    plt.figure(fig_roc.number)
    plt.tight_layout()
    fig_roc.savefig(FIG_DIR / "fig6_roc_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig_roc)

    ax_pr.set_xlim(0.90, 1.005)
    ax_pr.set_ylim(0.90, 1.005)
    ax_pr.set_xlabel("Recall (Defect Detection Rate)", fontsize=11.0)
    ax_pr.set_ylabel("Precision", fontsize=11.0)
    ax_pr.tick_params(axis="both", labelsize=10.5)
    ax_pr.set_title("Protocol O Precision–Recall Curves (Zoomed, Seed 42)", fontsize=11.8, fontweight="bold")
    ax_pr.legend(loc="lower left", fontsize=9.8, frameon=True)
    ax_pr.grid(alpha=0.25)
    plt.figure(fig_pr.number)
    plt.tight_layout()
    fig_pr.savefig(FIG_DIR / "fig7_pr_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig_pr)

    # Figure 8: Latency Benchmark (Forward-only vs End-to-End GPU & CPU-HOG)
    # Canvas width 8.6 in -> 0.73x at 6.27 in (11.3-13pt -> ~8.2-9.5pt printed)
    lat_models = ["custom_cnn", "resnet18", "efficientnet_b0", "resnet50_last", "resnet50_matched", "ablation_a", "ablation_b", "cnn_vit", "deit_small", "vgg16", "svm_hog", "rf_hog"]
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    lx = np.arange(len(lat_models))
    e2e_meds = [param_info[m]["lat_e2e_med"] for m in lat_models]
    e2e_iqrs = [param_info[m]["lat_e2e_iqr"] for m in lat_models]
    fwd_meds = [param_info[m]["lat_fwd_med"] if param_info[m]["lat_fwd_med"] is not None else 0.0 for m in lat_models]
    w = 0.39
    ax.bar(lx - w / 2, fwd_meds, width=w, label="GPU Forward Only (Batch=1, FP32)", color="#2b6cb0")
    ax.bar(lx + w / 2, e2e_meds, width=w, yerr=e2e_iqrs, capsize=3, label="End-to-End Med ± IQR (Load+Prep+Fwd; HOG CPU*)", color="#dd6b20")
    for i, m in enumerate(lat_models):
        ax.text(i + w / 2, e2e_meds[i] + e2e_iqrs[i] + 1.0, f"{e2e_meds[i]:.1f}", ha="center", va="bottom", fontsize=11.3, fontweight="bold")
    ax.set_xticks(lx)
    ax.set_xticklabels([DISPLAY_NAMES[m] + ("*" if m in {"svm_hog", "rf_hog"} else "") for m in lat_models], rotation=28, ha="right", fontsize=11.6)
    ax.set_ylim(0, 60)
    ax.set_ylabel("Single-Image Latency (ms)", fontsize=12.2)
    ax.tick_params(axis="y", labelsize=11.6)
    ax.set_title("Measured Single-Image Latency (715 Test Images × 3 Repeats; RTX 3050 GPU vs *CPU HOG)", fontsize=12.8, fontweight="bold")
    ax.legend(fontsize=11.4, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig8_latency_benchmark.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 9: Accuracy vs Measured Footprint (MiB)
    # Canvas width 8.0 in inserted at 6.27 in -> 0.78x (11.0-12.8pt -> ~8.6-10pt printed)
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    offsets = {
        "ablation_a": (-10, 10),
        "ablation_b": (-12, -8),
        "resnet18": (-4, -26),
        "deit_small": (-16, 22),
        "cnn_vit": (-6, -54),
        "resnet50_matched": (12, 16),
        "resnet50_last": (14, -22),
        "custom_cnn": (10, 22),
        "svm_hog": (12, -16),
        "vgg16": (0, -24),
        "efficientnet_b0": (10, 6),
        "rf_hog": (10, 4),
    }
    right_align = {"ablation_a", "ablation_b", "deit_small", "cnn_vit"}
    center_align = {"resnet18", "vgg16"}
    arrow_models = {"resnet18", "deit_small", "cnn_vit", "resnet50_matched", "resnet50_last", "custom_cnn", "svm_hog", "vgg16"}
    for _, row in po_df.iterrows():
        m = row["model"]
        pi = param_info[m]
        sz = pi["size_mib"]
        acc = row["accuracy_mean"]
        marker = "s" if m in {"svm_hog", "rf_hog"} else ("D" if m == "cnn_vit" else "o")
        ax.scatter(sz, acc, s=110, color=PALETTE[m], marker=marker, edgecolors="black", linewidth=0.8, zorder=5)
        dx, dy = offsets.get(m, (5, 4))
        ha = "right" if m in right_align else ("center" if m in center_align else "left")
        aprop = dict(arrowstyle="-", color="#64748b", lw=0.75) if m in arrow_models else None
        ax.annotate(DISPLAY_NAMES[m], (sz, acc), xytext=(dx, dy), textcoords="offset points",
                    fontsize=11.0, ha=ha, va="center", arrowprops=aprop)
    ax.set_xscale("log")
    ax.set_xlim(10.5, 760.0)
    ax.set_ylim(96.35, 100.38)
    ax.tick_params(axis="both", which="major", labelsize=11.2)
    ax.set_xlabel("Saved Model Size / Checkpoint Footprint (MiB, log scale)", fontsize=11.8)
    ax.set_ylabel("Protocol O Mean Accuracy (%)", fontsize=11.8)
    ax.set_title("Accuracy vs Measured Storage Footprint (5-Seed Mean, Log Scale)", fontsize=12.8, fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig9_accuracy_vs_size.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 10: Confusion Matrices (n=715 unique test images: Seed 42 + 5-seed pooled sum = 3,575)
    # Canvas width 8.8 in -> 0.71x at 6.27 in (11.5pt -> ~8.2pt printed)
    fig, axes = plt.subplots(2, 3, figsize=(8.8, 5.9))
    cm_models = ["resnet50_matched", "ablation_a", "cnn_vit", "deit_small", "custom_cnn", "resnet50_last"]
    for idx, m in enumerate(cm_models):
        ax = axes[idx // 3, idx % 3]
        sub = seed_df[(seed_df["protocol"] == "protocol_o") & (seed_df["model"] == m)]
        s42 = sub[sub["seed"] == 42].iloc[0]
        mat5 = np.array([[int(sub["TN"].sum()), int(sub["FP"].sum())], [int(sub["FN"].sum()), int(sub["TP"].sum())]])
        annot = np.array([
            [f"{int(s42['TN'])}\n(5s: {mat5[0,0]})", f"{int(s42['FP'])}\n(5s: {mat5[0,1]})"],
            [f"{int(s42['FN'])}\n(5s: {mat5[1,0]})", f"{int(s42['TP'])}\n(5s: {mat5[1,1]})"],
        ])
        sns.heatmap(mat5, annot=annot, fmt="", cmap="Blues", cbar=False, ax=ax,
                    annot_kws={"size": 11.5, "weight": "bold"},
                    xticklabels=["Pred OK", "Pred Def"], yticklabels=["True OK", "True Def"])
        ax.tick_params(axis="both", labelsize=11.2)
        po_m = po_df[po_df["model"] == m].iloc[0]
        ax.set_title(f"{DISPLAY_NAMES[m]}\n({po_m['accuracy_mean']:.2f}% ± {po_m['accuracy_sd']:.2f}%)", fontsize=11.6, fontweight="bold")
    fig.suptitle("Protocol O Confusion Matrices (Seed 42 n = 715; 5-Seed Sum n = 3,575)", fontsize=13.0, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig10_confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 13 (New): Phase 1 Leakage Audit — Stacked 2x1 for >=8.5pt printed legibility
    # Canvas width 8.2 in -> 0.76x at 6.27 in (11.2-13pt -> ~8.5-9.9pt printed)
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 6.8))
    nn_cache = RESULTS_DIR / "phase1_nn_distributions.npz"
    if nn_cache.exists():
        nn_z = np.load(nn_cache)
        tt_nn = nn_z["tt_nn"].astype(np.float32)
        te_nn = nn_z["te_nn"].astype(np.float32)
    else:
        npz = np.load(RESULTS_DIR / "phase1_similarity_features.npz")
        all_rows = list(csv.DictReader(open(REV_DIR / "splits" / "all_images.csv", encoding="utf-8")))
        tr_idx = np.array([i for i, r in enumerate(all_rows) if r["folder"] == "train"])
        te_idx = np.array([i for i, r in enumerate(all_rows) if r["folder"] == "test"])
        cos8 = npz["max_cos8"].astype(np.float32)
        tt = cos8[np.ix_(tr_idx, tr_idx)].copy(); np.fill_diagonal(tt, -1.0)
        tt_nn = tt.max(axis=1)
        te_nn = cos8[np.ix_(te_idx, tr_idx)].max(axis=1)
        np.savez_compressed(nn_cache, tt_nn=tt_nn.astype(np.float16), te_nn=te_nn.astype(np.float16))
    axes[0].hist(tt_nn, bins=55, density=True, alpha=0.55, label="Train → Train NN", color="#2b6cb0")
    axes[0].hist(te_nn, bins=55, density=True, alpha=0.65, label="Test → Train NN", color="#dd6b20")
    axes[0].axvline(0.996, color="red", linestyle="--", lw=1.6, label="Threshold = 0.996 (111/715 leaked)")
    axes[0].set_xlim(0.96, 1.001)
    axes[0].set_xlabel("Max Dihedral ResNet-50 Cosine Similarity", fontsize=11.5)
    axes[0].set_ylabel("Density", fontsize=11.5)
    axes[0].tick_params(axis="both", labelsize=11.0)
    axes[0].set_title("Nearest-Neighbor Similarity Distributions (Exact Spike at 1.0)", fontsize=12.0, fontweight="bold")
    axes[0].legend(fontsize=11.0, loc="upper left", frameon=True)
    axes[0].grid(alpha=0.25)

    comp_models = ["resnet50_matched", "ablation_a", "cnn_vit", "deit_small", "custom_cnn", "efficientnet_b0", "svm_hog", "rf_hog"]
    cx = np.arange(len(comp_models))
    wn_acc = [leak_map[m]["with_neighbor_acc_mean"] for m in comp_models]
    wo_acc = [leak_map[m]["without_neighbor_acc_mean"] for m in comp_models]
    axes[1].bar(cx - 0.19, wn_acc, width=0.38, label="With Train Neighbor (n = 111)", color="#c53030", alpha=0.85)
    axes[1].bar(cx + 0.19, wo_acc, width=0.38, label="Clean Non-Duplicate (Protocol F, n = 604)", color="#2f855a", alpha=0.85)
    axes[1].set_xticks(cx)
    axes[1].set_xticklabels([DISPLAY_NAMES[m] for m in comp_models], rotation=24, ha="right", fontsize=11.2)
    axes[1].tick_params(axis="y", labelsize=11.0)
    axes[1].set_ylim(93.0, 101.2)
    axes[1].set_ylabel("Accuracy (%)", fontsize=11.5)
    axes[1].set_title("Protocol O Accuracy Stratified by Near-Duplicate Train Overlap", fontsize=12.0, fontweight="bold")
    axes[1].legend(fontsize=11.0, loc="lower left", frameon=True)
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Near-Duplicate Similarity Audit and Protocol F Decomposition", fontsize=13.0, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(FIG_DIR / "fig13_near_dup_leakage.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 14 (New): Ablation Chain & Protocol O / F / G Comparison
    # Canvas width 8.4 in -> 0.75x at 6.27 in (11.2-12.8pt -> ~8.4-9.6pt printed)
    fig, ax = plt.subplots(figsize=(8.4, 4.7))
    ab_models = ["resnet50_last", "ablation_a", "ablation_b", "cnn_vit", "resnet50_matched", "deit_small", "custom_cnn"]
    ax_x = np.arange(len(ab_models))
    w = 0.25
    for pi, (p_name, p_lbl, col) in enumerate([
        ("protocol_o", "Protocol O (n = 715)", "#2b6cb0"),
        ("protocol_f", "Protocol F Clean (n = 604)", "#2f855a"),
        ("protocol_g", "Protocol G Grouped (n = 1,103)", "#d69e2e"),
    ]):
        sub_s = sum_df[sum_df["protocol"] == p_name].set_index("model")
        vals = [sub_s.loc[m, "accuracy_mean"] if m in sub_s.index else np.nan for m in ab_models]
        errs = [sub_s.loc[m, "accuracy_sd"] if m in sub_s.index else 0.0 for m in ab_models]
        pos = ax_x + (pi - 1) * w
        ax.bar(pos, vals, width=w, yerr=errs, capsize=3, label=p_lbl, color=col, alpha=0.88, edgecolor="black", linewidth=0.5)
    ax.set_xticks(ax_x)
    ax.set_xticklabels([DISPLAY_NAMES[m] for m in ab_models], rotation=22, ha="right", fontsize=11.4)
    ax.set_ylim(98.0, 100.35)
    ax.set_ylabel("Mean Accuracy ± SD (%)", fontsize=12.0)
    ax.tick_params(axis="y", labelsize=11.4)
    ax.legend(fontsize=11.0, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, columnspacing=1.0)
    ax.set_title("Controlled Ablation Chain & Scope Across Protocols (Bars: Mean, Whiskers: ±1 SD)", fontsize=12.4, fontweight="bold", pad=34)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig14_ablation_and_protocols.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 15 (New): Robustness Perturbation Curves — 2x2 Grid (Legend cleanly inside axes[1,1] for >=8.5pt legibility)
    rob_models = ["resnet50_matched", "ablation_a", "cnn_vit", "deit_small", "custom_cnn", "resnet18", "efficientnet_b0"]
    rob_records = {}
    for m in rob_models:
        rob_records[m] = {}
        for s in [42, 43, 44, 45, 46]:
            rf = rob_dir / f"{m}_seed{s}.json"
            if rf.exists():
                jd = json.loads(rf.read_text(encoding="utf-8"))
                for cond, cval in jd["conditions"].items():
                    rob_records[m].setdefault(cond, []).append(cval["accuracy"])

    fig, axes2 = plt.subplots(2, 2, figsize=(8.4, 6.4))
    panels_r = [
        (axes2[0, 0], ["clean", "gauss_noise_0.02", "gauss_noise_0.05", "gauss_noise_0.10"], ["Clean", "σ=0.02", "σ=0.05", "σ=0.10"], "Gaussian Noise Sensitivity"),
        (axes2[0, 1], ["clean", "gauss_blur_k3", "gauss_blur_k5", "jpeg_q50", "jpeg_q20"], ["Clean", "Blur k3", "Blur k5", "JPEG q50", "JPEG q20"], "Blur & JPEG Compression"),
        (axes2[1, 0], ["clean", "brightness_0.7", "brightness_1.3", "contrast_0.7", "contrast_1.3", "rotate_+15", "rotate_-15"], ["Clean", "B 0.7", "B 1.3", "C 0.7", "C 1.3", "+15°", "-15°"], "Photometric & Rotation Shifts"),
    ]
    rob_summary = {}
    for m in rob_models:
        rob_summary[m] = {
            c: {"mean": round(float(np.mean(vs)), 3), "sd": round(float(np.std(vs, ddof=1)), 3)}
            for c, vs in rob_records[m].items() if vs
        }
    (RESULTS_DIR / "robustness_summary.json").write_text(json.dumps(rob_summary, indent=2), encoding="utf-8")

    for ax, keys, lbls, title in panels_r:
        xs = np.arange(len(keys))
        for m in rob_models:
            if not rob_records[m]:
                continue
            ys = [np.mean(rob_records[m][k]) for k in keys]
            es = [np.std(rob_records[m][k], ddof=1) for k in keys]
            ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, lw=1.8, label=DISPLAY_NAMES[m], color=PALETTE[m])
        ax.set_xticks(xs)
        ax.set_xticklabels(lbls, rotation=24, ha="right", fontsize=11.0)
        ax.tick_params(axis="y", labelsize=11.0)
        ax.set_ylabel("Accuracy (%)", fontsize=11.5)
        ax.set_title(title, fontsize=12.0, fontweight="bold")
        ax.grid(alpha=0.25)
    axes2[1, 1].axis("off")
    handles, labels = axes2[0, 0].get_legend_handles_labels()
    axes2[1, 1].legend(handles, labels, loc="center", ncol=1, fontsize=11.5, frameon=True, title="Evaluated Models", title_fontsize=12.0)
    fig.suptitle("Test-Time Perturbation Robustness Across Protocol O Models (5 Seeds ± SD)", fontsize=13.0, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(FIG_DIR / "fig15_robustness_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 16 (New): HSS-IAD Second Dataset Zero-Shot vs Supervised — Stacked 2x1 for >=8.5pt printed legibility
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 7.0))
    hz_models = hss_zs["model"].tolist()
    hx = np.arange(len(hz_models))
    axes[0].bar(hx, hss_zs["accuracy_mean"], yerr=hss_zs["accuracy_sd"], capsize=3, color=[PALETTE[m] for m in hz_models], alpha=0.85, edgecolor="black", lw=0.5)
    axes[0].axhline(56.875, color="red", linestyle="--", lw=1.4, label="Majority Class (91/160 = 56.88%)")
    axes[0].set_xticks(hx)
    axes[0].set_xticklabels([DISPLAY_NAMES[m] for m in hz_models], rotation=24, ha="right", fontsize=11.2)
    axes[0].tick_params(axis="y", labelsize=11.0)
    axes[0].set_ylim(45, 70)
    axes[0].set_ylabel("Accuracy (%)", fontsize=11.5)
    axes[0].set_title("HSS-IAD Zero-Shot Transfer (n = 160)", fontsize=12.0, fontweight="bold")
    axes[0].legend(fontsize=11.2, loc="upper right", frameon=True)
    axes[0].grid(axis="y", alpha=0.25)

    hs_models = hss_sup["model"].tolist()
    sx = np.arange(len(hs_models))
    axes[1].bar(sx - 0.19, hss_sup["accuracy_mean"], yerr=hss_sup["accuracy_sd"], width=0.38, capsize=3, label="Accuracy (%)", color="#2b6cb0", alpha=0.85)
    axes[1].bar(sx + 0.19, hss_sup["f1_mean"], yerr=hss_sup["f1_sd"], width=0.38, capsize=3, label="Defect F1-Score (%)", color="#dd6b20", alpha=0.85)
    axes[1].set_xticks(sx)
    axes[1].set_xticklabels([DISPLAY_NAMES[m] for m in hs_models], rotation=22, ha="right", fontsize=11.2)
    axes[1].tick_params(axis="y", labelsize=11.0)
    axes[1].set_ylim(0, 110)
    axes[1].set_ylabel("Score (%)", fontsize=11.5)
    axes[1].set_title("HSS-IAD Supervised Finetuning (n = 437, 4.35% Defective)", fontsize=12.0, fontweight="bold")
    axes[1].legend(fontsize=11.2, loc="lower left", frameon=True)
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("External Generalization on HSS-IAD (Casting_class1–3): Zero-Shot vs Supervised", fontsize=13.0, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(FIG_DIR / "fig16_hss_iad_transfer.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Generated all tables (paper_tables.json/md, robustness_summary.json) and Figures 3-10, 13-16!")


if __name__ == "__main__":
    generate_all()
