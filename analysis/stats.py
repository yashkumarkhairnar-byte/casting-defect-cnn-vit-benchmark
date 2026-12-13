"""Phase 6: Statistical analysis reading exclusively from predictions/<protocol>/<model>/seed<k>.csv."""
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

REV_DIR = Path(__file__).resolve().parent.parent
PRED_DIR = REV_DIR / "predictions"
RESULTS_DIR = REV_DIR / "results"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    lo = 0.0 if k == 0 else float(scipy_stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(scipy_stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def t_ci_mean(vals: np.ndarray, alpha: float = 0.05) -> Tuple[float, float, float, float]:
    """Return (mean, sd_ddof1, ci_low, ci_high)."""
    n = len(vals)
    mean = float(np.mean(vals))
    if n <= 1:
        return mean, 0.0, mean, mean
    sd = float(np.std(vals, ddof=1))
    se = sd / math.sqrt(n)
    t_crit = float(scipy_stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    return mean, sd, mean - t_crit * se, mean + t_crit * se


def load_prediction_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.sort_values("image_id").reset_index(drop=True)


def compute_run_metrics(df: pd.DataFrame) -> Dict:
    y = df["true_label"].to_numpy(dtype=int)
    p = df["pred_label"].to_numpy(dtype=int)
    p1 = df["prob_defective"].to_numpy(dtype=float)

    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    n = len(y)
    correct = int(tp + tn)
    acc = accuracy_score(y, p)
    prec = precision_score(y, p, zero_division=0)
    rec = recall_score(y, p, zero_division=0)
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = f1_score(y, p, zero_division=0)
    auc = roc_auc_score(y, p1) if len(np.unique(y)) == 2 else float("nan")

    w_lo, w_hi = wilson_ci(correct, n)
    cp_lo, cp_hi = clopper_pearson_ci(correct, n)
    w_rec_lo, w_rec_hi = wilson_ci(int(tp), int(tp + fn))
    w_prec_lo, w_prec_hi = wilson_ci(int(tp), int(tp + fp))

    return {
        "n": int(n),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "errors": int(fp + fn),
        "accuracy": 100.0 * acc,
        "precision": 100.0 * prec,
        "recall": 100.0 * rec,
        "specificity": 100.0 * spec,
        "f1": 100.0 * f1,
        "roc_auc": float(auc),
        "wilson_ci_low": 100.0 * w_lo,
        "wilson_ci_high": 100.0 * w_hi,
        "clopper_pearson_low": 100.0 * cp_lo,
        "clopper_pearson_high": 100.0 * cp_hi,
        "wilson_recall_low": 100.0 * w_rec_lo,
        "wilson_recall_high": 100.0 * w_rec_hi,
        "wilson_prec_low": 100.0 * w_prec_lo,
        "wilson_prec_high": 100.0 * w_prec_hi,
    }


def mcnemar_pair(df1: pd.DataFrame, df2: pd.DataFrame) -> Dict:
    """Compare model1 vs model2 on aligned image_ids. b = m1 right & m2 wrong; c = m1 wrong & m2 right."""
    assert (df1["image_id"].values == df2["image_id"].values).all(), "Unaligned image_ids"
    assert (df1["true_label"].values == df2["true_label"].values).all(), "Mismatched true labels"
    y = df1["true_label"].to_numpy(dtype=int)
    c1 = df1["pred_label"].to_numpy(dtype=int) == y
    c2 = df2["pred_label"].to_numpy(dtype=int) == y

    n11 = int(np.sum(c1 & c2))
    b = int(np.sum(c1 & ~c2))
    c = int(np.sum(~c1 & c2))
    n00 = int(np.sum(~c1 & ~c2))

    if (b + c) == 0:
        p_exact = 1.0
        chi2_cc = 0.0
    else:
        p_exact = float(scipy_stats.binomtest(min(b, c), b + c, 0.5).pvalue)
        chi2_cc = float((abs(b - c) - 1) ** 2 / (b + c))
    acc1 = 100.0 * float(c1.mean())
    acc2 = 100.0 * float(c2.mean())
    err_diff = int(np.sum(~c2) - np.sum(~c1))  # positive => model1 has fewer errors
    return {
        "n": len(y),
        "both_correct": n11,
        "m1_right_m2_wrong_b": b,
        "m1_wrong_m2_right_c": c,
        "both_wrong": n00,
        "chi2_cc": chi2_cc,
        "p_exact": p_exact,
        "acc1": acc1,
        "acc2": acc2,
        "acc_diff_pp": acc1 - acc2,
        "err_reduction": err_diff,
    }


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj.tolist()


# Pre-specified exploratory comparison family (all paired per seed)
COMPARISON_FAMILY = [
    ("cnn_vit", "resnet50_last"),
    ("cnn_vit", "resnet50_matched"),
    ("cnn_vit", "ablation_a"),
    ("cnn_vit", "ablation_b"),
    ("ablation_b", "ablation_a"),
    ("cnn_vit", "deit_small"),
    ("cnn_vit", "custom_cnn"),
]


def analyze_all():
    per_seed_rows = []
    protocols = [d.name for d in sorted(PRED_DIR.iterdir()) if d.is_dir() and d.name != "legacy"]

    for proto in protocols:
        proto_dir = PRED_DIR / proto
        for model_dir in sorted(proto_dir.iterdir()):
            if not model_dir.is_dir():
                continue
            model_name = model_dir.name
            for seed_csv in sorted(model_dir.glob("seed*.csv")):
                seed_str = seed_csv.stem.replace("seed", "")
                df = load_prediction_csv(seed_csv)
                m = compute_run_metrics(df)
                m["protocol"] = proto
                m["model"] = model_name
                m["seed"] = int(seed_str)
                per_seed_rows.append(m)

    if not per_seed_rows:
        print("No prediction CSVs found yet.")
        return

    per_seed_df = pd.DataFrame(per_seed_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    per_seed_df.to_csv(RESULTS_DIR / "per_seed_metrics.csv", index=False)

    # Aggregate across seeds (mean +/- SD ddof=1, 95% t-CI)
    summary_rows = []
    for (proto, model), grp in per_seed_df.groupby(["protocol", "model"]):
        n_seeds = len(grp)
        row = {"protocol": proto, "model": model, "n_seeds": n_seeds, "n_test": int(grp["n"].iloc[0])}
        for col in ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "errors", "FP", "FN"]:
            mean, sd, ci_lo, ci_hi = t_ci_mean(grp[col].to_numpy(dtype=float))
            row[f"{col}_mean"] = round(mean, 4)
            row[f"{col}_sd"] = round(sd, 4)
            row[f"{col}_tci_low"] = round(ci_lo, 4)
            row[f"{col}_tci_high"] = round(ci_hi, 4)
        # Also report seed-0 Wilson & Clopper-Pearson for single-run reference
        s0 = grp.sort_values("seed").iloc[0]
        row["seed0_wilson_low"] = round(float(s0["wilson_ci_low"]), 4)
        row["seed0_wilson_high"] = round(float(s0["wilson_ci_high"]), 4)
        row["seed0_cp_low"] = round(float(s0["clopper_pearson_low"]), 4)
        row["seed0_cp_high"] = round(float(s0["clopper_pearson_high"]), 4)
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["protocol", "accuracy_mean", "f1_mean", "roc_auc_mean"],
        ascending=[True, False, False, False],
    ).reset_index(drop=True)
    summary_df.to_csv(RESULTS_DIR / "summary_metrics.csv", index=False)

    # Paired exact McNemar per seed for COMPARISON_FAMILY (with within-seed Holm adjustment)
    mcnemar_rows = []
    for proto in protocols:
        proto_dir = PRED_DIR / proto
        # Find common seeds across models
        avail_models = {d.name: {p.stem: p for p in d.glob("seed*.csv")} for d in proto_dir.iterdir() if d.is_dir()}
        all_seeds = sorted({s for mdict in avail_models.values() for s in mdict})
        for seed_stem in all_seeds:
            pair_res = []
            for m1, m2 in COMPARISON_FAMILY:
                if m1 in avail_models and m2 in avail_models:
                    if seed_stem in avail_models[m1] and seed_stem in avail_models[m2]:
                        df1 = load_prediction_csv(avail_models[m1][seed_stem])
                        df2 = load_prediction_csv(avail_models[m2][seed_stem])
                        r = mcnemar_pair(df1, df2)
                        r["protocol"] = proto
                        r["seed"] = int(seed_stem.replace("seed", ""))
                        r["model1"] = m1
                        r["model2"] = m2
                        pair_res.append(r)
            if pair_res:
                adj = holm_adjust([x["p_exact"] for x in pair_res])
                for x, apv in zip(pair_res, adj):
                    x["p_exact_holm"] = apv
                    mcnemar_rows.append(x)

    if mcnemar_rows:
        mc_df = pd.DataFrame(mcnemar_rows)
        mc_df.to_csv(RESULTS_DIR / "mcnemar_per_seed.csv", index=False)

        # Pair-level summary across seeds (mean diff + 95% t-CI, median/min/max exact p & Holm p)
        pair_summary = []
        for (proto, m1, m2), grp in mc_df.groupby(["protocol", "model1", "model2"]):
            acc_mean, acc_sd, acc_lo, acc_hi = t_ci_mean(grp["acc_diff_pp"].to_numpy())
            err_mean, err_sd, err_lo, err_hi = t_ci_mean(grp["err_reduction"].to_numpy())
            pair_summary.append({
                "protocol": proto,
                "model1": m1,
                "model2": m2,
                "n_seeds": len(grp),
                "mean_acc_diff_pp": round(acc_mean, 4),
                "sd_acc_diff_pp": round(acc_sd, 4),
                "tci_acc_diff_low": round(acc_lo, 4),
                "tci_acc_diff_high": round(acc_hi, 4),
                "mean_err_reduction": round(err_mean, 4),
                "tci_err_low": round(err_lo, 4),
                "tci_err_high": round(err_hi, 4),
                "mean_b": round(float(grp["m1_right_m2_wrong_b"].mean()), 2),
                "mean_c": round(float(grp["m1_wrong_m2_right_c"].mean()), 2),
                "min_p_exact": float(grp["p_exact"].min()),
                "median_p_exact": float(grp["p_exact"].median()),
                "max_p_exact": float(grp["p_exact"].max()),
                "min_p_holm": float(grp["p_exact_holm"].min()),
                "median_p_holm": float(grp["p_exact_holm"].median()),
                "seeds_holm_sig_0_05": int((grp["p_exact_holm"] < 0.05).sum()),
            })
        pd.DataFrame(pair_summary).to_csv(RESULTS_DIR / "mcnemar_summary.csv", index=False)

    print("Saved summary_metrics.csv, per_seed_metrics.csv, and mcnemar tables.")


if __name__ == "__main__":
    analyze_all()
