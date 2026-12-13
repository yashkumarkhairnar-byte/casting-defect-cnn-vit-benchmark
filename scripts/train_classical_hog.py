"""Train & evaluate classical HOG+SVM and HOG+RF baselines with exact CPU latency & model size."""
import argparse
import csv
import json
import os
import pickle
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image
from skimage.feature import hog
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ARCHIVE_ROOT = Path(r"D:\College\Research paper (Y-)\CASTING\ml model\archive")
REV_DIR = Path(r"D:\College\Research paper (Y-)\CASTING\revision_v12")
HOG_CACHE = REV_DIR / "results" / "hog_features_128.npz"


def extract_single_hog(img_path: Path, image_size: int = 128) -> np.ndarray:
    im = Image.open(img_path).convert("L").resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return hog(
        arr,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=False,
        feature_vector=True,
    ).astype(np.float32)


def get_or_build_hog_cache(all_csv: Path, data_root: Path) -> Dict[str, np.ndarray]:
    if HOG_CACHE.exists():
        data = np.load(HOG_CACHE, allow_pickle=False)
        return {k: data[k] for k in data.files}
    with open(all_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    t0 = time.perf_counter()
    feats = {}
    for r in rows:
        feats[r["image_id"]] = extract_single_hog(data_root / r["rel_path"])
    HOG_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(HOG_CACHE, **feats)
    print(f"Extracted and cached {len(feats)} HOG vectors in {time.perf_counter()-t0:.1f}s", flush=True)
    return feats


def load_manifest(csv_path: Path):
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_sub = {"train": [], "val": [], "test": []}
    for r in rows:
        if r["subset"] in by_sub:
            by_sub[r["subset"]].append(r)
    return by_sub


def measure_classical_cpu_latency(model_obj, scaler_obj, test_rows: List[Dict], data_root: Path, repeats: int = 3):
    """End-to-end CPU single-image latency: open + resize + HOG + scale(if SVM) + predict."""
    # Warmup 20 images
    for r in test_rows[:20]:
        f = extract_single_hog(data_root / r["rel_path"]).reshape(1, -1)
        if scaler_obj is not None:
            f = scaler_obj.transform(f)
        _ = model_obj.predict(f)

    repeat_medians = []
    repeat_iqrs = []
    repeat_means = []
    all_times = []
    for _ in range(repeats):
        times_ms = []
        for r in test_rows:
            t0 = time.perf_counter()
            f = extract_single_hog(data_root / r["rel_path"]).reshape(1, -1)
            if scaler_obj is not None:
                f = scaler_obj.transform(f)
            _ = model_obj.predict(f)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(times_ms)
        repeat_medians.append(float(np.median(arr)))
        repeat_iqrs.append(float(np.percentile(arr, 75) - np.percentile(arr, 25)))
        repeat_means.append(float(np.mean(arr)))
        all_times.extend(times_ms)

    all_arr = np.array(all_times)
    return {
        "n_images": len(test_rows),
        "repeats": repeats,
        "median_ms": round(float(np.median(all_arr)), 4),
        "iqr_ms": round(float(np.percentile(all_arr, 75) - np.percentile(all_arr, 25)), 4),
        "mean_ms": round(float(np.mean(all_arr)), 4),
        "per_repeat_median_ms": [round(x, 4) for x in repeat_medians],
        "per_repeat_iqr_ms": [round(x, 4) for x in repeat_iqrs],
        "per_repeat_mean_ms": [round(x, 4) for x in repeat_means],
        "includes_hog_extraction": True,
        "device": "cpu",
    }


def run_protocol(protocol_name: str, manifest_path: Path, data_root: Path, train_pool: str = "train"):
    """
    train_pool='train' uses strictly subset=='train' (comparable to deep models' training data),
    or 'train_val' uses train+val (matching original paper's classical protocol).
    We use 'train' as primary for apples-to-apples comparison on the identical training subset.
    """
    all_csv = REV_DIR / "splits" / "all_images.csv"
    if protocol_name in {"protocol_o", "protocol_g"}:
        cache = get_or_build_hog_cache(all_csv, data_root)
    else:
        cache = {}
        with open(manifest_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cache[r["image_id"]] = extract_single_hog(data_root / r["rel_path"])

    splits = load_manifest(manifest_path)
    train_rows = splits["train"] if train_pool == "train" else (splits["train"] + splits["val"])
    test_rows = splits["test"]

    X_train = np.stack([cache[r["image_id"]] for r in train_rows])
    y_train = np.array([int(r["label"]) for r in train_rows])
    X_test = np.stack([cache[r["image_id"]] for r in test_rows])
    y_test = np.array([int(r["label"]) for r in test_rows])

    # 1. SVM-HOG (deterministic; gamma='scale', C=1.0, probability=True, random_state=42)
    t0 = time.perf_counter()
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)
    svm = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42)
    svm.fit(X_tr_s, y_train)
    svm_train_sec = time.perf_counter() - t0
    svm_preds = svm.predict(X_te_s)
    svm_probs = svm.predict_proba(X_te_s)

    pred_dir = REV_DIR / "predictions" / protocol_name / "svm_hog"
    pred_dir.mkdir(parents=True, exist_ok=True)
    with open(pred_dir / "seed42.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "path", "group_id", "true_label", "pred_label", "prob_acceptable", "prob_defective"])
        for r, pr, pb in zip(test_rows, svm_preds, svm_probs):
            w.writerow([r["image_id"], r["rel_path"], r["group_id"], int(r["label"]), int(pr), float(pb[0]), float(pb[1])])

    ckpt_dir = REV_DIR / "checkpoints" / protocol_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    svm_pkl = ckpt_dir / "svm_hog_seed42.pkl"
    with open(svm_pkl, "wb") as f:
        pickle.dump({"scaler": scaler, "model": svm}, f)
    svm_size_mib = os.path.getsize(svm_pkl) / (1024 ** 2)
    svm_lat = measure_classical_cpu_latency(svm, scaler, test_rows, data_root) if protocol_name == "protocol_o" else None
    svm_meta = {
        "done": True,
        "protocol": protocol_name,
        "model": "svm_hog",
        "seed": 42,
        "train_pool": train_pool,
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "test_acc": round(100.0 * float((svm_preds == y_test).mean()), 4),
        "train_sec": round(svm_train_sec, 2),
        "ckpt_size_mib": round(svm_size_mib, 4),
        "latency_cpu": svm_lat,
    }
    meta_dir = REV_DIR / "results" / "runs" / protocol_name
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / "svm_hog_seed42.json").write_text(json.dumps(svm_meta, indent=2))
    print(f"[{protocol_name}] svm_hog: acc={svm_meta['test_acc']:.2f}%, size={svm_size_mib:.3f} MiB, lat={svm_lat}", flush=True)

    # 2. RF-HOG across 5 seeds
    for seed in [42, 43, 44, 45, 46]:
        t0 = time.perf_counter()
        rf = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=seed, n_jobs=-1)
        rf.fit(X_train, y_train)
        rf_train_sec = time.perf_counter() - t0
        rf_preds = rf.predict(X_test)
        rf_probs = rf.predict_proba(X_test)

        rf_dir = REV_DIR / "predictions" / protocol_name / "rf_hog"
        rf_dir.mkdir(parents=True, exist_ok=True)
        with open(rf_dir / f"seed{seed}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "path", "group_id", "true_label", "pred_label", "prob_acceptable", "prob_defective"])
            for r, pr, pb in zip(test_rows, rf_preds, rf_probs):
                w.writerow([r["image_id"], r["rel_path"], r["group_id"], int(r["label"]), int(pr), float(pb[0]), float(pb[1])])

        rf_pkl = ckpt_dir / f"rf_hog_seed{seed}.pkl"
        with open(rf_pkl, "wb") as f:
            pickle.dump({"model": rf}, f)
        rf_size_mib = os.path.getsize(rf_pkl) / (1024 ** 2)
        rf_lat = measure_classical_cpu_latency(rf, None, test_rows, data_root) if (protocol_name == "protocol_o" and seed == 42) else None
        rf_meta = {
            "done": True,
            "protocol": protocol_name,
            "model": "rf_hog",
            "seed": seed,
            "train_pool": train_pool,
            "n_train": len(train_rows),
            "n_test": len(test_rows),
            "test_acc": round(100.0 * float((rf_preds == y_test).mean()), 4),
            "train_sec": round(rf_train_sec, 2),
            "ckpt_size_mib": round(rf_size_mib, 4),
            "latency_cpu": rf_lat,
        }
        (meta_dir / f"rf_hog_seed{seed}.json").write_text(json.dumps(rf_meta, indent=2))
        print(f"[{protocol_name}] rf_hog seed={seed}: acc={rf_meta['test_acc']:.2f}%, size={rf_size_mib:.3f} MiB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data-root", default=str(ARCHIVE_ROOT))
    ap.add_argument("--train-pool", default="train", choices=["train", "train_val"])
    args = ap.parse_args()
    run_protocol(args.protocol, Path(args.manifest), Path(args.data_root), args.train_pool)


if __name__ == "__main__":
    main()
