"""Phase 1 Step 2: Near-duplicate / augmented-variant detection & calibration contact sheets.

Computes:
1. Exact SHA-256 matches (already recorded in all_images.csv).
2. Dihedral-invariant (4x90 deg x flip = 8 symmetries, plus 24-angle fine check on candidates)
   64-bit pHash and dHash distances.
3. ImageNet ResNet-50 GAP cosine similarity (max over 8 dihedral symmetries).
4. Optional DINOv2 (vit_small_patch14_dinov2) cosine similarity if weights available.
5. Also checks casting_512x512 against casting_data.
6. Generates test->train vs train->train NN similarity histograms and visual contact sheets
   at calibrated similarity bins so thresholds can be inspected visually.
"""
import csv
import json
import time
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
import matplotlib.pyplot as plt

ARCHIVE_ROOT = Path(r"D:\College\Research paper (Y-)\CASTING\ml model\archive")
REV_DIR = Path(r"D:\College\Research paper (Y-)\CASTING\revision_v12")
ALL_CSV = REV_DIR / "splits" / "all_images.csv"
CSV_512 = REV_DIR / "splits" / "casting_512x512_images.csv"
OUT_NPZ = REV_DIR / "results" / "phase1_similarity_features.npz"
OUT_JSON = REV_DIR / "results" / "phase1_neardup_stats.json"
FIG_DIR = REV_DIR / "figures"
RECON_DIR = REV_DIR / "recon"

# Lookup table for popcount of uint8
POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def load_rows(csv_path: Path):
    with open(csv_path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def dct_matrix(n=32):
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    m[0, :] *= np.sqrt(1.0 / n)
    m[1:, :] *= np.sqrt(2.0 / n)
    return m.astype(np.float32)


DCT_32 = dct_matrix(32)


def compute_phash_and_dhash_from_gray(arr_u8: np.ndarray):
    """Compute 64-bit pHash and 64-bit dHash from grayscale 2D uint8 image."""
    pil = Image.fromarray(arr_u8)
    # pHash: resize 32x32, 2D DCT, top-left 8x8 -> 64 bits
    im32 = np.asarray(pil.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32)
    dct = DCT_32 @ im32 @ DCT_32.T
    low = dct[:8, :8].flatten()
    med = np.median(low[1:])
    bits = (low > med).astype(np.uint64)
    phash_u64 = np.uint64(int((bits << np.arange(63, -1, -1, dtype=np.uint64)).sum()))

    # dHash: resize 9x8, horizontal diff > 0 -> 64 bits
    im9x8 = np.asarray(pil.resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    diff = (im9x8[:, 1:] > im9x8[:, :-1]).flatten().astype(np.uint64)
    dhash_u64 = np.uint64(int((diff << np.arange(63, -1, -1, dtype=np.uint64)).sum()))

    return phash_u64, dhash_u64


def dihedral_variants(pil_img: Image.Image):
    """Return 8 dihedral variants (4 rotations x 2 flips)."""
    out = []
    for k in range(4):
        rot = pil_img.rotate(90 * k) if k > 0 else pil_img
        out.append(rot)
        out.append(rot.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    return out


def hamming_matrix_min_over_8(q_hashes: np.ndarray, t_hashes_8: np.ndarray) -> np.ndarray:
    """
    q_hashes: (Nq,) uint64
    t_hashes_8: (Nt, 8) uint64
    Returns min Hamming distance (Nq, Nt) uint8.
    """
    Nq = len(q_hashes)
    Nt = t_hashes_8.shape[0]
    best = np.full((Nq, Nt), 64, dtype=np.uint8)
    # Chunk over Nq to keep RAM modest
    chunk = 256
    for s in range(0, Nq, chunk):
        e = min(Nq, s + chunk)
        q = q_hashes[s:e, None]  # (C, 1)
        for g in range(8):
            xor = np.bitwise_xor(q, t_hashes_8[None, :, g])  # (C, Nt) uint64
            xor_bytes = xor.view(np.uint8).reshape(e - s, Nt, 8)
            dist = POPCOUNT_LUT[xor_bytes].sum(axis=2, dtype=np.uint8)
            np.minimum(best[s:e], dist, out=best[s:e])
    return best


def extract_resnet50_embeddings(paths, device, batch_size=64, dihedral=False):
    weights = models.ResNet50_Weights.IMAGENET1K_V1
    r = models.resnet50(weights=weights)
    backbone = nn.Sequential(*list(r.children())[:-1]).to(device).eval()
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    N = len(paths)
    if not dihedral:
        feats = np.zeros((N, 2048), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, N, batch_size):
                e = min(N, s + batch_size)
                imgs = torch.stack([tfm(Image.open(p).convert("RGB")) for p in paths[s:e]]).to(device)
                f = backbone(imgs).flatten(1)
                f = torch.nn.functional.normalize(f, dim=1)
                feats[s:e] = f.cpu().numpy()
        return feats
    else:
        feats = np.zeros((N, 8, 2048), dtype=np.float16)
        with torch.no_grad():
            for s in range(0, N, batch_size // 4):
                e = min(N, s + batch_size // 4)
                batch_imgs = []
                for p in paths[s:e]:
                    im = Image.open(p).convert("RGB")
                    for v in dihedral_variants(im):
                        batch_imgs.append(tfm(v))
                x = torch.stack(batch_imgs).to(device)
                f = backbone(x).flatten(1)
                f = torch.nn.functional.normalize(f, dim=1)
                feats[s:e] = f.view(e - s, 8, 2048).cpu().numpy().astype(np.float16)
        return feats


def compute_phash48_for_image(path: Path, angles=range(0, 360, 15)) -> np.ndarray:
    """Compute 48 rotated+flipped 64-bit pHashes once for a single image (24 angles x 2 flips)."""
    im = Image.open(path).convert("L").resize((96, 96), Image.Resampling.BILINEAR)
    hashes = np.zeros(2 * len(list(angles)), dtype=np.uint64)
    idx = 0
    for flip in (False, True):
        im_base = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else im
        for ang in angles:
            imr = im_base.rotate(ang, resample=Image.Resampling.BILINEAR) if ang != 0 else im_base
            im32 = np.asarray(imr.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32)
            dct = DCT_32 @ im32 @ DCT_32.T
            low = dct[:8, :8].flatten()
            med = np.median(low[1:])
            bits = (low > med).astype(np.uint64)
            hashes[idx] = np.uint64(int((bits << np.arange(63, -1, -1, dtype=np.uint64)).sum()))
            idx += 1
    return hashes


def make_contact_sheet(pairs, out_path: Path, title: str):
    """pairs: list of (test_row, train_row, metrics_dict)"""
    if not pairs:
        return
    n = len(pairs)
    fig, axes = plt.subplots(n, 2, figsize=(7.5, 2.5 * n))
    if n == 1:
        axes = axes[None, :]
    for i, (tr, trn, m) in enumerate(pairs):
        im1 = Image.open(ARCHIVE_ROOT / tr["rel_path"]).convert("RGB")
        im2 = Image.open(ARCHIVE_ROOT / trn["rel_path"]).convert("RGB")
        axes[i, 0].imshow(im1)
        axes[i, 0].axis("off")
        axes[i, 0].set_title(f"TEST [{tr['label_name']}]\n{tr['filename']}", fontsize=8)
        axes[i, 1].imshow(im2)
        axes[i, 1].axis("off")
        axes[i, 1].set_title(
            f"TRAIN [{trn['label_name']}] {trn['filename']}\n"
            f"cos8={m['cos8']:.4f} pH8={m['ph8']} pH24={m['ph24']} dH8={m['dh8']}",
            fontsize=8
        )
    fig.suptitle(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    rows = load_rows(ALL_CSV)
    rows_512 = load_rows(CSV_512)
    N = len(rows)
    assert N == 7348

    paths = [ARCHIVE_ROOT / r["rel_path"] for r in rows]
    paths_512 = [ARCHIVE_ROOT / r["rel_path"] for r in rows_512]

    if OUT_NPZ.exists() and not args.recompute:
        print(f"[1-3/5] Loading cached similarity matrices from {OUT_NPZ}...", flush=True)
        npz = np.load(OUT_NPZ)
        emb1 = npz["emb1"].astype(np.float32)
        max_cos8 = npz["max_cos8"].astype(np.float32)
        min_ph8 = npz["min_ph8"]
        min_dh8 = npz["min_dh8"]
        emb512_1 = npz["emb512_1"].astype(np.float32)
        ph1 = npz["ph1"] if "ph1" in npz else None
        if ph1 is None:
            print("[1b/5] Computing canonical ph1 for train/test...", flush=True)
            ph1 = np.zeros(N, dtype=np.uint64)
            for i, p in enumerate(paths):
                ph1[i], _ = compute_phash_and_dhash_from_gray(np.asarray(Image.open(p).convert("L")))
    else:
        # 1. Compute canonical + 8-dihedral pHash & dHash for all 7348 images
        print("[1/5] Computing pHash and dHash (8 dihedral symmetries)...", flush=True)
        ph1 = np.zeros(N, dtype=np.uint64)
        dh1 = np.zeros(N, dtype=np.uint64)
        ph8 = np.zeros((N, 8), dtype=np.uint64)
        dh8 = np.zeros((N, 8), dtype=np.uint64)
        for i, p in enumerate(paths):
            im = Image.open(p).convert("L")
            variants = dihedral_variants(im)
            for g, v in enumerate(variants):
                ph, dh = compute_phash_and_dhash_from_gray(np.asarray(v))
                ph8[i, g] = ph
                dh8[i, g] = dh
            ph1[i] = ph8[i, 0]
            dh1[i] = dh8[i, 0]

        # 2. Compute ResNet-50 embeddings (canonical & 8 dihedral)
        print("[2/5] Extracting ResNet-50 embeddings...", flush=True)
        emb1 = extract_resnet50_embeddings(paths, device, batch_size=64, dihedral=False)
        emb8 = extract_resnet50_embeddings(paths, device, batch_size=64, dihedral=True)
        emb512_1 = extract_resnet50_embeddings(paths_512, device, batch_size=64, dihedral=False)

        # 3. Compute max dihedral cosine similarity & min dihedral pHash/dHash across ALL 7348x7348
        print("[3/5] Computing 7348x7348 similarity matrices...", flush=True)
        emb1_t = torch.from_numpy(emb1).to(device)  # (N, 2048)
        max_cos8 = np.zeros((N, N), dtype=np.float32)
        for g in range(8):
            eg = torch.from_numpy(emb8[:, g, :].astype(np.float32)).to(device)
            sim = (emb1_t @ eg.T).cpu().numpy()
            np.maximum(max_cos8, sim, out=max_cos8)
        # Symmetrize max_cos8 (since e(i) vs g(j) might differ slightly from e(j) vs g^-1(i))
        max_cos8 = np.maximum(max_cos8, max_cos8.T)

        min_ph8 = hamming_matrix_min_over_8(ph1, ph8)
        min_ph8 = np.minimum(min_ph8, min_ph8.T)
        min_dh8 = hamming_matrix_min_over_8(dh1, dh8)
        min_dh8 = np.minimum(min_dh8, min_dh8.T)

        # Save features for clustering step
        np.savez_compressed(
            OUT_NPZ,
            emb1=emb1.astype(np.float16),
            max_cos8=max_cos8.astype(np.float16),
            min_ph8=min_ph8,
            min_dh8=min_dh8,
            emb512_1=emb512_1.astype(np.float16),
            ph1=ph1,
        )

    # 4. Compare Test->Train vs Train->Train nearest neighbors
    train_idx = np.array([i for i, r in enumerate(rows) if r["folder"] == "train"])
    test_idx = np.array([i for i, r in enumerate(rows) if r["folder"] == "test"])

    # Train->Train (exclude self)
    tt_cos = max_cos8[np.ix_(train_idx, train_idx)].copy()
    np.fill_diagonal(tt_cos, -1.0)
    tt_nn_cos = tt_cos.max(axis=1)

    tt_ph = min_ph8[np.ix_(train_idx, train_idx)].copy()
    np.fill_diagonal(tt_ph, 64)
    tt_nn_ph = tt_ph.min(axis=1)

    # Test->Train
    te_tr_cos = max_cos8[np.ix_(test_idx, train_idx)]
    te_nn_pos = te_tr_cos.argmax(axis=1)
    te_nn_cos = te_tr_cos[np.arange(len(test_idx)), te_nn_pos]
    te_nn_train_idx = train_idx[te_nn_pos]

    te_tr_ph = min_ph8[np.ix_(test_idx, train_idx)]
    te_nn_ph = te_tr_ph.min(axis=1)
    te_nn_ph_pos = te_tr_ph.argmin(axis=1)

    # Fine 24-angle pHash check across ALL train images via vectorized 48-sym test hashes
    print("[4/5] Running vectorized 24-angle rotation pHash check (test -> all train)...", flush=True)
    test_ph48 = np.stack([compute_phash48_for_image(paths[ti]) for ti in test_idx])  # (715, 48) uint64
    train_ph1 = ph1[train_idx]  # (6633,) uint64
    best_ph24_mat = np.full((len(test_idx), len(train_idx)), 64, dtype=np.uint8)
    for g in range(48):
        xor = np.bitwise_xor(test_ph48[:, g:g + 1], train_ph1[None, :])
        xor_bytes = xor.view(np.uint8).reshape(len(test_idx), len(train_idx), 8)
        dist = POPCOUNT_LUT[xor_bytes].sum(axis=2, dtype=np.uint8)
        np.minimum(best_ph24_mat, dist, out=best_ph24_mat)

    fine_ph = best_ph24_mat.min(axis=1).tolist()
    fine_pairs = []
    for k, ti in enumerate(test_idx):
        j_cos = int(te_nn_train_idx[k])
        pos_ph24 = int(np.argmin(best_ph24_mat[k]))
        j_ph24 = int(train_idx[pos_ph24])
        fine_pairs.append({
            "test_i": int(ti),
            "train_j": j_cos,
            "train_j_ph24": j_ph24,
            "cos8": float(te_nn_cos[k]),
            "cos8_max": float(te_nn_cos[k]),
            "ph8": int(min_ph8[ti, j_cos]),
            "ph24": int(best_ph24_mat[k, pos_ph24]),
            "dh8": int(min_dh8[ti, j_cos]),
            "same_label": rows[ti]["label"] == rows[j_cos]["label"],
            "exact_sha": rows[ti]["sha256"] == rows[j_cos]["sha256"],
        })

    # Also check casting_512x512 against casting_data
    sim_512_vs_data = emb512_1 @ emb1.T
    nn_512_pos = sim_512_vs_data.argmax(axis=1)
    nn_512 = sim_512_vs_data[np.arange(len(rows_512)), nn_512_pos]

    # 5. Save histogram figure & calibration contact sheets
    print("[5/5] Saving calibration histograms and contact sheets...")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RECON_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(tt_nn_cos, bins=50, density=True, alpha=0.6, label="Train -> Train NN", color="#2b6cb0")
    axes[0].hist(te_nn_cos, bins=50, density=True, alpha=0.6, label="Test -> Train NN", color="#dd6b20")
    axes[0].set_xlabel("Max Dihedral ResNet-50 Cosine Similarity")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Embedding Nearest-Neighbor Similarity")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    bins_ph = np.arange(0, 33) - 0.5
    axes[1].hist(tt_nn_ph, bins=bins_ph, density=True, alpha=0.6, label="Train -> Train NN (pH8)", color="#2b6cb0")
    axes[1].hist(te_nn_ph, bins=bins_ph, density=True, alpha=0.6, label="Test -> Train NN (pH8)", color="#dd6b20")
    axes[1].set_xlabel("Min Dihedral pHash Hamming Distance (bits)")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Perceptual Hash Nearest-Neighbor Distance")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_phase1_nn_histograms.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Calibration contact sheets across similarity bands
    sorted_by_cos = sorted(fine_pairs, key=lambda x: x["cos8_max"], reverse=True)
    non_exact = [x for x in sorted_by_cos if not x["exact_sha"]]
    bands = [
        ("sheet_cos_top_non_exact.png", "Top non-exact pairs (cos8 >= 0.985)",
         [x for x in non_exact if x["cos8"] >= 0.985][:8]),
        ("sheet_cos_097_0985.png", "Calibration band 0.970 <= cos8 < 0.985",
         [x for x in non_exact if 0.970 <= x["cos8"] < 0.985][:8]),
        ("sheet_cos_095_097.png", "Calibration band 0.950 <= cos8 < 0.970",
         [x for x in non_exact if 0.950 <= x["cos8"] < 0.970][:8]),
        ("sheet_cos_092_095.png", "Calibration band 0.920 <= cos8 < 0.950",
         [x for x in non_exact if 0.920 <= x["cos8"] < 0.950][:8]),
        ("sheet_ph24_low.png", "Lowest fine-angle pHash24 non-exact pairs (pH24 <= 10)",
         sorted([x for x in non_exact if x["ph24"] <= 10], key=lambda x: x["ph24"])[:8]),
        ("sheet_mixed_labels_top.png", "Highest cos8 cross-label (defective vs acceptable) test->train pairs",
         [x for x in non_exact if not x["same_label"]][:8]),
    ]
    for fname, title, items in bands:
        if fname == "sheet_ph24_low.png":
            pairs_fmt = [(rows[it["test_i"]], rows[it["train_j_ph24"]], it) for it in items]
        else:
            pairs_fmt = [(rows[it["test_i"]], rows[it["train_j"]], it) for it in items]
        make_contact_sheet(pairs_fmt, RECON_DIR / fname, title)

    # Also save top 8 casting_512x512 vs casting_data matches
    top512_idxs = np.argsort(nn_512)[::-1][:8]
    pairs_512 = [
        (rows_512[i], rows[int(nn_512_pos[i])], {"cos8": float(nn_512[i]), "ph8": -1, "ph24": -1, "dh8": -1})
        for i in top512_idxs
    ]
    make_contact_sheet(pairs_512, RECON_DIR / "sheet_casting_512_top.png", "Top casting_512x512 -> casting_data ResNet-50 cos1 pairs")

    stats = {
        "elapsed_sec": round(time.time() - t0, 1),
        "test_count": len(test_idx),
        "train_count": len(train_idx),
        "test_to_train_cos8_quantiles": {str(q): float(np.quantile(te_nn_cos, q)) for q in [0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]},
        "train_to_train_cos8_quantiles": {str(q): float(np.quantile(tt_nn_cos, q)) for q in [0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]},
        "test_to_train_cos8_thresholds": {
            f">={thr}": int((te_nn_cos >= thr).sum())
            for thr in [0.99, 0.985, 0.98, 0.975, 0.97, 0.96, 0.95, 0.93, 0.90]
        },
        "test_to_train_ph8_thresholds": {
            f"<={thr}": int((te_nn_ph <= thr).sum())
            for thr in [0, 2, 4, 6, 8, 10, 12]
        },
        "test_to_train_ph24_thresholds": {
            f"<={thr}": int((np.array(fine_ph) <= thr).sum())
            for thr in [0, 2, 4, 6, 8, 10, 12]
        },
        "cross_label_top_cos8": max(x["cos8"] for x in non_exact if not x["same_label"]),
        "casting_512_vs_data_cos1_quantiles": {str(q): float(np.quantile(nn_512, q)) for q in [0.05, 0.25, 0.5, 0.75, 0.95]},
    }
    OUT_JSON.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
