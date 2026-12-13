"""Phase 4: Latency benchmarking (GPU forward + end-to-end) and test-time robustness checks."""
import argparse
import csv
import io
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import functional as TF

from models import build_model

ARCHIVE_ROOT = Path(r"D:\College\Research paper (Y-)\CASTING\ml model\archive")
REV_DIR = Path(r"D:\College\Research paper (Y-)\CASTING\revision_v12")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_test_rows(manifest_path: Path) -> List[Dict]:
    with open(manifest_path, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["subset"] == "test"]


def measure_gpu_latency(model_name: str, ckpt_path: Path, test_rows: List[Dict], data_root: Path, device, repeats: int = 3):
    model = build_model(model_name, pretrained=False)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
    model.to(device).eval()

    eval_tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    # Preload tensors for forward-only GPU latency (matching single-image forward timing)
    tensors = [eval_tfm(Image.open(data_root / r["rel_path"]).convert("RGB")).unsqueeze(0) for r in test_rows]

    # Warmup >= 50 iterations
    with torch.no_grad():
        for i in range(60):
            x = tensors[i % len(tensors)].to(device)
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()

    fwd_all = []
    fwd_rep = []
    with torch.no_grad():
        for _ in range(repeats):
            t_list = []
            for x_cpu in tensors:
                x = x_cpu.to(device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = model(x)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_list.append((time.perf_counter() - t0) * 1000.0)
            arr = np.array(t_list)
            fwd_rep.append({
                "median_ms": round(float(np.median(arr)), 4),
                "iqr_ms": round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 4),
                "mean_ms": round(float(np.mean(arr)), 4),
            })
            fwd_all.extend(t_list)

    # End-to-end single-image latency: disk read + RGB convert + resize + tensor + norm + H2D + forward + sync
    e2e_all = []
    e2e_rep = []
    paths = [data_root / r["rel_path"] for r in test_rows]
    with torch.no_grad():
        for i in range(20):
            x = eval_tfm(Image.open(paths[i]).convert("RGB")).unsqueeze(0).to(device)
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        for _ in range(repeats):
            t_list = []
            for p in paths:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                x = eval_tfm(Image.open(p).convert("RGB")).unsqueeze(0).to(device)
                _ = model(x)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_list.append((time.perf_counter() - t0) * 1000.0)
            arr = np.array(t_list)
            e2e_rep.append({
                "median_ms": round(float(np.median(arr)), 4),
                "iqr_ms": round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 4),
                "mean_ms": round(float(np.mean(arr)), 4),
            })
            e2e_all.extend(t_list)

    del model
    torch.cuda.empty_cache()

    fa = np.array(fwd_all)
    ea = np.array(e2e_all)
    return {
        "model": model_name,
        "n_images": len(test_rows),
        "repeats": repeats,
        "warmup_iters": 60,
        "precision": "fp32",
        "batch_size": 1,
        "forward_only": {
            "median_ms": round(float(np.median(fa)), 4),
            "iqr_ms": round(float(np.percentile(fa, 75) - np.percentile(fa, 25)), 4),
            "mean_ms": round(float(np.mean(fa)), 4),
            "repeats": fwd_rep,
        },
        "end_to_end": {
            "median_ms": round(float(np.median(ea)), 4),
            "iqr_ms": round(float(np.percentile(ea, 75) - np.percentile(ea, 25)), 4),
            "mean_ms": round(float(np.mean(ea)), 4),
            "repeats": e2e_rep,
        },
    }


def apply_perturbation(pil_img: Image.Image, kind: str, level: float, idx: int) -> torch.Tensor:
    im = pil_img.resize((224, 224), Image.Resampling.BILINEAR)
    if kind == "clean":
        pass
    elif kind == "gauss_blur":
        k = int(level)
        sigma = 1.0 if k == 3 else 2.0
        im = TF.gaussian_blur(im, kernel_size=[k, k], sigma=[sigma, sigma])
    elif kind == "brightness":
        im = TF.adjust_brightness(im, level)
    elif kind == "contrast":
        im = TF.adjust_contrast(im, level)
    elif kind == "rotate":
        im = TF.rotate(im, float(level))
    elif kind == "jpeg":
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=int(level))
        buf.seek(0)
        im = Image.open(buf).convert("RGB")

    t = TF.to_tensor(im)
    if kind == "gauss_noise":
        g = torch.Generator()
        g.manual_seed(10000 + idx)
        noise = torch.randn(t.shape, generator=g) * float(level)
        t = torch.clamp(t + noise, 0.0, 1.0)
    return TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)


PERTURBATIONS = [
    ("clean", 0.0, "clean"),
    ("gauss_noise", 0.02, "gauss_noise_0.02"),
    ("gauss_noise", 0.05, "gauss_noise_0.05"),
    ("gauss_noise", 0.10, "gauss_noise_0.10"),
    ("gauss_blur", 3.0, "gauss_blur_k3"),
    ("gauss_blur", 5.0, "gauss_blur_k5"),
    ("brightness", 0.7, "brightness_0.7"),
    ("brightness", 1.3, "brightness_1.3"),
    ("contrast", 0.7, "contrast_0.7"),
    ("contrast", 1.3, "contrast_1.3"),
    ("rotate", 15.0, "rotate_+15"),
    ("rotate", -15.0, "rotate_-15"),
    ("jpeg", 50.0, "jpeg_q50"),
    ("jpeg", 20.0, "jpeg_q20"),
]


def evaluate_robustness(protocol: str, model_name: str, seed: int, test_rows: List[Dict], data_root: Path, device):
    out_path = REV_DIR / "results" / "robustness" / protocol / f"{model_name}_seed{seed}.json"
    if out_path.exists():
        return json.loads(out_path.read_text())

    ckpt_path = REV_DIR / "checkpoints" / protocol / f"{model_name}_seed{seed}.pth"
    model = build_model(model_name, pretrained=False)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
    model.to(device).eval()

    pils = [Image.open(data_root / r["rel_path"]).convert("RGB") for r in test_rows]
    labels = np.array([int(r["label"]) for r in test_rows])

    res = {"protocol": protocol, "model": model_name, "seed": seed, "conditions": {}}
    with torch.no_grad():
        for kind, level, tag in PERTURBATIONS:
            preds = []
            for s in range(0, len(pils), 64):
                e = min(len(pils), s + 64)
                batch = torch.stack([apply_perturbation(pils[i], kind, level, i) for i in range(s, e)]).to(device)
                logits = model(batch)
                preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
            p_arr = np.array(preds)
            acc = 100.0 * float((p_arr == labels).mean())
            fp = int(np.sum((labels == 0) & (p_arr == 1)))
            fn = int(np.sum((labels == 1) & (p_arr == 0)))
            res["conditions"][tag] = {"accuracy": round(acc, 4), "fp": fp, "fn": fn}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    del model
    torch.cuda.empty_cache()
    print(f"[ROBUST] {protocol} | {model_name} | seed={seed} | clean={res['conditions']['clean']['accuracy']:.2f}% | "
          f"noise0.10={res['conditions']['gauss_noise_0.10']['accuracy']:.2f}% | blur5={res['conditions']['gauss_blur_k5']['accuracy']:.2f}%", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data-root", default=str(ARCHIVE_ROOT))
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--latency", action="store_true")
    ap.add_argument("--robustness", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_rows = load_test_rows(Path(args.manifest))
    data_root = Path(args.data_root)

    if args.latency:
        lat_all = {}
        for m in args.models:
            ckpt = REV_DIR / "checkpoints" / args.protocol / f"{m}_seed{args.seeds[0]}.pth"
            lat_all[m] = measure_gpu_latency(m, ckpt, test_rows, data_root, device)
            print(f"[LATENCY] {m}: fwd med={lat_all[m]['forward_only']['median_ms']:.2f}ms (IQR={lat_all[m]['forward_only']['iqr_ms']:.2f}), "
                  f"e2e med={lat_all[m]['end_to_end']['median_ms']:.2f}ms", flush=True)
        out_lat = REV_DIR / "results" / f"latency_{args.protocol}.json"
        out_lat.write_text(json.dumps(lat_all, indent=2))

    if args.robustness:
        for m in args.models:
            for s in args.seeds:
                evaluate_robustness(args.protocol, m, s, test_rows, data_root, device)


if __name__ == "__main__":
    main()
