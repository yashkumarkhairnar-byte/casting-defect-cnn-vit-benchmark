"""Phase 5 helper: Download HSS-IAD (IEEE ICME 2025) and extract Casting_class1..3."""
import csv
import hashlib
import os
import time
import zipfile
from pathlib import Path
from collections import Counter

import requests
from PIL import Image

REV_DIR = Path(r"D:\College\Research paper (Y-)\CASTING\revision_v12")
EXT_DIR = REV_DIR / "external_data"
ZIP_PATH = EXT_DIR / "HSS-IAD.zip"
OUT_ROOT = EXT_DIR / "HSS-IAD_Casting"
OUT_CSV = REV_DIR / "splits" / "hss_iad_casting_images.csv"

GDRIVE_URL = "https://drive.usercontent.google.com/download?id=13lBfOodsfkkQhX7PJ7kT8qc2KuHqwD4L&export=download&confirm=t"


def download_zip():
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.exists() and ZIP_PATH.stat().st_size == 1847537384:
        print("HSS-IAD.zip already downloaded and size matches (1,847,537,384 bytes).")
        return
    print("Downloading HSS-IAD.zip (1.72 GiB) from official Google Drive link...")
    t0 = time.perf_counter()
    with requests.get(GDRIVE_URL, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        got = 0
        next_log = 100 * 1024 * 1024
        with open(ZIP_PATH, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    got += len(chunk)
                    if got >= next_log:
                        dt = time.perf_counter() - t0
                        print(f"  {got/(1024**2):.1f} / {total/(1024**2):.1f} MiB ({got/dt/(1024**2):.2f} MB/s)", flush=True)
                        next_log += 100 * 1024 * 1024
    print(f"Download complete in {time.perf_counter()-t0:.1f}s: {ZIP_PATH.stat().st_size} bytes")


def extract_casting():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        for info in z.infolist():
            name = info.filename
            if "__MACOSX" in name or name.endswith("/") or ".DS_Store" in name:
                continue
            if not name.startswith("HSS-IAD/Casting_class"):
                continue
            # Skip DISthresh / ground_truth masks; keep train & test images
            parts = name.split("/")
            if len(parts) < 5 or parts[2] not in {"train", "test"}:
                continue
            rel_out = Path(*parts[1:])  # Casting_class1/train/good/xxx.png
            dst = OUT_ROOT / rel_out
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                with z.open(info) as src, open(dst, "wb") as out_f:
                    out_f.write(src.read())
                extracted += 1
    print(f"Extracted {extracted} new Casting_class* images to {OUT_ROOT}")


def inventory_casting():
    rows = []
    seen = set()
    for cls_dir in sorted(OUT_ROOT.glob("Casting_class*")):
        part_family = cls_dir.name
        for orig_split in ["train", "test"]:
            sub_dir = cls_dir / orig_split
            if not sub_dir.exists():
                continue
            for label_dir in sorted(sub_dir.iterdir()):
                if not label_dir.is_dir():
                    continue
                is_def = label_dir.name.lower() != "good"
                label = 1 if is_def else 0
                label_name = "defective" if is_def else "acceptable"
                for p in sorted(label_dir.iterdir()):
                    if not p.is_file() or p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                        continue
                    norm = os.path.normcase(os.path.realpath(str(p)))
                    assert norm not in seen
                    seen.add(norm)
                    rel = p.relative_to(OUT_ROOT).as_posix()
                    h = hashlib.sha256(p.read_bytes()).hexdigest()
                    with Image.open(p) as im:
                        w, ht = im.size
                        mode = im.mode
                    rows.append({
                        "image_id": f"{part_family}/{orig_split}/{label_dir.name}/{p.name}",
                        "rel_path": rel,
                        "part_family": part_family,
                        "orig_split": orig_split,
                        "label_name": label_name,
                        "label": label,
                        "width": w,
                        "height": ht,
                        "mode": mode,
                        "sha256": h,
                    })

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("HSS-IAD Casting inventory:", len(rows), "total")
    print("Breakdown:", dict(Counter((r["part_family"], r["orig_split"], r["label_name"]) for r in rows)))
    print("Sizes:", dict(Counter(f"{r['width']}x{r['height']}" for r in rows)))


def main():
    download_zip()
    extract_casting()
    inventory_casting()
    # Remove 1.72 GB zip after verified extraction to keep disk clean
    if ZIP_PATH.exists() and OUT_CSV.exists():
        ZIP_PATH.unlink()
        print("Removed temporary HSS-IAD.zip after extracting Casting_class1..3.")


if __name__ == "__main__":
    main()
