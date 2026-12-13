"""Phase 1 Step 1: Clean, case-insensitive-safe dataset inventory and SHA-256 audit."""
import os
import csv
import hashlib
from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image

ARCHIVE_ROOT = Path(r"D:\College\Research paper (Y-)\CASTING\ml model\archive")
CASTING_DATA = ARCHIVE_ROOT / "casting_data" / "casting_data"
CASTING_512 = ARCHIVE_ROOT / "casting_512x512" / "casting_512x512"
OUT_CSV = Path(r"D:\College\Research paper (Y-)\CASTING\revision_v12\splits\all_images.csv")
OUT_512_CSV = Path(r"D:\College\Research paper (Y-)\CASTING\revision_v12\splits\casting_512x512_images.csv")
REPORT_JSON = Path(r"D:\College\Research paper (Y-)\CASTING\revision_v12\results\phase1_inventory_summary.json")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def enumerate_casting_data():
    seen_real = set()
    rows = []
    for folder in ["train", "test"]:
        for cls_dir, label_str, label_int in [("def_front", "defective", 1), ("ok_front", "acceptable", 0)]:
            d = CASTING_DATA / folder / cls_dir
            assert d.is_dir(), f"Missing directory: {d}"
            for p in sorted(d.iterdir()):
                if not p.is_file():
                    continue
                if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                norm = os.path.normcase(os.path.realpath(str(p)))
                assert norm not in seen_real, f"Duplicate normalized path: {norm}"
                seen_real.add(norm)
                rel = p.relative_to(ARCHIVE_ROOT).as_posix()
                size = p.stat().st_size
                digest = sha256_file(p)
                with Image.open(p) as im:
                    w, h = im.size
                    mode = im.mode
                rows.append({
                    "image_id": f"{folder}/{cls_dir}/{p.name}",
                    "rel_path": rel,
                    "abs_path": str(p),
                    "folder": folder,
                    "class_dir": cls_dir,
                    "label_name": label_str,
                    "label": label_int,
                    "filename": p.name,
                    "size_bytes": size,
                    "width": w,
                    "height": h,
                    "mode": mode,
                    "sha256": digest,
                })
    return rows


def enumerate_512():
    seen_real = set()
    rows = []
    for cls_dir, label_str, label_int in [("def_front", "defective", 1), ("ok_front", "acceptable", 0)]:
        d = CASTING_512 / cls_dir
        for p in sorted(d.iterdir()):
            if not p.is_file() or p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            norm = os.path.normcase(os.path.realpath(str(p)))
            assert norm not in seen_real
            seen_real.add(norm)
            rel = p.relative_to(ARCHIVE_ROOT).as_posix()
            with Image.open(p) as im:
                w, h = im.size
                mode = im.mode
            rows.append({
                "image_id": f"512x512/{cls_dir}/{p.name}",
                "rel_path": rel,
                "abs_path": str(p),
                "folder": "casting_512x512",
                "class_dir": cls_dir,
                "label_name": label_str,
                "label": label_int,
                "filename": p.name,
                "size_bytes": p.stat().st_size,
                "width": w,
                "height": h,
                "mode": mode,
                "sha256": sha256_file(p),
            })
    return rows


def main():
    import json
    rows = enumerate_casting_data()
    # Hard assertions per Rule 5
    counts = Counter((r["folder"], r["label_name"]) for r in rows)
    assert counts[("train", "defective")] == 3758, counts
    assert counts[("train", "acceptable")] == 2875, counts
    assert counts[("test", "defective")] == 453, counts
    assert counts[("test", "acceptable")] == 262, counts
    assert len(rows) == 7348, len(rows)
    assert len({os.path.normcase(os.path.realpath(r["abs_path"])) for r in rows}) == 7348

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["image_id", "rel_path", "folder", "class_dir", "label_name", "label", "filename",
                  "size_bytes", "width", "height", "mode", "sha256"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fieldnames})

    rows512 = enumerate_512()
    with open(OUT_512_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows512:
            w.writerow({k: r[k] for k in fieldnames})

    # Exact SHA-256 checks
    by_hash = defaultdict(list)
    for r in rows:
        by_hash[r["sha256"]].append(r)
    exact_dup_groups = {h: lst for h, lst in by_hash.items() if len(lst) > 1}
    train_hashes = {r["sha256"] for r in rows if r["folder"] == "train"}
    test_hashes = {r["sha256"] for r in rows if r["folder"] == "test"}
    exact_cross_hashes = train_hashes & test_hashes
    exact_test_in_train = [r for r in rows if r["folder"] == "test" and r["sha256"] in train_hashes]

    train_fnames = {(r["label_name"], r["filename"]) for r in rows if r["folder"] == "train"}
    test_fnames = {(r["label_name"], r["filename"]) for r in rows if r["folder"] == "test"}
    fname_overlap = train_fnames & test_fnames

    h512 = {r["sha256"] for r in rows512}
    summary = {
        "total_casting_data": len(rows),
        "counts": {f"{k[0]}_{k[1]}": v for k, v in counts.items()},
        "image_modes_casting_data": dict(Counter(r["mode"] for r in rows)),
        "image_sizes_casting_data": dict(Counter(f"{r['width']}x{r['height']}" for r in rows)),
        "exact_sha256_duplicate_groups_within_casting_data": len(exact_dup_groups),
        "exact_sha256_total_duplicate_files": sum(len(v) for v in exact_dup_groups.values()),
        "exact_sha256_test_in_train_hashes": len(exact_cross_hashes),
        "exact_sha256_test_files_matching_train": len(exact_test_in_train),
        "filename_overlap_same_class_train_test": len(fname_overlap),
        "total_512x512": len(rows512),
        "counts_512": dict(Counter(r["label_name"] for r in rows512)),
        "exact_sha256_512_vs_casting_data": len(h512 & {r["sha256"] for r in rows}),
    }
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
