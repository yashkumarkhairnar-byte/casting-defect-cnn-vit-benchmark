"""Unit tests verifying zero path, SHA-256, and cluster overlap across split manifests."""
import csv
import os
from pathlib import Path

ARCHIVE_ROOT = Path(r"D:\College\Research paper (Y-)\CASTING\ml model\archive")
SPLITS_DIR = Path(r"D:\College\Research paper (Y-)\CASTING\revision_v12\splits")


def load_csv(name):
    with open(SPLITS_DIR / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_manifest(name: str, check_test_isolation: bool):
    rows = load_csv(name)
    assert len(rows) == 7348, f"{name}: expected 7348 rows, got {len(rows)}"

    norm_paths = [os.path.normcase(os.path.realpath(str(ARCHIVE_ROOT / r["rel_path"]))) for r in rows]
    assert len(set(norm_paths)) == 7348, f"{name}: duplicate normalized paths found"

    by_sub = {}
    for r, np_str in zip(rows, norm_paths):
        sub = r["subset"]
        by_sub.setdefault(sub, {"paths": set(), "sha": set(), "groups": set(), "rows": []})
        by_sub[sub]["paths"].add(np_str)
        by_sub[sub]["sha"].add(r["sha256"])
        by_sub[sub]["groups"].add(r["group_id"])
        by_sub[sub]["rows"].append(r)

    tr, va = by_sub["train"], by_sub["val"]
    assert not (tr["paths"] & va["paths"]), f"{name}: train-val path overlap"
    assert not (tr["sha"] & va["sha"]), f"{name}: train-val SHA-256 overlap"
    assert not (tr["groups"] & va["groups"]), f"{name}: train-val group_id overlap"

    if check_test_isolation and "test" in by_sub:
        te = by_sub["test"]
        assert not (tr["paths"] & te["paths"]), f"{name}: train-test path overlap"
        assert not (va["paths"] & te["paths"]), f"{name}: val-test path overlap"
        assert not (tr["sha"] & te["sha"]), f"{name}: train-test SHA-256 overlap"
        assert not (va["sha"] & te["sha"]), f"{name}: val-test SHA-256 overlap"
        assert not (tr["groups"] & te["groups"]), f"{name}: train-test group_id overlap"
        assert not (va["groups"] & te["groups"]), f"{name}: val-test group_id overlap"

    print(f"[PASS] {name} (test_isolation={check_test_isolation}): " +
          ", ".join(f"{k}={len(v['rows'])}" for k, v in sorted(by_sub.items())))


def main():
    check_manifest("protocol_o.csv", check_test_isolation=False)
    o_rows = load_csv("protocol_o.csv")
    assert sum(r["subset"] in {"train", "val"} for r in o_rows) == 6633
    assert sum(r["subset"] == "test" for r in o_rows) == 715
    check_manifest("protocol_f.csv", check_test_isolation=True)
    check_manifest("protocol_g.csv", check_test_isolation=True)
    print("ALL SPLIT INTEGRITY ASSERTIONS PASSED!")


if __name__ == "__main__":
    main()
