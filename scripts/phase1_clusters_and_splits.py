"""Phase 1 Steps 3-4: Build proxy physical-part clusters, audit purity, and create Protocols O, F, G manifests."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REV_DIR = Path(r"D:\College\Research paper (Y-)\CASTING\revision_v12")
ALL_CSV = REV_DIR / "splits" / "all_images.csv"
NPZ_PATH = REV_DIR / "results" / "phase1_similarity_features.npz"
SPLITS_DIR = REV_DIR / "splits"
OUT_REPORT = REV_DIR / "results" / "phase1_clustering_report.json"


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def stratified_group_split(groups_info, target_fracs, seed=42):
    """
    Assign groups (each with total count, pos count, neg count) to buckets matching target_fracs.
    Returns dict {group_id: bucket_name}.
    """
    rng = np.random.default_rng(seed)
    total_pos = sum(g["pos"] for g in groups_info)
    total_neg = sum(g["neg"] for g in groups_info)
    bucket_names = list(target_fracs.keys())
    target_pos = {k: total_pos * f for k, f in target_fracs.items()}
    target_neg = {k: total_neg * f for k, f in target_fracs.items()}
    cur_pos = {k: 0 for k in bucket_names}
    cur_neg = {k: 0 for k in bucket_names}

    # Sort largest groups first (with random tie-break) so big clusters balance first
    shuffled = list(groups_info)
    rng.shuffle(shuffled)
    shuffled.sort(key=lambda g: g["size"], reverse=True)

    assign = {}
    for g in shuffled:
        # Choose bucket maximizing normalized deficit in (pos, neg)
        best_b = None
        best_score = -1e18
        for b in bucket_names:
            def_pos = (target_pos[b] - cur_pos[b]) / max(1.0, target_pos[b])
            def_neg = (target_neg[b] - cur_neg[b]) / max(1.0, target_neg[b])
            score = g["pos"] * def_pos + g["neg"] * def_neg
            if score > best_score:
                best_score = score
                best_b = b
        assign[g["group_id"]] = best_b
        cur_pos[best_b] += g["pos"]
        cur_neg[best_b] += g["neg"]
    return assign


def save_manifest(path: Path, rows, subsets):
    fieldnames = ["image_id", "rel_path", "folder", "label_name", "label", "sha256", "group_id", "subset"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r, sub in zip(rows, subsets):
            w.writerow({
                "image_id": r["image_id"],
                "rel_path": r["rel_path"],
                "folder": r["folder"],
                "label_name": r["label_name"],
                "label": r["label"],
                "sha256": r["sha256"],
                "group_id": r["group_id"],
                "subset": sub,
            })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cos-thresh", type=float, default=0.996, help="Calibrated dihedral ResNet-50 cosine threshold")
    ap.add_argument("--ph-thresh", type=int, default=2, help="Calibrated dihedral pHash Hamming threshold (used in 'and'/'or' mode)")
    ap.add_argument("--rule", choices=["cos_only", "and", "or"], default="cos_only", help="Graph edge rule after visual calibration")
    ap.add_argument("--require-same-label-for-edges", action="store_true",
                    help="Optionally restrict edges to same class; default False to audit label purity honestly")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(ALL_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    N = len(rows)
    assert N == 7348

    data = np.load(NPZ_PATH)
    max_cos8 = data["max_cos8"]  # (N, N) float16
    min_ph8 = data["min_ph8"]    # (N, N) uint8

    # Build connected components from exact SHA-256 OR (cos8 >= cos_thresh) OR (ph8 <= ph_thresh)
    uf = UnionFind(N)
    # 1. Exact SHA-256
    by_sha = defaultdict(list)
    for i, r in enumerate(rows):
        by_sha[r["sha256"]].append(i)
    for idxs in by_sha.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    # 2. Near-duplicate graph edges
    if args.rule == "cos_only":
        adj = max_cos8 >= args.cos_thresh
    elif args.rule == "and":
        adj = (max_cos8 >= args.cos_thresh) & (min_ph8 <= args.ph_thresh)
    else:
        adj = (max_cos8 >= args.cos_thresh) | (min_ph8 <= args.ph_thresh)
    ii, jj = np.where(np.triu(adj, k=1))
    edge_count = len(ii)
    for a, b in zip(ii.tolist(), jj.tolist()):
        if args.require_same_label_for_edges and rows[a]["label"] != rows[b]["label"]:
            continue
        uf.union(a, b)

    # Assign canonical group_id
    comp_map = {}
    group_members = defaultdict(list)
    for i in range(N):
        root = uf.find(i)
        if root not in comp_map:
            comp_map[root] = f"G{len(comp_map):04d}"
        gid = comp_map[root]
        rows[i]["group_id"] = gid
        group_members[gid].append(i)

    # Cluster statistics & purity audit
    sizes = [len(v) for v in group_members.values()]
    mixed_clusters = []
    cross_split_clusters = []
    for gid, idxs in group_members.items():
        labels = {int(rows[i]["label"]) for i in idxs}
        folders = {rows[i]["folder"] for i in idxs}
        if len(labels) > 1:
            mixed_clusters.append({
                "group_id": gid,
                "size": len(idxs),
                "n_def": sum(int(rows[i]["label"]) == 1 for i in idxs),
                "n_ok": sum(int(rows[i]["label"]) == 0 for i in idxs),
            })
        if len(folders) > 1:
            cross_split_clusters.append(gid)

    cross_set = set(cross_split_clusters)
    test_in_cross = [i for i, r in enumerate(rows) if r["folder"] == "test" and r["group_id"] in cross_set]
    test_without_neighbor = [i for i, r in enumerate(rows) if r["folder"] == "test" and r["group_id"] not in cross_set]

    # Build Protocol O: official test (715), train+val split group-aware stratified ~85:15
    train_gids = sorted({r["group_id"] for r in rows if r["folder"] == "train"})
    train_groups_info = []
    for gid in train_gids:
        mem = [i for i in group_members[gid] if rows[i]["folder"] == "train"]
        train_groups_info.append({
            "group_id": gid,
            "size": len(mem),
            "pos": sum(int(rows[i]["label"]) == 1 for i in mem),
            "neg": sum(int(rows[i]["label"]) == 0 for i in mem),
        })
    o_assign = stratified_group_split(train_groups_info, {"train": 0.85, "val": 0.15}, seed=args.seed)
    subsets_o = [
        ("test" if r["folder"] == "test" else o_assign[r["group_id"]])
        for r in rows
    ]
    save_manifest(SPLITS_DIR / "protocol_o.csv", rows, subsets_o)

    # Build Protocol F: Protocol O with train-neighbor test images marked 'excluded_near_dup'
    subsets_f = [
        ("excluded_near_dup" if (r["folder"] == "test" and r["group_id"] in cross_set) else sub_o)
        for r, sub_o in zip(rows, subsets_o)
    ]
    save_manifest(SPLITS_DIR / "protocol_f.csv", rows, subsets_f)

    # Build Protocol G: pool all 7,348 images, split clusters stratified-group 70/15/15
    all_groups_info = []
    for gid, idxs in sorted(group_members.items()):
        all_groups_info.append({
            "group_id": gid,
            "size": len(idxs),
            "pos": sum(int(rows[i]["label"]) == 1 for i in idxs),
            "neg": sum(int(rows[i]["label"]) == 0 for i in idxs),
        })
    g_assign = stratified_group_split(all_groups_info, {"train": 0.70, "val": 0.15, "test": 0.15}, seed=args.seed)
    subsets_g = [g_assign[r["group_id"]] for r in rows]
    save_manifest(SPLITS_DIR / "protocol_g.csv", rows, subsets_g)

    def count_by_subset(subs):
        out = {}
        for s in sorted(set(subs)):
            idxs = [i for i, x in enumerate(subs) if x == s]
            out[s] = {
                "total": len(idxs),
                "defective": sum(int(rows[i]["label"]) == 1 for i in idxs),
                "acceptable": sum(int(rows[i]["label"]) == 0 for i in idxs),
            }
        return out

    report = {
        "thresholds": {"rule": args.rule, "cos8": args.cos_thresh, "ph8": args.ph_thresh, "require_same_label_for_edges": args.require_same_label_for_edges},
        "graph_edges": int(edge_count),
        "num_clusters": len(group_members),
        "cluster_size_summary": {
            "singleton": sum(s == 1 for s in sizes),
            "size_2_to_5": sum(2 <= s <= 5 for s in sizes),
            "size_gt_5": sum(s > 5 for s in sizes),
            "max_size": int(max(sizes)),
            "mean_size": round(float(np.mean(sizes)), 3),
        },
        "mixed_label_clusters_count": len(mixed_clusters),
        "mixed_label_clusters_images": sum(x["size"] for x in mixed_clusters),
        "mixed_label_clusters_top5": sorted(mixed_clusters, key=lambda x: x["size"], reverse=True)[:5],
        "cross_train_test_clusters": len(cross_split_clusters),
        "test_with_train_neighbor": len(test_in_cross),
        "test_with_train_neighbor_pct": round(100.0 * len(test_in_cross) / 715.0, 2),
        "test_without_train_neighbor": len(test_without_neighbor),
        "test_without_train_neighbor_by_class": {
            "defective": sum(int(rows[i]["label"]) == 1 for i in test_without_neighbor),
            "acceptable": sum(int(rows[i]["label"]) == 0 for i in test_without_neighbor),
        },
        "protocol_o_counts": count_by_subset(subsets_o),
        "protocol_f_counts": count_by_subset(subsets_f),
        "protocol_g_counts": count_by_subset(subsets_g),
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
